"""Monitor: what the controller knows about the engine, read directly from the engine's endpoints.

The loop does not depend on Prometheus: it reads vLLM's metrics (vllm_obs backend, :8003) and Triton's
health and GPU metrics itself, so self-healing keeps working when the monitoring stack does not, and
decisions do not wait for scrapes. Prometheus and Grafana scrape the same endpoints for people.

Latency quantiles are computed over a rolling window from differences of the cumulative histogram
buckets, the way Prometheus' histogram_quantile(rate(...)) does. A drop of any counter means a new engine
(reload or restart): the window starts again. Missing data is None, never zero.
"""

from __future__ import annotations

import re
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Deque, Dict, List, Optional

import httpx

INF = float("inf")
_LINE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+(\S+)")
_LE = re.compile(r'le="([^"]+)"')


@dataclass
class EngineSnapshot:
    t: float
    running: Optional[float] = None
    waiting: Optional[float] = None
    kv_cache_usage: Optional[float] = None
    ttft_buckets: Dict[float, float] = field(default_factory=dict)
    ttft_count: Optional[float] = None
    tpot_buckets: Dict[float, float] = field(default_factory=dict)
    tpot_count: Optional[float] = None


def parse_engine_metrics(text: str, t: float) -> EngineSnapshot:
    snap = EngineSnapshot(t=t)
    gauges = {"vllm:num_requests_running": "running", "vllm:num_requests_waiting": "waiting"}
    for line in text.splitlines():
        m = _LINE.match(line)
        if not m:
            continue
        name, labels, value = m.group(1), m.group(2) or "", float(m.group(3))
        if name in gauges:  # summed over label sets
            setattr(snap, gauges[name], (getattr(snap, gauges[name]) or 0.0) + value)
        elif name == "vllm:gpu_cache_usage_perc":
            snap.kv_cache_usage = max(snap.kv_cache_usage or 0.0, value)
        for prefix, attr in (("vllm:time_to_first_token_seconds", "ttft"), ("vllm:time_per_output_token_seconds", "tpot")):
            if name == prefix + "_bucket":
                le = _LE.search(labels)
                if le:
                    bound = INF if le.group(1) == "+Inf" else float(le.group(1))
                    buckets = getattr(snap, attr + "_buckets")
                    buckets[bound] = buckets.get(bound, 0.0) + value
            elif name == prefix + "_count":
                setattr(snap, attr + "_count", (getattr(snap, attr + "_count") or 0.0) + value)
    return snap


def histogram_quantile(q: float, buckets: Dict[float, float]) -> Optional[float]:
    """Prometheus semantics: linear interpolation inside the bucket; +Inf returns the last finite bound."""
    bounds = sorted(buckets)
    if not bounds or buckets[bounds[-1]] <= 0:
        return None
    rank = q * buckets[bounds[-1]]
    prev_bound, prev_count = 0.0, 0.0
    for b in bounds:
        if buckets[b] >= rank:
            if b == INF:
                return prev_bound
            width = buckets[b] - prev_count
            return prev_bound + (b - prev_bound) * ((rank - prev_count) / width if width > 0 else 1.0)
        prev_bound, prev_count = b, buckets[b]
    return prev_bound


class SignalWindow:
    def __init__(self, window_s: float = 30.0):
        self.window_s = window_s
        self.snaps: Deque[EngineSnapshot] = deque()
        self._before: Optional[EngineSnapshot] = None  # newest sample evicted from the window

    def add(self, snap: EngineSnapshot) -> None:
        last = self.snaps[-1] if self.snaps else None
        if snap.ttft_count is None or (last is not None and (last.ttft_count is None or _went_down(last, snap))):
            self.snaps.clear()  # no data, or a new engine: counters restarted
            self._before = None
        if snap.ttft_count is not None or not self.snaps:
            self.snaps.append(snap)
        while len(self.snaps) > 1 and self.snaps[0].t < snap.t - self.window_s:  # samples inside the window only
            self._before = self.snaps.popleft()

    def signals(self) -> Dict[str, Optional[float]]:
        if not self.snaps:
            return dict.fromkeys(("ttft_p95_s", "tpot_p95_s", "request_rate_rps", "requests_running",
                                  "requests_waiting", "kv_cache_usage"))
        last, first = self.snaps[-1], self.snaps[0]
        if last is first and self._before is not None:
            first = self._before  # ticks further apart than the window: use the span since the previous sample
        out: Dict[str, Optional[float]] = {
            "requests_running": last.running, "requests_waiting": last.waiting, "kv_cache_usage": last.kv_cache_usage,
            "ttft_p95_s": None, "tpot_p95_s": None, "request_rate_rps": None,
        }
        if last is first or last.ttft_count is None:
            return out
        span = last.t - first.t
        n = last.ttft_count - first.ttft_count
        out["request_rate_rps"] = n / span if span > 0 else None
        out["ttft_p95_s"] = histogram_quantile(0.95, _diff(last.ttft_buckets, first.ttft_buckets))
        out["tpot_p95_s"] = histogram_quantile(0.95, _diff(last.tpot_buckets, first.tpot_buckets))
        return out


def _diff(a: Dict[float, float], b: Dict[float, float]) -> Dict[float, float]:
    return {k: a[k] - b.get(k, 0.0) for k in a}


def _went_down(prev: EngineSnapshot, cur: EngineSnapshot) -> bool:
    if prev.ttft_count is not None and cur.ttft_count is not None and cur.ttft_count < prev.ttft_count:
        return True
    return any(cur.ttft_buckets.get(k, 0) < v for k, v in prev.ttft_buckets.items())


@dataclass
class Observation:
    t: float
    live: bool
    model_ready: bool
    model_state: Optional[str]
    probe_ok: Optional[bool]  # None: not probed this tick
    probe_error: Optional[str]
    gpu_used_bytes: Optional[int]
    gpu_total_bytes: Optional[int]
    ttft_p95_s: Optional[float]
    tpot_p95_s: Optional[float]
    request_rate_rps: Optional[float]
    requests_running: Optional[float]
    requests_waiting: Optional[float]
    kv_cache_usage: Optional[float]

    def to_dict(self) -> dict:
        return asdict(self)

    def missing(self) -> List[str]:
        return [k for k in ("ttft_p95_s", "tpot_p95_s", "requests_running", "requests_waiting", "kv_cache_usage")
                if getattr(self, k) is None]


class Monitor:
    def __init__(self, triton, engine_metrics_url: Optional[str], window_s: float = 30.0, probe_every_s: float = 10.0,
                 transport: Optional[httpx.AsyncBaseTransport] = None, clock=time.monotonic,
                 probe_timeout_s: float = 10.0):
        self.triton = triton
        self.engine_metrics_url = engine_metrics_url
        self.window = SignalWindow(window_s)
        self.probe_every_s = probe_every_s
        self.probe_timeout_s = probe_timeout_s  # short, so a queued probe does not stretch the tick past the window
        self._transport = transport
        self._clock = clock
        self._last_probe = -1e18

    async def _engine_text(self) -> Optional[str]:
        if not self.engine_metrics_url:
            return None
        try:
            async with httpx.AsyncClient(transport=self._transport, timeout=3.0) as c:
                r = await c.get(self.engine_metrics_url)
            return r.text if r.status_code == 200 else None
        except httpx.HTTPError:
            return None

    async def observe(self, force_probe: bool = False) -> Observation:
        now = self._clock()
        live = await self.triton.live()
        ready = live and await self.triton.model_ready()
        state = await self.triton.model_state() if live else None
        text = await self._engine_text() if ready else None
        self.window.add(parse_engine_metrics(text, now) if text is not None else EngineSnapshot(t=now))
        probe_ok, probe_error = None, None
        if ready and (force_probe or now - self._last_probe >= self.probe_every_s):
            self._last_probe = now
            try:
                await self.triton.generate("Reply with the word OK.", 4, timeout=self.probe_timeout_s)
                probe_ok = True
            except Exception as e:  # noqa: BLE001 - any failure of a real request is a failed probe
                probe_ok, probe_error = False, f"{type(e).__name__}: {e}"[:300]
        gpu = await self.triton.gpu_memory() if live else None
        sig = self.window.signals()
        return Observation(
            t=now, live=live, model_ready=ready, model_state=state, probe_ok=probe_ok, probe_error=probe_error,
            gpu_used_bytes=gpu[0] if gpu else None, gpu_total_bytes=gpu[1] if gpu else None, **sig,
        )
