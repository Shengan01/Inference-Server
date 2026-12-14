"""Open-loop load for the real engine: seeded Poisson arrivals, streamed responses, per-request TTFT/TPOT.

Arrivals follow a schedule of (duration_s, rate_rps) phases and never wait for responses, so a slow engine
builds a real queue. Each request streams from Triton's generate_stream endpoint, so the client measures
time to first token and time per output token itself. A request that fails, times out or gets an error
status (including 404 during a reload) counts as a miss.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import time
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import httpx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE = os.path.join(ROOT, ".engine")
HTTP = "http://localhost:18000"

HEADLINES = ["Shares jump after record quarterly revenue", "Bank cuts full-year guidance on weak lending",
             "Regulator opens probe into trading desk", "Retailer keeps dividend unchanged",
             "Chipmaker beats estimates as data-centre demand surges", "Airline warns of losses on fuel costs"]
PROMPTS = ["Classify the sentiment of this headline as positive, negative or neutral: {}",
           "Summarise in one sentence what this means for investors: {}"]


def keys() -> Dict[str, str]:
    return dict(line.strip().split("=", 1) for line in open(os.path.join(ENGINE, "secrets.env")) if "=" in line)


@dataclass(frozen=True)
class Arrival:
    t: float
    prompt: str
    max_tokens: int


def make_trace(schedule: Sequence[Tuple[float, float]], seed: int, max_tokens: int = 128,
               prompt_words: int = 0) -> List[Arrival]:
    """Poisson arrivals, piecewise-constant rate. `prompt_words` > 0 pads prompts to make them long."""
    rng = random.Random(seed)
    out, t0 = [], 0.0
    for duration, rate in schedule:
        t = t0
        while rate > 0:
            t += rng.expovariate(rate)
            if t >= t0 + duration:
                break
            prompt = rng.choice(PROMPTS).format(rng.choice(HEADLINES))
            if prompt_words:
                prompt = " ".join(rng.choice(HEADLINES) for _ in range(prompt_words // 6)) + "\n" + prompt
            out.append(Arrival(round(t, 4), prompt, max_tokens))
        t0 += duration
    return out


@dataclass
class Record:
    t: float
    ok: bool = False
    status: Optional[int] = None
    error: Optional[str] = None
    ttft_s: Optional[float] = None
    tpot_s: Optional[float] = None
    latency_s: Optional[float] = None
    tokens: int = 0


async def _one(http: httpx.AsyncClient, url: str, headers, a: Arrival, t0: float) -> Record:
    body = {"text_input": a.prompt, "stream": True,
            "parameters": {"max_tokens": a.max_tokens, "temperature": 0, "ignore_eos": True}}
    sent = time.monotonic()
    rec = Record(t=round(sent - t0, 3))
    first = last = None
    try:
        async with http.stream("POST", url, json=body, headers=headers) as r:
            rec.status = r.status_code
            if r.status_code != 200:
                await r.aread()
            else:
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    msg = json.loads(line[5:])
                    if "error" in msg:
                        rec.error = "stream error"
                        break
                    now = time.monotonic()
                    if msg.get("text_output"):
                        first = first or now
                        last = now
                        rec.tokens += 1  # vLLM backend streams one token per response
        if rec.status == 200 and rec.error is None and rec.tokens > 0:
            rec.ok = True
            rec.ttft_s = round(first - sent, 4)
            rec.tpot_s = round((last - first) / (rec.tokens - 1), 5) if rec.tokens > 1 else 0.0
    except httpx.HTTPError as e:
        rec.error = type(e).__name__
    rec.latency_s = round(time.monotonic() - sent, 3)
    return rec


async def run_trace(trace: Sequence[Arrival], timeout_s: float = 120) -> List[Record]:
    url = f"{HTTP}/v2/models/finance-qwen/generate_stream"
    headers = {"infer-key": keys()["INFER_KEY"]}
    async with httpx.AsyncClient(timeout=timeout_s, limits=httpx.Limits(max_connections=4000)) as http:
        t0 = time.monotonic()
        tasks = []
        for a in trace:
            delay = t0 + a.t - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            tasks.append(asyncio.create_task(_one(http, url, headers, a, t0)))
        return list(await asyncio.gather(*tasks))


def pct(xs, q):
    xs = sorted(x for x in xs if x is not None)
    return round(xs[min(len(xs) - 1, int(q * len(xs)))], 4) if xs else None


@dataclass(frozen=True)
class RequestSLO:
    ttft_s: float = 1.0
    tpot_s: float = 0.05


def meets(r: Record, slo: RequestSLO) -> bool:
    return r.ok and r.ttft_s <= slo.ttft_s and r.tpot_s <= slo.tpot_s


def summarize(records: Sequence[Record], slo: RequestSLO, window_s: float = 30) -> Dict:
    ok = [r for r in records if r.ok]
    out = {
        "requests": len(records), "ok": len(ok), "failed": len(records) - len(ok),
        "failures": dict(Counter(r.error or f"HTTP {r.status}" for r in records if not r.ok)),
        "slo_attainment": round(sum(meets(r, slo) for r in records) / len(records), 4) if records else None,
        "ttft_s": {"p50": pct([r.ttft_s for r in ok], .5), "p95": pct([r.ttft_s for r in ok], .95)},
        "tpot_s": {"p50": pct([r.tpot_s for r in ok], .5), "p95": pct([r.tpot_s for r in ok], .95)},
        "latency_s": {"p50": pct([r.latency_s for r in ok], .5), "p95": pct([r.latency_s for r in ok], .95)},
    }
    if records:
        end = max(r.t for r in records)
        out["windows"] = []
        w = 0.0
        while w <= end:
            rs = [r for r in records if w <= r.t < w + window_s]
            out["windows"].append({"from_s": w, "sent": len(rs),
                                   "slo_attainment": round(sum(meets(r, slo) for r in rs) / len(rs), 3) if rs else None,
                                   "failed": sum(not r.ok for r in rs),
                                   "ttft_p95_s": pct([r.ttft_s for r in rs if r.ok], .95),
                                   "tpot_p95_s": pct([r.tpot_s for r in rs if r.ok], .95)})
            w += window_s
    return out


def records_json(records: Sequence[Record]) -> List[Dict]:
    return [asdict(r) for r in records]


def engine_executor(load_timeout_s: float = 240):
    """Triton client, model.json store and executor for the Docker engine harness."""
    import sys

    sys.path.insert(0, os.path.join(ROOT, "mcp_agent"))
    from autonomic.config import ModelJsonStore
    from autonomic.executor import Executor, ExecutorSettings
    from autonomic.triton import TritonClient

    k = keys()
    client = TritonClient(HTTP, "finance-qwen", admin_key=k["ADMIN_KEY"], infer_key=k["INFER_KEY"],
                          metrics_url="http://localhost:18002/metrics")
    store = ModelJsonStore(os.path.join(ENGINE, "repo", "finance-qwen", "1", "model.json"))
    return client, store, Executor(client, store, ExecutorSettings(load_timeout_s=load_timeout_s))


async def ensure_config(cfg, reason: str):
    """Put the engine at `cfg` (verified reload only if it differs) and return (client, store, executor)."""
    from autonomic.config import EngineConfig

    client, store, ex = engine_executor()
    if EngineConfig.from_doc(store.read()) != cfg or not await client.model_ready():
        res = await ex.apply(cfg, reason=reason)
        if not res.success:
            raise RuntimeError(f"could not set {cfg}: {res.to_dict()['message']}")
    assert await ex.bootstrap()
    return client, store, ex


async def wait_idle(timeout_s: float = 600.0, metrics_url: str = "http://localhost:18003/metrics") -> float:
    """Wait until the engine has nothing running or waiting, so an earlier backlog never leaks into a run."""
    import sys

    sys.path.insert(0, os.path.join(ROOT, "mcp_agent"))
    from autonomic.monitor import parse_engine_metrics

    t0 = time.monotonic()
    async with httpx.AsyncClient(timeout=3) as http:
        while time.monotonic() - t0 < timeout_s:
            try:
                snap = parse_engine_metrics((await http.get(metrics_url)).text, 0)
                if not (snap.running or 0) and not (snap.waiting or 0):
                    return round(time.monotonic() - t0, 1)
            except httpx.HTTPError:
                pass
            await asyncio.sleep(2)
    raise RuntimeError("engine did not drain")
