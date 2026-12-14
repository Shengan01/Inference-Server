"""The autonomic loop (MAPE): monitor, analyse (heal or ask the policy), plan (guardrails), execute.

One iteration (`tick`):
1. Skip if the executor is busy (a change requested through the API is in progress).
2. Observe: Triton liveness, model readiness and state, a real generate probe, engine signals, GPU memory.
3. Heal first, the policy only on a serving model:
   - Triton not live: wait (the kubelet restarts the container); never act on a dead server.
   - Model not ready and not loading or unloading: restore the last known good config. If it no longer
     fits next to other GPU processes, restore it with the largest gpu_memory_utilization that fits
     within the bounds; if nothing fits, wait.
   - Model ready but the probe fails N times in a row while the engine completes no requests: the engine
     is dead behind a "ready" flag; replace it with the last known good config.
   - Otherwise ask the policy; its proposal passes the guardrails, then the executor applies it.
4. Log the decision (one JSON line per tick, including holds) with its inputs, proposal, verdict,
   action and outcome, and count it for /metrics.
Healing goes through `Guardrails.check_heal` (kill switch, dry-run, heal budget).
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import time
from collections import Counter, deque
from dataclasses import asdict
from typing import Any, Deque, Dict, Optional

from .config import EngineConfig, ModelJsonStore
from .executor import ApplyResult, Executor, check_memory
from .guardrails import Guardrails
from .monitor import Observation
from .policy import Policy

logger = logging.getLogger(__name__)

SIGNALS = ("ttft_p95_s", "tpot_p95_s", "request_rate_rps", "requests_running", "requests_waiting", "kv_cache_usage")


def _outcome(res: ApplyResult) -> str:
    if res.success:
        return "success"
    if res.rolled_back:
        return "rolled_back" if res.rollback_ok else "rollback_failed"
    return "refused" if res.stage in ("validate", "read", "memory_check") else "failed"


class DecisionLog:
    """JSON lines on disk (rotated at max_bytes, one backup), the last `keep` in memory, counters for /metrics."""

    def __init__(self, path: Optional[str], keep: int = 500, max_bytes: int = 20 * 1024**2):
        self.path = path
        self.max_bytes = max_bytes
        self.recent: Deque[Dict[str, Any]] = deque(maxlen=keep)
        self.counts: Counter = Counter()
        self.last_downtime_s: Optional[float] = None

    def write(self, record: Dict[str, Any]) -> None:
        self.recent.append(record)
        self.counts[(record.get("policy", ""), record.get("action", ""), record.get("outcome", ""))] += 1
        result = record.get("result") or {}
        if result.get("downtime_s") is not None:
            self.last_downtime_s = result["downtime_s"]
        if not self.path:
            return
        try:
            if os.path.exists(self.path) and os.path.getsize(self.path) > self.max_bytes:
                os.replace(self.path, self.path + ".1")
            with open(self.path, "a") as f:
                f.write(json.dumps(record, default=str) + "\n")
        except OSError as e:
            logger.error(f"decision log write failed: {e}")

    def prometheus_text(self) -> str:
        lines = ["# HELP autonomic_decisions_total Loop decisions by policy, action and outcome.",
                 "# TYPE autonomic_decisions_total counter"]
        for (policy, action, outcome), n in sorted(self.counts.items()):
            lines.append(f'autonomic_decisions_total{{policy="{policy}",action="{action}",outcome="{outcome}"}} {n}')
        if self.last_downtime_s is not None:
            lines += ["# HELP autonomic_last_reload_downtime_seconds Downtime of the last verified change or heal.",
                      "# TYPE autonomic_last_reload_downtime_seconds gauge",
                      f"autonomic_last_reload_downtime_seconds {self.last_downtime_s}"]
        return "\n".join(lines) + "\n"


class Controller:
    def __init__(self, monitor, executor: Executor, store: ModelJsonStore, policy: Policy, guardrails: Guardrails,
                 log: DecisionLog, interval_s: float = 10.0, probe_failures_to_heal: int = 2,
                 stuck_after_s: float = 90.0, clock=time.monotonic):
        self.monitor = monitor
        self.executor = executor
        self.store = store
        self.policy = policy
        self.guardrails = guardrails
        self.log = log
        self.interval_s = interval_s
        self.probe_failures_to_heal = probe_failures_to_heal
        self.stuck_after_s = stuck_after_s
        self._transition_since: Optional[float] = None
        self.clock = clock
        self.probe_failures = 0
        self.ticks = 0
        self.last: Optional[Dict[str, Any]] = None

    # ---------- loop ----------

    async def run(self) -> None:
        logger.info(f"autonomic loop started: policy={self.policy.name} mode={self.guardrails.settings.mode} "
                    f"interval={self.interval_s}s")
        loop = asyncio.get_running_loop()
        while True:
            started = loop.time()
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - the loop must survive any single failure
                logger.exception("autonomic tick failed")
            # A fixed cadence: under overload the probe waits behind the queue and a tick can take ~10 s,
            # which used to stretch the decision interval to ~20 s exactly when decisions matter.
            await asyncio.sleep(max(0.0, self.interval_s - (loop.time() - started)))

    def note_external_reload(self) -> None:
        """A change made through the API also starts the cooldown and counts against the budget."""
        self.guardrails.record_reload(self.clock())

    async def tick(self) -> Dict[str, Any]:
        self.ticks += 1
        now = self.clock()
        rec: Dict[str, Any] = {"ts": time.time(), "tick": self.ticks, "policy": self.policy.name,
                               "mode": self.guardrails.settings.mode, "proposal": None, "verdict": None,
                               "action": "none", "outcome": "none", "result": None}
        if self.executor.lock.locked():
            rec.update(state="busy", reason="a change is in progress; not observing or acting")
            return self._finish(rec, now)

        obs = await self.monitor.observe()
        rec["inputs"] = obs.to_dict()
        try:
            current = EngineConfig.from_doc(self.store.read())
            rec["current"] = asdict(current)
        except Exception as e:  # noqa: BLE001
            current = None
            rec["current"] = None
            rec["current_error"] = str(e)

        if not obs.live:
            self.probe_failures = 0
            self._transition_since = None
            rec.update(state="triton_down", reason="Triton is not live: the kubelet restarts it; not acting")
        elif not obs.model_ready:
            self.probe_failures = 0
            stuck_for = self._stuck_for(obs.model_state, now)
            if stuck_for is None:
                rec.update(state="transitioning", reason=f"model is {obs.model_state}; waiting")
            else:
                rec["state"] = "model_not_ready"
                why = f"model not ready (state {obs.model_state}" + (f" for {stuck_for:.0f} s)" if stuck_for else ")")
                await self._heal(rec, obs, current, why, now)
        elif obs.probe_ok is False and not obs.request_rate_rps:
            self.probe_failures += 1
            rec["state"] = "probe_failing"
            why = (f"probe generate failed {self.probe_failures}/{self.probe_failures_to_heal} "
                   f"with no completed requests in the window: {obs.probe_error}")
            if self.probe_failures >= self.probe_failures_to_heal:
                self.probe_failures = 0
                await self._heal(rec, obs, current, why, now)
            else:
                rec["reason"] = why
        else:
            if obs.probe_ok:
                self.probe_failures = 0
            self._transition_since = None
            rec["state"] = "serving"
            if current is None:
                rec["reason"] = "cannot read the running config; no policy decision"
            else:
                await self._decide(rec, obs, current, now)
        return self._finish(rec, now)

    def _stuck_for(self, state: Optional[str], now: float) -> Optional[float]:
        """None while a load or unload may still finish; otherwise how long it has been stuck (0: not transitioning).

        A dead Python stub leaves the model UNLOADING forever on Triton 24.06, so a transition is only waited
        for up to stuck_after_s (UNLOADING) or the executor's load timeout (LOADING).
        """
        if state not in ("LOADING", "UNLOADING"):
            self._transition_since = None
            return 0.0
        if self._transition_since is None:
            self._transition_since = now
        limit = self.executor.settings.load_timeout_s if state == "LOADING" else self.stuck_after_s
        elapsed = now - self._transition_since
        return elapsed if elapsed >= limit else None

    def _finish(self, rec: Dict[str, Any], now: float) -> Dict[str, Any]:
        rec["reloads_last_hour"] = self.guardrails.reloads_last_hour(now)
        self.last = rec
        self.log.write(rec)
        if rec["action"] != "none" or (rec.get("verdict") or {}).get("action") in ("reject", "dry-run"):
            logger.info(f"autonomic: {rec['state']} -> {rec['action']} {rec['outcome']}: {rec.get('reason')}")
        return rec

    # ---------- policy path ----------

    async def _decide(self, rec: Dict[str, Any], obs: Observation, current: EngineConfig, now: float) -> None:
        signals = {k: getattr(obs, k) for k in SIGNALS}
        proposal = self.policy.decide(signals, current)
        rec["proposal"] = {"config": asdict(proposal.config) if proposal.config else None, "reason": proposal.reason}
        verdict = self.guardrails.check(proposal, current, now)
        rec["verdict"] = {"action": verdict.action, "reason": verdict.reason,
                          "config": asdict(verdict.config) if verdict.config else None}
        rec["reason"] = proposal.reason
        if verdict.action != "execute":
            return
        self.guardrails.record_reload(now)  # a failed change also costs a reload
        res = await self.executor.apply(verdict.config, reason=f"{self.policy.name}: {proposal.reason}")
        rec.update(action="apply", outcome=_outcome(res), result=res.to_dict())

    # ---------- healing ----------

    async def _heal(self, rec: Dict[str, Any], obs: Observation, current: Optional[EngineConfig], why: str,
                    now: float) -> None:
        plan, cfg, detail = self._heal_plan(obs, current)
        rec["reason"] = f"{why}; {detail}"
        if plan == "none":
            return
        verdict = self.guardrails.check_heal(now)
        rec["verdict"] = {"action": verdict.action, "reason": verdict.reason,
                          "config": asdict(cfg) if cfg else None}
        if verdict.action != "execute":
            return
        self.guardrails.record_heal(now)
        if plan == "restore":
            res = await self.executor.restore_lkg(reason=rec["reason"])
        else:
            res = await self.executor.apply(cfg, reason=rec["reason"])
        rec.update(action="heal", outcome=_outcome(res), result=res.to_dict())

    def _heal_plan(self, obs: Observation, current: Optional[EngineConfig]):
        """Restore the LKG as it is, or with less memory when it no longer fits, or nothing."""
        doc = self.store.read_lkg() or self.store.read()
        lkg = EngineConfig.from_doc(doc)
        if obs.gpu_used_bytes is None or not obs.gpu_total_bytes:
            return "restore", lkg, "restoring the last known good config (no GPU memory data to check)"
        total = obs.gpu_total_bytes
        engine = int(current.gpu_memory_utilization * total) if (obs.model_ready and current) else 0
        others = max(0, obs.gpu_used_bytes - engine)
        max_len = int(doc.get("max_model_len", 2048))
        settings = self.executor.settings
        ok, detail = check_memory(lkg.gpu_memory_utilization, others, total, max_len, settings)
        if ok:
            return "restore", lkg, f"restoring the last known good config {lkg} ({detail})"
        lo = self.guardrails.settings.util_bounds[0]
        fit = math.floor(((total * (1 - settings.physical_headroom) - others) / total) * 100) / 100
        if fit >= lo and check_memory(fit, others, total, max_len, settings)[0]:
            cfg = EngineConfig(lkg.max_num_seqs, fit)
            return "apply", cfg, (f"last known good {lkg} does not fit ({detail}); restoring it with "
                                  f"gpu_memory_utilization {fit}")
        return "none", None, (f"last known good {lkg} does not fit ({detail}) and no utilisation >= {lo} fits; "
                              "waiting for GPU memory")
