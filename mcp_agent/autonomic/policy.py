"""Policies propose engine configs; they never act. Guardrails and the executor sit outside them.

Every policy implements `decide(signals, current) -> Proposal`. `signals` is the monitor's view
(p95 TTFT and TPOT over the window, running and waiting requests, KV usage, request rate); values may be
None when data is missing. A proposal with config None means "no change".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Protocol

from .config import EngineConfig


@dataclass(frozen=True)
class SLO:
    ttft_p95_s: float = 1.0
    tpot_p95_s: float = 0.05


@dataclass(frozen=True)
class Proposal:
    config: Optional[EngineConfig]
    reason: str


class Policy(Protocol):
    name: str

    def decide(self, signals: Mapping[str, Optional[float]], current: EngineConfig) -> Proposal: ...


class RulesPolicy:
    """Hand-written rules, each tied to a cause the signals can show.

    - TTFT over the SLO with requests waiting while the engine runs at its cap: the cap causes the
      queue, so raise max_num_seqs.
    - The same, but with the KV cache nearly full: memory causes the queue, so raise
      gpu_memory_utilization instead.
    - TTFT over the SLO with nothing waiting: the cap is not the cause, so changing it would only cost a
      reload. Hold.
    - TPOT over the SLO with TTFT well inside it: the batch is too large, so lower max_num_seqs.
    - Both over the SLO: no setting of these knobs fixes both, so hold (and say so).
    It never scales down on low load alone: a smaller cap does not make anything faster then, and every
    change costs a reload.
    """

    name = "rules"

    def __init__(self, slo: SLO, at_cap: float = 0.9, kv_full: float = 0.9, ttft_headroom: float = 0.5):
        self.slo = slo
        self.at_cap = at_cap
        self.kv_full = kv_full
        self.ttft_headroom = ttft_headroom

    def decide(self, signals: Mapping[str, Optional[float]], current: EngineConfig) -> Proposal:
        ttft, tpot = signals.get("ttft_p95_s"), signals.get("tpot_p95_s")
        running, waiting = signals.get("requests_running"), signals.get("requests_waiting")
        kv = signals.get("kv_cache_usage")
        if ttft is None or tpot is None:
            return Proposal(None, "no latency data in the window (idle or missing): no action on missing data")
        ttft_bad, tpot_bad = ttft > self.slo.ttft_p95_s, tpot > self.slo.tpot_p95_s
        if ttft_bad and tpot_bad:
            return Proposal(None, f"TTFT {ttft:.3f} s and TPOT {tpot * 1000:.0f} ms both over SLO: "
                                  "these knobs cannot fix both; holding")
        if ttft_bad:
            if not waiting:
                return Proposal(None, f"TTFT {ttft:.3f} s over SLO but nothing waits: the cap is not the cause")
            if kv is not None and kv >= self.kv_full:
                return Proposal(EngineConfig(current.max_num_seqs, round(current.gpu_memory_utilization + 0.1, 2)),
                                f"TTFT {ttft:.3f} s over SLO, {waiting:.0f} waiting, KV {kv:.0%} full: more KV memory")
            if running is not None and running >= self.at_cap * current.max_num_seqs:
                return Proposal(EngineConfig(current.max_num_seqs * 2, current.gpu_memory_utilization),
                                f"TTFT {ttft:.3f} s over SLO, {waiting:.0f} waiting at the cap "
                                f"({running:.0f}/{current.max_num_seqs}): raise the cap")
            return Proposal(None, f"TTFT {ttft:.3f} s over SLO, {waiting:.0f} waiting below the cap: holding")
        if tpot_bad:
            if ttft <= self.ttft_headroom * self.slo.ttft_p95_s:
                return Proposal(EngineConfig(max(1, current.max_num_seqs // 2), current.gpu_memory_utilization),
                                f"TPOT {tpot * 1000:.0f} ms over SLO with TTFT {ttft:.3f} s inside it: smaller batch")
            return Proposal(None, f"TPOT {tpot * 1000:.0f} ms over SLO but TTFT {ttft:.3f} s has no headroom: holding")
        return Proposal(None, f"within SLO (TTFT {ttft:.3f} s, TPOT {tpot * 1000:.0f} ms)")
