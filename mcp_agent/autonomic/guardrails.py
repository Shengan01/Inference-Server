"""Guardrails: enforced between any policy and the executor, so no policy can bypass them.

A policy's proposal is clamped to the policy bounds and a bounded step, must repeat for several
consecutive decisions (hysteresis; more for scaling down), and is refused during the cooldown after any
reload or when the hourly reload budget is spent. Healing (bringing a dead or unloaded model back) skips
hysteresis and cooldown, because waiting does not restore service, but has its own budget so that a model
that keeps failing does not cause a reload loop. Mode "off" is the kill switch (nothing executes, healing
included; monitoring and logging continue); "dry-run" decides and logs but does not execute.
"""

from __future__ import annotations

import os
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Optional, Tuple

from .config import EngineConfig
from .policy import Proposal

MODES = ("on", "dry-run", "off")


@dataclass
class GuardrailSettings:
    mode: str = "dry-run"
    seqs_bounds: Tuple[int, int] = (8, 512)
    util_bounds: Tuple[float, float] = (0.30, 0.70)
    max_seqs_factor: float = 2.0
    max_util_step: float = 0.1
    hysteresis_up: int = 3
    hysteresis_down: int = 5
    cooldown_s: float = 120.0
    max_reloads_per_hour: int = 6
    max_heals_per_window: int = 3
    heal_window_s: float = 600.0

    @classmethod
    def from_env(cls) -> "GuardrailSettings":
        s = cls()
        env = os.getenv
        s.mode = env("AUTONOMIC_MODE", s.mode)
        if s.mode not in MODES:
            raise ValueError(f"AUTONOMIC_MODE must be one of {MODES}, got {s.mode!r}")
        for name, cast in (("cooldown_s", float), ("max_reloads_per_hour", int), ("hysteresis_up", int),
                           ("hysteresis_down", int), ("max_heals_per_window", int), ("heal_window_s", float)):
            value = env(f"AUTONOMIC_{name.upper()}")
            if value:
                setattr(s, name, cast(value))
        if env("AUTONOMIC_SEQS_BOUNDS"):
            lo, hi = env("AUTONOMIC_SEQS_BOUNDS").split(",")
            s.seqs_bounds = (int(lo), int(hi))
        if env("AUTONOMIC_UTIL_BOUNDS"):
            lo, hi = env("AUTONOMIC_UTIL_BOUNDS").split(",")
            s.util_bounds = (float(lo), float(hi))
        return s


@dataclass(frozen=True)
class Verdict:
    action: str  # none | wait | reject | dry-run | execute
    reason: str
    config: Optional[EngineConfig] = None


@dataclass
class Guardrails:
    settings: GuardrailSettings = field(default_factory=GuardrailSettings)
    _streak_key: Optional[Tuple] = None
    _streak: int = 0
    _reloads: Deque[float] = field(default_factory=deque)
    _heals: Deque[float] = field(default_factory=deque)

    # ---------- policy proposals ----------

    def clamp(self, target: EngineConfig, current: EngineConfig) -> EngineConfig:
        s = self.settings
        lo = max(s.seqs_bounds[0], int(current.max_num_seqs / s.max_seqs_factor))
        hi = min(s.seqs_bounds[1], int(current.max_num_seqs * s.max_seqs_factor))
        seqs = min(max(target.max_num_seqs, lo), hi)
        ulo = max(s.util_bounds[0], current.gpu_memory_utilization - s.max_util_step)
        uhi = min(s.util_bounds[1], current.gpu_memory_utilization + s.max_util_step)
        util = round(min(max(target.gpu_memory_utilization, ulo), uhi), 2)
        return EngineConfig(seqs, util)

    def check(self, proposal: Proposal, current: EngineConfig, now: float) -> Verdict:
        s = self.settings
        if proposal.config is None or proposal.config == current:
            self._streak_key, self._streak = None, 0
            return Verdict("none", proposal.reason)
        cfg = self.clamp(proposal.config, current)
        if cfg == current:
            self._streak_key, self._streak = None, 0
            return Verdict("reject", f"proposal {proposal.config} is outside the policy bounds "
                                     f"(seqs {s.seqs_bounds}, util {s.util_bounds}) from {current}")
        down = cfg.max_num_seqs <= current.max_num_seqs and cfg.gpu_memory_utilization <= current.gpu_memory_utilization
        key = (cfg, current)
        self._streak = self._streak + 1 if key == self._streak_key else 1
        self._streak_key = key
        need = s.hysteresis_down if down else s.hysteresis_up
        if self._streak < need:
            return Verdict("wait", f"hysteresis: {self._streak}/{need} consecutive proposals for {cfg}", cfg)
        if s.mode == "off":
            return Verdict("reject", "kill switch: autonomic execution is off", cfg)
        last = self._reloads[-1] if self._reloads else None
        if last is not None and now - last < s.cooldown_s:
            return Verdict("reject", f"cooldown: last reload {now - last:.0f} s ago (< {s.cooldown_s:.0f} s)", cfg)
        self._expire(self._reloads, now, 3600.0)
        if len(self._reloads) >= s.max_reloads_per_hour:
            return Verdict("reject", f"reload budget: {len(self._reloads)} reloads in the last hour "
                                     f"(max {s.max_reloads_per_hour} per hour)", cfg)
        if s.mode == "dry-run":
            return Verdict("dry-run", "dry-run: would apply", cfg)
        self._streak_key, self._streak = None, 0
        return Verdict("execute", "allowed", cfg)

    # ---------- healing ----------

    def check_heal(self, now: float) -> Verdict:
        s = self.settings
        if s.mode == "off":
            return Verdict("reject", "kill switch: autonomic execution is off (healing included)")
        self._expire(self._heals, now, s.heal_window_s)
        if len(self._heals) >= s.max_heals_per_window:
            return Verdict("reject", f"heal budget: {len(self._heals)} heal attempts in the last "
                                     f"{s.heal_window_s:.0f} s; needs a human")
        if s.mode == "dry-run":
            return Verdict("dry-run", "dry-run: would heal")
        return Verdict("execute", "allowed")

    # ---------- bookkeeping ----------

    def record_reload(self, now: float) -> None:
        self._reloads.append(now)

    def record_heal(self, now: float) -> None:
        self._heals.append(now)
        self._reloads.append(now)

    def reloads_last_hour(self, now: float) -> int:
        self._expire(self._reloads, now, 3600.0)
        return len(self._reloads)

    @staticmethod
    def _expire(q: Deque[float], now: float, window: float) -> None:
        while q and q[0] <= now - window:
            q.popleft()
