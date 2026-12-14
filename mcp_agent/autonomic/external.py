"""Policy fed from outside the loop: an agent (the LLM policy, over MCP) submits proposals into a mailbox.

The controller still ticks on its own clock and passes whatever the mailbox holds through the same
guardrails (bounds, step size, hysteresis, cooldown, reload budget, mode) and the same executor. A proposal
stays valid until it is replaced or older than `max_age_s`; after that the policy holds, so an agent that
stops deciding (crashed, slow model) leaves the engine where it is.
"""

from __future__ import annotations

import time
from dataclasses import asdict
from typing import Mapping, Optional

from .config import EngineConfig
from .policy import Proposal


class ExternalProposalPolicy:
    def __init__(self, max_age_s: float = 25.0, clock=time.monotonic, name: str = "llm"):
        self.max_age_s = max_age_s
        self.clock = clock
        self.name = name
        self._config: Optional[EngineConfig] = None
        self._reason = ""
        self._source = ""
        self._at: Optional[float] = None
        self._based_on: Optional[EngineConfig] = None

    def submit(self, config: Optional[EngineConfig], reason: str, source: str = "external",
               based_on: Optional[EngineConfig] = None) -> None:
        """`based_on`: the config the proposal was computed from. If the engine has changed since (another
        reload, a heal), the absolute target may now be a step the wrong way, so the proposal is dropped."""
        self._config, self._reason, self._source, self._at = config, reason, source, self.clock()
        self._based_on = based_on

    @property
    def last_submission(self) -> Optional[dict]:
        if self._at is None:
            return None
        return {"config": asdict(self._config) if self._config else None, "reason": self._reason,
                "source": self._source, "age_s": round(self.clock() - self._at, 1)}

    def decide(self, signals: Mapping[str, Optional[float]], current: EngineConfig) -> Proposal:
        if self._at is None:
            return Proposal(None, f"{self.name}: no proposal received yet: hold")
        age = self.clock() - self._at
        if age > self.max_age_s:
            return Proposal(None, f"{self.name}: last proposal is {age:.0f} s old (limit {self.max_age_s:.0f} s): hold")
        if self._based_on is not None and self._based_on != current:
            return Proposal(None, f"{self.name}: last proposal was made for {self._based_on}, the engine now runs "
                                  f"{current}: hold until the agent decides again")
        if self._config is None or self._config == current:
            return Proposal(None, f"{self.name} ({self._source}, {age:.0f} s ago): hold: {self._reason}")
        return Proposal(self._config, f"{self.name} ({self._source}, {age:.0f} s ago): {self._reason}")
