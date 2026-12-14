"""Mailbox policy for an agent outside the loop (the LLM over MCP): proposals pass the same guardrails."""

from autonomic.config import EngineConfig
from autonomic.external import ExternalProposalPolicy
from autonomic.guardrails import Guardrails, GuardrailSettings
from autonomic.policy import Proposal

CUR = EngineConfig(32, 0.4)


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


def test_holds_until_a_proposal_arrives_then_returns_it_while_fresh():
    clk = Clock()
    p = ExternalProposalPolicy(max_age_s=25, clock=clk, name="llm")
    assert p.decide({}, CUR).config is None
    p.submit(EngineConfig(64, 0.4), "queue at the cap", source="llm-agent")
    clk.t = 10
    prop = p.decide({}, CUR)
    assert prop.config == EngineConfig(64, 0.4) and "llm-agent" in prop.reason and "queue at the cap" in prop.reason
    clk.t = 30
    assert p.decide({}, CUR).config is None  # stale: the agent stopped deciding, so hold


def test_a_hold_proposal_replaces_a_change():
    p = ExternalProposalPolicy(clock=Clock())
    p.submit(EngineConfig(64, 0.4), "up")
    p.submit(None, "within SLO")
    assert p.decide({}, CUR).config is None


def test_a_proposal_equal_to_the_running_config_is_a_hold():
    p = ExternalProposalPolicy(clock=Clock())
    p.submit(CUR, "same")
    assert p.decide({}, CUR).config is None


def test_guardrails_still_apply_to_external_proposals():
    clk = Clock()
    p = ExternalProposalPolicy(clock=clk)
    g = Guardrails(GuardrailSettings(mode="on"))
    p.submit(EngineConfig(4096, 0.4), "huge")
    verdicts = []
    for i in range(3):
        clk.t = 10.0 * i
        verdicts.append(g.check(p.decide({}, CUR), CUR, clk.t))
    assert [v.action for v in verdicts] == ["wait", "wait", "execute"]
    assert verdicts[-1].config == EngineConfig(64, 0.4)  # clamped to one x2 step


def test_last_submission_is_reported():
    p = ExternalProposalPolicy(clock=Clock())
    p.submit(EngineConfig(16, 0.4), "down", source="a")
    assert p.last_submission["config"] == {"max_num_seqs": 16, "gpu_memory_utilization": 0.4}
    assert isinstance(p.decide({}, CUR), Proposal)


def test_a_proposal_made_for_another_config_is_not_applied():
    """The LLM proposes 8 -> 16; before the loop acts, the engine is reloaded to 32 (an operator, a heal).
    The stored target 16 would now be a step down: the proposal no longer applies, so hold."""
    clk = Clock()
    p = ExternalProposalPolicy(max_age_s=25, clock=clk)
    p.submit(EngineConfig(16, 0.4), "queue at the cap", source="llm-agent", based_on=EngineConfig(8, 0.4))
    assert p.decide({}, EngineConfig(8, 0.4)).config == EngineConfig(16, 0.4)
    prop = p.decide({}, EngineConfig(32, 0.4))
    assert prop.config is None and "made for" in prop.reason
