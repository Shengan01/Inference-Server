"""Rules policy and the guardrails that every policy's proposals pass through."""

import pytest

from autonomic.config import EngineConfig
from autonomic.guardrails import Guardrails, GuardrailSettings
from autonomic.policy import SLO, Proposal, RulesPolicy

SLO_ = SLO(ttft_p95_s=1.0, tpot_p95_s=0.05)
CUR = EngineConfig(32, 0.4)


def obs(**kw):
    base = dict(ttft_p95_s=0.2, tpot_p95_s=0.02, requests_running=10.0, requests_waiting=0.0,
                kv_cache_usage=0.1, request_rate_rps=5.0)
    base.update(kw)
    return base


# ---------- rules policy ----------

@pytest.mark.parametrize("signals,expected,why", [
    (obs(), None, "within SLO"),
    (obs(ttft_p95_s=None, tpot_p95_s=None), None, "no latency data: never act on missing data"),
    (obs(ttft_p95_s=2.0, requests_waiting=20, requests_running=32), EngineConfig(64, 0.4), "queue at the cap"),
    (obs(ttft_p95_s=2.0, requests_waiting=0, requests_running=12), None, "slow but no queue: more seqs won't help"),
    (obs(ttft_p95_s=2.0, requests_waiting=20, requests_running=32, kv_cache_usage=0.95), EngineConfig(32, 0.5),
     "queue because KV is full: more memory, not more seqs"),
    (obs(tpot_p95_s=0.1, requests_running=32), EngineConfig(16, 0.4), "batch too large, TTFT has headroom"),
    (obs(tpot_p95_s=0.1, ttft_p95_s=0.8, requests_running=32), None, "TPOT breach but TTFT has no headroom"),
    (obs(ttft_p95_s=2.0, tpot_p95_s=0.1, requests_waiting=5, requests_running=32), None, "both breached: hold"),
])
def test_rules(signals, expected, why):
    p = RulesPolicy(SLO_).decide(signals, CUR)
    assert p.config == expected, why
    assert p.reason


# ---------- guardrails ----------

def S(**kw):
    kw.setdefault("mode", "on")  # the code's default is dry-run; these tests exercise execution
    return GuardrailSettings(**kw)


def test_default_mode_is_dry_run():
    assert GuardrailSettings().mode == "dry-run"


def g(**kw):
    s = S(hysteresis_up=3, hysteresis_down=5, cooldown_s=120, max_reloads_per_hour=6, **kw)
    return Guardrails(s)


def up(seqs=64, util=0.4):
    return Proposal(EngineConfig(seqs, util), "test")


def test_noop_proposal_passes_without_action():
    v = g().check(Proposal(None, "ok"), CUR, now=0)
    assert v.action == "none"


def test_hysteresis_needs_consecutive_proposals():
    gr = g()
    assert gr.check(up(), CUR, now=0).action == "wait"
    assert gr.check(up(), CUR, now=10).action == "wait"
    assert gr.check(up(), CUR, now=20).action == "execute"


def test_hysteresis_resets_on_a_different_proposal():
    gr = g()
    gr.check(up(), CUR, now=0)
    gr.check(up(), CUR, now=10)
    gr.check(Proposal(None, "ok"), CUR, now=20)
    assert gr.check(up(), CUR, now=30).action == "wait"


def test_scale_down_needs_more_evidence():
    gr = g()
    down = Proposal(EngineConfig(16, 0.4), "test")
    assert [gr.check(down, CUR, now=t).action for t in range(5)] == ["wait"] * 4 + ["execute"]


def test_step_is_bounded_and_clamped_to_policy_bounds():
    gr = Guardrails(S(hysteresis_up=1))
    v = gr.check(up(seqs=1000, util=0.9), CUR, now=0)
    assert v.config == EngineConfig(64, 0.5)  # x2 at most, util +0.1 at most
    v = Guardrails(S(hysteresis_up=1)).check(up(seqs=1000), EngineConfig(400, 0.4), now=0)
    assert v.config.max_num_seqs == 512  # policy upper bound
    v = Guardrails(S(hysteresis_down=1)).check(Proposal(EngineConfig(1, 0.4), "t"),
                                                               EngineConfig(10, 0.4), now=0)
    assert v.config.max_num_seqs == 8  # policy lower bound


def test_clamped_to_current_is_rejected():
    gr = Guardrails(S(hysteresis_up=1))
    v = gr.check(up(seqs=1000), EngineConfig(512, 0.4), now=0)
    assert v.action == "reject" and "bound" in v.reason


def test_cooldown_after_any_reload():
    gr = Guardrails(S(hysteresis_up=1, cooldown_s=120))
    gr.record_reload(now=100)
    assert gr.check(up(), CUR, now=150).action == "reject"
    assert gr.check(up(), CUR, now=221).action == "execute"


def test_reload_budget_per_hour():
    gr = Guardrails(S(hysteresis_up=1, cooldown_s=0, max_reloads_per_hour=2))
    gr.record_reload(now=0)
    gr.record_reload(now=10)
    v = gr.check(up(), CUR, now=20)
    assert v.action == "reject" and "per hour" in v.reason
    assert gr.check(up(), CUR, now=3601).action == "execute"


def test_dry_run_decides_but_does_not_execute():
    gr = Guardrails(S(hysteresis_up=1, mode="dry-run"))
    v = gr.check(up(), CUR, now=0)
    assert v.action == "dry-run" and v.config == EngineConfig(64, 0.4)


def test_kill_switch_blocks_everything_including_healing():
    gr = Guardrails(S(hysteresis_up=1, mode="off"))
    assert gr.check(up(), CUR, now=0).action == "reject"
    assert gr.check_heal(now=0).action == "reject"


def test_healing_skips_hysteresis_and_cooldown_but_has_its_own_budget():
    gr = Guardrails(S(cooldown_s=120, max_heals_per_window=2, heal_window_s=600))
    gr.record_reload(now=0)
    assert gr.check_heal(now=1).action == "execute"
    gr.record_heal(now=1)
    gr.record_heal(now=2)
    v = gr.check_heal(now=3)
    assert v.action == "reject" and "heal" in v.reason
    assert gr.check_heal(now=700).action == "execute"


def test_dry_run_heal():
    assert Guardrails(S(mode="dry-run")).check_heal(now=0).action == "dry-run"
