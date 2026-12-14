"""Controller: one loop iteration observes, heals or decides, passes guardrails, acts, and logs.

Healing runs against FakeTriton through the real Monitor and Executor; SLO decisions use scripted
observations so each rule can be driven exactly.
"""

import json

import pytest

from autonomic.config import EngineConfig, ModelJsonStore
from autonomic.controller import Controller, DecisionLog
from autonomic.executor import Executor, ExecutorSettings
from autonomic.guardrails import Guardrails, GuardrailSettings
from autonomic.monitor import Monitor, Observation
from autonomic.policy import SLO, RulesPolicy
from autonomic.triton import TritonClient
from fake_triton import ADMIN_KEY, INFER_KEY, MODEL, TOTAL, FakeTriton

GiB = 1024**3
FAST = ExecutorSettings(load_timeout_s=0.5, unload_timeout_s=0.5, ready_poll_s=0.01, gpu_release_timeout_s=0.1,
                        verify_timeout_s=0.5, drain_timeout_s=1.0, engine_overhead_bytes=int(0.5 * GiB))


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


@pytest.fixture
def env(tmp_path):
    version_dir = tmp_path / MODEL / "1"
    version_dir.mkdir(parents=True)
    path = version_dir / "model.json"
    path.write_text(json.dumps({"model": "/m", "max_model_len": 1024, "max_num_seqs": 32,
                                "gpu_memory_utilization": 0.4}))
    fake = FakeTriton(str(path)).start_loaded()
    client = TritonClient("http://triton:8000", MODEL, admin_key=ADMIN_KEY, infer_key=INFER_KEY,
                          metrics_url="http://triton:8002/metrics", transport=fake.transport())
    store = ModelJsonStore(str(path))
    ex = Executor(client, store, FAST)
    clock = Clock()
    log = DecisionLog(str(tmp_path / "decisions.jsonl"))

    def make(mode="on", monitor=None, stuck_after_s=90.0, **gs):
        gs.setdefault("cooldown_s", 120)
        mon = monitor or Monitor(client, None, probe_every_s=0, clock=clock)
        return Controller(mon, ex, store, RulesPolicy(SLO()), Guardrails(GuardrailSettings(mode=mode, **gs)), log,
                          probe_failures_to_heal=2, stuck_after_s=stuck_after_s, clock=clock)

    return fake, store, ex, clock, log, make


async def test_healthy_engine_is_left_alone_and_the_decision_logged(env):
    fake, store, ex, clock, log, make = env
    ctl = make()
    rec = await ctl.tick()
    assert rec["action"] == "none" and rec["state"] == "serving"
    assert fake.load_count == 0
    line = json.loads(open(log.path).read().splitlines()[-1])
    assert line["inputs"]["model_ready"] is True and line["policy"] == "rules"


async def test_externally_unloaded_model_is_restored_and_verified(env):
    fake, store, ex, clock, log, make = env
    await ex.bootstrap()
    fake.loaded = None  # someone unloaded it
    rec = await make().tick()
    assert rec["state"] == "model_not_ready" and rec["action"] == "heal"
    assert rec["outcome"] == "success" and rec["result"]["success"]
    assert EngineConfig.from_doc(fake.loaded) == EngineConfig(32, 0.4)


async def test_dead_engine_needs_repeated_probe_failures_before_healing(env):
    fake, store, ex, clock, log, make = env
    await ex.bootstrap()
    ctl = make()
    fake.generate_fails = True
    r1 = await ctl.tick()
    assert r1["action"] == "none" and "1/2" in r1["reason"]
    fake_loads = fake.load_count
    r2 = await ctl.tick()
    assert r2["action"] == "heal" and fake.load_count == fake_loads + 1
    # the fake still fails generate, so the heal cannot be verified: reported as failed, not success
    assert r2["outcome"] == "failed" and not r2["result"]["success"]


async def test_lkg_that_no_longer_fits_is_restored_with_less_memory(env):
    fake, store, ex, clock, log, make = env
    await ex.bootstrap()
    fake.loaded = None
    fake.other_used = int(0.62 * TOTAL)  # another process took GPU memory while the model was down
    rec = await make(util_bounds=(0.30, 0.70)).tick()
    assert rec["action"] == "heal" and rec["outcome"] == "success", rec
    cfg = EngineConfig.from_doc(fake.loaded)
    assert cfg.max_num_seqs == 32 and 0.30 <= cfg.gpu_memory_utilization < 0.4
    assert "does not fit" in rec["reason"]


async def test_no_heal_when_nothing_fits(env):
    fake, store, ex, clock, log, make = env
    await ex.bootstrap()
    fake.loaded = None
    fake.other_used = int(0.8 * TOTAL)
    loads = fake.load_count
    rec = await make().tick()
    assert rec["action"] == "none" and "fit" in rec["reason"] and fake.load_count == loads


async def test_triton_down_waits_for_the_kubelet(env):
    fake, store, ex, clock, log, make = env
    fake.live = False
    rec = await make().tick()
    assert rec["state"] == "triton_down" and rec["action"] == "none"


async def test_kill_switch_blocks_healing_but_still_logs(env):
    fake, store, ex, clock, log, make = env
    fake.loaded = None
    rec = await make(mode="off").tick()
    assert rec["action"] == "none" and rec["verdict"]["action"] == "reject" and fake.load_count == 0
    assert open(log.path).read().count("\n") == 1


async def test_dry_run_heal_is_logged_not_done(env):
    fake, store, ex, clock, log, make = env
    fake.loaded = None
    rec = await make(mode="dry-run").tick()
    assert rec["verdict"]["action"] == "dry-run" and fake.load_count == 0


async def test_heal_budget_stops_a_crash_loop(env):
    fake, store, ex, clock, log, make = env
    await ex.bootstrap()
    ctl = make(max_heals_per_window=2)
    fake.bad_seqs = {32}  # the LKG itself no longer loads
    for _ in range(2):
        fake.loaded = None
        rec = await ctl.tick()
        assert rec["action"] == "heal" and rec["outcome"] == "failed"
        clock.t += 10
    rec = await ctl.tick()
    assert rec["action"] == "none" and "heal budget" in rec["verdict"]["reason"]


# ---------- SLO decisions with scripted observations ----------

class ScriptedMonitor:
    def __init__(self, signals):
        self.signals = signals

    async def observe(self, force_probe=False):
        return Observation(t=0, live=True, model_ready=True, model_state="READY", probe_ok=True, probe_error=None,
                           gpu_used_bytes=int(0.45 * TOTAL), gpu_total_bytes=TOTAL, **self.signals)


QUEUE_AT_CAP = dict(ttft_p95_s=2.5, tpot_p95_s=0.02, request_rate_rps=20.0, requests_running=32.0,
                    requests_waiting=40.0, kv_cache_usage=0.2)


async def test_slo_breach_scales_up_after_hysteresis_then_cools_down(env):
    fake, store, ex, clock, log, make = env
    await ex.bootstrap()
    mon = ScriptedMonitor(dict(QUEUE_AT_CAP))
    ctl = make(monitor=mon)
    actions = []
    for _ in range(6):
        mon.signals["requests_running"] = float(store.read()["max_num_seqs"])  # still saturated at the new cap
        rec = await ctl.tick()
        actions.append(rec["verdict"]["action"])
        clock.t += 10
    # 3 consecutive breaches, then the next proposal (128) waits for hysteresis and hits the cooldown
    assert actions == ["wait", "wait", "execute", "wait", "wait", "reject"]
    assert "cooldown" in rec["verdict"]["reason"]
    assert EngineConfig.from_doc(fake.loaded) == EngineConfig(64, 0.4)
    executed = [json.loads(x) for x in open(log.path).read().splitlines()][2]
    assert executed["outcome"] == "success" and executed["result"]["downtime_s"] is not None
    assert executed["inputs"]["ttft_p95_s"] == 2.5 and executed["proposal"]["config"]["max_num_seqs"] == 64


async def test_failed_change_is_logged_as_rolled_back(env):
    fake, store, ex, clock, log, make = env
    await ex.bootstrap()
    fake.bad_seqs = {64}
    ctl = make(monitor=ScriptedMonitor(QUEUE_AT_CAP), hysteresis_up=1)
    rec = await ctl.tick()
    assert rec["outcome"] == "rolled_back" and EngineConfig.from_doc(fake.loaded) == EngineConfig(32, 0.4)


async def test_dry_run_policy_change_is_not_executed(env):
    fake, store, ex, clock, log, make = env
    ctl = make(mode="dry-run", monitor=ScriptedMonitor(QUEUE_AT_CAP), hysteresis_up=1)
    rec = await ctl.tick()
    assert rec["verdict"]["action"] == "dry-run" and fake.load_count == 0


def test_decision_counters_are_exported(tmp_path):
    log = DecisionLog(None)
    log.write({"policy": "rules", "action": "apply", "outcome": "success", "result": {"downtime_s": 9.9}})
    log.write({"policy": "rules", "action": "none", "outcome": "none"})
    text = log.prometheus_text()
    assert 'autonomic_decisions_total{policy="rules",action="apply",outcome="success"} 1' in text
    assert "autonomic_last_reload_downtime_seconds 9.9" in text


async def test_probe_failing_under_load_is_not_treated_as_a_dead_engine(env):
    fake, store, ex, clock, log, make = env

    class Overloaded(ScriptedMonitor):
        async def observe(self, force_probe=False):
            o = await super().observe()
            o.probe_ok, o.probe_error = False, "timed out"
            return o

    ctl = make(monitor=Overloaded(dict(QUEUE_AT_CAP, request_rate_rps=15.0)), hysteresis_up=99)
    for _ in range(3):
        rec = await ctl.tick()
        assert rec["action"] == "none" and rec["state"] == "serving"
    assert fake.load_count == 0


async def test_model_that_is_loading_is_left_alone(env):
    fake, store, ex, clock, log, make = env
    fake.loaded, fake.loading = None, True  # someone else's load is in progress
    rec = await make().tick()
    assert rec["state"] == "transitioning" and rec["action"] == "none" and fake.load_count == 0


async def test_model_stuck_unloading_is_healed_after_the_grace_period(env):
    fake, store, ex, clock, log, make = env
    await ex.bootstrap()
    ctl = make(stuck_after_s=60)
    fake.unload_hangs = True
    await ex.triton.unload()  # the stub died: unload never finishes
    rec = await ctl.tick()
    assert rec["state"] == "transitioning" and rec["action"] == "none"
    clock.t += 61
    rec = await ctl.tick()
    assert rec["action"] == "heal" and rec["outcome"] == "success" and "UNLOADING" in rec["reason"], rec


async def test_slow_ticks_do_not_stretch_the_decision_interval(env):
    """Under overload the probe waits behind the queue, so a tick can take most of the interval. The loop must
    still decide every interval_s, not every interval_s plus the tick's duration."""
    import asyncio
    import time

    fake, store, ex, clock, log, make = env
    ctl = make()
    ctl.interval_s = 0.1
    starts = []

    async def slow_tick():
        starts.append(time.monotonic())
        await asyncio.sleep(0.07)
        return {}

    ctl.tick = slow_tick
    task = asyncio.create_task(ctl.run())
    await asyncio.sleep(0.75)
    task.cancel()
    gaps = [b - a for a, b in zip(starts, starts[1:])]
    assert len(starts) >= 6 and max(gaps) < 0.14, gaps
