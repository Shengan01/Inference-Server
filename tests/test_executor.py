"""Executor: a change is reported as successful only after a real generate request succeeded on the new
config; any failure restores the last known good config (unit tests against FakeTriton, no GPU)."""

import asyncio
import json

import pytest

from autonomic.config import EngineConfig, ModelJsonStore
from autonomic.executor import Executor, ExecutorSettings, check_memory
from autonomic.triton import TritonClient
from fake_triton import ADMIN_KEY, INFER_KEY, MODEL, TOTAL, FakeTriton

GiB = 1024**3
FAST = ExecutorSettings(
    load_timeout_s=0.5, unload_timeout_s=0.5, ready_poll_s=0.01, gpu_release_timeout_s=0.2, verify_timeout_s=0.5,
    drain_timeout_s=1.0,
)


@pytest.fixture
def env(tmp_path):
    version_dir = tmp_path / MODEL / "1"
    version_dir.mkdir(parents=True)
    path = version_dir / "model.json"
    path.write_text(json.dumps({"model": "/m", "dtype": "float16", "max_model_len": 1024,
                                "max_num_seqs": 32, "gpu_memory_utilization": 0.4}))
    fake = FakeTriton(str(path)).start_loaded()
    client = TritonClient("http://triton:8000", MODEL, admin_key=ADMIN_KEY, infer_key=INFER_KEY,
                          metrics_url="http://triton:8002/metrics", transport=fake.transport())
    store = ModelJsonStore(str(path))
    return fake, store, Executor(client, store, FAST)


def running(fake):
    return EngineConfig.from_doc(fake.loaded) if fake.loaded else None


async def test_successful_change_is_verified_and_becomes_last_known_good(env):
    fake, store, ex = env
    res = await ex.apply(EngineConfig(64, 0.4), reason="test")
    assert res.success and res.stage == "done"
    assert running(fake) == EngineConfig(64, 0.4)
    assert EngineConfig.from_doc(store.read_lkg()) == EngineConfig(64, 0.4)
    assert res.downtime_s is not None and res.downtime_s >= 0


async def test_other_model_json_keys_are_preserved(env):
    fake, store, ex = env
    await ex.apply(EngineConfig(64, 0.4), reason="test")
    assert store.read()["max_model_len"] == 1024 and store.read()["model"] == "/m"


async def test_failed_load_rolls_back_to_last_known_good(env):
    fake, store, ex = env
    await ex.bootstrap()
    fake.bad_seqs = {512}
    res = await ex.apply(EngineConfig(512, 0.4), reason="test")
    assert not res.success and res.stage == "load"
    assert res.rolled_back and res.rollback_ok
    assert running(fake) == EngineConfig(32, 0.4)
    assert EngineConfig.from_doc(store.read()) == EngineConfig(32, 0.4)


async def test_load_timeout_is_a_failure_not_a_success(env):
    fake, store, ex = env
    await ex.bootstrap()
    fake.load_hangs = True
    res = await ex.apply(EngineConfig(64, 0.4), reason="test")
    assert not res.success and res.stage == "load"
    assert "timed out" in res.message


async def test_failed_verification_rolls_back(env):
    fake, store, ex = env
    await ex.bootstrap()
    fake.generate_fails = True
    res = await ex.apply(EngineConfig(64, 0.4), reason="test")
    assert not res.success and res.stage == "verify"
    assert res.rolled_back
    assert EngineConfig.from_doc(store.read()) == EngineConfig(32, 0.4)
    assert not res.rollback_ok  # the rollback is verified too, and generate still fails


async def test_failed_rollback_is_reported_with_no_running_model(env):
    fake, store, ex = env
    await ex.bootstrap()
    fake.bad_seqs = {32, 512}
    res = await ex.apply(EngineConfig(512, 0.4), reason="test")
    assert not res.success and res.rolled_back and not res.rollback_ok
    assert res.running is None


async def test_without_gpu_data_the_change_is_refused_and_nothing_is_touched(env):
    fake, store, ex = env
    fake.report_gpu = False
    res = await ex.apply(EngineConfig(64, 0.4), reason="test")
    assert not res.success and res.stage == "memory_check"
    assert fake.load_count == 0 and running(fake) == EngineConfig(32, 0.4)
    assert EngineConfig.from_doc(store.read()) == EngineConfig(32, 0.4)


async def test_change_that_would_exceed_physical_memory_is_refused(env):
    fake, store, ex = env
    fake.other_used = 9 * GiB  # another process holds 9 GiB
    res = await ex.apply(EngineConfig(64, 0.6), reason="test")  # 0.6 x 16 GiB + 9 GiB > 16 GiB
    assert not res.success and res.stage == "memory_check"
    assert running(fake) == EngineConfig(32, 0.4)


async def test_out_of_bounds_config_is_rejected_before_anything_happens(env):
    fake, store, ex = env
    res = await ex.apply(EngineConfig(5000, 0.4), reason="test")
    assert not res.success and res.stage == "validate" and fake.load_count == 0


async def test_unload_failure_aborts_without_touching_the_file(env):
    fake, store, ex = env
    fake.unload_fails = True
    res = await ex.apply(EngineConfig(64, 0.4), reason="test")
    assert not res.success and res.stage == "unload"
    assert EngineConfig.from_doc(store.read()) == EngineConfig(32, 0.4)


async def test_concurrent_changes_are_serialised(env):
    fake, store, ex = env
    a, b = await asyncio.gather(ex.apply(EngineConfig(64, 0.4), reason="a"), ex.apply(EngineConfig(128, 0.4), reason="b"))
    assert a.success and b.success
    assert running(fake) == EngineConfig(128, 0.4)


async def test_bootstrap_records_running_config_as_lkg_only_if_it_serves(env):
    fake, store, ex = env
    fake.generate_fails = True
    assert not await ex.bootstrap()
    assert store.read_lkg() is None
    fake.generate_fails = False
    assert await ex.bootstrap()
    assert EngineConfig.from_doc(store.read_lkg()) == EngineConfig(32, 0.4)


async def test_restore_lkg_loads_a_model_that_was_unloaded_externally(env):
    fake, store, ex = env
    await ex.bootstrap()
    fake.loaded = None
    res = await ex.restore_lkg(reason="model not ready")
    assert res.success and running(fake) == EngineConfig(32, 0.4)


@pytest.mark.parametrize(
    "new_util, others_gib, max_model_len, ok",
    [
        (0.4, 1, 1024, True),
        (0.6, 9, 1024, False),   # physical memory exceeded
        (0.1, 1, 1024, True),    # 1.6 GiB budget: weights + overhead fit, KV for one sequence fits
        (0.1, 1, 200_000, False),  # KV for one max_model_len sequence does not fit the budget
    ],
)
def test_check_memory(new_util, others_gib, max_model_len, ok):
    good, _ = check_memory(new_util, others_bytes=others_gib * GiB, total_bytes=TOTAL, max_model_len=max_model_len,
                           settings=ExecutorSettings())
    assert good is ok


async def test_restore_proceeds_when_the_old_engine_never_finishes_unloading(env):
    """A dead stub leaves the model UNLOADING forever (seen on Triton 24.06); healing loads anyway."""
    fake, store, ex = env
    await ex.bootstrap()
    fake.generate_fails = True
    fake.unload_hangs = True
    fake.generate_fails = False  # the new engine works
    res = await ex.restore_lkg(reason="dead engine")
    assert res.success, res.to_dict()
    assert "unload_stuck" in res.details["timings_s"]
    assert running(fake) == EngineConfig(32, 0.4)


async def test_a_change_is_aborted_when_the_old_engine_never_finishes_unloading(env):
    """For a policy change nothing is written while the old engine is in an unknown state."""
    fake, store, ex = env
    await ex.bootstrap()
    fake.unload_hangs = True
    res = await ex.apply(EngineConfig(64, 0.4), reason="test")
    assert not res.success and res.stage == "unload"
    assert EngineConfig.from_doc(store.read()) == EngineConfig(32, 0.4)


async def test_restoring_an_unloaded_model_does_not_wait_for_gpu_memory_to_be_released(env):
    fake, store, ex = env
    await ex.bootstrap()
    ex.settings.gpu_release_timeout_s = 3.0
    fake.loaded = None  # nothing holds engine memory
    res = await ex.restore_lkg(reason="test")
    assert res.success and res.duration_s < 1.0, res.to_dict()


async def test_applying_to_an_unloaded_model_does_not_wait_for_gpu_memory_to_be_released(env):
    fake, store, ex = env
    ex.settings.gpu_release_timeout_s = 3.0
    fake.loaded = None
    res = await ex.apply(EngineConfig(32, 0.35), reason="test")
    assert res.success and res.duration_s < 1.0, res.to_dict()


async def test_a_change_waits_for_the_old_engine_to_drain_its_queue(env):
    """Under load Triton drains queued requests before the old engine goes; that is progress, not a hang."""
    fake, store, ex = env
    await ex.bootstrap()
    ex.settings.unload_timeout_s, ex.settings.drain_timeout_s = 0.1, 2.0
    fake.drain_s = 0.4
    res = await ex.apply(EngineConfig(64, 0.4), reason="test")
    assert res.success, res.to_dict()
    assert running(fake) == EngineConfig(64, 0.4)


async def test_a_change_whose_unload_never_completes_brings_the_old_config_back(env):
    """If the unload is abandoned, the model is already going away: roll back instead of leaving it down."""
    fake, store, ex = env
    await ex.bootstrap()
    ex.settings.unload_timeout_s, ex.settings.drain_timeout_s = 0.1, 0.2
    fake.drain_s = 0.5
    res = await ex.apply(EngineConfig(64, 0.4), reason="test")
    assert not res.success and res.rolled_back and res.rollback_ok, res.to_dict()
    assert running(fake) == EngineConfig(32, 0.4)


async def test_healing_does_not_load_next_to_a_draining_engine_that_holds_the_memory(env):
    fake, store, ex = env
    await ex.bootstrap()
    ex.settings.unload_timeout_s, ex.settings.drain_timeout_s = 0.1, 2.0
    fake.other_used = int(0.3 * TOTAL)  # with the draining engine's 0.4, another 0.4 does not fit
    fake.drain_s = 0.5
    res = await ex.restore_lkg(reason="test")
    assert res.success and "unload_stuck" not in res.details["timings_s"], res.to_dict()


async def test_deploying_new_weights_is_verified_and_rolls_back_to_the_previous_weights(env):
    fake, store, ex = env
    await ex.bootstrap()
    res = await ex.apply(EngineConfig(32, 0.4), reason="deploy", model="/m/weights/ft")
    assert res.success and fake.loaded["model"] == "/m/weights/ft"
    assert store.read_lkg()["model"] == "/m/weights/ft"
    fake.bad_models = {"/m/weights/broken"}
    res = await ex.apply(EngineConfig(32, 0.4), reason="deploy", model="/m/weights/broken")
    assert not res.success and res.rolled_back and res.rollback_ok
    assert fake.loaded["model"] == "/m/weights/ft" and store.read()["model"] == "/m/weights/ft"
