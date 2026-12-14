"""Fault injection against the real Triton + vLLM engine (GPU, scripts/engine_up.sh).

Each test injects one fault, runs the autonomic controller (mode "on", rules policy) tick by tick, and
asserts detection, the action, a recovery verified with a real generate request, and the logged decision.

    scripts/engine_up.sh up && .venv-agent/bin/pytest -m engine tests/faults -v -s
"""

import asyncio
import json
import os
import subprocess
import time

import httpx
import pytest

from autonomic.config import EngineConfig, ModelJsonStore
from autonomic.controller import Controller, DecisionLog
from autonomic.executor import Executor, ExecutorSettings
from autonomic.guardrails import Guardrails, GuardrailSettings
from autonomic.monitor import Monitor
from autonomic.policy import SLO, RulesPolicy
from autonomic.triton import TritonClient, TritonError

pytestmark = pytest.mark.engine

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ENGINE_DIR = os.getenv("ENGINE_DIR", os.path.join(ROOT, ".engine"))
CONTAINER = os.getenv("ENGINE_CONTAINER", "triton-engine")
HTTP = f"http://localhost:{os.getenv('ENGINE_HTTP_PORT', '18000')}"
METRICS = f"http://localhost:{os.getenv('ENGINE_METRICS_PORT', '18002')}/metrics"
VLLM_METRICS = f"http://localhost:{os.getenv('ENGINE_VLLM_METRICS_PORT', '18003')}/metrics"
MODEL_JSON = os.path.join(ENGINE_DIR, "repo", "finance-qwen", "1", "model.json")
BASELINE = EngineConfig(32, 0.4)
HOG_MARK = "autonomic-fault-gpu-hog"


def _secrets():
    path = os.path.join(ENGINE_DIR, "secrets.env")
    if not os.path.exists(path):
        pytest.skip("engine harness not set up (scripts/engine_up.sh up)")
    return dict(line.strip().split("=", 1) for line in open(path) if "=" in line)


def docker(*args, check=True):
    return subprocess.run(["docker", *args], capture_output=True, text=True, check=check)


def stop_hog():
    return docker("exec", CONTAINER, "pkill", "-9", "-f", HOG_MARK, check=False)


@pytest.fixture
async def rig(tmp_path):
    keys = _secrets()
    docker("unpause", CONTAINER, check=False)
    client = TritonClient(HTTP, "finance-qwen", admin_key=keys["ADMIN_KEY"], infer_key=keys["INFER_KEY"],
                          metrics_url=METRICS)
    if not await client.live():
        pytest.skip("engine not running (scripts/engine_up.sh up)")
    store = ModelJsonStore(MODEL_JSON)
    ex = Executor(client, store, ExecutorSettings(load_timeout_s=240, verify_timeout_s=60))
    # Start every test from a verified baseline, whatever the previous test (or a crash) left behind.
    if EngineConfig.from_doc(store.read()) != BASELINE or not await ex.bootstrap():
        assert (await ex.apply(BASELINE, reason="fault test setup")).success
        assert await ex.bootstrap()
    log = DecisionLog(str(tmp_path / "decisions.jsonl"))
    ctl = Controller(Monitor(client, VLLM_METRICS, probe_every_s=0), ex, store, RulesPolicy(SLO()),
                     Guardrails(GuardrailSettings(mode="on")), log, probe_failures_to_heal=2)
    yield client, store, ex, ctl, log
    docker("unpause", CONTAINER, check=False)
    if stop_hog().returncode == 0:  # a hog was running: wait until the driver has its memory back
        before = (await client.gpu_memory())[0]
        for _ in range(60):
            await asyncio.sleep(0.5)
            if (await client.gpu_memory())[0] < before - 2**30:
                break
    doc = store.read()
    doc.pop("quantization", None)
    store.write(doc)
    if EngineConfig.from_doc(doc) != BASELINE or not await client.model_ready():
        await ex.apply(BASELINE, reason="fault test teardown")


async def tick_until(ctl, done, max_ticks=6, pause_s=1.0):
    records = []
    for _ in range(max_ticks):
        rec = await ctl.tick()
        records.append(rec)
        print(f"  tick {rec['tick']}: state={rec['state']} action={rec['action']} outcome={rec['outcome']} "
              f"reason={str(rec.get('reason'))[:160]}")
        if done(rec):
            return records
        await asyncio.sleep(pause_s)
    raise AssertionError(f"not done after {max_ticks} ticks: {[r['state'] + '/' + r['action'] for r in records]}")


async def assert_serves(client):
    assert await client.model_ready()
    assert (await client.generate("Reply with the word OK.", 4)).strip()


def logged(log, rec):
    lines = [json.loads(x) for x in open(log.path).read().splitlines()]
    return any(x["tick"] == rec["tick"] and x["action"] == rec["action"] for x in lines)


async def test_external_unload_is_healed(rig):
    client, store, ex, ctl, log = rig
    await client.unload()
    await asyncio.sleep(1)
    recs = await tick_until(ctl, lambda r: r["action"] == "heal", pause_s=2)
    heal = recs[-1]
    assert heal["state"] == "model_not_ready" and heal["outcome"] == "success", heal
    await assert_serves(client)
    assert EngineConfig.from_doc(store.read()) == BASELINE and logged(log, heal)
    print(f"  healed in {heal['result']['duration_s']} s, stages {heal['result']['details'].get('timings_s')}")


async def test_dead_engine_behind_ready_flag_is_replaced(rig):
    client, store, ex, ctl, log = rig
    docker("exec", CONTAINER, "pkill", "-9", "-f", "triton_python_backend_stub")
    await asyncio.sleep(2)
    assert await client.model_ready()  # Triton still says READY: only a real request shows the engine is gone
    with pytest.raises(Exception):
        await client.generate("Hi", 4, timeout=15)
    recs = await tick_until(ctl, lambda r: r["action"] == "heal")
    assert recs[0]["state"] == "probe_failing" and recs[0]["action"] == "none"  # one failure is not enough
    heal = recs[-1]
    assert heal["outcome"] == "success", heal
    await assert_serves(client)
    async with httpx.AsyncClient(timeout=5) as c:
        assert "vllm:num_requests_running" in (await c.get(VLLM_METRICS)).text
    assert logged(log, heal)
    print(f"  healed in {heal['result']['duration_s']} s, stages {heal['result']['details'].get('timings_s')}")


async def test_failed_external_load_is_rolled_back_to_last_known_good(rig):
    client, store, ex, ctl, log = rig
    await client.unload()
    await asyncio.sleep(1)
    while await client.model_state() in ("UNLOADING",):
        await asyncio.sleep(0.5)
    store.write(dict(store.read(), quantization="awq"))  # someone deploys bad engine arguments
    with pytest.raises(TritonError):
        await client.load(timeout=240)
    recs = await tick_until(ctl, lambda r: r["action"] == "heal", pause_s=2)
    heal = recs[-1]
    assert heal["outcome"] == "success", heal
    await assert_serves(client)
    assert "quantization" not in store.read() and logged(log, heal)


async def test_lkg_that_would_oom_next_to_a_gpu_hog_is_restored_with_less_memory(rig):
    client, store, ex, ctl, log = rig
    await client.unload()
    deadline = time.time() + 60
    while (await client.model_state()) != "UNAVAILABLE" and time.time() < deadline:
        await asyncio.sleep(0.5)
    await asyncio.sleep(3)  # let the engine's memory go back
    used0, total = await client.gpu_memory()
    hog = int(0.62 * total) - used0  # others at ~62%: 0.40 does not fit, ~0.35 does
    docker("exec", "-d", CONTAINER, "python3", "-c",
           f"import torch,time,sys; sys.argv=['{HOG_MARK}']; x=torch.empty({hog}, dtype=torch.uint8, device='cuda'); "
           "x.fill_(1); time.sleep(900)  # " + HOG_MARK)
    for _ in range(60):
        used, _ = await client.gpu_memory()
        if used >= used0 + hog:
            break
        await asyncio.sleep(0.5)
    others = (await client.gpu_memory())[0]
    print(f"  GPU hog started: other processes now use {others / total:.0%} of {total / 2**30:.1f} GiB")

    # Without adaptation the last known good config does not come back: loading it runs out of memory.
    with pytest.raises(TritonError) as e:
        await client.load(timeout=240)
    print(f"  plain load of the LKG (util 0.4) failed as expected: {str(e.value)[:200]}")
    assert not await client.model_ready()

    recs = await tick_until(ctl, lambda r: r["action"] == "heal", pause_s=2)
    heal = recs[-1]
    assert heal["outcome"] == "success" and "does not fit" in heal["reason"], heal
    running = EngineConfig.from_doc(store.read())
    assert running.max_num_seqs == 32 and 0.30 <= running.gpu_memory_utilization < 0.4
    await assert_serves(client)
    assert logged(log, heal)
    print(f"  healed with gpu_memory_utilization {running.gpu_memory_utilization} in {heal['result']['duration_s']} s, stages {heal['result']['details'].get('timings_s')}")


async def test_unresponsive_triton_is_waited_out_not_acted_on(rig):
    client, store, ex, ctl, log = rig
    docker("pause", CONTAINER)  # the server process stops answering (a real crash is restarted by the kubelet)
    try:
        rec = await ctl.tick()
        assert rec["state"] == "triton_down" and rec["action"] == "none" and logged(log, rec)
    finally:
        docker("unpause", CONTAINER)
    recs = await tick_until(ctl, lambda r: r["state"] == "serving")
    assert all(r["action"] == "none" for r in recs)
    await assert_serves(client)
