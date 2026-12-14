"""Engine tests against the real Triton + vLLM engine from scripts/engine_up.sh (GPU).

    scripts/engine_up.sh up && .venv-agent/bin/pytest -m engine tests/engine -v
"""

import asyncio
import os
import re

import httpx
import pytest

from autonomic.config import EngineConfig, ModelJsonStore
from autonomic.executor import Executor, ExecutorSettings
from autonomic.triton import TritonClient

pytestmark = pytest.mark.engine

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ENGINE_DIR = os.getenv("ENGINE_DIR", os.path.join(ROOT, ".engine"))
HTTP = f"http://localhost:{os.getenv('ENGINE_HTTP_PORT', '18000')}"
METRICS = f"http://localhost:{os.getenv('ENGINE_METRICS_PORT', '18002')}/metrics"
VLLM_METRICS = f"http://localhost:{os.getenv('ENGINE_VLLM_METRICS_PORT', '18003')}/metrics"
MODEL_JSON = os.path.join(ENGINE_DIR, "repo", "finance-qwen", "1", "model.json")
BASELINE = EngineConfig(32, 0.4)


def _secrets():
    path = os.path.join(ENGINE_DIR, "secrets.env")
    if not os.path.exists(path):
        pytest.skip("engine harness not set up (scripts/engine_up.sh up)")
    return dict(line.strip().split("=", 1) for line in open(path) if "=" in line)


@pytest.fixture
async def engine():
    keys = _secrets()
    client = TritonClient(HTTP, "finance-qwen", admin_key=keys["ADMIN_KEY"], infer_key=keys["INFER_KEY"],
                          metrics_url=METRICS)
    if not await client.live():
        pytest.skip("engine not running (scripts/engine_up.sh up)")
    store = ModelJsonStore(MODEL_JSON)
    ex = Executor(client, store, ExecutorSettings(load_timeout_s=240, verify_timeout_s=60))
    if EngineConfig.from_doc(store.read()) != BASELINE or not await client.model_ready():
        assert (await ex.apply(BASELINE, reason="test setup")).success
    assert await ex.bootstrap()
    yield client, store, ex, keys
    doc = store.read()
    doc.pop("quantization", None)  # undo any fault injection
    store.write(doc)
    if EngineConfig.from_doc(doc) != BASELINE or not await client.model_ready():
        await ex.apply(BASELINE, reason="test teardown")


async def vllm_metric(name: str) -> float:
    async with httpx.AsyncClient(timeout=3) as c:
        text = (await c.get(VLLM_METRICS)).text
    m = re.search(rf"^{re.escape(name)}{{[^}}]*}} (\S+)", text, re.M)
    return float(m.group(1)) if m else float("nan")


async def load_burst(keys, n: int, max_tokens: int = 256):
    """n concurrent generate requests; samples vLLM's running/waiting gauges meanwhile."""
    peaks = {"running": 0.0, "waiting": 0.0, "kv": 0.0}
    done = asyncio.Event()

    async def sample():
        while not done.is_set():
            peaks["running"] = max(peaks["running"], await vllm_metric("vllm:num_requests_running"))
            peaks["waiting"] = max(peaks["waiting"], await vllm_metric("vllm:num_requests_waiting"))
            peaks["kv"] = max(peaks["kv"], await vllm_metric("vllm:gpu_cache_usage_perc"))
            await asyncio.sleep(0.1)

    body = {"text_input": "Write about bond markets.", "parameters": {"max_tokens": max_tokens, "ignore_eos": True}}
    async with httpx.AsyncClient(timeout=300, limits=httpx.Limits(max_connections=n)) as c:
        sampler = asyncio.create_task(sample())
        rs = await asyncio.gather(*[c.post(f"{HTTP}/v2/models/finance-qwen/generate", json=body,
                                           headers={"infer-key": keys["INFER_KEY"]}) for _ in range(n)])
        done.set()
        await sampler
    assert all(r.status_code == 200 for r in rs)
    return peaks


async def test_engine_signals_are_exported(engine):
    client, store, ex, keys = engine
    ttft_before = await vllm_metric("vllm:time_to_first_token_seconds_count")
    peaks = await load_burst(keys, 96)
    assert peaks["running"] == 32  # capped by max_num_seqs=32
    assert peaks["waiting"] > 0
    assert peaks["kv"] > 0
    assert await vllm_metric("vllm:time_to_first_token_seconds_count") >= ttft_before + 96
    assert await vllm_metric("vllm:time_per_output_token_seconds_count") > 0


async def test_verified_change_reaches_the_engine(engine):
    client, store, ex, keys = engine
    res = await ex.apply(EngineConfig(64, 0.4), reason="engine test")
    assert res.success, res.to_dict()
    peaks = await load_burst(keys, 96)
    assert peaks["running"] == 64  # the engine really runs with max_num_seqs=64
    print(f"downtime of one reload: {res.downtime_s:.2f} s")


async def test_bad_engine_args_roll_back_to_last_known_good(engine):
    client, store, ex, keys = engine
    doc = store.read()
    doc["quantization"] = "awq"  # fault: invalid engine argument for this GPTQ checkpoint
    store.write(doc)
    res = await ex.apply(EngineConfig(64, 0.4), reason="fault test")
    assert not res.success and res.rolled_back and res.rollback_ok, res.to_dict()
    assert res.stage in ("load", "ready", "verify")
    assert "quantization" not in store.read()
    assert EngineConfig.from_doc(store.read()) == BASELINE
    assert await client.model_ready()
    await client.generate("Say hi", 4)


async def test_metrics_port_survives_repeated_reloads(engine):
    client, store, ex, keys = engine
    for seqs in (48, 32, 48, 32, 48):
        assert (await ex.apply(EngineConfig(seqs, 0.4), reason="reload cycle")).success
    # The metrics port belongs to the newest engine: its counters restarted at the last reload.
    before = await vllm_metric("vllm:time_to_first_token_seconds_count")
    assert before == before, "metrics port not answering after reloads"  # NaN means no answer
    assert before <= 1  # only the verification request of the last reload
    await load_burst(keys, 8, max_tokens=16)
    assert await vllm_metric("vllm:time_to_first_token_seconds_count") == before + 8


async def test_restore_lkg_after_external_unload(engine):
    client, store, ex, keys = engine
    await client.unload()  # fault: someone unloads the model behind the agent's back
    for _ in range(100):
        if not await client.model_ready():
            break
        await asyncio.sleep(0.1)
    assert not await client.model_ready()
    res = await ex.restore_lkg(reason="model not ready")
    assert res.success, res.to_dict()
    assert await client.model_ready()
    await client.generate("Say hi", 4)
    print(f"restore after external unload: {res.duration_s:.2f} s, timings {res.details['timings_s']}")


async def test_reload_after_cancelled_streaming_requests(engine):
    """Clients that give up mid-stream (timeouts under overload) must not block the next unload.

    Triton 24.06's vLLM backend aborts a cancelled request but never sends the final response flag, so
    Triton keeps waiting for it and the model stays UNLOADING. vllm_obs completes cancelled requests.
    """
    client, store, ex, keys = engine
    url = f"{HTTP}/v2/models/finance-qwen/generate_stream"
    body = {"text_input": "Write a long story about markets.", "stream": True,
            "parameters": {"max_tokens": 900, "temperature": 0, "ignore_eos": True}}

    async def start_and_drop():
        async with httpx.AsyncClient(timeout=60) as http:
            async with http.stream("POST", url, json=body, headers={"infer-key": keys["INFER_KEY"]}) as r:
                async for line in r.aiter_lines():
                    if line.startswith("data:"):
                        return  # leaving the block closes the connection mid-stream

    await asyncio.gather(*(start_and_drop() for _ in range(8)))
    await asyncio.sleep(2)
    ex.settings.drain_timeout_s = 60
    res = await ex.apply(EngineConfig(16, 0.4), reason="reload after cancelled requests")
    assert res.success, res.to_dict()["message"]
    assert await client.model_state() == "READY"
