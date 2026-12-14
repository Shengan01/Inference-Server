"""The CPU mock honours the agent's config: the real Executor and TritonClient against the mock process.
(Mock behaviour only. No performance numbers come from these tests.)"""

import asyncio
import json
import os
import socket
import subprocess
import sys
import time

import httpx
import pytest

from autonomic.config import EngineConfig, ModelJsonStore
from autonomic.executor import Executor, ExecutorSettings
from autonomic.triton import TritonClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAST = ExecutorSettings(load_timeout_s=10, unload_timeout_s=10, ready_poll_s=0.05, gpu_release_timeout_s=2,
                        verify_timeout_s=10)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def mock(tmp_path):
    version = tmp_path / "finance-qwen" / "1"
    version.mkdir(parents=True)
    path = version / "model.json"
    path.write_text(json.dumps({"model": "/m", "dtype": "float16", "max_model_len": 1024,
                                "max_num_seqs": 32, "gpu_memory_utilization": 0.4}))
    http, metrics = free_port(), free_port()
    env = dict(os.environ, MODEL_JSON_PATH=str(path), MOCK_INFER_KEY="ik", MOCK_ADMIN_KEY="ak",
               MOCK_LOAD_SECONDS="0.2", MOCK_METRICS_PORTS=str(metrics))
    proc = subprocess.Popen([sys.executable, os.path.join(ROOT, "k8s", "overlays", "cpu-demo", "mock_triton_server.py"), str(http)],
                            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    client = TritonClient(f"http://127.0.0.1:{http}", "finance-qwen", admin_key="ak", infer_key="ik",
                          metrics_url=f"http://127.0.0.1:{metrics}/metrics")
    deadline = time.time() + 10
    while time.time() < deadline:
        try:
            if httpx.get(f"http://127.0.0.1:{http}/v2/models/finance-qwen/ready").status_code == 200:
                break
        except httpx.HTTPError:
            pass
        time.sleep(0.05)
    yield client, ModelJsonStore(str(path)), f"http://127.0.0.1:{metrics}/metrics"
    proc.terminate()
    proc.wait(5)


async def peak_running(client, metrics_url, n):
    peak = 0
    done = asyncio.Event()

    async def sample():
        nonlocal peak
        async with httpx.AsyncClient() as c:
            while not done.is_set():
                for line in (await c.get(metrics_url)).text.splitlines():
                    if line.startswith("vllm:num_requests_running"):
                        peak = max(peak, int(float(line.split()[-1])))
                await asyncio.sleep(0.01)

    task = asyncio.create_task(sample())
    await asyncio.gather(*[client.generate("x", max_tokens=100, timeout=30) for _ in range(n)])
    done.set()
    await task
    return peak


async def test_mock_applies_max_num_seqs_from_model_json(mock):
    client, store, metrics_url = mock
    ex = Executor(client, store, FAST)
    assert await peak_running(client, metrics_url, 48) == 32
    assert (await ex.apply(EngineConfig(8, 0.4), reason="mock test")).success
    assert await peak_running(client, metrics_url, 48) == 8


async def test_mock_reports_engine_memory_from_model_json(mock):
    client, store, _ = mock
    ex = Executor(client, store, FAST)
    used_before, total = await client.gpu_memory()
    assert (await ex.apply(EngineConfig(32, 0.6), reason="mock test")).success
    used_after, _ = await client.gpu_memory()
    assert used_after - used_before == pytest.approx(0.2 * total, rel=0.01)


async def test_mock_failed_load_leads_to_rollback(mock):
    client, store, _ = mock
    ex = Executor(client, store, FAST)
    assert await ex.bootstrap()
    doc = store.read()
    doc["quantization"] = "awq"
    store.write(doc)
    res = await ex.apply(EngineConfig(64, 0.4), reason="mock fault")
    assert not res.success and res.stage == "load" and res.rolled_back and res.rollback_ok
    assert EngineConfig.from_doc(store.read()) == EngineConfig(32, 0.4)


async def test_mock_enforces_restricted_apis(mock):
    client, _, _ = mock
    async with httpx.AsyncClient() as c:
        assert (await c.post(f"{client.base_url}/v2/repository/models/finance-qwen/unload")).status_code == 403
        r = await c.post(f"{client.base_url}/v2/models/finance-qwen/generate", json={"text_input": "x"})
        assert r.status_code == 403


async def test_mock_metrics_are_labelled_mock(mock):
    _, _, metrics_url = mock
    async with httpx.AsyncClient() as c:
        lines = [l for l in (await c.get(metrics_url)).text.splitlines() if l and not l.startswith("#")]
    assert lines and all('mock="true"' in l for l in lines)
