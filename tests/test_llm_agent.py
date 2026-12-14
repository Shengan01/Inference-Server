"""The LLM policy end to end over the real MCP protocol: agent server (policy=llm) + mock engine + LLM client.

The model is replaced by a scripted decider; everything else is real: streamable HTTP MCP with the control
token, the mailbox policy, guardrails, executor (unload, load, verify) against the mock engine.
"""

import asyncio
import json
import os
import subprocess
import sys
import time

import httpx
import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from test_agent_api import CONTROL, READ, ROOT, auth, free_port, wait_http

sys.path.insert(0, os.path.join(ROOT, "mcp_agent"))
import llm_agent  # noqa: E402


@pytest.fixture(scope="module")
def llm_agent_server(tmp_path_factory):
    version = tmp_path_factory.mktemp("repo") / "finance-qwen" / "1"
    version.mkdir(parents=True)
    model_json = version / "model.json"
    model_json.write_text(json.dumps({"model": "/m", "dtype": "float16", "max_model_len": 1024,
                                      "max_num_seqs": 32, "gpu_memory_utilization": 0.4}))
    triton_port, metrics_port, agent_port = free_port(), free_port(), free_port()
    mock = subprocess.Popen(
        [sys.executable, os.path.join(ROOT, "k8s", "overlays", "cpu-demo", "mock_triton_server.py"), str(triton_port)],
        env=dict(os.environ, MODEL_JSON_PATH=str(model_json), MOCK_INFER_KEY="ik", MOCK_ADMIN_KEY="ak",
                 MOCK_LOAD_SECONDS="0.2", MOCK_METRICS_PORTS=str(metrics_port)),
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    wait_http(f"http://127.0.0.1:{triton_port}/v2/models/finance-qwen/ready")
    env = dict(os.environ,
               TRITON_URL=f"http://127.0.0.1:{triton_port}", TRITON_METRICS_URL=f"http://127.0.0.1:{metrics_port}/metrics",
               MODEL_JSON_PATH=str(model_json), TRITON_ADMIN_KEY="ak", TRITON_INFER_KEY="ik",
               AGENT_READ_TOKEN=READ, AGENT_CONTROL_TOKEN=CONTROL, PROMETHEUS_URL="http://127.0.0.1:1",
               EXECUTOR_LOAD_TIMEOUT_S="10", EXECUTOR_VERIFY_TIMEOUT_S="10", EXECUTOR_GPU_RELEASE_TIMEOUT_S="2",
               ENGINE_METRICS_URL=f"http://127.0.0.1:{metrics_port}/metrics", AUTONOMIC_INTERVAL_S="0.2",
               AUTONOMIC_PROBE_EVERY_S="0.2", AUTONOMIC_MODE="on", AUTONOMIC_POLICY="llm",
               AUTONOMIC_HYSTERESIS_UP="2", AUTONOMIC_COOLDOWN_S="0", EXTERNAL_PROPOSAL_MAX_AGE_S="5")
    agent = subprocess.Popen([sys.executable, "-m", "uvicorn", "server:app", "--app-dir", os.path.join(ROOT, "mcp_agent"),
                              "--port", str(agent_port), "--log-level", "warning"], env=env,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{agent_port}"
    wait_http(f"{base}/health")
    yield base, model_json, f"http://127.0.0.1:{triton_port}"
    agent.terminate()
    mock.terminate()
    agent.wait(10)
    mock.wait(5)


async def _traffic(triton_url, n=20):
    async with httpx.AsyncClient(timeout=30) as http:
        await asyncio.gather(*(http.post(f"{triton_url}/v2/models/finance-qwen/generate", headers={"infer-key": "ik"},
                                         json={"text_input": "hi", "parameters": {"max_tokens": 8}}) for _ in range(n)))


async def _drive(base, triton_url, decider, rounds, model_json, until=None):
    seen = []
    async with httpx.AsyncClient(headers=auth(CONTROL), timeout=60) as http:
        async with streamable_http_client(f"{base}/mcp", http_client=http) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                for _ in range(rounds):
                    await _traffic(triton_url)
                    seen.append(await llm_agent.decide_once(session, decider))
                    await asyncio.sleep(0.5)
                    if until and until(json.loads(model_json.read_text())):
                        break
    return seen


def test_llm_proposal_goes_through_guardrails_and_executor(llm_agent_server):
    base, model_json, triton_url = llm_agent_server
    prompts = []

    async def decider(system, user):
        prompts.append((system, user))
        return {"action": "seqs_up", "reason": "queue at the cap"}

    seen = asyncio.run(_drive(base, triton_url, decider, 15, model_json, until=lambda d: d["max_num_seqs"] == 64))
    assert json.loads(model_json.read_text())["max_num_seqs"] == 64
    assert prompts and "max_num_seqs=32" in prompts[0][1] and "TTFT" in prompts[0][0]
    assert any(r.get("proposal") == {"max_num_seqs": 64, "gpu_memory_utilization": 0.4} for r in seen)
    assert all(r["llm_latency_s"] is not None for r in seen if r["action"] != "hold" or "no latency" not in r["reason"])
    applied = []
    for _ in range(100):  # model.json is written before the reload is verified; the record comes after
        decisions = httpx.get(base + "/autonomic/decisions?n=500", headers=auth(READ)).json()
        applied = [d for d in decisions if d.get("action") == "apply" and d.get("outcome") == "success"]
        if applied:
            break
        time.sleep(0.2)
    assert applied and applied[-1]["policy"] == "llm" and "queue at the cap" in applied[-1]["reason"]
    assert applied[-1]["result"]["success"]  # verified with a generate request


def test_a_failing_model_never_changes_the_engine(llm_agent_server):
    base, model_json, triton_url = llm_agent_server
    before = json.loads(model_json.read_text())["max_num_seqs"]

    async def broken(system, user):
        raise TimeoutError("model too slow")

    seen = asyncio.run(_drive(base, triton_url, broken, 4, model_json))
    assert all(r["action"] == "hold" for r in seen)
    assert any("model call failed" in r["reason"] for r in seen)
    assert json.loads(model_json.read_text())["max_num_seqs"] == before


def test_actions_map_to_one_step():
    from autonomic.config import EngineConfig

    cur = EngineConfig(32, 0.4)
    assert llm_agent.apply_action("seqs_up", cur) == EngineConfig(64, 0.4)
    assert llm_agent.apply_action("seqs_down", cur) == EngineConfig(16, 0.4)
    assert llm_agent.apply_action("util_down", cur) == EngineConfig(32, 0.3)
    assert llm_agent.apply_action("hold", cur) == cur


def test_agent_reconnects_after_the_connection_drops(monkeypatch):
    """The agent server restarts: the MCP session fails. The LLM agent must keep trying, not exit."""
    calls = []
    stop = asyncio.Event()

    async def flaky_session(*args, **kwargs):
        calls.append(1)
        if len(calls) >= 3:
            stop.set()
        raise ConnectionError("agent server restarted")

    monkeypatch.setattr(llm_agent, "run", flaky_session)
    asyncio.run(llm_agent.run_forever("http://agent", "tok", None, stop=stop, backoff_s=0.01))
    assert len(calls) == 3
