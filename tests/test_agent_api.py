"""The agent's REST and MCP interface, served by uvicorn against the mock Triton process:
authentication on every route, and the MCP protocol with the official client SDK."""

import asyncio
import json
import os
import socket
import subprocess
import sys
import threading
import time

import httpx
import pytest
import uvicorn
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
READ, CONTROL = "read-token-test", "control-token-test"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_http(url, timeout=15):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if httpx.get(url).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.05)
    raise TimeoutError(url)


@pytest.fixture(scope="module")
def agent(tmp_path_factory):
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
    os.environ.update(
        TRITON_URL=f"http://127.0.0.1:{triton_port}", TRITON_METRICS_URL=f"http://127.0.0.1:{metrics_port}/metrics",
        MODEL_JSON_PATH=str(model_json), TRITON_ADMIN_KEY="ak", TRITON_INFER_KEY="ik",
        AGENT_READ_TOKEN=READ, AGENT_CONTROL_TOKEN=CONTROL, PROMETHEUS_URL="http://127.0.0.1:1",
        EXECUTOR_LOAD_TIMEOUT_S="10", EXECUTOR_VERIFY_TIMEOUT_S="10", EXECUTOR_GPU_RELEASE_TIMEOUT_S="2",
        ENGINE_METRICS_URL=f"http://127.0.0.1:{metrics_port}/metrics", AUTONOMIC_INTERVAL_S="0.2",
        AUTONOMIC_MODE="dry-run")
    import server  # reads the environment at import

    config = uvicorn.Config(server.app, host="127.0.0.1", port=agent_port, log_level="warning")
    srv = uvicorn.Server(config)
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{agent_port}"
    wait_http(f"{base}/health")
    yield base, model_json
    srv.should_exit = True
    thread.join(10)
    mock.terminate()
    mock.wait(5)


def auth(token):
    return {"Authorization": f"Bearer {token}"}


ROUTES = [("GET", "/status", "read"), ("GET", "/config", "read"),
          ("GET", "/autonomic", "read"), ("GET", "/autonomic/decisions", "read"),
          ("POST", "/reconfigure", "control"), ("POST", "/reconfigure/dynamic", "control"),
          ("POST", "/autonomic/mode", "control"),
          ("POST", "/mcp", "control"), ("GET", "/mcp", "control"), ("GET", "/anything-else", "control")]


@pytest.mark.parametrize("method,path,scope", ROUTES)
def test_every_protected_route_rejects_missing_and_wrong_tokens(agent, method, path, scope):
    base, _ = agent
    assert httpx.request(method, base + path).status_code == 401
    assert httpx.request(method, base + path, headers=auth("wrong")).status_code == 403
    if scope == "control":
        assert httpx.request(method, base + path, headers=auth(READ)).status_code == 403


def test_open_routes_need_no_token(agent):
    base, _ = agent
    assert httpx.get(base + "/health").status_code == 200
    r = httpx.get(base + "/metrics/config")
    assert r.status_code == 200 and "triton_config_max_num_seqs 32" in r.text


def test_read_token_reads_config(agent):
    base, _ = agent
    r = httpx.get(base + "/config", headers=auth(READ))
    assert r.status_code == 200 and r.json()["model_json"]["max_num_seqs"] == 32


def test_rest_reconfigure_with_control_token_is_verified(agent):
    base, model_json = agent
    r = httpx.post(base + "/reconfigure/dynamic", json={"target_seqs": 48}, headers=auth(CONTROL), timeout=30)
    assert r.status_code == 200, r.text
    assert r.json()["success"] and r.json()["running"]["max_num_seqs"] == 48
    assert json.loads(model_json.read_text())["max_num_seqs"] == 48
    r = httpx.post(base + "/reconfigure/dynamic", json={"target_seqs": 5000}, headers=auth(CONTROL))
    assert r.status_code == 422


async def _mcp(base, token):
    async with httpx.AsyncClient(headers=auth(token), timeout=60) as http:
        async with streamable_http_client(f"{base}/mcp", http_client=http) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = (await session.list_tools()).tools
                cfg = await session.call_tool("get_engine_config", {})
                changed = await session.call_tool("set_engine_config", {"max_num_seqs": 24})
                bad = await session.call_tool("set_engine_config", {"max_num_seqs": 0})
                return tools, cfg, changed, bad


def test_mcp_protocol_lists_truthful_tools_and_changes_config(agent):
    base, model_json = agent
    tools, cfg, changed, bad = asyncio.run(_mcp(base, CONTROL))
    names = {t.name for t in tools}
    assert names == {"get_health_status", "get_engine_config", "reconfigure_server", "set_engine_config",
                     "get_autonomic_status", "propose_config"}
    text = " ".join(t.description for t in tools)
    for stale in ("max_queue_delay", "preferred_batch_size", "2-5 seconds"):
        assert stale not in text
    assert "model_json" in json.loads(cfg.content[0].text)
    result = json.loads(changed.content[0].text)
    assert result["success"] and result["running"]["max_num_seqs"] == 24
    assert json.loads(model_json.read_text())["max_num_seqs"] == 24
    assert not json.loads(bad.content[0].text)["success"]


def test_mcp_session_is_refused_without_control_token(agent):
    base, _ = agent
    with pytest.raises(BaseException):
        asyncio.run(_mcp(base, READ))


def test_loop_runs_without_any_client_call_and_logs_decisions(agent):
    base, _ = agent
    deadline = time.time() + 10
    while time.time() < deadline:
        decisions = httpx.get(base + "/autonomic/decisions", headers=auth(READ)).json()
        if any(d.get("state") == "serving" for d in decisions):
            break
        time.sleep(0.2)
    d = [d for d in decisions if d.get("state") == "serving"][-1]
    assert d["mode"] == "dry-run" and d["inputs"]["model_ready"] is True and d["proposal"] is not None
    st = httpx.get(base + "/autonomic", headers=auth(READ)).json()
    assert st["mode"] == "dry-run" and st["policy"] == "rules" and st["slo"]["ttft_p95_s"] == 1.0
    assert 'autonomic_mode{mode="dry-run"} 1' in httpx.get(base + "/metrics/config").text


def test_kill_switch_endpoint(agent):
    base, _ = agent
    assert httpx.post(base + "/autonomic/mode", json={"mode": "off"}, headers=auth(READ)).status_code == 403
    assert httpx.post(base + "/autonomic/mode", json={"mode": "bogus"}, headers=auth(CONTROL)).status_code == 422
    r = httpx.post(base + "/autonomic/mode", json={"mode": "off"}, headers=auth(CONTROL))
    assert r.status_code == 200 and r.json() == {"mode": "off", "previous": "dry-run"}
    assert httpx.get(base + "/autonomic", headers=auth(READ)).json()["mode"] == "off"
    httpx.post(base + "/autonomic/mode", json={"mode": "dry-run"}, headers=auth(CONTROL))


async def _propose(base):
    async with httpx.AsyncClient(headers=auth(CONTROL), timeout=60) as http:
        async with streamable_http_client(f"{base}/mcp", http_client=http) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                return await session.call_tool("propose_config", {"max_num_seqs": 64, "reason": "test"})


def test_propose_config_is_ignored_unless_the_policy_is_llm(agent):
    base, model_json = agent
    before = json.loads(model_json.read_text())["max_num_seqs"]
    out = json.loads(asyncio.run(_propose(base)).content[0].text)
    assert out["accepted"] is False and "rules" in out["message"]
    assert json.loads(model_json.read_text())["max_num_seqs"] == before
