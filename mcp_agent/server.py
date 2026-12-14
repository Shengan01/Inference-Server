"""
Autonomic agent for the Triton + vLLM engine: REST and MCP interface to a verified executor.

Every change of the engine goes through autonomic.executor.Executor: predict memory, unload, write
model.json, load, verify with a real generate request, roll back to the last known good config on any
failure. A change is reported as successful only after the verification request succeeded.

The autonomic loop (autonomic.controller.Controller) runs in this process from start-up, with no client
call: it observes the engine, heals it, and applies the policy's proposals through the guardrails.
AUTONOMIC_MODE: "on", "dry-run" (default: decide and log only) or "off" (kill switch: nothing executes,
monitoring and logging continue); POST /autonomic/mode changes it at runtime.

Authentication (auth.TokenAuth): GET /health and GET /metrics/config are open; GET /status and
GET /config, GET /autonomic and GET /autonomic/decisions need the read or control token; everything else, including the MCP endpoint /mcp, needs
the control token.
"""

import asyncio
import logging
import os
import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Optional

import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse, PlainTextResponse
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import BaseModel

from auth import TokenAuth
from autonomic.config import EngineConfig, ModelJsonStore
from autonomic.controller import Controller, DecisionLog
from autonomic.executor import ApplyResult, Executor, ExecutorSettings
from autonomic.external import ExternalProposalPolicy
from autonomic.guardrails import MODES, Guardrails, GuardrailSettings
from autonomic.monitor import Monitor
from autonomic.policy import SLO, RulesPolicy
from autonomic.triton import TritonClient
from tools.health import get_health_status

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

PROMETHEUS_URL = os.getenv("PROMETHEUS_URL", "http://prometheus-service:9090")
TRITON_URL = os.getenv("TRITON_URL", "http://triton-service:8000")
TRITON_METRICS_URL = os.getenv("TRITON_METRICS_URL", "http://triton-service:8002/metrics")
MODEL_NAME = os.getenv("MODEL_NAME", "finance-qwen")
MODEL_JSON_PATH = os.getenv("MODEL_JSON_PATH", f"/model_repository/{MODEL_NAME}/1/model.json")
ENGINE_METRICS_URL = os.getenv("ENGINE_METRICS_URL", "http://triton-service:8003/metrics")

# Named strategies change only max_num_seqs; gpu_memory_utilization is changed only on explicit request.
STRATEGIES = {"latency_optimized": 8, "balanced": 64, "aggressive": 512}

MCP_ALLOWED_HOSTS = os.getenv(
    "MCP_ALLOWED_HOSTS",
    "localhost,localhost:*,127.0.0.1:*,mcp-agent-service:*,"
    "mcp-agent-service.inference-monitoring.svc.cluster.local:*,inference.local,inference.local:*",
).split(",")

triton = TritonClient(TRITON_URL, MODEL_NAME, admin_key=os.getenv("TRITON_ADMIN_KEY") or None,
                      infer_key=os.getenv("TRITON_INFER_KEY") or None, metrics_url=TRITON_METRICS_URL)
store = ModelJsonStore(MODEL_JSON_PATH)
executor = Executor(triton, store, ExecutorSettings.from_env())

slo = SLO(float(os.getenv("SLO_TTFT_P95_S", "1.0")), float(os.getenv("SLO_TPOT_P95_S", "0.05")))


def _make_policy():
    """AUTONOMIC_POLICY: rules (default) | llm (proposals from the LLM agent over MCP)."""
    name = os.getenv("AUTONOMIC_POLICY", "rules")
    if name == "rules":
        return RulesPolicy(slo)
    if name == "llm":
        return ExternalProposalPolicy(max_age_s=float(os.getenv("EXTERNAL_PROPOSAL_MAX_AGE_S", "25")), name="llm")
    raise ValueError(f"AUTONOMIC_POLICY={name!r}: use rules or llm")


controller = Controller(
    Monitor(triton, ENGINE_METRICS_URL, window_s=float(os.getenv("AUTONOMIC_WINDOW_S", "30")),
            probe_every_s=float(os.getenv("AUTONOMIC_PROBE_EVERY_S", "10"))),
    executor, store, _make_policy(), Guardrails(GuardrailSettings.from_env()),
    DecisionLog(os.getenv("DECISION_LOG_PATH") or None),
    interval_s=float(os.getenv("AUTONOMIC_INTERVAL_S", "10")),
)


def _autonomic_status() -> dict:
    g = controller.guardrails.settings
    return {
        "mode": g.mode, "policy": controller.policy.name, "slo": asdict(slo), "interval_s": controller.interval_s,
        "guardrails": asdict(g), "reloads_last_hour": controller.guardrails.reloads_last_hour(controller.clock()),
        "last_decision": controller.last,
        "last_external_proposal": getattr(controller.policy, "last_submission", None),
    }


def _engine_config() -> dict:
    out = {"model_json": None, "last_known_good": None, "error": None}
    try:
        out["model_json"] = asdict(EngineConfig.from_doc(store.read()))
    except Exception as e:  # noqa: BLE001
        out["error"] = f"cannot read {MODEL_JSON_PATH}: {e}"
    lkg = store.read_lkg()
    out["last_known_good"] = asdict(EngineConfig.from_doc(lkg)) if lkg else None
    return out


async def _set_config(max_num_seqs: Optional[int], gpu_memory_utilization: Optional[float], reason: str) -> ApplyResult:
    try:
        current = EngineConfig.from_doc(store.read())
    except Exception as e:  # noqa: BLE001
        return ApplyResult(False, "read", f"cannot read model.json: {e}", reason=reason)
    cfg = EngineConfig(
        int(max_num_seqs) if max_num_seqs is not None else current.max_num_seqs,
        float(gpu_memory_utilization) if gpu_memory_utilization is not None else current.gpu_memory_utilization,
    )
    res = await executor.apply(cfg, reason=reason)
    if res.stage not in ("validate", "read", "memory_check"):
        controller.note_external_reload()  # cooldown and reload budget count every reload, not only the loop's
    return res


# ============================================
# MCP
# ============================================

mcp = FastMCP(
    name="Autonomic Inference Agent",
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=True, allowed_hosts=MCP_ALLOWED_HOSTS),
)

_CHANGE_NOTE = (
    "The change is applied by unloading the model, writing the vLLM engine arguments (model.json), loading it "
    "and sending a real generate request. The model serves nothing during the reload (measured about 10 s "
    "for Qwen2-0.5B on an RTX 4080 SUPER). If loading or the verification request fails, the last known good "
    "configuration is restored and verified, and success is false. The change is refused without unloading "
    "anything if the predicted GPU memory does not fit or GPU memory data is missing. One change runs at a time."
)


@mcp.tool(
    name="get_health_status",
    description=(
        "Current health from the engine's own metrics (vLLM, via Prometheus) and Triton model readiness. Returns: "
        "status (HEALTHY, WARNING, CRITICAL or UNKNOWN; UNKNOWN when data is missing), model_ready, ttft_p95_s "
        "(time to first token, seconds, p95 over the window), tpot_p95_s (time per output token, seconds, p95), "
        "requests_running, requests_waiting, kv_cache_usage (0-1), request_rate_rps, gpu_memory_used_fraction, "
        "slo (the latency targets the status is judged against) and missing (names of signals without data, "
        "reported as null). Read-only."
    ),
)
async def tool_get_health_status() -> dict:
    return await get_health_status(PROMETHEUS_URL, triton)


@mcp.tool(
    name="get_engine_config",
    description=(
        "The vLLM engine configuration: model_json (max_num_seqs and gpu_memory_utilization in model.json, the "
        "file the engine is loaded from) and last_known_good (the last configuration verified with a generate "
        "request). Read-only."
    ),
)
async def tool_get_engine_config() -> dict:
    return _engine_config()


@mcp.tool(
    name="reconfigure_server",
    description=(
        "Set vLLM's max_num_seqs (the maximum number of sequences processed concurrently; more requests wait in "
        "vLLM's queue) to a named value: latency_optimized = 8, balanced = 64, aggressive = 512. "
        "gpu_memory_utilization is not changed. " + _CHANGE_NOTE
    ),
)
async def tool_reconfigure_server(strategy: str) -> dict:
    if strategy not in STRATEGIES:
        return {"success": False, "stage": "validate", "message": f"unknown strategy {strategy!r}; use {list(STRATEGIES)}"}
    res = await _set_config(STRATEGIES[strategy], None, reason=f"mcp:reconfigure_server:{strategy}")
    return {**res.to_dict(), "strategy": strategy}


@mcp.tool(
    name="set_engine_config",
    description=(
        "Set vLLM engine arguments explicitly. max_num_seqs: integer 1-1024 (concurrent sequences). "
        "gpu_memory_utilization: optional, 0.10-0.90 (fraction of total GPU memory the engine may use for weights, "
        "activations and KV cache); omitted keeps the current value. Out-of-range values are rejected. " + _CHANGE_NOTE
    ),
)
async def tool_set_engine_config(max_num_seqs: int, gpu_memory_utilization: Optional[float] = None) -> dict:
    return (await _set_config(max_num_seqs, gpu_memory_utilization, reason="mcp:set_engine_config")).to_dict()


@mcp.tool(
    name="get_autonomic_status",
    description=(
        "State of the autonomic loop that runs in the agent: mode (on, dry-run or off), policy, SLO, guardrail "
        "settings, reloads in the last hour and the last decision (its inputs, proposal, guardrail verdict, "
        "action and outcome). Read-only; the mode cannot be changed through MCP."
    ),
)
async def tool_get_autonomic_status() -> dict:
    return _autonomic_status()


@mcp.tool(
    name="propose_config",
    description=(
        "Propose an engine configuration to the autonomic loop (only when its policy is llm). Nothing is applied "
        "by this call: on its next ticks the loop passes the proposal through its guardrails (bounds, one step "
        "of x2 or /2 for max_num_seqs and 0.1 for gpu_memory_utilization, the same proposal on several ticks "
        "in a row, cooldown after a reload, a reload budget per hour, mode) and only then reloads the engine, "
        "verified with a generate request and rolled back on failure. A proposal expires after "
        "EXTERNAL_PROPOSAL_MAX_AGE_S; then the loop holds. Omit both values to propose holding. "
        "reason: why, in one sentence; it is logged with the decision."
    ),
)
async def tool_propose_config(reason: str, max_num_seqs: Optional[int] = None,
                              gpu_memory_utilization: Optional[float] = None) -> dict:
    policy = controller.policy
    if not isinstance(policy, ExternalProposalPolicy):
        return {"accepted": False, "message": f"the loop's policy is {policy.name}, not llm: proposals are ignored"}
    if max_num_seqs is None and gpu_memory_utilization is None:
        policy.submit(None, reason[:300], source="mcp")
        return {"accepted": True, "proposal": None, "message": "hold recorded"}
    try:
        current = EngineConfig.from_doc(store.read())
        cfg = EngineConfig(int(max_num_seqs) if max_num_seqs is not None else current.max_num_seqs,
                           float(gpu_memory_utilization) if gpu_memory_utilization is not None
                           else current.gpu_memory_utilization)
    except Exception as e:  # noqa: BLE001
        return {"accepted": False, "message": f"cannot read the current config: {e}"}
    policy.submit(cfg, reason[:300], source="mcp", based_on=current)
    return {"accepted": True, "proposal": asdict(cfg),
            "message": "queued for the loop's guardrails; see get_autonomic_status for the verdict"}


@mcp.resource("config://current")
async def resource_current_config() -> str:
    import json

    return json.dumps(_engine_config())


# ============================================
# REST
# ============================================


@asynccontextmanager
async def lifespan(_: FastAPI):
    logger.info(f"Triton {TRITON_URL}, model {MODEL_NAME}, model.json {MODEL_JSON_PATH}, Prometheus {PROMETHEUS_URL}")
    if not os.getenv("AGENT_CONTROL_TOKEN"):
        logger.warning("AGENT_CONTROL_TOKEN not set: control endpoints and MCP refuse every request")
    if await executor.bootstrap():
        logger.info("running engine config verified and recorded as last known good")
    else:
        logger.warning("running engine not verified at start; last known good unchanged")
    loop_task = asyncio.create_task(controller.run())
    try:
        async with mcp.session_manager.run():  # a mounted sub-app does not get lifespan events
            yield
    finally:
        loop_task.cancel()


api = FastAPI(title="Autonomic Inference Agent", lifespan=lifespan)


def _http(res: ApplyResult) -> JSONResponse:
    if res.success:
        code = 200
    elif res.stage == "validate":
        code = 422
    elif not res.rolled_back and res.stage in ("read", "memory_check", "unload"):
        code = 409  # refused or aborted before anything was changed
    else:
        code = 502  # the engine failed; see rolled_back / rollback_ok
    return JSONResponse(res.to_dict(), status_code=code)


@api.get("/health")
async def health():
    return {"status": "healthy", "service": "mcp_agent"}


@api.get("/status")
async def status():
    return await get_health_status(PROMETHEUS_URL, triton)


@api.get("/config")
async def config():
    return _engine_config()


class StrategyRequest(BaseModel):
    strategy: str


@api.post("/reconfigure")
async def reconfigure(req: StrategyRequest):
    if req.strategy not in STRATEGIES:
        return JSONResponse({"success": False, "stage": "validate",
                             "message": f"unknown strategy {req.strategy!r}; use {list(STRATEGIES)}"}, status_code=422)
    return _http(await _set_config(STRATEGIES[req.strategy], None, reason=f"rest:reconfigure:{req.strategy}"))


class DynamicRequest(BaseModel):
    target_seqs: int
    gpu_memory: Optional[float] = None


@api.post("/reconfigure/dynamic")
async def reconfigure_dynamic(req: DynamicRequest):
    return _http(await _set_config(req.target_seqs, req.gpu_memory, reason="rest:reconfigure/dynamic"))


@api.get("/autonomic")
async def autonomic():
    return _autonomic_status()


@api.get("/autonomic/decisions")
async def autonomic_decisions(n: int = 50):
    return list(controller.log.recent)[-max(1, min(n, 500)):]


class ModeRequest(BaseModel):
    mode: str


@api.post("/autonomic/mode")
async def autonomic_mode(req: ModeRequest):
    """Kill switch and dry-run: "off" stops all autonomic execution (healing included), "dry-run" only logs."""
    if req.mode not in MODES:
        return JSONResponse({"error": f"mode must be one of {list(MODES)}"}, status_code=422)
    previous = controller.guardrails.settings.mode
    controller.guardrails.settings.mode = req.mode
    logger.warning(f"autonomic mode changed: {previous} -> {req.mode}")
    controller.log.write({"ts": time.time(), "policy": controller.policy.name, "state": "mode_change",
                          "action": "mode", "outcome": req.mode, "reason": f"{previous} -> {req.mode} via API"})
    return {"mode": req.mode, "previous": previous}


@api.get("/metrics/config")
async def metrics_config():
    """Engine config as Prometheus gauges, read from model.json (the file the engine is loaded from)."""
    cfg = _engine_config()
    running = cfg["model_json"] or {"max_num_seqs": -1, "gpu_memory_utilization": -1}
    lkg = cfg["last_known_good"] or {"max_num_seqs": -1, "gpu_memory_utilization": -1}
    return PlainTextResponse(
        "# HELP triton_config_max_num_seqs max_num_seqs in model.json\n# TYPE triton_config_max_num_seqs gauge\n"
        f"triton_config_max_num_seqs {running['max_num_seqs']}\n"
        "# HELP triton_config_gpu_memory gpu_memory_utilization in model.json\n# TYPE triton_config_gpu_memory gauge\n"
        f"triton_config_gpu_memory {running['gpu_memory_utilization']}\n"
        "# HELP autonomic_lkg_max_num_seqs max_num_seqs of the last known good config\n"
        "# TYPE autonomic_lkg_max_num_seqs gauge\n"
        f"autonomic_lkg_max_num_seqs {lkg['max_num_seqs']}\n"
        "# HELP autonomic_mode Autonomic mode (1 for the active one).\n# TYPE autonomic_mode gauge\n"
        + "".join(f'autonomic_mode{{mode="{m}"}} {int(m == controller.guardrails.settings.mode)}\n' for m in MODES)
        + controller.log.prometheus_text(),
        media_type="text/plain",
    )


# The MCP streamable HTTP endpoint is /mcp (through the Ingress, which strips its /mcp prefix: /mcp/mcp).
api.mount("/", mcp.streamable_http_app())
app = TokenAuth(api)


if __name__ == "__main__":
    uvicorn.run("server:app", host="0.0.0.0", port=5000, reload=False, log_level="info")
