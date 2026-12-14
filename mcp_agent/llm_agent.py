"""LLM policy as an MCP client: read the loop's state over MCP, ask a local model, propose over MCP.

    OLLAMA_MODEL=qwen2.5:3b AGENT_URL=http://localhost:8080 AGENT_CONTROL_TOKEN=... python mcp_agent/llm_agent.py

The agent only reads (get_autonomic_status) and proposes (propose_config). It never calls the tools that
change the engine directly: whatever it proposes passes the loop's guardrails and executor like any other
policy's proposal. The model runs on the CPU (Ollama with num_gpu=0), so it cannot take GPU memory from
the engine it controls, and it does not depend on that engine to think. Each decision's latency is logged.

The model chooses one action from a fixed list with a one-sentence reason (JSON constrained by a schema).
The prompt explains what each knob can and cannot fix and what a reload costs. A first version without the
"cannot" facts chose "lower memory" in 22 of 31 real states, mostly healthy ones (SPEC §7).
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from typing import Callable, Dict, Optional, Tuple

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from autonomic.config import EngineConfig  # noqa: E402

ACTIONS = ("hold", "seqs_up", "seqs_down", "util_up", "util_down")


def apply_action(action: str, current: EngineConfig) -> EngineConfig:
    """One step of a named action. The loop's guardrails still clamp it to the bounds."""
    s, u = current.max_num_seqs, current.gpu_memory_utilization
    s = {"seqs_up": s * 2, "seqs_down": max(1, s // 2)}.get(action, s)
    u = {"util_up": round(u + 0.1, 2), "util_down": round(u - 0.1, 2)}.get(action, u)
    return EngineConfig(s, u)

SYSTEM = """You control a vLLM inference engine serving a small language model on one GPU.
Every 10 seconds you see its recent latency and queue, and you choose one action.

Service level objective (SLO), as p95 over the last 30 seconds:
- TTFT (time to first token) at most {ttft} s
- TPOT (time per output token) at most {tpot_ms} ms

Knobs:
- max_num_seqs: how many requests the engine processes at the same time ({seqs_lo} to {seqs_hi}).
  Requests beyond it wait in a queue, which raises TTFT. Processing more at once makes each token slower
  (TPOT rises).
- gpu_memory_utilization: share of GPU memory for the engine ({util_lo} to {util_hi}); most of it is KV
  cache. When the KV cache is full, requests wait even below max_num_seqs.

What each knob can and cannot fix:
- Requests waiting while "running" equals max_num_seqs and the KV cache is not nearly full: the cap
  causes the queue.
- Raising gpu_memory_utilization helps only when the KV cache is nearly full (above about 90%).
- Lowering gpu_memory_utilization never makes anything faster; it only gives memory back to the GPU.
- Lowering max_num_seqs only helps when TPOT is over the SLO.
- When TTFT and TPOT are both within the SLO there is nothing to fix, and every change costs a reload.

Cost of acting: every change reloads the engine. During a reload (about 10 to 40 seconds under load) every
request fails. The loop only applies a change you propose on several ticks in a row, waits at least
{cooldown} s between reloads and allows at most {budget} reloads per hour.

Actions: hold, seqs_up (max_num_seqs x2), seqs_down (max_num_seqs /2), util_up (+0.1), util_down (-0.1).
Answer with JSON: {{"action": one of the actions, "reason": one sentence}}."""

SCHEMA = {"type": "object", "properties": {"action": {"type": "string", "enum": list(ACTIONS)},
                                           "reason": {"type": "string"}},
          "required": ["action", "reason"]}


def describe(status: dict) -> Optional[Tuple[str, EngineConfig]]:
    """The user message for the model, or None when there is nothing to decide on (no data, not serving)."""
    last = status.get("last_decision") or {}
    obs, cur = last.get("inputs") or {}, last.get("current")
    if last.get("state") != "serving" or not cur or obs.get("ttft_p95_s") is None or obs.get("tpot_p95_s") is None:
        return None
    current = EngineConfig(cur["max_num_seqs"], cur["gpu_memory_utilization"])
    fmt = lambda v, k=1.0, d=3: "unknown" if v is None else f"{v * k:.{d}f}"  # noqa: E731
    msg = (f"Current config: max_num_seqs={current.max_num_seqs}, gpu_memory_utilization={current.gpu_memory_utilization}\n"
           f"TTFT p95: {fmt(obs['ttft_p95_s'])} s\nTPOT p95: {fmt(obs['tpot_p95_s'], 1000, 1)} ms\n"
           f"Requests running: {fmt(obs.get('requests_running'), d=0)}, waiting: {fmt(obs.get('requests_waiting'), d=0)}\n"
           f"KV cache usage: {fmt(obs.get('kv_cache_usage'), 100, 0)}%\n"
           f"Arrival rate: {fmt(obs.get('request_rate_rps'), d=1)} requests/s\n"
           f"Reloads in the last hour: {status.get('reloads_last_hour')}\n"
           f"Last loop verdict: {(last.get('verdict') or {}).get('action')} ({last.get('reason', '')[:160]})")
    return msg, current


class OllamaDecider:
    """Local model through Ollama, kept on the CPU (num_gpu=0)."""

    def __init__(self, model: str, url: str = "http://localhost:11434", timeout_s: float = 60.0, threads: int = 0):
        self.model, self.url, self.timeout_s, self.threads = model, url, timeout_s, threads

    async def __call__(self, system: str, user: str) -> Dict:
        options = {"temperature": 0, "num_gpu": 0, "num_ctx": 2048}
        if self.threads:
            options["num_thread"] = self.threads
        async with httpx.AsyncClient(timeout=self.timeout_s) as http:
            r = await http.post(f"{self.url}/api/chat", json={
                "model": self.model, "stream": False, "format": SCHEMA, "options": options, "keep_alive": "30m",
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
        r.raise_for_status()
        return json.loads(r.json()["message"]["content"])


def system_prompt(status: dict) -> str:
    g, slo = status["guardrails"], status["slo"]
    (seqs_lo, seqs_hi), (util_lo, util_hi) = g["seqs_bounds"], g["util_bounds"]
    return SYSTEM.format(ttft=slo["ttft_p95_s"], tpot_ms=round(slo["tpot_p95_s"] * 1000), seqs_lo=seqs_lo,
                         seqs_hi=seqs_hi, util_lo=util_lo, util_hi=util_hi,
                         cooldown=int(g["cooldown_s"]), budget=g["max_reloads_per_hour"])


async def decide_once(session: ClientSession, decider: Callable, log: Optional[list] = None) -> Dict:
    status = json.loads((await session.call_tool("get_autonomic_status", {})).content[0].text)
    described = describe(status)
    rec: Dict = {"t": time.time(), "tick": (status.get("last_decision") or {}).get("tick")}
    if described is None:
        rec.update(action="hold", reason="no latency data or not serving: nothing to decide", llm_latency_s=None)
        await session.call_tool("propose_config", {"reason": rec["reason"]})
    else:
        user, current = described
        t0 = time.monotonic()
        try:
            answer = await decider(system_prompt(status), user)
            action = answer.get("action") if answer.get("action") in ACTIONS else "hold"
            reason = str(answer.get("reason", ""))[:240] or "(no reason given)"
        except Exception as e:  # noqa: BLE001 - a failed model call must not move the engine
            action, reason = "hold", f"model call failed: {type(e).__name__}: {e}"[:240]
        rec["llm_latency_s"] = round(time.monotonic() - t0, 3)
        target = apply_action(action, current)
        rec.update(action=action, reason=reason, current=current.__dict__)
        if action == "hold" or target == current:
            await session.call_tool("propose_config", {"reason": f"{action}: {reason}"})
        else:
            rec["proposal"] = target.__dict__
            await session.call_tool("propose_config", {"reason": f"{action}: {reason}", **target.__dict__})
    if log is not None:
        log.append(rec)
    return rec


async def run(agent_url: str, token: str, decider: Callable, interval_s: float = 10.0,
              log_path: Optional[str] = None, stop: Optional[asyncio.Event] = None) -> None:
    async with httpx.AsyncClient(headers={"Authorization": f"Bearer {token}"}, timeout=120) as http:
        async with streamable_http_client(f"{agent_url}/mcp", http_client=http) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                while not (stop and stop.is_set()):
                    t0 = time.monotonic()
                    rec = await decide_once(session, decider)
                    if log_path:
                        with open(log_path, "a") as f:
                            f.write(json.dumps(rec) + "\n")
                    await asyncio.sleep(max(0.0, interval_s - (time.monotonic() - t0)))


async def run_forever(agent_url: str, token: str, decider: Callable, stop: Optional[asyncio.Event] = None,
                      backoff_s: float = 5.0, **kwargs) -> None:
    """Keep the agent running across lost connections (agent server restarts, network errors). While it is
    disconnected it proposes nothing, so the loop's mailbox goes stale and the loop holds."""
    while not (stop and stop.is_set()):
        try:
            await run(agent_url, token, decider, stop=stop, **kwargs)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - reconnect on any failure
            print(f"llm agent: connection lost ({type(e).__name__}: {e}); retrying in {backoff_s} s", file=sys.stderr)
            await asyncio.sleep(backoff_s)


if __name__ == "__main__":
    asyncio.run(run_forever(os.getenv("AGENT_URL", "http://localhost:8080"), os.environ["AGENT_CONTROL_TOKEN"],
                    OllamaDecider(os.getenv("OLLAMA_MODEL", "qwen2.5:3b"), os.getenv("OLLAMA_URL", "http://localhost:11434"),
                                  threads=int(os.getenv("OLLAMA_THREADS", "0"))),
                    interval_s=float(os.getenv("LLM_INTERVAL_S", "10")), log_path=os.getenv("LLM_LOG_PATH")))
