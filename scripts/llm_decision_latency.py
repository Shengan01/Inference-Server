"""Decision latency of the LLM policy on the CPU, on real inputs: every state the rules agent saw in the traffic
experiment is replayed through the local model (no engine changes are made).

    .venv-agent/bin/python scripts/llm_decision_latency.py results/traffic/agent_rep0.decisions.jsonl [out.json]

Writes results/llm_decision_latency.json: per state, the LLM's action and latency next to the rules policy's
proposal, plus whether Ollama kept the model on the CPU (`ollama ps`).
"""

import asyncio
import json
import os
import statistics
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "mcp_agent"))
import time  # noqa: E402

from autonomic.guardrails import GuardrailSettings  # noqa: E402
from llm_agent import OllamaDecider, describe, system_prompt  # noqa: E402


async def main(path, out_path=os.path.join(ROOT, "results", "llm_decision_latency.json"),
               model=os.environ.get("OLLAMA_MODEL", "qwen2.5:3b")):
    g = GuardrailSettings(mode="on")
    status_base = {"guardrails": {"seqs_bounds": g.seqs_bounds, "util_bounds": g.util_bounds, "cooldown_s": g.cooldown_s,
                                  "max_reloads_per_hour": g.max_reloads_per_hour},
                   "slo": {"ttft_p95_s": 1.0, "tpot_p95_s": 0.05}}
    decider = OllamaDecider(model)
    await decider(system_prompt(status_base), "warm-up: reply hold")  # load the model; not counted
    rows = []
    for line in open(path):
        d = json.loads(line)
        status = dict(status_base, last_decision=d, reloads_last_hour=d.get("reloads_last_hour"))
        described = describe(status)
        if described is None:
            continue
        t0 = time.monotonic()
        answer = await decider(system_prompt(status), described[0])
        rows.append({"tick": d["tick"], "ttft_p95_s": d["inputs"]["ttft_p95_s"], "waiting": d["inputs"].get("requests_waiting"),
                     "current": d["current"], "rules_proposal": (d.get("proposal") or {}).get("config"),
                     "llm_action": answer.get("action"), "llm_reason": answer.get("reason"),
                     "latency_s": round(time.monotonic() - t0, 2)})
        print(rows[-1], flush=True)
    ps = subprocess.run(["ollama", "ps"], capture_output=True, text=True).stdout
    lat = sorted(r["latency_s"] for r in rows)
    out = {"model": model, "options": "temperature 0, num_gpu 0, num_ctx 2048, JSON schema output",
           "source": path, "decisions": len(rows), "ollama_ps": ps.strip(),
           "latency_s": {"median": statistics.median(lat), "p95": lat[int(0.95 * (len(lat) - 1))], "max": lat[-1]},
           "rows": rows}
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: out[k] for k in ("model", "decisions", "latency_s", "ollama_ps")}, indent=1))


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:3]))
