"""The agent adapting the engine to a traffic spike, on the real engine.

    scripts/engine_up.sh up
    .venv-agent/bin/python scripts/traffic_experiment.py      # ~7 min

The engine starts at max_num_seqs 8. Load: open-loop Poisson arrivals that go from quiet to busy and back
(default 60 s at 4 rps, 240 s at 16 rps, 60 s at 4 rps), 128 output tokens per request, streamed so TTFT and
TPOT are measured per request by the client. The autonomic loop runs every 10 s with the rules policy and
the production guardrails (hysteresis 3 ticks, cooldown 120 s, one doubling per change, at most 6 reloads
per hour) and may reload the engine. Every request counts, including those that fail during a reload.
Results: <out>/agent.json (30 s windows, changes) and agent.decisions.jsonl (the loop's decision log).
"""

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loadgen as L  # noqa: E402

sys.path.insert(0, os.path.join(L.ROOT, "mcp_agent"))
from autonomic.config import EngineConfig  # noqa: E402
from autonomic.controller import Controller, DecisionLog  # noqa: E402
from autonomic.guardrails import Guardrails, GuardrailSettings  # noqa: E402
from autonomic.monitor import Monitor  # noqa: E402
from autonomic.policy import SLO, RulesPolicy  # noqa: E402

OUT = os.environ.get("TRAFFIC_OUT", os.path.join(L.ROOT, "results", "traffic"))


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-seqs", type=int, default=8)
    ap.add_argument("--quiet-rps", type=float, default=4)
    ap.add_argument("--busy-rps", type=float, default=16)
    ap.add_argument("--quiet-s", type=float, default=60)
    ap.add_argument("--busy-s", type=float, default=240)
    ap.add_argument("--util", type=float, default=0.4)
    ap.add_argument("--timeout", type=float, default=120)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    schedule = [(a.quiet_s, a.quiet_rps), (a.busy_s, a.busy_rps), (a.quiet_s, a.quiet_rps)]

    client, store, ex = await L.ensure_config(EngineConfig(a.start_seqs, a.util), reason="traffic experiment: start")
    await L.wait_idle()
    log_path = os.path.join(OUT, "agent.decisions.jsonl")
    if os.path.exists(log_path):
        os.unlink(log_path)
    ctl = Controller(Monitor(client, "http://localhost:18003/metrics", window_s=30, probe_every_s=10), ex, store,
                     RulesPolicy(SLO()), Guardrails(GuardrailSettings(mode="on")), DecisionLog(log_path), interval_s=10)
    loop = asyncio.create_task(ctl.run())
    t_start = time.time()
    recs = await L.run_trace(L.make_trace(schedule, seed=a.seed, max_tokens=128), timeout_s=a.timeout)
    async with ex.lock:  # never stop the loop in the middle of a reload: that would leave the model unloaded
        loop.cancel()

    s = L.summarize(recs, L.RequestSLO())
    decisions = [json.loads(x) for x in open(log_path)] if os.path.exists(log_path) else []
    s["changes"] = [{"t_s": round(d["ts"] - t_start, 1), "action": d["action"],
                     "config": (d.get("verdict") or {}).get("config"), "reason": d.get("reason"),
                     "success": (d.get("result") or {}).get("success"),
                     "downtime_s": (d.get("result") or {}).get("downtime_s")}
                    for d in decisions if d["action"] in ("apply", "heal")]
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True)
    s.update({"what": __doc__.strip().splitlines()[0], "args": vars(a), "schedule": schedule,
              "request_slo": L.RequestSLO().__dict__, "gpu": gpu.stdout.strip(),
              "engine": "Triton 24.06 vllm_obs, vLLM 0.4.3, fine-tuned Qwen2-0.5B GPTQ INT4",
              "end_config": EngineConfig.from_doc(store.read()).__dict__, "date": time.strftime("%Y-%m-%d %H:%M:%S")})
    with open(os.path.join(OUT, "agent.json"), "w") as f:
        json.dump(s, f, indent=1)
    print(f"within SLO {s['slo_attainment']:.1%}, failed {s['failed']}/{s['requests']}, changes "
          f"{[(c['t_s'], c['config'], c['downtime_s']) for c in s['changes']]}")


if __name__ == "__main__":
    asyncio.run(main())
