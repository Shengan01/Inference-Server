"""The agent adapting the engine to a traffic spike, on the real engine (optionally next to fixed caps).

    scripts/engine_up.sh up
    .venv-agent/bin/python scripts/traffic_experiment.py                       # the agent, ~7 min
    .venv-agent/bin/python scripts/traffic_experiment.py --arms static-8 static-256 agent   # + fixed caps, ~20 min

Load: open-loop Poisson arrivals that step from quiet to busy and back (default 60 s at 4 rps, 240 s at
16 rps, 60 s at 4 rps), 128 output tokens per request, streamed so TTFT and TPOT are measured per request
by the client. The same seeded trace is replayed for every arm within a repetition.

Arms (default: agent only):
- static-8: the engine stays at max_num_seqs 8 (a setting tuned for the quiet phase).
- static-256: the engine stays at max_num_seqs 256 (the largest cap tried; it reserves no more memory).
- agent: starts at 8; the rules policy with the production guardrails (hysteresis 3 ticks, cooldown 120 s,
  one doubling per change, at most 6 reloads per hour) runs every 10 s and may reload the engine.
Arms run in a rotated order within each repetition. Every request counts, including those that fail or are
late because of a reload the agent caused. Results: results/traffic/<arm>_rep<N>.json and summary.json.
"""

import argparse
import asyncio
import json
import os
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loadgen as L  # noqa: E402
from static_sweep import wait_idle  # noqa: E402

sys.path.insert(0, os.path.join(L.ROOT, "mcp_agent"))
from autonomic.config import EngineConfig  # noqa: E402
from autonomic.controller import Controller, DecisionLog  # noqa: E402
from autonomic.guardrails import Guardrails, GuardrailSettings  # noqa: E402
from autonomic.monitor import Monitor  # noqa: E402
from autonomic.policy import SLO, RulesPolicy  # noqa: E402

OUT = os.environ.get("TRAFFIC_OUT", os.path.join(L.ROOT, "results", "traffic"))
ARMS = {"static-8": (8, False), "static-256": (256, False), "agent": (8, True)}


async def run_arm(arm, schedule, args, rep):
    seqs, adaptive = ARMS[arm]
    client, store, ex = await L.ensure_config(EngineConfig(seqs, args.util), reason=f"traffic experiment: {arm}")
    await wait_idle()
    log_path = os.path.join(OUT, f"{arm}_rep{rep}.decisions.jsonl")
    if os.path.exists(log_path):
        os.unlink(log_path)
    loop = None
    if adaptive:
        ctl = Controller(Monitor(client, "http://localhost:18003/metrics", window_s=30, probe_every_s=10), ex, store,
                         RulesPolicy(SLO()), Guardrails(GuardrailSettings(mode="on")), DecisionLog(log_path),
                         interval_s=10)
        loop = asyncio.create_task(ctl.run())
    trace = L.make_trace(schedule, seed=args.seed + rep, max_tokens=128)
    t_start = time.time()
    recs = await L.run_trace(trace, timeout_s=args.timeout)
    if loop:
        async with ex.lock:  # never stop the loop in the middle of a reload: that would leave the model unloaded
            loop.cancel()
    s = L.summarize(recs, L.RequestSLO())
    decisions = [json.loads(x) for x in open(log_path)] if os.path.exists(log_path) else []
    changes = [{"t_s": round(d["ts"] - t_start, 1), "action": d["action"],
                "config": (d.get("verdict") or {}).get("config"), "reason": d.get("reason"),
                "success": (d.get("result") or {}).get("success"), "downtime_s": (d.get("result") or {}).get("downtime_s")}
               for d in decisions if d["action"] in ("apply", "heal")]
    s.update({"arm": arm, "rep": rep, "schedule": schedule, "end_config": EngineConfig.from_doc(store.read()).__dict__,
              "changes": changes, "date": time.strftime("%Y-%m-%d %H:%M:%S")})
    with open(os.path.join(OUT, f"{arm}_rep{rep}.json"), "w") as f:
        json.dump(s, f, indent=1)
    busy = [w["slo_attainment"] for w in s["windows"] if w["sent"] and schedule[0][0] <= w["from_s"] < schedule[0][0] + schedule[1][0]]
    print(f"{arm:10s} rep {rep}: SLO {s['slo_attainment']:.3f} failed {s['failed']:4d}/{s['requests']} "
          f"TTFT p95 {s['ttft_s']['p95']} s | busy windows {busy} | changes "
          f"{[(c['t_s'], c['config'], c['downtime_s']) for c in changes]}", flush=True)
    return s


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--arms", nargs="+", default=["agent"], choices=list(ARMS))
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
    runs = {arm: [] for arm in a.arms}
    for rep in range(a.reps):
        k = rep % len(a.arms)
        for arm in a.arms[k:] + a.arms[:k]:
            runs[arm].append(await run_arm(arm, schedule, a, rep))
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True)

    def stats(xs):
        xs = sorted(xs)
        q = statistics.quantiles(xs, n=4) if len(xs) > 1 else [xs[0]] * 3
        return {"median": round(statistics.median(xs), 4), "iqr": [round(q[0], 4), round(q[2], 4)], "all": xs}

    summary = {"what": __doc__.strip().splitlines()[0], "args": vars(a), "schedule": schedule,
               "request_slo": L.RequestSLO().__dict__, "gpu": gpu.stdout.strip(),
               "engine": "Triton 24.06 vllm_obs, vLLM 0.4.3, fine-tuned Qwen2-0.5B GPTQ INT4", "arms": {}}
    for arm, rs in runs.items():
        summary["arms"][arm] = {"slo_attainment": stats([r["slo_attainment"] for r in rs]),
                                "failed": stats([r["failed"] for r in rs]),
                                "ttft_p95_s": stats([r["ttft_s"]["p95"] or 0 for r in rs]),
                                "reloads": stats([len(r["changes"]) for r in rs]),
                                "downtime_s": stats([sum(c["downtime_s"] or 0 for c in r["changes"]) for r in rs])}
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary["arms"], indent=1))


if __name__ == "__main__":
    asyncio.run(main())
