"""Closed-loop run on the real engine: open-loop Poisson load at a fixed rate while the autonomic loop runs.

The load generator never waits for responses (open loop), so a slow engine builds a real queue. The same
seeded arrival trace can be replayed with the loop "on" or in "dry-run" (decides and logs, changes nothing:
the static baseline at the start config). Requests that fail or time out, including those that arrive
during a reload, are counted against the run.

    scripts/engine_up.sh up
    .venv-agent/bin/python scripts/closed_loop_run.py --mode dry-run --start-seqs 8 --rate 6 --duration 360
    .venv-agent/bin/python scripts/closed_loop_run.py --mode on      --start-seqs 8 --rate 6 --duration 360

This shows that the loop closes (observe, decide, act, verify) on a real engine. It is not the policy
comparison of Phase 4, which needs repetitions and the best static setting as the baseline.
"""

import argparse
import asyncio
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter

import httpx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "mcp_agent"))

from autonomic.config import EngineConfig, ModelJsonStore  # noqa: E402
from autonomic.controller import Controller, DecisionLog  # noqa: E402
from autonomic.executor import Executor, ExecutorSettings  # noqa: E402
from autonomic.guardrails import Guardrails, GuardrailSettings  # noqa: E402
from autonomic.monitor import Monitor  # noqa: E402
from autonomic.policy import SLO, RulesPolicy  # noqa: E402
from autonomic.triton import TritonClient  # noqa: E402

ENGINE = os.path.join(ROOT, ".engine")
HTTP, METRICS, VLLM = "http://localhost:18000", "http://localhost:18002/metrics", "http://localhost:18003/metrics"
PROMPTS = [
    "Classify the sentiment of this headline as positive, negative or neutral: {}",
    "Summarise in one sentence what this means for investors: {}",
]
HEADLINES = ["Shares jump after record quarterly revenue", "Bank cuts full-year guidance on weak lending",
             "Regulator opens probe into trading desk", "Retailer keeps dividend unchanged",
             "Chipmaker beats estimates as data-centre demand surges", "Airline warns of losses on fuel costs"]


def pct(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(q * len(xs)))], 3)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["on", "dry-run"], required=True)
    ap.add_argument("--start-seqs", type=int, default=8)
    ap.add_argument("--util", type=float, default=0.4)
    ap.add_argument("--rate", type=float, required=True, help="arrivals per second (Poisson)")
    ap.add_argument("--duration", type=float, default=360)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=120)
    ap.add_argument("--interval", type=float, default=10)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or os.path.join(ROOT, "results", f"closed_loop_{args.mode}_seqs{args.start_seqs}_rate{args.rate}.json")

    keys = dict(line.strip().split("=", 1) for line in open(os.path.join(ENGINE, "secrets.env")) if "=" in line)
    client = TritonClient(HTTP, "finance-qwen", admin_key=keys["ADMIN_KEY"], infer_key=keys["INFER_KEY"],
                          metrics_url=METRICS)
    store = ModelJsonStore(os.path.join(ENGINE, "repo", "finance-qwen", "1", "model.json"))
    ex = Executor(client, store, ExecutorSettings(load_timeout_s=240))
    start = EngineConfig(args.start_seqs, args.util)
    if EngineConfig.from_doc(store.read()) != start or not await client.model_ready():
        res = await ex.apply(start, reason="closed-loop run setup")
        assert res.success, res.to_dict()
    assert await ex.bootstrap()

    slo = SLO()
    log = DecisionLog(out.replace(".json", ".decisions.jsonl"))
    if os.path.exists(log.path):
        os.unlink(log.path)
    ctl = Controller(Monitor(client, VLLM, window_s=30, probe_every_s=10), ex, store, RulesPolicy(slo),
                     Guardrails(GuardrailSettings(mode=args.mode)), log, interval_s=args.interval)

    rng = random.Random(args.seed)
    arrivals, t = [], 0.0
    while True:
        t += rng.expovariate(args.rate)
        if t >= args.duration:
            break
        arrivals.append((t, rng.choice(PROMPTS).format(rng.choice(HEADLINES))))

    records = []
    http = httpx.AsyncClient(timeout=args.timeout, limits=httpx.Limits(max_connections=2000))
    url = f"{HTTP}/v2/models/finance-qwen/generate"
    headers = {"infer-key": keys["INFER_KEY"]}

    async def one(t_rel, prompt, t0):
        body = {"text_input": prompt, "parameters": {"max_tokens": args.max_tokens, "temperature": 0,
                                                      "ignore_eos": True}}
        sent = time.monotonic()
        rec = {"t": round(sent - t0, 3), "ok": False}
        try:
            r = await http.post(url, json=body, headers=headers)
            rec["status"] = r.status_code
            rec["ok"] = r.status_code == 200 and bool(r.json().get("text_output"))
        except httpx.HTTPError as e:
            rec["error"] = type(e).__name__
        rec["latency_s"] = round(time.monotonic() - sent, 3)
        records.append(rec)

    loop_task = asyncio.create_task(ctl.run())
    t0 = time.monotonic()
    tasks = []
    for t_rel, prompt in arrivals:
        delay = t0 + t_rel - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)
        tasks.append(asyncio.create_task(one(t_rel, prompt, t0)))
    await asyncio.gather(*tasks)
    loop_task.cancel()
    await http.aclose()
    end_cfg = EngineConfig.from_doc(store.read())

    decisions = list(log.recent)
    windows = []
    for w0 in range(0, int(args.duration), 30):
        rs = [r for r in records if w0 <= r["t"] < w0 + 30]
        ok = [r["latency_s"] for r in rs if r["ok"]]
        ds = [d for d in decisions if d.get("inputs") and w0 <= d["inputs"]["t"] - decisions[0]["inputs"]["t"] < w0 + 30]
        windows.append({"from_s": w0, "sent": len(rs), "ok": len(ok), "failed": len(rs) - len(ok),
                        "client_latency_p50_s": pct(ok, 0.5), "client_latency_p95_s": pct(ok, 0.95),
                        "engine_ttft_p95_s_max": max((d["inputs"]["ttft_p95_s"] for d in ds
                                                      if d["inputs"]["ttft_p95_s"] is not None), default=None),
                        "failures": dict(Counter(r.get("error") or f"HTTP {r.get('status')}" for r in rs if not r["ok"])),
                        "max_num_seqs": ds[-1]["current"]["max_num_seqs"] if ds and ds[-1].get("current") else None})
    actions = [{"tick": d["tick"], "state": d["state"], "action": d["action"], "outcome": d["outcome"],
                "verdict": (d.get("verdict") or {}).get("action"), "reason": d.get("reason"),
                "config": (d.get("verdict") or {}).get("config"),
                "downtime_s": (d.get("result") or {}).get("downtime_s")}
               for d in decisions if d["action"] != "none" or (d.get("verdict") or {}).get("action") in ("execute", "dry-run", "reject")]
    ok_lat = [r["latency_s"] for r in records if r["ok"]]
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True)
    report = {
        "what": "Closed-loop run on the real engine (open-loop Poisson load at a fixed rate)",
        "engine": "tritonserver 24.06-vllm-python-py3 (vllm_obs), vLLM 0.4.3, Qwen2-0.5B-Instruct GPTQ INT4",
        "gpu": gpu.stdout.strip(), "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "args": vars(args), "slo": {"ttft_p95_s": slo.ttft_p95_s, "tpot_p95_s": slo.tpot_p95_s},
        "start_config": start.__dict__, "end_config": end_cfg.__dict__,
        "requests": len(records), "ok": len(ok_lat), "failed": len(records) - len(ok_lat),
        "failures": dict(Counter(r.get("error") or f"HTTP {r.get('status')}" for r in records if not r["ok"])),
        "client_latency_s": {"p50": pct(ok_lat, 0.5), "p95": pct(ok_lat, 0.95), "p99": pct(ok_lat, 0.99)},
        "reloads": sum(1 for d in decisions if d["action"] in ("apply", "heal")),
        "reload_downtime_s": [d["result"]["downtime_s"] for d in decisions if d.get("result")],
        "windows_30s": windows, "actions": actions,
    }
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: report[k] for k in ("start_config", "end_config", "requests", "ok", "failed", "failures",
                                              "client_latency_s", "reloads", "reload_downtime_s")}, indent=1))
    for w in windows:
        print(w)
    for a in actions:
        print(a)


if __name__ == "__main__":
    asyncio.run(main())
