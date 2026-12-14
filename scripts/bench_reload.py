#!/usr/bin/env python3
"""Reload downtime on the real engine: N verified changes through the Executor, alternating between two
configs, with per-stage timings. Downtime = from the unload request to the first verified generate.

    scripts/engine_up.sh up
    .venv-agent/bin/python scripts/bench_reload.py --n 20 --out results/reload_downtime.json
"""

import argparse
import asyncio
import json
import os
import platform
import statistics
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "mcp_agent"))

from autonomic.config import EngineConfig, ModelJsonStore  # noqa: E402
from autonomic.executor import Executor  # noqa: E402
from autonomic.triton import TritonClient  # noqa: E402


def summary(values):
    values = sorted(values)
    p95 = values[min(len(values) - 1, int(round(0.95 * (len(values) - 1))))]
    return {"n": len(values), "median": round(statistics.median(values), 3), "p95": round(p95, 3),
            "min": round(values[0], 3), "max": round(values[-1], 3)}


async def main(args):
    engine_dir = os.path.join(ROOT, ".engine")
    keys = dict(line.strip().split("=", 1) for line in open(os.path.join(engine_dir, "secrets.env")) if "=" in line)
    client = TritonClient("http://localhost:18000", "finance-qwen", keys["ADMIN_KEY"], keys["INFER_KEY"],
                          "http://localhost:18002/metrics")
    store = ModelJsonStore(os.path.join(engine_dir, "repo", "finance-qwen", "1", "model.json"))
    ex = Executor(client, store)
    configs = [EngineConfig(64, 0.4), EngineConfig(32, 0.4)]
    runs = []
    for i in range(args.n):
        res = await ex.apply(configs[i % 2], reason="reload benchmark")
        runs.append({"i": i, "success": res.success, "stage": res.stage, "downtime_s": res.downtime_s,
                     "timings_s": res.details.get("timings_s", {})})
        print(f"{i:2d} {res.success} downtime={res.downtime_s} {res.details.get('timings_s')}", flush=True)
    ok = [r for r in runs if r["success"]]
    stages = {}
    for name in ("unloaded", "gpu_released", "load_returned", "verified"):
        stages[name] = summary([r["timings_s"][name] for r in ok if name in r["timings_s"]])
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True)
    report = {
        "what": "Downtime of one verified reload (unload request -> first successful generate), real engine",
        "engine": "tritonserver 24.06-vllm-python-py3, vLLM 0.4.3, Qwen2-0.5B-Instruct GPTQ INT4, enforce_eager",
        "gpu": gpu.stdout.strip(), "host": platform.node(), "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "configs": "alternating max_num_seqs 64 / 32, gpu_memory_utilization 0.4",
        "successes": len(ok), "attempts": len(runs),
        "downtime_s": summary([r["downtime_s"] for r in ok]),
        "stage_marks_s": stages, "runs": runs,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: report[k] for k in ("successes", "attempts", "downtime_s", "stage_marks_s")}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--out", default=os.path.join(ROOT, "results", "reload_downtime.json"))
    asyncio.run(main(p.parse_args()))
