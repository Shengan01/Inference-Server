"""Static sweep on the real engine: each fixed config under the same seeded open-loop load.

    .venv-agent/bin/python scripts/static_sweep.py --seqs 8 16 32 64 128 256 512 --rates 8 16 32 64

Writes one summary per (config, rate) to results/sweep/ and prints a table of SLO attainment
(the share of requests with TTFT <= 1 s and TPOT <= 50 ms; failures count as misses).
"""

import argparse
import asyncio
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loadgen as L  # noqa: E402

sys.path.insert(0, os.path.join(L.ROOT, "mcp_agent"))
from autonomic.config import EngineConfig  # noqa: E402
from autonomic.monitor import SignalWindow, parse_engine_metrics  # noqa: E402

VLLM_METRICS = "http://localhost:18003/metrics"


async def sample_signals(out, every_s=10.0, window_s=30.0):
    """What the controller's Monitor would see each tick: windowed engine signals, every `every_s`."""
    import httpx

    win = SignalWindow(window_s)
    t0 = time.monotonic()
    async with httpx.AsyncClient(timeout=3) as http:
        while True:
            try:
                r = await http.get(VLLM_METRICS)
                win.add(parse_engine_metrics(r.text, time.monotonic()))
                out.append({"t": round(time.monotonic() - t0, 1), **win.signals()})
            except httpx.HTTPError:
                out.append({"t": round(time.monotonic() - t0, 1), "error": "metrics unavailable"})
            await asyncio.sleep(every_s)


async def wait_idle(timeout_s=600.0):
    """Wait until the engine has nothing running or waiting, so one point's backlog never leaks into the next."""
    import httpx

    t0 = time.monotonic()
    async with httpx.AsyncClient(timeout=3) as http:
        while time.monotonic() - t0 < timeout_s:
            try:
                snap = parse_engine_metrics((await http.get(VLLM_METRICS)).text, 0)
                if not (snap.running or 0) and not (snap.waiting or 0):
                    return round(time.monotonic() - t0, 1)
            except httpx.HTTPError:
                pass
            await asyncio.sleep(2)
    raise RuntimeError("engine did not drain")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", type=int, nargs="+", required=True)
    ap.add_argument("--utils", type=float, nargs="+", default=[0.4])
    ap.add_argument("--rates", type=float, nargs="+", required=True)
    ap.add_argument("--duration", type=float, default=60)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--prompt-words", type=int, default=0)
    ap.add_argument("--max-model-len", type=int, default=0, help="0 keeps the current value")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tag", default="sweep")
    a = ap.parse_args()
    outdir = os.path.join(L.ROOT, "results", "sweep")
    os.makedirs(outdir, exist_ok=True)
    slo = L.RequestSLO()
    rows = []
    for util in a.utils:
        for seqs in a.seqs:
            cfg = EngineConfig(seqs, util)
            await wait_idle()
            await L.ensure_config(cfg, reason=f"static sweep {cfg}")
            for rate in a.rates:
                trace = L.make_trace([(a.duration, rate)], seed=a.seed, max_tokens=a.max_tokens,
                                     prompt_words=a.prompt_words)
                t0 = time.time()
                signals = []
                sampler = asyncio.create_task(sample_signals(signals))
                recs = await L.run_trace(trace)
                sampler.cancel()
                s = L.summarize(recs, slo)
                s.update({"config": cfg.__dict__, "rate_rps": rate, "duration_s": a.duration,
                          "monitor_signals": signals, "max_tokens": a.max_tokens, "prompt_words": a.prompt_words, "seed": a.seed,
                          "date": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0))})
                name = f"{a.tag}_seqs{seqs}_util{util}_rate{rate}.json"
                with open(os.path.join(outdir, name), "w") as f:
                    json.dump(s, f, indent=1)
                row = (util, seqs, rate, s["slo_attainment"], s["failed"], s["ttft_s"]["p95"], s["tpot_s"]["p95"])
                rows.append(row)
                print("util %.2f seqs %4d rate %5.1f  SLO %.3f  failed %4d  TTFT p95 %s  TPOT p95 %s" % row, flush=True)
                s["drain_after_s"] = await wait_idle()
                with open(os.path.join(outdir, name), "w") as f:
                    json.dump(s, f, indent=1)


if __name__ == "__main__":
    asyncio.run(main())
