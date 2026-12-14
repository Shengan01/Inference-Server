"""Evaluate the model Triton is serving on the held-out validation split (greedy, strict parsing).

    scripts/engine_up.sh up
    .venv-agent/bin/python scripts/eval_sentiment.py --label base-gptq
    .venv-agent/bin/python scripts/eval_sentiment.py --compare results/eval/base-gptq.json results/eval/ft-gptq.json

Every example goes through the same served endpoint the clients use. Raw outputs are stored so that any
two runs can be compared on the same examples (paired bootstrap).
"""

import argparse
import asyncio
import csv
import json
import os
import sys
import time

import httpx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "training"))

from sentiment import LABELS, chat_prompt, metrics, paired_bootstrap, parse_label  # noqa: E402

DATASET = "zeroshot/twitter-financial-news-sentiment"
REVISION = "ccbe24de388e287beb92dd393a335c376b350ac3"


def dataset_file(name: str) -> str:
    hub = os.path.expanduser(os.getenv("HF_HUB_CACHE", "~/.cache/huggingface/hub"))
    path = os.path.join(hub, "datasets--zeroshot--twitter-financial-news-sentiment", "snapshots", REVISION, name)
    if not os.path.exists(path):
        raise SystemExit(f"{path} missing: huggingface-cli download {DATASET} --repo-type dataset --revision {REVISION}")
    return path


def load_split(name: str):
    with open(dataset_file(name)) as f:
        return [(r["text"], int(r["label"])) for r in csv.DictReader(f)]


async def evaluate(args):
    engine = os.path.join(ROOT, ".engine")
    keys = dict(line.strip().split("=", 1) for line in open(os.path.join(engine, "secrets.env")) if "=" in line)
    rows = load_split("sent_valid.csv")[: args.limit or None]
    order = tuple(args.label_order.split(",")) if args.label_order else LABELS
    assert sorted(order) == sorted(LABELS), order
    sem = asyncio.Semaphore(args.concurrency)
    outputs = [None] * len(rows)
    url = f"{args.url}/v2/models/finance-qwen/generate"
    async with httpx.AsyncClient(timeout=120) as http:
        async def one(i, text):
            body = {"text_input": chat_prompt(text, order), "exclude_input_in_output": True,
                    "parameters": {"max_tokens": 4, "temperature": 0}}
            async with sem:
                for attempt in range(3):
                    r = await http.post(url, json=body, headers={"infer-key": keys["INFER_KEY"]})
                    if r.status_code == 200:
                        outputs[i] = r.json()["text_output"]
                        return
                    await asyncio.sleep(1 + attempt)
                raise RuntimeError(f"generate failed for example {i}: HTTP {r.status_code} {r.text[:200]}")
        t0 = time.monotonic()
        await asyncio.gather(*(one(i, t) for i, (t, _) in enumerate(rows)))
        elapsed = time.monotonic() - t0
    gold = [g for _, g in rows]
    pred = [parse_label(o) for o in outputs]
    model_json = json.load(open(os.path.join(engine, "repo", "finance-qwen", "1", "model.json")))
    report = {
        "label": args.label, "dataset": DATASET, "revision": REVISION, "split": "validation",
        "served_model": model_json.get("model"), "engine_args": model_json,
        "prompt": chat_prompt("{tweet}", order), "decoding": {"temperature": 0, "max_tokens": 4},
        "date": time.strftime("%Y-%m-%d %H:%M:%S"), "elapsed_s": round(elapsed, 1),
        "metrics": metrics(gold, pred),
        "majority_baseline": metrics(gold, [LABELS.index("neutral")] * len(gold)),
        "outputs": outputs,
    }
    out = args.out or os.path.join(ROOT, "results", "eval", f"{args.label}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=1)
    m = report["metrics"]
    print(f"{args.label}: n={m['n']} accuracy={m['accuracy']:.4f} macro_f1={m['macro_f1']:.4f} "
          f"unparseable={m['unparseable']} ({elapsed:.0f} s) -> {out}")


def compare(paths):
    runs = [json.load(open(p)) for p in paths]
    gold = [g for _, g in load_split("sent_valid.csv")][: runs[0]["metrics"]["n"]]
    base = runs[0]
    table = []
    for r in runs:
        pred = [parse_label(o) for o in r["outputs"]]
        row = {"label": r["label"], "served_model": r["served_model"], "accuracy": round(r["metrics"]["accuracy"], 4),
               "macro_f1": round(r["metrics"]["macro_f1"], 4), "unparseable": r["metrics"]["unparseable"]}
        if r is not base:
            bpred = [parse_label(o) for o in base["outputs"]]
            row["vs_" + base["label"]] = {m: paired_bootstrap(gold, bpred, pred, m) for m in ("accuracy", "macro_f1")}
        table.append(row)
    maj = base["majority_baseline"]
    summary = {"dataset": base["dataset"], "split": "validation", "n": len(gold),
               "majority_baseline": {"accuracy": round(maj["accuracy"], 4), "macro_f1": round(maj["macro_f1"], 4)},
               "runs": table}
    print(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--label")
    ap.add_argument("--url", default="http://localhost:18000")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--label-order", help="order the options are listed in, e.g. neutral,bullish,bearish")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--out")
    ap.add_argument("--compare", nargs="+", help="eval files; the first is the reference")
    ap.add_argument("--summary-out", default=os.path.join(ROOT, "results", "eval.json"))
    a = ap.parse_args()
    if a.compare:
        s = compare(a.compare)
        with open(a.summary_out, "w") as f:
            json.dump(s, f, indent=1)
    else:
        if not a.label:
            raise SystemExit("--label is required")
        asyncio.run(evaluate(a))
