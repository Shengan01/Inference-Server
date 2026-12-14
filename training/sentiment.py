"""Task definition shared by training and evaluation: prompt, labels, strict parsing, metrics.

Dataset: zeroshot/twitter-financial-news-sentiment (labels 0 Bearish, 1 Bullish, 2 Neutral). The official
`validation` split is held out for evaluation; only `train` is used for fine-tuning and GPTQ calibration.
Base and fine-tuned models get exactly the same prompt and greedy decoding.
"""

from __future__ import annotations

import random
import re
from typing import Dict, List, Optional, Sequence

LABELS = ("bearish", "bullish", "neutral")
SYSTEM = "You are a financial analyst."
DEFAULT_ORDER = LABELS


def instruction(order=DEFAULT_ORDER) -> str:
    return ("Classify the sentiment of this financial tweet for investors. "
            f"Answer with exactly one word: {order[0]}, {order[1]} or {order[2]}.")


def user_message(text: str, order=DEFAULT_ORDER) -> str:
    return f"{instruction(order)}\nTweet: {text}"


def chat_prompt(text: str, order=DEFAULT_ORDER) -> str:
    """Qwen2 ChatML, as the model's chat template renders it with add_generation_prompt=True.

    `order` only changes the order the options are listed in; it exists to measure how much the base
    model's answers depend on it. Training and the headline evaluation use the default order."""
    return (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
            f"<|im_start|>user\n{user_message(text, order)}<|im_end|>\n"
            "<|im_start|>assistant\n")


def parse_label(output: str) -> Optional[int]:
    """The first word of the answer must be one of the labels (case and trailing punctuation ignored)."""
    m = re.match(r"\s*([A-Za-z]+)", output or "")
    if not m:
        return None
    word = m.group(1).lower()
    return LABELS.index(word) if word in LABELS else None


def metrics(gold: Sequence[int], pred: Sequence[Optional[int]]) -> Dict:
    n = len(gold)
    correct = sum(1 for g, p in zip(gold, pred) if g == p)
    f1s = {}
    for k, name in enumerate(LABELS):
        tp = sum(1 for g, p in zip(gold, pred) if g == k and p == k)
        fp = sum(1 for g, p in zip(gold, pred) if g != k and p == k)
        fn = sum(1 for g, p in zip(gold, pred) if g == k and p != k)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s[name] = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    confusion = {g: {p: 0 for p in (*LABELS, "unparseable")} for g in LABELS}
    for g, p in zip(gold, pred):
        confusion[LABELS[g]][LABELS[p] if p is not None else "unparseable"] += 1
    return {
        "n": n, "accuracy": correct / n if n else 0.0, "macro_f1": sum(f1s.values()) / len(LABELS),
        "f1": f1s, "unparseable": sum(1 for p in pred if p is None), "confusion": confusion,
    }


def paired_bootstrap(gold: Sequence[int], pred_a: Sequence[Optional[int]], pred_b: Sequence[Optional[int]],
                     metric: str, n: int = 2000, seed: int = 0) -> Dict:
    """Difference b - a of a metric with a 95% percentile interval from resampling the same examples."""
    rng = random.Random(seed)
    idx = range(len(gold))
    diff = metrics(gold, pred_b)[metric] - metrics(gold, pred_a)[metric]
    samples: List[float] = []
    for _ in range(n):
        s = [rng.choice(idx) for _ in idx]
        g = [gold[i] for i in s]
        samples.append(metrics(g, [pred_b[i] for i in s])[metric] - metrics(g, [pred_a[i] for i in s])[metric])
    samples.sort()
    lo, hi = samples[int(0.025 * n)], samples[min(n - 1, int(0.975 * n))]
    return {"metric": metric, "diff": round(diff, 4), "ci95": [round(lo, 4), round(hi, 4)],
            "better": lo > 0, "worse": hi < 0}
