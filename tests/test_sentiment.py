"""The shared prompt, the strict label parser and the metrics of the sentiment evaluation."""

import pytest

from sentiment import LABELS, chat_prompt, metrics, paired_bootstrap, parse_label


def test_prompt_is_chatml_with_the_instruction_and_tweet():
    p = chat_prompt("$AAPL beats estimates")
    assert p.startswith("<|im_start|>system\n") and p.endswith("<|im_start|>assistant\n")
    assert "$AAPL beats estimates" in p and "bearish, bullish or neutral" in p


@pytest.mark.parametrize("out,expected", [
    ("bullish", 1), ("Bearish.", 0), (" Neutral\n", 2), ("NEUTRAL<|im_end|>", 2),
    ("bullish, because", 1),
    ("The sentiment is bullish", None),  # strict: the answer must be the first word
    ("positive", None), ("", None), ("bull", None),
])
def test_parse_is_strict(out, expected):
    assert parse_label(out) == expected


def test_metrics_count_unparseable_as_wrong():
    gold = [0, 1, 2, 2]
    pred = [0, 1, None, 2]
    m = metrics(gold, pred)
    assert m["accuracy"] == 0.75 and m["unparseable"] == 1
    assert m["confusion"]["neutral"]["unparseable"] == 1
    # per-class F1: bearish 1, bullish 1, neutral P=1 R=0.5 -> 2/3
    assert m["macro_f1"] == pytest.approx((1 + 1 + 2 / 3) / 3)


def test_majority_baseline_macro_f1():
    gold = [2] * 66 + [1] * 20 + [0] * 14
    m = metrics(gold, [2] * 100)
    assert m["accuracy"] == 0.66 and m["macro_f1"] == pytest.approx((0 + 0 + 2 * 0.66 / 1.66) / 3)


def test_paired_bootstrap_detects_a_clear_difference_and_not_noise():
    gold = [i % 3 for i in range(300)]
    good = list(gold)
    bad = [g if i % 2 else (g + 1) % 3 for i, g in enumerate(gold)]
    d = paired_bootstrap(gold, bad, good, "accuracy", n=500, seed=0)
    assert d["diff"] == pytest.approx(0.5) and d["ci95"][0] > 0.4
    same = paired_bootstrap(gold, good, good, "accuracy", n=200, seed=0)
    assert same["ci95"] == [0.0, 0.0]


def test_labels_match_the_dataset_card():
    assert LABELS == ("bearish", "bullish", "neutral")  # LABEL_0, LABEL_1, LABEL_2
