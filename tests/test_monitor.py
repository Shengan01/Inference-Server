"""Monitor: engine signals over a rolling window, read directly from the engine's metrics endpoints."""

import pytest

from autonomic.monitor import EngineSnapshot, SignalWindow, histogram_quantile, parse_engine_metrics

LBL = 'model_name="/m"'


def vllm_text(ttft_buckets, ttft_count, tpot_buckets=None, tpot_count=0, running=0, waiting=0, kv=0.0):
    lines = [f"vllm:num_requests_running{{{LBL}}} {running}",
             f"vllm:num_requests_waiting{{{LBL}}} {waiting}",
             f"vllm:gpu_cache_usage_perc{{{LBL}}} {kv}"]
    for name, buckets, count in (("vllm:time_to_first_token_seconds", ttft_buckets, ttft_count),
                                 ("vllm:time_per_output_token_seconds", tpot_buckets or {}, tpot_count)):
        for le, c in buckets.items():
            lines.append(f'{name}_bucket{{{LBL},le="{le}"}} {c}')
        lines.append(f'{name}_bucket{{{LBL},le="+Inf"}} {count}')
        lines.append(f"{name}_count{{{LBL}}} {count}")
        lines.append(f"{name}_sum{{{LBL}}} 0")
    return "\n".join(lines) + "\n"


def test_parse_reads_gauges_and_cumulative_buckets():
    snap = parse_engine_metrics(vllm_text({"0.1": 3, "1.0": 8}, 10, running=4, waiting=2, kv=0.25), t=5.0)
    assert (snap.running, snap.waiting, snap.kv_cache_usage) == (4, 2, 0.25)
    assert snap.ttft_buckets == {0.1: 3, 1.0: 8, float("inf"): 10}
    assert snap.ttft_count == 10


def test_parse_without_engine_metrics_gives_none():
    snap = parse_engine_metrics("# nothing here\n", t=0.0)
    assert snap.running is None and snap.ttft_count is None


def test_histogram_quantile_interpolates_like_prometheus():
    # 10 observations: 3 <= 0.1, 5 in (0.1, 1.0], 2 above 1.0
    buckets = {0.1: 3, 1.0: 8, float("inf"): 10}
    assert histogram_quantile(0.5, buckets) == pytest.approx(0.1 + (5 - 3) / 5 * 0.9)
    assert histogram_quantile(0.95, buckets) == 1.0  # falls in +Inf: upper bound of the last finite bucket
    assert histogram_quantile(0.95, {0.1: 0, 1.0: 0, float("inf"): 0}) is None


def test_window_uses_only_requests_inside_the_window():
    w = SignalWindow(window_s=30)
    w.add(parse_engine_metrics(vllm_text({"0.1": 100, "1.0": 100}, 100), t=0))   # old fast requests
    w.add(parse_engine_metrics(vllm_text({"0.1": 100, "1.0": 100}, 110), t=40))  # 10 new slow ones (>1 s)
    w.add(parse_engine_metrics(vllm_text({"0.1": 100, "1.0": 100}, 120), t=45))
    sig = w.signals()
    assert sig["ttft_p95_s"] == 1.0  # only the slow requests of the last 30 s count
    assert sig["request_rate_rps"] == pytest.approx(10 / 5)  # 10 requests between t=40 and t=45


def test_window_without_requests_has_no_latency():
    w = SignalWindow(window_s=30)
    w.add(parse_engine_metrics(vllm_text({"0.1": 5}, 5), t=0))
    w.add(parse_engine_metrics(vllm_text({"0.1": 5}, 5), t=10))
    sig = w.signals()
    assert sig["ttft_p95_s"] is None and sig["request_rate_rps"] == 0


def test_engine_restart_resets_the_window():
    w = SignalWindow(window_s=30)
    w.add(parse_engine_metrics(vllm_text({"0.1": 50}, 50), t=0))
    w.add(parse_engine_metrics(vllm_text({"0.1": 1}, 1), t=10))  # counters went down: new engine
    sig = w.signals()
    assert sig["ttft_p95_s"] is None  # one snapshot of the new engine: no window yet
    w.add(parse_engine_metrics(vllm_text({"0.1": 3}, 3), t=15))
    assert w.signals()["ttft_p95_s"] == pytest.approx(0.1 * 0.95, rel=0.01)


def test_missing_metrics_clear_the_window():
    w = SignalWindow(window_s=30)
    w.add(parse_engine_metrics(vllm_text({"0.1": 5}, 5), t=0))
    w.add(EngineSnapshot(t=5))  # engine metrics unreachable
    sig = w.signals()
    assert sig["requests_running"] is None and sig["ttft_p95_s"] is None


def test_window_recovers_when_metrics_come_back_after_a_gap():
    w = SignalWindow(window_s=30)
    w.add(parse_engine_metrics(vllm_text({"0.1": 5}, 5), t=0))
    w.add(EngineSnapshot(t=5))  # engine unreachable
    w.add(parse_engine_metrics(vllm_text({"0.1": 9}, 9), t=10))  # back
    assert w.signals()["ttft_p95_s"] is None  # one snapshot since the gap: no window yet
    w.add(parse_engine_metrics(vllm_text({"0.1": 12}, 12), t=15))
    assert w.signals()["request_rate_rps"] == pytest.approx(3 / 5)


def test_samples_further_apart_than_the_window_still_give_signals():
    """Ticks can be delayed (a probe timing out under overload); one sample in the window is not 'no data'."""
    w = SignalWindow(window_s=30)
    w.add(parse_engine_metrics(vllm_text({"0.1": 0, "1.0": 0}, 0), t=0))
    w.add(parse_engine_metrics(vllm_text({"0.1": 0, "1.0": 0}, 400), t=40))  # 400 requests, all slower than 1 s
    sig = w.signals()
    assert sig["request_rate_rps"] == pytest.approx(10.0) and sig["ttft_p95_s"] == 1.0
