from tools.health import TPOT_SLO_S, TTFT_SLO_S, classify

IDLE = {"ttft_p95_s": None, "tpot_p95_s": None, "requests_running": 0.0, "requests_waiting": 0.0}


def test_missing_data_is_unknown_not_healthy():
    assert classify({k: None for k in IDLE}, model_ready=True) == "UNKNOWN"


def test_unready_model_is_critical_even_with_good_latency():
    assert classify({"ttft_p95_s": 0.1, "tpot_p95_s": 0.01}, model_ready=False) == "CRITICAL"


def test_idle_ready_engine_is_healthy():
    assert classify(IDLE, model_ready=True) == "HEALTHY"


def test_slo_breach_is_warning_and_double_breach_is_critical():
    assert classify({"ttft_p95_s": TTFT_SLO_S * 1.5, "tpot_p95_s": 0.0}, model_ready=True) == "WARNING"
    assert classify({"ttft_p95_s": 0.0, "tpot_p95_s": TPOT_SLO_S * 2.5}, model_ready=True) == "CRITICAL"
    assert classify({"ttft_p95_s": TTFT_SLO_S * 0.5, "tpot_p95_s": TPOT_SLO_S * 0.5}, model_ready=True) == "HEALTHY"
