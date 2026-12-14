"""Health from the engine's own signals (vLLM metrics via Prometheus) plus Triton model readiness.

Triton's request duration does not cover generation for the decoupled vLLM model and Triton cannot see
vLLM's queue, so neither is used here. Missing data is reported as missing (None, status UNKNOWN), never
as healthy.
"""

import logging
import os
from typing import Any, Dict, Optional

import httpx

logger = logging.getLogger(__name__)

# Latency SLO (p95 over WINDOW). Placeholders until calibrated in Phase 2.
TTFT_SLO_S = float(os.getenv("SLO_TTFT_P95_S", "1.0"))
TPOT_SLO_S = float(os.getenv("SLO_TPOT_P95_S", "0.05"))
WINDOW = os.getenv("SIGNAL_WINDOW", "30s")

QUERIES = {
    "ttft_p95_s": f"histogram_quantile(0.95, sum by (le) (rate(vllm:time_to_first_token_seconds_bucket[{WINDOW}])))",
    "tpot_p95_s": f"histogram_quantile(0.95, sum by (le) (rate(vllm:time_per_output_token_seconds_bucket[{WINDOW}])))",
    "requests_running": "sum(vllm:num_requests_running)",
    "requests_waiting": "sum(vllm:num_requests_waiting)",
    "kv_cache_usage": "max(vllm:gpu_cache_usage_perc)",
    "request_rate_rps": f"sum(rate(vllm:time_to_first_token_seconds_count[{WINDOW}]))",
    "gpu_memory_used_fraction": "max(nv_gpu_memory_used_bytes / nv_gpu_memory_total_bytes)",
}


async def _query(client: httpx.AsyncClient, prometheus_url: str, expr: str) -> Optional[float]:
    try:
        r = await client.get(f"{prometheus_url}/api/v1/query", params={"query": expr})
        r.raise_for_status()
        result = r.json()["data"]["result"]
        if not result:
            return None
        value = float(result[0]["value"][1])
        return None if value != value or value in (float("inf"), float("-inf")) else value  # NaN/Inf: no data
    except (httpx.HTTPError, KeyError, ValueError, IndexError) as e:
        logger.warning(f"Prometheus query failed ({expr}): {e}")
        return None


def classify(signals: Dict[str, Any], model_ready: Optional[bool]) -> str:
    if model_ready is False:
        return "CRITICAL"
    ttft, tpot = signals.get("ttft_p95_s"), signals.get("tpot_p95_s")
    if ttft is None and tpot is None:
        # No traffic in the window gives no latency data; with a ready model and an idle engine that is fine.
        if model_ready and signals.get("requests_running") == 0 and signals.get("requests_waiting") == 0:
            return "HEALTHY"
        return "UNKNOWN"
    if (ttft or 0) > 2 * TTFT_SLO_S or (tpot or 0) > 2 * TPOT_SLO_S:
        return "CRITICAL"
    if (ttft or 0) > TTFT_SLO_S or (tpot or 0) > TPOT_SLO_S:
        return "WARNING"
    return "HEALTHY"


async def get_health_status(prometheus_url: str, triton=None) -> Dict[str, Any]:
    async with httpx.AsyncClient(timeout=10.0) as client:
        signals = {name: await _query(client, prometheus_url, expr) for name, expr in QUERIES.items()}
    model_ready = await triton.model_ready() if triton is not None else None
    return {
        "status": classify(signals, model_ready),
        "model_ready": model_ready,
        **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in signals.items()},
        "slo": {"ttft_p95_s": TTFT_SLO_S, "tpot_p95_s": TPOT_SLO_S, "window": WINDOW},
        "missing": [k for k, v in signals.items() if v is None],
    }
