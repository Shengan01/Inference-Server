"""Triton Python-based backend "vllm_obs": the stock vLLM backend plus vLLM's own engine metrics, a
faster shutdown poll (see await_shutdown) and completion of cancelled requests (see generate).

Triton 24.06's vLLM backend (vLLM 0.4.3) reports no engine metrics, and Triton's own request duration
does not cover generation for this decoupled model. vLLM does keep its metrics (time to first token,
time per output token, running and waiting requests, KV cache usage) in prometheus_client's default
registry inside this stub process. This backend runs the stock backend unchanged and serves that
registry on VLLM_METRICS_PORT (default 8003).

During a reload the previous stub process can still hold the port for a moment, so binding is retried
in a background thread and a failure to bind never fails the model load. Model readiness must be
taken from Triton (/v2/models/<name>/ready), never from this port.
"""

import importlib.util
import os
import threading
import time

_STOCK_PATH = os.getenv("VLLM_STOCK_BACKEND", "/opt/tritonserver/backends/vllm/model.py")
_spec = importlib.util.spec_from_file_location("stock_vllm_backend", _STOCK_PATH)
_stock = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_stock)

METRICS_PORT = int(os.getenv("VLLM_METRICS_PORT", "8003"))
BIND_ATTEMPTS = int(os.getenv("VLLM_METRICS_BIND_ATTEMPTS", "60"))


def _serve_metrics(logger):
    import prometheus_client

    for attempt in range(1, BIND_ATTEMPTS + 1):
        try:
            prometheus_client.start_http_server(METRICS_PORT)
            logger.log_info(f"[vllm_obs] engine metrics on :{METRICS_PORT} (attempt {attempt})")
            return
        except OSError as e:  # previous stub still holds the port
            last = e
            time.sleep(1)
    logger.log_error(f"[vllm_obs] could not serve engine metrics on :{METRICS_PORT}: {last}")


SHUTDOWN_POLL_S = float(os.getenv("VLLM_SHUTDOWN_POLL_S", "0.1"))


class TritonPythonModel(_stock.TritonPythonModel):
    def initialize(self, args):
        super().initialize(args)
        threading.Thread(target=_serve_metrics, args=(self.logger,), daemon=True).start()

    async def generate(self, request):
        """The stock generate, plus the final flag for a cancelled request.

        When a client goes away mid-stream (a timeout under overload), the stock 24.06 code aborts the
        request in vLLM and breaks out of its loop without sending TRITONSERVER_RESPONSE_COMPLETE_FINAL.
        Triton then counts the request as in flight forever, and the next unload never finishes: the model
        stays UNLOADING. Reproduced by tests/engine/test_engine.py::test_reload_after_cancelled_streaming_requests.
        """
        sender = request.get_response_sender()
        try:
            await super().generate(request)
        finally:
            if sender.is_cancelled():
                try:
                    sender.send(flags=_stock.pb_utils.TRITONSERVER_RESPONSE_COMPLETE_FINAL)
                except Exception:  # noqa: BLE001 - the final flag was already sent
                    pass

    async def await_shutdown(self):
        """Same as the stock 24.06 coroutine, but it polls every SHUTDOWN_POLL_S instead of every 5 s.

        The stock version sleeps 5 s between checks of the shutdown flag (and of ongoing requests), so
        every unload waited up to 5 s doing nothing: measured unload took ~6.6 s of a ~14 s reload.
        Ongoing requests are still drained before the engine's tasks are cancelled.
        """
        import asyncio

        while self._shutdown_event.is_set() is False:
            await asyncio.sleep(SHUTDOWN_POLL_S)
        while self.ongoing_request_count > 0:
            await asyncio.sleep(SHUTDOWN_POLL_S)
        for task in asyncio.all_tasks(loop=self._loop):
            if task is not asyncio.current_task():
                task.cancel()
        self.logger.log_info("[vllm_obs] Shutdown complete")
