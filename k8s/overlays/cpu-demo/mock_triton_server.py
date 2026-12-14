#!/usr/bin/env python3
"""
Mock Triton + vLLM server for CPU-only environments (CI on kind, the cpu-demo overlay).

MOCK: every number it produces is simulated and every metric carries the label mock="true".
Never present them as performance. What it is faithful to is the *behaviour* the agent depends on:

- model lifecycle in explicit mode: load / unload, LOADING state, /v2/models/<m>/ready, repository index;
- load reads the engine arguments from model.json (MODEL_JSON_PATH), exactly like the vLLM backend:
  max_num_seqs caps concurrent sequences, gpu_memory_utilization sets the reported engine memory, and
  invalid arguments make the load fail (HTTP 400) and leave no model loaded;
- restricted APIs like --http-restricted-api: if MOCK_INFER_KEY / MOCK_ADMIN_KEY are set, generate and
  infer need the header infer-key, model management needs admin-key (403 otherwise);
- vLLM-style engine metrics on :8003 (and :8002): running / waiting requests, KV cache usage, TTFT and
  time-per-output-token histograms, measured from the simulated queue (a semaphore of max_num_seqs).
"""

import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

ThreadingHTTPServer.request_queue_size = 512  # bursts of 100+ connections
ThreadingHTTPServer.daemon_threads = True

MODEL = "finance-qwen"
MODEL_JSON_PATH = os.getenv("MODEL_JSON_PATH", f"/model_repository/{MODEL}/1/model.json")
INFER_KEY = os.getenv("MOCK_INFER_KEY", "")
ADMIN_KEY = os.getenv("MOCK_ADMIN_KEY", "")
LOAD_SECONDS = float(os.getenv("MOCK_LOAD_SECONDS", "1.0"))
PREFILL_S = 0.005           # simulated prefill per request
TOKEN_S = 0.002             # simulated decode time per token at batch size 1
TOTAL_VRAM = 16 * 1024**3
OTHER_VRAM = 1 * 1024**3    # simulated memory of other processes
KV_BYTES_PER_TOKEN = 12288
DEFAULT_DOC = {"model": f"/model_repository/{MODEL}/1", "dtype": "float16", "gpu_memory_utilization": 0.4,
               "max_model_len": 1024, "max_num_seqs": 32}
BUCKETS = (0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0)


def validate(doc):
    """Return an error message if vLLM would refuse these engine arguments, else None."""
    try:
        seqs, util = int(doc["max_num_seqs"]), float(doc["gpu_memory_utilization"])
    except (KeyError, TypeError, ValueError) as e:
        return f"invalid engine arguments: {e}"
    if seqs < 1:
        return "max_num_seqs must be >= 1"
    if not 0 < util <= 1:
        return "gpu_memory_utilization must be in (0, 1]"
    if doc.get("quantization") not in (None, "gptq", "gptq_marlin"):
        return f"Cannot find the config file for {doc['quantization']}"
    if OTHER_VRAM + util * TOTAL_VRAM > TOTAL_VRAM:
        return "CUDA out of memory"
    return None


class Histogram:
    def __init__(self):
        self.counts = [0] * len(BUCKETS)
        self.count, self.sum = 0, 0.0

    def observe(self, v):
        self.count += 1
        self.sum += v
        for i, b in enumerate(BUCKETS):
            if v <= b:
                self.counts[i] += 1

    def render(self, name, labels):
        lines = [f"# TYPE {name} histogram"]
        for b, c in zip(BUCKETS, self.counts):
            lines.append(f'{name}_bucket{{{labels},le="{b}"}} {c}')
        lines += [f'{name}_bucket{{{labels},le="+Inf"}} {self.count}',
                  f"{name}_sum{{{labels}}} {self.sum}", f"{name}_count{{{labels}}} {self.count}"]
        return "\n".join(lines)


class Engine:
    """One loaded engine instance; a new one is created on every load (metrics restart, like vLLM)."""

    def __init__(self, doc):
        self.doc = doc
        self.max_num_seqs = int(doc["max_num_seqs"])
        self.util = float(doc["gpu_memory_utilization"])
        self.slots = threading.Semaphore(self.max_num_seqs)
        self.lock = threading.Lock()
        self.running = self.waiting = self.kv_tokens = 0
        self.ttft, self.tpot = Histogram(), Histogram()
        self.kv_capacity_tokens = max(1, int((self.util * TOTAL_VRAM - 1.5 * 1024**3) / KV_BYTES_PER_TOKEN))

    def generate(self, max_tokens):
        t0 = time.monotonic()
        with self.lock:
            self.waiting += 1
        self.slots.acquire()
        try:
            with self.lock:
                self.waiting -= 1
                self.running += 1
                self.kv_tokens += max_tokens
                batch = self.running
            time.sleep(PREFILL_S)
            self.ttft.observe(time.monotonic() - t0)
            per_token = TOKEN_S * (1 + batch / 64)  # bigger batches: slower tokens
            time.sleep(per_token * max_tokens)
            for _ in range(max_tokens):
                self.tpot.observe(per_token)
        finally:
            with self.lock:
                self.running -= 1
                self.kv_tokens -= max_tokens
            self.slots.release()
        return time.monotonic() - t0


class Server:
    def __init__(self):
        self.lock = threading.Lock()
        self.engine = None
        self.state = "UNAVAILABLE"
        self.success = self.failure = 0
        self.duration_us = 0.0

    def load(self):
        with self.lock:
            if self.state == "LOADING":
                return 409, "already loading"
            self.engine, self.state = None, "LOADING"
        time.sleep(LOAD_SECONDS)
        try:
            with open(MODEL_JSON_PATH) as f:
                doc = json.load(f)
        except FileNotFoundError:
            doc = dict(DEFAULT_DOC)
        except ValueError as e:
            doc, err = None, f"model.json is not valid JSON: {e}"
        err = validate(doc) if doc is not None else err
        with self.lock:
            if err:
                self.state = "UNAVAILABLE"
                print(f"[MOCK] load failed: {err}", flush=True)
                return 400, f"failed to load '{MODEL}': {err}"
            self.engine, self.state = Engine(doc), "READY"
        print(f"[MOCK] loaded max_num_seqs={doc['max_num_seqs']} gpu_memory_utilization={doc['gpu_memory_utilization']}",
              flush=True)
        return 200, ""

    def unload(self):
        with self.lock:
            self.engine, self.state = None, "UNAVAILABLE"
        print("[MOCK] unloaded", flush=True)
        return 200, ""

    def metrics(self):
        e = self.engine
        m = 'model="finance-qwen",version="1",mock="true"'
        g = 'gpu_uuid="GPU-mock",mock="true"'
        v = 'model_name="/model_repository/finance-qwen/1",mock="true"'
        used = OTHER_VRAM + (int(e.util * TOTAL_VRAM) if e else 0)
        lines = [
            f"nv_inference_request_success{{{m}}} {self.success}",
            f"nv_inference_request_failure{{{m}}} {self.failure}",
            f"nv_inference_request_duration_us{{{m}}} {int(self.duration_us)}",
            f"nv_inference_pending_request_count{{{m}}} 0",
            f"nv_gpu_utilization{{{g}}} {0.9 if e and e.running else 0.0}",
            f"nv_gpu_memory_used_bytes{{{g}}} {used}",
            f"nv_gpu_memory_total_bytes{{{g}}} {TOTAL_VRAM}",
        ]
        if e:
            with e.lock:
                lines += [
                    f"vllm:num_requests_running{{{v}}} {e.running}",
                    f"vllm:num_requests_waiting{{{v}}} {e.waiting}",
                    f"vllm:gpu_cache_usage_perc{{{v}}} {min(1.0, e.kv_tokens / e.kv_capacity_tokens):.6f}",
                    e.ttft.render("vllm:time_to_first_token_seconds", v),
                    e.tpot.render("vllm:time_per_output_token_seconds", v),
                ]
        return "\n".join(lines) + "\n"


server = Server()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        if "metrics" not in str(args[0]):
            sys.stdout.write(f"[{time.strftime('%H:%M:%S')}] {args[0]} {args[1]}\n")

    def _reply(self, code, body=None, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body if body is not None else {}).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _allowed(self, header, key):
        if key and self.headers.get(header) != key:
            self._reply(403, {"error": "This API is restricted, expecting header '" + header + "'"})
            return False
        return True

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        try:
            return json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            return {}

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/v2/health/live", "/v2/health/ready"):
            self._reply(200, {})
        elif path == f"/v2/models/{MODEL}/ready":
            self._reply(200 if server.state == "READY" else 400, {})
        elif path == "/metrics":
            self._reply(200, server.metrics().encode(), "text/plain; version=0.0.4")
        else:
            self._reply(404, {"error": "not found"})

    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/v2/repository/index":
            if self._allowed("admin-key", ADMIN_KEY):
                self._reply(200, [{"name": MODEL, "version": "1", "state": server.state}])
        elif path in (f"/v2/repository/models/{MODEL}/load", f"/v2/repository/models/{MODEL}/unload"):
            if self._allowed("admin-key", ADMIN_KEY):
                code, msg = server.load() if path.endswith("/load") else server.unload()
                self._reply(code, {"error": msg} if msg else {})
        elif path in (f"/v2/models/{MODEL}/generate", f"/v2/models/{MODEL}/infer"):
            if not self._allowed("infer-key", INFER_KEY):
                return
            body = self._body()
            engine = server.engine
            if engine is None:
                server.failure += 1
                self._reply(404 if server.state != "LOADING" else 503, {"error": f"model '{MODEL}' is not ready"})
                return
            max_tokens = int((body.get("parameters") or {}).get("max_tokens", 16))
            seconds = engine.generate(max(1, min(max_tokens, 1024)))
            server.success += 1
            server.duration_us += 1000  # like real Triton: duration does not cover generation
            out = "MOCK output."
            if path.endswith("/generate"):
                self._reply(200, {"model_name": MODEL, "text_output": out, "mock_seconds": round(seconds, 4)})
            else:
                self._reply(200, {"model_name": MODEL, "outputs": [{"name": "text_output", "data": [out]}]})
        else:
            self._reply(404, {"error": "not found"})


def serve(port):
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    extra_ports = [int(x) for x in os.getenv("MOCK_METRICS_PORTS", "8002,8003").split(",") if x]
    for extra in extra_ports:  # Triton metrics port and the vllm_obs engine-metrics port
        threading.Thread(target=serve, args=(extra,), daemon=True).start()
    threading.Thread(target=server.load, daemon=True).start()  # --load-model at start
    print(f"MOCK Triton on :{port} (metrics :8002, engine metrics :8003), model.json={MODEL_JSON_PATH}", flush=True)
    serve(port)
