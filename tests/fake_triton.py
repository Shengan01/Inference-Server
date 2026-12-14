"""In-memory fake of the Triton HTTP API used by the executor (unit tests, no GPU).

It behaves like the real server where it matters for the executor:
- load reads the real model.json from disk, as the vLLM backend does, and fails for configs in
  `bad_seqs` (stands in for bad engine arguments) or whose budget does not fit next to `other_used`
  (CUDA OOM);
- unload makes the model unready; generate works only while a model is loaded;
- restricted APIs: repository calls need `admin-key`, generate needs `infer-key` (403 otherwise);
- GPU memory is reported on the metrics endpoint like nv_gpu_memory_* (or not at all).
"""

from __future__ import annotations

import asyncio
import json
from typing import Optional, Set, Tuple

import httpx

ADMIN_KEY = "admin-secret"
INFER_KEY = "infer-secret"
MODEL = "finance-qwen"
TOTAL = 16 * 1024**3


class FakeTriton:
    def __init__(self, model_json_path: str):
        self.model_json_path = model_json_path
        self.loaded: Optional[dict] = None  # the model.json the running engine was loaded with
        self.bad_seqs: Set[int] = set()
        self.bad_models: Set[str] = set()  # weights that fail to load
        self.load_hangs = False
        self.generate_fails = False
        self.unload_fails = False
        self.unload_hangs = False  # like a dead stub: unload never finishes, state stays UNLOADING
        self.unloading = False
        self.drain_s = 0.0  # like a loaded engine draining its queue: UNLOADING for this long, memory held
        self._drain_until = 0.0
        self._draining_util = 0.0
        self.live = True
        self.other_used = 1 * 1024**3  # memory used by processes other than the engine
        self.report_gpu = True
        self.load_count = 0
        self.loading = False

    def start_loaded(self) -> "FakeTriton":
        with open(self.model_json_path) as f:
            self.loaded = json.load(f)
        return self

    def _draining(self) -> bool:
        return asyncio.get_event_loop().time() < self._drain_until

    @property
    def gpu(self) -> Tuple[int, int]:
        engine = int(self.loaded["gpu_memory_utilization"] * TOTAL) if self.loaded else 0
        if self._draining():
            engine += int(self._draining_util * TOTAL)
        return self.other_used + engine, TOTAL

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    async def _handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if not self.live:
            raise httpx.ConnectError("connection refused", request=request)
        if path == "/v2/health/live":
            return httpx.Response(200)
        if path == "/metrics":
            if not self.report_gpu:
                return httpx.Response(200, text="# no gpu metrics\n")
            used, total = self.gpu
            return httpx.Response(
                200,
                text=f'nv_gpu_memory_used_bytes{{gpu_uuid="GPU-1"}} {used}\n'
                f'nv_gpu_memory_total_bytes{{gpu_uuid="GPU-1"}} {total}\n',
            )
        if path == f"/v2/models/{MODEL}/ready":
            return httpx.Response(200 if self.loaded else 400)
        if path.startswith("/v2/repository/"):
            if request.headers.get("admin-key") != ADMIN_KEY:
                return httpx.Response(403, json={"error": "This API is restricted"})
            if path == "/v2/repository/index":
                state = "LOADING" if self.loading else ("READY" if self.loaded else
                                                         ("UNLOADING" if self.unloading or self._draining()
                                                          else "UNAVAILABLE"))
                return httpx.Response(200, json=[{"name": MODEL, "version": "1", "state": state}])
            if path.endswith("/unload"):
                if self.unload_fails:
                    return httpx.Response(500, json={"error": "unload failed"})
                if self.loaded and self.drain_s:
                    self._drain_until = asyncio.get_event_loop().time() + self.drain_s
                    self._draining_util = self.loaded["gpu_memory_utilization"]
                self.loaded = None
                self.unloading = self.unload_hangs
                return httpx.Response(200)
            if path.endswith("/load"):
                self.load_count += 1
                if self.load_hangs:
                    self.loading = True
                    try:
                        await asyncio.sleep(3600)
                    finally:
                        # The client gave up; like Triton, the load ends without a model (here: at once).
                        self.loading = False
                with open(self.model_json_path) as f:
                    doc = json.load(f)
                if doc["max_num_seqs"] in self.bad_seqs or doc.get("model") in self.bad_models or \
                        self.other_used + doc["gpu_memory_utilization"] * TOTAL > TOTAL:
                    self.loaded = None
                    return httpx.Response(400, json={"error": "failed to load 'finance-qwen': CUDA out of memory"})
                self.loaded = doc
                self.unloading = False  # Triton 24.06 loads a new instance while the old one is stuck unloading
                return httpx.Response(200)
        if path == f"/v2/models/{MODEL}/generate":
            if request.headers.get("infer-key") != INFER_KEY:
                return httpx.Response(403, json={"error": "This API is restricted"})
            if not self.loaded:
                return httpx.Response(404, json={"error": "model not found"})
            if self.generate_fails:
                return httpx.Response(500, json={"error": "engine dead"})
            return httpx.Response(200, json={"model_name": MODEL, "text_output": "OK"})
        return httpx.Response(404)
