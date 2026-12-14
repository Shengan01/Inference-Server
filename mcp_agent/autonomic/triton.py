"""Minimal async client for the parts of the Triton HTTP API the agent uses.

Triton's restricted APIs are expected (--http-restricted-api): model management calls send the
`admin-key` header, generate sends `infer-key`. Health endpoints are open.
"""

from __future__ import annotations

import re
from typing import Optional, Tuple

import httpx

_GPU_USED = re.compile(r"^nv_gpu_memory_used_bytes\{[^}]*\}\s+(\S+)", re.M)
_GPU_TOTAL = re.compile(r"^nv_gpu_memory_total_bytes\{[^}]*\}\s+(\S+)", re.M)


class TritonError(Exception):
    pass


class TritonClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        admin_key: Optional[str] = None,
        infer_key: Optional[str] = None,
        metrics_url: Optional[str] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        timeout_s: float = 10.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.metrics_url = metrics_url
        self._admin = {"admin-key": admin_key} if admin_key else {}
        self._infer = {"infer-key": infer_key} if infer_key else {}
        self._transport = transport
        self._timeout = timeout_s

    def _client(self, timeout: Optional[float] = None) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=self._transport, timeout=timeout or self._timeout)

    async def live(self) -> bool:
        try:
            async with self._client(5.0) as c:
                return (await c.get(f"{self.base_url}/v2/health/live")).status_code == 200
        except httpx.HTTPError:
            return False

    async def model_ready(self) -> bool:
        try:
            async with self._client(5.0) as c:
                return (await c.get(f"{self.base_url}/v2/models/{self.model}/ready")).status_code == 200
        except httpx.HTTPError:
            return False

    async def _repository(self, action: str, timeout: Optional[float]) -> None:
        url = f"{self.base_url}/v2/repository/models/{self.model}/{action}"
        async with self._client(timeout) as c:
            r = await c.post(url, headers=self._admin)
        if r.status_code != 200:
            raise TritonError(f"{action} returned HTTP {r.status_code}: {r.text[:300]}")

    async def unload(self, timeout: Optional[float] = None) -> None:
        await self._repository("unload", timeout)

    async def load(self, timeout: Optional[float] = None) -> None:
        await self._repository("load", timeout)

    async def model_state(self) -> Optional[str]:
        """State from the repository index (READY, LOADING, UNLOADING, UNAVAILABLE), or None if unknown."""
        try:
            async with self._client(5.0) as c:
                r = await c.post(f"{self.base_url}/v2/repository/index", headers=self._admin)
            if r.status_code != 200:
                return None
            for entry in r.json():
                if entry.get("name") == self.model:
                    return entry.get("state") or "UNAVAILABLE"
            return "UNAVAILABLE"
        except (httpx.HTTPError, ValueError):
            return None

    async def generate(self, prompt: str, max_tokens: int = 4, timeout: Optional[float] = None) -> str:
        body = {"text_input": prompt, "parameters": {"max_tokens": max_tokens, "temperature": 0}}
        async with self._client(timeout) as c:
            r = await c.post(f"{self.base_url}/v2/models/{self.model}/generate", json=body, headers=self._infer)
        if r.status_code != 200:
            raise TritonError(f"generate returned HTTP {r.status_code}: {r.text[:300]}")
        text = r.json().get("text_output")
        if not isinstance(text, str) or not text:
            raise TritonError("generate returned no text_output")
        return text

    async def gpu_memory(self) -> Optional[Tuple[int, int]]:
        """(used_bytes, total_bytes) of the GPU from Triton's metrics endpoint, or None without data."""
        if not self.metrics_url:
            return None
        try:
            async with self._client(5.0) as c:
                r = await c.get(self.metrics_url)
            if r.status_code != 200:
                return None
            used, total = _GPU_USED.search(r.text), _GPU_TOTAL.search(r.text)
            if not used or not total or float(total.group(1)) <= 0:
                return None
            return int(float(used.group(1))), int(float(total.group(1)))
        except httpx.HTTPError:
            return None
