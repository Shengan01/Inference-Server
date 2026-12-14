"""Executor: the only component that changes the running engine.

A change is: validate -> predict memory -> unload and wait until unloaded and the GPU memory is released
-> write model.json -> load -> wait ready -> verify with a real generate request. Only a verified change
is reported as success and becomes the last known good (LKG) config. Any failure after the unload
restores the LKG config and verifies it as well. One change runs at a time (async lock).

Why the waits: Triton forbids modifying a model's files while it is loading or unloading, and vLLM 0.4.3
sizes its KV cache from memory freed since its own start, so the old engine must be gone first.
Why the memory prediction: vLLM's budget is total x gpu_memory_utilization and does not subtract
other processes, so the budget plus their usage must fit physically, or the load fails with OOM.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional, Tuple

from .config import EngineConfig, ModelJsonStore
from .triton import TritonClient

logger = logging.getLogger(__name__)
GiB = 1024**3


@dataclass
class ExecutorSettings:
    load_timeout_s: float = 300.0
    unload_timeout_s: float = 30.0  # for the unload call, and how long healing waits before suspecting a dead stub
    drain_timeout_s: float = 300.0  # how long the old engine may take to finish its queued requests
    ready_poll_s: float = 0.5
    gpu_release_timeout_s: float = 30.0
    verify_timeout_s: float = 60.0
    verify_prompt: str = "Reply with the word OK."
    verify_max_tokens: int = 4
    # Weights (0.43 GB measured) + activations + CUDA context of the engine, inside its budget.
    engine_overhead_bytes: int = int(1.5 * GiB)
    # Qwen2-0.5B: 24 layers x 2 KV heads x 64 head dim x 2 (K and V) x 2 bytes (fp16)
    kv_bytes_per_token: int = 24 * 2 * 64 * 2 * 2
    physical_headroom: float = 0.03

    @classmethod
    def from_env(cls) -> "ExecutorSettings":
        s = cls()
        for name, cast in (("load_timeout_s", float), ("unload_timeout_s", float), ("verify_timeout_s", float),
                           ("drain_timeout_s", float),
                           ("gpu_release_timeout_s", float), ("engine_overhead_bytes", int),
                           ("kv_bytes_per_token", int)):
            value = os.getenv(f"EXECUTOR_{name.upper()}")
            if value:
                setattr(s, name, cast(value))
        return s


def check_memory(new_util: float, others_bytes: int, total_bytes: int, max_model_len: int,
                 settings: ExecutorSettings) -> Tuple[bool, str]:
    """Predict whether an engine with budget new_util x total can start next to `others_bytes`."""
    budget = new_util * total_bytes
    limit = total_bytes * (1 - settings.physical_headroom)
    if others_bytes + budget > limit:
        return False, (f"budget {budget / GiB:.2f} GiB + other processes {others_bytes / GiB:.2f} GiB exceeds "
                       f"{limit / GiB:.2f} GiB of {total_bytes / GiB:.2f} GiB")
    kv = budget - settings.engine_overhead_bytes
    need = max_model_len * settings.kv_bytes_per_token
    if kv < need:
        return False, (f"KV space {kv / GiB:.2f} GiB is less than one {max_model_len}-token sequence "
                       f"({need / GiB:.2f} GiB)")
    return True, f"budget {budget / GiB:.2f} GiB, others {others_bytes / GiB:.2f} GiB, KV ~{kv / GiB:.2f} GiB"


@dataclass
class ApplyResult:
    success: bool
    stage: str
    message: str
    reason: str = ""
    requested: Optional[Dict[str, Any]] = None
    previous: Optional[Dict[str, Any]] = None
    running: Optional[Dict[str, Any]] = None
    rolled_back: bool = False
    rollback_ok: Optional[bool] = None
    downtime_s: Optional[float] = None
    duration_s: float = 0.0
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class StageError(Exception):
    def __init__(self, stage: str, message: str):
        super().__init__(message)
        self.stage = stage


def _cfg(doc: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    return asdict(EngineConfig.from_doc(doc)) if doc else None


class Executor:
    def __init__(self, triton: TritonClient, store: ModelJsonStore, settings: Optional[ExecutorSettings] = None):
        self.triton = triton
        self.store = store
        self.settings = settings or ExecutorSettings()
        self.lock = asyncio.Lock()
        self._marks: Dict[str, float] = {}
        self._t0 = 0.0

    def _mark(self, name: str) -> None:
        self._marks[name] = round(time.monotonic() - self._t0, 3)

    # ---------- public operations ----------

    async def bootstrap(self) -> bool:
        """Record the running config as LKG, but only if the model actually serves."""
        async with self.lock:
            try:
                if not await self.triton.model_ready():
                    return False
                await self._verify()
                self.store.write_lkg(self.store.read())
                logger.info("bootstrap: running config verified and recorded as last known good")
                return True
            except Exception as e:  # noqa: BLE001 - any failure means "not verified"
                logger.warning(f"bootstrap: running model not verified: {e}")
                return False

    async def apply(self, cfg: EngineConfig, reason: str, model: Optional[str] = None) -> ApplyResult:
        """Change the engine config and, with `model`, the weights it serves (a path inside the model
        repository). Either way the change is verified, and a failure restores the last known good
        model.json, which includes the previous weights path."""
        t0 = time.monotonic()
        try:
            cfg.validate()
        except ValueError as e:
            return ApplyResult(False, "validate", str(e), reason=reason, requested=asdict(cfg))
        async with self.lock:
            res = await self._apply_locked(cfg, reason, model)
        res.duration_s = round(time.monotonic() - t0, 3)
        logger.info(f"apply result: {res.to_dict()}")
        return res

    async def restore_lkg(self, reason: str) -> ApplyResult:
        """Self-healing: bring the LKG config (or, without one, the current file) up and verify it."""
        t0 = time.monotonic()
        async with self.lock:
            doc = self.store.read_lkg() or self.store.read()
            res = ApplyResult(False, "restore", "", reason=reason, requested=_cfg(doc))
            self._t0, self._marks = t0, {}
            res.details["timings_s"] = self._marks
            ok, stage, msg = await self._replace_engine(doc)
            res.success, res.stage, res.message = ok, ("done" if ok else stage), msg
            res.running = _cfg(doc) if ok else None
            res.downtime_s = round(time.monotonic() - t0, 3) if ok else None
        res.duration_s = round(time.monotonic() - t0, 3)
        logger.info(f"restore result: {res.to_dict()}")
        return res

    # ---------- the change ----------

    async def _apply_locked(self, cfg: EngineConfig, reason: str, model: Optional[str] = None) -> ApplyResult:
        res = ApplyResult(False, "read", "", reason=reason, requested=asdict(cfg))
        self._t0, self._marks = time.monotonic(), {}
        res.details["timings_s"] = self._marks
        try:
            current = self.store.read()
            previous = EngineConfig.from_doc(current)
        except Exception as e:  # noqa: BLE001
            res.message = f"cannot read model.json: {e}"
            return res
        res.previous = asdict(previous)
        loaded = await self.triton.model_ready()
        res.running = res.previous if loaded else None

        # 1. Predict memory. No data means unsafe.
        res.stage = "memory_check"
        gpu = await self.triton.gpu_memory()
        if gpu is None:
            res.message = "no GPU memory data from Triton metrics; refusing to reload without data"
            return res
        used, total = gpu
        engine_bytes = int(previous.gpu_memory_utilization * total) if loaded else 0
        others = max(0, used - engine_bytes)
        ok, detail = check_memory(cfg.gpu_memory_utilization, others, total,
                                  int(current.get("max_model_len", 2048)), self.settings)
        res.details["memory_check"] = detail
        if not ok:
            res.message = f"predicted not to fit: {detail}"
            return res

        rollback_doc = self.store.read_lkg() or current
        new_doc = cfg.apply_to(current)
        if model:
            new_doc["model"] = model
            res.details["model"] = {"previous": current.get("model"), "requested": model}

        # 2. Unload. A failure here leaves the old engine as it is; nothing was written.
        res.stage = "unload"
        t_down = time.monotonic()
        try:
            await self._unload_and_wait(used_before=used if loaded else None, engine_bytes=engine_bytes)
        except StageError as e:
            res.message = str(e)
            if await self.triton.model_ready():
                res.running = res.previous  # nothing changed
                return res
            # The old engine is going away anyway (Triton finishes an unload it has accepted): bring the
            # last known good config back instead of leaving the model down.
            res.rolled_back = True
            rb_ok, rb_stage, rb_msg = await self._replace_engine(rollback_doc)
            res.rollback_ok = rb_ok
            res.running = _cfg(rollback_doc) if rb_ok else None
            res.details["rollback"] = {"stage": rb_stage, "message": rb_msg}
            if rb_ok:
                res.downtime_s = round(time.monotonic() - t_down, 3)
            return res

        # 3. Write, load, wait ready, verify.
        ok, stage, msg = await self._bring_up(new_doc)
        if ok:
            self.store.write_lkg(new_doc)
            res.success, res.stage, res.message = True, "done", "applied and verified with a generate request"
            res.running = asdict(cfg)
            res.downtime_s = round(time.monotonic() - t_down, 3)
            return res

        # 4. Roll back to the LKG config and verify it too.
        res.stage, res.message, res.rolled_back = stage, msg, True
        rb_ok, rb_stage, rb_msg = await self._replace_engine(rollback_doc)
        res.rollback_ok = rb_ok
        res.running = _cfg(rollback_doc) if rb_ok else None
        res.details["rollback"] = {"stage": rb_stage, "message": rb_msg}
        if rb_ok:
            res.downtime_s = round(time.monotonic() - t_down, 3)
        return res

    async def _replace_engine(self, doc: Dict[str, Any]) -> Tuple[bool, str, str]:
        try:
            # Only a loaded engine has memory to give back; waiting for an unloaded one only costs time.
            gpu = await self.triton.gpu_memory() if await self.triton.model_ready() else None
            util = float(doc["gpu_memory_utilization"])
            max_len = int(doc.get("max_model_len", 2048))

            async def fits() -> bool:  # next to everything that holds GPU memory right now
                now = await self.triton.gpu_memory()
                return bool(now) and check_memory(util, now[0], now[1], max_len, self.settings)[0]

            await self._unload_and_wait(used_before=gpu[0] if gpu else None, engine_bytes=None, fits=fits)
        except StageError as e:
            return False, e.stage, str(e)
        return await self._bring_up(doc)

    async def _bring_up(self, doc: Dict[str, Any]) -> Tuple[bool, str, str]:
        s = self.settings
        try:
            try:
                self.store.write(doc)
            except Exception as e:  # noqa: BLE001
                raise StageError("write", f"cannot write model.json: {e}")
            try:
                await asyncio.wait_for(self.triton.load(timeout=s.load_timeout_s), s.load_timeout_s)
            except asyncio.TimeoutError:
                raise StageError("load", f"load timed out after {s.load_timeout_s:.0f} s")
            except Exception as e:  # noqa: BLE001
                raise StageError("load", f"load failed: {e}")
            self._mark("load_returned")
            if not await self._poll(self.triton.model_ready, True, s.load_timeout_s):
                raise StageError("ready", f"model not ready {s.load_timeout_s:.0f} s after load")
            self._mark("ready")
            try:
                await self._verify()
            except Exception as e:  # noqa: BLE001
                raise StageError("verify", f"verification generate failed: {e}")
        except StageError as e:
            logger.warning(f"bring-up failed at {e.stage}: {e}")
            return False, e.stage, str(e)
        self._mark("verified")
        return True, "done", "verified"

    async def _verify(self) -> None:
        s = self.settings
        await asyncio.wait_for(
            self.triton.generate(s.verify_prompt, s.verify_max_tokens, timeout=s.verify_timeout_s), s.verify_timeout_s
        )

    async def _unload_and_wait(self, used_before: Optional[int], engine_bytes: Optional[int], fits=None) -> None:
        """Unload and wait until the old engine and its GPU memory are gone.

        Under load the old engine first finishes its queued requests (Triton drains an unloading model), so
        the wait allows drain_timeout_s. `fits` (rollback and healing only) handles a stub that died: Triton
        24.06 then keeps the model UNLOADING forever. After unload_timeout_s, if the config to load fits next
        to the memory in use now (a dead stub has freed its memory, a draining engine has not), load anyway:
        Triton accepts a load next to the stuck instance. A policy change never does this.
        """
        s = self.settings
        # A model that is still LOADING (e.g. after a client-side timeout) must finish first.
        await self._poll(self._not_loading, True, s.load_timeout_s)
        problem = None
        try:
            if await self.triton.model_state() != "UNLOADING":  # already unloading: wait for it, do not repeat
                await asyncio.wait_for(self.triton.unload(timeout=s.unload_timeout_s), s.unload_timeout_s)
            self._mark("unload_returned")
        except asyncio.TimeoutError:
            problem = f"unload timed out after {s.unload_timeout_s:.0f} s"
        except Exception as e:  # noqa: BLE001
            problem = f"unload failed: {e}"
        start = time.monotonic()
        while True:
            if problem is None and await self._unloaded():
                break
            waited = time.monotonic() - start
            if fits is not None and (problem or waited >= s.unload_timeout_s) \
                    and await self.triton.model_state() == "UNLOADING" and not await self.triton.model_ready() \
                    and await fits():
                logger.warning(f"old engine still UNLOADING after {waited:.0f} s and the new config fits next to "
                               f"it: loading anyway (dead stub){'; ' + problem if problem else ''}")
                self._mark("unload_stuck")
                return
            if problem:
                raise StageError("unload", problem)
            if waited >= s.drain_timeout_s:
                raise StageError("unload", f"model still unloading {s.drain_timeout_s:.0f} s after unload")
            await asyncio.sleep(s.ready_poll_s)
        self._mark("unloaded")
        await self._wait_gpu_released(used_before, engine_bytes)
        self._mark("gpu_released")

    async def _not_loading(self) -> bool:
        return await self.triton.model_state() != "LOADING"

    async def _unloaded(self) -> bool:
        return (await self.triton.model_state()) not in ("READY", "LOADING", "UNLOADING", None) \
            and not await self.triton.model_ready()

    async def _wait_gpu_released(self, used_before: Optional[int], engine_bytes: Optional[int]) -> None:
        """Wait until the old engine's memory is back (half of its budget freed, or usage stable)."""
        s = self.settings
        if not used_before:
            return
        deadline = time.monotonic() + s.gpu_release_timeout_s
        last = None
        while time.monotonic() < deadline:
            gpu = await self.triton.gpu_memory()
            if gpu:
                used = gpu[0]
                if engine_bytes and used <= used_before - engine_bytes // 2:
                    return
                if not engine_bytes and last is not None and used == last and used < used_before:
                    return
                last = used
            await asyncio.sleep(s.ready_poll_s)
        logger.warning("GPU memory of the old engine not confirmed released; continuing (verification decides)")

    async def _poll(self, predicate, expected: bool, timeout_s: float) -> bool:
        deadline = time.monotonic() + timeout_s
        while True:
            if await predicate() == expected:
                return True
            if time.monotonic() >= deadline:
                return False
            await asyncio.sleep(self.settings.ready_poll_s)
