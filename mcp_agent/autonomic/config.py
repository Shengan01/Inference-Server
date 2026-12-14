"""Engine configuration: the two knobs the agent may change, and the model.json file that holds them.

model.json (in <model>/1/) is the only place the Triton vLLM backend reads engine arguments from. The
agent owns it at runtime; every other key in it (model path, dtype, max_model_len, ...) is preserved.
The last known good (LKG) copy lives next to the model directory, outside the version directory, and is
written only after a change was verified with a real generate request.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from typing import Any, Dict, Optional

# Hard safety bounds of the executor. Policies use narrower bounds (guardrails, Phase 2).
SEQS_MIN, SEQS_MAX = 1, 1024
GPU_UTIL_MIN, GPU_UTIL_MAX = 0.10, 0.90


@dataclass(frozen=True)
class EngineConfig:
    max_num_seqs: int
    gpu_memory_utilization: float

    def validate(self) -> None:
        if not isinstance(self.max_num_seqs, int) or not SEQS_MIN <= self.max_num_seqs <= SEQS_MAX:
            raise ValueError(f"max_num_seqs must be an integer in [{SEQS_MIN}, {SEQS_MAX}], got {self.max_num_seqs!r}")
        if not GPU_UTIL_MIN <= float(self.gpu_memory_utilization) <= GPU_UTIL_MAX:
            raise ValueError(
                f"gpu_memory_utilization must be in [{GPU_UTIL_MIN}, {GPU_UTIL_MAX}], got {self.gpu_memory_utilization!r}"
            )

    @classmethod
    def from_doc(cls, doc: Dict[str, Any]) -> "EngineConfig":
        return cls(int(doc["max_num_seqs"]), float(doc["gpu_memory_utilization"]))

    def apply_to(self, doc: Dict[str, Any]) -> Dict[str, Any]:
        new = dict(doc)
        new["max_num_seqs"] = int(self.max_num_seqs)
        new["gpu_memory_utilization"] = round(float(self.gpu_memory_utilization), 4)
        return new


def _atomic_write_json(path: str, doc: Dict[str, Any]) -> None:
    directory = os.path.dirname(path) or "."
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", suffix=".json", dir=directory)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(doc, f, indent=4)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


class ModelJsonStore:
    """Reads and writes model.json and its last known good copy."""

    def __init__(self, model_json_path: str, lkg_path: Optional[str] = None):
        self.path = model_json_path
        # <repo>/<model>/1/model.json -> <repo>/<model>/lkg_model.json (Triton ignores non-numeric entries)
        self.lkg_path = lkg_path or os.path.join(os.path.dirname(os.path.dirname(model_json_path)), "lkg_model.json")

    def read(self) -> Dict[str, Any]:
        with open(self.path) as f:
            return json.load(f)

    def write(self, doc: Dict[str, Any]) -> None:
        _atomic_write_json(self.path, doc)

    def read_lkg(self) -> Optional[Dict[str, Any]]:
        try:
            with open(self.lkg_path) as f:
                return json.load(f)
        except FileNotFoundError:
            return None

    def write_lkg(self, doc: Dict[str, Any]) -> None:
        _atomic_write_json(self.lkg_path, doc)
