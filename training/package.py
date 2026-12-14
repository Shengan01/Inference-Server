"""Package pipeline weights for the served engine (Triton 24.06, vLLM 0.4.3, transformers 4.41).

    python training/package.py <weights_dir> <base_snapshot_dir> <out_dir> <name>

Weights (*.safetensors) come from the pipeline; config and tokenizer files come from the original base
model, because transformers 5 writes them in a layout the older transformers in the engine misreads
(rope_parameters instead of rope_theta changes RoPE silently). Only the quantisation block is carried
over from the pipeline's config. Files are made world-readable for the engine's user, and a manifest
with checksums records what was packaged.
"""

import hashlib
import json
import os
import shutil
import sys
import time

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "generation_config.json")


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def package(src: str, base: str, out: str, name: str) -> dict:
    os.makedirs(out, exist_ok=True)
    src_cfg = json.load(open(os.path.join(src, "config.json")))
    cfg = json.load(open(os.path.join(base, "config.json")))
    cfg["torch_dtype"] = "float16"
    quant = src_cfg.get("quantization_config")
    if quant:
        cfg["quantization_config"] = quant
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    for fname in TOKENIZER_FILES:
        if os.path.exists(os.path.join(base, fname)):
            shutil.copyfile(os.path.join(base, fname), os.path.join(out, fname))
    if os.path.exists(os.path.join(src, "quantize_config.json")):
        shutil.copyfile(os.path.join(src, "quantize_config.json"), os.path.join(out, "quantize_config.json"))
    weights = {}
    for fname in sorted(os.listdir(src)):
        if fname.endswith(".safetensors") or fname == "model.safetensors.index.json":
            shutil.copyfile(os.path.join(src, fname), os.path.join(out, fname))
            weights[fname] = {"sha256": _sha256(os.path.join(out, fname)),
                              "bytes": os.path.getsize(os.path.join(out, fname))}
    if not any(f.endswith(".safetensors") for f in weights):
        raise SystemExit(f"no safetensors weights in {src}")
    for fname in os.listdir(out):
        os.chmod(os.path.join(out, fname), 0o644)
    os.chmod(out, 0o755)
    manifest = {"name": name, "source": os.path.abspath(src), "base_metadata": os.path.abspath(base),
                "quantization": quant, "weights": weights, "date": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    os.chmod(os.path.join(out, "manifest.json"), 0o644)
    return manifest


if __name__ == "__main__":
    m = package(*sys.argv[1:5])
    print(json.dumps({"name": m["name"], "quantization": m["quantization"], "weights": list(m["weights"])}))
