"""Packaging for the served engine: weights from the pipeline, metadata from the original base model.

transformers 5 writes config.json in a layout the transformers 4.41 inside Triton 24.06 does not read
(rope_parameters instead of rope_theta), which silently changes RoPE. Packaging must therefore keep the
base model's own config and tokenizer files and carry over only the quantisation block.
"""

import json
import os
import stat

from package import package

BASE_CONFIG = {"architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2", "rope_theta": 1000000.0,
               "torch_dtype": "bfloat16", "transformers_version": "4.40.1"}
NEW_CONFIG = {"architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2",
              "rope_parameters": {"rope_theta": 1000000.0, "rope_type": "default"}, "dtype": "float16",
              "transformers_version": "5.23.0"}
QUANT = {"quant_method": "gptq", "bits": 4, "group_size": 128, "sym": True, "desc_act": False}


def make(tmp_path, quantized):
    base, src, out = tmp_path / "base", tmp_path / "src", tmp_path / "out"
    base.mkdir()
    src.mkdir()
    (base / "config.json").write_text(json.dumps(BASE_CONFIG))
    for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "generation_config.json"):
        (base / name).write_text(f"base {name}")
    cfg = dict(NEW_CONFIG, quantization_config=QUANT) if quantized else NEW_CONFIG
    (src / "config.json").write_text(json.dumps(cfg))
    (src / "tokenizer_config.json").write_text("transformers 5 tokenizer config")
    (src / "model.safetensors").write_bytes(b"weights")
    os.chmod(src / "model.safetensors", 0o600)
    if quantized:
        (src / "quantize_config.json").write_text(json.dumps(QUANT))
    manifest = package(str(src), str(base), str(out), name="ft")
    return out, manifest


def test_fp16_package_keeps_base_metadata_and_new_weights(tmp_path):
    out, manifest = make(tmp_path, quantized=False)
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["rope_theta"] == 1000000.0 and "rope_parameters" not in cfg and "quantization_config" not in cfg
    assert cfg["torch_dtype"] == "float16"
    assert (out / "tokenizer_config.json").read_text() == "base tokenizer_config.json"
    assert (out / "model.safetensors").read_bytes() == b"weights"
    assert stat.S_IMODE(os.stat(out / "model.safetensors").st_mode) == 0o644
    assert manifest["weights"]["model.safetensors"]["sha256"]


def test_gptq_package_carries_the_quantisation_block(tmp_path):
    out, manifest = make(tmp_path, quantized=True)
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["quantization_config"] == QUANT and cfg["rope_theta"] == 1000000.0
    assert json.loads((out / "quantize_config.json").read_text())["bits"] == 4
    assert manifest["quantization"]["quant_method"] == "gptq"
