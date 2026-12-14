"""Merge a LoRA adapter into the 16-bit base and save fp16 weights with the tokenizer.

    .venv-train/bin/python training/merge.py training/pipeline.yaml [adapter_dir] [out_dir]

The adapter was trained on the 4-bit (bnb) base; merging into the 16-bit base is the usual QLoRA
practice. The merged model is evaluated through Triton, so any effect of that mismatch is measured.
"""

import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main(config_path, adapter=None, out=None):
    cfg = yaml.safe_load(open(config_path))
    work = os.path.join(ROOT, ".pipeline", cfg["run_name"])
    adapter = adapter or os.path.join(work, "adapter")
    out = out or os.path.join(work, "merged-fp16")

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rev = cfg["base"].get("fp16_revision")
    base = AutoModelForCausalLM.from_pretrained(cfg["base"]["fp16"], revision=rev, dtype=torch.float16)
    merged = PeftModel.from_pretrained(base, adapter).merge_and_unload()
    merged.save_pretrained(out, safe_serialization=True)
    AutoTokenizer.from_pretrained(cfg["base"]["fp16"], revision=rev).save_pretrained(out)
    print(f"merged fp16 -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
