"""GPTQ INT4 (group 128, symmetric, no act-order) with GPTQModel, calibrated on the train split only.

    .venv-train/bin/python training/quantize.py training/pipeline.yaml [merged_dir] [out_dir]

The output must be classic GPTQ format (quant_method "gptq"), because vLLM 0.4.3 in Triton 24.06 cannot
read compressed-tensors. The pipeline's eval step loads it in Triton, which is the real check.
"""

import json
import os
import random
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from sentiment import LABELS, chat_prompt  # noqa: E402
from train import load_rows  # noqa: E402


def main(config_path, merged=None, out=None):
    cfg = yaml.safe_load(open(config_path))
    q = cfg["quantize"]
    work = os.path.join(ROOT, ".pipeline", cfg["run_name"])
    merged = merged or os.path.join(work, "merged-fp16")
    out = out or os.path.join(work, "gptq-int4")

    from gptqmodel import CalibrationConfig, GPTQModel, QuantizeConfig

    rows = load_rows(cfg, cfg["data"]["train_file"])
    random.Random(cfg["seed"]).shuffle(rows)
    calibration = [chat_prompt(text) + LABELS[label] + "<|im_end|>" for text, label in rows[: q["calibration_samples"]]]
    qcfg = QuantizeConfig(bits=q["bits"], group_size=q["group_size"], sym=q["sym"], desc_act=q["desc_act"])
    model = GPTQModel.load(merged, quantize_config=qcfg)
    model.quantize(CalibrationConfig(dataset=calibration, batch_size=8))
    model.save(out)

    conf = json.load(open(os.path.join(out, "config.json"))).get("quantization_config", {})
    print(f"gptq -> {out}: {json.dumps({k: conf.get(k) for k in ('quant_method', 'bits', 'group_size', 'sym', 'desc_act', 'checkpoint_format')})}")
    if conf.get("quant_method") != "gptq":
        raise SystemExit("not GPTQ format: vLLM 0.4.3 cannot load it")


if __name__ == "__main__":
    main(*sys.argv[1:])
