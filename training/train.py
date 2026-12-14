"""QLoRA fine-tuning with Unsloth on the train split only. Loss is on the answer word, not the prompt.

    .venv-train/bin/python training/train.py training/pipeline.yaml
"""

import csv
import json
import os
import sys
import time

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from sentiment import LABELS, chat_prompt  # noqa: E402


def dataset_path(cfg, name):
    from huggingface_hub import hf_hub_download

    return hf_hub_download(cfg["data"]["dataset"], name, repo_type="dataset", revision=cfg["data"]["revision"])


def load_rows(cfg, name):
    with open(dataset_path(cfg, name)) as f:
        return [(r["text"], int(r["label"])) for r in csv.DictReader(f)]


def work_dir(cfg):
    return os.path.join(ROOT, ".pipeline", cfg["run_name"])


def main(config_path):
    cfg = yaml.safe_load(open(config_path))
    out = os.path.join(work_dir(cfg), "adapter")
    os.makedirs(out, exist_ok=True)

    from unsloth import FastLanguageModel  # import first: Unsloth patches transformers/trl

    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    t, lc = cfg["train"], cfg["lora"]
    model, tokenizer = FastLanguageModel.from_pretrained(
        cfg["base"]["bnb_4bit"], revision=cfg["base"].get("bnb_4bit_revision"), max_seq_length=t["max_seq_length"], load_in_4bit=True, dtype=None)
    model = FastLanguageModel.get_peft_model(
        model, r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"], target_modules=lc["target_modules"],
        bias="none", use_gradient_checkpointing="unsloth", random_state=cfg["seed"])

    rows = load_rows(cfg, cfg["data"]["train_file"])
    ds = Dataset.from_list([{"prompt": chat_prompt(text), "completion": f"{LABELS[label]}<|im_end|>"}
                            for text, label in rows]).shuffle(seed=cfg["seed"])
    args = SFTConfig(
        output_dir=os.path.join(work_dir(cfg), "checkpoints"), num_train_epochs=t["epochs"],
        per_device_train_batch_size=t["batch_size"], gradient_accumulation_steps=t["grad_accum"],
        learning_rate=t["learning_rate"], warmup_ratio=t["warmup_ratio"], weight_decay=t["weight_decay"],
        lr_scheduler_type=t["lr_scheduler"], max_length=t["max_seq_length"], completion_only_loss=True,
        logging_steps=10, save_strategy="no", seed=cfg["seed"], report_to="none",
        bf16=torch.cuda.is_bf16_supported(), fp16=not torch.cuda.is_bf16_supported())
    trainer = SFTTrainer(model=model, processing_class=tokenizer, train_dataset=ds, args=args)
    t0 = time.time()
    result = trainer.train()
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    summary = {"run_name": cfg["run_name"], "train_examples": len(ds), "seconds": round(time.time() - t0, 1),
               "train_loss": result.training_loss, "log": trainer.state.log_history, "config": cfg}
    with open(os.path.join(work_dir(cfg), "train_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(f"adapter -> {out} (train loss {result.training_loss:.4f}, {summary['seconds']} s)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "pipeline.yaml"))
