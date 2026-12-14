#!/usr/bin/env bash
# Model pipeline: QLoRA (Unsloth) -> merge -> GPTQ INT4 -> package -> deploy + evaluate through Triton.
#
#   scripts/pipeline.sh setup               # pinned environments .venv-train and .venv-quant from the lock files
#   scripts/pipeline.sh all                 # train merge quantize package eval compare
#   scripts/pipeline.sh eval-base           # evaluate the stock served model (reference)
#   scripts/pipeline.sh deploy [fp16|gptq]  # serve this run's weights (verified, rolls back on failure)
#   scripts/pipeline.sh train|merge|quantize|package|eval|compare
#
# CONFIG=path/to/pipeline.yaml selects another config (default training/pipeline.yaml). The engine harness must
# be up for deploy/eval (scripts/engine_up.sh up). Artefacts go to .pipeline/<run_name>/ (git-ignored);
# evaluation results to results/eval/<run_name>-<variant>.json and the comparison to results/eval.json.
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG=${CONFIG:-training/pipeline.yaml}
TRAIN_PY=.venv-train/bin/python
QUANT_PY=.venv-quant/bin/python
AGENT_PY=.venv-agent/bin/python
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}

cfg() { "$TRAIN_PY" -c "import sys,yaml; c=yaml.safe_load(open('$CONFIG')); print(eval('c' + sys.argv[1]))" "$1"; }
run_dir() { echo ".pipeline/$(cfg "['run_name']")"; }
base_snapshot() {
  "$TRAIN_PY" - "$(cfg "['base']['fp16']")" "$(cfg "['base']['fp16_revision']")" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, rev = sys.argv[1:3]
try:  # the pinned snapshot from the cache; download it only when it is missing
    print(snapshot_download(repo, revision=rev, local_files_only=True))
except Exception:
    print(snapshot_download(repo, revision=rev))
PY
}

step() {
  local R
  case "$1" in
    setup)
      # torch first: GPTQModel builds from source against the installed torch (no build isolation)
      for env in train quant; do
        uv venv -q -p 3.11 ".venv-$env"
        uv pip install -q -p ".venv-$env" "$(grep '^torch==' "training/requirements-$env.lock")" setuptools wheel
        uv pip sync -p ".venv-$env" --no-build-isolation "training/requirements-$env.lock"
      done ;;
    train)    "$TRAIN_PY" training/train.py "$CONFIG" ;;
    merge)    CUDA_VISIBLE_DEVICES="" "$TRAIN_PY" training/merge.py "$CONFIG" ;;   # CPU: no GPU contention
    quantize) "$QUANT_PY" training/quantize.py "$CONFIG" ;;
    package)
      R=$(run_dir); B=$(base_snapshot)
      "$TRAIN_PY" training/package.py "$R/merged-fp16" "$B" "$R/pkg-fp16" "$(cfg "['run_name']")-fp16"
      "$TRAIN_PY" training/package.py "$R/gptq-int4" "$B" "$R/pkg-gptq" "$(cfg "['run_name']")-gptq" ;;
    deploy)
      local v=${2:-gptq}; R=$(run_dir)
      "$AGENT_PY" scripts/deploy_model.py "$R/pkg-$v" "$(cfg "['run_name']")-$v" ;;
    eval)     # fp16 first, then INT4, which stays deployed
      for v in fp16 gptq; do
        step deploy "$v"
        "$AGENT_PY" scripts/eval_sentiment.py --label "$(cfg "['run_name']")-$v"
      done ;;
    eval-base)
      "$AGENT_PY" scripts/deploy_model.py --base
      "$AGENT_PY" scripts/eval_sentiment.py --label base-gptq ;;
    compare)
      local n; n=$(cfg "['run_name']")
      [ -f results/eval/base-gptq.json ] || step eval-base
      "$AGENT_PY" scripts/eval_sentiment.py --compare results/eval/base-gptq.json \
        "results/eval/$n-fp16.json" "results/eval/$n-gptq.json" ;;
    all)      for s in train merge quantize package eval compare; do echo "== $s"; step "$s"; done ;;
    *)        sed -n '2,13p' "$0"; exit 2 ;;
  esac
}

step "${1:-help}" "${2:-}"
