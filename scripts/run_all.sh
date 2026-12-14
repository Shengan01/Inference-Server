#!/usr/bin/env bash
# One command for the whole project on one GPU: environment, engine, tests, model, measurements, summary.
#
#   scripts/run_all.sh                  # every stage, ~17 min (uses the fine-tuned model if already built)
#   QUICK=1 scripts/run_all.sh          # shorter measurements, ~12 min
#   COMPARE=1 scripts/run_all.sh traffic   # also run fixed caps 8 and 256 on the same traffic (+13 min)
#   scripts/run_all.sh unit gpu         # only the stages named
#   RETRAIN=1 scripts/run_all.sh model  # rebuild the model: QLoRA -> merge -> GPTQ INT4 -> eval (long)
#
# Stages, in order:
#   setup    agent environment (.venv-agent) and the stock base weights, if missing
#   engine   real Triton + vLLM in Docker (scripts/engine_up.sh)
#   unit     unit and integration tests, no GPU (mock Triton)
#   gpu      engine and fault-injection tests on the real engine
#   model    serve the fine-tuned GPTQ INT4 model (builds it first if missing or RETRAIN=1) and evaluate it
#   reload   reload downtime of verified changes
#   traffic  load spike: the agent starts at a small cap and adapts the engine to it
#   llm      the LLM policy's decisions on the agent's recorded states (needs Ollama; skipped without it)
#   summary  key numbers from this run
#
# Each run writes its logs and measurements to logs/run_all/<time>/; the committed results/ are not touched.
# Stops at the first failing stage. Nothing here pushes, deploys to a cluster or touches docs/.
set -euo pipefail
cd "$(dirname "$0")/.."

ALL=(setup engine unit gpu model reload traffic llm summary)
STAGES=("$@"); [ ${#STAGES[@]} -gt 0 ] || STAGES=("${ALL[@]}")
for s in "${STAGES[@]}"; do
  [[ " ${ALL[*]} " == *" $s "* ]] || { sed -n '2,22p' "$0"; echo "unknown stage: $s" >&2; exit 2; }
done

RUN=${RUN_DIR:-logs/run_all/$(date +%Y%m%d-%H%M%S)}
mkdir -p "$RUN"
PY=.venv-agent/bin/python
RUN_NAME=$(sed -n 's/^run_name: *//p' training/pipeline.yaml | tr -d '"' | awk '{print $1}')
PKG=".pipeline/$RUN_NAME/pkg-gptq"
QUICK=${QUICK:-0}

stage() {  # stage <name> <command...>: run, log, time, stop on failure
  local name=$1; shift
  local t0=$SECONDS
  printf '\n== %s  (log: %s/%s.log)\n' "$name" "$RUN" "$name"
  local rc
  # A subshell with errexit on: inside an `if`, bash would ignore set -e in the stage's functions.
  set +e
  (set -e; "$@") 2>&1 | tee "$RUN/$name.log"
  rc=${PIPESTATUS[0]}
  set -e
  if [ "$rc" -eq 0 ]; then
    printf '== %s: ok in %ss\n' "$name" $((SECONDS - t0))
  else
    printf '== %s: FAILED (exit %s) after %ss, see %s/%s.log\n' "$name" "$rc" $((SECONDS - t0)) "$RUN" "$name" >&2
    exit 1
  fi
}

do_setup() {
  if [ ! -x "$PY" ]; then
    uv venv -p 3.11 .venv-agent
    uv pip install -p .venv-agent -r mcp_agent/requirements.txt pytest pytest-asyncio
  fi
  if [ -z "$(ls -A models/finance-qwen/1 2>/dev/null)" ]; then
    hf download Qwen/Qwen2-0.5B-Instruct-GPTQ-Int4 --local-dir models/finance-qwen/1
  fi
  echo "agent environment and base weights present"
}

do_model() {
  if [ "${RETRAIN:-0}" = 1 ] || [ ! -d "$PKG" ]; then
    [ -x .venv-train/bin/python ] && [ -x .venv-quant/bin/python ] || scripts/pipeline.sh setup
    scripts/pipeline.sh eval-base
    scripts/pipeline.sh all   # train, merge, quantize, package, eval (deploys fp16 then INT4), compare
  else
    echo "fine-tuned package found: $PKG (RETRAIN=1 rebuilds it)"
  fi
  scripts/pipeline.sh deploy gptq
  "$PY" scripts/eval_sentiment.py --label "$RUN_NAME-gptq" --out "$RUN/eval_${RUN_NAME}-gptq.json" \
    --summary-out "$RUN/eval_summary.json"
}

do_traffic() {
  local args=(--arms agent)
  [ "${COMPARE:-0}" = 1 ] && args=(--arms static-8 static-256 agent)
  [ "$QUICK" = 1 ] && args+=(--quiet-s 30 --busy-s 210)
  TRAFFIC_OUT="$RUN/traffic" "$PY" scripts/traffic_experiment.py "${args[@]}"
}

do_llm() {
  if ! command -v ollama >/dev/null || ! curl -sf localhost:11434/api/tags >/dev/null; then
    echo "Ollama is not running: skipped (install Ollama and run: ollama pull qwen2.5:3b)"; return 0
  fi
  local src="$RUN/traffic/agent_rep0.decisions.jsonl"
  [ -f "$src" ] || src=results/traffic/agent_rep0.decisions.jsonl
  "$PY" scripts/llm_decision_latency.py "$src" "$RUN/llm_decision_latency.json"
}

do_summary() {
  RUN="$RUN" "$PY" - <<'EOF'
import glob, json, os
run = os.environ["RUN"]
def load(p):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return None
print(f"run: {run}")
ev = [load(p) for p in glob.glob(f"{run}/eval_*-gptq.json")]
for e in filter(None, ev):
    m = e["metrics"]
    print(f"model    accuracy {m['accuracy']:.3f}, macro-F1 {m['macro_f1']:.3f} on the held-out split")
r = load(f"{run}/reload_downtime.json")
if r:
    d = r["downtime_s"]
    print(f"reload   {r['successes']}/{r['attempts']} verified, downtime median {d['median']} s, p95 {d['p95']} s")
a = load(f"{run}/traffic/agent_rep0.json")
if a:
    busy_from = a["schedule"][0][0]
    busy_to = busy_from + a["schedule"][1][0]
    print("traffic  the agent under a load spike (30 s windows; requests within the SLO):")
    for w in a["windows"]:
        if not w["sent"]:
            continue
        rate = a["schedule"][1][1] if busy_from <= w["from_s"] < busy_to else a["schedule"][0][1]
        events = [f"reload -> max_num_seqs {c['config']['max_num_seqs']} ({c['downtime_s']} s)"
                  for c in a["changes"] if c["t_s"] is not None and w["from_s"] <= c["t_s"] < w["from_s"] + 30]
        bar = "#" * round(20 * w["slo_attainment"])
        print(f"         {w['from_s']:4.0f}s {rate:4.0f} rps  {w['slo_attainment']:6.1%} {bar:20s} {'; '.join(events)}")
s = load(f"{run}/traffic/summary.json")
if s:
    for arm, v in s["arms"].items():
        print(f"traffic  {arm:10s} within SLO {v['slo_attainment']['median']:.1%}, failed {v['failed']['median']:.0f}, "
              f"reloads {v['reloads']['median']:.0f}, downtime {v['downtime_s']['median']:.0f} s")
l = load(f"{run}/llm_decision_latency.json")
if l:
    from collections import Counter
    print(f"llm      {l['decisions']} decisions, median {l['latency_s']['median']} s, "
          f"actions {dict(Counter(x['llm_action'] for x in l['rows']))}")
for name in ("unit", "gpu"):
    p = f"{run}/{name}.log"
    if os.path.exists(p):
        last = [x for x in open(p).read().splitlines() if "passed" in x or "failed" in x]
        print(f"{name:8s} {last[-1].strip('= ') if last else '?'}")
EOF
}

for s in "${STAGES[@]}"; do
  case $s in
    setup)   stage setup do_setup ;;
    engine)  stage engine scripts/engine_up.sh up ;;
    unit)    stage unit "$PY" -m pytest -q -p no:cacheprovider ;;
    gpu)     stage gpu "$PY" -m pytest -m engine -q -p no:cacheprovider tests/engine tests/faults ;;
    model)   stage model do_model ;;
    reload)  stage reload "$PY" scripts/bench_reload.py --n "$([ "$QUICK" = 1 ] && echo 5 || echo 20)" \
               --out "$RUN/reload_downtime.json" ;;
    traffic) stage traffic do_traffic ;;
    llm)     stage llm do_llm ;;
    summary) stage summary do_summary ;;
  esac
done
