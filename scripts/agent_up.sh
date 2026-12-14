#!/usr/bin/env bash
# Run the autonomic agent locally against the Docker engine harness (scripts/engine_up.sh up first).
#
#   scripts/agent_up.sh                    # loop in dry-run: decides and logs, changes nothing
#   AUTONOMIC_MODE=on scripts/agent_up.sh  # loop acts (reloads the engine when the rules say so)
#   AUTONOMIC_POLICY=llm AUTONOMIC_MODE=on scripts/agent_up.sh   # then run mcp_agent/llm_agent.py beside it
#
# Agent tokens are generated once into .engine/agent.env (not in Git): AGENT_READ_TOKEN for reads,
# AGENT_CONTROL_TOKEN for changes, sent as "Authorization: Bearer <token>". Listens on :8080.
set -euo pipefail
cd "$(dirname "$0")/.."
ENGINE_DIR=${ENGINE_DIR:-$PWD/.engine}
[ -f "$ENGINE_DIR/secrets.env" ] || { echo "no $ENGINE_DIR/secrets.env: run scripts/engine_up.sh up first" >&2; exit 1; }
if [ ! -f "$ENGINE_DIR/agent.env" ]; then
  umask 077
  printf 'AGENT_READ_TOKEN=%s\nAGENT_CONTROL_TOKEN=%s\n' "$(openssl rand -hex 24)" "$(openssl rand -hex 24)" > "$ENGINE_DIR/agent.env"
fi
# The key files are generated, not in Git, so shellcheck cannot follow them.
set -a
# shellcheck source=/dev/null
. "$ENGINE_DIR/secrets.env"
# shellcheck source=/dev/null
. "$ENGINE_DIR/agent.env"
set +a
export TRITON_URL=http://localhost:18000 TRITON_METRICS_URL=http://localhost:18002/metrics \
  ENGINE_METRICS_URL=http://localhost:18003/metrics TRITON_ADMIN_KEY="$ADMIN_KEY" TRITON_INFER_KEY="$INFER_KEY" \
  MODEL_JSON_PATH="$ENGINE_DIR/repo/finance-qwen/1/model.json" PROMETHEUS_URL=${PROMETHEUS_URL:-http://127.0.0.1:9} \
  DECISION_LOG_PATH=${DECISION_LOG_PATH:-$ENGINE_DIR/decisions.jsonl} AUTONOMIC_MODE=${AUTONOMIC_MODE:-dry-run}
exec .venv-agent/bin/python -m uvicorn server:app --app-dir mcp_agent --host 127.0.0.1 --port "${AGENT_PORT:-8080}"
