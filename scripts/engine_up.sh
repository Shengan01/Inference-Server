#!/usr/bin/env bash
# Real Triton + vLLM engine in Docker, configured like the GPU overlay (same image, "vllm_obs" backend,
# config.pbtxt and model.json seeds, restricted APIs), for engine and fault tests without the cluster.
#
#   scripts/engine_up.sh up       start (or reuse) the engine and wait until the model is ready
#   scripts/engine_up.sh down     stop it (the repository in $ENGINE_DIR is kept, so model.json persists)
#   scripts/engine_up.sh reset    stop it and delete $ENGINE_DIR (fresh seeds and keys next time)
#
# Keys for the restricted APIs are generated once into $ENGINE_DIR/secrets.env (not in Git):
#   INFER_KEY -> header "infer-key" required on inference; ADMIN_KEY -> header "admin-key" required on
#   model-repository, model-config, shared-memory, statistics, trace and logging. Health stays open.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ENGINE_DIR="${ENGINE_DIR:-$ROOT/.engine}"
WEIGHTS_DIR="${WEIGHTS_DIR:-$ROOT/models/finance-qwen/1}"
NAME="${ENGINE_CONTAINER:-triton-engine}"
IMAGE="${TRITON_IMAGE:-nvcr.io/nvidia/tritonserver:24.06-vllm-python-py3}"
HTTP_PORT="${ENGINE_HTTP_PORT:-18000}"
METRICS_PORT="${ENGINE_METRICS_PORT:-18002}"
VLLM_PORT="${ENGINE_VLLM_METRICS_PORT:-18003}"
REPO="$ENGINE_DIR/repo"
VERSION_DIR="$REPO/finance-qwen/1"

seed() {
    mkdir -p "$VERSION_DIR"
    # Weights: hard links (no copy). model.json is a real file, owned by the agent at runtime.
    for f in "$WEIGHTS_DIR"/*; do
        [ -f "$f" ] || continue
        [ "$(basename "$f")" = "model.json" ] && continue
        ln -f "$f" "$VERSION_DIR/" 2>/dev/null || cp -f "$f" "$VERSION_DIR/"
    done
    # config.pbtxt is owned by Git: always re-seeded, as the Triton initContainer does.
    sed -n '/config.pbtxt: |/,/^kind:/p' "$ROOT/k8s/base/triton/model-configmap.yaml" \
        | sed '1d;$d' | sed 's/^    //' > "$REPO/finance-qwen/config.pbtxt"
    if [ ! -f "$VERSION_DIR/model.json" ]; then
        sed -n '/model.json: |/,$p' "$ROOT/k8s/base/triton/model-json-configmap.yaml" \
            | sed '1d' | sed 's/^    //' > "$VERSION_DIR/model.json"
    fi
    if [ ! -f "$ENGINE_DIR/secrets.env" ]; then
        umask 077
        printf 'INFER_KEY=%s\nADMIN_KEY=%s\n' "$(openssl rand -hex 24)" "$(openssl rand -hex 24)" \
            > "$ENGINE_DIR/secrets.env"
    fi
}

wait_ready() {
    for _ in $(seq 1 120); do
        if [ "$(curl -s -o /dev/null -w '%{http_code}' "localhost:$HTTP_PORT/v2/models/finance-qwen/ready")" = 200 ]; then
            echo "engine ready: http://localhost:$HTTP_PORT (metrics :$METRICS_PORT, vLLM metrics :$VLLM_PORT)"
            return 0
        fi
        if ! docker ps -q -f "name=^${NAME}$" | grep -q .; then
            echo "engine container exited:"; docker logs --tail 50 "$NAME" 2>&1 || true; return 1
        fi
        sleep 2
    done
    echo "engine not ready after 240 s"; docker logs --tail 50 "$NAME"; return 1
}

up() {
    if docker ps -q -f "name=^${NAME}$" | grep -q .; then wait_ready; return; fi
    docker rm -f "$NAME" >/dev/null 2>&1 || true
    seed
    # shellcheck disable=SC1091
    . "$ENGINE_DIR/secrets.env"
    # nofile: Docker's default soft limit (1024) is exhausted by ~1000 open streaming requests under overload,
    # which Kubernetes runtimes do not impose; capped logs keep a flood of warnings from filling the disk.
    docker run -d --name "$NAME" --gpus all --shm-size=2g --ulimit nofile=65536:65536 \
        --log-opt max-size=200m --log-opt max-file=2 \
        -p "$HTTP_PORT:8000" -p "$METRICS_PORT:8002" -p "$VLLM_PORT:8003" \
        -v "$REPO:/model_repository" \
        -v "$ROOT/k8s/overlays/gpu/vllm_obs:/opt/tritonserver/backends/vllm_obs:ro" \
        -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
        "$IMAGE" tritonserver \
        --model-repository=/model_repository --model-control-mode=explicit --load-model=finance-qwen \
        --allow-grpc=false \
        "--http-restricted-api=inference:infer-key=$INFER_KEY" \
        "--http-restricted-api=model-repository,model-config,shared-memory,statistics,trace,logging:admin-key=$ADMIN_KEY" \
        >/dev/null
    wait_ready
}

case "${1:-up}" in
    up) up ;;
    down) docker rm -f "$NAME" >/dev/null 2>&1 || true; echo "engine stopped" ;;
    reset) docker rm -f "$NAME" >/dev/null 2>&1 || true; rm -rf "$ENGINE_DIR"; echo "engine reset" ;;
    *) echo "usage: $0 up|down|reset"; exit 2 ;;
esac
