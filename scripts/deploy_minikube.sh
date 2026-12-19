#!/usr/bin/env bash
set -e

echo "=========================================================="
echo "Deploying the inference cluster to Minikube"
echo "=========================================================="

MODE=${1:-"cpu-demo"}

# The GPU profile needs its own Minikube profile, the model on the node and the NVIDIA runtime.
if [ "$MODE" == "gpu" ]; then
    exec ./scripts/deploy_minikube_gpu.sh
fi

# 1. Minikube
if ! minikube status >/dev/null 2>&1; then
    echo "Minikube is not running. Starting it..."
    minikube start --driver=docker --cpus=4 --memory=6144
fi

# 2. Required add-ons
echo "Enabling add-ons: ingress, metrics-server..."
minikube addons enable ingress || true
minikube addons enable metrics-server || true

# 3. Build the agent image inside Minikube's Docker
echo "Budowanie obrazu mcp-agent w Minikube..."
minikube image build -t mcp-agent:local ./mcp_agent || (eval "$(minikube docker-env)" && docker build -t mcp-agent:local ./mcp_agent)

# 4. Apply the manifests with Kustomize
echo "Applying the ${MODE} overlay..."
# Secrets (Grafana admin password, TLS certificate) are not kept in Git.
./scripts/bootstrap_secrets.sh

# The local overlays use the image built above instead of the ghcr.io one.
if [ "$MODE" == "gpu" ]; then
    kubectl apply -k k8s/overlays/local-gpu
else
    kubectl apply -k k8s/overlays/local-cpu
fi

# 5. Wait for the pods
echo "Waiting for the pods in namespace 'inference-monitoring'..."
kubectl rollout status statefulset/prometheus -n inference-monitoring --timeout=180s || true
kubectl rollout status deployment/grafana -n inference-monitoring --timeout=180s || true
kubectl rollout status deployment/alertmanager -n inference-monitoring --timeout=180s || true
kubectl rollout status deployment/mcp-agent -n inference-monitoring --timeout=180s || true
kubectl rollout status deployment/triton-server -n inference-monitoring --timeout=180s || true

echo ""
echo "=========================================================="
echo "Deployment finished."
echo "=========================================================="
echo "Pods:"
kubectl get pods -n inference-monitoring -o wide
echo ""
echo "Access through the Ingress (needs an /etc/hosts entry):"
echo "  echo \"\$(minikube ip) inference.local\" | sudo tee -a /etc/hosts"
echo "  (if the Minikube address is unreachable from the host: 'minikube tunnel' and 127.0.0.1 in the entry)"
echo "Grafana:    https://inference.local/grafana/   (login: admin)"
echo "            Password: kubectl -n inference-monitoring get secret grafana-secret -o jsonpath='{.data.admin-password}' | base64 -d"
echo "Triton:     https://inference.local/v2/health/ready"
echo "MCP Agent:  https://inference.local/mcp/health"
echo "Prometheus / Alertmanager (bez Ingress, bez uwierzytelniania): ./scripts/start_port_forward.sh"
echo "=========================================================="
