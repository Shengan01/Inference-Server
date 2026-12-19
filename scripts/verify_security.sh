#!/usr/bin/env bash
set -e

NAMESPACE="inference-monitoring"

echo "=========================================================="
echo "KUBERNETES SECURITY AUDIT"
echo "Namespace: $NAMESPACE"
echo "=========================================================="

echo ""
echo "[1] RBAC (least privilege)..."
echo "Can prometheus-sa read pods? (expected: yes)"
kubectl auth can-i get pods --as=system:serviceaccount:$NAMESPACE:prometheus-sa -n $NAMESPACE || true

echo "Can prometheus-sa create or delete pods? (expected: no)"
kubectl auth can-i delete pods --as=system:serviceaccount:$NAMESPACE:prometheus-sa -n $NAMESPACE || true

echo "Can prometheus-sa read Secrets? (expected: no)"
kubectl auth can-i get secrets --as=system:serviceaccount:$NAMESPACE:prometheus-sa -n $NAMESPACE || true

echo ""
echo "[2] Pod securityContext (non-root, dropped capabilities)..."
kubectl get pods -n $NAMESPACE -o jsonpath='{range .items[*]}{"Pod: "}{.metadata.name}{"\n  NonRoot: "}{.spec.securityContext.runAsNonRoot}{"\n  User: "}{.spec.securityContext.runAsUser}{"\n"}{end}' || true

echo ""
echo "[3] NetworkPolicies..."
kubectl get networkpolicies -n $NAMESPACE

echo "No plain-text Grafana password in the manifests? (expected: no matches)"
# k8s/examples contains placeholder-only example manifests (CHANGE_ME), not real credentials
! grep -rn "admin-password:" k8s/ --exclude-dir=examples || { echo "ERROR: plain-text password in the manifests"; exit 1; }

echo ""
echo "[4] ResourceQuota and LimitRange..."
kubectl get resourcequota -n $NAMESPACE
kubectl get limitrange -n $NAMESPACE

echo ""
echo "[5] Authentication, from inside the agent pod: expected 403 / 401"
code_of() { kubectl -n "$NAMESPACE" exec deploy/mcp-agent -- curl -s -o /dev/null -w '%{http_code}' "$@"; }
c1="$(code_of -X POST http://triton-service:8000/v2/repository/models/finance-qwen/unload)"
echo "Triton unload without admin-key: $c1"
c2="$(code_of -X POST -H 'Content-Type: application/json' -d '{"text_input":"x"}' http://triton-service:8000/v2/models/finance-qwen/generate)"
echo "Triton generate without infer-key: $c2"
c3="$(code_of -X POST -H 'Content-Type: application/json' -d '{"strategy":"balanced"}' http://localhost:5000/reconfigure)"
echo "Agent /reconfigure without a token: $c3"
c4="$(code_of -X POST http://localhost:5000/mcp)"
echo "Agent /mcp without a token: $c4"
if [ "$c1" != 403 ] || [ "$c2" != 403 ] || [ "$c3" != 401 ] || [ "$c4" != 401 ]; then
    echo "ERROR: a control or inference endpoint works without authentication"; exit 1
fi

echo ""
echo "=========================================================="
echo "Security audit finished."
echo "=========================================================="
