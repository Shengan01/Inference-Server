#!/usr/bin/env bash
set -e

NAMESPACE="inference-monitoring"

echo "=========================================================="
echo "AUDYT BEZPIECZEŃSTWA KUBERNETES DLA CI/CD"
echo "Namespace: $NAMESPACE"
echo "=========================================================="

echo ""
echo "[1] Weryfikacja RBAC (Zasada najmniejszych uprawnień - Least Privilege)..."
echo "Czy prometheus-sa może czytać pody? (Oczekiwane: yes):"
kubectl auth can-i get pods --as=system:serviceaccount:$NAMESPACE:prometheus-sa -n $NAMESPACE || true

echo "Czy prometheus-sa może tworzyć lub usuwać pody? (Oczekiwane: no):"
kubectl auth can-i delete pods --as=system:serviceaccount:$NAMESPACE:prometheus-sa -n $NAMESPACE || true

echo "Czy prometheus-sa może czytać Secrets? (Oczekiwane: no):"
kubectl auth can-i get secrets --as=system:serviceaccount:$NAMESPACE:prometheus-sa -n $NAMESPACE || true

echo ""
echo "[2] Weryfikacja SecurityContext w podach (Non-root, Capabilities drop)..."
kubectl get pods -n $NAMESPACE -o jsonpath='{range .items[*]}{"Pod: "}{.metadata.name}{"\n  NonRoot: "}{.spec.securityContext.runAsNonRoot}{"\n  User: "}{.spec.securityContext.runAsUser}{"\n"}{end}' || true

echo ""
echo "[3] Weryfikacja NetworkPolicies (Zero Trust)..."
kubectl get networkpolicies -n $NAMESPACE

echo "Czy w repozytorium/klastrze nie ma jawnego hasla Grafany w manifestach? (Oczekiwane: brak trafien)"
# k8s/examples contains placeholder-only example manifests (CHANGE_ME), not real credentials
! grep -rn "admin-password:" k8s/ --exclude-dir=examples || { echo "BLAD: jawne haslo w manifestach"; exit 1; }

echo ""
echo "[4] Weryfikacja ResourceQuota i LimitRange..."
kubectl get resourcequota -n $NAMESPACE
kubectl get limitrange -n $NAMESPACE

echo ""
echo "[5] Uwierzytelnianie (z wnetrza klastra, z poda agenta): oczekiwane 403 / 401"
code_of() { kubectl -n "$NAMESPACE" exec deploy/mcp-agent -- curl -s -o /dev/null -w '%{http_code}' "$@"; }
c1="$(code_of -X POST http://triton-service:8000/v2/repository/models/finance-qwen/unload)"
echo "Triton unload bez admin-key: $c1"
c2="$(code_of -X POST -H 'Content-Type: application/json' -d '{"text_input":"x"}' http://triton-service:8000/v2/models/finance-qwen/generate)"
echo "Triton generate bez infer-key: $c2"
c3="$(code_of -X POST -H 'Content-Type: application/json' -d '{"strategy":"balanced"}' http://localhost:5000/reconfigure)"
echo "Agent /reconfigure bez tokenu: $c3"
c4="$(code_of -X POST http://localhost:5000/mcp)"
echo "Agent /mcp bez tokenu: $c4"
if [ "$c1" != 403 ] || [ "$c2" != 403 ] || [ "$c3" != 401 ] || [ "$c4" != 401 ]; then
    echo "BLAD: endpoint sterujacy lub inferencja dostepne bez uwierzytelnienia"; exit 1
fi

echo ""
echo "=========================================================="
echo "Audyt bezpieczeństwa zakończony."
echo "=========================================================="
