#!/usr/bin/env bash
# Creates the secrets that are intentionally NOT stored in Git:
#   - grafana-secret : Grafana admin credentials (random password)
#   - inference-tls  : self-signed certificate for the Ingress host
#   - triton-api-keys: Triton restricted-API keys (infer-key, admin-key)
#   - agent-tokens   : bearer tokens of the agent (read-token, control-token)
#   - grafana-admin  : (only with OPERATOR_PROFILE=true) credentials for the
#                      kube-prometheus-stack Grafana, namespace "monitoring"
# Idempotent: existing secrets are left untouched.
set -euo pipefail

NAMESPACE="${NAMESPACE:-inference-monitoring}"
HOST="${INGRESS_HOST:-inference.local}"

kubectl get namespace "$NAMESPACE" >/dev/null 2>&1 || kubectl create namespace "$NAMESPACE"

if kubectl -n "$NAMESPACE" get secret grafana-secret >/dev/null 2>&1; then
    echo "grafana-secret already exists - skipping"
else
    PASSWORD="$(openssl rand -base64 18 | tr -d '/+=' | cut -c1-20)"
    kubectl -n "$NAMESPACE" create secret generic grafana-secret \
        --from-literal=admin-user=admin \
        --from-literal=admin-password="$PASSWORD"
    echo "grafana-secret created. Read the password with:"
    echo "  kubectl -n $NAMESPACE get secret grafana-secret -o jsonpath='{.data.admin-password}' | base64 -d"
fi

if kubectl -n "$NAMESPACE" get secret inference-tls >/dev/null 2>&1; then
    echo "inference-tls already exists - skipping"
else
    TMP="$(mktemp -d)"
    trap 'rm -rf "$TMP"' EXIT
    openssl req -x509 -nodes -newkey rsa:2048 -days 365 \
        -keyout "$TMP/tls.key" -out "$TMP/tls.crt" \
        -subj "/CN=$HOST" -addext "subjectAltName=DNS:$HOST" 2>/dev/null
    kubectl -n "$NAMESPACE" create secret tls inference-tls \
        --cert="$TMP/tls.crt" --key="$TMP/tls.key"
    echo "inference-tls created (self-signed for $HOST)"
fi

# Triton restricted-API keys (--http-restricted-api / --grpc-restricted-protocol):
#   infer-key: header required on inference; admin-key: header required on model management.
if kubectl -n "$NAMESPACE" get secret triton-api-keys >/dev/null 2>&1; then
    echo "triton-api-keys already exists - skipping"
else
    kubectl -n "$NAMESPACE" create secret generic triton-api-keys \
        --from-literal=infer-key="$(openssl rand -hex 24)" \
        --from-literal=admin-key="$(openssl rand -hex 24)"
    echo "triton-api-keys created"
fi

# Bearer tokens of the autonomic agent (REST and MCP): read (status, config) and control (changes, MCP).
if kubectl -n "$NAMESPACE" get secret agent-tokens >/dev/null 2>&1; then
    echo "agent-tokens already exists - skipping"
else
    kubectl -n "$NAMESPACE" create secret generic agent-tokens \
        --from-literal=read-token="$(openssl rand -hex 24)" \
        --from-literal=control-token="$(openssl rand -hex 24)"
    echo "agent-tokens created. Read the control token with:"
    echo "  kubectl -n $NAMESPACE get secret agent-tokens -o jsonpath='{.data.control-token}' | base64 -d"
fi

if [ "${OPERATOR_PROFILE:-false}" = "true" ]; then
    kubectl get namespace monitoring >/dev/null 2>&1 || kubectl create namespace monitoring
    if kubectl -n monitoring get secret grafana-admin >/dev/null 2>&1; then
        echo "grafana-admin already exists - skipping"
    else
        PASSWORD="$(openssl rand -base64 18 | tr -d '/+=' | cut -c1-20)"
        kubectl -n monitoring create secret generic grafana-admin \
            --from-literal=admin-user=admin \
            --from-literal=admin-password="$PASSWORD"
        echo "grafana-admin created in namespace monitoring"
    fi
fi
