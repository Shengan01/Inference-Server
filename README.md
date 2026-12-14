# Autonomic Inference Server: LLM serving with Triton and vLLM on Kubernetes

[![Serving](https://img.shields.io/badge/Inference-Triton%20+%20vLLM-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/triton-inference-server)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Kubernetes](https://img.shields.io/badge/Kubernetes-Kustomize-326CE5?logo=kubernetes&logoColor=white)](https://kubernetes.io/)
[![Prometheus](https://img.shields.io/badge/Prometheus-metrics%20%26%20alerts-E6522C?logo=prometheus&logoColor=white)](https://prometheus.io/)
[![Grafana](https://img.shields.io/badge/Grafana-v10.4-F46800?logo=grafana&logoColor=white)](https://grafana.com/)
[![GitOps](https://img.shields.io/badge/GitOps-ArgoCD-EF7B4D?logo=argo&logoColor=white)](https://argoproj.github.io/cd/)

A GPU inference service for a quantized LLM: **NVIDIA Triton Inference Server with a vLLM backend**, tunable at runtime. A small Python service changes the engine's batch capacity and reloads the model over REST or MCP. Kubernetes, Prometheus, Grafana and ArgoCD run, observe and deliver it.

On an RTX 4080 SUPER, raising `max_num_seqs` from 4 to 512 under load cut mean end-to-end latency from **2.8 s to 1.0 s** ([details and limits](#load-test-results)).

---

## LLM Serving

| | |
| :--- | :--- |
| **Server** | Triton `24.06-vllm-python-py3`, explicit model control (load and unload over HTTP) |
| **Engine** | vLLM: continuous batching. Triton runs the model in decoupled mode (`max_batch_size: 0`), so vLLM does the batching |
| **Model** | [`Qwen/Qwen2-0.5B-Instruct-GPTQ-Int4`](https://huggingface.co/Qwen/Qwen2-0.5B-Instruct-GPTQ-Int4): GPTQ 4-bit weights, 16-bit activations. Served under the name `finance-qwen`; the weights are the stock ones, not fine-tuned |
| **Engine arguments** | `model.json`: `dtype=float16`, `max_model_len=1024`, `gpu_memory_utilization=0.4`, `max_num_seqs=32` |

### Generate text

```bash
curl -sk --resolve "inference.local:443:$(minikube -p gpu ip)" \
  https://inference.local/v2/models/finance-qwen/generate \
  -d '{"text_input": "Analyze Q3 tech market earnings.", "parameters": {"stream": false, "temperature": 0, "max_tokens": 64}}'
```

### Tune the engine at runtime

`max_num_seqs` caps how many sequences vLLM processes at once; further requests wait. The agent writes the new value, then unloads and loads the model.

| Strategy | `max_num_seqs` | GPU memory share |
| :--- | :---: | :---: |
| `latency_optimized` | 8 | 0.4 |
| `balanced` | 64 | 0.6 |
| `aggressive` | 512 | 0.8 (0.6 on the GPU profile) |

```bash
curl -sk --resolve "inference.local:443:$(minikube -p gpu ip)" \
  https://inference.local/mcp/reconfigure/dynamic \
  -H 'content-type: application/json' -d '{"target_seqs": 64, "gpu_memory": 0.6}'
```

| Agent endpoint | Purpose |
| :--- | :--- |
| `GET /status` | Latency, GPU utilization, queue depth, throughput |
| `POST /reconfigure` | Apply a named strategy |
| `POST /reconfigure/dynamic` | Apply explicit values |
| `POST /mcp` | MCP (streamable HTTP): tools `get_health_status` and `reconfigure_server` |
| `GET /metrics/config` | Current engine settings for Prometheus |

Through the Ingress these paths carry an extra `/mcp` prefix, so the MCP endpoint is `https://inference.local/mcp/mcp`.

Reconfiguration is **requested by a client** (an operator, the test procedure or an MCP client). Alerts do not trigger it, and the model is unavailable while it reloads.

---

## Load Test Results

Real Triton + vLLM on an RTX 4080 SUPER (16 GB), 64 output tokens per request, latency measured end to end by a load generator inside the cluster.

| Phase | `max_num_seqs` | Concurrent requests per burst | Successful | Mean | p95 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Calm | 4 | 4 | 40/40 | 368 ms | 391 ms |
| Storm | 4 | 60 | 180/180 | 2790 ms | 5065 ms |
| After reload | 512 | 60 | 840/840 | 974 ms | 1116 ms |

How to read it:
* The starting value of 4 is deliberately low, so that batch capacity is the bottleneck. At 32, this small model showed no difference between the phases.
* The generator waits for each burst to finish, so the storm and recovery phases do not receive the same number of requests.
* CI runs the same procedure against a mock server with simulated latencies. It checks the wiring, not performance.

---

## Architecture

**Architektura klastra** (Architecture of the cluster):

```mermaid
flowchart LR
    classDef client fill:#1e293b,stroke:#64748b,stroke-width:2px,color:#ffffff;
    classDef k8s fill:#0f3b6d,stroke:#38bdf8,stroke-width:2px,color:#ffffff;
    classDef obs fill:#0e462a,stroke:#4ade80,stroke-width:2px,color:#ffffff;
    classDef sec fill:#5c1d24,stroke:#f87171,stroke-width:2px,color:#ffffff;
    classDef storage fill:#522e0a,stroke:#fbbf24,stroke-width:2px,color:#ffffff;

    USER["Inference clients<br/>test load"]:::client
    ADMIN["SRE and Operations"]:::client
    LB["Entry point: minikube IP, NodePort<br/>cloud: LoadBalancer<br/>inference.local, TLS"]:::k8s
    ING["NGINX Ingress Controller"]:::k8s

    subgraph Cluster ["Namespace: inference-monitoring"]
        direction TB
        subgraph Workloads ["Inference and control workloads"]
            direction LR
            TRITON["Triton Inference Server<br/>Deployment :8000 / :8002<br/>vLLM on GPU (mock on cpu-demo)"]:::k8s
            AGENT["MCP Agent and exporter<br/>Deployment, Python :5000"]:::k8s
        end
        subgraph Observability ["Observability layer"]
            direction LR
            PROM["Prometheus<br/>StatefulSet :9090"]:::obs
            RULES["Alerting rules<br/>ConfigMap, 4 alerts"]:::obs
            AM["Alertmanager<br/>Deployment :9093"]:::obs
            GRAF["Grafana<br/>Deployment :3000 /grafana"]:::obs
            SM["ServiceMonitors, PrometheusRule<br/>addons/operator-stack"]:::obs
        end
        subgraph State ["State and configuration"]
            direction LR
            PVC1[("PVC prometheus-storage 2Gi")]:::storage
            PVC2[("PVC grafana-storage 1Gi")]:::storage
            CM["ConfigMaps<br/>dashboard, datasource, model config"]:::storage
            SEC["Secrets created out of band<br/>grafana-secret, inference-tls"]:::storage
        end
        subgraph Security ["Security controls"]
            direction LR
            NP["NetworkPolicies<br/>default-deny + allow rules"]:::sec
            QUOTA["ResourceQuota, LimitRange<br/>4 CPU, 8Gi RAM"]:::sec
        end
    end

    CR["ClusterRole prometheus-reader-role<br/>cluster-scoped, read-only"]:::sec

    subgraph Operator ["Namespace: monitoring (optional operator profile, Helm)"]
        KPS["kube-prometheus-stack<br/>Operator, Prometheus,<br/>Alertmanager, Grafana"]:::obs
    end

    USER -->|HTTPS /v2| LB
    ADMIN -->|HTTPS /grafana, /mcp| LB
    LB --> ING
    ING -->|/v2| TRITON
    ING -->|/mcp| AGENT
    ING -->|/grafana| GRAF

    PROM -->|scrape :8002| TRITON
    PROM -->|scrape :5000/metrics/config| AGENT
    PROM -.->|evaluate| RULES
    PROM -->|firing alerts| AM
    GRAF -->|PromQL| PROM
    AGENT -->|PromQL| PROM
    AGENT -->|hot-reload :8000| TRITON

    PROM --> PVC1
    GRAF --> PVC2
    CM -.-> GRAF
    CM -.-> AGENT
    SEC -.-> GRAF
    SEC -.-> ING
    CR -.->|bound to prometheus-sa| PROM
    KPS -.->|discovers| SM
    KPS -.->|scrape| TRITON
    KPS -.->|scrape| AGENT

    style Cluster fill:#eef2f7,stroke:#475569,stroke-width:2px,color:#111111
    style Workloads fill:#e0f2fe,stroke:#38bdf8,color:#111111
    style Observability fill:#dcfce7,stroke:#4ade80,color:#111111
    style State fill:#fef3c7,stroke:#fbbf24,color:#111111
    style Security fill:#fee2e2,stroke:#f87171,color:#111111
    style Operator fill:#dcfce7,stroke:#4ade80,color:#111111
```

**Dostarczanie: CI/CD i GitOps** (Delivery pipeline):

```mermaid
flowchart LR
    classDef client fill:#1e293b,stroke:#64748b,stroke-width:2px,color:#ffffff;
    classDef k8s fill:#0f3b6d,stroke:#38bdf8,stroke-width:2px,color:#ffffff;
    classDef cicd fill:#3b1d5c,stroke:#c084fc,stroke-width:2px,color:#ffffff;
    classDef storage fill:#522e0a,stroke:#fbbf24,stroke-width:2px,color:#ffffff;
    classDef obs fill:#0e462a,stroke:#4ade80,stroke-width:2px,color:#ffffff;

    DEV["Developer<br/>git push to main"]:::client
    subgraph GHA ["GitHub Actions (5 jobs)"]
        direction TB
        J1["lint-and-validate<br/>yamllint, shellcheck, kubeconform"]:::cicd
        J2["security-audit<br/>Trivy IaC"]:::cicd
        J3["integration-test<br/>kind cluster, test Job"]:::cicd
        J4["build-scan-push<br/>build, Trivy image, push"]:::cicd
        J5["gitops-bump<br/>commit new image tag"]:::cicd
        J1 --> J2
        J1 --> J3
        J2 --> J4
        J3 --> J4
        J4 --> J5
    end
    GHCR[("ghcr.io<br/>mcp-agent image")]:::storage
    GIT["Git repository main<br/>k8s/overlays, image tag"]:::cicd
    ARGO["ArgoCD<br/>automated sync, prune, self-heal"]:::cicd
    APP1["inference-monitoring-app<br/>namespace inference-monitoring"]:::k8s
    APP2["kube-prometheus-stack and<br/>operator-stack-resources<br/>namespace monitoring"]:::obs

    DEV --> J1
    J4 -->|push image| GHCR
    J5 -->|commit tag| GIT
    ARGO -->|poll| GIT
    ARGO --> APP1
    ARGO -->|Helm chart + addon| APP2
    GHCR -.->|image pull| APP1

    style GHA fill:#f3e8ff,stroke:#c084fc,color:#111111
```

---

## Platform

### Kubernetes
* Kustomize base with overlays `gpu`, `cpu-demo`, `local-gpu` and `local-cpu`.
* Prometheus runs as a `StatefulSet` with its own volume; Triton, the agent, Grafana and Alertmanager run as `Deployments`.
* GPU profile: `nvidia.com/gpu: 1`, a shared model volume (`hostPath`, single node), `startupProbe` for model loading, `Recreate` rollout.
* NGINX Ingress with TLS, `ResourceQuota` and `LimitRange`.

### Observability
* Prometheus scrapes Triton every second and the agent every two seconds.
* Grafana datasource and dashboard are provisioned from ConfigMaps.
* Alerts go to Alertmanager (no external receiver configured).
* Optional operator profile (`k8s/addons/operator-stack`): `ServiceMonitor`, `PrometheusRule` and Helm values for `kube-prometheus-stack` 58.2.2.

### Delivery and Security
* GitHub Actions lints and validates every overlay, scans with Trivy, runs the test on `kind`, pushes the agent image to `ghcr.io` and commits the new tag.
* ArgoCD syncs the cluster from Git (automated, prune, self-heal).
* Default-deny `NetworkPolicy` with explicit allow rules, a read-only `ClusterRole`, dropped capabilities and non-root users (the NVIDIA Triton container runs as root).
* Secrets are generated by `scripts/bootstrap_secrets.sh` and are not stored in Git.

---

## Quick Start

### Prerequisites
* `kubectl` (v1.28+), `minikube`, `docker`
* For the GPU profile: an NVIDIA GPU, the NVIDIA runtime in Docker, and the model files

### 1. Deploy

Real Triton + vLLM (dedicated Minikube profile named `gpu`):
```bash
hf download Qwen/Qwen2-0.5B-Instruct-GPTQ-Int4 --local-dir models/finance-qwen/1
./scripts/deploy_minikube_gpu.sh
```

Without a GPU (mock Triton):
```bash
./scripts/deploy_minikube.sh cpu-demo
```

### 2. Access
Grafana, Triton and the MCP Agent are exposed through the NGINX Ingress (TLS, self-signed certificate):
```bash
echo "$(minikube ip) inference.local" | sudo tee -a /etc/hosts
# On Minikube the ingress controller is a NodePort service reachable at `minikube ip`; in a cloud cluster it receives a LoadBalancer address instead
kubectl -n inference-monitoring get secret grafana-secret -o jsonpath='{.data.admin-password}' | base64 -d
```

| Service | Address | Credentials | Description |
| :--- | :--- | :--- | :--- |
| **Grafana** | `https://inference.local/grafana/` | `admin` / generated password | Pre-configured dashboard |
| **Triton Server** | `https://inference.local/v2/health/ready` | None | Inference and health endpoints |
| **Agent** | `https://inference.local/mcp/health` | None | Reconfiguration REST API and MCP |

Prometheus and Alertmanager have no Ingress route (they are unauthenticated); reach them with port-forwarding:
```bash
./scripts/start_port_forward.sh &   # Prometheus :9090, Alertmanager :9093, plus local Triton/Agent/Grafana ports
```

### 3. Verify

```bash
./scripts/verify_security.sh
```

The load test runs as a Job inside the cluster, exits non-zero when a check fails, and writes `test-output.log` and `test-report.json`:
```bash
TEST_PROFILE=gpu LOADGEN_IMAGE=mcp-agent:local ./scripts/run_in_cluster_test.sh   # real Triton on the GPU
LOADGEN_IMAGE=mcp-agent:local ./scripts/run_in_cluster_test.sh                    # mock Triton
```

---

## Known Limitations

* **Latency metrics on the real engine:** Triton's duration counter does not cover vLLM generation, so the latency panel, latency alert and agent health status are only meaningful with the mock.
* **Reload means downtime:** one replica on one GPU.
* **No authentication** on the inference, model management or reconfiguration endpoints. Use it on a private network only.
* **Mock server:** it does not read the agent's configuration and switches to 512 on any reload.
* **Not highly available:** single replicas, `hostPath` model volume, self-signed TLS.

---

## Repository Structure

```
├── .github/
│   └── workflows/
│       └── ci-cd.yaml               # CI/CD: lint, kubeconform, Trivy, kind test, ghcr push, GitOps bump
├── docs/
│   ├── DOKUMENTACJA_TECHNICZNA.md   # Technical documentation
│   ├── INSTRUKCJA_URUCHOMIENIA_I_TESTOW.md # Run and test instructions
│   ├── ZADANIE_3_IMPLEMENTACJA_I_SPRAWOZDANIE.md # Task 3 report
│   └── ZADANIE_2_OPIS_I_ARCHITEKTURA.md # Architecture specification report
├── k8s/
│   ├── base/                        # Base Kubernetes resources
│   │   ├── namespace.yaml           # Namespace definition
│   │   ├── rbac.yaml                # RBAC roles and bindings
│   │   ├── resource-quota.yaml      # Resource quotas and limit ranges
│   │   ├── network-policy.yaml      # Network isolation policies
│   │   ├── prometheus/              # Prometheus StatefulSet, PVC, alerts, service
│   │   ├── grafana/                 # Grafana Deployment, PVC, datasources, dashboards
│   │   ├── alertmanager/            # Alertmanager Deployment, config, service
│   │   ├── triton/                  # Triton service and model configuration
│   │   ├── mcp-agent/               # MCP Agent Deployment and service
│   │   └── ingress/                 # Ingress routing rules
│   ├── overlays/
│   │   ├── cpu-demo/                # Lightweight CPU demonstration overlay (registry image)
│   │   ├── gpu/                     # GPU overlay: real Triton + vLLM (registry image)
│   │   └── local-cpu, local-gpu/    # Same, using the locally built mcp-agent image
│   ├── tests/                       # In-cluster load generator Job and test-only NetworkPolicies
│   ├── addons/
│   │   └── operator-stack/          # ServiceMonitors, PrometheusRule, Helm values (kube-prometheus-stack)
│   └── gitops/
│       ├── argocd-application.yaml          # Core stack Application
│       └── argocd-application-operator.yaml # Operator profile Applications
├── scripts/
│   ├── deploy_minikube.sh           # Deployment automation script (CPU / mock profile)
│   ├── deploy_minikube_gpu.sh       # GPU Minikube profile + real Triton and vLLM
│   ├── bootstrap_secrets.sh         # Creates Grafana and TLS secrets (not stored in Git)
│   ├── mock_triton_server.py        # Lightweight mock Triton server
│   ├── build_pdfs.py                # Builds docs/pdf/*.pdf from the Markdown documents
│   ├── capture_evidence.py          # Captures command output and UI screenshots into docs/img for the report
│   ├── test_k8s_simulation.py       # Load testing and verification script (runs in-cluster)
│   ├── run_in_cluster_test.sh       # Runs the test as a Job and extracts the report
│   ├── verify_security.sh           # Security audit script
│   └── start_port_forward.sh        # Port forwarding helper
├── mcp_agent/                       # Agent source code (FastAPI + MCP + Prometheus API)
└── grafana/dashboards/              # Grafana dashboard JSON (source of the dashboard ConfigMap)
```

---

## Metrics and Alerting

### Collected Metrics
* `nv_inference_request_duration_us`: Total request latency in microseconds.
* `nv_inference_queue_duration_us`: Time spent waiting in the execution queue.
* `nv_inference_request_success`: Total successful inference operations.
* `nv_gpu_utilization`: GPU compute utilization percentage.
* `nv_gpu_memory_used_bytes` / `nv_gpu_memory_total_bytes`: VRAM allocation.
* `triton_config_max_num_seqs`: Active batch parallelism setting.

### Alert Definitions (`k8s/base/prometheus/alerting-rules.yaml`, mirrored as `PrometheusRule` in the operator profile)
1. **`InferenceServerDown`** (`critical`): Triggered if Triton target is unreachable for > 10s.
2. **`HighInferenceLatency`** (`warning`): Triggered if average latency exceeds 50 ms for > 15s.
3. **`HighInferenceQueueDepth`** (`warning`): Triggered if the average queue time per request exceeds 100 ms for > 15s.
4. **`GPUMemorySaturation`** (`critical`): Triggered if VRAM utilization exceeds 85% for > 30s.

---

## Documentation

| Document | Content |
| :--- | :--- |
| [docs/INSTRUKCJA_URUCHOMIENIA_I_TESTOW.md](docs/INSTRUKCJA_URUCHOMIENIA_I_TESTOW.md) | How to deploy, access, test, run GitOps and the operator profile |
| [docs/ZADANIE_3_IMPLEMENTACJA_I_SPRAWOZDANIE.md](docs/ZADANIE_3_IMPLEMENTACJA_I_SPRAWOZDANIE.md) | Task 3: implementation description and test report |
| [docs/ZADANIE_2_OPIS_I_ARCHITEKTURA.md](docs/ZADANIE_2_OPIS_I_ARCHITEKTURA.md) | Task 2: functional description, architecture and test procedure |
| [docs/DOKUMENTACJA_TECHNICZNA.md](docs/DOKUMENTACJA_TECHNICZNA.md) | Detailed technical documentation |
| [docs/img/](docs/img/) | Screenshots used in the task 3 report (command output and Grafana/Prometheus/Alertmanager/GitHub Actions UIs) |
| [docs/pdf/](docs/pdf/) | PDF versions of the four documents above (regenerate with `python3 scripts/build_pdfs.py`; needs Chrome and `pip install markdown`) |

---

## License

This project is licensed under the [MIT License](LICENSE).
