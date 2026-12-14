# Autonomic Inference Server: self-tuning, self-healing LLM serving on Triton and vLLM

[![Serving](https://img.shields.io/badge/Inference-Triton%20+%20vLLM-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/triton-inference-server)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Kubernetes](https://img.shields.io/badge/Kubernetes-Kustomize-326CE5?logo=kubernetes&logoColor=white)](https://kubernetes.io/)
[![GitOps](https://img.shields.io/badge/GitOps-ArgoCD-EF7B4D?logo=argo&logoColor=white)](https://argoproj.github.io/cd/)

An LLM inference server that watches itself, decides, acts, checks the result and recovers, with no
human in the loop:
- **Engine:** NVIDIA Triton with the vLLM backend serves a Qwen2-0.5B model. The model is fine-tuned
  for financial sentiment with QLoRA and quantised to GPTQ INT4.
- **Agent:** reads the engine's own latency and queue metrics and changes its configuration
  (`max_num_seqs`, `gpu_memory_utilization`) through a closed loop with guardrails.
- **Safety:** every change is checked with a real request and rolled back if it fails.

What was measured, and what did *not* work out, is in **[CLAIMS.md](CLAIMS.md)**. The design and
decisions are in [SPEC.md](SPEC.md).

| Result (real engine, RTX 4080 SUPER) | |
|---|---|
| Fine-tuned INT4 vs stock base, held-out data | accuracy **0.899 vs 0.172** (+0.727, 95% CI 0.707–0.747) |
| INT4 vs fp16 of the fine-tuned model | −0.003 accuracy (not significant), half the weight memory |
| Verified reload, idle engine | median **9.9 s** downtime (20/20). One GPU means every reload is downtime |
| Corrupt weights deployed | rolled back automatically in 16 s |
| Load spike, 4 → 16 requests/s, engine at cap 8 | agent reloads to cap 16 within 30 s; 98–100% of requests back within SLO a minute later |
| LLM policy (CPU, `qwen2.5:3b`) | 2.1 s per decision, no GPU memory used |

---

## How it works

```mermaid
flowchart LR
    classDef eng fill:#0f3b6d,stroke:#38bdf8,color:#fff;
    classDef agt fill:#0e462a,stroke:#4ade80,color:#fff;
    classDef ext fill:#3b1d5c,stroke:#c084fc,color:#fff;

    C["Clients<br/>infer-key"]:::ext -->|generate| T
    subgraph Engine ["Triton 24.06 + vLLM 0.4.3 (one GPU)"]
        T["Triton :8000<br/>restricted APIs"]:::eng
        V["vllm_obs backend<br/>vLLM metrics :8003"]:::eng
        J[("model.json<br/>+ last known good")]:::eng
    end
    subgraph Agent ["Autonomic agent (one process, one writer)"]
        M["Monitor<br/>TTFT, TPOT p95, queue, KV"]:::agt --> P["Policy<br/>rules | llm"]:::agt
        P --> G["Guardrails<br/>bounds, hysteresis, cooldown,<br/>budget, dry-run, kill switch"]:::agt
        G --> X["Executor<br/>drain, write, load, verify,<br/>roll back"]:::agt
        D[("Decision log")]:::agt
    end
    L["LLM agent (CPU, Ollama)<br/>MCP client"]:::ext -->|propose_config| P
    V --> M
    T -->|health, probe, GPU memory| M
    X -->|unload / load| T
    X --> J
    X --> D
```

- **Monitor:** reads vLLM's own metrics. Triton's metrics cannot see vLLM's queue, so the `vllm_obs`
  backend exports them. It computes p95 TTFT and TPOT over 30 s, plus running and waiting requests and
  KV cache usage. A real generate request probes health.
- **Policy:** proposes a config. The **rules** policy ties each rule to a cause the signals can show,
  for example "requests wait while running at the cap, so raise the cap". The **llm** policy takes
  proposals from a local model over MCP. Neither can reload anything itself.
- **Guardrails:** they sit outside the policy, so no policy can bypass them:
  - one bounded step at a time;
  - 3 identical proposals in a row to scale up, 5 to scale down;
  - 120 s cooldown and at most 6 reloads per hour;
  - modes `dry-run` (the default), `on` and `off`.
- **Executor:**
  1. predicts memory, and refuses without data;
  2. waits for the old engine to drain and free the GPU;
  3. writes `model.json` atomically and loads;
  4. verifies with a real generate request;
  5. on failure, restores the last known good config.
- **Self-healing:** an unloaded model, a dead engine behind a READY flag, a failed load, or an OOM
  risk triggers a restore. Healing has its own budget, so a crash loop stops.

---

## Quick start (one GPU, Docker)

You need an NVIDIA GPU with the NVIDIA container runtime, Docker, [uv](https://docs.astral.sh/uv/) and
`openssl`. The Kubernetes deployment is [further down](#kubernetes).

### Everything in one command

```bash
scripts/run_all.sh            # setup, engine, tests, model, reload, traffic, llm, summary (~17 min)
QUICK=1 scripts/run_all.sh    # shorter measurements (~12 min)
scripts/run_all.sh unit gpu   # only some stages
RETRAIN=1 scripts/run_all.sh model   # rebuild the fine-tuned model first (long)
```

The script runs the stages below in order and stops at the first failure:

| Stage | What it does |
|---|---|
| `setup` | creates the agent environment and downloads the base weights, if missing |
| `engine` | starts real Triton + vLLM in Docker |
| `unit` | unit and integration tests (no GPU) |
| `gpu` | engine and fault-injection tests on the real engine |
| `model` | serves and evaluates the fine-tuned INT4 model, building it first if needed |
| `reload` | measures reload downtime |
| `traffic` | runs a load spike and shows the agent adapting the engine to it |
| `llm` | replays the recorded states through the LLM policy (skipped without Ollama) |
| `summary` | prints the key numbers |

Logs and measurements go to `logs/run_all/<time>/`; the committed `results/` stay as they are.

The steps below do the same by hand, one piece at a time.

### 1. Start the engine

```bash
uv venv -p 3.11 .venv-agent
uv pip install -p .venv-agent -r mcp_agent/requirements.txt pytest pytest-asyncio
hf download Qwen/Qwen2-0.5B-Instruct-GPTQ-Int4 --local-dir models/finance-qwen/1   # stock base weights
scripts/engine_up.sh up
```

The script starts the same Triton image, backend and restricted APIs as the GPU overlay, on ports:

| Port | Serves |
|---|---|
| 18000 | HTTP |
| 18002 | Triton metrics |
| 18003 | vLLM metrics |

It generates the Triton keys once, into `.engine/secrets.env` (not in Git). It serves the stock base
model until you deploy the fine-tuned one (step 6).

```bash
. .engine/secrets.env
curl -s localhost:18000/v2/models/finance-qwen/generate -H "infer-key: $INFER_KEY" \
  -d '{"text_input": "Shares jump after record quarterly revenue. Sentiment?", "parameters": {"max_tokens": 16, "temperature": 0}}'
```

### 2. Start the agent

```bash
scripts/agent_up.sh                       # loop in dry-run: decides and logs, changes nothing
# AUTONOMIC_MODE=on scripts/agent_up.sh   # loop acts on the engine
```

The agent listens on `:8080`. Its tokens are generated into `.engine/agent.env`: one with a read
scope, one with a control scope.

```bash
. .engine/agent.env
curl -s localhost:8080/autonomic -H "Authorization: Bearer $AGENT_READ_TOKEN"              # mode, policy, last decision
curl -s "localhost:8080/autonomic/decisions?limit=5" -H "Authorization: Bearer $AGENT_READ_TOKEN"
curl -s -X POST localhost:8080/autonomic/mode -H "Authorization: Bearer $AGENT_CONTROL_TOKEN" \
  -H 'content-type: application/json' -d '{"mode": "off"}'                                 # kill switch
```

### 3. Watch it react to traffic

The experiment script runs its own copy of the loop (rules policy, production guardrails, mode `on`). Stop
`agent_up.sh` first, so that only one writer touches the engine.

```bash
scripts/run_all.sh traffic summary   # the engine starts at cap 8, then traffic goes 4 -> 16 -> 4 requests/s, ~7 min
```

The summary prints the run as a timeline (30 s windows, share of requests within the SLO):

```
   0s    4 rps  100.0% ####################
  60s   16 rps    4.6% #                       spike: requests queue at the cap
  90s   16 rps    0.0%                         reload -> max_num_seqs 16 (33 s)
 120s   16 rps   61.5% ############
 150s   16 rps   98.1% ####################    recovered, no human involved
 300s    4 rps  100.0% ####################
```

Behind it, the decision log shows these steps:
1. TTFT rises over the SLO with requests waiting at the cap.
2. Three identical proposals pass the hysteresis.
3. The cap doubles, the reload is verified, and TTFT falls back.

`COMPARE=1 scripts/run_all.sh traffic` also runs fixed caps on the same traffic, for reference.

### 4. Let a local LLM decide (optional)

The LLM policy runs on the CPU, so it cannot take GPU memory from the engine. You need
[Ollama](https://ollama.com) with `ollama pull qwen2.5:3b`.

```bash
AUTONOMIC_POLICY=llm AUTONOMIC_MODE=on scripts/agent_up.sh
. .engine/agent.env && AGENT_URL=http://localhost:8080 AGENT_CONTROL_TOKEN=$AGENT_CONTROL_TOKEN \
  LLM_LOG_PATH=.engine/llm.jsonl .venv-agent/bin/python mcp_agent/llm_agent.py
```

Every 10 s the LLM agent:
1. reads `get_autonomic_status` over MCP;
2. asks the model for one action (hold, cap ×2 or ÷2, memory ±0.1) with a reason;
3. submits the action with `propose_config`.

The loop treats the proposal like any other policy's. A stale or failed proposal means hold.

### 5. Break it and watch it heal

```bash
.venv-agent/bin/pytest -m engine tests/faults -v -s   # unload, dead engine, bad args, GPU hog, Triton down
```

### 6. Fine-tune, quantise and deploy your own model

```bash
scripts/pipeline.sh setup        # pinned training and quantisation environments (once)
scripts/pipeline.sh eval-base    # reference: the stock base model, through Triton
scripts/pipeline.sh all          # QLoRA (Unsloth) -> merge -> GPTQ INT4 -> package -> eval -> compare
scripts/pipeline.sh deploy gptq  # serve it: verified, rolls back on failure
```

The settings are in `training/pipeline.yaml`: seed, dataset, and model revisions, all pinned. The
evaluation uses the held-out validation split with strict answer parsing and paired bootstrap
confidence intervals; results go to `results/eval/`.

---

## Configuration

The agent reads these environment variables. The defaults are for the cluster; `scripts/agent_up.sh`
sets the local ones.

| Variable | Default | Meaning |
|---|---|---|
| `AUTONOMIC_MODE` | `dry-run` | `on`, `dry-run` or `off` (kill switch) |
| `AUTONOMIC_POLICY` | `rules` | `rules` or `llm` |
| `SLO_TTFT_P95_S`, `SLO_TPOT_P95_S` | 1.0, 0.05 | latency SLO |
| `AUTONOMIC_INTERVAL_S`, `AUTONOMIC_WINDOW_S` | 10, 30 | loop period, signal window |
| `AUTONOMIC_HYSTERESIS_UP` / `_DOWN` | 3 / 5 | identical proposals needed in a row |
| `AUTONOMIC_COOLDOWN_S`, `AUTONOMIC_MAX_RELOADS_PER_HOUR` | 120, 6 | reload pacing |
| `AUTONOMIC_SEQS_BOUNDS`, `AUTONOMIC_UTIL_BOUNDS` | `8,512`, `0.3,0.7` | hard bounds |
| `AGENT_READ_TOKEN`, `AGENT_CONTROL_TOKEN` | none (refuse) | agent bearer tokens |
| `TRITON_INFER_KEY`, `TRITON_ADMIN_KEY` | none | keys for Triton's restricted APIs |
| `OLLAMA_MODEL` (LLM agent) | `qwen2.5:3b` | decision model, run with `num_gpu=0` |

### API

| Endpoint | Token | Purpose |
|---|---|---|
| `GET /health`, `GET /metrics/config` | none | liveness, config for Prometheus |
| `GET /status`, `GET /config` | read | engine status, running config (from `model.json`) |
| `GET /autonomic`, `GET /autonomic/decisions` | read | loop state, decision log |
| `POST /autonomic/mode` | control | `on`, `dry-run` or `off` |
| `POST /reconfigure`, `POST /reconfigure/dynamic` | control | operator change: verified, rolled back on failure, counts against the budget |
| `POST /mcp` | control | MCP tools: `get_health_status`, `get_engine_config`, `get_autonomic_status`, `reconfigure_server`, `set_engine_config`, `propose_config` |

---

## Tests

```bash
.venv-agent/bin/pytest -q                                    # 125 unit and integration tests, no GPU (CI)
.venv-agent/bin/pytest -m engine tests/engine tests/faults   # 11 tests on the real engine (GPU, ~5 min)
```

The unit tests use a mock Triton that honours `model.json`: its capacity, memory and failing loads.
Its numbers are labelled `mock` and are never used as performance results.

---

## Kubernetes

The same agent runs in the cluster next to Triton:
- **Base:** Kustomize, with the loop in `dry-run`.
- **Overlays:** `gpu` (real engine, loop `on`), `cpu-demo` (mock), and `local-gpu` / `local-cpu`
  (locally built image).
- **Monitoring:** Prometheus scrapes Triton (`:8002`), vLLM (`:8003`) and the agent. Grafana shows
  latency and queue panels on the `vllm:*` metrics, with alerts on TTFT, TPOT, waiting requests and
  missing metrics.
- **Network:** the Ingress (TLS) exposes only generate and readiness for Triton, plus the agent under
  `/mcp`. NetworkPolicies default to deny.
- **Delivery:** GitHub Actions lints, scans (Trivy), tests on kind and pushes the agent image. ArgoCD
  syncs `main` with prune and self-heal.

```bash
scripts/bootstrap_secrets.sh                  # Grafana, TLS and agent/Triton keys (not in Git)
./scripts/deploy_minikube_gpu.sh              # real Triton + vLLM on a GPU minikube profile
./scripts/deploy_minikube.sh cpu-demo         # without a GPU (mock Triton)
```

The cluster path was not re-run for the measurements in this README; they come from the Docker harness.

---

## Known limitations

- **One GPU, one replica:** every reload is downtime (about 10 s idle, 30–40 s under overload while the
  old engine drains). A second replica or a newer engine with live reconfiguration would remove it.
- **The 33 s reload under load is the price of adapting on one GPU:** requests that arrive during it
  fail. For this small model, a generous fixed `max_num_seqs` set in advance also avoids the spike
  ([CLAIMS.md](CLAIMS.md)). Adapting pays off when the right setting isn't known in advance or changes.
- **The LLM policy agrees with the rules on recorded states,** but was tuned on them and has not driven
  the real engine under live traffic.
- **Triton 24.06 / vLLM 0.4.3:** the image is old. The `vllm_obs` backend works around the missing
  metrics and two shutdown bugs.
- **Not done:** copying new weights to the cluster's model volume.

---

## Repository structure

```
├── CLAIMS.md                    # findings and claims report (what was measured, ratings, commands)
├── SPEC.md                      # design, decisions, verified facts
├── mcp_agent/
│   ├── server.py                # FastAPI REST + MCP server, runs the loop
│   ├── llm_agent.py             # LLM policy: MCP client + local model (CPU)
│   ├── auth.py                  # bearer tokens: read, control
│   └── autonomic/               # monitor, policy, guardrails, controller, executor, external (LLM mailbox)
├── k8s/                         # Kustomize base, overlays (gpu, cpu-demo, local-*), vllm_obs backend, GitOps
├── training/                    # QLoRA, merge, GPTQ quantise, package, pipeline.yaml, lock files
├── scripts/
│   ├── run_all.sh               # everything in one command (stages, logs per run)
│   ├── engine_up.sh             # real Triton + vLLM in Docker
│   ├── agent_up.sh              # the agent against it
│   ├── pipeline.sh              # model pipeline
│   ├── traffic_experiment.py    # the agent adapting to a load spike (fixed caps optional)
│   ├── loadgen.py               # open-loop Poisson load, streamed, TTFT/TPOT per request
│   ├── bench_reload.py          # reload downtime
│   ├── closed_loop_run.py       # loop on vs dry-run at a fixed rate
│   ├── llm_decision_latency.py  # LLM decisions on recorded states
│   └── eval_sentiment.py        # held-out evaluation through Triton
├── tests/                       # unit (mock Triton), engine/ and faults/ (real GPU)
├── results/                     # measured results (JSON), referenced from CLAIMS.md
└── docs/                        # university coursework (Polish), describes the earlier system
```

`docs/` describes the system before this work (client-triggered reconfiguration) and was left
unchanged.

## License

[MIT](LICENSE)
