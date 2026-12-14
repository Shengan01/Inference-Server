# Plan: Autonomic Inference Server

Design: [SPEC.md](../SPEC.md). Each phase ends with evidence, then waits for approval.
Tests: `pytest` under `tests/` (unit, no GPU), `tests/engine/` (real Triton in Docker, GPU),
`tests/faults/` (fault injection, GPU). Mock results are labelled `mock` in every output.

## Phase 1: Engine signals, reload safety, rollback, authentication (done, awaiting approval)

Reproduce:

```
uv venv -p 3.11 .venv-agent && uv pip install -p .venv-agent -r mcp_agent/requirements.txt pytest pytest-asyncio
.venv-agent/bin/pytest -q                                   # unit tests (no GPU), also in CI
scripts/engine_up.sh up                                     # real Triton 24.06 + vLLM in Docker (GPU)
.venv-agent/bin/pytest -m engine tests/engine -v -s         # engine tests on the real engine
.venv-agent/bin/python scripts/bench_reload.py --n 20       # reload downtime -> results/reload_downtime.json
```

- [x] 1.1 `vllm_obs` backend (`k8s/overlays/gpu/vllm_obs/model.py`) serves vLLM metrics on `:8003`;
      Service port, Prometheus job `vllm`, alerts on TTFT, TPOT, waiting requests and missing metrics.
- [x] 1.2 Engine harness `scripts/engine_up.sh` (same image, backend, seeds and restricted APIs as the GPU overlay).
- [x] 1.3 Executor (`mcp_agent/autonomic/`): memory prediction (no data = refuse), unload and wait
      for the old engine and its memory, atomic `model.json` write, load, ready, verify generate, LKG rollback.
- [x] 1.4 Reload downtime: 20/20 verified, median 13.95 s, p95 14.45 s (`results/reload_downtime.json`).
- [x] 1.5 Config truth: `/metrics/config`, `/config` and MCP read `model.json`; `config.pbtxt` is
      Git-owned and has no engine arguments.
- [x] 1.6 Authentication: agent bearer tokens (read, control); Triton restricted APIs (infer-key,
      admin-key, HTTP and gRPC); Ingress routes only generate and readiness; NetworkPolicy narrowed;
      live checks added to `scripts/verify_security.sh`.
- [x] 1.7 Mock honours `model.json` (capacity, memory, failing loads), restricted APIs, `mock="true"`
      labels; the ConfigMap is generated from the script (single source).
- [x] 1.8 MCP: truthful tools (`get_health_status`, `get_engine_config`, `reconfigure_server`,
      `set_engine_config`); protocol test with the official client.

## Phase 2: Rule-based closed loop and self-healing (done, awaiting approval)

Reproduce:

```
.venv-agent/bin/pytest -q                                          # unit tests incl. loop, guardrails, healing
scripts/engine_up.sh up
.venv-agent/bin/pytest -m engine tests/faults -v -s                # fault injection on the real engine
.venv-agent/bin/python scripts/closed_loop_run.py --mode dry-run --start-seqs 8 --rate R --duration 360
.venv-agent/bin/python scripts/closed_loop_run.py --mode on      --start-seqs 8 --rate R --duration 360
```

- [x] 2.0 Reload downtime cut: `vllm_obs` polls for shutdown every 0.1 s (stock: 5 s); median 13.95 s → 9.94 s (20/20, `results/reload_downtime.json`).
- [x] 2.1 Monitor (`autonomic/monitor.py`): reads vLLM `:8003` and Triton directly; p95 TTFT and TPOT
      from histogram bucket deltas over a 30 s window; reset on engine restart; missing data is None.
- [x] 2.2 `Policy` interface (`autonomic/policy.py`); `RulesPolicy`.
- [x] 2.3 Guardrails (`autonomic/guardrails.py`): bounds, step, hysteresis, cooldown, reloads/hour,
      dry-run, kill switch, heal budget; table-driven tests.
- [x] 2.4 Controller (`autonomic/controller.py`) running in the agent; decision log (JSONL, API,
      counters); `/autonomic`, `/autonomic/decisions`, `POST /autonomic/mode`; Grafana latency and
      queue panels on `vllm:*`; base dry-run, GPU overlay on. Not done: Alertmanager webhook to the
      agent (the loop reads the engine itself; an alert would only duplicate that input).
- [x] 2.5 Fault tests (`tests/faults/`, real engine): external unload, dead stub behind a READY flag,
      failed external load (bad args), GPU hog → LKG would OOM, unresponsive Triton.
- [x] 2.6 Closed-loop run under open-loop load (`scripts/closed_loop_run.py`, `results/closed_loop_*`).

## Phase 3: Model pipeline and evaluation

- [ ] 3.0 Timeboxed spike: newer Triton vLLM image (signals, `model.json`, downtime, compressed-tensors). Decide A or B.
- [ ] 3.1 Rebuild the training env (pinned, `training/requirements.lock`).
- [ ] 3.2 `scripts/pipeline.sh train|merge|quantize|eval|package|deploy|all`, with config in `training/pipeline.yaml`.
- [ ] 3.3 Evaluation through Triton on the held-out `validation` split: base versus fine-tuned,
      accuracy and macro-F1, with confusion matrices → `results/eval.json`. Existing adapter first, then a full run.
- [ ] 3.4 Deploy the fine-tuned model through the Executor (verified, with rollback).

## Phase 4: Q-learning, LLM policy, comparison

- [ ] 4.1 Static sweep (open-loop Poisson load generator, seeded traces). Look for a constraint
      without a single static winner (SPEC §7). Report the finding before continuing.
- [ ] 4.2 `QLearningPolicy`: its `suggest_action` drives proposals; table persisted; training protocol documented.
- [ ] 4.3 `LLMPolicy` as an MCP client (CPU model unless decided otherwise); decision latency measured.
- [ ] 4.4 Comparison: best static vs rules vs Q-learning vs LLM, at least 5 repetitions, median
      and IQR, downtime counted → `results/comparison/`.

## Phase 5: README and claims report

- [ ] 5.1 README rewritten for the new system.
- [ ] 5.2 `CLAIMS.md`: each of the six claims rated proven, partly or not, with a reproducing command and its result.
- [ ] 5.3 `docs/`: only if you confirm it is not submitted.
