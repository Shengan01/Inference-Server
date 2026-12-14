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

## Phase 2: Rule-based closed loop and self-healing

- [ ] 2.1 `Observation` from Prometheus (TTFT and TPOT p95 from histograms, running, waiting,
      KV, rate) plus a direct health probe. Missing data is explicit, never zero.
- [ ] 2.2 `Policy` interface; `RulesPolicy`.
- [ ] 2.3 Guardrails: bounds, step size, hysteresis, cooldown, reloads/hour, dry-run, kill switch,
      all enforced in the Executor path.
  - Verify: table-driven unit tests for each rule.
- [ ] 2.4 Loop task in the agent process; decision log (JSONL + Prometheus counters); Grafana
      panels switched to `vllm:*` metrics; alerts rewritten on the real signals; Alertmanager
      webhook to the agent (logged as an input event only).
- [ ] 2.5 Fault tests (`tests/faults/`): external unload, stub kill, bad args, VRAM hog → OOM,
      Triton process kill, SLO breach under load. Each asserts detection, action, verified
      recovery and a log entry.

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
