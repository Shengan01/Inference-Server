# Plan: Autonomic Inference Server

Design: [SPEC.md](../SPEC.md). Each phase ends with evidence, then waits for approval.
Tests: `pytest` under `tests/` (unit, no GPU), `tests/engine/` (real Triton in Docker, GPU),
`tests/faults/` (fault injection, GPU). Mock results are labelled `mock` in every output.

## Phase 1: Engine signals, reload safety, rollback, authentication

- [ ] 1.1 `vllm_obs` wrapper backend serving vLLM metrics on `:8003`; non-fatal bind with retry;
      Service port and Prometheus scrape job.
  - Verify: `tests/engine/test_signals.py`: under 96/32 load, waiting > 0, TTFT count rises,
    KV usage > 0; metrics are back after 5 reload cycles.
- [ ] 1.2 Engine harness: `scripts/engine_up.sh` (Docker, same image and args as the GPU overlay)
      so engine tests run without the cluster.
- [ ] 1.3 Executor rewrite (`mcp_agent/autonomic/executor.py`): lock, predicted-memory pre-check
      (no data = unsafe), unload → wait not-ready → write `model.json` → load → wait ready →
      verify generate → LKG rollback. Structured result, never `success: true` without a verified generate.
  - Verify: unit tests with a fake Triton covering every failure branch, plus the engine test
    "bad engine arg → rollback → serving LKG".
- [ ] 1.4 Reload downtime benchmark: 20 reloads, median, p95 and max of unload → first OK
      generate; written to `results/reload_downtime.json`.
- [ ] 1.5 Running-config truth: `/metrics/config` and the MCP resource read `model.json`;
      config seeds made consistent.
- [ ] 1.6 Authentication: bearer tokens (read, control) on REST and MCP; Ingress routes only
      generate and health with auth; repository API not routed; NetworkPolicy narrowed; check
      `--http-restricted-api` in 24.06.
  - Verify: `tests/test_auth.py` (401/403 on every route); `scripts/verify_security.sh` extended.
- [ ] 1.7 Mock honours config: reads `model.json` from a shared volume, applies `max_num_seqs`
      and the memory setting, and can be told to fail a load (for CI fault tests).
- [ ] 1.8 MCP: truthful tool descriptions; real protocol test (`mcp` client SDK over streamable
      HTTP, with auth).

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
