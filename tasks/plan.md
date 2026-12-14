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

- [x] 3.0 Timeboxed spike: newer Triton vLLM image. **Skipped** (deviation): the GPTQ export loads
      in the current image on the `gptq_marlin` kernel, so option A stands.
- [x] 3.1 Pinned environments: `training/requirements-train.lock` and `training/requirements-quant.lock`
      (two, not one: GPTQModel 7.14 needs `tokenicer==0.0.30`). `scripts/pipeline.sh setup` rebuilds both.
- [x] 3.2 `scripts/pipeline.sh setup|train|merge|quantize|package|deploy|eval|eval-base|compare|all`,
      config in `training/pipeline.yaml` (seed, dataset and model revisions pinned).
- [x] 3.3 Evaluation through Triton on the held-out `validation` split → `results/eval.json` and
      `results/eval/*.json` (outputs, confusion matrices, bootstrap CIs). Existing adapter first, then a full run.
- [x] 3.4 Deploy through the Executor (`apply(..., model=path)`), verified, with rollback to the previous weights.

Results (details and caveats in SPEC §8): fine-tuned GPTQ INT4 accuracy 0.899 / macro-F1 0.867 against
the stock base 0.172 / 0.113 (+0.727 accuracy, 95% CI 0.707 to 0.747). INT4 costs nothing measurable
against fp16. The existing adapter is worse than base. Training is byte-reproducible; INT4 serving
changes about 2.5% of answers between runs.

Reproduce:

```bash
scripts/pipeline.sh setup                     # once
scripts/engine_up.sh up                       # Docker engine harness
scripts/pipeline.sh eval-base                 # reference: stock base model
scripts/pipeline.sh all                       # train, merge, quantize, package, eval, compare
.venv-agent/bin/pytest -q tests/test_sentiment.py tests/test_package.py tests/test_executor.py
```

Not done: copying new weights to the cluster's model volume (deployment was tested on the Docker harness only).

## Phase 4: LLM policy and traffic experiment (done)

Scope changed by the user on 14 Dec 2026: Q-learning dropped; no policy-vs-policy comparison; one
quantized model (GPTQ INT4), no format comparison; experiments kept light. Results in SPEC §7.

- [x] 4.1 Open-loop load generator (`scripts/loadgen.py`, streamed, client TTFT/TPOT). Partial static
      sweep found the cancelled-stream unload bug (fixed in `vllm_obs`, engine test).
- [x] 4.2 ~~`QLearningPolicy`~~ dropped.
- [x] 4.3 LLM policy as an MCP client (`mcp_agent/llm_agent.py`, `propose_config`,
      `ExternalProposalPolicy`), CPU-only; decision latency measured on real states (median 2.2 s).
- [x] 4.4 Traffic experiment, one run per arm: fixed 8 / agent / fixed 256 → `results/traffic/`.
      Fixed 256 wins; the agent recovers from a bad start. Loop cadence bug fixed.

## Phase 5: README and claims report

- [x] 5.1 README rewritten as a tutorial for the new system (`scripts/agent_up.sh` added for the local path).
- [x] 5.2 `CLAIMS.md`: six claims rated (five proven, one partly) plus the adaptation question (not, for
      this model), each with a reproducing command; engine and fault tests re-run (11/11).
- [ ] 5.3 `docs/`: untouched (coursework; only if you confirm it is not submitted).
