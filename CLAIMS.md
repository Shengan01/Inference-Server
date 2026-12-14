# Findings and claims report

What was built, what was measured, and how far each claim holds. Every number below comes from the real
engine, not from the mock:
- Triton `24.06-vllm-python-py3`, vLLM 0.4.3, with the `vllm_obs` backend;
- an RTX 4080 SUPER (16 GB);
- the fine-tuned Qwen2-0.5B, GPTQ INT4.

The mock is used only in unit tests, and its outputs are labelled `mock`. Measured 14 Dec 2026 on the
branch `feat/autonomic-control-loop`.

Ratings: **proven** (reproduced with the command shown), **partly** (holds with stated gaps), **not**.

Setup for every command below: [README › Quick start](README.md#quick-start-one-gpu-docker), step 1.

## Summary

| # | Claim (from the brief) | Rating |
|---|---|---|
| 1 | Trustworthy engine signals: TTFT, TPOT, running and waiting requests, KV cache usage | **proven** |
| 2 | A closed loop that runs on its own, with SLO, hysteresis, cooldown, bounded steps, reload budget, dry-run, kill switch and a full decision log | **proven** |
| 3 | Self-healing with verified changes and rollback to the last known good config | **proven** |
| 4 | One reproducible chain: QLoRA → merge → GPTQ INT4 → deploy, with the fine-tuned model evaluated against the base | **proven** |
| 5 | Policies behind one interface, guardrails outside them, an LLM policy acting through MCP without risking OOM | **partly** |
| 6 | Authentication on every control and model-management endpoint | **proven** |
| – | Adapting the config to traffic beats the best fixed config | **not** (for this model) |

## 1. Engine signals: proven

Triton cannot see vLLM's queue or its generation time:
- `nv_inference_pending_request_count` stayed at 0 while vLLM had 64 requests waiting.
- Triton's duration counter does not cover generation.

So a wrapper backend, `vllm_obs` (`k8s/overlays/gpu/vllm_obs/model.py`), serves vLLM's own metrics on
`:8003`. The loop computes p95 TTFT and TPOT from histogram bucket deltas over a 30 s window, the same
semantics as Prometheus' `histogram_quantile`. Missing data counts as unknown, never as zero.

```bash
.venv-agent/bin/pytest -m engine tests/engine -q -k "signals or survives"   # signals exported, port survives reloads
.venv-agent/bin/pytest -q tests/test_monitor.py                             # window, resets, missing data
```

Result: passed (the engine suite is 6/6, and 11/11 with the fault tests).

## 2. Closed loop with guardrails: proven

The loop (`mcp_agent/autonomic/controller.py`) works like this:
- It runs inside the agent every 10 s without any client call.
- Its policy proposes a change; the guardrails (`guardrails.py`) judge it, outside the policy:
  - bounds and one step at a time (cap ×2 or ÷2, memory ±0.1);
  - 3 consecutive identical proposals to scale up, 5 to scale down;
  - 120 s cooldown and at most 6 reloads per hour;
  - modes `on`, `dry-run` (the default) and `off` (kill switch).
- Every tick is logged as JSONL, with its inputs, proposal, verdict and outcome. The log is available
  through the API and as Prometheus counters.

```bash
.venv-agent/bin/pytest -q tests/test_policy_guardrails.py tests/test_controller.py tests/test_agent_api.py
.venv-agent/bin/python scripts/traffic_experiment.py     # real traffic, ~20 min, results/traffic/
```

Result: the unit tests pass. In the traffic run (see the experiment below), the loop raised the cap
30 s into the load spike. The reload was verified, and the next 30 s windows were back to 99–100% of
requests within the SLO.

Bug found and fixed: under overload the health probe waits behind the queue for 10 s, and the loop
then slept another 10 s, so it decided only every ~20 s. It now keeps a fixed cadence
(`test_slow_ticks_do_not_stretch_the_decision_interval`).

## 3. Self-healing and rollback: proven

Every change follows the same steps:
1. Predict memory; with no data, refuse.
2. Wait for the old engine to drain and release its GPU memory.
3. Write `model.json` atomically, then load.
4. Verify with a real generate request. Success is reported only if that request succeeds.
5. On any failure, restore the last known good config and verify it the same way.

The fault tests run on the real engine:
- external unload;
- a dead engine behind a READY flag;
- a failed load with bad arguments;
- a GPU hog that makes the last known good config OOM (restored with less memory);
- an unresponsive Triton (waited out, not acted on).

```bash
.venv-agent/bin/pytest -m engine tests/faults tests/engine -q   # 11 passed in 4 min 45 s
.venv-agent/bin/python scripts/bench_reload.py --n 20           # results/reload_downtime.json
```

| Measured | Value |
|---|---|
| Reload downtime, idle engine (20/20 verified) | median **9.94 s**, p95 10.40 s |
| Reload downtime under overload (the old engine drains its queue first) | 33 s and 40 s in two runs |
| Deploy of corrupt weights | rolled back in 16 s, serving again |

**One GPU means every reload is downtime**: Triton returns 404 while the model is unloaded.

Two engine bugs were found and fixed on the way:
- The stock backend polls its shutdown flag every 5 s. `vllm_obs` polls every 0.1 s, which cut the
  downtime from 13.95 s to 9.94 s.
- Clients that time out cancel their streams, and Triton 24.06's vLLM backend never completed those
  requests, so the next unload hung forever. `vllm_obs` now completes them
  (`test_reload_after_cancelled_streaming_requests`: failed before the fix, passes after it).

## 4. Model pipeline: proven

`scripts/pipeline.sh all` runs the whole chain on pinned environments and pinned dataset and model
revisions:
1. QLoRA with Unsloth (r16, 2 epochs);
2. merge into the fp16 base;
3. GPTQ INT4 (GPTQModel, group 128);
4. package;
5. deploy through the verified executor;
6. evaluate through Triton on the held-out validation split.

```bash
scripts/pipeline.sh setup && scripts/pipeline.sh eval-base && scripts/pipeline.sh all
```

| Model, served by Triton | Accuracy | Macro-F1 |
|---|---|---|
| Stock base, GPTQ INT4 | 0.172 | 0.113 |
| Fine-tuned, fp16 | 0.902 | 0.871 |
| **Fine-tuned, GPTQ INT4** (served) | **0.899** | **0.867** |

- Fine-tuning is better: accuracy +0.727, paired bootstrap 95% CI [0.707, 0.747].
- INT4 against fp16: −0.003, CI [−0.010, +0.003], so no measurable cost. The weights are 0.43 GB
  instead of 0.93 GB.

Caveats:
- The base model mostly answers with the first label listed. Reordering the labels lifts its macro-F1
  to 0.28–0.30, still far below the fine-tuned model.
- Training is byte-identical across runs. INT4 serving is not deterministic: about 2.5% of answers
  differ between runs (accuracy 0.897–0.902). fp16 shows no differences.
- Copying the weights to the cluster's model volume was not done; deployment was tested on the Docker
  harness.

## 5. Policies behind one interface: partly

What holds:
- `Policy.decide(signals, current) -> Proposal`. `AUTONOMIC_POLICY` selects `rules` (the default) or `llm`.
- The LLM policy (`mcp_agent/llm_agent.py`) is an MCP client of the agent:
  - it reads `get_autonomic_status`;
  - it asks `qwen2.5:3b` for one of five bounded actions as schema-constrained JSON;
  - it submits the action with `propose_config`;
  - the loop passes it through the same guardrails and verified executor.
- **No OOM risk:** the model runs in Ollama with `num_gpu=0` (`ollama ps`: 100% CPU), so it takes no
  GPU memory.
- **Safe on failure:** a stale proposal, a failed model call, or a proposal made for a config that no
  longer runs all mean "hold". The agent reconnects if the MCP connection drops.

```bash
.venv-agent/bin/pytest -q tests/test_llm_agent.py tests/test_external_policy.py   # real MCP over HTTP, mock engine
.venv-agent/bin/python scripts/llm_decision_latency.py results/traffic/agent_rep0.decisions.jsonl
```

Replaying the 31 real states from the traffic run:

| | First prompt | Current prompt |
|---|---|---|
| Healthy states (26) | "lower memory" in most | hold in all 26 |
| Overloaded states (5) | alternated between raising the cap and lowering memory | raise the cap, the same as the rules policy |
| Decision time on the CPU | median 2.2 s | median 2.1 s, max 3.3 s |

The first prompt's alternating proposals would never have reached the engine, because the guardrails
need three identical proposals in a row.

Gaps:
- **Q-learning was dropped by decision**, to keep the project focused.
- **The LLM prompt was revised on the same 31 states it was checked on**, so the agreement is not an
  independent test.
- **The LLM has not driven the real engine in a live traffic run.** It has done so only in the
  end-to-end test against the mock engine.
- **The agent holds the control token**, so "read and propose only" is enforced in its code, not by
  the server.

## 6. Authentication: proven

- **Agent:** bearer tokens with a read scope and a control scope. Every protected route rejects a
  missing or wrong token; control actions need the control token. MCP needs the control token. The
  loop's mode can be changed only through REST, never through MCP.
- **Triton:** restricted APIs. Inference needs `infer-key`; model management, config, statistics,
  trace and logging need `admin-key`. Only health stays open.

```bash
.venv-agent/bin/pytest -q tests/test_agent_api.py
. .engine/secrets.env
curl -s -o /dev/null -w '%{http_code}\n' -X POST localhost:18000/v2/repository/models/finance-qwen/load   # 403
```

Live results:

| Request | Status |
|---|---|
| Triton load without `admin-key` | 403 |
| Triton generate without `infer-key` | 403 |
| Triton generate with `infer-key` | 200 |
| Triton health | 200 |
| Agent, no token | 401 |
| Agent, read token | 200 |
| Agent, read token trying a control action | 403 |

The cluster parts (the Ingress exposes only generate and readiness, plus NetworkPolicies) are in the
manifests, but were not re-checked live in this session.

## Does adapting to traffic beat a fixed config? Not for this model

This was the brief's proof question: find a workload where no single fixed setting wins, "or report
that plainly". Here is the plain report.

```bash
.venv-agent/bin/python scripts/traffic_experiment.py   # one run per arm, ~20 min
```

Setup:
- open-loop Poisson load: 60 s at 4 requests/s, then 240 s at 16, then 60 s at 4;
- 128 streamed output tokens per request;
- the same seeded trace for every arm;
- a request meets the SLO if its first token arrives within 1 s (TTFT) and each further token within
  50 ms (TPOT).

| Arm | Requests within SLO | Failed | Reloads |
|---|---|---|---|
| Fixed `max_num_seqs` 8 | 6.5% | 284 / 4257 | 0 |
| Agent (rules policy), starting at 8 | 72.5% | 504 / 4257 | 1 (8 → 16, 33 s) |
| Fixed `max_num_seqs` 256 | **100%** | 0 / 4257 | 0 |

Why the fixed 256 wins:
- For a 0.5B model a large cap costs nothing. TPOT stays at 6–7 ms at every load, against a 50 ms SLO,
  and the KV cache never fills.
- So there is no trade-off for the agent to manage. Every reload only adds downtime: most of the
  agent's failed requests came from its own reload.

The agent's real value here is recovery from a bad config, not beating a well-chosen fixed one. A larger
model, long contexts, or a GPU shared with another job are where the KV cache and TPOT start to bind,
and where adaptation could pay off. None of those was tested. The result is one run per arm, not
repeated.

An earlier closed-loop run at a constant 14 requests/s, starting at cap 8
(`results/closed_loop_*`), shows the same picture:

| Run | Median latency | Failed requests |
|---|---|---|
| Fixed cap 8 | 56 s | 472 |
| Loop on (one reload to 16, 40 s) | 0.83 s | 505, mostly 404s during the reload |
