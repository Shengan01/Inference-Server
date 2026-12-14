# Spec: Autonomic Inference Server

Status: **Phase 0 draft, awaiting approval.** No code has been changed.
Branch: `feat/autonomic-control-loop` (from `main` at `421f155`).

## 1. Objective

Turn the remotely reconfigurable Triton + vLLM server into one that observes itself, decides,
acts, verifies the result, and recovers from its own failures, without a human or a client call.
Every capability claim in the final report must come with a command that reproduces it, and
that command must run against the real engine.

## 2. Verified current state (14 Dec 2026)

Evidence was gathered by reading the code and by running the real `tritonserver:24.06-vllm-python-py3`
image in Docker against the local model (`models/finance-qwen/1`). Probe scripts are in
the session scratchpad, not in the repo.

| Claim in the brief | Verdict | Evidence |
| :-- | :-- | :-- |
| Triton 24.06, vLLM backend, RTX 4080 SUPER 16 GB, minikube, Prom/Grafana/AM, GH Actions, ArgoCD | True | Image has **vLLM 0.4.3**; `k8s/gitops/argocd-application*.yaml` auto-sync `main` with prune + selfHeal. The minikube `gpu` profile is currently **stopped**. |
| Served model is stock Qwen2-0.5B-Instruct GPTQ INT4; LoRA in `output/` never served | True | `config.json` has `quant_method: gptq`, 4 bit, group 128. Adapter: r=16, base `unsloth/Qwen2-0.5B-Instruct-bnb-4bit`, checkpoint-100. No merged or quantized derivative exists. |
| No control loop; Alertmanager has no receiver; `calculate_optimal_seqs` never called | True | `alertmanager.yml` receiver `default` is empty. The function's only reference is its definition. |
| Triton's duration counter does not cover vLLM generation | **True, measured** | 16 concurrent requests × 128 tokens: client mean **900 ms**, `nv_inference_request_duration_us` **1.02 ms** per request. |
| `reconfigure.py`: failed or timed-out reload reports success | True | Final-attempt timeout returns `success: True`; a failed reload returns `success: True` with a warning. Unload status is never checked. |
| GPU check runs with the old model loaded and assumes "safe" without data | True | It runs after the files are written, while the old engine still holds its memory. No data or an exception returns `(True, -1)`. |
| MCP tool descriptions mention parameters the code never sets | True | `max_queue_delay` and `preferred_batch_size` in `server.py`. The "2-5 s" reload claim is also unmeasured. |
| `/metrics/config` reads `config.pbtxt`, real vLLM reads `model.json` | True | Worse: the two seeds disagree (`config.pbtxt` gpu 0.5, `enforce_eager=false`, chunked prefill; `model.json` gpu 0.4, `enforce_eager=true`). The exported config metric is not the running config. |
| Mock ignores the agent's config and switches to 512 on any reload | True in practice | The mock reads `config.pbtxt` only if it exists. The mock pod mounts only its script, and the agent writes to its own `emptyDir`, so every reload falls back to 512. `gpu_memory` is ignored. |
| No authentication on inference, model management or reconfiguration | True | The Ingress routes `/v2` (including `/v2/repository/.../unload`) and `/mcp/*` without auth. |
| LLM agent, Q-learning and pipeline removed in `3ddec57`; `suggest_action` never called | True | `suggest_action` appears only in a docstring. The old agent called REST, not MCP, and used Ollama `qwen2.5:7b`. |

### Additional findings

1. **Triton cannot see vLLM's queue.** `nv_inference_pending_request_count` stayed 0 with 96
   concurrent requests and `max_num_seqs=32`, while vLLM had 64 waiting. The
   `HighInferenceQueueDepth` alert (queue time) cannot fire on the real engine either.
2. **`get_health_status` reports HEALTHY when every query fails** (all values -1 are below the thresholds).
3. **KV cache is not the bottleneck for this model.** At `gpu_memory_utilization=0.4` vLLM allocated
   29,313 blocks, about 469k tokens. 32 running sequences used 0.7% of it. This bears on §7 directly.
4. **Reload downtime (measured in Phase 1, `results/reload_downtime.json`): median 13.95 s, p95 14.45 s,
   max 14.47 s over 20 of 20 verified reloads** (unload request → first successful generate; 0.5B,
   `enforce_eager`). About 6.6 s of it is the old engine shutting down after Triton's unload call has
   already returned, about 0.5 s waiting for its GPU memory, and about 6.8 s loading. The Phase 0 figure
   of 7.3 s was wrong: that probe loaded the new engine while the old one was still shutting down, which
   is exactly the race the executor now avoids. **Phase 2:** the near-constant shutdown was the stock
   backend's 5 s poll of its shutdown flag; `vllm_obs` polls every 0.1 s, and the measured downtime is now
   **median 9.94 s, p95 10.40 s (20 of 20 verified reloads, idle engine), unload stage 3.07 s instead of 6.62 s.**
5. **Docs rule we currently break:** Triton requires that files in a model directory are not
   modified while that model is loading or unloading. The agent writes them at any time.
6. **Local training env is broken.** `.venv` was built for Python 3.10, which is no longer on
   the host (3.12.3 now). It contains unsloth 2026.1.1, torch 2.9.1, transformers 4.57.3,
   trl 0.24.0, peft 0.18.0, llmcompressor 0.9.0. It has to be rebuilt.
7. **Format risk in the pipeline:** llmcompressor writes `compressed-tensors` checkpoints. vLLM 0.4.3
   predates that format, so on 24.06 the quantization step needs a GPTQ-format exporter
   (for example GPTQModel), or the image has to be upgraded (§4).
8. **No unit tests exist.** CI on a pull request runs lint, Trivy and the kind integration test.
   Image build and the GitOps bump run only on push to `main`.
9. **ArgoCD self-heal reverts any manual change in the `inference-monitoring` namespace.** Branch
   work cannot be tested there without pausing auto-sync (§10, Q3).

## 3. Architecture

```
            ┌──────────────── autonomic-agent (one process, one writer) ────────────────┐
 vLLM :8003 │ Monitor ──► Analyze ──► Policy.decide() ──► Guardrails ──► Executor ──► Verify │
 Triton ───►│  signals     SLO,       rules | qlearn |     bounds,         lock,       real  │
 Triton     │  + health    health     llm (via MCP)        cooldown,       write,      gen   │
 /v2/health │                                              budget,         reload      req   │
            │                                              dry-run, kill   rollback ◄──fail  │
            │  Decision log (JSONL + Prometheus counters)   REST + MCP API (authenticated)    │
            └────────────────────────────────────────────────────────────────────────────────┘
```

- **One process, one writer.** The loop, the REST API and the MCP server share one `Executor`
  behind an async lock. Every policy's proposal, including the LLM's (Phase 4: a `propose_config`
  MCP tool), goes through the same guardrails. Guardrails are never part of a policy.
- **Operator overrides (decided in Phase 2).** The existing REST and MCP change tools
  (`/reconfigure*`, `reconfigure_server`, `set_engine_config`) are manual operator actions: the
  executor's hard bounds, memory check, verification and rollback apply, the loop's hysteresis and
  cooldown do not, and they still count against the loop's cooldown and hourly budget. The kill
  switch stops the loop, not the operator. The mode is changeable only through REST with the control
  token, never through MCP.
- **Policy interface:** `decide(obs: Observation) -> Proposal | None`, where `Proposal` is
  `{max_num_seqs, gpu_memory_utilization, reason}`. Rules, Q-learning and the LLM implement it.
  Policies cannot reload anything themselves.
- **The LLM policy acts through MCP.** It is an MCP client of the agent's own MCP server. It reads
  metrics through MCP tools and submits its decision with a `propose_config` tool. Guardrails
  and verification still apply.
- **Signals straight from the engine (changed in Phase 2).** The loop reads vLLM's metrics on `:8003`
  and Triton's health, model state and GPU memory itself, and computes the p95 values over a rolling
  window from histogram bucket deltas (Prometheus' `histogram_quantile` semantics). So self-healing does
  not depend on the monitoring stack, and decisions do not wait for scrapes. Prometheus and Grafana
  scrape the same endpoints for people. Health also comes from a real generate probe.
- **Last known good (LKG) config** is persisted next to `model.json` on the model volume. It is
  updated only after a verified change.

## 4. Engine signals: options and recommendation

Needed: TTFT, TPOT, running requests, waiting requests, KV cache usage.

| Option | Covers | Cost and risk |
| :-- | :-- | :-- |
| **A. Wrapper backend on 24.06**: a Python-based backend `vllm_obs` subclasses the stock `model.py` and serves vLLM's own `prometheus_client` registry on `:8003` | **All five, verified today**: TTFT and TPOT histograms, `num_requests_running` / `waiting`, `gpu_cache_usage_perc` (waiting peaked at 64 under the 96/32 test) | About 15 lines and no image change. Risks: the metrics port can race on reload (the old stub still answered right after unload), so binding must be non-fatal with a retry, and readiness must come from Triton. It stays on vLLM 0.4.3 (mid-2024). |
| **B. Newer Triton vLLM image** (newest listed: 26.11) with `REPORT_CUSTOM_METRICS` | TTFT and TPOT on `:8002`, documented since 24.08. Running, waiting and KV usage are **not documented** in the backend README | About a 20 GB pull. Engine behaviour, defaults and memory accounting change, so every number is re-measured. The `model.json` keys need checking. It also fixes risk 7 (compressed-tensors). Version contents are unverified. |
| C. Parse vLLM's 5 s log line | running, waiting, KV usage | Fragile, coarse, no TTFT or TPOT. Rejected. |
| D. Proxy in front of Triton timing the first chunk | TTFT (streaming only) | Duplicates the engine's view and has no KV or queue data. Rejected. |

**Recommendation: A now. Re-evaluate B as a timeboxed spike (half a day) at the start of Phase 3.**
A is proven on the running stack and gives all five signals, so Phases 1 and 2 are not blocked
by an image migration. B becomes worth it if Phase 3 needs compressed-tensors, or if the spike
shows the newer backend exports all five signals natively. If B wins, the wrapper is deleted and
the metric names stay the same (`vllm:*`).

## 5. Control loop (Phase 2 baseline: rules)

- **SLO (explicit, configurable):** p95 TTFT ≤ 1.0 s and p95 TPOT ≤ 50 ms over a 30 s window,
  computed from the histograms. The defaults are placeholders until the Phase 2 calibration run.
- **Knobs:** `max_num_seqs` within [8, 512], `gpu_memory_utilization` within [0.30, 0.70].
- **Rules (as built):** TTFT over the SLO with requests waiting at the cap → `max_num_seqs` ×2; the
  same with the KV cache ≥ 90% full → `gpu_memory_utilization` +0.1; TTFT over with nothing waiting →
  hold (the cap is not the cause); TPOT over with TTFT under half its SLO → ÷2; both over → hold;
  missing data → hold. No scale-down on low load alone: a smaller cap makes nothing faster then and
  costs a reload (this replaces the "below 50% for 5 windows" rule of the plan).
- **Guardrails:** clamp to the bounds and to a step of ×2 / ÷2 and ±0.1; hysteresis (the same
  proposal 3 ticks in a row to go up, 5 to go down; tick = 10 s, window = 30 s); cooldown 120 s after
  any reload (the loop's or an operator's); at most 6 reloads per hour; mode `on` | `dry-run`
  (default in code and in the base manifests) | `off` (kill switch: nothing executes, healing
  included; monitoring and logging continue), set by `AUTONOMIC_MODE` or `POST /autonomic/mode`.
  Healing skips hysteresis and cooldown but has its own budget (3 per 10 min), so a model that keeps
  failing does not cause a reload loop.
- **Decision log:** one JSON line per tick (holds included), with the inputs (the whole observation),
  the running config, policy, proposal, guardrail verdict, action, outcome and the executor's result
  (stages, timings, rollback, downtime). In memory (last 500, `GET /autonomic/decisions`), as a file
  (`DECISION_LOG_PATH`, rotated at 20 MB) and as counters on `/metrics/config`
  (`autonomic_decisions_total{policy,action,outcome}`, `autonomic_last_reload_downtime_seconds`,
  `autonomic_mode`).

## 6. Executor and self-healing

The reload sequence, with each step checked:

1. Read the current running config (from `model.json`, the file vLLM reads).
2. Pre-check the **predicted** memory need: weights + KV for the new config versus total GPU
   memory minus non-Triton usage. No data means **unsafe**: do not reload.
3. Unload, then poll the model until it is not ready (unload may return before the old engine
   is gone).
4. Write `model.json` (and keep `config.pbtxt` consistent) only while the model is unloaded.
5. Load and poll until ready, with a timeout.
6. **Verify with a real generate request** (fixed prompt, few tokens, timeout). Success requires
   HTTP 200 and non-empty output.
7. On any failure: restore the LKG files, load, verify again. Report `success: false`, the stage
   that failed, whether rollback succeeded, and total downtime.

**Reload under load (measured in Phase 2):** Triton drains an unloading model, so the old engine first
finishes its queued requests. In the closed-loop run (`results/closed_loop_on_seqs8_rate14.0.json`) the
unload took 31.4 s with ~260 requests queued at `max_num_seqs=8`, and the whole change 39.8 s; the 505
requests that arrived meanwhile got HTTP 404. A policy change therefore waits for the drain (up to
`drain_timeout_s`, 300 s), and an abandoned unload rolls back instead of leaving the model down. Avoiding
this cost would need a second engine loaded side by side (twice the memory); not in scope.

Self-healing cases, each with a fault-injection test:

| Fault | Detection | Action |
| :-- | :-- | :-- |
| Model unloaded (external unload) | model-ready is false while the server is live | load LKG, verify |
| Model dead (stub crashed, generate fails while "ready") | probe generate fails 2 ticks in a row while the engine completes no requests (a probe that times out under load is not death) | unload + load LKG, verify. Found on 24.06: after a stub crash Triton still reports READY, and the unload never finishes (UNLOADING forever); healing then loads anyway, which Triton accepts. A model stuck UNLOADING for 90 s is healed the same way |
| Failed load (bad engine args) | load ≠ 200 or ready timeout | roll back to LKG |
| OOM on load (a VRAM hog started first) | the LKG is predicted not to fit next to the other processes' memory | restore the LKG with the largest `gpu_memory_utilization` that fits within the bounds; if none fits, wait (logged) |
| Triton process dead | `/v2/health/live` fails | rely on the kubelet restart; the loop goes to "wait", does not act, then verifies after restart (tested by pausing the container) |
| SLO breach | §5 | the policy proposes, the guardrails decide |

## 7. Proof plan and the honest risk

Finding 3 suggests that, for this model, **one large static `max_num_seqs` may simply be best**.
Below the cap the cap does nothing. Above it, a larger cap trades queueing (TTFT) against batch
size (TPOT). With open-loop load, a static value sits at one point on that trade-off, and
changing it at runtime costs about 7 s of total downtime per reload.

Phase 4 therefore starts with a **static sweep** before building any adaptive comparison:
`max_num_seqs` ∈ {8, 16, 32, 64, 128, 256, 512} × arrival rates, open-loop Poisson load,
with TTFT and TPOT measured by the client and by the engine. Candidate constraints where no static
setting might win, tested in this order:

1. **Two-sided SLO under a time-varying arrival rate** (TTFT and TPOT bounds). Likely: one
   static setting satisfies both, which means no benefit.
2. **GPU co-tenancy:** a scheduled second GPU job (the fine-tuning or eval job from Phase 3) needs
   VRAM part of the time, with long-context prompts (raise `max_model_len`) so that KV memory
   actually binds. The static choices are "always reserve" or "never reserve"; the adaptive one
   shrinks only while the co-tenant runs.
3. A larger Qwen model where KV binds without long prompts (a scope change, so I'll ask first).

If none produces a crossover, the report says so and still compares the policies on the
self-healing cases, where adaptation is clearly needed. The workload is never tuned to show a
benefit.

Comparison rules: same seeded arrival trace per run, at least 5 repetitions, median and IQR,
reload downtime counted as failed or late requests against the policy that caused it, and the
LLM's decision latency counted too.

## 8. Model pipeline (Phase 3)

One command, `scripts/pipeline.sh all`, running steps that each can be rerun on their own:
`train` (Unsloth QLoRA on the 4-bit base, seed fixed, loss on the answer only, config in
`training/pipeline.yaml`) → `merge` (into the fp16 base, on the CPU) → `quantize` (GPTQModel, INT4,
group 128, symmetric, no act-order, 256 calibration examples from the train split, classic `gptq`
checkpoint format) → `package` → `eval` (deploy fp16, evaluate, deploy INT4, evaluate) → `compare`.
`deploy [fp16|gptq]` and `eval-base` run alone. `setup` rebuilds the two pinned environments.

**As built, and where it differs from the plan:**
- Two locked environments, `training/requirements-train.lock` (Unsloth 2026.12.8, TRL 1.19,
  PEFT 0.22, transformers 5.23, torch 2.15) and `training/requirements-quant.lock` (GPTQModel
  7.14). GPTQModel 7.14 does not import with any `tokenicer` 0.1.x (the class it imports was
  removed); it needs `tokenicer==0.0.30`, which the Unsloth environment does not want. Rebuilding
  both from the lock files was tested in a clean directory.
- **Packaging** keeps the base model's own `config.json` and tokenizer files and carries over only
  the weights and the quantisation block. transformers 5 writes `rope_parameters` instead of
  `rope_theta`, which the transformers 4.41 inside Triton 24.06 would not read (RoPE would change
  without any error). Each package has a manifest with SHA-256 checksums.
- **Deploy** goes through the Executor: `apply(cfg, reason, model=path)` points `model.json` at
  `finance-qwen/weights/<name>/` (Triton ignores non-numeric folders), verifies with a real generate
  request, and restores the previous `model.json`, so also the previous weights, on any failure.
  Tested on the real engine with a truncated safetensors file: load failed, rolled back in 16 s, and
  generate answered 200 afterwards. Deployment is done on the Docker harness
  (`scripts/deploy_model.py`); on the cluster the weights would have to be copied to the model
  volume first, which is not built.
- Task 3.0 (newer Triton spike) was skipped: the GPTQ export loads in vLLM 0.4.3 and runs on the
  `gptq_marlin` kernel, which was the condition for skipping it.
- Base model revisions and the dataset revision are pinned in the config. Three training runs gave
  a byte-identical adapter, and the GPTQ weights were byte-identical too.

**Evaluation:** `zeroshot/twitter-financial-news-sentiment` at a pinned revision; the official
`validation` split (2388 examples, 65.6% neutral) is held out and used for nothing else. Accuracy and
macro-F1, labels parsed strictly (the first word must be a label; anything else is wrong), confusion
matrices, raw outputs stored, and a paired bootstrap 95% interval for each difference. Everything is
evaluated **as served by Triton**, with the same ChatML prompt and greedy decoding (`max_tokens` 4).

| Served model | Accuracy | Macro-F1 |
|---|---|---|
| Majority class (always "neutral") | 0.656 | 0.264 |
| Base, stock GPTQ INT4 (what the server ran) | 0.172 | 0.113 |
| Base, fp16 | 0.151 | 0.091 |
| Existing 100-step adapter, merged, fp16 | 0.146 | 0.085 |
| Fine-tuned, fp16 | 0.902 | 0.871 |
| **Fine-tuned, GPTQ INT4** | **0.899** | **0.867** |

Fine-tuned INT4 against base INT4: +0.727 accuracy (95% CI 0.707 to 0.747) and +0.754 macro-F1
(0.735 to 0.771). INT4 against fp16 for the fine-tuned model: −0.003 accuracy (−0.010 to +0.003),
not measurably different. The existing adapter is **not** better than base (−0.026 accuracy,
CI −0.033 to −0.019): it was trained for 100 steps on something other than this task, and its
training data is not in the repository.

Two things this table does not show on its own:
- The base model mostly answers whichever option the instruction lists first. Listing the options
  in two other orders gives base macro-F1 0.276 and 0.304, and the fine-tuned model 0.858 and
  0.855. The gain holds for every order tried; its size depends on the base model's prompt, since
  the base model never saw this prompt in training and the fine-tuned model did.
- INT4 serving under concurrent requests is not deterministic: with identical weights, 53 to 70 of
  2388 greedy answers changed between runs, and accuracy ranged 0.897 to 0.902 over five runs. fp16
  answers did not change at all. Batching with the Marlin kernel is the likely cause; it was not
  investigated further.

## 9. Security (Phase 1)

- **Control API (REST + MCP):** bearer tokens from the `agent-tokens` Secret, compared in constant
  time. Open: `GET /health`, `GET /metrics/config` (config gauges, no secrets). Read token:
  `GET /status`, `GET /config`. Control token: everything else, including `/mcp`. Unknown paths need
  control; an unset token refuses everything that needs it (fail closed).
- **Triton (verified on 24.06 in Phase 1):** `--http-restricted-api` and `--grpc-restricted-protocol`
  require the header `infer-key` on inference and `admin-key` on model management, statistics, trace,
  logging and shared memory (format `<apis>:<header>=<value>`; the comma form in the help text is
  rejected). Health stays open for probes. Keys come from the `triton-api-keys` Secret. The Ingress
  routes only `/v2/models/finance-qwen/generate` and `/v2/health/ready`; the repository API is not
  routed at all. NetworkPolicy allows Triton `:8000` only from the ingress controller and the agent
  (and the test load generator through a test-only policy); no policy allows gRPC.
- **Not done:** NetworkPolicy enforcement depends on the CNI and is not tested here; Grafana keeps
  its own login and stays reachable from any namespace.
- Tests: unauthenticated and wrong-token requests get 401 or 403 on every control route, the MCP
  protocol test included.

## 10. Open questions for you

1. **Signals:** approve A (wrapper on 24.06) now, with a B spike in Phase 3?
2. **SLO defaults** (p95 TTFT ≤ 1 s, p95 TPOT ≤ 50 ms): acceptable starting points, or do you have
   a product target?
3. **Testing on the cluster:** ArgoCD self-heals `main` into `inference-monitoring`. For branch work
   I propose a separate namespace `inference-dev`, deployed by `kubectl apply -k` from a new
   overlay that Argo does not manage. Since there is one GPU, the Argo-managed Triton must be
   scaled to 0 meanwhile, which needs auto-sync paused on that Application. May I pause it while
   testing and restore it afterwards, or should I test only with Docker (as in Phase 0)?
4. **Decision LLM:** run it on **CPU** (Ollama is already pulled; `qwen2.5:3b` Q4 with `num_gpu=0`,
   a few seconds per decision at a 30 s or longer loop period), or give it a fixed GPU budget?
   I recommend CPU: zero OOM risk, and its latency is measured and reported.
5. **docs/:** is the Polish coursework already submitted? Until you answer, I will not touch `docs/`.
6. **Scope:** keep Qwen2-0.5B throughout, or allow a larger Qwen if §7 options 1 and 2 show no crossover?

## 11. Boundaries

- Always: work on this branch; run unit tests before each commit; label mock numbers as mock;
  report reload downtime; check claims against the current Triton and vLLM docs.
- Ask first: push, PR, merge; pausing ArgoCD; image upgrade; new heavy dependencies; any change in `docs/`.
- Never: push or merge to `main` without approval; commit weights, adapters, tokens, `.venv`,
  `resume.tex` or the private interview notes; present mock or simulated numbers as performance.
