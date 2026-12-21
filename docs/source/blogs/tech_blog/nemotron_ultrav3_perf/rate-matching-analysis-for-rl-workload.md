<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Benchmark for RL Workload

By NVIDIA TensorRT LLM team

## RL SWE Workloads

Reinforcement learning (RL) for software engineering (SWE) trains a language model to fix real-world code bugs through trial, execution, and test verification. Unlike online chat serving—where independent user requests arrive continuously and finish in a single response—an RL SWE workload runs hundreds of autonomous coding agents in parallel inside isolated Linux containers, grades their code patches against unit tests, and updates the model weights in discrete steps.

### The Dataset and How a Run Splits into Steps

Our benchmark uses **479** instances from **SWE-bench Verified** across 12 open-source Python repositories (`django` 230, `sympy` 75, `sphinx` 42, `scikit-learn` 32, `matplotlib` 23, `astropy` 19, `pytest` 19, `xarray` 18, `pylint` 10, `requests` 8, `seaborn` 2, `flask` 1), each packaged as an `arm64` Apptainer container image (`.sif`). Problem statements have a median length of 1,179 characters (`p90` 3,135), with human fix-time estimates spanning under 15 minutes (185), 15 minutes to 1 hour (250), 1 to 4 hours (42), and over 4 hours (2).

Each JSONL record is strictly partitioned so the agent only sees the bug report and repository state while the reference fix and grading tests remain hidden until final evaluation, and the dataloader reads the 479 instances in deterministic file order (`data.shuffle: false`) so every step maps to the exact same slice of problems across runs (Figure 1):

<div align="center">
<figure>
  <img src="../../media/nemotron_ultrav3_swe_dataset_and_steps.jpg" alt="Two-panel diagram showing (1) one SWE-bench Verified JSONL record partitioned into agent-visible fields, NeMo Gym orchestrator fields, and hidden evaluator tests, and (2) how the 479 records split deterministically across 5 steps of 512 rollouts each." width="960">
</figure>
</div>
<p align="center"><em>Figure 1: Structure of one SWE-bench Verified JSONL record (left) and deterministic partitioning of the 479 instances across 5 rollout steps of `32 × 16 = 512` trajectories each (right).</em></p>

The workload shape is controlled by seven configuration knobs:

```yaml
grpo:
  num_prompts_per_step: 32          # distinct SWE-bench issues drawn per step (PPS)
  num_generations_per_prompt: 16    # independent rollouts per issue (GPP) -> 32 x 16 = 512 / step
  async_grpo:
    enabled: true
    max_trajectory_age_steps: 1     # 1-step lookahead -> keeps 2 batches (1,024 rollouts) in flight

data:
  shuffle: false                    # deterministic instance order across runs

swe_agents:                         # NeMo Gym / OpenHands sandbox settings
  concurrency: 1024                 # max simultaneous agent sessions (2 x 32 x 16)
  agent_max_turns: 200              # per-rollout turn ceiling (median ~66-74 turns)
  swebench_agent_timeout: 3600      # rollout wall-clock timeout in seconds (300 s per shell cmd)

rollout_benchmark:                  # rollout-only driver CLI (--num-steps 5 --train-time-s 2400)
  num_steps: 5                      # 5 measured steps (2,560 rollouts across 160 instances)
  train_time_s: 2400                # simulated 40-min training step before bumping weight version
```

### Two Batches in Flight: Asynchronous Timeline and Single-Rollout Breakdown

To benchmark rollout performance without allocating a separate training cluster, the driver emulates the trainer's pacing: each step waits for its 512-rollout batch, holds for `2,400 s` where `policy.train()` would run, and increments the weight version (`refit` stand-in) to release the next batch. Figure 2 shows both the 5-step asynchronous batch schedule (top) and the single-rollout time breakdown inside that run (bottom):

<div align="center">
<figure>
  <img src="../../media/nemotron_ultrav3_1p2d_async_and_rollout_timeline.jpg" alt="Top: 5-step asynchronous timeline of Batches 1-6 and trainer steps across 220 minutes with dashed refit boundaries. Bottom: 3-lane timeline of the true median 64-turn rollout (752.6 s) and exact non-overlapping mean wall-time breakdown across all 2,560 rollouts (861.9 s mean: 68.3% decode, 18.2% before first token, 3.9% agent loop/return, 3.7% tools, 3.7% sandbox, 2.2% SWE eval)." width="960">
</figure>
</div>
<p align="center"><em>Figure 2: Multi-step asynchronous batch overlap across `220 min` (top) and exact non-overlapping per-rollout phase breakdown across `2,560` rollouts in the 64-GPU `1P2D` run (bottom).</em></p>

Reading Figure 2 from top to bottom highlights three defining behaviors of the workload:

- **Dual-batch cold start (`0–59.8 min`):** Batches 1 and 2 launch together at `t = 0` under `weight v0` (`1,024` active sessions). Step 1 has no prior training window to overlap with, so it waits `59.8 min` (`3,589 s`) for Batch 1 (`3,575 s` slowest group); because Batch 2 finishes in parallel (`52.4 min`), the driver skips Step 1's `2,400 s` hold and immediately advances to `weight v1`.
- **Overlapped steady state (`59.8–218.7 min`):** From Step 2 onward, Batch `k + 1` generates behind Step `k`'s `2,400 s` training hold. Batches that finish within `2,400 s` (Batches 4 and 5) are completely hidden (`11.7–14.6 s` wait), while batches whose slowest group exceeds `2,400 s` (Batch 3 at `2,762 s`) expose only the overrun (`6.1 min` / `369 s`).
- **Decode dominates per-rollout wall time (`68.3%` decode, `86.6%` engine inference):** Decomposing the end-to-end slot-to-reward wall time across all `2,560` rollouts (`861.9 s` mean, `p50 = 752.5 s`, `p90 = 1,422.5 s`, `p99 = 2,617.8 s`; `74.3` turns mean / `66` median) into six mutually exclusive phases shows **`588.8 s` (`68.3%`) in decode** and **`157.3 s` (`18.2%`) before first token** (prefill + NIXL path)—**`86.6%` in engine inference** (`88.3%` including post-last-token client return)—versus just **`31.8 s` (`3.7%`) in tool actions**, **`31.6 s` (`3.7%`) in sandbox startup/cleanup**, **`33.3 s` (`3.9%`) in agent loop/return**, and **`19.2 s` (`2.2%`) in SWE evaluation**.

### Inside One Step and One Rollout: From 512 Sessions to 1P2D Engines

Across `16` GB200 nodes (`64` GPUs), all active OpenHands sandboxes issue sequential OpenAI `/v1/chat/completions` calls through `16` NeMo Gym replicas and `8` HTTP frontends into one shared `1P2D` pool (`1×DEP32` prefill + `2×DEP16` decode), looping up to `200` turns before final patch evaluation (Figure 3):

<div align="center">
<figure>
  <img src="../../media/nemotron_ultrav3_1p2d_pipeline_flow.jpg" alt="Five-swimlane pipeline flow diagram of one 512-rollout step across OpenHands sandboxes, 16 NeMo Gym replicas, 8 disaggregated frontends, 1xDEP32 prefill engine, and 2xDEP16 decode engines on 64 GB200 GPUs, including per-rollout loop breakdown and slowest-group straggler gating." width="960">
</figure>
</div>
<p align="center"><em>Figure 3: End-to-end request pipeline across one step and one rollout in the 64-GPU `1P2D` layout (`1×DEP32` prefill + `2×DEP16` decode), showing conversation-affinity routing, NIXL KV/Mamba transfer, and slowest-group batch completion.</em></p>

Figure 3 connects the per-turn serving path to step-level completion:

- **Sequential turns keep active engine load well below `1,024`:** Because each rollout can have at most one LLM call in flight—and trajectories stagger across sandbox execution and finish at different times—active engine concurrency averages `186` (`p50 = 71`, `p90 = 484`), spiking near `1,003` only when a new batch launches `512` (`1,024` at `t = 0`) uncached `~6.1k`-token first turns at once.
- **Conversation-affinity routing unlocks ~98% KV cache reuse:** Pinning every turn of a conversation to the same attention-DP rank on `1×DEP32` prefill (`ctx_router`) and the same `DEP16` decode engine (`gen_router`) serves **~98%** of growing multi-turn prompts (`~43k` tokens mean) from KV cache—leaving only `~540` new tokens (median) to prefill and pulling only newly appended attention KV + Mamba state over NIXL.
- **The slowest group gates batch completion:** A GRPO group finishes with its slowest of `16` rollouts, and a batch finishes with its slowest of `32` groups (`3,575 s` vs. `1,278 s` median in Step 1), making both burst throughput and low-concurrency tail latency critical.

---

## Rate-Matching Methodology

To size disaggregated Prefill/Decode (PD) serving for RL rollouts without an exhaustive `N_configs × N_ratios × N_concurrency` end-to-end sweep, we borrow the core idea of **Rate Matching** from [Disaggregated Serving in TensorRT LLM](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/blogs/tech_blog/blog05_Disaggregated_Serving_in_TensorRT-LLM.md#measurement-methodology) (refer to its [Measurement Methodology](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/blogs/tech_blog/blog05_Disaggregated_Serving_in_TensorRT-LLM.md#measurement-methodology) section for the step-by-step procedure). By benchmarking Context (`CTX`) and Generation (`GEN`) servers independently and matching aggregate context production to aggregate generation consumption (`N_ctx · R_ctx = N_gen · R_gen`), we analytically obtain the target **Context-to-Generation (`P:D`) server ratio** and per-GPU output throughput[^tps-vars]—running end-to-end benchmarks only on the resulting frontier candidates:

$$
\frac{N_{\text{ctx}}}{N_{\text{gen}}} = \frac{R_{\text{gen}}}{R_{\text{ctx}}}, \qquad \text{Output TPS/GPU} = \frac{N_{\text{gen}} \cdot T_{\text{gen}}}{N_{\text{ctx}} \cdot g_{\text{ctx}} + N_{\text{gen}} \cdot g_{\text{gen}}} = \frac{T_{\text{gen}}}{g_{\text{ctx}} \cdot (R_{\text{gen}} / R_{\text{ctx}}) + g_{\text{gen}}}
$$

### Static Pareto Sweeps vs. Dynamic Concurrency in SWE RL

In standard online-serving benchmarks, rate matching is evaluated across a discrete grid of **fixed concurrencies**—such as `1, 4, 8, 16, ..., 1024`—under stationary `(ISL, OSL)` request streams. Low concurrencies map out the low-latency, high-interactivity (`tok/s/user`) end of the Pareto frontier, while high concurrencies map out the maximum throughput-per-GPU (`tok/s/GPU`) end, showcasing peak capability on a target GPU architecture.

In our agentic SWE RL workload, however, **concurrency is never fixed**. Figure 4 plots the measured in-flight conversations across pipeline stages during one step of a `1P2D` GB200 run (`1×DEP32` prefill + `2×DEP16` decode):

<div align="center">
<figure>
  <img src="../../media/nemotron_ultrav3_1p2d_inflight_concurrency.jpg" alt="Stacked timeline of in-flight conversations across decode, prefill, queueing, and routing stages over 3,024 seconds of Step 1 in a 1P2D SWE RL rollout on GB200." width="900">
</figure>
</div>
<p align="center"><em>Figure 4: Dynamic in-flight concurrency over the timeline of Step 1 in a 1P2D SWE RL rollout (`1×DEP32` prefill + `2×DEP16` decode, 512 trajectories).</em></p>

Tracking the y-axis (active prefill and decode concurrency) as the x-axis timeline advances (`0 → 3,024 s`) reveals three distinct regimes within a single step:

- **Batch-start prefill burst (`0–60 s`):** All uncached Turn-1 prompts arrive together, driving prefill plus queue concurrency above `400` conversations while decode concurrency starts at `0` and ramps up as completed prefills transfer KV cache over NIXL.
- **Multi-turn decode wave (`60–600 s`):** Decode concurrency climbs to a peak of `433` active conversations, whereas active prefill concurrency drops sharply to `~10–30` conversations because ~98% of prompt tokens hit KV cache and trajectories stagger across sandbox tool executions.
- **Long straggler tail (`600–3,024 s`):** As faster rollouts finish, decode concurrency decays continuously from `~170` down to `1–5` straggler conversations (with prefill near `0`) over the remaining 40 minutes of the step.

Because prefill and decode peak at different times along the x-axis—and because a single step sweeps from `400+` concurrent requests down to `< 10`—no single fixed-concurrency operating point represents the workload.

### Distribution-Driven Concurrency Sweep: Selecting Concurrencies from the Real Workload

To adapt rate matching to a dynamic rollout without sweeping an arbitrary grid from `1` to `1,024` on every engine, we **derive our benchmark concurrency targets directly from the empirical per-step concurrency distribution**—selecting the concurrency buckets where the real RL workload spends most of its work and wall-clock time.

For every second of each rollout step (`Steps 1–2` dual-batch startup and `Steps 3–5` single-batch steady state), we record the active calls `x` inside each engine and map that second to its nearest power-of-two bin `C = 2^round(log2 max(x, 1))` (so `C = 32` spans `22.6 ≤ x < 45.3`, `C = 64` spans `45.3 ≤ x < 90.5`, and `≤ 1` captures `x < 1.41`). Each bin is then aggregated under two complementary views:

- **Work share:** weights each second by the tokens processed in that second (context tokens computed on prefill, or output tokens emitted on decode), revealing *where the bulk of token work actually executes*.
- **Time share:** counts every wall-clock second equally, revealing *where the step spends wall-clock time* (including idle prefill intervals and the low-concurrency decode straggler tail).

Figures 5 and 6 show these power-of-two distributions for the `1×DEP32` prefill engine and for one `DEP16` decode engine across a 5-step `1P2D` run:

<div align="center">
<figure>
  <img src="../../media/nemotron_ultrav3_1p2d_prefill_concurrency_dist.jpg" alt="Work share and time share by power-of-two concurrency bin on the 1xDEP32 prefill engine across Steps 1-2, Step 3, Step 4, and Step 5." width="900">
</figure>
</div>
<p align="center"><em>Figure 5: Distribution by concurrency on the prefill engine (`1×DEP32`). Steady-state work concentrates in `C = 32` (`37–48%`) and `C = 64` (`17–24%`)—shifting to `C = 64` (`40%`) during `Steps 1–2`—while `30–39%` of steady-state wall-clock seconds sit at `≤ 1` call in flight.</em></p>

<div align="center">
<figure>
  <img src="../../media/nemotron_ultrav3_1p2d_decode_concurrency_dist.jpg" alt="Work share and time share by power-of-two concurrency bin on one DEP16 decode engine across Steps 1-2, Step 3, Step 4, and Step 5." width="900">
</figure>
</div>
<p align="center"><em>Figure 6: Distribution by concurrency on one decode engine (`DEP16`). Steady-state token generation concentrates in `C = 128` (`28–35%`) and `C = 256` (`40–51%`), shifting up to `C = 256–512` (`37%` each) during the `Steps 1–2` dual-batch overlap, while wall-clock time spreads across the `C = 4–64` tail.</em></p>

Next, zooming into each engine's busiest power-of-two bins at fine bucket resolution (`2`-call buckets on prefill, `4`-call buckets on decode) pinpoints the narrowest contiguous concurrency band carrying **half of all steady-state work (`Steps 3–5`)**:

<div align="center">
<figure>
  <img src="../../media/nemotron_ultrav3_1p2d_prefill_busiest_bins.jpg" alt="Fine-grained 2-call bucket work share across the C=32 and C=64 bins on the 1xDEP32 prefill engine, highlighting the 19-47 steady-state band and 64-90 startup band." width="900">
</figure>
</div>
<p align="center"><em>Figure 7: Busiest concurrency bins on the prefill engine (`1×DEP32`). Half (`50%`) of all steady-state prefill work falls inside **`19–47` calls in flight** (grey band across `C = 32` and `C = 64`), while the `Steps 1–2` dual-batch startup concentrates `28%` of its work in **`64–90` calls in flight** (blue band).</em></p>

<div align="center">
<figure>
  <img src="../../media/nemotron_ultrav3_1p2d_decode_busiest_bins.jpg" alt="Fine-grained 4-call bucket work share across the C=128 and C=256 bins on one DEP16 decode engine, highlighting the 170-222 steady-state band." width="900">
</figure>
</div>
<p align="center"><em>Figure 8: Busiest concurrency bins on one decode engine (`DEP16`). Half (`50%`) of all steady-state decode work falls inside **`170–222` calls in flight** straddling the boundary between `C = 128` and `C = 256`.</em></p>

From these fine-grained distributions, we sample the concurrency sweep points directly from the buckets where real rollout work concentrates:

- **Context-only (`ctx-only`) concurrency sweep points (from Figure 7):**
  `12, 14, 16, 18, 20, 22, 26, 30, 34, 38, 42, 46, 64, 68, 72, 76, 80, 84, 88`
- **Generation-only (`gen-only`) concurrency sweep points per decode engine (from Figure 8):**
  `118, 126, 138, 148, 151, 170, 174, 178, 182, 186, 190, 194, 198, 202, 204, 208, 212, 216, 220, 360, 396, 430`

### Determining Target Input and Output Sequence Lengths

Once the concurrency grid is fixed, we also need representative `input_length` (`ISL`) and `output_length` (`OSL`) targets for the standalone `ctx-only` and `gen-only` sweeps. Although total multi-turn conversation history grows past `40k` tokens, prefix caching dramatically changes the effective per-turn compute and KV-transfer lengths:

| Step | CTX Requests | Prompt Length (Mean) | Compute Length (`p50`) | Compute Length (Mean) | KV Cache Transferred | Cached on CTX | CTX Cache Ratio | Cached on GEN | GEN Cache Ratio | OSL (`p50`) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | `34,619` | `48,014` | **`655`** | `1,001` | `6,431` | `47,028` | **`97.90%`** | `41,582` | `86.60%` | `162` |
| **2** | `41,523` | `44,507` | **`518`** | `860` | `5,490` | `43,663` | **`98.10%`** | `39,016` | `87.70%` | `109` |
| **3** | `41,275` | `40,907` | **`525`** | `796` | `2,281` | `40,126` | **`98.10%`** | `38,626` | `94.40%` | `108` |
| **4** | `38,468` | `40,044` | **`524`** | `829` | `2,326` | `39,229` | **`98.00%`** | `37,717` | `94.20%` | `110` |
| **5** | `34,065` | `39,350` | **`544`** | `868` | `2,219` | `38,498` | **`97.80%`** | `37,132` | `94.40%` | `113` |
| **Average** | — | — | **`553`** | — | — | `41,709` | **`~98.0%`** | `38,815` | — | **`120`** |

<div align="center">
<figure>
  <img src="../../media/nemotron_ultrav3_1p2d_computed_ctx_tokens.jpg" alt="Distribution of computed prompt tokens per context request across 189,950 requests in Steps 1-5, with mean 867 and p50 548 tokens." width="860">
</figure>
</div>
<p align="center"><em>Figure 9: Distribution of uncached prompt tokens actually computed per context request (`ctx_computed_tokens`, `n = 189,950`).</em></p>

<div align="center">
<figure>
  <img src="../../media/nemotron_ultrav3_1p2d_transferred_kv_tokens.jpg" alt="Distribution of transferred attention KV tokens per request across 189,950 requests in Steps 1-5, showing 91.2% cumulative probability at or below 8k tokens." width="860">
</figure>
</div>
<p align="center"><em>Figure 10: Distribution of attention KV tokens transferred from prefill to decode per request (`prompt_tokens − cached_on_GEN`, `n = 189,950`), where `91.2%` of requests transfer `≤ 8k` tokens.</em></p>

Two workload targets follow directly from these measurements:

- **Effective uncached `new ISL = 553` and `OSL = 120`:** After Turn 1's initial prompt is cached, prefix-cache hit rates stay around **`98%`** on the prefill engine (`41,709` cached tokens on average) and **`87%–94%`** on the decode engine (`38,815` cached tokens on average)—a hallmark of multi-turn agentic RL workloads. As a result, the new input tokens that prefill actually needs to compute average **`553` tokens** across steps (`p50 = 548` pooled across all `189,950` requests in Figure 9, with `93.9%` under `2k`), while the generated output length per turn averages **`120` tokens**.
- **Caveat — Turn-1 uncached cold start (`~6.1k` input tokens):** On the very first turn of each rollout, no prefix tokens exist in the KV cache yet, so the prefill engine must compute the full initial system/tool prompt and problem statement—roughly **`6.1k` tokens** on average—before subsequent turns settle into the `~98%`-cached `new ISL = 553` regime.
- **Per-request KV transfer stays mostly under `8k` tokens (`91%` cumulative probability):** Because conversation-affinity routing keeps most prior turns resident in the target decode engine's KV cache, Figure 10 shows that **`91.2%`** of all `189,950` requests transfer **`≤ 8k` attention KV tokens** over NIXL (`p50 = 985` tokens).

### Context-Only and Generation-Only Minimal Sweep Configuration

With the workload's concurrency and sequence-length targets established, we construct a minimal standalone sweep for both **Context-Only (`ctx-only`)** and **Generation-Only (`gen-only`)** under our **`64`-GPU total cluster budget** (where each prefill or decode server pool is bounded to `≤ 32` GPUs so both pools fit within `64` GPUs).

#### Context-Only (`ctx-only`) Sweep

- **Server world size (`32` ranks, `DEP` parallelism only):** `DEP32` (pure Data + Expert Parallelism across `32` GPUs).
- **MoE backend kernel sets (`3` choices):** `CUTLASS`, `TRTLLM`, and `MEGAMOE`.
- **Scheduler and chunked-prefill settings:** `max_batch_size = 32` per rank with **chunked prefill enabled** (`enable_chunked_prefill: true`), sweeping **`max_num_tokens = 4096`** and **`max_num_tokens = 8192`**.
- **Concurrency sweep points (`19` points):** `12, 14, 16, 18, 20, 22, 26, 30, 34, 38, 42, 46, 64, 68, 72, 76, 80, 84, 88`.

| Context-Only Sweep Dimension | Tested Values | Count |
| --- | --- | ---: |
| **Parallelism & ranks** | `DEP32` (`32` ranks) | **`1`** |
| **Context-only concurrency (`C`)** | `12, 14, 16, 18, 20, 22, 26, 30, 34, 38, 42, 46, 64, 68, 72, 76, 80, 84, 88` | **`19`** |
| **MoE backend kernels** | `CUTLASS`, `TRTLLM`, `MEGAMOE` | **`3`** |
| **Chunked prefill & batching** | `enable_chunked_prefill = true`, `max_batch_size = 32` per rank, `max_num_tokens ∈ {4096, 8192}` | **`2`** |
| **Total `ctx-only` sweep rounds** | **`1 × 19 × 3 × 2`** | **`114`** |

#### Generation-Only (`gen-only`) Sweep

- **Parallelism and `max_batch_size` (`4` configurations within `≤ 32` GPUs/server):**
  - **`TEP8`** (`8` ranks, Tensor + Expert Parallelism): `max_batch_size = 64`
  - **`DEP16`** (`16` ranks, Data + Expert Parallelism): `max_batch_size = 32` and `64`
  - **`DEP32`** (`32` ranks, Data + Expert Parallelism): `max_batch_size = 32`
- **MoE backend kernel sets (`3` choices, same as Context-Only):** `CUTLASS`, `TRTLLM`, and `MEGAMOE`.
- **Concurrency sweep points (`22` points):** `118, 126, 138, 148, 151, 170, 174, 178, 182, 186, 190, 194, 198, 202, 204, 208, 212, 216, 220, 360, 396, 430`.

| Generation-Only Sweep Dimension | Tested Values | Count |
| --- | --- | ---: |
| **Parallelism × `max_batch_size`** | `TEP8 (mb = 64)`, `DEP16 (mb = 32)`, `DEP16 (mb = 64)`, `DEP32 (mb = 32)` | **`4`** |
| **Generation-only concurrency (`C`)** | `118, 126, 138, 148, 151, 170, 174, 178, 182, 186, 190, 194, 198, 202, 204, 208, 212, 216, 220, 360, 396, 430` | **`22`** |
| **MoE backend kernels** | `CUTLASS`, `TRTLLM`, `MEGAMOE` | **`3`** |
| **Total `gen-only` sweep rounds** | **`4 × 22 × 3`** | **`264`** |

All `114` context-only and `264` generation-only sweep rounds are executed via TensorRT LLM's [`benchmark_serving.py`](https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/serve/scripts/benchmark_serving.py) client (see the [`trtllm-serve` benchmarking guide](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/commands/trtllm-serve/run-benchmark-with-trtllm-serve.md) and the [disaggregated Slurm benchmark README](https://github.com/NVIDIA/TensorRT-LLM/blob/main/examples/disaggregated/slurm/benchmark/README.md)).

---

## Performance Optimization

### Rate-Matching Results: Winning Engine Configs and Target `P:D` Ratio

Across all `114` context-only and `264` generation-only sweep rounds, the winning standalone configurations for the two disaggregated roles are:

| Role | Winning Sweep Configuration | Parallelism & Ranks | `max_batch_size` (per rank) | `max_num_tokens` | MoE Backend | Peak Single-Server Rate |
| --- | --- | --- | ---: | ---: | --- | ---: |
| **Context (`CTX`)** | `DEP32-mbs32-mnt8k-MEGAMOE` | `DEP32` (`32` GPUs) | `32` | `8,192` | `MEGAMOE` | **`R_ctx = 170.25 req/s`** |
| **Generation (`GEN`)** | `DEP16-mbs32-mnt4k-MEGAMOE` | `DEP16` (`16` GPUs) | `32` | `4,096` | `MEGAMOE` | `38.36–96.30 req/s` *(across `C`)* |

Pairing the peak context request rate (`R_ctx = 170.25 req/s`) against the single-engine generation request rate (`R_gen`) at each of the `22` target decode concurrencies yields the continuous ratio `N_ctx / N_gen = R_gen / R_ctx` and the corresponding integer **`P:D` server ratio**:

| Gen Concurrency (`C`) | Gen Req-Rate `R_gen` (`req/s`, `1D`) | `Ctx / Gen` Rate (`R_gen / 170.25`) | Target `P:D` Ratio |
| ---: | ---: | ---: | :---: |
| `118` | `38.36` | `0.225` | **`1:4`** |
| `126` | `44.04` | `0.259` | **`1:3`** |
| `138` | `44.33` | `0.260` | **`1:3`** |
| `148` | `45.83` | `0.269` | **`1:3`** |
| `151` | `45.78` | `0.269` | **`1:3`** |
| `170` | `48.73` | `0.286` | **`1:3`** |
| `174` | `53.34` | `0.313` | **`1:3`** |
| `178` | `50.42` | `0.296` | **`1:3`** |
| `182` | `55.19` | `0.324` | **`1:3`** |
| `186` | `57.12` | `0.336` | `1:2` |
| `190` | `56.54` | `0.332` | **`1:3`** |
| `194` | `56.46` | `0.332` | **`1:3`** |
| `198` | `58.82` | `0.345` | `1:2` |
| `202` | `60.01` | `0.352` | `1:2` |
| `204` | `60.19` | `0.354` | `1:2` |
| `208` | `61.59` | `0.362` | `1:2` |
| `212` | `61.68` | `0.362` | `1:2` |
| `216` | `63.58` | `0.373` | `1:2` |
| `220` | `64.31` | `0.378` | **`1:3`** |
| `360` | `79.74` | `0.468` | `1:2` |
| `396` | `88.40` | `0.519` | `1:1` |
| `430` | `96.30` | `0.566` | `1:1` |

Across the `22` target generation concurrencies:

- **`50.0%` (`11 / 22` points)** map to **`1:3` (`1P3D`)**, spanning most of the lower-to-mid steady-state decode concurrency band (`C = 126–194` and `220`).
- **`36.4%` (`8 / 22` points)** map to **`1:2` (`1P2D`)**, covering the upper steady-state focus band (`C = 186`, `198–216`, and `360`).
- The remaining points map to **`1:1` (`1P1D`, `2 / 22 = 9.1%`)** at the highest startup-burst concurrencies (`396, 430`) and **`1:4` (`1P4D`, `1 / 22 = 4.5%`)** at `C = 118`.

### End-to-End Rollout Optimization Progression

Starting from the rate-matched **`1P2D`** baseline (`1×DEP32-mbs32-mnt8k-MEGAMOE` prefill + `2×DEP16-mbs32-mnt4k-MEGAMOE` decode on `64` GB200 GPUs), we iteratively optimize executor collectives, context scheduling, custom Modeling V2 kernels, decode parallelism, and speculative decoding across four rounds. Figure 11 ranks all `15` benchmarked configurations in descending order of Step 1 per-turn model call `p50` (top solid bar), paired with the corresponding `p90` tail latency (bottom tinted bar):

<div align="center">
<figure>
  <img src="../../media/nemotron_ultrav3_step1_model_call_time.jpg" alt="Paired horizontal bar chart ranking all 15 rollout configurations in descending order of Step 1 per-turn model call time p50 (top solid bar) with p90 directly below (bottom tinted bar), dropping from 9.84 s p50 / 37.45 s p90 in the Gloo + fcfs baseline down to 4.36 s p50 (13.06 s p90) at MTP k=5 and 11.58 s p90 at MTP k=3." width="960">
</figure>
</div>
<p align="center"><em>Figure 11: Step 1 per-turn model call time (`p50` top bar, `p90` bottom bar, with `mean` in parentheses) across all `15` end-to-end rollout configurations in descending `p50` order (`512` trajectories, `~33k–35k` turns per run; `64` GB200 GPUs unless noted).</em></p>

Across the four optimization rounds on `64` GPUs, Step 1 turn latency drops from **`9.84 s` to `4.36 s` at `p50` (`2.25×` faster)**, **`37.45 s` to `11.58 s` at `p90` (`3.23×` faster at `MTP k = 3`, `13.06 s` / `2.87×` at `k = 5`)**, and **`16.45 s` to `6.36 s` in mean (`2.59×` faster, `6.17 s` at `k = 3`)**:

1. **Round 1 — SM-Free NCCL Votes and Context Scheduling (`9.84 s → 6.75 s` `p50`):** Replacing Gloo TCP object-collective votes with SM-free CUDA/NCCL symmetric staging (`SM_RESERVE = 8`) eliminates multi-millisecond host-collective stalls beside persistent MegaMoE grids (`TPOT p50` `49.1 → 30.8 ms`, turn `p50` `9.84 → 7.09 s`), while `shortest_uncached_first` (`suf`) prioritizes short cached multi-turn prompts ahead of cold Turn-1 bursts (`6.75 s`).
2. **Round 2 — SingleController and Modeling V2 Low-`M` Tuning (`6.94 s → 6.68 s` `p50`):** Enabling Nemotron-3 Ultra Modeling V2 with three low-`M` decode knobs (`MOE_FRONT_FIRST = 1`, `SPLITK_MAX_ROWS = 32`, `FI_SSU_MIN_ROWS = 8`) overlaps shared-expert projections, adds split-K GEMMs up to `32` rows, and switches Mamba2 state updates to FlashInfer from `8` rows (`-14%` steady-state `TPOT`).
3. **Round 3 — `1P1D` `DEP32` `TRTLLM` Decode and `in_order` Sampling (`6.41 s → 6.16 s` on `64` GPUs; `5.36 s` on `96` GPUs):** Consolidating `2×DEP16` onto `1×DEP32` `TRTLLM` MoE (`NVLinkOneSided`, `LOW_M_GEMM = auto`, exact CUDA graphs `[1..32]`, packed 2-gather ADP sync) halves per-GPU routed-expert weight reads (`32 → 16` experts/rank) and graph-padding waste (`6.16 s`), while `in_order` sampling (`6.33 s`) and online `return_logprobs` (`6.41 s`) preserve strict training semantics.
4. **Round 4 — One-Model MTP-Eagle Speculative Decoding (`6.41 s → 4.36 s` `p50`):** Enabling one-model MTP-Eagle (`k = 1..5`) with exact rejection sampling amortizes `DEP32` weight reads across multiple accepted tokens per forward pass on structured code and tool calls—matching `96`-GPU `1P2D` at `k = 1` (`5.36 s`) on just `64` GPUs and reaching **`4.36 s` `p50` (`6.36 s` mean) at `k = 5`**.

The table below summarizes the configuration, Step 1 turn latency (`p50` / `mean`, alongside Steps `1–5` average `p50`), key architectural delta, and branch/recipe links for each round:

| Label | Layout & Driver | Prefill (`CTX`) Config | Decode (`GEN`) Config | Step 1 Turn `p50` / Mean *(S1–5 `p50`)* | Stack / Key Delta | TRT-LLM Branch | NeMo-RL Branch | YAML File |
| --- | --- | --- | --- | ---: | --- | --- | --- | --- |
| `1P2D MegaMoE 8k · Gloo + fcfs` | `1P2D` (`64G`), legacy `gen-only` | `1×DEP32`, `mb=32`, `mnt=8192`, `MEGAMOE` (`cap=1024`), `fcfs`, `noovl`, Gloo votes | `2×DEP16`, `mb=32`, `mnt=4096`, `MEGAMOE` (`cap=256`), Gloo votes | `9.84 s` / `16.45 s` *(`7.15 s`)* | Rate-matched `1P2D` `MegaMoE` baseline; CPU Gloo TCP object collectives add per-step host-sync stalls (`TPOT p50 = 49.1 ms`). | [`rl_swe_bench_nemotron_v4`](https://github.com/dominicshanshan/TensorRT-LLM/tree/rl_swe_bench_nemotron_v4) | [`ultra-1p2d-megamoe...`](https://github.com/dominicshanshan/NeMo-RL/tree/dominicw/ultra-1p2d-megamoe-trtllm-sufnoovl-recipe) | [`...megamoe_mnt8k_gloo_v4_noovl.yaml`](https://github.com/dominicshanshan/NeMo-RL/blob/dominicw/ultra-1p2d-megamoe-trtllm-sufnoovl-recipe/examples/nemo_gym/grpo_ultra_swe_trtllm_disagg_dep16_ctxmoe16k_mb4_kv070_rm1024_1p2d_genmb32_megamoe_mnt8k_gloo_v4_noovl.yaml) |
| `1P2D MegaMoE 8k · NCCL + fcfs` | `1P2D` (`64G`), legacy `gen-only` | As above + **NCCL SM-free votes** (`SM_RESERVE=8`) | As above + **NCCL SM-free votes** (`SM_RESERVE=8`) | `7.09 s` / `10.88 s` *(`5.09 s`)* | **SM-free CUDA/NCCL object collectives** eliminate TCP host vote stalls alongside persistent `MegaMoE` grids (`-37%` `TPOT p50`). | [`rl_swe_bench_nemotron_v4`](https://github.com/dominicshanshan/TensorRT-LLM/tree/rl_swe_bench_nemotron_v4) | [`ultra-1p2d-megamoe...`](https://github.com/dominicshanshan/NeMo-RL/tree/dominicw/ultra-1p2d-megamoe-trtllm-sufnoovl-recipe) | [`...megamoe_mnt8k_nccl_v4_noovl.yaml`](https://github.com/dominicshanshan/NeMo-RL/blob/dominicw/ultra-1p2d-megamoe-trtllm-sufnoovl-recipe/examples/nemo_gym/grpo_ultra_swe_trtllm_disagg_dep16_ctxmoe16k_mb4_kv070_rm1024_1p2d_genmb32_main_megamoe_mnt8k_nccl_v4_noovl.yaml) |
| `1P2D MegaMoE 8k · NCCL + fcfs + ovl` | `1P2D` (`64G`), legacy `gen-only` | As `NCCL + fcfs` + **prefill overlap ON** | Same (`2×DEP16` `MEGAMOE`, NCCL votes) | `6.89 s` / `10.91 s` *(`5.18 s`)* | **Prefill overlap scheduler** overlaps host prep with context compute in Step 1 (`-2.8%`), though 1-step deferred output widens steady-state `ctx exec`. | [`rl_swe_bench_nemotron_v4`](https://github.com/dominicshanshan/TensorRT-LLM/tree/rl_swe_bench_nemotron_v4) | [`ultra-1p2d-megamoe...`](https://github.com/dominicshanshan/NeMo-RL/tree/dominicw/ultra-1p2d-megamoe-trtllm-sufnoovl-recipe) | [`...megamoe_mnt8k_nccl_v4_ovl.yaml`](https://github.com/dominicshanshan/NeMo-RL/blob/dominicw/ultra-1p2d-megamoe-trtllm-sufnoovl-recipe/examples/nemo_gym/grpo_ultra_swe_trtllm_disagg_dep16_ctxmoe16k_mb4_kv070_rm1024_1p2d_genmb32_main_megamoe_mnt8k_nccl_v4_ovl.yaml) |
| `1P2D MegaMoE 8k · NCCL + suf` | `1P2D` (`64G`), legacy `gen-only` | As `NCCL + fcfs` + **`shortest_uncached_first`** (`noovl`) | Same (`2×DEP16` `MEGAMOE`, NCCL votes) | `6.75 s` / `10.75 s` *(`4.97 s`)* | **`shortest_uncached_first` (`suf`)** admits `~550`-token cached turns ahead of `~6.1k`-token cold Turn-1 prompts, cutting burst prefill wait by `32%`. | [`rl_swe_bench_nemotron_v4`](https://github.com/dominicshanshan/TensorRT-LLM/tree/rl_swe_bench_nemotron_v4) | [`ultra-1p2d-megamoe...`](https://github.com/dominicshanshan/NeMo-RL/tree/dominicw/ultra-1p2d-megamoe-trtllm-sufnoovl-recipe) | [`...megamoe_mnt8k_nccl_v4_sufnoovl.yaml`](https://github.com/dominicshanshan/NeMo-RL/blob/dominicw/ultra-1p2d-megamoe-trtllm-sufnoovl-recipe/examples/nemo_gym/grpo_ultra_swe_trtllm_disagg_dep16_ctxmoe16k_mb4_kv070_rm1024_1p2d_genmb32_main_megamoe_mnt8k_nccl_v4_sufnoovl.yaml) |
| `1P2D SC megamoe 8k mv2` | `1P2D` (`64G`), SC `ready_first` | `1×DEP32`, `mnt=8192`, `MEGAMOE`, `suf+noovl`, **Modeling V2** | `2×DEP16`, `mnt=4096`, `MEGAMOE`, **Modeling V2** *(default knobs)* | `6.94 s` / `11.22 s` *(`5.04 s`)* | **SingleController + Modeling V2** lowers prefill execution via dedicated `dep32`/`dep16` targets, while default V2 decode lacks split-K low-`M` GEMMs. | [`rl_swe_bench_nemotron_v4`](https://github.com/dominicshanshan/TensorRT-LLM/tree/rl_swe_bench_nemotron_v4) | [`sc-ready-first-1p2d...`](https://github.com/dominicshanshan/NeMo-RL/tree/dominicw/sc-ready-first-1p2d-timeline) | [`...1p2d_megamoe8k_megamoe_mv2.yaml`](https://github.com/dominicshanshan/NeMo-RL/blob/dominicw/sc-ready-first-1p2d-timeline/examples/nemo_gym/grpo_ultra_swe_trtllm_disagg_sc_rollout_only_1p2d_megamoe8k_megamoe_mv2.yaml) |
| `1P2D SC megamoe 8k mv2+knobs` | `1P2D` (`64G`), SC `ready_first` | Same as above | As above + **`MOE_FRONT_FIRST=1`, `SPLITK=32`, `FI_SSU=8`** | `6.68 s` / `10.51 s` *(`4.94 s`)* | **Three V2 decode low-`M` knobs** overlap shared-expert work, enable split-K GEMMs (`≤32` rows), and use FlashInfer Mamba2 step (`≥8` rows; `-14%` S3 `TPOT`). | [`rl_swe_bench_nemotron_v4`](https://github.com/dominicshanshan/TensorRT-LLM/tree/rl_swe_bench_nemotron_v4) | [`sc-ready-first-1p2d...`](https://github.com/dominicshanshan/NeMo-RL/tree/dominicw/sc-ready-first-1p2d-timeline) | [`...1p2d_megamoe8k_megamoe_mv2_dectune.yaml`](https://github.com/dominicshanshan/NeMo-RL/blob/dominicw/sc-ready-first-1p2d-timeline/examples/nemo_gym/grpo_ultra_swe_trtllm_disagg_sc_rollout_only_1p2d_megamoe8k_megamoe_mv2_dectune.yaml) |
| `1P1D SC gen-tpot v5 mv2` | **`1P1D`** (`64G`), SC `ready_first` | `1×DEP32`, `mnt=4096`, `MEGAMOE`, `suf`, `ovl` + batch-wait, packed ADP, V2 | **`1×DEP32`**, `mnt=4096`, **`TRTLLM`** (`LOW_M_GEMM=auto`), `graphs=[1..32]`, V2 + `dectune` | `6.16 s` / `9.52 s` *(`4.46 s`)* | **`1×DEP32` `TRTLLM` decode + `gen-lowconc-tpot`** halves per-rank expert weight reads (`32 → 16` experts/GPU), removes graph padding (`1..32`), and packs ADP sync. | [`rl_swe_bench_nemotron_v5`](https://github.com/dominicshanshan/TensorRT-LLM/tree/rl_swe_bench_nemotron_v5) | [`sc-ready-first-gen-tpot`](https://github.com/dominicshanshan/NeMo-RL/tree/dominicw/sc-ready-first-gen-tpot) | [`...p1dep32_d1dep32_gen_tpot_mv2.yaml`](https://github.com/dominicshanshan/NeMo-RL/blob/dominicw/sc-ready-first-gen-tpot/examples/nemo_gym/grpo_ultra_swe_trtllm_disagg_sc_rollout_only_p1dep32_d1dep32_gen_tpot_mv2.yaml) |
| `1P2D 24n SC gen-tpot v5 mv2` | **`1P2D` (`96G` / `24n`)**, SC `ready_first` | Same (`1×DEP32`, `mnt=4096`, `MEGAMOE`, V2) | **`2×DEP32`** (`64` decode GPUs), `TRTLLM`, `graphs=[1..32]`, V2 + `dectune` | `5.36 s` / `8.36 s` *(`3.97 s`)* | **Adding a second `DEP32` decode engine (`96G`)** halves per-engine decode batch load during high-concurrency waves (`-13%` turn `p50` vs. `64G` `1P1D`). | [`rl_swe_bench_nemotron_v5`](https://github.com/dominicshanshan/TensorRT-LLM/tree/rl_swe_bench_nemotron_v5) | [`sc-gentpot-inorder-mtp`](https://github.com/dominicshanshan/NeMo-RL/tree/dominicw/sc-gentpot-inorder-mtp) | [`...p1dep32_d2dep32_gen_tpot_mv2.yaml`](https://github.com/dominicshanshan/NeMo-RL/blob/dominicw/sc-gentpot-inorder-mtp/examples/nemo_gym/grpo_ultra_swe_trtllm_disagg_sc_rollout_only_p1dep32_d2dep32_gen_tpot_mv2.yaml) |
| `1P1D SC in-order gen-tpot v5 mv2` | `1P1D` (`64G`), **SC `in_order`** | Same (`1×DEP32`, `mnt=4096`, `MEGAMOE`, V2) | Same (`1×DEP32`, `TRTLLM`, `graphs=[1..32]`, V2 + `dectune`) | `6.33 s` / `9.92 s` *(`4.43 s`)* | **`in_order` sampler (`lookahead=1`)** preserves exact dataset batch ordering (eliminating `ready_first` fast-prompt bias) at near-identical `64G` turn speed. | [`rl_swe_bench_nemotron_v5`](https://github.com/dominicshanshan/TensorRT-LLM/tree/rl_swe_bench_nemotron_v5) | [`sc-gentpot-inorder-mtp`](https://github.com/dominicshanshan/NeMo-RL/tree/dominicw/sc-gentpot-inorder-mtp) | [`...p1dep32_d1dep32_gen_tpot_mv2_inorder.yaml`](https://github.com/dominicshanshan/NeMo-RL/blob/dominicw/sc-gentpot-inorder-mtp/examples/nemo_gym/grpo_ultra_swe_trtllm_disagg_sc_rollout_only_p1dep32_d1dep32_gen_tpot_mv2_inorder.yaml) |
| `1P1D SC in-order v7 mv2 MTP off` | `1P1D` (`64G`), SC `in_order` | As above + KV-v2 hybrid fix (`#20095`) | As above + **`return_logprobs=true`**, **MTP off** | `6.41 s` / `9.86 s` *(`4.47 s`)* | **Online `return_logprobs` + KV-v2 hybrid fix (`#20095`)** streams training logprobs directly from rollout engines with `<1.5%` overhead (MTP control baseline). | [`rl_swe_bench_nemotron_v7`](https://github.com/dominicshanshan/TensorRT-LLM/tree/rl_swe_bench_nemotron_v7) | [`sc-gentpot-inorder-mtp`](https://github.com/dominicshanshan/NeMo-RL/tree/dominicw/sc-gentpot-inorder-mtp) | [`...mv2_inorder_mtp_logprobs.yaml`](https://github.com/dominicshanshan/NeMo-RL/blob/dominicw/sc-gentpot-inorder-mtp/examples/nemo_gym/grpo_ultra_swe_trtllm_disagg_sc_rollout_only_p1dep32_d1dep32_gen_tpot_mv2_inorder_mtp_logprobs.yaml) *(`spec=null`)* |
| `1P1D SC in-order v7 mv2 MTP k1` | `1P1D` (`64G`), SC `in_order` | Same as `MTP off` | As `MTP off` + **MTP-Eagle `k=1`** | `5.36 s` / `7.19 s` *(`3.68 s`)* | **One-model MTP-Eagle (`k=1`)** verifies `1` draft token per `DEP32` weight read with exact rejection sampling, matching `96G` `1P2D` on `64G` (`-27%` mean). | [`rl_swe_bench_nemotron_v7`](https://github.com/dominicshanshan/TensorRT-LLM/tree/rl_swe_bench_nemotron_v7) | [`sc-gentpot-inorder-mtp`](https://github.com/dominicshanshan/NeMo-RL/tree/dominicw/sc-gentpot-inorder-mtp) | [`...mv2_inorder_mtp_logprobs.yaml`](https://github.com/dominicshanshan/NeMo-RL/blob/dominicw/sc-gentpot-inorder-mtp/examples/nemo_gym/grpo_ultra_swe_trtllm_disagg_sc_rollout_only_p1dep32_d1dep32_gen_tpot_mv2_inorder_mtp_logprobs.yaml) *(`k=1`)* |
| `1P1D SC in-order v7 mv2 MTP k2` | `1P1D` (`64G`), SC `in_order` | Same as `MTP off` | As `MTP off` + **MTP-Eagle `k=2`** | `5.01 s` / `6.75 s` *(`3.49 s`)* | **MTP-Eagle `k=2`** amortizes memory-bound `DEP32` expert/Mamba reads across up to `3` accepted tokens per step on structured code/tool outputs. | [`rl_swe_bench_nemotron_v7`](https://github.com/dominicshanshan/TensorRT-LLM/tree/rl_swe_bench_nemotron_v7) | [`sc-gentpot-inorder-mtp`](https://github.com/dominicshanshan/NeMo-RL/tree/dominicw/sc-gentpot-inorder-mtp) | [`...mv2_inorder_mtp_logprobs.yaml`](https://github.com/dominicshanshan/NeMo-RL/blob/dominicw/sc-gentpot-inorder-mtp/examples/nemo_gym/grpo_ultra_swe_trtllm_disagg_sc_rollout_only_p1dep32_d1dep32_gen_tpot_mv2_inorder_mtp_logprobs.yaml) *(`k=2`)* |
| `1P1D SC in-order v7 mv2 MTP k3` | `1P1D` (`64G`), SC `in_order` | Same as `MTP off` | As `MTP off` + **MTP-Eagle `k=3`** | `4.64 s` / **`6.17 s`** *(`3.30 s`)* | **MTP-Eagle `k=3`** raises accepted tokens per forward while `4`-token verify batches stay bandwidth-bound, achieving the **lowest mean turn latency (`6.17 s`)**. | [`rl_swe_bench_nemotron_v7`](https://github.com/dominicshanshan/TensorRT-LLM/tree/rl_swe_bench_nemotron_v7) | [`sc-gentpot-inorder-mtp`](https://github.com/dominicshanshan/NeMo-RL/tree/dominicw/sc-gentpot-inorder-mtp) | [`...mv2_inorder_mtp_logprobs.yaml`](https://github.com/dominicshanshan/NeMo-RL/blob/dominicw/sc-gentpot-inorder-mtp/examples/nemo_gym/grpo_ultra_swe_trtllm_disagg_sc_rollout_only_p1dep32_d1dep32_gen_tpot_mv2_inorder_mtp_logprobs.yaml) *(`k=3`)* |
| `1P1D SC in-order v7 mv2 MTP k4` | `1P1D` (`64G`), SC `in_order` | Same as `MTP off` | As `MTP off` + **MTP-Eagle `k=4`** | `4.59 s` / `6.46 s` *(`3.36 s`)* | **MTP-Eagle `k=4`** further trims median turn time (`4.59 s` `p50`) on predictable code spans as deeper draft positions approach compute/acceptance balance. | [`rl_swe_bench_nemotron_v7`](https://github.com/dominicshanshan/TensorRT-LLM/tree/rl_swe_bench_nemotron_v7) | [`sc-gentpot-inorder-mtp`](https://github.com/dominicshanshan/NeMo-RL/tree/dominicw/sc-gentpot-inorder-mtp) | [`...mv2_inorder_mtp_logprobs.yaml`](https://github.com/dominicshanshan/NeMo-RL/blob/dominicw/sc-gentpot-inorder-mtp/examples/nemo_gym/grpo_ultra_swe_trtllm_disagg_sc_rollout_only_p1dep32_d1dep32_gen_tpot_mv2_inorder_mtp_logprobs.yaml) *(`k=4`)* |
| `1P1D SC in-order v7 mv2 MTP k5` | `1P1D` (`64G`), SC `in_order` | Same as `MTP off` | As `MTP off` + **MTP-Eagle `k=5`** | **`4.36 s`** / `6.36 s` *(**`3.22 s`**)* | **MTP-Eagle `k=5`** delivers the **fastest median turn latency (`4.36 s` `p50`, `2.25×` faster; `3.22 s` across Steps 1–5)** on `64` GPUs. | [`rl_swe_bench_nemotron_v7`](https://github.com/dominicshanshan/TensorRT-LLM/tree/rl_swe_bench_nemotron_v7) | [`sc-gentpot-inorder-mtp`](https://github.com/dominicshanshan/NeMo-RL/tree/dominicw/sc-gentpot-inorder-mtp) | [`...mv2_inorder_mtp_logprobs.yaml`](https://github.com/dominicshanshan/NeMo-RL/blob/dominicw/sc-gentpot-inorder-mtp/examples/nemo_gym/grpo_ultra_swe_trtllm_disagg_sc_rollout_only_p1dep32_d1dep32_gen_tpot_mv2_inorder_mtp_logprobs.yaml) *(`k=5`)* |

### Disaggregated vs. Aggregated Serving

To quantify the architectural benefit of PD disaggregation itself, we compare **`Disaggregated 1P1D`** (`1×DEP32` prefill + `1×DEP32` decode, matching `1P1D SC in-order gen-tpot v5 mv2` above) against two **`Aggregated`** topologies—**`Aggregated 8×TEP8`** (`8` replicas × `8` GPUs, `TP8 + EP8`) and **`Aggregated 2×DEP32`** (`2` replicas × `32` GPUs, `ADP + EP32`)—under the identical `v5` software stack and `in_order` SingleController rollout driver (`4` steps = `2,048` committed trajectories per run). Note that we did **not** perform an exhaustive standalone configuration sweep for aggregated serving; instead, we aligned both the hardware budget (**`64` GB200 GPUs** across `16` nodes) and the active batch capacity (**`1,024` concurrent sessions**: `32 × 32 = 1,024` decode slots on `Disagg 1P1D`, `8 × 128 = 1,024` slots on `Agg 8×TEP8`, and matching `mb = 32` per rank bounded by the same `1,024`-session ceiling on `Agg 2×DEP32`).

<div align="center">
<figure>
  <img src="../../media/nemotron_ultrav3_disagg_vs_agg_step1_call_time.jpg" alt="Paired horizontal bar chart comparing Step 1 per-turn model call time p50 (top solid bar) and p90 (bottom tinted bar) on 64 GB200 GPUs across Aggregated 2xDEP32 (21.10 s p50 / 79.15 s p90), Aggregated 8xTEP8 (9.82 s p50 / 41.47 s p90), and Disaggregated 1P1D (6.33 s p50 / 21.55 s p90)." width="960">
</figure>
</div>
<p align="center"><em>Figure 12: Step 1 per-turn model call time (`p50` top bar, `p90` bottom bar, with `mean` in parentheses) comparing Disaggregated `1P1D` against Aggregated `8×TEP8` and Aggregated `2×DEP32` on `64` GB200 GPUs (`1,024` concurrent sessions).</em></p>

As Figure 12 shows, **`Disaggregated 1P1D`** (`6.33 s` `p50` / `21.55 s` `p90`, `9.92 s` mean) reduces Step 1 per-turn call latency by **`1.55×` at `p50` and `1.92×` at `p90`** compared to **`Aggregated 8×TEP8`** (`9.82 s` `p50` / `41.47 s` `p90`, `17.59 s` mean), and by **`3.33×` at `p50` and `3.67×` at `p90`** compared to **`Aggregated 2×DEP32`** (`21.10 s` `p50` / `79.15 s` `p90`, `34.80 s` mean). Across all four steps (`Steps 1–4` pooled), turn latency remains **`1.61×` (`p50`) / `1.86×` (`p90`)** faster than `Agg 8×TEP8` (`4.41 s` vs. `7.12 s` `p50`) and **`3.30×` (`p50`) / `3.49×` (`p90`)** faster than `Agg 2×DEP32` (`14.54 s` `p50`).

Decomposing end-to-end rollout wall-clock time across all `2,048` trajectories per run into six mutually exclusive phases (Figure 13) pinpoints why PD disaggregation is decisive here:

<div align="center">
<figure>
  <img src="../../media/nemotron_ultrav3_disagg_vs_agg_rollout_breakdown.jpg" alt="Non-overlapping 6-phase mean rollout wall-time breakdown across 2,048 trajectories per run on 64 GPUs: Disaggregated 1P1D (688.7 s mean: 479.7 s Decode [69.7%], 89.9 s Before 1st token [13.0%], 119.1 s Non-LLM [17.3%]) vs. Aggregated 8xTEP8 (1,091.8 s mean: 936.4 s Decode [85.8%]) and Aggregated 2xDEP32 (1,992.6 s mean: 1,813.2 s Decode [91.0%])." width="960">
</figure>
</div>
<p align="center"><em>Figure 13: Exact non-overlapping mean per-rollout phase breakdown (`n = 2,048` committed trajectories per run across Steps `1–4`, `64` GB200 GPUs) comparing Disaggregated `1P1D` against Aggregated `8×TEP8` and Aggregated `2×DEP32`.</em></p>

- **Multi-turn SWE RL is fundamentally decode-bottlenecked (`70%–91%` of rollout time):** Because conversation-affinity prefix caching serves `~98%` of prompt tokens from KV cache (`new ISL ≈ 553` tokens vs. `~67` sequential turns per trajectory), non-LLM execution (`tools + sandbox + SWE eval + agent loop`) stays fixed at **`108–119 s`**, and `Before first token` takes only **`44–90 s`**, whereas **token-by-token decoding accounts for `69.7%` (`479.7 s`) to `91.0%` (`1,813.2 s`) of total rollout wall-clock time**.
- **Colocated prefill degrades decode iteration latency in aggregated serving:** In **`Aggregated 8×TEP8`**, chunked prefill shares the same forward iterations and GPU memory bandwidth as active decode batches, nearly doubling mean per-rollout decode time (`479.7 s → 936.4 s`, **`1.95×` slower**). In **`Aggregated 2×DEP32`**, the penalty is compounded by cross-rank lockstep: whenever even `1` of the `32` attention-DP ranks schedules a prefill chunk, all `31` pure-decode ranks must wait on that rank's 48-layer prefill MoE all-to-all exchange, inflating mean decode time to **`1,813.2 s` (`3.78×` slower)**.
- **Disaggregation protects decode throughput and CUDA-graph efficiency:** Separating prefill onto its own `1×DEP32` pool allows the dedicated `1×DEP32` decode engine to replay pure, uninterrupted low-`M` `DecodeTarget` CUDA graphs on every step—cutting mean decode time by **`1.95×–3.78×`** and reducing end-to-end rollout duration from **`1,091.8 s` (`8×TEP8`) and `1,992.6 s` (`2×DEP32`) down to `688.7 s` (`1.59×` and `2.89×` faster)** on the same `64` GPUs.

[^tps-vars]: Here `N_ctx` and `N_gen` are the numbers of Context (prefill) and Generation (decode) server instances deployed (e.g., `N_ctx = 1, N_gen = 2` in `1P2D`); `R_ctx` and `R_gen = T_gen / OSL` are the per-instance request throughput (`req/s`) measured in standalone `ctx-only` and `gen-only` sweeps; `T_gen = C / ITL` is the output token throughput (`tokens/s`) of **one** Generation server instance; and `g_ctx` and `g_gen` are the GPUs per Context and Generation server instance (`TP × PP` or `DEP` world size, e.g., `g_ctx = 32` for `DEP32` and `g_gen = 16` for `DEP16`, giving `N_ctx · g_ctx + N_gen · g_gen = 64` total GPUs). Dividing numerator and denominator by `N_gen` cancels the instance count and substitutes `N_ctx / N_gen = R_gen / R_ctx`.
