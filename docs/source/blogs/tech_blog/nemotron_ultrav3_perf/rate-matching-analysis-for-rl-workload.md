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

[^tps-vars]: Here `N_ctx` and `N_gen` are the numbers of Context (prefill) and Generation (decode) server instances deployed (e.g., `N_ctx = 1, N_gen = 2` in `1P2D`); `R_ctx` and `R_gen = T_gen / OSL` are the per-instance request throughput (`req/s`) measured in standalone `ctx-only` and `gen-only` sweeps; `T_gen = C / ITL` is the output token throughput (`tokens/s`) of **one** Generation server instance; and `g_ctx` and `g_gen` are the GPUs per Context and Generation server instance (`TP × PP` or `DEP` world size, e.g., `g_ctx = 32` for `DEP32` and `g_gen = 16` for `DEP16`, giving `N_ctx · g_ctx + N_gen · g_gen = 64` total GPUs). Dividing numerator and denominator by `N_gen` cancels the instance count and substitutes `N_ctx / N_gen = R_gen / R_ctx`.
