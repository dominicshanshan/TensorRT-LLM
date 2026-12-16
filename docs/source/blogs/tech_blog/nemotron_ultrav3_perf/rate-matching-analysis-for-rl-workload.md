<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Rate-Matching Analysis for RL Workload

By NVIDIA TensorRT LLM team

## RL SWE Workloads

Reinforcement learning (RL) for software engineering (SWE) trains a language model to fix real-world code bugs through trial, execution, and test verification. Unlike online chat serving—where independent user requests arrive continuously and finish in a single response—an RL SWE workload runs hundreds of autonomous coding agents in parallel inside isolated Linux containers, grades their code patches against unit tests, and updates the model weights in discrete steps.

### Core Terminology

For readers new to RL post-training and agentic SWE benchmarks, the workload is organized around six concepts:

- **Instance (Problem):** One real GitHub bug report from the dataset, paired with a pre-built container image checked out at the exact buggy repository commit.
- **Rollout (Trajectory):** One complete, independent attempt by an agent to solve one instance. Inside its own sandbox container, the agent loops between calling the LLM and running shell commands until it submits a patch or hits a turn/time limit.
- **GRPO Group:** A set of independent rollouts (here **16**) sampled for the *same* instance. Group Relative Policy Optimization (GRPO) compares the test rewards across the 16 attempts on the same bug to reinforce successful trajectories without needing a separate critic model.
- **Step:** One RL training iteration. A step collects a fixed batch of finished groups (here **32** instances × **16** rollouts = **512** rollouts), computes policy gradients, updates the model weights, and pushes the new weights (**refit**) to the inference engines.
- **Async Step:** An overlapping pipeline mode where rollout generation is allowed to run **one batch ahead** of the trainer, so the inference engines generate the next step's rollouts while the trainer updates weights on the current step.
- **Run:** A multi-step benchmark or training job (here **5 measured steps**, totaling **2,560** rollouts across **160** instances).

### The Dataset: SWE-bench Verified

Our benchmark uses **479** instances from **SWE-bench Verified** across 12 open-source Python repositories (`django` 230, `sympy` 75, `sphinx` 42, `scikit-learn` 32, `matplotlib` 23, `astropy` 19, `pytest` 19, `xarray` 18, `pylint` 10, `requests` 8, `seaborn` 2, `flask` 1), each packaged as an `arm64` Apptainer container image (`.sif`). Problem statements have a median length of 1,179 characters (`p90` 3,135), with human fix-time estimates spanning under 15 minutes (185), 15 minutes to 1 hour (250), 1 to 4 hours (42), and over 4 hours (2).

Each JSONL record is strictly partitioned so the agent only sees the bug report and repository state, while the reference fix and grading tests remain hidden until final evaluation:

```text
one jsonl record = one SWE-bench Verified instance (record #0 of 479)
──────────────────────────────────────────────────────────────────────────
 instance_id: "astropy__astropy-12907"      repo: "astropy/astropy"
 base_commit: "d16bfe05..."      ◄── sandbox checks the repository out here
 version: "4.3"   difficulty: "15 min - 1 hour"   created_at: 2022-03-03

 ┌─ GIVEN TO THE AGENT: instance_datasets/<rollout>.jsonl ──────────────┐
 │ problem_statement (1,246 chars): "Modeling's `separability_matrix`   │
 │   does not compute separability correctly for nested                 │
 │   CompoundModels..."                                                 │
 │ repo, base_commit, version, environment_setup_commit, hints_text     │
 └──────────────────────────────────────────────────────────────────────┘
 ┌─ READ BY NEMO GYM (ORCHESTRATOR), NOT SHOWN TO THE MODEL ────────────┐
 │ responses_create_params: temperature=1.0, top_p=1.0, input=[]        │
 │   (OpenHands composes the system/tool prompt and turn history)       │
 │ agent_ref: swe_agents_train (the OpenHands agent wrapper in Gym)     │
 └──────────────────────────────────────────────────────────────────────┘
 ┌─ HIDDEN FROM THE AGENT, USED ONLY BY THE EVALUATOR: eval_private/ ───┐
 │ patch / golden_patch (470 chars) — human reference fix               │
 │ test_patch (1,415 chars) — adds the regression tests                 │
 │ FAIL_TO_PASS (2 tests) — must FLIP to passing with the agent's fix   │
 │ PASS_TO_PASS (13 tests) — must STAY passing (no regressions)         │
 └──────────────────────────────────────────────────────────────────────┘
```

### How a Run Splits into Steps and Configuration Knobs

The dataloader reads the dataset in fixed file order (`data.shuffle: false`), so every step maps to the exact same slice of problems across runs:

```text
dataset: 479 SWE-bench Verified instances, read in deterministic file order
PPS = 32 prompts per step × GPP = 16 generations per prompt = 512 rollouts per step

           dataset records    generations          generated at
 step 1:   #0   … #31         × 16 each = 512      weight v0   ┐ both start at t = 0:
 step 2:   #32  … #63         × 16 each = 512      weight v0   ┘ 1,024 sessions
 step 3:   #64  … #95         × 16 each = 512      weight v1     released by step 1's refit
 step 4:   #96  … #127        × 16 each = 512      weight v2     released by step 2's refit
 step 5:   #128 … #159        × 16 each = 512      weight v3     released by step 3's refit
 (batches 6–7, records #160–#223, are still generating when the run stops: dropped)

 5 steps × 512 = 2,560 rollouts from 160 instances (19 astropy + 141 django)
```

The workload shape is controlled by seven configuration knobs:

- **`num_prompts_per_step: 32` (`PPS`):** Number of distinct SWE-bench bug reports drawn per training step. Combined with `data.shuffle: false`, each step always evaluates the same 32 repository issues.
- **`num_generations_per_prompt: 16` (`GPP`):** Number of independent rollouts launched per bug report (`temperature = 1.0`), giving **`32 × 16 = 512` rollouts per step**. Each rollout boots its own Apptainer sandbox so file edits in one attempt never affect the other 15.
- **`max_trajectory_age_steps: 1`:** Async staleness cap. Rollout generation may lead the trainer by at most **1** weight version, meaning trajectories generated under weight `v(k-1)` are valid for training Step `k+1`, keeping two 512-rollout batches active at the start of the run.
- **`concurrency: 1024` (NeMo Gym):** Maximum simultaneous agent sessions (`2 × 32 × 16 = 1,024`), sized to hold both the current batch and the 1-step lookahead batch in flight at once.
- **`agent_max_turns: 200`:** Per-rollout turn ceiling (not shared across the 16 rollouts of an instance). Most rollouts finish much earlier once the agent submits its patch (median ~66–74 turns).
- **`swebench_agent_timeout: 3600 s` (plus `300 s` per command):** Wall-clock ceiling for one rollout's agent loop and for each individual shell command inside the sandbox.
- **`--num-steps 5 --train-time-s 2400`:** Rollout-only benchmark driver controls. Instead of allocating separate training GPUs, the driver simulates a `2,400 s` (40-minute) non-colocated training step and then advances the weight version (`refit` stand-in) to release the next batch.

### Two Batches in Flight: The Asynchronous Timeline

To benchmark rollout performance without spinning up a separate Megatron training cluster, the driver emulates the trainer's pacing: each step waits until its 512-rollout batch is complete, holds for `2,400 s` where `policy.train()` would execute, and then increments the policy weight version to admit the next batch. Below is the measured timeline from a 5-step `1P2D` GB200 run (to scale, one character ≈ 5 minutes):

```text
time (min)  0     30    60    90    120   150   180   210
            |     |     |     |     |     |     |     |
batch 1     ████████████                                  512 rollouts; slowest group 3,575 s
batch 2     ███████████                                   starts with batch 1: 1,024 sessions
batch 3                 █████████                         released by step 1's refit (60 min)
batch 4                         ████████                  released by step 2's refit (100 min)
batch 5                                 ████████          released by step 3's refit (140 min)
batch 6                                         ░░░░░░░░  still running at the end: dropped
trainer     [  step 1  ][step 2][step 3][step 4][step 5]  step = wait for its batch + 2,400 s hold

 step 1     waits 60 min for batch 1; its 2,400 s hold is skipped (batch 2 is already complete)
 step 2     batch 2 is ready (15 s) → 2,400 s hold while batch 3 generates
 step 3     waits 6 min for batch 3 (slowest group 2,762 s) → hold, cut 403 s short once batch 4 completes
 step 4     batch 4 is ready (14 s) → hold, cut 72 s short once batch 5 completes
 step 5     batch 5 is ready (12 s) → 2,400 s hold while batch 6 generates
```

What happens across this timeline illustrates why async RL behaves very differently from steady-state serving:

1. **Dual-batch cold start (`t = 0` to `60 min`):** At `t = 0`, both Batch 1 and Batch 2 launch immediately under initial weight `v0`, putting all `1,024` agent sessions in flight together. Step 1 has no prior training step to overlap with, so the trainer waits the full `60 min` (`3,575 s`) until Batch 1's slowest group finishes. Because Batch 2 was running alongside Batch 1 and has already finished too—and Batch 3 cannot start until Step 1's refit completes—the simulator skips Step 1's idle `2,400 s` sleep (recording it so true end-to-end training time can still be reconstructed) and immediately bumps the weight to `v1`.
2. **Overlapped steady state (`60 min` to `210 min`):** Step 1's refit releases Batch 3 at `t = 60 min` while Step 2 immediately begins its `2,400 s` (40-minute) training window using the already-completed Batch 2. From this point onward, each new batch generates *behind* the previous batch's `2,400 s` training window:
   - When a batch finishes **faster** than `2,400 s` (such as Batches 4 and 5), rollout latency is completely hidden behind training and the next step starts within `12–15 s`.
   - When a batch's slowest group takes **longer** than `2,400 s` (such as Batch 3 at `2,762 s`), only the excess beyond `2,400 s` (`~6 min`) is exposed as trainer idle wait.

### Inside One Step: From 512 Sessions to Disaggregated Engines

The rollout count (`512` per batch, `1,024` during overlap) and the GPU engine topology are independent axes. All active OpenHands agent sessions send standard OpenAI Chat Completions requests into a single shared pool of disaggregated TensorRT LLM prefill and decode engines:

```text
 one step's 512 rollouts (1,024 while two batches overlap), Gym concurrency = 1,024
 ─────────────────────────────────────────────────────────────────────────────────────
  record #0  ──► rollout 1 … rollout 16 ┐  OpenHands sessions, one apptainer sandbox each,
  record #1  ──► rollout 1 … rollout 16 │  spread over 16 Gym replicas (one per node)
    …                                   │
  record #31 ──► rollout 1 … rollout 16 ┘
                                         │  HTTP, OpenAI chat API: one call per turn,
                                         ▼  never two in flight from one rollout
         ┌─────────────── 8 frontends: tokenize and route ────────────────┐
         │  ctx_router: one prefill engine, so every turn goes to it;     │
         │  attention-DP affinity keeps each conversation on its rank:    │
         │  ~98% of a prompt comes from the KV cache                      │
         │                                                                │
         │                     prefill engine (DEP32)                     │  1,024 tokens/rank/step,
         │                                │  KV cache over NIXL           │  max batch 32/rank
         │                ┌───────────────┴───────────────┐               │
         │                ▼                               ▼               │
         │     decode engine 1 (DEP16)         decode engine 2 (DEP16)    │  max batch 32/rank,
         │                                                                │  4,096 tokens/rank/step
         │  gen_router conversation: each conversation keeps its decode   │
         │  engine, which still holds its KV from the last turn           │
         └─────────────────── 64 GPUs = 16 GB200 nodes ───────────────────┘
  engine-side load: LLM calls in flight mean 186, p50 71, p90 484, max 1,003
```

Three properties of this request flow shape the inference workload:

- **Strictly sequential turns keep average engine concurrency well below `1,024`:** Within a single rollout, Turn `n + 1` cannot start until Turn `n`'s generated command finishes executing in the Apptainer sandbox. Because sessions spend time booting containers, running shell commands, or running final unit-test evaluation—and finish at different times—the number of simultaneous LLM calls inside the engines averages `186` (`p50 = 71`, `p90 = 484`), spiking near `1,003` only at batch starts.
- **Sharp prefill bursts at batch boundaries:** When a batch launches, `512` (or `1,024` at `t = 0`) uncached Turn-1 prompts of `~6.1k` tokens arrive within seconds, creating a bursty prefill queue at the start of every step while leaving the prefill engine lightly loaded between bursts.
- **Conversation-affinity routing unlocks ~98% KV cache reuse:** On later turns, each request carries the full growing conversation history (mean `~43k` tokens), but pinning every turn of a rollout to the same attention-DP rank on prefill and the same decode engine serves **~98%** of prompt tokens from KV cache, leaving a median of only `~540` new observation tokens to prefill.

### Inside One Rollout: Why the Slowest Group Sets Batch Time

Zooming into a single rollout shows how an agent interacts with the model and why tail latency across rollouts dictates end-to-end step time:

```text
one rollout = OpenHands CodeActAgent loop (≤ 200 turns, ≤ 3,600 s) + final SWE eval
   ┌────────────────────────────────────────────────────────────────┐
   │ prompt ► model generates (<think> + tool call) ► apptainer     │
   │ sandbox runs the command ► observation appended ► next turn    │
   │ … repeat … ► agent finishes ► git diff = patch ► swebench eval │
   └────────────────────────────────────────────────────────────────┘
   2,560 rollouts (medians): agent loop 736 s, of which LLM calls
   660 s (90%) and tool commands 28 s; plus runtime boot 24 s and eval 14 s

batch k (32 groups × 16 rollouts): complete when its LAST group finishes
 group  1  ███████▌              half of the groups finish within 21 min (step 1 median 1,278 s)…
 group  2  █████████▌
   …       ██████▌
 group 32  ████████████████████████▌  ◄── slowest group (step 1: 3,575 s)
           └────── batch time ─────┘
 a group ends with its slowest of 16 rollouts; a batch ends with its slowest of 32 groups
```

On each turn, the model emits a `<think>` reasoning block followed by a tool call (such as `grep`, file edit, or `pytest`), the Apptainer sandbox executes that command and appends its terminal output to the conversation, and the loop repeats until the agent finishes, where `git diff` is extracted and graded in a clean evaluation container against `FAIL_TO_PASS` and `PASS_TO_PASS` tests (`reward = 1` if all pass, else `0`).

---

## Rate-Matching Methodology

To size and balance disaggregated Prefill/Decode (PD) serving for RL rollouts without running an expensive brute-force sweep over `N_configs × N_ratios × N_concurrency`, we borrow the core ideas of **Speed-of-Light (SOL) rate matching** from TensorRT LLM's disaggregated serving benchmark methodology.

### Classical Rate Matching: Procedure, Formulation, and Goal

In disaggregated serving, Context (CTX / prefill) and Generation (GEN / decode) run on separate GPU pools, and the **final goal of rate matching is to determine the optimal Context-to-Generation (`P:D`) server ratio** (`N_ctx : N_gen`) for a given GPU budget and latency target. Instead of testing every `P:D` ratio end-to-end, classical rate matching proceeds in three steps:

1. **Benchmark CTX and GEN independently:**
   - *Context-only (`OSL = 1`):* Sweep parallelism and batching knobs (`TP/DEP`, `max_batch_size`, `max_num_tokens`, MoE backend) to select the configuration that meets the TTFT target while maximizing per-instance context request rate `R_ctx` (req/s).
   - *Generation-only:* Sweep parallelism and per-GPU batch sizes, measuring average inter-token latency (`ITL`, or TPOT) to obtain per-instance output token throughput `T_gen = C / ITL` (tokens/s) and request completion rate `R_gen = T_gen / OSL` (req/s) for average output length `OSL`.
2. **Match production and consumption rates analytically:** Because end-to-end request throughput is bottlenecked by the slower stage, steady-state balance requires total context production rate to equal total generation consumption rate:

   $$
   R_{\text{system}} = \min\!\left(N_{\text{ctx}} \cdot R_{\text{ctx}},\; N_{\text{gen}} \cdot R_{\text{gen}}\right), \qquad N_{\text{ctx}} \cdot R_{\text{ctx}} = N_{\text{gen}} \cdot R_{\text{gen}} \;\Longrightarrow\; \frac{N_{\text{ctx}}}{N_{\text{gen}}} = \frac{R_{\text{gen}}}{R_{\text{ctx}}}
   $$

   Substituting this matched ratio yields the system's output token throughput per GPU at each interactivity operating point (`1 / ITL`)[^tps-vars]:

   $$
   \text{Output TPS/GPU} = \frac{N_{\text{gen}} \cdot T_{\text{gen}}}{N_{\text{ctx}} \cdot g_{\text{ctx}} + N_{\text{gen}} \cdot g_{\text{gen}}} = \frac{T_{\text{gen}}}{g_{\text{ctx}} \cdot (R_{\text{gen}} / R_{\text{ctx}}) + g_{\text{gen}}}
   $$

3. **Select a deployable integer `P:D` ratio:** Each frontier point's continuous `N_ctx / N_gen` ratio is rounded to an integer `P:D` deployment within the hardware topology budget (`N_ctx × g_ctx + N_gen × g_gen ≤ G_total`, typically rounding `N_ctx` up so arrival bursts do not bottleneck TTFT), and only those frontier candidates are validated end-to-end.

### Static Pareto Sweeps vs. Dynamic Concurrency in SWE RL

In standard online-serving benchmarks, rate matching is evaluated across a discrete grid of **fixed concurrencies**—such as `1, 4, 8, 16, ..., 1024`—under stationary `(ISL, OSL)` request streams. Low concurrencies map out the low-latency, high-interactivity (`tok/s/user`) end of the Pareto frontier, while high concurrencies map out the maximum throughput-per-GPU (`tok/s/GPU`) end, showcasing peak capability on a target GPU architecture.

In our agentic SWE RL workload, however, **concurrency is never fixed**. Figure 1 plots the measured in-flight conversations across pipeline stages during one step of a `1P2D` GB200 run (`1×DEP32` prefill + `2×DEP16` decode):

<div align="center">
<figure>
  <img src="../../media/nemotron_ultrav3_1p2d_inflight_concurrency.jpg" alt="Stacked timeline of in-flight conversations across decode, prefill, queueing, and routing stages over 3,024 seconds of Step 1 in a 1P2D SWE RL rollout on GB200." width="900">
</figure>
</div>
<p align="center"><em>Figure 1: Dynamic in-flight concurrency over the timeline of Step 1 in a 1P2D SWE RL rollout (`1×DEP32` prefill + `2×DEP16` decode, 512 trajectories).</em></p>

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

Figures 2 and 3 show these power-of-two distributions for the `1×DEP32` prefill engine and for one `DEP16` decode engine across a 5-step `1P2D` run:

<div align="center">
<figure>
  <img src="../../media/nemotron_ultrav3_1p2d_prefill_concurrency_dist.jpg" alt="Work share and time share by power-of-two concurrency bin on the 1xDEP32 prefill engine across Steps 1-2, Step 3, Step 4, and Step 5." width="900">
</figure>
</div>
<p align="center"><em>Figure 2: Distribution by concurrency on the prefill engine (`1×DEP32`). Steady-state work concentrates in `C = 32` (`37–48%`) and `C = 64` (`17–24%`)—shifting to `C = 64` (`40%`) during `Steps 1–2`—while `30–39%` of steady-state wall-clock seconds sit at `≤ 1` call in flight.</em></p>

<div align="center">
<figure>
  <img src="../../media/nemotron_ultrav3_1p2d_decode_concurrency_dist.jpg" alt="Work share and time share by power-of-two concurrency bin on one DEP16 decode engine across Steps 1-2, Step 3, Step 4, and Step 5." width="900">
</figure>
</div>
<p align="center"><em>Figure 3: Distribution by concurrency on one decode engine (`DEP16`). Steady-state token generation concentrates in `C = 128` (`28–35%`) and `C = 256` (`40–51%`), shifting up to `C = 256–512` (`37%` each) during the `Steps 1–2` dual-batch overlap, while wall-clock time spreads across the `C = 4–64` tail.</em></p>

Next, zooming into each engine's busiest power-of-two bins at fine bucket resolution (`2`-call buckets on prefill, `4`-call buckets on decode) pinpoints the narrowest contiguous concurrency band carrying **half of all steady-state work (`Steps 3–5`)**:

<div align="center">
<figure>
  <img src="../../media/nemotron_ultrav3_1p2d_prefill_busiest_bins.jpg" alt="Fine-grained 2-call bucket work share across the C=32 and C=64 bins on the 1xDEP32 prefill engine, highlighting the 19-47 steady-state band and 64-90 startup band." width="900">
</figure>
</div>
<p align="center"><em>Figure 4: Busiest concurrency bins on the prefill engine (`1×DEP32`). Half (`50%`) of all steady-state prefill work falls inside **`19–47` calls in flight** (grey band across `C = 32` and `C = 64`), while the `Steps 1–2` dual-batch startup concentrates `28%` of its work in **`64–90` calls in flight** (blue band).</em></p>

<div align="center">
<figure>
  <img src="../../media/nemotron_ultrav3_1p2d_decode_busiest_bins.jpg" alt="Fine-grained 4-call bucket work share across the C=128 and C=256 bins on one DEP16 decode engine, highlighting the 170-222 steady-state band." width="900">
</figure>
</div>
<p align="center"><em>Figure 5: Busiest concurrency bins on one decode engine (`DEP16`). Half (`50%`) of all steady-state decode work falls inside **`170–222` calls in flight** straddling the boundary between `C = 128` and `C = 256`.</em></p>

From these fine-grained distributions, we sample the concurrency sweep points directly from the buckets where real rollout work concentrates:

- **Context-only (`ctx-only`) concurrency sweep points (from Figure 4):**
  `12, 14, 16, 18, 20, 22, 26, 30, 34, 38, 42, 46, 64, 68, 72, 76, 80, 84, 88`
- **Generation-only (`gen-only`) concurrency sweep points per decode engine (from Figure 5):**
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
<p align="center"><em>Figure 6: Distribution of uncached prompt tokens actually computed per context request (`ctx_computed_tokens`, `n = 189,950`).</em></p>

<div align="center">
<figure>
  <img src="../../media/nemotron_ultrav3_1p2d_transferred_kv_tokens.jpg" alt="Distribution of transferred attention KV tokens per request across 189,950 requests in Steps 1-5, showing 91.2% cumulative probability at or below 8k tokens." width="860">
</figure>
</div>
<p align="center"><em>Figure 7: Distribution of attention KV tokens transferred from prefill to decode per request (`prompt_tokens − cached_on_GEN`, `n = 189,950`), where `91.2%` of requests transfer `≤ 8k` tokens.</em></p>

Two workload targets follow directly from these measurements:

- **Effective uncached `new ISL = 553` and `OSL = 120`:** After Turn 1's initial prompt is cached, prefix-cache hit rates stay around **`98%`** on the prefill engine (`41,709` cached tokens on average) and **`87%–94%`** on the decode engine (`38,815` cached tokens on average)—a hallmark of multi-turn agentic RL workloads. As a result, the new input tokens that prefill actually needs to compute average **`553` tokens** across steps (`p50 = 548` pooled across all `189,950` requests in Figure 6, with `93.9%` under `2k`), while the generated output length per turn averages **`120` tokens**.
- **Caveat — Turn-1 uncached cold start (`~6.1k` input tokens):** On the very first turn of each rollout, no prefix tokens exist in the KV cache yet, so the prefill engine must compute the full initial system/tool prompt and problem statement—roughly **`6.1k` tokens** on average—before subsequent turns settle into the `~98%`-cached `new ISL = 553` regime.
- **Per-request KV transfer stays mostly under `8k` tokens (`91%` cumulative probability):** Because conversation-affinity routing keeps most prior turns resident in the target decode engine's KV cache, Figure 7 shows that **`91.2%`** of all `189,950` requests transfer **`≤ 8k` attention KV tokens** over NIXL (`p50 = 985` tokens).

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

[^tps-vars]: In the `Output TPS/GPU` formula, `N_ctx` and `N_gen` are the numbers of Context (prefill) and Generation (decode) server instances deployed (e.g., `N_ctx = 1, N_gen = 2` in `1P2D`); `T_gen = C / ITL` is the output token throughput (`tokens/s`) of **one** Generation server instance from the `gen-only` sweep (so `N_gen · T_gen` is total system output `tokens/s`); and `g_ctx` and `g_gen` are the GPUs per Context and Generation server instance (`TP × PP` or `DEP` world size, e.g., `g_ctx = 32` for `DEP32` and `g_gen = 16` for `DEP16`, giving `N_ctx · g_ctx + N_gen · g_gen = 64` total GPUs). Dividing numerator and denominator by `N_gen` cancels the instance count and substitutes `N_ctx / N_gen = R_gen / R_ctx`.
