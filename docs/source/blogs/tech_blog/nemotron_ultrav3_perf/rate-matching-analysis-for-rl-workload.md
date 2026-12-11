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

Two consequences make RL SWE inference optimization fundamentally different from standard throughput benchmarking:

1. **LLM inference is ~90% of rollout wall time:** Across 2,560 rollouts, the median agent loop takes `736 s`, of which **`660 s` (90%)** is spent inside LLM calls versus only `28 s` in sandbox command execution (`24 s` container spin-up and `14 s` final evaluation). Speeding up prefill and decode directly compresses rollout duration almost one-for-one.
2. **Batch completion is gated by the slowest straggler:** A GRPO group of 16 rollouts completes only when its *slowest* attempt finishes, and a 32-group batch completes only when its *slowest* group finishes (`3,575 s` vs. a `1,278 s` group median in Step 1). Sizing and rate-matching prefill and decode engines must therefore account not only for average token rates, but also for multi-turn concurrency waves, KV-cache capacity, and long-horizon tail trajectories.
