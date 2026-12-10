## Speed-of-Light Methodology for Dynamic RL Workloads

Before choosing a parallelism layout or prioritizing kernel optimizations, we need a principled analytical framework that answers three questions: **what is the hardware Speed-of-Light (SOL) lower bound, where is the real execution losing time relative to that bound, and which optimization direction actually moves end-to-end RL rollout time?**

In standard online serving, SOL analysis is typically performed at a fixed target concurrency $C$ derived from an SLA, producing a single-point roofline and a static TPOT–throughput Pareto curve. For agentic RL rollouts, however, **fixed-concurrency SOL analysis is structurally the wrong lens**. In this section, we lay out the methodology we use to extend SOL analysis to dynamic-concurrency RL workloads—covering why dynamic modeling is necessary, how we project SOL across dynamic concurrency to guide topology selection, what emerges when reconciling SOL against real `nsys` traces, and how those diagnostics translate directly into an optimization roadmap.

---

### Why RL Requires Dynamic-Concurrency SOL Analysis

Consider our target multi-turn SWE-bench GRPO workload (with disaggregated prefill/decode serving on the rollout side):

- **Global batch size (**`GBS = 512`**)**: each training step consumes `32 prompts × 16 generations/prompt = 512` completed trajectories.
- **Asynchronous rollout with** `age = 1` **(**`max_staleness_versions = 1`**)**: generation is gated to stay at most one batch ahead of training (`max_inflight_prompts = 64`), setting an upper bound on in-flight trajectories of:
  $$
  C_{\max} = (\text{age} + 1) \times \text{GBS} = 2 \times 512 = 1024\text{ trajectories}
  $$
- **Serial multi-turn execution**: each trajectory executes dozens—and up to over a hundred—sequential turns of `Prefill → Decode → Tool/Sandbox Execution → Next Turn`, with context length growing across turns to tens of thousands of tokens.

This `GBS = 512, age = 1` setup has two immediate consequences for performance analysis. First, maximum concurrency is not an arbitrary serving knob—raising $C_{\max}$ requires increasing either `GBS` or `age` (making training more off-policy). Second, **active engine concurrency is never constant**: it surges toward `1024` during startup or batch overlap, peaks around `500–700` in steady state (as agents spend part of each turn in tool sandboxes and the dispatch gate only releases the next 32 prompt groups after a training step completes), and then decays into a long tail of `1–5` active requests per rank while waiting on the slowest straggler trajectories.

Empirical decode concurrency traces illustrate how skewed this dynamic regime is:

| Per-Engine Concurrency Bucket | Wall-Clock Time Share | Output Token Share (Work Share) |
| ----------------------------: | --------------------: | ------------------------------: |
| 8                             | **27%**               | **2%**                          |
| 16                            | 9%                    | 2%                              |
| 32                            | 12%                   | 5%                              |
| 64                            | 14%                   | 10%                             |
| 128                           | 16%                   | 23%                             |
| 256                           | 18%                   | 42%                             |
| 512                           | 4%                    | 15%                             |

Nearly **27% of wall-clock time** is spent at $\le 8$ requests per engine producing just **2% of tokens**, whereas $\ge 256$ takes **22% of wall time** while generating **57% of tokens**. Because each multi-turn trajectory is strictly serial, it benefits from lower latency (TPOT), not higher aggregate throughput: burst-phase latency taxes the early turns of long trajectories, while tail-phase latency governs how quickly stragglers finish. Evaluating a system at a single fixed concurrency inevitably blinds you to half of the problem.

---

### Step 1: Build a Parameterized, Honest Single-Point SOL Model

Dynamic analysis still starts with an accurate single-step model for any `(concurrency, sequence_length)` point. We construct separate per-kernel tables for Prefill (CTX) and Decode (GEN) using a three-term roofline:

$$
\text{SOL}_{\text{kernel}} = \max\!\left(\frac{\text{FLOPs}}{P_{\text{compute}}},\; \frac{\text{Bytes}_{\text{HBM}}}{B_{\text{HBM}}},\; \frac{\text{Bytes}_{\text{NVLink}}}{B_{\text{NVLink}}}\right) \times \text{calls/step}
$$

(When dissecting micro-op ceilings at very small batches, this can be refined with measured launch latency $\alpha_{\text{launch}}$ and an SM-occupancy factor $u_c = \min(1, P/\text{SMs})$ on the compute term.)

Three modeling rules keep the baseline trustworthy:

1. **Count only real requests and real tokens.** Never fold engineering compromises—CUDA Graph padding rows, extra MoE weight reads from chunking a layer under `max_num_tokens`, or dynamic host/runtime overhead—into the SOL denominator. Those overheads must remain visible as part of the `Measured - SOL` gap.
2. **Respect physical hardware and operator semantics.** Use datasheet compute peaks, HBM bandwidth, and **unidirectional** interconnect bandwidth (half of the bidirectional figure). For MoE layers, compute weight traffic from the number of **actually activated experts**, not a single dense $KN$ matrix; for A2A communication, account for remote routing and dispatch deduplication.
3. **Parameterize every formula.** Isolate all hardware specs, model `config.json` dimensions, and workload shapes in an editable `Inputs` section so sweeping concurrency or sequence length updates the entire model automatically.

---

### Step 2: Project SOL Across GPU Budgets, Topologies, and Dynamic RL Concurrency

With a parameterized SOL model in hand, we sweep a three-dimensional space: **decode GPU budget $G$**, **parallelism topology** (e.g., `DEP32`, `DEP16`, `TEP8`), and **concurrency $C \in [1, C_{\max}]$**. At any GPU budget $G$, a topology of size $g_{\text{engine}}$ deploys $k = G / g_{\text{engine}}$ engines, splitting total load to $C / k$ requests per engine subject to a hard **HBM capacity check** (`HBM − Weights − Reserve` vs. `KV Cache + recurrent/Mamba state`).

Two physical laws govern how each topology behaves across this space:

1. **Per-engine KV/state capacity ceiling at peak bursts**: each topology has a hard per-engine concurrency limit before HBM overflows (in our workload, roughly `128/engine` for `TEP8`, `512/engine` for `DEP16`, and `1024/engine` for `DEP32`). A cluster of $k$ engines can therefore absorb $k \times C_{\text{mem\_max}}$ in-flight requests—meaning `TEP8` overflows a `1024`-request burst at `G = 32` (`4 × 128 = 512`), but eliminates overflow once scaled to `G = 64` (`8 × 128 = 1024`). Note that host-tier caching improves prefix reuse across turns, but **cannot raise the in-flight GPU concurrency ceiling**.
2. **Low-concurrency weight-read floor**: `DEP` replicates dense weights on every GPU, locking decode TPOT to an ~8–11 ms HBM weight-read floor no matter how low $C / k$ drops. `TEP8` shards dense weights across 8 GPUs, so adding more `TEP8` engines lowers per-engine load $C / k$ and drives TPOT down nearly linearly (e.g., `23.6 ms` at `128/engine` → `10.3 ms` at `16/engine` → `6.6 ms` at `8/engine`).

Taking one cross-section at the minimal common GPU budget (`G = 32`, the least common multiple of `DEP32`, `DEP16`, and `TEP8`) makes this high-vs.-low concurrency crossover concrete:

| Total Concurrency $C$ (`G = 32`) | `1×DEP32` ($C$ / engine) | `2×DEP16` ($C/2$ / engine) | `4×TEP8` ($C/4$ / engine) |
| -------------------------------: | -----------------------: | -------------------------: | ------------------------: |
| 1024                             | **17.9 ms**              | 21.8 ms                    | **OOM (KV overflow)**     |
| 512                              | **15.1 ms**              | 19.0 ms                    | 23.6 ms                   |
| 256                              | **13.6 ms**              | 17.6 ms                    | 19.6 ms                   |
| 128                              | **12.9 ms**              | 16.5 ms                    | 15.1 ms                   |
| 64                               | 12.4 ms                  | 14.6 ms                    | **10.3 ms**               |
| 32                               | 11.4 ms                  | 12.5 ms                    | **6.6 ms**                |

To determine which configuration wins at **each GPU budget $G$** under real dynamic RL load, we project $\text{TPOT}_{\text{cfg}}(C_i / k)$ onto the empirical per-second trace $(C_i, w_i)$ using **two distinct weightings**—because they optimize two different objectives:

- **Work Share (token-weighted) → Average per-request / per-turn latency**
  $$
  \bar{L} = \frac{1}{N}\sum_{r=1}^{N}\sum_{t \in r}\text{TPOT}(C_t) \propto \frac{\sum_i w_i \cdot \text{TPOT}(C_i / k)}{\sum_i w_i}
  $$

  A step at $C=512$ advances 512 requests at once, carrying $64\times$ the weight of a step at $C=8$.
- **Time Share (step / wall-clock weighted) → Approximate rollout step wall time**
  $$
  T_{\text{wall}} \propto \sum_i \frac{w_i}{C_i} \cdot \text{TPOT}(C_i / k)
  $$

  Every decode step advances wall-clock time once regardless of $C$, giving full weight to the low-concurrency tail that gates step completion.

Sweeping the decode GPU budget from `16` to `128` GPUs under both lenses shows how the winning configuration shifts with cluster scale (normalized to 32-GPU `2×DEP16 = 1.00`):

| Decode GPUs ($G$) | Candidate Configs              | Work Share (Avg. Request Latency)         | Time Share (Rollout Wall Time)                                               |
| ----------------: | ------------------------------ | ----------------------------------------- | ---------------------------------------------------------------------------- |
| 16                | `1×DEP16` vs. `2×TEP8`         | `1×DEP16` only feasible at peak bursts    | `1×DEP16` (1.12); `2×TEP8` (1.05) overflows 67%                              |
| 32                | `1×DEP32` vs. `2×DEP16` / `4×TEP8` | `1×DEP32` **(0.79)** vs. `4×TEP8` (1.10)  | `4×TEP8` (0.80) vs. `1×DEP32` (0.86), but `4×TEP8` overflows 61% on overlap  |
| 64                | `2×DEP32` vs. `8×TEP8`         | `2×DEP32` **(0.74)** vs. `8×TEP8` (0.86)  | `8×TEP8` **(0.59)** vs. `2×DEP32` (0.80), zero overflow                      |
| 96                | `3×DEP32` vs. `12×TEP8`        | `3×DEP32` **(0.71)** vs. `12×TEP8` (0.72) | `12×TEP8` **(0.49)** vs. `3×DEP32` (0.77)                                    |
| 128               | `4×DEP32` vs. `16×TEP8`        | `16×TEP8` **(0.62)** vs. `4×DEP32` (0.70) | `16×TEP8` **(0.43)** vs. `4×DEP32` (0.75)                                    |

Scaling $G$ makes the structural trade-off unmistakable: **adding GPUs to `DEP` hits diminishing returns immediately** (`1×DEP32 → 4×DEP32` barely moves relative latency from `0.79 → 0.70` on Work Share and `0.86 → 0.75` on Time Share) because every engine stays pinned to its dense weight-read floor. By contrast, once `G ≥ 64` gives `TEP8` enough aggregate HBM to absorb `1024`-request bursts, scaling out `TEP8` steadily crushes the low-concurrency tail—flipping Time Share at 64 GPUs and overtaking both metrics by 128 GPUs.

Finally, we apply two reality checks to this multi-GPU projection:

1. **Fixed-overhead sensitivity ($+\delta$):** re-evaluate each `(G, topology)` row with `+5 ms` and `+10 ms` of realistic runtime overhead on top of pure SOL (later calibrated against real traces in Step 3) so narrow theoretical wins that vanish in practice are filtered out early.
2. **Critical-path straggler & Prefill capacity checks:** remember that Time Share still approximates the slowest trajectory (whose total time also includes non-GPU tool/sandbox latency and whose burst acceleration shifts when the tail begins), and size **Prefill separately**—where heavy multi-turn prefix reuse makes **prefix-cache conversation capacity** (where a shared DEP pool caches ~$3.5\times$ more conversations per GPU than `TEP8`) and scheduling/KV-transfer overhead far more decisive than compute SOL.

---

### Step 3: Reconcile SOL Against Real `nsys` Traces — What the Mapping Reveals

Once the dynamic sweep narrows down the target topology and identifies which concurrency regimes dominate (burst vs. tail), we capture targeted per-iteration `nsys` traces alongside runtime iteration logs, align each trace to its exact real shape (`num_scheduled_requests` rather than padded `num_generation_tokens`, actual KV length, and per-layer sums across MoE chunks before taking cross-layer p50), and join `Measured` timings against `SOL`.

This SOL-to-`nsys` mapping systematically exposes **four classes of findings** that raw profiling alone often misdiagnoses:

1. **GPU vs. Host Bottleneck Separation — and Looking Beyond** `p50` **to** `p95`

   Comparing `GPU Forward` time against `Step Cadence` (start-to-start iteration interval) quantifies how much host time is exposed on the critical path. Crucially, because a dynamic RL workload involves intermittent request arrivals, new-request KV-cache setup, and sporadic worker stalls, **inspecting** `p50` **alone often masks real issues**: decode server host overhead may look invisible at the median when most iterations are steady GPU-bound steps, yet jump out immediately at `p95` **/** `p99`. Tracking tail percentiles (`p95`) alongside the aggregate exposed host share (`(Cadence − GPU Forward) / Cadence`) lets us both *surface* intermittent host/scheduling stalls that `p50` hides and *size* their true cumulative impact before deciding whether effort belongs on the host or the GPU.
2. **Overlap and PDL Spin-Wait Artifacts**

   Recording `Kernel Sum`, `Kernel Union`, and `GPU Span` side by side catches misleading kernel timings. Even on a single CUDA stream, Programmatic Dependent Launch (PDL) launches dependent kernels early and spins inside `cudaGridDependencySynchronize`, causing `Kernel Sum` to substantially exceed `GPU Span`. Without checking `Kernel Sum` vs. `GPU Span`, waiting kernels look artificially expensive and attract wasted optimization effort.
3. **Cross-Rank Synchronization vs. Local Compute Slowness**

   Under DEP/EP, All-to-All and pre-A2A preparation kernels absorb cross-rank barrier waiting. When a measured A2A or prep kernel sits far below NVLink/HBM SOL on one rank, comparing across ranks distinguishes true communication inefficiency from DP load imbalance or single-rank stalls forcing all peers to wait.
4. **Actionable Kernel Gaps and Non-Additive Headroom**

   Computing `Current SOL % = SOL / Measured` and `Gap = Measured - SOL` per row cleanly separates operators already near hardware limits from genuine inefficiencies—such as low-M dense GEMMs missing split-K, CUDA Graph padding activating unused experts at low batch sizes, MoE chunking repeatedly reloading weights, or un-fused small glue kernels. Grouping rows into **Optimization Areas** with dependency-adjusted **OAT (One-At-a-Time) headroom** reveals the true theoretical ceiling of each direction—while enforcing the discipline that OAT upper bounds are **not linearly additive**.

---

### Step 4: Turning SOL Diagnostics into an Optimization Roadmap

The payoff of this methodology is a concrete decision framework for **what to optimize next**, ranked by `Headroom / Engineering Cost` across three layers:

1. **Topology & Serving Architecture First (Structural Gaps)**

   When the dynamic sweep + memory check shows a structural mismatch, no kernel tuning can overcome physics. For example, scaling out DEP hits a hard dense-weight-read floor in the tail, while `TEP8` needs enough GPUs to avoid burst-phase KV overflow; meanwhile, Prefill favors DEP for shared prefix-cache capacity. Fixing the P/D topology and engine sizing captures the largest step-function gains first.
2. **High-Headroom GPU Kernel & Execution Gaps (When** `GPU / Cadence ≈ 1`**)**

   Use the trace-aligned SOL breakdown to separate **burst-phase** vs. **tail-phase** GPU work:
   - *Tail-phase / low-concurrency TPOT*: target dense GEMM low-M efficiency (e.g., split-K), full CUDA Graph batch coverage (eliminating padding waste), and memory-bound decode kernels (MoE weight reads, attention/Mamba state updates).
   - *Burst-phase / high-concurrency TPOT*: target MoE routing + A2A efficiency, reducing MoE chunking overhead, and mitigating DP rank imbalance so straggler ranks do not stall 31 peers at every A2A barrier.
   - *Reject low-ceiling traps early*: if a kernel's per-step SOL headroom is only a fraction of a millisecond, do not fuse it onto a cross-rank synchronization critical path where minor register or lookup overhead amplifies across ranks.
3. **Host Overhead & RL System Levers (When Latency Hits Physical Floors)**

   Only invest in host-side optimizations (such as moving KV-cache setup off the executor thread or fixing worker GC) in proportion to actual exposed host time measured by `GPU / Cadence`. Once low-concurrency GPU TPOT approaches its HBM floor, the highest-leverage reduction in rollout wall time shifts from kernels to the RL system itself—increasing overlap or addressing stragglers directly (via routing/load balance, staleness window tuning, or tail truncation) rather than sacrificing burst capacity for the final 2% of tokens.

Validation follows the same layered structure: kernel-level gains are isolated first with matched-build micro-benchmarks and `ncu` (Nsight Compute) to verify hardware efficiency, while system-level optimizations—and the net impact under dynamic concurrency—are measured via multi-step rollout-only runs (ideally interleaved A/B on the same allocation to control for step-to-step variance). Feeding the updated `nsys` traces back into the SOL table closes the loop, turning RL performance engineering into an iterative, physics-grounded process.
