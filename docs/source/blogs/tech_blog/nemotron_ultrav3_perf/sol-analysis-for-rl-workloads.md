## Speed-of-Light Methodology for Dynamic RL Workloads

Before choosing a parallelism layout or prioritizing kernel optimizations, we need a principled analytical framework that answers three questions: **what is the hardware Speed-of-Light (SOL) lower bound, where is the real execution losing time relative to that bound, and which optimization direction actually moves end-to-end RL rollout time?**

In standard online serving, SOL analysis is typically performed at a fixed target concurrency $C$ derived from an SLA, producing a single-point roofline and a static TPOT–throughput Pareto curve. For agentic RL rollouts, however, **fixed-concurrency SOL analysis is structurally the wrong lens**. In this section, we lay out the methodology we use to extend SOL analysis to dynamic-concurrency RL workloads—covering why dynamic modeling is necessary, how we project SOL across dynamic concurrency to guide topology selection, what emerges when reconciling SOL against real `nsys` traces, and how those diagnostics translate directly into an optimization roadmap.

---

### Why RL Requires Dynamic-Concurrency SOL Analysis

Consider our target multi-turn SWE-bench GRPO workload (with disaggregated prefill/decode serving on the rollout side):

- **Global batch size (**`GBS = 512`**)**: each training step consumes `32 prompts × 16 generations/prompt = 512` completed trajectories.
- **Asynchronous rollout with** `age = 1` **(**`max_staleness_versions = 1`**)**: generation is gated to stay at most one batch ahead of training (`max_inflight_prompts = 64`), capping the in-flight trajectory pool at `C_max = (age + 1) × GBS = 1,024` trajectories.
- **Serial multi-turn execution**: each trajectory executes dozens—and up to over a hundred—sequential turns of `Prefill → Decode → Tool/Sandbox Execution → Next Turn`, with context length growing across turns to tens of thousands of tokens.

$$
C_{\max} = (\text{age} + 1) \times \text{GBS} = 2 \times 512 = 1024\text{ trajectories}
$$

This `GBS = 512, age = 1` setup has two immediate consequences for performance analysis. First, maximum concurrency is not an arbitrary serving knob—raising `C_max` requires increasing either `GBS` or `age` (making training more off-policy). Second, **active engine concurrency is never constant**: it surges toward `1024` during startup or batch overlap, peaks around `500–700` in steady state (as agents spend part of each turn in tool sandboxes and the dispatch gate only releases the next 32 prompt groups after a training step completes), and then decays into a long tail of `1–5` active requests per rank while waiting on the slowest straggler trajectories.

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

(When dissecting micro-op ceilings at very small batches, this can be refined with a measured launch latency `alpha_launch` and an SM-occupancy factor `u_c = min(1, P / SMs)` on the compute term.)

Three modeling rules keep the baseline trustworthy:

1. **Count only real requests and real tokens.** Never fold engineering compromises—CUDA Graph padding rows, extra MoE weight reads from chunking a layer under `max_num_tokens`, or dynamic host/runtime overhead—into the SOL denominator. Those overheads must remain visible as part of the `Measured - SOL` gap.
2. **Respect physical hardware and operator semantics.** Use datasheet compute peaks, HBM bandwidth, and **unidirectional** interconnect bandwidth (half of the bidirectional figure). For MoE layers, compute weight traffic from the number of **actually activated experts**, not a single dense $KN$ matrix; for A2A communication, account for remote routing and dispatch deduplication.
3. **Parameterize every formula.** Isolate all hardware specs, model `config.json` dimensions, and workload shapes in an editable `Inputs` section so sweeping concurrency or sequence length updates the entire model automatically.

---

### Step 2: Project SOL Across GPU Budgets, Topologies, and Dynamic RL Concurrency

With a parameterized SOL model in hand, we sweep a three-dimensional space: **decode GPU budget** ($G$), **parallelism topology** (e.g., `DEP32`, `DEP16`, `TEP8`), and **concurrency** (`C` from `1` to `C_max`). At any GPU budget $G$, a topology of size `g_engine` deploys `k = G / g_engine` engines, splitting total load to $C / k$ requests per engine subject to a hard **HBM capacity check** (`HBM − Weights − Reserve` vs. `KV Cache + recurrent/Mamba state`).

Two hardware constraints determine how each topology scales across GPU counts and concurrency:

1. **Per-engine KV/state capacity ceiling at peak bursts**: each topology has a hard per-engine concurrency limit before HBM overflows (in our workload, roughly `128/engine` for `TEP8`, `512/engine` for `DEP16`, and `1024/engine` for `DEP32`). A cluster of $k$ engines can therefore absorb `k × C_mem_max` in-flight requests—meaning `TEP8` overflows a `1024`-request burst at `G = 32` (`4 × 128 = 512`), but eliminates overflow once scaled to `G = 64` (`8 × 128 = 1024`). Note that host-tier caching improves prefix reuse across turns, but **cannot raise the in-flight GPU concurrency ceiling**.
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

To determine which configuration wins at **each GPU budget** ($G$) under real dynamic RL load, we project `TPOT_cfg(C_i / k)` onto the empirical per-second trace `(C_i, w_i)` using **two distinct weightings**—because they optimize two different objectives:

**Work Share (token-weighted) → Average per-request / per-turn latency**

$$
\bar{L} = \frac{1}{N}\sum_{r=1}^{N}\sum_{t \in r}\text{TPOT}(C_{t}) \propto \frac{\sum_{i} w_{i} \cdot \text{TPOT}(C_{i} / k)}{\sum_{i} w_{i}}
$$

A step at $C=512$ advances 512 requests at once, carrying $64\times$ the weight of a step at $C=8$.

**Time Share (active-second weighted) → Tracks rollout step wall time**

$$
\bar{T}_{\text{time}} = \frac{1}{S}\sum_{i=1}^{S} \text{TPOT}(C_{i} / k)
$$

Every active second carries weight 1 regardless of $C$, giving full weight to the low-concurrency tail where each step advances wall-clock time just as much as a high-concurrency step.

Sweeping the decode GPU budget from `16` to `128` GPUs—with each decode layout on its own row and total decode GPUs in the first column—shows how the winning configuration shifts across both Steady (steps 3–5, single batch in flight) and Burst (steps 1–2, two overlapping batches peaking near `1,000` requests) regimes (values are mean SOL TPOT in `ms` with relative ratio vs. 32-GPU `2×DEP16 = 1.00` in parentheses; `-` indicates HBM OOM where per-engine concurrency exceeds the memory-check limit):

| Decode GPUs | Decode Layout | Work Share Steady (ms / rel) | Work Share Burst (ms / rel) | Time Share Steady (ms / rel) | Time Share Burst (ms / rel) |
| ----------: | ------------- | ---------------------------: | --------------------------: | ---------------------------: | --------------------------: |
| 16          | `2×TEP8`      | `-`                          | `-`                         | `-`                          | `-`                         |
| 16          | `1×DEP16`     | 19.4 (1.11)                  | `-`                         | 16.2 (1.12)                  | `-`                         |
| 32          | `4×TEP8`      | 19.1 (1.10)                  | `-`                         | **12.2 (0.84)**              | `-`                         |
| 32          | `2×DEP16`     | 17.5 (1.00)                  | 19.3 (1.00)                 | 14.5 (1.00)                  | 17.4 (1.00)                 |
| 32          | `1×DEP32`     | **13.8 (0.79)**              | **15.4 (0.80)**             | **12.2 (0.84)**              | **14.1 (0.81)**             |
| 48          | `6×TEP8`      | 16.8 (0.96)                  | `-`                         | **10.4 (0.72)**              | `-`                         |
| 48          | `3×DEP16`     | **16.6 (0.95)**              | **18.0 (0.94)**             | 13.6 (0.94)                  | **16.3 (0.94)**             |
| 64          | `8×TEP8`      | 15.0 (0.86)                  | 18.8 (0.97)                 | **9.1 (0.63)**               | 14.2 (0.81)                 |
| 64          | `4×DEP16`     | 16.1 (0.92)                  | 17.4 (0.90)                 | 13.1 (0.91)                  | 15.6 (0.90)                 |
| 64          | `2×DEP32`     | **12.8 (0.74)**              | **13.8 (0.71)**             | 11.3 (0.78)                  | **12.8 (0.74)**             |
| 96          | `12×TEP8`     | 12.6 (0.72)                  | 16.4 (0.85)                 | **7.6 (0.52)**               | **12.0 (0.69)**             |
| 96          | `6×DEP16`     | 15.2 (0.87)                  | 16.5 (0.86)                 | 12.3 (0.85)                  | 14.7 (0.84)                 |
| 96          | `3×DEP32`     | **12.4 (0.71)**              | **13.1 (0.68)**             | 10.9 (0.76)                  | 12.3 (0.70)                 |
| 128         | `16×TEP8`     | **10.9 (0.62)**              | 14.6 (0.76)                 | **6.5 (0.45)**               | **10.5 (0.60)**             |
| 128         | `8×DEP16`     | 14.5 (0.83)                  | 15.9 (0.83)                 | 11.8 (0.82)                  | 14.0 (0.80)                 |
| 128         | `4×DEP32`     | 12.1 (0.70)                  | **12.8 (0.66)**             | 10.7 (0.74)                  | 11.9 (0.68)                 |

Scaling $G$ makes the structural trade-off unmistakable: **adding GPUs to `DEP` hits diminishing returns immediately** (`1×DEP32 → 4×DEP32` moves Steady Work Share only from `13.8 → 12.1 ms` [`0.79 → 0.70`] and Steady Time Share from `12.2 → 10.7 ms` [`0.84 → 0.74`]) because every engine stays pinned to its dense weight-read floor. By contrast, once `G ≥ 64` gives `TEP8` enough aggregate HBM to absorb `1024`-request bursts without OOM, scaling out `TEP8` steadily crushes the low-concurrency tail—flipping Steady Time Share at 64 GPUs (`9.1` vs. `11.3 ms`, `0.63` vs. `0.78`), overtaking Burst Time Share by 96 GPUs, and beating `DEP32` on both Steady Work Share and Time Share by 128 GPUs.

**What about scaling parallelism *vertically* instead of adding replicas (e.g., `1×DEP64` at 64 GPUs)?** Within a single 72-GPU GB200 NVL72 NVLink domain, `1×DEP64` is indeed feasible (splitting 512 routed experts down to 8 per GPU) and cuts routed-expert HBM traffic in half during high-concurrency bursts while increasing per-GPU KV headroom. However, it still cannot break the **same ~8–11 ms dense-weight floor** (Mamba2, attention, and shared-expert weights remain replicated on every GPU), leaves over half the ranks idle whenever tail concurrency drops below 64, and widens All-to-All synchronization and DP-imbalance exposure across 64 ranks. Beyond 72 GPUs (`G = 96` or `128`), scaling EP vertically would cross NVL72 domain boundaries onto InfiniBand, forcing horizontal replication anyway. Conversely, scaling TP vertically beyond `TEP8` (e.g., `TEP16`) further lowers the dense-weight floor at the cost of larger per-layer TP collectives and diminishing KV-capacity benefit once TP exceeds the model's KV-head count (only 2 KV heads here, already replicated on every rank).

Finally, we apply two reality checks to this multi-GPU projection:

1. **Fixed-overhead sensitivity** ($+\delta$): re-evaluate each `(G, topology)` row with `+5 ms` and `+10 ms` of realistic runtime overhead on top of pure SOL (later calibrated against real traces in Step 3) so narrow theoretical wins that vanish in practice are filtered out early.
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

---

### Validating the Methodology: Discovery-to-Impact Summary

To validate how each piece of this workflow performs in practice, the table below maps every major optimization we executed on our SWE-bench RL rollout back to **the exact diagnostic that surfaced it**, the root-cause fix, and the measured gain:

| Optimization Area | How the Methodology Surfaced the Issue | Root-Cause Fix | Measured Impact |
| --- | --- | --- | --- |
| **BF16 MoE post-dispatch autotuning** *(Topology & MoE)* | Step 2 SOL predicted `1×DEP32` should outperform `2×DEP16` by ~20%, yet switching to `DEP32` initially *regressed* rollout TPOT (`28.1 → 30.1 ms`). Step 3 SOL-to-`nsys` reconciliation showed `FC2` running at only `3–4 TB/s` (~half of HBM SOL): the autotuner profiled on per-rank `b` rows instead of post-dispatch `ep × b` rows, picking undersized tiles. | Autotune BF16 MoE tactics on post-dispatch row counts (`ep × b`) and refine high-batch buckets | Per-layer `FC1+FC2` **−30% to −52%** (`156–213 → 100–102 µs`); **−2.0 to −5.5 ms/step** (**−7% to −18%**); flipped `1×DEP32` from slower to decisively faster than `2×DEP16` |
| **Low-M dense GEMM** *(Tail GPU)* | Step 2 highlighted that `≤8 req/engine` consumes 27% of wall time; Step 3 `nsys` vs. SOL at `1–5 req/rank` showed dense GEMMs reaching only `5.2–6.6 TB/s` (`10.4 ms/step`). | Enable `TRTLLM_LOW_M_GEMM_BACKEND=auto` (CuTe-DSL / cuBLAS per-shape selection) on decode only | Dense GEMM bandwidth `5.2–6.6 → 6.5–7.6 TB/s`; **−0.6 to −1.0 ms/step** |
| **Small-M MoE router GEMM** *(Tail GPU)* | Step 3 per-kernel breakdown showed the `8192 → 512` router falling back to cuBLAS + split-K reduce (`4.6 µs/layer` × 48 layers) well below SOL. | Switch gate projection to `router_gemm_autotuned` | Router kernel `4.6 → 2.0 µs/layer`; **−0.5 to −0.65 ms/step** *(combined with Low-M GEMM: rollout TPOT `30.61 → 29.62 ms`, **−3.2%**)* |
| **CUDA Graph `1–32` + Mamba2 copy removal** *(Tail GPU)* | Step 1's "real requests only" SOL rule exposed CUDA Graph padding waste (`5 req/rank` padded to `8`: `22.3` vs. `20.8 ms`); `nsys` also flagged 3 redundant `.contiguous()` copies per Mamba2 decode layer. | Capture all batch sizes `1–32` and remove redundant `x/B/C` copies in Mamba2 decode | Mamba2 layer `32.8 → 23.0 µs` (`b=8`, **−0.55 ms/step**); padding eliminated *(combined rollout TPOT `29.62 → 28.53 ms`, **−3.7%**)* |
| **Slim GEN requests** *(Burst Host / `p95`–`p99`)* | Under `1×DEP32`, **tail percentiles**—hidden at `p50` (`0.79 s`)—caught a `p90 = 13.6 s` / `p99 = 23.1 s` CTX→GEN wait spike (`17.1%` of burst calls `>8 s`). `py-spy` traced it to the decode server's single HTTP thread saturating the Python GIL (`91%` busy, `~15 ms CPU/req`) parsing full message histories and 30k-int JSON arrays. | Enable `gen_strip_message_history` and `gen_tokids_ctxbytes` (compact binary prompt token IDs) | Decode server CPU **`15 → 4.6 ms/req`** (`91% → 62%` busy at `2.2×` req/s); burst CTX→GEN wait **`p90: 13.6 → 0.78 s`**, **`p99: 23.1 → 2.05 s`** (`>8 s` calls **`17.1% → 0%`**) |
| **ADP packed sync** *(Burst Sync / Host)* | Once GPU fixes sped up decode steps, Step 3 macro check (`GPU Forward` vs. `Step Cadence`) showed host sync surfacing on 25–30% of high-load steps; `py-spy` showed ~37% of rank-0 time in separate per-iteration 32-rank allgathers. | Pack per-iteration ADP metadata syncs into two collectives | Combined with MoE fix & slim requests: rollout TPOT dropped to **`23.1 ms/tok`** (**−24.8%** vs. `30.7 ms` baseline; **68%** of HBM SOL in rollout, **76%** in low-load bench) |
| **CTX history stripping** *(Prefill Tail / `p95`–`p99`)* | Tail-percentile tracking surfaced a burst-phase prefill intake queue (`p90 = 7.39 s`, `p99 = 17.4 s`) caused by the CTX HTTP process repeatedly parsing full multi-turn histories. | Enable `ctx_strip_message_history` | Burst CTX intake **`p90: 7.39 → 0.82 s`**, **`p99: 17.4 → 2.10 s`**; burst fixed overhead `2.45 → 1.71 s`; `>5 s` calls halved (`2.3% → 1.2%`) |
| **Bounded-migration `slack2` routing** *(Burst DP Balance)* | Step 3 cross-rank analysis showed `1×DEP32` trailing balanced bench by ~3.5–4.5 ms/step due to sticky conversation affinity skewing active batch across 32 ranks (busiest-to-idlest spread = `11`). | Migrate returning turns only when home rank exceeds `ceil(mean) + 2` | Same-allocation Step 1 A/B: busiest-rank spread `11 → 6`, busy decode step `27.81 → 26.49 ms` (**−4.7%**), model call `p50: 4.96 → 4.74 s` (**−4%**) |

Taken together, applying these SOL-guided fixes across `1P1D` (`1×DEP32` Prefill + `1×DEP32` Decode) rollout-only runs reduced Step 1 model call `p50 / p99` latency by **−26% / −23%** relative to the `2P2D` baseline (`2×DEP16` Prefill + `2×DEP16` Decode) and by **−26% / −13%** relative to unoptimized `1P1D Modeling V2` (bringing Step 1 data-ready time down **−20%** from `1,177 s` to `937 s`; all configurations use 64 rollout GPUs):

| Config (64 rollout GPUs) | Step 1 Model Call p50 / p99 (s) |
| --- | ---: |
| 2P2D baseline (`2×DEP16` P + `2×DEP16` D) | `6.60 / 42.4` |
| 1P1D Modeling V2, before optimization (`1×DEP32` P + `1×DEP32` D) | `6.62 / 37.4` |
| 1P1D Modeling V1 + optimizations (`1×DEP32` P + `1×DEP32` D) | `4.94 / 32.4` |
| 1P1D Modeling V2 + optimizations (`1×DEP32` P + `1×DEP32` D) | **`4.87 / 32.6`** |
