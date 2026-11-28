# OSS-Inky v4.1 Architecture & Memory Budget (`thinkingmachines/Inkling-2-Mini`)

**OSS-Inky v4.1** is a native C++/CUDA (`sm_75+`, hardware `__dp4a`) + AVX2/FMA hybrid inference engine built from scratch for **`thinkingmachines/Inkling-2-Mini`** (`26.4B` MoE parameters, **100% untouched native NVFP4 + MXFP8 MoE experts + native BF16 DSpark speculative draft head on disk**) targeting **6 GB VRAM GPUs** (e.g., GTX 1660 Ti) + **32 GB RAM** up to **65,536 tokens (64K context)**, with opt-in **Tier-2 Agent Turbo (`--turbo`, `--moe-prune`, `--spec-relax`)** and **Smart Auto-Lookahead**.

---

## 1. Exact Model Structure (Text Backbone + Native DSpark)

| Property | Value |
|---|---|
| Physical layers | `24` (`0..5` prelude, `6..17` loop core, `18..23` coda) |
| Logical layer visits / token | `48` (`6 + 3 × 12 + 6`, core layers `6..17` run 3 passes sharing physical weights) |
| Logical KV + Conv cache slots | `48` (`0..23` pass 0 & prelude/coda; `24..35` core pass 1; `36..47` core pass 2) |
| Global full-attention slots (`8`) | Cache slots `5, 11, 17, 29, 35, 41, 47, 23` (physical layers `5, 11, 17, 23`) |
| Sliding-window slots (`40`) | `window = 1024` tokens, FP16 ring buffer (`160 MiB` fixed VRAM) |
| Hidden / MoE intermediate | `D_MODEL = 2304`, `D_FF = 1152` |
| Attention | `24` Q heads, `8` KV heads (`GQA 3:1`), `head_dim = 128`, **no RoPE** |
| Positional encoding | Input-conditioned relative bias (`d_rel = 16`, `rel_extent = 1024`) + global log-scaling (`floor = 8192, alpha = 0.1`) |
| Normalization & stability | Scaled L2-clip on Q/R (`22.627` / `8.0`), L2-clip on K, unweighted RMSNorm on V, per-head attention sinks, sigmoid output gate |
| Short convolutions (`K = 4`) | Static causal conv on SWA K/V + post-attn + post-MLP (`÷ √5`); input-dependent dynamic conv on global K/V (`÷ 3`) |
| Block attention residuals | Block size `6` (boundaries at physical layers `0, 6, 12, 18`), plus 4 cross-pass rank-64 message gates (`Q, K, V, MLP`) on loop passes 1 & 2 |
| MoE | `128` routed experts (`0` shared), Top-`8` sigmoid routing with `e_score_correction_bias`, `route_scale = 8.0`, SoftcappedSwiGLU (`gate cap = 4.0`, `up cap = 25.0`) |
| Vocabulary & logits | `200,058` unpadded tokens (padded `201,024`), `final_logit_softcapping = 30.0` |
| Native DSpark draft head (`mtp.safetensors`) | `3` dense non-causal transformer layers (`D_FF = 9216`, `RoPE θ = 1,000,000`, `L0/L2` SWA-1024 + `L1` Global KV), `4` backbone hidden taps (`v = 5, 23, 41, 48`), block size `B = 8` (`1` anchor + up to `7` masked drafts), chained rank-`256` Markov RNN head sharing the backbone's `unembed` |

---

## 2. Precision Architecture & On-the-Fly `Q8_G128 × Q8_G32 __dp4a`

- **Layers `0..19` (`20` physical layers, `44/48` logical visits) — 100% Untouched Native NVFP4:**
  - Packed `uint8` E2M1 nibbles (`2` values/byte) + FP8 `E4M3FN` scale per `16` elements + FP32 `amax[e] / outer_scale_denominator`.
  - Exact packed expert size: **`4,478,992 B` (`4.27 MiB`)** → `546.75 MiB/layer` → **`10.68 GiB`** across 20 layers.
- **Layers `20..23` (`4` physical layers, `4/48` logical visits) — 100% Untouched Native MXFP8:**
  - Native FP8 `E4M3FN` weights + `UE8M0` power-of-two scale per `32` elements (`block = [1, 32]`).
  - Exact packed expert size: **`8,211,456 B` (`7.83 MiB`)** → `1,002.38 MiB/layer` → **`3.92 GiB`** across 4 layers.
- **Resident GPU Backbone Weights (`OSSINKY_DENSE_Q8=1` default, `=0` untouched BF16 fallback):**
  - On disk, `compressed/resident_gpu.pt` and `compressed/unembed_bf16.bin` remain **100% untouched native BF16**.
  - At load time, `quantize_bf16_to_q8_g128_kernel` (`20` regs, `~8 ms` total) compresses ONLY the 6 large bulk projection matrices (`wq, wk, wv, wo, gate_attn` across 24 layers + `unembed`) to **`Q8_G128`** (`int8_t` weights + full 24-bit FP32 scale per 128 elements), shrinking resident VRAM from **`2.32 GB` → `1.27 GB`** (**`~1.05 GB` VRAM freed → `208/32` slots at 64K and `370/56` slots at 32K!**).
  - **Sensitivity-critical control pathways stay 100% untouched native BF16 (`73 MB` total):** `d_wr` (relative positional attention bias), `d_sink_proj` (per-head attention sinks), and `d_ctrl_down/forget/gain` (`3×` recurrent loop-core cross-pass message controllers) remain pure BF16, cutting `KL(BF16 || Q8)` by **`100×`** down to **`0.00037 nats`** (`raw_cos = 0.999332`, `8/8` top-1 exact, character-for-character identical 50-token `temp = 1.0` sample vs untouched BF16!).
- **Turing `sm_75` Hardware `__dp4a` Unified GEMV/GEMM (`gemm_q8_dp4a_b8_kernel`):**
  - Dynamic activations `X[B, K]` are quantized on-the-fly by `quantize_act_q8_g32_kernel` (`20` regs, `~0.003 ms`, `G32` group size for complete resilience to `18×` activation outliers, reused across shared `Q/K/V/Gate` & DSpark `Gate/Up` inputs).
  - A single unified kernel (`48` regs, `4,608 B` SMEM, **0 spills**, `100%` occupancy) serves **ALL `B = 1..64`** for both backbone `Q8_G128` (`per_row_w_scale = 0`) and DSpark per-row `Q8` (`per_row_w_scale = 1`) with **`0.00e+00`** bit-exact parity across `B = 1`, `B = 8`, and `B = 64`!
  - Measured `sm_75` speedups: `B=1` `unembed` **`4.68 → 1.79–2.21 ms`** (`2.1×`), `B=8` `unembed` **`27.6 → 3.1–3.7 ms`** (**`8.6×`!**), `192×` `B=8` dense projections **`78.5 → 11.8 ms`** (**`6.6×`!**).
- **DSpark Draft Head (`mtp.safetensors`) & Priority Pinned Host RAM Loading:**
  - Packed `compressed/dspark_weights.pt` (`508.26 MiB` BF16 on disk; quantized on-the-fly to `211.8 MiB` per-row INT8 for `__dp4a` unless `OSSINKY_DSPARK_Q8=0`) + `dspark_markov_w1.bin` (`97.68 MiB` host RAM, `0 MB` VRAM).
  - Priority pinned loading order `[DSpark, 6..17 (3× loop core), 20..23 (MXFP8 coda), 0..5, 18..19]` locks `15.93 GB` into direct `cudaHostAlloc` pinned DMA (`~12.2–12.5 GB/s` PCIe Gen3 x16); token embeddings (`0.86 GiB` BF16) stay in host RAM (`0 MB` VRAM).

---

## 3. Hybrid AVX2+FMA CPU + GPU MoE Offload (`engine/ossinky_cpu_moe.h`)

- **Breaking the 12.5 GB/s PCIe Gen3 x16 Wall:** On a 6 GB GPU, cold MoE transfers saturate PCIe Gen3 x16 while host dual-channel DDR4-3200 (`~38–42 GB/s`) sits idle.
- **Zero-Sync Overlapped Partition:**
  - Right before the existing per-layer router sync, the engine copies `d_pf_mlp_in` (`9 KB` for `B=1`, `74 KB` for `B=8`, `589 KB` for `B=64`) into pinned `h_pf_mlp_in` with **zero extra GPU syncs**.
  - Cold misses are sorted descending by token reuse count `cnt`:
    - **GPU (`copy_stream` + `compute_stream`)** runs all VRAM cache hits, Lookahead prefetch hits, and the top high-reuse cold experts (`~32%` NVFP4 / `~42%` MXFP8 for batched `B >= 2`; `~38%` / `~48%` for `B = 1`), promoting hot experts into the VRAM cache via 1-ns `std::swap`.
    - **CPU (`CpuMoEPool`)** simultaneously executes the tail cold experts directly out of host RAM using persistent spin-then-yield/sleep C++17 worker threads (`< 2 µs` wakeup, `0%` idle CPU, Windows preemption-safe `yield()` barrier guard).
  - CPU outputs (`9.2 KB` per token-expert pair — **`476×` less PCIe traffic** than streaming `4.27 MiB` weights!) upload via a single async H2D copy and scatter into canonical `d_pf_moe_k_out[out_slot]` via `scatter_cpu_moe_kernel` right before `moe_reduce8_kernel`.
- **AVX2 + FMA Native Dequantization (`rel_l2 = 6.5e-7 – 9.9e-7` vs CUDA):**
  - **NVFP4:** `_mm_shuffle_epi8` (`pshufb`) decodes all `16` 4-bit E2M1 nibbles per block in one instruction with a 1 KB L1 `E4M3FN` LUT and 2-row fused Gate+Up / W2 with up to 4-token weight reuse.
  - **MXFP8:** `_mm256_i32gather_ps` from L1 LUT + UE8M0 bit-shift scaling with 2-row fusion and 4-token reuse.
  - **`B = 1` Row-Split Mode:** Splits rows evenly across all physical cores whenever `n_jobs < num_threads` and all jobs are `cnt == 1`.
- **Pure-GPU Determinism Switch:** Pass `--no-cpu-moe` or `OSSINKY_CPU_MOE=0` anytime for `0.0000e+00` bit-exact pure-GPU execution; tune via `OSSINKY_CPU_THREADS` and `OSSINKY_CPU_FRAC`.

---

## 4. Batched `B <= 8` Causal Attention, Native DSpark & Lossless 6-gram PLD

### 1-Launch Batched `B <= 8` Causal Attention (`blockIdx.z`) with Exact SWA Wraparound Guard
- `run_layer_batch` processes all `B <= 8` verification/prefill chunks in a **single GPU launch** across `rel_bias_table_kernel`, `kv_store_fp16_batch_kernel`, `flash_decode_split_kernel` (`dim3(24, num_splits, B_sub)`), and `flash_decode_combine_gate_kernel` (`dim3(24, B_sub)`), cutting WDDM launch overhead by `8×` and saturating all SMs.
- **Exact `SWA-1024` Wraparound Guard (`0.00e+00` at `pos = 1022`):** Because `kv_store_fp16_batch_kernel` writes all `B` ring slots upfront, any earlier query `b` whose `1024`-token window still references a pre-batch token evicted from the ring reads its untouched K/V transparently from `d_swa_bak_k/v` (`swa_bak_restore_kernel`). Only exact `hybrid_v` 4096-ring wrap boundaries fall back to sequential per-token attention.

### Zero-Sort AVX2 `temp = 1.0` Sampler, Native DSpark (`__dp4a`) & 6-gram PLD
- **Zero-Sort AVX2 Exact Sampler (`0.161 ms/call`, `1.48e-8` max error vs FP64):** Computes full `200,058`-vocab softmax via an `<1 ULP` degree-6 minimax AVX2 `exp` kernel (`compute_full_softmax_fast`) with zero sorting for official `temp = 1.0, top_p = 1.0, top_k = 0`, an exact 2-stage threshold filter for `top_p < 1.0`, and O(|p|+|q|) zero-alloc Leviathan residual sampling (`verify_and_sample` + `forward_and_sample`).
- **Streamed Pinned `__dp4a` DSpark (`41.0 ms` for `k=7` at `temp=1.0`, `3.0×` faster than v3.0):** Double-buffers the 3 INT8 DSpark layers through `2 × 42.5 MiB` VRAM staging slots (`OSSINKY_DSPARK_STREAM=0` for Resident VRAM on `>= 8 GB` GPUs). Greedy mode uses `n_draft >= 1` (`--dspark-thresh 0.25`) so an already-computed 3-layer DSpark pass is never discarded (`5.33 tok/step`).
- **Zero-Latency 6-gram Prompt Lookup Decoding (`OSSINKY_PLD=1` default):** Maintains an O(1) incremental 6-gram index over the recent `8,192` tokens, gated strictly outside `<|thought|>` (`parser.state != "analysis"`) with a 16-token cooldown if `n_acc < 3`. Verified via exact 100% lossless point-mass Leviathan acceptance (`acc_p = p(d_tid)`, residual zeroes `d_tid`) at both `temp = 0.0` and `temp = 1.0`.
- **Online Break-Even Confidence Gating (`temp > 0`):** Tracks live `b1_ema_ms` vs `spec_ema_ms` and free target `top1_p = 1 / Z` from the AVX2 sampler — cruising at full `11.5–12+ tok/s` pure-C++ `B=1` during high-entropy reasoning prose while engaging 6-gram PLD and locked-in DSpark bursts (`top1_p >= 0.90`, `streak >= 5`) on deterministic code/JSON/tool spans (`OSSINKY_DSPARK_FORCE=1` forces unconditional DSpark).
- **4-Part Atomic Speculative Rollback (`commit_speculative`):** Restores `40` SWA-1024 rings (`4 µs`), `48` short-conv states (`d_conv_hist`), overwritten `hybrid_v` hot-ring slots (`h_glob_v_mirror`, verified `0.00e+00` at `pos = 10,849`), and injects DSpark KV/`f_rnn` taps for only the `n_commit` accepted tokens.

---

## 5. Contiguous VRAM Cache Slabs & Turing (`sm_75`) Kernel Engineering

- **Zero-Fragmentation Contiguous Pool Slabs:** Each dual pool (`NVFP4` 78% arena / `MXFP8` 22% arena) allocates **1 single contiguous VRAM slab** (`2` `cudaMalloc` calls total instead of ~400), freeing `~1.05 GB` via `Q8_G128` to unlock **`208 / 32` slots at 64K**, **`370 / 56` slots at 32K**, and **`518 / 79` slots at 4K** with 1-ns `std::swap` pointer promotion and `3×` loop-core frequency weighting.
- **48 Custom `sm_75` Kernels — 0 Register Spills, 0 Stack Frames:** Verified by `ptxas` across all 48 compiled entry functions (`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`).
- **Windows WDDM VidMm Safety & Hybrid `V_pc32` 64K KV Cache:** Dynamically enforces `448 MiB` WDDM headroom (`5.25 GB` Windows ceiling / `5.20 GB` Linux), keeping `lm_head` at `1.79–2.21 ms` with zero Shared System RAM paging; Global K stays pure FP16 while Global V stores `128` FP16 sink tokens + `4096`-token FP16 hot ring + per-channel page-32 INT8 cold pages mirrored asynchronously via pinned staging.

---

## 6. v4.1 Tier-2 Opt-In Agent Turbo (`--turbo`, `--moe-prune`, `--spec-relax`) & Smart Auto-Lookahead

### Smart Auto-Lookahead (`use_la`)
- On v4's high-cache Hybrid AVX2+GPU configuration (`cpu_moe_enabled && nvfp4_cache.capacity >= 128`), running Lookahead DMA prefetch (`ema_update_kernel` + speculative `copy_stream` transfer) adds `48` extra WDDM host-GPU synchronizations per step whose overhead exceeds the hit gain.
- OSS-Inky v4.1 automatically disables Lookahead (`use_la = false`) in that regime (override anytime with `OSSINKY_FORCE_LA=1`), delivering **`+5.6%` to `+17.6%` free, 100% mathematically lossless speed** across both Tier-1 and Tier-2.

### 2-Pass Cold-Budget Cache-Priority Dynamic MoE Pruning (`--moe-prune` / `ossinky_set_moe_prune`)
- Strictly opt-in (default `off` = exact Top-8). Protects Layer `0` unconditionally, and runs a 2-pass per-layer selection for layers `1..23`:
  1. **Pass 1 (Zero-Bandwidth Priority + Cold Budget):** For each token `b`, ALWAYS keeps Rank `0` (`#1` highest router weight) and **every expert already resident in VRAM (`cache_hit`)**; then admits cold off-GPU misses in descending weight order only while `kept < min_k`, plus up to `max_cold` heavy misses whose weight `w >= cold_ratio * w_max`. Every admitted expert is marked in `batch_loaded[e]`.
  2. **Pass 2 (Free Batch Reuse + Exact Weight Renormalization):** In batched steps (`B >= 2`), any remaining routed expert already marked in `batch_loaded[e]` by another token is admitted at **zero extra bandwidth**. Kept routing weights are then rescaled cleanly to preserve the exact `route_scale = 8.0` output norm (`w_norm = w * (sum_all_8 / sum_kept)`).
- Presets (`min_k / max_cold / cold_ratio`): `off` (`8/8/0.0`), `balanced` (`5/2/0.72`, `KL=0.0020`), `fast` (`4/1/0.80`, `KL=0.0020`), **`turbo` (`3/0/1.01`, `KL=0.0038`, `8/8` top-1 exact, `18.0 tok/s` @ 32K / `17.6 tok/s` @ 64K)**, and **`ultra` (`2/0/1.01`, `KL=0.0058`, `8/8` top-1 exact, `18.8 tok/s` @ 32K / `17.5 tok/s` @ 64K)**.

### Phase-Aware Adaptive MoE Pruning (`--smart-exact`, `--smart`, `<think>-><out>`)
- Because `ossinky_set_moe_prune` updates only 4 scalars on `Engine` (`~0.1 µs`, zero KV flush or reallocation), `PersistentOSSInkyRuntime` dynamically tracks `Inkling2StreamParser.state` (`thinking` vs `text` / `tool_json`) and shifts pruning presets across phases (always restoring `"prefill"` in a `finally:` block):
  - **Prompt Prefill:** Always `off` (exact Top-8) so the cached KV representation of user files is 100% lossless.
  - **`--smart-exact` (`off → off → ultra`):** Keeps **`100%` exact Top-8** during `<|thought|>` abstract reasoning (simultaneously warming problem-specific experts into the VRAM cache), then switches to `ultra` on `<|content_text|>` / tool-JSON output (keeping those warm domain experts in VRAM for free!) — hitting **`15.14 tok/s`** (`17.97` code) @ 32K and **`16.65 tok/s`** (**`20.47 tok/s`** code!) @ 64K (`avg_k = 6.38–6.40/8`, `2/2` live `EXEC=PASS`).
  - **`--smart` (`off → balanced → turbo`):** Runs `balanced` (`KL = 0.0020`) during `<|thought|>` and `turbo` during code/tool output — hitting **`17.32 tok/s`** (`18.59` code) @ 32K and **`18.08 tok/s`** (**`22.00 tok/s`** code!) @ 64K (`avg_k = 5.83–5.92/8`), re-anchoring `b1_ema_ms` on phase transitions and strictly gating lossless 6-gram PLD to output (`cur_phase == "output"`).

### Guarded Relaxed Speculative Verification (`--spec-relax` / `ossinky_set_spec_relax`)
- Optional opt-in (`0.0` default = 100% exact lossless Leviathan). When `relax > 0` at `temp > 0`, slightly sharpens DSpark draft sampling in `dspark_draft_block` and boosts acceptance probability for plausible drafts while enforcing a strict plausibility guard (`rel_prob = px / p_max` and absolute `px` floor) so off-distribution or hallucinated drafts are always rejected and replaced by exact `temp = 1.0` target sampling.
- Because Cold-Budget Cache-Priority `B = 1` pruning drops cold misses to `0–1/layer` (`~53 ms/tok` at `32K`), `B = 1` `turbo` outpaces relaxed `B = 8` verify under `temp = 1.0`. Accordingly, `--turbo` maps directly to `--moe-prune turbo` with `spec_relax = 0.0` (100% exact official `temp = 1.0, top_p = 1.0, top_k = 0` sampling), while `--spec-relax` remains available as an independent opt-in knob.
