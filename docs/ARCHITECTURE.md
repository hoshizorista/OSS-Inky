# OSS-Inky v5 Architecture & Memory Budget (`thinkingmachines/Inkling-2-Mini`)

**OSS-Inky v5** is a native C++/CUDA (`sm_75+`, hardware `__dp4a`) + AVX2/FMA hybrid inference engine built from scratch for **`thinkingmachines/Inkling-2-Mini`** (`26.4B` MoE parameters, **100% untouched native NVFP4 + MXFP8 MoE experts + native BF16 DSpark speculative draft head on disk**) targeting **6 GB VRAM GPUs** (e.g., GTX 1660 Ti) + **32 GB RAM** up to **65,536 tokens (64K context)**, featuring **SMEM-tiled coalesced 8-token NVFP4 `B <= 256` prefill (`81.5 tok/s` peak / `60.2 tok/s` real 7K OpenCode prefill)**, **Fused GQA 3:1 attention**, **Hybrid `K_pc32 + V_pc32` 64K KV (`257/39` slots)**, **2-hit admission single-miss CPU overlap**, and **Phase-Aware `--smart-exact` (with 512-token Long-Thought Auto-Gear) / `--smart` / `--turbo` MoE pruning**.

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
  - At load time, `quantize_bf16_to_q8_g128_kernel` (`20` regs, `~8 ms` total) compresses ONLY the 6 large bulk projection matrices (`wq, wk, wv, wo, gate_attn` across 24 layers + `unembed`) to **`Q8_G128`** (`int8_t` weights + full 24-bit FP32 scale per 128 elements), shrinking resident VRAM from **`2.32 GB` → `1.27 GB`** (**`~1.05 GB` VRAM freed**).
  - **Sensitivity-critical control pathways stay 100% untouched native BF16 (`73 MB` total):** `d_wr` (relative positional attention bias), `d_sink_proj` (per-head attention sinks), and `d_ctrl_down/forget/gain` (`3×` recurrent loop-core cross-pass message controllers) remain pure BF16, cutting `KL(BF16 || Q8)` by **`100×`** down to **`0.00037 nats`** (`raw_cos = 0.999332`, `8/8` top-1 exact, character-for-character identical 50-token `temp = 1.0` sample vs untouched BF16!).
- **Turing `sm_75` Hardware `__dp4a` Unified GEMV/GEMM (`gemm_q8_dp4a_b8_kernel`):**
  - Dynamic activations `X[B, K]` are quantized on-the-fly by `quantize_act_q8_g32_kernel` (`20` regs, `~0.003 ms`, `G32` group size for complete resilience to `18×` activation outliers, reused across shared `Q/K/V/Gate` & DSpark `Gate/Up` inputs).
  - A single unified kernel (`48` regs, `4,608 B` SMEM, **0 spills**, `100%` occupancy) serves **ALL `B = 1..256`** for both backbone `Q8_G128` (`per_row_w_scale = 0`) and DSpark per-row `Q8` (`per_row_w_scale = 1`) with **`0.00e+00`** bit-exact parity across `B = 1`, `B = 8`, `B = 64`, and `B = 256`!
  - Measured `sm_75` speedups: `B=1` `unembed` **`4.68 → 1.79–2.21 ms`** (`2.1×`), `B=8` `unembed` **`27.6 → 3.1–3.7 ms`** (**`8.6×`!**), `192×` `B=8` dense projections **`78.5 → 11.8 ms`** (**`6.6×`!**).
- **DSpark Draft Head (`mtp.safetensors`) & Fast Sequential Pinned Host RAM Loading:**
  - Packed `compressed/dspark_weights.pt` (`508.26 MiB` BF16 on disk; quantized on-the-fly to `211.8 MiB` per-row INT8 for `__dp4a` unless `OSSINKY_DSPARK_Q8=0`) + `dspark_markov_w1.bin` (`97.68 MiB` host RAM, `0 MB` VRAM).
  - Priority pinned loading order `[DSpark, 6..17 (3× loop core), 20..23 (MXFP8 coda), 0..5, 18..19]` uses `fast_read_file` (Win32 `CreateFileA` with `FILE_FLAG_SEQUENTIAL_SCAN` + `32 MiB` `ReadFile` chunks on Windows) and a **`pinned_exhausted` short-circuit flag** so WDDM never wastes 15–20s retrying failing `cudaHostAlloc` calls once the `~13.6 GB` OS pinned quota is reached. Token embeddings (`0.86 GiB` BF16) stay in host RAM (`0 MB` VRAM).

---

## 3. v5 SMEM-Tiled Coalesced 8-Token NVFP4 `B <= 256` Prefill & Hybrid AVX2+FMA CPU+GPU MoE

- **SMEM-Tiled Coalesced 8-Token NVFP4 Batch Kernels (`nvfp4_w13_swiglu_batch_kernel` & `nvfp4_w2_accum_batch_kernel`):**
  - Previous stride-64 `blk = lane` activation reads caused `16×` L2 cache-line amplification during large prefill batches (`moe_nv44` = `82%` of prefill time!).
  - OSS-Inky v5 tiles up to `8` tokens into **`2 KB` shared memory (`sx[8][64]`, `__shared__ int s_tidx[8]`)** using `100%` stride-1 coalesced global loads while reusing each dequantized NVFP4 weight across `8` tokens (`n_grp = (cnt + 7) / 8`) — compiling cleanly at **`64` regs, `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**!
  - Drops `moe_nv44` at `B = 256` from **`10,916 ms → 2,056 ms` (`5.3×` faster!)**, lifting peak real-code prefill from **`21.1 → 81.5 tok/s` (`3.86×` faster!)** and a real **7,168-token OpenCode Turn-1 prompt** to **`119.1s (60.19 tok/s avg)`** (`47.41 tok/s` across `7,168 → 16,384`)!
- **Unified `MAX_PREFILL_B = 256` + 1-Launch Batched SWA-1024 Prefill at `pos >= 1024`:**
  - `swa_bak_restore_kernel` (`mode == 2`) takes a single-layer SWA ring snapshot before `kv_store_fp16_batch_kernel`, eliminating the old sequential `need_seq_swa_pf` fallback whenever `pos >= 1024`.
  - Auto-balances `B >= 64` prefill `cpu_moe_frac` (`0.55` NVFP4 / `0.45` MXFP8) so the 8-core AVX2 CPU finishes in lockstep with the coalesced GPU kernels.
- **2-Hit Admission Filter + Single Cold-Miss (`n_misses == 1`) CPU AVX2 Overlap (`B = 1` Decode):**
  - On PCIe Gen3 x16 (`12.5 GB/s`), fetching a single one-off cold tail expert (`n_misses == 1`, common in `turbo` / `ultra` / `smart-exact`) stalls the GPU and evicts a useful cached expert.
  - OSS-Inky v5 tracks per-expert recency (`decode_step_counter` within a 24-step window): when `n_misses == 1` and the expert is not recently seen (`!seen_recently`) while `>= 1` GPU VRAM hit is executing, the cold miss routes directly to the 8-core AVX2 CPU in parallel with the GPU VRAM hits — zero PCIe stall and zero VRAM cache thrash!
- **Persistent AVX2 + FMA CPU MoE Worker Pool (`engine/ossinky_cpu_moe.h`, `rel_l2 = 6.5e-7 – 9.9e-7` vs CUDA):**
  - Lock-free spin-then-yield/sleep C++17 worker pool (`< 2 µs` wakeup, `0%` idle CPU, Windows preemption-safe `yield()` barrier guard), `pshufb` 16-nibble NVFP4 and L1-LUT MXFP8 kernels with 2-row fusion, 4-token weight reuse, and `B = 1` row-split across all physical cores — uploading only tiny `9.2 KB` FP32 outputs (`476×` less PCIe traffic!).
  - Disable anytime via `--no-cpu-moe` or `OSSINKY_CPU_MOE=0` for `0.0000e+00` pure-GPU determinism; tune via `OSSINKY_CPU_THREADS` and `OSSINKY_CPU_FRAC`.

---

## 4. Fused GQA 3:1 Attention, Hybrid `K_pc32 + V_pc32` 64K KV, DSpark & Lossless 6-gram PLD

### Fused GQA 3:1 `flash_decode_split_kernel` (`55` regs, `48 B` SMEM, `0` spills)
- Because Inkling-2-Mini uses `24` Q heads over `8` KV heads (`GQA 3:1`), v5 fuses all `3` Q heads sharing a KV head into a single threadblock (`dim3(NUM_KV_HEADS, num_splits, B_sub)`), cutting global KV memory reads by **`3×`** and `__syncthreads()` barriers by **`3×`** across both `B = 1` decode and `B <= 8` batched verify/prefill!
- `run_layer_batch` processes all `B <= 8` sub-chunks in 1 GPU launch across `rel_bias_table_kernel`, `kv_store_fp16_batch_kernel`, fused `flash_decode_split_kernel`, and `flash_decode_combine_gate_kernel`, with an exact `SWA-1024` wraparound backup guard (`d_swa_bak_k/v`, `0.0000e+00` bit-exact across `pos = 1022`) and an exact page-32 boundary guard for hybrid KV eviction.

### Hybrid `K_pc32 + V_pc32` 64K KV Cache (`OSSINKY_HYBRID_K=1` default, `=0` pure FP16 K)
- At 32K–64K context (`hybrid_v`), OSS-Inky v5 compresses cold Global K pages (`pos >= 4096`) alongside Global V into **per-channel page-32 INT8** (`d_glob_k_sink` 128 FP16 sink tokens + `d_glob_k` 4,096 FP16 hot ring + `d_glob_k_q8` / `d_glob_k_sc` cold INT8 pages + `h_glob_k_mirror` host rollback mirror).
- Frees **`~414 MiB` of VRAM at 64K**, lifting 64K cache capacity from **`208 / 32` → `257 / 39` slots** (even AFTER adding `B = 256` prefill scratch — **`+1,506%` NVFP4** vs v3.1's `16 / 8`!) in **`4.68 GB`** allocated VRAM (`5,574 MiB` `nvidia-smi`, zero WDDM Shared RAM paging).
- Verified parity at `pos = 4,608..4,611`: **`KL(FP16_K || K_pc32) = 0.005115 nats`**, `cos = 0.997895`, and **`0.0000e+00`** bit-exact rollback across `K_pc32 + V_pc32`. Set `OSSINKY_HYBRID_K=0` anytime to revert Global K to pure FP16.

### Zero-Sort AVX2 `temp = 1.0` Sampler, Native DSpark (`__dp4a`) & 6-gram PLD
- **Zero-Sort AVX2 Exact Sampler (`0.161 ms/call`, `1.48e-8` max error vs FP64):** Computes full `200,058`-vocab softmax via an `<1 ULP` degree-6 minimax AVX2 `exp` kernel (`compute_full_softmax_fast`) with zero sorting for official `temp = 1.0, top_p = 1.0, top_k = 0`, an exact 2-stage threshold filter for `top_p < 1.0`, and O(|p|+|q|) zero-alloc Leviathan residual sampling (`verify_and_sample` + `forward_and_sample`).
- **Streamed Pinned `__dp4a` DSpark (`41.0 ms` for `k=7` at `temp=1.0`, `3.0×` faster than v3.0):** Double-buffers the 3 INT8 DSpark layers through `2 × 42.5 MiB` VRAM staging slots (`OSSINKY_DSPARK_STREAM=0` for Resident VRAM on `>= 8 GB` GPUs).
- **Zero-Latency 6-gram Prompt Lookup Decoding (`OSSINKY_PLD=1` default):** O(1) incremental 6-gram index over the recent `8,192` tokens, gated strictly outside `<|thought|>` with a 16-token cooldown and 100% lossless point-mass Leviathan verification at both `temp = 0.0` and `temp = 1.0`.
- **4-Part Atomic Speculative Rollback (`commit_speculative`):** Restores `40` SWA-1024 rings (`4 µs`), `48` short-conv states (`d_conv_hist`), overwritten `K_pc32 + V_pc32` hot-ring slots (`h_glob_k_mirror` + `h_glob_v_mirror`, verified `0.0000e+00` at `pos = 4,608` and `10,849`), and DSpark KV/`f_rnn` taps for only the `n_commit` accepted tokens.

---

## 5. Contiguous VRAM Cache Slabs & Turing (`sm_75`) Kernel Engineering

- **Zero-Fragmentation Contiguous Pool Slabs:** Each dual pool (`NVFP4` 78% arena / `MXFP8` 22% arena) allocates **1 single contiguous VRAM slab** (`2` `cudaMalloc` calls total instead of ~400), unlocking **`257 / 39` slots at 64K** (`4.68 GB` VRAM) and **`370+ / 56+` slots at 32K** with 1-ns `std::swap` pointer promotion and `3×` loop-core frequency weighting.
- **48 Custom `sm_75` Kernels — 0 Register Spills, 0 Stack Frames:** Verified by `ptxas` across all 48 compiled entry functions (`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`).
- **Windows WDDM VidMm Safety:** Dynamically enforces `448 MiB` WDDM headroom (`5.25 GB` Windows ceiling / `5.20 GB` Linux), keeping `lm_head` at `1.79–2.21 ms` with zero Shared System RAM paging.

---

## 6. Phase-Aware Smart MoE Pruning (`--smart-exact` Long-Thought Auto-Gear, `--smart`, `--turbo`) & OpenCode Integration

### Smart Auto-Lookahead (`use_la`)
- On high-cache Hybrid AVX2+GPU configurations (`cpu_moe_enabled && nvfp4_cache.capacity >= 128`), running Lookahead DMA prefetch adds `48` extra WDDM host-GPU syncs/step whose overhead exceeds the hit gain. OSS-Inky automatically disables Lookahead (`use_la = false`, override via `OSSINKY_FORCE_LA=1`) for **`+5.6%` to `+17.6%`** free, 100% lossless speed.

### 2-Pass Cold-Budget Cache-Priority Dynamic MoE Pruning (`--moe-prune` / `ossinky_set_moe_prune`)
- Strictly opt-in (default `off` = exact Top-8). Protects Layer `0` unconditionally, and runs a 2-pass per-layer selection for layers `1..23`:
  1. **Pass 1 (Zero-Bandwidth Priority + Cold Budget):** Always keeps Rank `0` (`#1` highest router weight) and **every expert already resident in VRAM (`cache_hit`)**; admits cold misses in descending weight order only while `kept < min_k`, plus up to `max_cold` heavy misses with `w >= cold_ratio * w_max`.
  2. **Pass 2 (Free Batch Reuse + Exact Weight Renormalization):** In batched steps (`B >= 2`), any remaining routed expert already marked in `batch_loaded[e]` by another token is admitted at zero extra bandwidth; kept routing weights rescale cleanly to `route_scale = 8.0`.
- Presets (`min_k / max_cold / cold_ratio`): `off` (`8/8/0.0`), `balanced` (`5/2/0.72`, `KL=0.0020`), `fast` (`4/1/0.80`, `KL=0.0020`), **`turbo` (`3/0/1.01`, `KL=0.0038`, `8/8` top-1 exact)**, and **`ultra` (`2/0/1.01`, `KL=0.0058`, `8/8` top-1 exact)**.

### Phase-Aware Adaptive Modes (`--smart-exact`, `--smart`) & OpenCode UX Pack
- Because `ossinky_set_moe_prune` updates only 4 scalars on `Engine` (`~0.1 µs`, zero KV flush), `PersistentOSSInkyRuntime` dynamically tracks `Inkling2StreamParser.state` (`thinking` vs `text` / `tool_json`) and restores `"prefill"` (`off`) in a `finally:` block:
  - **Prompt Prefill:** Always `off` (100% exact Top-8) at `B = 256` (`60.2–81.5 tok/s`) with a live `[oss-inky-prefill] X/Y tok (P%) @ R tok/s | ETA ...` console progress bar.
  - **`--smart-exact` (v5 512-Token Long-Thought Auto-Gear):** Runs **`off` (100% exact Top-8)** for the first **`512` `<|thought|>` tokens** (keeping short-to-medium reasoning 100% exact while warming domain experts into VRAM), automatically shifts to **`balanced` (`KL = 0.0020`, `+28–42%` faster)** if an OpenCode agent thinks past 512 tokens, and shifts to **`ultra`** (`20.5–24.1 tok/s`!) as soon as code or tool JSON starts. (Explicit custom `off->ultra` retains unlimited `off` thinking.)
  - **`--smart` (`off → balanced → turbo`):** Runs `balanced` (`KL = 0.0020`) during `<|thought|>` and `turbo` during code/tool output — **`18.10 tok/s` overall (`15.23 → 20.98 tok/s` code)** at 64K with live `EXEC=PASS` unit tests.
  - **OpenCode Server Quality-of-Life (`ossinky/server.py`):** Automatically detects OpenCode's background title-generation calls (`reasoning_effort="none"`, `force_direct_text=True` → finishes in `~1–2s` at `21.7 tok/s`), prints a live 64-token `[oss-inky-live] <state> (<preset>) | N tok @ R tok/s` heartbeat during long thoughts and buffered `tool_json` file writes so the terminal never looks frozen, and sets `"output": 16384` in `opencode.json`.
- **Guarded Relaxed Speculative Verification (`--spec-relax`):** Optional independent opt-in (`0.0` default = 100% exact lossless Leviathan).
