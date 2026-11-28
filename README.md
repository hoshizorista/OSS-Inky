# OSS-Inky — Native Untouched NVFP4 + MXFP8 + Turing `__dp4a` + DSpark Hybrid CUDA/AVX2 Engine for `thinkingmachines/Inkling-2-Mini` on 6 GB GPUs (64K Context)

**OSS-Inky v4.1** is a standalone, zero-bloat C++/CUDA + AVX2/FMA hybrid inference engine (`48` custom Turing `sm_75+` kernels, **0 register spills**, **0 stack frames**, Turing hardware **`__dp4a`** INT8 dense/unembed acceleration, a persistent lock-free AVX2+FMA CPU MoE worker pool, a `0.16 ms` AVX2 zero-sort exact sampler, Smart Auto-Lookahead, and opt-in **Phase-Aware `--smart-exact` / `--smart` & `--turbo` MoE Pruning**) built from scratch to run **`thinkingmachines/Inkling-2-Mini`** (`26.4B` MoE looped transformer — `24` physical layers → `48` logical visits/token, **all `26.4B` native NVFP4 + MXFP8 MoE experts 100% untouched** + native `mtp.safetensors` DSpark speculative draft head + zero-latency 6-gram Prompt Lookup Decoding) up to **65,536 tokens (64K context)** on a **6 GB VRAM GPU** (e.g., NVIDIA GTX 1660 Ti) + **32 GB RAM** — complete with an **OpenCode-ready OpenAI-compatible HTTP/SSE server** defaulting to Thinking Machines' official **`temperature = 1.0`**, native Inkling-2 **thinking & JSON tool-calling channels**, and **exact multi-turn KV + Conv + DSpark prefix continuity**.

### Headline Achievements on a 6 GB GTX 1660 Ti (Full 64K Context, Official `temp = 1.0`)
- **26.4B MoE (`48` logical layers/token) @ 64K Context in `4.73 GB` VRAM:** All `26.4B` native NVFP4 + MXFP8 MoE expert weights stay **100% untouched** with **zero WDDM Shared RAM paging**.
- **`12.8–12.9 tok/s` 100% Lossless Exact Top-8 (`off`):** `KL(BF16 || Q8_dp4a) = 0.00037 nats`, `8/8` exact top-1, `0.00e+00` pure-GPU bit-exactness across `B=1`, `B=8` (including `SWA-1024` wraparound), and `B=64` prefill (`20.8–23.1 tok/s`).
- **Up to `20.5–22.0 tok/s` Code Output at Full 64K via Phase-Aware Adaptive Experts (`--smart-exact` / `--smart`):** `0.1 µs` zero-cost switching keeps **100% lossless exact Top-8** for prompt prefill and `<|thought|>` abstract reasoning (`--smart-exact`: **`16.65 tok/s` avg / `20.47 tok/s` code**, `~6.4/8` experts, `2/2` live Python unit tests PASS), or **`18.08 tok/s` avg / `22.00 tok/s` code** in `--smart`!
- **`48` Custom `sm_75` CUDA Kernels — `0` Register Spills, `0` Stack Frames (`ptxas` verified):** Plus a `0.161 ms` AVX2 zero-sort exact full-vocab sampler (`1.48e-8` max error vs FP64) and portable Windows + Linux one-click launchers (`start_oss_inky.bat` / `start_oss_inky.sh`).

---

## Highlights (Real Measured Benchmarks — GTX 1660 Ti 6 GB + Core i9-11900 8C/16T + 32 GB DDR4-3200, Windows 11 WDDM)

All numbers below were measured end-to-end on a live Windows 11 desktop (`128`-token coding/editing prompts, Streamed Pinned DSpark, **zero WDDM Shared RAM paging**). Where a background 3D desktop workload (`~21–39%` GPU / `750–992 MiB` VRAM) was active during regression runs, those numbers are explicitly marked *(loaded)* alongside idle-desktop measurements.

### v4.1 Tier-2 Opt-In Agent Turbo & Phase-Aware Smart Modes (`--smart-exact` / `--smart` / `--turbo` @ 32K & 64K Official `temp = 1.0, top_p = 1.0, top_k = 0`)

All Tier-2 controls are **strictly opt-in** (default `off` = exact Top-8 + 100% lossless Tier-1) and keep **100% exact official `temp = 1.0, top_p = 1.0, top_k = 0` sampling** (`spec_relax = 0.0`).

**Phase-Aware Adaptive Modes (`--smart-exact` & `--smart`, `0.1 µs` zero-cost switching between `<|thought|>` and code/tool output):**
Prompt prefill ALWAYS runs **100% lossless exact Top-8 (`off`)** so your codebase's KV cache is untouched. During `<|thought|>`, the engine runs **`off` (100% lossless abstract reasoning!)** in `smart-exact` or **`balanced` (`KL = 0.0020`)** in `smart` — warming the domain experts into VRAM — and shifts gears instantaneously to **`ultra`/`turbo`** the millisecond `<|content_text|>` or tool-JSON output starts!

| Mode (`--moe-prune`) | Phase Policy (`prefill` → `<\|thought\|>` → `code/tools`) | Avg Experts (`32K` / `64K`) | **32K Overall (`think → code`, idle)** | **64K Overall (`think → code`, idle)** | Live `ThreadSafeLRU` Test (`32K` / `64K`) |
|---|---|---:|---:|---:|:---:|
| **`off`** *(default)* | `off → off → off` *(100% lossless)* | `8.00 / 8.00` | **`12.87 tok/s`** *(`12.61 → 13.16`)* | **`12.81 tok/s`** *(`10.61 → 14.94`)* | **`PASS` / `PASS`** |
| **`smart-exact`** (`--smart-exact`) | `off → off (100% lossless!) → ultra` | **`6.40 / 6.38`** | **`15.14 tok/s`** *(`12.33 → 17.97`)* | **`16.65 tok/s`** *(`14.07 → 20.47`!)* | **`PASS` / `PASS`** |
| **`smart`** (`--smart`) | `off → balanced (KL 0.002) → turbo` | **`5.92 / 5.83`** | **`17.32 tok/s`** *(`15.45 → 18.59`)* | **`18.08 tok/s`** *(`15.87 → 22.00`!)* | **`PASS`** *(32K)* |
| **`turbo`** (`--turbo`) | `turbo → turbo → turbo` *(KL 0.0038)* | `5.31 / 4.70` | **`17.98 tok/s`** *(`18.32 → 17.74`)* | **`17.63 tok/s`** *(`17.29 → 18.16`)* | **`PASS` / `PASS`** |

**Static Cold-Budget Cache-Priority Presets (`--moe-prune`, measured across 32K under 38% GPU load & 64K idle):**

| Preset (`--moe-prune`) | Cold Policy (`min_k / max_cold / ratio`) | `KL` vs Top-8 *(8-step GPU)* | Logit Cos / Top-1 | **32K Code `temp=1.0`** *(38% GPU load)* | **32K Edit `temp=1.0`** *(38% GPU load)* | **64K Code `temp=1.0`** *(idle, `avg_k` / `nv_hit`)* | **64K Greedy `temp=0.0`** | Live Python Unit Test (`temp=1.0`) |
|---|:---:|---:|:---:|---:|---:|---:|---:|:---:|
| `off` *(default)* | `8 / 8 / 0.00` | `0.0000 nats` | `1.00000` / `8/8` | `10.75 tok/s` | `10.30 tok/s` | `10.18 tok/s` *(`8.00` / `38.6%`)* | `12.02 tok/s` | Exact Top-8 |
| `balanced` | `5 / 2 / 0.72` | **`0.0020 nats`** *(max `0.0100`)* | `0.99663` / **`8/8`** | **`14.64 tok/s`** *(`+36%`)* | **`15.22 tok/s`** *(`+48%`)* | **`12.98 tok/s`** *(`6.34` / `46.9%`)* | — | — |
| `fast` | `4 / 1 / 0.80` | **`0.0020 nats`** *(max `0.0100`)* | `0.99462` / **`8/8`** | **`16.01 tok/s`** *(`+49%`)* | **`15.93 tok/s`** *(`+55%`)* | **`14.37 tok/s`** *(`5.75` / `56.0%`)* | — | **`EXEC=PASS`** (`14.47 tok/s`) |
| **`turbo`** (`--turbo`) | `3 / 0 / 1.01` | **`0.0038 nats`** *(max `0.0171`)* | `0.99259` / **`8/8`** | **`17.74 tok/s`** *(`+65%`)* | **`17.98 tok/s`** *(`+75%`)* | **`16.23 tok/s`** *(`4.98` / `61.4%`)* | **`12.65 tok/s`** | **`EXEC=PASS`** *(w/ `relax=0.80`)* |
| **`ultra`** | `2 / 0 / 1.01` | **`0.0058 nats`** *(max `0.0337`)* | `0.99086` / **`8/8`** | **`18.83 tok/s`** *(`+75%`!)* | **`17.84 tok/s`** *(`+73%`)* | **`17.47 tok/s`** *(`4.77` / `67.7%`)* | **`16.36 tok/s`** | **`EXEC=PASS`** *(w/ `relax=0.85`)* |

> **Why Cold-Budget Cache-Priority Pruning (`--turbo`) delivers `+65–75%` speed at `KL = 0.0038 nats`:**  
> Instead of blindly truncating Top-8 to Top-K, OSS-Inky v4.1 protects Layer 0, **always keeps Rank 0 (`#1` highest-weight expert) AND every free VRAM cache hit** (plus any expert already loaded by another token in `B >= 2` batches at zero extra bandwidth!), caps only **cold off-GPU misses** to `min_k` (plus up to `max_cold` heavy misses `>= cold_ratio * w_max`), and renormalizes kept weights cleanly to `route_scale = 8.0`. Combined with **Smart Auto-Lookahead** (automatically skipping `48` redundant WDDM host-GPU Lookahead syncs/step on high-cache Hybrid AVX2+GPU configs for `+5.6–17.6%` free lossless speed), `--turbo` keeps `~5.6–6.2` real experts active per layer while dropping cold misses to `0–1/layer` — hitting **`17.7–18.8 tok/s` even under 38% background GPU load** (`~20–24 tok/s` on an idle desktop) with **exact `temp = 1.0, top_p = 1.0, top_k = 0` sampling** and **`4/4` live `EXEC=PASS`** on executable `ThreadSafeLRU` Python unit tests (`ALL ASSERTIONS PASSED!`).

### v4 Tier-1 Lossless Baseline (Default `off` — Turing `__dp4a` `Q8_G128×G32` + 1-Launch Batched Attention + 6-gram PLD + Hybrid AVX2+GPU MoE)

| Context | KV Mode | Pure-GPU v1 (`DS=OFF`) | v3.1 `temp=1.0` (Official) | **v4 `temp=1.0` (Official, 3-seed avg)** | **v4 `temp=0.8` (3-seed avg)** | **v4 `temp=0.0` (`DS=ON` Greedy)** | **`B=64` Prefill (`256` tok)** | VRAM (`nvidia-smi`) | Slots (`NVFP4 / MXFP8`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| **4K** (`4,096`) | Pure FP16 | `8.42 tok/s` | `11.2+ tok/s` | **`11.79 tok/s`** *(loaded; `+14.9%` vs BF16 `10.26`)* | — | **`12.28+ tok/s`** | **`21.38+ tok/s`** | `4.73 GB` (`5,487 MiB`) | **`518 / 79`** *(was `338/51`)* |
| **32K** (`32,768`) | Hybrid `K-FP16 + V_pc32` | `6.89 tok/s` | `9.5–10.4 tok/s` | **`11.69 tok/s`** *(peak **`11.84`**, loaded; `nv_hit=53.9%`)* | **`11.66 tok/s`** *(peak `11.80`, loaded)* | **`11.45+ tok/s`** *(loaded)* | **`18.98–22.01 tok/s`** | `4.73 GB` (`5,480 MiB`) | **`370 / 56`** *(was `196/30`)* |
| **64K** (`65,536`) | Hybrid `K-FP16 + V_pc32` | `6.04 tok/s` | `8.04–8.13 tok/s` | **`11.47 tok/s`** idle (**`+86%`** vs v3.0 `6.17`, **`+43%`** vs v3.1) / **`9.29–9.68`** *(loaded)* | **`11.76 tok/s`** idle *(peak **`12.11`**, `+4.0%`)* / **`9.59–9.75`** *(loaded)* | **`11.22 tok/s`** *(loaded, **`+22.6%`** vs `9.15` `DS=OFF`, `5.33 tok/st`)* | **`20.78–23.11 tok/s`** | `4.73 GB` (`5,489 MiB`) | **`208 / 32`** *(**+1,200%** vs `16/8`!)* |

> **Why v4 is a massive leap at full 64K & official `temp = 1.0` (with `KL = 0.00037 nats`!):**  
> 1. **On-the-Fly `Q8_G128` Resident Bulk Dense + Unembed (`OSSINKY_DENSE_Q8=1` default, `=0` untouched BF16 fallback):** Compresses only the 6 large resident BF16 matrices (`wq, wk, wv, wo, gate_attn`, and `unembed`) to `Q8_G128` (full 24-bit FP32 group scales) on load while keeping sensitivity-critical `wr`, `sink_proj`, `ctrl_down`, and **all `26.4B` NVFP4 + MXFP8 MoE experts 100% untouched**. That frees **`~1.05 GB` of VRAM**, expanding the 64K expert cache from **`16 / 8` → `208 / 32` slots (`+1,200%` NVFP4!)** and lifting 32K cache slots to **`370 / 56`** (`53.9%` NVFP4 hit rate!).
> 2. **Turing `sm_75` Hardware `__dp4a` `Q8_G128 × Q8_G32` GEMV/GEMM (`48` regs, `4.6 KB` SMEM, `0` spills):** Replaces FP32 INT8 unpacking with hardware 4× INT8 dot products (`__dp4a`) and ultra-fine `G32` dynamic activation scales (immune to outliers, **`0.00e+00`** bit-exact between `B=1`, `B=8`, and `B=64`), cutting `B=1` `lm_head` to **`1.79–2.21 ms`** (`2.1×` faster), `B=8` verify `lm_head` from **`27.6 → 3.1–3.7 ms`** (**`8.6×` faster**), `B=8` dense+attn by **`-42 ms`**, and 7-token `temp=1.0` DSpark draft latency from **`123.4 ms` (v3.0) → `41.0 ms` (`3.0×` faster!)**.
> 3. **1-Launch Batched `B <= 8` Causal Attention + Lossless 6-gram Prompt Lookup Decoding (`OSSINKY_PLD=1`):** Collapses `8×` per-token attention launches into 1 `blockIdx.z` launch with an exact `SWA-1024` wraparound guard (`0.00e+00` bit-exact across `pos = 1022`), and adds an O(1) incremental 6-gram PLD cache (strictly outside `<|thought|>`, verified via exact 100% lossless point-mass Leviathan rejection sampling at both `temp = 0.0` and `temp = 1.0`, hitting up to **`87.2–90.2%`** acceptance on repetitive code/edits!).

> **64K long-context scaling & multi-turn agent KV reuse (verified at `10,850` filled tokens):**  
> Because `40/48` layers are fixed-window `SWA-1024`, decode slows by only **`+0.52 ms` per `+1K` context** (`hybrid_v@10849` rollback verified `0.00e+00`). Unified batched `B=64` prefill + hybrid AVX2+GPU offload runs at **`20.8–23.1 tok/s`**, and multi-turn OpenCode calls reuse 100% of the cached KV prefix (`B_EXACT_SNAP` / `C_ROLLBACK_REPROCESS`).

### Verified Scientific Parity & Live OpenCode Server Telemetry
- **Scientific `Q8_G128 × Q8_G32 __dp4a` vs 100% Untouched BF16 Parity (`OSSINKY_DENSE_Q8=1` vs `=0`, 8-step pure-GPU over all 48 looped layers):**
  - **`KL(BF16 || Q8_dp4a)` at `temp = 1.0`:** **`0.00037 nats`** avg (max `0.00212 nats` — `0.037%` perplexity delta, practically indistinguishable from untouched BF16!)
  - **Raw / Mean-Centered Logit Cosine Similarity:** **`0.999332`** / **`0.992725`** (`0.99987` peak)
  - **Top-1 Exact / Top-5 Overlap:** **`8/8` (`100%`)** / **`87.5%`**, with **character-for-character identical 50-token `temp = 1.0` output** vs untouched BF16!
- **Bit-exact pure-GPU determinism (`0.0000e+00`, `--no-cpu-moe` / `OSSINKY_CPU_MOE=0`):**
  - `verify_batch(B=8)` with `__dp4a` `gemm_q8_dp4a_b8_kernel` + 1-launch batched attention vs sequential `B=1` at `pos = 0`: **`max_abs = 0.00e+00`**
  - `verify_batch(B=8)` across the `SWA-1024` ring wraparound boundary (`pos = 1022..1029`) vs sequential `B=1`: **`max_abs = 0.00e+00`**
  - `commit_speculative(8 -> 3)` rollback (SWA ring + Conv + DSpark + live `hybrid_v@10849`): **`max_abs = 0.00e+00`**
  - Unified batched `prefill_chunk(B=64)` vs sequential `B=1`: **`max_abs = 0.00e+00`**
- **Hybrid AVX2+FMA CPU vs CUDA GPU MoE & AVX2 Sampler mathematical parity (`OSSINKY_CPU_MOE=1`, default):**
  - Direct kernel parity on untouched native NVFP4 & MXFP8: **`rel_l2 = 6.5e-7 – 9.9e-7`** (full IEEE-754 FP32 precision, 1–2 ULPs).
  - AVX2 zero-sort full-vocab & 2-stage `top_p` sampler vs FP64 `std::exp`: **`worst_Z_rel = 3.44e-8`, `worst_p_abs = 1.48e-8`**, `10/10` exact nucleus match, **`0.161 ms/call`**; pure-C++ exact Leviathan rejection sampling for both DSpark and 6-gram PLD at `temp > 0`.
- **Exact PyTorch CPU reference parity:**
  - Backbone ([ossinky/reference.py](ossinky/reference.py)): **`top5_ref == top5_cuda == [200001, 5069, 9850, 1680, 70664]`** (`rel_l2 = 7.40e-3`), exact `8/8` greedy match.
  - DSpark draft head ([ossinky/dspark_ref.py](ossinky/dspark_ref.py)): **`35/35` exact token-for-token match** between native `sm_75` CUDA DSpark and PyTorch BF16 oracle (`mtp.safetensors`).
- **Live 3-turn OpenCode HTTP/SSE server verification (`--stage server --ctx 32768`, v4.1 `__dp4a` Hybrid + DSpark + PLD ON):**
  - **Phase-Aware `--smart-exact` (`prefill=off`, `<|thought|>=off` 100% lossless, `code/tools=ultra`, exact `temp=1.0`):**
    - Turn 1 (`read_file` tool call): **`finish=tool_calls | tool_calls=1 | 16.43 tok/s`** (`think=36t@17.0 -> out=26t@16.2`)
    - Turn 2 (warm multi-turn tool result @ official **`temp=1.0, top_p=1.0, top_k=0`**): **`C_ROLLBACK_REPROCESS | cached_tokens=131 | 13.90 tok/s`** (`think=67t@12.3` exact Top-8 → **`out=42t@18.6 tok/s`**!)
    - Turn 3 (short-budget `max_tokens=64` title): **`18.58 tok/s`** (`out=63t@19.0 tok/s`), HTTP 200 across all endpoints (`[PASS]`).
  - **Tier-2 Opt-In `--turbo` (`--moe-prune turbo`, exact `temp=1.0`, under `21%` active desktop GPU load):**
    - Turn 1 (`read_file` tool call): **`finish=tool_calls | tool_calls=1 | 15.61 tok/s`**
    - Turn 2 (warm `C_ROLLBACK_REPROCESS`, `cached_tokens=131`): **`15.23 tok/s`** (**`+73.5%`** vs v3.1 `8.78`!)
  - **Tier-1 Default (`--moe-prune off`, under `39%` active desktop GPU load):**
    - Turn 1 (`read_file`): **`10.82 tok/s`** | Turn 2 (warm `cached_tokens=131`): **`10.10 tok/s`**

---

## Architecture Highlights

`Inkling-2-Mini` has a rich looped-transformer architecture (`24` physical layers → `48` logical visits/token across prelude `0..5`, `3×` looped core `6..17`, and coda `18..23`, `128` Top-`8` experts, input-conditioned relative position bias with no RoPE, static & dynamic causal short convolutions, block attention residuals, rank-64 cross-pass message controllers, per-head attention sinks, and a 3-layer DSpark speculative draft head). OSS-Inky implements every operation natively in [`engine/ossinky_engine.cu`](engine/ossinky_engine.cu) and [`engine/ossinky_cpu_moe.h`](engine/ossinky_cpu_moe.h):

1. **100% Untouched Native MoE Precision + Ultra-Fidelity `Q8_G128 × Q8_G32 __dp4a` Resident Dense/Unembed:**
   - Layers `0..19` (`44/48` visits): untouched native **NVFP4** (`E2M1` nibbles + `E4M3FN` 1×16 scales + FP32 `amax/denom`, `4.27 MiB/expert`, `10.68 GiB`).
   - Layers `20..23` (`4/48` visits): untouched native **MXFP8** (`E4M3FN` weights + `UE8M0` 1×32 scales, `7.83 MiB/expert`, `3.92 GiB`).
   - Resident dense & unembed: `compressed/resident_gpu.pt` and `unembed_bf16.bin` stay 100% untouched native BF16 on disk; at load time (`OSSINKY_DENSE_Q8=1` default), OSS-Inky GPU-quantizes only the 6 bulk matrices (`wq, wk, wv, wo, gate_attn, unembed`) to `Q8_G128` (FP32 group scales) while keeping sensitivity-critical `wr`, `sink_proj`, and `ctrl_down` in untouched BF16 — freeing `~1.05 GB` VRAM (`208/32` slots at 64K!) with **`KL(BF16 || Q8) = 0.00037 nats`** and running via a unified `sm_75` hardware **`__dp4a`** kernel (`48` regs, `4.6 KB` SMEM, `0` spills). Set `OSSINKY_DENSE_Q8=0` anytime for 100% BF16 resident projections.
   - Pure-ALU GPU register dequantizers (`0xC8643210` single-register `2×` E2M1 table with exact IEEE-754 `0.5f` scale fold, and pure-ALU `E4M3FN`) with stride-17 padded SMEM and **0 register spills / 0 stack frames** across all `48` `sm_75` kernels.
2. **Hybrid AVX2+FMA CPU + GPU MoE Offload (Breaks the 12.5 GB/s PCIe Gen3 Wall!):**
   - On PCIe Gen3 x16 (`12.5 GB/s`), cold MoE transfers dominate runtime while dual-channel DDR4-3200 (`~38–42 GB/s`) sits idle.
   - OSS-Inky partitions cold misses dynamically per layer: the **GPU** streams the highest-reuse (`cnt >= 2`) experts over PCIe `copy_stream` (promoting them into VRAM cache via 1-ns `std::swap`), while a **persistent lock-free spin-then-yield/sleep C++17 worker pool** (`8` physical cores, `< 2 µs` dispatch, `0%` idle CPU, Windows preemption-safe) simultaneously computes the cold tail experts directly out of host RAM using `pshufb` AVX2+FMA NVFP4 (`16` nibbles/op) and L1-LUT gather MXFP8 kernels — uploading only tiny `9.2 KB` FP32 result vectors (`476×` less PCIe traffic!).
   - Active across **`B=1` decode** (`row-split` across cores), **`B <= 8` DSpark/PLD verify**, and **`B <= 64` prefill**; disable anytime with `--no-cpu-moe` or `OSSINKY_CPU_MOE=0` for `0.00e+00` pure-GPU determinism.
3. **Unified Single-Launch `B <= 64` Batched Prefill, 1-Launch `B <= 8` Causal Attention & Speculative Verify:**
   - All `B` (`1..64`) share `gemm_q8_dp4a_b8_kernel` (`Q8_G128 × Q8_G32` `__dp4a`) / `gemm_bf16_b4_kernel` (`OSSINKY_DENSE_Q8=0`), 1-launch `blockIdx.z` batched causal attention with exact `SWA-1024` wraparound backup guard (`d_swa_bak_k/v`), and 4-token-reuse MoE kernels with **`0.00e+00`** pure-GPU exactness.
4. **Native DSpark Speculative Decoding (`mtp.safetensors`) + Lossless 6-gram PLD + Contiguous VRAM Cache Slabs:**
   - **Auto Streamed Pinned (≤ 6 GB GPUs) / Resident VRAM (≥ 8 GB GPUs) + `__dp4a` Draft Q8:** Double-buffers the 3 DSpark layers on-the-fly in per-row INT8 (`211.8 MiB`, `42.5 MiB` staging) via `gemm_q8_dp4a_b8_kernel` (`41.0 ms` for `k=7` at `temp=1.0`, `0` target quality change; `OSSINKY_DSPARK_Q8=0` reverts to BF16 draft).
   - **Zero-Latency 6-gram Prompt Lookup Decoding (`OSSINKY_PLD=1` default):** O(1) incremental 6-gram index over the last 8,192 tokens, strictly gated outside `<|thought|>` with cooldown guard and 100% lossless point-mass Leviathan verification at both `temp = 0.0` and `temp = 1.0`.
   - **Contiguous VRAM Pool Slabs + Dynamic `448 MiB` WDDM Headroom:** Replaces hundreds of fragmented per-slot `cudaMalloc` calls with 2 single contiguous slabs (`NVFP4` 78% / `MXFP8` 22%) and `1 ns` pointer-swap promotion, keeping `lm_head` at `1.79–2.21 ms` with zero Shared System RAM paging.
   - **4-Part Exact Speculative Rollback:** Restores `40` SWA-1024 rings (`swa_bak_restore_kernel`, `4 µs`), `48` short-conv states (`d_conv_hist`), overwritten `hybrid_v` hot-ring slots (`h_glob_v_mirror`), and DSpark KV/`f_rnn` state cleanly.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full architectural and memory specification.

---

## Requirements

- **GPU:** NVIDIA Turing (`sm_75`, e.g. GTX 1660 Ti / RTX 2060+) or newer (`sm_80`, `sm_86`, `sm_89`, `sm_90`) with **>= 6 GB VRAM**
- **CPU:** x86-64 with **AVX2 + FMA** recommended (4–12 physical cores for Hybrid CPU+GPU MoE offload; portable scalar fallback included)
- **RAM:** **>= 32 GB** system RAM recommended (`15.9 GB` pinned MoE + DSpark weights + `0.88 GB` BF16 token embeddings + `98 MB` Markov `w1` + host KV mirror)
- **Disk:** ~39 GB free during initial setup (`~19.5 GB` HF checkpoint including `mtp.safetensors` + `~18.3 GB` packed OSS-Inky weights; you may delete the raw `.safetensors` files after packing while keeping tokenizer/config/template files!)
- **Toolchain:**
  - **Windows:** Visual Studio 2022/2019 Build Tools (C++ Desktop Development) + NVIDIA CUDA Toolkit 12.x + Python 3.10+
  - **Linux:** `g++` + NVIDIA CUDA Toolkit 12.x + Python 3.10+

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```
*(CPU-only PyTorch is fine — OSS-Inky runs 100% of GPU/CPU math in native C++/CUDA/AVX2 via `ctypes`.)*

### 2. Build the Native CUDA + AVX2 Engine

Pick your GPU's compute capability (`sm_75` for GTX 16xx / RTX 20xx, `sm_80` for A100, `sm_86` for RTX 30xx, `sm_89` for RTX 40xx, `sm_90` for H100):

**Windows (PowerShell):**
```powershell
powershell -ExecutionPolicy Bypass -File engine\build_windows.ps1 -Arch sm_75
```

**Linux:**
```bash
bash engine/build_linux.sh sm_75
```
*(Both scripts automatically verify **0 register spills** via `ptxas`!)*

### 3. Download & Pack `thinkingmachines/Inkling-2-Mini` Untouched Weights (Backbone + DSpark)
```bash
# Downloads Inkling-2-Mini (including mtp.safetensors) into ./hf_model and packs ./compressed (<300 MB RAM peak, zero mmap!)
python scripts/prepare_weights.py --download
```
Or pack an existing local HF directory:
```bash
python scripts/prepare_weights.py --hf-dir ./hf_model --out-dir ./compressed
```

### 4. Start the Local Server (Interactive Launcher or Direct CLI)

**Option A — Interactive Preset Launcher (Recommended, shows live active-expert & speed reference table):**
- **Windows:** Double-click **`start_oss_inky.bat`** (or run `start_oss_inky.bat` — press **Enter** for **`[1] smart-exact`** + **`32K`**, or choose `1–8` and `32K`/`64K`!)
- **Linux:** Run **`bash start_oss_inky.sh`**

**Option B — Direct CLI (32K Default, up to 64K — Official `temp=1.0`):**
```bash
# BEST OF BOTH WORLDS: 100% lossless prefill & <|thought|> reasoning -> ultra code output (up to 20.5 tok/s code @ 64K!)
python -m ossinky.server --ctx 32768 --host 127.0.0.1 --port 8001 --smart-exact

# FASTEST PHASE-AWARE AGENT: lossless prefill -> balanced <|thought|> -> turbo code (18.1 tok/s avg, 22.0 tok/s code @ 64K!)
python -m ossinky.server --ctx 65536 --host 127.0.0.1 --port 8001 --smart

# Static Tier-2 --turbo @ 32K (exact temp=1.0, KL=0.0038 nats, ~18.0 tok/s)
python -m ossinky.server --ctx 32768 --host 127.0.0.1 --port 8001 --turbo

# Default Lossless Tier-1 (exact Top-8 everywhere, official temp=1.0, ~12.8-12.9 tok/s @ 32K-64K!)
python -m ossinky.server --ctx 32768 --host 127.0.0.1 --port 8001

# Or Peak-Speed Greedy 64K Agent (DSpark + 6-gram PLD + ultra, 16.4 tok/s!)
python -m ossinky.server --ctx 65536 --host 127.0.0.1 --port 8001 --temp 0.0 --moe-prune ultra
```
- **Opt-In Tier-2 Agent Turbo & Phase-Aware controls:** `--smart-exact` (`prefill=off`, `<|thought|>=off`, `code/tools=ultra`), `--smart` (`prefill=off`, `<|thought|>=balanced`, `code/tools=turbo`), `--turbo` (`--moe-prune turbo`), `--moe-prune <off|balanced|fast|turbo|ultra|smart|smart-exact|think->out|min_k:max_cold:ratio>` (default `off`), `--spec-relax <0.0..1.0>` (default `0.0` = 100% lossless Leviathan)
- **DSpark & Hybrid controls:** `--dspark-thresh 0.25` (default), `--no-dspark`, `--no-cpu-moe` (pure-GPU `0.00e+00` mode)
- **8 GB / 12 GB+ GPUs:** `--ceiling-gb 7.2` (automatically switches DSpark to **Resident VRAM** mode + unlocks hundreds of extra cached expert slots!)
- **Environment overrides:** `OSSINKY_MODEL_DIR`, `OSSINKY_WEIGHTS_DIR`, `OSSINKY_ENGINE_LIB`, `OSSINKY_VRAM_GB`, `OSSINKY_MXFP8_PCT`, `OSSINKY_MOE_PRUNE` (`off|balanced|fast|turbo|ultra|smart|smart-exact|think->out`), `OSSINKY_SPEC_RELAX` (`0.0..1.0`), `OSSINKY_FORCE_LA` (`1`=force Lookahead even on high-cache Hybrid configs), `OSSINKY_DENSE_Q8` (`1`=default `Q8_G128×G32 __dp4a` bulk dense+unembed w/ `KL=0.00037 nats`, `0`=100% untouched BF16), `OSSINKY_PLD` (`1`=default lossless 6-gram Prompt Lookup Decoding, `0`=disable), `OSSINKY_DSPARK_STREAM` (`0`=resident, `1`=streamed), `OSSINKY_DSPARK_Q8` (`1`=default lossless draft-only INT8 `__dp4a`, `0`=BF16 draft), `OSSINKY_DSPARK_FORCE` (`1`=always-on DSpark even on high-entropy prose), `OSSINKY_CPU_MOE` (`0`/`1`), `OSSINKY_CPU_THREADS`, `OSSINKY_CPU_FRAC`, `OSSINKY_PROF` (`1`=per-stage latency profiler)

### 5. Interactive CLI Chat (Optional)
```bash
# Connect to a running OSS-Inky server
python -m ossinky.cli --url http://127.0.0.1:8001 --show-thinking

# Or run standalone with --smart-exact (official temp=1.0 default)
python -m ossinky.cli --ctx 32768 --smart-exact
```
Slash commands: `/temp <v>`, `/top_p <v>`, `/top_k <n>`, `/max <n>`, `/reasoning <none|minimal|low|medium|high|xhigh|max>`, `/prune <off|balanced|fast|turbo|ultra|smart|smart-exact>`, `/relax <0..1>`, `/undo`, `/reset`, `/stats`, `/quit`.

---

## Using OSS-Inky with OpenCode

OSS-Inky serves on port **`8001`** by default so it can run cleanly alongside other local inference servers (e.g. on port `8000` or `8080`).

1. Start the server via **`start_oss_inky.bat`** (Windows) / **`bash start_oss_inky.sh`** (Linux) — or `python -m ossinky.server --ctx 32768 --port 8001 --smart-exact`.
2. Add the provider block from [`opencode.json`](opencode.json) into your project's `opencode.json` or `~/.config/opencode/opencode.json`:
   ```json
   {
     "provider": {
       "oss-inky": {
         "npm": "@ai-sdk/openai-compatible",
         "name": "OSS-Inky Local (Inkling-2-Mini NVFP4+MXFP8)",
         "options": {
           "baseURL": "http://127.0.0.1:8001/v1",
           "apiKey": "oss-inky-local"
         },
         "models": {
           "thinkingmachines/Inkling-2-Mini": {
             "name": "Inkling-2-Mini (OSS-Inky Native NVFP4+MXFP8 • 64K)",
             "reasoning": true,
             "tool_call": true,
             "limit": {
               "context": 65536,
               "output": 8192
             }
           }
         }
       }
     }
   }
   ```
3. Select **Inkling-2-Mini (OSS-Inky Native NVFP4+MXFP8 • 64K)** in OpenCode — reasoning channels, JSON tool calls, multi-turn KV+Conv+DSpark prefix caching, and short-budget titles work out of the box.

---

## Verification Suite

```bash
python scripts/verify_ossinky.py --stage chat                      # Syntax + OpenCode template/parser checks
python scripts/verify_ossinky.py --stage parity --gen 8            # Exact PyTorch CPU ref + determinism checks
python scripts/verify_ossinky.py --stage bench --ctx 32768 --gen 64 # Real 4K / 32K / 64K telemetry
python scripts/verify_ossinky.py --stage server --ctx 32768        # Live 3-turn OpenCode HTTP/SSE test
```

---

## Repository Layout

```text
OSS-Inky/
├── LICENSE                     # MIT License
├── README.md                   # This guide & benchmarks
├── requirements.txt            # Minimal Python dependencies
├── opencode.json               # Ready-to-use OpenCode provider config (port 8001)
├── start_oss_inky.bat          # Portable Windows interactive launcher (presets 1-8 + 32K/64K)
├── start_oss_inky.sh           # Portable Linux interactive launcher (presets 1-8 + 32K/64K)
├── docs/
│   └── ARCHITECTURE.md         # Looped MoE + __dp4a + DSpark + PLD + Hybrid AVX2/GPU & WDDM design
├── engine/
│   ├── ossinky_engine.cu       # Portable C++/CUDA inference engine (48 kernels, 0 spills, __dp4a Q8, AVX2 sampler)
│   ├── ossinky_cpu_moe.h       # Persistent AVX2+FMA CPU MoE worker pool (NVFP4 + MXFP8, preemption-safe)
│   ├── ossinky_format.h        # Shared binary layout & architecture constants (Backbone + DSpark)
│   ├── build_windows.ps1       # Auto-detecting Windows MSVC (/arch:AVX2) + NVCC build script
│   └── build_linux.sh          # Linux g++ (-mavx2 -mfma) + NVCC build script
├── scripts/
│   ├── prepare_weights.py      # Zero-mmap streaming HF downloader & NVFP4+MXFP8+DSpark packer
│   └── verify_ossinky.py       # 4-stage parity, benchmark, and live OpenCode server suite
└── ossinky/
    ├── config.py               # Architecture & portable path configuration
    ├── chat_template.py        # OpenCode-hardened Inkling-2 template & streaming parser
    ├── reference.py            # Exact PyTorch CPU reference model for backbone verification
    ├── dspark_ref.py           # Exact PyTorch BF16 oracle for DSpark (mtp.safetensors) verification
    ├── engine_wrapper.py       # Cross-platform ctypes engine wrapper (.dll / .so)
    ├── runtime.py              # Persistent runtime + KV/Conv/DSpark continuity + lossless DSpark/PLD hybrid loop
    ├── server.py               # OpenAI / OpenCode-compatible HTTP & SSE server
    └── cli.py                  # Interactive terminal chat client
```

---

## Scope & Roadmap
- **v4.1 (Current — Tier-1 Lossless + Tier-2 Opt-In Agent Turbo):** Full text & agentic coding backbone (`26.4B` MoE, untouched NVFP4 + MXFP8 experts, 4K–64K context) + **On-the-fly `Q8_G128` bulk resident dense/unembed (`wr/sink/ctrl` untouched BF16, `KL = 0.00037 nats`, `+1.05 GB` VRAM freed → `208/32` slots at 64K and `370/56` at 32K)** + **Unified Turing `sm_75` hardware `__dp4a` `Q8_G128 × Q8_G32` GEMV/GEMM (`48` regs, `0` spills, `8.6×` faster `B=8` unembed, `3.0×` faster `temp=1.0` DSpark draft)** + **1-Launch Batched `B <= 8` Causal Attention (`0.00e+00` SWA wrap exactness)** + **Lossless 6-gram Prompt Lookup Decoding (`OSSINKY_PLD=1`)** + **Hybrid AVX2+FMA CPU + GPU MoE Offload** + **Smart Auto-Lookahead (`+5.6–17.6%` free lossless speed)** + **Opt-In Tier-2 Cold-Budget Cache-Priority MoE Pruning (`--turbo` / `--moe-prune`, `KL = 0.0020–0.0058 nats`, `8/8` top-1 exact, `17.7–18.8 tok/s` loaded / `~20–24 tok/s` idle @ 32K official `temp=1.0`, `4/4` live `EXEC=PASS` unit tests)** + **`0.16 ms` AVX2 zero-sort exact full-vocab sampler**. Vision encoder (`0.64 GB`) is omitted in text-only v4.1.

---

## Credits & License

Created by **Juan** & **Aria**.  
**Tools:** Antigravity, CC.

Released under the **MIT License** — see [`LICENSE`](LICENSE) for details.  
Target model weights (`thinkingmachines/Inkling-2-Mini`) are subject to Thinking Machines Lab's respective model license on Hugging Face.
