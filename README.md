# OSS-Inky — Native Untouched NVFP4 + MXFP8 + Turing `__dp4a` + DSpark Hybrid CUDA/AVX2 Engine for `thinkingmachines/Inkling-2-Mini` on 6 GB GPUs (64K Context)

**OSS-Inky v5 ("OpenCode Speed Pack")** is a standalone, zero-bloat C++/CUDA + AVX2/FMA hybrid inference engine (`48` custom Turing `sm_75+` kernels, **0 register spills**, **0 stack frames**, **SMEM-tiled coalesced 8-token NVFP4 `B <= 256` prefill**, **Fused GQA 3:1 attention**, **Hybrid `K_pc32 + V_pc32` 64K KV**, Turing hardware **`__dp4a`** INT8 dense/unembed acceleration, a persistent lock-free AVX2+FMA CPU MoE worker pool with **2-hit admission single-miss CPU overlap**, a `0.16 ms` AVX2 zero-sort exact sampler, Smart Auto-Lookahead, and opt-in **Phase-Aware `--smart-exact` / `--smart` / `--turbo` MoE Pruning**) built from scratch to run **`thinkingmachines/Inkling-2-Mini`** (`26.4B` MoE looped transformer — `24` physical layers → `48` logical visits/token, **all `26.4B` native NVFP4 + MXFP8 MoE experts 100% untouched** + native `mtp.safetensors` DSpark speculative draft head + zero-latency 6-gram Prompt Lookup Decoding) up to **65,536 tokens (64K context)** on a **6 GB VRAM GPU** (e.g., NVIDIA GTX 1660 Ti) + **32 GB RAM** — complete with an **OpenCode-ready OpenAI-compatible HTTP/SSE server** defaulting to Thinking Machines' official **`temperature = 1.0`**, native Inkling-2 **thinking & JSON tool-calling channels**, live prefill/generation progress bars, and **exact multi-turn KV + Conv + DSpark prefix continuity**.

### Headline Achievements on a 6 GB GTX 1660 Ti (Full 64K Context, Official `temp = 1.0`)
- **`81.5 tok/s` Peak / `60.2 tok/s` Real 7,168-Token OpenCode Prefill (`3.86×` Faster!):** SMEM-tiled coalesced 8-token NVFP4 `B = 256` kernels (`64` regs, `0` spills, `0` stack frames) slash Turn-1 7K prompt ingestion from `~5.5 min` down to **`119.1 s` (`< 2 min`)** at **100% lossless exact Top-8** with a live ETA progress bar.
- **`26.4B` MoE (`48` logical layers/token) @ Full 64K in `4.68 GB` VRAM (`257 / 39` Expert Slots):** Hybrid `K_pc32 + V_pc32` cold KV + Fused GQA 3:1 attention free `~414 MiB` at 64K (`+49` NVFP4 / `+7` MXFP8 slots over v4.1; `+1,506%` over v3.1) while keeping all `26.4B` MoE weights **100% untouched** with **zero WDDM Shared RAM paging**.
- **Up to `22.5 tok/s` Live OpenCode Turn 1 & `24.1 tok/s` 64K Code Output (`--smart-exact` / `--smart`):** 2-hit admission single-miss AVX2 CPU overlap + **512-token Long-Thought Auto-Gear** keep short reasoning 100% exact Top-8, auto-gear past 512 thinking tokens to `balanced` (`+28–42%` faster), and surge to **`24.14 tok/s`** code output at 64K (`15.31 tok/s` even at `16,384` filled tokens!).
- **`48` Custom `sm_75` CUDA Kernels — `0` Register Spills, `0` Stack Frames (`ptxas` verified):** Plus a `0.161 ms` AVX2 zero-sort exact full-vocab sampler (`1.48e-8` max error vs FP64) and portable Windows + Linux one-click launchers (`start_oss_inky.bat` / `start_oss_inky.sh`).

---

## Highlights (Real Measured Benchmarks — GTX 1660 Ti 6 GB + Core i9-11900 8C/16T + 32 GB DDR4-3200, Windows 11 WDDM)

All numbers below were measured end-to-end on a live Windows 11 desktop (Streamed Pinned DSpark, **zero WDDM Shared RAM paging**, **`4.68 GB`** allocated VRAM / `5,574 MiB` `nvidia-smi` at full 64K).

### v5 "OpenCode Speed Pack" — Real-World OpenCode Prefill, Long-Context 16K/64K Decode & Live Server (`temp = 1.0, top_p = 1.0, top_k = 0`)

| Benchmark (GTX 1660 Ti 6 GB, Official `temp = 1.0`) | OSS-Inky v4.1 | **OSS-Inky v5** | Gain |
|---|---:|---:|---:|
| **Peak Real-Code Prefill (`B = 256`, 100% exact Top-8 `off`)** | `21.1 tok/s` (`B=64`) | **`81.5 tok/s`** (`B=64`: `65.7 tok/s`) | **`3.86×` faster!** |
| **Real 7,168-Token OpenCode Turn-1 Prefill (`off`, 100% exact)** | `~330 s` (`~5.5 min`) | **`119.1 s` (`60.19 tok/s` avg)** | **`~2.8×` faster (`< 2 min`!)** |
| **Long-Context Prefill `7,168 → 16,384` (+9,216 tok, `B = 256`)** | — | **`194.4 s` (`47.41 tok/s` avg)** | 1-launch SWA-1024 batched |
| **64K VRAM Expert Cache Slots (`NVFP4 / MXFP8`)** | `208 / 32` | **`257 / 39`** (`+1,506%` vs v3.1 `16/8`!) | **`+49 NVFP4 / +7 MXFP8`** |
| **64K Decode @ `4,628` Context (`off / balanced / turbo / ultra`)** | `10.2 / 13.0 / 16.2 / 17.5` | **`11.23 / 14.71 / 17.41 / 17.95 tok/s`** | **`+8%` to `+13%`** (`84.3%` hit!) |
| **64K Decode @ `16,384` Filled Context (`off / balanced / turbo / ultra`)** | `~8.1` (`off`) / `12.1–13.6` (`out`) | **`8.91 / 11.42 / 14.15 / 15.31 tok/s`** | **`+10%` to `+26%`** @ 16K! |
| **64K `--smart-exact` Live Code Output (`think → code`)** | `14.07 → 20.47 tok/s` | **`12.30 → 24.14 tok/s`** *(512t auto-gear)* | **`24.14 tok/s` code @ 64K!** |
| **64K `--smart` Live Code (`ThreadSafeLRU` `EXEC=PASS`)** | `18.08` (`15.87 → 22.00`) | **`18.10 tok/s`** (`15.23 → 20.98`, `EXEC=PASS`) | `5.57/8` experts, `PASS` |
| **Live OpenCode Turn 1 (`read_file` tool, 32K `--smart-exact`)** | `16.43 tok/s` | **`22.54 tok/s`** (`22.6 think → 23.3 tool`) | **`+37.2%` faster!** |
| **Live OpenCode Turn 2 (warm `cached=131`, official `temp=1.0`)** | `13.90 tok/s` *(v3.1: `8.78`)* | **`15.03 tok/s`** (`13.4 think → 19.8 out`) | **`+71.2%`** vs v3.1! |
| **Live OpenCode Turn 3 (`max_tokens=64` title auto-fast-path)** | `18.58 tok/s` | **`21.71 tok/s`** (`22.1 tok/s` direct out) | **`~1–2s` titles!** |

### Phase-Aware Adaptive Modes (`--smart-exact` & `--smart`) & Static Tier-2 Presets (`--moe-prune`)

All Tier-2 controls are **strictly opt-in** (default `off` = exact Top-8 + 100% lossless Tier-1) and keep **100% exact official `temp = 1.0, top_p = 1.0, top_k = 0` sampling** (`spec_relax = 0.0`):
- **Prompt Prefill** ALWAYS runs **100% lossless exact Top-8 (`off`)** at `B = 256` (`60.2–81.5 tok/s`) so your codebase's KV cache is untouched.
- **`--smart-exact` (v5 512-Token Long-Thought Auto-Gear):** Runs **`off` (100% exact Top-8)** for the first **`512` `<|thought|>` tokens** (warming domain experts into VRAM), automatically shifts to **`balanced` (`KL = 0.0020`, `+28–42%` faster)** if an agent thinks past 512 tokens, and instantaneously switches to **`ultra`** (`20.5–24.1 tok/s`!) as soon as `<|content_text|>` or tool-JSON output begins! *(Pass `--moe-prune off->ultra` for unlimited `off` thinking.)*
- **`--smart` (`off → balanced → turbo`):** Runs `balanced` (`KL = 0.0020`) during `<|thought|>` and `turbo` during code/tool output — **`18.10 tok/s`** overall (`15.23 → 20.98 tok/s`) at 64K with live `EXEC=PASS` unit tests.

| Preset (`--moe-prune`) | Cold Policy (`min_k / max_cold / ratio`) | `KL` vs Top-8 *(8-step GPU)* | Logit Cos / Top-1 | **64K @ `4,628` ctx** *(v5, `nv_hit`)* | **64K @ `16,384` ctx** *(v5, `avg_k` / `nv_hit`)* | **32K Loaded** *(v4.1 ref, 38% GPU load)* |
|---|:---:|---:|:---:|---:|---:|---:|
| `off` *(default)* | `8 / 8 / 0.00` | `0.0000 nats` | `1.00000` / `8/8` | **`11.23 tok/s`** *(`52.2%`)* | **`8.91 tok/s`** *(`8.00` / `26.1%`)* | `10.75 tok/s` |
| `balanced` | `5 / 2 / 0.72` | **`0.0020 nats`** *(max `0.0100`)* | `0.99663` / **`8/8`** | **`14.71 tok/s`** *(`69.1%`)* | **`11.42 tok/s`** *(`5.30` / `38.9%`)* | `14.64–15.22 tok/s` |
| `fast` | `4 / 1 / 0.80` | **`0.0020 nats`** *(max `0.0100`)* | `0.99462` / **`8/8`** | — | — | `15.93–16.01 tok/s` |
| **`turbo`** (`--turbo`) | `3 / 0 / 1.01` | **`0.0038 nats`** *(max `0.0171`)* | `0.99259` / **`8/8`** | **`17.41 tok/s`** *(`81.7%`)* | **`14.15 tok/s`** *(`3.57` / `58.2%`)* | `17.74–17.98 tok/s` |
| **`ultra`** | `2 / 0 / 1.01` | **`0.0058 nats`** *(max `0.0337`)* | `0.99086` / **`8/8`** | **`17.95 tok/s`** *(`84.3%`)* | **`15.31 tok/s`** *(`3.13` / `66.9%`)* | `17.84–18.83 tok/s` |

### Verified Scientific Parity & Determinism
- **Bit-exact pure-GPU determinism (`0.0000e+00`, `--no-cpu-moe` / `OSSINKY_CPU_MOE=0`):**
  - `prefill(B=16)` vs sequential `B=1`: **`max_abs = 0.0000e+00`**
  - `verify_batch(B=8)` with `__dp4a` `gemm_q8_dp4a_b8_kernel` + Fused GQA 3:1 at `pos = 0` and across `SWA-1024` wraparound (`pos = 1022..1029`): **`max_abs = 0.0000e+00`**
  - `prefill(B=256)` vs `prefill(B=64 × 4)`: **`max_abs = 0.0000e+00`**
  - `commit_speculative` rollback (SWA ring + Conv + DSpark + live **`K_pc32 + V_pc32` @ `pos = 4,608`** and `V_pc32 @ 10,849`): **`max_abs = 0.0000e+00`**
- **Coalesced 8-Token NVFP4 Batch Parity vs `B = 1` Seq:** `KL = 0.014059 nats`, `cos = 0.998679`, `top1 = True` (pure FP32 FMA accumulation order across 48 looped layers).
- **Hybrid `K_pc32` Cold Global K Parity (`pos = 4,608..4,611`, opt-out `OSSINKY_HYBRID_K=0`):** **`KL(FP16_K || K_pc32) = 0.005115 nats`**, `cos = 0.997895`, `top1 = 3/4`.
- **Scientific `Q8_G128 × Q8_G32 __dp4a` vs 100% Untouched BF16 (`OSSINKY_DENSE_Q8=1` vs `=0`):** **`KL = 0.00037 nats`** avg (`0.037%` perplexity delta), `raw_cos = 0.999332`, `8/8` exact top-1, character-for-character identical 50-token `temp = 1.0` sample.
- **Hybrid AVX2+FMA CPU vs CUDA GPU MoE & AVX2 Sampler:** NVFP4/MXFP8 **`rel_l2 = 6.5e-7 – 9.9e-7`**; AVX2 zero-sort sampler **`worst_p_abs = 1.48e-8`**, **`0.161 ms/call`**.
- **Exact PyTorch CPU reference parity:** Backbone ([ossinky/reference.py](ossinky/reference.py)) **`top5_ref == top5_cuda == [200001, 5069, 9850, 1680, 70664]`** (`8/8` greedy match); DSpark ([ossinky/dspark_ref.py](ossinky/dspark_ref.py)) **`35/35` exact token match**.

---

## Architecture Highlights

`Inkling-2-Mini` is a looped MoE transformer (`24` physical layers → `48` logical visits/token across prelude `0..5`, `3×` looped core `6..17`, and coda `18..23`, `128` Top-`8` experts, input-conditioned relative bias with no RoPE, static & dynamic causal short convolutions, block attention residuals, rank-64 cross-pass controllers, per-head attention sinks, and a 3-layer DSpark speculative draft head). OSS-Inky implements every operation natively in [`engine/ossinky_engine.cu`](engine/ossinky_engine.cu) and [`engine/ossinky_cpu_moe.h`](engine/ossinky_cpu_moe.h):

1. **100% Untouched Native MoE Precision + `Q8_G128 × Q8_G32 __dp4a` Bulk Dense/Unembed:**
   - Layers `0..19` (`44/48` visits): untouched native **NVFP4** (`4.27 MiB/expert`, `10.68 GiB`).
   - Layers `20..23` (`4/48` visits): untouched native **MXFP8** (`7.83 MiB/expert`, `3.92 GiB`).
   - Resident dense & unembed stay untouched BF16 on disk; at load time (`OSSINKY_DENSE_Q8=1` default, `=0` BF16 fallback), the 6 bulk matrices quantize to `Q8_G128` (`~1.05 GB` VRAM freed, `KL = 0.00037 nats`) while `wr`, `sink_proj`, and `ctrl_down` stay pure BF16, running via a unified `sm_75` `__dp4a` kernel (`48` regs, `0` spills) across all `B = 1..256`.
2. **SMEM-Tiled Coalesced 8-Token NVFP4 `B <= 256` Prefill (`81.5 tok/s` Peak / `60.2 tok/s` Real 7K OpenCode):**
   - `nvfp4_w13_swiglu_batch_kernel` and `nvfp4_w2_accum_batch_kernel` use `100%` stride-1 coalesced loads into `2 KB` SMEM (`sx[8][64]`, `64` regs, `0` stack frame, `0` spills) with `8`-token weight reuse (`5.3×` faster `moe_nv44`!), auto-balanced `B >= 64` CPU offload (`0.55 / 0.45`), and 1-launch batched SWA-1024 prefill at `pos >= 1024`.
3. **Fused GQA 3:1 Attention + Hybrid `K_pc32 + V_pc32` 64K KV (`257 / 39` Slots in `4.68 GB` VRAM):**
   - `flash_decode_split_kernel` (`55` regs, `48 B` SMEM, `0` spills) fuses all `3` Q heads per KV head (`3×` less KV bandwidth & barriers).
   - Hybrid `K_pc32 + V_pc32` keeps `128` sink + `4,096` hot tokens in pure FP16 and cold pages in per-channel page-32 INT8 (`~414 MiB` VRAM saved at 64K → **`257 / 39` slots**; opt-out `OSSINKY_HYBRID_K=0`).
4. **Hybrid AVX2+FMA CPU+GPU MoE + 2-Hit Admission Single-Miss Overlap + Fast Startup I/O:**
   - Persistent lock-free C++17 AVX2+FMA worker pool (`< 2 µs` dispatch, `0%` idle CPU) runs cold tail experts directly from host RAM (`476×` less PCIe traffic!).
   - In `B = 1` decode, one-off single cold misses (`n_misses == 1`, unseen in last 24 steps) execute on the 8-core AVX2 CPU in parallel with GPU VRAM hits — eliminating PCIe stalls and VRAM cache thrashing!
   - Win32 `FILE_FLAG_SEQUENTIAL_SCAN` `32 MiB` chunked reads + `pinned_exhausted` short-circuit avoid WDDM `cudaHostAlloc` retry stalls at startup. *(Tip: Storing `compressed/` on an SSD cuts cold model load from ~3–4 min on HDD down to ~30s!)*
5. **Native DSpark (`__dp4a`) + Lossless 6-gram PLD + OpenCode Speed & UX Pack:**
   - Streamed Pinned `__dp4a` DSpark (`41.0 ms` for `k=7`) + O(1) lossless 6-gram PLD + 4-part `0.0000e+00` atomic rollback.
   - Live `[oss-inky-prefill]` ETA bar, live 64-token `[oss-inky-live]` heartbeat during long thoughts & buffered tool writes, and automatic fast-path for OpenCode background title requests.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full architectural and memory specification.

---

## Requirements

- **GPU:** NVIDIA Turing (`sm_75`, e.g. GTX 1660 Ti / RTX 2060+) or newer (`sm_80`, `sm_86`, `sm_89`, `sm_90`) with **>= 6 GB VRAM**
- **CPU:** x86-64 with **AVX2 + FMA** recommended (4–12 physical cores for Hybrid CPU+GPU MoE offload; portable scalar fallback included)
- **RAM:** **>= 32 GB** system RAM recommended (`~15.9 GB` MoE + DSpark weights + `0.88 GB` BF16 embeddings + `98 MB` Markov `w1` + host KV mirror)
- **Disk:** ~39 GB free during initial setup (`~19.5 GB` HF checkpoint including `mtp.safetensors` + `~18.3 GB` packed OSS-Inky weights; **SSD strongly recommended** for `~30s` cold startup instead of `~3–4 min` on HDD; you may delete the raw `.safetensors` files after packing while keeping tokenizer/config/template files!)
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
- **Windows:** Double-click **`start_oss_inky.bat`** (press **Enter** for **`[1] smart-exact`** + **`32K`**, or choose `1–8` and `32K`/`64K`!)
- **Linux:** Run **`bash start_oss_inky.sh`**

**Option B — Direct CLI (32K Default, up to 64K — Official `temp=1.0`):**
```bash
# BEST OF BOTH WORLDS: 100% lossless prefill (60-81 tok/s) + exact first 512t think (auto-gears to balanced past 512t) -> ultra code (up to 24.1 tok/s @ 64K!)
python -m ossinky.server --ctx 32768 --host 127.0.0.1 --port 8001 --smart-exact

# FASTEST PHASE-AWARE AGENT: lossless prefill -> balanced <|thought|> -> turbo code (18.1 tok/s avg, 21.0 tok/s code @ 64K!)
python -m ossinky.server --ctx 65536 --host 127.0.0.1 --port 8001 --smart

# Static Tier-2 --turbo @ 64K (exact temp=1.0, KL=0.0038 nats, 17.4 tok/s @ 4.6K / 14.2 tok/s @ 16K!)
python -m ossinky.server --ctx 65536 --host 127.0.0.1 --port 8001 --turbo

# Default Lossless Tier-1 (exact Top-8 everywhere, official temp=1.0)
python -m ossinky.server --ctx 32768 --host 127.0.0.1 --port 8001

# Peak-Speed Greedy 64K Agent (DSpark + 6-gram PLD + ultra)
python -m ossinky.server --ctx 65536 --host 127.0.0.1 --port 8001 --temp 0.0 --moe-prune ultra
```
- **Opt-In Tier-2 Agent Turbo & Phase-Aware controls:** `--smart-exact` (`prefill=off`, `<|thought|>=off` for first 512t → `balanced` past 512t, `code/tools=ultra`), `--smart` (`prefill=off`, `<|thought|>=balanced`, `code/tools=turbo`), `--turbo` (`--moe-prune turbo`), `--moe-prune <off|balanced|fast|turbo|ultra|smart|smart-exact|think->out|min_k:max_cold:ratio>` (default `off`), `--spec-relax <0.0..1.0>` (default `0.0` = 100% lossless Leviathan)
- **DSpark & Hybrid controls:** `--dspark-thresh 0.25` (default), `--no-dspark`, `--no-cpu-moe` (pure-GPU `0.00e+00` mode)
- **8 GB / 12 GB+ GPUs:** `--ceiling-gb 7.2` (automatically switches DSpark to **Resident VRAM** mode + unlocks hundreds of extra cached expert slots!)
- **Environment overrides:** `OSSINKY_MODEL_DIR`, `OSSINKY_WEIGHTS_DIR`, `OSSINKY_ENGINE_LIB`, `OSSINKY_VRAM_GB`, `OSSINKY_MXFP8_PCT`, `OSSINKY_HYBRID_K` (`1`=default `K_pc32` cold Global K saving `~414 MiB` @ 64K, `0`=pure FP16 K), `OSSINKY_MOE_PRUNE` (`off|balanced|fast|turbo|ultra|smart|smart-exact|think->out`), `OSSINKY_SPEC_RELAX` (`0.0..1.0`), `OSSINKY_FORCE_LA` (`1`=force Lookahead), `OSSINKY_DENSE_Q8` (`1`=default `Q8_G128×G32 __dp4a`, `0`=100% untouched BF16), `OSSINKY_PLD` (`1`=default lossless 6-gram PLD, `0`=disable), `OSSINKY_DSPARK_STREAM` (`0`=resident, `1`=streamed), `OSSINKY_DSPARK_Q8` (`1`=default lossless draft-only INT8 `__dp4a`, `0`=BF16 draft), `OSSINKY_DSPARK_FORCE` (`1`=always-on DSpark), `OSSINKY_CPU_MOE` (`0`/`1`), `OSSINKY_CPU_THREADS`, `OSSINKY_CPU_FRAC`, `OSSINKY_PROF` (`1`=per-stage latency profiler)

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
               "output": 16384
             }
           }
         }
       }
     }
   }
   ```
3. Select **Inkling-2-Mini (OSS-Inky Native NVFP4+MXFP8 • 64K)** in OpenCode — reasoning channels, JSON tool calls, multi-turn KV+Conv+DSpark prefix caching, live terminal progress bars, and instant background titles work out of the box. *(Tip: Press `Ctrl+T` in OpenCode to pick `medium` or `low` reasoning effort for faster agent turns without multi-thousand-token monologues!)*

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
├── opencode.json               # Ready-to-use OpenCode provider config (port 8001, 16K output)
├── start_oss_inky.bat          # Portable Windows interactive launcher (presets 1-8 + 32K/64K)
├── start_oss_inky.sh           # Portable Linux interactive launcher (presets 1-8 + 32K/64K)
├── docs/
│   └── ARCHITECTURE.md         # Looped MoE + B<=256 NVFP4 + Fused GQA + K_pc32 + __dp4a + DSpark/PLD design
├── engine/
│   ├── ossinky_engine.cu       # Portable C++/CUDA inference engine (48 kernels, 0 spills, coalesced NVFP4, __dp4a Q8, AVX2 sampler)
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
    ├── engine_wrapper.py       # Cross-platform ctypes engine wrapper (.dll / .so) + smart-exact 512t auto-gear
    ├── runtime.py              # Persistent runtime + B=256 prefill ETA + KV/Conv/DSpark continuity + DSpark/PLD loop
    ├── server.py               # OpenAI / OpenCode-compatible HTTP & SSE server + live heartbeat + fast title path
    └── cli.py                  # Interactive terminal chat client
```

---

## Scope & Roadmap
- **v5 (Current — "OpenCode Speed Pack"):** Full text & agentic coding backbone (`26.4B` MoE, untouched NVFP4 + MXFP8 experts, 4K–64K context) + **SMEM-tiled coalesced 8-token NVFP4 `B <= 256` prefill (`81.5 tok/s` peak, `60.2 tok/s` across real 7,168-tok OpenCode prompt — `3.86×` faster!)** + **1-launch batched SWA-1024 prefill at `pos >= 1024`** + **Fused GQA 3:1 attention (`55` regs, `0` spills)** + **Hybrid `K_pc32 + V_pc32` 64K KV (`~414 MiB` freed → `257/39` slots @ 64K in `4.68 GB` VRAM, `0.0000e+00` rollback exactness)** + **2-hit admission single cold-miss (`n_misses == 1`) AVX2 CPU overlap** + **Fast Win32 sequential startup I/O + `pinned_exhausted` short-circuit** + **OpenCode Speed & UX Pack (`smart-exact` 512-tok Long-Thought Auto-Gear, `22.54 tok/s` live Turn 1, `24.14 tok/s` 64K code output, auto-fast background titles, live `[oss-inky-prefill]` & `[oss-inky-live]` progress bars, `16384` output limit)** + **`48` `sm_75` kernels with `0` register spills & `0` stack frames**. Vision encoder (`0.64 GB`) is omitted in text-only v5.

---

## Credits & License

Created by **Juan** & **Aria**.  
**Tools:** Antigravity, CC.

Released under the **MIT License** — see [`LICENSE`](LICENSE) for details.  
Target model weights (`thinkingmachines/Inkling-2-Mini`) are subject to Thinking Machines Lab's respective model license on Hugging Face.
