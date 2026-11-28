"""Portable configuration and exact architecture constants for OSS-Inky (thinkingmachines/Inkling-2-Mini)."""
from __future__ import annotations

import os
from pathlib import Path

# Portable paths relative to repository root (overridable via environment variables)
REPO_ROOT = Path(os.environ.get("OSSINKY_HOME", Path(__file__).resolve().parent.parent)).resolve()
HF_MODEL_DIR = str(Path(os.environ.get("OSSINKY_MODEL_DIR", REPO_ROOT / "hf_model")).resolve())
WEIGHTS_DIR = str(Path(os.environ.get("OSSINKY_WEIGHTS_DIR", REPO_ROOT / "compressed")).resolve())
ENGINE_DIR = str((REPO_ROOT / "engine").resolve())

# Official Hugging Face model reference
HF_MODEL_REPO = "thinkingmachines/Inkling-2-Mini"

# Exact architecture constants (thinkingmachines/Inkling-2-Mini, text backbone)
NUM_PHYS_LAYERS = 24
LOOP_CORE_START = 6
LOOP_CORE_END = 18          # exclusive: 12 physical loop layers [6..17]
LOOP_NUM_PASSES = 3
LOOP_GATE_RANK = 64
NUM_LOGICAL_LAYERS = NUM_PHYS_LAYERS + (LOOP_NUM_PASSES - 1) * (LOOP_CORE_END - LOOP_CORE_START)  # 48

D_MODEL = 2304
D_FF = 1152                 # per-expert intermediate size
D_Q = 24 * 128              # 3072
D_KV = 8 * 128              # 1024
NUM_Q_HEADS = 24
NUM_KV_HEADS = 8
GQA_GROUP_SIZE = NUM_Q_HEADS // NUM_KV_HEADS  # 3
HEAD_DIM = 128
D_REL = 16
REL_EXTENT = 1024
SLIDING_WINDOW = 1024
SCONV_KERNEL = 4
SCONV_STATE_LEN = SCONV_KERNEL - 1            # 3
ATTN_RES_BLOCK_SIZE = 6

VOCAB_SIZE_PADDED = 201024
VOCAB_SIZE_UNPADDED = 200058
EOS_TOKEN_ID = 200006
PAD_TOKEN_ID = 199999

RMS_NORM_EPS = 1e-6
QK_L2_CLIP = 22.627416997969522
REL_L2_CLIP = 8.0
LOG_SCALING_N_FLOOR = 8192
LOG_SCALING_ALPHA = 0.1
FINAL_LOGIT_SOFTCAP = 30.0
MLP_GATE_SOFTCAP = 4.0
MLP_UP_SOFTCAP = 25.0
ROUTE_SCALE = 8.0

NUM_EXPERTS = 128
TOP_K = 8

# Physical layers 5, 11, 17, 23 are full-attention; all others are sliding-window (1024)
FULL_ATTN_PHYS_LAYERS = (5, 11, 17, 23)
IS_GLOBAL_PHYS = tuple(i in FULL_ATTN_PHYS_LAYERS for i in range(NUM_PHYS_LAYERS))

# Quantization split across physical layers:
# Layers 0..19 (20 layers) -> native NVFP4 (block [1,16], E4M3 scales + amax/denom)
# Layers 20..23 (4 layers) -> native MXFP8 (block [1,32], UE8M0 scales)
NVFP4_NUM_LAYERS = 20
MXFP8_FIRST_LAYER = 20

# Exact per-expert packed binary sizes (16-byte aligned, untouched official weights!)
# NVFP4 expert:
#   w13_packed [2304, 1152] u8    = 2,654,208 B (interleaved gate/up rows)
#   w13_scale  [2304, 144]  u8    =   331,776 B (FP8 E4M3)
#   w2_packed  [2304, 576]  u8    = 1,327,104 B
#   w2_scale   [2304, 72]   u8    =   165,888 B
#   header     [4]          f32   =        16 B ([w13_global_scale, w2_global_scale, 0.0, 0.0])
NVFP4_W13_BYTES = 2304 * 1152
NVFP4_W13_SCALE_BYTES = 2304 * 144
NVFP4_W2_BYTES = 2304 * 576
NVFP4_W2_SCALE_BYTES = 2304 * 72
NVFP4_HEADER_BYTES = 16
NVFP4_EXPERT_BYTES = (
    NVFP4_W13_BYTES + NVFP4_W13_SCALE_BYTES + NVFP4_W2_BYTES + NVFP4_W2_SCALE_BYTES + NVFP4_HEADER_BYTES
)  # 4,478,992 B (exact multiple of 16)
NVFP4_LAYER_BYTES = NUM_EXPERTS * NVFP4_EXPERT_BYTES  # 573,310,976 B (~546.75 MiB)

# MXFP8 expert:
#   w13_packed [2304, 2304] u8    = 5,308,416 B (FP8 E4M3, interleaved gate/up rows)
#   w13_scale  [2304, 72]   u8    =   165,888 B (UE8M0)
#   w2_packed  [2304, 1152] u8    = 2,654,208 B (FP8 E4M3)
#   w2_scale   [2304, 36]   u8    =    82,944 B (UE8M0)
MXFP8_W13_BYTES = 2304 * 2304
MXFP8_W13_SCALE_BYTES = 2304 * 72
MXFP8_W2_BYTES = 2304 * 1152
MXFP8_W2_SCALE_BYTES = 2304 * 36
MXFP8_EXPERT_BYTES = (
    MXFP8_W13_BYTES + MXFP8_W13_SCALE_BYTES + MXFP8_W2_BYTES + MXFP8_W2_SCALE_BYTES
)  # 8,211,456 B (exact multiple of 16)
MXFP8_LAYER_BYTES = NUM_EXPERTS * MXFP8_EXPERT_BYTES  # 1,051,066,368 B (~1002.38 MiB)

# Logical cache slot helpers (matches official HF transformers & llama.cpp exactly)
def logical_cache_slot(phys_layer: int, loop_pass: int = 0) -> int:
    if loop_pass == 0 or not (LOOP_CORE_START <= phys_layer < LOOP_CORE_END):
        return phys_layer
    return NUM_PHYS_LAYERS + (loop_pass - 1) * (LOOP_CORE_END - LOOP_CORE_START) + (phys_layer - LOOP_CORE_START)

# Exact execution schedule: list of (visit_idx, phys_layer, loop_pass, cache_slot)
EXECUTION_SCHEDULE: tuple[tuple[int, int, int, int], ...] = tuple(
    (visit_idx, ip, lp, logical_cache_slot(ip, lp))
    for visit_idx, (ip, lp) in enumerate(
        [(ip, 0) for ip in range(LOOP_CORE_START)]
        + [(ip, lp) for lp in range(LOOP_NUM_PASSES) for ip in range(LOOP_CORE_START, LOOP_CORE_END)]
        + [(ip, 0) for ip in range(LOOP_CORE_END, NUM_PHYS_LAYERS)]
    )
)

# 8 Global cache slots in order of appearance during execution:
# slots: 5, 11, 17, 29, 35, 41, 47, 23
GLOBAL_CACHE_SLOTS: tuple[int, ...] = tuple(
    slot for _, ip, _, slot in EXECUTION_SCHEDULE if IS_GLOBAL_PHYS[ip]
)
SWA_CACHE_SLOTS: tuple[int, ...] = tuple(
    slot for _, ip, _, slot in EXECUTION_SCHEDULE if not IS_GLOBAL_PHYS[ip]
)
NUM_GLOBAL_KV_SLOTS = len(GLOBAL_CACHE_SLOTS)  # 8
NUM_SWA_KV_SLOTS = len(SWA_CACHE_SLOTS)        # 40
