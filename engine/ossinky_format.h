#pragma once
#include <cstddef>
#include <cstdint>

namespace ossinky {

// Exact thinkingmachines/Inkling-2-Mini text backbone constants
static constexpr int NUM_PHYS_LAYERS     = 24;
static constexpr int LOOP_CORE_START     = 6;
static constexpr int LOOP_CORE_END       = 18;   // 12 physical layers [6..17]
static constexpr int LOOP_CORE_LEN       = LOOP_CORE_END - LOOP_CORE_START; // 12
static constexpr int LOOP_NUM_PASSES     = 3;
static constexpr int LOOP_GATE_RANK      = 64;
static constexpr int NUM_LOGICAL_LAYERS  = 48;   // 24 + 2 * 12

static constexpr int D_MODEL             = 2304;
static constexpr int D_FF                = 1152;
static constexpr int D_Q                 = 3072; // 24 * 128
static constexpr int D_KV                = 1024; // 8 * 128
static constexpr int NUM_Q_HEADS         = 24;
static constexpr int NUM_KV_HEADS        = 8;
static constexpr int GQA_GROUP           = 3;
static constexpr int HEAD_DIM            = 128;
static constexpr int D_REL               = 16;
static constexpr int REL_EXTENT          = 1024;
static constexpr int SLIDING_WINDOW      = 1024;
static constexpr int SCONV_K             = 4;
static constexpr int SCONV_STATE_LEN     = 3;
static constexpr int ATTN_RES_BLOCK_SIZE = 6;
static constexpr int MAX_ATTN_RES_BLOCKS = 6;    // max blocks + partial = 5 <= 6

static constexpr int VOCAB_UNPADDED      = 200058;
static constexpr int NUM_EXPERTS         = 128;
static constexpr int TOP_K               = 8;
static constexpr int NVFP4_NUM_LAYERS    = 20;   // layers 0..19
static constexpr int MXFP8_FIRST_LAYER   = 20;   // layers 20..23
static constexpr int MXFP8_NUM_LAYERS    = 4;

static constexpr int NUM_GLOBAL_KV       = 8;    // cache slots: 5, 11, 17, 29, 35, 41, 47, 23
static constexpr int NUM_SWA_KV          = 40;

static constexpr float RMS_EPS           = 1e-6f;
static constexpr float QK_L2_CLIP        = 22.627416997969522f;
static constexpr float REL_L2_CLIP       = 8.0f;
static constexpr float LOG_SCALE_FLOOR   = 8192.0f;
static constexpr float LOG_SCALE_ALPHA   = 0.1f;
static constexpr float FINAL_LOGIT_CAP   = 30.0f;
static constexpr float MLP_GATE_CAP      = 4.0f;
static constexpr float MLP_UP_CAP        = 25.0f;
static constexpr float ROUTE_SCALE       = 8.0f;

// Untouched native NVFP4 per-expert packed layout (Layers 0..19)
static constexpr size_t NVFP4_W13_BYTES       = (size_t)2304 * 1152;  // 2,654,208
static constexpr size_t NVFP4_W13_SCALE_BYTES = (size_t)2304 * 144;   //   331,776
static constexpr size_t NVFP4_W2_BYTES        = (size_t)2304 * 576;   // 1,327,104
static constexpr size_t NVFP4_W2_SCALE_BYTES  = (size_t)2304 * 72;    //   165,888
static constexpr size_t NVFP4_HEADER_BYTES    = 16;                   // 2x f32 global scales + 8B pad
static constexpr size_t NVFP4_OFF_W13         = 0;
static constexpr size_t NVFP4_OFF_W13_SCALE   = NVFP4_OFF_W13 + NVFP4_W13_BYTES;
static constexpr size_t NVFP4_OFF_W2          = NVFP4_OFF_W13_SCALE + NVFP4_W13_SCALE_BYTES;
static constexpr size_t NVFP4_OFF_W2_SCALE    = NVFP4_OFF_W2 + NVFP4_W2_BYTES;
static constexpr size_t NVFP4_OFF_HEADER      = NVFP4_OFF_W2_SCALE + NVFP4_W2_SCALE_BYTES;
static constexpr size_t NVFP4_EXPERT_BYTES    = NVFP4_OFF_HEADER + NVFP4_HEADER_BYTES; // 4,478,992 B
static constexpr size_t NVFP4_LAYER_BYTES     = (size_t)NUM_EXPERTS * NVFP4_EXPERT_BYTES;

// Untouched native MXFP8 per-expert packed layout (Layers 20..23)
static constexpr size_t MXFP8_W13_BYTES       = (size_t)2304 * 2304;  // 5,308,416
static constexpr size_t MXFP8_W13_SCALE_BYTES = (size_t)2304 * 72;    //   165,888
static constexpr size_t MXFP8_W2_BYTES        = (size_t)2304 * 1152;  // 2,654,208
static constexpr size_t MXFP8_W2_SCALE_BYTES  = (size_t)2304 * 36;    //    82,944
static constexpr size_t MXFP8_OFF_W13         = 0;
static constexpr size_t MXFP8_OFF_W13_SCALE   = MXFP8_OFF_W13 + MXFP8_W13_BYTES;
static constexpr size_t MXFP8_OFF_W2          = MXFP8_OFF_W13_SCALE + MXFP8_W13_SCALE_BYTES;
static constexpr size_t MXFP8_OFF_W2_SCALE    = MXFP8_OFF_W2 + MXFP8_W2_BYTES;
static constexpr size_t MXFP8_EXPERT_BYTES    = MXFP8_OFF_W2_SCALE + MXFP8_W2_SCALE_BYTES; // 8,211,456 B
static constexpr size_t MXFP8_LAYER_BYTES     = (size_t)NUM_EXPERTS * MXFP8_EXPERT_BYTES;

// Conv state per logical cache slot: K(1024) + V(1024) + AttnOut(2304) + MlpOut(2304) = 6656 channels x 3 lags
static constexpr int SCONV_CH_K       = D_KV;
static constexpr int SCONV_CH_V       = D_KV;
static constexpr int SCONV_CH_ATTN    = D_MODEL;
static constexpr int SCONV_CH_MLP     = D_MODEL;
static constexpr int SCONV_TOTAL_CH   = SCONV_CH_K + SCONV_CH_V + SCONV_CH_ATTN + SCONV_CH_MLP; // 6656
static constexpr int SCONV_OFF_K      = 0;
static constexpr int SCONV_OFF_V      = D_KV;
static constexpr int SCONV_OFF_ATTN   = 2 * D_KV;
static constexpr int SCONV_OFF_MLP    = 2 * D_KV + D_MODEL;

// Native DSpark (mtp.safetensors) untouched BF16 speculative draft head constants
static constexpr int DSPARK_LAYERS       = 3;
static constexpr int DSPARK_D_FF         = 9216;
static constexpr int DSPARK_BLOCK_SIZE   = 8;     // 1 anchor + up to 7 drafted tokens
static constexpr int DSPARK_MARKOV_RANK  = 256;
static constexpr int DSPARK_SWA_WINDOW   = 1024;
static constexpr int DSPARK_SWA_RING     = 2048;  // power-of-2 ring >= 1025 for fast mask & rollback
static constexpr float DSPARK_ROPE_THETA = 1000000.0f;

} // namespace ossinky
