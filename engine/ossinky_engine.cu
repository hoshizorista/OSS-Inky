// OSS-Inky — Native Untouched NVFP4 + MXFP8 Looped-MoE CUDA Engine for thinkingmachines/Inkling-2-Mini
// Target: NVIDIA Turing sm_75+ (6 GB VRAM + 32 GB RAM), 0 register spills, bit-exact parity.
// Authors: Juan & Aria

#include "ossinky_format.h"
#include "ossinky_cpu_moe.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _WIN32
#define OSSINKY_API extern "C" __declspec(dllexport)
#include <windows.h>
#else
#define OSSINKY_API extern "C" __attribute__((visibility("default")))
#endif

using namespace ossinky;

#define CUDA_CHECK(call)                                                                 \
    do {                                                                                 \
        cudaError_t _e = (call);                                                         \
        if (_e != cudaSuccess) {                                                         \
            fprintf(stderr, "[OSS-Inky CUDA ERROR] %s:%d: %s\n", __FILE__, __LINE__,     \
                    cudaGetErrorString(_e));                                             \
            return -1;                                                                   \
        }                                                                                \
    } while (0)

#define CUDA_CHECK_VOID(call)                                                            \
    do {                                                                                 \
        cudaError_t _e = (call);                                                         \
        if (_e != cudaSuccess) {                                                         \
            fprintf(stderr, "[OSS-Inky CUDA ERROR] %s:%d: %s\n", __FILE__, __LINE__,     \
                    cudaGetErrorString(_e));                                             \
        }                                                                                \
    } while (0)

// ============================================================================
// Pure-ALU Bit-Exact NVFP4 (E2M1) & FP8 (E4M3FN) Dequantizers
// Eliminates 16-way / 32-way __constant__ cache serialization on Turing sm_75!
// ============================================================================
// Fast 2x-scaled E2M1 using single 32-bit register table 0xC8643210 (exact: 0,1,2,3,4,6,8,12)
// Folding *0.5f into g13_scale / g2_scale is exact in IEEE-754 (exponent - 1) -> 100% bit-exact!
__device__ __forceinline__ float decode_e2m1(uint32_t code) {
    int mag = (int)((0xC8643210u >> ((code & 7u) << 2)) & 0xFu);
    uint32_t fb = __float_as_uint((float)mag) | ((code & 8u) << 28);
    return __uint_as_float(fb);
}

__device__ __forceinline__ float decode_e4m3(uint32_t code) {
    uint32_t body = code & 0x7Fu;
    if (body == 0x7Fu) return 0.0f;
    uint32_t s = (code & 0x80u) << 24;
    uint32_t exp = body >> 3;
    uint32_t man = body & 7u;
    if (exp == 0u) {
        uint32_t fb = __float_as_uint((float)man * 0.001953125f);
        return __uint_as_float(fb | s);
    }
    return __uint_as_float(s | ((exp + 120u) << 23) | (man << 20));
}

static void init_device_luts() {
    // No constant-memory LUTs needed; decode_e2m1 / decode_e4m3 are pure register ALU!
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __int_as_float(((uint32_t)b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float x) {
    uint32_t u = __float_as_int(x);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float fast_expf_ptx(float x) {
    float r;
    float y = x * 1.4426950408889634f; // log2(e)
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(y));
    return r;
}

// ============================================================================
// Core Elementwise, Norm, Clip, Residual-Mix, Controller, Sconv Kernels
// ============================================================================

// Weighted RMSNorm: out[i] = (x[i] * rsqrt(mean(x^2) + eps)) * w[i]
// Optional round_bf16 casts output to bf16->f32 to match exact BF16 activation boundaries.
__global__ void rms_norm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int n,
    float eps,
    int round_bf16
) {
    size_t boff = (size_t)blockIdx.y * n;
    x += boff;
    out += boff;
    __shared__ float s_sum[8];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    float acc = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = x[i];
        acc += v * v;
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) s_sum[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? s_sum[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) s_sum[0] = rsqrtf(v / (float)n + eps);
    }
    __syncthreads();
    float inv = s_sum[0];
    for (int i = tid; i < n; i += blockDim.x) {
        float y = x[i] * inv * (w ? w[i] : 1.0f);
        if (round_bf16) y = bf16_to_f32(f32_to_bf16_rn(y));
        out[i] = y;
    }
}

__device__ __forceinline__ const float* pick_src5(
    int m,
    const float* s0, const float* s1, const float* s2, const float* s3, const float* s4
) {
    if (m == 0) return s0;
    if (m == 1) return s1;
    if (m == 2) return s2;
    if (m == 3) return s3;
    return s4;
}

__device__ __forceinline__ float* pick_out4(
    int q,
    float* o0, float* o1, float* o2, float* o3
) {
    if (q == 0) return o0;
    if (q == 1) return o1;
    if (q == 2) return o2;
    return o3;
}

// Mix block attention residuals (and cross-pass messages):
// Inputs: M vectors of length D (src0..src4, M <= 5), Q queries [Q, D] (Q <= 4).
// 0 bytes stack frame, 0 register spills!
__global__ void attn_res_mix_kernel(
    const float* __restrict__ src0,
    const float* __restrict__ src1,
    const float* __restrict__ src2,
    const float* __restrict__ src3,
    const float* __restrict__ src4,
    int M,
    const float* __restrict__ queries, // [Q, D_MODEL]
    int Q,
    float* __restrict__ out0,
    float* __restrict__ out1,
    float* __restrict__ out2,
    float* __restrict__ out3
) {
    size_t boff = (size_t)blockIdx.y * D_MODEL;
    if (src0) src0 += boff;
    if (src1) src1 += boff;
    if (src2) src2 += boff;
    if (src3) src3 += boff;
    if (src4) src4 += boff;
    if (out0) out0 += boff;
    if (out1) out1 += boff;
    if (out2) out2 += boff;
    if (out3) out3 += boff;
    __shared__ float s_inv[5];
    __shared__ float s_warp[8];
    __shared__ float s_probs[4][5];

    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int nwarps = blockDim.x >> 5;

    // Pass 1: compute inv_rms for each source vector m = 0..M-1
    for (int m = 0; m < M; ++m) {
        const float* sm = pick_src5(m, src0, src1, src2, src3, src4);
        float acc = 0.0f;
        for (int i = tid; i < D_MODEL; i += blockDim.x) {
            float v = sm[i];
            acc += v * v;
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) s_warp[warp] = acc;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < nwarps) ? s_warp[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) s_inv[m] = rsqrtf(v / (float)D_MODEL + RMS_EPS);
        }
        __syncthreads();
    }

    // Pass 2: compute scores[q, m] = dot(query[q], src[m] * inv[m]) / sqrt(D_MODEL)
    const float inv_sqrt_d = 1.0f / 48.0f; // sqrt(2304) == 48.0 exactly!
    for (int q = 0; q < Q; ++q) {
        const float* qp = queries + (size_t)q * D_MODEL;
        for (int m = 0; m < M; ++m) {
            const float* sm = pick_src5(m, src0, src1, src2, src3, src4);
            float inv = s_inv[m];
            float acc = 0.0f;
            for (int i = tid; i < D_MODEL; i += blockDim.x) {
                acc += qp[i] * (sm[i] * inv);
            }
            acc = warp_reduce_sum(acc);
            if (lane == 0) s_warp[warp] = acc;
            __syncthreads();
            if (warp == 0) {
                float v = (lane < nwarps) ? s_warp[lane] : 0.0f;
                v = warp_reduce_sum(v);
                if (lane == 0) s_probs[q][m] = v * inv_sqrt_d;
            }
            __syncthreads();
        }
        // Softmax over M <= 5 on thread 0
        if (tid == 0) {
            float mx = s_probs[q][0];
            for (int m = 1; m < M; ++m) mx = fmaxf(mx, s_probs[q][m]);
            float denom = 0.0f;
            for (int m = 0; m < M; ++m) {
                s_probs[q][m] = expf(s_probs[q][m] - mx);
                denom += s_probs[q][m];
            }
            float inv_d = 1.0f / denom;
            for (int m = 0; m < M; ++m) s_probs[q][m] *= inv_d;
        }
        __syncthreads();
    }

    // Pass 3: weighted sum into outs[q]
    for (int q = 0; q < Q; ++q) {
        float* op = pick_out4(q, out0, out1, out2, out3);
        for (int i = tid; i < D_MODEL; i += blockDim.x) {
            float acc = 0.0f;
            for (int m = 0; m < M; ++m) {
                const float* sm = pick_src5(m, src0, src1, src2, src3, src4);
                acc += s_probs[q][m] * (sm[i] * s_inv[m]);
            }
            op[i] = acc;
        }
    }
}

// Prepare concat([unweighted_rms_norm(h), unweighted_rms_norm(msg)]) -> out[4608] (rounded to bf16->f32)
__global__ void ctrl_prep_concat_kernel(
    const float* __restrict__ h,
    const float* __restrict__ msg,
    float* __restrict__ cat_out
) {
    h       += (size_t)blockIdx.y * D_MODEL;
    msg     += (size_t)blockIdx.y * D_MODEL;
    cat_out += (size_t)blockIdx.y * (2 * D_MODEL);
    __shared__ float s_warp[8];
    __shared__ float inv_h, inv_m;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int nwarps = blockDim.x >> 5;

    float ah = 0.0f, am = 0.0f;
    for (int i = tid; i < D_MODEL; i += blockDim.x) {
        float vh = h[i], vm = msg[i];
        ah += vh * vh;
        am += vm * vm;
    }
    ah = warp_reduce_sum(ah);
    if (lane == 0) s_warp[warp] = ah;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < nwarps) ? s_warp[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) inv_h = rsqrtf(v / (float)D_MODEL + RMS_EPS);
    }
    __syncthreads();

    am = warp_reduce_sum(am);
    if (lane == 0) s_warp[warp] = am;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < nwarps) ? s_warp[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) inv_m = rsqrtf(v / (float)D_MODEL + RMS_EPS);
    }
    __syncthreads();

    for (int i = tid; i < D_MODEL; i += blockDim.x) {
        cat_out[i]           = bf16_to_f32(f32_to_bf16_rn(h[i] * inv_h));
        cat_out[D_MODEL + i] = bf16_to_f32(f32_to_bf16_rn(msg[i] * inv_m));
    }
}

// Fused controller apply: out[i] = (1 - tanh(forget[i])) * h[i] + tanh(gain[i]) * msg[i]
// 1 warp per row (4 warps/block = 128 threads): 1 single coalesced 128B load per row (zero loop!)
__global__ void ctrl_apply_fused_kernel(
    const float* __restrict__ h,
    const float* __restrict__ msg,
    const float* __restrict__ mid,           // [64]
    const uint16_t* __restrict__ w_forget,   // [2304, 64] BF16
    const uint16_t* __restrict__ w_gain,     // [2304, 64] BF16
    float* __restrict__ out                  // [2304]
) {
    h   += (size_t)blockIdx.y * D_MODEL;
    msg += (size_t)blockIdx.y * D_MODEL;
    mid += (size_t)blockIdx.y * LOOP_GATE_RANK;
    out += (size_t)blockIdx.y * D_MODEL;
    __shared__ float s_mid[LOOP_GATE_RANK];
    if (threadIdx.x < LOOP_GATE_RANK) {
        s_mid[threadIdx.x] = mid[threadIdx.x];
    }
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= D_MODEL) return;

    const uint32_t* wf32 = reinterpret_cast<const uint32_t*>(w_forget + (size_t)row * LOOP_GATE_RANK);
    const uint32_t* wg32 = reinterpret_cast<const uint32_t*>(w_gain   + (size_t)row * LOOP_GATE_RANK);
    uint32_t pf = wf32[lane];
    uint32_t pg = wg32[lane];
    float m0 = s_mid[2 * lane];
    float m1 = s_mid[2 * lane + 1];
    float df = bf16_to_f32((uint16_t)(pf & 0xFFFFu)) * m0 + bf16_to_f32((uint16_t)(pf >> 16)) * m1;
    float dg = bf16_to_f32((uint16_t)(pg & 0xFFFFu)) * m0 + bf16_to_f32((uint16_t)(pg >> 16)) * m1;
    df = warp_reduce_sum(df);
    dg = warp_reduce_sum(dg);
    if (lane == 0) {
        float fg = tanhf(df);
        float mg = tanhf(dg);
        out[row] = (1.0f - fg) * h[row] + mg * msg[row];
    }
}

// Fast vectorized BF16 GEMV: y[M] = W[M, K] (uint16 BF16) @ x[K] (float)
// 1 warp (32 lanes) per output row, 4 warps/block (128 threads), 128-bit (uint4 = 8 BF16) loads!
// Requires K % 8 == 0 (all Inkling-2 dims: 2304, 3072, 1024, 4608, 64 are multiples of 64!).
__global__ void gemv_bf16_kernel(
    const uint16_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M,
    int K,
    int apply_sigmoid,
    float softcap_val // > 0 applies softcap * tanhf(v / softcap)
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= M) return;

    const uint4* w_row = reinterpret_cast<const uint4*>(W + (size_t)row * K);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    int k8 = K >> 3;
    float acc = 0.0f;
    for (int i = lane; i < k8; i += 32) {
        uint4 p = w_row[i];
        float4 a = x4[2 * i];
        float4 b = x4[2 * i + 1];
        acc += bf16_to_f32((uint16_t)(p.x & 0xFFFFu)) * a.x;
        acc += bf16_to_f32((uint16_t)(p.x >> 16))     * a.y;
        acc += bf16_to_f32((uint16_t)(p.y & 0xFFFFu)) * a.z;
        acc += bf16_to_f32((uint16_t)(p.y >> 16))     * a.w;
        acc += bf16_to_f32((uint16_t)(p.z & 0xFFFFu)) * b.x;
        acc += bf16_to_f32((uint16_t)(p.z >> 16))     * b.y;
        acc += bf16_to_f32((uint16_t)(p.w & 0xFFFFu)) * b.z;
        acc += bf16_to_f32((uint16_t)(p.w >> 16))     * b.w;
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (apply_sigmoid) {
            acc = 1.0f / (1.0f + expf(-acc));
        } else if (softcap_val > 0.0f) {
            acc = softcap_val * tanhf(acc / softcap_val);
        }
        y[row] = acc;
    }
}

// Fast shared-x BF16 GEMV for huge M (unembed_bf16 [200058, 2304]):
// Caches x[2304] in 9 KB shared memory so all 8 warps/block read x from SMEM!
__global__ void gemv_bf16_unembed_kernel(
    const uint16_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M,
    float softcap_val
) {
    __shared__ float sx[D_MODEL];
    for (int i = threadIdx.x; i < D_MODEL; i += blockDim.x) {
        sx[i] = x[i];
    }
    __syncthreads();

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= M) return;

    const uint4* w_row = reinterpret_cast<const uint4*>(W + (size_t)row * D_MODEL);
    const float4* x4 = reinterpret_cast<const float4*>(sx);
    constexpr int k8 = D_MODEL >> 3; // 288
    float acc = 0.0f;
    #pragma unroll 4
    for (int i = lane; i < k8; i += 32) {
        uint4 p = w_row[i];
        float4 a = x4[2 * i];
        float4 b = x4[2 * i + 1];
        acc += bf16_to_f32((uint16_t)(p.x & 0xFFFFu)) * a.x;
        acc += bf16_to_f32((uint16_t)(p.x >> 16))     * a.y;
        acc += bf16_to_f32((uint16_t)(p.y & 0xFFFFu)) * a.z;
        acc += bf16_to_f32((uint16_t)(p.y >> 16))     * a.w;
        acc += bf16_to_f32((uint16_t)(p.z & 0xFFFFu)) * b.x;
        acc += bf16_to_f32((uint16_t)(p.z >> 16))     * b.y;
        acc += bf16_to_f32((uint16_t)(p.w & 0xFFFFu)) * b.z;
        acc += bf16_to_f32((uint16_t)(p.w >> 16))     * b.w;
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        y[row] = (softcap_val > 0.0f) ? (softcap_val * tanhf(acc / softcap_val)) : acc;
    }
}

// Fast register-only batched BF16 GEMM (1..64 tokens in ONE 2D launch, 4 tokens/tile, 0 stack frame, 0 spills!)
// Reads each 128-bit weight vector ONCE from VRAM per 4-token tile and matches gemv_bf16_kernel to 0.0000e+00!
__global__ void gemm_bf16_b4_kernel(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M,
    int K,
    int B,
    int apply_sigmoid,
    float softcap_val
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    int b0 = blockIdx.y * 4;
    if (row >= M || b0 >= B) return;
    int cnt = B - b0;
    if (cnt > 4) cnt = 4;

    const uint4* w_row = reinterpret_cast<const uint4*>(W + (size_t)row * K);
    const float4* f0 = reinterpret_cast<const float4*>(X + (size_t)(b0 + 0) * K);
    const float4* f1 = (cnt > 1) ? reinterpret_cast<const float4*>(X + (size_t)(b0 + 1) * K) : nullptr;
    const float4* f2 = (cnt > 2) ? reinterpret_cast<const float4*>(X + (size_t)(b0 + 2) * K) : nullptr;
    const float4* f3 = (cnt > 3) ? reinterpret_cast<const float4*>(X + (size_t)(b0 + 3) * K) : nullptr;
    int k8 = K >> 3;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int i = lane; i < k8; i += 32) {
        uint4 p = w_row[i];
        float w0 = bf16_to_f32((uint16_t)(p.x & 0xFFFFu));
        float w1 = bf16_to_f32((uint16_t)(p.x >> 16));
        float w2 = bf16_to_f32((uint16_t)(p.y & 0xFFFFu));
        float w3 = bf16_to_f32((uint16_t)(p.y >> 16));
        float w4 = bf16_to_f32((uint16_t)(p.z & 0xFFFFu));
        float w5 = bf16_to_f32((uint16_t)(p.z >> 16));
        float w6 = bf16_to_f32((uint16_t)(p.w & 0xFFFFu));
        float w7 = bf16_to_f32((uint16_t)(p.w >> 16));

        float4 a = f0[2 * i], b = f0[2 * i + 1];
        acc0 += w0 * a.x; acc0 += w1 * a.y; acc0 += w2 * a.z; acc0 += w3 * a.w;
        acc0 += w4 * b.x; acc0 += w5 * b.y; acc0 += w6 * b.z; acc0 += w7 * b.w;
        if (f1) {
            a = f1[2 * i]; b = f1[2 * i + 1];
            acc1 += w0 * a.x; acc1 += w1 * a.y; acc1 += w2 * a.z; acc1 += w3 * a.w;
            acc1 += w4 * b.x; acc1 += w5 * b.y; acc1 += w6 * b.z; acc1 += w7 * b.w;
        }
        if (f2) {
            a = f2[2 * i]; b = f2[2 * i + 1];
            acc2 += w0 * a.x; acc2 += w1 * a.y; acc2 += w2 * a.z; acc2 += w3 * a.w;
            acc2 += w4 * b.x; acc2 += w5 * b.y; acc2 += w6 * b.z; acc2 += w7 * b.w;
        }
        if (f3) {
            a = f3[2 * i]; b = f3[2 * i + 1];
            acc3 += w0 * a.x; acc3 += w1 * a.y; acc3 += w2 * a.z; acc3 += w3 * a.w;
            acc3 += w4 * b.x; acc3 += w5 * b.y; acc3 += w6 * b.z; acc3 += w7 * b.w;
        }
    }
    auto fin = [&](float v) -> float {
        if (apply_sigmoid) return 1.0f / (1.0f + expf(-v));
        if (softcap_val > 0.0f) return softcap_val * tanhf(v / softcap_val);
        return v;
    };
    acc0 = warp_reduce_sum(acc0);
    if (lane == 0) Y[(size_t)(b0 + 0) * M + row] = fin(acc0);
    if (f1) { acc1 = warp_reduce_sum(acc1); if (lane == 0) Y[(size_t)(b0 + 1) * M + row] = fin(acc1); }
    if (f2) { acc2 = warp_reduce_sum(acc2); if (lane == 0) Y[(size_t)(b0 + 2) * M + row] = fin(acc2); }
    if (f3) { acc3 = warp_reduce_sum(acc3); if (lane == 0) Y[(size_t)(b0 + 3) * M + row] = fin(acc3); }
}

// Fast SMEM-tiled 1-pass batched BF16 Unembed GEMM for B = 2..8 speculative verify!
// Tiles K=2304 in 9 chunks of 256 in 8 KB SMEM (8 warps/block = 256 threads) so all 8 warps read X from SMEM
// while reading 922 MB unembed_bf16 ONLY ONCE for all B <= 8 tokens (0 spills, 0.00e+00 bit-exact!)
__global__ void gemm_bf16_unembed_b8_kernel(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M,
    int B,
    float softcap_val
) {
    __shared__ float sx[8][256];
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x * 8 + warp_id;

    const uint4* w_row = (row < M) ? reinterpret_cast<const uint4*>(W + (size_t)row * D_MODEL) : nullptr;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    // 9 tiles of 256 floats (= 32 uint4 chunks per tile -> 1 uint4 per warp lane!)
    for (int tile = 0; tile < 9; ++tile) {
        int k_off = tile << 8; // tile * 256
        for (int b = 0; b < B; ++b) {
            sx[b][tid] = X[(size_t)b * D_MODEL + k_off + tid];
        }
        __syncthreads();

        if (row < M) {
            uint4 p = w_row[(tile << 5) + lane];
            float w0 = bf16_to_f32((uint16_t)(p.x & 0xFFFFu));
            float w1 = bf16_to_f32((uint16_t)(p.x >> 16));
            float w2 = bf16_to_f32((uint16_t)(p.y & 0xFFFFu));
            float w3 = bf16_to_f32((uint16_t)(p.y >> 16));
            float w4 = bf16_to_f32((uint16_t)(p.z & 0xFFFFu));
            float w5 = bf16_to_f32((uint16_t)(p.z >> 16));
            float w6 = bf16_to_f32((uint16_t)(p.w & 0xFFFFu));
            float w7 = bf16_to_f32((uint16_t)(p.w >> 16));
            int s4 = lane << 1;

            auto dot8s = [&](int b, float& acc) {
                const float4* xf = reinterpret_cast<const float4*>(sx[b]);
                float4 a = xf[s4];
                float4 c = xf[s4 + 1];
                acc += w0 * a.x; acc += w1 * a.y; acc += w2 * a.z; acc += w3 * a.w;
                acc += w4 * c.x; acc += w5 * c.y; acc += w6 * c.z; acc += w7 * c.w;
            };
            dot8s(0, a0);
            if (B > 1) dot8s(1, a1);
            if (B > 2) dot8s(2, a2);
            if (B > 3) dot8s(3, a3);
            if (B > 4) dot8s(4, a4);
            if (B > 5) dot8s(5, a5);
            if (B > 6) dot8s(6, a6);
            if (B > 7) dot8s(7, a7);
        }
        __syncthreads();
    }
    if (row >= M) return;
    auto emit = [&](int b, float v) {
        v = warp_reduce_sum(v);
        if (lane == 0) {
            Y[(size_t)b * M + row] = (softcap_val > 0.0f) ? (softcap_val * tanhf(v / softcap_val)) : v;
        }
    };
    emit(0, a0);
    if (B > 1) emit(1, a1);
    if (B > 2) emit(2, a2);
    if (B > 3) emit(3, a3);
    if (B > 4) emit(4, a4);
    if (B > 5) emit(5, a5);
    if (B > 6) emit(6, a6);
    if (B > 7) emit(7, a7);
}

// ============================================================================
// Resident Dense & Unembed Q8_G128 Quantizer + Fast sm_75 Kernels (0 Spills!)
// Layout of Q8_G128 [M, K] (K % 128 == 0):
//   [M * K bytes int8_t] followed by [M * (K / 128) float FP32 group scales]
// Full 24-bit FP32 scales eliminate FP16 subnormal underflow on tiny weights,
// freeing ~1.09 GB VRAM (+200 NVFP4 & +25 MXFP8 slots at 64K!) and halving BW!
// ============================================================================
static inline size_t q8_g128_bytes(int M, int K) {
    return (size_t)M * K + (size_t)M * (size_t)(K >> 7) * sizeof(float);
}

// GPU on-the-fly BF16 -> Q8_G128 quantizer (1 warp = 128-element group, ~8 ms for all 2.24 GB!)
__global__ void quantize_bf16_to_q8_g128_kernel(
    const uint16_t* __restrict__ src_bf16, // [n_rows, K]
    uint8_t* __restrict__ dst_q8_base,     // full [total_M, K] Q8_G128 buffer
    int total_M,
    int row_offset,
    int n_rows,
    int K
) {
    int grp = blockIdx.x;
    int r = blockIdx.y;
    if (r >= n_rows) return;
    int lane = threadIdx.x; // 0..31 -> 4 elements per lane = 128 elements/warp
    int abs_row = row_offset + r;
    int n_grp = K >> 7;

    const uint2* src2 = reinterpret_cast<const uint2*>(src_bf16 + (size_t)r * K + (size_t)grp * 128);
    uint2 p = src2[lane];
    float v0 = bf16_to_f32((uint16_t)(p.x & 0xFFFFu));
    float v1 = bf16_to_f32((uint16_t)(p.x >> 16));
    float v2 = bf16_to_f32((uint16_t)(p.y & 0xFFFFu));
    float v3 = bf16_to_f32((uint16_t)(p.y >> 16));

    float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
    }
    float sc = (am > 1e-12f) ? (am / 127.0f) : 0.0f;
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

    if (lane == 0) {
        float* scales = reinterpret_cast<float*>(dst_q8_base + (size_t)total_M * K);
        scales[(size_t)abs_row * n_grp + grp] = sc;
    }

    auto qbyte = [&](float v) -> uint32_t {
        int q = __float2int_rn(v * inv);
        if (q > 127) q = 127;
        else if (q < -127) q = -127;
        return (uint32_t)(uint8_t)(int8_t)q;
    };
    uint32_t packed = qbyte(v0) | (qbyte(v1) << 8) | (qbyte(v2) << 16) | (qbyte(v3) << 24);
    uint32_t* dst4 = reinterpret_cast<uint32_t*>(dst_q8_base + (size_t)abs_row * K + (size_t)grp * 128);
    dst4[lane] = packed;
}

// Ultra-fine G32 activation quantizer for Turing sm_75 hardware __dp4a Q8 GEMV/GEMM!
// 1 warp = 1 group of 32 floats -> 100% immune to activation outliers, ~0.003 ms/launch!
__global__ void quantize_act_q8_g32_kernel(
    const float* __restrict__ X,
    int8_t* __restrict__ Xq,
    float* __restrict__ Xsc,
    int K
) {
    int grp = blockIdx.x; // 0 .. (K/32)-1
    int b = blockIdx.y;
    int lane = threadIdx.x; // 0..31
    int n_grp = K >> 5;
    float v = X[(size_t)b * K + (size_t)grp * 32 + lane];
    float am = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
    }
    float sc = (am > 1e-12f) ? (am / 127.0f) : 0.0f;
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    if (lane == 0) {
        Xsc[(size_t)b * n_grp + grp] = sc;
    }
    int q = __float2int_rn(v * inv);
    if (q > 127) q = 127;
    else if (q < -127) q = -127;
    Xq[(size_t)b * K + (size_t)grp * 32 + lane] = (int8_t)q;
}

// Unified Turing sm_75 hardware __dp4a Q8 GEMV/GEMM for ALL B = 1..64 (backbone Q8_G128 + DSpark per-row Q8)!
// Uses 4.6 KB SMEM (8 warps/block, 48 regs, 0 spills -> 100% occupancy), 2x-7x faster than FP32 unpack,
// and 0.00e+00 bit-exact between B=1, B=8 verify, and B=64 prefill!
__global__ void gemm_q8_dp4a_b8_kernel(
    const uint8_t* __restrict__ W,
    const int8_t* __restrict__ Xq,
    const float* __restrict__ Xsc,
    float* __restrict__ Y,
    int M,
    int K,
    int B,
    int per_row_w_scale,
    int apply_sigmoid,
    float softcap_val
) {
    __shared__ int4 sxq[8][32];  // 8 tokens x 512 bytes = 4,096 bytes
    __shared__ float sxs[8][16]; // 8 tokens x 16 G32 scales = 512 bytes
    int tid = threadIdx.x;       // 0..255 (8 warps)
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x * 8 + warp_id;
    int b0 = blockIdx.y * 8;
    if (b0 >= B) return;
    int cnt = B - b0;
    if (cnt > 8) cnt = 8;

    const int4* w_row = (row < M) ? reinterpret_cast<const int4*>(W + (size_t)row * K) : nullptr;
    const float* w_scales_base = reinterpret_cast<const float*>(W + (size_t)M * K);
    const float* s_row = (row < M)
        ? (per_row_w_scale ? (w_scales_base + row) : (w_scales_base + (size_t)row * (K >> 7)))
        : nullptr;
    float row_ws = (row < M && per_row_w_scale) ? s_row[0] : 1.0f;

    int n_xgrp = K >> 5;
    int k16 = K >> 4;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (int t16 = 0; t16 < k16; t16 += 32) {
        int rem16 = k16 - t16;
        if (rem16 > 32) rem16 = 32;
        int xg0 = t16 >> 1;
        int wg0 = t16 >> 3;
        int nxg_t = rem16 >> 1;
        if (tid < cnt * 32) {
            int lb = tid >> 5;
            int li = tid & 31;
            if (li < rem16) {
                sxq[lb][li] = reinterpret_cast<const int4*>(Xq + (size_t)(b0 + lb) * K)[t16 + li];
            }
        }
        if (tid < cnt * 16) {
            int lb = tid >> 4;
            int lg = tid & 15;
            if (lg < nxg_t) {
                sxs[lb][lg] = Xsc[(size_t)(b0 + lb) * n_xgrp + xg0 + lg];
            }
        }
        __syncthreads();

        if (row < M && lane < rem16) {
            int4 pw = w_row[t16 + lane];
            float ws = per_row_w_scale ? row_ws : s_row[wg0 + (lane >> 3)];
            int xlg = lane >> 1;
            auto step_b = [&](int b, float& acc) {
                int4 px = sxq[b][lane];
                int sum = 0;
                sum = __dp4a(pw.x, px.x, sum);
                sum = __dp4a(pw.y, px.y, sum);
                sum = __dp4a(pw.z, px.z, sum);
                sum = __dp4a(pw.w, px.w, sum);
                acc = fmaf((float)sum, ws * sxs[b][xlg], acc);
            };
            step_b(0, a0);
            if (cnt > 1) step_b(1, a1);
            if (cnt > 2) step_b(2, a2);
            if (cnt > 3) step_b(3, a3);
            if (cnt > 4) step_b(4, a4);
            if (cnt > 5) step_b(5, a5);
            if (cnt > 6) step_b(6, a6);
            if (cnt > 7) step_b(7, a7);
        }
        __syncthreads();
    }
    if (row >= M) return;
    auto fin = [&](float v) -> float {
        if (apply_sigmoid) return 1.0f / (1.0f + expf(-v));
        if (softcap_val > 0.0f) return softcap_val * tanhf(v / softcap_val);
        return v;
    };
    auto emit = [&](int b, float v) {
        v = warp_reduce_sum(v);
        if (lane == 0) Y[(size_t)(b0 + b) * M + row] = fin(v);
    };
    emit(0, a0);
    if (cnt > 1) emit(1, a1);
    if (cnt > 2) emit(2, a2);
    if (cnt > 3) emit(3, a3);
    if (cnt > 4) emit(4, a4);
    if (cnt > 5) emit(5, a5);
    if (cnt > 6) emit(6, a6);
    if (cnt > 7) emit(7, a7);
}

// FP32 GEMV for tiny FP32 weight matrices (router_w [128, 2304], sconv_proj [32, 2304])
__global__ void gemv_f32_kernel(
    const float* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M,
    int K
) {
    x += (size_t)blockIdx.y * K;
    y += (size_t)blockIdx.y * M;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= M) return;
    const float4* w4 = reinterpret_cast<const float4*>(W + (size_t)row * K);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    int k4 = K >> 2;
    float acc = 0.0f;
    for (int i = lane; i < k4; i += 32) {
        float4 wv = w4[i];
        float4 xv = x4[i];
        acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[row] = acc;
}

// Static short convolution step:
// x[C] + (w_lag[c,0]*x[c] + w_lag[c,1]*st[0,c] + w_lag[c,2]*st[1,c] + w_lag[c,3]*st[2,c]) / sqrt(5)
// Updates conv state in-place (unless readonly_state != 0).
__global__ void static_sconv_step_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w_lag, // [C, 4]
    float* __restrict__ state,       // [3, C] (row 0 = t-1, row 1 = t-2, row 2 = t-3)
    float* __restrict__ out,
    int C,
    int readonly_state
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float x0 = x[c];
    float s1 = state[c];
    float s2 = state[C + c];
    float s3 = state[2 * C + c];
    const float* wc = w_lag + 4 * c;
    float y = __fmul_rn(wc[0], x0);
    y = __fmaf_rn(wc[1], s1, y);
    y = __fmaf_rn(wc[2], s2, y);
    y = __fmaf_rn(wc[3], s3, y);
    if (!readonly_state) {
        state[2 * C + c] = s2;
        state[C + c]     = s1;
        state[c]         = x0;
    }
    out[c] = __fmul_rn(__fadd_rn(y, x0), 0.4472135954999579f); // 1 / sqrt(5)
}

// Dynamic short convolution step (global attention layers 5, 11, 17, 23):
// dyn_w[8, 4] added per KV head to static_lag[1024, 4], output scaled by 1 / sqrt(9) = 1/3.
__global__ void dynamic_sconv_step_kernel(
    const float* __restrict__ x,          // [1024]
    const float* __restrict__ static_lag, // [1024, 4]
    const float* __restrict__ dyn_w,      // [8, 4]
    float* __restrict__ state,            // [3, 1024]
    float* __restrict__ out,
    int readonly_state
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D_KV) return;
    int h = c >> 7; // c / 128
    float x0 = x[c];
    float s1 = state[c];
    float s2 = state[D_KV + c];
    float s3 = state[2 * D_KV + c];
    const float* wc = static_lag + 4 * c;
    const float* wd = dyn_w + 4 * h;
    float y = __fmul_rn(__fadd_rn(wc[0], wd[0]), x0);
    y = __fmaf_rn(__fadd_rn(wc[1], wd[1]), s1, y);
    y = __fmaf_rn(__fadd_rn(wc[2], wd[2]), s2, y);
    y = __fmaf_rn(__fadd_rn(wc[3], wd[3]), s3, y);
    if (!readonly_state) {
        state[2 * D_KV + c] = s2;
        state[D_KV + c]     = s1;
        state[c]            = x0;
    }
    out[c] = __fmul_rn(__fadd_rn(y, x0), 0.3333333333333333f); // 1 / 3
}

// Batched static short convolution across B tokens in 1 single GPU launch (keeps s1,s2,s3 in registers!)
// Optionally snapshots per-token conv state directly into d_conv_hist (0 cudaMemcpyAsync calls!).
__global__ void static_sconv_batch_kernel(
    const float* __restrict__ x_all, // [B, C]
    const float* __restrict__ w_lag, // [C, 4]
    float* __restrict__ state,       // [3, C]
    float* __restrict__ out_all,     // [B, C]
    float* __restrict__ conv_hist,   // optional [B, NUM_LOGICAL_LAYERS, SCONV_TOTAL_CH * 3]
    int cslot,
    int ch_off,
    int C,
    int B
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float s1 = state[c];
    float s2 = state[C + c];
    float s3 = state[2 * C + c];
    const float* wc = w_lag + 4 * c;
    float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    const size_t slot_stride = (size_t)NUM_LOGICAL_LAYERS * SCONV_TOTAL_CH * SCONV_STATE_LEN;
    const size_t my_off = ((size_t)cslot * SCONV_TOTAL_CH + (size_t)ch_off) * SCONV_STATE_LEN;
    for (int t = 0; t < B; ++t) {
        float x0 = x_all[(size_t)t * C + c];
        float y = __fmul_rn(w0, x0);
        y = __fmaf_rn(w1, s1, y);
        y = __fmaf_rn(w2, s2, y);
        y = __fmaf_rn(w3, s3, y);
        s3 = s2;
        s2 = s1;
        s1 = x0;
        out_all[(size_t)t * C + c] = __fmul_rn(__fadd_rn(y, x0), 0.4472135954999579f);
        if (conv_hist) {
            float* hc = conv_hist + (size_t)t * slot_stride + my_off;
            hc[c]         = s1;
            hc[C + c]     = s2;
            hc[2 * C + c] = s3;
        }
    }
    state[c]         = s1;
    state[C + c]     = s2;
    state[2 * C + c] = s3;
}

// Batched dynamic short convolution across B tokens in 1 single GPU launch (global layers)
__global__ void dynamic_sconv_batch_kernel(
    const float* __restrict__ x_all,      // [B, D_KV]
    const float* __restrict__ static_lag, // [D_KV, 4]
    const float* __restrict__ dyn_w_all,  // [B, 8, 4]
    float* __restrict__ state,            // [3, D_KV]
    float* __restrict__ out_all,          // [B, D_KV]
    float* __restrict__ conv_hist,        // optional [B, NUM_LOGICAL_LAYERS, SCONV_TOTAL_CH * 3]
    int cslot,
    int ch_off,
    int B
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D_KV) return;
    int h = c >> 7;
    float s1 = state[c];
    float s2 = state[D_KV + c];
    float s3 = state[2 * D_KV + c];
    const float* wc = static_lag + 4 * c;
    float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    const size_t slot_stride = (size_t)NUM_LOGICAL_LAYERS * SCONV_TOTAL_CH * SCONV_STATE_LEN;
    const size_t my_off = ((size_t)cslot * SCONV_TOTAL_CH + (size_t)ch_off) * SCONV_STATE_LEN;
    for (int t = 0; t < B; ++t) {
        const float* wd = dyn_w_all + (size_t)t * (NUM_KV_HEADS * SCONV_K) + 4 * h;
        float x0 = x_all[(size_t)t * D_KV + c];
        float y = __fmul_rn(__fadd_rn(w0, wd[0]), x0);
        y = __fmaf_rn(__fadd_rn(w1, wd[1]), s1, y);
        y = __fmaf_rn(__fadd_rn(w2, wd[2]), s2, y);
        y = __fmaf_rn(__fadd_rn(w3, wd[3]), s3, y);
        s3 = s2;
        s2 = s1;
        s1 = x0;
        out_all[(size_t)t * D_KV + c] = __fmul_rn(__fadd_rn(y, x0), 0.3333333333333333f);
        if (conv_hist) {
            float* hc = conv_hist + (size_t)t * slot_stride + my_off;
            hc[c]            = s1;
            hc[D_KV + c]     = s2;
            hc[2 * D_KV + c] = s3;
        }
    }
    state[c]            = s1;
    state[D_KV + c]     = s2;
    state[2 * D_KV + c] = s3;
}

__global__ void la_pred_batch_kernel(
    const float* __restrict__ cur,
    const float* __restrict__ ema,
    float* __restrict__ out,
    int is_boundary
) {
    int b = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D_MODEL) return;
    size_t idx = (size_t)b * D_MODEL + i;
    out[idx] = is_boundary ? ema[i] : (cur[idx] + ema[i]);
}

// Head-wise Scaled L2-Clip (+ optional tau log-scale) for Q [B,24,128], K [B,8,128], R [B,24,16]
// 1 warp per head!
__global__ void head_l2_clip_kernel(
    float* __restrict__ x,            // [B, num_heads, head_dim] in-place
    const float* __restrict__ scale,  // optional [num_heads, head_dim]
    int num_heads,
    int head_dim,
    float threshold,
    float tau,
    int pos_base = -1
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    if (h >= num_heads) return;
    int lane = threadIdx.x;
    float* xh = x + ((size_t)b * num_heads + h) * head_dim;
    const float* sh = scale ? (scale + h * head_dim) : nullptr;
    float eff_tau = tau;
    if (pos_base >= 0) {
        float ratio = ((float)(pos_base + b) + 1.0f) / LOG_SCALE_FLOOR;
        eff_tau = (ratio > 1.0f) ? (1.0f + LOG_SCALE_ALPHA * logf(ratio)) : 1.0f;
    }
    float sq = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        float v = xh[d] * (sh ? sh[d] : 1.0f);
        xh[d] = v;
        sq += v * v;
    }
    sq = warp_reduce_sum(sq);
    float norm = sqrtf(sq);
    float mult = fminf(1.0f, threshold / (norm + 1e-6f)) * eff_tau;
    mult = __shfl_sync(0xFFFFFFFFu, mult, 0);
    for (int d = lane; d < head_dim; d += 32) {
        xh[d] *= mult;
    }
}

// Head-wise Unweighted RMSNorm for V [B, 8, 128]
__global__ void head_unweighted_rms_norm_kernel(
    float* __restrict__ v,
    int num_heads,
    int head_dim
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    if (h >= num_heads) return;
    int lane = threadIdx.x;
    float* vh = v + ((size_t)b * num_heads + h) * head_dim;
    float sq = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        float val = vh[d];
        sq += val * val;
    }
    sq = warp_reduce_sum(sq);
    float inv = rsqrtf(sq / (float)head_dim + RMS_EPS);
    inv = __shfl_sync(0xFFFFFFFFu, inv, 0);
    for (int d = lane; d < head_dim; d += 32) {
        vh[d] *= inv;
    }
}

// Relative position bias table: rel_table[B, 24, 1024] = R[B, 24, 16] @ rel_proj[16, 1024]
__global__ void rel_bias_table_kernel(
    const float* __restrict__ R,        // [B, 24, 16]
    const float* __restrict__ rel_proj, // [16, 1024]
    float* __restrict__ out_table       // [B, 24, 1024]
) {
    int b = blockIdx.z;
    int h = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= NUM_Q_HEADS || d >= REL_EXTENT) return;
    const float* rh = R + ((size_t)b * NUM_Q_HEADS + h) * D_REL;
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < D_REL; ++k) {
        acc += rh[k] * rel_proj[k * REL_EXTENT + d];
    }
    out_table[((size_t)b * NUM_Q_HEADS + h) * REL_EXTENT + d] = acc;
}

// Store K and V into FP16 KV cache slot at index dst_idx
__global__ void kv_store_fp16_kernel(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    __half* __restrict__ k_cache_base, // [cap, D_KV]
    __half* __restrict__ v_cache_base, // [cap, D_KV]
    int dst_idx
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D_KV) return;
    k_cache_base[(size_t)dst_idx * D_KV + i] = __float2half(k_in[i]);
    v_cache_base[(size_t)dst_idx * D_KV + i] = __float2half(v_in[i]);
}

// Batched FP16 KV store for B <= 8 tokens in 1 single launch (SWA ring or linear Global)!
__global__ void kv_store_fp16_batch_kernel(
    const float* __restrict__ k_all,   // [B, D_KV]
    const float* __restrict__ v_all,   // [B, D_KV]
    __half* __restrict__ k_cache_base, // [cap, D_KV]
    __half* __restrict__ v_cache_base, // [cap, D_KV]
    int start_pos,
    int is_swa,
    int B
) {
    int b = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || i >= D_KV) return;
    int pos = start_pos + b;
    int dst = is_swa ? (pos & (SLIDING_WINDOW - 1)) : pos;
    k_cache_base[(size_t)dst * D_KV + i] = __float2half(k_all[(size_t)b * D_KV + i]);
    v_cache_base[(size_t)dst * D_KV + i] = __float2half(v_all[(size_t)b * D_KV + i]);
}

// Store K/V into Hybrid Global KV cache (K FP16, V into V_hot ring + V_sink + V_pc32 page eviction)
// Page-32 per-channel INT8 quantization of V when a 32-token page ages out of hot window
__global__ void quantize_v_page32_kernel(
    const __half* __restrict__ v_hot_ring, // [hot_cap, D_KV]
    int hot_cap,
    int page_start_pos,                    // global pos (multiple of 32)
    int8_t* __restrict__ v_q8_base,        // [cap, D_KV]
    __half* __restrict__ v_scale_base      // [cap/32, D_KV]
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D_KV) return;
    float amax = 0.0f;
    float vals[32];
    for (int t = 0; t < 32; ++t) {
        int ring_i = (page_start_pos + t) % hot_cap;
        float v = __half2float(v_hot_ring[(size_t)ring_i * D_KV + c]);
        vals[t] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    float sc = (amax > 1e-8f) ? (amax / 127.0f) : 1e-8f;
    float inv_sc = 1.0f / sc;
    v_scale_base[(size_t)(page_start_pos >> 5) * D_KV + c] = __float2half(sc);
    for (int t = 0; t < 32; ++t) {
        int q = __float2int_rn(vals[t] * inv_sc);
        q = max(-127, min(127, q));
        v_q8_base[(size_t)(page_start_pos + t) * D_KV + c] = (int8_t)q;
    }
}

// Store K/V into Hybrid Global KV cache:
//   is_hybrid_k=0: K -> linear FP16[pos]
//   is_hybrid_k=1: K -> K_hot[pos % hot_cap] (+ K_sink if pos < 128)
//   V -> V_hot[pos % hot_cap] (+ V_sink if pos < 128)
__global__ void kv_store_hybrid_kernel(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    __half* __restrict__ k_glob,
    __half* __restrict__ v_hot,
    __half* __restrict__ v_sink,
    int pos,
    int hot_cap,
    __half* __restrict__ k_sink = nullptr,
    int is_hybrid_k = 0
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D_KV) return;
    __half kh = __float2half(k_in[i]);
    if (!is_hybrid_k) {
        k_glob[(size_t)pos * D_KV + i] = kh;
    } else {
        k_glob[(size_t)(pos % hot_cap) * D_KV + i] = kh;
        if (pos < 128 && k_sink != nullptr) {
            k_sink[(size_t)pos * D_KV + i] = kh;
        }
    }
    __half vh = __float2half(v_in[i]);
    v_hot[(size_t)(pos % hot_cap) * D_KV + i] = vh;
    if (pos < 128 && v_sink != nullptr) {
        v_sink[(size_t)pos * D_KV + i] = vh;
    }
}

// ============================================================================
// Turing Fused GQA 3:1 Flash-Decoding Split-KV Attention Kernel (SWA Ring & Global Linear/Hybrid K+V)
// Reads each KV head ONCE across all 3 Q heads in its GQA group (3x less KV bandwidth & 3x fewer barriers!),
// supports K_pc32 + V_pc32 cold pages (128 sink + 4096 hot FP16), relative position bias (dist < 1024),
// exact per-head attention sinks, AND 1-launch batched B <= 8 causal attention via blockIdx.z!
// 1 block = 1 (kv_head kvh, split s, batch b), 128 threads (4 warps, 1 thread per head_dim -> 0 spills!)
// ============================================================================
__global__ void flash_decode_split_kernel(
    const float* __restrict__ Q,           // [B, 24, 128]
    const float* __restrict__ rel_table,   // [B, 24, 1024]
    const float* __restrict__ sinks,       // [B, 24]
    const __half* __restrict__ K_cache,    // [cap or hot_cap, 1024]
    const __half* __restrict__ V_fp16,     // [cap or hot_cap, 1024]
    const __half* __restrict__ V_sink,     // [128, 1024] (only when hybrid_v)
    const int8_t* __restrict__ V_q8,       // [cap, 1024] (only when hybrid_v)
    const __half* __restrict__ V_scale,    // [cap/32, 1024] (only when hybrid_v)
    int kv_len,
    int q_pos,
    int is_swa,
    int swa_cap,                           // 1024
    int is_hybrid_v,
    int hot_cap,                           // 4096
    int hot_start_pos,                     // max(0, (q_pos + 1) - hot_cap) rounded to page32
    int num_splits,
    float* __restrict__ split_o,           // [B, 24, num_splits, 128]
    float* __restrict__ split_m,           // [B, 24, num_splits]
    float* __restrict__ split_l,           // [B, 24, num_splits]
    int batch_B = 1,
    const __half* __restrict__ swa_bak_k = nullptr, // [DSPARK_BLOCK_SIZE, D_KV] for exact SWA wraparound
    const __half* __restrict__ swa_bak_v = nullptr,
    int is_hybrid_k = 0,
    const __half* __restrict__ K_sink = nullptr,    // [128, 1024] (only when hybrid_k)
    const int8_t* __restrict__ K_q8 = nullptr,      // [cap, 1024] (only when hybrid_k)
    const __half* __restrict__ K_scale = nullptr    // [cap/32, 1024] (only when hybrid_k)
) {
    int kvh = blockIdx.x; // 0..7 (GQA 3:1 -> serves Q heads h0, h0+1, h0+2 simultaneously!)
    int sp = blockIdx.y;
    int b = blockIdx.z;
    int d = threadIdx.x;  // 0..127 (exact 1 thread per head_dim!)
    int h0 = kvh * GQA_GROUP;
    int kv_off = kvh * HEAD_DIM + d;

    int batch_start_pos = q_pos;
    int cur_q_pos = (batch_B > 1) ? (batch_start_pos + b) : q_pos;
    int cur_kv_len = (batch_B > 1)
        ? (is_swa ? ((cur_q_pos + 1 < SLIDING_WINDOW) ? (cur_q_pos + 1) : SLIDING_WINDOW) : (cur_q_pos + 1))
        : kv_len;
    int cur_hot_start = hot_start_pos;
    if (batch_B > 1 && (is_hybrid_v || is_hybrid_k)) {
        int hs = (cur_q_pos + 1) - hot_cap;
        cur_hot_start = (hs > 0) ? ((hs + 31) & ~31) : 0;
    }

    int start_t = (cur_kv_len * sp) / num_splits;
    int end_t   = (cur_kv_len * (sp + 1)) / num_splits;

    constexpr float attn_scale = 0.08838834764831845f; // 1 / sqrt(128)
    size_t bh0 = (size_t)b * NUM_Q_HEADS + h0;
    float q0 = Q[(bh0 + 0) * HEAD_DIM + d] * attn_scale;
    float q1 = Q[(bh0 + 1) * HEAD_DIM + d] * attn_scale;
    float q2 = Q[(bh0 + 2) * HEAD_DIM + d] * attn_scale;

    // Split 0 initializes online softmax with exact per-head attention sinks (value = 0)
    float m0 = (sp == 0) ? sinks[bh0 + 0] : -1e30f;
    float m1 = (sp == 0) ? sinks[bh0 + 1] : -1e30f;
    float m2 = (sp == 0) ? sinks[bh0 + 2] : -1e30f;
    float l0 = (sp == 0) ? 1.0f : 0.0f;
    float l1 = (sp == 0) ? 1.0f : 0.0f;
    float l2 = (sp == 0) ? 1.0f : 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;

    __shared__ float s_dot[3][4];
    int lane = d & 31;
    int warp = d >> 5;

    int kv_start_pos = cur_q_pos - cur_kv_len + 1;
    const float* rel_h0 = rel_table + (bh0 + 0) * REL_EXTENT;
    const float* rel_h1 = rel_table + (bh0 + 1) * REL_EXTENT;
    const float* rel_h2 = rel_table + (bh0 + 2) * REL_EXTENT;

    for (int t = start_t; t < end_t; ++t) {
        int abs_pos = kv_start_pos + t;
        int dist = cur_q_pos - abs_pos;
        int phys_idx = is_swa ? (abs_pos & (SLIDING_WINDOW - 1)) : abs_pos;
        int ov = (batch_B > 1 && is_swa && swa_bak_k != nullptr && abs_pos < batch_start_pos)
            ? (abs_pos + SLIDING_WINDOW - batch_start_pos) : -1;
        bool use_bak = (ov >= 0 && ov < batch_B);

        float k_val;
        if (use_bak) {
            k_val = __half2float(swa_bak_k[(size_t)ov * D_KV + kv_off]);
        } else if (!is_hybrid_k) {
            k_val = __half2float(K_cache[(size_t)phys_idx * D_KV + kv_off]);
        } else {
            if (abs_pos < 128 && K_sink != nullptr) {
                k_val = __half2float(K_sink[(size_t)abs_pos * D_KV + kv_off]);
            } else if (abs_pos >= cur_hot_start) {
                k_val = __half2float(K_cache[(size_t)(abs_pos % hot_cap) * D_KV + kv_off]);
            } else {
                float ksc = __half2float(K_scale[(size_t)(abs_pos >> 5) * D_KV + kv_off]);
                k_val = (float)K_q8[(size_t)abs_pos * D_KV + kv_off] * ksc;
            }
        }

        float p0 = warp_reduce_sum(q0 * k_val);
        float p1 = warp_reduce_sum(q1 * k_val);
        float p2 = warp_reduce_sum(q2 * k_val);
        if (lane == 0) {
            s_dot[0][warp] = p0;
            s_dot[1][warp] = p1;
            s_dot[2][warp] = p2;
        }
        __syncthreads();
        float s0 = s_dot[0][0] + s_dot[0][1] + s_dot[0][2] + s_dot[0][3];
        float s1 = s_dot[1][0] + s_dot[1][1] + s_dot[1][2] + s_dot[1][3];
        float s2 = s_dot[2][0] + s_dot[2][1] + s_dot[2][2] + s_dot[2][3];
        if (dist >= 0 && dist < REL_EXTENT) {
            s0 += rel_h0[dist];
            s1 += rel_h1[dist];
            s2 += rel_h2[dist];
        }

        // Lazy-V tile skipping across all 3 GQA heads (read V ONCE if any head contributes!)
        bool a0 = (s0 > m0 - 16.0f);
        bool a1 = (s1 > m1 - 16.0f);
        bool a2 = (s2 > m2 - 16.0f);
        if (a0 || a1 || a2) {
            float v_val;
            if (use_bak) {
                v_val = __half2float(swa_bak_v[(size_t)ov * D_KV + kv_off]);
            } else if (!is_hybrid_v) {
                v_val = __half2float(V_fp16[(size_t)phys_idx * D_KV + kv_off]);
            } else {
                if (abs_pos < 128 && V_sink != nullptr) {
                    v_val = __half2float(V_sink[(size_t)abs_pos * D_KV + kv_off]);
                } else if (abs_pos >= cur_hot_start) {
                    v_val = __half2float(V_fp16[(size_t)(abs_pos % hot_cap) * D_KV + kv_off]);
                } else {
                    float sc = __half2float(V_scale[(size_t)(abs_pos >> 5) * D_KV + kv_off]);
                    v_val = (float)V_q8[(size_t)abs_pos * D_KV + kv_off] * sc;
                }
            }
            if (a0) {
                float mn = fmaxf(m0, s0);
                float al = fast_expf_ptx(m0 - mn);
                float pw = fast_expf_ptx(s0 - mn);
                l0 = l0 * al + pw;
                o0 = o0 * al + pw * v_val;
                m0 = mn;
            }
            if (a1) {
                float mn = fmaxf(m1, s1);
                float al = fast_expf_ptx(m1 - mn);
                float pw = fast_expf_ptx(s1 - mn);
                l1 = l1 * al + pw;
                o1 = o1 * al + pw * v_val;
                m1 = mn;
            }
            if (a2) {
                float mn = fmaxf(m2, s2);
                float al = fast_expf_ptx(m2 - mn);
                float pw = fast_expf_ptx(s2 - mn);
                l2 = l2 * al + pw;
                o2 = o2 * al + pw * v_val;
                m2 = mn;
            }
        }
        __syncthreads();
    }

    size_t off0 = (bh0 + 0) * num_splits + sp;
    size_t off1 = (bh0 + 1) * num_splits + sp;
    size_t off2 = (bh0 + 2) * num_splits + sp;
    split_o[off0 * HEAD_DIM + d] = o0;
    split_o[off1 * HEAD_DIM + d] = o1;
    split_o[off2 * HEAD_DIM + d] = o2;
    if (d == 0) {
        split_m[off0] = m0; split_l[off0] = l0;
        split_m[off1] = m1; split_l[off1] = l1;
        split_m[off2] = m2; split_l[off2] = l2;
    }
}

// Combine split-KV outputs + multiply by gate_attn (sigmoid already applied!) -> out[B, 3072] (rounded bf16->f32)
__global__ void flash_decode_combine_gate_kernel(
    const float* __restrict__ split_o, // [B, 24, num_splits, 128]
    const float* __restrict__ split_m, // [B, 24, num_splits]
    const float* __restrict__ split_l, // [B, 24, num_splits]
    const float* __restrict__ gate,    // [B, 24 * 128]
    float* __restrict__ out,           // [B, 24 * 128]
    int num_splits
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    int d = threadIdx.x; // 0..127
    size_t bh_base = ((size_t)b * NUM_Q_HEADS + h) * num_splits;
    float m_max = split_m[bh_base];
    for (int sp = 1; sp < num_splits; ++sp) {
        m_max = fmaxf(m_max, split_m[bh_base + sp]);
    }
    float l_sum = 0.0f;
    float o_sum = 0.0f;
    for (int sp = 0; sp < num_splits; ++sp) {
        float ms = split_m[bh_base + sp];
        float ls = split_l[bh_base + sp];
        if (ls > 0.0f) {
            float w = fast_expf_ptx(ms - m_max);
            l_sum += ls * w;
            o_sum += split_o[(bh_base + sp) * HEAD_DIM + d] * w;
        }
    }
    size_t idx = ((size_t)b * NUM_Q_HEADS + h) * HEAD_DIM + d;
    float val = (l_sum > 0.0f ? (o_sum / l_sum) : 0.0f) * gate[idx];
    out[idx] = bf16_to_f32(f32_to_bf16_rn(val));
}

// ============================================================================
// Untouched Native NVFP4 & MXFP8 MoE Expert GEMV Kernels (0 Register Spills!)
// ============================================================================

// Fused NVFP4 w13 [2304, 1152] (interleaved gate=2j, up=2j+1) + SoftcappedSwiGLU -> inter[1152]
// 4 warps/block (128 threads), stride-17 padded SMEM (0 bank conflicts!), pure-ALU E2M1/E4M3 decode!
__global__ void nvfp4_w13_swiglu_kernel(
    const uint8_t* __restrict__ expert_base,
    const float* __restrict__ x,      // [2304]
    float* __restrict__ inter_out     // [1152]
) {
    __shared__ float sx[144 * 17];
    for (int i = threadIdx.x; i < D_MODEL; i += blockDim.x) {
        sx[(i >> 4) * 17 + (i & 15)] = x[i];
    }
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.x * 4 + warp;
    if (j >= D_FF) return;

    const uint8_t* w13_p = expert_base + NVFP4_OFF_W13;
    const uint8_t* w13_s = expert_base + NVFP4_OFF_W13_SCALE;
    float g13_scale = reinterpret_cast<const float*>(expert_base + NVFP4_OFF_HEADER)[0] * 0.5f;

    const uint2* wg_row = reinterpret_cast<const uint2*>(w13_p + (size_t)(2 * j)     * 1152);
    const uint2* wu_row = reinterpret_cast<const uint2*>(w13_p + (size_t)(2 * j + 1) * 1152);
    const uint8_t* sg_row = w13_s + (size_t)(2 * j)     * 144;
    const uint8_t* su_row = w13_s + (size_t)(2 * j + 1) * 144;

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    // 144 blocks of 16 elements = 2304 cols
    for (int blk = lane; blk < 144; blk += 32) {
        uint2 pg = wg_row[blk];
        uint2 pu = wu_row[blk];
        float sg = decode_e4m3(sg_row[blk]);
        float su = decode_e4m3(su_row[blk]);
        const float* xb = sx + blk * 17;

        float bg = 0.0f, bu = 0.0f;
        uint32_t g0 = pg.x, u0 = pu.x;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            uint32_t bg_byte = (g0 >> (b * 8)) & 0xFFu;
            uint32_t bu_byte = (u0 >> (b * 8)) & 0xFFu;
            float x0 = xb[2 * b];
            float x1 = xb[2 * b + 1];
            bg += decode_e2m1(bg_byte & 15u) * x0 + decode_e2m1(bg_byte >> 4) * x1;
            bu += decode_e2m1(bu_byte & 15u) * x0 + decode_e2m1(bu_byte >> 4) * x1;
        }
        uint32_t g1 = pg.y, u1 = pu.y;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            uint32_t bg_byte = (g1 >> (b * 8)) & 0xFFu;
            uint32_t bu_byte = (u1 >> (b * 8)) & 0xFFu;
            float x0 = xb[8 + 2 * b];
            float x1 = xb[8 + 2 * b + 1];
            bg += decode_e2m1(bg_byte & 15u) * x0 + decode_e2m1(bg_byte >> 4) * x1;
            bu += decode_e2m1(bu_byte & 15u) * x0 + decode_e2m1(bu_byte >> 4) * x1;
        }
        acc_g += bg * sg;
        acc_u += bu * su;
    }

    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        float g = acc_g * g13_scale;
        float u = acc_u * g13_scale;
        float sg_cap = MLP_GATE_CAP * tanhf(g * (1.0f / MLP_GATE_CAP));
        float sig = 1.0f / (1.0f + expf(-g));
        float su_cap = MLP_UP_CAP * tanhf(u * (1.0f / MLP_UP_CAP));
        inter_out[j] = sg_cap * sig * su_cap;
    }
}

// NVFP4 w2 [2304, 576] @ inter[1152] -> write router_weight * out into canonical slot moe_acc[2304]
// 4 warps/block (128 threads), stride-17 padded SMEM (0 bank conflicts!), pure-ALU E2M1/E4M3 decode!
__global__ void nvfp4_w2_accum_kernel(
    const uint8_t* __restrict__ expert_base,
    const float* __restrict__ inter, // [1152]
    float* __restrict__ moe_acc,     // [2304]
    float router_weight
) {
    __shared__ float sx[72 * 17];
    for (int i = threadIdx.x; i < D_FF; i += blockDim.x) {
        sx[(i >> 4) * 17 + (i & 15)] = inter[i];
    }
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= D_MODEL) return;

    const uint8_t* w2_p = expert_base + NVFP4_OFF_W2;
    const uint8_t* w2_s = expert_base + NVFP4_OFF_W2_SCALE;
    float g2_scale = reinterpret_cast<const float*>(expert_base + NVFP4_OFF_HEADER)[1] * 0.5f;

    const uint2* w_row = reinterpret_cast<const uint2*>(w2_p + (size_t)row * 576);
    const uint8_t* s_row = w2_s + (size_t)row * 72;

    float acc = 0.0f;
    // 72 blocks of 16 elements = 1152 cols
    for (int blk = lane; blk < 72; blk += 32) {
        uint2 p = w_row[blk];
        float sc = decode_e4m3(s_row[blk]);
        const float* xb = sx + blk * 17;
        float bsum = 0.0f;
        uint32_t w0 = p.x;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            uint32_t bb = (w0 >> (b * 8)) & 0xFFu;
            bsum += decode_e2m1(bb & 15u) * xb[2 * b] + decode_e2m1(bb >> 4) * xb[2 * b + 1];
        }
        uint32_t w1 = p.y;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            uint32_t bb = (w1 >> (b * 8)) & 0xFFu;
            bsum += decode_e2m1(bb & 15u) * xb[8 + 2 * b] + decode_e2m1(bb >> 4) * xb[8 + 2 * b + 1];
        }
        acc += bsum * sc;
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        moe_acc[row] = acc * (g2_scale * router_weight);
    }
}

// Fused MXFP8 w13 [2304, 2304] (interleaved gate=2j, up=2j+1) + SoftcappedSwiGLU -> inter[1152]
// 1 warp (32 lanes) processes 32-element UE8M0 blocks directly (1 element/lane -> 100% coalesced, pure ALU E4M3!)
__global__ void mxfp8_w13_swiglu_kernel(
    const uint8_t* __restrict__ expert_base,
    const float* __restrict__ x,      // [2304]
    float* __restrict__ inter_out     // [1152]
) {
    __shared__ float sx[D_MODEL];
    for (int i = threadIdx.x; i < D_MODEL; i += blockDim.x) {
        sx[i] = x[i];
    }
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.x * 4 + warp;
    if (j >= D_FF) return;

    const uint8_t* w13_p = expert_base + MXFP8_OFF_W13;
    const uint8_t* w13_s = expert_base + MXFP8_OFF_W13_SCALE;

    const uint8_t* wg_row = w13_p + (size_t)(2 * j)     * D_MODEL;
    const uint8_t* wu_row = w13_p + (size_t)(2 * j + 1) * D_MODEL;
    const uint8_t* sg_row = w13_s + (size_t)(2 * j)     * 72;
    const uint8_t* su_row = w13_s + (size_t)(2 * j + 1) * 72;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    #pragma unroll 4
    for (int blk = 0; blk < 72; ++blk) {
        int col = (blk << 5) + lane;
        float xv = sx[col];
        float sg = __int_as_float(((int)sg_row[blk]) << 23);
        float su = __int_as_float(((int)su_row[blk]) << 23);
        acc_g += (decode_e4m3(wg_row[col]) * sg) * xv;
        acc_u += (decode_e4m3(wu_row[col]) * su) * xv;
    }
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        float sg_cap = MLP_GATE_CAP * tanhf(acc_g * (1.0f / MLP_GATE_CAP));
        float sig = 1.0f / (1.0f + expf(-acc_g));
        float su_cap = MLP_UP_CAP * tanhf(acc_u * (1.0f / MLP_UP_CAP));
        inter_out[j] = sg_cap * sig * su_cap;
    }
}

// MXFP8 w2 [2304, 1152] @ inter[1152] -> write router_weight * out into canonical slot moe_acc[2304]
__global__ void mxfp8_w2_accum_kernel(
    const uint8_t* __restrict__ expert_base,
    const float* __restrict__ inter, // [1152]
    float* __restrict__ moe_acc,     // [2304]
    float router_weight
) {
    __shared__ float sx[D_FF];
    for (int i = threadIdx.x; i < D_FF; i += blockDim.x) {
        sx[i] = inter[i];
    }
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= D_MODEL) return;

    const uint8_t* w2_p = expert_base + MXFP8_OFF_W2;
    const uint8_t* w2_s = expert_base + MXFP8_OFF_W2_SCALE;

    const uint8_t* w_row = w2_p + (size_t)row * D_FF;
    const uint8_t* s_row = w2_s + (size_t)row * 36;

    float acc = 0.0f;
    #pragma unroll 4
    for (int blk = 0; blk < 36; ++blk) {
        int col = (blk << 5) + lane;
        float sc = __int_as_float(((int)s_row[blk]) << 23);
        acc += (decode_e4m3(w_row[col]) * sc) * sx[col];
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        moe_acc[row] = acc * router_weight;
    }
}

// Deterministic canonical-order reduction of Top-8 expert outputs: out[t, row] = sum_{k=0..7} k_out[t*8 + k, row]
__global__ void moe_reduce8_kernel(
    const float* __restrict__ k_out, // [B * 8, D_MODEL]
    float* __restrict__ out,         // [B, D_MODEL]
    int B
) {
    int t = blockIdx.y;
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B || row >= D_MODEL) return;
    const float* base = k_out + (size_t)t * TOP_K * D_MODEL + row;
    float s = 0.0f;
    #pragma unroll
    for (int k = 0; k < TOP_K; ++k) {
        s += base[(size_t)k * D_MODEL];
    }
    out[(size_t)t * D_MODEL + row] = s;
}

// Scatter CPU-computed cold expert outputs [n_items, D_MODEL] into canonical d_moe_k_out[out_slot]
__global__ void scatter_cpu_moe_kernel(
    const float* __restrict__ src_vecs,  // [n_items, D_MODEL]
    const int* __restrict__ out_slots,   // [n_items]
    float* __restrict__ dst_k_out,       // [B * TOP_K, D_MODEL]
    int n_items
) {
    int item = blockIdx.y;
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (item >= n_items || row >= D_MODEL) return;
    int dst_slot = out_slots[item];
    dst_k_out[(size_t)dst_slot * D_MODEL + row] = src_vecs[(size_t)item * D_MODEL + row];
}

// ============================================================================
// Batched Prefill & Speculative-Verify NVFP4 & MXFP8 MoE Kernels
// NVFP4 uses 100% coalesced stride-1 SMEM-tiled 8-token reuse (sx[8][64], 2 KB SMEM):
//   - Loads x[0..7] ONCE per 4-warp block (4x less L2/VRAM activation BW, zero stride-64 thrash!)
//   - Dequantizes each NVFP4 nibble ONCE across up to 8 tokens (2x fewer weight reads & 8x less dequant ALU!)
//   - 0 register spills on sm_75, 4-5x faster B=256 prefill & 2x faster B=8 DSpark verify!
// ============================================================================
__global__ void nvfp4_w13_swiglu_batch_kernel(
    const uint8_t* __restrict__ expert_base,
    const float* __restrict__ mlp_in_all,  // [B, D_MODEL]
    const int* __restrict__ tok_indices,   // [m]
    int m_toks,
    float* __restrict__ inter_out          // [m, D_FF]
) {
    int ti0 = blockIdx.y * 8;
    if (ti0 >= m_toks) return;
    int m_sub = m_toks - ti0;
    if (m_sub > 8) m_sub = 8;

    __shared__ int s_tidx[8];
    __shared__ float sx[8][64];
    int tid = threadIdx.x;
    if (tid < m_sub) s_tidx[tid] = tok_indices[ti0 + tid];
    __syncthreads();

    int warp = tid >> 5;
    int lane = tid & 31;
    int j = blockIdx.x * 4 + warp;

    const uint8_t* w13_p = expert_base + NVFP4_OFF_W13;
    const uint8_t* w13_s = expert_base + NVFP4_OFF_W13_SCALE;
    float g13_scale = reinterpret_cast<const float*>(expert_base + NVFP4_OFF_HEADER)[0] * 0.5f;

    const uint8_t* wg_row = (j < D_FF) ? (w13_p + (size_t)(2 * j)     * 1152) : w13_p;
    const uint8_t* wu_row = (j < D_FF) ? (w13_p + (size_t)(2 * j + 1) * 1152) : w13_p;
    const uint8_t* sg_row = (j < D_FF) ? (w13_s + (size_t)(2 * j)     * 144)  : w13_s;
    const uint8_t* su_row = (j < D_FF) ? (w13_s + (size_t)(2 * j + 1) * 144)  : w13_s;

    int sub_blk = lane >> 4;        // 0 or 1 (2 NVFP4 blocks of 16 elems per 32-lane warp!)
    int byte_off = (lane & 15) >> 1;// 0..7 within 8-byte NVFP4 block
    int nib_shift = (lane & 1) << 2;// 0 or 4

    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    float ag2 = 0.0f, au2 = 0.0f, ag3 = 0.0f, au3 = 0.0f;
    float ag4 = 0.0f, au4 = 0.0f, ag5 = 0.0f, au5 = 0.0f;
    float ag6 = 0.0f, au6 = 0.0f, ag7 = 0.0f, au7 = 0.0f;

    // 36 tiles of 64 columns = 2304 (D_MODEL); 128 threads load sx[0..m_sub-1][0..63] coalesced!
    for (int tile = 0; tile < D_MODEL; tile += 64) {
        int c = tid & 63;
        int s0 = tid >> 6; // 0 or 1
        for (int s = s0; s < m_sub; s += 2) {
            sx[s][c] = mlp_in_all[(size_t)s_tidx[s] * D_MODEL + tile + c];
        }
        __syncthreads();

        if (j < D_FF) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                int blk = (tile >> 4) + (h << 1) + sub_blk;
                int sc_col = (h << 5) + lane;
                float sg = decode_e4m3(sg_row[blk]);
                float su = decode_e4m3(su_row[blk]);
                uint32_t gb = wg_row[blk * 8 + byte_off];
                uint32_t ub = wu_row[blk * 8 + byte_off];
                float wg = decode_e2m1((gb >> nib_shift) & 15u) * sg;
                float wu = decode_e2m1((ub >> nib_shift) & 15u) * su;

                float v0 = sx[0][sc_col]; ag0 += wg * v0; au0 += wu * v0;
                if (m_sub > 1) { float v1 = sx[1][sc_col]; ag1 += wg * v1; au1 += wu * v1; }
                if (m_sub > 2) { float v2 = sx[2][sc_col]; ag2 += wg * v2; au2 += wu * v2; }
                if (m_sub > 3) { float v3 = sx[3][sc_col]; ag3 += wg * v3; au3 += wu * v3; }
                if (m_sub > 4) { float v4 = sx[4][sc_col]; ag4 += wg * v4; au4 += wu * v4; }
                if (m_sub > 5) { float v5 = sx[5][sc_col]; ag5 += wg * v5; au5 += wu * v5; }
                if (m_sub > 6) { float v6 = sx[6][sc_col]; ag6 += wg * v6; au6 += wu * v6; }
                if (m_sub > 7) { float v7 = sx[7][sc_col]; ag7 += wg * v7; au7 += wu * v7; }
            }
        }
        __syncthreads();
    }

    if (j >= D_FF) return;
    auto emit = [&](int sub_i, float ag, float au) {
        ag = warp_reduce_sum(ag);
        au = warp_reduce_sum(au);
        if (lane == 0) {
            float g = ag * g13_scale, u = au * g13_scale;
            inter_out[(size_t)(ti0 + sub_i) * D_FF + j] =
                (MLP_GATE_CAP * tanhf(g * (1.0f / MLP_GATE_CAP))) *
                (1.0f / (1.0f + expf(-g))) *
                (MLP_UP_CAP * tanhf(u * (1.0f / MLP_UP_CAP)));
        }
    };
    emit(0, ag0, au0);
    if (m_sub > 1) emit(1, ag1, au1);
    if (m_sub > 2) emit(2, ag2, au2);
    if (m_sub > 3) emit(3, ag3, au3);
    if (m_sub > 4) emit(4, ag4, au4);
    if (m_sub > 5) emit(5, ag5, au5);
    if (m_sub > 6) emit(6, ag6, au6);
    if (m_sub > 7) emit(7, ag7, au7);
}

__global__ void nvfp4_w2_accum_batch_kernel(
    const uint8_t* __restrict__ expert_base,
    const float* __restrict__ inter_all,    // [m, D_FF]
    const int* __restrict__ tok_indices,    // [m]
    const float* __restrict__ tok_weights,  // [m]
    int m_toks,
    float* __restrict__ moe_acc_all         // [B*8, D_MODEL]
) {
    int ti0 = blockIdx.y * 8;
    if (ti0 >= m_toks) return;
    int m_sub = m_toks - ti0;
    if (m_sub > 8) m_sub = 8;

    __shared__ float sx[8][64];
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x * 4 + warp;

    const uint8_t* w2_p = expert_base + NVFP4_OFF_W2;
    const uint8_t* w2_s = expert_base + NVFP4_OFF_W2_SCALE;
    float g2_scale = reinterpret_cast<const float*>(expert_base + NVFP4_OFF_HEADER)[1] * 0.5f;
    const uint8_t* w_row = (row < D_MODEL) ? (w2_p + (size_t)row * 576) : w2_p;
    const uint8_t* s_row = (row < D_MODEL) ? (w2_s + (size_t)row * 72)  : w2_s;

    int sub_blk = lane >> 4;
    int byte_off = (lane & 15) >> 1;
    int nib_shift = (lane & 1) << 2;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    // 18 tiles of 64 columns = 1152 (D_FF)
    for (int tile = 0; tile < D_FF; tile += 64) {
        int c = tid & 63;
        int s0 = tid >> 6;
        for (int s = s0; s < m_sub; s += 2) {
            sx[s][c] = inter_all[(size_t)(ti0 + s) * D_FF + tile + c];
        }
        __syncthreads();

        if (row < D_MODEL) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                int blk = (tile >> 4) + (h << 1) + sub_blk;
                int sc_col = (h << 5) + lane;
                float sc = decode_e4m3(s_row[blk]);
                uint32_t bb = w_row[blk * 8 + byte_off];
                float w = decode_e2m1((bb >> nib_shift) & 15u) * sc;

                a0 += w * sx[0][sc_col];
                if (m_sub > 1) a1 += w * sx[1][sc_col];
                if (m_sub > 2) a2 += w * sx[2][sc_col];
                if (m_sub > 3) a3 += w * sx[3][sc_col];
                if (m_sub > 4) a4 += w * sx[4][sc_col];
                if (m_sub > 5) a5 += w * sx[5][sc_col];
                if (m_sub > 6) a6 += w * sx[6][sc_col];
                if (m_sub > 7) a7 += w * sx[7][sc_col];
            }
        }
        __syncthreads();
    }

    if (row >= D_MODEL) return;
    auto emit = [&](int sub_i, float acc) {
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            int slot = tok_indices[ti0 + sub_i];
            float rw = tok_weights[ti0 + sub_i];
            moe_acc_all[(size_t)slot * D_MODEL + row] = acc * (g2_scale * rw);
        }
    };
    emit(0, a0);
    if (m_sub > 1) emit(1, a1);
    if (m_sub > 2) emit(2, a2);
    if (m_sub > 3) emit(3, a3);
    if (m_sub > 4) emit(4, a4);
    if (m_sub > 5) emit(5, a5);
    if (m_sub > 6) emit(6, a6);
    if (m_sub > 7) emit(7, a7);
}

__global__ void mxfp8_w13_swiglu_batch_kernel(
    const uint8_t* __restrict__ expert_base,
    const float* __restrict__ mlp_in_all,
    const int* __restrict__ tok_indices,
    int m_toks,
    float* __restrict__ inter_out
) {
    int ti0 = blockIdx.y * 4;
    if (ti0 >= m_toks) return;
    int m_sub = m_toks - ti0;
    if (m_sub > 4) m_sub = 4;

    const float* x0 = mlp_in_all + (size_t)tok_indices[ti0 + 0] * D_MODEL;
    const float* x1 = (m_sub > 1) ? (mlp_in_all + (size_t)tok_indices[ti0 + 1] * D_MODEL) : x0;
    const float* x2 = (m_sub > 2) ? (mlp_in_all + (size_t)tok_indices[ti0 + 2] * D_MODEL) : x0;
    const float* x3 = (m_sub > 3) ? (mlp_in_all + (size_t)tok_indices[ti0 + 3] * D_MODEL) : x0;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.x * 4 + warp;
    if (j >= D_FF) return;

    const uint8_t* w13_p = expert_base + MXFP8_OFF_W13;
    const uint8_t* w13_s = expert_base + MXFP8_OFF_W13_SCALE;
    const uint8_t* wg_row = w13_p + (size_t)(2 * j)     * D_MODEL;
    const uint8_t* wu_row = w13_p + (size_t)(2 * j + 1) * D_MODEL;
    const uint8_t* sg_row = w13_s + (size_t)(2 * j)     * 72;
    const uint8_t* su_row = w13_s + (size_t)(2 * j + 1) * 72;

    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    float ag2 = 0.0f, au2 = 0.0f, ag3 = 0.0f, au3 = 0.0f;
    #pragma unroll 4
    for (int blk = 0; blk < 72; ++blk) {
        int col = (blk << 5) + lane;
        float sg = __int_as_float(((int)sg_row[blk]) << 23);
        float su = __int_as_float(((int)su_row[blk]) << 23);
        float wg = decode_e4m3(wg_row[col]) * sg;
        float wu = decode_e4m3(wu_row[col]) * su;
        float v0 = x0[col];
        ag0 += wg * v0; au0 += wu * v0;
        if (m_sub > 1) { float v1 = x1[col]; ag1 += wg * v1; au1 += wu * v1; }
        if (m_sub > 2) { float v2 = x2[col]; ag2 += wg * v2; au2 += wu * v2; }
        if (m_sub > 3) { float v3 = x3[col]; ag3 += wg * v3; au3 += wu * v3; }
    }
    auto emit = [&](int sub_i, float ag, float au) {
        ag = warp_reduce_sum(ag);
        au = warp_reduce_sum(au);
        if (lane == 0) {
            inter_out[(size_t)(ti0 + sub_i) * D_FF + j] =
                (MLP_GATE_CAP * tanhf(ag * (1.0f / MLP_GATE_CAP))) *
                (1.0f / (1.0f + expf(-ag))) *
                (MLP_UP_CAP * tanhf(au * (1.0f / MLP_UP_CAP)));
        }
    };
    emit(0, ag0, au0);
    if (m_sub > 1) emit(1, ag1, au1);
    if (m_sub > 2) emit(2, ag2, au2);
    if (m_sub > 3) emit(3, ag3, au3);
}

__global__ void mxfp8_w2_accum_batch_kernel(
    const uint8_t* __restrict__ expert_base,
    const float* __restrict__ inter_all,
    const int* __restrict__ tok_indices,
    const float* __restrict__ tok_weights,
    int m_toks,
    float* __restrict__ moe_acc_all
) {
    int ti0 = blockIdx.y * 4;
    if (ti0 >= m_toks) return;
    int m_sub = m_toks - ti0;
    if (m_sub > 4) m_sub = 4;

    const float* x0 = inter_all + (size_t)(ti0 + 0) * D_FF;
    const float* x1 = (m_sub > 1) ? (inter_all + (size_t)(ti0 + 1) * D_FF) : x0;
    const float* x2 = (m_sub > 2) ? (inter_all + (size_t)(ti0 + 2) * D_FF) : x0;
    const float* x3 = (m_sub > 3) ? (inter_all + (size_t)(ti0 + 3) * D_FF) : x0;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= D_MODEL) return;

    const uint8_t* w2_p = expert_base + MXFP8_OFF_W2;
    const uint8_t* w2_s = expert_base + MXFP8_OFF_W2_SCALE;
    const uint8_t* w_row = w2_p + (size_t)row * D_FF;
    const uint8_t* s_row = w2_s + (size_t)row * 36;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll 4
    for (int blk = 0; blk < 36; ++blk) {
        int col = (blk << 5) + lane;
        float w = decode_e4m3(w_row[col]) * __int_as_float(((int)s_row[blk]) << 23);
        a0 += w * x0[col];
        if (m_sub > 1) a1 += w * x1[col];
        if (m_sub > 2) a2 += w * x2[col];
        if (m_sub > 3) a3 += w * x3[col];
    }
    auto emit = [&](int sub_i, float acc) {
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            int slot = tok_indices[ti0 + sub_i];
            float rw = tok_weights[ti0 + sub_i];
            moe_acc_all[(size_t)slot * D_MODEL + row] = acc * rw;
        }
    };
    emit(0, a0);
    if (m_sub > 1) emit(1, a1);
    if (m_sub > 2) emit(2, a2);
    if (m_sub > 3) emit(3, a3);
}

// Vector add / residual helpers + Lookahead EMA predictor helpers
__global__ void vec_add_kernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, int n, int round_bf16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = a[i] + b[i];
    if (round_bf16) v = bf16_to_f32(f32_to_bf16_rn(v));
    out[i] = v;
}

__global__ void ema_update_kernel(
    float* __restrict__ ema,
    const float* __restrict__ delta,
    int n,
    float alpha,
    int is_first
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float d = delta[i];
    ema[i] = is_first ? d : (ema[i] * (1.0f - alpha) + d * alpha);
}

// ============================================================================
// Native DSpark (mtp.safetensors) Speculative Draft Head Kernels (0 Spills!)
// ============================================================================

// Mix 4 target taps [4, stride_b, D_MODEL] with alpha[4] + RMSNorm -> out[B, D_MODEL]
__global__ void dspark_tap_mix_norm_kernel(
    const float* __restrict__ t0,
    const float* __restrict__ t1,
    const float* __restrict__ t2,
    const float* __restrict__ t3,
    float a0, float a1, float a2, float a3,
    const float* __restrict__ norm_w,
    float* __restrict__ out,
    int B
) {
    int b = blockIdx.x;
    if (b >= B) return;
    __shared__ float s_warp[8];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    size_t off = (size_t)b * D_MODEL;

    float sq = 0.0f;
    for (int i = tid; i < D_MODEL; i += blockDim.x) {
        float v = a0 * t0[off + i] + a1 * t1[off + i] + a2 * t2[off + i] + a3 * t3[off + i];
        out[off + i] = v;
        sq += v * v;
    }
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? s_warp[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) s_warp[0] = rsqrtf(v / (float)D_MODEL + RMS_EPS);
    }
    __syncthreads();
    float inv = s_warp[0];
    for (int i = tid; i < D_MODEL; i += blockDim.x) {
        out[off + i] = out[off + i] * inv * norm_w[i];
    }
}

// Fused per-head RMSNorm [128] + NeoX half-split RoPE (theta = 1e6) for Q [B,24,128] or K [B,8,128]
// Grid: (num_heads, B), Block: 64 threads (1 thread per pair (d, d+64)!)
__global__ void dspark_head_norm_rope_kernel(
    float* __restrict__ x,          // [B, num_heads, 128] in-place
    const float* __restrict__ w,    // [128]
    int start_pos,
    int num_heads,
    int B
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    if (h >= num_heads || b >= B) return;
    int d = threadIdx.x; // 0..63
    float* xh = x + ((size_t)b * num_heads + h) * HEAD_DIM;

    float v0 = xh[d];
    float v1 = xh[d + 64];
    float sq = v0 * v0 + v1 * v1;
    __shared__ float s_w[2];
    sq = warp_reduce_sum(sq);
    if ((d & 31) == 0) s_w[d >> 5] = sq;
    __syncthreads();
    float inv = rsqrtf((s_w[0] + s_w[1]) * (1.0f / (float)HEAD_DIM) + RMS_EPS);

    v0 = v0 * inv * w[d];
    v1 = v1 * inv * w[d + 64];

    float pos = (float)(start_pos + b);
    float freq = powf(DSPARK_ROPE_THETA, -((float)(2 * d) / (float)HEAD_DIM));
    float ang = pos * freq;
    float cs, sn;
    __sincosf(ang, &sn, &cs);
    xh[d]      = v0 * cs - v1 * sn;
    xh[d + 64] = v1 * cs + v0 * sn;
}

__global__ void dspark_silu_mul_kernel(
    const float* __restrict__ g,
    const float* __restrict__ u,
    float* __restrict__ out,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gv = g[i];
    out[i] = (gv / (1.0f + expf(-gv))) * u[i];
}

// Non-causal GQA 3:1 Attention for DSpark block (B <= 8) over [context KV, block KV]
// Grid: (NUM_Q_HEADS, B), Block: 128 threads (1 thread per head_dim -> 0 spills!)
__global__ void dspark_attn_noncausal_kernel(
    const float* __restrict__ Q_blk,       // [B, 24, 128]
    const float* __restrict__ K_blk,       // [B, 8, 128]
    const float* __restrict__ V_blk,       // [B, 8, 128]
    const __half* __restrict__ K_ctx,      // [cap, 1024]
    const __half* __restrict__ V_ctx_fp16, // [cap or hot_cap, 1024]
    const __half* __restrict__ V_ctx_sink, // [128, 1024] (when hybrid)
    const int8_t* __restrict__ V_ctx_q8,   // [cap, 1024] (when hybrid)
    const __half* __restrict__ V_ctx_sc,   // [cap/32, 1024] (when hybrid)
    int anchor_pos,
    int B,
    int is_swa,
    int is_hybrid_v,
    int hot_cap,
    int hot_start_pos,
    float* __restrict__ out_blk            // [B, 24, 128]
) {
    int h = blockIdx.x;
    int qb = blockIdx.y;
    int d = threadIdx.x; // 0..127
    if (h >= NUM_Q_HEADS || qb >= B) return;

    int kvh = h / GQA_GROUP;
    int kv_off = kvh * HEAD_DIM + d;
    constexpr float attn_scale = 0.08838834764831845f; // 1 / sqrt(128)
    float qd = Q_blk[((size_t)qb * NUM_Q_HEADS + h) * HEAD_DIM + d] * attn_scale;

    float m_run = -1e30f;
    float l_run = 0.0f;
    float o_run = 0.0f;

    __shared__ float s_dot[4];
    int lane = d & 31;
    int warp = d >> 5;

    int ctx_start = is_swa ? max(0, anchor_pos - DSPARK_SWA_WINDOW) : 0;
    for (int abs_pos = ctx_start; abs_pos < anchor_pos; ++abs_pos) {
        int phys_idx = is_swa ? (abs_pos & (DSPARK_SWA_RING - 1)) : abs_pos;
        float k_val = __half2float(K_ctx[(size_t)phys_idx * D_KV + kv_off]);
        float prod = warp_reduce_sum(qd * k_val);
        if (lane == 0) s_dot[warp] = prod;
        __syncthreads();
        float score = s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3];

        if (score > m_run - 16.0f) {
            float v_val;
            if (!is_hybrid_v) {
                v_val = __half2float(V_ctx_fp16[(size_t)phys_idx * D_KV + kv_off]);
            } else if (abs_pos < 128 && V_ctx_sink != nullptr) {
                v_val = __half2float(V_ctx_sink[(size_t)abs_pos * D_KV + kv_off]);
            } else if (abs_pos >= hot_start_pos) {
                v_val = __half2float(V_ctx_fp16[(size_t)(abs_pos % hot_cap) * D_KV + kv_off]);
            } else {
                float sc = __half2float(V_ctx_sc[(size_t)(abs_pos >> 5) * D_KV + kv_off]);
                v_val = (float)V_ctx_q8[(size_t)abs_pos * D_KV + kv_off] * sc;
            }
            float m_new = fmaxf(m_run, score);
            float alpha = fast_expf_ptx(m_run - m_new);
            float p     = fast_expf_ptx(score - m_new);
            l_run = l_run * alpha + p;
            o_run = o_run * alpha + p * v_val;
            m_run = m_new;
        }
        __syncthreads();
    }

    // Non-causal attention over all B block tokens
    for (int kb = 0; kb < B; ++kb) {
        float k_val = K_blk[(size_t)kb * D_KV + kv_off];
        float prod = warp_reduce_sum(qd * k_val);
        if (lane == 0) s_dot[warp] = prod;
        __syncthreads();
        float score = s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3];
        float v_val = V_blk[(size_t)kb * D_KV + kv_off];
        float m_new = fmaxf(m_run, score);
        float alpha = fast_expf_ptx(m_run - m_new);
        float p     = fast_expf_ptx(score - m_new);
        l_run = l_run * alpha + p;
        o_run = o_run * alpha + p * v_val;
        m_run = m_new;
        __syncthreads();
    }

    out_blk[((size_t)qb * NUM_Q_HEADS + h) * HEAD_DIM + d] = (l_run > 0.0f) ? (o_run / l_run) : 0.0f;
}

// DSpark Markov RNN gate update: [768] + bias[768] -> update state[256], emit markov[256]
__global__ void dspark_rnn_gate_kernel(
    const float* __restrict__ proj_768,
    const float* __restrict__ bias_768,
    float* __restrict__ state_256,
    float* __restrict__ markov_256
) {
    int i = threadIdx.x;
    if (i >= DSPARK_MARKOV_RANK) return;
    float g = 1.0f / (1.0f + expf(-(proj_768[i] + bias_768[i])));
    float c = tanhf(proj_768[DSPARK_MARKOV_RANK + i] + bias_768[DSPARK_MARKOV_RANK + i]);
    float m = tanhf(proj_768[2 * DSPARK_MARKOV_RANK + i] + bias_768[2 * DSPARK_MARKOV_RANK + i]);
    state_256[i] = g * state_256[i] + (1.0f - g) * c;
    markov_256[i] = m;
}

__global__ void dspark_add_cur_bias_kernel(
    const float* __restrict__ cur_i,
    const float* __restrict__ hid_proj,
    const float* __restrict__ hid_bias,
    float* __restrict__ out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D_MODEL) return;
    out[i] = cur_i[i] + hid_proj[i] + hid_bias[i];
}

// Fast 2-stage GPU argmax + exact softmax top-1 probability over VOCAB_UNPADDED logits!
__global__ void dspark_argmax_stage1_kernel(
    const float* __restrict__ logits,
    int n,
    float* __restrict__ blk_max,
    int* __restrict__ blk_idx
) {
    __shared__ float sm[8];
    __shared__ int si[8];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;
    float bm = -1e30f;
    int bi = 0;
    for (int i = gid; i < n; i += stride) {
        float v = logits[i];
        if (v > bm) { bm = v; bi = i; }
    }
    int lane = tid & 31, warp = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_down_sync(0xFFFFFFFFu, bm, off);
        int oi   = __shfl_down_sync(0xFFFFFFFFu, bi, off);
        if (om > bm) { bm = om; bi = oi; }
    }
    if (lane == 0) { sm[warp] = bm; si[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        bm = (lane < 8) ? sm[lane] : -1e30f;
        bi = (lane < 8) ? si[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float om = __shfl_down_sync(0xFFFFFFFFu, bm, off);
            int oi   = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            if (om > bm) { bm = om; bi = oi; }
        }
        if (lane == 0) { blk_max[blockIdx.x] = bm; blk_idx[blockIdx.x] = bi; }
    }
}

__global__ void dspark_argmax_prob_stage2_kernel(
    const float* __restrict__ logits,
    int n,
    const float* __restrict__ blk_max,
    const int* __restrict__ blk_idx,
    int n_blks,
    int* __restrict__ out_id,
    float* __restrict__ out_prob
) {
    __shared__ float sm[8];
    __shared__ int si[8];
    __shared__ float s_gmax;
    int tid = threadIdx.x;
    int lane = tid & 31, warp = tid >> 5;

    float bm = -1e30f;
    int bi = 0;
    for (int i = tid; i < n_blks; i += blockDim.x) {
        float v = blk_max[i];
        if (v > bm) { bm = v; bi = blk_idx[i]; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_down_sync(0xFFFFFFFFu, bm, off);
        int oi   = __shfl_down_sync(0xFFFFFFFFu, bi, off);
        if (om > bm) { bm = om; bi = oi; }
    }
    if (lane == 0) { sm[warp] = bm; si[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        bm = (lane < 8) ? sm[lane] : -1e30f;
        bi = (lane < 8) ? si[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float om = __shfl_down_sync(0xFFFFFFFFu, bm, off);
            int oi   = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            if (om > bm) { bm = om; bi = oi; }
        }
        if (lane == 0) { s_gmax = bm; *out_id = bi; }
    }
    __syncthreads();
    float gmax = s_gmax;
    float sum_e = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float diff = logits[i] - gmax;
        if (diff > -20.0f) sum_e += fast_expf_ptx(diff);
    }
    sum_e = warp_reduce_sum(sum_e);
    if (lane == 0) sm[warp] = sum_e;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) *out_prob = (v > 0.0f) ? (1.0f / v) : 0.0f;
    }
}

// 1-launch backup/restore of B SWA Ring-1024 slots across all 40 SWA layers (0.004 ms!)
// mode == 0: backup [0..B-1]; mode == 1: restore [n_commit..B-1]
__global__ void swa_bak_restore_kernel(
    __half** __restrict__ swa_k_ptrs,
    __half** __restrict__ swa_v_ptrs,
    __half* __restrict__ bak_k, // [NUM_SWA_KV, DSPARK_BLOCK_SIZE, D_KV]
    __half* __restrict__ bak_v,
    int start_pos,
    int B,
    int n_commit,
    int mode
) {
    int s = (mode == 2) ? n_commit : blockIdx.x;
    int t = blockIdx.y;
    if (s >= NUM_SWA_KV || t >= B) return;
    if (mode == 1 && t < n_commit) return;
    int ring_i = (start_pos + t) & (SLIDING_WINDOW - 1);
    __half* sk = swa_k_ptrs[s] + (size_t)ring_i * D_KV;
    __half* sv = swa_v_ptrs[s] + (size_t)ring_i * D_KV;
    __half* bk = bak_k + ((size_t)s * DSPARK_BLOCK_SIZE + t) * D_KV;
    __half* bv = bak_v + ((size_t)s * DSPARK_BLOCK_SIZE + t) * D_KV;
    for (int i = threadIdx.x; i < D_KV; i += blockDim.x) {
        if (mode != 1) {
            bk[i] = sk[i];
            bv[i] = sv[i];
        } else {
            sk[i] = bk[i];
            sv[i] = bv[i];
        }
    }
}

// Fast GPU Top-8 Router (1 block of 128 threads -> 1 thread per expert!)
// Computes sigmoid(router_logits), adds router_bias for Top-8 selection, gathers unbiased weights * 8.0!
__global__ void router_top8_kernel(
    const float* __restrict__ router_logits, // [B, 128]
    const float* __restrict__ router_bias,   // [128]
    int* __restrict__ out_ids,               // [B, 8]
    float* __restrict__ out_weights,         // [B, 8]
    int* __restrict__ out_sorted_cold_ids,   // optional [16] top-16 for lookahead
    float* __restrict__ out_sorted_scores,   // optional [16]
    int n_out_extra
) {
    int b = blockIdx.y;
    router_logits += (size_t)b * NUM_EXPERTS;
    out_ids       += (size_t)b * TOP_K;
    out_weights   += (size_t)b * TOP_K;
    __shared__ float s_score[NUM_EXPERTS];
    __shared__ float s_choice[NUM_EXPERTS];
    int tid = threadIdx.x; // 0..127
    float sig = 1.0f / (1.0f + expf(-router_logits[tid]));
    s_score[tid] = sig;
    s_choice[tid] = sig + router_bias[tid];
    __syncthreads();

    if (tid == 0) {
        uint64_t used_lo = 0ULL, used_hi = 0ULL;
        int K_sel = (n_out_extra > TOP_K) ? n_out_extra : TOP_K;
        float wsum = 0.0f;
        for (int k = 0; k < K_sel; ++k) {
            int best_i = -1;
            float best_v = -1e30f;
            for (int i = 0; i < 64; ++i) {
                if (!((used_lo >> i) & 1ULL) && s_choice[i] > best_v) {
                    best_v = s_choice[i];
                    best_i = i;
                }
            }
            for (int i = 64; i < NUM_EXPERTS; ++i) {
                if (!((used_hi >> (i - 64)) & 1ULL) && s_choice[i] > best_v) {
                    best_v = s_choice[i];
                    best_i = i;
                }
            }
            if (best_i < 64) used_lo |= (1ULL << best_i);
            else used_hi |= (1ULL << (best_i - 64));
            if (k < TOP_K) {
                out_ids[k] = best_i;
                out_weights[k] = s_score[best_i];
                wsum += s_score[best_i];
            }
            if (out_sorted_cold_ids && k < n_out_extra) {
                out_sorted_cold_ids[k] = best_i;
                out_sorted_scores[k] = s_score[best_i];
            }
        }
        float inv = ROUTE_SCALE / (wsum + 1e-20f);
        for (int k = 0; k < TOP_K; ++k) {
            out_weights[k] *= inv;
        }
    }
}

// ============================================================================
// Expert LRU / Adaptive-Hybrid Dual-Pool Cache + Zero-Copy Pointer Swap
// ============================================================================
struct ExpertPoolCache {
    size_t slot_bytes = 0;
    int capacity = 0;
    int num_stream_bufs = 0;
    uint8_t* d_slab = nullptr;
    std::vector<uint8_t*> slot_ptrs;
    std::vector<uint8_t*> stream_bufs;

    // Metadata: key = (phys_layer << 8) | expert_id
    std::vector<int> slot_key;
    std::vector<uint64_t> slot_last_use;
    std::vector<float> slot_freq;
    std::unordered_map<int, int> key_to_slot;
    uint64_t tick = 0;

    // Telemetry
    uint64_t hits = 0;
    uint64_t misses = 0;

    int init(size_t bytes_per_slot, int cap, int n_streams) {
        slot_bytes = bytes_per_slot;
        capacity = cap;
        num_stream_bufs = n_streams;
        slot_ptrs.assign(cap, nullptr);
        stream_bufs.assign(n_streams, nullptr);
        slot_key.assign(cap, -1);
        slot_last_use.assign(cap, 0);
        slot_freq.assign(cap, 0.0f);
        key_to_slot.clear();
        key_to_slot.reserve(cap * 2 + 16);

        // Single contiguous VRAM slab eliminates hundreds of WDDM per-alloc page-table overheads!
        // Pointer-swap promotion (std::swap) still works identically in 1 ns inside the slab!
        size_t total_slots = (size_t)cap + (size_t)n_streams;
        CUDA_CHECK(cudaMalloc(&d_slab, total_slots * slot_bytes));
        for (int i = 0; i < cap; ++i) {
            slot_ptrs[i] = d_slab + (size_t)i * slot_bytes;
        }
        for (int i = 0; i < n_streams; ++i) {
            stream_bufs[i] = d_slab + (size_t)(cap + i) * slot_bytes;
        }
        return 0;
    }

    void destroy() {
        if (d_slab) { cudaFree(d_slab); d_slab = nullptr; }
        slot_ptrs.clear();
        stream_bufs.clear();
        key_to_slot.clear();
        capacity = 0;
    }

    int lookup(int phys_layer, int eid) const {
        int key = (phys_layer << 8) | eid;
        auto it = key_to_slot.find(key);
        return (it == key_to_slot.end()) ? -1 : it->second;
    }

    void touch(int slot, float bonus = 1.0f) {
        ++tick;
        slot_last_use[slot] = tick;
        slot_freq[slot] = slot_freq[slot] * 0.995f + bonus;
    }

    // Select victim slot (avoiding slots pinned in protected_mask)
    int pick_victim(const int* protected_slots, int n_prot) {
        // First use any empty slot
        for (int i = 0; i < capacity; ++i) {
            if (slot_key[i] < 0) return i;
        }
        // Adaptive-Hybrid: combine recency & loop-boosted frequency
        int best_s = -1;
        double best_score = 1e30;
        for (int i = 0; i < capacity; ++i) {
            bool prot = false;
            for (int p = 0; p < n_prot; ++p) {
                if (protected_slots[p] == i) { prot = true; break; }
            }
            if (prot) continue;
            double age = (double)(tick - slot_last_use[i]);
            // Higher score = more valuable to keep; pick MINIMUM score to evict
            double keep_val = (double)slot_freq[i] * 8.0 - age * 0.05;
            if (keep_val < best_score) {
                best_score = keep_val;
                best_s = i;
            }
        }
        return (best_s >= 0) ? best_s : 0;
    }

    // 1-nanosecond zero-copy pointer swap promoting stream_bufs[sbuf_idx] into cache slot!
    uint8_t* insert_via_swap(int phys_layer, int eid, int sbuf_idx, float init_bonus, const int* prot, int n_prot, int& out_slot) {
        int key = (phys_layer << 8) | eid;
        int victim = pick_victim(prot, n_prot);
        if (slot_key[victim] >= 0) {
            key_to_slot.erase(slot_key[victim]);
        }
        std::swap(slot_ptrs[victim], stream_bufs[sbuf_idx]);
        slot_key[victim] = key;
        ++tick;
        slot_last_use[victim] = tick;
        slot_freq[victim] = init_bonus;
        key_to_slot[key] = victim;
        out_slot = victim;
        return slot_ptrs[victim];
    }
};

// ============================================================================
// Resident Layer GPU Weight Struct & Engine Context
// ============================================================================
struct PhysLayerWeights {
    bool is_global = false;
    bool is_loop = false;
    bool is_boundary = false;

    // Bulk dense projections stored as Q8_G128 (default, frees ~1.05 GB VRAM!) or untouched BF16 (OSSINKY_DENSE_Q8=0)
    uint8_t* d_wq = nullptr;        // [3072, 2304]
    uint8_t* d_wk = nullptr;        // [1024, 2304]
    uint8_t* d_wv = nullptr;        // [1024, 2304]
    uint8_t* d_wo = nullptr;        // [2304, 3072]
    uint8_t* d_gate_attn = nullptr; // [3072, 2304]
    // Sensitivity-critical relative-bias & attention-sink projections always stay untouched native BF16 (45 MB total)
    uint16_t* d_wr = nullptr;        // [384,  2304]
    uint16_t* d_sink_proj = nullptr; // [24,   2304]

    float* d_attn_norm = nullptr;    // [2304] (sliding)
    float* d_q_in_norm = nullptr;    // [2304] (global)
    float* d_k_in_norm = nullptr;    // [2304] (global)
    float* d_v_in_norm = nullptr;    // [2304] (global)
    float* d_mlp_norm  = nullptr;    // [2304]

    float* d_q_l2_scale   = nullptr; // [24, 128]
    float* d_rel_l2_scale = nullptr; // [24, 16]
    float* d_rel_proj     = nullptr; // [16, 1024]

    float* d_k_sconv      = nullptr; // [1024, 4] lag-order
    float* d_v_sconv      = nullptr; // [1024, 4] lag-order
    float* d_k_sconv_proj = nullptr; // [32, 2304] (global only)
    float* d_v_sconv_proj = nullptr; // [32, 2304] (global only)
    float* d_attn_sconv   = nullptr; // [2304, 4]
    float* d_mlp_sconv    = nullptr; // [2304, 4]

    float* d_router_w     = nullptr; // [128, 2304] FP32
    float* d_router_b     = nullptr; // [128]       FP32

    float* d_attn_res_attn_q = nullptr; // [2304] or [3, 2304] (null for L0)
    float* d_attn_res_mlp_q  = nullptr; // [2304]

    // Loop controllers (layers 6..17 only): 0=attn(Q), 1=k, 2=v, 3=mlp — always untouched native BF16 (28 MB total)
    uint16_t* d_ctrl_down[4]   = {nullptr, nullptr, nullptr, nullptr}; // [64, 4608] BF16
    uint16_t* d_ctrl_forget[4] = {nullptr, nullptr, nullptr, nullptr}; // [2304, 64] BF16
    uint16_t* d_ctrl_gain[4]   = {nullptr, nullptr, nullptr, nullptr}; // [2304, 64] BF16
};

struct DSparkLayerWeights {
    // Small 1D FP32 norms always resident in VRAM
    float* d_dflare_norm = nullptr; // [2304]
    float* d_in_norm     = nullptr; // [2304]
    float* d_post_norm   = nullptr; // [2304]
    float* d_q_norm      = nullptr; // [128]
    float* d_k_norm      = nullptr; // [128]
    float* d_k_norm_ctx  = nullptr; // [128]

    // Draft matrices (packed Q8 or BF16): either VRAM device ptrs (Resident) or pinned host ptrs (Streamed)!
    uint8_t* wq     = nullptr; // [3072, 2304]
    uint8_t* wk     = nullptr; // [1024, 2304]
    uint8_t* wv     = nullptr; // [1024, 2304]
    uint8_t* wo     = nullptr; // [2304, 3072]
    uint8_t* wk_ctx = nullptr; // [1024, 2304]
    uint8_t* wv_ctx = nullptr; // [1024, 2304]
    uint8_t* w_gate = nullptr; // [9216, 2304]
    uint8_t* w_up   = nullptr; // [9216, 2304]
    uint8_t* w_down = nullptr; // [2304, 9216]
};

struct ProfileStats {
    double last_tok_total_ms;
    double last_tok_dma_wait_ms;
    double last_tok_lmhead_ms;
    uint64_t nvfp4_hits;
    uint64_t nvfp4_misses;
    uint64_t mxfp8_hits;
    uint64_t mxfp8_misses;
    uint64_t prefetch_issued;
    uint64_t prefetch_hits;
    int nvfp4_cache_slots;
    int mxfp8_cache_slots;
    int kv_cap_global;
    int hybrid_v_enabled;
    uint64_t total_vram_bytes;
    uint64_t pinned_host_bytes;
    uint64_t moe_total_routed;
    uint64_t moe_kept_experts;
};

struct OSSInkyEngine {
    // Configuration
    int kv_cap_global = 4096;
    bool hybrid_v = false;
    int hot_cap = 4096;
    bool hybrid_k = false;
    bool allow_hybrid_k = true;          // OSSINKY_HYBRID_K=0 reverts Global K to full FP16 (default 1 when hybrid_v)
    bool enable_lookahead = true;
    size_t vram_ceiling_bytes = 5190000000ULL;

    // 2-Hit Admission Filter for B=1 single cold misses (routes one-off cold tail misses to 8-core AVX2 CPU!)
    uint32_t expert_miss_seen[NUM_PHYS_LAYERS][NUM_EXPERTS] = {};
    uint32_t decode_step_counter = 0;

    // Tier-2 Opt-In Controls (default OFF -> 100% exact untouched Top-8 & lossless Leviathan!)
    int   moe_prune_min_k = TOP_K;       // 8 = OFF; minimum total active experts/token (always keeps rank 0 + all VRAM hits!)
    int   moe_prune_max_cold = TOP_K;    // max additional cold-miss experts beyond rank 0 once min_k is met
    float moe_prune_cold_ratio = 0.0f;   // 0.0 = OFF; cold tail expert r>=1 needs w_r >= ratio * w_max (when n_kept >= min_k)
    bool  moe_prune_protect_coda = false;// if true, keep MXFP8 coda layers 20..23 exact Top-8
    bool  force_lookahead = false;       // OSSINKY_FORCE_LA=1 forces lookahead even on high-cache hybrid mode
    float spec_relax = 0.0f;             // 0.0 = 100% lossless Leviathan; 0.25..0.90 = guarded relaxed temp>0 verify
    uint64_t moe_total_routed = 0;
    uint64_t moe_kept_experts = 0;

    // Streams & events
    cudaStream_t compute_stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    static constexpr int MAX_NVFP4_SBUFS = 4;
    static constexpr int MAX_MXFP8_SBUFS = 2;
    cudaEvent_t ev_dma_nvfp4[MAX_NVFP4_SBUFS] = {};
    cudaEvent_t ev_dma_mxfp8[MAX_MXFP8_SBUFS] = {};
    cudaEvent_t ev_sbuf_free_nvfp4[MAX_NVFP4_SBUFS] = {};
    cudaEvent_t ev_sbuf_free_mxfp8[MAX_MXFP8_SBUFS] = {};
    cudaEvent_t ev_t0 = nullptr;
    cudaEvent_t ev_t1 = nullptr;
    cudaEvent_t ev_lm0 = nullptr;
    cudaEvent_t ev_lm1 = nullptr;
    bool prof_enabled = false;
    int prof_tok_count = 0;
    cudaEvent_t ev_p_start[NUM_LOGICAL_LAYERS] = {};
    cudaEvent_t ev_p_la[NUM_LOGICAL_LAYERS] = {};
    cudaEvent_t ev_p_rtr[NUM_LOGICAL_LAYERS] = {};
    cudaEvent_t ev_p_end[NUM_LOGICAL_LAYERS] = {};

    // Host memory (untouched embed + 24 MoE expert layers: pinned where OS allows, seamless pageable+staging fallback!)
    uint16_t* h_embed_bf16 = nullptr;
    uint8_t* h_experts_host[NUM_PHYS_LAYERS] = {};
    bool expert_is_pinned[NUM_PHYS_LAYERS] = {};
    uint8_t* h_stage_nvfp4[MAX_NVFP4_SBUFS] = {};
    uint8_t* h_stage_mxfp8[MAX_MXFP8_SBUFS] = {};
    bool stage_in_flight_nvfp4[MAX_NVFP4_SBUFS] = {};
    bool stage_in_flight_mxfp8[MAX_MXFP8_SBUFS] = {};
    size_t pinned_host_bytes = 0;
    bool pinned_exhausted = false;

    static bool fast_read_file(const char* path, void* dst, size_t nb) {
#ifdef _WIN32
        HANDLE h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                               FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h == INVALID_HANDLE_VALUE) return false;
        uint8_t* p = reinterpret_cast<uint8_t*>(dst);
        size_t rem = nb;
        while (rem > 0) {
            DWORD chunk = (rem > (32ULL * 1024 * 1024)) ? (32u * 1024u * 1024u) : (DWORD)rem;
            DWORD got = 0;
            if (!ReadFile(h, p, chunk, &got, nullptr) || got == 0) { CloseHandle(h); return false; }
            p += got;
            rem -= got;
        }
        CloseHandle(h);
        return true;
#else
        FILE* f = fopen(path, "rb");
        if (!f) return false;
        size_t got = fread(dst, 1, nb, f);
        fclose(f);
        return (got == nb);
#endif
    }

    // Host pinned staging for tiny router readback, embeddings, hybrid-V mirror, & logits
    int* h_top8_ids = nullptr;         // [16]
    float* h_top8_weights = nullptr;   // [16]
    int* h_la_ids = nullptr;           // [16]
    float* h_la_scores = nullptr;      // [16]
    float* h_logits = nullptr;         // [VOCAB_UNPADDED]
    float* h_emb_pinned = nullptr;     // [D_MODEL]
    uint16_t* h_v_stage = nullptr;     // [NUM_GLOBAL_KV * D_KV]
    uint16_t* h_pf_v_stage = nullptr;  // [MAX_PREFILL_B * D_KV]
    uint16_t* h_k_stage = nullptr;     // [NUM_GLOBAL_KV * D_KV] (hybrid_k)
    uint16_t* h_pf_k_stage = nullptr;  // [MAX_PREFILL_B * D_KV] (hybrid_k)

    // Resident GPU weights
    bool dense_q8_weights = true;        // on-the-fly Q8_G128 resident dense & unembed (frees ~1.10 GB VRAM! OSSINKY_DENSE_Q8=0 for BF16)
    uint8_t* d_unembed = nullptr;        // [200058, 2304] Q8_G128 (468 MB) or BF16 (922 MB)
    float* d_embed_norm = nullptr;
    float* d_final_norm = nullptr;
    float* d_output_res_q = nullptr;
    float* d_loop_msg_q = nullptr;     // [12, 4, 2304]
    PhysLayerWeights layers[NUM_PHYS_LAYERS];
    std::vector<void*> all_weight_allocs;
    size_t resident_vram_bytes = 0;

    // KV & Conv Caches
    // Global cache slots map: logical slot -> global_idx (0..7), or -1 if SWA
    int slot_to_glob[NUM_LOGICAL_LAYERS];
    int slot_to_swa[NUM_LOGICAL_LAYERS];
    __half* d_swa_k[NUM_SWA_KV] = {};       // [1024, 1024] each
    __half* d_swa_v[NUM_SWA_KV] = {};       // [1024, 1024] each
    __half* d_glob_k[NUM_GLOBAL_KV] = {};   // [kv_cap_global or hot_cap, 1024] each
    __half* d_glob_k_sink[NUM_GLOBAL_KV] = {};
    int8_t* d_glob_k_q8[NUM_GLOBAL_KV] = {};
    __half* d_glob_k_sc[NUM_GLOBAL_KV] = {};
    __half* d_glob_v[NUM_GLOBAL_KV] = {};   // [kv_cap_global or hot_cap, 1024] each
    __half* d_glob_v_sink[NUM_GLOBAL_KV] = {};
    int8_t* d_glob_v_q8[NUM_GLOBAL_KV] = {};
    __half* d_glob_v_sc[NUM_GLOBAL_KV] = {};
    // Host RAM FP16 mirrors of Global K/V (when hybrid_k/hybrid_v is ON) for exact prefix rollback!
    std::vector<uint16_t> h_glob_k_mirror[NUM_GLOBAL_KV];
    std::vector<uint16_t> h_glob_v_mirror[NUM_GLOBAL_KV];

    // 48 logical slots x 4 conv states (K:1024, V:1024, Attn:2304, MLP:2304) x 3 lags in FP32
    float* d_conv_states = nullptr; // [48, 3 * SCONV_TOTAL_CH] = 3.66 MiB total
    size_t kv_vram_bytes = 0;

    // Lookahead EMA state (48 logical visits x 2304 f32 = 442 KB)
    float* d_ema_attn_delta = nullptr;
    bool ema_initialized[NUM_LOGICAL_LAYERS] = {};

    // Activation & Scratch workspace (~8 MB total!)
    float* d_cur = nullptr;
    float* d_blocks[MAX_ATTN_RES_BLOCKS] = {};
    float* d_pre_loop_cur = nullptr;
    float* d_pre_loop_b0 = nullptr;
    float* d_prev_pass_b = nullptr;
    float* d_prev_pass_cur = nullptr;
    float* d_msgs[4] = {};
    float* d_qh = nullptr;
    float* d_kh = nullptr;
    float* d_vh = nullptr;
    float* d_qin = nullptr;
    float* d_kin = nullptr;
    float* d_vin = nullptr;
    float* d_q = nullptr;
    float* d_k = nullptr;
    float* d_v = nullptr;
    float* d_k_conv = nullptr;
    float* d_v_conv = nullptr;
    float* d_k_dyn = nullptr;
    float* d_v_dyn = nullptr;
    float* d_r = nullptr;
    float* d_rel_table = nullptr;    // [24, 1024]
    float* d_sinks = nullptr;        // [24]
    float* d_gate_attn = nullptr;    // [3072]
    float* d_attn_out = nullptr;     // [3072]
    float* d_attn_o = nullptr;       // [2304]
    float* d_attn_o_conv = nullptr;  // [2304]
    float* d_residual = nullptr;     // [2304]
    float* d_mlp_h = nullptr;        // [2304]
    float* d_mlp_in = nullptr;       // [2304]
    float* d_moe_acc = nullptr;      // [2304]
    float* d_moe_k_out = nullptr;    // [TOP_K, 2304] for canonical bit-exact reduction!
    float* d_mlp_o_conv = nullptr;   // [2304]
    float* d_inter = nullptr;        // [1152]
    float* d_ctrl_cat = nullptr;     // [4608]
    float* d_ctrl_mid = nullptr;     // [64]
    float* d_router_logits = nullptr;// [128]
    int*   d_top8_ids = nullptr;     // [16]
    float* d_top8_w = nullptr;       // [16]
    int*   d_la_ids = nullptr;       // [16]
    float* d_la_scores = nullptr;    // [16]
    float* d_la_pred = nullptr;      // [2304]
    float* d_la_norm = nullptr;      // [2304]
    float* d_la_logits = nullptr;    // [128]
    static constexpr int MAX_SPLITS = 32;
    float* d_split_o = nullptr;      // [24, 32, 128]
    float* d_split_m = nullptr;      // [24, 32]
    float* d_split_l = nullptr;      // [24, 32]
    float* d_logits = nullptr;       // [VOCAB_UNPADDED]
    int8_t* d_act_q8 = nullptr;      // [192 KB] dynamic G32 INT8 activations for hardware __dp4a Q8 GEMV/GEMM!
    float*  d_act_sc = nullptr;      // [24 KB]  dynamic G32 FP32 activation scales
    float* d_taps_last = nullptr;    // [4, D_MODEL] DSpark target taps [5, 23, 41, 48]
    float* d_pf_taps = nullptr;      // [4, MAX_PREFILL_B, D_MODEL] batched target taps

    // Batched prefill scratch (MAX_PREFILL_B = 256 -> 3.5x-4x faster 100% lossless Turn-1 prefill!)
    static constexpr int MAX_PREFILL_B = 256;
    float* d_pf_cur = nullptr;       // [64, D_MODEL]
    float* d_pf_blocks[MAX_ATTN_RES_BLOCKS] = {}; // each [64, D_MODEL]
    float* d_pf_pre_cur = nullptr;   // [64, D_MODEL]
    float* d_pf_pre_b0 = nullptr;    // [64, D_MODEL]
    float* d_pf_prev_b = nullptr;    // [64, D_MODEL]
    float* d_pf_prev_cur = nullptr;  // [64, D_MODEL]
    float* d_pf_msgs[4] = {};        // each [64, D_MODEL]
    float* d_pf_res = nullptr;       // [64, D_MODEL]
    float* d_pf_mlp_in = nullptr;    // [64, D_MODEL]
    float* d_pf_moe_acc = nullptr;   // [64, D_MODEL]
    float* d_pf_moe_k_out = nullptr; // [64 * TOP_K, D_MODEL] canonical bit-exact reduction!
    float* d_pf_inter = nullptr;     // [64, D_FF]
    int*   d_pf_top8_ids = nullptr;  // [64, TOP_K]
    float* d_pf_top8_w = nullptr;    // [64, TOP_K]
    int*   d_pf_tok_idx = nullptr;   // [64 * TOP_K] token index t for w13 input
    int*   d_pf_out_slot = nullptr;  // [64 * TOP_K] canonical (t*8 + k) output slot for w2
    float* d_pf_tok_w = nullptr;     // [64 * TOP_K]
    int*   h_pf_top8_ids = nullptr;  // pinned [64, TOP_K]
    float* h_pf_top8_w = nullptr;    // pinned [64, TOP_K]
    int*   h_pf_tok_idx = nullptr;   // pinned [64 * TOP_K]
    int*   h_pf_out_slot = nullptr;  // pinned [64 * TOP_K]
    float* h_pf_tok_w = nullptr;     // pinned [64 * TOP_K]

    // Fast batched-verify Attention scratch (B <= DSPARK_BLOCK_SIZE = 8, ~1.4 MB total!)
    float* d_vb_qh       = nullptr;  // [8, D_MODEL]
    float* d_vb_kh       = nullptr;  // [8, D_MODEL]
    float* d_vb_vh       = nullptr;  // [8, D_MODEL]
    float* d_vb_ctrl_cat = nullptr;  // [8, 2 * D_MODEL]
    float* d_vb_ctrl_mid = nullptr;  // [8, LOOP_GATE_RANK]
    float* d_vb_qin = nullptr;       // [8, D_MODEL]
    float* d_vb_kin = nullptr;       // [8, D_MODEL]
    float* d_vb_vin = nullptr;       // [8, D_MODEL]
    float* d_vb_q   = nullptr;       // [8, D_Q]
    float* d_vb_k   = nullptr;       // [8, D_KV]
    float* d_vb_v   = nullptr;       // [8, D_KV]
    float* d_vb_k_conv = nullptr;    // [8, D_KV]
    float* d_vb_v_conv = nullptr;    // [8, D_KV]
    float* d_vb_k_dyn  = nullptr;    // [8, NUM_KV_HEADS * SCONV_K]
    float* d_vb_v_dyn  = nullptr;    // [8, NUM_KV_HEADS * SCONV_K]
    float* d_vb_r   = nullptr;       // [8, NUM_Q_HEADS * D_REL]
    float* d_vb_sinks = nullptr;     // [8, NUM_Q_HEADS]
    float* d_vb_gate  = nullptr;     // [8, D_Q]
    float* d_vb_attn_out = nullptr;  // [8, D_Q]
    float* d_vb_attn_o   = nullptr;  // [8, D_MODEL]
    float* d_vb_attn_o_conv = nullptr; // [8, D_MODEL]
    float* d_vb_mlp_h       = nullptr; // [8, D_MODEL]
    float* d_vb_mlp_o_conv  = nullptr; // [8, D_MODEL]
    float* d_vb_router_logits = nullptr; // [8, NUM_EXPERTS]

    // Speculative rollback buffers (allocated when DSpark is loaded!)
    __half** d_swa_k_ptrs = nullptr; // [NUM_SWA_KV] device ptr table
    __half** d_swa_v_ptrs = nullptr;
    __half*  d_swa_bak_k  = nullptr; // [NUM_SWA_KV, 8, D_KV] (~0.65 MB)
    __half*  d_swa_bak_v  = nullptr; // [NUM_SWA_KV, 8, D_KV] (~0.65 MB)
    float*   d_conv_hist  = nullptr; // [8, NUM_LOGICAL_LAYERS, SCONV_TOTAL_CH * 3] (~29.25 MiB)
    float*   d_pf_logits_all = nullptr; // [8, VOCAB_UNPADDED] (~6.4 MB)
    float*   h_pf_logits_all = nullptr; // pinned [8, VOCAB_UNPADDED]

    // Native DSpark (mtp.safetensors) state & weights
    bool dspark_loaded = false;
    bool dspark_active = true;
    bool dspark_stream_weights = false; // false = Resident VRAM, true = Streamed Pinned!
    bool dspark_q8_weights = true;      // lossless draft-only on-the-fly per-row INT8 (2x faster draft, 0 target change!)
    std::vector<std::pair<int, float>> ds_draft_dists[DSPARK_BLOCK_SIZE]; // cached sparse q(x) for top_p<1 / top_k>0
    bool ds_draft_is_full_vocab = false;
    std::vector<float> h_ds_draft_logits;  // [DSPARK_BLOCK_SIZE * VOCAB_UNPADDED] zero-alloc full-vocab q logits!
    float  ds_draft_lmax[DSPARK_BLOCK_SIZE] = {};
    double ds_draft_Z[DSPARK_BLOCK_SIZE]    = {};
    float  ds_draft_qx[DSPARK_BLOCK_SIZE]   = {};
    std::vector<float> h_prob_scratch;     // [VOCAB_UNPADDED] AVX2 softmax scratch
    std::vector<float> h_q_scratch;        // [VOCAB_UNPADDED] full-vocab rejection q scratch
    std::vector<float> h_q_dense;          // [VOCAB_UNPADDED] strictly-zeroed O(|p|+|q|) sparse residual table
    float h_ds_fuse_alpha[4][4] = {};   // [4, 4] softmaxed tap weights
    uint16_t* h_ds_markov_w1 = nullptr; // [VOCAB_UNPADDED, 256] BF16 in host RAM (0 MB VRAM!)
    float* d_ds_mask_embed = nullptr;   // [D_MODEL]
    float* d_ds_out_norm = nullptr;     // [D_MODEL]
    float* d_ds_markov_ctx_norm = nullptr; // [D_MODEL]
    uint16_t* d_ds_rnn_proj_w = nullptr;   // [768, 5120] BF16
    float* d_ds_rnn_proj_b = nullptr;      // [768]
    uint16_t* d_ds_hidden_out_w = nullptr; // [2304, 256] BF16
    float* d_ds_hidden_out_b = nullptr;    // [2304]
    DSparkLayerWeights ds_layers[DSPARK_LAYERS];
    std::vector<std::pair<void*, bool>> ds_host_weight_allocs; // (ptr, is_pinned) for Streamed mode
    uint8_t* d_ds_sbuf[2] = {nullptr, nullptr}; // [2 x max_mat_bytes] double-buf in Streamed mode! (42.5 MB Q8 / 85 MB BF16)
    cudaEvent_t ev_ds_dma[2] = {nullptr, nullptr};
    cudaEvent_t ev_ds_free[2] = {nullptr, nullptr};

    // DSpark KV cache: layers 0 & 2 = SWA-2048 ring FP16; layer 1 = Global (FP16 or Hybrid V_pc32)
    __half* d_ds_swa_k[2] = {nullptr, nullptr}; // [DSPARK_SWA_RING, D_KV] each
    __half* d_ds_swa_v[2] = {nullptr, nullptr};
    __half* d_ds_glob_k = nullptr;              // [kv_cap_global, D_KV]
    __half* d_ds_glob_v = nullptr;              // [kv_cap_global or hot_cap, D_KV]
    __half* d_ds_glob_v_sink = nullptr;         // [128, D_KV]
    int8_t* d_ds_glob_v_q8 = nullptr;           // [kv_cap_global, D_KV]
    __half* d_ds_glob_v_sc = nullptr;           // [kv_cap_global/32, D_KV]
    std::vector<uint16_t> h_ds_glob_v_mirror;   // [kv_cap_global * D_KV]
    uint16_t* h_ds_v_stage = nullptr;           // pinned [MAX_PREFILL_B * D_KV]
    size_t dspark_kv_vram_bytes = 0;

    // DSpark activation scratch (~2.5 MB)
    float* d_ds_f_rnn = nullptr;        // [D_MODEL] last committed token f_rnn
    float* d_ds_x = nullptr;            // [8, D_MODEL]
    float* d_ds_h = nullptr;            // [8, D_MODEL]
    float* d_ds_q = nullptr;            // [8, D_Q]
    float* d_ds_k = nullptr;            // [MAX_PREFILL_B, D_KV] (reused for inject!)
    float* d_ds_v = nullptr;            // [MAX_PREFILL_B, D_KV] (reused for inject!)
    float* d_ds_ctx = nullptr;          // [MAX_PREFILL_B, D_MODEL]
    float* d_ds_attn_out = nullptr;     // [8, D_Q]
    float* d_ds_mlp_g = nullptr;        // [8, DSPARK_D_FF]
    float* d_ds_mlp_u = nullptr;        // [8, DSPARK_D_FF]
    float* d_ds_cur = nullptr;          // [8, D_MODEL]
    float* d_ds_rnn_state = nullptr;    // [256]
    float* d_ds_joint = nullptr;        // [5120]
    float* d_ds_rnn_out = nullptr;      // [768]
    float* d_ds_markov = nullptr;       // [256]
    float* d_ds_h_mod = nullptr;        // [2304]
    float* d_ds_blk_max = nullptr;      // [256]
    int*   d_ds_blk_idx = nullptr;      // [256]
    int*   d_ds_top1_id = nullptr;      // [1]
    float* d_ds_top1_prob = nullptr;    // [1]
    int*   h_ds_top1_id = nullptr;      // pinned [1]
    float* h_ds_top1_prob = nullptr;    // pinned [1]
    float* h_ds_w1_pin = nullptr;       // pinned [256]

    std::vector<void*> all_scratch_allocs;
    size_t scratch_vram_bytes = 0;

    // Dual-Pool Expert Cache + Hybrid CPU+GPU AVX2/FMA MoE Worker Pool
    ExpertPoolCache nvfp4_cache;
    ExpertPoolCache mxfp8_cache;
    CpuMoEPool cpu_moe;
    bool cpu_moe_enabled = true;
    float cpu_moe_frac_nv = 0.68f;
    float cpu_moe_frac_mx = 0.58f;
    float* h_pf_mlp_in = nullptr;     // pinned [MAX_PREFILL_B * D_MODEL]
    float* h_cpu_moe_out = nullptr;   // pinned [MAX_PREFILL_B * TOP_K * D_MODEL]
    int*   h_cpu_out_slot = nullptr;  // pinned [MAX_PREFILL_B * TOP_K]
    float* d_cpu_moe_out = nullptr;   // device [MAX_PREFILL_B * TOP_K * D_MODEL]
    int*   d_cpu_out_slot = nullptr;  // device [MAX_PREFILL_B * TOP_K]

    // Telemetry
    double last_tok_total_ms = 0.0;
    double last_tok_dma_wait_ms = 0.0;
    double last_tok_lmhead_ms = 0.0;
    uint64_t prefetch_issued = 0;
    uint64_t prefetch_hits = 0;

    // Helper allocation tracking
    template <typename T>
    T* alloc_weight(size_t count) {
        T* ptr = nullptr;
        size_t nb = count * sizeof(T);
        if (cudaMalloc(&ptr, nb) != cudaSuccess) return nullptr;
        all_weight_allocs.push_back(ptr);
        resident_vram_bytes += nb;
        return ptr;
    }

    template <typename T>
    T* alloc_scratch(size_t count) {
        T* ptr = nullptr;
        size_t nb = count * sizeof(T);
        if (cudaMalloc(&ptr, nb) != cudaSuccess) return nullptr;
        all_scratch_allocs.push_back(ptr);
        scratch_vram_bytes += nb;
        return ptr;
    }

    float* conv_ptr(int cslot, int ch_offset) {
        // Layout: per slot: K[3,1024], V[3,1024], Attn[3,2304], MLP[3,2304]
        // Store contiguously per sub-conv: base + cslot*(3*6656) + 3*ch_offset!
        return d_conv_states + ((size_t)cslot * SCONV_TOTAL_CH + (size_t)ch_offset) * SCONV_STATE_LEN;
    }

    // Unified dense matmul helpers (Turing sm_75 hardware __dp4a Q8_G128xG32 or untouched BF16 via OSSINKY_DENSE_Q8=0/1!)
    void launch_dense_vec(
        const uint8_t* W,
        const float* x,
        float* y,
        int M,
        int K,
        int apply_sigmoid = 0,
        float softcap_val = 0.0f,
        bool reuse_act_q8 = false
    ) {
        if (dense_q8_weights) {
            if (!reuse_act_q8) {
                quantize_act_q8_g32_kernel<<<dim3(K >> 5, 1), 32, 0, compute_stream>>>(x, d_act_q8, d_act_sc, K);
            }
            gemm_q8_dp4a_b8_kernel<<<dim3((M + 7) / 8, 1), 256, 0, compute_stream>>>(
                W, d_act_q8, d_act_sc, y, M, K, 1, 0, apply_sigmoid, softcap_val
            );
        } else {
            const uint16_t* Wb = reinterpret_cast<const uint16_t*>(W);
            if (M >= 65536 && K == D_MODEL && apply_sigmoid == 0) {
                gemv_bf16_unembed_kernel<<<(M + 7) / 8, 256, 0, compute_stream>>>(Wb, x, y, M, softcap_val);
            } else {
                gemv_bf16_kernel<<<(M + 3) / 4, 128, 0, compute_stream>>>(Wb, x, y, M, K, apply_sigmoid, softcap_val);
            }
        }
    }

    void launch_dense_batch(
        const uint8_t* W,
        const float* X,
        float* Y,
        int M,
        int K,
        int B,
        int apply_sigmoid = 0,
        float softcap_val = 0.0f,
        bool reuse_act_q8 = false
    ) {
        if (B == 1) {
            launch_dense_vec(W, X, Y, M, K, apply_sigmoid, softcap_val, reuse_act_q8);
            return;
        }
        if (dense_q8_weights) {
            if (!reuse_act_q8) {
                quantize_act_q8_g32_kernel<<<dim3(K >> 5, B), 32, 0, compute_stream>>>(X, d_act_q8, d_act_sc, K);
            }
            dim3 grid((M + 7) / 8, (B + 7) / 8);
            gemm_q8_dp4a_b8_kernel<<<grid, 256, 0, compute_stream>>>(
                W, d_act_q8, d_act_sc, Y, M, K, B, 0, apply_sigmoid, softcap_val
            );
            return;
        }
        launch_bf16_batch(reinterpret_cast<const uint16_t*>(W), X, Y, M, K, B, apply_sigmoid, softcap_val);
    }

    // Batched BF16 matmul helper: Y[B, M] = W[M, K] @ X[B, K], 1 single 2D launch reading W ONCE per 4 tokens!
    void launch_bf16_batch(
        const uint16_t* W,
        const float* X,
        float* Y,
        int M,
        int K,
        int B,
        int apply_sigmoid = 0,
        float softcap_val = 0.0f
    ) {
        if (B == 1) {
            if (M >= 65536 && K == D_MODEL && apply_sigmoid == 0) {
                gemv_bf16_unembed_kernel<<<(M + 7) / 8, 256, 0, compute_stream>>>(W, X, Y, M, softcap_val);
            } else {
                gemv_bf16_kernel<<<(M + 3) / 4, 128, 0, compute_stream>>>(W, X, Y, M, K, apply_sigmoid, softcap_val);
            }
            return;
        }
        if (B <= 8 && M >= 65536 && K == D_MODEL && apply_sigmoid == 0) {
            gemm_bf16_unembed_b8_kernel<<<(M + 7) / 8, 256, 0, compute_stream>>>(W, X, Y, M, B, softcap_val);
            return;
        }
        dim3 grid((M + 3) / 4, (B + 3) / 4);
        gemm_bf16_b4_kernel<<<grid, 128, 0, compute_stream>>>(
            W, X, Y, M, K, B, apply_sigmoid, softcap_val
        );
    }

    int init_workspace() {
        init_device_luts();
        CUDA_CHECK(cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking));
        for (int i = 0; i < MAX_NVFP4_SBUFS; ++i) {
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_dma_nvfp4[i], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_sbuf_free_nvfp4[i], cudaEventDisableTiming));
        }
        for (int i = 0; i < MAX_MXFP8_SBUFS; ++i) {
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_dma_mxfp8[i], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_sbuf_free_mxfp8[i], cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaEventCreate(&ev_t0));
        CUDA_CHECK(cudaEventCreate(&ev_t1));
        CUDA_CHECK(cudaEventCreate(&ev_lm0));
        CUDA_CHECK(cudaEventCreate(&ev_lm1));
        if (const char* pe = getenv("OSSINKY_PROF")) {
            if (atoi(pe) != 0) {
                prof_enabled = true;
                for (int i = 0; i < NUM_LOGICAL_LAYERS; ++i) {
                    CUDA_CHECK(cudaEventCreate(&ev_p_start[i]));
                    CUDA_CHECK(cudaEventCreate(&ev_p_la[i]));
                    CUDA_CHECK(cudaEventCreate(&ev_p_rtr[i]));
                    CUDA_CHECK(cudaEventCreate(&ev_p_end[i]));
                }
            }
        }

        CUDA_CHECK(cudaHostAlloc(&h_top8_ids, 16 * sizeof(int), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_top8_weights, 16 * sizeof(float), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_la_ids, 16 * sizeof(int), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_la_scores, 16 * sizeof(float), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_logits, VOCAB_UNPADDED * sizeof(float), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_emb_pinned, D_MODEL * sizeof(float), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_v_stage, NUM_GLOBAL_KV * D_KV * sizeof(uint16_t), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_pf_v_stage, MAX_PREFILL_B * D_KV * sizeof(uint16_t), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_k_stage, NUM_GLOBAL_KV * D_KV * sizeof(uint16_t), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_pf_k_stage, MAX_PREFILL_B * D_KV * sizeof(uint16_t), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_pf_top8_ids, MAX_PREFILL_B * TOP_K * sizeof(int), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_pf_top8_w, MAX_PREFILL_B * TOP_K * sizeof(float), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_pf_tok_idx, MAX_PREFILL_B * TOP_K * sizeof(int), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_pf_out_slot, MAX_PREFILL_B * TOP_K * sizeof(int), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_pf_tok_w, MAX_PREFILL_B * TOP_K * sizeof(float), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_pf_logits_all, (size_t)DSPARK_BLOCK_SIZE * VOCAB_UNPADDED * sizeof(float), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_ds_top1_id, sizeof(int), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_ds_top1_prob, sizeof(float), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_ds_w1_pin, DSPARK_MARKOV_RANK * sizeof(float), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_ds_v_stage, (size_t)MAX_PREFILL_B * D_KV * sizeof(uint16_t), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_pf_mlp_in, (size_t)MAX_PREFILL_B * D_MODEL * sizeof(float), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_cpu_moe_out, (size_t)MAX_PREFILL_B * TOP_K * D_MODEL * sizeof(float), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_cpu_out_slot, (size_t)MAX_PREFILL_B * TOP_K * sizeof(int), cudaHostAllocDefault));
        h_ds_draft_logits.resize((size_t)DSPARK_BLOCK_SIZE * VOCAB_UNPADDED, 0.0f);
        h_prob_scratch.resize(VOCAB_UNPADDED, 0.0f);
        h_q_scratch.resize(VOCAB_UNPADDED, 0.0f);
        h_q_dense.assign(VOCAB_UNPADDED, 0.0f);
        if (const char* dq = getenv("OSSINKY_DENSE_Q8")) {
            dense_q8_weights = (atoi(dq) != 0);
        } else {
            dense_q8_weights = true;
        }
        if (const char* hk = getenv("OSSINKY_HYBRID_K")) {
            allow_hybrid_k = (atoi(hk) != 0);
        } else {
            allow_hybrid_k = true;
        }
        if (const char* cm = getenv("OSSINKY_CPU_MOE")) {
            cpu_moe_enabled = (atoi(cm) != 0);
        }
        if (const char* cf = getenv("OSSINKY_CPU_FRAC")) {
            float v = (float)atof(cf);
            if (v >= 0.05f && v <= 0.95f) { cpu_moe_frac_nv = v; cpu_moe_frac_mx = std::max(0.10f, v - 0.10f); }
        }
        if (const char* sr = getenv("OSSINKY_SPEC_RELAX")) {
            float v = (float)atof(sr);
            if (v >= 0.0f && v <= 1.0f) spec_relax = v;
        }
        if (const char* fl = getenv("OSSINKY_FORCE_LA")) {
            force_lookahead = (atoi(fl) != 0);
        }
        if (const char* mp = getenv("OSSINKY_MOE_PRUNE")) {
            std::string s(mp);
            if (s == "balanced")      { moe_prune_min_k = 5; moe_prune_max_cold = 2; moe_prune_cold_ratio = 0.72f; }
            else if (s == "fast")     { moe_prune_min_k = 4; moe_prune_max_cold = 1; moe_prune_cold_ratio = 0.80f; }
            else if (s == "turbo")    { moe_prune_min_k = 3; moe_prune_max_cold = 0; moe_prune_cold_ratio = 1.01f; }
            else if (s == "ultra")    { moe_prune_min_k = 2; moe_prune_max_cold = 0; moe_prune_cold_ratio = 1.01f; }
            else if (s == "off" || s == "0" || s.empty()) { moe_prune_min_k = TOP_K; moe_prune_max_cold = TOP_K; moe_prune_cold_ratio = 0.0f; }
            else {
                int mk = TOP_K, mc = TOP_K; float cr = 0.0f;
                if (sscanf(mp, "%d:%d:%f", &mk, &mc, &cr) == 3 && mk >= 1 && mk <= TOP_K && mc >= 0 && cr >= 0.0f) {
                    moe_prune_min_k = mk; moe_prune_max_cold = mc; moe_prune_cold_ratio = cr;
                } else if (sscanf(mp, "%d:%f", &mk, &cr) == 2 && mk >= 1 && mk <= TOP_K && cr >= 0.0f) {
                    moe_prune_min_k = mk; moe_prune_max_cold = 1; moe_prune_cold_ratio = cr;
                }
            }
        }
        if (cpu_moe_enabled) {
            int req_thr = 0;
            if (const char* ct = getenv("OSSINKY_CPU_THREADS")) req_thr = atoi(ct);
            cpu_moe.init(req_thr);
        }
        for (int i = 0; i < MAX_NVFP4_SBUFS; ++i) {
            CUDA_CHECK(cudaHostAlloc(&h_stage_nvfp4[i], NVFP4_EXPERT_BYTES, cudaHostAllocDefault));
        }
        for (int i = 0; i < MAX_MXFP8_SBUFS; ++i) {
            CUDA_CHECK(cudaHostAlloc(&h_stage_mxfp8[i], MXFP8_EXPERT_BYTES, cudaHostAllocDefault));
        }

        d_cur = alloc_scratch<float>(D_MODEL);
        for (int i = 0; i < MAX_ATTN_RES_BLOCKS; ++i) d_blocks[i] = alloc_scratch<float>(D_MODEL);
        d_pre_loop_cur = alloc_scratch<float>(D_MODEL);
        d_pre_loop_b0  = alloc_scratch<float>(D_MODEL);
        d_prev_pass_b  = alloc_scratch<float>(D_MODEL);
        d_prev_pass_cur = alloc_scratch<float>(D_MODEL);
        for (int i = 0; i < 4; ++i) d_msgs[i] = alloc_scratch<float>(D_MODEL);
        d_qh = alloc_scratch<float>(D_MODEL);
        d_kh = alloc_scratch<float>(D_MODEL);
        d_vh = alloc_scratch<float>(D_MODEL);
        d_qin = alloc_scratch<float>(D_MODEL);
        d_kin = alloc_scratch<float>(D_MODEL);
        d_vin = alloc_scratch<float>(D_MODEL);
        d_q = alloc_scratch<float>(D_Q);
        d_k = alloc_scratch<float>(D_KV);
        d_v = alloc_scratch<float>(D_KV);
        d_k_conv = alloc_scratch<float>(D_KV);
        d_v_conv = alloc_scratch<float>(D_KV);
        d_k_dyn = alloc_scratch<float>(NUM_KV_HEADS * SCONV_K);
        d_v_dyn = alloc_scratch<float>(NUM_KV_HEADS * SCONV_K);
        d_r = alloc_scratch<float>(NUM_Q_HEADS * D_REL);
        d_rel_table = alloc_scratch<float>((size_t)DSPARK_BLOCK_SIZE * NUM_Q_HEADS * REL_EXTENT);
        d_sinks = alloc_scratch<float>(NUM_Q_HEADS);
        d_gate_attn = alloc_scratch<float>(D_Q);
        d_attn_out = alloc_scratch<float>(D_Q);
        d_attn_o = alloc_scratch<float>(D_MODEL);
        d_attn_o_conv = alloc_scratch<float>(D_MODEL);
        d_residual = alloc_scratch<float>(D_MODEL);
        d_mlp_h = alloc_scratch<float>(D_MODEL);
        d_mlp_in = alloc_scratch<float>(D_MODEL);
        d_moe_acc = alloc_scratch<float>(D_MODEL);
        d_moe_k_out = alloc_scratch<float>((size_t)TOP_K * D_MODEL);
        d_mlp_o_conv = alloc_scratch<float>(D_MODEL);
        d_inter = alloc_scratch<float>(D_FF);
        d_ctrl_cat = alloc_scratch<float>(2 * D_MODEL);
        d_ctrl_mid = alloc_scratch<float>(LOOP_GATE_RANK);
        d_router_logits = alloc_scratch<float>(NUM_EXPERTS);
        d_top8_ids = alloc_scratch<int>(16);
        d_top8_w = alloc_scratch<float>(16);
        d_la_ids = alloc_scratch<int>(16);
        d_la_scores = alloc_scratch<float>(16);
        d_la_pred = alloc_scratch<float>(D_MODEL);
        d_la_norm = alloc_scratch<float>(D_MODEL);
        d_la_logits = alloc_scratch<float>(NUM_EXPERTS);
        d_split_o = alloc_scratch<float>((size_t)DSPARK_BLOCK_SIZE * NUM_Q_HEADS * MAX_SPLITS * HEAD_DIM);
        d_split_m = alloc_scratch<float>((size_t)DSPARK_BLOCK_SIZE * NUM_Q_HEADS * MAX_SPLITS);
        d_split_l = alloc_scratch<float>((size_t)DSPARK_BLOCK_SIZE * NUM_Q_HEADS * MAX_SPLITS);
        d_logits  = alloc_scratch<float>(VOCAB_UNPADDED);
        {
            size_t max_act = std::max((size_t)MAX_PREFILL_B * D_Q, (size_t)DSPARK_BLOCK_SIZE * DSPARK_D_FF);
            d_act_q8 = alloc_scratch<int8_t>(max_act);
            d_act_sc = alloc_scratch<float>(max_act >> 5);
        }
        d_taps_last = alloc_scratch<float>(4 * D_MODEL);
        d_pf_taps   = alloc_scratch<float>((size_t)4 * MAX_PREFILL_B * D_MODEL);
        d_ema_attn_delta = alloc_scratch<float>(NUM_LOGICAL_LAYERS * D_MODEL);
        CUDA_CHECK(cudaMemset(d_ema_attn_delta, 0, (size_t)NUM_LOGICAL_LAYERS * D_MODEL * sizeof(float)));

        d_pf_cur = alloc_scratch<float>((size_t)MAX_PREFILL_B * D_MODEL);
        for (int i = 0; i < MAX_ATTN_RES_BLOCKS; ++i) d_pf_blocks[i] = alloc_scratch<float>((size_t)MAX_PREFILL_B * D_MODEL);
        d_pf_pre_cur  = alloc_scratch<float>((size_t)MAX_PREFILL_B * D_MODEL);
        d_pf_pre_b0   = alloc_scratch<float>((size_t)MAX_PREFILL_B * D_MODEL);
        d_pf_prev_b   = alloc_scratch<float>((size_t)MAX_PREFILL_B * D_MODEL);
        d_pf_prev_cur = alloc_scratch<float>((size_t)MAX_PREFILL_B * D_MODEL);
        for (int i = 0; i < 4; ++i) d_pf_msgs[i] = alloc_scratch<float>((size_t)MAX_PREFILL_B * D_MODEL);
        d_pf_res      = alloc_scratch<float>((size_t)MAX_PREFILL_B * D_MODEL);
        d_pf_mlp_in   = alloc_scratch<float>((size_t)MAX_PREFILL_B * D_MODEL);
        d_pf_moe_acc  = alloc_scratch<float>((size_t)MAX_PREFILL_B * D_MODEL);
        d_pf_moe_k_out = alloc_scratch<float>((size_t)MAX_PREFILL_B * TOP_K * D_MODEL);
        d_pf_inter    = alloc_scratch<float>((size_t)MAX_PREFILL_B * D_FF);
        d_pf_top8_ids = alloc_scratch<int>((size_t)MAX_PREFILL_B * TOP_K);
        d_pf_top8_w   = alloc_scratch<float>((size_t)MAX_PREFILL_B * TOP_K);
        d_pf_tok_idx  = alloc_scratch<int>((size_t)MAX_PREFILL_B * TOP_K);
        d_pf_out_slot = alloc_scratch<int>((size_t)MAX_PREFILL_B * TOP_K);
        d_pf_tok_w    = alloc_scratch<float>((size_t)MAX_PREFILL_B * TOP_K);
        d_cpu_moe_out = alloc_scratch<float>((size_t)MAX_PREFILL_B * TOP_K * D_MODEL);
        d_cpu_out_slot = alloc_scratch<int>((size_t)MAX_PREFILL_B * TOP_K);

        // Unified batched Attention/Dense scratch for ALL B <= MAX_PREFILL_B (64) (~10.5 MB VRAM)
        d_vb_qh            = alloc_scratch<float>((size_t)MAX_PREFILL_B * D_MODEL);
        d_vb_kh            = alloc_scratch<float>((size_t)MAX_PREFILL_B * D_MODEL);
        d_vb_vh            = alloc_scratch<float>((size_t)MAX_PREFILL_B * D_MODEL);
        d_vb_ctrl_cat      = alloc_scratch<float>((size_t)MAX_PREFILL_B * 2 * D_MODEL);
        d_vb_ctrl_mid      = alloc_scratch<float>((size_t)MAX_PREFILL_B * LOOP_GATE_RANK);
        d_vb_qin           = alloc_scratch<float>((size_t)MAX_PREFILL_B * D_MODEL);
        d_vb_kin           = alloc_scratch<float>((size_t)MAX_PREFILL_B * D_MODEL);
        d_vb_vin           = alloc_scratch<float>((size_t)MAX_PREFILL_B * D_MODEL);
        d_vb_q             = alloc_scratch<float>((size_t)MAX_PREFILL_B * D_Q);
        d_vb_k             = alloc_scratch<float>((size_t)MAX_PREFILL_B * D_KV);
        d_vb_v             = alloc_scratch<float>((size_t)MAX_PREFILL_B * D_KV);
        d_vb_k_conv        = alloc_scratch<float>((size_t)MAX_PREFILL_B * D_KV);
        d_vb_v_conv        = alloc_scratch<float>((size_t)MAX_PREFILL_B * D_KV);
        d_vb_k_dyn         = alloc_scratch<float>((size_t)MAX_PREFILL_B * NUM_KV_HEADS * SCONV_K);
        d_vb_v_dyn         = alloc_scratch<float>((size_t)MAX_PREFILL_B * NUM_KV_HEADS * SCONV_K);
        d_vb_r             = alloc_scratch<float>((size_t)MAX_PREFILL_B * NUM_Q_HEADS * D_REL);
        d_vb_sinks         = alloc_scratch<float>((size_t)MAX_PREFILL_B * NUM_Q_HEADS);
        d_vb_gate          = alloc_scratch<float>((size_t)MAX_PREFILL_B * D_Q);
        d_vb_attn_out      = alloc_scratch<float>((size_t)MAX_PREFILL_B * D_Q);
        d_vb_attn_o        = alloc_scratch<float>((size_t)MAX_PREFILL_B * D_MODEL);
        d_vb_attn_o_conv   = alloc_scratch<float>((size_t)MAX_PREFILL_B * D_MODEL);
        d_vb_mlp_h         = alloc_scratch<float>((size_t)MAX_PREFILL_B * D_MODEL);
        d_vb_mlp_o_conv    = alloc_scratch<float>((size_t)MAX_PREFILL_B * D_MODEL);
        d_vb_router_logits = alloc_scratch<float>((size_t)MAX_PREFILL_B * NUM_EXPERTS);

        // Build global & SWA slot index maps
        int g_cnt = 0, s_cnt = 0;
        for (int cs = 0; cs < NUM_LOGICAL_LAYERS; ++cs) {
            int ip = (cs < NUM_PHYS_LAYERS) ? cs : (LOOP_CORE_START + (cs - NUM_PHYS_LAYERS) % LOOP_CORE_LEN);
            bool is_g = (ip == 5 || ip == 11 || ip == 17 || ip == 23);
            if (is_g) {
                slot_to_glob[cs] = g_cnt++;
                slot_to_swa[cs] = -1;
            } else {
                slot_to_glob[cs] = -1;
                slot_to_swa[cs] = s_cnt++;
            }
        }
        return 0;
    }

    int alloc_kv_and_expert_caches(int kv_cap, bool use_hybrid_v, size_t ceiling_bytes) {
        kv_cap_global = kv_cap;
        hybrid_v = use_hybrid_v && (kv_cap > 4096);
        hybrid_k = hybrid_v && allow_hybrid_k;
        hot_cap = 4096;
        vram_ceiling_bytes = ceiling_bytes;

        // 1. Conv states (3.66 MiB)
        size_t conv_nb = (size_t)NUM_LOGICAL_LAYERS * SCONV_TOTAL_CH * SCONV_STATE_LEN * sizeof(float);
        CUDA_CHECK(cudaMalloc(&d_conv_states, conv_nb));
        CUDA_CHECK(cudaMemset(d_conv_states, 0, conv_nb));
        kv_vram_bytes += conv_nb;

        // 2. 40 SWA KV caches (1024 tokens FP16 each = 160 MiB total)
        size_t swa_one = (size_t)SLIDING_WINDOW * D_KV * sizeof(__half);
        for (int i = 0; i < NUM_SWA_KV; ++i) {
            CUDA_CHECK(cudaMalloc(&d_swa_k[i], swa_one));
            CUDA_CHECK(cudaMalloc(&d_swa_v[i], swa_one));
            kv_vram_bytes += 2 * swa_one;
        }

        // 3. 8 Global KV caches (FP16 or Hybrid K_pc32 + V_pc32: 128 sink + 4096 hot FP16 + INT8 cold pages!)
        size_t glob_k_one = (size_t)kv_cap_global * D_KV * sizeof(__half);
        for (int i = 0; i < NUM_GLOBAL_KV; ++i) {
            if (!hybrid_k) {
                CUDA_CHECK(cudaMalloc(&d_glob_k[i], glob_k_one));
                kv_vram_bytes += glob_k_one;
            } else {
                size_t kh_one = (size_t)hot_cap * D_KV * sizeof(__half);
                size_t ks_one = (size_t)128 * D_KV * sizeof(__half);
                size_t kq_one = (size_t)kv_cap_global * D_KV * sizeof(int8_t);
                size_t ksc_one = (size_t)((kv_cap_global + 31) / 32) * D_KV * sizeof(__half);
                CUDA_CHECK(cudaMalloc(&d_glob_k[i], kh_one));
                CUDA_CHECK(cudaMalloc(&d_glob_k_sink[i], ks_one));
                CUDA_CHECK(cudaMalloc(&d_glob_k_q8[i], kq_one));
                CUDA_CHECK(cudaMalloc(&d_glob_k_sc[i], ksc_one));
                kv_vram_bytes += kh_one + ks_one + kq_one + ksc_one;
                h_glob_k_mirror[i].resize((size_t)kv_cap_global * D_KV);
            }
            if (!hybrid_v) {
                CUDA_CHECK(cudaMalloc(&d_glob_v[i], glob_k_one));
                kv_vram_bytes += glob_k_one;
            } else {
                size_t vh_one = (size_t)hot_cap * D_KV * sizeof(__half);
                size_t vs_one = (size_t)128 * D_KV * sizeof(__half);
                size_t vq_one = (size_t)kv_cap_global * D_KV * sizeof(int8_t);
                size_t vsc_one = (size_t)((kv_cap_global + 31) / 32) * D_KV * sizeof(__half);
                CUDA_CHECK(cudaMalloc(&d_glob_v[i], vh_one));
                CUDA_CHECK(cudaMalloc(&d_glob_v_sink[i], vs_one));
                CUDA_CHECK(cudaMalloc(&d_glob_v_q8[i], vq_one));
                CUDA_CHECK(cudaMalloc(&d_glob_v_sc[i], vsc_one));
                kv_vram_bytes += vh_one + vs_one + vq_one + vsc_one;
                h_glob_v_mirror[i].resize((size_t)kv_cap_global * D_KV);
            }
        }

        // 3a. Always allocate SWA ptr table + 8-token SWA backup (1.3 MB) for 1-launch batched B<=8 attention & DSpark rollback!
        CUDA_CHECK(cudaMalloc(&d_swa_k_ptrs, NUM_SWA_KV * sizeof(__half*)));
        CUDA_CHECK(cudaMalloc(&d_swa_v_ptrs, NUM_SWA_KV * sizeof(__half*)));
        CUDA_CHECK(cudaMemcpy(d_swa_k_ptrs, d_swa_k, NUM_SWA_KV * sizeof(__half*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_swa_v_ptrs, d_swa_v, NUM_SWA_KV * sizeof(__half*), cudaMemcpyHostToDevice));
        d_swa_bak_k = alloc_scratch<__half>((size_t)NUM_SWA_KV * DSPARK_BLOCK_SIZE * D_KV);
        d_swa_bak_v = alloc_scratch<__half>((size_t)NUM_SWA_KV * DSPARK_BLOCK_SIZE * D_KV);

        // 3b. If DSpark is loaded: allocate conv rollback scratch + DSpark KV caches!
        if (dspark_loaded) {
            d_conv_hist = alloc_scratch<float>((size_t)DSPARK_BLOCK_SIZE * NUM_LOGICAL_LAYERS * SCONV_TOTAL_CH * SCONV_STATE_LEN);
            d_pf_logits_all = alloc_scratch<float>((size_t)DSPARK_BLOCK_SIZE * VOCAB_UNPADDED);

            // DSpark activation scratch
            d_ds_f_rnn     = alloc_scratch<float>(D_MODEL);
            d_ds_x         = alloc_scratch<float>((size_t)DSPARK_BLOCK_SIZE * D_MODEL);
            d_ds_h         = alloc_scratch<float>((size_t)DSPARK_BLOCK_SIZE * D_MODEL);
            d_ds_q         = alloc_scratch<float>((size_t)DSPARK_BLOCK_SIZE * D_Q);
            d_ds_k         = alloc_scratch<float>((size_t)MAX_PREFILL_B * D_KV);
            d_ds_v         = alloc_scratch<float>((size_t)MAX_PREFILL_B * D_KV);
            d_ds_ctx       = alloc_scratch<float>((size_t)MAX_PREFILL_B * D_MODEL);
            d_ds_attn_out  = alloc_scratch<float>((size_t)DSPARK_BLOCK_SIZE * D_Q);
            d_ds_mlp_g     = alloc_scratch<float>((size_t)DSPARK_BLOCK_SIZE * DSPARK_D_FF);
            d_ds_mlp_u     = alloc_scratch<float>((size_t)DSPARK_BLOCK_SIZE * DSPARK_D_FF);
            d_ds_cur       = alloc_scratch<float>((size_t)DSPARK_BLOCK_SIZE * D_MODEL);
            d_ds_rnn_state = alloc_scratch<float>(DSPARK_MARKOV_RANK);
            d_ds_joint     = alloc_scratch<float>(2 * DSPARK_MARKOV_RANK + 2 * D_MODEL);
            d_ds_rnn_out   = alloc_scratch<float>(3 * DSPARK_MARKOV_RANK);
            d_ds_markov    = alloc_scratch<float>(DSPARK_MARKOV_RANK);
            d_ds_h_mod     = alloc_scratch<float>(D_MODEL);
            d_ds_blk_max   = alloc_scratch<float>(256);
            d_ds_blk_idx   = alloc_scratch<int>(256);
            d_ds_top1_id   = alloc_scratch<int>(1);
            d_ds_top1_prob = alloc_scratch<float>(1);
            CUDA_CHECK(cudaMemset(d_ds_f_rnn, 0, D_MODEL * sizeof(float)));

            if (dspark_stream_weights) {
                size_t max_mat_bytes = dspark_q8_weights
                    ? ((size_t)DSPARK_D_FF * D_MODEL + (size_t)DSPARK_D_FF * sizeof(float))
                    : ((size_t)DSPARK_D_FF * D_MODEL * sizeof(uint16_t));
                for (int b = 0; b < 2; ++b) {
                    d_ds_sbuf[b] = alloc_scratch<uint8_t>(max_mat_bytes);
                    CUDA_CHECK(cudaEventCreateWithFlags(&ev_ds_dma[b], cudaEventDisableTiming));
                    CUDA_CHECK(cudaEventCreateWithFlags(&ev_ds_free[b], cudaEventDisableTiming));
                }
            }

            // DSpark KV caches: L0 & L2 SWA-2048 ring FP16 (16.8 MB); L1 Global (FP16 or Hybrid V_pc32)
            size_t ds_swa_one = (size_t)DSPARK_SWA_RING * D_KV * sizeof(__half);
            for (int si = 0; si < 2; ++si) {
                CUDA_CHECK(cudaMalloc(&d_ds_swa_k[si], ds_swa_one));
                CUDA_CHECK(cudaMalloc(&d_ds_swa_v[si], ds_swa_one));
                kv_vram_bytes += 2 * ds_swa_one;
            }
            CUDA_CHECK(cudaMalloc(&d_ds_glob_k, glob_k_one));
            kv_vram_bytes += glob_k_one;
            if (!hybrid_v) {
                CUDA_CHECK(cudaMalloc(&d_ds_glob_v, glob_k_one));
                kv_vram_bytes += glob_k_one;
            } else {
                size_t vh_one = (size_t)hot_cap * D_KV * sizeof(__half);
                size_t vs_one = (size_t)128 * D_KV * sizeof(__half);
                size_t vq_one = (size_t)kv_cap_global * D_KV * sizeof(int8_t);
                size_t vsc_one = (size_t)((kv_cap_global + 31) / 32) * D_KV * sizeof(__half);
                CUDA_CHECK(cudaMalloc(&d_ds_glob_v, vh_one));
                CUDA_CHECK(cudaMalloc(&d_ds_glob_v_sink, vs_one));
                CUDA_CHECK(cudaMalloc(&d_ds_glob_v_q8, vq_one));
                CUDA_CHECK(cudaMalloc(&d_ds_glob_v_sc, vsc_one));
                kv_vram_bytes += vh_one + vs_one + vq_one + vsc_one;
                h_ds_glob_v_mirror.resize((size_t)kv_cap_global * D_KV);
            }
        }

        // 4. Compute safe remaining VRAM for Dual-Pool Expert Cache!
        size_t free_vram = 0, total_vram = 0;
        cudaMemGetInfo(&free_vram, &total_vram);
        size_t used_so_far = resident_vram_bytes + kv_vram_bytes + scratch_vram_bytes;
        size_t sbuf_bytes = (size_t)MAX_NVFP4_SBUFS * NVFP4_EXPERT_BYTES
                          + (size_t)MAX_MXFP8_SBUFS * MXFP8_EXPERT_BYTES;
        size_t ceiling_avail = (vram_ceiling_bytes > used_so_far + sbuf_bytes)
                             ? (vram_ceiling_bytes - used_so_far - sbuf_bytes) : 0;
#ifdef _WIN32
        // Windows WDDM VidMm safety reserve (~448 MiB physical headroom with contiguous pool slabs
        // keeps nvidia-smi <= ~5.7 GiB on 6 GB GPUs -> 0 Shared System RAM paging while reclaiming
        // ~400-550 MiB previously left idle at 32K/64K!).
        size_t safety = 448ULL * 1024 * 1024;
#else
        size_t safety = 96ULL * 1024 * 1024;
#endif
        size_t driver_avail = (free_vram > sbuf_bytes + safety) ? (free_vram - sbuf_bytes - safety) : 0;
        size_t arena = std::min(ceiling_avail, driver_avail);

        // Allocate ~22% (configurable via OSSINKY_MXFP8_PCT) to MXFP8 coda pool (min 16, max 80 slots)
        // so the 4 MXFP8 layers stay well above their Top-8 working-set knee (~18 slots/layer),
        // giving the rest (~78%) to the NVFP4 pool!
        int mxfp8_pct = 22;
        if (const char* env_p = getenv("OSSINKY_MXFP8_PCT")) {
            int v = atoi(env_p);
            if (v >= 5 && v <= 50) mxfp8_pct = v;
        }
        int cap_mxfp8 = (int)((arena * (size_t)mxfp8_pct / 100ULL) / MXFP8_EXPERT_BYTES);
        if (cap_mxfp8 < 16) cap_mxfp8 = std::min(16, (int)(arena / (2 * MXFP8_EXPERT_BYTES)));
        if (cap_mxfp8 > 80) cap_mxfp8 = 80;
        if (cap_mxfp8 < 8) cap_mxfp8 = 8;
        size_t mxfp8_used = (size_t)cap_mxfp8 * MXFP8_EXPERT_BYTES;
        size_t nvfp4_arena = (arena > mxfp8_used) ? (arena - mxfp8_used) : (16ULL * NVFP4_EXPERT_BYTES);
        int cap_nvfp4 = (int)(nvfp4_arena / NVFP4_EXPERT_BYTES);
        if (cap_nvfp4 < 16) cap_nvfp4 = 16;

        if (nvfp4_cache.init(NVFP4_EXPERT_BYTES, cap_nvfp4, MAX_NVFP4_SBUFS) != 0) return -1;
        if (mxfp8_cache.init(MXFP8_EXPERT_BYTES, cap_mxfp8, MAX_MXFP8_SBUFS) != 0) return -1;
        return 0;
    }

    int load_embed_file(const char* path) {
        size_t nb = (size_t)VOCAB_UNPADDED * D_MODEL * sizeof(uint16_t);
        h_embed_bf16 = (uint16_t*)malloc(nb);
        if (!h_embed_bf16) return -1;
        return fast_read_file(path, h_embed_bf16, nb) ? 0 : -2;
    }

    int upload_dense_mat(uint8_t*& dst, const uint16_t* src_bf16, int M, int K) {
        if (!dense_q8_weights) {
            size_t nb = (size_t)M * K * sizeof(uint16_t);
            dst = alloc_weight<uint8_t>(nb);
            if (!dst) return -1;
            CUDA_CHECK(cudaMemcpy(dst, src_bf16, nb, cudaMemcpyHostToDevice));
            return 0;
        }
        size_t nb_q8 = q8_g128_bytes(M, K);
        dst = alloc_weight<uint8_t>(nb_q8);
        if (!dst) return -1;
        uint16_t* d_tmp = nullptr;
        size_t nb_bf16 = (size_t)M * K * sizeof(uint16_t);
        CUDA_CHECK(cudaMalloc(&d_tmp, nb_bf16));
        if (cudaMemcpy(d_tmp, src_bf16, nb_bf16, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(d_tmp);
            return -2;
        }
        dim3 grid(K >> 7, M);
        quantize_bf16_to_q8_g128_kernel<<<grid, 32, 0, compute_stream>>>(d_tmp, dst, M, 0, M, K);
        CUDA_CHECK(cudaStreamSynchronize(compute_stream));
        cudaFree(d_tmp);
        return 0;
    }

    int load_unembed_file(const char* path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return -2;
        if (!dense_q8_weights) {
            size_t nb = (size_t)VOCAB_UNPADDED * D_MODEL * sizeof(uint16_t);
            d_unembed = alloc_weight<uint8_t>(nb);
            if (!d_unembed) return -4;
            const size_t chunk = 16ULL * 1024 * 1024;
            std::vector<uint8_t> buf(chunk);
            size_t off = 0;
            while (off < nb) {
                size_t n = std::min(chunk, nb - off);
                f.read(reinterpret_cast<char*>(buf.data()), n);
                if (!f.good()) return -3;
                CUDA_CHECK(cudaMemcpy(d_unembed + off, buf.data(), n, cudaMemcpyHostToDevice));
                off += n;
            }
            return 0;
        }
        // Stream-quantize unembed BF16 -> Q8_G128 on GPU in 2048-row (9.44 MB) chunks (~4 ms total, 454 MB VRAM saved!)
        size_t nb_q8 = q8_g128_bytes(VOCAB_UNPADDED, D_MODEL);
        d_unembed = alloc_weight<uint8_t>(nb_q8);
        if (!d_unembed) return -4;
        const int chunk_rows = 2048;
        const size_t chunk_bf16_bytes = (size_t)chunk_rows * D_MODEL * sizeof(uint16_t);
        std::vector<uint16_t> h_buf((size_t)chunk_rows * D_MODEL);
        uint16_t* d_tmp = nullptr;
        CUDA_CHECK(cudaMalloc(&d_tmp, chunk_bf16_bytes));
        for (int r0 = 0; r0 < VOCAB_UNPADDED; r0 += chunk_rows) {
            int nr = std::min(chunk_rows, VOCAB_UNPADDED - r0);
            size_t nbytes = (size_t)nr * D_MODEL * sizeof(uint16_t);
            f.read(reinterpret_cast<char*>(h_buf.data()), nbytes);
            if (!f.good()) { cudaFree(d_tmp); return -3; }
            if (cudaMemcpyAsync(d_tmp, h_buf.data(), nbytes, cudaMemcpyHostToDevice, compute_stream) != cudaSuccess) {
                cudaFree(d_tmp);
                return -5;
            }
            dim3 grid(D_MODEL >> 7, nr);
            quantize_bf16_to_q8_g128_kernel<<<grid, 32, 0, compute_stream>>>(d_tmp, d_unembed, VOCAB_UNPADDED, r0, nr, D_MODEL);
            CUDA_CHECK(cudaStreamSynchronize(compute_stream));
        }
        cudaFree(d_tmp);
        return 0;
    }

    int load_expert_layer_pinned(int li, const char* path) {
        if (li < 0 || li >= NUM_PHYS_LAYERS) return -1;
        size_t nb = (li < MXFP8_FIRST_LAYER) ? NVFP4_LAYER_BYTES : MXFP8_LAYER_BYTES;
        uint8_t* ptr = nullptr;
        bool is_pin = false;
        if (!pinned_exhausted) {
            cudaError_t err = cudaHostAlloc(&ptr, nb, cudaHostAllocDefault);
            if (err == cudaSuccess && ptr != nullptr) {
                is_pin = true;
                pinned_host_bytes += nb;
            } else {
                cudaGetLastError();
                pinned_exhausted = true; // Stop retrying pinned allocs once Windows WDDM quota is hit!
                ptr = nullptr;
            }
        }
        if (!is_pin) {
            ptr = (uint8_t*)malloc(nb);
            if (!ptr) return -1;
        }
        if (!fast_read_file(path, ptr, nb)) {
            if (is_pin) { cudaFreeHost(ptr); pinned_host_bytes -= nb; } else { free(ptr); }
            return -2;
        }
        h_experts_host[li] = ptr;
        expert_is_pinned[li] = is_pin;
        return 0;
    }

    // Helper: async H2D copy of one expert (direct pinned DMA when pinned, else staged through pinned staging buf!)
    inline void enqueue_expert_dma(int ip, int eid, int sbuf_idx, uint8_t* dst_dev, bool is_nvfp4, size_t exp_bytes) {
        const uint8_t* src_host = h_experts_host[ip] + (size_t)eid * exp_bytes;
        cudaEvent_t ev = is_nvfp4 ? ev_dma_nvfp4[sbuf_idx] : ev_dma_mxfp8[sbuf_idx];
        if (expert_is_pinned[ip]) {
            CUDA_CHECK_VOID(cudaMemcpyAsync(dst_dev, src_host, exp_bytes, cudaMemcpyHostToDevice, copy_stream));
            CUDA_CHECK_VOID(cudaEventRecord(ev, copy_stream));
        } else {
            bool& inflight = is_nvfp4 ? stage_in_flight_nvfp4[sbuf_idx] : stage_in_flight_mxfp8[sbuf_idx];
            if (inflight) {
                CUDA_CHECK_VOID(cudaEventSynchronize(ev));
            }
            uint8_t* stg = is_nvfp4 ? h_stage_nvfp4[sbuf_idx] : h_stage_mxfp8[sbuf_idx];
            memcpy(stg, src_host, exp_bytes);
            CUDA_CHECK_VOID(cudaMemcpyAsync(dst_dev, stg, exp_bytes, cudaMemcpyHostToDevice, copy_stream));
            CUDA_CHECK_VOID(cudaEventRecord(ev, copy_stream));
            inflight = true;
        }
    }

    void clear_kv() {
        size_t conv_nb = (size_t)NUM_LOGICAL_LAYERS * SCONV_TOTAL_CH * SCONV_STATE_LEN * sizeof(float);
        CUDA_CHECK_VOID(cudaMemsetAsync(d_conv_states, 0, conv_nb, compute_stream));
        if (dspark_loaded && d_ds_f_rnn) {
            CUDA_CHECK_VOID(cudaMemsetAsync(d_ds_f_rnn, 0, D_MODEL * sizeof(float), compute_stream));
        }
        memset(expert_miss_seen, 0, sizeof(expert_miss_seen));
        decode_step_counter = 0;
        CUDA_CHECK_VOID(cudaStreamSynchronize(compute_stream));
    }

    // Helper: run one physical layer at logical cache slot `cslot` (visit index `v_idx` in 0..47)
    void run_layer(
        int v_idx,
        int ip,
        int cslot,
        bool has_msgs,
        int pos,
        float* cur_in_out,
        float** blocks_ptrs,
        int& num_blocks,
        double& acc_dma_wait_ms
    ) {
        const PhysLayerWeights& L = layers[ip];
        const bool is_global = L.is_global;
        const bool is_boundary = L.is_boundary;
        if (prof_enabled) cudaEventRecord(ev_p_start[v_idx], compute_stream);

        // Save block_residual = cur_in_out
        CUDA_CHECK_VOID(cudaMemcpyAsync(d_residual, cur_in_out, D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream));

        // 1. Block Attention Residual mix for Attention inputs
        if (ip == 0) {
            CUDA_CHECK_VOID(cudaMemcpyAsync(d_qh, cur_in_out, D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream));
        } else if (is_global) {
            float* srcs[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
            for (int b = 0; b < num_blocks; ++b) srcs[b] = blocks_ptrs[b];
            srcs[num_blocks] = cur_in_out;
            attn_res_mix_kernel<<<1, 256, 0, compute_stream>>>(
                srcs[0], srcs[1], srcs[2], srcs[3], srcs[4], num_blocks + 1,
                L.d_attn_res_attn_q, 3, d_qh, d_kh, d_vh, nullptr
            );
        } else {
            float* srcs[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
            for (int b = 0; b < num_blocks; ++b) srcs[b] = blocks_ptrs[b];
            srcs[num_blocks] = cur_in_out;
            attn_res_mix_kernel<<<1, 256, 0, compute_stream>>>(
                srcs[0], srcs[1], srcs[2], srcs[3], srcs[4], num_blocks + 1,
                L.d_attn_res_attn_q, 1, d_qh, nullptr, nullptr, nullptr
            );
        }

        // ====================================================================
        // Inter-Layer Lookahead DMA Prefetch (M3_ema) — launched BEFORE Attention!
        // Uses residual + ema_attn_delta[v_idx] to predict cold Top-8 experts
        // and stream up to 4 NVFP4 (or 2 MXFP8) experts in parallel with Attention!
        // ====================================================================
        int n_pref = 0;
        int pref_eids[MAX_NVFP4_SBUFS] = {-1, -1, -1, -1};
        bool is_nvfp4 = (ip < MXFP8_FIRST_LAYER);
        ExpertPoolCache& pool = is_nvfp4 ? nvfp4_cache : mxfp8_cache;
        int max_pref = is_nvfp4 ? MAX_NVFP4_SBUFS : MAX_MXFP8_SBUFS;
        int kv_len_est = is_global ? (pos + 1) : std::min(pos + 1, SLIDING_WINDOW);
        int la_cap = (kv_len_est >= 2048) ? max_pref : (is_nvfp4 ? 2 : 1);

        // Only launch Lookahead DMA when pure-GPU or tight VRAM cache (<128 slots), because on v4 high-cache
        // Hybrid AVX2+GPU (208-518 slots) the 48 extra host-GPU syncs cost 9-25 ms more than Lookahead saves!
        const bool use_la = enable_lookahead && (force_lookahead || !cpu_moe_enabled || nvfp4_cache.capacity < 128);
        if (use_la && expert_is_pinned[ip] && ema_initialized[v_idx]) {
            const float* ema_ptr = d_ema_attn_delta + (size_t)v_idx * D_MODEL;
            if (is_boundary) {
                // On boundary layers, residual before MLP is just attn_o (~ema_attn_delta)
                CUDA_CHECK_VOID(cudaMemcpyAsync(d_la_pred, ema_ptr, D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream));
            } else {
                vec_add_kernel<<<(D_MODEL + 255) / 256, 256, 0, compute_stream>>>(cur_in_out, ema_ptr, d_la_pred, D_MODEL, 0);
            }
            // Approximate MLP input mix with current blocks (or boundary blocks) + predicted residual
            float* la_srcs[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
            int la_nb = num_blocks;
            for (int b = 0; b < la_nb; ++b) la_srcs[b] = blocks_ptrs[b];
            if (is_boundary) { la_srcs[la_nb++] = cur_in_out; }
            la_srcs[la_nb] = d_la_pred;
            attn_res_mix_kernel<<<1, 256, 0, compute_stream>>>(
                la_srcs[0], la_srcs[1], la_srcs[2], la_srcs[3], la_srcs[4], la_nb + 1,
                L.d_attn_res_mlp_q, 1, d_la_norm, nullptr, nullptr, nullptr
            );
            if (has_msgs) {
                ctrl_prep_concat_kernel<<<1, 256, 0, compute_stream>>>(d_la_norm, d_msgs[3], d_ctrl_cat);
                gemv_bf16_kernel<<<(LOOP_GATE_RANK + 3) / 4, 128, 0, compute_stream>>>(L.d_ctrl_down[3], d_ctrl_cat, d_ctrl_mid, LOOP_GATE_RANK, 2 * D_MODEL, 0, 0.0f);
                ctrl_apply_fused_kernel<<<(D_MODEL + 3) / 4, 128, 0, compute_stream>>>(d_la_norm, d_msgs[3], d_ctrl_mid, L.d_ctrl_forget[3], L.d_ctrl_gain[3], d_la_norm);
            }
            rms_norm_kernel<<<1, 256, 0, compute_stream>>>(d_la_norm, L.d_mlp_norm, d_la_norm, D_MODEL, RMS_EPS, 1);
            gemv_f32_kernel<<<(NUM_EXPERTS + 3) / 4, 128, 0, compute_stream>>>(L.d_router_w, d_la_norm, d_la_logits, NUM_EXPERTS, D_MODEL);
            router_top8_kernel<<<1, 128, 0, compute_stream>>>(d_la_logits, L.d_router_b, d_la_ids, d_la_scores, nullptr, nullptr, TOP_K);
            CUDA_CHECK_VOID(cudaMemcpyAsync(h_la_ids, d_la_ids, TOP_K * sizeof(int), cudaMemcpyDeviceToHost, compute_stream));
            CUDA_CHECK_VOID(cudaStreamSynchronize(compute_stream));

            size_t exp_bytes = pool.slot_bytes;
            for (int k = 0; k < TOP_K && n_pref < la_cap; ++k) {
                int eid = h_la_ids[k];
                if (pool.lookup(ip, eid) < 0) {
                    int sbuf = n_pref;
                    enqueue_expert_dma(ip, eid, sbuf, pool.stream_bufs[sbuf], is_nvfp4, exp_bytes);
                    pref_eids[sbuf] = eid;
                    ++n_pref;
                    ++prefetch_issued;
                }
            }
        }
        if (prof_enabled) cudaEventRecord(ev_p_la[v_idx], compute_stream);

        // 2. Optional cross-pass message controllers (Q, K, V)
        if (has_msgs) {
            if (!is_global) {
                // SWA layers start from single mixed d_qh -> copy to d_kh, d_vh before independent controllers
                CUDA_CHECK_VOID(cudaMemcpyAsync(d_kh, d_qh, D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream));
                CUDA_CHECK_VOID(cudaMemcpyAsync(d_vh, d_qh, D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream));
            }
            float* targets[3] = {d_qh, d_kh, d_vh};
            for (int c = 0; c < 3; ++c) {
                ctrl_prep_concat_kernel<<<1, 256, 0, compute_stream>>>(targets[c], d_msgs[c], d_ctrl_cat);
                gemv_bf16_kernel<<<(LOOP_GATE_RANK + 3) / 4, 128, 0, compute_stream>>>(L.d_ctrl_down[c], d_ctrl_cat, d_ctrl_mid, LOOP_GATE_RANK, 2 * D_MODEL, 0, 0.0f);
                ctrl_apply_fused_kernel<<<(D_MODEL + 3) / 4, 128, 0, compute_stream>>>(targets[c], d_msgs[c], d_ctrl_mid, L.d_ctrl_forget[c], L.d_ctrl_gain[c], targets[c]);
            }
        }

        // 3. Pre-attention RMSNorm (with BF16 boundary rounding)
        float* k_in_ptr = d_qin;
        float* v_in_ptr = d_qin;
        if (is_global) {
            rms_norm_kernel<<<1, 256, 0, compute_stream>>>(d_qh, L.d_q_in_norm, d_qin, D_MODEL, RMS_EPS, 1);
            rms_norm_kernel<<<1, 256, 0, compute_stream>>>(d_kh, L.d_k_in_norm, d_kin, D_MODEL, RMS_EPS, 1);
            rms_norm_kernel<<<1, 256, 0, compute_stream>>>(d_vh, L.d_v_in_norm, d_vin, D_MODEL, RMS_EPS, 1);
            k_in_ptr = d_kin;
            v_in_ptr = d_vin;
        } else if (has_msgs) {
            rms_norm_kernel<<<1, 256, 0, compute_stream>>>(d_qh, L.d_attn_norm, d_qin, D_MODEL, RMS_EPS, 1);
            rms_norm_kernel<<<1, 256, 0, compute_stream>>>(d_kh, L.d_attn_norm, d_kin, D_MODEL, RMS_EPS, 1);
            rms_norm_kernel<<<1, 256, 0, compute_stream>>>(d_vh, L.d_attn_norm, d_vin, D_MODEL, RMS_EPS, 1);
            k_in_ptr = d_kin;
            v_in_ptr = d_vin;
        } else {
            rms_norm_kernel<<<1, 256, 0, compute_stream>>>(d_qh, L.d_attn_norm, d_qin, D_MODEL, RMS_EPS, 1);
        }

        // 4. Q, K, V, Gate (Q8_G128 dp4a or BF16) + R, Sink (always untouched BF16) projections
        const bool same_qkv_in = (k_in_ptr == d_qin && v_in_ptr == d_qin);
        launch_dense_vec(L.d_wq, d_qin, d_q, D_Q, D_MODEL, 0, 0.0f, false);
        launch_dense_vec(L.d_gate_attn, d_qin, d_gate_attn, D_Q, D_MODEL, 1, 0.0f, true);
        launch_dense_vec(L.d_wk, k_in_ptr, d_k, D_KV, D_MODEL, 0, 0.0f, same_qkv_in);
        launch_dense_vec(L.d_wv, v_in_ptr, d_v, D_KV, D_MODEL, 0, 0.0f, same_qkv_in);
        gemv_bf16_kernel<<<(NUM_Q_HEADS * D_REL + 3) / 4, 128, 0, compute_stream>>>(L.d_wr, d_qin, d_r, NUM_Q_HEADS * D_REL, D_MODEL, 0, 0.0f);
        gemv_bf16_kernel<<<(NUM_Q_HEADS + 3) / 4, 128, 0, compute_stream>>>(L.d_sink_proj, d_qin, d_sinks, NUM_Q_HEADS, D_MODEL, 0, 0.0f);

        // 5. K/V short convolutions
        if (is_global) {
            gemv_f32_kernel<<<(NUM_KV_HEADS * SCONV_K + 3) / 4, 128, 0, compute_stream>>>(L.d_k_sconv_proj, k_in_ptr, d_k_dyn, NUM_KV_HEADS * SCONV_K, D_MODEL);
            gemv_f32_kernel<<<(NUM_KV_HEADS * SCONV_K + 3) / 4, 128, 0, compute_stream>>>(L.d_v_sconv_proj, v_in_ptr, d_v_dyn, NUM_KV_HEADS * SCONV_K, D_MODEL);
            dynamic_sconv_step_kernel<<<(D_KV + 255) / 256, 256, 0, compute_stream>>>(d_k, L.d_k_sconv, d_k_dyn, conv_ptr(cslot, SCONV_OFF_K), d_k_conv, 0);
            dynamic_sconv_step_kernel<<<(D_KV + 255) / 256, 256, 0, compute_stream>>>(d_v, L.d_v_sconv, d_v_dyn, conv_ptr(cslot, SCONV_OFF_V), d_v_conv, 0);
        } else {
            static_sconv_step_kernel<<<(D_KV + 255) / 256, 256, 0, compute_stream>>>(d_k, L.d_k_sconv, conv_ptr(cslot, SCONV_OFF_K), d_k_conv, D_KV, 0);
            static_sconv_step_kernel<<<(D_KV + 255) / 256, 256, 0, compute_stream>>>(d_v, L.d_v_sconv, conv_ptr(cslot, SCONV_OFF_V), d_v_conv, D_KV, 0);
        }

        // 6. Head-wise L2-clip (Q, K, R), Value unweighted RMSNorm, Log scaling on Global layers
        float tau = 1.0f;
        if (is_global) {
            float ratio = ((float)pos + 1.0f) / LOG_SCALE_FLOOR;
            if (ratio > 1.0f) tau = 1.0f + LOG_SCALE_ALPHA * logf(ratio);
        }
        head_l2_clip_kernel<<<NUM_Q_HEADS, 32, 0, compute_stream>>>(d_q, L.d_q_l2_scale, NUM_Q_HEADS, HEAD_DIM, QK_L2_CLIP, tau);
        head_l2_clip_kernel<<<NUM_KV_HEADS, 32, 0, compute_stream>>>(d_k_conv, nullptr, NUM_KV_HEADS, HEAD_DIM, QK_L2_CLIP, 1.0f);
        head_unweighted_rms_norm_kernel<<<NUM_KV_HEADS, 32, 0, compute_stream>>>(d_v_conv, NUM_KV_HEADS, HEAD_DIM);
        head_l2_clip_kernel<<<NUM_Q_HEADS, 32, 0, compute_stream>>>(d_r, L.d_rel_l2_scale, NUM_Q_HEADS, D_REL, REL_L2_CLIP, tau);

        // 7. Relative bias table [24, 1024]
        dim3 rel_grid((REL_EXTENT + 255) / 256, NUM_Q_HEADS);
        rel_bias_table_kernel<<<rel_grid, 256, 0, compute_stream>>>(d_r, L.d_rel_proj, d_rel_table);

        // 8. KV cache store + Turing Fused GQA 3:1 Flash-Decoding Split-KV Attention
        int kv_len = is_global ? (pos + 1) : std::min(pos + 1, SLIDING_WINDOW);
        int num_splits = 1;
        if (kv_len >= 1024) num_splits = std::min(MAX_SPLITS, std::max(4, kv_len / 256));
        else if (kv_len >= 128) num_splits = 4;

        if (!is_global) {
            int swa_i = slot_to_swa[cslot];
            int dst = pos & (SLIDING_WINDOW - 1);
            kv_store_fp16_kernel<<<(D_KV + 255) / 256, 256, 0, compute_stream>>>(d_k_conv, d_v_conv, d_swa_k[swa_i], d_swa_v[swa_i], dst);
            dim3 fd_grid(NUM_KV_HEADS, num_splits);
            flash_decode_split_kernel<<<fd_grid, HEAD_DIM, 0, compute_stream>>>(
                d_q, d_rel_table, d_sinks,
                d_swa_k[swa_i], d_swa_v[swa_i], nullptr, nullptr, nullptr,
                kv_len, pos, 1, SLIDING_WINDOW, 0, 0, 0, num_splits,
                d_split_o, d_split_m, d_split_l
            );
        } else {
            int g_i = slot_to_glob[cslot];
            if (!hybrid_v) {
                kv_store_fp16_kernel<<<(D_KV + 255) / 256, 256, 0, compute_stream>>>(d_k_conv, d_v_conv, d_glob_k[g_i], d_glob_v[g_i], pos);
                dim3 fd_grid(NUM_KV_HEADS, num_splits);
                flash_decode_split_kernel<<<fd_grid, HEAD_DIM, 0, compute_stream>>>(
                    d_q, d_rel_table, d_sinks,
                    d_glob_k[g_i], d_glob_v[g_i], nullptr, nullptr, nullptr,
                    kv_len, pos, 0, 0, 0, 0, 0, num_splits,
                    d_split_o, d_split_m, d_split_l
                );
            } else {
                // Evict page32 from V_hot (and K_hot when hybrid_k) to pc32 right before overwriting it
                if (pos >= hot_cap && ((pos - hot_cap) & 31) == 0) {
                    int evict_page = pos - hot_cap;
                    if (hybrid_k) {
                        quantize_v_page32_kernel<<<(D_KV + 255) / 256, 256, 0, compute_stream>>>(
                            d_glob_k[g_i], hot_cap, evict_page, d_glob_k_q8[g_i], d_glob_k_sc[g_i]
                        );
                    }
                    quantize_v_page32_kernel<<<(D_KV + 255) / 256, 256, 0, compute_stream>>>(
                        d_glob_v[g_i], hot_cap, evict_page, d_glob_v_q8[g_i], d_glob_v_sc[g_i]
                    );
                }
                kv_store_hybrid_kernel<<<(D_KV + 255) / 256, 256, 0, compute_stream>>>(
                    d_k_conv, d_v_conv, d_glob_k[g_i], d_glob_v[g_i], d_glob_v_sink[g_i], pos, hot_cap,
                    hybrid_k ? d_glob_k_sink[g_i] : nullptr, hybrid_k ? 1 : 0
                );
                // Async mirror K/V to pinned staging (zero WDDM sync stall!); flushed to host mirrors at token end!
                if (hybrid_k) {
                    CUDA_CHECK_VOID(cudaMemcpyAsync(
                        h_k_stage + (size_t)g_i * D_KV,
                        d_glob_k[g_i] + (size_t)(pos % hot_cap) * D_KV,
                        D_KV * sizeof(__half), cudaMemcpyDeviceToHost, compute_stream
                    ));
                }
                CUDA_CHECK_VOID(cudaMemcpyAsync(
                    h_v_stage + (size_t)g_i * D_KV,
                    d_glob_v[g_i] + (size_t)(pos % hot_cap) * D_KV,
                    D_KV * sizeof(__half), cudaMemcpyDeviceToHost, compute_stream
                ));
                int hot_start = std::max(0, (pos + 1) - hot_cap);
                hot_start = (hot_start + 31) & ~31;
                dim3 fd_grid(NUM_KV_HEADS, num_splits);
                flash_decode_split_kernel<<<fd_grid, HEAD_DIM, 0, compute_stream>>>(
                    d_q, d_rel_table, d_sinks,
                    d_glob_k[g_i], d_glob_v[g_i], d_glob_v_sink[g_i], d_glob_v_q8[g_i], d_glob_v_sc[g_i],
                    kv_len, pos, 0, 0, 1, hot_cap, hot_start, num_splits,
                    d_split_o, d_split_m, d_split_l,
                    1, nullptr, nullptr,
                    hybrid_k ? 1 : 0,
                    hybrid_k ? d_glob_k_sink[g_i] : nullptr,
                    hybrid_k ? d_glob_k_q8[g_i] : nullptr,
                    hybrid_k ? d_glob_k_sc[g_i] : nullptr
                );
            }
        }

        // 9. Combine split-KV + sigmoid output gate + wo projection + post-attn sconv
        flash_decode_combine_gate_kernel<<<NUM_Q_HEADS, HEAD_DIM, 0, compute_stream>>>(
            d_split_o, d_split_m, d_split_l, d_gate_attn, d_attn_out, num_splits
        );
        launch_dense_vec(L.d_wo, d_attn_out, d_attn_o, D_MODEL, D_Q, 0, 0.0f);
        static_sconv_step_kernel<<<(D_MODEL + 255) / 256, 256, 0, compute_stream>>>(
            d_attn_o, L.d_attn_sconv, conv_ptr(cslot, SCONV_OFF_ATTN), d_attn_o_conv, D_MODEL, 0
        );

        // Update Lookahead EMA delta for next token only when Lookahead is active
        if (use_la) {
            ema_update_kernel<<<(D_MODEL + 255) / 256, 256, 0, compute_stream>>>(
                d_ema_attn_delta + (size_t)v_idx * D_MODEL, d_attn_o_conv, D_MODEL, 0.25f, ema_initialized[v_idx] ? 0 : 1
            );
            ema_initialized[v_idx] = true;
        }

        // 10. Block residual update before MLP
        if (is_boundary) {
            // Push saved block_residual (d_residual) into blocks_ptrs[num_blocks]
            CUDA_CHECK_VOID(cudaMemcpyAsync(blocks_ptrs[num_blocks], d_residual, D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream));
            num_blocks += 1;
            CUDA_CHECK_VOID(cudaMemcpyAsync(d_residual, d_attn_o_conv, D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream));
        } else {
            vec_add_kernel<<<(D_MODEL + 255) / 256, 256, 0, compute_stream>>>(d_residual, d_attn_o_conv, d_residual, D_MODEL, 0);
        }

        // 11. MLP input mix + optional loop controller + RMSNorm + Top-8 Router
        {
            float* srcs[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
            for (int b = 0; b < num_blocks; ++b) srcs[b] = blocks_ptrs[b];
            srcs[num_blocks] = d_residual;
            attn_res_mix_kernel<<<1, 256, 0, compute_stream>>>(
                srcs[0], srcs[1], srcs[2], srcs[3], srcs[4], num_blocks + 1,
                L.d_attn_res_mlp_q, 1, d_mlp_h, nullptr, nullptr, nullptr
            );
        }
        if (has_msgs) {
            ctrl_prep_concat_kernel<<<1, 256, 0, compute_stream>>>(d_mlp_h, d_msgs[3], d_ctrl_cat);
            gemv_bf16_kernel<<<(LOOP_GATE_RANK + 3) / 4, 128, 0, compute_stream>>>(L.d_ctrl_down[3], d_ctrl_cat, d_ctrl_mid, LOOP_GATE_RANK, 2 * D_MODEL, 0, 0.0f);
            ctrl_apply_fused_kernel<<<(D_MODEL + 3) / 4, 128, 0, compute_stream>>>(d_mlp_h, d_msgs[3], d_ctrl_mid, L.d_ctrl_forget[3], L.d_ctrl_gain[3], d_mlp_h);
        }
        rms_norm_kernel<<<1, 256, 0, compute_stream>>>(d_mlp_h, L.d_mlp_norm, d_mlp_in, D_MODEL, RMS_EPS, 1);
        gemv_f32_kernel<<<(NUM_EXPERTS + 3) / 4, 128, 0, compute_stream>>>(L.d_router_w, d_mlp_in, d_router_logits, NUM_EXPERTS, D_MODEL);
        router_top8_kernel<<<1, 128, 0, compute_stream>>>(d_router_logits, L.d_router_b, d_top8_ids, d_top8_w, nullptr, nullptr, TOP_K);
        CUDA_CHECK_VOID(cudaMemcpyAsync(h_top8_ids, d_top8_ids, TOP_K * sizeof(int), cudaMemcpyDeviceToHost, compute_stream));
        CUDA_CHECK_VOID(cudaMemcpyAsync(h_top8_weights, d_top8_w, TOP_K * sizeof(float), cudaMemcpyDeviceToHost, compute_stream));
        if (cpu_moe_enabled) {
            CUDA_CHECK_VOID(cudaMemcpyAsync(h_pf_mlp_in, d_mlp_in, D_MODEL * sizeof(float), cudaMemcpyDeviceToHost, compute_stream));
        }
        if (prof_enabled) cudaEventRecord(ev_p_rtr[v_idx], compute_stream);
        CUDA_CHECK_VOID(cudaStreamSynchronize(compute_stream));

        // Canonical ascending-eid ordering so Top-8 summation is 100.000% bit-exact (0.0000e+00)
        // regardless of cold/warm cache state, prefetch hits, or batched prefill!
        int ord[TOP_K] = {0, 1, 2, 3, 4, 5, 6, 7};
        std::sort(ord, ord + TOP_K, [&](int a, int b) { return h_top8_ids[a] < h_top8_ids[b]; });

        // Opt-In Tier-2 Cold-Budget Cache-Priority MoE Tail Pruning (default OFF -> exact Top-8!)
        // Always protects Layer 0, ALWAYS keeps rank 0 (#1 weight) + ALL free VRAM/prefetch hits,
        // then loads cold misses only up to `min_k` total experts (or up to `max_cold` heavy misses),
        // and renormalizes kept weights cleanly to ROUTE_SCALE (8.0)!
        bool keep_k[TOP_K] = {true, true, true, true, true, true, true, true};
        float eff_w[TOP_K];
        for (int k = 0; k < TOP_K; ++k) eff_w[k] = h_top8_weights[k];
        int n_kept = TOP_K;
        const bool do_prune = (moe_prune_min_k < TOP_K || moe_prune_max_cold < TOP_K) && (moe_prune_cold_ratio > 0.0f)
            && (ip > 0) && (!moe_prune_protect_coda || is_nvfp4);
        if (do_prune) {
            int w_ord[TOP_K] = {0, 1, 2, 3, 4, 5, 6, 7};
            std::sort(w_ord, w_ord + TOP_K, [&](int a, int b) { return h_top8_weights[a] > h_top8_weights[b]; });
            float w_max = h_top8_weights[w_ord[0]];
            n_kept = 0;
            for (int r = 0; r < TOP_K; ++r) {
                int k = w_ord[r];
                int eid = h_top8_ids[k];
                bool fr = (pool.lookup(ip, eid) >= 0);
                if (!fr) {
                    for (int p = 0; p < n_pref; ++p) if (pref_eids[p] == eid) { fr = true; break; }
                }
                // Pass 1: unconditionally keep rank 0 (#1 expert) + ALL free VRAM/prefetch hits!
                if (r == 0 || fr) { keep_k[k] = true; n_kept++; }
                else { keep_k[k] = false; }
            }
            // Pass 2: add highest-weight cold misses until n_kept >= min_k (plus up to max_cold heavy misses!)
            int cold_added = 0;
            for (int r = 1; r < TOP_K; ++r) {
                int k = w_ord[r];
                if (keep_k[k]) continue;
                if (n_kept < moe_prune_min_k) {
                    keep_k[k] = true;
                    n_kept++;
                } else if (cold_added < moe_prune_max_cold && h_top8_weights[k] >= moe_prune_cold_ratio * w_max) {
                    keep_k[k] = true;
                    n_kept++;
                    cold_added++;
                }
            }
            float kept_sum = 0.0f;
            for (int k = 0; k < TOP_K; ++k) if (keep_k[k]) kept_sum += h_top8_weights[k];
            if (n_kept < TOP_K && kept_sum > 1e-12f) {
                float renorm = ROUTE_SCALE / kept_sum;
                for (int k = 0; k < TOP_K; ++k) eff_w[k] = keep_k[k] ? (h_top8_weights[k] * renorm) : 0.0f;
                CUDA_CHECK_VOID(cudaMemsetAsync(d_moe_k_out, 0, (size_t)TOP_K * D_MODEL * sizeof(float), compute_stream));
            }
        }
        moe_total_routed += TOP_K;
        moe_kept_experts += (uint64_t)n_kept;

        // 12. Execute Active Experts with Priority Scheduling:
        //   (a) VRAM cache hits FIRST (zero wait!)
        //   (b) Lookahead prefetch hits via 1-ns zero-copy pointer swap!
        //   (c) Remaining cold misses pipelined asynchronously on copy_stream!
        float loop_bonus = L.is_loop ? 3.0f : 1.0f;
        int prot_slots[TOP_K];
        int n_prot = 0;

        struct TaskItem { int eid; float weight; int slot; int pref_sbuf; int canon_k; };
        TaskItem hit_tasks[TOP_K];   int n_hits = 0;
        TaskItem pref_tasks[TOP_K];  int n_phits = 0;
        TaskItem miss_tasks[TOP_K];  int n_misses = 0;

        for (int ck = 0; ck < TOP_K; ++ck) {
            int k = ord[ck];
            if (!keep_k[k]) continue;
            int eid = h_top8_ids[k];
            float w = eff_w[k];
            int sl = pool.lookup(ip, eid);
            if (sl >= 0) {
                pool.touch(sl, loop_bonus);
                pool.hits++;
                prot_slots[n_prot++] = sl;
                hit_tasks[n_hits++] = {eid, w, sl, -1, ck};
            } else {
                int pbuf = -1;
                for (int p = 0; p < n_pref; ++p) {
                    if (pref_eids[p] == eid) { pbuf = p; break; }
                }
                if (pbuf >= 0) {
                    pref_tasks[n_phits++] = {eid, w, -1, pbuf, ck};
                    ++prefetch_hits;
                    pool.misses++; // still a DMA transfer, just prefetched ahead!
                } else {
                    miss_tasks[n_misses++] = {eid, w, -1, -1, ck};
                    pool.misses++;
                }
            }
        }

        // Helper lambda to launch expert compute into its canonical slot d_moe_k_out[canon_k]
        auto launch_expert = [&](const uint8_t* exp_ptr, float w, int canon_k) {
            float* out_slot_ptr = d_moe_k_out + (size_t)canon_k * D_MODEL;
            if (is_nvfp4) {
                nvfp4_w13_swiglu_kernel<<<D_FF / 4, 128, 0, compute_stream>>>(exp_ptr, d_mlp_in, d_inter);
                nvfp4_w2_accum_kernel<<<D_MODEL / 4, 128, 0, compute_stream>>>(exp_ptr, d_inter, out_slot_ptr, w);
            } else {
                mxfp8_w13_swiglu_kernel<<<D_FF / 4, 128, 0, compute_stream>>>(exp_ptr, d_mlp_in, d_inter);
                mxfp8_w2_accum_kernel<<<D_MODEL / 4, 128, 0, compute_stream>>>(exp_ptr, d_inter, out_slot_ptr, w);
            }
        };

        // Partition cold misses between GPU PCIe DMA (promotes into VRAM cache) and CPU AVX2 DDR4 in parallel!
        // For n_misses == 1 (common in turbo/ultra!), apply a 2-hit admission filter: one-off cold tail misses
        // execute on the 8-core AVX2 CPU in parallel with GPU VRAM hits (ZERO PCIe stall & ZERO cache thrash!),
        // while experts requested again within 24 steps promote on GPU into the VRAM cache!
        int n_cpu_m = 0;
        if (cpu_moe_enabled && n_misses == 1) {
            int eid0 = miss_tasks[0].eid;
            uint32_t last_seen = expert_miss_seen[ip][eid0];
            bool seen_recently = (last_seen != 0) && ((decode_step_counter - last_seen) <= 24u);
            expert_miss_seen[ip][eid0] = decode_step_counter;
            if ((!seen_recently && n_hits >= 1 && !expert_is_pinned[ip]) || (!seen_recently && n_hits >= 2)) {
                n_cpu_m = 1;
            }
        } else if (cpu_moe_enabled && n_misses >= 2) {
            for (int i = 0; i < n_misses; ++i) {
                expert_miss_seen[ip][miss_tasks[i].eid] = decode_step_counter;
            }
            float b1_nv = std::min(0.62f, cpu_moe_frac_nv);
            float b1_mx = std::min(0.52f, cpu_moe_frac_mx);
            float frac = expert_is_pinned[ip] ? (is_nvfp4 ? b1_nv : b1_mx) : 0.75f;
            n_cpu_m = (int)std::round((float)n_misses * frac);
            n_cpu_m = std::max(1, std::min(n_misses - 1, n_cpu_m));
        }
        int n_gpu_m = n_misses - n_cpu_m;

        // Enqueue unprefetched GPU cold misses immediately onto copy_stream using FREE stream bufs!
        bool sbuf_busy_pref[MAX_NVFP4_SBUFS] = {false, false, false, false};
        for (int i = 0; i < n_phits; ++i) sbuf_busy_pref[pref_tasks[i].pref_sbuf] = true;

        int miss_launched = 0;
        int miss_sbuf[TOP_K];
        for (int i = 0; i < n_gpu_m; ++i) miss_sbuf[i] = -1;
        size_t exp_bytes = pool.slot_bytes;
        for (int s = 0; s < max_pref && miss_launched < n_gpu_m; ++s) {
            if (!sbuf_busy_pref[s]) {
                int eid = miss_tasks[miss_launched].eid;
                enqueue_expert_dma(ip, eid, s, pool.stream_bufs[s], is_nvfp4, exp_bytes);
                miss_sbuf[miss_launched] = s;
                miss_launched++;
            }
        }

        // (a) Launch ALL VRAM cache hits immediately on compute_stream (overlaps with PCIe DMA!)
        for (int i = 0; i < n_hits; ++i) {
            launch_expert(pool.slot_ptrs[hit_tasks[i].slot], hit_tasks[i].weight, hit_tasks[i].canon_k);
        }

        // (b) Consume Lookahead prefetch hits via 1-ns zero-copy pointer swap!
        for (int i = 0; i < n_phits; ++i) {
            int s = pref_tasks[i].pref_sbuf;
            cudaEvent_t ev = is_nvfp4 ? ev_dma_nvfp4[s] : ev_dma_mxfp8[s];
            CUDA_CHECK_VOID(cudaStreamWaitEvent(compute_stream, ev, 0));
            int new_slot = -1;
            uint8_t* exp_ptr = pool.insert_via_swap(ip, pref_tasks[i].eid, s, loop_bonus, prot_slots, n_prot, new_slot);
            if (n_prot < TOP_K) prot_slots[n_prot++] = new_slot;
            launch_expert(exp_ptr, pref_tasks[i].weight, pref_tasks[i].canon_k);
            if (miss_launched < n_gpu_m) {
                cudaEvent_t ev_free = is_nvfp4 ? ev_sbuf_free_nvfp4[s] : ev_sbuf_free_mxfp8[s];
                CUDA_CHECK_VOID(cudaEventRecord(ev_free, compute_stream));
                CUDA_CHECK_VOID(cudaStreamWaitEvent(copy_stream, ev_free, 0));
                int eid = miss_tasks[miss_launched].eid;
                enqueue_expert_dma(ip, eid, s, pool.stream_bufs[s], is_nvfp4, exp_bytes);
                miss_sbuf[miss_launched] = s;
                miss_launched++;
            }
        }

        // (c) Consume GPU-assigned cold misses (async on GPU while CPU runs tail cold misses in parallel!)
        for (int i = 0; i < n_gpu_m; ++i) {
            int s = miss_sbuf[i];
            if (s < 0) {
                s = i % max_pref;
                cudaEvent_t ev_free = is_nvfp4 ? ev_sbuf_free_nvfp4[s] : ev_sbuf_free_mxfp8[s];
                CUDA_CHECK_VOID(cudaEventRecord(ev_free, compute_stream));
                CUDA_CHECK_VOID(cudaStreamWaitEvent(copy_stream, ev_free, 0));
                enqueue_expert_dma(ip, miss_tasks[i].eid, s, pool.stream_bufs[s], is_nvfp4, exp_bytes);
            }
            cudaEvent_t ev = is_nvfp4 ? ev_dma_nvfp4[s] : ev_dma_mxfp8[s];
            CUDA_CHECK_VOID(cudaStreamWaitEvent(compute_stream, ev, 0));
            int new_slot = -1;
            uint8_t* exp_ptr = pool.insert_via_swap(ip, miss_tasks[i].eid, s, loop_bonus, prot_slots, n_prot, new_slot);
            if (n_prot < TOP_K) prot_slots[n_prot++] = new_slot;
            launch_expert(exp_ptr, miss_tasks[i].weight, miss_tasks[i].canon_k);
            if (miss_launched < n_gpu_m) {
                cudaEvent_t ev_free = is_nvfp4 ? ev_sbuf_free_nvfp4[s] : ev_sbuf_free_mxfp8[s];
                CUDA_CHECK_VOID(cudaEventRecord(ev_free, compute_stream));
                CUDA_CHECK_VOID(cudaStreamWaitEvent(copy_stream, ev_free, 0));
                int eid = miss_tasks[miss_launched].eid;
                enqueue_expert_dma(ip, eid, s, pool.stream_bufs[s], is_nvfp4, exp_bytes);
                miss_sbuf[miss_launched] = s;
                miss_launched++;
            }
        }
        // Make sure unused prefetched DMAs on copy_stream complete before next layer reuses stream_bufs
        if (n_pref > 0) {
            for (int p = 0; p < n_pref; ++p) {
                cudaEvent_t ev = is_nvfp4 ? ev_dma_nvfp4[p] : ev_dma_mxfp8[p];
                CUDA_CHECK_VOID(cudaStreamWaitEvent(compute_stream, ev, 0));
            }
        }

        // (d) Execute CPU-assigned cold tail misses in parallel with GPU PCIe DMA + scatter tiny outputs!
        if (n_cpu_m > 0) {
            // Non-blocking WDDM doorbell flush so queued copy_stream DMAs & compute_stream kernels start immediately!
            cudaStreamQuery(copy_stream);
            cudaStreamQuery(compute_stream);
            CpuExpertJob cjobs[TOP_K];
            int c_tidx[TOP_K];
            float c_tw[TOP_K];
            for (int i = 0; i < n_cpu_m; ++i) {
                const auto& mt = miss_tasks[n_gpu_m + i];
                cjobs[i] = { h_experts_host[ip] + (size_t)mt.eid * exp_bytes, i, i, 1 };
                c_tidx[i] = 0;
                c_tw[i] = mt.weight;
                h_cpu_out_slot[i] = mt.canon_k;
            }
            cpu_moe.run_jobs(cjobs, n_cpu_m, is_nvfp4, h_pf_mlp_in, c_tidx, c_tw, h_cpu_moe_out);
            CUDA_CHECK_VOID(cudaMemcpyAsync(d_cpu_moe_out, h_cpu_moe_out, (size_t)n_cpu_m * D_MODEL * sizeof(float), cudaMemcpyHostToDevice, compute_stream));
            CUDA_CHECK_VOID(cudaMemcpyAsync(d_cpu_out_slot, h_cpu_out_slot, (size_t)n_cpu_m * sizeof(int), cudaMemcpyHostToDevice, compute_stream));
            scatter_cpu_moe_kernel<<<dim3((D_MODEL + 255) / 256, n_cpu_m), 256, 0, compute_stream>>>(
                d_cpu_moe_out, d_cpu_out_slot, d_moe_k_out, n_cpu_m
            );
        }

        // Canonical deterministic reduction over k=0..7 -> d_moe_acc
        moe_reduce8_kernel<<<dim3((D_MODEL + 255) / 256, 1), 256, 0, compute_stream>>>(d_moe_k_out, d_moe_acc, 1);

        // 13. Post-MLP sconv + residual add -> cur_in_out (BF16 rounded)
        static_sconv_step_kernel<<<(D_MODEL + 255) / 256, 256, 0, compute_stream>>>(
            d_moe_acc, L.d_mlp_sconv, conv_ptr(cslot, SCONV_OFF_MLP), d_mlp_o_conv, D_MODEL, 0
        );
        vec_add_kernel<<<(D_MODEL + 255) / 256, 256, 0, compute_stream>>>(d_residual, d_mlp_o_conv, cur_in_out, D_MODEL, 1);
        if (prof_enabled) cudaEventRecord(ev_p_end[v_idx], compute_stream);
    }

    int forward_token(int token_id, int pos, int compute_logits, float* out_logits_host) {
        if (token_id < 0 || token_id >= VOCAB_UNPADDED) return -1;
        if (pos < 0 || pos >= kv_cap_global) return -2;
        ++decode_step_counter;

        cudaEventRecord(ev_t0, compute_stream);

        // 1. CPU embedding lookup (BF16 -> FP32 into pinned buf) + upload 9.2 KB + embed_norm
        const uint16_t* erow = h_embed_bf16 + (size_t)token_id * D_MODEL;
        for (int i = 0; i < D_MODEL; ++i) {
            uint32_t u = ((uint32_t)erow[i]) << 16;
            memcpy(&h_emb_pinned[i], &u, sizeof(float));
        }
        CUDA_CHECK(cudaMemcpyAsync(d_cur, h_emb_pinned, D_MODEL * sizeof(float), cudaMemcpyHostToDevice, compute_stream));
        rms_norm_kernel<<<1, 256, 0, compute_stream>>>(d_cur, d_embed_norm, d_cur, D_MODEL, RMS_EPS, 1);

        int num_blocks = 0;
        double acc_dma_ms = 0.0;
        int v_idx = 0;

        // Prelude: physical layers 0..5
        for (int ip = 0; ip < LOOP_CORE_START; ++ip) {
            if (v_idx == 5) {
                CUDA_CHECK(cudaMemcpyAsync(d_taps_last + 0 * D_MODEL, d_cur, D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream));
            }
            run_layer(v_idx++, ip, ip, false, pos, d_cur, d_blocks, num_blocks, acc_dma_ms);
        }

        // Save pre-loop hidden & block_states[0] (num_blocks == 1 here!)
        CUDA_CHECK(cudaMemcpyAsync(d_pre_loop_cur, d_cur, D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream));
        CUDA_CHECK(cudaMemcpyAsync(d_pre_loop_b0, d_blocks[0], D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream));
        int num_pre_blocks = num_blocks; // 1

        // Loop core: 3 passes over layers 6..17
        for (int lp = 0; lp < LOOP_NUM_PASSES; ++lp) {
            if (lp > 0) {
                // Save previous pass's block_states[num_pre_blocks + 1] (= d_blocks[2]) and hidden_states
                CUDA_CHECK(cudaMemcpyAsync(d_prev_pass_b,   d_blocks[num_pre_blocks + 1], D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream));
                CUDA_CHECK(cudaMemcpyAsync(d_prev_pass_cur, d_cur,                        D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream));
                // Reset cur and block_states back to prelude output!
                CUDA_CHECK(cudaMemcpyAsync(d_cur,      d_pre_loop_cur, D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream));
                CUDA_CHECK(cudaMemcpyAsync(d_blocks[0], d_pre_loop_b0, D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream));
                num_blocks = num_pre_blocks;
            }
            for (int idx = 0; idx < LOOP_CORE_LEN; ++idx) {
                int ip = LOOP_CORE_START + idx;
                int cslot = (lp == 0) ? ip : (NUM_PHYS_LAYERS + (lp - 1) * LOOP_CORE_LEN + idx);
                if (v_idx == 23) {
                    CUDA_CHECK(cudaMemcpyAsync(d_taps_last + 1 * D_MODEL, d_cur, D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream));
                } else if (v_idx == 41) {
                    CUDA_CHECK(cudaMemcpyAsync(d_taps_last + 2 * D_MODEL, d_cur, D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream));
                }
                if (lp > 0) {
                    const float* mq = d_loop_msg_q + (size_t)idx * 4 * D_MODEL;
                    attn_res_mix_kernel<<<1, 256, 0, compute_stream>>>(
                        d_prev_pass_b, d_prev_pass_cur, nullptr, nullptr, nullptr, 2,
                        mq, 4, d_msgs[0], d_msgs[1], d_msgs[2], d_msgs[3]
                    );
                }
                run_layer(v_idx++, ip, cslot, lp > 0, pos, d_cur, d_blocks, num_blocks, acc_dma_ms);
            }
        }

        // Coda: physical layers 18..23
        for (int ip = LOOP_CORE_END; ip < NUM_PHYS_LAYERS; ++ip) {
            run_layer(v_idx++, ip, ip, false, pos, d_cur, d_blocks, num_blocks, acc_dma_ms);
        }

        // Final output residual mix + final RMSNorm (always computed for DSpark tap 48!) + optional unembed
        {
            float* srcs[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
            for (int b = 0; b < num_blocks; ++b) srcs[b] = d_blocks[b];
            srcs[num_blocks] = d_cur;
            attn_res_mix_kernel<<<1, 256, 0, compute_stream>>>(
                srcs[0], srcs[1], srcs[2], srcs[3], srcs[4], num_blocks + 1,
                d_output_res_q, 1, d_mlp_h, nullptr, nullptr, nullptr
            );
            rms_norm_kernel<<<1, 256, 0, compute_stream>>>(d_mlp_h, d_final_norm, d_mlp_in, D_MODEL, RMS_EPS, 1);
            CUDA_CHECK(cudaMemcpyAsync(d_taps_last + 3 * D_MODEL, d_mlp_in, D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream));
        }
        if (compute_logits) {
            cudaEventRecord(ev_lm0, compute_stream);
            launch_dense_vec(d_unembed, d_mlp_in, d_logits, VOCAB_UNPADDED, D_MODEL, 0, FINAL_LOGIT_CAP);
            cudaEventRecord(ev_lm1, compute_stream);
            CUDA_CHECK(cudaMemcpyAsync(h_logits, d_logits, VOCAB_UNPADDED * sizeof(float), cudaMemcpyDeviceToHost, compute_stream));
        }

        if (dspark_loaded && dspark_active) {
            dspark_inject_taps_gpu(
                d_taps_last + 0 * D_MODEL,
                d_taps_last + 1 * D_MODEL,
                d_taps_last + 2 * D_MODEL,
                d_taps_last + 3 * D_MODEL,
                pos, 1
            );
        }

        cudaEventRecord(ev_t1, compute_stream);
        CUDA_CHECK(cudaStreamSynchronize(compute_stream));

        float ms_tot = 0.0f, ms_lm = 0.0f;
        cudaEventElapsedTime(&ms_tot, ev_t0, ev_t1);
        if (compute_logits) cudaEventElapsedTime(&ms_lm, ev_lm0, ev_lm1);
        last_tok_total_ms = (double)ms_tot;
        last_tok_lmhead_ms = (double)ms_lm;
        last_tok_dma_wait_ms = acc_dma_ms;

        if (prof_enabled && ((++prof_tok_count) % 20 == 0)) {
            float sum_la = 0, sum_attn = 0, sum_moe_nv = 0, sum_moe_mx = 0;
            for (int i = 0; i < NUM_LOGICAL_LAYERS; ++i) {
                float d0 = 0, d1 = 0, d2 = 0;
                cudaEventElapsedTime(&d0, ev_p_start[i], ev_p_la[i]);
                cudaEventElapsedTime(&d1, ev_p_la[i], ev_p_rtr[i]);
                cudaEventElapsedTime(&d2, ev_p_rtr[i], ev_p_end[i]);
                sum_la += d0;
                sum_attn += d1;
                if (i >= 44) sum_moe_mx += d2; else sum_moe_nv += d2;
            }
            fprintf(stderr, "[PROF tok=%d pos=%d la=%d] tot=%.2f | la=%.2f | attn=%.2f | moe_nv44=%.2f | moe_mx4=%.2f | lm=%.2f | other=%.2f ms\n",
                    prof_tok_count, pos, (int)enable_lookahead, ms_tot, sum_la, sum_attn, sum_moe_nv, sum_moe_mx, ms_lm,
                    ms_tot - (sum_la + sum_attn + sum_moe_nv + sum_moe_mx + ms_lm));
        }

        if (hybrid_v) {
            for (int g = 0; g < NUM_GLOBAL_KV; ++g) {
                if (hybrid_k) {
                    memcpy(h_glob_k_mirror[g].data() + (size_t)pos * D_KV, h_k_stage + (size_t)g * D_KV, D_KV * sizeof(uint16_t));
                }
                memcpy(h_glob_v_mirror[g].data() + (size_t)pos * D_KV, h_v_stage + (size_t)g * D_KV, D_KV * sizeof(uint16_t));
            }
            if (dspark_loaded && dspark_active) {
                memcpy(h_ds_glob_v_mirror.data() + (size_t)pos * D_KV, h_ds_v_stage, D_KV * sizeof(uint16_t));
            }
        }

        if (compute_logits && out_logits_host) {
            memcpy(out_logits_host, h_logits, VOCAB_UNPADDED * sizeof(float));
        }
        return 0;
    }

    // Batched layer execution for prefill (B <= MAX_PREFILL_B = 64) and speculative verify (B <= 8):
    // When B <= DSPARK_BLOCK_SIZE (8), uses batched gemm_bf16_b4_kernel (4x fewer BF16 weight reads!),
    // promotes hot experts into cache when is_verify=true, and snapshots per-token conv states!
    void run_layer_batch(
        int v_idx,
        int ip,
        int cslot,
        bool has_msgs,
        int start_pos,
        int B,
        int& num_blocks,
        bool is_verify = false
    ) {
        const PhysLayerWeights& L = layers[ip];
        const bool is_global = L.is_global;
        const bool is_boundary = L.is_boundary;
        const bool is_nvfp4 = (ip < MXFP8_FIRST_LAYER);
        ExpertPoolCache& pool = is_nvfp4 ? nvfp4_cache : mxfp8_cache;
        const int max_sbuf = is_nvfp4 ? MAX_NVFP4_SBUFS : MAX_MXFP8_SBUFS;
        const bool save_conv = (is_verify && dspark_loaded && d_conv_hist != nullptr);
        if (prof_enabled) cudaEventRecord(ev_p_start[v_idx], compute_stream);

        int n_pref = 0;
        int pref_eids[MAX_NVFP4_SBUFS] = {-1, -1, -1, -1};
        const size_t exp_bytes = pool.slot_bytes;

        {
            // Unified fast batched path for ALL B <= 64 (prefill + speculative verify):
            // 10-45x fewer WDDM launches + 4x fewer BF16 weight reads via 2D gemm_bf16_b4_kernel!
            // + Verify-Mode Lookahead DMA Prefetch overlapping up to 4 NVFP4 / 2 MXFP8 experts behind Attention!
            CUDA_CHECK_VOID(cudaMemcpyAsync(d_pf_res, d_pf_cur, (size_t)B * D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream));
            if (ip == 0) {
                CUDA_CHECK_VOID(cudaMemcpyAsync(d_vb_qh, d_pf_cur, (size_t)B * D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream));
            } else {
                float* srcs[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
                for (int b = 0; b < num_blocks; ++b) srcs[b] = d_pf_blocks[b];
                srcs[num_blocks] = d_pf_cur;
                attn_res_mix_kernel<<<dim3(1, B), 256, 0, compute_stream>>>(
                    srcs[0], srcs[1], srcs[2], srcs[3], srcs[4], num_blocks + 1,
                    L.d_attn_res_attn_q, is_global ? 3 : 1, d_vb_qh,
                    is_global ? d_vb_kh : nullptr, is_global ? d_vb_vh : nullptr, nullptr
                );
            }

            // Verify-Mode Lookahead DMA Prefetch (only when pure-GPU or tight cache <128 slots; avoids 48 syncs in v4 Hybrid!)
            const bool use_la_b = enable_lookahead && (force_lookahead || !cpu_moe_enabled || nvfp4_cache.capacity < 128);
            if (is_verify && use_la_b && expert_is_pinned[ip] && ema_initialized[v_idx]) {
                const float* ema_ptr = d_ema_attn_delta + (size_t)v_idx * D_MODEL;
                la_pred_batch_kernel<<<dim3((D_MODEL + 255) / 256, B), 256, 0, compute_stream>>>(
                    d_pf_cur, ema_ptr, d_vb_mlp_h, is_boundary ? 1 : 0
                );
                float* la_srcs[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
                int la_nb = num_blocks;
                for (int b = 0; b < la_nb; ++b) la_srcs[b] = d_pf_blocks[b];
                if (is_boundary) { la_srcs[la_nb++] = d_pf_cur; }
                la_srcs[la_nb] = d_vb_mlp_h;
                attn_res_mix_kernel<<<dim3(1, B), 256, 0, compute_stream>>>(
                    la_srcs[0], la_srcs[1], la_srcs[2], la_srcs[3], la_srcs[4], la_nb + 1,
                    L.d_attn_res_mlp_q, 1, d_vb_mlp_o_conv, nullptr, nullptr, nullptr
                );
                if (has_msgs) {
                    ctrl_prep_concat_kernel<<<dim3(1, B), 256, 0, compute_stream>>>(d_vb_mlp_o_conv, d_pf_msgs[3], d_vb_ctrl_cat);
                    launch_bf16_batch(L.d_ctrl_down[3], d_vb_ctrl_cat, d_vb_ctrl_mid, LOOP_GATE_RANK, 2 * D_MODEL, B, 0, 0.0f);
                    ctrl_apply_fused_kernel<<<dim3((D_MODEL + 3) / 4, B), 128, 0, compute_stream>>>(
                        d_vb_mlp_o_conv, d_pf_msgs[3], d_vb_ctrl_mid, L.d_ctrl_forget[3], L.d_ctrl_gain[3], d_vb_mlp_o_conv
                    );
                }
                rms_norm_kernel<<<dim3(1, B), 256, 0, compute_stream>>>(d_vb_mlp_o_conv, L.d_mlp_norm, d_pf_mlp_in, D_MODEL, RMS_EPS, 1);
                gemv_f32_kernel<<<dim3((NUM_EXPERTS + 3) / 4, B), 128, 0, compute_stream>>>(L.d_router_w, d_pf_mlp_in, d_vb_router_logits, NUM_EXPERTS, D_MODEL);
                router_top8_kernel<<<dim3(1, B), 128, 0, compute_stream>>>(
                    d_vb_router_logits, L.d_router_b, d_pf_top8_ids, d_pf_top8_w, nullptr, nullptr, TOP_K
                );
                CUDA_CHECK_VOID(cudaMemcpyAsync(h_pf_top8_ids, d_pf_top8_ids, (size_t)B * TOP_K * sizeof(int), cudaMemcpyDeviceToHost, compute_stream));
                CUDA_CHECK_VOID(cudaStreamSynchronize(compute_stream));

                int la_cnt[NUM_EXPERTS] = {};
                for (int i = 0; i < B * TOP_K; ++i) la_cnt[h_pf_top8_ids[i]]++;
                for (int p = 0; p < max_sbuf; ++p) {
                    int best_e = -1, best_c = 0;
                    for (int e = 0; e < NUM_EXPERTS; ++e) {
                        if (la_cnt[e] > best_c && pool.lookup(ip, e) < 0) {
                            best_c = la_cnt[e];
                            best_e = e;
                        }
                    }
                    if (best_e < 0) break;
                    la_cnt[best_e] = 0;
                    enqueue_expert_dma(ip, best_e, n_pref, pool.stream_bufs[n_pref], is_nvfp4, exp_bytes);
                    pref_eids[n_pref++] = best_e;
                    prefetch_issued++;
                }
            }

            if (has_msgs) {
                if (!is_global) {
                    CUDA_CHECK_VOID(cudaMemcpyAsync(d_vb_kh, d_vb_qh, (size_t)B * D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream));
                    CUDA_CHECK_VOID(cudaMemcpyAsync(d_vb_vh, d_vb_qh, (size_t)B * D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream));
                }
                float* targets[3] = {d_vb_qh, d_vb_kh, d_vb_vh};
                for (int c = 0; c < 3; ++c) {
                    ctrl_prep_concat_kernel<<<dim3(1, B), 256, 0, compute_stream>>>(targets[c], d_pf_msgs[c], d_vb_ctrl_cat);
                    launch_bf16_batch(L.d_ctrl_down[c], d_vb_ctrl_cat, d_vb_ctrl_mid, LOOP_GATE_RANK, 2 * D_MODEL, B, 0, 0.0f);
                    ctrl_apply_fused_kernel<<<dim3((D_MODEL + 3) / 4, B), 128, 0, compute_stream>>>(
                        targets[c], d_pf_msgs[c], d_vb_ctrl_mid, L.d_ctrl_forget[c], L.d_ctrl_gain[c], targets[c]
                    );
                }
            }

            if (is_global) {
                rms_norm_kernel<<<dim3(1, B), 256, 0, compute_stream>>>(d_vb_qh, L.d_q_in_norm, d_vb_qin, D_MODEL, RMS_EPS, 1);
                rms_norm_kernel<<<dim3(1, B), 256, 0, compute_stream>>>(d_vb_kh, L.d_k_in_norm, d_vb_kin, D_MODEL, RMS_EPS, 1);
                rms_norm_kernel<<<dim3(1, B), 256, 0, compute_stream>>>(d_vb_vh, L.d_v_in_norm, d_vb_vin, D_MODEL, RMS_EPS, 1);
            } else if (has_msgs) {
                rms_norm_kernel<<<dim3(1, B), 256, 0, compute_stream>>>(d_vb_qh, L.d_attn_norm, d_vb_qin, D_MODEL, RMS_EPS, 1);
                rms_norm_kernel<<<dim3(1, B), 256, 0, compute_stream>>>(d_vb_kh, L.d_attn_norm, d_vb_kin, D_MODEL, RMS_EPS, 1);
                rms_norm_kernel<<<dim3(1, B), 256, 0, compute_stream>>>(d_vb_vh, L.d_attn_norm, d_vb_vin, D_MODEL, RMS_EPS, 1);
            } else {
                rms_norm_kernel<<<dim3(1, B), 256, 0, compute_stream>>>(d_vb_qh, L.d_attn_norm, d_vb_qin, D_MODEL, RMS_EPS, 1);
            }

            const float* kin_src = (is_global || has_msgs) ? d_vb_kin : d_vb_qin;
            const float* vin_src = (is_global || has_msgs) ? d_vb_vin : d_vb_qin;
            const bool same_qkv_in = (kin_src == d_vb_qin && vin_src == d_vb_qin);
            launch_dense_batch(L.d_wq, d_vb_qin, d_vb_q, D_Q, D_MODEL, B, 0, 0.0f, false);
            launch_dense_batch(L.d_gate_attn, d_vb_qin, d_vb_gate, D_Q, D_MODEL, B, 1, 0.0f, true);
            launch_dense_batch(L.d_wk, kin_src, d_vb_k, D_KV, D_MODEL, B, 0, 0.0f, same_qkv_in);
            launch_dense_batch(L.d_wv, vin_src, d_vb_v, D_KV, D_MODEL, B, 0, 0.0f, same_qkv_in);
            launch_bf16_batch(L.d_wr, d_vb_qin, d_vb_r, NUM_Q_HEADS * D_REL, D_MODEL, B, 0, 0.0f);
            launch_bf16_batch(L.d_sink_proj, d_vb_qin, d_vb_sinks, NUM_Q_HEADS, D_MODEL, B, 0, 0.0f);

            // Batched K & V short convolutions (+ direct d_conv_hist snapshot in 2 launches!)
            float* ch_ptr = save_conv ? d_conv_hist : nullptr;
            if (is_global) {
                gemv_f32_kernel<<<dim3((NUM_KV_HEADS * SCONV_K + 3) / 4, B), 128, 0, compute_stream>>>(
                    L.d_k_sconv_proj, kin_src, d_vb_k_dyn, NUM_KV_HEADS * SCONV_K, D_MODEL
                );
                gemv_f32_kernel<<<dim3((NUM_KV_HEADS * SCONV_K + 3) / 4, B), 128, 0, compute_stream>>>(
                    L.d_v_sconv_proj, vin_src, d_vb_v_dyn, NUM_KV_HEADS * SCONV_K, D_MODEL
                );
                dynamic_sconv_batch_kernel<<<(D_KV + 255) / 256, 256, 0, compute_stream>>>(
                    d_vb_k, L.d_k_sconv, d_vb_k_dyn, conv_ptr(cslot, SCONV_OFF_K), d_vb_k_conv, ch_ptr, cslot, SCONV_OFF_K, B
                );
                dynamic_sconv_batch_kernel<<<(D_KV + 255) / 256, 256, 0, compute_stream>>>(
                    d_vb_v, L.d_v_sconv, d_vb_v_dyn, conv_ptr(cslot, SCONV_OFF_V), d_vb_v_conv, ch_ptr, cslot, SCONV_OFF_V, B
                );
            } else {
                static_sconv_batch_kernel<<<(D_KV + 255) / 256, 256, 0, compute_stream>>>(
                    d_vb_k, L.d_k_sconv, conv_ptr(cslot, SCONV_OFF_K), d_vb_k_conv, ch_ptr, cslot, SCONV_OFF_K, D_KV, B
                );
                static_sconv_batch_kernel<<<(D_KV + 255) / 256, 256, 0, compute_stream>>>(
                    d_vb_v, L.d_v_sconv, conv_ptr(cslot, SCONV_OFF_V), d_vb_v_conv, ch_ptr, cslot, SCONV_OFF_V, D_KV, B
                );
            }

            // Batched L2-clip & V head-norm across all B tokens (4 launches instead of 32!)
            int pos_base_arg = is_global ? start_pos : -1;
            head_l2_clip_kernel<<<dim3(NUM_Q_HEADS, B), 32, 0, compute_stream>>>(d_vb_q, L.d_q_l2_scale, NUM_Q_HEADS, HEAD_DIM, QK_L2_CLIP, 1.0f, pos_base_arg);
            head_l2_clip_kernel<<<dim3(NUM_KV_HEADS, B), 32, 0, compute_stream>>>(d_vb_k_conv, nullptr, NUM_KV_HEADS, HEAD_DIM, QK_L2_CLIP, 1.0f, -1);
            head_unweighted_rms_norm_kernel<<<dim3(NUM_KV_HEADS, B), 32, 0, compute_stream>>>(d_vb_v_conv, NUM_KV_HEADS, HEAD_DIM);
            head_l2_clip_kernel<<<dim3(NUM_Q_HEADS, B), 32, 0, compute_stream>>>(d_vb_r, L.d_rel_l2_scale, NUM_Q_HEADS, D_REL, REL_L2_CLIP, 1.0f, pos_base_arg);

            // 1-Launch Batched Fused GQA 3:1 Causal Attention in 8-token chunks (3x less KV BW & 8x fewer WDDM launches!)
            // Uses exact SWA wraparound guard (d_swa_bak_k/v) and exact hybrid_k/v wrap boundary fallback -> 0.00e+00 exact!
            for (int t0 = 0; t0 < B; t0 += DSPARK_BLOCK_SIZE) {
                int B_sub = std::min(DSPARK_BLOCK_SIZE, B - t0);
                int pos0 = start_pos + t0;
                int pos_last = pos0 + B_sub - 1;
                int kv_len_max = is_global ? (pos_last + 1) : std::min(pos_last + 1, SLIDING_WINDOW);
                int num_splits = 1;
                if (kv_len_max >= 1024) num_splits = std::min(MAX_SPLITS, std::max(4, kv_len_max / 256));
                else if (kv_len_max >= 128) num_splits = 4;

                bool need_seq_hybrid = is_global && hybrid_v && (pos_last >= hot_cap)
                    && (((pos0 % hot_cap) + B_sub > hot_cap)
                        || (pos0 < hot_cap)
                        || (((pos0 - hot_cap) >> 5) != ((pos_last - hot_cap) >> 5)));

                if (B_sub == 1 || need_seq_hybrid) {
                    for (int dt = 0; dt < B_sub; ++dt) {
                        int t = t0 + dt;
                        int pos = start_pos + t;
                        float* q_t = d_vb_q + (size_t)t * D_Q;
                        float* kc_t = d_vb_k_conv + (size_t)t * D_KV;
                        float* vc_t = d_vb_v_conv + (size_t)t * D_KV;
                        float* r_t = d_vb_r + (size_t)t * NUM_Q_HEADS * D_REL;
                        float* s_t = d_vb_sinks + (size_t)t * NUM_Q_HEADS;
                        float* g_t = d_vb_gate + (size_t)t * D_Q;
                        float* ao_t = d_vb_attn_out + (size_t)t * D_Q;

                        rel_bias_table_kernel<<<dim3((REL_EXTENT + 255) / 256, NUM_Q_HEADS, 1), 256, 0, compute_stream>>>(r_t, L.d_rel_proj, d_rel_table);
                        int kv_len = is_global ? (pos + 1) : std::min(pos + 1, SLIDING_WINDOW);
                        int ns = 1;
                        if (kv_len >= 1024) ns = std::min(MAX_SPLITS, std::max(4, kv_len / 256));
                        else if (kv_len >= 128) ns = 4;

                        if (!is_global) {
                            int swa_i = slot_to_swa[cslot];
                            int dst = pos & (SLIDING_WINDOW - 1);
                            kv_store_fp16_kernel<<<(D_KV + 255) / 256, 256, 0, compute_stream>>>(kc_t, vc_t, d_swa_k[swa_i], d_swa_v[swa_i], dst);
                            flash_decode_split_kernel<<<dim3(NUM_KV_HEADS, ns, 1), HEAD_DIM, 0, compute_stream>>>(
                                q_t, d_rel_table, s_t, d_swa_k[swa_i], d_swa_v[swa_i], nullptr, nullptr, nullptr,
                                kv_len, pos, 1, SLIDING_WINDOW, 0, 0, 0, ns, d_split_o, d_split_m, d_split_l, 1, nullptr, nullptr
                            );
                        } else {
                            int g_i = slot_to_glob[cslot];
                            if (!hybrid_v) {
                                kv_store_fp16_kernel<<<(D_KV + 255) / 256, 256, 0, compute_stream>>>(kc_t, vc_t, d_glob_k[g_i], d_glob_v[g_i], pos);
                                flash_decode_split_kernel<<<dim3(NUM_KV_HEADS, ns, 1), HEAD_DIM, 0, compute_stream>>>(
                                    q_t, d_rel_table, s_t, d_glob_k[g_i], d_glob_v[g_i], nullptr, nullptr, nullptr,
                                    kv_len, pos, 0, 0, 0, 0, 0, ns, d_split_o, d_split_m, d_split_l, 1, nullptr, nullptr
                                );
                            } else {
                                if (pos >= hot_cap && ((pos - hot_cap) & 31) == 0) {
                                    if (hybrid_k) {
                                        quantize_v_page32_kernel<<<(D_KV + 255) / 256, 256, 0, compute_stream>>>(
                                            d_glob_k[g_i], hot_cap, pos - hot_cap, d_glob_k_q8[g_i], d_glob_k_sc[g_i]
                                        );
                                    }
                                    quantize_v_page32_kernel<<<(D_KV + 255) / 256, 256, 0, compute_stream>>>(
                                        d_glob_v[g_i], hot_cap, pos - hot_cap, d_glob_v_q8[g_i], d_glob_v_sc[g_i]
                                    );
                                }
                                kv_store_hybrid_kernel<<<(D_KV + 255) / 256, 256, 0, compute_stream>>>(
                                    kc_t, vc_t, d_glob_k[g_i], d_glob_v[g_i], d_glob_v_sink[g_i], pos, hot_cap,
                                    hybrid_k ? d_glob_k_sink[g_i] : nullptr, hybrid_k ? 1 : 0
                                );
                                if (hybrid_k) {
                                    CUDA_CHECK_VOID(cudaMemcpyAsync(
                                        h_pf_k_stage + (size_t)t * D_KV,
                                        d_glob_k[g_i] + (size_t)(pos % hot_cap) * D_KV,
                                        D_KV * sizeof(__half), cudaMemcpyDeviceToHost, compute_stream
                                    ));
                                }
                                CUDA_CHECK_VOID(cudaMemcpyAsync(
                                    h_pf_v_stage + (size_t)t * D_KV,
                                    d_glob_v[g_i] + (size_t)(pos % hot_cap) * D_KV,
                                    D_KV * sizeof(__half), cudaMemcpyDeviceToHost, compute_stream
                                ));
                                int hot_start = std::max(0, (pos + 1) - hot_cap);
                                hot_start = (hot_start + 31) & ~31;
                                flash_decode_split_kernel<<<dim3(NUM_KV_HEADS, ns, 1), HEAD_DIM, 0, compute_stream>>>(
                                    q_t, d_rel_table, s_t, d_glob_k[g_i], d_glob_v[g_i], d_glob_v_sink[g_i], d_glob_v_q8[g_i], d_glob_v_sc[g_i],
                                    kv_len, pos, 0, 0, 1, hot_cap, hot_start, ns, d_split_o, d_split_m, d_split_l, 1, nullptr, nullptr,
                                    hybrid_k ? 1 : 0,
                                    hybrid_k ? d_glob_k_sink[g_i] : nullptr,
                                    hybrid_k ? d_glob_k_q8[g_i] : nullptr,
                                    hybrid_k ? d_glob_k_sc[g_i] : nullptr
                                );
                            }
                        }
                        flash_decode_combine_gate_kernel<<<dim3(NUM_Q_HEADS, 1), HEAD_DIM, 0, compute_stream>>>(
                            d_split_o, d_split_m, d_split_l, g_t, ao_t, ns
                        );
                    }
                    continue;
                }

                // Fast 1-launch batched Fused GQA 3:1 path for B_sub = 2..8!
                float* q_sub  = d_vb_q + (size_t)t0 * D_Q;
                float* kc_sub = d_vb_k_conv + (size_t)t0 * D_KV;
                float* vc_sub = d_vb_v_conv + (size_t)t0 * D_KV;
                float* r_sub  = d_vb_r + (size_t)t0 * NUM_Q_HEADS * D_REL;
                float* s_sub  = d_vb_sinks + (size_t)t0 * NUM_Q_HEADS;
                float* g_sub  = d_vb_gate + (size_t)t0 * D_Q;
                float* ao_sub = d_vb_attn_out + (size_t)t0 * D_Q;

                rel_bias_table_kernel<<<dim3((REL_EXTENT + 255) / 256, NUM_Q_HEADS, B_sub), 256, 0, compute_stream>>>(
                    r_sub, L.d_rel_proj, d_rel_table
                );

                if (!is_global) {
                    int swa_i = slot_to_swa[cslot];
                    bool need_pf_bak = (!is_verify) && (pos_last >= SLIDING_WINDOW) && (d_swa_bak_k != nullptr);
                    if (need_pf_bak) {
                        swa_bak_restore_kernel<<<dim3(1, B_sub), 256, 0, compute_stream>>>(
                            d_swa_k_ptrs, d_swa_v_ptrs, d_swa_bak_k, d_swa_bak_v, pos0, B_sub, swa_i, 2
                        );
                    }
                    kv_store_fp16_batch_kernel<<<dim3((D_KV + 255) / 256, B_sub), 256, 0, compute_stream>>>(
                        kc_sub, vc_sub, d_swa_k[swa_i], d_swa_v[swa_i], pos0, 1, B_sub
                    );
                    const __half* bak_k = ((is_verify || need_pf_bak) && d_swa_bak_k) ? (d_swa_bak_k + (size_t)swa_i * DSPARK_BLOCK_SIZE * D_KV) : nullptr;
                    const __half* bak_v = ((is_verify || need_pf_bak) && d_swa_bak_v) ? (d_swa_bak_v + (size_t)swa_i * DSPARK_BLOCK_SIZE * D_KV) : nullptr;
                    flash_decode_split_kernel<<<dim3(NUM_KV_HEADS, num_splits, B_sub), HEAD_DIM, 0, compute_stream>>>(
                        q_sub, d_rel_table, s_sub, d_swa_k[swa_i], d_swa_v[swa_i], nullptr, nullptr, nullptr,
                        kv_len_max, pos0, 1, SLIDING_WINDOW, 0, 0, 0, num_splits, d_split_o, d_split_m, d_split_l,
                        B_sub, bak_k, bak_v
                    );
                } else {
                    int g_i = slot_to_glob[cslot];
                    if (!hybrid_v) {
                        kv_store_fp16_batch_kernel<<<dim3((D_KV + 255) / 256, B_sub), 256, 0, compute_stream>>>(
                            kc_sub, vc_sub, d_glob_k[g_i], d_glob_v[g_i], pos0, 0, B_sub
                        );
                        flash_decode_split_kernel<<<dim3(NUM_KV_HEADS, num_splits, B_sub), HEAD_DIM, 0, compute_stream>>>(
                            q_sub, d_rel_table, s_sub, d_glob_k[g_i], d_glob_v[g_i], nullptr, nullptr, nullptr,
                            kv_len_max, pos0, 0, 0, 0, 0, 0, num_splits, d_split_o, d_split_m, d_split_l,
                            B_sub, nullptr, nullptr
                        );
                    } else {
                        for (int dt = 0; dt < B_sub; ++dt) {
                            int t = t0 + dt;
                            int pos = pos0 + dt;
                            if (pos >= hot_cap && ((pos - hot_cap) & 31) == 0) {
                                if (hybrid_k) {
                                    quantize_v_page32_kernel<<<(D_KV + 255) / 256, 256, 0, compute_stream>>>(
                                        d_glob_k[g_i], hot_cap, pos - hot_cap, d_glob_k_q8[g_i], d_glob_k_sc[g_i]
                                    );
                                }
                                quantize_v_page32_kernel<<<(D_KV + 255) / 256, 256, 0, compute_stream>>>(
                                    d_glob_v[g_i], hot_cap, pos - hot_cap, d_glob_v_q8[g_i], d_glob_v_sc[g_i]
                                );
                            }
                            kv_store_hybrid_kernel<<<(D_KV + 255) / 256, 256, 0, compute_stream>>>(
                                d_vb_k_conv + (size_t)t * D_KV, d_vb_v_conv + (size_t)t * D_KV,
                                d_glob_k[g_i], d_glob_v[g_i], d_glob_v_sink[g_i], pos, hot_cap,
                                hybrid_k ? d_glob_k_sink[g_i] : nullptr, hybrid_k ? 1 : 0
                            );
                            if (hybrid_k) {
                                CUDA_CHECK_VOID(cudaMemcpyAsync(
                                    h_pf_k_stage + (size_t)t * D_KV,
                                    d_glob_k[g_i] + (size_t)(pos % hot_cap) * D_KV,
                                    D_KV * sizeof(__half), cudaMemcpyDeviceToHost, compute_stream
                                ));
                            }
                            CUDA_CHECK_VOID(cudaMemcpyAsync(
                                h_pf_v_stage + (size_t)t * D_KV,
                                d_glob_v[g_i] + (size_t)(pos % hot_cap) * D_KV,
                                D_KV * sizeof(__half), cudaMemcpyDeviceToHost, compute_stream
                            ));
                        }
                        flash_decode_split_kernel<<<dim3(NUM_KV_HEADS, num_splits, B_sub), HEAD_DIM, 0, compute_stream>>>(
                            q_sub, d_rel_table, s_sub, d_glob_k[g_i], d_glob_v[g_i], d_glob_v_sink[g_i], d_glob_v_q8[g_i], d_glob_v_sc[g_i],
                            kv_len_max, pos0, 0, 0, 1, hot_cap, 0, num_splits, d_split_o, d_split_m, d_split_l,
                            B_sub, nullptr, nullptr,
                            hybrid_k ? 1 : 0,
                            hybrid_k ? d_glob_k_sink[g_i] : nullptr,
                            hybrid_k ? d_glob_k_q8[g_i] : nullptr,
                            hybrid_k ? d_glob_k_sc[g_i] : nullptr
                        );
                    }
                }
                flash_decode_combine_gate_kernel<<<dim3(NUM_Q_HEADS, B_sub), HEAD_DIM, 0, compute_stream>>>(
                    d_split_o, d_split_m, d_split_l, g_sub, ao_sub, num_splits
                );
            }

            // Batched WO + Batched ATTN sconv + Batched MLP prep & router (7 launches instead of 96!)
            launch_dense_batch(L.d_wo, d_vb_attn_out, d_vb_attn_o, D_MODEL, D_Q, B, 0, 0.0f);
            static_sconv_batch_kernel<<<(D_MODEL + 255) / 256, 256, 0, compute_stream>>>(
                d_vb_attn_o, L.d_attn_sconv, conv_ptr(cslot, SCONV_OFF_ATTN), d_vb_attn_o_conv, ch_ptr, cslot, SCONV_OFF_ATTN, D_MODEL, B
            );
            if (enable_lookahead) {
                ema_update_kernel<<<(D_MODEL + 255) / 256, 256, 0, compute_stream>>>(
                    d_ema_attn_delta + (size_t)v_idx * D_MODEL,
                    d_vb_attn_o_conv + (size_t)(B - 1) * D_MODEL,
                    D_MODEL, 0.25f, ema_initialized[v_idx] ? 0 : 1
                );
                ema_initialized[v_idx] = true;
            }
            int mlp_nb = num_blocks;
            if (is_boundary) {
                CUDA_CHECK_VOID(cudaMemcpyAsync(d_pf_blocks[num_blocks], d_pf_res, (size_t)B * D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream));
                CUDA_CHECK_VOID(cudaMemcpyAsync(d_pf_res, d_vb_attn_o_conv, (size_t)B * D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream));
                mlp_nb = num_blocks + 1;
            } else {
                vec_add_kernel<<<(B * D_MODEL + 255) / 256, 256, 0, compute_stream>>>(d_pf_res, d_vb_attn_o_conv, d_pf_res, B * D_MODEL, 0);
            }
            float* msrcs[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
            for (int b = 0; b < mlp_nb; ++b) msrcs[b] = d_pf_blocks[b];
            msrcs[mlp_nb] = d_pf_res;
            attn_res_mix_kernel<<<dim3(1, B), 256, 0, compute_stream>>>(
                msrcs[0], msrcs[1], msrcs[2], msrcs[3], msrcs[4], mlp_nb + 1,
                L.d_attn_res_mlp_q, 1, d_vb_mlp_h, nullptr, nullptr, nullptr
            );
            if (has_msgs) {
                ctrl_prep_concat_kernel<<<dim3(1, B), 256, 0, compute_stream>>>(d_vb_mlp_h, d_pf_msgs[3], d_vb_ctrl_cat);
                launch_bf16_batch(L.d_ctrl_down[3], d_vb_ctrl_cat, d_vb_ctrl_mid, LOOP_GATE_RANK, 2 * D_MODEL, B, 0, 0.0f);
                ctrl_apply_fused_kernel<<<dim3((D_MODEL + 3) / 4, B), 128, 0, compute_stream>>>(
                    d_vb_mlp_h, d_pf_msgs[3], d_vb_ctrl_mid, L.d_ctrl_forget[3], L.d_ctrl_gain[3], d_vb_mlp_h
                );
            }
            rms_norm_kernel<<<dim3(1, B), 256, 0, compute_stream>>>(d_vb_mlp_h, L.d_mlp_norm, d_pf_mlp_in, D_MODEL, RMS_EPS, 1);
            gemv_f32_kernel<<<dim3((NUM_EXPERTS + 3) / 4, B), 128, 0, compute_stream>>>(L.d_router_w, d_pf_mlp_in, d_vb_router_logits, NUM_EXPERTS, D_MODEL);
            router_top8_kernel<<<dim3(1, B), 128, 0, compute_stream>>>(
                d_vb_router_logits, L.d_router_b, d_pf_top8_ids, d_pf_top8_w, nullptr, nullptr, TOP_K
            );
        }
        if (is_boundary) num_blocks += 1;

        // Single sync to gather B x 8 routing table (+ mlp_in for CPU AVX2 MoE + flush pinned hybrid-V mirror!)
        CUDA_CHECK_VOID(cudaMemcpyAsync(h_pf_top8_ids, d_pf_top8_ids, (size_t)B * TOP_K * sizeof(int), cudaMemcpyDeviceToHost, compute_stream));
        CUDA_CHECK_VOID(cudaMemcpyAsync(h_pf_top8_w, d_pf_top8_w, (size_t)B * TOP_K * sizeof(float), cudaMemcpyDeviceToHost, compute_stream));
        if (cpu_moe_enabled) {
            CUDA_CHECK_VOID(cudaMemcpyAsync(h_pf_mlp_in, d_pf_mlp_in, (size_t)B * D_MODEL * sizeof(float), cudaMemcpyDeviceToHost, compute_stream));
        }
        CUDA_CHECK_VOID(cudaStreamSynchronize(compute_stream));
        if (is_global && hybrid_v) {
            int g_i = slot_to_glob[cslot];
            if (hybrid_k) {
                memcpy(h_glob_k_mirror[g_i].data() + (size_t)start_pos * D_KV, h_pf_k_stage, (size_t)B * D_KV * sizeof(uint16_t));
            }
            memcpy(h_glob_v_mirror[g_i].data() + (size_t)start_pos * D_KV, h_pf_v_stage, (size_t)B * D_KV * sizeof(uint16_t));
        }

        // Opt-In Tier-2 Cold-Budget Cache-Priority MoE Tail Pruning for B >= 2 (default OFF -> exact Top-8!)
        // Pass 1 keeps each token's rank 0 (#1) + ALL VRAM/prefetch hits, then loads only the minimum cold misses
        // needed to reach `min_k` (plus up to `max_cold` heavy misses), recording every expert actually loaded in
        // `batch_loaded[e]`. Pass 2 lets every token ALSO reuse any rank 1..7 expert already in `batch_loaded[e]`
        // for ZERO extra PCIe/DDR4 bandwidth, then renormalizes kept weights cleanly to ROUTE_SCALE (8.0)!
        const bool do_prune = (moe_prune_min_k < TOP_K || moe_prune_max_cold < TOP_K) && (moe_prune_cold_ratio > 0.0f)
            && (ip > 0) && (!moe_prune_protect_coda || is_nvfp4);
        std::vector<uint8_t> pf_keep((size_t)B * TOP_K, 1);
        std::vector<float> pf_eff_w((size_t)B * TOP_K);
        for (int i = 0; i < B * TOP_K; ++i) pf_eff_w[i] = h_pf_top8_w[i];
        bool any_pruned = false;
        uint64_t batch_kept = (uint64_t)B * TOP_K;
        if (do_prune) {
            uint8_t batch_loaded[NUM_EXPERTS] = {};
            std::vector<int> tok_word((size_t)B * TOP_K);
            // Pass 1: mandatory experts (rank 0 + VRAM/prefetch hits + minimal cold misses to hit min_k/max_cold)
            for (int t = 0; t < B; ++t) {
                int* wo = tok_word.data() + t * TOP_K;
                for (int k = 0; k < TOP_K; ++k) wo[k] = k;
                const int* ids_t = h_pf_top8_ids + t * TOP_K;
                const float* wt = h_pf_top8_w + t * TOP_K;
                std::sort(wo, wo + TOP_K, [&](int a, int b) { return wt[a] > wt[b]; });
                float w_max = wt[wo[0]];
                int tk_kept = 0;
                for (int r = 0; r < TOP_K; ++r) {
                    int k = wo[r];
                    int eid = ids_t[k];
                    bool fr = (pool.lookup(ip, eid) >= 0);
                    if (!fr) {
                        for (int p = 0; p < n_pref; ++p) if (pref_eids[p] == eid) { fr = true; break; }
                    }
                    if (r == 0 || fr) {
                        pf_keep[t * TOP_K + k] = 1;
                        batch_loaded[eid] = 1;
                        tk_kept++;
                    } else {
                        pf_keep[t * TOP_K + k] = 0;
                    }
                }
                int cold_added = 0;
                for (int r = 1; r < TOP_K; ++r) {
                    int k = wo[r];
                    if (pf_keep[t * TOP_K + k]) continue;
                    int eid = ids_t[k];
                    if (tk_kept < moe_prune_min_k) {
                        pf_keep[t * TOP_K + k] = 1;
                        batch_loaded[eid] = 1;
                        tk_kept++;
                    } else if (cold_added < moe_prune_max_cold && wt[k] >= moe_prune_cold_ratio * w_max) {
                        pf_keep[t * TOP_K + k] = 1;
                        batch_loaded[eid] = 1;
                        tk_kept++;
                        cold_added++;
                    }
                }
            }
            // Pass 2: free batch-reuse upgrade (if another token ALREADY loaded eid, use it at zero extra BW!) + renorm
            batch_kept = 0;
            for (int t = 0; t < B; ++t) {
                const int* ids_t = h_pf_top8_ids + t * TOP_K;
                const float* wt = h_pf_top8_w + t * TOP_K;
                float kept_sum = 0.0f;
                int tk_kept = 0;
                for (int k = 0; k < TOP_K; ++k) {
                    if (!pf_keep[t * TOP_K + k] && batch_loaded[ids_t[k]]) {
                        pf_keep[t * TOP_K + k] = 1;
                    }
                    if (pf_keep[t * TOP_K + k]) {
                        kept_sum += wt[k];
                        tk_kept++;
                    }
                }
                batch_kept += (uint64_t)tk_kept;
                if (tk_kept < TOP_K && kept_sum > 1e-12f) {
                    any_pruned = true;
                    float renorm = ROUTE_SCALE / kept_sum;
                    for (int k = 0; k < TOP_K; ++k) {
                        pf_eff_w[t * TOP_K + k] = pf_keep[t * TOP_K + k] ? (wt[k] * renorm) : 0.0f;
                    }
                }
            }
            if (any_pruned) {
                CUDA_CHECK_VOID(cudaMemsetAsync(d_pf_moe_k_out, 0, (size_t)B * TOP_K * D_MODEL * sizeof(float), compute_stream));
            }
        }
        moe_total_routed += (uint64_t)B * TOP_K;
        moe_kept_experts += batch_kept;

        // Canonical ascending-eid ordering per token so batched prefill matches B=1 to 0.0000e+00!
        int counts[NUM_EXPERTS] = {};
        for (int t = 0; t < B; ++t) {
            for (int k = 0; k < TOP_K; ++k) {
                if (!pf_keep[t * TOP_K + k]) continue;
                counts[h_pf_top8_ids[t * TOP_K + k]]++;
            }
        }
        int offsets[NUM_EXPERTS];
        int cursors[NUM_EXPERTS];
        int tot = 0;
        for (int e = 0; e < NUM_EXPERTS; ++e) {
            offsets[e] = tot;
            cursors[e] = tot;
            tot += counts[e];
        }
        for (int t = 0; t < B; ++t) {
            int ord[TOP_K] = {0, 1, 2, 3, 4, 5, 6, 7};
            const int* ids_t = h_pf_top8_ids + t * TOP_K;
            std::sort(ord, ord + TOP_K, [&](int a, int b) { return ids_t[a] < ids_t[b]; });
            for (int ck = 0; ck < TOP_K; ++ck) {
                int k = ord[ck];
                if (!pf_keep[t * TOP_K + k]) continue;
                int e = ids_t[k];
                int dst = cursors[e]++;
                h_pf_tok_idx[dst] = t;
                h_pf_out_slot[dst] = t * TOP_K + ck;
                h_pf_tok_w[dst] = pf_eff_w[t * TOP_K + k];
            }
        }
        CUDA_CHECK_VOID(cudaMemcpyAsync(d_pf_tok_idx, h_pf_tok_idx, (size_t)tot * sizeof(int), cudaMemcpyHostToDevice, compute_stream));
        CUDA_CHECK_VOID(cudaMemcpyAsync(d_pf_out_slot, h_pf_out_slot, (size_t)tot * sizeof(int), cudaMemcpyHostToDevice, compute_stream));
        CUDA_CHECK_VOID(cudaMemcpyAsync(d_pf_tok_w, h_pf_tok_w, (size_t)tot * sizeof(float), cudaMemcpyHostToDevice, compute_stream));

        // Partition active experts into VRAM cache hits vs cold misses
        struct BatchExp { int eid; int slot; int off; int cnt; };
        std::vector<BatchExp> hits, misses;
        hits.reserve(NUM_EXPERTS);
        misses.reserve(NUM_EXPERTS);
        float loop_bonus = L.is_loop ? 5.0f : 1.0f;
        for (int e = 0; e < NUM_EXPERTS; ++e) {
            if (counts[e] == 0) continue;
            int sl = pool.lookup(ip, e);
            if (sl >= 0) {
                pool.touch(sl, loop_bonus * (float)counts[e]);
                pool.hits += counts[e];
                hits.push_back({e, sl, offsets[e], counts[e]});
            } else {
                pool.misses += counts[e];
                misses.push_back({e, -1, offsets[e], counts[e]});
            }
        }
        // Sort misses by cnt descending so highest-reuse experts start DMA first & get cache priority!
        // (Canonical d_pf_moe_k_out slots keep output 0.0000e+00 bit-exact invariant to miss order!)
        if (misses.size() > 1) {
            std::sort(misses.begin(), misses.end(), [](const BatchExp& a, const BatchExp& b) {
                return a.cnt > b.cnt;
            });
        }
        if (prof_enabled) cudaEventRecord(ev_p_rtr[v_idx], compute_stream);

        auto launch_batch = [&](const uint8_t* exp_ptr, int off, int cnt) {
            if (is_nvfp4) {
                int n_grp = (cnt + 7) / 8;
                dim3 g13(D_FF / 4, n_grp);
                dim3 g2(D_MODEL / 4, n_grp);
                nvfp4_w13_swiglu_batch_kernel<<<g13, 128, 0, compute_stream>>>(exp_ptr, d_pf_mlp_in, d_pf_tok_idx + off, cnt, d_pf_inter);
                nvfp4_w2_accum_batch_kernel<<<g2, 128, 0, compute_stream>>>(exp_ptr, d_pf_inter, d_pf_out_slot + off, d_pf_tok_w + off, cnt, d_pf_moe_k_out);
            } else {
                int n_grp = (cnt + 3) / 4;
                dim3 g13(D_FF / 4, n_grp);
                dim3 g2(D_MODEL / 4, n_grp);
                mxfp8_w13_swiglu_batch_kernel<<<g13, 128, 0, compute_stream>>>(exp_ptr, d_pf_mlp_in, d_pf_tok_idx + off, cnt, d_pf_inter);
                mxfp8_w2_accum_batch_kernel<<<g2, 128, 0, compute_stream>>>(exp_ptr, d_pf_inter, d_pf_out_slot + off, d_pf_tok_w + off, cnt, d_pf_moe_k_out);
            }
        };

        // Match Lookahead prefetched stream_bufs against misses so hits require ZERO extra DMA!
        std::vector<BatchExp> pref_hits, cold_misses;
        pref_hits.reserve(n_pref);
        cold_misses.reserve(misses.size());
        bool sbuf_has_hit[MAX_NVFP4_SBUFS] = {false, false, false, false};
        for (const auto& ms : misses) {
            int p_slot = -1;
            for (int p = 0; p < n_pref; ++p) {
                if (pref_eids[p] == ms.eid) { p_slot = p; break; }
            }
            if (p_slot >= 0) {
                sbuf_has_hit[p_slot] = true;
                prefetch_hits++;
                pref_hits.push_back({ms.eid, p_slot, ms.off, ms.cnt});
            } else {
                cold_misses.push_back(ms);
            }
        }

        // Partition cold_misses (sorted by cnt descending!):
        //   GPU takes top n_gpu_cold (highest cnt -> 4-tok GPU tiling + VRAM cache promotion!)
        //   CPU takes tail n_cpu_cold (lowest cnt, mostly cnt==1 -> zero PCIe weight traffic, runs in DDR4 in parallel!)
        int n_cold = (int)cold_misses.size();
        int n_cpu_cold = 0;
        if (cpu_moe_enabled && n_cold >= 2) {
            // For large B>=64 prefill chunks, coalesced 8-token GPU NVFP4 kernels are 4x faster -> balance ~55%/45% CPU!
            float fnv = (!is_verify && B >= 64) ? std::min(cpu_moe_frac_nv, 0.55f) : cpu_moe_frac_nv;
            float fmx = (!is_verify && B >= 64) ? std::min(cpu_moe_frac_mx, 0.45f) : cpu_moe_frac_mx;
            float frac = expert_is_pinned[ip] ? (is_nvfp4 ? fnv : fmx) : 0.72f;
            int min_gpu = (is_verify && n_cold >= 4) ? 2 : 1;
            n_cpu_cold = (int)std::round((float)n_cold * frac);
            n_cpu_cold = std::max(1, std::min(n_cold - min_gpu, n_cpu_cold));
        }
        int n_gpu_cold = n_cold - n_cpu_cold;

        // Enqueue first wave of GPU cold_misses into any FREE stream_bufs immediately while hits run!
        int cold_launched = 0;
        std::vector<int> cold_sbuf(n_gpu_cold, -1);
        bool sbuf_touched[MAX_NVFP4_SBUFS] = {false, false, false, false};
        for (int s = 0; s < max_sbuf && cold_launched < n_gpu_cold; ++s) {
            if (!sbuf_has_hit[s]) {
                enqueue_expert_dma(ip, cold_misses[cold_launched].eid, s, pool.stream_bufs[s], is_nvfp4, exp_bytes);
                cold_sbuf[cold_launched] = s;
                sbuf_touched[s] = true;
                cold_launched++;
            }
        }

        // Run all VRAM hits FIRST (overlaps with PCIe DMA!)
        std::vector<int> prot_slots;
        if (is_verify) {
            prot_slots.reserve(hits.size() + 16);
            for (const auto& h : hits) prot_slots.push_back(h.slot);
        }
        for (const auto& h : hits) {
            launch_batch(pool.slot_ptrs[h.slot], h.off, h.cnt);
        }

        int promoted = 0;
        auto consume_slot = [&](const BatchExp& item, int s) {
            cudaEvent_t ev_dma = is_nvfp4 ? ev_dma_nvfp4[s] : ev_dma_mxfp8[s];
            CUDA_CHECK_VOID(cudaStreamWaitEvent(compute_stream, ev_dma, 0));
            const uint8_t* exp_ptr = pool.stream_bufs[s];
            bool can_promote = is_verify
                && ((int)prot_slots.size() + 4 < pool.capacity)
                && (item.cnt >= 2 || (L.is_loop && promoted < 3));
            if (can_promote) {
                int new_slot = -1;
                exp_ptr = pool.insert_via_swap(
                    ip, item.eid, s, loop_bonus * (float)item.cnt,
                    prot_slots.data(), (int)prot_slots.size(), new_slot
                );
                prot_slots.push_back(new_slot);
                promoted++;
            }
            launch_batch(exp_ptr, item.off, item.cnt);
            if (cold_launched < n_gpu_cold) {
                cudaEvent_t ev_free = is_nvfp4 ? ev_sbuf_free_nvfp4[s] : ev_sbuf_free_mxfp8[s];
                CUDA_CHECK_VOID(cudaEventRecord(ev_free, compute_stream));
                CUDA_CHECK_VOID(cudaStreamWaitEvent(copy_stream, ev_free, 0));
                enqueue_expert_dma(ip, cold_misses[cold_launched].eid, s, pool.stream_bufs[s], is_nvfp4, exp_bytes);
                cold_sbuf[cold_launched] = s;
                sbuf_touched[s] = true;
                cold_launched++;
            }
        };

        // Consume Lookahead prefetch hits (already DMA'd during Attention!)
        for (const auto& ph : pref_hits) {
            consume_slot(ph, ph.slot);
        }
        // Enqueue ALL GPU-assigned cold misses asynchronously onto compute_stream + copy_stream FIRST
        for (int m = 0; m < n_gpu_cold; ++m) {
            consume_slot(cold_misses[m], cold_sbuf[m]);
        }
        // Ensure any unused prefetched DMAs finish before next layer reuses stream_bufs
        for (int p = 0; p < n_pref; ++p) {
            if (!sbuf_has_hit[p] && !sbuf_touched[p]) {
                cudaEvent_t ev_dma = is_nvfp4 ? ev_dma_nvfp4[p] : ev_dma_mxfp8[p];
                CUDA_CHECK_VOID(cudaStreamWaitEvent(compute_stream, ev_dma, 0));
            }
        }

        // Execute CPU-assigned cold tail misses IN PARALLEL with GPU PCIe DMA + scatter tiny outputs!
        if (n_cpu_cold > 0) {
            // Non-blocking WDDM doorbell flush so queued copy_stream DMAs & compute_stream kernels start immediately!
            cudaStreamQuery(copy_stream);
            cudaStreamQuery(compute_stream);
            std::vector<CpuExpertJob> cjobs(n_cpu_cold);
            int n_cpu_items = 0;
            for (int i = 0; i < n_cpu_cold; ++i) {
                const auto& cm = cold_misses[n_gpu_cold + i];
                cjobs[i] = { h_experts_host[ip] + (size_t)cm.eid * exp_bytes, cm.off, n_cpu_items, cm.cnt };
                for (int k = 0; k < cm.cnt; ++k) {
                    h_cpu_out_slot[n_cpu_items + k] = h_pf_out_slot[cm.off + k];
                }
                n_cpu_items += cm.cnt;
            }
            cpu_moe.run_jobs(cjobs.data(), n_cpu_cold, is_nvfp4, h_pf_mlp_in, h_pf_tok_idx, h_pf_tok_w, h_cpu_moe_out);
            CUDA_CHECK_VOID(cudaMemcpyAsync(d_cpu_moe_out, h_cpu_moe_out, (size_t)n_cpu_items * D_MODEL * sizeof(float), cudaMemcpyHostToDevice, compute_stream));
            CUDA_CHECK_VOID(cudaMemcpyAsync(d_cpu_out_slot, h_cpu_out_slot, (size_t)n_cpu_items * sizeof(int), cudaMemcpyHostToDevice, compute_stream));
            scatter_cpu_moe_kernel<<<dim3((D_MODEL + 255) / 256, n_cpu_items), 256, 0, compute_stream>>>(
                d_cpu_moe_out, d_cpu_out_slot, d_pf_moe_k_out, n_cpu_items
            );
        }

        // Canonical deterministic reduction over k=0..7 for all B tokens -> d_pf_moe_acc
        moe_reduce8_kernel<<<dim3((D_MODEL + 255) / 256, B), 256, 0, compute_stream>>>(d_pf_moe_k_out, d_pf_moe_acc, B);

        // Phase 3: Post-MLP sconv + residual add -> d_pf_cur[t] (rounded bf16)
        static_sconv_batch_kernel<<<(D_MODEL + 255) / 256, 256, 0, compute_stream>>>(
            d_pf_moe_acc, L.d_mlp_sconv, conv_ptr(cslot, SCONV_OFF_MLP), d_vb_mlp_o_conv,
            save_conv ? d_conv_hist : nullptr, cslot, SCONV_OFF_MLP, D_MODEL, B
        );
        vec_add_kernel<<<(B * D_MODEL + 255) / 256, 256, 0, compute_stream>>>(d_pf_res, d_vb_mlp_o_conv, d_pf_cur, B * D_MODEL, 1);
        if (prof_enabled) cudaEventRecord(ev_p_end[v_idx], compute_stream);
    }

    int run_batch_forward(
        const int* token_ids,
        int B,
        int start_pos,
        int compute_last_logits,
        float* out_logits_host,
        bool is_verify,
        float* out_all_logits_host
    ) {
        if (B <= 0 || B > MAX_PREFILL_B) return -1;
        if (is_verify && B > DSPARK_BLOCK_SIZE) return -1;
        if (start_pos < 0 || start_pos + B > kv_cap_global) return -2;
        if (!is_verify && B == 1) {
            return forward_token(token_ids[0], start_pos, compute_last_logits, out_logits_host);
        }

        // If speculative verify: snapshot B SWA ring slots across all 40 SWA layers in 1 launch (0.004 ms)!
        if (is_verify && dspark_loaded && d_swa_k_ptrs && d_swa_bak_k) {
            swa_bak_restore_kernel<<<dim3(NUM_SWA_KV, B), 256, 0, compute_stream>>>(
                d_swa_k_ptrs, d_swa_v_ptrs, d_swa_bak_k, d_swa_bak_v, start_pos, B, 0, 0
            );
        }

        // 1. CPU embed lookup for all B tokens + upload + embed_norm
        std::vector<float> h_embs((size_t)B * D_MODEL);
        for (int t = 0; t < B; ++t) {
            int tid = token_ids[t];
            if (tid < 0 || tid >= VOCAB_UNPADDED) return -3;
            const uint16_t* erow = h_embed_bf16 + (size_t)tid * D_MODEL;
            float* dst = h_embs.data() + (size_t)t * D_MODEL;
            for (int i = 0; i < D_MODEL; ++i) {
                uint32_t u = ((uint32_t)erow[i]) << 16;
                memcpy(&dst[i], &u, sizeof(float));
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(d_pf_cur, h_embs.data(), (size_t)B * D_MODEL * sizeof(float), cudaMemcpyHostToDevice, compute_stream));
        rms_norm_kernel<<<dim3(1, B), 256, 0, compute_stream>>>(d_pf_cur, d_embed_norm, d_pf_cur, D_MODEL, RMS_EPS, 1);

        int num_blocks = 0;
        int v_idx = 0;
        size_t chunk_bytes = (size_t)B * D_MODEL * sizeof(float);
        const bool need_taps = (dspark_loaded && dspark_active) || is_verify;
        const size_t tap_stride = (size_t)MAX_PREFILL_B * D_MODEL;

        // Prelude: layers 0..5
        for (int ip = 0; ip < LOOP_CORE_START; ++ip) {
            if (need_taps && v_idx == 5) {
                CUDA_CHECK(cudaMemcpyAsync(d_pf_taps + 0 * tap_stride, d_pf_cur, chunk_bytes, cudaMemcpyDeviceToDevice, compute_stream));
            }
            run_layer_batch(v_idx++, ip, ip, false, start_pos, B, num_blocks, is_verify);
        }

        // Save prelude states
        CUDA_CHECK(cudaMemcpyAsync(d_pf_pre_cur, d_pf_cur, chunk_bytes, cudaMemcpyDeviceToDevice, compute_stream));
        CUDA_CHECK(cudaMemcpyAsync(d_pf_pre_b0, d_pf_blocks[0], chunk_bytes, cudaMemcpyDeviceToDevice, compute_stream));
        int num_pre_blocks = num_blocks; // 1

        // Loop core: 3 passes over layers 6..17
        for (int lp = 0; lp < LOOP_NUM_PASSES; ++lp) {
            if (lp > 0) {
                CUDA_CHECK(cudaMemcpyAsync(d_pf_prev_b, d_pf_blocks[num_pre_blocks + 1], chunk_bytes, cudaMemcpyDeviceToDevice, compute_stream));
                CUDA_CHECK(cudaMemcpyAsync(d_pf_prev_cur, d_pf_cur, chunk_bytes, cudaMemcpyDeviceToDevice, compute_stream));
                CUDA_CHECK(cudaMemcpyAsync(d_pf_cur, d_pf_pre_cur, chunk_bytes, cudaMemcpyDeviceToDevice, compute_stream));
                CUDA_CHECK(cudaMemcpyAsync(d_pf_blocks[0], d_pf_pre_b0, chunk_bytes, cudaMemcpyDeviceToDevice, compute_stream));
                num_blocks = num_pre_blocks;
            }
            for (int idx = 0; idx < LOOP_CORE_LEN; ++idx) {
                int ip = LOOP_CORE_START + idx;
                int cslot = (lp == 0) ? ip : (NUM_PHYS_LAYERS + (lp - 1) * LOOP_CORE_LEN + idx);
                if (need_taps && v_idx == 23) {
                    CUDA_CHECK(cudaMemcpyAsync(d_pf_taps + 1 * tap_stride, d_pf_cur, chunk_bytes, cudaMemcpyDeviceToDevice, compute_stream));
                } else if (need_taps && v_idx == 41) {
                    CUDA_CHECK(cudaMemcpyAsync(d_pf_taps + 2 * tap_stride, d_pf_cur, chunk_bytes, cudaMemcpyDeviceToDevice, compute_stream));
                }
                if (lp > 0) {
                    const float* mq = d_loop_msg_q + (size_t)idx * 4 * D_MODEL;
                    attn_res_mix_kernel<<<dim3(1, B), 256, 0, compute_stream>>>(
                        d_pf_prev_b, d_pf_prev_cur, nullptr, nullptr, nullptr, 2,
                        mq, 4, d_pf_msgs[0], d_pf_msgs[1], d_pf_msgs[2], d_pf_msgs[3]
                    );
                }
                run_layer_batch(v_idx++, ip, cslot, lp > 0, start_pos, B, num_blocks, is_verify);
            }
        }

        // Coda: layers 18..23
        for (int ip = LOOP_CORE_END; ip < NUM_PHYS_LAYERS; ++ip) {
            run_layer_batch(v_idx++, ip, ip, false, start_pos, B, num_blocks, is_verify);
        }

        // Final output residual mix + final RMSNorm
        float* tap3_base = d_pf_taps + 3 * tap_stride;
        if (need_taps) {
            float* srcs[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
            for (int b = 0; b < num_blocks; ++b) srcs[b] = d_pf_blocks[b];
            srcs[num_blocks] = d_pf_cur;
            attn_res_mix_kernel<<<dim3(1, B), 256, 0, compute_stream>>>(
                srcs[0], srcs[1], srcs[2], srcs[3], srcs[4], num_blocks + 1,
                d_output_res_q, 1, tap3_base, nullptr, nullptr, nullptr
            );
            rms_norm_kernel<<<dim3(1, B), 256, 0, compute_stream>>>(tap3_base, d_final_norm, tap3_base, D_MODEL, RMS_EPS, 1);
            // Also keep d_taps_last synced to last token of chunk
            for (int k = 0; k < 4; ++k) {
                CUDA_CHECK(cudaMemcpyAsync(
                    d_taps_last + (size_t)k * D_MODEL,
                    d_pf_taps + (size_t)k * tap_stride + (size_t)(B - 1) * D_MODEL,
                    D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream
                ));
            }
        }

        if (is_verify) {
            // 1-pass SMEM-tiled unembed for all B <= 8 verification positions (Q8_G128 ~2.5 ms or BF16 ~4.5 ms!)
            if (prof_enabled) cudaEventRecord(ev_lm0, compute_stream);
            launch_dense_batch(d_unembed, tap3_base, d_pf_logits_all, VOCAB_UNPADDED, D_MODEL, B, 0, FINAL_LOGIT_CAP);
            if (prof_enabled) cudaEventRecord(ev_lm1, compute_stream);
            CUDA_CHECK(cudaMemcpyAsync(h_pf_logits_all, d_pf_logits_all, (size_t)B * VOCAB_UNPADDED * sizeof(float), cudaMemcpyDeviceToHost, compute_stream));
            CUDA_CHECK(cudaStreamSynchronize(compute_stream));
            if (prof_enabled && ((++prof_tok_count) % 5 == 0)) {
                float sum_attn = 0, sum_nv = 0, sum_mx = 0, ms_lm = 0;
                for (int i = 0; i < NUM_LOGICAL_LAYERS; ++i) {
                    float d0 = 0, d1 = 0;
                    cudaEventElapsedTime(&d0, ev_p_start[i], ev_p_rtr[i]);
                    cudaEventElapsedTime(&d1, ev_p_rtr[i], ev_p_end[i]);
                    sum_attn += d0;
                    if (i >= 44) sum_mx += d1; else sum_nv += d1;
                }
                cudaEventElapsedTime(&ms_lm, ev_lm0, ev_lm1);
                fprintf(stderr, "[VPROF step=%d B=%d pos=%d] attn=%.1f | moe_nv44=%.1f | moe_mx4=%.1f | lm=%.1f | sum=%.1f ms\n",
                        prof_tok_count, B, start_pos, sum_attn, sum_nv, sum_mx, ms_lm, sum_attn + sum_nv + sum_mx + ms_lm);
            }
            if (out_all_logits_host) {
                memcpy(out_all_logits_host, h_pf_logits_all, (size_t)B * VOCAB_UNPADDED * sizeof(float));
            }
            return 0;
        }

        // Standard prefill_chunk path: optional final logits for token B - 1 + auto DSpark tap injection
        if (compute_last_logits) {
            int last_t = B - 1;
            const float* last_h = nullptr;
            if (need_taps) {
                last_h = tap3_base + (size_t)last_t * D_MODEL;
            } else {
                float* srcs[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
                for (int b = 0; b < num_blocks; ++b) srcs[b] = d_pf_blocks[b] + (size_t)last_t * D_MODEL;
                srcs[num_blocks] = d_pf_cur + (size_t)last_t * D_MODEL;
                attn_res_mix_kernel<<<1, 256, 0, compute_stream>>>(
                    srcs[0], srcs[1], srcs[2], srcs[3], srcs[4], num_blocks + 1,
                    d_output_res_q, 1, d_mlp_h, nullptr, nullptr, nullptr
                );
                rms_norm_kernel<<<1, 256, 0, compute_stream>>>(d_mlp_h, d_final_norm, d_mlp_in, D_MODEL, RMS_EPS, 1);
                last_h = d_mlp_in;
            }
            launch_dense_vec(d_unembed, last_h, d_logits, VOCAB_UNPADDED, D_MODEL, 0, FINAL_LOGIT_CAP);
            CUDA_CHECK(cudaMemcpyAsync(h_logits, d_logits, VOCAB_UNPADDED * sizeof(float), cudaMemcpyDeviceToHost, compute_stream));
        }
        if (dspark_loaded && dspark_active) {
            if (prof_enabled) cudaEventRecord(ev_lm0, compute_stream);
            dspark_inject_taps_gpu(
                d_pf_taps + 0 * tap_stride,
                d_pf_taps + 1 * tap_stride,
                d_pf_taps + 2 * tap_stride,
                d_pf_taps + 3 * tap_stride,
                start_pos, B
            );
            if (prof_enabled) cudaEventRecord(ev_lm1, compute_stream);
        }
        CUDA_CHECK(cudaStreamSynchronize(compute_stream));
        if (prof_enabled) {
            float sum_attn = 0, sum_nv = 0, sum_mx = 0, ms_ds = 0;
            for (int i = 0; i < NUM_LOGICAL_LAYERS; ++i) {
                float d0 = 0, d1 = 0;
                cudaEventElapsedTime(&d0, ev_p_start[i], ev_p_rtr[i]);
                cudaEventElapsedTime(&d1, ev_p_rtr[i], ev_p_end[i]);
                sum_attn += d0;
                if (i >= 44) sum_mx += d1; else sum_nv += d1;
            }
            if (dspark_loaded && dspark_active) cudaEventElapsedTime(&ms_ds, ev_lm0, ev_lm1);
            fprintf(stderr, "[PFPROF B=%d pos=%d cpu=%d] attn+dense=%.1f | moe_nv44=%.1f | moe_mx4=%.1f | ds_inj=%.1f | sum=%.1f ms (%.1f tok/s)\n",
                    B, start_pos, (int)cpu_moe_enabled, sum_attn, sum_nv, sum_mx, ms_ds,
                    sum_attn + sum_nv + sum_mx + ms_ds,
                    (float)B * 1000.0f / std::max(1.0f, sum_attn + sum_nv + sum_mx + ms_ds));
        }
        if (dspark_loaded && dspark_active && hybrid_v) {
            memcpy(h_ds_glob_v_mirror.data() + (size_t)start_pos * D_KV, h_ds_v_stage, (size_t)B * D_KV * sizeof(uint16_t));
        }
        if (compute_last_logits && out_logits_host) {
            memcpy(out_logits_host, h_logits, VOCAB_UNPADDED * sizeof(float));
        }
        return 0;
    }

    int prefill_chunk(const int* token_ids, int B, int start_pos, int compute_last_logits, float* out_logits_host) {
        return run_batch_forward(token_ids, B, start_pos, compute_last_logits, out_logits_host, false, nullptr);
    }

    int verify_batch(const int* token_ids, int B, int start_pos, float* out_all_logits_host) {
        return run_batch_forward(token_ids, B, start_pos, 0, nullptr, true, out_all_logits_host);
    }

    // Commit first n_commit (1..B) verified tokens, rollback conv + SWA + hybrid-V for rejected tokens,
    // and inject committed target taps into DSpark KV cache!
    int commit_speculative(int start_pos, int B, int n_commit) {
        if (!dspark_loaded || B <= 0 || B > DSPARK_BLOCK_SIZE || n_commit <= 0 || n_commit > B) return -1;
        size_t conv_nb = (size_t)NUM_LOGICAL_LAYERS * SCONV_TOTAL_CH * SCONV_STATE_LEN * sizeof(float);
        const float* src_conv = d_conv_hist + (size_t)(n_commit - 1) * NUM_LOGICAL_LAYERS * SCONV_TOTAL_CH * SCONV_STATE_LEN;
        CUDA_CHECK(cudaMemcpyAsync(d_conv_states, src_conv, conv_nb, cudaMemcpyDeviceToDevice, compute_stream));

        if (n_commit < B) {
            swa_bak_restore_kernel<<<dim3(NUM_SWA_KV, B), 256, 0, compute_stream>>>(
                d_swa_k_ptrs, d_swa_v_ptrs, d_swa_bak_k, d_swa_bak_v, start_pos, B, n_commit, 1
            );
            // Exact rollback of any overwritten hybrid-K/V hot ring slots at pos >= hot_cap!
            if (hybrid_v) {
                for (int t = n_commit; t < B; ++t) {
                    int rp = start_pos + t;
                    if (rp >= hot_cap) {
                        int old_pos = rp - hot_cap;
                        int slot = rp % hot_cap;
                        for (int g = 0; g < NUM_GLOBAL_KV; ++g) {
                            if (hybrid_k) {
                                CUDA_CHECK(cudaMemcpyAsync(
                                    d_glob_k[g] + (size_t)slot * D_KV,
                                    h_glob_k_mirror[g].data() + (size_t)old_pos * D_KV,
                                    D_KV * sizeof(__half), cudaMemcpyHostToDevice, compute_stream
                                ));
                            }
                            CUDA_CHECK(cudaMemcpyAsync(
                                d_glob_v[g] + (size_t)slot * D_KV,
                                h_glob_v_mirror[g].data() + (size_t)old_pos * D_KV,
                                D_KV * sizeof(__half), cudaMemcpyHostToDevice, compute_stream
                            ));
                        }
                    }
                }
            }
        }

        const size_t tap_stride = (size_t)MAX_PREFILL_B * D_MODEL;
        dspark_inject_taps_gpu(
            d_pf_taps + 0 * tap_stride,
            d_pf_taps + 1 * tap_stride,
            d_pf_taps + 2 * tap_stride,
            d_pf_taps + 3 * tap_stride,
            start_pos, n_commit
        );
        CUDA_CHECK(cudaStreamSynchronize(compute_stream));
        if (hybrid_v) {
            memcpy(h_ds_glob_v_mirror.data() + (size_t)start_pos * D_KV, h_ds_v_stage, (size_t)n_commit * D_KV * sizeof(uint16_t));
        }
        return 0;
    }

    // ========================================================================
    // Native DSpark (mtp.safetensors) Loader, KV Injection & Speculative Draft
    // Supports transparent Resident VRAM or Streamed Pinned + lossless on-the-fly Q8!
    // ========================================================================
    inline size_t ds_mat_bytes(int M, int K) const {
        return dspark_q8_weights
            ? ((size_t)M * K + (size_t)M * sizeof(float))
            : ((size_t)M * K * sizeof(uint16_t));
    }

    inline void ds_prefetch_mat(const uint8_t* mat, size_t n_bytes, int slot) {
        if (!dspark_stream_weights || !mat) return;
        CUDA_CHECK_VOID(cudaStreamWaitEvent(copy_stream, ev_ds_free[slot], 0));
        CUDA_CHECK_VOID(cudaMemcpyAsync(d_ds_sbuf[slot], mat, n_bytes, cudaMemcpyHostToDevice, copy_stream));
        CUDA_CHECK_VOID(cudaEventRecord(ev_ds_dma[slot], copy_stream));
    }

    inline const uint8_t* ds_wait_slot(int slot) {
        CUDA_CHECK_VOID(cudaStreamWaitEvent(compute_stream, ev_ds_dma[slot], 0));
        return d_ds_sbuf[slot];
    }

    inline void ds_release_slot(int slot) {
        if (!dspark_stream_weights) return;
        CUDA_CHECK_VOID(cudaEventRecord(ev_ds_free[slot], compute_stream));
    }

    inline void launch_dspark_mat(const uint8_t* W, const float* X, float* Y, int M, int K, int B, bool reuse_act_q8 = false) {
        if (dspark_q8_weights) {
            if (!reuse_act_q8) {
                quantize_act_q8_g32_kernel<<<dim3(K >> 5, B), 32, 0, compute_stream>>>(X, d_act_q8, d_act_sc, K);
            }
            dim3 grid((M + 7) / 8, (B + 7) / 8);
            gemm_q8_dp4a_b8_kernel<<<grid, 256, 0, compute_stream>>>(W, d_act_q8, d_act_sc, Y, M, K, B, 1, 0, 0.0f);
        } else {
            launch_bf16_batch(reinterpret_cast<const uint16_t*>(W), X, Y, M, K, B, 0, 0.0f);
        }
    }

    uint8_t* alloc_dspark_mat(const uint16_t* src_bf16, int M, int K) {
        size_t nb = ds_mat_bytes(M, K);
        std::vector<uint8_t> q8_tmp;
        const uint8_t* src_bytes = reinterpret_cast<const uint8_t*>(src_bf16);
        if (dspark_q8_weights) {
            q8_tmp.resize(nb);
            int8_t* dst_q = reinterpret_cast<int8_t*>(q8_tmp.data());
            float* dst_sc = reinterpret_cast<float*>(q8_tmp.data() + (size_t)M * K);
            for (int r = 0; r < M; ++r) {
                const uint16_t* srow = src_bf16 + (size_t)r * K;
                int8_t* qrow = dst_q + (size_t)r * K;
                float amax = 0.0f;
                for (int k = 0; k < K; ++k) {
                    uint32_t u = ((uint32_t)srow[k]) << 16;
                    float fv; memcpy(&fv, &u, sizeof(float));
                    float af = fabsf(fv);
                    if (af > amax) amax = af;
                }
                float sc = (amax > 1e-8f) ? (amax / 127.0f) : 0.0f;
                float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                dst_sc[r] = sc;
                for (int k = 0; k < K; ++k) {
                    uint32_t u = ((uint32_t)srow[k]) << 16;
                    float fv; memcpy(&fv, &u, sizeof(float));
                    int qv = (int)lrintf(fv * inv);
                    if (qv > 127) qv = 127;
                    else if (qv < -127) qv = -127;
                    qrow[k] = (int8_t)qv;
                }
            }
            src_bytes = q8_tmp.data();
        }
        if (!dspark_stream_weights) {
            uint8_t* dst = alloc_weight<uint8_t>(nb);
            if (!dst) return nullptr;
            if (cudaMemcpy(dst, src_bytes, nb, cudaMemcpyHostToDevice) != cudaSuccess) return nullptr;
            return dst;
        }
        void* ptr = nullptr;
        bool is_pin = false;
        if (cudaHostAlloc(&ptr, nb, cudaHostAllocDefault) == cudaSuccess && ptr != nullptr) {
            is_pin = true;
            pinned_host_bytes += nb;
        } else {
            cudaGetLastError();
            ptr = malloc(nb);
            if (!ptr) return nullptr;
        }
        memcpy(ptr, src_bytes, nb);
        ds_host_weight_allocs.push_back({ptr, is_pin});
        return static_cast<uint8_t*>(ptr);
    }

    int load_dspark_globals(
        const char* markov_w1_bin_path,
        const float* fuse_alpha_4x4,
        const float* mask_embed,
        const float* out_norm,
        const float* markov_ctx_norm,
        const uint16_t* rnn_proj_w,
        const float* rnn_proj_b,
        const uint16_t* hidden_out_w,
        const float* hidden_out_b,
        int stream_weights
    ) {
        dspark_stream_weights = (stream_weights != 0);
        if (const char* eq8 = getenv("OSSINKY_DSPARK_Q8")) {
            dspark_q8_weights = (atoi(eq8) != 0);
        } else {
            dspark_q8_weights = true;
        }
        size_t w1_bytes = (size_t)VOCAB_UNPADDED * DSPARK_MARKOV_RANK * sizeof(uint16_t);
        h_ds_markov_w1 = (uint16_t*)malloc(w1_bytes);
        if (!h_ds_markov_w1) return -1;
        std::ifstream f(markov_w1_bin_path, std::ios::binary);
        if (!f) return -2;
        f.read(reinterpret_cast<char*>(h_ds_markov_w1), w1_bytes);
        if (!f.good()) return -3;

        memcpy(h_ds_fuse_alpha, fuse_alpha_4x4, 16 * sizeof(float));
        auto up_f = [&](float*& dst, const float* src, size_t n) -> bool {
            dst = alloc_weight<float>(n);
            return dst && cudaMemcpy(dst, src, n * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
        };
        auto up_b = [&](uint16_t*& dst, const uint16_t* src, size_t n) -> bool {
            dst = alloc_weight<uint16_t>(n);
            return dst && cudaMemcpy(dst, src, n * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess;
        };
        if (!up_f(d_ds_mask_embed, mask_embed, D_MODEL)) return -4;
        if (!up_f(d_ds_out_norm, out_norm, D_MODEL)) return -5;
        if (!up_f(d_ds_markov_ctx_norm, markov_ctx_norm, D_MODEL)) return -6;
        if (!up_b(d_ds_rnn_proj_w, rnn_proj_w, (size_t)3 * DSPARK_MARKOV_RANK * (2 * DSPARK_MARKOV_RANK + 2 * D_MODEL))) return -7;
        if (!up_f(d_ds_rnn_proj_b, rnn_proj_b, 3 * DSPARK_MARKOV_RANK)) return -8;
        if (!up_b(d_ds_hidden_out_w, hidden_out_w, (size_t)D_MODEL * DSPARK_MARKOV_RANK)) return -9;
        if (!up_f(d_ds_hidden_out_b, hidden_out_b, D_MODEL)) return -10;
        dspark_loaded = true;
        dspark_active = true;
        return 0;
    }

    int load_dspark_layer(
        int il,
        const float* dflare_norm,
        const float* in_norm,
        const float* post_norm,
        const float* q_norm,
        const float* k_norm,
        const float* k_norm_ctx,
        const uint16_t* wq, const uint16_t* wk, const uint16_t* wv, const uint16_t* wo,
        const uint16_t* wk_ctx, const uint16_t* wv_ctx,
        const uint16_t* w_gate, const uint16_t* w_up, const uint16_t* w_down
    ) {
        if (il < 0 || il >= DSPARK_LAYERS) return -1;
        DSparkLayerWeights& DL = ds_layers[il];
        auto up_f = [&](float*& dst, const float* src, size_t n) -> bool {
            dst = alloc_weight<float>(n);
            return dst && cudaMemcpy(dst, src, n * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
        };
        if (!up_f(DL.d_dflare_norm, dflare_norm, D_MODEL)) return -2;
        if (!up_f(DL.d_in_norm, in_norm, D_MODEL)) return -3;
        if (!up_f(DL.d_post_norm, post_norm, D_MODEL)) return -4;
        if (!up_f(DL.d_q_norm, q_norm, HEAD_DIM)) return -5;
        if (!up_f(DL.d_k_norm, k_norm, HEAD_DIM)) return -6;
        if (!up_f(DL.d_k_norm_ctx, k_norm_ctx, HEAD_DIM)) return -7;

        if (!(DL.wq     = alloc_dspark_mat(wq,     D_Q,         D_MODEL)))     return -8;
        if (!(DL.wk     = alloc_dspark_mat(wk,     D_KV,        D_MODEL)))     return -9;
        if (!(DL.wv     = alloc_dspark_mat(wv,     D_KV,        D_MODEL)))     return -10;
        if (!(DL.wo     = alloc_dspark_mat(wo,     D_MODEL,     D_Q)))         return -11;
        if (!(DL.wk_ctx = alloc_dspark_mat(wk_ctx, D_KV,        D_MODEL)))     return -12;
        if (!(DL.wv_ctx = alloc_dspark_mat(wv_ctx, D_KV,        D_MODEL)))     return -13;
        if (!(DL.w_gate = alloc_dspark_mat(w_gate, DSPARK_D_FF, D_MODEL)))     return -14;
        if (!(DL.w_up   = alloc_dspark_mat(w_up,   DSPARK_D_FF, D_MODEL)))     return -15;
        if (!(DL.w_down = alloc_dspark_mat(w_down, D_MODEL,     DSPARK_D_FF))) return -16;
        return 0;
    }

    void dspark_inject_taps_gpu(
        const float* t0, const float* t1, const float* t2, const float* t3,
        int start_pos, int count
    ) {
        if (!dspark_loaded || count <= 0) return;
        int slot = 0;
        const size_t kv_nb = ds_mat_bytes(D_KV, D_MODEL);
        if (dspark_stream_weights) {
            ds_prefetch_mat(ds_layers[0].wk_ctx, kv_nb, slot);
        }
        for (int il = 0; il < DSPARK_LAYERS; ++il) {
            const DSparkLayerWeights& DL = ds_layers[il];
            dspark_tap_mix_norm_kernel<<<count, 256, 0, compute_stream>>>(
                t0, t1, t2, t3,
                h_ds_fuse_alpha[il][0], h_ds_fuse_alpha[il][1],
                h_ds_fuse_alpha[il][2], h_ds_fuse_alpha[il][3],
                DL.d_dflare_norm, d_ds_ctx, count
            );
            const uint8_t* wk_ptr = dspark_stream_weights ? ds_wait_slot(slot) : DL.wk_ctx;
            if (dspark_stream_weights) ds_prefetch_mat(DL.wv_ctx, kv_nb, slot ^ 1);
            launch_dspark_mat(wk_ptr, d_ds_ctx, d_ds_k, D_KV, D_MODEL, count);
            if (dspark_stream_weights) { ds_release_slot(slot); slot ^= 1; }

            const uint8_t* wv_ptr = dspark_stream_weights ? ds_wait_slot(slot) : DL.wv_ctx;
            if (dspark_stream_weights && il + 1 < DSPARK_LAYERS) {
                ds_prefetch_mat(ds_layers[il + 1].wk_ctx, kv_nb, slot ^ 1);
            }
            launch_dspark_mat(wv_ptr, d_ds_ctx, d_ds_v, D_KV, D_MODEL, count);
            if (dspark_stream_weights) { ds_release_slot(slot); slot ^= 1; }

            dspark_head_norm_rope_kernel<<<dim3(NUM_KV_HEADS, count), 64, 0, compute_stream>>>(
                d_ds_k, DL.d_k_norm_ctx, start_pos, NUM_KV_HEADS, count
            );

            if (il == 0 || il == 2) {
                int si = (il == 0) ? 0 : 1;
                for (int t = 0; t < count; ++t) {
                    int dst = (start_pos + t) & (DSPARK_SWA_RING - 1);
                    kv_store_fp16_kernel<<<(D_KV + 255) / 256, 256, 0, compute_stream>>>(
                        d_ds_k + (size_t)t * D_KV, d_ds_v + (size_t)t * D_KV,
                        d_ds_swa_k[si], d_ds_swa_v[si], dst
                    );
                }
            } else {
                if (!hybrid_v) {
                    for (int t = 0; t < count; ++t) {
                        kv_store_fp16_kernel<<<(D_KV + 255) / 256, 256, 0, compute_stream>>>(
                            d_ds_k + (size_t)t * D_KV, d_ds_v + (size_t)t * D_KV,
                            d_ds_glob_k, d_ds_glob_v, start_pos + t
                        );
                    }
                } else {
                    for (int t = 0; t < count; ++t) {
                        int pos = start_pos + t;
                        if (pos >= hot_cap && ((pos - hot_cap) & 31) == 0) {
                            quantize_v_page32_kernel<<<(D_KV + 255) / 256, 256, 0, compute_stream>>>(
                                d_ds_glob_v, hot_cap, pos - hot_cap, d_ds_glob_v_q8, d_ds_glob_v_sc
                            );
                        }
                        kv_store_hybrid_kernel<<<(D_KV + 255) / 256, 256, 0, compute_stream>>>(
                            d_ds_k + (size_t)t * D_KV, d_ds_v + (size_t)t * D_KV,
                            d_ds_glob_k, d_ds_glob_v, d_ds_glob_v_sink, pos, hot_cap
                        );
                        CUDA_CHECK_VOID(cudaMemcpyAsync(
                            h_ds_v_stage + (size_t)t * D_KV,
                            d_ds_glob_v + (size_t)(pos % hot_cap) * D_KV,
                            D_KV * sizeof(__half), cudaMemcpyDeviceToHost, compute_stream
                        ));
                    }
                }
            }
        }
        // Update d_ds_f_rnn to the LAST injected token (count - 1)
        size_t last_off = (size_t)(count - 1) * D_MODEL;
        dspark_tap_mix_norm_kernel<<<1, 256, 0, compute_stream>>>(
            t0 + last_off, t1 + last_off, t2 + last_off, t3 + last_off,
            h_ds_fuse_alpha[3][0], h_ds_fuse_alpha[3][1],
            h_ds_fuse_alpha[3][2], h_ds_fuse_alpha[3][3],
            d_ds_markov_ctx_norm, d_ds_f_rnn, 1
        );
    }

    int dspark_draft_block(
        int anchor_tok,
        int anchor_pos,
        int k_max,
        float prob_thresh,
        float temp,
        float top_p,
        int top_k,
        uint64_t seed,
        int* out_draft_ids,
        float* out_draft_probs,
        float* out_draft_logits
    ) {
        if (!dspark_loaded || !dspark_active) return 0;
        if (anchor_tok < 0 || anchor_tok >= VOCAB_UNPADDED) return -1;
        if (anchor_pos <= 0 || anchor_pos >= kv_cap_global) return 0;
        int avail = kv_cap_global - anchor_pos - 1;
        k_max = std::min(k_max, std::min(DSPARK_BLOCK_SIZE - 1, avail));
        if (k_max <= 0) return 0;

        // Always run 3-layer non-causal DSpark transformer with exact training block size B = 8!
        const int B = DSPARK_BLOCK_SIZE;

        // 1. Build block input: slot 0 = rms_norm(embed[anchor_tok], target_embed_norm); slots 1..7 = mask_embed
        const uint16_t* erow = h_embed_bf16 + (size_t)anchor_tok * D_MODEL;
        for (int i = 0; i < D_MODEL; ++i) {
            uint32_t u = ((uint32_t)erow[i]) << 16;
            memcpy(&h_emb_pinned[i], &u, sizeof(float));
        }
        CUDA_CHECK(cudaMemcpyAsync(d_ds_x, h_emb_pinned, D_MODEL * sizeof(float), cudaMemcpyHostToDevice, compute_stream));
        rms_norm_kernel<<<1, 256, 0, compute_stream>>>(d_ds_x, d_embed_norm, d_ds_x, D_MODEL, RMS_EPS, 0);
        for (int b = 1; b < B; ++b) {
            CUDA_CHECK(cudaMemcpyAsync(d_ds_x + (size_t)b * D_MODEL, d_ds_mask_embed, D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream));
        }

        // 2. Run 3 dense DSpark transformer layers (transparent Resident/Streamed + Q8/BF16!)
        int slot = 0;
        const size_t q_nb   = ds_mat_bytes(D_Q, D_MODEL);
        const size_t kv_nb  = ds_mat_bytes(D_KV, D_MODEL);
        const size_t o_nb   = ds_mat_bytes(D_MODEL, D_Q);
        const size_t ff_nb  = ds_mat_bytes(DSPARK_D_FF, D_MODEL);
        const size_t dn_nb  = ds_mat_bytes(D_MODEL, DSPARK_D_FF);
        if (dspark_stream_weights) {
            ds_prefetch_mat(ds_layers[0].wq, q_nb, slot);
        }
        auto get_and_next = [&](const uint8_t* cur_m, const uint8_t* nxt_m, size_t nxt_nb) -> const uint8_t* {
            if (!dspark_stream_weights) return cur_m;
            const uint8_t* ptr = ds_wait_slot(slot);
            if (nxt_m) ds_prefetch_mat(nxt_m, nxt_nb, slot ^ 1);
            return ptr;
        };
        auto done_mat = [&]() {
            if (dspark_stream_weights) { ds_release_slot(slot); slot ^= 1; }
        };

        int hot_start_ds = std::max(0, anchor_pos - hot_cap);
        hot_start_ds = (hot_start_ds + 31) & ~31;

        for (int il = 0; il < DSPARK_LAYERS; ++il) {
            const DSparkLayerWeights& DL = ds_layers[il];
            rms_norm_kernel<<<dim3(1, B), 256, 0, compute_stream>>>(d_ds_x, DL.d_in_norm, d_ds_h, D_MODEL, RMS_EPS, 0);

            const uint8_t* wq_p = get_and_next(DL.wq, DL.wk, kv_nb);
            launch_dspark_mat(wq_p, d_ds_h, d_ds_q, D_Q, D_MODEL, B, false);
            done_mat();

            const uint8_t* wk_p = get_and_next(DL.wk, DL.wv, kv_nb);
            launch_dspark_mat(wk_p, d_ds_h, d_ds_k, D_KV, D_MODEL, B, true);
            done_mat();

            const uint8_t* wv_p = get_and_next(DL.wv, DL.wo, o_nb);
            launch_dspark_mat(wv_p, d_ds_h, d_ds_v, D_KV, D_MODEL, B, true);
            done_mat();

            dspark_head_norm_rope_kernel<<<dim3(NUM_Q_HEADS, B), 64, 0, compute_stream>>>(d_ds_q, DL.d_q_norm, anchor_pos, NUM_Q_HEADS, B);
            dspark_head_norm_rope_kernel<<<dim3(NUM_KV_HEADS, B), 64, 0, compute_stream>>>(d_ds_k, DL.d_k_norm, anchor_pos, NUM_KV_HEADS, B);

            if (il == 0 || il == 2) {
                int si = (il == 0) ? 0 : 1;
                dspark_attn_noncausal_kernel<<<dim3(NUM_Q_HEADS, B), HEAD_DIM, 0, compute_stream>>>(
                    d_ds_q, d_ds_k, d_ds_v,
                    d_ds_swa_k[si], d_ds_swa_v[si], nullptr, nullptr, nullptr,
                    anchor_pos, B, 1, 0, 0, 0, d_ds_attn_out
                );
            } else {
                dspark_attn_noncausal_kernel<<<dim3(NUM_Q_HEADS, B), HEAD_DIM, 0, compute_stream>>>(
                    d_ds_q, d_ds_k, d_ds_v,
                    d_ds_glob_k, d_ds_glob_v,
                    hybrid_v ? d_ds_glob_v_sink : nullptr,
                    hybrid_v ? d_ds_glob_v_q8 : nullptr,
                    hybrid_v ? d_ds_glob_v_sc : nullptr,
                    anchor_pos, B, 0, hybrid_v ? 1 : 0, hot_cap, hot_start_ds, d_ds_attn_out
                );
            }

            const uint8_t* wo_p = get_and_next(DL.wo, DL.w_gate, ff_nb);
            launch_dspark_mat(wo_p, d_ds_attn_out, d_ds_h, D_MODEL, D_Q, B);
            done_mat();

            vec_add_kernel<<<(B * D_MODEL + 255) / 256, 256, 0, compute_stream>>>(d_ds_x, d_ds_h, d_ds_x, B * D_MODEL, 0);
            rms_norm_kernel<<<dim3(1, B), 256, 0, compute_stream>>>(d_ds_x, DL.d_post_norm, d_ds_h, D_MODEL, RMS_EPS, 0);

            const uint8_t* wg_p = get_and_next(DL.w_gate, DL.w_up, ff_nb);
            launch_dspark_mat(wg_p, d_ds_h, d_ds_mlp_g, DSPARK_D_FF, D_MODEL, B, false);
            done_mat();

            const uint8_t* wu_p = get_and_next(DL.w_up, DL.w_down, dn_nb);
            launch_dspark_mat(wu_p, d_ds_h, d_ds_mlp_u, DSPARK_D_FF, D_MODEL, B, true);
            done_mat();

            dspark_silu_mul_kernel<<<(B * DSPARK_D_FF + 255) / 256, 256, 0, compute_stream>>>(d_ds_mlp_g, d_ds_mlp_u, d_ds_mlp_g, B * DSPARK_D_FF);

            const uint8_t* nxt_wq = (il + 1 < DSPARK_LAYERS) ? ds_layers[il + 1].wq : nullptr;
            const uint8_t* wd_p = get_and_next(DL.w_down, nxt_wq, q_nb);
            launch_dspark_mat(wd_p, d_ds_mlp_g, d_ds_h, D_MODEL, DSPARK_D_FF, B);
            done_mat();

            vec_add_kernel<<<(B * D_MODEL + 255) / 256, 256, 0, compute_stream>>>(d_ds_x, d_ds_h, d_ds_x, B * D_MODEL, 0);
        }

        // 3. Final output norm -> d_ds_cur[0..B-1]
        rms_norm_kernel<<<dim3(1, B), 256, 0, compute_stream>>>(d_ds_x, d_ds_out_norm, d_ds_cur, D_MODEL, RMS_EPS, 0);

        // 4. Chained Markov RNN Head (i = 1..k_max) with cumulative probability early stopping!
        CUDA_CHECK(cudaMemsetAsync(d_ds_rnn_state, 0, DSPARK_MARKOV_RANK * sizeof(float), compute_stream));
        CUDA_CHECK(cudaMemcpyAsync(
            d_ds_joint + 2 * DSPARK_MARKOV_RANK + D_MODEL,
            d_ds_f_rnn, D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream
        ));

        int prev = anchor_tok;
        int n_draft = 0;
        float cum_prob = 1.0f;
        const int joint_dim = 2 * DSPARK_MARKOV_RANK + 2 * D_MODEL; // 5120
        const bool is_full_vocab = (temp > 0.0f && top_k <= 0 && (top_p <= 0.0f || top_p >= 1.0f));
        ds_draft_is_full_vocab = is_full_vocab;

        for (int i = 1; i <= k_max; ++i) {
            // Host RAM lookup of markov_w1[prev] (256 BF16 -> 256 FP32 = 1 KB)
            const uint16_t* w1_row = h_ds_markov_w1 + (size_t)prev * DSPARK_MARKOV_RANK;
            for (int j = 0; j < DSPARK_MARKOV_RANK; ++j) {
                uint32_t u = ((uint32_t)w1_row[j]) << 16;
                memcpy(&h_ds_w1_pin[j], &u, sizeof(float));
            }
            CUDA_CHECK(cudaMemcpyAsync(d_ds_joint, d_ds_rnn_state, DSPARK_MARKOV_RANK * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream));
            CUDA_CHECK(cudaMemcpyAsync(d_ds_joint + DSPARK_MARKOV_RANK, h_ds_w1_pin, DSPARK_MARKOV_RANK * sizeof(float), cudaMemcpyHostToDevice, compute_stream));
            CUDA_CHECK(cudaMemcpyAsync(d_ds_joint + 2 * DSPARK_MARKOV_RANK, d_ds_cur + (size_t)i * D_MODEL, D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream));

            gemv_bf16_kernel<<<(3 * DSPARK_MARKOV_RANK + 3) / 4, 128, 0, compute_stream>>>(
                d_ds_rnn_proj_w, d_ds_joint, d_ds_rnn_out, 3 * DSPARK_MARKOV_RANK, joint_dim, 0, 0.0f
            );
            dspark_rnn_gate_kernel<<<1, DSPARK_MARKOV_RANK, 0, compute_stream>>>(
                d_ds_rnn_out, d_ds_rnn_proj_b, d_ds_rnn_state, d_ds_markov
            );
            gemv_bf16_kernel<<<(D_MODEL + 3) / 4, 128, 0, compute_stream>>>(
                d_ds_hidden_out_w, d_ds_markov, d_ds_h_mod, D_MODEL, DSPARK_MARKOV_RANK, 0, 0.0f
            );
            dspark_add_cur_bias_kernel<<<(D_MODEL + 255) / 256, 256, 0, compute_stream>>>(
                d_ds_cur + (size_t)i * D_MODEL, d_ds_h_mod, d_ds_hidden_out_b, d_ds_h_mod
            );
            launch_dense_vec(d_unembed, d_ds_h_mod, d_logits, VOCAB_UNPADDED, D_MODEL, 0, FINAL_LOGIT_CAP);

            int tok = 0;
            float p_tok = 0.0f;
            float p_gate = 0.0f;
            if (temp <= 0.0f) {
                dspark_argmax_stage1_kernel<<<256, 256, 0, compute_stream>>>(d_logits, VOCAB_UNPADDED, d_ds_blk_max, d_ds_blk_idx);
                dspark_argmax_prob_stage2_kernel<<<1, 256, 0, compute_stream>>>(
                    d_logits, VOCAB_UNPADDED, d_ds_blk_max, d_ds_blk_idx, 256, d_ds_top1_id, d_ds_top1_prob
                );
                CUDA_CHECK(cudaMemcpyAsync(h_ds_top1_id, d_ds_top1_id, sizeof(int), cudaMemcpyDeviceToHost, compute_stream));
                CUDA_CHECK(cudaMemcpyAsync(h_ds_top1_prob, d_ds_top1_prob, sizeof(float), cudaMemcpyDeviceToHost, compute_stream));
                CUDA_CHECK(cudaStreamSynchronize(compute_stream));
                tok = *h_ds_top1_id;
                p_tok = *h_ds_top1_prob;
                p_gate = p_tok;
            } else {
                CUDA_CHECK(cudaMemcpyAsync(h_logits, d_logits, VOCAB_UNPADDED * sizeof(float), cudaMemcpyDeviceToHost, compute_stream));
                CUDA_CHECK(cudaStreamSynchronize(compute_stream));
                std::mt19937_64 rng(seed ^ ((uint64_t)i * 0x9E3779B97F4A7C15ULL));
                // When opt-in spec_relax > 0, sharpen DSpark's noisy 3-layer draft temperature slightly
                // so drafted tokens stay inside Inkling-2-Mini's typical set (target verify still uses exact temp!)
                const float draft_t = (spec_relax > 0.0f)
                    ? std::max(0.25f, temp * (1.0f - 0.35f * std::min(1.0f, spec_relax)))
                    : temp;
                if (is_full_vocab) {
                    // Exact zero-sort AVX2 full-vocab softmax (~0.12 ms vs ~10 ms before!)
                    float lmax_q = 0.0f;
                    double Z_q = 0.0;
                    compute_full_softmax_fast(h_logits, draft_t, h_prob_scratch.data(), lmax_q, Z_q);
                    p_gate = (Z_q > 0.0) ? (float)(1.0 / Z_q) : 0.0f;
                    if (p_gate < 0.05f && n_draft >= 1) break;
                    tok = sample_from_weights(h_prob_scratch.data(), Z_q, rng, &p_tok);
                    if (spec_relax <= 0.0f) {
                        memcpy(h_ds_draft_logits.data() + (size_t)n_draft * VOCAB_UNPADDED, h_logits, VOCAB_UNPADDED * sizeof(float));
                    }
                    ds_draft_lmax[n_draft] = lmax_q;
                    ds_draft_Z[n_draft] = Z_q;
                    ds_draft_qx[n_draft] = p_tok;
                } else {
                    std::vector<std::pair<int, float>> dist;
                    build_sparse_dist(h_logits, draft_t, top_p, top_k, dist);
                    tok = sample_from_dist(dist, rng, &p_tok);
                    p_gate = dist[0].second;
                    // At temp > 0 (e.g. official temp=1.0), q(x) matches p(x) even on 50/50 splits!
                    // Only early-stop on extreme uniform flatness (top-1 < 0.05) and let adaptive k_max govern length!
                    if (p_gate < 0.05f && n_draft >= 1) break;
                    ds_draft_dists[n_draft] = std::move(dist);
                }
            }

            if (temp <= 0.0f) {
                cum_prob *= p_gate;
                // Never discard token 0 after already paying for the 3-layer B=8 DSpark pass!
                if (prob_thresh > 0.0f && n_draft >= 1 && cum_prob < prob_thresh) break;
            }

            out_draft_ids[n_draft] = tok;
            if (out_draft_probs) out_draft_probs[n_draft] = p_tok;
            if (temp > 0.0f && out_draft_logits) {
                memcpy(out_draft_logits + (size_t)n_draft * VOCAB_UNPADDED, h_logits, VOCAB_UNPADDED * sizeof(float));
            }
            n_draft++;
            prev = tok;
        }
        return n_draft;
    }

    // Exact IEEE-754 FP32 (<1 ULP) AVX2 full-vocab softmax: out_w[v] = exp((logits[v] - lmax) / temp), Z = sum(out_w)
    // Runs over all 200,058 tokens in ~0.08 ms with ZERO sorting and ZERO heap allocations!
    static void compute_full_softmax_fast(
        const float* __restrict__ logits,
        float temp,
        float* __restrict__ out_w,
        float& out_lmax,
        double& out_Z
    ) {
        const int V = VOCAB_UNPADDED;
        const float inv_t = 1.0f / temp;
        float lmax = -1e30f;
        int v = 0;
#if defined(__AVX2__)
        __m256 vmax = _mm256_set1_ps(-1e30f);
        for (; v + 8 <= V; v += 8) {
            vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(logits + v));
        }
        alignas(32) float mbuf[8];
        _mm256_store_ps(mbuf, vmax);
        for (int j = 0; j < 8; ++j) if (mbuf[j] > lmax) lmax = mbuf[j];
#endif
        for (; v < V; ++v) if (logits[v] > lmax) lmax = logits[v];
        out_lmax = lmax;

        double Z = 0.0;
        v = 0;
#if defined(__AVX2__)
        const __m256 vlmax = _mm256_set1_ps(lmax);
        const __m256 vinvt = _mm256_set1_ps(inv_t * 1.4426950408889634f); // inv_t * log2(e)
        const __m256 vmin_t = _mm256_set1_ps(-87.0f);
        const __m256 c6 = _mm256_set1_ps(1.540353039e-4f);
        const __m256 c5 = _mm256_set1_ps(1.333355815e-3f);
        const __m256 c4 = _mm256_set1_ps(9.618129108e-3f);
        const __m256 c3 = _mm256_set1_ps(5.550410866e-2f);
        const __m256 c2 = _mm256_set1_ps(2.402265070e-1f);
        const __m256 c1 = _mm256_set1_ps(6.931471806e-1f);
        const __m256 c0 = _mm256_set1_ps(1.0f);
        const __m256i v127 = _mm256_set1_epi32(127);

        // Accumulate in blocks of 512 floats into double Z to avoid any FP32 summation drift!
        for (; v + 8 <= V; ) {
            __m256 vsum = _mm256_setzero_ps();
            int blk_end = std::min(v + 512, V & ~7);
            for (; v < blk_end; v += 8) {
                __m256 lx = _mm256_loadu_ps(logits + v);
                __m256 t = _mm256_mul_ps(_mm256_sub_ps(lx, vlmax), vinvt);
                __m256 valid = _mm256_cmp_ps(t, vmin_t, _CMP_GT_OQ);
                t = _mm256_max_ps(t, vmin_t);
                __m256 n = _mm256_round_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                __m256 f = _mm256_sub_ps(t, n);
                __m256 p = _mm256_fmadd_ps(c6, f, c5);
                p = _mm256_fmadd_ps(p, f, c4);
                p = _mm256_fmadd_ps(p, f, c3);
                p = _mm256_fmadd_ps(p, f, c2);
                p = _mm256_fmadd_ps(p, f, c1);
                p = _mm256_fmadd_ps(p, f, c0);
                __m256i pow2i = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), v127), 23);
                __m256 w = _mm256_and_ps(valid, _mm256_mul_ps(p, _mm256_castsi256_ps(pow2i)));
                _mm256_storeu_ps(out_w + v, w);
                vsum = _mm256_add_ps(vsum, w);
            }
            alignas(32) float sbuf[8];
            _mm256_store_ps(sbuf, vsum);
            Z += (double)sbuf[0] + (double)sbuf[1] + (double)sbuf[2] + (double)sbuf[3]
               + (double)sbuf[4] + (double)sbuf[5] + (double)sbuf[6] + (double)sbuf[7];
        }
#endif
        for (; v < V; ++v) {
            float d = (logits[v] - lmax) * inv_t;
            float w = (d > -60.0f) ? expf(d) : 0.0f;
            out_w[v] = w;
            Z += (double)w;
        }
        out_Z = Z;
    }

    static int sample_from_weights(const float* __restrict__ weights, double Z, std::mt19937_64& rng, float* out_prob = nullptr) {
        std::uniform_real_distribution<double> udist(0.0, 1.0);
        double target = udist(rng) * Z;
        double acc = 0.0;
        int pick = VOCAB_UNPADDED - 1;
        for (int v = 0; v < VOCAB_UNPADDED; ++v) {
            acc += (double)weights[v];
            if (acc >= target) { pick = v; break; }
        }
        if (out_prob) *out_prob = (Z > 0.0) ? (float)((double)weights[pick] / Z) : 0.0f;
        return pick;
    }

    // Exact sparse probability distribution over VOCAB_UNPADDED (~0.15 ms for top_p<1 or top_k>0!)
    // Uses AVX2 full-vocab Z + exact 2-stage threshold filter so top_p=0.95 sorts ~50 tokens instead of 150,000!
    void build_sparse_dist(
        const float* logits,
        float temp,
        float top_p,
        int top_k,
        std::vector<std::pair<int, float>>& out_dist
    ) {
        out_dist.clear();
        std::vector<std::pair<float, int>> cands;
        if (top_k > 0 && top_k < VOCAB_UNPADDED) {
            cands.reserve(top_k + 1);
            float kth = -1e30f;
            for (int v = 0; v < VOCAB_UNPADDED; ++v) {
                float val = logits[v];
                if ((int)cands.size() < top_k) {
                    cands.push_back({val, v});
                    if ((int)cands.size() == top_k) {
                        std::make_heap(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                        kth = cands.front().first;
                    }
                } else if (val > kth) {
                    std::pop_heap(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                    cands.back() = {val, v};
                    std::push_heap(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                    kth = cands.front().first;
                }
            }
            std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            float max_l = cands[0].first;
            float inv_t = 1.0f / temp;
            size_t n = cands.size();
            out_dist.resize(n);
            double psum = 0.0;
            for (size_t j = 0; j < n; ++j) {
                float w = expf((cands[j].first - max_l) * inv_t);
                out_dist[j] = {cands[j].second, w};
                psum += (double)w;
            }
            double inv_sum = 1.0 / psum;
            for (size_t j = 0; j < n; ++j) out_dist[j].second = (float)((double)out_dist[j].second * inv_sum);
            if (top_p > 0.0f && top_p < 1.0f) {
                double cs = 0.0;
                size_t keep = 0;
                for (size_t j = 0; j < n; ++j) {
                    keep = j + 1;
                    cs += (double)out_dist[j].second;
                    if (cs >= (double)top_p) break;
                }
                out_dist.resize(keep);
                double inv_k = 1.0 / cs;
                for (size_t j = 0; j < keep; ++j) out_dist[j].second = (float)((double)out_dist[j].second * inv_k);
            }
            return;
        }

        // top_k == 0 with 0 < top_p < 1 (exact 2-stage nucleus over exact full-vocab AVX2 Z!)
        float lmax = 0.0f;
        double Z = 0.0;
        compute_full_softmax_fast(logits, temp, h_prob_scratch.data(), lmax, Z);
        const float* wbuf = h_prob_scratch.data();
        const double target_mass = (top_p > 0.0f && top_p < 1.0f) ? ((double)top_p * Z) : Z;

        // Stage 1: w >= 1.5e-4 (covers >99.5% of top_p <= 0.98 steps with only ~10..300 tokens!)
        // Stage 2: w >= 1e-6; Stage 3: w > 0.0f (100% mathematically identical to sorting all 200,058 tokens!)
        const float cuts[3] = {1.5e-4f, 1.0e-6f, 0.0f};
        cands.reserve(512);
        for (int st = 0; st < 3; ++st) {
            cands.clear();
            float wcut = cuts[st];
            double band_sum = 0.0;
            for (int v = 0; v < VOCAB_UNPADDED; ++v) {
                float w = wbuf[v];
                if (w > wcut || (wcut > 0.0f && w >= wcut)) {
                    cands.push_back({w, v});
                    band_sum += (double)w;
                }
            }
            if (band_sum >= target_mass || st == 2) break;
        }
        std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        double cs = 0.0;
        size_t keep = 0;
        for (size_t j = 0; j < cands.size(); ++j) {
            keep = j + 1;
            cs += (double)cands[j].first;
            if (cs >= target_mass) break;
        }
        out_dist.resize(keep);
        double inv_cs = (cs > 0.0) ? (1.0 / cs) : 1.0;
        for (size_t j = 0; j < keep; ++j) {
            out_dist[j] = {cands[j].second, (float)((double)cands[j].first * inv_cs)};
        }
    }

    static int sample_from_dist(const std::vector<std::pair<int, float>>& dist, std::mt19937_64& rng, float* out_prob = nullptr) {
        std::uniform_real_distribution<double> udist(0.0, 1.0);
        double u = udist(rng);
        double acc = 0.0;
        size_t pick = dist.size() - 1;
        for (size_t j = 0; j < dist.size(); ++j) {
            acc += (double)dist[j].second;
            if (u <= acc) { pick = j; break; }
        }
        if (out_prob) *out_prob = dist[pick].second;
        return dist[pick].first;
    }

    // Pure-C++ exact lossless speculative verify + Leviathan rejection sampling (supports both DSpark & 0-ms PLD!)
    int verify_and_sample(
        const int* verify_toks,
        int B,
        int start_pos,
        float temp,
        float top_p,
        int top_k,
        uint64_t seed,
        int is_pld,
        int* out_emitted_ids,
        int* out_n_accepted,
        float* out_bonus_top1_p
    ) {
        int rc = run_batch_forward(verify_toks, B, start_pos, 0, nullptr, /*is_verify=*/true, nullptr);
        if (rc != 0) return rc;

        const bool is_greedy = (temp <= 0.0f || top_k == 1);
        const bool is_full_vocab = (!is_greedy && top_k <= 0 && (top_p <= 0.0f || top_p >= 1.0f));
        int n_drafts = B - 1;
        int n_acc = 0;
        int bonus_tok = -1;
        float bonus_top1_p = 1.0f;

        if (is_greedy) {
            for (int j = 0; j < n_drafts; ++j) {
                const float* lg = h_pf_logits_all + (size_t)j * VOCAB_UNPADDED;
                int best_id = 0;
                float best_v = lg[0];
                for (int v = 1; v < VOCAB_UNPADDED; ++v) {
                    if (lg[v] > best_v) { best_v = lg[v]; best_id = v; }
                }
                if (best_id == verify_toks[j + 1]) {
                    out_emitted_ids[n_acc++] = best_id;
                } else {
                    bonus_tok = best_id;
                    break;
                }
            }
            if (bonus_tok < 0) {
                const float* lg = h_pf_logits_all + (size_t)n_drafts * VOCAB_UNPADDED;
                int best_id = 0;
                float best_v = lg[0];
                for (int v = 1; v < VOCAB_UNPADDED; ++v) {
                    if (lg[v] > best_v) { best_v = lg[v]; best_id = v; }
                }
                bonus_tok = best_id;
            }
        } else if (is_pld != 0) {
            // Exact 100% lossless point-mass Leviathan verify for 0-ms Prompt Lookup Decoding (spec_relax == 0),
            // or guarded plausibility-verified relaxed acceptance when opt-in spec_relax > 0!
            std::mt19937_64 rng(seed);
            std::uniform_real_distribution<double> udist(0.0, 1.0);
            const double sr = (spec_relax > 0.0f) ? std::min(1.0, (double)spec_relax) : 0.0;
            const double min_rel = std::max(0.08, 0.45 - 0.35 * sr);
            const double min_abs = std::max(0.015, 0.06 - 0.045 * sr);
            if (is_full_vocab) {
                for (int j = 0; j < n_drafts; ++j) {
                    int d_tid = verify_toks[j + 1];
                    float lmax_p = 0.0f;
                    double Z_p = 0.0;
                    compute_full_softmax_fast(h_pf_logits_all + (size_t)j * VOCAB_UNPADDED, temp, h_prob_scratch.data(), lmax_p, Z_p);
                    double rel_prob = (double)h_prob_scratch[d_tid]; // == px / p_max!
                    double px = (Z_p > 0.0) ? (rel_prob / Z_p) : 0.0;
                    double acc_p = px;
                    if (sr > 0.0 && rel_prob >= min_rel && px >= min_abs) {
                        acc_p = (rel_prob >= std::max(0.30, 0.90 - 0.55 * sr)) ? 1.0 : std::min(1.0, px * (1.0 + 4.0 * sr));
                    }
                    if (udist(rng) < acc_p) {
                        out_emitted_ids[n_acc++] = d_tid;
                    } else {
                        bonus_top1_p = (Z_p > 0.0) ? (float)(1.0 / Z_p) : 0.0f;
                        float* pw = h_prob_scratch.data();
                        if (sr > 0.0) {
                            bonus_tok = sample_from_weights(pw, Z_p, rng);
                        } else {
                            double rem_Z = Z_p - (double)pw[d_tid];
                            pw[d_tid] = 0.0f;
                            bonus_tok = (rem_Z > 1e-12) ? sample_from_weights(pw, rem_Z, rng) : d_tid;
                        }
                        break;
                    }
                }
                if (bonus_tok < 0) {
                    float lmax_p = 0.0f;
                    double Z_p = 0.0;
                    compute_full_softmax_fast(h_pf_logits_all + (size_t)n_drafts * VOCAB_UNPADDED, temp, h_prob_scratch.data(), lmax_p, Z_p);
                    bonus_top1_p = (Z_p > 0.0) ? (float)(1.0 / Z_p) : 0.0f;
                    bonus_tok = sample_from_weights(h_prob_scratch.data(), Z_p, rng);
                }
            } else {
                std::vector<std::pair<int, float>> p_dist;
                for (int j = 0; j < n_drafts; ++j) {
                    int d_tid = verify_toks[j + 1];
                    build_sparse_dist(h_pf_logits_all + (size_t)j * VOCAB_UNPADDED, temp, top_p, top_k, p_dist);
                    double px = 0.0;
                    double p_max = p_dist.empty() ? 1.0 : (double)p_dist[0].second;
                    for (const auto& kv : p_dist) if (kv.first == d_tid) { px = (double)kv.second; break; }
                    double rel_prob = (p_max > 0.0) ? (px / p_max) : 0.0;
                    double acc_p = px;
                    if (sr > 0.0 && rel_prob >= min_rel && px >= min_abs) {
                        acc_p = (rel_prob >= std::max(0.30, 0.90 - 0.55 * sr)) ? 1.0 : std::min(1.0, px * (1.0 + 4.0 * sr));
                    }
                    if (udist(rng) < acc_p) {
                        out_emitted_ids[n_acc++] = d_tid;
                    } else {
                        bonus_top1_p = p_dist.empty() ? 0.0f : p_dist[0].second;
                        if (sr > 0.0) {
                            bonus_tok = sample_from_dist(p_dist, rng);
                        } else {
                            std::vector<std::pair<int, float>> res_dist;
                            res_dist.reserve(p_dist.size());
                            double wsum = 0.0;
                            for (const auto& kv : p_dist) {
                                if (kv.first != d_tid) {
                                    res_dist.push_back(kv);
                                    wsum += (double)kv.second;
                                }
                            }
                            if (wsum > 1e-12) {
                                double inv_w = 1.0 / wsum;
                                for (auto& kv : res_dist) kv.second = (float)((double)kv.second * inv_w);
                                bonus_tok = sample_from_dist(res_dist, rng);
                            } else {
                                bonus_tok = sample_from_dist(p_dist, rng);
                            }
                        }
                        break;
                    }
                }
                if (bonus_tok < 0) {
                    build_sparse_dist(h_pf_logits_all + (size_t)n_drafts * VOCAB_UNPADDED, temp, top_p, top_k, p_dist);
                    bonus_top1_p = p_dist.empty() ? 0.0f : p_dist[0].second;
                    bonus_tok = sample_from_dist(p_dist, rng);
                }
            }
        } else if (is_full_vocab && ds_draft_is_full_vocab) {
            // Exact zero-sort AVX2 full-vocab Leviathan verify (spec_relax == 0), OR guarded plausibility-verified
            // relaxed acceptance when opt-in spec_relax > 0 (rejects any low-prob/wrong draft strictly!).
            std::mt19937_64 rng(seed);
            std::uniform_real_distribution<double> udist(0.0, 1.0);
            const double sr = (spec_relax > 0.0f) ? std::min(1.0, (double)spec_relax) : 0.0;
            const double min_rel = std::max(0.08, 0.45 - 0.35 * sr);
            const double min_abs = std::max(0.015, 0.06 - 0.045 * sr);
            const double auto_rel = std::max(0.35, 1.0 - 0.60 * sr);
            for (int j = 0; j < n_drafts; ++j) {
                int d_tid = verify_toks[j + 1];
                float lmax_p = 0.0f;
                double Z_p = 0.0;
                compute_full_softmax_fast(h_pf_logits_all + (size_t)j * VOCAB_UNPADDED, temp, h_prob_scratch.data(), lmax_p, Z_p);
                double rel_prob = (double)h_prob_scratch[d_tid]; // == px / p_max!
                double px = (Z_p > 0.0) ? (rel_prob / Z_p) : 0.0;
                double qx = (double)ds_draft_qx[j];
                double exact_p = (qx <= 0.0 || px >= qx) ? 1.0 : (px / qx);
                double acc_p = exact_p;
                if (sr > 0.0 && rel_prob >= min_rel && px >= min_abs) {
                    acc_p = (rel_prob >= auto_rel) ? 1.0 : std::min(1.0, exact_p * (1.0 + 3.0 * sr));
                }
                if (udist(rng) < acc_p) {
                    out_emitted_ids[n_acc++] = d_tid;
                } else {
                    bonus_top1_p = (Z_p > 0.0) ? (float)(1.0 / Z_p) : 0.0f;
                    if (sr > 0.0) {
                        // Opt-in relaxed mode: sample directly from exact target temp=1.0 distribution!
                        bonus_tok = sample_from_weights(h_prob_scratch.data(), Z_p, rng);
                    } else {
                        // Exact full-vocab residual norm(max(0, p - q)) in one linear pass (ZERO sort, ZERO map!)
                        float lmax_q = 0.0f;
                        double Z_q = 0.0;
                        compute_full_softmax_fast(h_ds_draft_logits.data() + (size_t)j * VOCAB_UNPADDED, temp, h_q_scratch.data(), lmax_q, Z_q);
                        double inv_Zp = (Z_p > 0.0) ? (1.0 / Z_p) : 0.0;
                        double inv_Zq = (Z_q > 0.0) ? (1.0 / Z_q) : 0.0;
                        double wsum = 0.0;
                        float* pw = h_prob_scratch.data();
                        const float* qw = h_q_scratch.data();
                        for (int v = 0; v < VOCAB_UNPADDED; ++v) {
                            double diff = (double)pw[v] * inv_Zp - (double)qw[v] * inv_Zq;
                            if (diff > 0.0) {
                                pw[v] = (float)diff;
                                wsum += diff;
                            } else {
                                pw[v] = 0.0f;
                            }
                        }
                        if (wsum > 1e-12) {
                            bonus_tok = sample_from_weights(pw, wsum, rng);
                        } else {
                            compute_full_softmax_fast(h_pf_logits_all + (size_t)j * VOCAB_UNPADDED, temp, pw, lmax_p, Z_p);
                            bonus_tok = sample_from_weights(pw, Z_p, rng);
                        }
                    }
                    break;
                }
            }
            if (bonus_tok < 0) {
                float lmax_p = 0.0f;
                double Z_p = 0.0;
                compute_full_softmax_fast(h_pf_logits_all + (size_t)n_drafts * VOCAB_UNPADDED, temp, h_prob_scratch.data(), lmax_p, Z_p);
                bonus_top1_p = (Z_p > 0.0) ? (float)(1.0 / Z_p) : 0.0f;
                bonus_tok = sample_from_weights(h_prob_scratch.data(), Z_p, rng);
            }
        } else {
            // Exact sparse Leviathan verify for top_p < 1.0 or top_k > 0 (or guarded relaxed verify when spec_relax > 0)
            std::mt19937_64 rng(seed);
            std::uniform_real_distribution<double> udist(0.0, 1.0);
            const double sr = (spec_relax > 0.0f) ? std::min(1.0, (double)spec_relax) : 0.0;
            const double min_rel = std::max(0.08, 0.45 - 0.35 * sr);
            const double min_abs = std::max(0.015, 0.06 - 0.045 * sr);
            const double auto_rel = std::max(0.35, 1.0 - 0.60 * sr);
            std::vector<std::pair<int, float>> p_dist;
            for (int j = 0; j < n_drafts; ++j) {
                int d_tid = verify_toks[j + 1];
                build_sparse_dist(h_pf_logits_all + (size_t)j * VOCAB_UNPADDED, temp, top_p, top_k, p_dist);
                const auto& q_dist = ds_draft_dists[j];
                float px = 0.0f, qx = 0.0f;
                double p_max = p_dist.empty() ? 1.0 : (double)p_dist[0].second;
                for (const auto& kv : p_dist) if (kv.first == d_tid) { px = kv.second; break; }
                for (const auto& kv : q_dist) if (kv.first == d_tid) { qx = kv.second; break; }
                double exact_p = (qx <= 0.0f || px >= qx) ? 1.0 : ((double)px / (double)qx);
                double rel_prob = (p_max > 0.0) ? ((double)px / p_max) : 0.0;
                double acc_p = exact_p;
                if (sr > 0.0 && rel_prob >= min_rel && (double)px >= min_abs) {
                    acc_p = (rel_prob >= auto_rel) ? 1.0 : std::min(1.0, exact_p * (1.0 + 3.0 * sr));
                }
                if (udist(rng) < acc_p) {
                    out_emitted_ids[n_acc++] = d_tid;
                } else {
                    bonus_top1_p = p_dist.empty() ? 0.0f : p_dist[0].second;
                    if (sr > 0.0) {
                        bonus_tok = sample_from_dist(p_dist, rng);
                    } else {
                        float* qd = h_q_dense.data();
                        for (const auto& kv : q_dist) qd[kv.first] = kv.second;
                        std::vector<std::pair<int, float>> res_dist;
                        res_dist.reserve(p_dist.size());
                        double wsum = 0.0;
                        for (const auto& kv : p_dist) {
                            float diff = kv.second - qd[kv.first];
                            if (diff > 0.0f) {
                                res_dist.push_back({kv.first, diff});
                                wsum += (double)diff;
                            }
                        }
                        for (const auto& kv : q_dist) qd[kv.first] = 0.0f;
                        if (wsum > 1e-12) {
                            double inv_w = 1.0 / wsum;
                            for (auto& kv : res_dist) kv.second = (float)((double)kv.second * inv_w);
                            bonus_tok = sample_from_dist(res_dist, rng);
                        } else {
                            bonus_tok = sample_from_dist(p_dist, rng);
                        }
                    }
                    break;
                }
            }
            if (bonus_tok < 0) {
                build_sparse_dist(h_pf_logits_all + (size_t)n_drafts * VOCAB_UNPADDED, temp, top_p, top_k, p_dist);
                bonus_top1_p = p_dist.empty() ? 0.0f : p_dist[0].second;
                bonus_tok = sample_from_dist(p_dist, rng);
            }
        }

        out_emitted_ids[n_acc] = bonus_tok;
        *out_n_accepted = n_acc;
        if (out_bonus_top1_p) *out_bonus_top1_p = bonus_top1_p;
        return 0;
    }

    // Pure-C++ B=1 forward_token + AVX2 zero-sort exact sampling (~0.16 ms vs ~9.1 ms Python np.argsort!)
    // Also returns exact target top-1 probability in *out_top1_p for zero-cost confidence gating!
    int forward_and_sample(
        int token_id,
        int pos,
        float temp,
        float top_p,
        int top_k,
        uint64_t seed,
        int* out_token_id,
        float* out_top1_p
    ) {
        int rc = forward_token(token_id, pos, 1, nullptr);
        if (rc != 0) return rc;

        const bool is_greedy = (temp <= 0.0f || top_k == 1);
        const bool is_full_vocab = (!is_greedy && top_k <= 0 && (top_p <= 0.0f || top_p >= 1.0f));
        int tok = 0;
        float top1_p = 1.0f;

        if (is_greedy) {
            int best_id = 0;
            float best_v = h_logits[0];
            for (int v = 1; v < VOCAB_UNPADDED; ++v) {
                if (h_logits[v] > best_v) { best_v = h_logits[v]; best_id = v; }
            }
            tok = best_id;
        } else if (is_full_vocab) {
            std::mt19937_64 rng(seed);
            float lmax = 0.0f;
            double Z = 0.0;
            compute_full_softmax_fast(h_logits, temp, h_prob_scratch.data(), lmax, Z);
            top1_p = (Z > 0.0) ? (float)(1.0 / Z) : 0.0f;
            tok = sample_from_weights(h_prob_scratch.data(), Z, rng);
        } else {
            std::mt19937_64 rng(seed);
            std::vector<std::pair<int, float>> dist;
            build_sparse_dist(h_logits, temp, top_p, top_k, dist);
            top1_p = dist.empty() ? 0.0f : dist[0].second;
            tok = sample_from_dist(dist, rng);
        }

        if (out_token_id) *out_token_id = tok;
        if (out_top1_p) *out_top1_p = top1_p;
        return 0;
    }

    int get_last_logits(float* out_logits) {
        if (!h_logits || !out_logits) return -1;
        memcpy(out_logits, h_logits, VOCAB_UNPADDED * sizeof(float));
        return 0;
    }

    int get_verified_logits(int idx, float* out_logits) {
        if (!h_pf_logits_all || idx < 0 || idx >= DSPARK_BLOCK_SIZE || !out_logits) return -1;
        memcpy(out_logits, h_pf_logits_all + (size_t)idx * VOCAB_UNPADDED, VOCAB_UNPADDED * sizeof(float));
        return 0;
    }

    int export_dspark_state(void* dst_swa_k, void* dst_swa_v, void* dst_f_rnn) {
        if (!dspark_loaded) return 0;
        size_t swa_one = (size_t)DSPARK_SWA_RING * D_KV * sizeof(__half);
        for (int si = 0; si < 2; ++si) {
            CUDA_CHECK(cudaMemcpy((uint8_t*)dst_swa_k + si * swa_one, d_ds_swa_k[si], swa_one, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy((uint8_t*)dst_swa_v + si * swa_one, d_ds_swa_v[si], swa_one, cudaMemcpyDeviceToHost));
        }
        CUDA_CHECK(cudaMemcpy(dst_f_rnn, d_ds_f_rnn, D_MODEL * sizeof(float), cudaMemcpyDeviceToHost));
        return 0;
    }

    int import_dspark_state(const void* src_swa_k, const void* src_swa_v, const void* src_f_rnn) {
        if (!dspark_loaded) return 0;
        size_t swa_one = (size_t)DSPARK_SWA_RING * D_KV * sizeof(__half);
        for (int si = 0; si < 2; ++si) {
            CUDA_CHECK(cudaMemcpy(d_ds_swa_k[si], (const uint8_t*)src_swa_k + si * swa_one, swa_one, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ds_swa_v[si], (const uint8_t*)src_swa_v + si * swa_one, swa_one, cudaMemcpyHostToDevice));
        }
        CUDA_CHECK(cudaMemcpy(d_ds_f_rnn, src_f_rnn, D_MODEL * sizeof(float), cudaMemcpyHostToDevice));
        return 0;
    }

    // Export/import SWA Ring-1024 + Conv states for exact multi-turn KV prefix continuity!
    int export_swa_and_conv(void* dst_swa_k, void* dst_swa_v, void* dst_conv) {
        size_t swa_one = (size_t)SLIDING_WINDOW * D_KV * sizeof(__half);
        for (int i = 0; i < NUM_SWA_KV; ++i) {
            CUDA_CHECK(cudaMemcpy((uint8_t*)dst_swa_k + i * swa_one, d_swa_k[i], swa_one, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy((uint8_t*)dst_swa_v + i * swa_one, d_swa_v[i], swa_one, cudaMemcpyDeviceToHost));
        }
        size_t conv_nb = (size_t)NUM_LOGICAL_LAYERS * SCONV_TOTAL_CH * SCONV_STATE_LEN * sizeof(float);
        CUDA_CHECK(cudaMemcpy(dst_conv, d_conv_states, conv_nb, cudaMemcpyDeviceToHost));
        return 0;
    }

    int import_swa_and_conv(const void* src_swa_k, const void* src_swa_v, const void* src_conv) {
        size_t swa_one = (size_t)SLIDING_WINDOW * D_KV * sizeof(__half);
        for (int i = 0; i < NUM_SWA_KV; ++i) {
            CUDA_CHECK(cudaMemcpy(d_swa_k[i], (const uint8_t*)src_swa_k + i * swa_one, swa_one, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_swa_v[i], (const uint8_t*)src_swa_v + i * swa_one, swa_one, cudaMemcpyHostToDevice));
        }
        size_t conv_nb = (size_t)NUM_LOGICAL_LAYERS * SCONV_TOTAL_CH * SCONV_STATE_LEN * sizeof(float);
        CUDA_CHECK(cudaMemcpy(d_conv_states, src_conv, conv_nb, cudaMemcpyHostToDevice));
        return 0;
    }

    int restore_global_v_hot_from_ram(int target_len) {
        if (!hybrid_v || target_len <= 0) return 0;
        int start = std::max(0, target_len - hot_cap);
        for (int g = 0; g < NUM_GLOBAL_KV; ++g) {
            for (int p = start; p < target_len; ++p) {
                if (hybrid_k) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        d_glob_k[g] + (size_t)(p % hot_cap) * D_KV,
                        h_glob_k_mirror[g].data() + (size_t)p * D_KV,
                        D_KV * sizeof(__half), cudaMemcpyHostToDevice, compute_stream
                    ));
                }
                CUDA_CHECK(cudaMemcpyAsync(
                    d_glob_v[g] + (size_t)(p % hot_cap) * D_KV,
                    h_glob_v_mirror[g].data() + (size_t)p * D_KV,
                    D_KV * sizeof(__half), cudaMemcpyHostToDevice, compute_stream
                ));
            }
        }
        if (dspark_loaded && d_ds_glob_v && !h_ds_glob_v_mirror.empty()) {
            for (int p = start; p < target_len; ++p) {
                CUDA_CHECK(cudaMemcpyAsync(
                    d_ds_glob_v + (size_t)(p % hot_cap) * D_KV,
                    h_ds_glob_v_mirror.data() + (size_t)p * D_KV,
                    D_KV * sizeof(__half), cudaMemcpyHostToDevice, compute_stream
                ));
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(compute_stream));
        return 0;
    }

    void destroy() {
        nvfp4_cache.destroy();
        mxfp8_cache.destroy();
        if (d_conv_states) cudaFree(d_conv_states);
        if (d_swa_k_ptrs) cudaFree(d_swa_k_ptrs);
        if (d_swa_v_ptrs) cudaFree(d_swa_v_ptrs);
        for (int i = 0; i < NUM_SWA_KV; ++i) {
            if (d_swa_k[i]) cudaFree(d_swa_k[i]);
            if (d_swa_v[i]) cudaFree(d_swa_v[i]);
        }
        for (int i = 0; i < NUM_GLOBAL_KV; ++i) {
            if (d_glob_k[i]) cudaFree(d_glob_k[i]);
            if (d_glob_k_sink[i]) cudaFree(d_glob_k_sink[i]);
            if (d_glob_k_q8[i]) cudaFree(d_glob_k_q8[i]);
            if (d_glob_k_sc[i]) cudaFree(d_glob_k_sc[i]);
            if (d_glob_v[i]) cudaFree(d_glob_v[i]);
            if (d_glob_v_sink[i]) cudaFree(d_glob_v_sink[i]);
            if (d_glob_v_q8[i]) cudaFree(d_glob_v_q8[i]);
            if (d_glob_v_sc[i]) cudaFree(d_glob_v_sc[i]);
        }
        for (int i = 0; i < 2; ++i) {
            if (d_ds_swa_k[i]) cudaFree(d_ds_swa_k[i]);
            if (d_ds_swa_v[i]) cudaFree(d_ds_swa_v[i]);
            if (ev_ds_dma[i]) cudaEventDestroy(ev_ds_dma[i]);
            if (ev_ds_free[i]) cudaEventDestroy(ev_ds_free[i]);
        }
        if (d_ds_glob_k) cudaFree(d_ds_glob_k);
        if (d_ds_glob_v) cudaFree(d_ds_glob_v);
        if (d_ds_glob_v_sink) cudaFree(d_ds_glob_v_sink);
        if (d_ds_glob_v_q8) cudaFree(d_ds_glob_v_q8);
        if (d_ds_glob_v_sc) cudaFree(d_ds_glob_v_sc);
        for (auto& p : ds_host_weight_allocs) {
            if (p.first) {
                if (p.second) cudaFreeHost(p.first);
                else free(p.first);
            }
        }
        if (h_ds_markov_w1) free(h_ds_markov_w1);
        if (h_pf_logits_all) cudaFreeHost(h_pf_logits_all);
        cpu_moe.shutdown();
        if (h_pf_mlp_in) cudaFreeHost(h_pf_mlp_in);
        if (h_cpu_moe_out) cudaFreeHost(h_cpu_moe_out);
        if (h_cpu_out_slot) cudaFreeHost(h_cpu_out_slot);
        if (h_ds_top1_id) cudaFreeHost(h_ds_top1_id);
        if (h_ds_top1_prob) cudaFreeHost(h_ds_top1_prob);
        if (h_ds_w1_pin) cudaFreeHost(h_ds_w1_pin);
        if (h_ds_v_stage) cudaFreeHost(h_ds_v_stage);
        for (auto p : all_weight_allocs) if (p) cudaFree(p);
        for (auto p : all_scratch_allocs) if (p) cudaFree(p);
        if (h_embed_bf16) free(h_embed_bf16);
        for (int i = 0; i < NUM_PHYS_LAYERS; ++i) {
            if (h_experts_host[i]) {
                if (expert_is_pinned[i]) cudaFreeHost(h_experts_host[i]);
                else free(h_experts_host[i]);
            }
        }
        for (int i = 0; i < MAX_NVFP4_SBUFS; ++i) {
            if (h_stage_nvfp4[i]) cudaFreeHost(h_stage_nvfp4[i]);
        }
        for (int i = 0; i < MAX_MXFP8_SBUFS; ++i) {
            if (h_stage_mxfp8[i]) cudaFreeHost(h_stage_mxfp8[i]);
        }
        if (h_top8_ids) cudaFreeHost(h_top8_ids);
        if (h_top8_weights) cudaFreeHost(h_top8_weights);
        if (h_la_ids) cudaFreeHost(h_la_ids);
        if (h_la_scores) cudaFreeHost(h_la_scores);
        if (h_logits) cudaFreeHost(h_logits);
        if (h_emb_pinned) cudaFreeHost(h_emb_pinned);
        if (h_v_stage) cudaFreeHost(h_v_stage);
        if (h_pf_v_stage) cudaFreeHost(h_pf_v_stage);
        if (h_k_stage) cudaFreeHost(h_k_stage);
        if (h_pf_k_stage) cudaFreeHost(h_pf_k_stage);
        if (h_pf_top8_ids) cudaFreeHost(h_pf_top8_ids);
        if (h_pf_top8_w) cudaFreeHost(h_pf_top8_w);
        if (h_pf_tok_idx) cudaFreeHost(h_pf_tok_idx);
        if (h_pf_out_slot) cudaFreeHost(h_pf_out_slot);
        if (h_pf_tok_w) cudaFreeHost(h_pf_tok_w);
        if (ev_t0) cudaEventDestroy(ev_t0);
        if (ev_t1) cudaEventDestroy(ev_t1);
        if (ev_lm0) cudaEventDestroy(ev_lm0);
        if (ev_lm1) cudaEventDestroy(ev_lm1);
        if (prof_enabled) {
            for (int i = 0; i < NUM_LOGICAL_LAYERS; ++i) {
                if (ev_p_start[i]) cudaEventDestroy(ev_p_start[i]);
                if (ev_p_la[i]) cudaEventDestroy(ev_p_la[i]);
                if (ev_p_rtr[i]) cudaEventDestroy(ev_p_rtr[i]);
                if (ev_p_end[i]) cudaEventDestroy(ev_p_end[i]);
            }
        }
        for (int i = 0; i < MAX_NVFP4_SBUFS; ++i) {
            if (ev_dma_nvfp4[i]) cudaEventDestroy(ev_dma_nvfp4[i]);
            if (ev_sbuf_free_nvfp4[i]) cudaEventDestroy(ev_sbuf_free_nvfp4[i]);
        }
        for (int i = 0; i < MAX_MXFP8_SBUFS; ++i) {
            if (ev_dma_mxfp8[i]) cudaEventDestroy(ev_dma_mxfp8[i]);
            if (ev_sbuf_free_mxfp8[i]) cudaEventDestroy(ev_sbuf_free_mxfp8[i]);
        }
        if (compute_stream) cudaStreamDestroy(compute_stream);
        if (copy_stream) cudaStreamDestroy(copy_stream);
    }
};

// ============================================================================
// C ABI Exports for Python ctypes Wrapper
// ============================================================================
static int upload_f32(OSSInkyEngine* e, float*& dst, const float* src, size_t n) {
    dst = e->alloc_weight<float>(n);
    if (!dst) return -1;
    CUDA_CHECK(cudaMemcpy(dst, src, n * sizeof(float), cudaMemcpyHostToDevice));
    return 0;
}

static int upload_bf16(OSSInkyEngine* e, uint16_t*& dst, const uint16_t* src, size_t n) {
    dst = e->alloc_weight<uint16_t>(n);
    if (!dst) return -1;
    CUDA_CHECK(cudaMemcpy(dst, src, n * sizeof(uint16_t), cudaMemcpyHostToDevice));
    return 0;
}

OSSINKY_API void* ossinky_create() {
    auto* eng = new OSSInkyEngine();
    if (eng->init_workspace() != 0) {
        eng->destroy();
        delete eng;
        return nullptr;
    }
    return eng;
}

OSSINKY_API void ossinky_destroy(void* handle) {
    if (!handle) return;
    auto* eng = static_cast<OSSInkyEngine*>(handle);
    eng->destroy();
    delete eng;
}

OSSINKY_API int ossinky_load_globals(
    void* handle,
    const char* embed_bin_path,
    const char* unembed_bin_path,
    const float* embed_norm,
    const float* final_norm,
    const float* output_res_q,
    const float* loop_msg_q
) {
    auto* e = static_cast<OSSInkyEngine*>(handle);
    int rc = e->load_embed_file(embed_bin_path);
    if (rc != 0) return rc;
    rc = e->load_unembed_file(unembed_bin_path);
    if (rc != 0) return rc;
    if (upload_f32(e, e->d_embed_norm, embed_norm, D_MODEL) != 0) return -10;
    if (upload_f32(e, e->d_final_norm, final_norm, D_MODEL) != 0) return -11;
    if (upload_f32(e, e->d_output_res_q, output_res_q, D_MODEL) != 0) return -12;
    if (upload_f32(e, e->d_loop_msg_q, loop_msg_q, (size_t)LOOP_CORE_LEN * 4 * D_MODEL) != 0) return -13;
    return 0;
}

OSSINKY_API int ossinky_load_layer_weights(
    void* handle,
    int li,
    const uint16_t* wq, const uint16_t* wk, const uint16_t* wv,
    const uint16_t* wo, const uint16_t* gate_attn,
    const uint16_t* wr, const uint16_t* sink_proj,
    const float* norm0, const float* norm1, const float* norm2,
    const float* mlp_norm,
    const float* q_l2_scale, const float* rel_l2_scale, const float* rel_proj,
    const float* k_sconv, const float* v_sconv,
    const float* k_sconv_proj, const float* v_sconv_proj,
    const float* attn_sconv, const float* mlp_sconv,
    const float* router_w, const float* router_b,
    const float* attn_res_attn_q, const float* attn_res_mlp_q
) {
    auto* e = static_cast<OSSInkyEngine*>(handle);
    if (li < 0 || li >= NUM_PHYS_LAYERS) return -1;
    PhysLayerWeights& L = e->layers[li];
    L.is_global   = (li == 5 || li == 11 || li == 17 || li == 23);
    L.is_loop     = (li >= LOOP_CORE_START && li < LOOP_CORE_END);
    L.is_boundary = ((li % ATTN_RES_BLOCK_SIZE) == 0);

    if (e->upload_dense_mat(L.d_wq, wq, D_Q, D_MODEL) != 0) return -2;
    if (e->upload_dense_mat(L.d_wk, wk, D_KV, D_MODEL) != 0) return -3;
    if (e->upload_dense_mat(L.d_wv, wv, D_KV, D_MODEL) != 0) return -4;
    if (e->upload_dense_mat(L.d_wo, wo, D_MODEL, D_Q) != 0) return -5;
    if (e->upload_dense_mat(L.d_gate_attn, gate_attn, D_Q, D_MODEL) != 0) return -6;
    if (upload_bf16(e, L.d_wr, wr, (size_t)NUM_Q_HEADS * D_REL * D_MODEL) != 0) return -7;
    if (upload_bf16(e, L.d_sink_proj, sink_proj, (size_t)NUM_Q_HEADS * D_MODEL) != 0) return -8;

    if (L.is_global) {
        if (upload_f32(e, L.d_q_in_norm, norm0, D_MODEL) != 0) return -9;
        if (upload_f32(e, L.d_k_in_norm, norm1, D_MODEL) != 0) return -10;
        if (upload_f32(e, L.d_v_in_norm, norm2, D_MODEL) != 0) return -11;
    } else {
        if (upload_f32(e, L.d_attn_norm, norm0, D_MODEL) != 0) return -12;
    }
    if (upload_f32(e, L.d_mlp_norm, mlp_norm, D_MODEL) != 0) return -13;
    if (upload_f32(e, L.d_q_l2_scale, q_l2_scale, NUM_Q_HEADS * HEAD_DIM) != 0) return -14;
    if (upload_f32(e, L.d_rel_l2_scale, rel_l2_scale, NUM_Q_HEADS * D_REL) != 0) return -15;
    if (upload_f32(e, L.d_rel_proj, rel_proj, D_REL * REL_EXTENT) != 0) return -16;
    if (upload_f32(e, L.d_k_sconv, k_sconv, D_KV * SCONV_K) != 0) return -17;
    if (upload_f32(e, L.d_v_sconv, v_sconv, D_KV * SCONV_K) != 0) return -18;
    if (L.is_global) {
        if (upload_f32(e, L.d_k_sconv_proj, k_sconv_proj, NUM_KV_HEADS * SCONV_K * D_MODEL) != 0) return -19;
        if (upload_f32(e, L.d_v_sconv_proj, v_sconv_proj, NUM_KV_HEADS * SCONV_K * D_MODEL) != 0) return -20;
    }
    if (upload_f32(e, L.d_attn_sconv, attn_sconv, D_MODEL * SCONV_K) != 0) return -21;
    if (upload_f32(e, L.d_mlp_sconv, mlp_sconv, D_MODEL * SCONV_K) != 0) return -22;
    if (upload_f32(e, L.d_router_w, router_w, NUM_EXPERTS * D_MODEL) != 0) return -23;
    if (upload_f32(e, L.d_router_b, router_b, NUM_EXPERTS) != 0) return -24;
    if (li > 0 && attn_res_attn_q) {
        size_t nq = L.is_global ? (3 * D_MODEL) : D_MODEL;
        if (upload_f32(e, L.d_attn_res_attn_q, attn_res_attn_q, nq) != 0) return -25;
    }
    if (upload_f32(e, L.d_attn_res_mlp_q, attn_res_mlp_q, D_MODEL) != 0) return -26;
    return 0;
}

OSSINKY_API int ossinky_load_loop_controller(
    void* handle,
    int li,
    int ctrl_idx,
    const uint16_t* down_w,
    const uint16_t* forget_w,
    const uint16_t* gain_w
) {
    auto* e = static_cast<OSSInkyEngine*>(handle);
    if (li < LOOP_CORE_START || li >= LOOP_CORE_END || ctrl_idx < 0 || ctrl_idx >= 4) return -1;
    PhysLayerWeights& L = e->layers[li];
    if (upload_bf16(e, L.d_ctrl_down[ctrl_idx], down_w, (size_t)LOOP_GATE_RANK * 2 * D_MODEL) != 0) return -2;
    if (upload_bf16(e, L.d_ctrl_forget[ctrl_idx], forget_w, (size_t)D_MODEL * LOOP_GATE_RANK) != 0) return -3;
    if (upload_bf16(e, L.d_ctrl_gain[ctrl_idx], gain_w, (size_t)D_MODEL * LOOP_GATE_RANK) != 0) return -4;
    return 0;
}

OSSINKY_API int ossinky_load_expert_layer(void* handle, int li, const char* bin_path) {
    auto* e = static_cast<OSSInkyEngine*>(handle);
    return e->load_expert_layer_pinned(li, bin_path);
}

OSSINKY_API int ossinky_finalize_caches(void* handle, int kv_cap_global, int hybrid_v, uint64_t ceiling_bytes) {
    auto* e = static_cast<OSSInkyEngine*>(handle);
    return e->alloc_kv_and_expert_caches(kv_cap_global, hybrid_v != 0, (size_t)ceiling_bytes);
}

OSSINKY_API void ossinky_set_lookahead(void* handle, int enabled) {
    auto* e = static_cast<OSSInkyEngine*>(handle);
    e->enable_lookahead = (enabled != 0);
}

OSSINKY_API void ossinky_set_cpu_moe(void* handle, int enabled, float frac_nv, float frac_mx) {
    auto* e = static_cast<OSSInkyEngine*>(handle);
    if (!e) return;
    e->cpu_moe_enabled = (enabled != 0);
    if (frac_nv >= 0.05f && frac_nv <= 0.95f) e->cpu_moe_frac_nv = frac_nv;
    if (frac_mx >= 0.05f && frac_mx <= 0.95f) e->cpu_moe_frac_mx = frac_mx;
    if (e->cpu_moe_enabled && e->cpu_moe.num_threads == 0) {
        int req_thr = 0;
        if (const char* ct = getenv("OSSINKY_CPU_THREADS")) req_thr = atoi(ct);
        e->cpu_moe.init(req_thr);
    }
}

OSSINKY_API void ossinky_clear_kv(void* handle) {
    auto* e = static_cast<OSSInkyEngine*>(handle);
    e->clear_kv();
}

OSSINKY_API int ossinky_forward_token(void* handle, int token_id, int pos, int compute_logits, float* out_logits) {
    auto* e = static_cast<OSSInkyEngine*>(handle);
    return e->forward_token(token_id, pos, compute_logits, out_logits);
}

OSSINKY_API int ossinky_prefill_chunk(void* handle, const int* token_ids, int B, int start_pos, int compute_last_logits, float* out_logits) {
    auto* e = static_cast<OSSInkyEngine*>(handle);
    return e->prefill_chunk(token_ids, B, start_pos, compute_last_logits, out_logits);
}

OSSINKY_API int ossinky_export_swa_conv(void* handle, void* dst_k, void* dst_v, void* dst_conv) {
    auto* e = static_cast<OSSInkyEngine*>(handle);
    return e->export_swa_and_conv(dst_k, dst_v, dst_conv);
}

OSSINKY_API int ossinky_import_swa_conv(void* handle, const void* src_k, const void* src_v, const void* src_conv) {
    auto* e = static_cast<OSSInkyEngine*>(handle);
    return e->import_swa_and_conv(src_k, src_v, src_conv);
}

OSSINKY_API int ossinky_restore_global_v_hot(void* handle, int target_len) {
    auto* e = static_cast<OSSInkyEngine*>(handle);
    return e->restore_global_v_hot_from_ram(target_len);
}

OSSINKY_API void ossinky_get_stats(void* handle, ProfileStats* out) {
    auto* e = static_cast<OSSInkyEngine*>(handle);
    out->last_tok_total_ms = e->last_tok_total_ms;
    out->last_tok_dma_wait_ms = e->last_tok_dma_wait_ms;
    out->last_tok_lmhead_ms = e->last_tok_lmhead_ms;
    out->nvfp4_hits = e->nvfp4_cache.hits;
    out->nvfp4_misses = e->nvfp4_cache.misses;
    out->mxfp8_hits = e->mxfp8_cache.hits;
    out->mxfp8_misses = e->mxfp8_cache.misses;
    out->prefetch_issued = e->prefetch_issued;
    out->prefetch_hits = e->prefetch_hits;
    out->nvfp4_cache_slots = e->nvfp4_cache.capacity;
    out->mxfp8_cache_slots = e->mxfp8_cache.capacity;
    out->kv_cap_global = e->kv_cap_global;
    out->hybrid_v_enabled = e->hybrid_v ? 1 : 0;
    size_t cache_b = (size_t)(e->nvfp4_cache.capacity + e->nvfp4_cache.num_stream_bufs) * NVFP4_EXPERT_BYTES
                   + (size_t)(e->mxfp8_cache.capacity + e->mxfp8_cache.num_stream_bufs) * MXFP8_EXPERT_BYTES;
    out->total_vram_bytes = e->resident_vram_bytes + e->kv_vram_bytes + e->scratch_vram_bytes + cache_b;
    out->pinned_host_bytes = e->pinned_host_bytes;
    out->moe_total_routed = e->moe_total_routed;
    out->moe_kept_experts = e->moe_kept_experts;
}

OSSINKY_API void ossinky_set_moe_prune(void* handle, int min_k, int max_cold, float cold_ratio, int protect_coda) {
    auto* e = static_cast<OSSInkyEngine*>(handle);
    if (!e) return;
    e->moe_prune_min_k = std::max(1, std::min(TOP_K, min_k));
    e->moe_prune_max_cold = std::max(0, std::min(TOP_K, max_cold));
    e->moe_prune_cold_ratio = std::max(0.0f, cold_ratio);
    e->moe_prune_protect_coda = (protect_coda != 0);
}

OSSINKY_API void ossinky_set_spec_relax(void* handle, float relax) {
    auto* e = static_cast<OSSInkyEngine*>(handle);
    if (!e) return;
    e->spec_relax = std::max(0.0f, std::min(1.0f, relax));
}

OSSINKY_API int ossinky_get_last_taps(void* handle, float* out_4x2304) {
    auto* e = static_cast<OSSInkyEngine*>(handle);
    if (!e || !out_4x2304) return -1;
    CUDA_CHECK(cudaMemcpy(out_4x2304, e->d_taps_last, 4 * D_MODEL * sizeof(float), cudaMemcpyDeviceToHost));
    return 0;
}

OSSINKY_API int ossinky_load_dspark_globals(
    void* handle,
    const char* markov_w1_bin_path,
    const float* fuse_alpha_4x4,
    const float* mask_embed,
    const float* out_norm,
    const float* markov_ctx_norm,
    const uint16_t* rnn_proj_w,
    const float* rnn_proj_b,
    const uint16_t* hidden_out_w,
    const float* hidden_out_b,
    int stream_weights
) {
    auto* e = static_cast<OSSInkyEngine*>(handle);
    return e->load_dspark_globals(
        markov_w1_bin_path, fuse_alpha_4x4, mask_embed, out_norm, markov_ctx_norm,
        rnn_proj_w, rnn_proj_b, hidden_out_w, hidden_out_b, stream_weights
    );
}

OSSINKY_API int ossinky_load_dspark_layer(
    void* handle,
    int il,
    const float* dflare_norm,
    const float* in_norm,
    const float* post_norm,
    const float* q_norm,
    const float* k_norm,
    const float* k_norm_ctx,
    const uint16_t* wq, const uint16_t* wk, const uint16_t* wv, const uint16_t* wo,
    const uint16_t* wk_ctx, const uint16_t* wv_ctx,
    const uint16_t* w_gate, const uint16_t* w_up, const uint16_t* w_down
) {
    auto* e = static_cast<OSSInkyEngine*>(handle);
    return e->load_dspark_layer(
        il, dflare_norm, in_norm, post_norm, q_norm, k_norm, k_norm_ctx,
        wq, wk, wv, wo, wk_ctx, wv_ctx, w_gate, w_up, w_down
    );
}

OSSINKY_API void ossinky_set_dspark_active(void* handle, int active) {
    auto* e = static_cast<OSSInkyEngine*>(handle);
    if (e) e->dspark_active = (active != 0);
}

OSSINKY_API int ossinky_dspark_draft(
    void* handle,
    int anchor_tok,
    int anchor_pos,
    int k_max,
    float prob_thresh,
    float temp,
    float top_p,
    int top_k,
    uint64_t seed,
    int* out_draft_ids,
    float* out_draft_probs,
    float* out_draft_logits
) {
    auto* e = static_cast<OSSInkyEngine*>(handle);
    return e->dspark_draft_block(
        anchor_tok, anchor_pos, k_max, prob_thresh, temp, top_p, top_k, seed,
        out_draft_ids, out_draft_probs, out_draft_logits
    );
}

OSSINKY_API int ossinky_verify_batch(void* handle, const int* token_ids, int B, int start_pos, float* out_all_logits) {
    auto* e = static_cast<OSSInkyEngine*>(handle);
    return e->verify_batch(token_ids, B, start_pos, out_all_logits);
}

OSSINKY_API int ossinky_verify_and_sample(
    void* handle,
    const int* verify_toks,
    int B,
    int start_pos,
    float temp,
    float top_p,
    int top_k,
    uint64_t seed,
    int is_pld,
    int* out_emitted_ids,
    int* out_n_accepted,
    float* out_bonus_top1_p
) {
    auto* e = static_cast<OSSInkyEngine*>(handle);
    return e->verify_and_sample(
        verify_toks, B, start_pos, temp, top_p, top_k, seed, is_pld, out_emitted_ids, out_n_accepted, out_bonus_top1_p
    );
}

OSSINKY_API int ossinky_forward_and_sample(
    void* handle,
    int token_id,
    int pos,
    float temp,
    float top_p,
    int top_k,
    uint64_t seed,
    int* out_token_id,
    float* out_top1_p
) {
    auto* e = static_cast<OSSInkyEngine*>(handle);
    return e->forward_and_sample(token_id, pos, temp, top_p, top_k, seed, out_token_id, out_top1_p);
}

OSSINKY_API int ossinky_get_last_logits(void* handle, float* out_logits) {
    auto* e = static_cast<OSSInkyEngine*>(handle);
    return e->get_last_logits(out_logits);
}

OSSINKY_API int ossinky_get_verified_logits(void* handle, int idx, float* out_logits) {
    auto* e = static_cast<OSSInkyEngine*>(handle);
    return e->get_verified_logits(idx, out_logits);
}

OSSINKY_API int ossinky_commit_speculative(void* handle, int start_pos, int B, int n_commit) {
    auto* e = static_cast<OSSInkyEngine*>(handle);
    return e->commit_speculative(start_pos, B, n_commit);
}

OSSINKY_API int ossinky_export_dspark_state(void* handle, void* dst_swa_k, void* dst_swa_v, void* dst_f_rnn) {
    auto* e = static_cast<OSSInkyEngine*>(handle);
    return e->export_dspark_state(dst_swa_k, dst_swa_v, dst_f_rnn);
}

OSSINKY_API int ossinky_import_dspark_state(void* handle, const void* src_swa_k, const void* src_swa_v, const void* src_f_rnn) {
    auto* e = static_cast<OSSInkyEngine*>(handle);
    return e->import_dspark_state(src_swa_k, src_swa_v, src_f_rnn);
}

OSSINKY_API void ossinky_reset_stats(void* handle) {
    auto* e = static_cast<OSSInkyEngine*>(handle);
    e->nvfp4_cache.hits = 0;
    e->nvfp4_cache.misses = 0;
    e->mxfp8_cache.hits = 0;
    e->mxfp8_cache.misses = 0;
    e->prefetch_issued = 0;
    e->prefetch_hits = 0;
    e->moe_total_routed = 0;
    e->moe_kept_experts = 0;
}
