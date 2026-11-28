#pragma once
// ============================================================================
// OSS-Inky Hybrid CPU+GPU MoE Offload Engine (Untouched Native NVFP4 + MXFP8)
// - Persistent spin-then-sleep C++17 worker thread pool (<2 us dispatch, 0% idle CPU)
// - AVX2 + FMA pshufb NVFP4 (16 nibbles/op) & L1-LUT gather MXFP8 kernels
// - 2-row fused Gate+Up and 2-row W2 + up to 4-token weight reuse in host DDR4!
// - Portable scalar fallback when compiled without __AVX2__
// ============================================================================
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include "ossinky_format.h"

namespace ossinky {

// L1-resident 1 KB exact FP8 E4M3FN decode LUT (shared across NVFP4 scales & MXFP8 weights)
alignas(64) inline float H_E4M3_LUT[256] = {};
inline std::atomic<bool> H_E4M3_INIT{false};

inline void init_host_e4m3_lut() {
    if (H_E4M3_INIT.load(std::memory_order_acquire)) return;
    for (int i = 0; i < 256; ++i) {
        uint32_t s = (uint32_t)((i >> 7) & 1);
        uint32_t e = (uint32_t)((i >> 3) & 15);
        uint32_t m = (uint32_t)(i & 7);
        if (e == 0) {
            H_E4M3_LUT[i] = (s ? -1.0f : 1.0f) * (float)m * 0.001953125f;
        } else if (e == 15 && m == 7) {
            H_E4M3_LUT[i] = 0.0f;
        } else {
            uint32_t bits = (s << 31) | ((e + 120u) << 23) | (m << 20);
            float f = 0.0f;
            memcpy(&f, &bits, sizeof(float));
            H_E4M3_LUT[i] = f;
        }
    }
    H_E4M3_INIT.store(true, std::memory_order_release);
}

struct CpuExpertJob {
    const uint8_t* exp_base;
    int src_off; // start offset in tok_idx / tok_w
    int dst_off; // contiguous start offset in out_vecs
    int cnt;     // number of tokens routing to this expert
};

#if defined(__AVX2__)
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

// Fused 2-row NVFP4 dot product sharing x[0..n_blk*16-1] loads in registers (2x ILP, 0 FMA stalls!)
static inline void nvfp4_dot_2rows_1tok_avx2(
    const uint8_t* __restrict__ w0, const uint8_t* __restrict__ s0,
    const uint8_t* __restrict__ w1, const uint8_t* __restrict__ s1,
    const float* __restrict__ x, int n_blk,
    float& out0, float& out1
) {
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    for (int blk = 0; blk < n_blk; ++blk) {
        const float* xb = x + (size_t)blk * 16;
        __m256 vx0 = _mm256_loadu_ps(xb);
        __m256 vx1 = _mm256_loadu_ps(xb + 8);

        __m128i r0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w0 + (size_t)blk * 8));
        __m128i n0 = _mm_unpacklo_epi8(_mm_and_si128(r0, mask0f), _mm_and_si128(_mm_srli_epi16(r0, 4), mask0f));
        __m128i i0 = _mm_shuffle_epi8(lut, n0);
        __m256 f00 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(i0));
        __m256 f01 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(i0, 8)));
        __m256 p0 = _mm256_fmadd_ps(f00, vx0, _mm256_mul_ps(f01, vx1));
        a0 = _mm256_fmadd_ps(p0, _mm256_set1_ps(H_E4M3_LUT[s0[blk]]), a0);

        __m128i r1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w1 + (size_t)blk * 8));
        __m128i n1 = _mm_unpacklo_epi8(_mm_and_si128(r1, mask0f), _mm_and_si128(_mm_srli_epi16(r1, 4), mask0f));
        __m128i i1 = _mm_shuffle_epi8(lut, n1);
        __m256 f10 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(i1));
        __m256 f11 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(i1, 8)));
        __m256 p1 = _mm256_fmadd_ps(f10, vx0, _mm256_mul_ps(f11, vx1));
        a1 = _mm256_fmadd_ps(p1, _mm256_set1_ps(H_E4M3_LUT[s1[blk]]), a1);
    }
    out0 = hsum256_ps(a0);
    out1 = hsum256_ps(a1);
}

// Multi-token (m_sub = 2..4) NVFP4 dot product reading weight row ONCE from DDR4 for all m_sub tokens!
static inline void nvfp4_dot_row_mtok_avx2(
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ s,
    const float* const* xs, int m_sub, int n_blk,
    float* outs
) {
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    const float* x0 = xs[0];
    const float* x1 = (m_sub > 1) ? xs[1] : x0;
    const float* x2 = (m_sub > 2) ? xs[2] : x0;
    const float* x3 = (m_sub > 3) ? xs[3] : x0;
    for (int blk = 0; blk < n_blk; ++blk) {
        __m128i r = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w + (size_t)blk * 8));
        __m128i n = _mm_unpacklo_epi8(_mm_and_si128(r, mask0f), _mm_and_si128(_mm_srli_epi16(r, 4), mask0f));
        __m128i wi = _mm_shuffle_epi8(lut, n);
        __m256 vsc = _mm256_set1_ps(H_E4M3_LUT[s[blk]]);
        __m256 f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(wi)), vsc);
        __m256 f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(wi, 8))), vsc);
        size_t col = (size_t)blk * 16;
        a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x0 + col), _mm256_fmadd_ps(f1, _mm256_loadu_ps(x0 + col + 8), a0));
        if (m_sub > 1) a1 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x1 + col), _mm256_fmadd_ps(f1, _mm256_loadu_ps(x1 + col + 8), a1));
        if (m_sub > 2) a2 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x2 + col), _mm256_fmadd_ps(f1, _mm256_loadu_ps(x2 + col + 8), a2));
        if (m_sub > 3) a3 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x3 + col), _mm256_fmadd_ps(f1, _mm256_loadu_ps(x3 + col + 8), a3));
    }
    outs[0] = hsum256_ps(a0);
    if (m_sub > 1) outs[1] = hsum256_ps(a1);
    if (m_sub > 2) outs[2] = hsum256_ps(a2);
    if (m_sub > 3) outs[3] = hsum256_ps(a3);
}

// Fused 2-row MXFP8 dot product sharing x loads in registers!
static inline void mxfp8_dot_2rows_1tok_avx2(
    const uint8_t* __restrict__ w0, const uint8_t* __restrict__ s0,
    const uint8_t* __restrict__ w1, const uint8_t* __restrict__ s1,
    const float* __restrict__ x, int n_blk,
    float& out0, float& out1
) {
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    for (int blk = 0; blk < n_blk; ++blk) {
        uint32_t b0 = ((uint32_t)s0[blk]) << 23;
        uint32_t b1 = ((uint32_t)s1[blk]) << 23;
        float fs0, fs1;
        memcpy(&fs0, &b0, 4);
        memcpy(&fs1, &b1, 4);
        const uint8_t* wb0 = w0 + (size_t)blk * 32;
        const uint8_t* wb1 = w1 + (size_t)blk * 32;
        const float* xb = x + (size_t)blk * 32;
        __m256 p0 = _mm256_setzero_ps(), p1 = _mm256_setzero_ps();
        for (int q = 0; q < 4; ++q) {
            __m256 vx = _mm256_loadu_ps(xb + q * 8);
            __m256i i0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(wb0 + q * 8)));
            __m256i i1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(wb1 + q * 8)));
            p0 = _mm256_fmadd_ps(_mm256_i32gather_ps(H_E4M3_LUT, i0, 4), vx, p0);
            p1 = _mm256_fmadd_ps(_mm256_i32gather_ps(H_E4M3_LUT, i1, 4), vx, p1);
        }
        a0 = _mm256_fmadd_ps(p0, _mm256_set1_ps(fs0), a0);
        a1 = _mm256_fmadd_ps(p1, _mm256_set1_ps(fs1), a1);
    }
    out0 = hsum256_ps(a0);
    out1 = hsum256_ps(a1);
}

static inline void mxfp8_dot_row_mtok_avx2(
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ s,
    const float* const* xs, int m_sub, int n_blk,
    float* outs
) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    const float* x0 = xs[0];
    const float* x1 = (m_sub > 1) ? xs[1] : x0;
    const float* x2 = (m_sub > 2) ? xs[2] : x0;
    const float* x3 = (m_sub > 3) ? xs[3] : x0;
    for (int blk = 0; blk < n_blk; ++blk) {
        uint32_t sb = ((uint32_t)s[blk]) << 23;
        float fs; memcpy(&fs, &sb, 4);
        __m256 vsc = _mm256_set1_ps(fs);
        const uint8_t* wb = w + (size_t)blk * 32;
        size_t col = (size_t)blk * 32;
        for (int q = 0; q < 4; ++q) {
            __m256i idx = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(wb + q * 8)));
            __m256 wf = _mm256_mul_ps(_mm256_i32gather_ps(H_E4M3_LUT, idx, 4), vsc);
            size_t c = col + (size_t)q * 8;
            a0 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x0 + c), a0);
            if (m_sub > 1) a1 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x1 + c), a1);
            if (m_sub > 2) a2 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x2 + c), a2);
            if (m_sub > 3) a3 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x3 + c), a3);
        }
    }
    outs[0] = hsum256_ps(a0);
    if (m_sub > 1) outs[1] = hsum256_ps(a1);
    if (m_sub > 2) outs[2] = hsum256_ps(a2);
    if (m_sub > 3) outs[3] = hsum256_ps(a3);
}
#else
// Portable scalar fallback (when compiled without -mavx2 / /arch:AVX2)
static inline float e2m1_x2_scalar(uint32_t nib) {
    static constexpr float T[8] = {0.f, 1.f, 2.f, 3.f, 4.f, 6.f, 8.f, 12.f};
    float v = T[nib & 7u];
    return (nib & 8u) ? -v : v;
}
static inline float nvfp4_dot_scalar(const uint8_t* w, const uint8_t* s, const float* x, int n_blk) {
    float acc = 0.0f;
    for (int blk = 0; blk < n_blk; ++blk) {
        float sc = H_E4M3_LUT[s[blk]], bs = 0.0f;
        const uint8_t* wb = w + (size_t)blk * 8;
        const float* xb = x + (size_t)blk * 16;
        for (int b = 0; b < 8; ++b) {
            bs += e2m1_x2_scalar(wb[b] & 15u) * xb[2 * b] + e2m1_x2_scalar(wb[b] >> 4) * xb[2 * b + 1];
        }
        acc += bs * sc;
    }
    return acc;
}
static inline float mxfp8_dot_scalar(const uint8_t* w, const uint8_t* s, const float* x, int n_blk) {
    float acc = 0.0f;
    for (int blk = 0; blk < n_blk; ++blk) {
        uint32_t sb = ((uint32_t)s[blk]) << 23;
        float sc; memcpy(&sc, &sb, 4);
        float bs = 0.0f;
        const uint8_t* wb = w + (size_t)blk * 32;
        const float* xb = x + (size_t)blk * 32;
        for (int k = 0; k < 32; ++k) bs += H_E4M3_LUT[wb[k]] * xb[k];
        acc += bs * sc;
    }
    return acc;
}
#endif

static inline float softcapped_swiglu_host(float g, float u) {
    float sg_cap = MLP_GATE_CAP * tanhf(g * (1.0f / MLP_GATE_CAP));
    float sig = 1.0f / (1.0f + expf(-g));
    float su_cap = MLP_UP_CAP * tanhf(u * (1.0f / MLP_UP_CAP));
    return sg_cap * sig * su_cap;
}

// Compute ONE complete NVFP4 expert for `cnt` tokens directly out of host RAM!
static inline void cpu_run_nvfp4_expert(
    const uint8_t* exp_base,
    const float* mlp_in_all,
    const int* tok_idx,
    const float* tok_w,
    int cnt,
    float* out_vecs, // [cnt, D_MODEL]
    float* scratch_inter // [4 * D_FF] thread-local scratch
) {
    const uint8_t* w13_p = exp_base + NVFP4_OFF_W13;
    const uint8_t* w13_s = exp_base + NVFP4_OFF_W13_SCALE;
    const uint8_t* w2_p  = exp_base + NVFP4_OFF_W2;
    const uint8_t* w2_s  = exp_base + NVFP4_OFF_W2_SCALE;
    float g13 = reinterpret_cast<const float*>(exp_base + NVFP4_OFF_HEADER)[0] * 0.5f;
    float g2  = reinterpret_cast<const float*>(exp_base + NVFP4_OFF_HEADER)[1] * 0.5f;

    for (int t0 = 0; t0 < cnt; t0 += 4) {
        int m_sub = std::min(4, cnt - t0);
        if (m_sub == 1) {
            const float* x = mlp_in_all + (size_t)tok_idx[t0] * D_MODEL;
            float* inter = scratch_inter;
            float* out = out_vecs + (size_t)t0 * D_MODEL;
            float g2w = g2 * tok_w[t0];
            for (int j = 0; j < D_FF; ++j) {
                float dg, du;
#if defined(__AVX2__)
                nvfp4_dot_2rows_1tok_avx2(
                    w13_p + (size_t)(2 * j) * 1152, w13_s + (size_t)(2 * j) * 144,
                    w13_p + (size_t)(2 * j + 1) * 1152, w13_s + (size_t)(2 * j + 1) * 144,
                    x, 144, dg, du
                );
#else
                dg = nvfp4_dot_scalar(w13_p + (size_t)(2 * j) * 1152, w13_s + (size_t)(2 * j) * 144, x, 144);
                du = nvfp4_dot_scalar(w13_p + (size_t)(2 * j + 1) * 1152, w13_s + (size_t)(2 * j + 1) * 144, x, 144);
#endif
                inter[j] = softcapped_swiglu_host(dg * g13, du * g13);
            }
            for (int r = 0; r < D_MODEL; r += 2) {
                float d0, d1;
#if defined(__AVX2__)
                nvfp4_dot_2rows_1tok_avx2(
                    w2_p + (size_t)r * 576, w2_s + (size_t)r * 72,
                    w2_p + (size_t)(r + 1) * 576, w2_s + (size_t)(r + 1) * 72,
                    inter, 72, d0, d1
                );
#else
                d0 = nvfp4_dot_scalar(w2_p + (size_t)r * 576, w2_s + (size_t)r * 72, inter, 72);
                d1 = nvfp4_dot_scalar(w2_p + (size_t)(r + 1) * 576, w2_s + (size_t)(r + 1) * 72, inter, 72);
#endif
                out[r]     = d0 * g2w;
                out[r + 1] = d1 * g2w;
            }
        } else {
            const float* xs[4];
            float* is[4];
            float g2ws[4];
            for (int s = 0; s < m_sub; ++s) {
                xs[s] = mlp_in_all + (size_t)tok_idx[t0 + s] * D_MODEL;
                is[s] = scratch_inter + (size_t)s * D_FF;
                g2ws[s] = g2 * tok_w[t0 + s];
            }
            for (int j = 0; j < D_FF; ++j) {
                float dg[4], du[4];
#if defined(__AVX2__)
                nvfp4_dot_row_mtok_avx2(w13_p + (size_t)(2 * j) * 1152, w13_s + (size_t)(2 * j) * 144, xs, m_sub, 144, dg);
                nvfp4_dot_row_mtok_avx2(w13_p + (size_t)(2 * j + 1) * 1152, w13_s + (size_t)(2 * j + 1) * 144, xs, m_sub, 144, du);
#else
                for (int s = 0; s < m_sub; ++s) {
                    dg[s] = nvfp4_dot_scalar(w13_p + (size_t)(2 * j) * 1152, w13_s + (size_t)(2 * j) * 144, xs[s], 144);
                    du[s] = nvfp4_dot_scalar(w13_p + (size_t)(2 * j + 1) * 1152, w13_s + (size_t)(2 * j + 1) * 144, xs[s], 144);
                }
#endif
                for (int s = 0; s < m_sub; ++s) {
                    is[s][j] = softcapped_swiglu_host(dg[s] * g13, du[s] * g13);
                }
            }
            const float* is_c[4] = {is[0], is[1], is[2], is[3]};
            for (int r = 0; r < D_MODEL; ++r) {
                float dr[4];
#if defined(__AVX2__)
                nvfp4_dot_row_mtok_avx2(w2_p + (size_t)r * 576, w2_s + (size_t)r * 72, is_c, m_sub, 72, dr);
#else
                for (int s = 0; s < m_sub; ++s) dr[s] = nvfp4_dot_scalar(w2_p + (size_t)r * 576, w2_s + (size_t)r * 72, is_c[s], 72);
#endif
                for (int s = 0; s < m_sub; ++s) {
                    out_vecs[(size_t)(t0 + s) * D_MODEL + r] = dr[s] * g2ws[s];
                }
            }
        }
    }
}

// Compute ONE complete MXFP8 expert for `cnt` tokens directly out of host RAM!
static inline void cpu_run_mxfp8_expert(
    const uint8_t* exp_base,
    const float* mlp_in_all,
    const int* tok_idx,
    const float* tok_w,
    int cnt,
    float* out_vecs,
    float* scratch_inter
) {
    const uint8_t* w13_p = exp_base + MXFP8_OFF_W13;
    const uint8_t* w13_s = exp_base + MXFP8_OFF_W13_SCALE;
    const uint8_t* w2_p  = exp_base + MXFP8_OFF_W2;
    const uint8_t* w2_s  = exp_base + MXFP8_OFF_W2_SCALE;

    for (int t0 = 0; t0 < cnt; t0 += 4) {
        int m_sub = std::min(4, cnt - t0);
        if (m_sub == 1) {
            const float* x = mlp_in_all + (size_t)tok_idx[t0] * D_MODEL;
            float* inter = scratch_inter;
            float* out = out_vecs + (size_t)t0 * D_MODEL;
            float rw = tok_w[t0];
            for (int j = 0; j < D_FF; ++j) {
                float dg, du;
#if defined(__AVX2__)
                mxfp8_dot_2rows_1tok_avx2(
                    w13_p + (size_t)(2 * j) * D_MODEL, w13_s + (size_t)(2 * j) * 72,
                    w13_p + (size_t)(2 * j + 1) * D_MODEL, w13_s + (size_t)(2 * j + 1) * 72,
                    x, 72, dg, du
                );
#else
                dg = mxfp8_dot_scalar(w13_p + (size_t)(2 * j) * D_MODEL, w13_s + (size_t)(2 * j) * 72, x, 72);
                du = mxfp8_dot_scalar(w13_p + (size_t)(2 * j + 1) * D_MODEL, w13_s + (size_t)(2 * j + 1) * 72, x, 72);
#endif
                inter[j] = softcapped_swiglu_host(dg, du);
            }
            for (int r = 0; r < D_MODEL; r += 2) {
                float d0, d1;
#if defined(__AVX2__)
                mxfp8_dot_2rows_1tok_avx2(
                    w2_p + (size_t)r * D_FF, w2_s + (size_t)r * 36,
                    w2_p + (size_t)(r + 1) * D_FF, w2_s + (size_t)(r + 1) * 36,
                    inter, 36, d0, d1
                );
#else
                d0 = mxfp8_dot_scalar(w2_p + (size_t)r * D_FF, w2_s + (size_t)r * 36, inter, 36);
                d1 = mxfp8_dot_scalar(w2_p + (size_t)(r + 1) * D_FF, w2_s + (size_t)(r + 1) * 36, inter, 36);
#endif
                out[r]     = d0 * rw;
                out[r + 1] = d1 * rw;
            }
        } else {
            const float* xs[4];
            float* is[4];
            float rws[4];
            for (int s = 0; s < m_sub; ++s) {
                xs[s] = mlp_in_all + (size_t)tok_idx[t0 + s] * D_MODEL;
                is[s] = scratch_inter + (size_t)s * D_FF;
                rws[s] = tok_w[t0 + s];
            }
            for (int j = 0; j < D_FF; ++j) {
                float dg[4], du[4];
#if defined(__AVX2__)
                mxfp8_dot_row_mtok_avx2(w13_p + (size_t)(2 * j) * D_MODEL, w13_s + (size_t)(2 * j) * 72, xs, m_sub, 72, dg);
                mxfp8_dot_row_mtok_avx2(w13_p + (size_t)(2 * j + 1) * D_MODEL, w13_s + (size_t)(2 * j + 1) * 72, xs, m_sub, 72, du);
#else
                for (int s = 0; s < m_sub; ++s) {
                    dg[s] = mxfp8_dot_scalar(w13_p + (size_t)(2 * j) * D_MODEL, w13_s + (size_t)(2 * j) * 72, xs[s], 72);
                    du[s] = mxfp8_dot_scalar(w13_p + (size_t)(2 * j + 1) * D_MODEL, w13_s + (size_t)(2 * j + 1) * 72, xs[s], 72);
                }
#endif
                for (int s = 0; s < m_sub; ++s) is[s][j] = softcapped_swiglu_host(dg[s], du[s]);
            }
            const float* is_c[4] = {is[0], is[1], is[2], is[3]};
            for (int r = 0; r < D_MODEL; ++r) {
                float dr[4];
#if defined(__AVX2__)
                mxfp8_dot_row_mtok_avx2(w2_p + (size_t)r * D_FF, w2_s + (size_t)r * 36, is_c, m_sub, 36, dr);
#else
                for (int s = 0; s < m_sub; ++s) dr[s] = mxfp8_dot_scalar(w2_p + (size_t)r * D_FF, w2_s + (size_t)r * 36, is_c[s], 36);
#endif
                for (int s = 0; s < m_sub; ++s) out_vecs[(size_t)(t0 + s) * D_MODEL + r] = dr[s] * rws[s];
            }
        }
    }
}

// Persistent spin-then-sleep thread pool for <2 us dispatch across all 48 logical layers!
// Also splits rows across threads when n_jobs < n_threads (critical for B=1 decode!).
class CpuMoEPool {
public:
    int num_threads = 0;

    void init(int requested_threads = 0) {
        init_host_e4m3_lut();
        if (!workers.empty()) return;
        int hw = (int)std::thread::hardware_concurrency();
        if (hw <= 0) hw = 4;
        if (requested_threads > 0) {
            num_threads = std::max(1, std::min(requested_threads, 32));
        } else {
            // Default to physical core count (~hw/2, capped at 12) for peak DDR4 bandwidth without HT L1 thrash
            num_threads = std::max(2, std::min(12, hw >= 8 ? (hw / 2) : hw));
        }
        int n_workers = num_threads - 1; // caller thread participates as worker 0!
        stop_flag.store(false, std::memory_order_relaxed);
        generation.store(0, std::memory_order_relaxed);
        workers.reserve(n_workers);
        for (int w = 0; w < n_workers; ++w) {
            workers.emplace_back([this, tid = w + 1]() { worker_loop(tid); });
        }
    }

    void shutdown() {
        if (workers.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            stop_flag.store(true, std::memory_order_release);
        }
        cv.notify_all();
        for (auto& th : workers) if (th.joinable()) th.join();
        workers.clear();
        num_threads = 0;
    }

    ~CpuMoEPool() { shutdown(); }

    // Execute n_jobs cold experts in parallel across all num_threads (caller thread + persistent workers)
    void run_jobs(
        const CpuExpertJob* jobs_in,
        int n_jobs_in,
        bool is_nvfp4_in,
        const float* mlp_in_all_in,
        const int* tok_idx_in,
        const float* tok_w_in,
        float* out_vecs_in
    ) {
        if (n_jobs_in <= 0) return;
        if (num_threads <= 1) {
            std::vector<float> scr(4 * D_FF);
            for (int i = 0; i < n_jobs_in; ++i) {
                const auto& jb = jobs_in[i];
                if (is_nvfp4_in) {
                    cpu_run_nvfp4_expert(jb.exp_base, mlp_in_all_in, tok_idx_in + jb.src_off, tok_w_in + jb.src_off, jb.cnt, out_vecs_in + (size_t)jb.dst_off * D_MODEL, scr.data());
                } else {
                    cpu_run_mxfp8_expert(jb.exp_base, mlp_in_all_in, tok_idx_in + jb.src_off, tok_w_in + jb.src_off, jb.cnt, out_vecs_in + (size_t)jb.dst_off * D_MODEL, scr.data());
                }
            }
            return;
        }

        cur_jobs = jobs_in;
        cur_n_jobs = n_jobs_in;
        cur_is_nvfp4 = is_nvfp4_in;
        cur_mlp_in = mlp_in_all_in;
        cur_tok_idx = tok_idx_in;
        cur_tok_w = tok_w_in;
        cur_out_vecs = out_vecs_in;
        cur_next_job.store(0, std::memory_order_relaxed);
        cur_done_workers.store(0, std::memory_order_relaxed);
        // Use row-split mode when fewer jobs than threads and all jobs are single-token (e.g. B=1 decode!)
        bool all_cnt1 = true;
        for (int i = 0; i < n_jobs_in; ++i) {
            if (jobs_in[i].cnt != 1) { all_cnt1 = false; break; }
        }
        cur_row_split = (n_jobs_in < num_threads) && all_cnt1;
        if (cur_row_split) {
            cur_shared_inter.resize((size_t)n_jobs_in * 4 * D_FF);
            cur_phase1_done.store(0, std::memory_order_relaxed);
        }

        // Wake workers (seq_cst fence guarantees zero lost wakeups!)
        uint64_t next_gen = generation.load(std::memory_order_relaxed) + 1;
        generation.store(next_gen, std::memory_order_seq_cst);
        if (sleeping_workers.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mu);
            cv.notify_all();
        }

        // Caller thread executes as tid = 0!
        execute_work(0);

        // Wait for all n_workers to finish (spin briefly for <1 us latency, then yield to prevent Windows preemption stalls!)
        const int n_workers = (int)workers.size();
        int sp = 0;
        while (cur_done_workers.load(std::memory_order_acquire) < n_workers) {
#if defined(__AVX2__)
            if (++sp < 4000) _mm_pause();
            else { std::this_thread::yield(); sp = 0; }
#else
            std::this_thread::yield();
#endif
        }
    }

private:
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<bool> stop_flag{false};
    std::atomic<uint64_t> generation{0};
    std::atomic<int> sleeping_workers{0};

    const CpuExpertJob* cur_jobs = nullptr;
    int cur_n_jobs = 0;
    bool cur_is_nvfp4 = true;
    bool cur_row_split = false;
    const float* cur_mlp_in = nullptr;
    const int* cur_tok_idx = nullptr;
    const float* cur_tok_w = nullptr;
    float* cur_out_vecs = nullptr;
    std::vector<float> cur_shared_inter;
    std::atomic<int> cur_next_job{0};
    std::atomic<int> cur_phase1_done{0};
    std::atomic<int> cur_done_workers{0};

    void execute_work(int tid) {
        if (!cur_row_split) {
            alignas(32) float scr[4 * D_FF];
            while (true) {
                int idx = cur_next_job.fetch_add(1, std::memory_order_relaxed);
                if (idx >= cur_n_jobs) break;
                const auto& jb = cur_jobs[idx];
                if (cur_is_nvfp4) {
                    cpu_run_nvfp4_expert(
                        jb.exp_base, cur_mlp_in, cur_tok_idx + jb.src_off, cur_tok_w + jb.src_off,
                        jb.cnt, cur_out_vecs + (size_t)jb.dst_off * D_MODEL, scr
                    );
                } else {
                    cpu_run_mxfp8_expert(
                        jb.exp_base, cur_mlp_in, cur_tok_idx + jb.src_off, cur_tok_w + jb.src_off,
                        jb.cnt, cur_out_vecs + (size_t)jb.dst_off * D_MODEL, scr
                    );
                }
            }
            return;
        }

        // Row-split parallel mode for small n_jobs (< num_threads, e.g. B=1 decode with 2..5 cold experts!)
        // Phase 1: split (job, j in 0..D_FF) across all threads; Phase 2: split (job, r in 0..D_MODEL) across all threads!
        int total_j = cur_n_jobs * D_FF;
        int j_beg = (total_j * tid) / num_threads;
        int j_end = (total_j * (tid + 1)) / num_threads;
        for (int gj = j_beg; gj < j_end; ++gj) {
            int ji = gj / D_FF;
            int j = gj - ji * D_FF;
            const auto& jb = cur_jobs[ji];
            const float* x = cur_mlp_in + (size_t)cur_tok_idx[jb.src_off] * D_MODEL;
            float* inter = cur_shared_inter.data() + (size_t)ji * 4 * D_FF;
            if (cur_is_nvfp4) {
                const uint8_t* w13_p = jb.exp_base + NVFP4_OFF_W13;
                const uint8_t* w13_s = jb.exp_base + NVFP4_OFF_W13_SCALE;
                float g13 = reinterpret_cast<const float*>(jb.exp_base + NVFP4_OFF_HEADER)[0] * 0.5f;
                float dg, du;
#if defined(__AVX2__)
                nvfp4_dot_2rows_1tok_avx2(
                    w13_p + (size_t)(2 * j) * 1152, w13_s + (size_t)(2 * j) * 144,
                    w13_p + (size_t)(2 * j + 1) * 1152, w13_s + (size_t)(2 * j + 1) * 144,
                    x, 144, dg, du
                );
#else
                dg = nvfp4_dot_scalar(w13_p + (size_t)(2 * j) * 1152, w13_s + (size_t)(2 * j) * 144, x, 144);
                du = nvfp4_dot_scalar(w13_p + (size_t)(2 * j + 1) * 1152, w13_s + (size_t)(2 * j + 1) * 144, x, 144);
#endif
                inter[j] = softcapped_swiglu_host(dg * g13, du * g13);
            } else {
                const uint8_t* w13_p = jb.exp_base + MXFP8_OFF_W13;
                const uint8_t* w13_s = jb.exp_base + MXFP8_OFF_W13_SCALE;
                float dg, du;
#if defined(__AVX2__)
                mxfp8_dot_2rows_1tok_avx2(
                    w13_p + (size_t)(2 * j) * D_MODEL, w13_s + (size_t)(2 * j) * 72,
                    w13_p + (size_t)(2 * j + 1) * D_MODEL, w13_s + (size_t)(2 * j + 1) * 72,
                    x, 72, dg, du
                );
#else
                dg = mxfp8_dot_scalar(w13_p + (size_t)(2 * j) * D_MODEL, w13_s + (size_t)(2 * j) * 72, x, 72);
                du = mxfp8_dot_scalar(w13_p + (size_t)(2 * j + 1) * D_MODEL, w13_s + (size_t)(2 * j + 1) * 72, x, 72);
#endif
                inter[j] = softcapped_swiglu_host(dg, du);
            }
        }
        cur_phase1_done.fetch_add(1, std::memory_order_release);
        int p1_sp = 0;
        while (cur_phase1_done.load(std::memory_order_acquire) < num_threads) {
#if defined(__AVX2__)
            if (++p1_sp < 4000) _mm_pause();
            else { std::this_thread::yield(); p1_sp = 0; }
#else
            std::this_thread::yield();
#endif
        }

        // Phase 2: w2 split across (job, row_pair in 0..D_MODEL/2)
        int total_rp = cur_n_jobs * (D_MODEL / 2);
        int rp_beg = (total_rp * tid) / num_threads;
        int rp_end = (total_rp * (tid + 1)) / num_threads;
        for (int grp = rp_beg; grp < rp_end; ++grp) {
            int ji = grp / (D_MODEL / 2);
            int r = (grp - ji * (D_MODEL / 2)) * 2;
            const auto& jb = cur_jobs[ji];
            const float* inter = cur_shared_inter.data() + (size_t)ji * 4 * D_FF;
            float* out = cur_out_vecs + (size_t)jb.dst_off * D_MODEL;
            if (cur_is_nvfp4) {
                const uint8_t* w2_p = jb.exp_base + NVFP4_OFF_W2;
                const uint8_t* w2_s = jb.exp_base + NVFP4_OFF_W2_SCALE;
                float g2w = reinterpret_cast<const float*>(jb.exp_base + NVFP4_OFF_HEADER)[1] * 0.5f * cur_tok_w[jb.src_off];
                float d0, d1;
#if defined(__AVX2__)
                nvfp4_dot_2rows_1tok_avx2(
                    w2_p + (size_t)r * 576, w2_s + (size_t)r * 72,
                    w2_p + (size_t)(r + 1) * 576, w2_s + (size_t)(r + 1) * 72,
                    inter, 72, d0, d1
                );
#else
                d0 = nvfp4_dot_scalar(w2_p + (size_t)r * 576, w2_s + (size_t)r * 72, inter, 72);
                d1 = nvfp4_dot_scalar(w2_p + (size_t)(r + 1) * 576, w2_s + (size_t)(r + 1) * 72, inter, 72);
#endif
                out[r] = d0 * g2w;
                out[r + 1] = d1 * g2w;
            } else {
                const uint8_t* w2_p = jb.exp_base + MXFP8_OFF_W2;
                const uint8_t* w2_s = jb.exp_base + MXFP8_OFF_W2_SCALE;
                float rw = cur_tok_w[jb.src_off];
                float d0, d1;
#if defined(__AVX2__)
                mxfp8_dot_2rows_1tok_avx2(
                    w2_p + (size_t)r * D_FF, w2_s + (size_t)r * 36,
                    w2_p + (size_t)(r + 1) * D_FF, w2_s + (size_t)(r + 1) * 36,
                    inter, 36, d0, d1
                );
#else
                d0 = mxfp8_dot_scalar(w2_p + (size_t)r * D_FF, w2_s + (size_t)r * 36, inter, 36);
                d1 = mxfp8_dot_scalar(w2_p + (size_t)(r + 1) * D_FF, w2_s + (size_t)(r + 1) * 36, inter, 36);
#endif
                out[r] = d0 * rw;
                out[r + 1] = d1 * rw;
            }
        }
    }

    void worker_loop(int tid) {
        uint64_t seen_gen = 0;
        while (true) {
            // Brief spin (~1.5 ms) so consecutive layers within a token have <1 us dispatch latency!
            uint64_t g = generation.load(std::memory_order_acquire);
            if (g == seen_gen) {
                for (int spin = 0; spin < 40000; ++spin) {
                    if (stop_flag.load(std::memory_order_relaxed)) return;
                    g = generation.load(std::memory_order_acquire);
                    if (g != seen_gen) break;
#if defined(__AVX2__)
                    _mm_pause();
#endif
                }
            }
            if (g == seen_gen) {
                sleeping_workers.fetch_add(1, std::memory_order_seq_cst);
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&]() {
                    return stop_flag.load(std::memory_order_acquire)
                        || generation.load(std::memory_order_seq_cst) != seen_gen;
                });
                sleeping_workers.fetch_sub(1, std::memory_order_seq_cst);
                if (stop_flag.load(std::memory_order_acquire)) return;
                g = generation.load(std::memory_order_seq_cst);
            }
            seen_gen = g;
            execute_work(tid);
            cur_done_workers.fetch_add(1, std::memory_order_release);
        }
    }
};

} // namespace ossinky
