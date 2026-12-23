#include "supraq.h"
#include "sq_math.h"
#include "sq_codebook.h"
#include "sq_quant.h"
#include "gguf.h"

#include <math.h>
#include <string.h>
#include <stdlib.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

/* ============================================================================
 * Fast 4D & 8D Dot Product + AVX2 Codebook Search Helpers
 * ============================================================================ */

static inline float dot4_f32(const float *a, const float *b) {
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + a[3]*b[3];
}

static inline void compute_cb4_dots(const float *x, const float (*cb)[4], int cb_size, float *dots_out) {
    float x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
    for (int k = 0; k < cb_size; k++) {
        dots_out[k] = x0*cb[k][0] + x1*cb[k][1] + x2*cb[k][2] + x3*cb[k][3];
    }
}

static inline void compute_cb8_dots(const float *x, const float (*cb)[8], int cb_size, float *dots_out) {
#if defined(__AVX2__)
    __m256 vx = _mm256_loadu_ps(x);
    for (int k = 0; k < cb_size; k += 4) {
        __m256 p0 = _mm256_mul_ps(vx, _mm256_loadu_ps(cb[k + 0]));
        __m256 p1 = _mm256_mul_ps(vx, _mm256_loadu_ps(cb[k + 1]));
        __m256 p2 = _mm256_mul_ps(vx, _mm256_loadu_ps(cb[k + 2]));
        __m256 p3 = _mm256_mul_ps(vx, _mm256_loadu_ps(cb[k + 3]));
        __m256 h01 = _mm256_hadd_ps(p0, p1);
        __m256 h23 = _mm256_hadd_ps(p2, p3);
        __m256 h   = _mm256_hadd_ps(h01, h23);
        __m128 res = _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1));
        _mm_storeu_ps(dots_out + k, res);
    }
#else
    for (int k = 0; k < cb_size; k++) {
        const float *c = cb[k];
        dots_out[k] = x[0]*c[0] + x[1]*c[1] + x[2]*c[2] + x[3]*c[3]
                    + x[4]*c[4] + x[5]*c[5] + x[6]*c[6] + x[7]*c[7];
    }
#endif
}

static inline void find_best_code(
    const float *dots,
    const float *norm2,
    int cb_size,
    float alpha,
    int *best_idx,
    int *best_sign,
    float *best_abs_dot
) {
    float a2  = alpha * alpha;
    float a2x = 2.0f * alpha;
    float best_cost = 1e30f;
    int   bidx = 0;
    float bdot = 0.0f;

    for (int k = 0; k < cb_size; k++) {
        float d = dots[k];
        float cost = a2 * norm2[k] - a2x * fabsf(d);
        if (cost < best_cost) {
            best_cost = cost;
            bidx = k;
            bdot = d;
        }
    }
    *best_idx = bidx;
    *best_sign = (bdot < 0.0f) ? 1 : 0;
    *best_abs_dot = fabsf(bdot);
}

/* ============================================================================
 * Bit-Packing Helpers (5-bit, 6-bit, 7-bit clean multi-group packers)
 * ============================================================================ */

/* Pack 8 x 5-bit values (40 bits) into 5 bytes */
static inline void pack8_5bit(const uint8_t in[8], uint8_t out[5]) {
    uint64_t v = ((uint64_t)(in[0] & 0x1F) <<  0) | ((uint64_t)(in[1] & 0x1F) <<  5)
               | ((uint64_t)(in[2] & 0x1F) << 10) | ((uint64_t)(in[3] & 0x1F) << 15)
               | ((uint64_t)(in[4] & 0x1F) << 20) | ((uint64_t)(in[5] & 0x1F) << 25)
               | ((uint64_t)(in[6] & 0x1F) << 30) | ((uint64_t)(in[7] & 0x1F) << 35);
    out[0] = (uint8_t)(v >>  0);
    out[1] = (uint8_t)(v >>  8);
    out[2] = (uint8_t)(v >> 16);
    out[3] = (uint8_t)(v >> 24);
    out[4] = (uint8_t)(v >> 32);
}

static inline uint64_t load5_u64(const uint8_t p[5]) {
    return (uint64_t)p[0] | ((uint64_t)p[1] << 8) | ((uint64_t)p[2] << 16)
         | ((uint64_t)p[3] << 24) | ((uint64_t)p[4] << 32);
}

/* Pack 4 x 6-bit values (24 bits) into 3 bytes */
static inline void pack4_6bit(const uint8_t in[4], uint8_t out[3]) {
    uint32_t v = ((uint32_t)(in[0] & 0x3F) <<  0) | ((uint32_t)(in[1] & 0x3F) <<  6)
               | ((uint32_t)(in[2] & 0x3F) << 12) | ((uint32_t)(in[3] & 0x3F) << 18);
    out[0] = (uint8_t)(v >>  0);
    out[1] = (uint8_t)(v >>  8);
    out[2] = (uint8_t)(v >> 16);
}

static inline uint32_t load3_u32(const uint8_t p[3]) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
}

/* Pack 8 x 7-bit values (56 bits) into 7 bytes */
static inline void pack8_7bit(const uint8_t in[8], uint8_t out[7]) {
    uint64_t v = ((uint64_t)(in[0] & 0x7F) <<  0) | ((uint64_t)(in[1] & 0x7F) <<  7)
               | ((uint64_t)(in[2] & 0x7F) << 14) | ((uint64_t)(in[3] & 0x7F) << 21)
               | ((uint64_t)(in[4] & 0x7F) << 28) | ((uint64_t)(in[5] & 0x7F) << 35)
               | ((uint64_t)(in[6] & 0x7F) << 42) | ((uint64_t)(in[7] & 0x7F) << 49);
    out[0] = (uint8_t)(v >>  0);
    out[1] = (uint8_t)(v >>  8);
    out[2] = (uint8_t)(v >> 16);
    out[3] = (uint8_t)(v >> 24);
    out[4] = (uint8_t)(v >> 32);
    out[5] = (uint8_t)(v >> 40);
    out[6] = (uint8_t)(v >> 48);
}

static inline uint64_t load7_u64(const uint8_t p[7]) {
    return (uint64_t)p[0] | ((uint64_t)p[1] << 8) | ((uint64_t)p[2] << 16)
         | ((uint64_t)p[3] << 24) | ((uint64_t)p[4] << 32)
         | ((uint64_t)p[5] << 40) | ((uint64_t)p[6] << 48);
}

/* ============================================================================
 * Generic 4D Antipodal VQ Quantizer (used by SQ1_S, SQ1_L, SQ1_XL)
 * ============================================================================ */

static void quantize_4d_generic(
    const float *rot256,
    const float (*cb)[4],
    const float *norm2,
    int cb_size,
    int refine_iters,
    float *out_alpha,
    uint8_t out_codes[64] /* sign in bit log2(cb_size), idx in low bits */
) {
    if (refine_iters < 1) refine_iters = 1;
    float ss = sq_dot_f32(rot256, rot256, SQ_SUPERBLOCK_SIZE);
    float alpha = sqrtf(ss / 256.0f);
    if (alpha < 1e-12f) {
        *out_alpha = 0.0f;
        memset(out_codes, 0, 64);
        return;
    }

    float dots[64][64]; /* max cb_size is 64 */
    for (int g = 0; g < 64; g++) {
        compute_cb4_dots(rot256 + g * 4, cb, cb_size, dots[g]);
    }

    int idx[64], sgn[64];
    for (int it = 0; it < refine_iters; it++) {
        double num = 0.0, den = 0.0;
        for (int g = 0; g < 64; g++) {
            float adot;
            find_best_code(dots[g], norm2, cb_size, alpha, &idx[g], &sgn[g], &adot);
            num += (double)adot;
            den += (double)norm2[idx[g]];
        }
        alpha = (den > 1e-18) ? (float)(num / den) : 0.0f;
        if (alpha < 1e-12f) break;
    }

    *out_alpha = alpha;
    for (int g = 0; g < 64; g++) {
        out_codes[g] = (uint8_t)(idx[g] | (sgn[g] ? cb_size : 0));
    }
}

/* ============================================================================
 * SQ1_S (42 bytes / 256 weights = 1.3125 bpw — 4D VQ 16+sign, SNR=5.92 dB)
 * ============================================================================ */

void sq_quantize_sq1_s(const float *src, block_sq1_s *dst, size_t n, int refine_iters) {
    size_t n_blocks = n / SQ_SUPERBLOCK_SIZE;
    float rot[SQ_SUPERBLOCK_SIZE];
    uint8_t codes[64];
    for (size_t b = 0; b < n_blocks; b++) {
        sq_fwht_forward(src + b * SQ_SUPERBLOCK_SIZE, rot, SQ_SUPERBLOCK_SIZE);
        float alpha = 0.0f;
        quantize_4d_generic(rot, SQ4_CB16, SQ4_CB16_NORM2, SQ4_CB16_SIZE, refine_iters, &alpha, codes);
        dst[b].d = sq_fp32_to_fp16(alpha);
        for (int p = 0; p < 8; p++) {
            pack8_5bit(codes + p * 8, dst[b].codes + p * 5);
        }
    }
}

void sq_dequantize_sq1_s(const block_sq1_s *src, float *dst, size_t n, bool apply_inverse_fwht) {
    size_t n_blocks = n / SQ_SUPERBLOCK_SIZE;
    for (size_t b = 0; b < n_blocks; b++) {
        float d = sq_fp16_to_fp32(src[b].d);
        float *out = dst + b * SQ_SUPERBLOCK_SIZE;
        for (int p = 0; p < 8; p++) {
            uint64_t v = load5_u64(src[b].codes + p * 5);
            for (int j = 0; j < 8; j++) {
                uint32_t c = (uint32_t)((v >> (j * 5)) & 0x1Fu);
                float s = (c & 0x10u) ? -d : d;
                const float *cb = SQ4_CB16[c & 0x0Fu];
                float *o = out + (p * 8 + j) * 4;
                o[0] = s * cb[0]; o[1] = s * cb[1]; o[2] = s * cb[2]; o[3] = s * cb[3];
            }
        }
        if (apply_inverse_fwht) sq_fwht_inverse(out, out, SQ_SUPERBLOCK_SIZE);
    }
}

/* ============================================================================
 * SQ1_M (46 bytes / 256 weights = 1.4375 bpw — 8D Beam-4 RVQ 32+16, SNR=6.64 dB)
 * ============================================================================ */

static void quantize_block_sq1_m(const float *rot256, block_sq1_m *blk, int refine_iters) {
    if (refine_iters < 1) refine_iters = 1;
    float ss = sq_dot_f32(rot256, rot256, SQ_SUPERBLOCK_SIZE);
    float alpha = sqrtf(ss / 256.0f);
    if (alpha < 1e-12f) {
        memset(blk, 0, sizeof(*blk));
        return;
    }

    /* Precompute stage-1 dots (32x32) and stage-2 dots (32x16) and cross-dots (32x16)! */
    float d1[32][SQ8_RVQ1_SIZE];
    float d2[32][SQ8_RVQ2_SIZE];
    static float cross12[SQ8_RVQ1_SIZE][SQ8_RVQ2_SIZE];
    static int cross_init = 0;
    if (!cross_init) {
        for (int i = 0; i < SQ8_RVQ1_SIZE; i++) {
            for (int j = 0; j < SQ8_RVQ2_SIZE; j++) {
                float s = 0.0f;
                for (int k = 0; k < 8; k++) s += SQ8_RVQ1[i][k] * SQ8_RVQ2[j][k];
                cross12[i][j] = s;
            }
        }
        cross_init = 1;
    }

    for (int g = 0; g < 32; g++) {
        compute_cb8_dots(rot256 + g * 8, SQ8_RVQ1, SQ8_RVQ1_SIZE, d1[g]);
        compute_cb8_dots(rot256 + g * 8, SQ8_RVQ2, SQ8_RVQ2_SIZE, d2[g]);
    }

    uint8_t c1_arr[32], c2_arr[32];
    for (int it = 0; it < refine_iters; it++) {
        float a2 = alpha * alpha;
        float a2x = 2.0f * alpha;
        double num = 0.0, den = 0.0;

        for (int g = 0; g < 32; g++) {
            /* Beam-4: find top 4 stage-1 candidates, then exact best stage-2 for each! */
            int   top_k[4] = { 0, 1, 2, 3 };
            float top_c[4] = { 1e30f, 1e30f, 1e30f, 1e30f };
            for (int k1 = 0; k1 < SQ8_RVQ1_SIZE; k1++) {
                float cost1 = a2 * SQ8_RVQ1_NORM2[k1] - a2x * fabsf(d1[g][k1]);
                if (cost1 < top_c[3]) {
                    int pos = 3;
                    while (pos > 0 && cost1 < top_c[pos - 1]) {
                        top_c[pos] = top_c[pos - 1];
                        top_k[pos] = top_k[pos - 1];
                        pos--;
                    }
                    top_c[pos] = cost1;
                    top_k[pos] = k1;
                }
            }

            float best_cost = 1e30f;
            int bk1 = 0, bs1 = 0, bk2 = 0, bs2 = 0;
            float best_dot = 0.0f, best_n2 = 1.0f;

            for (int b = 0; b < 4; b++) {
                int k1 = top_k[b];
                int s1 = (d1[g][k1] < 0.0f) ? 1 : 0;
                float fs1 = s1 ? -1.0f : 1.0f;
                float dot1 = fabsf(d1[g][k1]);
                float n1 = SQ8_RVQ1_NORM2[k1];
                const float *cr = cross12[k1];

                for (int k2 = 0; k2 < SQ8_RVQ2_SIZE; k2++) {
                    /* Exact dot(x - a*s1*c1, c2) = d2[g][k2] - a*fs1*cross12[k1][k2] */
                    float res_dot = d2[g][k2] - alpha * fs1 * cr[k2];
                    int s2 = (res_dot < 0.0f) ? 1 : 0;
                    float fs2 = s2 ? -1.0f : 1.0f;
                    float tot_dot = dot1 + fs2 * d2[g][k2];
                    float tot_n2  = n1 + SQ8_RVQ2_NORM2[k2] + 2.0f * fs1 * fs2 * cr[k2];
                    float cost = a2 * tot_n2 - a2x * tot_dot;
                    if (cost < best_cost) {
                        best_cost = cost;
                        bk1 = k1; bs1 = s1;
                        bk2 = k2; bs2 = s2;
                        best_dot = tot_dot;
                        best_n2  = tot_n2;
                    }
                }
            }
            c1_arr[g] = (uint8_t)(bk1 | (bs1 << 5));
            c2_arr[g] = (uint8_t)(bk2 | (bs2 << 4));
            num += (double)best_dot;
            den += (double)best_n2;
        }
        alpha = (den > 1e-18) ? (float)(num / den) : 0.0f;
        if (alpha < 1e-12f) break;
    }

    blk->d = sq_fp32_to_fp16(alpha);
    for (int p = 0; p < 8; p++) pack4_6bit(c1_arr + p * 4, blk->c1 + p * 3);
    for (int p = 0; p < 4; p++) pack8_5bit(c2_arr + p * 8, blk->c2 + p * 5);
}

void sq_quantize_sq1_m(const float *src, block_sq1_m *dst, size_t n, int refine_iters) {
    size_t n_blocks = n / SQ_SUPERBLOCK_SIZE;
    float rot[SQ_SUPERBLOCK_SIZE];
    for (size_t b = 0; b < n_blocks; b++) {
        sq_fwht_forward(src + b * SQ_SUPERBLOCK_SIZE, rot, SQ_SUPERBLOCK_SIZE);
        quantize_block_sq1_m(rot, &dst[b], refine_iters);
    }
}

void sq_dequantize_sq1_m(const block_sq1_m *src, float *dst, size_t n, bool apply_inverse_fwht) {
    size_t n_blocks = n / SQ_SUPERBLOCK_SIZE;
    for (size_t b = 0; b < n_blocks; b++) {
        const block_sq1_m *blk = &src[b];
        float d = sq_fp16_to_fp32(blk->d);
        float *out = dst + b * SQ_SUPERBLOCK_SIZE;

        /* Unpack 32 x 6-bit stage-1 */
        for (int p = 0; p < 8; p++) {
            uint32_t v = load3_u32(blk->c1 + p * 3);
            for (int j = 0; j < 4; j++) {
                uint32_t c = (v >> (j * 6)) & 0x3Fu;
                float s = (c & 0x20u) ? -d : d;
                const float *cb = SQ8_RVQ1[c & 0x1Fu];
                float *o = out + (p * 4 + j) * 8;
                for (int k = 0; k < 8; k++) o[k] = s * cb[k];
            }
        }
        /* Add 32 x 5-bit stage-2 */
        for (int p = 0; p < 4; p++) {
            uint64_t v = load5_u64(blk->c2 + p * 5);
            for (int j = 0; j < 8; j++) {
                uint32_t c = (uint32_t)((v >> (j * 5)) & 0x1Fu);
                float s = (c & 0x10u) ? -d : d;
                const float *cb = SQ8_RVQ2[c & 0x0Fu];
                float *o = out + (p * 8 + j) * 8;
                for (int k = 0; k < 8; k++) o[k] += s * cb[k];
            }
        }
        if (apply_inverse_fwht) sq_fwht_inverse(out, out, SQ_SUPERBLOCK_SIZE);
    }
}

/* ============================================================================
 * SQ1_L (50 bytes / 256 weights = 1.5625 bpw — 4D VQ 32+sign, SNR=7.33 dB!)
 * ============================================================================ */

void sq_quantize_sq1_l(const float *src, block_sq1_l *dst, size_t n, int refine_iters) {
    size_t n_blocks = n / SQ_SUPERBLOCK_SIZE;
    float rot[SQ_SUPERBLOCK_SIZE];
    uint8_t codes[64];
    for (size_t b = 0; b < n_blocks; b++) {
        sq_fwht_forward(src + b * SQ_SUPERBLOCK_SIZE, rot, SQ_SUPERBLOCK_SIZE);
        float alpha = 0.0f;
        quantize_4d_generic(rot, SQ4_CB32, SQ4_CB32_NORM2, SQ4_CB32_SIZE, refine_iters, &alpha, codes);
        dst[b].d = sq_fp32_to_fp16(alpha);
        for (int p = 0; p < 16; p++) {
            pack4_6bit(codes + p * 4, dst[b].codes + p * 3);
        }
    }
}

void sq_dequantize_sq1_l(const block_sq1_l *src, float *dst, size_t n, bool apply_inverse_fwht) {
    size_t n_blocks = n / SQ_SUPERBLOCK_SIZE;
    for (size_t b = 0; b < n_blocks; b++) {
        float d = sq_fp16_to_fp32(src[b].d);
        float *out = dst + b * SQ_SUPERBLOCK_SIZE;
        for (int p = 0; p < 16; p++) {
            uint32_t v = load3_u32(src[b].codes + p * 3);
            for (int j = 0; j < 4; j++) {
                uint32_t c = (v >> (j * 6)) & 0x3Fu;
                float s = (c & 0x20u) ? -d : d;
                const float *cb = SQ4_CB32[c & 0x1Fu];
                float *o = out + (p * 4 + j) * 4;
                o[0] = s * cb[0]; o[1] = s * cb[1]; o[2] = s * cb[2]; o[3] = s * cb[3];
            }
        }
        if (apply_inverse_fwht) sq_fwht_inverse(out, out, SQ_SUPERBLOCK_SIZE);
    }
}

/* ============================================================================
 * SQ1_XL (58 bytes / 256 weights = 1.8125 bpw — 4D VQ 64+sign, SNR=8.71 dB!)
 * ============================================================================ */

void sq_quantize_sq1_xl(const float *src, block_sq1_xl *dst, size_t n, int refine_iters) {
    size_t n_blocks = n / SQ_SUPERBLOCK_SIZE;
    float rot[SQ_SUPERBLOCK_SIZE];
    uint8_t codes[64];
    for (size_t b = 0; b < n_blocks; b++) {
        sq_fwht_forward(src + b * SQ_SUPERBLOCK_SIZE, rot, SQ_SUPERBLOCK_SIZE);
        float alpha = 0.0f;
        quantize_4d_generic(rot, SQ4_CB64, SQ4_CB64_NORM2, SQ4_CB64_SIZE, refine_iters, &alpha, codes);
        dst[b].d = sq_fp32_to_fp16(alpha);
        for (int p = 0; p < 8; p++) {
            pack8_7bit(codes + p * 8, dst[b].codes + p * 7);
        }
    }
}

void sq_dequantize_sq1_xl(const block_sq1_xl *src, float *dst, size_t n, bool apply_inverse_fwht) {
    size_t n_blocks = n / SQ_SUPERBLOCK_SIZE;
    for (size_t b = 0; b < n_blocks; b++) {
        float d = sq_fp16_to_fp32(src[b].d);
        float *out = dst + b * SQ_SUPERBLOCK_SIZE;
        for (int p = 0; p < 8; p++) {
            uint64_t v = load7_u64(src[b].codes + p * 7);
            for (int j = 0; j < 8; j++) {
                uint32_t c = (uint32_t)((v >> (j * 7)) & 0x7Fu);
                float s = (c & 0x40u) ? -d : d;
                const float *cb = SQ4_CB64[c & 0x3Fu];
                float *o = out + (p * 8 + j) * 4;
                o[0] = s * cb[0]; o[1] = s * cb[1]; o[2] = s * cb[2]; o[3] = s * cb[3];
            }
        }
        if (apply_inverse_fwht) sq_fwht_inverse(out, out, SQ_SUPERBLOCK_SIZE);
    }
}

/* ============================================================================
 * SQ2_S (66 bytes / 256 weights = 2.0625 bpw — 2-bit Lloyd-Max, SNR=9.67 dB)
 * ============================================================================ */

static inline int sq2_nearest(float v, float thresh) {
    if (v < 0.0f) return (v < -thresh) ? 0 : 1;
    else          return (v >  thresh) ? 3 : 2;
}

static void quantize_block_sq2_s(const float *rot256, block_sq2_s *blk, int refine_iters) {
    if (refine_iters < 1) refine_iters = 1;
    const float mid = 0.981599f;
    float ss = sq_dot_f32(rot256, rot256, SQ_SUPERBLOCK_SIZE);
    float alpha = sqrtf(ss / 256.0f);
    if (alpha < 1e-12f) { memset(blk, 0, sizeof(*blk)); return; }

    for (int it = 0; it < refine_iters; it++) {
        float thresh = alpha * mid;
        double num = 0.0, den = 0.0;
        for (int i = 0; i < 256; i++) {
            int q = sq2_nearest(rot256[i], thresh);
            float c = SQ2_CENTROIDS[q];
            num += (double)rot256[i] * (double)c;
            den += (double)c * (double)c;
        }
        alpha = (den > 1e-18) ? (float)(num / den) : 0.0f;
        if (alpha < 1e-12f) break;
    }

    blk->d = sq_fp32_to_fp16(alpha);
    float thresh = sq_fp16_to_fp32(blk->d) * mid;
    for (int i = 0; i < 64; i++) {
        int q0 = sq2_nearest(rot256[i * 4 + 0], thresh);
        int q1 = sq2_nearest(rot256[i * 4 + 1], thresh);
        int q2 = sq2_nearest(rot256[i * 4 + 2], thresh);
        int q3 = sq2_nearest(rot256[i * 4 + 3], thresh);
        blk->qs[i] = (uint8_t)(q0 | (q1 << 2) | (q2 << 4) | (q3 << 6));
    }
}

void sq_quantize_sq2_s(const float *src, block_sq2_s *dst, size_t n, int refine_iters) {
    size_t n_blocks = n / SQ_SUPERBLOCK_SIZE;
    float rot[SQ_SUPERBLOCK_SIZE];
    for (size_t b = 0; b < n_blocks; b++) {
        sq_fwht_forward(src + b * SQ_SUPERBLOCK_SIZE, rot, SQ_SUPERBLOCK_SIZE);
        quantize_block_sq2_s(rot, &dst[b], refine_iters);
    }
}

void sq_dequantize_sq2_s(const block_sq2_s *src, float *dst, size_t n, bool apply_inverse_fwht) {
    size_t n_blocks = n / SQ_SUPERBLOCK_SIZE;
    for (size_t b = 0; b < n_blocks; b++) {
        float d = sq_fp16_to_fp32(src[b].d);
        float *out = dst + b * SQ_SUPERBLOCK_SIZE;
        for (int i = 0; i < 64; i++) {
            uint8_t p = src[b].qs[i];
            out[i * 4 + 0] = d * SQ2_CENTROIDS[(p >> 0) & 3];
            out[i * 4 + 1] = d * SQ2_CENTROIDS[(p >> 2) & 3];
            out[i * 4 + 2] = d * SQ2_CENTROIDS[(p >> 4) & 3];
            out[i * 4 + 3] = d * SQ2_CENTROIDS[(p >> 6) & 3];
        }
        if (apply_inverse_fwht) sq_fwht_inverse(out, out, SQ_SUPERBLOCK_SIZE);
    }
}

/* ============================================================================
 * SQ3_S (98 bytes / 256 weights = 3.0625 bpw — 3-bit Lloyd-Max, SNR=15.05 dB)
 * ============================================================================ */

static inline int sq3_nearest(float v, const float t[7]) {
    if (v < t[3]) {
        if (v < t[1]) return (v < t[0]) ? 0 : 1;
        else          return (v < t[2]) ? 2 : 3;
    } else {
        if (v < t[5]) return (v < t[4]) ? 4 : 5;
        else          return (v < t[6]) ? 6 : 7;
    }
}

static void quantize_block_sq3_s(const float *rot256, block_sq3_s *blk, int refine_iters) {
    if (refine_iters < 1) refine_iters = 1;
    float ss = sq_dot_f32(rot256, rot256, SQ_SUPERBLOCK_SIZE);
    float alpha = sqrtf(ss / 256.0f);
    if (alpha < 1e-12f) { memset(blk, 0, sizeof(*blk)); return; }

    float t[7];
    for (int it = 0; it < refine_iters; it++) {
        for (int k = 0; k < 7; k++) t[k] = alpha * SQ3_THRESHOLDS[k];
        double num = 0.0, den = 0.0;
        for (int i = 0; i < 256; i++) {
            int q = sq3_nearest(rot256[i], t);
            float c = SQ3_CENTROIDS[q];
            num += (double)rot256[i] * (double)c;
            den += (double)c * (double)c;
        }
        alpha = (den > 1e-18) ? (float)(num / den) : 0.0f;
        if (alpha < 1e-12f) break;
    }

    blk->d = sq_fp32_to_fp16(alpha);
    float da = sq_fp16_to_fp32(blk->d);
    for (int k = 0; k < 7; k++) t[k] = da * SQ3_THRESHOLDS[k];

    for (int g = 0; g < 32; g++) {
        uint32_t bits = 0;
        for (int j = 0; j < 8; j++) {
            uint32_t q = (uint32_t)sq3_nearest(rot256[g * 8 + j], t);
            bits |= (q << (j * 3));
        }
        blk->qs[g * 3 + 0] = (uint8_t)(bits & 0xFFu);
        blk->qs[g * 3 + 1] = (uint8_t)((bits >> 8) & 0xFFu);
        blk->qs[g * 3 + 2] = (uint8_t)((bits >> 16) & 0xFFu);
    }
}

void sq_quantize_sq3_s(const float *src, block_sq3_s *dst, size_t n, int refine_iters) {
    size_t n_blocks = n / SQ_SUPERBLOCK_SIZE;
    float rot[SQ_SUPERBLOCK_SIZE];
    for (size_t b = 0; b < n_blocks; b++) {
        sq_fwht_forward(src + b * SQ_SUPERBLOCK_SIZE, rot, SQ_SUPERBLOCK_SIZE);
        quantize_block_sq3_s(rot, &dst[b], refine_iters);
    }
}

void sq_dequantize_sq3_s(const block_sq3_s *src, float *dst, size_t n, bool apply_inverse_fwht) {
    size_t n_blocks = n / SQ_SUPERBLOCK_SIZE;
    for (size_t b = 0; b < n_blocks; b++) {
        float d = sq_fp16_to_fp32(src[b].d);
        float *out = dst + b * SQ_SUPERBLOCK_SIZE;
        for (int g = 0; g < 32; g++) {
            uint32_t bits = load3_u32(src[b].qs + g * 3);
            float *o = out + g * 8;
            for (int j = 0; j < 8; j++) o[j] = d * SQ3_CENTROIDS[(bits >> (j * 3)) & 7u];
        }
        if (apply_inverse_fwht) sq_fwht_inverse(out, out, SQ_SUPERBLOCK_SIZE);
    }
}

void sq_quantize_row(sq_ggml_type type, const float *src, void *dst, size_t n, int refine_iters) {
    switch (type) {
        case GGML_TYPE_SQ1_S:  sq_quantize_sq1_s(src, (block_sq1_s *)dst, n, refine_iters); break;
        case GGML_TYPE_SQ1_M:  sq_quantize_sq1_m(src, (block_sq1_m *)dst, n, refine_iters); break;
        case GGML_TYPE_SQ1_L:  sq_quantize_sq1_l(src, (block_sq1_l *)dst, n, refine_iters); break;
        case GGML_TYPE_SQ1_XL: sq_quantize_sq1_xl(src, (block_sq1_xl *)dst, n, refine_iters); break;
        case GGML_TYPE_SQ2_S:  sq_quantize_sq2_s(src, (block_sq2_s *)dst, n, refine_iters); break;
        case GGML_TYPE_SQ3_S:  sq_quantize_sq3_s(src, (block_sq3_s *)dst, n, refine_iters); break;
        default: break;
    }
}

void sq_dequantize_row(sq_ggml_type type, const void *src, float *dst, size_t n, bool apply_inverse_fwht) {
    switch (type) {
        case GGML_TYPE_SQ1_S:  sq_dequantize_sq1_s((const block_sq1_s *)src, dst, n, apply_inverse_fwht); break;
        case GGML_TYPE_SQ1_M:  sq_dequantize_sq1_m((const block_sq1_m *)src, dst, n, apply_inverse_fwht); break;
        case GGML_TYPE_SQ1_L:  sq_dequantize_sq1_l((const block_sq1_l *)src, dst, n, apply_inverse_fwht); break;
        case GGML_TYPE_SQ1_XL: sq_dequantize_sq1_xl((const block_sq1_xl *)src, dst, n, apply_inverse_fwht); break;
        case GGML_TYPE_SQ2_S:  sq_dequantize_sq2_s((const block_sq2_s *)src, dst, n, apply_inverse_fwht); break;
        case GGML_TYPE_SQ3_S:  sq_dequantize_sq3_s((const block_sq3_s *)src, dst, n, apply_inverse_fwht); break;
        default: break;
    }
}

/* ============================================================================
 * L1-Cache-Resident Precomputed Dot-Product LUT + Ultra-Fast MatVec Kernels
 * ============================================================================ */

size_t sq_lut_floats_needed(sq_ggml_type type, int cols) {
    if (cols <= 0) return 0;
    size_t g4 = (size_t)cols / 4;
    size_t g8 = (size_t)cols / 8;
    switch (type) {
        case GGML_TYPE_SQ1_S:  return g4 * SQ4_CB16_SIZE;
        case GGML_TYPE_SQ1_M:  return g8 * (SQ8_RVQ1_SIZE + SQ8_RVQ2_SIZE); /* tiny 48 floats/8w! */
        case GGML_TYPE_SQ1_L:  return g4 * SQ4_CB32_SIZE;
        case GGML_TYPE_SQ1_XL: return g4 * SQ4_CB64_SIZE;
        case GGML_TYPE_SQ2_S:  return g4 * 256;
        case GGML_TYPE_SQ3_S:  return 0;
        default:               return 0;
    }
}

void sq_build_lut(sq_ggml_type type, const float *x_rot, int cols, float *lut_out) {
    if (!lut_out || cols <= 0) return;
    int g4 = cols / 4;
    int g8 = cols / 8;
    switch (type) {
        case GGML_TYPE_SQ1_S:
            for (int g = 0; g < g4; g++) {
                compute_cb4_dots(x_rot + g * 4, SQ4_CB16, SQ4_CB16_SIZE, lut_out + (size_t)g * SQ4_CB16_SIZE);
            }
            break;
        case GGML_TYPE_SQ1_M:
            for (int g = 0; g < g8; g++) {
                float *dst = lut_out + (size_t)g * (SQ8_RVQ1_SIZE + SQ8_RVQ2_SIZE);
                compute_cb8_dots(x_rot + g * 8, SQ8_RVQ1, SQ8_RVQ1_SIZE, dst);
                compute_cb8_dots(x_rot + g * 8, SQ8_RVQ2, SQ8_RVQ2_SIZE, dst + SQ8_RVQ1_SIZE);
            }
            break;
        case GGML_TYPE_SQ1_L:
            for (int g = 0; g < g4; g++) {
                compute_cb4_dots(x_rot + g * 4, SQ4_CB32, SQ4_CB32_SIZE, lut_out + (size_t)g * SQ4_CB32_SIZE);
            }
            break;
        case GGML_TYPE_SQ1_XL:
            for (int g = 0; g < g4; g++) {
                compute_cb4_dots(x_rot + g * 4, SQ4_CB64, SQ4_CB64_SIZE, lut_out + (size_t)g * SQ4_CB64_SIZE);
            }
            break;
        case GGML_TYPE_SQ2_S:
            for (int g = 0; g < g4; g++) {
                const float *x = x_rot + g * 4;
                float *dst = lut_out + (size_t)g * 256;
                float x0[4], x1[4], x2[4], x3[4];
                for (int c = 0; c < 4; c++) {
                    x0[c] = x[0] * SQ2_CENTROIDS[c];
                    x1[c] = x[1] * SQ2_CENTROIDS[c];
                    x2[c] = x[2] * SQ2_CENTROIDS[c];
                    x3[c] = x[3] * SQ2_CENTROIDS[c];
                }
                for (int b3 = 0; b3 < 4; b3++) {
                    float s3 = x3[b3];
                    for (int b2 = 0; b2 < 4; b2++) {
                        float s23 = s3 + x2[b2];
                        for (int b1 = 0; b1 < 4; b1++) {
                            float s123 = s23 + x1[b1];
                            int base = (b3 << 6) | (b2 << 4) | (b1 << 2);
                            dst[base + 0] = s123 + x0[0];
                            dst[base + 1] = s123 + x0[1];
                            dst[base + 2] = s123 + x0[2];
                            dst[base + 3] = s123 + x0[3];
                        }
                    }
                }
            }
            break;
        default:
            break;
    }
}

static float dot_row_sq1_s_lut(const block_sq1_s *row, const float *lut, int n_blocks) {
    float total = 0.0f;
    for (int b = 0; b < n_blocks; b++) {
        float d = sq_fp16_to_fp32(row[b].d);
        const float *blut = lut + (size_t)b * (64 * SQ4_CB16_SIZE);
        float acc = 0.0f;
        for (int p = 0; p < 8; p++) {
            uint64_t v = load5_u64(row[b].codes + p * 5);
            const float *plut = blut + p * (8 * SQ4_CB16_SIZE);
            for (int j = 0; j < 8; j++) {
                uint32_t c = (uint32_t)((v >> (j * 5)) & 0x1Fu);
                float lv = plut[j * SQ4_CB16_SIZE + (c & 0x0Fu)];
                acc += (c & 0x10u) ? -lv : lv;
            }
        }
        total += acc * d;
    }
    return total;
}

static float dot_row_sq1_m_lut(const block_sq1_m *row, const float *lut, int n_blocks) {
    const int stride = SQ8_RVQ1_SIZE + SQ8_RVQ2_SIZE; /* 48 */
    float total = 0.0f;
    for (int b = 0; b < n_blocks; b++) {
        const block_sq1_m *blk = &row[b];
        float d = sq_fp16_to_fp32(blk->d);
        const float *blut = lut + (size_t)b * (32 * stride);
        float acc = 0.0f;

        for (int p = 0; p < 8; p++) {
            uint32_t v = load3_u32(blk->c1 + p * 3);
            const float *plut = blut + p * (4 * stride);
            for (int j = 0; j < 4; j++) {
                uint32_t c = (v >> (j * 6)) & 0x3Fu;
                float lv = plut[j * stride + (c & 0x1Fu)];
                acc += (c & 0x20u) ? -lv : lv;
            }
        }
        for (int p = 0; p < 4; p++) {
            uint64_t v = load5_u64(blk->c2 + p * 5);
            const float *plut = blut + p * (8 * stride) + SQ8_RVQ1_SIZE;
            for (int j = 0; j < 8; j++) {
                uint32_t c = (uint32_t)((v >> (j * 5)) & 0x1Fu);
                float lv = plut[j * stride + (c & 0x0Fu)];
                acc += (c & 0x10u) ? -lv : lv;
            }
        }
        total += acc * d;
    }
    return total;
}

static float dot_row_sq1_l_lut(const block_sq1_l *row, const float *lut, int n_blocks) {
    float total = 0.0f;
    for (int b = 0; b < n_blocks; b++) {
        float d = sq_fp16_to_fp32(row[b].d);
        const float *blut = lut + (size_t)b * (64 * SQ4_CB32_SIZE);
        float acc = 0.0f;
        for (int p = 0; p < 16; p++) {
            uint32_t v = load3_u32(row[b].codes + p * 3);
            const float *plut = blut + p * (4 * SQ4_CB32_SIZE);
            uint32_t c0 = (v >>  0) & 0x3Fu;
            uint32_t c1 = (v >>  6) & 0x3Fu;
            uint32_t c2 = (v >> 12) & 0x3Fu;
            uint32_t c3 = (v >> 18) & 0x3Fu;
            float v0 = plut[0 * 32 + (c0 & 0x1Fu)];
            float v1 = plut[1 * 32 + (c1 & 0x1Fu)];
            float v2 = plut[2 * 32 + (c2 & 0x1Fu)];
            float v3 = plut[3 * 32 + (c3 & 0x1Fu)];
            acc += ((c0 & 0x20u) ? -v0 : v0) + ((c1 & 0x20u) ? -v1 : v1)
                 + ((c2 & 0x20u) ? -v2 : v2) + ((c3 & 0x20u) ? -v3 : v3);
        }
        total += acc * d;
    }
    return total;
}

static float dot_row_sq1_xl_lut(const block_sq1_xl *row, const float *lut, int n_blocks) {
    float total = 0.0f;
    for (int b = 0; b < n_blocks; b++) {
        float d = sq_fp16_to_fp32(row[b].d);
        const float *blut = lut + (size_t)b * (64 * SQ4_CB64_SIZE);
        float acc = 0.0f;
        for (int p = 0; p < 8; p++) {
            uint64_t v = load7_u64(row[b].codes + p * 7);
            const float *plut = blut + p * (8 * SQ4_CB64_SIZE);
            for (int j = 0; j < 8; j++) {
                uint32_t c = (uint32_t)((v >> (j * 7)) & 0x7Fu);
                float lv = plut[j * SQ4_CB64_SIZE + (c & 0x3Fu)];
                acc += (c & 0x40u) ? -lv : lv;
            }
        }
        total += acc * d;
    }
    return total;
}

static float dot_row_sq2_s_lut(const block_sq2_s *row, const float *lut, int n_blocks) {
    float total = 0.0f;
    for (int b = 0; b < n_blocks; b++) {
        float d = sq_fp16_to_fp32(row[b].d);
        const float *blut = lut + (size_t)b * (64 * 256);
        float acc = 0.0f;
        for (int i = 0; i < 64; i++) acc += blut[i * 256 + row[b].qs[i]];
        total += acc * d;
    }
    return total;
}

static float dot_row_sq3_s_direct(const block_sq3_s *row, const float *x_rot, int n_blocks) {
    float total = 0.0f;
    for (int b = 0; b < n_blocks; b++) {
        const block_sq3_s *blk = &row[b];
        float d = sq_fp16_to_fp32(blk->d);
        const float *xb = x_rot + b * SQ_SUPERBLOCK_SIZE;
        float acc = 0.0f;
        for (int g = 0; g < 32; g++) {
            uint32_t bits = load3_u32(blk->qs + g * 3);
            const float *xg = xb + g * 8;
            acc += xg[0] * SQ3_CENTROIDS[(bits >>  0) & 7u]
                 + xg[1] * SQ3_CENTROIDS[(bits >>  3) & 7u]
                 + xg[2] * SQ3_CENTROIDS[(bits >>  6) & 7u]
                 + xg[3] * SQ3_CENTROIDS[(bits >>  9) & 7u]
                 + xg[4] * SQ3_CENTROIDS[(bits >> 12) & 7u]
                 + xg[5] * SQ3_CENTROIDS[(bits >> 15) & 7u]
                 + xg[6] * SQ3_CENTROIDS[(bits >> 18) & 7u]
                 + xg[7] * SQ3_CENTROIDS[(bits >> 21) & 7u];
        }
        total += acc * d;
    }
    return total;
}

static float dot_row_sq_direct(sq_ggml_type type, const void *row_ptr, const float *x_rot, int cols) {
    int n_blocks = cols / SQ_SUPERBLOCK_SIZE;
    if (type == GGML_TYPE_SQ3_S) return dot_row_sq3_s_direct((const block_sq3_s *)row_ptr, x_rot, n_blocks);
    float total = 0.0f;
    float tmp[SQ_SUPERBLOCK_SIZE];
    size_t bsize = sq_type_byte_size(type);
    const uint8_t *p = (const uint8_t *)row_ptr;
    for (int b = 0; b < n_blocks; b++) {
        sq_dequantize_row(type, p + (size_t)b * bsize, tmp, SQ_SUPERBLOCK_SIZE, false);
        total += sq_dot_f32(tmp, x_rot + b * SQ_SUPERBLOCK_SIZE, SQ_SUPERBLOCK_SIZE);
    }
    return total;
}

void sq_matvec_rows(
    sq_ggml_type type,
    const void *W,
    const float *x_raw,
    const float *x_rot,
    float *y,
    int row_start,
    int row_end,
    int cols,
    const float *lut_buf
) {
    size_t row_bytes = sq_tensor_nbytes(type, (size_t)cols);
    const uint8_t *base = (const uint8_t *)W;

    if (sq_type_is_sq(type)) {
        int n_blocks = cols / SQ_SUPERBLOCK_SIZE;
        if (type == GGML_TYPE_SQ3_S) {
            for (int r = row_start; r < row_end; r++) {
                y[r] = dot_row_sq3_s_direct((const block_sq3_s *)(base + (size_t)r * row_bytes), x_rot, n_blocks);
            }
            return;
        }
        if (lut_buf != NULL) {
            switch (type) {
                case GGML_TYPE_SQ1_S:
                    for (int r = row_start; r < row_end; r++)
                        y[r] = dot_row_sq1_s_lut((const block_sq1_s *)(base + (size_t)r * row_bytes), lut_buf, n_blocks);
                    return;
                case GGML_TYPE_SQ1_M:
                    for (int r = row_start; r < row_end; r++)
                        y[r] = dot_row_sq1_m_lut((const block_sq1_m *)(base + (size_t)r * row_bytes), lut_buf, n_blocks);
                    return;
                case GGML_TYPE_SQ1_L:
                    for (int r = row_start; r < row_end; r++)
                        y[r] = dot_row_sq1_l_lut((const block_sq1_l *)(base + (size_t)r * row_bytes), lut_buf, n_blocks);
                    return;
                case GGML_TYPE_SQ1_XL:
                    for (int r = row_start; r < row_end; r++)
                        y[r] = dot_row_sq1_xl_lut((const block_sq1_xl *)(base + (size_t)r * row_bytes), lut_buf, n_blocks);
                    return;
                case GGML_TYPE_SQ2_S:
                    for (int r = row_start; r < row_end; r++)
                        y[r] = dot_row_sq2_s_lut((const block_sq2_s *)(base + (size_t)r * row_bytes), lut_buf, n_blocks);
                    return;
                default: break;
            }
        }
        for (int r = row_start; r < row_end; r++) {
            y[r] = dot_row_sq_direct(type, base + (size_t)r * row_bytes, x_rot, cols);
        }
        return;
    }

    if (type == GGML_TYPE_F32) {
        for (int r = row_start; r < row_end; r++) {
            y[r] = sq_dot_f32((const float *)(base + (size_t)r * row_bytes), x_raw, cols);
        }
        return;
    }

    float stack_buf[4096];
    float *tmp = (cols <= 4096) ? stack_buf : (float *)malloc((size_t)cols * sizeof(float));
    if (!tmp) return;
    for (int r = row_start; r < row_end; r++) {
        ggml_dequantize_row(type, base + (size_t)r * row_bytes, tmp, (size_t)cols);
        y[r] = sq_dot_f32(tmp, x_raw, cols);
    }
    if (tmp != stack_buf) free(tmp);
}

/* ============================================================================
 * Quality Metrics Evaluation
 * ============================================================================ */

sq_quant_metrics_t sq_eval_metrics(const float *ref, const float *approx, size_t n) {
    sq_quant_metrics_t m;
    memset(&m, 0, sizeof(m));
    if (n == 0) return m;

    double err2 = 0.0, ref2 = 0.0, app2 = 0.0, dot = 0.0, maxe = 0.0;
    for (size_t i = 0; i < n; i++) {
        double r = (double)ref[i];
        double a = (double)approx[i];
        double d = r - a;
        err2 += d * d;
        ref2 += r * r;
        app2 += a * a;
        dot  += r * a;
        double ad = fabs(d);
        if (ad > maxe) maxe = ad;
    }
    m.mse = err2 / (double)n;
    m.signal_power = ref2 / (double)n;
    m.snr_db = (err2 > 1e-30 && ref2 > 1e-30) ? (10.0 * log10(ref2 / err2)) : 99.9;
    m.cosine_sim = (ref2 > 1e-30 && app2 > 1e-30) ? (dot / sqrt(ref2 * app2)) : 1.0;
    m.max_abs_err = maxe;
    return m;
}
