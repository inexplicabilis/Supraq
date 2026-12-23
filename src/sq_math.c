#include "supraq.h"
#include "sq_math.h"

#include <math.h>
#include <string.h>
#include <stdlib.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <time.h>
#include <unistd.h>
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#endif

/* ============================================================================
 * Platform Utilities & Type Metadata
 * ============================================================================ */

double sq_time_sec(void) {
#if defined(_WIN32)
    static LARGE_INTEGER freq = {0};
    if (freq.QuadPart == 0) {
        QueryPerformanceFrequency(&freq);
    }
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    return (double)now.QuadPart / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

int sq_cpu_count(void) {
#if defined(_WIN32)
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return (si.dwNumberOfProcessors > 0) ? (int)si.dwNumberOfProcessors : 4;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return (n > 0) ? (int)n : 4;
#endif
}

const char *sq_type_name(sq_ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:     return "F32";
        case GGML_TYPE_F16:     return "F16";
        case GGML_TYPE_BF16:    return "BF16";
        case GGML_TYPE_Q4_0:    return "Q4_0";
        case GGML_TYPE_Q4_1:    return "Q4_1";
        case GGML_TYPE_Q5_0:    return "Q5_0";
        case GGML_TYPE_Q5_1:    return "Q5_1";
        case GGML_TYPE_Q8_0:    return "Q8_0";
        case GGML_TYPE_Q8_1:    return "Q8_1";
        case GGML_TYPE_Q2_K:    return "Q2_K";
        case GGML_TYPE_Q3_K:    return "Q3_K";
        case GGML_TYPE_Q4_K:    return "Q4_K";
        case GGML_TYPE_Q5_K:    return "Q5_K";
        case GGML_TYPE_Q6_K:    return "Q6_K";
        case GGML_TYPE_Q8_K:    return "Q8_K";
        case GGML_TYPE_IQ2_XXS: return "IQ2_XXS";
        case GGML_TYPE_IQ2_XS:  return "IQ2_XS";
        case GGML_TYPE_IQ3_XXS: return "IQ3_XXS";
        case GGML_TYPE_IQ1_S:   return "IQ1_S";
        case GGML_TYPE_IQ4_NL:  return "IQ4_NL";
        case GGML_TYPE_IQ3_S:   return "IQ3_S";
        case GGML_TYPE_IQ2_S:   return "IQ2_S";
        case GGML_TYPE_IQ4_XS:  return "IQ4_XS";
        case GGML_TYPE_IQ1_M:   return "IQ1_M";
        case GGML_TYPE_TQ1_0:   return "TQ1_0";
        case GGML_TYPE_TQ2_0:   return "TQ2_0";
        case GGML_TYPE_I8:      return "I8";
        case GGML_TYPE_I16:     return "I16";
        case GGML_TYPE_I32:     return "I32";
        case GGML_TYPE_I64:     return "I64";
        case GGML_TYPE_F64:     return "F64";
        case GGML_TYPE_SQ1_S:   return "SQ1_S";
        case GGML_TYPE_SQ1_M:   return "SQ1_M";
        case GGML_TYPE_SQ1_L:   return "SQ1_L";
        case GGML_TYPE_SQ1_XL:  return "SQ1_XL";
        case GGML_TYPE_SQ2_S:   return "SQ2_S";
        case GGML_TYPE_SQ3_S:   return "SQ3_S";
        default:                return "UNKNOWN";
    }
}

bool sq_type_is_sq(sq_ggml_type type) {
    return type == GGML_TYPE_SQ1_S ||
           type == GGML_TYPE_SQ1_M ||
           type == GGML_TYPE_SQ1_L ||
           type == GGML_TYPE_SQ1_XL ||
           type == GGML_TYPE_SQ2_S ||
           type == GGML_TYPE_SQ3_S;
}

size_t sq_type_block_size(sq_ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_I8:
        case GGML_TYPE_I16:
        case GGML_TYPE_I32:
        case GGML_TYPE_I64:
        case GGML_TYPE_F64:
            return 1;
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_IQ4_NL:
            return 32;
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q8_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_SQ1_S:
        case GGML_TYPE_SQ1_M:
        case GGML_TYPE_SQ1_L:
        case GGML_TYPE_SQ1_XL:
        case GGML_TYPE_SQ2_S:
        case GGML_TYPE_SQ3_S:
            return 256;
        default:
            return 1;
    }
}

size_t sq_type_byte_size(sq_ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:     return 4;
        case GGML_TYPE_F16:     return 2;
        case GGML_TYPE_BF16:    return 2;
        case GGML_TYPE_I8:      return 1;
        case GGML_TYPE_I16:     return 2;
        case GGML_TYPE_I32:     return 4;
        case GGML_TYPE_I64:     return 8;
        case GGML_TYPE_F64:     return 8;
        case GGML_TYPE_Q4_0:    return 18;
        case GGML_TYPE_Q4_1:    return 20;
        case GGML_TYPE_Q5_0:    return 22;
        case GGML_TYPE_Q5_1:    return 24;
        case GGML_TYPE_Q8_0:    return 34;
        case GGML_TYPE_Q8_1:    return 36;
        case GGML_TYPE_IQ4_NL:  return 18;
        case GGML_TYPE_Q2_K:    return 84;
        case GGML_TYPE_Q3_K:    return 110;
        case GGML_TYPE_Q4_K:    return 144;
        case GGML_TYPE_Q5_K:    return 176;
        case GGML_TYPE_Q6_K:    return 210;
        case GGML_TYPE_Q8_K:    return 292;
        case GGML_TYPE_IQ2_XXS: return 66;
        case GGML_TYPE_IQ2_XS:  return 74;
        case GGML_TYPE_IQ3_XXS: return 98;
        case GGML_TYPE_IQ1_S:   return 50;
        case GGML_TYPE_IQ3_S:   return 110;
        case GGML_TYPE_IQ2_S:   return 82;
        case GGML_TYPE_IQ4_XS:  return 136;
        case GGML_TYPE_IQ1_M:   return 56;
        case GGML_TYPE_TQ1_0:   return 54;
        case GGML_TYPE_TQ2_0:   return 66;
        case GGML_TYPE_SQ1_S:   return sizeof(block_sq1_s);  /* 42 */
        case GGML_TYPE_SQ1_M:   return sizeof(block_sq1_m);  /* 46 */
        case GGML_TYPE_SQ1_L:   return sizeof(block_sq1_l);  /* 50 */
        case GGML_TYPE_SQ1_XL:  return sizeof(block_sq1_xl); /* 58 */
        case GGML_TYPE_SQ2_S:   return sizeof(block_sq2_s);  /* 66 */
        case GGML_TYPE_SQ3_S:   return sizeof(block_sq3_s);  /* 98 */
        default:                return 0;
    }
}

double sq_type_bpw(sq_ggml_type type) {
    size_t bs = sq_type_block_size(type);
    size_t by = sq_type_byte_size(type);
    return (bs > 0) ? ((double)by * 8.0 / (double)bs) : 0.0;
}

size_t sq_tensor_nbytes(sq_ggml_type type, size_t n_elements) {
    size_t bs = sq_type_block_size(type);
    size_t by = sq_type_byte_size(type);
    if (bs == 0 || by == 0) return 0;
    return ((n_elements + bs - 1) / bs) * by;
}

/* ============================================================================
 * FP16 / BF16 Conversion Tables
 * ============================================================================ */

static float g_fp16_lut[65536];
static float g_hadamard_signs[SQ_HADAMARD_BLOCK];
static int   g_math_initialized = 0;

static float fp16_to_fp32_slow(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;

    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            /* Subnormal */
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }

    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

void sq_math_init(void) {
    if (g_math_initialized) return;
    for (uint32_t i = 0; i < 65536; i++) {
        g_fp16_lut[i] = fp16_to_fp32_slow((uint16_t)i);
    }
    /* Deterministic Rademacher sign sequence from SQ_HADAMARD_SEED (xorshift32) */
    uint32_t st = SQ_HADAMARD_SEED;
    for (int i = 0; i < SQ_HADAMARD_BLOCK; i++) {
        st ^= st << 13;
        st ^= st >> 17;
        st ^= st << 5;
        g_hadamard_signs[i] = (st & 1u) ? 1.0f : -1.0f;
    }
    g_math_initialized = 1;
}

float sq_fp16_to_fp32(uint16_t h) {
    return g_fp16_lut[h];
}

uint16_t sq_fp32_to_fp16(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t absx = x & 0x7FFFFFFFu;

    if (absx >= 0x47800000u) {
        /* Inf / NaN / Overflow -> clamp to max finite FP16 if finite */
        if (absx > 0x7F800000u) return (uint16_t)(sign | 0x7E00u); /* NaN */
        if (absx == 0x7F800000u) return (uint16_t)(sign | 0x7C00u); /* Inf */
        return (uint16_t)(sign | 0x7BFFu); /* Max finite 65504.0 */
    }
    if (absx < 0x38800000u) {
        /* Subnormal or zero */
        if (absx < 0x33000000u) return (uint16_t)sign;
        int32_t exp = (int32_t)((absx >> 23) & 0xFFu) - 127;
        uint32_t mant = (absx & 0x007FFFFFu) | 0x00800000u;
        int shift = 14 - exp - 1;
        if (shift > 24) return (uint16_t)sign;
        uint32_t round_bit = 1u << (shift - 1);
        uint32_t res = (mant + round_bit) >> shift;
        return (uint16_t)(sign | res);
    }

    uint32_t exp = ((absx >> 23) - 127 + 15) << 10;
    uint32_t mant = (absx & 0x007FFFFFu);
    /* Round to nearest even */
    uint32_t lsb = (mant >> 13) & 1u;
    uint32_t rounded = mant + 0x00000FFFu + lsb;
    return (uint16_t)(sign | (exp + (rounded >> 13)));
}

float sq_bf16_to_fp32(uint16_t b) {
    uint32_t bits = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

/* ============================================================================
 * Orthogonal 64-Point Randomized Fast Walsh-Hadamard Transform (FWHT-64)
 * ============================================================================ */

static inline void fwht64_butterfly_inplace(float *v) {
#if defined(__AVX2__)
    /* Load 64 floats into 8 AVX2 registers (each holds 8 floats) */
    __m256 r0 = _mm256_loadu_ps(v +  0);
    __m256 r1 = _mm256_loadu_ps(v +  8);
    __m256 r2 = _mm256_loadu_ps(v + 16);
    __m256 r3 = _mm256_loadu_ps(v + 24);
    __m256 r4 = _mm256_loadu_ps(v + 32);
    __m256 r5 = _mm256_loadu_ps(v + 40);
    __m256 r6 = _mm256_loadu_ps(v + 48);
    __m256 r7 = _mm256_loadu_ps(v + 56);

    /* Stage 6 (stride 32) */
    __m256 t0 = _mm256_add_ps(r0, r4); r4 = _mm256_sub_ps(r0, r4); r0 = t0;
    __m256 t1 = _mm256_add_ps(r1, r5); r5 = _mm256_sub_ps(r1, r5); r1 = t1;
    __m256 t2 = _mm256_add_ps(r2, r6); r6 = _mm256_sub_ps(r2, r6); r2 = t2;
    __m256 t3 = _mm256_add_ps(r3, r7); r7 = _mm256_sub_ps(r3, r7); r3 = t3;

    /* Stage 5 (stride 16) */
    t0 = _mm256_add_ps(r0, r2); r2 = _mm256_sub_ps(r0, r2); r0 = t0;
    t1 = _mm256_add_ps(r1, r3); r3 = _mm256_sub_ps(r1, r3); r1 = t1;
    t2 = _mm256_add_ps(r4, r6); r6 = _mm256_sub_ps(r4, r6); r4 = t2;
    t3 = _mm256_add_ps(r5, r7); r7 = _mm256_sub_ps(r5, r7); r5 = t3;

    /* Stage 4 (stride 8) */
    t0 = _mm256_add_ps(r0, r1); r1 = _mm256_sub_ps(r0, r1); r0 = t0;
    t1 = _mm256_add_ps(r2, r3); r3 = _mm256_sub_ps(r2, r3); r2 = t1;
    t2 = _mm256_add_ps(r4, r5); r5 = _mm256_sub_ps(r4, r5); r4 = t2;
    t3 = _mm256_add_ps(r6, r7); r7 = _mm256_sub_ps(r6, r7); r6 = t3;

    /* Stages 3, 2, 1 (strides 4, 2, 1 inside each 8-wide register) */
    __m256 regs[8] = { r0, r1, r2, r3, r4, r5, r6, r7 };
    const __m256 sgn1 = _mm256_setr_ps(1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f);
    const __m256 sgn2 = _mm256_setr_ps(1.0f,  1.0f,-1.0f, -1.0f, 1.0f,  1.0f,-1.0f, -1.0f);
    const __m256 sgn4 = _mm256_setr_ps(1.0f,  1.0f, 1.0f,  1.0f,-1.0f, -1.0f,-1.0f, -1.0f);

    for (int i = 0; i < 8; i++) {
        __m256 x = regs[i];
        /* Stride 4: swap 128-bit lanes */
        __m256 p4 = _mm256_permute2f128_ps(x, x, 0x01);
        x = _mm256_add_ps(_mm256_mul_ps(x, sgn4), p4);
        /* Note: for lane0: +x0 + x4, for lane1: -x4 + x0 = x0 - x4! Exact! */

        /* Stride 2: swap pairs (0,1)<->(2,3) */
        __m256 p2 = _mm256_shuffle_ps(x, x, 0x4E);
        x = _mm256_add_ps(_mm256_mul_ps(x, sgn2), p2);

        /* Stride 1: swap adjacent elements */
        __m256 p1 = _mm256_shuffle_ps(x, x, 0xB1);
        x = _mm256_add_ps(_mm256_mul_ps(x, sgn1), p1);

        _mm256_storeu_ps(v + i * 8, x);
    }
#else
    for (int h = 1; h < 64; h <<= 1) {
        for (int i = 0; i < 64; i += (h << 1)) {
            for (int j = i; j < i + h; j++) {
                float a = v[j];
                float b = v[j + h];
                v[j]     = a + b;
                v[j + h] = a - b;
            }
        }
    }
#endif
}

static inline void fwht256_butterfly_inplace(float *v) {
    /* Stages 1..6 on each 64-element quarter */
    fwht64_butterfly_inplace(v +   0);
    fwht64_butterfly_inplace(v +  64);
    fwht64_butterfly_inplace(v + 128);
    fwht64_butterfly_inplace(v + 192);

#if defined(__AVX2__)
    /* Stage 7 (stride 64) */
    for (int i = 0; i < 64; i += 8) {
        __m256 a0 = _mm256_loadu_ps(v + i);
        __m256 b0 = _mm256_loadu_ps(v + i + 64);
        _mm256_storeu_ps(v + i,      _mm256_add_ps(a0, b0));
        _mm256_storeu_ps(v + i + 64, _mm256_sub_ps(a0, b0));

        __m256 a1 = _mm256_loadu_ps(v + i + 128);
        __m256 b1 = _mm256_loadu_ps(v + i + 192);
        _mm256_storeu_ps(v + i + 128, _mm256_add_ps(a1, b1));
        _mm256_storeu_ps(v + i + 192, _mm256_sub_ps(a1, b1));
    }
    /* Stage 8 (stride 128) */
    for (int i = 0; i < 128; i += 8) {
        __m256 a = _mm256_loadu_ps(v + i);
        __m256 b = _mm256_loadu_ps(v + i + 128);
        _mm256_storeu_ps(v + i,       _mm256_add_ps(a, b));
        _mm256_storeu_ps(v + i + 128, _mm256_sub_ps(a, b));
    }
#else
    for (int i = 0; i < 64; i++) {
        float a0 = v[i], b0 = v[i + 64];
        v[i] = a0 + b0; v[i + 64] = a0 - b0;
        float a1 = v[i + 128], b1 = v[i + 192];
        v[i + 128] = a1 + b1; v[i + 192] = a1 - b1;
    }
    for (int i = 0; i < 128; i++) {
        float a = v[i], b = v[i + 128];
        v[i] = a + b; v[i + 128] = a - b;
    }
#endif
}

void sq_fwht_forward(const float *src, float *dst, size_t len) {
    const float inv_sqrt256 = 0.0625f; /* 1 / sqrt(256) */
    for (size_t off = 0; off < len; off += SQ_HADAMARD_BLOCK) {
        float tmp[SQ_HADAMARD_BLOCK];
        for (int i = 0; i < SQ_HADAMARD_BLOCK; i++) {
            tmp[i] = src[off + i] * g_hadamard_signs[i];
        }
        fwht256_butterfly_inplace(tmp);
        for (int i = 0; i < SQ_HADAMARD_BLOCK; i++) {
            dst[off + i] = tmp[i] * inv_sqrt256;
        }
    }
}

void sq_fwht_inverse(const float *src, float *dst, size_t len) {
    const float inv_sqrt256 = 0.0625f;
    for (size_t off = 0; off < len; off += SQ_HADAMARD_BLOCK) {
        float tmp[SQ_HADAMARD_BLOCK];
        memcpy(tmp, src + off, sizeof(tmp));
        fwht256_butterfly_inplace(tmp);
        for (int i = 0; i < SQ_HADAMARD_BLOCK; i++) {
            dst[off + i] = tmp[i] * g_hadamard_signs[i] * inv_sqrt256;
        }
    }
}

/* ============================================================================
 * Neural Network Primitives
 * ============================================================================ */

float sq_dot_f32(const float *a, const float *b, int n) {
#if defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i),     acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    __m128 lo = _mm256_castps256_ps128(acc0);
    __m128 hi = _mm256_extractf128_ps(acc0, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    float sum = _mm_cvtss_f32(s);
    for (; i < n; i++) sum += a[i] * b[i];
    return sum;
#else
    float sum = 0.0f;
    for (int i = 0; i < n; i++) sum += a[i] * b[i];
    return sum;
#endif
}

void sq_rmsnorm(float *out, const float *x, const float *w, int n, float eps) {
    float ss = sq_dot_f32(x, x, n);
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    if (w) {
        for (int i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
    } else {
        for (int i = 0; i < n; i++) out[i] = x[i] * inv;
    }
}

void sq_layernorm(float *out, const float *x, const float *w, const float *b, int n, float eps) {
    float mean = 0.0f;
    for (int i = 0; i < n; i++) mean += x[i];
    mean /= (float)n;
    float var = 0.0f;
    for (int i = 0; i < n; i++) {
        float d = x[i] - mean;
        var += d * d;
    }
    float inv = 1.0f / sqrtf(var / (float)n + eps);
    for (int i = 0; i < n; i++) {
        float v = (x[i] - mean) * inv;
        if (w) v *= w[i];
        if (b) v += b[i];
        out[i] = v;
    }
}

void sq_softmax(float *x, int n) {
    if (n <= 0) return;
    float maxv = x[0];
    for (int i = 1; i < n; i++) {
        if (x[i] > maxv) maxv = x[i];
    }
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        x[i] = expf(x[i] - maxv);
        sum += x[i];
    }
    float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int i = 0; i < n; i++) x[i] *= inv;
}

void sq_silu_mul(float *gate, const float *up, int n) {
    for (int i = 0; i < n; i++) {
        float g = gate[i];
        float s = g / (1.0f + expf(-g));
        gate[i] = s * up[i];
    }
}

void sq_gelu_mul(float *gate, const float *up, int n) {
    const float c = 0.7978845608f; /* sqrt(2/pi) */
    for (int i = 0; i < n; i++) {
        float g = gate[i];
        float t = tanhf(c * (g + 0.044715f * g * g * g));
        gate[i] = 0.5f * g * (1.0f + t) * up[i];
    }
}

void sq_rope_apply(
    float *q, float *k,
    int n_head, int n_head_kv, int head_dim, int rope_dim,
    int pos, float freq_base, float freq_scale, int neox_style
) {
    if (rope_dim <= 0 || rope_dim > head_dim) rope_dim = head_dim;
    float p = (float)pos * freq_scale;

    if (neox_style) {
        int half = rope_dim / 2;
        for (int i = 0; i < half; i++) {
            float freq = 1.0f / powf(freq_base, (float)(2 * i) / (float)rope_dim);
            float val = p * freq;
            float fcr = cosf(val);
            float fci = sinf(val);

            for (int h = 0; h < n_head; h++) {
                float *vh = q + h * head_dim;
                float v0 = vh[i];
                float v1 = vh[i + half];
                vh[i]        = v0 * fcr - v1 * fci;
                vh[i + half] = v0 * fci + v1 * fcr;
            }
            for (int h = 0; h < n_head_kv; h++) {
                float *vh = k + h * head_dim;
                float v0 = vh[i];
                float v1 = vh[i + half];
                vh[i]        = v0 * fcr - v1 * fci;
                vh[i + half] = v0 * fci + v1 * fcr;
            }
        }
    } else {
        /* Standard LLaMA interleaved pairs (2i, 2i+1) */
        for (int i = 0; i < rope_dim; i += 2) {
            float freq = 1.0f / powf(freq_base, (float)i / (float)rope_dim);
            float val = p * freq;
            float fcr = cosf(val);
            float fci = sinf(val);

            for (int h = 0; h < n_head; h++) {
                float *vh = q + h * head_dim;
                float v0 = vh[i];
                float v1 = vh[i + 1];
                vh[i]     = v0 * fcr - v1 * fci;
                vh[i + 1] = v0 * fci + v1 * fcr;
            }
            for (int h = 0; h < n_head_kv; h++) {
                float *vh = k + h * head_dim;
                float v0 = vh[i];
                float v1 = vh[i + 1];
                vh[i]     = v0 * fcr - v1 * fci;
                vh[i + 1] = v0 * fci + v1 * fcr;
            }
        }
    }
}
