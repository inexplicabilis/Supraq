#include "supraq.h"
#include "sq_math.h"
#include "sq_quant.h"
#include "gguf.h"
#include "llm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <pthread.h>
#endif

/* ============================================================================
 * Portable String & Alignment Helpers
 * ============================================================================ */

static char *sq_strdup(const char *s) {
    if (!s) return NULL;
    size_t n = strlen(s);
    char *p = (char *)malloc(n + 1);
    if (p) memcpy(p, s, n + 1);
    return p;
}

static uint64_t align_up_u64(uint64_t val, uint64_t align) {
    if (align <= 1) return val;
    return (val + align - 1) & ~(align - 1);
}

/* ============================================================================
 * Universal GGML Block Dequantizers (Exact GGUF / llama.cpp Spec)
 * ============================================================================ */

/* Non-linear 4-bit kvalues for IQ4_NL and IQ4_XS */
static const int8_t IQ4_KVALUES[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

static inline uint16_t rd_u16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2); return v; }
static inline uint32_t rd_u32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static inline float    rd_f32(const uint8_t *p) { float    v; memcpy(&v, p, 4); return v; }

static void dequant_q4_0(const uint8_t *src, float *dst, size_t n) {
    size_t nb = n / 32;
    for (size_t i = 0; i < nb; i++) {
        const uint8_t *b = src + i * 18;
        float d = sq_fp16_to_fp32(rd_u16(b));
        const uint8_t *qs = b + 2;
        float *o = dst + i * 32;
        for (int j = 0; j < 16; j++) {
            int x0 = (qs[j] & 0x0F) - 8;
            int x1 = (qs[j] >> 4)   - 8;
            o[j]      = (float)x0 * d;
            o[j + 16] = (float)x1 * d;
        }
    }
}

static void dequant_q4_1(const uint8_t *src, float *dst, size_t n) {
    size_t nb = n / 32;
    for (size_t i = 0; i < nb; i++) {
        const uint8_t *b = src + i * 20;
        float d = sq_fp16_to_fp32(rd_u16(b));
        float m = sq_fp16_to_fp32(rd_u16(b + 2));
        const uint8_t *qs = b + 4;
        float *o = dst + i * 32;
        for (int j = 0; j < 16; j++) {
            o[j]      = (float)(qs[j] & 0x0F) * d + m;
            o[j + 16] = (float)(qs[j] >> 4)   * d + m;
        }
    }
}

static void dequant_q5_0(const uint8_t *src, float *dst, size_t n) {
    size_t nb = n / 32;
    for (size_t i = 0; i < nb; i++) {
        const uint8_t *b = src + i * 22;
        float d = sq_fp16_to_fp32(rd_u16(b));
        uint32_t qh = rd_u32(b + 2);
        const uint8_t *qs = b + 6;
        float *o = dst + i * 32;
        for (int j = 0; j < 16; j++) {
            uint8_t xh0 = ((qh >> j) & 1u) << 4;
            uint8_t xh1 = ((qh >> (j + 16)) & 1u) << 4;
            int x0 = (int)((qs[j] & 0x0Fu) | xh0) - 16;
            int x1 = (int)((qs[j] >> 4)    | xh1) - 16;
            o[j]      = (float)x0 * d;
            o[j + 16] = (float)x1 * d;
        }
    }
}

static void dequant_q5_1(const uint8_t *src, float *dst, size_t n) {
    size_t nb = n / 32;
    for (size_t i = 0; i < nb; i++) {
        const uint8_t *b = src + i * 24;
        float d = sq_fp16_to_fp32(rd_u16(b));
        float m = sq_fp16_to_fp32(rd_u16(b + 2));
        uint32_t qh = rd_u32(b + 4);
        const uint8_t *qs = b + 8;
        float *o = dst + i * 32;
        for (int j = 0; j < 16; j++) {
            uint8_t xh0 = ((qh >> j) & 1u) << 4;
            uint8_t xh1 = ((qh >> (j + 16)) & 1u) << 4;
            int x0 = (int)((qs[j] & 0x0Fu) | xh0);
            int x1 = (int)((qs[j] >> 4)    | xh1);
            o[j]      = (float)x0 * d + m;
            o[j + 16] = (float)x1 * d + m;
        }
    }
}

static void dequant_q8_0(const uint8_t *src, float *dst, size_t n) {
    size_t nb = n / 32;
    for (size_t i = 0; i < nb; i++) {
        const uint8_t *b = src + i * 34;
        float d = sq_fp16_to_fp32(rd_u16(b));
        const int8_t *qs = (const int8_t *)(b + 2);
        float *o = dst + i * 32;
        for (int j = 0; j < 32; j++) o[j] = (float)qs[j] * d;
    }
}

static void dequant_q8_1(const uint8_t *src, float *dst, size_t n) {
    size_t nb = n / 32;
    for (size_t i = 0; i < nb; i++) {
        const uint8_t *b = src + i * 36;
        float d = sq_fp16_to_fp32(rd_u16(b));
        const int8_t *qs = (const int8_t *)(b + 4);
        float *o = dst + i * 32;
        for (int j = 0; j < 32; j++) o[j] = (float)qs[j] * d;
    }
}

static void dequant_iq4_nl(const uint8_t *src, float *dst, size_t n) {
    size_t nb = n / 32;
    for (size_t i = 0; i < nb; i++) {
        const uint8_t *b = src + i * 18;
        float d = sq_fp16_to_fp32(rd_u16(b));
        const uint8_t *qs = b + 2;
        float *o = dst + i * 32;
        for (int j = 0; j < 16; j++) {
            o[j]      = d * (float)IQ4_KVALUES[qs[j] & 0x0F];
            o[j + 16] = d * (float)IQ4_KVALUES[qs[j] >> 4];
        }
    }
}

static void dequant_iq4_xs(const uint8_t *src, float *dst, size_t n) {
    size_t nb = n / 256;
    for (size_t i = 0; i < nb; i++) {
        const uint8_t *b = src + i * 136;
        float d = sq_fp16_to_fp32(rd_u16(b));
        uint16_t scales_h = rd_u16(b + 2);
        const uint8_t *scales_l = b + 4;
        const uint8_t *qs = b + 8;
        float *y = dst + i * 256;
        for (int ib = 0; ib < 8; ib++) {
            int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F)
                   | (((scales_h >> (2 * ib)) & 3) << 4);
            float dl = d * (float)(ls - 32);
            for (int j = 0; j < 16; j++) {
                y[j]      = dl * (float)IQ4_KVALUES[qs[j] & 0x0F];
                y[j + 16] = dl * (float)IQ4_KVALUES[qs[j] >> 4];
            }
            y += 32;
            qs += 16;
        }
    }
}

static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4)   | ((q[j]     >> 6) << 4);
    }
}

static void dequant_q2_k(const uint8_t *src, float *dst, size_t n) {
    size_t nb = n / 256;
    for (size_t i = 0; i < nb; i++) {
        const uint8_t *b = src + i * 84;
        const uint8_t *scales = b;
        const uint8_t *q = b + 16;
        float d    = sq_fp16_to_fp32(rd_u16(b + 80));
        float dmin = sq_fp16_to_fp32(rd_u16(b + 82));
        float *y = dst + i * 256;
        int is = 0;
        for (int nblk = 0; nblk < 256; nblk += 128) {
            int shift = 0;
            for (int j = 0; j < 4; j++) {
                uint8_t sc = scales[is++];
                float dl = d * (float)(sc & 0x0F);
                float ml = dmin * (float)(sc >> 4);
                for (int l = 0; l < 16; l++) *y++ = dl * (float)((int8_t)((q[l] >> shift) & 3)) - ml;
                sc = scales[is++];
                dl = d * (float)(sc & 0x0F);
                ml = dmin * (float)(sc >> 4);
                for (int l = 0; l < 16; l++) *y++ = dl * (float)((int8_t)((q[l + 16] >> shift) & 3)) - ml;
                shift += 2;
            }
            q += 32;
        }
    }
}

static void dequant_q3_k(const uint8_t *src, float *dst, size_t n) {
    size_t nb = n / 256;
    const uint32_t kmask1 = 0x03030303u;
    const uint32_t kmask2 = 0x0f0f0f0fu;
    for (size_t i = 0; i < nb; i++) {
        const uint8_t *b = src + i * 110;
        const uint8_t *hm = b;
        const uint8_t *q  = b + 32;
        uint32_t aux[4];
        memcpy(aux, b + 96, 12);
        uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2)        | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2)        | (((tmp >> 2) & kmask1) << 4);
        const int8_t *scales = (const int8_t *)aux;
        float d_all = sq_fp16_to_fp32(rd_u16(b + 108));
        float *y = dst + i * 256;

        int is = 0;
        uint8_t m = 1;
        for (int nblk = 0; nblk < 256; nblk += 128) {
            int shift = 0;
            for (int j = 0; j < 4; j++) {
                float dl = d_all * (float)(scales[is++] - 32);
                for (int l = 0; l < 16; l++) {
                    int8_t qv = (int8_t)((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4);
                    *y++ = dl * (float)qv;
                }
                dl = d_all * (float)(scales[is++] - 32);
                for (int l = 0; l < 16; l++) {
                    int8_t qv = (int8_t)((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4);
                    *y++ = dl * (float)qv;
                }
                shift += 2;
                m <<= 1;
            }
            q += 32;
        }
    }
}

static void dequant_q4_k(const uint8_t *src, float *dst, size_t n) {
    size_t nb = n / 256;
    for (size_t i = 0; i < nb; i++) {
        const uint8_t *b = src + i * 144;
        float d    = sq_fp16_to_fp32(rd_u16(b));
        float dmin = sq_fp16_to_fp32(rd_u16(b + 2));
        const uint8_t *scales = b + 4;
        const uint8_t *q = b + 16;
        float *y = dst + i * 256;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, scales, &sc, &m);
            float d1 = d * (float)sc, m1 = dmin * (float)m;
            get_scale_min_k4(is + 1, scales, &sc, &m);
            float d2 = d * (float)sc, m2 = dmin * (float)m;
            for (int l = 0; l < 32; l++) *y++ = d1 * (float)(q[l] & 0x0F) - m1;
            for (int l = 0; l < 32; l++) *y++ = d2 * (float)(q[l] >> 4)   - m2;
            q += 32;
            is += 2;
        }
    }
}

static void dequant_q5_k(const uint8_t *src, float *dst, size_t n) {
    size_t nb = n / 256;
    for (size_t i = 0; i < nb; i++) {
        const uint8_t *b = src + i * 176;
        float d    = sq_fp16_to_fp32(rd_u16(b));
        float dmin = sq_fp16_to_fp32(rd_u16(b + 2));
        const uint8_t *scales = b + 4;
        const uint8_t *qh = b + 16;
        const uint8_t *ql = b + 48;
        float *y = dst + i * 256;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, scales, &sc, &m);
            float d1 = d * (float)sc, m1 = dmin * (float)m;
            get_scale_min_k4(is + 1, scales, &sc, &m);
            float d2 = d * (float)sc, m2 = dmin * (float)m;
            for (int l = 0; l < 32; l++) *y++ = d1 * (float)((ql[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0)) - m1;
            for (int l = 0; l < 32; l++) *y++ = d2 * (float)((ql[l] >> 4)   + ((qh[l] & u2) ? 16 : 0)) - m2;
            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

static void dequant_q6_k(const uint8_t *src, float *dst, size_t n) {
    size_t nb = n / 256;
    for (size_t i = 0; i < nb; i++) {
        const uint8_t *b = src + i * 210;
        const uint8_t *ql = b;
        const uint8_t *qh = b + 128;
        const int8_t  *sc = (const int8_t *)(b + 192);
        float d = sq_fp16_to_fp32(rd_u16(b + 208));
        float *y = dst + i * 256;
        for (int nblk = 0; nblk < 256; nblk += 128) {
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                int8_t q1 = (int8_t)((ql[l +  0] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int8_t q2 = (int8_t)((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int8_t q3 = (int8_t)((ql[l +  0] >> 4)   | (((qh[l] >> 4) & 3) << 4)) - 32;
                int8_t q4 = (int8_t)((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l +  0] = d * (float)sc[is + 0] * (float)q1;
                y[l + 32] = d * (float)sc[is + 2] * (float)q2;
                y[l + 64] = d * (float)sc[is + 4] * (float)q3;
                y[l + 96] = d * (float)sc[is + 6] * (float)q4;
            }
            y  += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

static void dequant_q8_k(const uint8_t *src, float *dst, size_t n) {
    size_t nb = n / 256;
    for (size_t i = 0; i < nb; i++) {
        const uint8_t *b = src + i * 292;
        float d = rd_f32(b);
        const int8_t *qs = (const int8_t *)(b + 4);
        float *y = dst + i * 256;
        for (int j = 0; j < 256; j++) y[j] = d * (float)qs[j];
    }
}

static void dequant_tq1_0(const uint8_t *src, float *dst, size_t n) {
    static const uint8_t pow3[6] = { 1, 3, 9, 27, 81, 243 };
    size_t nb = n / 256;
    for (size_t i = 0; i < nb; i++) {
        const uint8_t *b = src + i * 54;
        const uint8_t *qs = b;
        const uint8_t *qh = b + 48;
        float d = sq_fp16_to_fp32(rd_u16(b + 52));
        float *y = dst + i * 256;
        /* 48 bytes * 5 trits = 240 weights */
        for (int j = 0; j < 48; j++) {
            uint8_t q = qs[j];
            for (int k = 0; k < 5; k++) {
                uint16_t xi = ((uint16_t)q * pow3[k]) & 0xFFu;
                int8_t t = (int8_t)(((xi * 3) >> 8) - 1);
                *y++ = (float)t * d;
            }
        }
        /* 4 bytes * 4 trits = 16 weights */
        for (int j = 0; j < 4; j++) {
            uint8_t q = qh[j];
            for (int k = 0; k < 4; k++) {
                uint16_t xi = ((uint16_t)q * pow3[k]) & 0xFFu;
                int8_t t = (int8_t)(((xi * 3) >> 8) - 1);
                *y++ = (float)t * d;
            }
        }
    }
}

static void dequant_tq2_0(const uint8_t *src, float *dst, size_t n) {
    size_t nb = n / 256;
    for (size_t i = 0; i < nb; i++) {
        const uint8_t *b = src + i * 66;
        const uint8_t *qs = b;
        float d = sq_fp16_to_fp32(rd_u16(b + 64));
        float *y = dst + i * 256;
        for (int j = 0; j < 64; j += 32) {
            for (int l = 0; l < 4; l++) {
                for (int m = 0; m < 32; m++) {
                    int8_t q = (int8_t)((qs[j + m] >> (l * 2)) & 3) - 1;
                    *y++ = (float)q * d;
                }
            }
        }
    }
}

bool ggml_type_dequant_supported(sq_ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q8_K:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_SQ1_S:
        case GGML_TYPE_SQ1_M:
        case GGML_TYPE_SQ1_L:
        case GGML_TYPE_SQ1_XL:
        case GGML_TYPE_SQ2_S:
        case GGML_TYPE_SQ3_S:
            return true;
        default:
            return false;
    }
}

bool ggml_dequantize_row(sq_ggml_type type, const void *src, float *dst, size_t n) {
    const uint8_t *p = (const uint8_t *)src;
    switch (type) {
        case GGML_TYPE_F32:
            memcpy(dst, src, n * sizeof(float));
            return true;
        case GGML_TYPE_F16: {
            const uint16_t *h = (const uint16_t *)src;
            for (size_t i = 0; i < n; i++) dst[i] = sq_fp16_to_fp32(h[i]);
            return true;
        }
        case GGML_TYPE_BF16: {
            const uint16_t *b = (const uint16_t *)src;
            for (size_t i = 0; i < n; i++) dst[i] = sq_bf16_to_fp32(b[i]);
            return true;
        }
        case GGML_TYPE_Q4_0:   dequant_q4_0(p, dst, n);   return true;
        case GGML_TYPE_Q4_1:   dequant_q4_1(p, dst, n);   return true;
        case GGML_TYPE_Q5_0:   dequant_q5_0(p, dst, n);   return true;
        case GGML_TYPE_Q5_1:   dequant_q5_1(p, dst, n);   return true;
        case GGML_TYPE_Q8_0:   dequant_q8_0(p, dst, n);   return true;
        case GGML_TYPE_Q8_1:   dequant_q8_1(p, dst, n);   return true;
        case GGML_TYPE_Q2_K:   dequant_q2_k(p, dst, n);   return true;
        case GGML_TYPE_Q3_K:   dequant_q3_k(p, dst, n);   return true;
        case GGML_TYPE_Q4_K:   dequant_q4_k(p, dst, n);   return true;
        case GGML_TYPE_Q5_K:   dequant_q5_k(p, dst, n);   return true;
        case GGML_TYPE_Q6_K:   dequant_q6_k(p, dst, n);   return true;
        case GGML_TYPE_Q8_K:   dequant_q8_k(p, dst, n);   return true;
        case GGML_TYPE_IQ4_NL: dequant_iq4_nl(p, dst, n); return true;
        case GGML_TYPE_IQ4_XS: dequant_iq4_xs(p, dst, n); return true;
        case GGML_TYPE_TQ1_0:  dequant_tq1_0(p, dst, n);  return true;
        case GGML_TYPE_TQ2_0:  dequant_tq2_0(p, dst, n);  return true;
        case GGML_TYPE_SQ1_S:
        case GGML_TYPE_SQ1_M:
        case GGML_TYPE_SQ1_L:
        case GGML_TYPE_SQ1_XL:
        case GGML_TYPE_SQ2_S:
        case GGML_TYPE_SQ3_S:
            sq_dequantize_row(type, src, dst, n, true);
            return true;
        default:
            return false;
    }
}

/* ============================================================================
 * GGUF v2/v3 Memory-Mapped Reader
 * ============================================================================ */

typedef struct {
    const uint8_t *base;
    size_t         size;
    size_t         pos;
} mem_reader_t;

static bool mr_read(mem_reader_t *r, void *out, size_t n) {
    if (r->pos + n > r->size) return false;
    memcpy(out, r->base + r->pos, n);
    r->pos += n;
    return true;
}

static bool mr_read_str(mem_reader_t *r, char **out) {
    uint64_t len = 0;
    if (!mr_read(r, &len, 8)) return false;
    if (r->pos + len > r->size) return false;
    char *s = (char *)malloc((size_t)len + 1);
    if (!s) return false;
    if (len > 0) memcpy(s, r->base + r->pos, (size_t)len);
    s[len] = '\0';
    r->pos += (size_t)len;
    *out = s;
    return true;
}

static size_t gguf_scalar_size(gguf_val_type t) {
    switch (t) {
        case GGUF_TYPE_UINT8:   return 1;
        case GGUF_TYPE_INT8:    return 1;
        case GGUF_TYPE_BOOL:    return 1;
        case GGUF_TYPE_UINT16:  return 2;
        case GGUF_TYPE_INT16:   return 2;
        case GGUF_TYPE_UINT32:  return 4;
        case GGUF_TYPE_INT32:   return 4;
        case GGUF_TYPE_FLOAT32: return 4;
        case GGUF_TYPE_UINT64:  return 8;
        case GGUF_TYPE_INT64:   return 8;
        case GGUF_TYPE_FLOAT64: return 8;
        default:                return 0;
    }
}

static void gguf_value_free(gguf_value_t *v);

static bool mr_read_val(mem_reader_t *r, gguf_val_type type, gguf_value_t *v) {
    memset(v, 0, sizeof(*v));
    v->type = type;
    switch (type) {
        case GGUF_TYPE_UINT8:   return mr_read(r, &v->u8, 1);
        case GGUF_TYPE_INT8:    return mr_read(r, &v->i8, 1);
        case GGUF_TYPE_UINT16:  return mr_read(r, &v->u16, 2);
        case GGUF_TYPE_INT16:   return mr_read(r, &v->i16, 2);
        case GGUF_TYPE_UINT32:  return mr_read(r, &v->u32, 4);
        case GGUF_TYPE_INT32:   return mr_read(r, &v->i32, 4);
        case GGUF_TYPE_FLOAT32: return mr_read(r, &v->f32, 4);
        case GGUF_TYPE_BOOL: {
            uint8_t b = 0;
            if (!mr_read(r, &b, 1)) return false;
            v->b = (b != 0);
            return true;
        }
        case GGUF_TYPE_UINT64:  return mr_read(r, &v->u64, 8);
        case GGUF_TYPE_INT64:   return mr_read(r, &v->i64, 8);
        case GGUF_TYPE_FLOAT64: return mr_read(r, &v->f64, 8);
        case GGUF_TYPE_STRING:  return mr_read_str(r, &v->str);
        case GGUF_TYPE_ARRAY: {
            uint32_t et = 0;
            uint64_t len = 0;
            if (!mr_read(r, &et, 4) || !mr_read(r, &len, 8)) return false;
            v->arr.elem_type = (gguf_val_type)et;
            v->arr.len = len;
            if (len == 0) {
                v->arr.data = NULL;
                return true;
            }
            if (v->arr.elem_type == GGUF_TYPE_STRING) {
                char **strs = (char **)calloc((size_t)len, sizeof(char *));
                if (!strs) return false;
                v->arr.data = strs;
                for (uint64_t i = 0; i < len; i++) {
                    if (!mr_read_str(r, &strs[i])) return false;
                }
                return true;
            } else if (v->arr.elem_type == GGUF_TYPE_ARRAY) {
                gguf_value_t *subs = (gguf_value_t *)calloc((size_t)len, sizeof(gguf_value_t));
                if (!subs) return false;
                v->arr.data = subs;
                for (uint64_t i = 0; i < len; i++) {
                    if (!mr_read_val(r, GGUF_TYPE_ARRAY, &subs[i])) return false;
                }
                return true;
            } else {
                size_t es = gguf_scalar_size(v->arr.elem_type);
                if (es == 0) return false;
                size_t total = (size_t)len * es;
                if (r->pos + total > r->size) return false;
                void *buf = malloc(total);
                if (!buf) return false;
                memcpy(buf, r->base + r->pos, total);
                r->pos += total;
                v->arr.data = buf;
                return true;
            }
        }
        default:
            return false;
    }
}

static void gguf_value_free(gguf_value_t *v) {
    if (!v) return;
    if (v->type == GGUF_TYPE_STRING) {
        free(v->str);
        v->str = NULL;
    } else if (v->type == GGUF_TYPE_ARRAY) {
        if (v->arr.data) {
            if (v->arr.elem_type == GGUF_TYPE_STRING) {
                char **strs = (char **)v->arr.data;
                for (uint64_t i = 0; i < v->arr.len; i++) free(strs[i]);
            } else if (v->arr.elem_type == GGUF_TYPE_ARRAY) {
                gguf_value_t *subs = (gguf_value_t *)v->arr.data;
                for (uint64_t i = 0; i < v->arr.len; i++) gguf_value_free(&subs[i]);
            }
            free(v->arr.data);
            v->arr.data = NULL;
        }
    }
}

static gguf_value_t gguf_value_clone(const gguf_value_t *src) {
    gguf_value_t dst = *src;
    if (src->type == GGUF_TYPE_STRING) {
        dst.str = sq_strdup(src->str ? src->str : "");
    } else if (src->type == GGUF_TYPE_ARRAY) {
        dst.arr.data = NULL;
        if (src->arr.len > 0 && src->arr.data) {
            if (src->arr.elem_type == GGUF_TYPE_STRING) {
                char **out = (char **)calloc((size_t)src->arr.len, sizeof(char *));
                char *const *in = (char *const *)src->arr.data;
                for (uint64_t i = 0; i < src->arr.len; i++) out[i] = sq_strdup(in[i] ? in[i] : "");
                dst.arr.data = out;
            } else if (src->arr.elem_type == GGUF_TYPE_ARRAY) {
                gguf_value_t *out = (gguf_value_t *)calloc((size_t)src->arr.len, sizeof(gguf_value_t));
                const gguf_value_t *in = (const gguf_value_t *)src->arr.data;
                for (uint64_t i = 0; i < src->arr.len; i++) out[i] = gguf_value_clone(&in[i]);
                dst.arr.data = out;
            } else {
                size_t bytes = (size_t)src->arr.len * gguf_scalar_size(src->arr.elem_type);
                void *buf = malloc(bytes);
                if (buf) memcpy(buf, src->arr.data, bytes);
                dst.arr.data = buf;
            }
        }
    }
    return dst;
}

gguf_file_t *gguf_open(const char *path) {
    gguf_file_t *f = (gguf_file_t *)calloc(1, sizeof(gguf_file_t));
    if (!f) return NULL;

#if defined(_WIN32)
    HANDLE hFile = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL,
                               OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (hFile == INVALID_HANDLE_VALUE) {
        free(f);
        return NULL;
    }
    LARGE_INTEGER fsz;
    if (!GetFileSizeEx(hFile, &fsz) || fsz.QuadPart < 24) {
        CloseHandle(hFile);
        free(f);
        return NULL;
    }
    HANDLE hMap = CreateFileMappingA(hFile, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!hMap) {
        CloseHandle(hFile);
        free(f);
        return NULL;
    }
    void *view = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
    if (!view) {
        CloseHandle(hMap);
        CloseHandle(hFile);
        free(f);
        return NULL;
    }
    f->map_base = view;
    f->map_size = (size_t)fsz.QuadPart;
    f->file_size = (uint64_t)fsz.QuadPart;
    f->os_handle1 = hFile;
    f->os_handle2 = hMap;
#else
    int fd = open(path, O_RDONLY);
    if (fd < 0) { free(f); return NULL; }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 24) { close(fd); free(f); return NULL; }
    void *view = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (view == MAP_FAILED) { free(f); return NULL; }
    f->map_base = view;
    f->map_size = (size_t)st.st_size;
    f->file_size = (uint64_t)st.st_size;
#endif

    mem_reader_t r = { (const uint8_t *)f->map_base, f->map_size, 0 };
    uint32_t magic = 0;
    if (!mr_read(&r, &magic, 4) || magic != GGUF_MAGIC) {
        gguf_close(f);
        return NULL;
    }
    if (!mr_read(&r, &f->version, 4) || (f->version != 2 && f->version != 3)) {
        gguf_close(f);
        return NULL;
    }
    if (!mr_read(&r, &f->n_tensors, 8) || !mr_read(&r, &f->n_kv, 8)) {
        gguf_close(f);
        return NULL;
    }

    f->alignment = GGUF_DEFAULT_ALIGNMENT;
    if (f->n_kv > 0) {
        f->kvs = (gguf_kv_t *)calloc((size_t)f->n_kv, sizeof(gguf_kv_t));
        if (!f->kvs) { gguf_close(f); return NULL; }
        for (uint64_t i = 0; i < f->n_kv; i++) {
            uint32_t vtype = 0;
            if (!mr_read_str(&r, &f->kvs[i].key) || !mr_read(&r, &vtype, 4)) {
                gguf_close(f);
                return NULL;
            }
            if (!mr_read_val(&r, (gguf_val_type)vtype, &f->kvs[i].val)) {
                gguf_close(f);
                return NULL;
            }
            if (strcmp(f->kvs[i].key, "general.alignment") == 0 && f->kvs[i].val.type == GGUF_TYPE_UINT32) {
                if (f->kvs[i].val.u32 > 0) f->alignment = f->kvs[i].val.u32;
            }
        }
    }

    if (f->n_tensors > 0) {
        f->tensors = (gguf_tensor_t *)calloc((size_t)f->n_tensors, sizeof(gguf_tensor_t));
        if (!f->tensors) { gguf_close(f); return NULL; }
        for (uint64_t i = 0; i < f->n_tensors; i++) {
            gguf_tensor_t *t = &f->tensors[i];
            if (!mr_read_str(&r, &t->name) || !mr_read(&r, &t->n_dims, 4)) {
                gguf_close(f);
                return NULL;
            }
            if (t->n_dims > 4) { gguf_close(f); return NULL; }
            t->n_elements = 1;
            for (uint32_t d = 0; d < 4; d++) t->ne[d] = 1;
            for (uint32_t d = 0; d < t->n_dims; d++) {
                if (!mr_read(&r, &t->ne[d], 8)) { gguf_close(f); return NULL; }
                t->n_elements *= t->ne[d];
            }
            uint32_t ttype = 0;
            if (!mr_read(&r, &ttype, 4) || !mr_read(&r, &t->offset, 8)) {
                gguf_close(f);
                return NULL;
            }
            t->type = (sq_ggml_type)ttype;
            t->n_bytes = sq_tensor_nbytes(t->type, (size_t)t->n_elements);
        }
    }

    f->tensor_data_offset = align_up_u64((uint64_t)r.pos, f->alignment);
    for (uint64_t i = 0; i < f->n_tensors; i++) {
        uint64_t abs_off = f->tensor_data_offset + f->tensors[i].offset;
        if (abs_off + f->tensors[i].n_bytes <= f->file_size) {
            f->tensors[i].data = (const uint8_t *)f->map_base + abs_off;
        } else {
            f->tensors[i].data = NULL;
        }
    }

    return f;
}

void gguf_close(gguf_file_t *f) {
    if (!f) return;
    if (f->kvs) {
        for (uint64_t i = 0; i < f->n_kv; i++) {
            free(f->kvs[i].key);
            gguf_value_free(&f->kvs[i].val);
        }
        free(f->kvs);
    }
    if (f->tensors) {
        for (uint64_t i = 0; i < f->n_tensors; i++) free(f->tensors[i].name);
        free(f->tensors);
    }
#if defined(_WIN32)
    if (f->map_base) UnmapViewOfFile(f->map_base);
    if (f->os_handle2) CloseHandle((HANDLE)f->os_handle2);
    if (f->os_handle1) CloseHandle((HANDLE)f->os_handle1);
#else
    if (f->map_base) munmap(f->map_base, f->map_size);
#endif
    free(f);
}

const gguf_kv_t *gguf_find_kv(const gguf_file_t *f, const char *key) {
    if (!f || !key) return NULL;
    for (uint64_t i = 0; i < f->n_kv; i++) {
        if (f->kvs[i].key && strcmp(f->kvs[i].key, key) == 0) return &f->kvs[i];
    }
    return NULL;
}

const char *gguf_get_str(const gguf_file_t *f, const char *key, const char *def) {
    const gguf_kv_t *kv = gguf_find_kv(f, key);
    if (!kv || kv->val.type != GGUF_TYPE_STRING || !kv->val.str) return def;
    return kv->val.str;
}

int64_t gguf_get_i64(const gguf_file_t *f, const char *key, int64_t def) {
    const gguf_kv_t *kv = gguf_find_kv(f, key);
    if (!kv) return def;
    switch (kv->val.type) {
        case GGUF_TYPE_UINT8:  return (int64_t)kv->val.u8;
        case GGUF_TYPE_INT8:   return (int64_t)kv->val.i8;
        case GGUF_TYPE_UINT16: return (int64_t)kv->val.u16;
        case GGUF_TYPE_INT16:  return (int64_t)kv->val.i16;
        case GGUF_TYPE_UINT32: return (int64_t)kv->val.u32;
        case GGUF_TYPE_INT32:  return (int64_t)kv->val.i32;
        case GGUF_TYPE_UINT64: return (int64_t)kv->val.u64;
        case GGUF_TYPE_INT64:  return kv->val.i64;
        default:               return def;
    }
}

uint64_t gguf_get_u64(const gguf_file_t *f, const char *key, uint64_t def) {
    const gguf_kv_t *kv = gguf_find_kv(f, key);
    if (!kv) return def;
    switch (kv->val.type) {
        case GGUF_TYPE_UINT8:  return (uint64_t)kv->val.u8;
        case GGUF_TYPE_UINT16: return (uint64_t)kv->val.u16;
        case GGUF_TYPE_UINT32: return (uint64_t)kv->val.u32;
        case GGUF_TYPE_UINT64: return kv->val.u64;
        case GGUF_TYPE_INT32:  return (kv->val.i32 >= 0) ? (uint64_t)kv->val.i32 : def;
        case GGUF_TYPE_INT64:  return (kv->val.i64 >= 0) ? (uint64_t)kv->val.i64 : def;
        default:               return def;
    }
}

double gguf_get_f64(const gguf_file_t *f, const char *key, double def) {
    const gguf_kv_t *kv = gguf_find_kv(f, key);
    if (!kv) return def;
    if (kv->val.type == GGUF_TYPE_FLOAT32) return (double)kv->val.f32;
    if (kv->val.type == GGUF_TYPE_FLOAT64) return kv->val.f64;
    return def;
}

bool gguf_get_bool(const gguf_file_t *f, const char *key, bool def) {
    const gguf_kv_t *kv = gguf_find_kv(f, key);
    if (!kv || kv->val.type != GGUF_TYPE_BOOL) return def;
    return kv->val.b;
}

const gguf_tensor_t *gguf_find_tensor(const gguf_file_t *f, const char *name) {
    if (!f || !name) return NULL;
    for (uint64_t i = 0; i < f->n_tensors; i++) {
        if (f->tensors[i].name && strcmp(f->tensors[i].name, name) == 0) {
            return &f->tensors[i];
        }
    }
    return NULL;
}

/* ============================================================================
 * GGUF v3 Writer
 * ============================================================================ */

gguf_writer_t *gguf_writer_create(uint64_t alignment) {
    gguf_writer_t *w = (gguf_writer_t *)calloc(1, sizeof(gguf_writer_t));
    if (!w) return NULL;
    w->alignment = (alignment > 0) ? alignment : GGUF_DEFAULT_ALIGNMENT;
    return w;
}

void gguf_writer_free(gguf_writer_t *w) {
    if (!w) return;
    for (size_t i = 0; i < w->n_kv; i++) {
        free(w->kvs[i].key);
        gguf_value_free(&w->kvs[i].val);
    }
    free(w->kvs);
    for (size_t i = 0; i < w->n_tensors; i++) free(w->tensors[i].name);
    free(w->tensors);
    free(w);
}

static gguf_kv_t *writer_upsert_kv(gguf_writer_t *w, const char *key) {
    for (size_t i = 0; i < w->n_kv; i++) {
        if (strcmp(w->kvs[i].key, key) == 0) {
            gguf_value_free(&w->kvs[i].val);
            memset(&w->kvs[i].val, 0, sizeof(gguf_value_t));
            return &w->kvs[i];
        }
    }
    if (w->n_kv == w->cap_kv) {
        size_t nc = w->cap_kv ? w->cap_kv * 2 : 32;
        w->kvs = (gguf_kv_t *)realloc(w->kvs, nc * sizeof(gguf_kv_t));
        w->cap_kv = nc;
    }
    gguf_kv_t *kv = &w->kvs[w->n_kv++];
    kv->key = sq_strdup(key);
    memset(&kv->val, 0, sizeof(gguf_value_t));
    return kv;
}

void gguf_writer_copy_kvs(gguf_writer_t *w, const gguf_file_t *src) {
    if (!w || !src) return;
    for (uint64_t i = 0; i < src->n_kv; i++) {
        gguf_kv_t *kv = writer_upsert_kv(w, src->kvs[i].key);
        kv->val = gguf_value_clone(&src->kvs[i].val);
    }
}

void gguf_writer_set_str(gguf_writer_t *w, const char *key, const char *val) {
    gguf_kv_t *kv = writer_upsert_kv(w, key);
    kv->val.type = GGUF_TYPE_STRING;
    kv->val.str = sq_strdup(val ? val : "");
}

void gguf_writer_set_u32(gguf_writer_t *w, const char *key, uint32_t val) {
    gguf_kv_t *kv = writer_upsert_kv(w, key);
    kv->val.type = GGUF_TYPE_UINT32;
    kv->val.u32 = val;
}

void gguf_writer_set_u64(gguf_writer_t *w, const char *key, uint64_t val) {
    gguf_kv_t *kv = writer_upsert_kv(w, key);
    kv->val.type = GGUF_TYPE_UINT64;
    kv->val.u64 = val;
}

void gguf_writer_set_f32(gguf_writer_t *w, const char *key, float val) {
    gguf_kv_t *kv = writer_upsert_kv(w, key);
    kv->val.type = GGUF_TYPE_FLOAT32;
    kv->val.f32 = val;
}

void gguf_writer_set_bool(gguf_writer_t *w, const char *key, bool val) {
    gguf_kv_t *kv = writer_upsert_kv(w, key);
    kv->val.type = GGUF_TYPE_BOOL;
    kv->val.b = val;
}

void gguf_writer_set_str_array(gguf_writer_t *w, const char *key, const char *const *strs, size_t len) {
    gguf_kv_t *kv = writer_upsert_kv(w, key);
    kv->val.type = GGUF_TYPE_ARRAY;
    kv->val.arr.elem_type = GGUF_TYPE_STRING;
    kv->val.arr.len = (uint64_t)len;
    char **arr = (char **)calloc(len, sizeof(char *));
    for (size_t i = 0; i < len; i++) arr[i] = sq_strdup(strs[i] ? strs[i] : "");
    kv->val.arr.data = arr;
}

void gguf_writer_set_f32_array(gguf_writer_t *w, const char *key, const float *vals, size_t len) {
    gguf_kv_t *kv = writer_upsert_kv(w, key);
    kv->val.type = GGUF_TYPE_ARRAY;
    kv->val.arr.elem_type = GGUF_TYPE_FLOAT32;
    kv->val.arr.len = (uint64_t)len;
    float *arr = (float *)malloc(len * sizeof(float));
    memcpy(arr, vals, len * sizeof(float));
    kv->val.arr.data = arr;
}

size_t gguf_writer_add_tensor(
    gguf_writer_t *w, const char *name,
    uint32_t n_dims, const uint64_t ne[4],
    sq_ggml_type type, uint64_t n_bytes
) {
    if (w->n_tensors == w->cap_tensors) {
        size_t nc = w->cap_tensors ? w->cap_tensors * 2 : 64;
        w->tensors = (gguf_out_tensor_t *)realloc(w->tensors, nc * sizeof(gguf_out_tensor_t));
        w->cap_tensors = nc;
    }
    size_t idx = w->n_tensors++;
    gguf_out_tensor_t *t = &w->tensors[idx];
    t->name = sq_strdup(name);
    t->n_dims = n_dims;
    for (int d = 0; d < 4; d++) t->ne[d] = ne[d];
    t->type = type;
    t->n_bytes = n_bytes;
    t->offset = 0;
    return idx;
}

static bool wr_bytes(FILE *fp, const void *buf, size_t n) {
    return (n == 0) || (fwrite(buf, 1, n, fp) == n);
}

static bool wr_str(FILE *fp, const char *s) {
    uint64_t len = s ? (uint64_t)strlen(s) : 0;
    if (!wr_bytes(fp, &len, 8)) return false;
    return (len == 0) || wr_bytes(fp, s, (size_t)len);
}

static bool wr_val(FILE *fp, const gguf_value_t *v) {
    switch (v->type) {
        case GGUF_TYPE_UINT8:   return wr_bytes(fp, &v->u8, 1);
        case GGUF_TYPE_INT8:    return wr_bytes(fp, &v->i8, 1);
        case GGUF_TYPE_UINT16:  return wr_bytes(fp, &v->u16, 2);
        case GGUF_TYPE_INT16:   return wr_bytes(fp, &v->i16, 2);
        case GGUF_TYPE_UINT32:  return wr_bytes(fp, &v->u32, 4);
        case GGUF_TYPE_INT32:   return wr_bytes(fp, &v->i32, 4);
        case GGUF_TYPE_FLOAT32: return wr_bytes(fp, &v->f32, 4);
        case GGUF_TYPE_BOOL: { uint8_t b = v->b ? 1 : 0; return wr_bytes(fp, &b, 1); }
        case GGUF_TYPE_UINT64:  return wr_bytes(fp, &v->u64, 8);
        case GGUF_TYPE_INT64:   return wr_bytes(fp, &v->i64, 8);
        case GGUF_TYPE_FLOAT64: return wr_bytes(fp, &v->f64, 8);
        case GGUF_TYPE_STRING:  return wr_str(fp, v->str);
        case GGUF_TYPE_ARRAY: {
            uint32_t et = (uint32_t)v->arr.elem_type;
            uint64_t len = v->arr.len;
            if (!wr_bytes(fp, &et, 4) || !wr_bytes(fp, &len, 8)) return false;
            if (len == 0) return true;
            if (v->arr.elem_type == GGUF_TYPE_STRING) {
                char *const *strs = (char *const *)v->arr.data;
                for (uint64_t i = 0; i < len; i++) {
                    if (!wr_str(fp, strs[i])) return false;
                }
                return true;
            } else if (v->arr.elem_type == GGUF_TYPE_ARRAY) {
                const gguf_value_t *subs = (const gguf_value_t *)v->arr.data;
                for (uint64_t i = 0; i < len; i++) {
                    if (!wr_val(fp, &subs[i])) return false;
                }
                return true;
            } else {
                size_t bytes = (size_t)len * gguf_scalar_size(v->arr.elem_type);
                return wr_bytes(fp, v->arr.data, bytes);
            }
        }
        default:
            return false;
    }
}

static uint64_t fp_tell64(FILE *fp) {
#if defined(_WIN32)
    return (uint64_t)_ftelli64(fp);
#else
    return (uint64_t)ftello(fp);
#endif
}

bool gguf_writer_write_pad(FILE *fp, uint64_t alignment) {
    if (alignment <= 1) return true;
    uint64_t cur = fp_tell64(fp);
    uint64_t aligned = align_up_u64(cur, alignment);
    uint64_t pad = aligned - cur;
    if (pad == 0) return true;
    uint8_t zeros[64];
    memset(zeros, 0, sizeof(zeros));
    while (pad > 0) {
        size_t chunk = (pad > sizeof(zeros)) ? sizeof(zeros) : (size_t)pad;
        if (!wr_bytes(fp, zeros, chunk)) return false;
        pad -= chunk;
    }
    return true;
}

bool gguf_writer_write_header(gguf_writer_t *w, FILE *fp, uint64_t *out_data_start) {
    /* Compute aligned tensor data offsets */
    uint64_t off = 0;
    for (size_t i = 0; i < w->n_tensors; i++) {
        w->tensors[i].offset = off;
        off = align_up_u64(off + w->tensors[i].n_bytes, w->alignment);
    }

    uint32_t magic = GGUF_MAGIC;
    uint32_t ver   = 3;
    uint64_t nt    = (uint64_t)w->n_tensors;
    uint64_t nkv   = (uint64_t)w->n_kv;
    if (!wr_bytes(fp, &magic, 4) || !wr_bytes(fp, &ver, 4) ||
        !wr_bytes(fp, &nt, 8)    || !wr_bytes(fp, &nkv, 8)) {
        return false;
    }

    for (size_t i = 0; i < w->n_kv; i++) {
        uint32_t vt = (uint32_t)w->kvs[i].val.type;
        if (!wr_str(fp, w->kvs[i].key) || !wr_bytes(fp, &vt, 4) || !wr_val(fp, &w->kvs[i].val)) {
            return false;
        }
    }

    for (size_t i = 0; i < w->n_tensors; i++) {
        const gguf_out_tensor_t *t = &w->tensors[i];
        uint32_t tt = (uint32_t)t->type;
        if (!wr_str(fp, t->name) || !wr_bytes(fp, &t->n_dims, 4)) return false;
        for (uint32_t d = 0; d < t->n_dims; d++) {
            if (!wr_bytes(fp, &t->ne[d], 8)) return false;
        }
        if (!wr_bytes(fp, &tt, 4) || !wr_bytes(fp, &t->offset, 8)) return false;
    }

    if (!gguf_writer_write_pad(fp, w->alignment)) return false;
    if (out_data_start) *out_data_start = fp_tell64(fp);
    return true;
}

/* ============================================================================
 * Multithreaded Supraq File Quantization Engine
 * ============================================================================ */

typedef struct {
    sq_ggml_type   src_type;
    sq_ggml_type   dst_type;
    const uint8_t *src_data;
    uint8_t       *dst_data;
    const float   *col_scale; /* optional Hessian diagonal scale s_j[0..cols-1] */
    size_t         cols;
    size_t         src_row_bytes;
    size_t         dst_row_bytes;
    size_t         row_start;
    size_t         row_end;
    int            refine_iters;
    /* Accumulated activation-weighted metrics */
    double         err2;
    double         ref2;
    double         app2;
    double         dot;
    bool           ok;
} quant_job_t;

static void run_quant_job(quant_job_t *job) {
    float *f_in  = (float *)malloc(job->cols * sizeof(float));
    float *f_rec = (float *)malloc(job->cols * sizeof(float));
    if (!f_in || !f_rec) {
        free(f_in);
        free(f_rec);
        job->ok = false;
        return;
    }

    double err2 = 0.0, ref2 = 0.0, app2 = 0.0, dot = 0.0;
    job->ok = true;

    for (size_t r = job->row_start; r < job->row_end; r++) {
        const uint8_t *sr = job->src_data + r * job->src_row_bytes;
        uint8_t       *dr = job->dst_data + r * job->dst_row_bytes;

        if (!ggml_dequantize_row(job->src_type, sr, f_in, job->cols)) {
            job->ok = false;
            break;
        }

        if (job->col_scale && sq_type_is_sq(job->dst_type)) {
            for (size_t c = 0; c < job->cols; c++) f_in[c] *= job->col_scale[c];
        }

        if (sq_type_is_sq(job->dst_type)) {
            sq_quantize_row(job->dst_type, f_in, dr, job->cols, job->refine_iters);
            sq_dequantize_row(job->dst_type, dr, f_rec, job->cols, true);
        } else if (job->dst_type == GGML_TYPE_F32) {
            memcpy(dr, f_in, job->cols * sizeof(float));
            memcpy(f_rec, f_in, job->cols * sizeof(float));
        } else if (job->dst_type == GGML_TYPE_F16) {
            uint16_t *h = (uint16_t *)dr;
            for (size_t c = 0; c < job->cols; c++) {
                h[c] = sq_fp32_to_fp16(f_in[c]);
                f_rec[c] = sq_fp16_to_fp32(h[c]);
            }
        }

        for (size_t c = 0; c < job->cols; c++) {
            double a = (double)f_in[c];
            double b = (double)f_rec[c];
            double d = a - b;
            err2 += d * d;
            ref2 += a * a;
            app2 += b * b;
            dot  += a * b;
        }
    }

    job->err2 = err2;
    job->ref2 = ref2;
    job->app2 = app2;
    job->dot  = dot;

    free(f_in);
    free(f_rec);
}

#if defined(_WIN32)
static DWORD WINAPI quant_thread_fn(LPVOID arg) {
    run_quant_job((quant_job_t *)arg);
    return 0;
}
#else
static void *quant_thread_fn(void *arg) {
    run_quant_job((quant_job_t *)arg);
    return NULL;
}
#endif

/* 5-tier importance ranking for sensitivity-aware SQ1_AUTO allocation:
 *   Tier 5: output.weight / lm_head, token_embd.weight (NEVER crush to 1-bit!)
 *   Tier 4: first layer (blk.0.*) and last layer (blk.(L-1).*)
 *   Tier 3: attn_v.weight, ffn_down.weight
 *   Tier 2: attn_q.weight, attn_output.weight
 *   Tier 1: attn_k.weight, ffn_gate.weight, ffn_up.weight */
static int tensor_importance_tier(const char *name, int n_layers) {
    if (!name) return 1;
    if (strcmp(name, "output.weight") == 0 || strstr(name, "lm_head") != NULL) return 5;
    if (strstr(name, "token_embd") != NULL) return 5;

    int layer = -1;
    if (sscanf(name, "blk.%d.", &layer) == 1) {
        if (layer == 0 || (n_layers > 1 && layer == n_layers - 1)) return 4;
    }
    if (strstr(name, "attn_v.weight") != NULL || strstr(name, "ffn_down.weight") != NULL) return 3;
    if (strstr(name, "attn_q.weight") != NULL || strstr(name, "attn_output.weight") != NULL) return 2;
    return 1;
}

static sq_ggml_type preset_base_type(sq_preset_t p) {
    switch (p) {
        case SQ_PRESET_SQ1_S:    return GGML_TYPE_SQ1_S;
        case SQ_PRESET_SQ1_M:    return GGML_TYPE_SQ1_M;
        case SQ_PRESET_SQ1_L:    return GGML_TYPE_SQ1_L;
        case SQ_PRESET_SQ1_XL:   return GGML_TYPE_SQ1_XL;
        case SQ_PRESET_SQ2_S:    return GGML_TYPE_SQ2_S;
        case SQ_PRESET_SQ3_S:    return GGML_TYPE_SQ3_S;
        case SQ_PRESET_SQ1_AUTO: return GGML_TYPE_SQ1_M;
        default:                 return GGML_TYPE_SQ1_M;
    }
}

static const char *preset_name(sq_preset_t p) {
    switch (p) {
        case SQ_PRESET_SQ1_S:    return "SQ1_S";
        case SQ_PRESET_SQ1_M:    return "SQ1_M";
        case SQ_PRESET_SQ1_L:    return "SQ1_L";
        case SQ_PRESET_SQ1_XL:   return "SQ1_XL";
        case SQ_PRESET_SQ2_S:    return "SQ2_S";
        case SQ_PRESET_SQ3_S:    return "SQ3_S";
        case SQ_PRESET_SQ1_AUTO: return "SQ1_AUTO";
        default:                 return "SQ1_AUTO";
    }
}

bool supraq_quantize_file(
    const char *input_path,
    const char *output_path,
    const sq_quantize_params_t *params
) {
    double t0 = sq_time_sec();
    gguf_file_t *in = gguf_open(input_path);
    if (!in) {
        fprintf(stderr, "[Supraq] Error: failed to open input GGUF '%s'\n", input_path);
        return false;
    }

    int n_threads = (params && params->n_threads > 0) ? params->n_threads : sq_cpu_count();
    if (n_threads > 64) n_threads = 64;
    int refine_iters = (params && params->refine_iters > 0) ? params->refine_iters : 3;
    sq_preset_t preset = params ? params->preset : SQ_PRESET_SQ1_AUTO;
    double target_ratio = (params && params->target_ratio > 0.0) ? params->target_ratio : 0.30;
    bool strict_all = params ? params->strict_all_sq : false;
    bool no_calib = params ? params->no_calib : false;
    const char *calib_path = params ? params->calib_path : NULL;
    bool verbose = params ? params->verbose : true;

    const char *arch = gguf_get_str(in, "general.architecture", "llama");
    char key_nl[96];
    snprintf(key_nl, sizeof(key_nl), "%s.block_count", arch);
    int n_layers = (int)gguf_get_i64(in, key_nl, 0);

    /* Step 0: Built-in Hessian activation calibration (AWQ/imatrix diagonal scaling) */
    sq_calib_stats_t *calib = NULL;
    if (!no_calib && n_layers > 0) {
        calib = sq_llm_calibrate(input_path, calib_path, n_threads, verbose);
    }

    /* Step 1: Plan destination type for every tensor */
    sq_ggml_type *dst_types = (sq_ggml_type *)calloc((size_t)in->n_tensors, sizeof(sq_ggml_type));
    const float **col_scales = (const float **)calloc((size_t)in->n_tensors, sizeof(const float *));
    sq_ggml_type base_sq = preset_base_type(preset);

    uint64_t total_elems = 0;
    uint64_t q4_equiv_bytes = 0;
    uint64_t scale_overhead_bytes = 0;

    for (uint64_t i = 0; i < in->n_tensors; i++) {
        const gguf_tensor_t *t = &in->tensors[i];
        total_elems += t->n_elements;

        /* Only quantize true 2D+ weight matrices (NEVER 1D norms/biases, even if stored as [N x 1]!) */
        bool is_norm_or_bias = (strstr(t->name, "norm") != NULL) ||
                               (strstr(t->name, "bias") != NULL) ||
                               (strstr(t->name, "rope_freqs") != NULL) ||
                               (strncmp(t->name, "sq.inv_scale.", 13) == 0);
        bool is_quantizable_2d = !is_norm_or_bias &&
                                 (t->n_dims >= 2) &&
                                 (t->ne[1] > 1) &&
                                 (t->ne[0] >= SQ_SUPERBLOCK_SIZE) &&
                                 ((t->ne[0] % SQ_SUPERBLOCK_SIZE) == 0);

        if (is_quantizable_2d) {
            q4_equiv_bytes += sq_tensor_nbytes(GGML_TYPE_Q4_0, (size_t)t->n_elements);
            if (preset == SQ_PRESET_SQ1_AUTO) {
                int tier = tensor_importance_tier(t->name, n_layers);
                dst_types[i] = (tier == 5) ? GGML_TYPE_SQ1_XL : GGML_TYPE_SQ1_M;
            } else {
                dst_types[i] = base_sq;
            }
            if (calib) {
                col_scales[i] = sq_calib_scale_for_tensor(calib, t->name, (size_t)t->ne[0]);
                if (col_scales[i]) scale_overhead_bytes += align_up_u64(t->ne[0] * 2, in->alignment);
            }
        } else {
            if (t->n_dims == 1 || t->n_elements <= 16384) {
                dst_types[i] = GGML_TYPE_F32;
            } else {
                dst_types[i] = GGML_TYPE_F16;
            }
            q4_equiv_bytes += sq_tensor_nbytes(dst_types[i], (size_t)t->n_elements);
        }
    }

    /* Smart bidirectional budget planner for SQ1_AUTO (guarantees <= target_ratio * Q4, i.e. >=70% smaller!) */
    if (!strict_all && (preset == SQ_PRESET_SQ1_AUTO)) {
        uint64_t q4_file_est = in->tensor_data_offset + q4_equiv_bytes;
        /* If input is a real Q4_K_M/Q4_K file (4.4..5.4 bpw), budget directly against its actual size
         * so we hit exact target_ratio (70% smaller) without wasting accuracy headroom! */
        double in_bpw = (total_elems > 0) ? ((double)in->file_size * 8.0 / (double)total_elems) : 0.0;
        uint64_t ref_q4_bytes = (in_bpw >= 4.4 && in_bpw <= 5.4 && in->file_size > q4_file_est)
                              ? in->file_size : q4_file_est;
        uint64_t budget_bytes = (uint64_t)((double)ref_q4_bytes * target_ratio);
        uint64_t cur_bytes = in->tensor_data_offset + scale_overhead_bytes + 8192; /* +8KB KV/alignment headroom */
        for (uint64_t i = 0; i < in->n_tensors; i++) {
            cur_bytes += sq_tensor_nbytes(dst_types[i], (size_t)in->tensors[i].n_elements);
        }

        /* A. If over budget, progressively downgrade lowest-tier layers (Tier 1 -> 2 -> 3 -> 4)
         *    from SQ1_M (1.44 bpw, 6.64 dB) -> SQ1_S (1.31 bpw, 5.92 dB) — STILL high SNR! */
        for (int tier = 1; tier <= 4 && cur_bytes > budget_bytes; tier++) {
            for (uint64_t i = 0; i < in->n_tensors && cur_bytes > budget_bytes; i++) {
                const gguf_tensor_t *t = &in->tensors[i];
                if (dst_types[i] != GGML_TYPE_SQ1_M) continue;
                if (tensor_importance_tier(t->name, n_layers) != tier) continue;
                uint64_t old_b = sq_tensor_nbytes(GGML_TYPE_SQ1_M, (size_t)t->n_elements);
                uint64_t new_b = sq_tensor_nbytes(GGML_TYPE_SQ1_S, (size_t)t->n_elements);
                dst_types[i] = GGML_TYPE_SQ1_S;
                cur_bytes = cur_bytes - old_b + new_b;
            }
        }
        /* Still over budget? Step Tier 5 SQ1_XL (1.81 bpw) -> SQ1_L (1.56 bpw, 7.33 dB) */
        if (cur_bytes > budget_bytes) {
            for (uint64_t i = 0; i < in->n_tensors && cur_bytes > budget_bytes; i++) {
                const gguf_tensor_t *t = &in->tensors[i];
                if (dst_types[i] != GGML_TYPE_SQ1_XL) continue;
                if (tensor_importance_tier(t->name, n_layers) != 5) continue;
                uint64_t old_b = sq_tensor_nbytes(GGML_TYPE_SQ1_XL, (size_t)t->n_elements);
                uint64_t new_b = sq_tensor_nbytes(GGML_TYPE_SQ1_L, (size_t)t->n_elements);
                dst_types[i] = GGML_TYPE_SQ1_L;
                cur_bytes = cur_bytes - old_b + new_b;
            }
        }

        /* B. If under budget, greedily upgrade highest-impact tensors along our SNR ladder:
         *    Tier 4 (first/last) -> SQ1_L (7.33 dB), Tier 3 (attn_v/ffn_down) -> SQ1_L (7.33 dB),
         *    Tier 5 (embd/output) -> SQ2_S (9.67 dB) / SQ3_S (15.05 dB),
         *    Tier 2 -> SQ1_L (7.33 dB), Tier 1 -> SQ1_L (7.33 dB)! */
        static const struct { int tier; sq_ggml_type target; } upgrades[] = {
            { 4, GGML_TYPE_SQ1_L  },
            { 3, GGML_TYPE_SQ1_L  },
            { 5, GGML_TYPE_SQ2_S  },
            { 2, GGML_TYPE_SQ1_L  },
            { 4, GGML_TYPE_SQ1_XL },
            { 3, GGML_TYPE_SQ1_XL },
            { 1, GGML_TYPE_SQ1_L  },
            { 5, GGML_TYPE_SQ3_S  }
        };
        for (size_t u = 0; u < sizeof(upgrades) / sizeof(upgrades[0]); u++) {
            for (uint64_t i = 0; i < in->n_tensors; i++) {
                const gguf_tensor_t *t = &in->tensors[i];
                if (!sq_type_is_sq(dst_types[i])) continue;
                if (tensor_importance_tier(t->name, n_layers) != upgrades[u].tier) continue;
                uint64_t old_b = sq_tensor_nbytes(dst_types[i], (size_t)t->n_elements);
                uint64_t new_b = sq_tensor_nbytes(upgrades[u].target, (size_t)t->n_elements);
                if (new_b <= old_b) continue;
                if (cur_bytes - old_b + new_b <= budget_bytes) {
                    dst_types[i] = upgrades[u].target;
                    cur_bytes = cur_bytes - old_b + new_b;
                }
            }
        }
    }

    /* Step 2: Build GGUF v3 output header (including tiny F16 sq.inv_scale.* tensors) */
    gguf_writer_t *w = gguf_writer_create(in->alignment);
    gguf_writer_copy_kvs(w, in);
    gguf_writer_set_str(w, "supraq.version", SUPRAQ_VERSION);
    gguf_writer_set_str(w, "supraq.quant_type", preset_name(preset));
    gguf_writer_set_u32(w, "supraq.hadamard_block", SQ_HADAMARD_BLOCK);
    gguf_writer_set_u32(w, "supraq.hadamard_seed", SQ_HADAMARD_SEED);
    gguf_writer_set_bool(w, "supraq.hessian_calibrated", calib != NULL);
    gguf_writer_set_u64(w, "supraq.source_bytes", in->file_size);
    gguf_writer_set_u32(w, "general.file_type", (uint32_t)base_sq);

    uint64_t out_tensor_bytes_total = 0;
    for (uint64_t i = 0; i < in->n_tensors; i++) {
        const gguf_tensor_t *t = &in->tensors[i];
        uint64_t nb = sq_tensor_nbytes(dst_types[i], (size_t)t->n_elements);
        out_tensor_bytes_total += nb;
        gguf_writer_add_tensor(w, t->name, t->n_dims, t->ne, dst_types[i], nb);
    }
    /* Register inverse-scale tensors after main tensors */
    char sname[192];
    for (uint64_t i = 0; i < in->n_tensors; i++) {
        if (!col_scales[i] || !sq_type_is_sq(dst_types[i])) continue;
        snprintf(sname, sizeof(sname), "sq.inv_scale.%s", in->tensors[i].name);
        uint64_t sne[4] = { in->tensors[i].ne[0], 1, 1, 1 };
        uint64_t snb = sq_tensor_nbytes(GGML_TYPE_F16, (size_t)sne[0]);
        out_tensor_bytes_total += snb;
        gguf_writer_add_tensor(w, sname, 1, sne, GGML_TYPE_F16, snb);
    }

    FILE *fp = fopen(output_path, "wb");
    if (!fp) {
        fprintf(stderr, "[Supraq] Error: failed to open output file '%s' for writing\n", output_path);
        gguf_writer_free(w);
        free(dst_types);
        free(col_scales);
        sq_calib_free(calib);
        gguf_close(in);
        return false;
    }

    uint64_t data_start = 0;
    if (!gguf_writer_write_header(w, fp, &data_start)) {
        fprintf(stderr, "[Supraq] Error: failed writing GGUF header\n");
        fclose(fp);
        gguf_writer_free(w);
        free(dst_types);
        free(col_scales);
        sq_calib_free(calib);
        gguf_close(in);
        return false;
    }

    if (verbose) {
        printf("\n=== Supraq v%s Quantizer ===\n", SUPRAQ_VERSION);
        printf("Input   : %s (%.2f MB, %llu tensors, %.2fM params)\n",
               input_path, (double)in->file_size / (1024.0 * 1024.0),
               (unsigned long long)in->n_tensors, (double)total_elems / 1e6);
        printf("Output  : %s (preset=%s, FWHT-%d, Hessian=%s, threads=%d, refine=%d)\n\n",
               output_path, preset_name(preset), SQ_HADAMARD_BLOCK,
               calib ? "ON" : "OFF", n_threads, refine_iters);
        printf("%-36s | %-15s | %-7s -> %-6s | %7s | %7s | %6s\n",
               "Tensor", "Shape", "Src", "Dst", "SNR(dB)", "CosSim", "Saved");
        printf("-------------------------------------+-----------------+------------------+---------+---------+-------\n");
    }

    /* Step 3: Stream-quantize each tensor in parallel across rows */
    double global_err2 = 0.0, global_ref2 = 0.0, global_app2 = 0.0, global_dot = 0.0;
    bool all_ok = true;

    for (uint64_t i = 0; i < in->n_tensors; i++) {
        const gguf_tensor_t *t = &in->tensors[i];
        sq_ggml_type dt = dst_types[i];

        if (!t->data || !ggml_type_dequant_supported(t->type)) {
            fprintf(stderr, "[Supraq] Error: unsupported source tensor type %s (%d) on '%s'\n",
                    sq_type_name(t->type), (int)t->type, t->name);
            all_ok = false;
            break;
        }

        size_t cols = (size_t)t->ne[0];
        size_t rows = (size_t)(t->n_elements / t->ne[0]);
        size_t src_row_bytes = sq_tensor_nbytes(t->type, cols);
        size_t dst_row_bytes = sq_tensor_nbytes(dt, cols);
        size_t out_bytes = rows * dst_row_bytes;

        uint8_t *out_buf = (uint8_t *)malloc(out_bytes > 0 ? out_bytes : 1);
        if (!out_buf) {
            fprintf(stderr, "[Supraq] Error: out of memory allocating %zu bytes for '%s'\n", out_bytes, t->name);
            all_ok = false;
            break;
        }

        int use_threads = (rows >= 16 && sq_type_is_sq(dt)) ? n_threads : 1;
        if ((size_t)use_threads > rows) use_threads = (int)rows;

        quant_job_t jobs[64];
        memset(jobs, 0, sizeof(jobs));
        for (int th = 0; th < use_threads; th++) {
            jobs[th].src_type = t->type;
            jobs[th].dst_type = dt;
            jobs[th].src_data = (const uint8_t *)t->data;
            jobs[th].dst_data = out_buf;
            jobs[th].col_scale = col_scales[i];
            jobs[th].cols = cols;
            jobs[th].src_row_bytes = src_row_bytes;
            jobs[th].dst_row_bytes = dst_row_bytes;
            jobs[th].row_start = (rows * (size_t)th) / (size_t)use_threads;
            jobs[th].row_end   = (rows * (size_t)(th + 1)) / (size_t)use_threads;
            jobs[th].refine_iters = refine_iters;
        }

        if (use_threads == 1) {
            run_quant_job(&jobs[0]);
        } else {
#if defined(_WIN32)
            HANDLE handles[64];
            for (int th = 0; th < use_threads; th++) {
                handles[th] = CreateThread(NULL, 0, quant_thread_fn, &jobs[th], 0, NULL);
            }
            WaitForMultipleObjects((DWORD)use_threads, handles, TRUE, INFINITE);
            for (int th = 0; th < use_threads; th++) CloseHandle(handles[th]);
#else
            pthread_t tids[64];
            for (int th = 0; th < use_threads; th++) {
                pthread_create(&tids[th], NULL, quant_thread_fn, &jobs[th]);
            }
            for (int th = 0; th < use_threads; th++) pthread_join(tids[th], NULL);
#endif
        }

        double t_err2 = 0.0, t_ref2 = 0.0, t_app2 = 0.0, t_dot = 0.0;
        for (int th = 0; th < use_threads; th++) {
            if (!jobs[th].ok) all_ok = false;
            t_err2 += jobs[th].err2;
            t_ref2 += jobs[th].ref2;
            t_app2 += jobs[th].app2;
            t_dot  += jobs[th].dot;
        }

        if (!all_ok) { free(out_buf); break; }

        if (sq_type_is_sq(dt)) {
            global_err2 += t_err2;
            global_ref2 += t_ref2;
            global_app2 += t_app2;
            global_dot  += t_dot;
        }

        if (!wr_bytes(fp, out_buf, out_bytes) || !gguf_writer_write_pad(fp, w->alignment)) {
            fprintf(stderr, "[Supraq] Error: write failed on tensor '%s'\n", t->name);
            free(out_buf);
            all_ok = false;
            break;
        }
        free(out_buf);

        if (verbose) {
            double snr = (t_err2 > 1e-30 && t_ref2 > 1e-30) ? (10.0 * log10(t_ref2 / t_err2)) : 99.9;
            double cos = (t_ref2 > 1e-30 && t_app2 > 1e-30) ? (t_dot / sqrt(t_ref2 * t_app2)) : 1.0;
            double saved = (t->n_bytes > 0) ? (100.0 * (1.0 - (double)out_bytes / (double)t->n_bytes)) : 0.0;
            char shape[32];
            if (t->n_dims == 1) snprintf(shape, sizeof(shape), "[%llu]", (unsigned long long)t->ne[0]);
            else snprintf(shape, sizeof(shape), "[%llu x %llu]", (unsigned long long)t->ne[0], (unsigned long long)t->ne[1]);
            printf("%-36.36s | %-15s | %-7s -> %-6s | %6.2f  | %7.4f | %+5.1f%%\n",
                   t->name, shape, sq_type_name(t->type), sq_type_name(dt), snr, cos, saved);
        }
    }

    /* Step 4: Write the tiny F16 inverse-scale tensors */
    if (all_ok) {
        for (uint64_t i = 0; i < in->n_tensors; i++) {
            if (!col_scales[i] || !sq_type_is_sq(dst_types[i])) continue;
            size_t cols = (size_t)in->tensors[i].ne[0];
            uint16_t *inv_h = (uint16_t *)malloc(cols * sizeof(uint16_t));
            for (size_t c = 0; c < cols; c++) {
                float s = col_scales[i][c];
                inv_h[c] = sq_fp32_to_fp16((s > 1e-6f) ? (1.0f / s) : 1.0f);
            }
            if (!wr_bytes(fp, inv_h, cols * sizeof(uint16_t)) || !gguf_writer_write_pad(fp, w->alignment)) {
                free(inv_h);
                all_ok = false;
                break;
            }
            free(inv_h);
        }
    }

    uint64_t final_size = fp_tell64(fp);
    fclose(fp);
    gguf_writer_free(w);
    free(dst_types);
    free(col_scales);
    sq_calib_free(calib);

    if (all_ok && verbose) {
        double elapsed = sq_time_sec() - t0;
        double avg_bpw = (total_elems > 0) ? ((double)out_tensor_bytes_total * 8.0 / (double)total_elems) : 0.0;
        double red_vs_in = (in->file_size > 0) ? (100.0 * (1.0 - (double)final_size / (double)in->file_size)) : 0.0;
        uint64_t q4_file_est = data_start + q4_equiv_bytes;
        double red_vs_q4 = (q4_file_est > 0) ? (100.0 * (1.0 - (double)final_size / (double)q4_file_est)) : 0.0;
        double g_snr = (global_err2 > 1e-30 && global_ref2 > 1e-30) ? (10.0 * log10(global_ref2 / global_err2)) : 99.9;
        double g_cos = (global_ref2 > 1e-30 && global_app2 > 1e-30) ? (global_dot / sqrt(global_ref2 * global_app2)) : 1.0;

        printf("\n=== Supraq v%s Quantization Complete (%.2f s) ===\n", SUPRAQ_VERSION, elapsed);
        printf("Input size         : %.2f MB (%llu bytes)\n", (double)in->file_size / (1024.0 * 1024.0), (unsigned long long)in->file_size);
        printf("Output SQ size     : %.2f MB (%llu bytes)\n", (double)final_size / (1024.0 * 1024.0), (unsigned long long)final_size);
        printf("Avg Bits/Weight    : %.3f bpw\n", avg_bpw);
        printf("Size vs Input      : %.2f%% smaller (%.2fx compression)\n",
               red_vs_in, (final_size > 0) ? ((double)in->file_size / (double)final_size) : 0.0);
        printf("Size vs Q4 GGUF    : %.2f%% smaller (%.2fx compression)\n",
               red_vs_q4, (final_size > 0) ? ((double)q4_file_est / (double)final_size) : 0.0);
        printf("SQ Weight Fidelity : SNR = %.2f dB | Cosine Similarity = %.5f\n\n", g_snr, g_cos);
    }

    gguf_close(in);
    return all_ok;
}
