#ifndef SUPRAQ_MATH_H
#define SUPRAQ_MATH_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Initialize lookup tables (FP16->FP32, Hadamard sign vector) */
void sq_math_init(void);

/* Fast FP16 <-> FP32 and BF16 -> FP32 conversions */
float    sq_fp16_to_fp32(uint16_t h);
uint16_t sq_fp32_to_fp16(float f);
float    sq_bf16_to_fp32(uint16_t b);

/*
 * Orthogonal 256-point Randomized Fast Walsh-Hadamard Transform (FWHT-256)
 *
 * Forward:  y = R * x = (1/16) * H_256 * diag(s) * x
 * Inverse:  x = R^T * y = (1/16) * diag(s) * H_256 * y
 *
 * Exact orthogonality: <R*w, R*x> == <w, x>
 * Processes len elements in blocks of 256 (len must be multiple of 256).
 * Works in-place (dst == src) or out-of-place.
 */
void sq_fwht_forward(const float *src, float *dst, size_t len);
void sq_fwht_inverse(const float *src, float *dst, size_t len);

/* Core neural network primitives */
void  sq_rmsnorm(float *out, const float *x, const float *w, int n, float eps);
void  sq_layernorm(float *out, const float *x, const float *w, const float *b, int n, float eps);
void  sq_softmax(float *x, int n);
void  sq_silu_mul(float *gate, const float *up, int n);
void  sq_gelu_mul(float *gate, const float *up, int n);
float sq_dot_f32(const float *a, const float *b, int n);

/* Apply Rotary Position Embeddings (RoPE) */
void sq_rope_apply(
    float *q, float *k,
    int n_head, int n_head_kv, int head_dim, int rope_dim,
    int pos, float freq_base, float freq_scale, int neox_style
);

#ifdef __cplusplus
}
#endif

#endif /* SUPRAQ_MATH_H */
