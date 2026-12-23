#ifndef SUPRAQ_QUANT_H
#define SUPRAQ_QUANT_H

#include "supraq.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Quality metrics returned by quantize operations */
typedef struct {
    double mse;
    double signal_power;
    double snr_db;
    double cosine_sim;
    double max_abs_err;
} sq_quant_metrics_t;

/*
 * Quantize a row (or contiguous array) of n floats (n must be multiple of 256)
 * into Supraq blocks. Applies FWHT-64 incoherence rotation automatically.
 * refine_iters: number of alternating scale/codebook coordinate-descent passes (default 3).
 */
void sq_quantize_sq1_s(const float *src, block_sq1_s *dst, size_t n, int refine_iters);
void sq_quantize_sq1_m(const float *src, block_sq1_m *dst, size_t n, int refine_iters);
void sq_quantize_sq1_l(const float *src, block_sq1_l *dst, size_t n, int refine_iters);
void sq_quantize_sq1_xl(const float *src, block_sq1_xl *dst, size_t n, int refine_iters);
void sq_quantize_sq2_s(const float *src, block_sq2_s *dst, size_t n, int refine_iters);
void sq_quantize_sq3_s(const float *src, block_sq3_s *dst, size_t n, int refine_iters);

void sq_quantize_row(sq_ggml_type type, const float *src, void *dst, size_t n, int refine_iters);

/*
 * Dequantize Supraq blocks back to FP32.
 * apply_inverse_fwht = true  -> returns original un-rotated weights (for embeddings/metrics)
 * apply_inverse_fwht = false -> returns FWHT-rotated weights (internal)
 */
void sq_dequantize_sq1_s(const block_sq1_s *src, float *dst, size_t n, bool apply_inverse_fwht);
void sq_dequantize_sq1_m(const block_sq1_m *src, float *dst, size_t n, bool apply_inverse_fwht);
void sq_dequantize_sq1_l(const block_sq1_l *src, float *dst, size_t n, bool apply_inverse_fwht);
void sq_dequantize_sq1_xl(const block_sq1_xl *src, float *dst, size_t n, bool apply_inverse_fwht);
void sq_dequantize_sq2_s(const block_sq2_s *src, float *dst, size_t n, bool apply_inverse_fwht);
void sq_dequantize_sq3_s(const block_sq3_s *src, float *dst, size_t n, bool apply_inverse_fwht);

void sq_dequantize_row(sq_ggml_type type, const void *src, float *dst, size_t n, bool apply_inverse_fwht);

/*
 * Fast matrix-vector multiplication: y[0..rows-1] = W[rows x cols] * x[0..cols-1]
 *
 * For SQ formats, x_rot is the FWHT-64 transformed activation vector (R * x),
 * computed ONCE per layer/projection so zero inverse-FWHT is ever needed on weights!
 * Uses L1-cache-resident precomputed dot-product LUTs + AVX2/FMA acceleration.
 */
void sq_matvec_rows(
    sq_ggml_type type,
    const void *W,
    const float *x_raw,     /* original activation x (for non-SQ formats) */
    const float *x_rot,     /* FWHT-64 rotated activation R*x (for SQ formats) */
    float *y,
    int row_start,
    int row_end,
    int cols,
    const float *lut_buf    /* optional precomputed LUT for SQ1_S/M/L (cols/8 * CB_SIZE floats) */
);

/* Precompute per-column-group dot-product LUT for blazing-fast SQ1 matvec across many rows */
size_t sq_lut_floats_needed(sq_ggml_type type, int cols);
void   sq_build_lut(sq_ggml_type type, const float *x_rot, int cols, float *lut_out);

/* Evaluate quantization error metrics (MSE, SNR dB, cosine similarity) */
sq_quant_metrics_t sq_eval_metrics(const float *ref, const float *approx, size_t n);

#ifdef __cplusplus
}
#endif

#endif /* SUPRAQ_QUANT_H */
