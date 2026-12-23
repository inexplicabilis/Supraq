#ifndef SUPRAQ_CODEBOOK_H
#define SUPRAQ_CODEBOOK_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Supraq v2.5 Optimal Vector & Scalar Quantization Codebooks
 * Trained on i.i.d. N(0, I) (exact post-FWHT-256 weight distribution).
 */

#define SQ4_CB16_SIZE  16
#define SQ4_CB32_SIZE  32
#define SQ4_CB64_SIZE  64
#define SQ8_RVQ1_SIZE  32
#define SQ8_RVQ2_SIZE  16

extern const float SQ4_CB16[SQ4_CB16_SIZE][4];
extern const float SQ4_CB16_NORM2[SQ4_CB16_SIZE];

extern const float SQ4_CB32[SQ4_CB32_SIZE][4];
extern const float SQ4_CB32_NORM2[SQ4_CB32_SIZE];

extern const float SQ4_CB64[SQ4_CB64_SIZE][4];
extern const float SQ4_CB64_NORM2[SQ4_CB64_SIZE];

extern const float SQ8_RVQ1[SQ8_RVQ1_SIZE][8];
extern const float SQ8_RVQ1_NORM2[SQ8_RVQ1_SIZE];

extern const float SQ8_RVQ2[SQ8_RVQ2_SIZE][8];
extern const float SQ8_RVQ2_NORM2[SQ8_RVQ2_SIZE];

/* Optimal 2-bit & 3-bit Gaussian Lloyd-Max centroids */
extern const float SQ2_CENTROIDS[4];
extern const float SQ3_CENTROIDS[8];
extern const float SQ3_THRESHOLDS[7];

#ifdef __cplusplus
}
#endif

#endif /* SUPRAQ_CODEBOOK_H */
