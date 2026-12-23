#ifndef SUPRAQ_H
#define SUPRAQ_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SUPRAQ_VERSION "2.5.0"
#define SQ_SUPERBLOCK_SIZE 256
#define SQ_HADAMARD_BLOCK  256
#define SQ_HADAMARD_SEED   0x53515241u /* 'SQRA' */

/* Standard GGML tensor type IDs + Supraq SQ extensions */
typedef enum {
    GGML_TYPE_F32     = 0,
    GGML_TYPE_F16     = 1,
    GGML_TYPE_Q4_0    = 2,
    GGML_TYPE_Q4_1    = 3,
    /* 4, 5 deprecated */
    GGML_TYPE_Q5_0    = 6,
    GGML_TYPE_Q5_1    = 7,
    GGML_TYPE_Q8_0    = 8,
    GGML_TYPE_Q8_1    = 9,
    GGML_TYPE_Q2_K    = 10,
    GGML_TYPE_Q3_K    = 11,
    GGML_TYPE_Q4_K    = 12,
    GGML_TYPE_Q5_K    = 13,
    GGML_TYPE_Q6_K    = 14,
    GGML_TYPE_Q8_K    = 15,
    GGML_TYPE_IQ2_XXS = 16,
    GGML_TYPE_IQ2_XS  = 17,
    GGML_TYPE_IQ3_XXS = 18,
    GGML_TYPE_IQ1_S   = 19,
    GGML_TYPE_IQ4_NL  = 20,
    GGML_TYPE_IQ3_S   = 21,
    GGML_TYPE_IQ2_S   = 22,
    GGML_TYPE_IQ4_XS  = 23,
    GGML_TYPE_I8      = 24,
    GGML_TYPE_I16     = 25,
    GGML_TYPE_I32     = 26,
    GGML_TYPE_I64     = 27,
    GGML_TYPE_F64     = 28,
    GGML_TYPE_IQ1_M   = 29,
    GGML_TYPE_BF16    = 30,
    GGML_TYPE_TQ1_0   = 34,
    GGML_TYPE_TQ2_0   = 35,

    /* Supraq v2.5 Extreme Quantization Formats (FWHT-256 + 4D VQ / 8D RVQ / Lloyd-Max) */
    GGML_TYPE_SQ1_S   = 100, /* 1.3125 bpw (42B / 256w) — 4D VQ 16+sign (73.7% < Q4_K_M) */
    GGML_TYPE_SQ1_M   = 101, /* 1.4375 bpw (46B / 256w) — 8D RVQ 32+16  (71.2% < Q4_K_M) */
    GGML_TYPE_SQ1_L   = 102, /* 1.5625 bpw (50B / 256w) — 4D VQ 32+sign (68.7% < Q4_K_M) */
    GGML_TYPE_SQ2_S   = 103, /* 2.0625 bpw (66B / 256w) — 2-bit Lloyd-Max (58.6% < Q4_K_M) */
    GGML_TYPE_SQ3_S   = 104, /* 3.0625 bpw (98B / 256w) — 3-bit Lloyd-Max (38.6% < Q4_K_M) */
    GGML_TYPE_SQ1_XL  = 105  /* 1.8125 bpw (58B / 256w) — 4D VQ 64+sign (63.7% < Q4_K_M) */
} sq_ggml_type;

/* Quantization presets */
typedef enum {
    SQ_PRESET_SQ1_S    = 0, /* 1.31 bpw 4D VQ 16+sign (~74% smaller than Q4_K_M) */
    SQ_PRESET_SQ1_M    = 1, /* 1.44 bpw 8D RVQ 32+16  (~71% smaller than Q4_K_M) */
    SQ_PRESET_SQ1_L    = 2, /* 1.56 bpw 4D VQ 32+sign (~69% smaller than Q4_K_M, >0.90 cos!) */
    SQ_PRESET_SQ2_S    = 3, /* 2.06 bpw 2-bit Lloyd-Max (~58% smaller than Q4_K_M) */
    SQ_PRESET_SQ1_AUTO = 4, /* Default: smart mixed-SQ hitting >=70% smaller than Q4 */
    SQ_PRESET_SQ3_S    = 5, /* 3.06 bpw 3-bit Lloyd-Max (~39% smaller than Q4_K_M) */
    SQ_PRESET_SQ1_XL   = 6  /* 1.81 bpw 4D VQ 64+sign (~64% smaller than Q4_K_M, 0.93 cos!) */
} sq_preset_t;

/*
 * Packed Supraq Super-Block Structures (all represent 256 FWHT-64 rotated weights)
 */
#if defined(_MSC_VER)
#pragma pack(push, 1)
#define SQ_PACKED
#else
#define SQ_PACKED __attribute__((packed))
#endif

/* SQ1_S: 42 bytes / 256 weights = 1.3125 bpw (4D VQ: 64 x 5-bit = 40B, SNR=5.90 dB) */
typedef struct SQ_PACKED {
    uint16_t d;           /* FP16 super-block scale */
    uint8_t  codes[40];   /* 64 x 5-bit (bit4=sign, bits0..3=SQ4_CB16) */
} block_sq1_s;

/* SQ1_M: 46 bytes / 256 weights = 1.4375 bpw (8D Beam-4 RVQ: 32 x (6b+5b) = 44B, SNR=6.65 dB) */
typedef struct SQ_PACKED {
    uint16_t d;           /* FP16 super-block scale */
    uint8_t  c1[24];      /* 32 x 6-bit stage-1 (bit5=sign1, bits0..4=SQ8_RVQ1) */
    uint8_t  c2[20];      /* 32 x 5-bit stage-2 (bit4=sign2, bits0..3=SQ8_RVQ2) */
} block_sq1_m;

/* SQ1_L: 50 bytes / 256 weights = 1.5625 bpw (4D VQ: 64 x 6-bit = 48B, SNR=7.35 dB!) */
typedef struct SQ_PACKED {
    uint16_t d;           /* FP16 super-block scale */
    uint8_t  codes[48];   /* 64 x 6-bit (bit5=sign, bits0..4=SQ4_CB32) */
} block_sq1_l;

/* SQ1_XL: 58 bytes / 256 weights = 1.8125 bpw (4D VQ: 64 x 7-bit = 56B, SNR=8.74 dB!) */
typedef struct SQ_PACKED {
    uint16_t d;           /* FP16 super-block scale */
    uint8_t  codes[56];   /* 64 x 7-bit (bit6=sign, bits0..5=SQ4_CB64) */
} block_sq1_xl;

/* SQ2_S: 66 bytes / 256 weights = 2.0625 bpw (2-bit Gaussian Lloyd-Max, SNR=9.67 dB) */
typedef struct SQ_PACKED {
    uint16_t d;           /* FP16 super-block scale */
    uint8_t  qs[64];      /* 256 x 2-bit Gaussian Lloyd-Max centroid indices */
} block_sq2_s;

/* SQ3_S: 98 bytes / 256 weights = 3.0625 bpw (3-bit Gaussian Lloyd-Max, SNR=15.05 dB) */
typedef struct SQ_PACKED {
    uint16_t d;           /* FP16 super-block scale */
    uint8_t  qs[96];      /* 256 x 3-bit Gaussian Lloyd-Max 8-level centroids (96B packed) */
} block_sq3_s;

#if defined(_MSC_VER)
#pragma pack(pop)
#endif

_Static_assert(sizeof(block_sq1_s)  == 42, "block_sq1_s must be 42 bytes");
_Static_assert(sizeof(block_sq1_m)  == 46, "block_sq1_m must be 46 bytes");
_Static_assert(sizeof(block_sq1_l)  == 50, "block_sq1_l must be 50 bytes");
_Static_assert(sizeof(block_sq1_xl) == 58, "block_sq1_xl must be 58 bytes");
_Static_assert(sizeof(block_sq2_s)  == 66, "block_sq2_s must be 66 bytes");
_Static_assert(sizeof(block_sq3_s)  == 98, "block_sq3_s must be 98 bytes");

/* Type metadata utilities */
const char *sq_type_name(sq_ggml_type type);
bool        sq_type_is_sq(sq_ggml_type type);
size_t      sq_type_block_size(sq_ggml_type type);
size_t      sq_type_byte_size(sq_ggml_type type);
double      sq_type_bpw(sq_ggml_type type);
size_t      sq_tensor_nbytes(sq_ggml_type type, size_t n_elements);

/* Cross-platform high-resolution wall clock in seconds */
double      sq_time_sec(void);
int         sq_cpu_count(void);

#ifdef __cplusplus
}
#endif

#endif /* SUPRAQ_H */
