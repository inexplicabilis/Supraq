#ifndef SUPRAQ_GGUF_H
#define SUPRAQ_GGUF_H

#include "supraq.h"
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GGUF_MAGIC 0x46554747u /* "GGUF" little-endian */
#define GGUF_DEFAULT_ALIGNMENT 32

typedef enum {
    GGUF_TYPE_UINT8   = 0,
    GGUF_TYPE_INT8    = 1,
    GGUF_TYPE_UINT16  = 2,
    GGUF_TYPE_INT16   = 3,
    GGUF_TYPE_UINT32  = 4,
    GGUF_TYPE_INT32   = 5,
    GGUF_TYPE_FLOAT32 = 6,
    GGUF_TYPE_BOOL    = 7,
    GGUF_TYPE_STRING  = 8,
    GGUF_TYPE_ARRAY   = 9,
    GGUF_TYPE_UINT64  = 10,
    GGUF_TYPE_INT64   = 11,
    GGUF_TYPE_FLOAT64 = 12
} gguf_val_type;

typedef struct gguf_value gguf_value_t;

typedef struct {
    gguf_val_type elem_type;
    uint64_t      len;
    void         *data; /* scalar array, or char** for STRING, or gguf_value_t* for nested ARRAY */
} gguf_array_t;

struct gguf_value {
    gguf_val_type type;
    union {
        uint8_t      u8;
        int8_t       i8;
        uint16_t     u16;
        int16_t      i16;
        uint32_t     u32;
        int32_t      i32;
        float        f32;
        bool         b;
        char        *str;
        gguf_array_t arr;
        uint64_t     u64;
        int64_t      i64;
        double       f64;
    };
};

typedef struct {
    char         *key;
    gguf_value_t  val;
} gguf_kv_t;

typedef struct {
    char         *name;
    uint32_t      n_dims;
    uint64_t      ne[4];
    sq_ggml_type  type;
    uint64_t      offset; /* relative to tensor_data_offset */
    uint64_t      n_elements;
    uint64_t      n_bytes;
    const void   *data;   /* pointer into mmap view */
} gguf_tensor_t;

typedef struct {
    uint32_t       version;
    uint64_t       n_tensors;
    uint64_t       n_kv;
    uint64_t       alignment;
    uint64_t       tensor_data_offset;
    uint64_t       file_size;

    gguf_kv_t     *kvs;
    gguf_tensor_t *tensors;

    /* Memory-mapped file backing */
    void          *map_base;
    size_t         map_size;
    void          *os_handle1;
    void          *os_handle2;
} gguf_file_t;

/* Load & close a GGUF file (memory-mapped, zero-copy tensor access) */
gguf_file_t *gguf_open(const char *path);
void         gguf_close(gguf_file_t *f);

/* KV lookup helpers */
const gguf_kv_t *gguf_find_kv(const gguf_file_t *f, const char *key);
const char      *gguf_get_str(const gguf_file_t *f, const char *key, const char *def);
int64_t          gguf_get_i64(const gguf_file_t *f, const char *key, int64_t def);
uint64_t         gguf_get_u64(const gguf_file_t *f, const char *key, uint64_t def);
double           gguf_get_f64(const gguf_file_t *f, const char *key, double def);
bool             gguf_get_bool(const gguf_file_t *f, const char *key, bool def);

/* Tensor lookup */
const gguf_tensor_t *gguf_find_tensor(const gguf_file_t *f, const char *name);

/*
 * Universal GGML/SQ Dequantizer
 * Supports: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1,
 *           Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K, IQ4_NL, IQ4_XS,
 *           TQ1_0, TQ2_0, SQ1_S, SQ1_M, SQ1_L, SQ2_S
 * Returns true on success, false if tensor type is unsupported.
 */
bool ggml_dequantize_row(sq_ggml_type type, const void *src, float *dst, size_t n);
bool ggml_type_dequant_supported(sq_ggml_type type);

/*
 * GGUF Writer (for creating SQ GGUF files and test GGUF files)
 */
typedef struct {
    char         *name;
    uint32_t      n_dims;
    uint64_t      ne[4];
    sq_ggml_type  type;
    uint64_t      offset;
    uint64_t      n_bytes;
} gguf_out_tensor_t;

typedef struct {
    gguf_kv_t         *kvs;
    size_t             n_kv;
    size_t             cap_kv;
    gguf_out_tensor_t *tensors;
    size_t             n_tensors;
    size_t             cap_tensors;
    uint64_t           alignment;
} gguf_writer_t;

gguf_writer_t *gguf_writer_create(uint64_t alignment);
void           gguf_writer_free(gguf_writer_t *w);
void           gguf_writer_copy_kvs(gguf_writer_t *w, const gguf_file_t *src);
void           gguf_writer_set_str(gguf_writer_t *w, const char *key, const char *val);
void           gguf_writer_set_u32(gguf_writer_t *w, const char *key, uint32_t val);
void           gguf_writer_set_u64(gguf_writer_t *w, const char *key, uint64_t val);
void           gguf_writer_set_f32(gguf_writer_t *w, const char *key, float val);
void           gguf_writer_set_bool(gguf_writer_t *w, const char *key, bool val);
void           gguf_writer_set_str_array(gguf_writer_t *w, const char *key, const char *const *strs, size_t len);
void           gguf_writer_set_f32_array(gguf_writer_t *w, const char *key, const float *vals, size_t len);

/* Add tensor metadata (returns index); offsets are laid out automatically on write_header */
size_t gguf_writer_add_tensor(
    gguf_writer_t *w, const char *name,
    uint32_t n_dims, const uint64_t ne[4],
    sq_ggml_type type, uint64_t n_bytes
);

/* Write GGUF v3 header + padding up to first tensor data byte */
bool gguf_writer_write_header(gguf_writer_t *w, FILE *fp, uint64_t *out_data_start);

/* Pad file to alignment boundary before writing next tensor */
bool gguf_writer_write_pad(FILE *fp, uint64_t alignment);

/*
 * High-level Quantize Pipeline:
 * Converts ANY GGUF file to a Supraq SQ GGUF file with multi-threading,
 * sensitivity-aware precision planning, and live quality metrics!
 */
typedef struct {
    sq_preset_t preset;
    int         n_threads;
    int         refine_iters;    /* alternating coordinate-descent passes (default 3) */
    bool        strict_all_sq;   /* quantize embeddings/output strictly to chosen SQ type */
    double      target_ratio;    /* for SQ1_AUTO: target size relative to Q4 (default 0.30) */
    bool        no_calib;        /* skip built-in Hessian activation calibration pass */
    const char *calib_path;      /* optional custom text file for Hessian calibration */
    bool        verbose;
} sq_quantize_params_t;

bool supraq_quantize_file(
    const char *input_path,
    const char *output_path,
    const sq_quantize_params_t *params
);

#ifdef __cplusplus
}
#endif

#endif /* SUPRAQ_GGUF_H */
