#ifndef SUPRAQ_LLM_H
#define SUPRAQ_LLM_H

#include "supraq.h"
#include "gguf.h"
#include "tokenizer.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    char  arch[64];
    char  model_name[128];
    int   n_layers;
    int   dim;
    int   hidden_dim;
    int   n_heads;
    int   n_kv_heads;
    int   head_dim;
    int   kv_dim;
    int   vocab_size;
    int   max_seq_len;
    int   rope_dim;
    float rms_eps;
    float rope_freq_base;
    float rope_freq_scale;
    int   rope_neox;
    int   use_gelu;
    int   scale_embed;
} sq_model_cfg_t;

typedef struct {
    const gguf_tensor_t *attn_norm;
    const gguf_tensor_t *wq;
    const gguf_tensor_t *wk;
    const gguf_tensor_t *wv;
    const gguf_tensor_t *wo;
    const gguf_tensor_t *bq;
    const gguf_tensor_t *bk;
    const gguf_tensor_t *bv;
    const gguf_tensor_t *bo;
    const gguf_tensor_t *q_norm;
    const gguf_tensor_t *k_norm;

    const gguf_tensor_t *ffn_norm;
    const gguf_tensor_t *w1; /* ffn_gate */
    const gguf_tensor_t *w2; /* ffn_down */
    const gguf_tensor_t *w3; /* ffn_up   */
} sq_layer_weights_t;

typedef struct sq_thread_pool sq_thread_pool_t;

typedef struct {
    gguf_file_t        *gguf;
    sq_model_cfg_t      cfg;
    sq_tokenizer_t      tok;

    const gguf_tensor_t *tok_embd;
    const gguf_tensor_t *out_norm;
    const gguf_tensor_t *output;
    sq_layer_weights_t  *layers;

    /* Pre-dequantized F32 norm & bias caches for fast access */
    float              *out_norm_f32;
    float             **attn_norm_f32;
    float             **ffn_norm_f32;
    float             **bq_f32;
    float             **bk_f32;
    float             **bv_f32;
    float             **bo_f32;
    float             **q_norm_f32;
    float             **k_norm_f32;

    /* Optional Hessian inverse-scale vectors (1/s_j) for activation-aware SQ weights */
    float             **inv_s_attn_in;   /* shared or per-q/k/v */
    float             **inv_s_wq;
    float             **inv_s_wk;
    float             **inv_s_wv;
    float             **inv_s_wo;
    float             **inv_s_w1;
    float             **inv_s_w2;
    float             **inv_s_w3;
    float              *inv_s_out;

    /* Runtime activation buffers & FP16 KV cache */
    int                 ctx_len;
    int                 n_threads;
    sq_thread_pool_t   *pool;

    float              *x;
    float              *xb;
    float              *xb2;
    float              *xb_sc;
    float              *xb_rot;
    float              *q;
    float              *k;
    float              *v;
    float              *att;
    float              *hb;
    float              *hb2;
    float              *hb_sc;
    float              *hb_rot;
    float              *logits;
    float              *lut_buf;
    size_t              lut_cap;

    uint16_t           *key_cache;   /* [n_layers * ctx_len * kv_dim] FP16 */
    uint16_t           *val_cache;   /* [n_layers * ctx_len * kv_dim] FP16 */
} sq_llm_t;

typedef struct {
    float    temperature;
    int      top_k;
    float    top_p;
    float    min_p;
    float    repeat_penalty;
    int      repeat_last_n;
    uint64_t seed;
} sq_sampler_cfg_t;

sq_llm_t *sq_llm_load(const char *path, int ctx_len, int n_threads);
void      sq_llm_free(sq_llm_t *m);
void      sq_llm_reset_kv(sq_llm_t *m);

/* Forward pass for one token at sequence position `pos`, returns pointer to logits[vocab_size] */
float    *sq_llm_forward(sq_llm_t *m, int32_t token, int pos);

/* Sample next token from logits */
int32_t   sq_sample_token(
    const float *logits,
    int vocab_size,
    const int32_t *recent_tokens,
    int n_recent,
    sq_sampler_cfg_t *cfg
);

/* High-level single-prompt generation and interactive chat */
bool sq_llm_generate(
    sq_llm_t *m,
    const char *prompt,
    int max_new_tokens,
    bool add_bos,
    sq_sampler_cfg_t *sampler,
    bool stream_stdout
);

bool sq_llm_chat(sq_llm_t *m, int max_new_tokens, sq_sampler_cfg_t *sampler);

/*
 * Built-in Self-Calibrating Hessian / Activation RMS Collector (AWQ / imatrix)
 * Runs a fast forward pass on the source GGUF model to record per-channel
 * input activation RMS for every linear projection in every layer.
 */
typedef struct {
    int     n_layers;
    int     dim;
    int     q_dim;
    int     hidden_dim;
    int     n_tokens;
    float **attn_in_scale;   /* [n_layers][dim]   smooth diagonal scale s_j for wq,wk,wv */
    float **attn_o_scale;    /* [n_layers][q_dim] smooth diagonal scale s_j for wo */
    float **ffn_in_scale;    /* [n_layers][dim]   smooth diagonal scale s_j for w1,w3 */
    float **ffn_down_scale;  /* [n_layers][hdim]  smooth diagonal scale s_j for w2 */
    float  *out_in_scale;    /* [dim]             smooth diagonal scale s_j for output */
} sq_calib_stats_t;

sq_calib_stats_t *sq_llm_calibrate(
    const char *model_path,
    const char *calib_text_path,
    int n_threads,
    bool verbose
);
void sq_calib_free(sq_calib_stats_t *st);
const float *sq_calib_scale_for_tensor(const sq_calib_stats_t *st, const char *tensor_name, size_t expected_cols);

#ifdef __cplusplus
}
#endif

#endif /* SUPRAQ_LLM_H */
