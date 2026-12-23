#include "supraq.h"
#include "sq_math.h"
#include "sq_quant.h"
#include "gguf.h"
#include "tokenizer.h"
#include "llm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <pthread.h>
#endif

/* ============================================================================
 * Persistent Zero-Overhead Worker Thread Pool for Parallel MatVec
 * ============================================================================ */

typedef struct {
    sq_ggml_type type;
    const void  *W;
    const float *x_raw;
    const float *x_rot;
    float       *y;
    int          rows;
    int          cols;
    const float *lut_buf;
} matvec_task_t;

struct sq_thread_pool {
    int            n_threads; /* total workers including main thread */
    int            n_workers; /* background threads = n_threads - 1 */
    volatile int   shutdown;
    uint64_t       generation;
    int            done_count;
    matvec_task_t  task;
#if defined(_WIN32)
    CRITICAL_SECTION   mtx;
    CONDITION_VARIABLE cv_start;
    CONDITION_VARIABLE cv_done;
    HANDLE            *handles;
#else
    pthread_mutex_t    mtx;
    pthread_cond_t     cv_start;
    pthread_cond_t     cv_done;
    pthread_t         *handles;
#endif
};

typedef struct {
    sq_thread_pool_t *pool;
    int               tid; /* 1 .. n_threads-1 */
} worker_arg_t;

static void exec_matvec_slice(const matvec_task_t *t, int tid, int n_threads) {
    int r0 = (t->rows * tid) / n_threads;
    int r1 = (t->rows * (tid + 1)) / n_threads;
    if (r0 < r1) {
        sq_matvec_rows(t->type, t->W, t->x_raw, t->x_rot, t->y, r0, r1, t->cols, t->lut_buf);
    }
}

#if defined(_WIN32)
static DWORD WINAPI pool_worker_main(LPVOID arg) {
    worker_arg_t wa = *(worker_arg_t *)arg;
    free(arg);
    sq_thread_pool_t *p = wa.pool;
    uint64_t my_gen = 0;

    EnterCriticalSection(&p->mtx);
    for (;;) {
        while (!p->shutdown && p->generation == my_gen) {
            SleepConditionVariableCS(&p->cv_start, &p->mtx, INFINITE);
        }
        if (p->shutdown) break;
        my_gen = p->generation;
        matvec_task_t task = p->task;
        LeaveCriticalSection(&p->mtx);

        exec_matvec_slice(&task, wa.tid, p->n_threads);

        EnterCriticalSection(&p->mtx);
        p->done_count++;
        if (p->done_count == p->n_workers) {
            WakeConditionVariable(&p->cv_done);
        }
    }
    LeaveCriticalSection(&p->mtx);
    return 0;
}
#else
static void *pool_worker_main(void *arg) {
    worker_arg_t wa = *(worker_arg_t *)arg;
    free(arg);
    sq_thread_pool_t *p = wa.pool;
    uint64_t my_gen = 0;

    pthread_mutex_lock(&p->mtx);
    for (;;) {
        while (!p->shutdown && p->generation == my_gen) {
            pthread_cond_wait(&p->cv_start, &p->mtx);
        }
        if (p->shutdown) break;
        my_gen = p->generation;
        matvec_task_t task = p->task;
        pthread_mutex_unlock(&p->mtx);

        exec_matvec_slice(&task, wa.tid, p->n_threads);

        pthread_mutex_lock(&p->mtx);
        p->done_count++;
        if (p->done_count == p->n_workers) {
            pthread_cond_signal(&p->cv_done);
        }
    }
    pthread_mutex_unlock(&p->mtx);
    return NULL;
}
#endif

static sq_thread_pool_t *pool_create(int n_threads) {
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 64) n_threads = 64;
    sq_thread_pool_t *p = (sq_thread_pool_t *)calloc(1, sizeof(sq_thread_pool_t));
    p->n_threads = n_threads;
    p->n_workers = n_threads - 1;
    if (p->n_workers == 0) return p;

#if defined(_WIN32)
    InitializeCriticalSection(&p->mtx);
    InitializeConditionVariable(&p->cv_start);
    InitializeConditionVariable(&p->cv_done);
    p->handles = (HANDLE *)calloc((size_t)p->n_workers, sizeof(HANDLE));
    for (int i = 0; i < p->n_workers; i++) {
        worker_arg_t *wa = (worker_arg_t *)malloc(sizeof(worker_arg_t));
        wa->pool = p;
        wa->tid = i + 1;
        p->handles[i] = CreateThread(NULL, 0, pool_worker_main, wa, 0, NULL);
    }
#else
    pthread_mutex_init(&p->mtx, NULL);
    pthread_cond_init(&p->cv_start, NULL);
    pthread_cond_init(&p->cv_done, NULL);
    p->handles = (pthread_t *)calloc((size_t)p->n_workers, sizeof(pthread_t));
    for (int i = 0; i < p->n_workers; i++) {
        worker_arg_t *wa = (worker_arg_t *)malloc(sizeof(worker_arg_t));
        wa->pool = p;
        wa->tid = i + 1;
        pthread_create(&p->handles[i], NULL, pool_worker_main, wa);
    }
#endif
    return p;
}

static void pool_destroy(sq_thread_pool_t *p) {
    if (!p) return;
    if (p->n_workers > 0) {
#if defined(_WIN32)
        EnterCriticalSection(&p->mtx);
        p->shutdown = 1;
        WakeAllConditionVariable(&p->cv_start);
        LeaveCriticalSection(&p->mtx);
        WaitForMultipleObjects((DWORD)p->n_workers, p->handles, TRUE, INFINITE);
        for (int i = 0; i < p->n_workers; i++) CloseHandle(p->handles[i]);
        DeleteCriticalSection(&p->mtx);
#else
        pthread_mutex_lock(&p->mtx);
        p->shutdown = 1;
        pthread_cond_broadcast(&p->cv_start);
        pthread_mutex_unlock(&p->mtx);
        for (int i = 0; i < p->n_workers; i++) pthread_join(p->handles[i], NULL);
        pthread_mutex_destroy(&p->mtx);
        pthread_cond_destroy(&p->cv_start);
        pthread_cond_destroy(&p->cv_done);
#endif
        free(p->handles);
    }
    free(p);
}

static void pool_matvec(
    sq_thread_pool_t *p,
    sq_ggml_type type,
    const void *W,
    const float *x_raw,
    const float *x_rot,
    float *y,
    int rows,
    int cols,
    const float *lut_buf
) {
    if (!p || p->n_workers == 0 || rows < p->n_threads * 4) {
        sq_matvec_rows(type, W, x_raw, x_rot, y, 0, rows, cols, lut_buf);
        return;
    }

    matvec_task_t task = { type, W, x_raw, x_rot, y, rows, cols, lut_buf };

#if defined(_WIN32)
    EnterCriticalSection(&p->mtx);
    p->task = task;
    p->done_count = 0;
    p->generation++;
    WakeAllConditionVariable(&p->cv_start);
    LeaveCriticalSection(&p->mtx);

    /* Main thread executes slice 0 */
    exec_matvec_slice(&task, 0, p->n_threads);

    EnterCriticalSection(&p->mtx);
    while (p->done_count < p->n_workers) {
        SleepConditionVariableCS(&p->cv_done, &p->mtx, INFINITE);
    }
    LeaveCriticalSection(&p->mtx);
#else
    pthread_mutex_lock(&p->mtx);
    p->task = task;
    p->done_count = 0;
    p->generation++;
    pthread_cond_broadcast(&p->cv_start);
    pthread_mutex_unlock(&p->mtx);

    exec_matvec_slice(&task, 0, p->n_threads);

    pthread_mutex_lock(&p->mtx);
    while (p->done_count < p->n_workers) {
        pthread_cond_wait(&p->cv_done, &p->mtx);
    }
    pthread_mutex_unlock(&p->mtx);
#endif
}

/* ============================================================================
 * Model Loading & Weight Binding
 * ============================================================================ */

static float *dequant_tensor_to_f32(const gguf_tensor_t *t) {
    if (!t || !t->data) return NULL;
    float *buf = (float *)malloc((size_t)t->n_elements * sizeof(float));
    if (!buf) return NULL;
    if (!ggml_dequantize_row(t->type, t->data, buf, (size_t)t->n_elements)) {
        free(buf);
        return NULL;
    }
    return buf;
}

static int64_t cfg_i64(const gguf_file_t *g, const char *arch, const char *suffix, int64_t def) {
    char key[128];
    snprintf(key, sizeof(key), "%s.%s", arch, suffix);
    return gguf_get_i64(g, key, def);
}

static double cfg_f64(const gguf_file_t *g, const char *arch, const char *suffix, double def) {
    char key[128];
    snprintf(key, sizeof(key), "%s.%s", arch, suffix);
    return gguf_get_f64(g, key, def);
}

sq_llm_t *sq_llm_load(const char *path, int ctx_len, int n_threads) {
    sq_math_init();

    gguf_file_t *g = gguf_open(path);
    if (!g) {
        fprintf(stderr, "[Supraq] Error: failed to open model '%s'\n", path);
        return NULL;
    }

    sq_llm_t *m = (sq_llm_t *)calloc(1, sizeof(sq_llm_t));
    m->gguf = g;

    const char *arch = gguf_get_str(g, "general.architecture", "llama");
    const char *name = gguf_get_str(g, "general.name", path);
    snprintf(m->cfg.arch, sizeof(m->cfg.arch), "%s", arch);
    snprintf(m->cfg.model_name, sizeof(m->cfg.model_name), "%s", name);

    m->cfg.n_layers    = (int)cfg_i64(g, arch, "block_count", 0);
    m->cfg.dim         = (int)cfg_i64(g, arch, "embedding_length", 0);
    m->cfg.hidden_dim  = (int)cfg_i64(g, arch, "feed_forward_length", 0);
    m->cfg.n_heads     = (int)cfg_i64(g, arch, "attention.head_count", 0);
    m->cfg.n_kv_heads  = (int)cfg_i64(g, arch, "attention.head_count_kv", m->cfg.n_heads);
    m->cfg.max_seq_len = (int)cfg_i64(g, arch, "context_length", 2048);
    m->cfg.rms_eps     = (float)cfg_f64(g, arch, "attention.layer_norm_rms_epsilon", 1e-5);
    m->cfg.rope_freq_base  = (float)cfg_f64(g, arch, "rope.freq_base", 10000.0);
    m->cfg.rope_freq_scale = (float)cfg_f64(g, arch, "rope.scaling.factor", 1.0);
    if (m->cfg.rope_freq_scale <= 0.0f) m->cfg.rope_freq_scale = 1.0f;
    m->cfg.rope_freq_scale = 1.0f / m->cfg.rope_freq_scale;

    int key_len = (int)cfg_i64(g, arch, "attention.key_length", 0);
    m->cfg.head_dim = (key_len > 0) ? key_len : ((m->cfg.n_heads > 0) ? (m->cfg.dim / m->cfg.n_heads) : 0);
    m->cfg.kv_dim   = m->cfg.n_kv_heads * m->cfg.head_dim;
    m->cfg.rope_dim = (int)cfg_i64(g, arch, "rope.dimension_count", m->cfg.head_dim);

    /* Architecture-specific flags */
    m->cfg.rope_neox = (strcmp(arch, "qwen2") == 0 || strcmp(arch, "qwen3") == 0 ||
                        strcmp(arch, "gemma") == 0 || strcmp(arch, "gemma2") == 0 ||
                        strcmp(arch, "phi3") == 0  || strcmp(arch, "starcoder2") == 0) ? 1 : 0;
    m->cfg.use_gelu  = (strcmp(arch, "gemma") == 0 || strcmp(arch, "gemma2") == 0) ? 1 : 0;
    m->cfg.scale_embed = (strcmp(arch, "gemma") == 0 || strcmp(arch, "gemma2") == 0) ? 1 : 0;

    /* Load tokenizer */
    if (!sq_tokenizer_load(&m->tok, g)) {
        fprintf(stderr, "[Supraq] Warning: tokenizer metadata not found in GGUF (raw token mode)\n");
    }

    /* Bind core tensors */
    m->tok_embd = gguf_find_tensor(g, "token_embd.weight");
    m->out_norm = gguf_find_tensor(g, "output_norm.weight");
    m->output   = gguf_find_tensor(g, "output.weight");
    if (!m->output) m->output = m->tok_embd; /* Tied embeddings */

    if (!m->tok_embd || !m->out_norm || !m->output || m->cfg.n_layers <= 0 || m->cfg.dim <= 0) {
        fprintf(stderr, "[Supraq] Error: missing required model tensors or invalid config (arch=%s, layers=%d, dim=%d)\n",
                arch, m->cfg.n_layers, m->cfg.dim);
        sq_llm_free(m);
        return NULL;
    }

    m->cfg.vocab_size = (int)m->tok_embd->ne[1];
    if (m->cfg.hidden_dim <= 0) {
        const gguf_tensor_t *w1_0 = gguf_find_tensor(g, "blk.0.ffn_gate.weight");
        if (w1_0) m->cfg.hidden_dim = (int)w1_0->ne[1];
    }

    /* Bind per-layer tensors */
    int nl = m->cfg.n_layers;
    m->layers        = (sq_layer_weights_t *)calloc((size_t)nl, sizeof(sq_layer_weights_t));
    m->attn_norm_f32 = (float **)calloc((size_t)nl, sizeof(float *));
    m->ffn_norm_f32  = (float **)calloc((size_t)nl, sizeof(float *));
    m->bq_f32        = (float **)calloc((size_t)nl, sizeof(float *));
    m->bk_f32        = (float **)calloc((size_t)nl, sizeof(float *));
    m->bv_f32        = (float **)calloc((size_t)nl, sizeof(float *));
    m->bo_f32        = (float **)calloc((size_t)nl, sizeof(float *));
    m->q_norm_f32    = (float **)calloc((size_t)nl, sizeof(float *));
    m->k_norm_f32    = (float **)calloc((size_t)nl, sizeof(float *));

    m->inv_s_wq      = (float **)calloc((size_t)nl, sizeof(float *));
    m->inv_s_wk      = (float **)calloc((size_t)nl, sizeof(float *));
    m->inv_s_wv      = (float **)calloc((size_t)nl, sizeof(float *));
    m->inv_s_wo      = (float **)calloc((size_t)nl, sizeof(float *));
    m->inv_s_w1      = (float **)calloc((size_t)nl, sizeof(float *));
    m->inv_s_w2      = (float **)calloc((size_t)nl, sizeof(float *));
    m->inv_s_w3      = (float **)calloc((size_t)nl, sizeof(float *));

    m->out_norm_f32 = dequant_tensor_to_f32(m->out_norm);
    {
        const gguf_tensor_t *so = gguf_find_tensor(g, "sq.inv_scale.output.weight");
        if (so) m->inv_s_out = dequant_tensor_to_f32(so);
    }

    char tname[128];
    char sname[160];
    for (int l = 0; l < nl; l++) {
        sq_layer_weights_t *lw = &m->layers[l];
        snprintf(tname, sizeof(tname), "blk.%d.attn_norm.weight", l); lw->attn_norm = gguf_find_tensor(g, tname);
        snprintf(tname, sizeof(tname), "blk.%d.attn_q.weight", l);    lw->wq = gguf_find_tensor(g, tname);
        snprintf(tname, sizeof(tname), "blk.%d.attn_k.weight", l);    lw->wk = gguf_find_tensor(g, tname);
        snprintf(tname, sizeof(tname), "blk.%d.attn_v.weight", l);    lw->wv = gguf_find_tensor(g, tname);
        snprintf(tname, sizeof(tname), "blk.%d.attn_output.weight", l); lw->wo = gguf_find_tensor(g, tname);
        snprintf(tname, sizeof(tname), "blk.%d.attn_q.bias", l);      lw->bq = gguf_find_tensor(g, tname);
        snprintf(tname, sizeof(tname), "blk.%d.attn_k.bias", l);      lw->bk = gguf_find_tensor(g, tname);
        snprintf(tname, sizeof(tname), "blk.%d.attn_v.bias", l);      lw->bv = gguf_find_tensor(g, tname);
        snprintf(tname, sizeof(tname), "blk.%d.attn_output.bias", l); lw->bo = gguf_find_tensor(g, tname);
        snprintf(tname, sizeof(tname), "blk.%d.attn_q_norm.weight", l); lw->q_norm = gguf_find_tensor(g, tname);
        snprintf(tname, sizeof(tname), "blk.%d.attn_k_norm.weight", l); lw->k_norm = gguf_find_tensor(g, tname);
        snprintf(tname, sizeof(tname), "blk.%d.ffn_norm.weight", l);  lw->ffn_norm = gguf_find_tensor(g, tname);
        snprintf(tname, sizeof(tname), "blk.%d.ffn_gate.weight", l);  lw->w1 = gguf_find_tensor(g, tname);
        snprintf(tname, sizeof(tname), "blk.%d.ffn_down.weight", l);  lw->w2 = gguf_find_tensor(g, tname);
        snprintf(tname, sizeof(tname), "blk.%d.ffn_up.weight", l);    lw->w3 = gguf_find_tensor(g, tname);

        if (!lw->wq || !lw->wk || !lw->wv || !lw->wo || !lw->w1 || !lw->w2 || !lw->w3) {
            fprintf(stderr, "[Supraq] Error: layer %d missing required projection tensors\n", l);
            sq_llm_free(m);
            return NULL;
        }

        m->attn_norm_f32[l] = dequant_tensor_to_f32(lw->attn_norm);
        m->ffn_norm_f32[l]  = dequant_tensor_to_f32(lw->ffn_norm);
        if (lw->bq) m->bq_f32[l] = dequant_tensor_to_f32(lw->bq);
        if (lw->bk) m->bk_f32[l] = dequant_tensor_to_f32(lw->bk);
        if (lw->bv) m->bv_f32[l] = dequant_tensor_to_f32(lw->bv);
        if (lw->bo) m->bo_f32[l] = dequant_tensor_to_f32(lw->bo);
        if (lw->q_norm) m->q_norm_f32[l] = dequant_tensor_to_f32(lw->q_norm);
        if (lw->k_norm) m->k_norm_f32[l] = dequant_tensor_to_f32(lw->k_norm);

        /* Load optional Hessian inverse scales */
        snprintf(sname, sizeof(sname), "sq.inv_scale.blk.%d.attn_q.weight", l);
        m->inv_s_wq[l] = dequant_tensor_to_f32(gguf_find_tensor(g, sname));
        snprintf(sname, sizeof(sname), "sq.inv_scale.blk.%d.attn_k.weight", l);
        m->inv_s_wk[l] = dequant_tensor_to_f32(gguf_find_tensor(g, sname));
        snprintf(sname, sizeof(sname), "sq.inv_scale.blk.%d.attn_v.weight", l);
        m->inv_s_wv[l] = dequant_tensor_to_f32(gguf_find_tensor(g, sname));
        snprintf(sname, sizeof(sname), "sq.inv_scale.blk.%d.attn_output.weight", l);
        m->inv_s_wo[l] = dequant_tensor_to_f32(gguf_find_tensor(g, sname));
        snprintf(sname, sizeof(sname), "sq.inv_scale.blk.%d.ffn_gate.weight", l);
        m->inv_s_w1[l] = dequant_tensor_to_f32(gguf_find_tensor(g, sname));
        snprintf(sname, sizeof(sname), "sq.inv_scale.blk.%d.ffn_down.weight", l);
        m->inv_s_w2[l] = dequant_tensor_to_f32(gguf_find_tensor(g, sname));
        snprintf(sname, sizeof(sname), "sq.inv_scale.blk.%d.ffn_up.weight", l);
        m->inv_s_w3[l] = dequant_tensor_to_f32(gguf_find_tensor(g, sname));
    }

    /* Allocate runtime buffers */
    m->ctx_len = (ctx_len > 0 && ctx_len <= m->cfg.max_seq_len) ? ctx_len : m->cfg.max_seq_len;
    if (m->ctx_len > 8192 && ctx_len <= 0) m->ctx_len = 2048; /* sensible default RAM cap */
    m->n_threads = (n_threads > 0) ? n_threads : sq_cpu_count();
    m->pool = pool_create(m->n_threads);

    int dim = m->cfg.dim;
    int hdim = m->cfg.hidden_dim;
    int q_dim = m->cfg.n_heads * m->cfg.head_dim;
    int kv_dim = m->cfg.kv_dim;
    int max_proj = (dim > hdim) ? dim : hdim;
    if (q_dim > max_proj) max_proj = q_dim;

    m->x      = (float *)calloc((size_t)dim, sizeof(float));
    m->xb     = (float *)calloc((size_t)max_proj, sizeof(float));
    m->xb2    = (float *)calloc((size_t)max_proj, sizeof(float));
    m->xb_sc  = (float *)calloc((size_t)max_proj, sizeof(float));
    m->xb_rot = (float *)calloc((size_t)max_proj, sizeof(float));
    m->q      = (float *)calloc((size_t)q_dim, sizeof(float));
    m->k      = (float *)calloc((size_t)kv_dim, sizeof(float));
    m->v      = (float *)calloc((size_t)kv_dim, sizeof(float));
    m->att    = (float *)calloc((size_t)m->cfg.n_heads * (size_t)m->ctx_len, sizeof(float));
    m->hb     = (float *)calloc((size_t)hdim, sizeof(float));
    m->hb2    = (float *)calloc((size_t)hdim, sizeof(float));
    m->hb_sc  = (float *)calloc((size_t)hdim, sizeof(float));
    m->hb_rot = (float *)calloc((size_t)hdim, sizeof(float));
    m->logits = (float *)calloc((size_t)m->cfg.vocab_size, sizeof(float));

    /* Compute max LUT buffer size needed across all SQ types */
    size_t max_lut = 0;
    sq_ggml_type sq_types[6] = {
        GGML_TYPE_SQ1_S, GGML_TYPE_SQ1_M, GGML_TYPE_SQ1_L,
        GGML_TYPE_SQ1_XL, GGML_TYPE_SQ2_S, GGML_TYPE_SQ3_S
    };
    for (int i = 0; i < 6; i++) {
        size_t l1 = sq_lut_floats_needed(sq_types[i], dim);
        size_t l2 = sq_lut_floats_needed(sq_types[i], hdim);
        size_t l3 = sq_lut_floats_needed(sq_types[i], q_dim);
        if (l1 > max_lut) max_lut = l1;
        if (l2 > max_lut) max_lut = l2;
        if (l3 > max_lut) max_lut = l3;
    }
    m->lut_cap = max_lut;
    m->lut_buf = (max_lut > 0) ? (float *)malloc(max_lut * sizeof(float)) : NULL;

    size_t kv_total = (size_t)nl * (size_t)m->ctx_len * (size_t)kv_dim;
    m->key_cache = (uint16_t *)calloc(kv_total, sizeof(uint16_t));
    m->val_cache = (uint16_t *)calloc(kv_total, sizeof(uint16_t));

    return m;
}

void sq_llm_reset_kv(sq_llm_t *m) {
    if (!m || !m->key_cache || !m->val_cache) return;
    size_t kv_total = (size_t)m->cfg.n_layers * (size_t)m->ctx_len * (size_t)m->cfg.kv_dim;
    memset(m->key_cache, 0, kv_total * sizeof(uint16_t));
    memset(m->val_cache, 0, kv_total * sizeof(uint16_t));
}

void sq_llm_free(sq_llm_t *m) {
    if (!m) return;
    pool_destroy(m->pool);
    sq_tokenizer_free(&m->tok);
    free(m->out_norm_f32);
    if (m->layers) {
        for (int l = 0; l < m->cfg.n_layers; l++) {
            free(m->attn_norm_f32[l]);
            free(m->ffn_norm_f32[l]);
            free(m->bq_f32[l]);
            free(m->bk_f32[l]);
            free(m->bv_f32[l]);
            free(m->bo_f32[l]);
            free(m->q_norm_f32[l]);
            free(m->k_norm_f32[l]);
            if (m->inv_s_wq) free(m->inv_s_wq[l]);
            if (m->inv_s_wk) free(m->inv_s_wk[l]);
            if (m->inv_s_wv) free(m->inv_s_wv[l]);
            if (m->inv_s_wo) free(m->inv_s_wo[l]);
            if (m->inv_s_w1) free(m->inv_s_w1[l]);
            if (m->inv_s_w2) free(m->inv_s_w2[l]);
            if (m->inv_s_w3) free(m->inv_s_w3[l]);
        }
    }
    free(m->layers);
    free(m->attn_norm_f32);
    free(m->ffn_norm_f32);
    free(m->bq_f32);
    free(m->bk_f32);
    free(m->bv_f32);
    free(m->bo_f32);
    free(m->q_norm_f32);
    free(m->k_norm_f32);
    free(m->inv_s_wq);
    free(m->inv_s_wk);
    free(m->inv_s_wv);
    free(m->inv_s_wo);
    free(m->inv_s_w1);
    free(m->inv_s_w2);
    free(m->inv_s_w3);
    free(m->inv_s_out);

    free(m->x);
    free(m->xb);
    free(m->xb2);
    free(m->xb_sc);
    free(m->xb_rot);
    free(m->q);
    free(m->k);
    free(m->v);
    free(m->att);
    free(m->hb);
    free(m->hb2);
    free(m->hb_sc);
    free(m->hb_rot);
    free(m->logits);
    free(m->lut_buf);
    free(m->key_cache);
    free(m->val_cache);

    gguf_close(m->gguf);
    free(m);
}

/* ============================================================================
 * Transformer Forward Pass (LUT-Accelerated FWHT-64 + SQ Kernels)
 * ============================================================================ */

static inline void apply_scale_and_fwht(const float *x, const float *inv_s, float *x_sc, float *x_rot, int len) {
    if (inv_s) {
        for (int i = 0; i < len; i++) x_sc[i] = x[i] * inv_s[i];
        sq_fwht_forward(x_sc, x_rot, (size_t)len);
    } else {
        sq_fwht_forward(x, x_rot, (size_t)len);
    }
}

static void proj_tensor(
    sq_llm_t *m,
    const gguf_tensor_t *W,
    const float *x_raw,
    const float *x_rot,
    float *y,
    sq_ggml_type *lut_type_io /* tracks what type is currently stored in m->lut_buf! */
) {
    int cols = (int)W->ne[0];
    int rows = (int)W->ne[1];
    const float *lut = NULL;

    if (sq_type_is_sq(W->type)) {
        size_t need = sq_lut_floats_needed(W->type, cols);
        if (need > 0 && rows >= 64 && m->lut_buf && need <= m->lut_cap) {
            if (!lut_type_io || *lut_type_io != W->type) {
                sq_build_lut(W->type, x_rot, cols, m->lut_buf);
                if (lut_type_io) *lut_type_io = W->type;
            }
            lut = m->lut_buf;
        }
    }
    pool_matvec(m->pool, W->type, W->data, x_raw, x_rot, y, rows, cols, lut);
}

/* Optional calibration hook used during sq_llm_calibrate */
typedef struct {
    double **attn_in_sum2;
    double **attn_o_sum2;
    double **ffn_in_sum2;
    double **ffn_down_sum2;
    double  *out_in_sum2;
    int      count;
} calib_acc_t;

static float *llm_forward_impl(sq_llm_t *m, int32_t token, int pos, calib_acc_t *cal) {
    const sq_model_cfg_t *c = &m->cfg;
    int dim    = c->dim;
    int hdim   = c->hidden_dim;
    int hd     = c->head_dim;
    int q_dim  = c->n_heads * hd;
    int kv_dim = c->kv_dim;
    int kv_mul = c->n_heads / c->n_kv_heads;

    if (token < 0 || token >= c->vocab_size) token = 0;
    if (pos >= m->ctx_len) pos = m->ctx_len - 1;

    /* 1. Token embedding lookup (inverse-FWHT applied automatically if SQ-quantized!) */
    size_t emb_row_bytes = sq_tensor_nbytes(m->tok_embd->type, (size_t)dim);
    const uint8_t *emb_ptr = (const uint8_t *)m->tok_embd->data + (size_t)token * emb_row_bytes;
    ggml_dequantize_row(m->tok_embd->type, emb_ptr, m->x, (size_t)dim);
    if (c->scale_embed) {
        float sc = sqrtf((float)dim);
        for (int i = 0; i < dim; i++) m->x[i] *= sc;
    }

    /* 2. Transformer layers */
    for (int l = 0; l < c->n_layers; l++) {
        const sq_layer_weights_t *lw = &m->layers[l];

        /* Attention RMSNorm */
        sq_rmsnorm(m->xb, m->x, m->attn_norm_f32[l], dim, c->rms_eps);
        if (cal) {
            for (int i = 0; i < dim; i++) cal->attn_in_sum2[l][i] += (double)m->xb[i] * (double)m->xb[i];
        }

        /* Precompute scaled FWHT-256 ONCE for Q, K, V; track m->lut_buf type safely! */
        bool any_qkv_sq = sq_type_is_sq(lw->wq->type) || sq_type_is_sq(lw->wk->type) || sq_type_is_sq(lw->wv->type);
        sq_ggml_type lut_type = GGML_TYPE_F32;
        const float *inv_qkv = m->inv_s_wq[l] ? m->inv_s_wq[l] : (m->inv_s_wk[l] ? m->inv_s_wk[l] : m->inv_s_wv[l]);
        if (any_qkv_sq) {
            apply_scale_and_fwht(m->xb, inv_qkv, m->xb_sc, m->xb_rot, dim);
        }

        proj_tensor(m, lw->wq, m->xb, m->xb_rot, m->q, &lut_type);
        proj_tensor(m, lw->wv, m->xb, m->xb_rot, m->v, &lut_type);
        proj_tensor(m, lw->wk, m->xb, m->xb_rot, m->k, &lut_type);

        if (m->bq_f32[l]) for (int i = 0; i < q_dim; i++)  m->q[i] += m->bq_f32[l][i];
        if (m->bk_f32[l]) for (int i = 0; i < kv_dim; i++) m->k[i] += m->bk_f32[l][i];
        if (m->bv_f32[l]) for (int i = 0; i < kv_dim; i++) m->v[i] += m->bv_f32[l][i];

        /* Optional per-head Q/K RMSNorm (Qwen3 / Gemma3) */
        if (m->q_norm_f32[l]) {
            for (int h = 0; h < c->n_heads; h++) {
                sq_rmsnorm(m->q + h * hd, m->q + h * hd, m->q_norm_f32[l], hd, c->rms_eps);
            }
        }
        if (m->k_norm_f32[l]) {
            for (int h = 0; h < c->n_kv_heads; h++) {
                sq_rmsnorm(m->k + h * hd, m->k + h * hd, m->k_norm_f32[l], hd, c->rms_eps);
            }
        }

        /* Rotary Positional Embeddings */
        sq_rope_apply(m->q, m->k, c->n_heads, c->n_kv_heads, hd, c->rope_dim,
                      pos, c->rope_freq_base, c->rope_freq_scale, c->rope_neox);

        /* Store K, V into FP16 KV cache */
        size_t loff = (size_t)l * (size_t)m->ctx_len * (size_t)kv_dim;
        uint16_t *k_dst = m->key_cache + loff + (size_t)pos * (size_t)kv_dim;
        uint16_t *v_dst = m->val_cache + loff + (size_t)pos * (size_t)kv_dim;
        for (int i = 0; i < kv_dim; i++) {
            k_dst[i] = sq_fp32_to_fp16(m->k[i]);
            v_dst[i] = sq_fp32_to_fp16(m->v[i]);
        }

        /* Multi-Head Grouped-Query Attention */
        float inv_sqrt_hd = 1.0f / sqrtf((float)hd);
        for (int h = 0; h < c->n_heads; h++) {
            const float *qh = m->q + h * hd;
            float *att_h = m->att + (size_t)h * (size_t)m->ctx_len;
            int kvh = h / kv_mul;

            for (int t = 0; t <= pos; t++) {
                const uint16_t *kh = m->key_cache + loff + (size_t)t * (size_t)kv_dim + (size_t)kvh * (size_t)hd;
                float score = 0.0f;
                for (int i = 0; i < hd; i++) {
                    score += qh[i] * sq_fp16_to_fp32(kh[i]);
                }
                att_h[t] = score * inv_sqrt_hd;
            }
            sq_softmax(att_h, pos + 1);

            float *out_h = m->xb + h * hd;
            memset(out_h, 0, (size_t)hd * sizeof(float));
            for (int t = 0; t <= pos; t++) {
                float a = att_h[t];
                const uint16_t *vh = m->val_cache + loff + (size_t)t * (size_t)kv_dim + (size_t)kvh * (size_t)hd;
                for (int i = 0; i < hd; i++) {
                    out_h[i] += a * sq_fp16_to_fp32(vh[i]);
                }
            }
        }

        if (cal) {
            for (int i = 0; i < q_dim; i++) cal->attn_o_sum2[l][i] += (double)m->xb[i] * (double)m->xb[i];
        }

        /* Output projection wo */
        if (sq_type_is_sq(lw->wo->type)) {
            apply_scale_and_fwht(m->xb, m->inv_s_wo[l], m->xb_sc, m->xb_rot, q_dim);
        }
        proj_tensor(m, lw->wo, m->xb, m->xb_rot, m->xb2, NULL);
        if (m->bo_f32[l]) {
            for (int i = 0; i < dim; i++) m->xb2[i] += m->bo_f32[l][i];
        }
        for (int i = 0; i < dim; i++) m->x[i] += m->xb2[i];

        /* FFN RMSNorm */
        sq_rmsnorm(m->xb, m->x, m->ffn_norm_f32[l], dim, c->rms_eps);
        if (cal) {
            for (int i = 0; i < dim; i++) cal->ffn_in_sum2[l][i] += (double)m->xb[i] * (double)m->xb[i];
        }

        /* Precompute scaled FWHT-256 ONCE for w1 (gate) & w3 (up)! */
        bool any_ffn_sq = sq_type_is_sq(lw->w1->type) || sq_type_is_sq(lw->w3->type);
        lut_type = GGML_TYPE_F32;
        const float *inv_ffn = m->inv_s_w1[l] ? m->inv_s_w1[l] : m->inv_s_w3[l];
        if (any_ffn_sq) {
            apply_scale_and_fwht(m->xb, inv_ffn, m->xb_sc, m->xb_rot, dim);
        }

        proj_tensor(m, lw->w1, m->xb, m->xb_rot, m->hb,  &lut_type);
        proj_tensor(m, lw->w3, m->xb, m->xb_rot, m->hb2, &lut_type);

        if (c->use_gelu) sq_gelu_mul(m->hb, m->hb2, hdim);
        else             sq_silu_mul(m->hb, m->hb2, hdim);

        if (cal) {
            for (int i = 0; i < hdim; i++) cal->ffn_down_sum2[l][i] += (double)m->hb[i] * (double)m->hb[i];
        }

        /* Down projection w2 */
        if (sq_type_is_sq(lw->w2->type)) {
            apply_scale_and_fwht(m->hb, m->inv_s_w2[l], m->hb_sc, m->hb_rot, hdim);
        }
        proj_tensor(m, lw->w2, m->hb, m->hb_rot, m->xb2, NULL);
        for (int i = 0; i < dim; i++) m->x[i] += m->xb2[i];
    }

    /* 3. Final RMSNorm & LM Head */
    sq_rmsnorm(m->xb, m->x, m->out_norm_f32, dim, c->rms_eps);
    if (cal) {
        for (int i = 0; i < dim; i++) cal->out_in_sum2[i] += (double)m->xb[i] * (double)m->xb[i];
        cal->count++;
        return m->logits; /* skip expensive LM head projection during calibration! */
    }
    if (sq_type_is_sq(m->output->type)) {
        apply_scale_and_fwht(m->xb, m->inv_s_out, m->xb_sc, m->xb_rot, dim);
    }
    proj_tensor(m, m->output, m->xb, m->xb_rot, m->logits, NULL);
    return m->logits;
}

float *sq_llm_forward(sq_llm_t *m, int32_t token, int pos) {
    return llm_forward_impl(m, token, pos, NULL);
}

/* ============================================================================
 * Sampler (Temperature, Top-K, Min-P, Top-P, Repetition Penalty)
 * ============================================================================ */

static uint64_t rng_next(uint64_t *state) {
    uint64_t x = *state;
    if (x == 0) x = 0x9E3779B97F4A7C15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static float rng_f32(uint64_t *state) {
    return (float)(rng_next(state) >> 40) * (1.0f / 16777216.0f);
}

typedef struct {
    int32_t id;
    float   prob;
} prob_idx_t;

static int cmp_prob_desc(const void *a, const void *b) {
    float pa = ((const prob_idx_t *)a)->prob;
    float pb = ((const prob_idx_t *)b)->prob;
    if (pa > pb) return -1;
    if (pa < pb) return 1;
    return 0;
}

int32_t sq_sample_token(
    const float *logits,
    int vocab_size,
    const int32_t *recent_tokens,
    int n_recent,
    sq_sampler_cfg_t *cfg
) {
    float *work = (float *)malloc((size_t)vocab_size * sizeof(float));
    memcpy(work, logits, (size_t)vocab_size * sizeof(float));

    /* Apply repetition penalty */
    if (cfg && cfg->repeat_penalty > 1.0f && recent_tokens && n_recent > 0) {
        int win = (cfg->repeat_last_n > 0 && cfg->repeat_last_n < n_recent) ? cfg->repeat_last_n : n_recent;
        for (int i = n_recent - win; i < n_recent; i++) {
            int32_t tid = recent_tokens[i];
            if (tid >= 0 && tid < vocab_size) {
                if (work[tid] > 0.0f) work[tid] /= cfg->repeat_penalty;
                else                  work[tid] *= cfg->repeat_penalty;
            }
        }
    }

    /* Greedy argmax if temperature <= 0 */
    if (!cfg || cfg->temperature <= 1e-5f) {
        int32_t best = 0;
        float best_v = work[0];
        for (int32_t i = 1; i < vocab_size; i++) {
            if (work[i] > best_v) { best_v = work[i]; best = i; }
        }
        free(work);
        return best;
    }

    /* Temperature scaling + softmax */
    float inv_t = 1.0f / cfg->temperature;
    for (int i = 0; i < vocab_size; i++) work[i] *= inv_t;
    sq_softmax(work, vocab_size);

    /* Find max probability for min-p cutoff */
    float max_p = 0.0f;
    for (int i = 0; i < vocab_size; i++) {
        if (work[i] > max_p) max_p = work[i];
    }
    float min_p_thresh = (cfg->min_p > 0.0f) ? (cfg->min_p * max_p) : 0.0f;

    prob_idx_t *cand = (prob_idx_t *)malloc((size_t)vocab_size * sizeof(prob_idx_t));
    int n_cand = 0;
    for (int i = 0; i < vocab_size; i++) {
        if (work[i] >= min_p_thresh && work[i] > 0.0f) {
            cand[n_cand].id = i;
            cand[n_cand].prob = work[i];
            n_cand++;
        }
    }
    if (n_cand == 0) {
        free(cand);
        free(work);
        return 0;
    }

    qsort(cand, (size_t)n_cand, sizeof(prob_idx_t), cmp_prob_desc);

    /* Top-K truncation */
    if (cfg->top_k > 0 && cfg->top_k < n_cand) n_cand = cfg->top_k;

    /* Top-P (nucleus) truncation */
    if (cfg->top_p > 0.0f && cfg->top_p < 1.0f) {
        float cum = 0.0f;
        int keep = 0;
        for (int i = 0; i < n_cand; i++) {
            cum += cand[i].prob;
            keep = i + 1;
            if (cum >= cfg->top_p) break;
        }
        n_cand = keep;
    }

    /* Sample from remaining candidates */
    float sum = 0.0f;
    for (int i = 0; i < n_cand; i++) sum += cand[i].prob;
    float r = rng_f32(&cfg->seed) * sum;
    float acc = 0.0f;
    int32_t chosen = cand[0].id;
    for (int i = 0; i < n_cand; i++) {
        acc += cand[i].prob;
        if (r <= acc) { chosen = cand[i].id; break; }
    }

    free(cand);
    free(work);
    return chosen;
}

/* ============================================================================
 * High-Level Generation & Interactive Chat REPL
 * ============================================================================ */

bool sq_llm_generate(
    sq_llm_t *m,
    const char *prompt,
    int max_new_tokens,
    bool add_bos,
    sq_sampler_cfg_t *sampler,
    bool stream_stdout
) {
    if (!m) return false;
    sq_llm_reset_kv(m);

    int max_tok = m->ctx_len;
    int32_t *tokens = (int32_t *)malloc((size_t)max_tok * sizeof(int32_t));
    int n_prompt = sq_tokenizer_encode(&m->tok, prompt ? prompt : "", add_bos, tokens, max_tok - 1);
    if (n_prompt <= 0) {
        tokens[0] = (m->tok.bos_id >= 0) ? m->tok.bos_id : 1;
        n_prompt = 1;
    }

    if (stream_stdout && prompt && prompt[0]) {
        printf("%s", prompt);
        fflush(stdout);
    }

    double t_prompt_start = sq_time_sec();
    float *logits = NULL;
    int pos = 0;
    for (int i = 0; i < n_prompt; i++) {
        logits = sq_llm_forward(m, tokens[i], pos++);
    }
    double t_prompt_end = sq_time_sec();

    int n_gen = 0;
    double t_gen_start = sq_time_sec();
    char piece[256];

    for (int step = 0; step < max_new_tokens && pos < m->ctx_len; step++) {
        int32_t next = sq_sample_token(logits, m->cfg.vocab_size, tokens, pos, sampler);
        if (sq_tokenizer_is_stop(&m->tok, next)) break;

        tokens[pos] = next;
        n_gen++;

        if (stream_stdout) {
            sq_tokenizer_decode(&m->tok, next, (step == 0 && (!prompt || !prompt[0])), piece, sizeof(piece));
            printf("%s", piece);
            fflush(stdout);
        }

        if (step + 1 < max_new_tokens && pos < m->ctx_len - 1) {
            logits = sq_llm_forward(m, next, pos);
        }
        pos++;
    }
    double t_gen_end = sq_time_sec();

    if (stream_stdout) {
        double p_sec = t_prompt_end - t_prompt_start;
        double g_sec = t_gen_end - t_gen_start;
        printf("\n\n[Supraq Stats] Prompt: %d tok (%.2f tok/s) | Gen: %d tok (%.2f tok/s) | File: %.2f MB | Threads: %d\n",
               n_prompt, (p_sec > 1e-6) ? (n_prompt / p_sec) : 0.0,
               n_gen,    (g_sec > 1e-6) ? (n_gen / g_sec) : 0.0,
               (double)m->gguf->file_size / (1024.0 * 1024.0),
               m->n_threads);
    }

    free(tokens);
    return true;
}

bool sq_llm_chat(sq_llm_t *m, int max_new_tokens, sq_sampler_cfg_t *sampler) {
    if (!m) return false;
    sq_llm_reset_kv(m);

    printf("\n=== Supraq Interactive Chat ===\n");
    printf("Model  : %s (%s, %d layers, dim=%d, ctx=%d, threads=%d)\n",
           m->cfg.model_name, m->cfg.arch, m->cfg.n_layers, m->cfg.dim, m->ctx_len, m->n_threads);
    printf("Type your message and press Enter. Commands: /reset, /quit\n\n");

    int32_t *history = (int32_t *)malloc((size_t)m->ctx_len * sizeof(int32_t));
    int pos = 0;
    char line[4096];
    char formatted[4200];
    char piece[256];

    /* Auto-detect ChatML (<|im_start|>) vs generic User/Assistant prompt format */
    bool use_chatml = false;
    for (int32_t i = 0; i < m->tok.vocab_size; i++) {
        if (m->tok.vocab[i] && strcmp(m->tok.vocab[i], "<|im_start|>") == 0) {
            use_chatml = true;
            break;
        }
    }

    for (;;) {
        printf("\nYou> ");
        fflush(stdout);
        if (!fgets(line, sizeof(line), stdin)) break;

        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
        if (len == 0) continue;
        if (strcmp(line, "/quit") == 0 || strcmp(line, "/exit") == 0) break;
        if (strcmp(line, "/reset") == 0) {
            sq_llm_reset_kv(m);
            pos = 0;
            printf("[KV cache cleared]\n");
            continue;
        }

        if (pos > m->ctx_len - 128) {
            printf("[Context nearly full — resetting KV cache]\n");
            sq_llm_reset_kv(m);
            pos = 0;
        }

        if (use_chatml) {
            if (pos == 0) {
                snprintf(formatted, sizeof(formatted),
                         "<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n"
                         "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", line);
            } else {
                snprintf(formatted, sizeof(formatted),
                         "<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", line);
            }
        } else {
            snprintf(formatted, sizeof(formatted), "User: %s\nAssistant:", line);
        }
        int32_t turn_toks[1024];
        int n_turn = sq_tokenizer_encode(&m->tok, formatted, (pos == 0) && m->tok.add_bos, turn_toks, 1024);

        float *logits = NULL;
        for (int i = 0; i < n_turn && pos < m->ctx_len; i++) {
            history[pos] = turn_toks[i];
            logits = sq_llm_forward(m, turn_toks[i], pos++);
        }

        printf("AI > ");
        fflush(stdout);
        double t0 = sq_time_sec();
        int n_gen = 0;

        for (int step = 0; step < max_new_tokens && pos < m->ctx_len; step++) {
            int32_t next = sq_sample_token(logits, m->cfg.vocab_size, history, pos, sampler);
            if (sq_tokenizer_is_stop(&m->tok, next)) break;

            history[pos] = next;
            n_gen++;
            sq_tokenizer_decode(&m->tok, next, false, piece, sizeof(piece));
            printf("%s", piece);
            fflush(stdout);

            if (step + 1 < max_new_tokens && pos < m->ctx_len - 1) {
                logits = sq_llm_forward(m, next, pos);
            }
            pos++;
        }
        double dt = sq_time_sec() - t0;
        printf("\n[%d tok, %.2f tok/s, ctx %d/%d]\n",
               n_gen, (dt > 1e-6) ? (n_gen / dt) : 0.0, pos, m->ctx_len);
    }

    free(history);
    return true;
}

/* ============================================================================
 * Built-in Self-Calibrating Hessian Activation RMS Collector (AWQ / imatrix)
 * ============================================================================ */

static const char *DEFAULT_CALIB_TEXT =
    "The quick brown fox jumps over the lazy dog. "
    "In computer science, quantization maps continuous floating-point numbers to discrete values "
    "to reduce memory bandwidth and storage requirements while preserving neural network accuracy. "
    "User: What is the capital of France, and why is it famous?\n"
    "Assistant: The capital of France is Paris. It is famous for the Eiffel Tower, the Louvre Museum, "
    "historic architecture, art, cuisine, and scientific institutions.\n"
    "def fibonacci(n):\n"
    "    a, b = 0, 1\n"
    "    for _ in range(n):\n"
    "        a, b = b, a + b\n"
    "    return a\n"
    "When light travels through a prism, shorter wavelengths refract more strongly than longer wavelengths, "
    "producing a continuous spectrum from red to violet. Mathematics is the language of physics and engineering.\n";

static float *sum2_to_smooth_scale(const double *sum2, int len, int count) {
    float *sc = (float *)malloc((size_t)len * sizeof(float));
    if (!sc) return NULL;
    double mean_rms = 0.0;
    for (int i = 0; i < len; i++) {
        double rms = sqrt(sum2[i] / (double)(count > 0 ? count : 1) + 1e-8);
        sc[i] = (float)rms;
        mean_rms += rms;
    }
    mean_rms = (len > 0 && mean_rms > 1e-9) ? (mean_rms / (double)len) : 1.0;

    /* Gentle AWQ smooth exponent alpha=0.35 clamped to [0.5, 2.5] to protect hot channels
     * without creating artificial weight outliers inside FWHT-256 blocks */
    for (int i = 0; i < len; i++) {
        float ratio = (float)((double)sc[i] / mean_rms);
        float s = powf(ratio > 1e-4f ? ratio : 1e-4f, 0.35f);
        if (s < 0.50f) s = 0.50f;
        if (s > 2.50f) s = 2.50f;
        sc[i] = s;
    }
    return sc;
}

sq_calib_stats_t *sq_llm_calibrate(
    const char *model_path,
    const char *calib_text_path,
    int n_threads,
    bool verbose
) {
    double t0 = sq_time_sec();
    sq_llm_t *m = sq_llm_load(model_path, 256, n_threads);
    if (!m) return NULL;

    char *custom_buf = NULL;
    const char *text = DEFAULT_CALIB_TEXT;
    if (calib_text_path && calib_text_path[0]) {
        FILE *fp = fopen(calib_text_path, "rb");
        if (fp) {
            custom_buf = (char *)calloc(8193, 1);
            size_t rd = fread(custom_buf, 1, 8192, fp);
            custom_buf[rd] = '\0';
            fclose(fp);
            if (rd > 0) text = custom_buf;
        }
    }

    int32_t tokens[256];
    int n_tok = sq_tokenizer_encode(&m->tok, text, m->tok.add_bos, tokens, 160);
    free(custom_buf);
    if (n_tok < 4) {
        /* Fallback synthetic token sequence if tokenizer absent */
        n_tok = 32;
        for (int i = 0; i < n_tok; i++) tokens[i] = (i * 13 + 1) % m->cfg.vocab_size;
    }

    int nl = m->cfg.n_layers;
    int dim = m->cfg.dim;
    int q_dim = m->cfg.n_heads * m->cfg.head_dim;
    int hdim = m->cfg.hidden_dim;

    calib_acc_t acc;
    memset(&acc, 0, sizeof(acc));
    acc.attn_in_sum2  = (double **)calloc((size_t)nl, sizeof(double *));
    acc.attn_o_sum2   = (double **)calloc((size_t)nl, sizeof(double *));
    acc.ffn_in_sum2   = (double **)calloc((size_t)nl, sizeof(double *));
    acc.ffn_down_sum2 = (double **)calloc((size_t)nl, sizeof(double *));
    acc.out_in_sum2   = (double *)calloc((size_t)dim, sizeof(double));
    for (int l = 0; l < nl; l++) {
        acc.attn_in_sum2[l]  = (double *)calloc((size_t)dim, sizeof(double));
        acc.attn_o_sum2[l]   = (double *)calloc((size_t)q_dim, sizeof(double));
        acc.ffn_in_sum2[l]   = (double *)calloc((size_t)dim, sizeof(double));
        acc.ffn_down_sum2[l] = (double *)calloc((size_t)hdim, sizeof(double));
    }

    if (verbose) {
        printf("[Supraq] Running Hessian activation calibration (%d tokens, %d layers)... ", n_tok, nl);
        fflush(stdout);
    }

    for (int i = 0; i < n_tok; i++) {
        /* Skip first 4 positions (attention-sink spikes in Llama/Qwen/Klyce!) */
        llm_forward_impl(m, tokens[i], i, (i >= 4 || n_tok <= 8) ? &acc : NULL);
    }

    sq_calib_stats_t *st = (sq_calib_stats_t *)calloc(1, sizeof(sq_calib_stats_t));
    st->n_layers   = nl;
    st->dim        = dim;
    st->q_dim      = q_dim;
    st->hidden_dim = hdim;
    st->n_tokens   = acc.count;
    st->attn_in_scale  = (float **)calloc((size_t)nl, sizeof(float *));
    st->attn_o_scale   = (float **)calloc((size_t)nl, sizeof(float *));
    st->ffn_in_scale   = (float **)calloc((size_t)nl, sizeof(float *));
    st->ffn_down_scale = (float **)calloc((size_t)nl, sizeof(float *));
    st->out_in_scale   = sum2_to_smooth_scale(acc.out_in_sum2, dim, acc.count);

    for (int l = 0; l < nl; l++) {
        st->attn_in_scale[l]  = sum2_to_smooth_scale(acc.attn_in_sum2[l],  dim,   acc.count);
        st->attn_o_scale[l]   = sum2_to_smooth_scale(acc.attn_o_sum2[l],   q_dim, acc.count);
        st->ffn_in_scale[l]   = sum2_to_smooth_scale(acc.ffn_in_sum2[l],   dim,   acc.count);
        st->ffn_down_scale[l] = sum2_to_smooth_scale(acc.ffn_down_sum2[l], hdim,  acc.count);
        free(acc.attn_in_sum2[l]);
        free(acc.attn_o_sum2[l]);
        free(acc.ffn_in_sum2[l]);
        free(acc.ffn_down_sum2[l]);
    }
    free(acc.attn_in_sum2);
    free(acc.attn_o_sum2);
    free(acc.ffn_in_sum2);
    free(acc.ffn_down_sum2);
    free(acc.out_in_sum2);

    if (verbose) {
        printf("done (%.2f s)\n", sq_time_sec() - t0);
    }

    sq_llm_free(m);
    return st;
}

void sq_calib_free(sq_calib_stats_t *st) {
    if (!st) return;
    for (int l = 0; l < st->n_layers; l++) {
        free(st->attn_in_scale[l]);
        free(st->attn_o_scale[l]);
        free(st->ffn_in_scale[l]);
        free(st->ffn_down_scale[l]);
    }
    free(st->attn_in_scale);
    free(st->attn_o_scale);
    free(st->ffn_in_scale);
    free(st->ffn_down_scale);
    free(st->out_in_scale);
    free(st);
}

const float *sq_calib_scale_for_tensor(const sq_calib_stats_t *st, const char *name, size_t expected_cols) {
    if (!st || !name) return NULL;
    if (strcmp(name, "output.weight") == 0) {
        return ((size_t)st->dim == expected_cols) ? st->out_in_scale : NULL;
    }
    int layer = -1;
    if (sscanf(name, "blk.%d.", &layer) == 1 && layer >= 0 && layer < st->n_layers) {
        if (strstr(name, "attn_q.weight") || strstr(name, "attn_k.weight") || strstr(name, "attn_v.weight")) {
            return ((size_t)st->dim == expected_cols) ? st->attn_in_scale[layer] : NULL;
        }
        if (strstr(name, "attn_output.weight")) {
            return ((size_t)st->q_dim == expected_cols) ? st->attn_o_scale[layer] : NULL;
        }
        if (strstr(name, "ffn_gate.weight") || strstr(name, "ffn_up.weight")) {
            return ((size_t)st->dim == expected_cols) ? st->ffn_in_scale[layer] : NULL;
        }
        if (strstr(name, "ffn_down.weight")) {
            return ((size_t)st->hidden_dim == expected_cols) ? st->ffn_down_scale[layer] : NULL;
        }
    }
    return NULL;
}
