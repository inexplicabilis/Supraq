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

/* Deterministic Box-Muller Gaussian PRNG */
static uint64_t g_st = 0x123456789ABCDEF0ULL;
static double rand_u01(void) {
    uint64_t x = g_st;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    g_st = x;
    return (double)((x * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0);
}

static float rand_gauss(void) {
    double u1 = rand_u01(); if (u1 < 1e-12) u1 = 1e-12;
    double u2 = rand_u01();
    return (float)(sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2));
}

/* Helper: quantize float array into standard GGML Q4_0 blocks for synthetic test GGUF */
static void quantize_q4_0_ref(const float *src, uint8_t *dst, size_t n) {
    size_t nb = n / 32;
    for (size_t i = 0; i < nb; i++) {
        const float *x = src + i * 32;
        float amax = 0.0f;
        float maxv = 0.0f;
        for (int j = 0; j < 32; j++) {
            float av = fabsf(x[j]);
            if (av > amax) { amax = av; maxv = x[j]; }
        }
        float d = maxv / -8.0f;
        float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        uint16_t dh = sq_fp32_to_fp16(d);
        uint8_t *b = dst + i * 18;
        memcpy(b, &dh, 2);
        uint8_t *qs = b + 2;
        for (int j = 0; j < 16; j++) {
            int q0 = (int)floorf(x[j]      * id + 8.5f);
            int q1 = (int)floorf(x[j + 16] * id + 8.5f);
            if (q0 < 0) q0 = 0;
            if (q0 > 15) q0 = 15;
            if (q1 < 0) q1 = 0;
            if (q1 > 15) q1 = 15;
            qs[j] = (uint8_t)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        }
    }
}

/* Helper: quantize float array into GGML Q4_K blocks for dequantizer verification */
static void quantize_q8_0_ref(const float *src, uint8_t *dst, size_t n) {
    size_t nb = n / 32;
    for (size_t i = 0; i < nb; i++) {
        const float *x = src + i * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) {
            float av = fabsf(x[j]);
            if (av > amax) amax = av;
        }
        float d = amax / 127.0f;
        float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        uint16_t dh = sq_fp32_to_fp16(d);
        uint8_t *b = dst + i * 34;
        memcpy(b, &dh, 2);
        int8_t *qs = (int8_t *)(b + 2);
        for (int j = 0; j < 32; j++) {
            int q = (int)lrintf(x[j] * id);
            if (q < -127) q = -127;
            if (q > 127) q = 127;
            qs[j] = (int8_t)q;
        }
    }
}

/* Write a complete, valid Q4_0 GGUF v3 miniature LLaMA model for end-to-end validation */
static bool create_synthetic_q4_gguf(const char *path) {
    const int n_layers   = 4;
    const int dim        = 512;
    const int hidden_dim = 1024;
    const int n_heads    = 8;
    const int n_kv_heads = 4;
    const int head_dim   = dim / n_heads;
    const int kv_dim     = n_kv_heads * head_dim;
    const int vocab_size = 512;

    gguf_writer_t *w = gguf_writer_create(32);
    gguf_writer_set_str(w, "general.architecture", "llama");
    gguf_writer_set_str(w, "general.name", "Supraq-Synthetic-Q4-TestLLM");
    gguf_writer_set_u32(w, "general.alignment", 32);
    gguf_writer_set_u32(w, "llama.block_count", (uint32_t)n_layers);
    gguf_writer_set_u32(w, "llama.embedding_length", (uint32_t)dim);
    gguf_writer_set_u32(w, "llama.feed_forward_length", (uint32_t)hidden_dim);
    gguf_writer_set_u32(w, "llama.attention.head_count", (uint32_t)n_heads);
    gguf_writer_set_u32(w, "llama.attention.head_count_kv", (uint32_t)n_kv_heads);
    gguf_writer_set_u32(w, "llama.context_length", 256);
    gguf_writer_set_f32(w, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_writer_set_f32(w, "llama.rope.freq_base", 10000.0f);

    /* Build realistic miniature SentencePiece vocabulary */
    const char *vocab[512];
    float scores[512];
    char tok_storage[512][16];
    static const char *words[] = {
        "<unk>", "<s>", "</s>",
        "\xE2\x96\x81" "the", "\xE2\x96\x81" "stars", "\xE2\x96\x81" "shine",
        "\xE2\x96\x81" "bright", "\xE2\x96\x81" "in", "\xE2\x96\x81" "night", "\xE2\x96\x81" "sky",
        "\xE2\x96\x81" "Supraq", "\xE2\x96\x81" "runs", "\xE2\x96\x81" "fast", "\xE2\x96\x81" "and",
        "\xE2\x96\x81" "small", ".", ",", "!", "?", " "
    };
    int n_words = (int)(sizeof(words) / sizeof(words[0]));
    for (int i = 0; i < vocab_size; i++) {
        if (i < n_words) {
            vocab[i] = words[i];
            scores[i] = -1.0f * (float)i;
        } else if (i < n_words + 95) {
            tok_storage[i][0] = (char)(32 + (i - n_words));
            tok_storage[i][1] = '\0';
            vocab[i] = tok_storage[i];
            scores[i] = -50.0f - (float)i;
        } else {
            snprintf(tok_storage[i], sizeof(tok_storage[i]), "<0x%02X>", (unsigned)(i & 0xFF));
            vocab[i] = tok_storage[i];
            scores[i] = -200.0f - (float)i;
        }
    }
    gguf_writer_set_str(w, "tokenizer.ggml.model", "llama");
    gguf_writer_set_str_array(w, "tokenizer.ggml.tokens", vocab, (size_t)vocab_size);
    gguf_writer_set_f32_array(w, "tokenizer.ggml.scores", scores, (size_t)vocab_size);
    gguf_writer_set_u32(w, "tokenizer.ggml.bos_token_id", 1);
    gguf_writer_set_u32(w, "tokenizer.ggml.eos_token_id", 2);
    gguf_writer_set_bool(w, "tokenizer.ggml.add_bos_token", true);

    /* Register all tensors */
    typedef struct {
        char         name[64];
        uint32_t     nd;
        uint64_t     ne[4];
        sq_ggml_type type;
        size_t       n_bytes;
    } tdesc_t;

    tdesc_t descs[64];
    int nt = 0;
    #define ADD_T(nm, dims, n0, n1, tp) do { \
        snprintf(descs[nt].name, 64, "%s", (nm)); \
        descs[nt].nd = (dims); \
        descs[nt].ne[0] = (uint64_t)(n0); \
        descs[nt].ne[1] = (uint64_t)(n1); \
        descs[nt].ne[2] = 1; descs[nt].ne[3] = 1; \
        descs[nt].type = (tp); \
        descs[nt].n_bytes = sq_tensor_nbytes((tp), (size_t)(n0) * (size_t)(n1)); \
        gguf_writer_add_tensor(w, descs[nt].name, descs[nt].nd, descs[nt].ne, descs[nt].type, descs[nt].n_bytes); \
        nt++; \
    } while (0)

    ADD_T("token_embd.weight",  2, dim, vocab_size, GGML_TYPE_Q4_0);
    ADD_T("output_norm.weight", 1, dim, 1,          GGML_TYPE_F32);
    ADD_T("output.weight",      2, dim, vocab_size, GGML_TYPE_Q4_0);

    char nm[64];
    for (int l = 0; l < n_layers; l++) {
        snprintf(nm, sizeof(nm), "blk.%d.attn_norm.weight", l);   ADD_T(nm, 1, dim,        1,          GGML_TYPE_F32);
        snprintf(nm, sizeof(nm), "blk.%d.attn_q.weight", l);      ADD_T(nm, 2, dim,        dim,        GGML_TYPE_Q4_0);
        snprintf(nm, sizeof(nm), "blk.%d.attn_k.weight", l);      ADD_T(nm, 2, dim,        kv_dim,     GGML_TYPE_Q4_0);
        snprintf(nm, sizeof(nm), "blk.%d.attn_v.weight", l);      ADD_T(nm, 2, dim,        kv_dim,     GGML_TYPE_Q4_0);
        snprintf(nm, sizeof(nm), "blk.%d.attn_output.weight", l); ADD_T(nm, 2, dim,        dim,        GGML_TYPE_Q4_0);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_norm.weight", l);    ADD_T(nm, 1, dim,        1,          GGML_TYPE_F32);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_gate.weight", l);    ADD_T(nm, 2, dim,        hidden_dim, GGML_TYPE_Q4_0);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_down.weight", l);    ADD_T(nm, 2, hidden_dim, dim,        GGML_TYPE_Q4_0);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_up.weight", l);      ADD_T(nm, 2, dim,        hidden_dim, GGML_TYPE_Q4_0);
    }
    #undef ADD_T

    FILE *fp = fopen(path, "wb");
    if (!fp) { gguf_writer_free(w); return false; }

    if (!gguf_writer_write_header(w, fp, NULL)) {
        fclose(fp);
        gguf_writer_free(w);
        return false;
    }

    for (int i = 0; i < nt; i++) {
        size_t nelem = (size_t)(descs[i].ne[0] * descs[i].ne[1]);
        float *fbuf = (float *)malloc(nelem * sizeof(float));
        if (descs[i].type == GGML_TYPE_F32) {
            for (size_t k = 0; k < nelem; k++) fbuf[k] = 1.0f + 0.05f * rand_gauss();
            fwrite(fbuf, sizeof(float), nelem, fp);
        } else {
            /* Standard GPT/LLaMA initialization: residual stream ~O(1),
             * residual output projections (attn_output, ffn_down) scaled by 1/sqrt(2*L*d) */
            bool is_embed = (strcmp(descs[i].name, "token_embd.weight") == 0);
            bool is_resid = (strstr(descs[i].name, "attn_output") != NULL ||
                             strstr(descs[i].name, "ffn_down") != NULL);
            float scale = is_embed ? 0.5f
                        : is_resid ? (0.35f / sqrtf((float)(2 * n_layers) * (float)descs[i].ne[0]))
                        : (0.70f / sqrtf((float)descs[i].ne[0]));
            for (size_t k = 0; k < nelem; k++) {
                float v = rand_gauss() * scale;
                /* Inject 0.5% 6x outlier weights to realistically test FWHT incoherence! */
                if ((k % 199) == 7) v *= 6.0f;
                fbuf[k] = v;
            }
            uint8_t *qbuf = (uint8_t *)malloc(descs[i].n_bytes);
            quantize_q4_0_ref(fbuf, qbuf, nelem);
            fwrite(qbuf, 1, descs[i].n_bytes, fp);
            free(qbuf);
        }
        free(fbuf);
        gguf_writer_write_pad(fp, 32);
    }

    fclose(fp);
    gguf_writer_free(w);
    return true;
}

int supraq_run_selftest(void) {
    sq_math_init();
    int fails = 0;

    printf("\n============================================================\n");
    printf("  Supraq v%s Comprehensive Self-Test & Validation Suite\n", SUPRAQ_VERSION);
    printf("============================================================\n\n");

    /* 1. FP16 roundtrip */
    {
        float vals[] = { 0.0f, -0.0f, 1.0f, -1.0f, 0.5f, 3.140625f, 1e-4f, -42.5f, 1024.0f };
        float max_rel = 0.0f;
        for (size_t i = 0; i < sizeof(vals) / sizeof(vals[0]); i++) {
            uint16_t h = sq_fp32_to_fp16(vals[i]);
            float r = sq_fp16_to_fp32(h);
            float err = fabsf(r - vals[i]) / (fabsf(vals[i]) + 1e-6f);
            if (err > max_rel) max_rel = err;
        }
        bool ok = (max_rel < 2e-3f);
        printf("[%s] 1. FP16 roundtrip (max rel err = %.6f)\n", ok ? "PASS" : "FAIL", max_rel);
        if (!ok) fails++;
    }

    /* 2. FWHT-256 Exact Orthogonality & Inner Product Preservation */
    {
        float w[256], x[256], wr[256], xr[256], wi[256];
        for (int i = 0; i < 256; i++) { w[i] = rand_gauss(); x[i] = rand_gauss(); }
        sq_fwht_forward(w, wr, 256);
        sq_fwht_forward(x, xr, 256);
        sq_fwht_inverse(wr, wi, 256);

        float max_inv_err = 0.0f;
        for (int i = 0; i < 256; i++) {
            float e = fabsf(w[i] - wi[i]);
            if (e > max_inv_err) max_inv_err = e;
        }
        float dot_orig = sq_dot_f32(w, x, 256);
        float dot_rot  = sq_dot_f32(wr, xr, 256);
        float dot_err  = fabsf(dot_orig - dot_rot);
        bool ok = (max_inv_err < 1e-5f && dot_err < 1e-4f);
        printf("[%s] 2. FWHT-256 orthogonality (inv_err=%.2e, dot_err=%.2e)\n",
               ok ? "PASS" : "FAIL", max_inv_err, dot_err);
        if (!ok) fails++;
    }

    /* 3. GGML Dequantizers (Q4_0, Q8_0, F16, BF16) */
    {
        float src[256], rec[256];
        for (int i = 0; i < 256; i++) src[i] = rand_gauss() * 0.5f;
        uint8_t q4[256 / 32 * 18], q8[256 / 32 * 34];
        quantize_q4_0_ref(src, q4, 256);
        quantize_q8_0_ref(src, q8, 256);

        ggml_dequantize_row(GGML_TYPE_Q4_0, q4, rec, 256);
        sq_quant_metrics_t m4 = sq_eval_metrics(src, rec, 256);
        ggml_dequantize_row(GGML_TYPE_Q8_0, q8, rec, 256);
        sq_quant_metrics_t m8 = sq_eval_metrics(src, rec, 256);

        bool ok = (m4.cosine_sim > 0.990 && m8.cosine_sim > 0.9999);
        printf("[%s] 3. GGML dequantizers (Q4_0 cos=%.5f, Q8_0 cos=%.6f)\n",
               ok ? "PASS" : "FAIL", m4.cosine_sim, m8.cosine_sim);
        if (!ok) fails++;
    }

    /* 4. SQ Family Quantization Accuracy, Compression Ratio & LUT MatVec Equivalence */
    {
        const int rows = 256;
        const int cols = 1024;
        float *W = (float *)malloc((size_t)rows * cols * sizeof(float));
        float *Wrec = (float *)malloc((size_t)rows * cols * sizeof(float));
        float *x = (float *)malloc((size_t)cols * sizeof(float));
        float *x_rot = (float *)malloc((size_t)cols * sizeof(float));
        float *y_ref = (float *)malloc((size_t)rows * sizeof(float));
        float *y_lut = (float *)malloc((size_t)rows * sizeof(float));
        float *y_dir = (float *)malloc((size_t)rows * sizeof(float));

        /* Heavy-tailed LLM-like matrix: N(0, 0.04^2) + 1% 8x outliers */
        for (size_t i = 0; i < (size_t)rows * cols; i++) {
            float v = rand_gauss() * 0.04f;
            if ((i % 101) == 3) v *= 8.0f;
            W[i] = v;
        }
        for (int c = 0; c < cols; c++) x[c] = rand_gauss();
        sq_fwht_forward(x, x_rot, (size_t)cols);

        sq_ggml_type types[6] = {
            GGML_TYPE_SQ1_S, GGML_TYPE_SQ1_M, GGML_TYPE_SQ1_L,
            GGML_TYPE_SQ1_XL, GGML_TYPE_SQ2_S, GGML_TYPE_SQ3_S
        };
        double min_cos[6]     = { 0.85, 0.875, 0.895, 0.92, 0.935, 0.975 };
        size_t q4_bytes = sq_tensor_nbytes(GGML_TYPE_Q4_0, (size_t)rows * cols);

        printf("\n--- 4. SQ v2.5 Quantization Kernels (256x1024 heavy-tailed matrix) ---\n");
        for (int ti = 0; ti < 6; ti++) {
            sq_ggml_type tp = types[ti];
            size_t row_b = sq_tensor_nbytes(tp, (size_t)cols);
            uint8_t *Wq = (uint8_t *)malloc((size_t)rows * row_b);

            double tq0 = sq_time_sec();
            for (int r = 0; r < rows; r++) {
                sq_quantize_row(tp, W + (size_t)r * cols, Wq + (size_t)r * row_b, (size_t)cols, 3);
            }
            double tq1 = sq_time_sec();

            for (int r = 0; r < rows; r++) {
                sq_dequantize_row(tp, Wq + (size_t)r * row_b, Wrec + (size_t)r * cols, (size_t)cols, true);
                y_ref[r] = sq_dot_f32(Wrec + (size_t)r * cols, x, cols);
            }
            sq_quant_metrics_t wm = sq_eval_metrics(W, Wrec, (size_t)rows * cols);

            size_t lut_n = sq_lut_floats_needed(tp, cols);
            float *lut = (lut_n > 0) ? (float *)malloc(lut_n * sizeof(float)) : NULL;
            if (lut) sq_build_lut(tp, x_rot, cols, lut);

            sq_matvec_rows(tp, Wq, x, x_rot, y_lut, 0, rows, cols, lut);
            sq_matvec_rows(tp, Wq, x, x_rot, y_dir, 0, rows, cols, NULL);

            float max_lut_err = 0.0f, max_dir_err = 0.0f;
            for (int r = 0; r < rows; r++) {
                float e1 = fabsf(y_lut[r] - y_ref[r]);
                float e2 = fabsf(y_dir[r] - y_ref[r]);
                if (e1 > max_lut_err) max_lut_err = e1;
                if (e2 > max_dir_err) max_dir_err = e2;
            }

            /* Benchmark LUT matvec */
            int iters = 200;
            double tb0 = sq_time_sec();
            for (int it = 0; it < iters; it++) {
                sq_matvec_rows(tp, Wq, x, x_rot, y_lut, 0, rows, cols, lut);
            }
            double tb1 = sq_time_sec();
            double gops = (2.0 * (double)rows * cols * iters) / ((tb1 - tb0) * 1e9);

            double pct_smaller = 100.0 * (1.0 - (double)(rows * row_b) / (double)q4_bytes);
            bool ok = (wm.cosine_sim >= min_cos[ti] && max_lut_err < 1e-3f && max_dir_err < 1e-3f);
            printf("[%s] %-5s | %.3f bpw (%5.1f%% < Q4) | SNR=%5.2f dB | Cos=%.4f | LUT_err=%.1e | %.1f GOPS (q=%.0fms)\n",
                   ok ? "PASS" : "FAIL", sq_type_name(tp), sq_type_bpw(tp), pct_smaller,
                   wm.snr_db, wm.cosine_sim, max_lut_err, gops, (tq1 - tq0) * 1000.0);
            if (!ok) fails++;

            free(lut);
            free(Wq);
        }
        printf("\n");

        free(W); free(Wrec); free(x); free(x_rot); free(y_ref); free(y_lut); free(y_dir);
    }

    /* 5. Full End-to-End Q4_0 GGUF -> Hessian-Calibrated SQ1_AUTO GGUF -> Inference */
    {
        const char *q4_path = "supraq_selftest_q4.gguf";
        const char *sq_path = "supraq_selftest_sqauto.gguf";

        bool created = create_synthetic_q4_gguf(q4_path);
        if (!created) {
            printf("[FAIL] 5. Failed to create synthetic Q4_0 GGUF\n");
            fails++;
        } else {
            sq_quantize_params_t qp;
            memset(&qp, 0, sizeof(qp));
            qp.preset = SQ_PRESET_SQ1_AUTO;
            qp.n_threads = sq_cpu_count();
            qp.refine_iters = 3;
            qp.target_ratio = 0.30;
            qp.no_calib = false;
            qp.verbose = false;

            bool qok = supraq_quantize_file(q4_path, sq_path, &qp);
            gguf_file_t *g_q4 = gguf_open(q4_path);
            gguf_file_t *g_sq = gguf_open(sq_path);

            double reduction = 0.0;
            if (g_q4 && g_sq) {
                reduction = 100.0 * (1.0 - (double)g_sq->file_size / (double)g_q4->file_size);
            }
            gguf_close(g_q4);
            gguf_close(g_sq);

            /* Load BOTH models in the Supraq LLM Runtime and compare logits! */
            sq_llm_t *m_q4 = sq_llm_load(q4_path, 64, 4);
            sq_llm_t *m_sq = sq_llm_load(sq_path, 64, 4);

            bool inf_ok = false;
            double logit_cos = 0.0;
            if (qok && m_q4 && m_sq) {
                int32_t prompt_ids[5] = { 1, 3, 4, 5, 6 };
                float *l_q4 = NULL;
                float *l_sq = NULL;
                for (int i = 0; i < 5; i++) {
                    l_q4 = sq_llm_forward(m_q4, prompt_ids[i], i);
                    l_sq = sq_llm_forward(m_sq, prompt_ids[i], i);
                }
                sq_quant_metrics_t lm = sq_eval_metrics(l_q4, l_sq, (size_t)m_q4->cfg.vocab_size);
                logit_cos = lm.cosine_sim;

                sq_sampler_cfg_t sc = { 0.0f, 40, 0.9f, 0.05f, 1.1f, 32, 42 };
                bool gen_ok = sq_llm_generate(m_sq, "the stars", 8, true, &sc, false);
                inf_ok = gen_ok && (reduction >= 69.0) && (logit_cos > 0.78);
            }

            sq_llm_free(m_q4);
            sq_llm_free(m_sq);
            remove(q4_path);
            remove(sq_path);

            printf("[%s] 5. End-to-End Q4_0 -> Calibrated SQ1_AUTO (%.2f%% smaller than Q4, logit CosSim=%.4f, inference OK)\n",
                   inf_ok ? "PASS" : "FAIL", reduction, logit_cos);
            if (!inf_ok) fails++;
        }
    }

    printf("\n============================================================\n");
    if (fails == 0) {
        printf("  ALL TESTS PASSED! Supraq is ready to launch.\n");
    } else {
        printf("  %d TEST(S) FAILED.\n", fails);
    }
    printf("============================================================\n\n");
    return fails;
}
