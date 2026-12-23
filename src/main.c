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
#endif

extern int supraq_run_selftest(void);

static void print_banner(void) {
    printf("Supraq v%s — Extreme Sub-1.5-Bit GGUF Quantizer & Inference Engine\n", SUPRAQ_VERSION);
}

static void print_usage(void) {
    print_banner();
    printf("\nUsage:\n");
    printf("  supraq quantize <input.gguf> <output.sq.gguf> [options]\n");
    printf("  supraq run      <model.gguf>  -p \"<prompt>\" [options]\n");
    printf("  supraq chat     <model.gguf>  [options]\n");
    printf("  supraq inspect  <model.gguf>\n");
    printf("  supraq bench    <model.gguf>  [--ref <orig.gguf>] [--tokens N] [--threads N]\n");
    printf("  supraq selftest\n\n");
    printf("Quantize Options:\n");
    printf("  -t, --type <preset>     sq1_auto (smart mixed-SQ hitting >=70%% < Q4) [default]\n");
    printf("                          sq1_s    (1.313 bpw, 4D VQ 16+sign, ~74%% < Q4_K_M)\n");
    printf("                          sq1_m    (1.438 bpw, 8D Beam-4 RVQ, ~71%% < Q4_K_M)\n");
    printf("                          sq1_l    (1.563 bpw, 4D VQ 32+sign, ~69%% < Q4_K_M, >0.90 cos!)\n");
    printf("                          sq1_xl   (1.813 bpw, 4D VQ 64+sign, ~64%% < Q4_K_M, 0.93 cos!)\n");
    printf("                          sq2_s    (2.063 bpw, 2-bit Lloyd-Max, ~58%% < Q4_K_M)\n");
    printf("                          sq3_s    (3.063 bpw, 3-bit Lloyd-Max, ~39%% < Q4_K_M)\n");
    printf("  --calib <file.txt>      Custom text file for Hessian activation calibration\n");
    printf("  --no-calib              Skip built-in Hessian activation calibration pass\n");
    printf("  --threads <N>           Worker threads (default: all CPU cores)\n");
    printf("  --refine <N>            Coordinate-descent refinement passes (default: 3)\n");
    printf("  --target-ratio <F>      Target ratio vs Q4 for sq1_auto (default: 0.30 = 70%% smaller)\n");
    printf("  --strict                Force every 2D tensor to exact base SQ type\n\n");
    printf("Run / Chat Options:\n");
    printf("  -p, --prompt <text>     Input prompt for 'run'\n");
    printf("  -n, --n-predict <N>     Max new tokens to generate (default: 128)\n");
    printf("  --temp <F>              Sampling temperature, 0=greedy (default: 0.7)\n");
    printf("  --top-k <N>             Top-K cutoff (default: 40)\n");
    printf("  --top-p <F>             Top-P nucleus cutoff (default: 0.9)\n");
    printf("  --min-p <F>             Min-P cutoff (default: 0.05)\n");
    printf("  --repeat-penalty <F>    Repetition penalty (default: 1.1)\n");
    printf("  --ctx <N>               Context length (default: model max, capped at 2048)\n");
    printf("  --threads <N>           Inference threads (default: all CPU cores)\n");
    printf("  --seed <N>              PRNG seed (default: 42)\n");
    printf("  --no-bos                Do not prepend BOS token\n\n");
}

static bool parse_preset(const char *s, sq_preset_t *out) {
    if (strcmp(s, "sq1_s") == 0 || strcmp(s, "SQ1_S") == 0)       { *out = SQ_PRESET_SQ1_S;    return true; }
    if (strcmp(s, "sq1_m") == 0 || strcmp(s, "SQ1_M") == 0)       { *out = SQ_PRESET_SQ1_M;    return true; }
    if (strcmp(s, "sq1_l") == 0 || strcmp(s, "SQ1_L") == 0)       { *out = SQ_PRESET_SQ1_L;    return true; }
    if (strcmp(s, "sq1_xl") == 0 || strcmp(s, "SQ1_XL") == 0)     { *out = SQ_PRESET_SQ1_XL;   return true; }
    if (strcmp(s, "sq2_s") == 0 || strcmp(s, "SQ2_S") == 0)       { *out = SQ_PRESET_SQ2_S;    return true; }
    if (strcmp(s, "sq3_s") == 0 || strcmp(s, "SQ3_S") == 0)       { *out = SQ_PRESET_SQ3_S;    return true; }
    if (strcmp(s, "sq1_auto") == 0 || strcmp(s, "SQ1_AUTO") == 0) { *out = SQ_PRESET_SQ1_AUTO; return true; }
    return false;
}

static int cmd_quantize(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: supraq quantize <input.gguf> <output.sq.gguf> [options]\n");
        return 1;
    }
    const char *in_path  = argv[2];
    const char *out_path = argv[3];

    sq_quantize_params_t p;
    memset(&p, 0, sizeof(p));
    p.preset        = SQ_PRESET_SQ1_AUTO;
    p.n_threads     = sq_cpu_count();
    p.refine_iters  = 3;
    p.strict_all_sq = false;
    p.target_ratio  = 0.30;
    p.no_calib      = false;
    p.calib_path    = NULL;
    p.verbose       = true;

    for (int i = 4; i < argc; i++) {
        if ((strcmp(argv[i], "-t") == 0 || strcmp(argv[i], "--type") == 0) && i + 1 < argc) {
            if (!parse_preset(argv[++i], &p.preset)) {
                fprintf(stderr, "Unknown preset '%s'. Use sq1_auto, sq1_s, sq1_m, sq1_l, sq2_s, or sq3_s.\n", argv[i]);
                return 1;
            }
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            p.n_threads = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--refine") == 0 && i + 1 < argc) {
            p.refine_iters = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--target-ratio") == 0 && i + 1 < argc) {
            p.target_ratio = atof(argv[++i]);
        } else if (strcmp(argv[i], "--calib") == 0 && i + 1 < argc) {
            p.calib_path = argv[++i];
        } else if (strcmp(argv[i], "--no-calib") == 0) {
            p.no_calib = true;
        } else if (strcmp(argv[i], "--strict") == 0) {
            p.strict_all_sq = true;
        } else if (strcmp(argv[i], "-q") == 0 || strcmp(argv[i], "--quiet") == 0) {
            p.verbose = false;
        } else {
            fprintf(stderr, "Unknown option: %s\n", argv[i]);
            return 1;
        }
    }

    return supraq_quantize_file(in_path, out_path, &p) ? 0 : 1;
}

static int cmd_run_or_chat(int argc, char **argv, bool is_chat) {
    if (argc < 3) {
        fprintf(stderr, "Usage: supraq %s <model.gguf> [options]\n", is_chat ? "chat" : "run");
        return 1;
    }
    const char *model_path = argv[2];
    const char *prompt = "Once upon a time";
    int max_tokens = is_chat ? 256 : 128;
    int ctx_len = 0;
    int n_threads = sq_cpu_count();
    bool no_bos = false;

    sq_sampler_cfg_t sc;
    sc.temperature    = 0.7f;
    sc.top_k          = 40;
    sc.top_p          = 0.9f;
    sc.min_p          = 0.05f;
    sc.repeat_penalty = 1.1f;
    sc.repeat_last_n  = 64;
    sc.seed           = 42;

    for (int i = 3; i < argc; i++) {
        if ((strcmp(argv[i], "-p") == 0 || strcmp(argv[i], "--prompt") == 0) && i + 1 < argc) {
            prompt = argv[++i];
        } else if ((strcmp(argv[i], "-n") == 0 || strcmp(argv[i], "--n-predict") == 0) && i + 1 < argc) {
            max_tokens = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) {
            sc.temperature = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) {
            sc.top_k = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) {
            sc.top_p = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--min-p") == 0 && i + 1 < argc) {
            sc.min_p = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--repeat-penalty") == 0 && i + 1 < argc) {
            sc.repeat_penalty = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) {
            ctx_len = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            n_threads = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            sc.seed = (uint64_t)strtoull(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--no-bos") == 0) {
            no_bos = true;
        } else {
            fprintf(stderr, "Unknown option: %s\n", argv[i]);
            return 1;
        }
    }

    double t0 = sq_time_sec();
    sq_llm_t *m = sq_llm_load(model_path, ctx_len, n_threads);
    if (!m) return 1;
    double load_sec = sq_time_sec() - t0;

    printf("[Supraq] Loaded '%s' (%s, %dL, d=%d, h=%d, kv=%d, vocab=%d) in %.2f s (%.2f MB)\n",
           m->cfg.model_name, m->cfg.arch, m->cfg.n_layers, m->cfg.dim,
           m->cfg.n_heads, m->cfg.n_kv_heads, m->cfg.vocab_size, load_sec,
           (double)m->gguf->file_size / (1024.0 * 1024.0));

    bool ok;
    if (is_chat) {
        ok = sq_llm_chat(m, max_tokens, &sc);
    } else {
        bool add_bos = no_bos ? false : m->tok.add_bos;
        ok = sq_llm_generate(m, prompt, max_tokens, add_bos, &sc, true);
    }

    sq_llm_free(m);
    return ok ? 0 : 1;
}

static int cmd_inspect(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: supraq inspect <model.gguf>\n");
        return 1;
    }
    gguf_file_t *g = gguf_open(argv[2]);
    if (!g) {
        fprintf(stderr, "[Supraq] Error: cannot open '%s'\n", argv[2]);
        return 1;
    }

    const char *arch = gguf_get_str(g, "general.architecture", "unknown");
    const char *name = gguf_get_str(g, "general.name", "unnamed");
    const char *sq_ver = gguf_get_str(g, "supraq.version", NULL);
    const char *sq_qt  = gguf_get_str(g, "supraq.quant_type", NULL);

    printf("\n=== GGUF Inspection: %s ===\n", argv[2]);
    printf("GGUF Version : v%u | Alignment: %llu | KVs: %llu | Tensors: %llu\n",
           g->version, (unsigned long long)g->alignment,
           (unsigned long long)g->n_kv, (unsigned long long)g->n_tensors);
    printf("File Size    : %.2f MB (%llu bytes)\n",
           (double)g->file_size / (1024.0 * 1024.0), (unsigned long long)g->file_size);
    printf("Architecture : %s | Name: %s\n", arch, name);
    if (sq_ver) {
        printf("Supraq Format: v%s (preset=%s, FWHT=%llu)\n",
               sq_ver, sq_qt ? sq_qt : "?",
               (unsigned long long)gguf_get_u64(g, "supraq.hadamard_block", 64));
    }

    uint64_t total_elems = 0;
    uint64_t total_bytes = 0;
    uint64_t q4_est_bytes = 0;
    uint64_t type_counts[128];
    uint64_t type_bytes[128];
    memset(type_counts, 0, sizeof(type_counts));
    memset(type_bytes, 0, sizeof(type_bytes));

    printf("\n%-38s | %-18s | %-8s | %10s\n", "Tensor Name", "Dimensions", "Type", "Size (KB)");
    printf("---------------------------------------+--------------------+----------+-----------\n");
    for (uint64_t i = 0; i < g->n_tensors; i++) {
        const gguf_tensor_t *t = &g->tensors[i];
        total_elems += t->n_elements;
        total_bytes += t->n_bytes;
        if (t->n_dims >= 2) q4_est_bytes += sq_tensor_nbytes(GGML_TYPE_Q4_0, (size_t)t->n_elements);
        else                q4_est_bytes += t->n_bytes;

        if ((unsigned)t->type < 128) {
            type_counts[t->type]++;
            type_bytes[t->type] += t->n_bytes;
        }
        if (i < 24 || i + 4 >= g->n_tensors) {
            char dims[32];
            if (t->n_dims == 1) snprintf(dims, sizeof(dims), "[%llu]", (unsigned long long)t->ne[0]);
            else snprintf(dims, sizeof(dims), "[%llu x %llu]", (unsigned long long)t->ne[0], (unsigned long long)t->ne[1]);
            printf("%-38.38s | %-18s | %-8s | %10.2f\n",
                   t->name, dims, sq_type_name(t->type), (double)t->n_bytes / 1024.0);
        } else if (i == 24) {
            printf("  ... (%llu more tensors omitted) ...\n", (unsigned long long)(g->n_tensors - 28));
        }
    }

    printf("\nQuantization Breakdown:\n");
    for (int tp = 0; tp < 128; tp++) {
        if (type_counts[tp] > 0) {
            printf("  %-8s : %4llu tensors | %8.2f MB (%.3f bpw)\n",
                   sq_type_name((sq_ggml_type)tp),
                   (unsigned long long)type_counts[tp],
                   (double)type_bytes[tp] / (1024.0 * 1024.0),
                   sq_type_bpw((sq_ggml_type)tp));
        }
    }

    double avg_bpw = (total_elems > 0) ? ((double)total_bytes * 8.0 / (double)total_elems) : 0.0;
    double vs_q4 = (q4_est_bytes > 0) ? (100.0 * (1.0 - (double)total_bytes / (double)q4_est_bytes)) : 0.0;
    printf("\nTotal Params : %.2f M | Avg BPW: %.3f | Tensor Size vs Q4_0: %+.2f%%\n\n",
           (double)total_elems / 1e6, avg_bpw, -vs_q4);

    gguf_close(g);
    return 0;
}

static int cmd_bench(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: supraq bench <model.gguf> [--ref <orig.gguf>] [--tokens N] [--threads N]\n");
        return 1;
    }
    const char *model_path = argv[2];
    const char *ref_path = NULL;
    int n_tokens = 32;
    int n_threads = sq_cpu_count();

    for (int i = 3; i < argc; i++) {
        if (strcmp(argv[i], "--ref") == 0 && i + 1 < argc) ref_path = argv[++i];
        else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) n_tokens = atoi(argv[++i]);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) n_threads = atoi(argv[++i]);
    }

    sq_llm_t *m = sq_llm_load(model_path, n_tokens + 16, n_threads);
    if (!m) return 1;

    printf("\n=== Supraq Benchmark ===\n");
    printf("Model   : %s (%.2f MB, threads=%d)\n",
           model_path, (double)m->gguf->file_size / (1024.0 * 1024.0), n_threads);

    /* Warmup */
    sq_llm_forward(m, (m->tok.bos_id >= 0) ? m->tok.bos_id : 1, 0);
    sq_llm_reset_kv(m);

    double t0 = sq_time_sec();
    int32_t tok = (m->tok.bos_id >= 0) ? m->tok.bos_id : 1;
    sq_sampler_cfg_t greedy = { 0.0f, 0, 1.0f, 0.0f, 1.0f, 0, 1 };
    for (int i = 0; i < n_tokens; i++) {
        float *logits = sq_llm_forward(m, tok, i);
        tok = sq_sample_token(logits, m->cfg.vocab_size, NULL, 0, &greedy);
    }
    double dt = sq_time_sec() - t0;
    double tps = (dt > 1e-6) ? ((double)n_tokens / dt) : 0.0;
    double bw_gbs = ((double)m->gguf->file_size * (double)n_tokens) / (dt * 1e9);
    printf("Speed   : %d tokens in %.3f s -> %.2f tok/s (effective %.2f GB/s)\n",
           n_tokens, dt, tps, bw_gbs);

    if (ref_path) {
        sq_llm_t *ref = sq_llm_load(ref_path, 64, n_threads);
        if (ref) {
            sq_llm_reset_kv(m);
            sq_llm_reset_kv(ref);
            int cmp_toks = (n_tokens < 16) ? n_tokens : 16;
            double sum_cos = 0.0;
            int top1_match = 0;
            int32_t t_in = (ref->tok.bos_id >= 0) ? ref->tok.bos_id : 1;
            for (int i = 0; i < cmp_toks; i++) {
                float *lr = sq_llm_forward(ref, t_in, i);
                float *ls = sq_llm_forward(m,   t_in, i);
                sq_quant_metrics_t lm = sq_eval_metrics(lr, ls, (size_t)ref->cfg.vocab_size);
                sum_cos += lm.cosine_sim;
                int32_t br = sq_sample_token(lr, ref->cfg.vocab_size, NULL, 0, &greedy);
                int32_t bs = sq_sample_token(ls, m->cfg.vocab_size, NULL, 0, &greedy);
                if (br == bs) top1_match++;
                t_in = br;
            }
            double red = 100.0 * (1.0 - (double)m->gguf->file_size / (double)ref->gguf->file_size);
            printf("Compare : vs %s (%.2f MB) -> %.2f%% smaller | Avg Logit CosSim=%.4f | Top-1 Match=%d/%d\n",
                   ref_path, (double)ref->gguf->file_size / (1024.0 * 1024.0),
                   red, sum_cos / cmp_toks, top1_match, cmp_toks);
            sq_llm_free(ref);
        }
    }
    printf("\n");
    sq_llm_free(m);
    return 0;
}

int main(int argc, char **argv) {
#if defined(_WIN32)
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif
    sq_math_init();

    if (argc < 2) {
        print_usage();
        return 0;
    }

    const char *cmd = argv[1];
    if (strcmp(cmd, "quantize") == 0 || strcmp(cmd, "q") == 0) {
        return cmd_quantize(argc, argv);
    } else if (strcmp(cmd, "run") == 0) {
        return cmd_run_or_chat(argc, argv, false);
    } else if (strcmp(cmd, "chat") == 0) {
        return cmd_run_or_chat(argc, argv, true);
    } else if (strcmp(cmd, "inspect") == 0 || strcmp(cmd, "info") == 0) {
        return cmd_inspect(argc, argv);
    } else if (strcmp(cmd, "bench") == 0) {
        return cmd_bench(argc, argv);
    } else if (strcmp(cmd, "selftest") == 0 || strcmp(cmd, "test") == 0) {
        return supraq_run_selftest();
    } else if (strcmp(cmd, "-h") == 0 || strcmp(cmd, "--help") == 0 || strcmp(cmd, "help") == 0) {
        print_usage();
        return 0;
    } else {
        fprintf(stderr, "Unknown command: '%s'\n\n", cmd);
        print_usage();
        return 1;
    }
}
