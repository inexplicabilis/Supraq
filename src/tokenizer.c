#include "tokenizer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

/* ============================================================================
 * Fast FNV-1a Open-Addressing String Hash Map
 * ============================================================================ */

static uint64_t fnv1a_bytes(const char *s, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void str_map_init(sq_str_map_t *m, size_t expected_items) {
    size_t cap = 64;
    while (cap < expected_items * 2 + 16) cap <<= 1;
    m->cap = cap;
    m->entries = (sq_str_map_entry_t *)calloc(cap, sizeof(sq_str_map_entry_t));
}

static void str_map_free(sq_str_map_t *m, bool free_keys) {
    if (!m->entries) return;
    if (free_keys) {
        for (size_t i = 0; i < m->cap; i++) free(m->entries[i].key);
    }
    free(m->entries);
    m->entries = NULL;
    m->cap = 0;
}

static void str_map_put(sq_str_map_t *m, char *key, int32_t val) {
    if (!m->entries || !key) return;
    size_t len = strlen(key);
    size_t mask = m->cap - 1;
    size_t idx = (size_t)fnv1a_bytes(key, len) & mask;
    while (m->entries[idx].key != NULL) {
        if (strcmp(m->entries[idx].key, key) == 0) {
            m->entries[idx].val = val;
            return;
        }
        idx = (idx + 1) & mask;
    }
    m->entries[idx].key = key;
    m->entries[idx].val = val;
}

static int32_t str_map_get_n(const sq_str_map_t *m, const char *s, size_t len) {
    if (!m->entries || m->cap == 0) return -1;
    size_t mask = m->cap - 1;
    size_t idx = (size_t)fnv1a_bytes(s, len) & mask;
    while (m->entries[idx].key != NULL) {
        const char *k = m->entries[idx].key;
        if (strncmp(k, s, len) == 0 && k[len] == '\0') {
            return m->entries[idx].val;
        }
        idx = (idx + 1) & mask;
    }
    return -1;
}

static int32_t str_map_get(const sq_str_map_t *m, const char *s) {
    return str_map_get_n(m, s, strlen(s));
}

/* ============================================================================
 * GPT-2 Byte <-> Unicode Table (for Llama-3 / Qwen2 / GPT-2 BPE)
 * ============================================================================ */

static char   g_byte_to_utf8[256][4];
static uint8_t g_byte_to_utf8_len[256];
static int16_t g_cp_to_byte[512];
static int    g_gpt2_init = 0;

static void init_gpt2_byte_tables(void) {
    if (g_gpt2_init) return;
    for (int i = 0; i < 512; i++) g_cp_to_byte[i] = -1;

    int next_cp = 256;
    for (int b = 0; b < 256; b++) {
        int printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        int cp = printable ? b : next_cp++;
        if (cp < 512) g_cp_to_byte[cp] = (int16_t)b;

        if (cp < 0x80) {
            g_byte_to_utf8[b][0] = (char)cp;
            g_byte_to_utf8[b][1] = '\0';
            g_byte_to_utf8_len[b] = 1;
        } else {
            g_byte_to_utf8[b][0] = (char)(0xC0 | (cp >> 6));
            g_byte_to_utf8[b][1] = (char)(0x80 | (cp & 0x3F));
            g_byte_to_utf8[b][2] = '\0';
            g_byte_to_utf8_len[b] = 2;
        }
    }
    g_gpt2_init = 1;
}

static int utf8_char_len(uint8_t c) {
    if ((c & 0x80) == 0) return 1;
    if ((c & 0xE0) == 0xC0) return 2;
    if ((c & 0xF0) == 0xE0) return 3;
    if ((c & 0xF8) == 0xF0) return 4;
    return 1;
}

/* ============================================================================
 * Tokenizer Loader
 * ============================================================================ */

bool sq_tokenizer_load(sq_tokenizer_t *tok, const gguf_file_t *gguf) {
    memset(tok, 0, sizeof(*tok));
    init_gpt2_byte_tables();

    const gguf_kv_t *kv_tokens = gguf_find_kv(gguf, "tokenizer.ggml.tokens");
    if (!kv_tokens || kv_tokens->val.type != GGUF_TYPE_ARRAY ||
        kv_tokens->val.arr.elem_type != GGUF_TYPE_STRING || kv_tokens->val.arr.len == 0) {
        return false;
    }

    const char *model_type = gguf_get_str(gguf, "tokenizer.ggml.model", "llama");
    tok->mode = (strcmp(model_type, "gpt2") == 0) ? SQ_TOK_BPE : SQ_TOK_SPM;

    tok->vocab_size = (int32_t)kv_tokens->val.arr.len;
    tok->vocab = (char **)calloc((size_t)tok->vocab_size, sizeof(char *));
    char *const *src_tokens = (char *const *)kv_tokens->val.arr.data;

    str_map_init(&tok->tok_to_id, (size_t)tok->vocab_size);
    for (int i = 0; i < 256; i++) tok->byte_tokens[i] = -1;

    for (int32_t i = 0; i < tok->vocab_size; i++) {
        const char *s = src_tokens[i] ? src_tokens[i] : "";
        size_t len = strlen(s);
        tok->vocab[i] = (char *)malloc(len + 1);
        memcpy(tok->vocab[i], s, len + 1);
        str_map_put(&tok->tok_to_id, tok->vocab[i], i);

        /* Detect SentencePiece byte fallback tokens <0xXX> */
        if (len == 6 && s[0] == '<' && s[1] == '0' && s[2] == 'x' && s[5] == '>') {
            unsigned int byte_val = 0;
            if (sscanf(s + 3, "%02X", &byte_val) == 1 && byte_val < 256) {
                tok->byte_tokens[byte_val] = i;
            }
        }
    }

    /* Load SentencePiece scores if present */
    const gguf_kv_t *kv_scores = gguf_find_kv(gguf, "tokenizer.ggml.scores");
    if (kv_scores && kv_scores->val.type == GGUF_TYPE_ARRAY &&
        kv_scores->val.arr.elem_type == GGUF_TYPE_FLOAT32 &&
        kv_scores->val.arr.len >= (uint64_t)tok->vocab_size) {
        tok->scores = (float *)malloc((size_t)tok->vocab_size * sizeof(float));
        memcpy(tok->scores, kv_scores->val.arr.data, (size_t)tok->vocab_size * sizeof(float));
    }

    /* Load BPE merges if present */
    const gguf_kv_t *kv_merges = gguf_find_kv(gguf, "tokenizer.ggml.merges");
    if (kv_merges && kv_merges->val.type == GGUF_TYPE_ARRAY &&
        kv_merges->val.arr.elem_type == GGUF_TYPE_STRING &&
        kv_merges->val.arr.len > 0) {
        uint64_t nm = kv_merges->val.arr.len;
        char *const *merges = (char *const *)kv_merges->val.arr.data;
        str_map_init(&tok->merge_rank, (size_t)nm);
        for (uint64_t i = 0; i < nm; i++) {
            const char *ms = merges[i] ? merges[i] : "";
            size_t mlen = strlen(ms);
            char *cp = (char *)malloc(mlen + 1);
            memcpy(cp, ms, mlen + 1);
            str_map_put(&tok->merge_rank, cp, (int32_t)i);
        }
    }

    tok->bos_id = (int32_t)gguf_get_i64(gguf, "tokenizer.ggml.bos_token_id", 1);
    tok->eos_id = (int32_t)gguf_get_i64(gguf, "tokenizer.ggml.eos_token_id", 2);
    tok->add_bos = gguf_get_bool(gguf, "tokenizer.ggml.add_bos_token", tok->mode == SQ_TOK_SPM);
    tok->add_space_prefix = gguf_get_bool(gguf, "tokenizer.ggml.add_space_prefix", tok->mode == SQ_TOK_SPM);

    /* Detect common end-of-turn special tokens */
    tok->eot_id = -1;
    static const char *eot_names[] = { "<|eot_id|>", "<|im_end|>", "<|end|>", "<end_of_turn>", "</s>" };
    for (size_t i = 0; i < sizeof(eot_names) / sizeof(eot_names[0]); i++) {
        int32_t id = str_map_get(&tok->tok_to_id, eot_names[i]);
        if (id >= 0 && id != tok->eos_id) {
            tok->eot_id = id;
            break;
        }
    }

    return true;
}

void sq_tokenizer_free(sq_tokenizer_t *tok) {
    if (!tok) return;
    str_map_free(&tok->tok_to_id, false);
    str_map_free(&tok->merge_rank, true);
    if (tok->vocab) {
        for (int32_t i = 0; i < tok->vocab_size; i++) free(tok->vocab[i]);
        free(tok->vocab);
    }
    free(tok->scores);
    memset(tok, 0, sizeof(*tok));
}

bool sq_tokenizer_is_stop(const sq_tokenizer_t *tok, int32_t token_id) {
    if (token_id < 0) return true;
    if (token_id == tok->eos_id) return true;
    if (tok->eot_id >= 0 && token_id == tok->eot_id) return true;
    return false;
}

/* ============================================================================
 * Encoding (SentencePiece + GPT-2 Byte-BPE)
 * ============================================================================ */

static int encode_spm(const sq_tokenizer_t *tok, const char *text, int32_t *out, int max_out) {
    static const char SPIECE[4] = "\xE2\x96\x81"; /* U+2581 */
    size_t tlen = strlen(text);

    /* Replace spaces with U+2581 and optionally prepend leading U+2581 */
    size_t buf_cap = tlen * 3 + 8;
    char *norm = (char *)malloc(buf_cap);
    if (!norm) return 0;
    size_t npos = 0;
    if (tok->add_space_prefix && tlen > 0 && text[0] != ' ') {
        memcpy(norm + npos, SPIECE, 3);
        npos += 3;
    }
    for (size_t i = 0; i < tlen; i++) {
        if (text[i] == ' ') {
            memcpy(norm + npos, SPIECE, 3);
            npos += 3;
        } else {
            norm[npos++] = text[i];
        }
    }
    norm[npos] = '\0';

    /* Initial segmentation into UTF-8 characters / byte fallback tokens */
    int n_tok = 0;
    size_t i = 0;
    while (i < npos && n_tok < max_out) {
        int clen = utf8_char_len((uint8_t)norm[i]);
        if (i + (size_t)clen > npos) clen = (int)(npos - i);
        int32_t id = str_map_get_n(&tok->tok_to_id, norm + i, (size_t)clen);
        if (id >= 0) {
            out[n_tok++] = id;
        } else {
            for (int b = 0; b < clen && n_tok < max_out; b++) {
                uint8_t bv = (uint8_t)norm[i + b];
                int32_t bid = tok->byte_tokens[bv];
                if (bid >= 0) out[n_tok++] = bid;
            }
        }
        i += (size_t)clen;
    }
    free(norm);

    /* Iteratively merge highest-scoring adjacent pair */
    char pair_buf[512];
    while (n_tok >= 2) {
        float best_score = -1e30f;
        int32_t best_id = -1;
        int best_idx = -1;

        for (int k = 0; k < n_tok - 1; k++) {
            const char *a = tok->vocab[out[k]];
            const char *b = tok->vocab[out[k + 1]];
            size_t la = strlen(a), lb = strlen(b);
            if (la + lb >= sizeof(pair_buf)) continue;
            memcpy(pair_buf, a, la);
            memcpy(pair_buf + la, b, lb + 1);
            int32_t mid = str_map_get_n(&tok->tok_to_id, pair_buf, la + lb);
            if (mid >= 0) {
                float sc = tok->scores ? tok->scores[mid] : -(float)mid;
                if (sc > best_score) {
                    best_score = sc;
                    best_id = mid;
                    best_idx = k;
                }
            }
        }
        if (best_idx < 0) break;
        out[best_idx] = best_id;
        memmove(out + best_idx + 1, out + best_idx + 2, (size_t)(n_tok - best_idx - 2) * sizeof(int32_t));
        n_tok--;
    }
    return n_tok;
}

static int encode_bpe_chunk(const sq_tokenizer_t *tok, const char *text, size_t tlen, int32_t *out, int max_out) {
    if (tlen == 0 || max_out <= 0) return 0;

    /* Map each raw byte in this pre-tokenized chunk to its GPT-2 unicode symbol token */
    int n_tok = 0;
    for (size_t i = 0; i < tlen && n_tok < max_out; i++) {
        uint8_t b = (uint8_t)text[i];
        int32_t id = str_map_get_n(&tok->tok_to_id, g_byte_to_utf8[b], g_byte_to_utf8_len[b]);
        if (id >= 0) out[n_tok++] = id;
    }

    /* Merge pairs in lowest-rank order using merge_rank table */
    char key_buf[512];
    char cat_buf[512];
    while (n_tok >= 2) {
        int32_t best_rank = 0x7FFFFFFF;
        int32_t best_id = -1;
        int best_idx = -1;

        for (int k = 0; k < n_tok - 1; k++) {
            const char *a = tok->vocab[out[k]];
            const char *b = tok->vocab[out[k + 1]];
            size_t la = strlen(a), lb = strlen(b);
            if (la + lb + 2 >= sizeof(key_buf)) continue;

            memcpy(key_buf, a, la);
            key_buf[la] = ' ';
            memcpy(key_buf + la + 1, b, lb + 1);

            int32_t rank = str_map_get_n(&tok->merge_rank, key_buf, la + lb + 1);
            if (rank >= 0 && rank < best_rank) {
                memcpy(cat_buf, a, la);
                memcpy(cat_buf + la, b, lb + 1);
                int32_t mid = str_map_get_n(&tok->tok_to_id, cat_buf, la + lb);
                if (mid >= 0) {
                    best_rank = rank;
                    best_id = mid;
                    best_idx = k;
                }
            }
        }
        if (best_idx < 0) break;
        out[best_idx] = best_id;
        memmove(out + best_idx + 1, out + best_idx + 2, (size_t)(n_tok - best_idx - 2) * sizeof(int32_t));
        n_tok--;
    }
    return n_tok;
}

static inline bool is_ascii_alpha(uint8_t c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c >= 0x80;
}

static inline bool is_ascii_digit(uint8_t c) {
    return (c >= '0' && c <= '9');
}

/* GPT-2 / Llama-3 / Qwen2 / Klyce Byte-Level BPE with special-token & word-boundary pre-tokenization */
static int encode_bpe(const sq_tokenizer_t *tok, const char *text, int32_t *out, int max_out) {
    size_t tlen = strlen(text);
    if (tlen == 0) return 0;

    int total = 0;
    size_t i = 0;
    while (i < tlen && total < max_out) {
        /* 1. Atomic special tokens like <|im_start|>, <|im_end|>, <|eot_id|>, <s>, </s> */
        if (text[i] == '<') {
            const char *gt = strchr(text + i, '>');
            if (gt && (size_t)(gt - (text + i)) < 32) {
                size_t slen = (size_t)(gt - (text + i) + 1);
                int32_t sid = str_map_get_n(&tok->tok_to_id, text + i, slen);
                if (sid >= 0) {
                    out[total++] = sid;
                    i += slen;
                    continue;
                }
            }
        }

        /* 2. GPT-2/Llama-3 pre-tokenization chunking:
         *    - Newlines are their own chunk
         *    - Optional single leading space attaches to the following word/digits/punct
         *    - Words (letters), numbers (up to 3 digits), punctuation stay separated so merges
         *      never cross word boundaries! */
        size_t start = i;
        uint8_t c = (uint8_t)text[i];
        if (c == '\r' || c == '\n') {
            i++;
            if (c == '\r' && i < tlen && text[i] == '\n') i++;
        } else if (c == ' ') {
            if (i + 1 < tlen && is_ascii_alpha((uint8_t)text[i + 1])) {
                i++;
                while (i < tlen && is_ascii_alpha((uint8_t)text[i])) i++;
            } else if (i + 1 < tlen && is_ascii_digit((uint8_t)text[i + 1])) {
                i++;
                int d = 0;
                while (i < tlen && is_ascii_digit((uint8_t)text[i]) && d < 3) { i++; d++; }
            } else if (i + 1 < tlen && text[i + 1] != ' ' && text[i + 1] != '\n' && text[i + 1] != '\r' && text[i + 1] != '<') {
                i += 2;
            } else {
                while (i < tlen && text[i] == ' ') i++;
            }
        } else if (is_ascii_alpha(c)) {
            while (i < tlen && is_ascii_alpha((uint8_t)text[i])) i++;
        } else if (is_ascii_digit(c)) {
            int d = 0;
            while (i < tlen && is_ascii_digit((uint8_t)text[i]) && d < 3) { i++; d++; }
        } else {
            i++;
        }

        total += encode_bpe_chunk(tok, text + start, i - start, out + total, max_out - total);
    }
    return total;
}

int sq_tokenizer_encode(
    const sq_tokenizer_t *tok,
    const char *text,
    bool add_bos,
    int32_t *out_tokens,
    int max_tokens
) {
    if (!tok || !out_tokens || max_tokens <= 0) return 0;
    int pos = 0;
    if (add_bos && tok->bos_id >= 0 && tok->bos_id < tok->vocab_size && pos < max_tokens) {
        out_tokens[pos++] = tok->bos_id;
    }
    if (!text || text[0] == '\0') return pos;

    int added = (tok->mode == SQ_TOK_BPE)
        ? encode_bpe(tok, text, out_tokens + pos, max_tokens - pos)
        : encode_spm(tok, text, out_tokens + pos, max_tokens - pos);
    return pos + added;
}

/* ============================================================================
 * Decoding (SentencePiece + GPT-2 Byte-BPE)
 * ============================================================================ */

size_t sq_tokenizer_decode(
    const sq_tokenizer_t *tok,
    int32_t token_id,
    bool is_first_piece,
    char *out_buf,
    size_t out_cap
) {
    if (!tok || !out_buf || out_cap == 0) return 0;
    out_buf[0] = '\0';
    if (token_id < 0 || token_id >= tok->vocab_size) return 0;

    const char *piece = tok->vocab[token_id];
    size_t plen = strlen(piece);

    if (tok->mode == SQ_TOK_SPM) {
        /* Byte fallback token <0xXX> */
        if (plen == 6 && piece[0] == '<' && piece[1] == '0' && piece[2] == 'x' && piece[5] == '>') {
            unsigned int bv = 0;
            if (sscanf(piece + 3, "%02X", &bv) == 1) {
                if (out_cap >= 2) {
                    out_buf[0] = (char)bv;
                    out_buf[1] = '\0';
                    return 1;
                }
                return 0;
            }
        }
        /* Replace U+2581 (0xE2 0x96 0x81) with ASCII space */
        size_t o = 0;
        for (size_t i = 0; i < plen && o + 1 < out_cap; ) {
            if (i + 2 < plen &&
                (uint8_t)piece[i] == 0xE2 &&
                (uint8_t)piece[i + 1] == 0x96 &&
                (uint8_t)piece[i + 2] == 0x81) {
                if (!(is_first_piece && o == 0)) {
                    out_buf[o++] = ' ';
                }
                i += 3;
            } else {
                out_buf[o++] = piece[i++];
            }
        }
        out_buf[o] = '\0';
        return o;
    } else {
        /* GPT-2 byte-level unicode -> raw UTF-8 bytes */
        size_t o = 0;
        for (size_t i = 0; i < plen && o + 1 < out_cap; ) {
            uint8_t c0 = (uint8_t)piece[i];
            int cp = -1;
            int clen = 1;
            if ((c0 & 0x80) == 0) {
                cp = c0;
                clen = 1;
            } else if ((c0 & 0xE0) == 0xC0 && i + 1 < plen) {
                cp = ((c0 & 0x1F) << 6) | ((uint8_t)piece[i + 1] & 0x3F);
                clen = 2;
            }
            if (cp >= 0 && cp < 512 && g_cp_to_byte[cp] >= 0) {
                out_buf[o++] = (char)g_cp_to_byte[cp];
                i += (size_t)clen;
            } else {
                out_buf[o++] = piece[i++];
            }
        }
        out_buf[o] = '\0';
        return o;
    }
}
