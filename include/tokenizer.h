#ifndef SUPRAQ_TOKENIZER_H
#define SUPRAQ_TOKENIZER_H

#include "gguf.h"
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    SQ_TOK_SPM  = 0, /* SentencePiece BPE (LLaMA 1/2, Mistral, TinyLlama) */
    SQ_TOK_BPE  = 1  /* Byte-level BPE (LLaMA 3, Qwen2, GPT-2, SmolLM) */
} sq_tok_mode_t;

typedef struct {
    char   *key;
    int32_t val;
} sq_str_map_entry_t;

typedef struct {
    sq_str_map_entry_t *entries;
    size_t              cap; /* power of 2 */
} sq_str_map_t;

typedef struct {
    sq_tok_mode_t mode;
    int32_t       vocab_size;
    char        **vocab;       /* owned copies of token strings */
    float        *scores;      /* SPM merge scores (may be NULL for BPE) */
    int32_t       bos_id;
    int32_t       eos_id;
    int32_t       eot_id;      /* secondary stop token (<|eot_id|>, <|im_end|>, etc.) */
    bool          add_bos;
    bool          add_space_prefix;

    sq_str_map_t  tok_to_id;
    sq_str_map_t  merge_rank;  /* "tokA tokB" -> rank (for BPE) */
    int32_t       byte_tokens[256]; /* <0xXX> fallback token IDs for SPM */
} sq_tokenizer_t;

bool sq_tokenizer_load(sq_tokenizer_t *tok, const gguf_file_t *gguf);
void sq_tokenizer_free(sq_tokenizer_t *tok);

/* Encode UTF-8 text into token IDs (returns count written, up to max_tokens) */
int  sq_tokenizer_encode(
    const sq_tokenizer_t *tok,
    const char *text,
    bool add_bos,
    int32_t *out_tokens,
    int max_tokens
);

/* Decode a single token ID into UTF-8 bytes in out_buf (returns byte length) */
size_t sq_tokenizer_decode(
    const sq_tokenizer_t *tok,
    int32_t token_id,
    bool is_first_piece,
    char *out_buf,
    size_t out_cap
);

bool sq_tokenizer_is_stop(const sq_tokenizer_t *tok, int32_t token_id);

#ifdef __cplusplus
}
#endif

#endif /* SUPRAQ_TOKENIZER_H */
