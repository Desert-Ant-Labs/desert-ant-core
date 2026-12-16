// The Ant Kernels' decoder ops on a GPU through Vulkan compute: products per weight format (a one-row form for decode,
// a tiled form for prefill, both with fused epilogues), RMSNorm, RoPE into a context-sized KV cache, causal
// grouped-query attention, the embedding's lookup and greedy choice on the device. A decoder (Title's Granite shape) is
// a thin layer over them: ao_decoder below. Activations are float and every sum is f32, so results agree with a float
// reference rather than match the CPU kernels' int8 bits. Separate from antgpu.h's Voz ops: shares none of Voz's
// pipelines, buffers or code paths. Nothing here exits or aborts: every failure is a code and a message.
#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/// Codes are antgpu.h's AG_* (AG_OK, AG_NO_LOADER, AG_NO_DEVICE, AG_UNSUPPORTED, AG_OUT_OF_MEMORY, AG_COMPILE,
/// AG_DEVICE_LOST, AG_FAILED, AG_NONFINITE), plus:
enum {
    AO_FORMAT = -20,    // a matrix or shape the ops don't take (the message says which)
    AO_CONTEXT = -21,   // a prompt and its reply past the cache's positions
};

typedef struct ao_ctx ao_ctx;
/// Device `index` of ag_devices' list. NULL with *code and err set on failure.
ao_ctx *ao_open(int index, int *code, char *err, int errlen);
void ao_close(ao_ctx *c);
const char *ao_device_name(ao_ctx *c);
/// Bytes of device memory the context holds.
uint64_t ao_allocated(ao_ctx *c);
/// With AO_PROFILE=1: GPU time per op tag since the last call, to stderr.
void ao_profile(ao_ctx *c);

/// Weight formats, as an Ant Kernels file holds them. Each is one repack in ops.c and one decode in
/// a kernels shader.
enum {
    AO_Q8C = 1,   // int8 codes in eight-row panels of eight-byte tiles, an f32 scale a row (.codes, .cscales)
    AO_Q4 = 2,    // four-bit codes in four-row groups of 32-input blocks, an fp16 scale a row and block (.codes, .scales)
    AO_Q4C = 3,   // four-bit codes in Q8C's tiles, 32 bytes a tile, an f32 scale a row (.codes, .cscales)
    AO_Q4B = 4,   // Q4C's codes, an fp16 scale a row and 128 inputs (.codes, .bscales)
};

/// A matrix as the file holds it: rows x cols, its codes and scales (f32 for Q8C and Q4C, fp16 bits for Q4 and Q4B).
typedef struct {
    int format, rows, cols;
    const void *codes, *scales;
} ao_matrix;

/// A decoder of the Granite and Llama shape: pre-norm, RMSNorm, rotate-half RoPE, grouped-query attention, SwiGLU (up
/// holds the gate rows, then the up rows), a tied head. Pointers are read during ao_decoder only.
typedef struct {
    int layers, width, heads, kv_heads, head_dim, ff, vocab;
    float embed_scale, residual, attn_scale, logit_scale, eps, rope_scale;
    const float *inv_freq;           // [head_dim / 2]
    ao_matrix embed;                 // [vocab][width], also the head
    const float *norm;               // the final norm [width]
    const float *const *norm_att;    // [layers][width]
    const float *const *norm_mlp;
    const ao_matrix *qkv, *o, *up, *down;   // [layers] each
    int nstop;
    uint32_t stop[4];
} ao_decoder_desc;

/// m's codes and scales in the GPU's layout (the bytes ao_decoder uploads), for tests: codes rows x cols bytes (Q8C)
/// or half that, scales as many bytes as the file's. AO_FORMAT for a format or shape the ops don't take.
int ao_repack(const ao_matrix *m, void *codes, void *scales);

typedef struct ao_dec ao_dec;
/// Uploads the weights (repacked to the GPU's layouts) and builds the pipelines. `context`: the most positions a prompt
/// and its reply take; the cache, the RoPE table and the buffers are sized for it once here.
ao_dec *ao_decoder(ao_ctx *c, const ao_decoder_desc *d, int context, int *code, char *err, int errlen);
void ao_decoder_free(ao_dec *d);

typedef struct {
    double prefill_ms, decode_ms;   // to the first token; after it
    int prompt_tokens, steps;   // steps: decode submissions
} ao_stats;

/// Greedy decoding after `prompt` (ids below vocab, at least one) on an empty cache: up to max_new tokens into out, a
/// stop token ending it (left out of out). Returns the count, or a negative code: AO_CONTEXT when prompt + max_new
/// passes the context, AG_NONFINITE when a step's logits held NaN or infinity (*bad_step says which). The logits of
/// the last step run stay readable through ao_logits.
int ao_generate(ao_dec *d, const int32_t *prompt, int n, int max_new, int32_t *out, int *stopped, int *bad_step, ao_stats *st);
/// The last step's logits [vocab], times the logits multiplier.
const float *ao_logits(ao_dec *d);
/// Debugging: each activation buffer's finiteness and largest magnitude over the first `rows` rows, to stderr.
void ao_debug(ao_dec *d, int rows);
/// Tokens a decode submission runs (1-64; AO_STEPS overrides): the GPU stops itself at a stop token, so a larger number
/// costs only empty dispatches after one.
void ao_set_steps(ao_dec *d, int steps);

#ifdef __cplusplus
}
#endif
