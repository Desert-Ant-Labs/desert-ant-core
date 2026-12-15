#pragma once
#include <stddef.h>
#include <stdint.h>

// The audiocnn family (Align): a 2D convolution stack over [mels][frames], each layer SiLU and a max pool over mels,
// the mean over the mels left, a lexical vector from byte and language tables and a one-hot kind, then a 1D
// convolution head over [audio; lexical; position] to one logit per frame. f32 throughout; every output adds its
// products in one fixed order with fmaf, so every instruction set gives the same bits.

#define ANT_ACNN_LAYERS 16

typedef struct ant_acnn_shape {
    int mels, text_len, byte_dim, lang_dim, kinds, lex_hidden, lex_dim;
    int audio_layers, head_layers;
    int audio_cout[ANT_ACNN_LAYERS], audio_k[ANT_ACNN_LAYERS], audio_pool[ANT_ACNN_LAYERS];
    int head_cout[ANT_ACNN_LAYERS], head_k[ANT_ACNN_LAYERS], head_act[ANT_ACNN_LAYERS];
} ant_acnn_shape;

typedef struct ant_acnn_stage {
    int frames;
    const float *audio_w[ANT_ACNN_LAYERS], *audio_b[ANT_ACNN_LAYERS];
    const float *bytes, *langs, *lex0_w, *lex0_b, *lex1_w, *lex1_b, *pos;
    const float *head_w[ANT_ACNN_LAYERS], *head_b[ANT_ACNN_LAYERS];
} ant_acnn_stage;

/// Floats of scratch one item needs at `frames`.
size_t ant_acnn_scratch(const ant_acnn_shape *s, int frames);
/// One item: mel [mels][frames], text bytes [text_len] (each under the byte table's rows), a language row and a kind,
/// both in range, into logits [frames]. On x86, simd 1 runs the AVX2 and FMA build, 2 the AVX-512 one (same bits);
/// 0 the portable one.
void ant_acnn_run(const ant_acnn_shape *s, const ant_acnn_stage *st, const float *mel, const int32_t *bytes, int lang,
                  int kind, float *logits, float *scratch, int simd);
/// x * sigmoid(x) on the kernels' e^x over n floats in place, the portable build and the AVX2 one; for tests.
void ant_acnn_silu(float *x, int n, int simd);
