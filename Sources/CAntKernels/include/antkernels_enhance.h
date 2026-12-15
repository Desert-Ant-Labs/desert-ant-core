#pragma once
#include <stddef.h>
#include <stdint.h>

// The enhance family (Clear): DeepFilterNet3 with each GRU replaced by a causal TCN, over one chunk of an analysis
// spectrum. The encoder's convolutions over frequency, five TCNs over time, an ERB gain decoder and a deep filter
// decoder, as ml-core's EnhanceNet computes them. Weights are the file's fp16 values in f32; activations are f32.
// Products run on the image transformer's packed f32 product (ant_vit_gemm), so each instruction set adds in its own
// fixed order: the same input gives the same bits on one machine, every run.

#define ANT_ENH_BLOCKS 16
#define ANT_ENH_TCNS 5

typedef struct ant_enh_shape {
    int frames, freqs, erb, df, order, lookahead, channels, hidden, width, blocks, groups, emb_groups, df_groups;
} ant_enh_shape;

/// A depthwise convolution over frequency, then a pointwise one with a bias and ReLU: dw [3][C] (tap-major), pw packed
/// C x C (ant_vit_pack), b [C].
typedef struct ant_enh_fconv {
    const float *dw, *pw, *b;
} ant_enh_fconv;

/// A grouped linear without bias: `groups` packed matrices of (outs / groups) x (ins / groups), `stride` floats apart.
typedef struct ant_enh_linear {
    int groups, ins, outs;
    const float *w;
    size_t stride;
} ant_enh_linear;

/// One TCN: in (packed W x H) and out (packed H x W) with biases; per block a causal depthwise convolution dw [3][W]
/// (tap-major), the norm's scale and shift [W], and the pointwise convolution (packed W x W) with its bias.
typedef struct ant_enh_tcn {
    const float *in_w, *in_b, *out_w, *out_b;
    const float *dw[ANT_ENH_BLOCKS], *norm_w[ANT_ENH_BLOCKS], *norm_b[ANT_ENH_BLOCKS];
    const float *pw_w[ANT_ENH_BLOCKS], *pw_b[ANT_ENH_BLOCKS];
} ant_enh_tcn;

typedef struct ant_enh_net {
    ant_enh_shape s;
    /// The first ERB convolution [C][3 frequency taps][3 time taps] and its bias.
    const float *erb0_w, *erb0_b;
    /// The first deep-filter convolution [C][3][3], channel c reading input plane c / (C / 2); then pw and b.
    const float *df0_dw;
    ant_enh_fconv df0, erb1, erb2, erb3, df1, t3, t2, t1;
    ant_enh_linear df_emb, enc_in, enc_out, dec_in, dec_out, df_in, df_skip, df_out;
    /// enc.tcn, dec.tcn0, dec.tcn1, df.tcn0, df.tcn1.
    ant_enh_tcn tcn[ANT_ENH_TCNS];
    /// The skip pathways' scale and shift [C], 0-3.
    const float *path_w[4], *path_b[4];
    /// The gain convolution [3 frequency taps][C] and its bias [1].
    const float *mask_w, *mask_b;
    /// ERB gains to bins: packed (freqs - df) x erb.
    const float *erb_inv;
    /// The deep filter's convolutional path [2 order][order time taps][C / 2], then pw packed 2 order x 2 order and b.
    const float *convp_dw, *convp_pw, *convp_b;
} ant_enh_net;

/// Floats of scratch one chunk takes.
size_t ant_enh_scratch(const ant_enh_shape *s);
/// Parallel work runner for intra-chunk execution: runs `work(work_ctx, i0, i1)` covering `[0, items)`.
typedef void (*ant_enh_work_fn)(void *work_ctx, int i0, int i1);
typedef void (*ant_enh_par_fn)(void *par_ctx, int items, ant_enh_work_fn work, void *work_ctx);
/// One chunk: spec [2][freqs][frames], feat_erb [erb][frames] and feat_spec [2][df][frames] (planar, frames last), into
/// out [2][freqs][frames]. `scratch` holds ant_enh_scratch floats; out must not overlap the inputs.
void ant_enh_run(const ant_enh_net *n, const float *spec, const float *feat_erb, const float *feat_spec, float *out,
                 float *scratch);
/// Same chunk computation with an optional parallel runner for intra-chunk work (NULL runs on the calling thread).
/// Produces bit-identical output to `ant_enh_run` regardless of thread count.
void ant_enh_run_par(const ant_enh_net *n, const float *spec, const float *feat_erb, const float *feat_spec, float *out,
                     float *scratch, ant_enh_par_fn par, void *par_ctx);
