// The image transformer ops (family 5, ViT.swift) on a GPU through Vulkan compute: a matrix product over int8, f16 or
// f32 operands with a fused epilogue (as a 1x1 or k x k convolution over NHWC images too), LayerNorm, softmax, rotary
// positions, depthwise convolution and the small reshaping ops. Activations and every sum are f32, so results agree
// with ml-core's float reference rather than match the CPU kernels' bits; on one device a program's bits are the same
// on every run (fixed summation orders, no atomics). Weights keep the file's precision: int8 codes with a row scale,
// or f16. A caller records a function's ops once into a program and runs it many times. Separate from antgpu.h's Voz
// ops and antops.h's decoder ops: shares none of their pipelines or buffers. Nothing here exits or aborts: every
// failure is a code (antgpu.h's AG_*) and a message.
#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct av_ctx av_ctx;

/// Device `index` of ag_devices' list. NULL with *code and err set on failure.
av_ctx *av_open(int index, int *code, char *err, int errlen);
void av_close(av_ctx *c);
const char *av_device_name(av_ctx *c);
/// The device's PCI vendor id.
uint32_t av_vendor(av_ctx *c);
/// The device's VkDriverId (3: Mesa's RADV, 1: AMD's own driver).
uint32_t av_driver_id(av_ctx *c);
/// Bytes of device memory the context holds.
uint64_t av_allocated(av_ctx *c);

/// A buffer of `bytes` in device memory the host can map, zeroed: a handle (0 or more), or a negative code.
/// `bytes` the host reads back: its own buffer, in host-cached memory when the device has it (a read from the shared
/// arenas can cross the bus uncached).
int av_readback(av_ctx *c, size_t bytes);
/// `bytes` only the GPU touches (activations, scratch): its own buffer, in device-local memory the host can't map when the
/// device has it; av_map gives NULL for it then.
int av_scratch(av_ctx *c, size_t bytes);
int av_buffer(av_ctx *c, size_t bytes);
/// The buffer's memory on the host. Reads see the GPU's writes once av_run returns.
void *av_map(av_ctx *c, int buffer);

/// Weight formats of av_gemm's second operand.
enum {
    AV_I8 = 0,    // int8 codes [rows][wsm bytes], each row padded with zeros to a multiple of 16; an f32 scale a row
    AV_F16 = 1,   // f16 [rows][wsm halves], padded the same way
    AV_F32 = 2,   // f32 at any strides
};

/// Y = act(alpha (A W^T) scale + bias) + residual. Offsets and strides count the operand's elements (bytes for AV_I8
/// weights, halves for AV_F16), and workgroup z of `batch` moves each operand by its z stride. With conv set, A is an
/// NHWC image of h x w x cin read as k x k taps (stride, pad, dilation) for output rows of width ow.
typedef struct {
    int x, w, y, bias, scale, res;    // buffers; bias, scale and res -1 for none
    int format;                       // AV_I8, AV_F16 or AV_F32
    uint32_t M, N, K, batch;          // W rows (outputs per row), A rows, inputs, batches
    uint32_t xoff, xsr, xsk, xz;
    uint32_t woff, wsm, wsk, wz;
    uint32_t yoff, ysr, ysm, yz;      // the residual is read at roff with y's strides
    uint32_t roff, boff, soff;
    uint32_t bz;                      // the bias's and scale's z stride (0, or M for one weight matrix a batch), under 65,536
    int act;                          // 0 none, 1 ReLU, 2 GELU, 3 sigmoid, 4 ReLU6, 5 softplus
    float alpha;
    int conv, h, w_, cin, k, stride, pad, dil, ow;
} av_gemm_desc;

/// Program recording: av_begin starts one (a handle, or a negative code), the ops below append to it, av_end closes it.
int av_begin(av_ctx *c);
/// Starts the open program's next part: av_run submits each part on its own and waits for it, so no one submission runs
/// long (a phone's driver may kill one that runs for seconds). Up to 64 parts; past that the last part takes the rest.
int av_cut(av_ctx *c);
int av_end(av_ctx *c);
/// Runs a program and waits for it. AG_OK, or a code (a lost device, a refused recording).
int av_run(av_ctx *c, int program);
/// Host milliseconds each part of the program took on its last run, submit to finish: up to `max` into ms; returns the
/// count of parts, 0 before a run.
int av_parts(av_ctx *c, int program, double *ms, int max);
/// GPU milliseconds of each op of the last run, when AV_PROFILE=1 was set at av_open: up to `max` into ms with each
/// op's name; returns the count.
int av_profile(av_ctx *c, int program, double *ms, const char **names, int max);

void av_gemm(av_ctx *c, const av_gemm_desc *d);
/// y = LayerNorm(x) w + b over `rows` rows of C (row strides xld, yld); y may be x.
void av_layer_norm(av_ctx *c, int x, uint32_t xoff, uint32_t xld, int y, uint32_t yoff, uint32_t yld, int wb, uint32_t woff, uint32_t boff,
                   uint32_t rows, uint32_t C, float eps);
/// Softmax of `rows` rows of n after scaling by `scale`; y may be x.
void av_softmax(av_ctx *c, int x, uint32_t xoff, uint32_t xld, int y, uint32_t yoff, uint32_t yld, uint32_t rows, uint32_t n, float scale);
/// Rotary positions on the queries and keys of qkv [S][3W] in place, cos and sin rows [S][2D] at rope.
/// Attention for heads of 64 from qkv [S][3W] (rotary positions already applied) into o [S][W], the scores never stored.
void av_attention(av_ctx *c, int qkv, int o, uint32_t S, uint32_t W, uint32_t heads, float scale);
void av_rope(av_ctx *c, int qkv, int rope, uint32_t S, uint32_t W, uint32_t heads);
/// Depthwise k x k convolution over NHWC x (h x w x C) into y (rows of ow): f32 weights [k k][C] and bias [C] in wb at
/// woff and boff, then act, then the residual at roff when res >= 0. `batch` images, x moving by xz, y and the residual by
/// yz, the weights and bias by wz.
void av_dw(av_ctx *c, int x, uint32_t xoff, int y, uint32_t yoff, int wb, uint32_t woff, uint32_t boff, int res, uint32_t roff, uint32_t h,
           uint32_t w, uint32_t C, uint32_t k, uint32_t stride, uint32_t pad, uint32_t dil, uint32_t oh, uint32_t ow, int act, uint32_t batch,
           uint32_t xz, uint32_t yz, uint32_t wz);
/// a kernels shader's modes, n outputs; q[8] = cin, cout, ih, iw, oh, ow, q0, q1.
enum { AV_COPY = 0, AV_CHANNELS, AV_CONCAT, AV_ADD, AV_ACT, AV_SHUFFLE, AV_NEAREST, AV_BILINEAR, AV_AVGPOOL, AV_MEAN, AV_EMBED, AV_L2, AV_PLANES, AV_IMAGE };
void av_misc(av_ctx *c, int mode, uint32_t n, int x, uint32_t xoff, int x2, uint32_t x2off, int y, uint32_t yoff, int act, const uint32_t q[8]);

#ifdef __cplusplus
}
#endif
