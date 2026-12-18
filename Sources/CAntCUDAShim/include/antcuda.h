/* antcuda.h: the C API of libantcuda.so, Voz's mel, encoder and TDT decode on NVIDIA GPUs, and a greedy text decoder (Title).
 *
 * Load the library with dlopen and resolve the akc_* symbols; nothing else is exported. The library links the CUDA
 * runtime statically and loads libcuda.so.1 itself on the first call, so it loads on a machine with no NVIDIA driver
 * and then returns AKC_NO_DRIVER.
 *
 * Objects: a model holds the weights on one device and doesn't change after akc_model_open. A stream holds a CUDA
 * stream with its workspace, graphs and decode buffers, and serves one call at a time. Any number of streams, of one
 * model or of several, run at once. Every buffer a stream's calls use is allocated when the stream is built, so a call
 * allocates no device memory beyond the CUDA graph its batch size instantiates on its first use, which the open's
 * headroom leaves room for.
 *
 * Failure: every call returns a status and never exits or aborts the process. akc_last_error() gives the text of the
 * calling thread's last failure. AKC_DEVICE_LOST means the CUDA context of the whole process is gone (a sticky error
 * such as an illegal address): every model and stream in the process is dead, akc_process_lost() returns 1 from then
 * on, and the caller should turn CUDA off for the process. AKC_TIMEOUT means one call passed its deadline: that stream
 * is dead, the hung kernel keeps its SMs until the process exits, and the caller should treat the device as lost too.
 *
 * Deadlines: every call that waits on the GPU polls an event against its timeout_ms and never blocks in a device-wide
 * synchronize. Teardown on a dead stream or a lost device skips the frees and returns at once, leaking device memory.
 */
#ifndef ANTCUDA_H
#define ANTCUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Bumped on any change to a signature, a struct layout or a meaning. The shim refuses a library whose
 * akc_abi_version() differs from the AKC_ABI_VERSION it was built with. */
#define AKC_ABI_VERSION 7  /* 7: an out-of-memory call leaves its stream answering AKC_OUT_OF_MEMORY */

#define AKC_MAX_WINDOWS 1024

typedef struct akc_model akc_model;
typedef struct akc_stream akc_stream;

typedef enum {
  AKC_OK = 0,
  AKC_NO_LIBRARY = 1,       /* the shim only: libantcuda.so not found, or an ABI mismatch */
  AKC_NO_DRIVER = 2,        /* libcuda.so.1 missing, or older than this build needs */
  AKC_NO_DEVICE = 3,        /* no CUDA device, or the ordinal is out of range */
  AKC_ARCH_UNSUPPORTED = 4, /* no machine code for this compute capability and no PTX it can compile */
  AKC_OUT_OF_MEMORY = 5,     /* from a call: that stream is dead, and its later calls return this too */
  AKC_BAD_WEIGHTS = 6,      /* a model file failed its checks */
  AKC_BAD_ARGUMENT = 7,
  AKC_TIMEOUT = 8,          /* a call passed its deadline; the stream is dead */
  AKC_DEVICE_LOST = 9,      /* a sticky CUDA error; every model and stream in the process is dead */
  AKC_INTERNAL = 10,
  AKC_NON_FINITE = 11       /* akc_decoder_generate and akc_llm_generate_sampled: a step's logits held a NaN or an infinity */
} akc_status;

typedef struct {
  int cc_major, cc_minor;   /* compute capability, for example 9.0 (H200) or 12.0 (RTX 5090) */
  int sm_count;
  int driver_version;       /* cudaDriverGetVersion: the CUDA API level of the driver, for example 12090 */
  int runtime_version;      /* the CUDA runtime this library was built with, for example 12090 */
  uint64_t memory_bytes;
  char name[256];
  unsigned char uuid[16];   /* stable per GPU; each MIG instance has its own */
} akc_device_info;

/* Diagnostic flags for akc_options.flags, all off by default. */
#define AKC_NO_WGMMA (1 << 0)
#define AKC_NO_GRAPHS (1 << 1)
#define AKC_NO_FFCHAIN (1 << 2)
#define AKC_MEL_FP16 (1 << 3)  /* the mel's STFT as one fp16 product instead of split precision */
#define AKC_NO_PACK (1 << 4)   /* akc_transcribe pads every window to 15s of encoder frames, never packs (see akc_transcribe) */
#define AKC_FF_DOWN_TMA (1 << 5)  /* sm_90a: FF down from 5,000 rows on config 714, its residual through shared memory by TMA;
                                   * the default on sm_90a, so the flag changes nothing there; for tests and benchmarks only */

/* device, flags and test_poison are fixed for the whole process by its first akc_model_open: a later open that asks
 * for others gets AKC_BAD_ARGUMENT. numerics belong to each model and each stream, so models and streams of one
 * process can run different numerics side by side. */
typedef struct {
  int struct_size;          /* sizeof(akc_options) of the caller, for growth */
  int device;               /* CUDA ordinal */
  const char *weights_path; /* the shipped ant/encoder.antk, absolute or under bundle_dir; or, for tests, a voz.bin */
  const char *bundle_dir;   /* the model directory: vocab.json and embedding.f16 */
  const char *numerics;     /* the streams' default: NULL or "lin=q+lut" (int8 products, the lut at its scales), "lin=q",
                             * or "lin=h" (fp16 products on an fp32 residual stream) */
  const char *lut_scales;   /* a lut scale file; NULL, or a file that can't be read: ffq8.scales beside the weights, else the built-in scales */
  int max_windows;          /* the most windows per akc_encode call; 0 for AKC_MAX_WINDOWS. akc_model_open lowers it until
                             * the batch fits the device's free memory with headroom: akc_model_max_windows() says what it got */
  int decode;               /* 0: encoder only; 1: also akc_decode */
  int flags;                /* AKC_NO_* diagnostics */
  int open_timeout_ms;      /* deadline for the device work inside akc_model_open; 0 for 60,000 */
  int test_load_delay_ms;   /* tests only: a spin on the default stream before the decoder weight copies */
  int test_poison;          /* tests only: fill each new device buffer with 0xFF */
  int test_fail_after;      /* tests only: N > 0 fails the Nth encode or decode call with AKC_INTERNAL, to force the
                             * fallback; N < 0 fails call -N with AKC_OUT_OF_MEMORY, as a device allocation in it would,
                             * and leaves that stream dead as AKC_OUT_OF_MEMORY does */
  int streams;              /* the streams the caller will create on this model (0 for 1): akc_model_open builds them all,
                             * at a max_windows low enough that they fit together with headroom, so a device too full
                             * for them fails the open; akc_stream_create then hands them out */
  const char *test_switches; /* tests and benchmarks only: the kernels' switches as "NAME=value" items separated by ';',
                              * process-wide and fixed by the first akc_model_open like flags; a switch the kernels
                              * read when the library loads keeps its default. NULL for none */
} akc_options;

int akc_abi_version(void);                                  /* AKC_ABI_VERSION of the library */
const char *akc_build_info(void);                           /* CUDA version, architectures, and the provenance stamp */
int akc_process_lost(void);                                 /* 1 once any call returned AKC_DEVICE_LOST */
const char *akc_last_error(void);                           /* the calling thread's last failure, or "" */

akc_status akc_device_count(int *n);
akc_status akc_device_info_get(int device, akc_device_info *out);

akc_status akc_model_open(const akc_options *o, akc_model **out);
void akc_model_close(akc_model *m);                         /* the caller destroys the model's streams first */
int akc_model_max_windows(const akc_model *m);              /* the batch akc_model_open settled on */
akc_status akc_stream_create(akc_model *m, akc_stream **out);  /* the model's numerics */
/* A stream with its own numerics, as akc_options.numerics names them (NULL: the model's), on the model's weights. The
 * lut scales are the model's. The first akc_options.streams streams with the model's numerics take the ones
 * akc_model_open built and allocate nothing; any other builds its own, which costs about what that part of the open did,
 * and fails with AKC_OUT_OF_MEMORY here when the device is full. */
akc_status akc_stream_create_numerics(akc_model *m, const char *numerics, akc_stream **out);
void akc_stream_destroy(akc_stream *s);

/* Windows' mel features, packed: window i is mel_frames[i] rows of 128 fp32, one after another. keys[i] is the number
 * of attended encoder frames of window i. Writes the projections, packed the same way: window i has
 * akc_encoder_frames(mel_frames[i]) rows of akc_projection_width() fp32. nwin <= akc_model_max_windows(). */
akc_status akc_encode(akc_stream *s, const float *feats, int nwin, const int *mel_frames, const int *keys,
                      float *out, int timeout_ms);
int akc_encoder_frames(int mel_frames);
int akc_projection_width(void);

/* Greedy TDT decode of projections, packed: window i is valid[i] rows of akc_projection_width() fp32, one window after
 * another (at most akc_encoder_frames(1500) rows). Window i's tokens, their frames and durations go to
 * tokens[i * max_tokens + k] and the like, up to max_tokens; counts[i] is how many it got. Needs decode = 1. */
akc_status akc_decode(akc_stream *s, const float *proj, int nwin, const int *valid, int max_tokens, int *counts,
                      int *tokens, int *token_frames, int *token_durations, int timeout_ms);

/* Windows of 16kHz mono audio, all within one span: window i is samples[i] floats (1 to 240,000, a 15s window or
 * less) of `audio` from offset starts[i], and starts[i] + samples[i] <= audio_samples; windows may overlap, and the span
 * goes up once. The window's mel runs on the GPU from the featurizer the bundle's mel graph runs (centered STFT,
 * preemphasis, the tail past a full window as NeMo pads it, normalization over the window's akc_mel_frames(samples[i])
 * frames), then the encoder, with window i attending to akc_attended_frames(samples[i]) encoder frames, as the SDK's
 * pipeline masks them. nwin <= akc_model_max_windows(), audio_samples <= nwin * 240,000.
 *
 * akc_encode_audio writes the projections, packed as akc_encode packs them: window i has akc_encoder_frames of its mel
 * frames rows of akc_projection_width() fp32. */
akc_status akc_encode_audio(akc_stream *s, const float *audio, long audio_samples, int nwin, const long *starts,
                            const int *samples, float *out, int timeout_ms);
/* akc_transcribe also decodes on the GPU (greedy TDT, the SDK's rules: a token's duration advances the frame, ten
 * zero-duration tokens in a row advance one, a blank advances its duration or one) up to akc_valid_frames(samples[i])
 * frames, and returns tokens, their frames and durations as akc_decode does. Mel, encoder and decode of a batch size run
 * as one CUDA graph; only the audio goes up and only the tokens come down. A call whose windows are short enough that
 * cutting each to its own encoder frames (rounded up to 8) saves an eighth of the rows or more, or a call of 33 windows or
 * more that it saves any row, runs packed instead: no padding rows between windows, launched without a graph, the same
 * tokens (AKC_NO_PACK turns it off). Needs decode = 1. */
akc_status akc_transcribe(akc_stream *s, const float *audio, long audio_samples, int nwin, const long *starts,
                          const int *samples, int max_tokens, int *counts, int *tokens, int *token_frames,
                          int *token_durations, int timeout_ms);
/* akc_transcribe for windows anywhere in memory, as when they come from several recordings: window i is samples[i] floats
 * (1 to 240,000) at windows[i]. Each is copied once into the stream's pinned buffer and the windows go up as one span;
 * the tokens are akc_transcribe's for the same windows. Needs decode = 1. */
akc_status akc_transcribe_windows(akc_stream *s, int nwin, const float *const *windows, const int *samples, int max_tokens,
                                  int *counts, int *tokens, int *token_frames, int *token_durations, int timeout_ms);
/* Staging: one recording's audio goes up, and its windows' mel runs, while the caller is still finding the windows, so
 * the encoder can start as soon as the last window is known. On one stream, in this order: akc_stage_begin; then
 * akc_stage_audio on one thread while akc_stage_mel takes the windows on another, the only two calls on a stream that may
 * overlap; then, once akc_stage_audio has returned, akc_transcribe_staged. The tokens are akc_transcribe's for the same
 * audio and windows: each window's mel is the same kernels on the same samples. Any other call on the stream drops a
 * staging akc_transcribe_staged never took, and so does the next akc_stage_begin. Needs decode = 1.
 *
 * akc_stage_begin starts a staging of a recording of audio_samples samples (1 to akc_model_max_windows() * 240,000); it
 * copies nothing. akc_stage_audio copies the recording (audio_samples floats of `audio`) into the stream's pinned buffer
 * and up to the GPU in chunks, each window's mel starting once the chunks holding it are up, and returns once the last
 * chunk is queued: the caller's buffer is free then. akc_stage_mel takes windows first to first + nwin - 1, in order from
 * window 0 (first is the number taken so far): window i is samples[i] floats (1 to 240,000) from offset starts[i], inside
 * the recording. It never waits: a window's mel runs here or in akc_stage_audio, whichever comes once its audio is up.
 * akc_transcribe_staged returns the tokens of windows 0 to nwin - 1 (nwin <= akc_model_max_windows()) as akc_transcribe
 * does, the windows akc_stage_mel took first and unchanged; it runs the mel of any it didn't take, and ends the staging.
 * A recording of up to 7 full windows (1,680,000 samples) gets its mel in akc_transcribe_staged, since its windows may
 * pack (see akc_transcribe). */
akc_status akc_stage_begin(akc_stream *s, long audio_samples, int timeout_ms);
akc_status akc_stage_audio(akc_stream *s, const float *audio, int timeout_ms);
akc_status akc_stage_mel(akc_stream *s, int first, int nwin, const long *starts, const int *samples);
akc_status akc_transcribe_staged(akc_stream *s, int nwin, const long *starts, const int *samples, int max_tokens, int *counts,
                                 int *tokens, int *token_frames, int *token_durations, int timeout_ms);
/* Diagnostics: the mel stages of akc_encode_audio's windows, 1500 frames a window whether or not they hold audio:
 * power [nwin][1500][257] (the STFT's), logmel [nwin][1500][128] (before the normalization) and mel [nwin][1500][128]
 * (normalized, as the encoder reads it). Any of the three may be NULL. */
akc_status akc_mel_audio(akc_stream *s, const float *audio, long audio_samples, int nwin, const long *starts,
                         const int *samples, float *power, float *logmel, float *mel, int timeout_ms);
int akc_mel_frames(int samples);       /* mel frames that hold audio: samples / 160 + 1, at most 1500 */
int akc_valid_frames(int samples);     /* encoder frames that hold audio: (akc_mel_frames + 7) / 8, at most 188 */
int akc_attended_frames(int samples);  /* encoder frames a window attends to: ceil(samples / 1280), at least 1, at most 188 */

/* Progress of the stream's current or last call, readable from any thread at any time: a count that moves at each
 * stage boundary (upload, capture, encoder, download, decode) and the name of the stage it is in. */
void akc_stream_progress(const akc_stream *s, uint64_t *count, const char **stage);

/* A text decoder: an Ant Kernels file of family 4 (Title's Granite 4.0 350M, 8-bit or 4-bit), greedy, on one device.
 *
 * A library at AKC_ABI_VERSION 3 may lack the akc_decoder_* symbols, so a caller resolves them as optional. A decoder
 * is independent of every model and stream: it holds its own weights, KV cache, CUDA stream and graphs, and serves one
 * call at a time (concurrent calls on one decoder queue). Its failures follow the rules above: AKC_TIMEOUT and AKC_DEVICE_LOST leave it dead and
 * akc_decoder_close leaks its memory rather than wait. */
typedef struct akc_decoder akc_decoder;

typedef struct {
  int struct_size;          /* sizeof(akc_decoder_options) of the caller, for growth */
  int device;               /* CUDA ordinal */
  const char *path;         /* the .antk file */
  int context;              /* positions for a prompt and its reply together; 0 for 2,048. At most the file's positions */
  int open_timeout_ms;      /* deadline for the device work inside akc_decoder_open; 0 for 60,000 */
  int test_spin_ms;         /* tests only: each generation first spins the GPU this long, as a hung kernel would */
  int test_nan_position;    /* tests only: position + 1 whose RoPE row is NaN, so that step's logits aren't finite; 0 off */
} akc_decoder_options;

typedef struct {
  int vocab;                /* token ids run 0 to vocab - 1 */
  int context;              /* the positions the decoder holds */
  int layers;
  int max_stops;            /* the most stop tokens a call can name */
  uint64_t device_bytes;    /* weights, cache and buffers on the device */
} akc_decoder_info;

/* Loads and checks the file, uploads it and captures the decode graphs. A file that isn't a decoder the kernels take
 * is AKC_BAD_WEIGHTS with the reason; a GPU under compute capability 8.0, or one this build has no code for, is
 * AKC_ARCH_UNSUPPORTED. info may be NULL. */
akc_status akc_decoder_open(const akc_decoder_options *o, akc_decoder **out, akc_decoder_info *info);

/* The greedy reply to prompt[0 .. prompt_len), at most max_new tokens into tokens[], which holds max_new. *count gets
 * the tokens written, the stop token left out, and *stopped 1 when a stop token ended the reply (0: the limit or the
 * context's end). stops NULL uses the file's stop tokens; otherwise stops[0 .. nstops), 0 to max_stops of them.
 * A prompt that is empty, past the context or holds an id outside the vocabulary is AKC_BAD_ARGUMENT, and the decoder
 * stays usable. AKC_NON_FINITE: a step's logits held a NaN or an infinity; the tokens before that step are written and
 * counted, and the decoder stays usable (the caller should run the text elsewhere). timeout_ms bounds the whole call;
 * 0 waits as long as the GPU takes. */
akc_status akc_decoder_generate(akc_decoder *d, const int32_t *prompt, int prompt_len, int max_new, const int32_t *stops,
                                int nstops, int32_t *tokens, int *count, int *stopped, int timeout_ms);

/* Waits for a call in progress on d (it ends by its own deadline), then frees d. A call that starts once close has
 * begun returns AKC_BAD_ARGUMENT; d must not be used after close returns. */
void akc_decoder_close(akc_decoder *d);

#ifdef __cplusplus
}
#endif

#endif
