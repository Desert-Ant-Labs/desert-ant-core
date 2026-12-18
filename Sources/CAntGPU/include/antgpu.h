// The Ant Kernels on a GPU through Vulkan compute: the conformer's ops over a batch of windows, every buffer on the
// device, each op doing the host CPU family's arithmetic in the same order, that of its packed products (8 rows or more;
// the CPU's small-row products aren't here, so the caller gives no window under 8 encoder frames). Vulkan is opened at run time:
// without a loader or a usable device every call reports why, and the caller keeps the CPU kernels. Nothing here exits or aborts.
#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

enum {
    AG_OK = 0,
    AG_NO_LOADER = -1,     // no Vulkan library on this system
    AG_NO_DEVICE = -2,     // no device, or the index is past the list
    AG_UNSUPPORTED = -3,   // the device lacks a feature the exact kernels need
    AG_OUT_OF_MEMORY = -4,
    AG_COMPILE = -5,       // a pipeline failed to build
    AG_DEVICE_LOST = -6,
    AG_FAILED = -7,        // any other Vulkan error
    AG_NONFINITE = -8,     // an output held NaN or infinity
    AG_MISMATCH = -9,      // an op check found a value that differs from the reference
    AG_STALL = -10,        // tests only: a submission that never completes (ag_inject), until the injection is cleared
    AG_QUIT = -11,         // the process is exiting (ag_quit)
    AG_DROPPED = -12,      // tests only: a submission whose fence signals before it ran to its end (ag_inject); reads as AG_DEVICE_LOST
};

/// The host CPU's numerics: the GPU reproduces the one the CPU kernels run.
enum { AG_FAM_X512 = 0, AG_FAM_X256 = 1, AG_FAM_ARM = 2 };

typedef struct {
    char name[256], driver_name[256], driver_info[256];
    uint32_t vendor, device, driver_version, api_version, driver_id;
    /// The int8 cooperative matrix shape the product would use (0 when there is none), and the subgroup sizes.
    int coop_m, coop_n, coop_k, coop_subgroup;
    int subgroup_min, subgroup_max;
    /// The stages a pipeline may require a subgroup size in (requiredSubgroupSizeStages): a matrix shape needs compute.
    uint32_t subgroup_stages;
    /// Without a matrix shape: 1 when packed int8 dot products are accelerated (the product uses them), else 0 (plain
    /// int32 multiply-adds).
    int dot4;
    int discrete;
    /// 1 for a CPU implementation of Vulkan (lavapipe, llvmpipe), which selection skips.
    int cpu;
    /// The device UUID, which ag_open matches: a new instance can list the same devices in another order.
    uint8_t uuid[16];
    uint64_t device_memory;
    /// Why the exact kernels can't run here, empty when they can.
    char unsupported[128];
} ag_device;

/// The system's Vulkan devices, up to `max` into `out`. Returns the count, or a negative code with the reason in err.
int ag_devices(ag_device *out, int max, char *err, int errlen);
const char *ag_code_name(int code);
/// An integer from the environment, `def` when unset: the tuning switches (AG_*) read by the backend.
int ag_env_int(const char *name, int def);
/// Cooperative matrices off (nonzero) or back to the default (0) for LLM models this thread opens, as AG_NO_COOPMAT does
/// for the whole process. Tests use it for a plain-kernel reference while other tests open models on other threads.
void ag_thread_no_coopmat(int off);
/// Whether the last LLM model this thread opened since ag_thread_no_coopmat enabled cooperative matrices: 1 with them,
/// 0 without, -1 when the thread opened none. Tests check with it that a model really opened on their own thread.
int ag_thread_last_open_coopmat(void);
/// Tests only, on this thread: the `alloc`-th device memory allocation from now (1 the next) that succeeds is freed and
/// fails as out of device memory, and the `pipeline`-th pipeline build that succeeds fails, each once; 0 leaves that kind
/// alone. Calls the driver refuses anyway don't count, so each failure that fires is a new one. Other threads never see it,
/// so a test can walk every allocation and build of a model it opens while other tests run. Resets the count
/// ag_thread_faults_fired reads.
void ag_thread_faults(int alloc, int pipeline);
/// How many failures ag_thread_faults set up have fired on this thread since it was called.
int ag_thread_faults_fired(void);
/// Tests only, on this thread: Dense, Gemma 4 and Qwen3.5 models this thread opens prefill one layer a submission (1),
/// in the device's longer segments (0), or as the device and AG_PREFILL_SPLIT decide (-1). Resets the count
/// ag_thread_prefill_segments reads.
void ag_thread_prefill_split(int split);
/// The prefill submissions per chunk the last Dense, Gemma 4 or Qwen3.5 model on this thread chose, 0 before one did.
int ag_thread_prefill_segments(void);
/// The tiled FP32 prefill attention off (nonzero) or back to the default (0) for LLM models this thread opens, as
/// AG_ATTN_TILE=0 does for the whole process. Without the cooperative matrix kernels, a model then prefills with the
/// one-row attention kernel: tests use it as the reference for the tiled one.
void ag_thread_no_attn_tile(int off);
/// How many tiled prefill attention pipelines the LLM models this thread opened have built since the last
/// ag_thread_no_attn_tile call: one per attention kind (Gemma 4 builds a sliding and a global one). Tests check with it
/// which kernel a model really took.
int ag_thread_attn_tile_pipelines(void);
/// Tests only: Qwen3.5 models this thread opens run the tiled prefill attention without the sigmoid gate (nonzero), or
/// with it (0). A negative control: a test of the tiled attention must see the difference.
void ag_thread_attn_tile_no_gate(int on);
/// Tests only, on this thread: overrides maxStorageBufferRange, maxMemoryAllocationSize and usable GPU heap memory on
/// Vulkan contexts this thread opens (0 leaves each limit at what the device reports).
void ag_thread_vk_limits(uint64_t max_storage_range, uint64_t max_alloc_size, uint64_t gpu_mem_bytes);
/// Tests only, on this thread: routes ag_devices and vkl_open to an in-memory Vulkan 1.3 device without opening the
/// system loader, using the given limits (0 picks defaults: 4GB - 1 storage range, 4GB max allocation, 16GB GPU memory).
/// Device-local buffers record their sizes without allocating multi-gigabyte host backing memory, so tests without a GPU
/// can exercise multi-gigabyte KV layouts and limit checks. Resets the fake device's buffer counters.
void ag_thread_fake_vk_device(int on, uint64_t max_storage_range, uint64_t max_alloc_size, uint64_t gpu_mem_bytes);
uint64_t ag_thread_fake_vk_max_buffer(void);
uint64_t ag_thread_fake_vk_live_bytes(void);
int ag_thread_fake_vk_buffer_count(void);

typedef struct ag_ctx ag_ctx;
typedef struct ag_buf ag_buf;

/// Device `index` for the given family, with the product variant named `product` (NULL or "" for the device's
/// default; AG_QMM overrides it). NULL with *code and err set on failure.
ag_ctx *ag_open(int index, int family, const char *product, int *code, char *err, int errlen);
void ag_close(ag_ctx *c);
/// A second stream on `parent`'s device: its own batch and scratch, the parent's pipelines, and matrices and buffers
/// from either usable in both. Batches on different streams may run at the same time from different threads. Close
/// every stream before its parent.
ag_ctx *ag_open_stream(ag_ctx *parent, int *code);
/// How the host waits for each batch: by default it polls the fence for AG_SPIN_DEFAULT microseconds, then checks it
/// every AG_NAP_DEFAULT microseconds in a sleep. ag_set_spin: on polls for up to a second, off blocks at once. Streams
/// opened afterwards inherit it.
void ag_set_spin(ag_ctx *c, int on);
/// Poll for `us` microseconds, then check every `nap_us` in a sleep (0: block after the poll).
void ag_set_spin_us(ag_ctx *c, int us, int nap_us);
#define AG_SPIN_DEFAULT 50
#define AG_NAP_DEFAULT 20
#define AG_SPIN_FULL 1000000
// The fast numerics: bit 1 on, bit 2 the tree-sum LayerNorm too; not bit-exact to the CPU kernels.
void ag_set_fast(ag_ctx *c, int on);
// Lean: the caller reads only x and the int8 rows after ag_norm, so its LayerNorm outputs bound for h aren't stored.
void ag_set_lean(ag_ctx *c, int on);
/// Milliseconds on the high-resolution clock the GPU trace (AG_TRACE) prints.
double ag_now_ms(void);
/// After a device loss every call returns AG_DEVICE_LOST.
int ag_lost(ag_ctx *c);
/// Whether the context's device was left open (a submission or an idle wait that didn't end): nothing is freed on it.
int ag_abandoned(ag_ctx *c);
/// Tests only, on this context alone; a stream starts with none. With `fence_timeout`, each finished submission's wait
/// reads as a timeout, so the device is abandoned, and with it the streams that share it. The close's idle wait, which
/// only a root's close makes, is held for `slow_idle_ms`, as a stuck driver would, against a bound of `idle_timeout_ms`
/// (0: the default 5s). All 0 turn them off. Contexts on other devices, such as the models other tests run at the same
/// time, never see them.
void ag_test_faults(ag_ctx *c, int fence_timeout, int slow_idle_ms, int idle_timeout_ms);
/// What the latest ag_open is doing, for a caller that gave up on it: "compiling" while a pipeline builds, with that
/// module's name from ag_open_module, else a phrase ("creating the device"). "uploading the weights" once it returned.
const char *ag_open_stage(void);
/// Calls `hook` on the opening thread each time an open's stage (ag_open_stage) changes; NULL removes it. "compiling"
/// while it builds pipelines.
void ag_set_stage_hook(void (*hook)(const char *stage));
const char *ag_open_module(void);
/// From now on every ag_open stops before its next pipeline build and returns AG_QUIT. For the process's exit.
void ag_quit(void);
/// `fn` runs at the process's exit before the GPU driver's own exit handlers, to stop the opens (ag_quit) and wait for
/// the ones still running: the driver's handlers tear down its shader compiler, and a build still running on another
/// thread then crashes. The driver's compiler registers handlers the first time each of its paths runs, during a
/// build, and exit runs the newest first, so `fn` is registered again after the device is made and after every
/// pipeline build: it may run more than once.
void ag_set_exit_handler(void (*fn)(void));
/// Builds one small pipeline on device `index` and closes the device, on the caller's thread, then registers the exit
/// handler again: the driver's compiler registers its exit handlers on its first build, so they are in before the
/// handler and an exit during a later build waits for it. Once a process; call it after ag_set_exit_handler and
/// before the first ag_open.
int ag_load_compiler(int index);
/// What ag_load_compiler does, every call: device `index` made and one small pipeline built, marked as compiling
/// (ag_set_stage_hook). For tests; an app calls ag_load_compiler.
int ag_compile_probe(int index);
/// Tests only: on a UMA device `index` with a carve-out, its own device fills the device-local heap but for `leave_mb`
/// (8GB at most) and, for `ms` milliseconds, frees and allocates `churn_mb` of it again and again (64MB at least),
/// filling each buffer on the GPU. Other models then allocate and upload under memory churn, as when other processes
/// share the GPU. Returns the cycles run: 0 on a discrete GPU or an iGPU without a carve-out, which it leaves alone, or
/// when nothing could be filled; else a negative code.
int ag_test_churn_device_memory(int index, int leave_mb, int churn_mb, int ms);
/// The directory where ag_open keeps each device's compiled pipelines, so a later launch doesn't compile them again.
/// NULL or "" (the default): no file.
void ag_set_cache_dir(const char *dir);
/// A count that rises while the context makes host-side progress (dispatches recorded, submissions started and finished),
/// and what it was last doing: a watchdog on another thread reads both.
uint64_t ag_progress(ag_ctx *c);
const char *ag_stage(ag_ctx *c);
uint64_t ag_allocated(ag_ctx *c);

/// Make the next call that reaches the given point fail with `code` (AG_NO_LOADER at a device listing, AG_OUT_OF_MEMORY
/// at an allocation, AG_COMPILE at a pipeline, AG_DEVICE_LOST at a submit, AG_NONFINITE in a result, AG_MISMATCH in a
/// check, AG_DROPPED at a batch's last submission), after `skip` such calls. Process-wide, for tests; 0 clears it.
void ag_inject(int code, int skip);

/// Tests only: a faked device, Vulkan 1.3 with every feature the kernels need, one int8 cooperative matrix shape
/// (16x16x32, subgroup size 32), subgroup sizes `min` to `max` and `stages` as its requiredSubgroupSizeStages. Describes
/// it into `d` as ag_devices does, then builds a pipeline on it that requires subgroup size 32, *built set to 1 when that
/// build succeeds. Returns how many pipeline creations reached the driver asking for a required subgroup size.
int ag_fake_subgroup_device(uint32_t min, uint32_t max, uint32_t stages, ag_device *d, int *built);

/// A device buffer of `bytes`, zeroed and host-visible. NULL when out of memory.
ag_buf *ag_alloc(ag_ctx *c, size_t bytes);
/// A buffer for weights, kept for the context's life: by default a part of a shared chunk (AG_ARENA_WEIGHTS=0: its own).
ag_buf *ag_alloc_weights(ag_ctx *c, size_t bytes);
/// The shared chunks `c`'s device holds (tests).
int ag_weight_chunks(ag_ctx *c);
/// Tests only: with `on`, every new shared chunk fails to allocate, as on a device short of memory.
void ag_fail_chunks(int on);
void ag_free(ag_ctx *c, ag_buf *b);
void *ag_map(ag_buf *b);
size_t ag_size(ag_buf *b);

typedef struct ag_mat ag_mat;
/// A weight matrix: int8 codes [rows][cols] and a scale per row (ant_i8_rows). rows a multiple of 128, cols of 256.
ag_mat *ag_matrix(ag_ctx *c, const int8_t *w, const float *scales, int rows, int cols, int *code);
void ag_matrix_free(ag_ctx *c, ag_mat *m);

/// Op checks: each op runs alone and is compared with a C reference of the family's arithmetic on sampled rows, bit
/// for bit; a difference fails the batch with AG_MISMATCH and is printed when `verbose`.
void ag_set_check(ag_ctx *c, int on, int verbose);

/// Start a batch of `windows` windows of up to `frames` encoder frames (the row stride), from up to `mel_frames`
/// log-mel frames of `mels` bins each. win[w * 5 + 0..4]: the window's mel frames n, then n1, n2, n3 after each
/// stride-2 stage, and the keys it attends to. The ops below record into the batch; ag_run submits it.
int ag_begin(ag_ctx *c, int windows, int frames, int mel_frames, int mels, const int *win);
int ag_run(ag_ctx *c);

/// The int8 rows the next ag_linear reads: rows of x (K floats at stride ldx from float offset xoff), SiLU first
/// when asked, in the family's activation groups.
void ag_quantize(ag_ctx *c, ag_buf *x, size_t xoff, int ldx, int rows, int K, int silu);
/// y[r][n] (stride ldy) = the product of the last quantized rows with m, plus bias (floats at bias + boff, or NULL),
/// ReLU after when relu. When silu_next, applies the next quantize's SiLU and keeps its row maxima (ag_quantize_fused).
void ag_linear(ag_ctx *c, ag_mat *m, int rows, ag_buf *y, int ldy, ag_buf *bias, size_t boff, int relu, int silu_next);
/// The quantize after a silu_next product: rows of y, scale and round only.
void ag_quantize_fused(ag_ctx *c, ag_buf *y, int rows, int K);
/// Residual add, LayerNorm and the next product's int8 rows, width 1024: x += a h when a != 0; mode 0: h = LN(x);
/// mode 1: x = LN(x), h = LN2(x); mode 2: x = LN(x). The quantized rows are of h (mode 0, 1) or x (mode 2). The
/// norms' weights and biases are 1024 floats each in their buffers at float offsets.
void ag_norm(ag_ctx *c, ag_buf *x, ag_buf *h, int rows, float a, int mode, ag_buf *n1, size_t w1, size_t b1, ag_buf *n2, size_t w2,
             size_t b2);
/// Relative-position attention per window and head over qkv [frames][3 W] (W = 128 heads), into out [frames][W].
void ag_attention(ag_ctx *c, ag_buf *qkv, ag_buf *u, ag_buf *v, ag_buf *rel, int max_frames, int heads, float scale, ag_buf *out);
/// y[r][W] = a * sigmoid(b) of x's halves [r][2 W].
void ag_glu(ag_ctx *c, ag_buf *x, ag_buf *y, int rows, int W);
/// Depthwise convolution over each window's frames, SiLU, and pw2's int8 rows, width 1024.
void ag_conv(ag_ctx *c, ag_buf *g, ag_buf *dw, ag_buf *db, int kernel);
/// The subsampler: mel [w][mel_frames][mels] through conv0 and dw1 into pw1's int8 rows (stage 1), dw2 over pw1's
/// output into pw2's (stage 2), pw2's output flattened into the linear's (stage 3).
void ag_sub1(ag_ctx *c, ag_buf *mel, ag_buf *w0, ag_buf *b0, ag_buf *w1, ag_buf *b1);
void ag_sub2(ag_ctx *c, ag_buf *x, ag_buf *w, ag_buf *b);
void ag_sub3(ag_ctx *c, ag_buf *x);
/// Rows the subsampler's products run over (each window's stage rows at the batch's strides), for ag_linear.
int ag_sub_rows(ag_ctx *c, int stage);

/// The TDT decode on the device, when the device built it (fp16 storage, 64-bit atomics): two LSTM layers l0, l1
/// [4H][2H] (gates i, f, g, o over [input; state]) with biases [4H], the prediction projection [H][H] and bias, the
/// joint's output layer [R][H] and bias (V token rows with the blank, then the durations), and the token embeddings
/// [V][H] as fp16 bits. Weights are kept as fp16: not bit-exact to the CPU kernels' Q8 step.
typedef struct ag_dec ag_dec;
int ag_has_decode(ag_ctx *c);
ag_dec *ag_decoder(ag_ctx *c, int H, int R, int V, const float *l0, const float *b0, const float *l1, const float *b1, const float *pj,
                   const float *pjb, const float *head, const float *headb, const uint16_t *emb, int max_windows, int max_tokens,
                   int max_lanes, int *code);
void ag_decoder_free(ag_ctx *c, ag_dec *d);
/// Greedy TDT decode at width 1 (Pipeline.decode without a booster) of `windows` windows whose projections are rows
/// [w * fs + t][H] of proj from float offset pofs (width-major, [w][H][fs], when wm is 1), window w valid for valid[w] frames, in `lanes` lanes; the blank's
/// index and the durations. Writes up to maxT tokens a window into tok, frm and end ([w][maxT]) and the counts.
/// Returns the steps run, or a negative code. No batch may be open on c.
int ag_decode(ag_ctx *c, ag_dec *d, ag_buf *proj, size_t pofs, int fs, int wm, int windows, const int *valid, int lanes, int blank,
              const int *durations, int ndur, int maxT, int *counts, int *tok, int *frm, int *end);
/// ag_decoder from antk Q8 matrices (l0, l1, proj, head: codes, scales and float biases), the head's rows in the file
/// head_rows (R or more, padding past R ignored).
ag_dec *ag_decoder_q8(ag_ctx *c, int H, int R, int V, int head_rows, const uint8_t *const codes[4], const uint16_t *const scales[4],
                      const float *const bias[4], const uint16_t *emb, int max_windows, int max_tokens, int max_lanes, int *code);
/// ag_decode in two halves: enqueue records up to `steps` steps into the open batch (ag_begin .. ag_run) after its other
/// work, as indirect dispatches that shrink to nothing once every window is done; finish, after ag_run, runs any steps
/// left and returns the step count, with each window's tokens as ag_decode gives them.
int ag_decode_enqueue(ag_ctx *c, ag_dec *d, ag_buf *proj, size_t pofs, int fs, int wm, int windows, const int *valid, int lanes,
                      int blank, const int *durations, int ndur, int maxT, int steps);
int ag_decode_finish(ag_ctx *c, ag_dec *d, int *counts, int *tok, int *frm, int *end);
/// ag_decode on projections in host memory, copied to the device first.
int ag_decode_host(ag_ctx *c, ag_dec *d, const float *proj, int fs, int wm, int windows, const int *valid, int lanes, int blank,
                   const int *durations, int ndur, int maxT, int *counts, int *tok, int *frm, int *end);

/// Voz's mel frontend on the device (v2 mel.onnx's arithmetic in fp32, not bit-exact to LiteRT): the folded
/// pre-emphasis and STFT filter [514][800], the mel filterbank [128][257], the log guard and the std epsilon.
typedef struct ag_melf ag_melf;
int ag_has_mel(ag_ctx *c);
/// Which pipelines built on first use exist on `c`'s device: 1 the decode's, 2 the persistent decode's, 4 the mel's.
int ag_lazy_built(ag_ctx *c);
ag_melf *ag_mel_open(ag_ctx *c, const float *stft, const float *fb, float guard, float eps, int max_windows, int *code);
void ag_mel_free(ag_ctx *c, ag_melf *m);
/// Records into the open batch: windows' features [w][1500][128] into out (which needs twice that, the second half
/// scratch) from audio (the file's samples), window w the samples desc[2w] .. desc[2w] + desc[2w + 1].
void ag_mel(ag_ctx *c, ag_melf *m, ag_buf *audio, const int *desc, int windows, ag_buf *out);

/// Windows: hardware adapter `index` as DXGI lists them (software adapters skipped; DirectML takes the first): its
/// PCI vendor and device ids, its user-mode driver version (0 when DXGI doesn't say), and its name, UTF-16 and
/// NUL-terminated in `name_len` units. AG_NO_DEVICE past the list, AG_NO_LOADER without DXGI (every other platform).
int ag_dxgi_adapter(int index, uint32_t *vendor, uint32_t *device, uint64_t *driver, uint16_t *name, int name_len);

#ifdef __cplusplus
}
#endif
