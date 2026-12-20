#pragma once
#include <stddef.h>
#include <stdint.h>
#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

/// Pin the calling thread to the cpu-th fastest CPU (Windows: physical core; Linux and Android: by cpu_capacity, else
/// max frequency, ties in CPU order). No-op on Darwin. 0 on success.
int ant_pin(int cpu);
/// Until the matching ant_caller_leave, run the calling thread on the rank-th fastest CPU (rank >= 0: where workers
/// are pinned, or on Linux and Android always when `always`), else keep it off the cores of the workers pinned to ranks
/// [first, first + count), so a pool's caller never shares a core with them (with SMT, or Windows' P and E cores).
/// Calls nest; each leave puts back the affinity its enter found. No-op on Darwin.
void ant_caller_enter(int rank, int always, int first, int count);
void ant_caller_leave(void);
/// Windows: until the matching ant_qos_leave, the calling thread opts out of EcoQoS, which Windows puts a process it
/// judges to be in the background under (low clocks, E cores); ant_caller_enter does it too. Calls nest; the last leave
/// puts back the thread's own setting. No-op elsewhere.
void ant_qos_enter(void);
void ant_qos_leave(void);
/// Windows: the calling thread's EcoQoS setting: 0 left to Windows, 1 opted out (the pool's workers, a caller between
/// ant_qos_enter and ant_qos_leave), 2 opted in; -1 where it can't be read or there is none.
int ant_thread_qos(void);
/// Monotonic seconds.
double ant_now(void);
/// Run fn(arg) on a thread of its own: a parked one when there is one (see ANT_IDLE_SECONDS in shim.c), else a new
/// detached thread. 0 on success.
int ant_thread_start(void (*fn)(void *), void *arg);
/// The threads parked, waiting for their next job.
int ant_threads_parked(void);
/// Tests only: how long a thread stays parked before it exits; a negative value restores the default.
void ant_test_thread_idle(double seconds);
/// Tests only: the jobs ant_thread_start has given the calling thread (0 on a thread it didn't start).
int ant_test_thread_jobs(void);
/// Map a file read-only; its size into *size. NULL on failure.
void *ant_map(const char *path, size_t *size);
// Windows only: hold `path` open and unshared for the life of the process (NULL when it can't), and whether another
// process holds it (a file nobody holds is removed).
void *ant_live_hold(const char *path);
int ant_live_held(const char *path);
void ant_unmap(void *p, size_t size);
#if defined(__wasi__)
/// WEB PROTOTYPE: bytes ant_map returns for `path` (a page has no file system), and the threads the page's kernel module
/// runs the hot ops on (1: none).
void ant_register_file(const char *path, void *p, size_t size);
int ant_par_threads(void);
#endif
/// 64-byte aligned memory, NULL on failure; ant_free takes it back.
void *ant_alloc(size_t bytes);
void ant_free(void *p);
/// The calling thread's 64-byte aligned buffer `slot` (below ANT_SCRATCH_SLOTS), grown to at least `bytes` and kept
/// for its next calls; freed when the thread exits. The process stops when memory runs out.
#define ANT_SCRATCH_SLOTS 7
// Minimum token count where SME2 16-row tiles beat 8-token SMMLA tiles (> 2 SMMLA tiles).
#define ANT_SME_MIN_TOKENS 17
void *ant_scratch(int slot, size_t bytes);
/// p, or the process stops when the allocation that returned it failed: a kernel has no way to report one.
void *ant_checked(void *p);
/// Block while *addr == expected (futex on Linux, ulock on Darwin, WaitOnAddress on Windows).
void ant_wait(const int32_t *addr, int32_t expected);
/// Wake every thread blocked on addr.
void ant_wake_all(const int32_t *addr);
static inline int32_t ant_atomic_load(const int32_t *p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
static inline void ant_atomic_add(int32_t *p, int32_t v) { __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST); }
/// Add v and return the value before.
static inline int32_t ant_atomic_fetch_add(int32_t *p, int32_t v) { return __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST); }
static inline void ant_atomic_store(int32_t *p, int32_t v) { __atomic_store_n(p, v, __ATOMIC_SEQ_CST); }
static inline uint64_t ant_atomic_load64(const uint64_t *p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
static inline void ant_atomic_store64(uint64_t *p, uint64_t v) { __atomic_store_n(p, v, __ATOMIC_SEQ_CST); }
static inline void ant_fence_acquire(void) { __atomic_thread_fence(__ATOMIC_ACQUIRE); }
static inline void ant_fence_release(void) { __atomic_thread_fence(__ATOMIC_RELEASE); }
/// Replace *p with v if it still holds expected; 1 when it did.
static inline int ant_atomic_cas64(uint64_t *p, uint64_t expected, uint64_t v) {
    return __atomic_compare_exchange_n(p, &expected, v, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
}

/// The CPUs this process may use, and how many of them run at 70% or more of the fastest one's speed (the big cores).
void ant_cpu_topology(int *cpus, int *big);
/// How many of `n` CPU speeds, fastest first, run at 70% or more of the first (the big cores).
int ant_big_cores(const long *speed, int n);
/// The slowest CPU's speed in percent of the fastest one's (Linux and Android; 0 elsewhere).
int ant_cpu_slowest_percent(void);
// CPUs the cgroup CPU quota allows (0: none), from a /proc/self/cgroup style file and a cgroup root such as
// /sys/fs/cgroup; and cpus capped by such a quota, rounded up. ant_cpu_topology applies them on Linux.
double ant_cgroup_quota_at(const char *proc_cgroup, const char *root);
int ant_cpu_budget(int cpus, double quota);
// The pool ant_cpu_topology reports: cpus capped by the quota, and the big cores (from ant_big_cores) within that cap.
// A quota under the big count leaves only big cores; with no quota the 70% cut alone decides.
void ant_cpu_share(int cpus, int big, double quota, int *budget, int *big_cores);
// Throttling of the cgroup on the process's path with the most throttled periods, from cpu.stat (v2: nr_throttled, throttled_usec; v1:
// nr_throttled, throttled_time in ns): the periods throttled and the time in microseconds. 0 when nothing reads.
int ant_cgroup_throttle_at(const char *proc_cgroup, const char *root, uint64_t *periods, uint64_t *usec);
// The quota ant_cpu_topology found for this process (0: none, or not Linux).
double ant_cpu_quota(void);
/// The device's physical memory in bytes, or 0 when the system does not say.
uint64_t ant_physical_memory(void);
/// Physical cores among the big CPUs (hardware threads of one core count once).
int ant_cpu_big_cores(void);

/// Instruction sets with their own kernels. Scalar is the portable reference every other set must match.
typedef enum ant_isa {
    ANT_ISA_SCALAR,
    ANT_ISA_NEON,
    ANT_ISA_DOTPROD,
    ANT_ISA_I8MM,
    ANT_ISA_AVX2,
    ANT_ISA_AVXVNNI,
    ANT_ISA_AVX512,
    /// SME2 with 256-bit or 512-bit streaming vectors: SMOPA for the per-row products (and FMOPA for ViT GEMMs),
    /// dotprod on Apple Silicon or SMMLA elsewhere for the rest. Default on Apple Silicon; on other SoCs runs only
    /// where ANT_ISA names it.
    ANT_ISA_SME2,
    ANT_ISA_COUNT
} ant_isa;

/// The best instruction set this CPU and its OS run, detected once (SME2 on Apple Silicon, non-SME2 elsewhere);
/// ANT_ISA (a name ant_isa_name gives) picks another one this CPU runs for the whole process.
ant_isa ant_cpu_isa(void);
/// The kernel set's name ("scalar", "neon", "dotprod", "i8mm", "avx2", "avxvnni", "avx512", "sme2"), and the set a name
/// names (-1 for none).
const char *ant_isa_name(ant_isa isa);
int ant_isa_named(const char *name);
/// The decoder's causal attention takes its direct form while one key-value head's keys and values, (p0 + T) x D x 2
/// floats, fit in this many bytes, and its tiled form past that (default 1 MiB). Both forms give the same bits.
void ant_set_attention_direct_bytes(size_t bytes);
size_t ant_attention_direct_bytes(void);

/// Block-scaled weights (Q4: 64 code bytes per group of four rows and 32 inputs, Q8: 128; fp16 scales [rows / 4][nb][4])
/// times Q8 activation rows (ant_kernels.quantize_rows). xt and xst: the rows as ant_kernels.transpose leaves them, or
/// NULL. y[j][rows] for rows j < n, groups [g0, g1). A row's sum runs over the blocks in chunks of 32, each chunk's
/// sum added to y, whatever n is: a row's result never depends on how many rows share the call.
typedef void (*ant_block_mul_fn)(const void *codes, const uint16_t *scales, int nb, int rows, const int8_t *xq, const float *xs,
                                 const uint8_t *xt, const float *xst, int n, int cols, float *y, int g0, int g1);
/// Rows [t0, t1) of x [n][K] to int8 with one scale per row in the per-row product's tiles; the last tile's missing
/// rows zero.
typedef void (*ant_i8_quant_fn)(const float *x, int n, int K, int t0, int t1, int8_t *out, float *xs);
/// y[t][rows] = W x[t] (+ bias) for panels [g0, g1) of eight rows, integer sums over all of K.
typedef void (*ant_i8_mul_fn)(const int8_t *wp, const float *ws, const float *bias, int rows, int K, const int8_t *xp, const float *xs,
                              int n, float *y, int g0, int g1);
/// The same with activation scales per KB inputs (xs [n][K / KB]).
typedef void (*ant_i8b_quant_fn)(const float *x, int n, int K, int KB, int bytes, int t0, int t1, int8_t *out, float *xs);
typedef void (*ant_i8b_mul_fn)(const int8_t *wp, const float *ws, const float *bias, int rows, int K, int KB, const int8_t *xp,
                               const float *xs, int n, float *y, int g0, int g1);

typedef struct ant_positions ant_positions;
/// A convolution of an image network (defined with the image kernels below).
struct ant_conv;

/// One instruction set's kernels. Integer results match the scalar set's exactly; float results match it to the
/// last bit or to rounding, kernel by kernel. That holds for finite inputs: from a NaN or an infinity every set returns
/// a defined result, not necessarily the same one.
typedef struct ant_kernels {
    ant_isa isa;

    /// Rows [j0, j1) of x [rows][cols] to int8 per 32 inputs, scale amax / (127 x 16).
    void (*quantize_rows)(const float *x, int cols, int j0, int j1, int8_t *codes, float *scales);
    ant_block_mul_fn q4_mul, q8_mul;
    /// Rows per tile of the transposed activations q4_mul and q8_mul read (0: none). transpose and quantize_tiles
    /// write xt [rows][cols] bytes and xst [2 rows][cols / 32] floats, rows rounded up to whole tiles.
    int tile_rows;
    void (*transpose)(const int8_t *xq, const float *xs, int n, int cols, uint8_t *xt, float *xst);
    /// Tiles [t0, t1) of x quantized (quantize_rows) and transposed (transpose).
    void (*quantize_tiles)(const float *x, int n, int cols, int t0, int t1, int8_t *xq, float *xs, uint8_t *xt, float *xst);

    /// The subsampler: 3x3 stride-2 convolution of the mel [n][mels] to C channels with ReLU, then a depthwise 3x3
    /// stride-2 one, rows [t0, t1) of its output [T2][F2][C]; and the depthwise one alone.
    void (*sub_conv0_dw)(const float *mel, int n, int mels, const float *w0, const float *b0, const float *wd, const float *bd, int C,
                         float *out, int t0, int t1);
    void (*sub_dw)(const float *in, int T, int F, const float *w, const float *b, int C, float *out, int t0, int t1);
    /// LayerNorm over n (a multiple of 4); x += a h first in add_layer_norm. y may alias x.
    void (*layer_norm)(const float *x, const float *w, const float *b, float *y, int n, float eps);
    void (*add_layer_norm)(float *x, const float *h, float a, const float *w, const float *b, float *y, int n, float eps);
    /// y[t][c] = a[t][c] sigmoid(a[t][W + c]); W a multiple of 4.
    void (*glu)(const float *a, float *y, int T, int W);
    /// Depthwise convolution over time (K taps, zero padding K / 2), then SiLU, channels [c0, c1) (multiples of 4).
    void (*dwconv_silu)(const float *x, int T, int W, const float *w, const float *b, int K, float *y, int c0, int c1);
    /// SiLU in place, n a multiple of 4.
    void (*silu)(float *x, int n);
    /// Relative-position attention of head h in f32 (work: ant_rel_attention_work floats).
    void (*rel_attention)(const float *qkv, int T, int Tk, int W, int D, const float *u, const float *v, const float *rel, int F,
                          float scale, float *work, float *out, int h);

    /// The per-row int8 product in eight-row panels (ant_i8_pack, then ant_i8_panels8 when i8_bytes is 8).
    int i8_bytes;
    ant_i8_quant_fn i8_quantize;
    ant_i8_mul_fn i8_mul;
    /// i8_mul for panels whose codes are all within +-8 (a Q4 matrix kept exactly).
    ant_i8_mul_fn i8_mul_small;
    /// i8_mul over a Q6C matrix as its file holds it (wp: eight-row panels of 48-byte tiles, ant_q6_panel), the same bits
    /// as i8_mul over the same codes.
    ant_i8_mul_fn i6_mul;
    /// i8_mul_small over K in blocks of KS inputs (KS a multiple of 128 dividing K), or NULL where that is no faster.
    void (*i8_mul_small_ks)(const int8_t *wp, const float *ws, const float *bias, int rows, int K, int KS, const int8_t *xp,
                            const float *xs, int n, float *y, int g0, int g1);
    ant_i8b_quant_fn i8b_quantize;
    ant_i8b_mul_fn i8b_mul;
    /// i8b_mul (KB 32, i8b_quantize's four-byte tiles) on panels that keep a weight scale per 32 inputs
    /// (ant_i8_pack_blocks: ws [rows / 8][K / 32][8]): per block the int32 sum times weight scale x activation scale,
    /// chunks of 32 blocks summed, the bias added last, the same floats as q8_mul on the matrix and then the bias.
    /// NULL where the block kernels are as fast unpacked.
    ant_i8b_mul_fn i8w_mul;
    /// Four-byte tiles from fused passes: SiLU then quantize (x unchanged); LayerNorm (after x += a h when add) then
    /// quantize; the residual LayerNorm kept in x then the next LayerNorm quantized; the subsampler's convolutions.
    void (*i8_quantize_silu)(const float *x, int n, int K, int t0, int t1, int8_t *out, float *xs);
    void (*ln_quantize)(float *x, const float *h, float a, int add, const float *w, const float *b, int n, int W, float eps, int t0,
                        int t1, int8_t *out, float *xs);
    void (*ln2_quantize)(float *x, const float *h, float a, const float *w1, const float *b1, const float *w2, const float *b2, int n,
                         int W, float eps, int t0, int t1, int8_t *out, float *xs);
    void (*sub_conv0_dw_q)(const float *mel, int n, int mels, const float *w0, const float *b0, const float *wd, const float *bd,
                           int C, int8_t *q, float *qs, int t0, int t1);
    void (*sub_dw_q)(const float *in, int T, int F, const float *w, const float *b, int C, int8_t *q, float *qs, int t0, int t1, int T2);
    /// Relative-position attention with int8 score products: per head (keys, positions, V), then query rows [i0, i1)
    /// (i0 a multiple of 8, i1 a multiple of 8 or T: the last tile of a range is zero-padded). work:
    /// ant_rel_attention_i8_work bytes per head.
    void (*rel_attention_prep)(const float *qkv, int T, int Tk, int W, int D, const float *rel, int F, void *work, int h);
    void (*rel_attention_rows)(const float *qkv, int T, int Tk, int W, int D, const float *u, const float *v, float scale, void *work,
                               float *out, int h, int i0, int i1);

    /// The VNNI per-row product in 16-row panels (ant_x86_i8_pack): activations unsigned (+ 128) with a scale per G inputs.
    void (*x86_i8_quantize)(const float *x, int K, int G, int t0, int t1, uint8_t *out, float *xs);
    void (*x86_i8_mul)(const int8_t *wp, const float *ws, const int32_t *corr, const float *bias, int rows, int K, int G,
                       const uint8_t *xu, const float *xs, int n, float *y, int ldy, int p0, int p1);
    /// The per-row product with signed activations (x86_i8s_quantize: no + 128) and corr 0: the same sums as x86_i8_mul,
    /// on every x86 level (AVX2 through |w| * (x with w's sign)). Q8C without VNNI.
    void (*x86_i8s_quantize)(const float *x, int K, int G, int t0, int t1, int8_t *out, float *xs);
    void (*x86_i8s_mul)(const int8_t *wp, const float *ws, const int32_t *corr, const float *bias, int rows, int K, int G,
                        const int8_t *xq, const float *xs, int n, float *y, int ldy, int p0, int p1);
    /// x86_i8_mul and x86_i8s_mul over Q6C units (ant_x86_q6_repack) with one activation group over all of K, each unit
    /// unpacked in the product loop: the same sums, the same bits.
    void (*x86_i6_mul)(const uint8_t *units, const float *ws, const int32_t *corr, const float *bias, int rows, int K,
                       const uint8_t *xu, const float *xs, int n, float *y, int ldy, int p0, int p1);
    void (*x86_i6s_mul)(const uint8_t *units, const float *ws, const int32_t *corr, const float *bias, int rows, int K,
                        const int8_t *xq, const float *xs, int n, float *y, int ldy, int p0, int p1);
    /// The block-scaled product in 16-row panels (ant_x86_b8_pack): activations as quantize_rows leaves them, + 128.
    void (*x86_b8_quantize)(const float *x, int cols, int j0, int j1, uint8_t *codes, float *scales);
    void (*x86_b8_mul)(const int8_t *wp, const float *ws, const int32_t *corr, const float *bias, int rows, int K, const uint8_t *xu,
                       const float *xs, int n, float *y, int p0, int p1);
    /// Q4 in 16-row panels, four bits a code (ant_x86_b4_pack): the activations as quantize_rows leaves them, with each
    /// row's block sums (x86_b4_quantize, sums [n][K / 32]). q4_mul's results to the bit, panels [p0, p1).
    void (*x86_b4_quantize)(const float *x, int cols, int j0, int j1, int8_t *codes, float *scales, int32_t *sums);
    void (*x86_b4_mul)(const uint8_t *wp, const uint16_t *ws, int rows, int K, const int8_t *xq, const float *xs, const int32_t *sums,
                       int n, float *y, int p0, int p1);
    /// Relative-position attention of head h with int8 score products on x86_i8_mul, a scale per `group` inputs of
    /// the queries (0: per head). The position rows' panels come from `positions` once built there (NULL: every call).
    void (*x86_rel_attention)(const float *qkv, int T, int Tk, int W, int D, const float *u, const float *v, const float *rel, int F,
                              float scale, float *out, int h, int group, ant_positions *positions);
    /// GELU with erf, 0.5 x (1 + erf(x / sqrt 2)), in place over n values.
    void (*gelu)(float *x, int n);
    /// A text encoder's self-attention: head h of qkv [T][3 W], query rows [i0, i1) over all T keys, into out [T][W].
    /// One arithmetic on every set, to the bit: q and k int8 per row (scale amax / 127, the quantizers' rounding), each
    /// score (float) dot x (key scale x query scale) times `scale`; softmax on ant_exp over the first T & ~3 keys, its sum
    /// in four lanes (key mod 4) added pairwise, then the rest by a correctly rounded e^x (ant_expf) in key order, each probability times 1 / sum (the
    /// rest divided by it); each output one fma chain over the keys in order. work: ant_text_attention_work bytes.
    void (*text_attention)(const float *qkv, int T, int W, int D, float scale, void *work, float *out, int h, int i0, int i1);
    /// The windowed layers' self-attention: head h of a span's qkv [T][3 W], query rows [i0, i1), each over the keys
    /// within `window` of it on each side, into out [T][W]. Each query's row is to the bit what text_attention gives
    /// it on a span of exactly its keys (qkv and out moved to its first key); the block's keys and queries are
    /// quantized and its scores taken once. work: ant_text_window_work bytes.
    void (*text_window_attention)(const float *qkv, int T, int W, int D, float scale, int window, void *work, float *out, int h,
                                  int i0, int i1);
    /// The text encoder's LayerNorms and x86 block-scaled product in the reference's order on every set: the lanes'
    /// sums added pairwise; the blocks in chunks of 32, each chunk's sum added to the row's, the bias last. (The shared
    /// layer_norm and x86_b8_mul keep their order until the models gated on them are gated again.)
    void (*text_layer_norm)(const float *x, const float *w, const float *b, float *y, int n, float eps);
    void (*text_add_layer_norm)(float *x, const float *h, float a, const float *w, const float *b, float *y, int n, float eps);
    void (*text_b8_mul)(const int8_t *wp, const float *ws, const int32_t *corr, const float *bias, int rows, int K, const uint8_t *xu,
                        const float *xs, int n, float *y, int p0, int p1);

    /// The decoder (family 4), every set from one source in four-lane steps, so every set matches the scalar one to the
    /// last bit. RMSNorm over n (a multiple of 4), x += a h first in add_rms_norm; y may alias x.
    void (*rms_norm)(const float *x, const float *w, float *y, int n, float eps);
    void (*add_rms_norm)(float *x, const float *h, float a, const float *w, float *y, int n, float eps);
    /// Rotate-half RoPE in place on `heads` rows of D (a multiple of 8) at x + i ld: x cos + rotate(x) sin, cs the
    /// position's D cosines then D sines.
    void (*rope)(float *x, int heads, int ld, int D, const float *cs);
    /// y[t][c] = SiLU(a[t][c]) a[t][F + c], F a multiple of 4.
    void (*swiglu)(const float *a, float *y, int T, int F);
    /// Causal attention of the G query heads sharing one key-value head: head g of query row t < T at q + t ldq + g D
    /// (position p0 + t) attends to key and value rows p <= p0 + t at k + p ldk and v + p ldk, into out + t ldo + g D;
    /// D a multiple of 8; work: 8 (p0 + T) floats, or NULL for the calling thread's ant_scratch slot 4.
    void (*causal_attention)(const float *q, int ldq, int T, int p0, int G, const float *k, const float *v, int ldk, int D,
                             float scale, float *work, float *out, int ldo);

    /// An image network's kernels (Vision.swift), as the functions of the same names below describe them. On arm64
    /// every set holds those functions themselves. On x86 every set does the dot product lane's operations in its
    /// order, so all of them give its bits: activations per KB inputs (KB > 0) or per pixel in four-byte tiles, each
    /// block's int32 sum times its scale added in order, depthwise and small convolutions as one fma chain per output
    /// over the taps. The x86 sets' int8 products for it are img_*, the scalar set's to the bit; NULL elsewhere, where an
    /// image network takes i8_quantize, i8_mul, i8b_quantize and i8b_mul.
    void (*conv_run)(const struct ant_conv *c, int p0, int p1, int g0, int g1, void *scratch);
    void (*dw_conv)(const float *in, int H, int W, int C, int k, int stride, int pad, const float *w, const float *bias, int relu,
                    const float *res, float *out, int OH, int OW, int oy0, int oy1, int c0, int c1);
    void (*dw_conv_h)(const void *in, int H, int W, int C, int k, int stride, int pad, const float *w, const float *bias, int relu,
                      const float *res, float *out, int OH, int OW, int oy0, int oy1, int c0, int c1);
    void (*dw_conv_q)(const void *in, int type, int H, int W, int C, int k, int stride, int pad, const float *w, const float *bias,
                      int relu, int OH, int OW, int oy0, int oy1, float *rowbuf, const struct ant_conv *c, int8_t *xq, float *xs);
    void (*conv_f32_small)(const float *in, int H, int W, int C, int k, int stride, int pad, const float *wT, const float *bias,
                           int cout, int relu, float *out, int OW, int oy0, int oy1);
    void (*gemv_i8f)(const int8_t *w, const float *ws, const float *bias, const float *x, int n, int K, float *y, int r0, int r1);
    void (*mean_pool)(const float *in, int n, int C, float *out, int c0, int c1);
    void (*normalize_pixels)(const float *pix, int n, int C, const float *mul, const float *add, float *out, int p0, int p1);
    ant_i8_quant_fn img_i8_quantize;
    ant_i8_mul_fn img_i8_mul;
    ant_i8b_quant_fn img_i8b_quantize;
    ant_i8b_mul_fn img_i8b_mul;
} ant_kernels;

/// Position rows' panels for x86_rel_attention, per (rel, head, T, group), at most `entries` of them: owned by the
/// weights `rel` points into and freed with them. NULL when memory runs out.
ant_positions *ant_positions_new(int entries);
void ant_positions_free(ant_positions *p);

/// The kernels of `isa`, or NULL when this CPU or this build can't run them.
const ant_kernels *ant_kernels_for(ant_isa isa);

size_t ant_rel_attention_work(int T, int Tk, int D);
/// Bytes of work text_attention takes for T rows of head width D and at most `rows` query rows per call.
size_t ant_text_attention_work(int T, int D, int rows);
/// Bytes of work text_window_attention takes for head width D, `window` keys each side and at most `rows` query rows.
size_t ant_text_window_work(int D, int window, int rows);
#if defined(__wasm__)
/// WEB PROTOTYPE: text_attention's items [a, b) of heads x query blocks (item i: head i / nb, rows from (i % nb) qb, its
/// own `work` bytes at base + i work), on the page's kernel threads when it has them.
void ant_wasm_text_attention_items(const float *qkv, int T, int W, int D, float scale, int nb, int qb, size_t work, void *base, float *out,
                                   int a, int b);
/// WEB PROTOTYPE: the decoder's causal attention as one job of items [0, KV x blocks) on the page's kernel threads: item
/// i is key-value head i % KV over query rows [r0, r0 + block) with r0 = (blocks - 1 - i / KV) block (the last blocks,
/// the longest, first), each one causal_attention call, so the same bits as the calls one after another. Only where
/// ant_par_threads() > 1.
void ant_wasm_causal_attention(const float *qkv, int stride, int rows, int position, int G, int KV, const float *k, const float *v,
                               int capacity, int D, float scale, float *out, int ldo, int block);
/// WEB PROTOTYPE: text_attention for `spans` sequences of rows (sequence s: count[s] rows from start[s] of qkv [rows][3 W]
/// into out [rows][W]), every sequence's heads x query blocks in one job on the page's kernel threads when it has them.
void ant_wasm_text_attention_spans(const float *qkv, const int32_t *start, const int32_t *count, int spans, int W, int heads, float scale,
                                   int qb, float *out);
/// WEB PROTOTYPE: the text encoder's LayerNorms over n rows of width W, on the page's kernel threads when it has them:
/// per row x += a h (add) and its LayerNorm (w, b) into y, or the LayerNorm of x into y; then with w2 a second LayerNorm
/// (w2, b2) of x into y2.
void ant_wasm_text_norm(float *x, const float *h, float a, int add, const float *w, const float *b, float *y, const float *w2,
                        const float *b2, float *y2, int n, int W, float eps);
#endif
size_t ant_rel_attention_i8_work(int T, int Tk, int D);

/// fp16 bits to float.
float ant_half(uint16_t h);
/// x[0..n) as their softmax in place: the largest subtracted, e^x by ant_expf, added in order, each divided by the sum.
void ant_softmax(float *x, int n);
/// tanh of x[0..n) in place, as (1 - e^-2|x|) / (1 + e^-2|x|) with its sign, e^x by ant_expf.
void ant_tanh(float *x, int n);
/// Row `row` of a Q4 (q8 = 0) or Q8 matrix of nb 32-blocks as floats, times mul: an embedding lookup.
void ant_dequant_row(const void *codes, const uint16_t *scales, int nb, int q8, int row, float mul, float *out);
/// Rows [r0, r1) of a Q4 (q8 = 0) or Q8 matrix into eight-row panels [rows / 8][K / 4][8][4] with one scale per row; a
/// row whose blocks share one scale keeps its codes, others are requantized. Returns the largest code magnitude (8 for
/// Q4 codes kept as they are).
/// The decode step's LSTM cell over gates g [i | f | g | o][H]: c = f c_prev + i tanh(g), h = o tanh(c), with sigmoid and
/// tanh from ant_sigmoidf and ant_tanhf, the same bits on every platform (no libm exp or tanh).
void ant_lstm_cell(const float *g, const float *c_prev, int H, float *c, float *h);
/// 1 / (1 + e^-v), within one float ulp, the same bits on every platform.
float ant_sigmoidf(float v);
/// tanh(v), within one float ulp, the same bits on every platform.
float ant_tanhf(float v);
/// erf(v), rounded to nearest, the same bits on every platform (no libm erff, whose last bit differs between them).
float ant_erff(float v);
int ant_i8_pack(const void *codes, const uint16_t *scales, int q8, int rows, int K, int8_t *out, float *ws, int r0, int r1);
/// Rows [r0, r1) of a Q8 matrix into ant_i8_pack's panels with its codes as stored, and its block scales as floats
/// ws [rows / 8][K / 32][8], for i8w_mul.
void ant_i8_pack_blocks(const void *codes, const uint16_t *scales, int rows, int K, int8_t *out, float *ws, int r0, int r1);
/// Rows [r0, r1) of int8 weights [rows][K] into ant_i8_pack's panels.
void ant_i8_pack_rows(const int8_t *w, int rows, int K, int8_t *out, int r0, int r1);
/// Rows [r0, r1) as row-major codes out[r][K] and a scale each, as ant_i8_pack makes them (the GPU backend's weights).
void ant_i8_rows(const void *codes, const uint16_t *scales, int q8, int K, int8_t *out, float *ws, int r0, int r1);
/// Panels [g0, g1) of four bytes per row and step to eight, in place (SMMLA's layout).
void ant_i8_panels8(int8_t *wp, int K, int g0, int g1);
/// Panels [g0, g1) of eight bytes per row and step (a Q8C file's) into ant_i8_pack's four, out of place.
/// Q6C: one eight-row panel of K / 8 tiles of 48 bytes (64 six-bit codes, the low nibbles of codes j and j + 32 in
/// byte j < 32, the top two bits of codes i, i + 16, i + 32 and i + 48 in byte 32 + i) as int8 in the per-row product's
/// layout: eight-byte tiles when bytes is 8 (the file's 8x8 order), four-byte ones when 4.
void ant_q6_panel(const uint8_t *tiles, int K, int bytes, int8_t *out);
/// Q6C's code `index` of row r (0 to K - 1) of a matrix's panels, for the embedding's row lookup.
int ant_q6_code(const uint8_t *codes, int K, int r, int index);
/// i6_mul through `mul`: each panel of [g0, g1) unpacked by ant_q6_panel into the calling thread's ant_scratch slot 5.
void ant_i6_by_panels(ant_i8_mul_fn mul, int bytes, const int8_t *wp, const float *ws, const float *bias, int rows, int K,
                      const int8_t *xp, const float *xs, int n, float *y, int g0, int g1);
void ant_i8_panels4(const int8_t *src, int K, int8_t *out, int g0, int g1);
// ant_i8_panels4 over the panels in place: each 64-byte tile goes through a copy, so the file's bytes are the only copy.
void ant_i8_panels4_inplace(int8_t *codes, int K, int g0, int g1);
/// Whether every row's 32-blocks share one scale.
int ant_x86_i8_uniform(const uint16_t *scales, int rows, int nb);
/// Rows [r0, r1) (multiples of 16) into 16-row panels [rows / 16][K / 4][16][4], a scale per row and corr[K / G][rows]
/// (-128 x the code sum of each G inputs).
void ant_x86_i8_pack(const void *codes, const uint16_t *scales, int q8, int rows, int K, int G, int8_t *out, float *ws, int32_t *corr,
                     int r0, int r1);
/// x86 Q6C: the 16-row panels [p0, p1)'s scales and corrections (-128 x each row's code sum when offset), rows past the
/// matrix's zero, from the file's six-bit codes, which stay as they are.
void ant_x86_q6c_prep(const uint8_t *codes, const float *scales, int rows, int K, int offset, float *ws, int32_t *corr, int p0, int p1);
/// x86 Q6C: 16-row panels [p0, p1) of the file's codes as x86_i6_mul reads them, at out + p * K * 12: per panel, K / 4
/// units of 48 bytes, each the 64 codes the eight-bit panel holds for four inputs (row * 4 + input) in Q6C's tile
/// packing. Rows past the matrix hold code 0.
void ant_x86_q6_repack(const uint8_t *codes, int rows, int K, uint8_t *out, int p0, int p1);
/// The units of panels [p0, p1) as eight-bit panels at out (panel p0 first).
void ant_x86_q6_unpack(const uint8_t *units, int K, int8_t *out, int p0, int p1);
/// x86_i8_mul or x86_i8s_mul (xq unsigned or signed to match) over Q6C units' panels [p0, p1), unpacked into the
/// calling thread's ant_scratch slot 5: the reference's x86_i6_mul. rows: the padded rows ws, corr and y hold.
typedef void (*ant_x86_i8_mul_fn)(const int8_t *wp, const float *ws, const int32_t *corr, const float *bias, int rows, int K, int G,
                                  const void *xq, const float *xs, int n, float *y, int ldy, int p0, int p1);
void ant_x86_i6_mul(ant_x86_i8_mul_fn mul, const uint8_t *units, const float *ws, const int32_t *corr, const float *bias, int rows, int K,
                    const void *xq, const float *xs, int n, float *y, int ldy, int p0, int p1);
/// Panels [p0, p1) of 16 rows of a Q8C matrix (eight-row panels of eight-byte tiles, a scale per row) into
/// ant_x86_i8_pack's layout with one activation group over all of K. With offset (x86_i8_mul's unsigned activations)
/// corr[r] = -128 * the row's codes, else 0 (x86_i8s_mul). Rows from `rows` up to the last panel's end are zero, with a
/// zero scale.
void ant_x86_q8c_pack(const int8_t *codes, const float *scales, int rows, int K, int offset, int8_t *out, float *ws, int32_t *corr, int p0,
                      int p1);
/// Panels [p0, p1) of 16 rows in the block-scaled layout [rows / 16][K / 32][8][16][4], a scale and a correction per
/// row and block.
void ant_x86_b8_pack(const void *codes, const uint16_t *scales, int q8, int rows, int K, int8_t *out, float *ws, int32_t *corr,
                     int p0, int p1);
/// Panels [p0, p1) of a Q4 matrix's 16 rows (four groups) for x86_b4_mul, four bits a code: per panel and block, four
/// 64-byte pieces [q][16 rows][4], byte k of piece q holding input dword q in its low nibble and dword q + 4 in its high
/// one, each nibble's top bit flipped (u = code / 16 + 8, 0 to 15); the fp16 scales as [panel][block][16].
void ant_x86_b4_pack(const uint8_t *codes, const uint16_t *scales, int K, uint8_t *out, uint16_t *ws, int p0, int p1);

/// The activation an image kernel applies after its sums: the `relu` argument and field of every vision kernel on
/// every set. No other value is valid: Vision.swift refuses it at load (AntKernelsError), before a kernel sees it.
typedef enum ant_act {
    ANT_ACT_NONE = 0,
    ANT_ACT_RELU = 1,
    /// min(max(x, 0), 6)
    ANT_ACT_RELU6 = 2,
} ant_act;

/// Image models in NHWC (vision.c, Vision.swift). The functions below are arm64's; each kernel set holds its own in
/// ant_kernels (conv_run and the rest). A convolution on the per-row int8 product: input
/// [H][W][C], output [OH][OW][rows], weights packed from [rows][K] with K = kh * kw * C (taps, then channels) padded to a
/// multiple of 8. Activations quantized per pixel, or per KB inputs when KB > 0, in tiles of `bytes` per row and step.
/// Then the activation (relu, an ant_act), then the residual [OH][OW][rows] added, when given; with `after` (f32 output
/// only, no hout or qnext), the residual first and the activation on the sum.
typedef struct ant_conv {
    const float *in; int H, W, C;
    int kh, kw, stride, pad, OH, OW;
    const int8_t *wp; const float *ws, *bias; int rows, K;
    const float *res; int relu;
    float *out;
    int bytes, KB;
    ant_i8_quant_fn quant; ant_i8b_quant_fn quantb;
    ant_i8_mul_fn mul; ant_i8b_mul_fn mulb;
    /// The input already quantized for this convolution (ant_dw_conv_q), or NULL. Only for 1x1 convolutions.
    const int8_t *pxq; const float *pxs;
    /// Output as bfloat16 into hout instead of f32 into out.
    void *hout;
    /// Output quantized straight into the input tiles (qx, qs) of the 1x1 convolution qnext, its only reader. Needs
    /// every channel panel in one call.
    const struct ant_conv *qnext; int8_t *qx; float *qs;
    /// The activation on conv + residual, a ResNet block's relu(conv + residual) (vision word 20), not before the residual.
    int after;
    /// The input quantized once, per pixel in blocks of KB ([H * W] rows of C codes in the product's tiles, then C / KB
    /// scales per pixel), or NULL. Patches then gather their codes and scales from it instead of quantizing their own:
    /// the same bytes, as each of a patch's blocks is one pixel's block when C is a multiple of KB.
    const int8_t *iq; const float *is;
} ant_conv;
/// Scratch bytes for ant_conv_run over up to `block` pixels.
size_t ant_conv_scratch(const ant_conv *c, int block);
/// The codes and scales of output pixels [p0, p0 + n) gathered from c->iq and c->is into the product's tiles, the last
/// tile's rows past n zeroed as the block quantizer leaves them.
void ant_conv_patches_qb(const ant_conv *c, int p0, int n, int8_t *xq, float *xs);
/// Output pixels [p0, p1) and channel panels [g0, g1) of a convolution.
void ant_conv_run(const ant_conv *c, int p0, int p1, int g0, int g1, void *scratch);
/// Output rows [oy0, oy1) and channels [c0, c1) of a depthwise convolution, weights [k * k][C], C, c0 and c1 multiples
/// of 4; then ReLU, then the residual. _h reads bfloat16.
void ant_dw_conv(const float *in, int H, int W, int C, int k, int stride, int pad, const float *w, const float *bias, int relu,
                 const float *res, float *out, int OH, int OW, int oy0, int oy1, int c0, int c1);
void ant_dw_conv_h(const void *in, int H, int W, int C, int k, int stride, int pad, const float *w, const float *bias, int relu,
                   const float *res, float *out, int OH, int OW, int oy0, int oy1, int c0, int c1);
/// ant_dw_conv over whole output rows into rowbuf, quantized from there into the 1x1 convolution c's tiles. type: 0
/// f32 input, 1 bfloat16.
void ant_dw_conv_q(const void *in, int type, int H, int W, int C, int k, int stride, int pad, const float *w, const float *bias,
                   int relu, int OH, int OW, int oy0, int oy1, float *rowbuf, const ant_conv *c, int8_t *xq, float *xs);
/// Output rows [oy0, oy1) of a convolution on few input channels in f32: weights [K][cout], cout a multiple of 8, then
/// ReLU.
void ant_conv_f32_small(const float *in, int H, int W, int C, int k, int stride, int pad, const float *wT, const float *bias,
                        int cout, int relu, float *out, int OW, int oy0, int oy1);
/// The Armv8.0 product in the c16 layout: weights [rows / 4][K / 16][4][16], activations [n / 4][K / 16][4][16].
void ant_i8_pack_c16(const int8_t *w, int rows, int K, int8_t *out);
void ant_i8_quantize_c16(const float *x, int n, int K, int t0, int t1, int8_t *out, float *xs);
void ant_i8_mul_c16(const int8_t *wp, const float *ws, const float *bias, int rows, int K, const int8_t *xp, const float *xs, int n,
                    float *y, int g0, int g1);
/// Rows [r0, r1) of y = W x + bias in f32 over the first n inputs, W int8 [rows][K] with a scale per row.
void ant_gemv_i8f(const int8_t *w, const float *ws, const float *bias, const float *x, int n, int K, float *y, int r0, int r1);
/// Channels [c0, c1) of the mean over n pixels of in [n][C]; c0 and c1 multiples of 4.
void ant_mean_pool(const float *in, int n, int C, float *out, int c0, int c1);
/// Pixels [p0, p1) of in [pixels][C] times one gate per channel g [C] (squeeze and excite); C a multiple of 4.
void ant_gate(const float *in, const float *g, int C, float *out, int p0, int p1);
/// Output rows [oy0, oy1) of in [H][W][C] repeated f times along both sides, plus res when not null; C a multiple of 4.
void ant_upsample(const float *in, int H, int W, int C, int f, const float *res, float *out, int oy0, int oy1);
/// out = pix * mul[c] + add[c] over pixels [p0, p1) of C channels.
void ant_normalize_pixels(const float *pix, int n, int C, const float *mul, const float *add, float *out, int p0, int p1);
#if defined(__wasm__)
/// WEB PROTOTYPE: VisionNet's parallel loops as items the page's kernel threads can run (wasm has no Swift threads), each
/// the body Vision.swift runs on native threads. `me` is the thread, which picks its slot of scratch.
enum { ANT_VJOB_CONV = 19, ANT_VJOB_NORM = 20, ANT_VJOB_DW = 21, ANT_VJOB_SMALL = 22, ANT_VJOB_STEM = 23, ANT_VJOB_DWQ = 24 };
/// Items: blocks x channel groups.
typedef struct { const ant_conv *conv; int n, block, groups, panels; uint8_t *scratch; size_t stride; } ant_vjob_conv;
/// Items: image rows of `rows`.
typedef struct { const float *pix; int n, C, rows; const float *mul, *add; float *out; } ant_vjob_norm;
/// Items: (output row, channel group) pairs, row major. half: bfloat16 input.
typedef struct {
    const void *src; int half, ih, iw, cout, k, stride, pad; const float *w, *b; int relu; const float *res; float *out; int oh, ow, groups, dwGroup;
} ant_vjob_dw;
/// Items: output rows of ant_conv_f32_small.
typedef struct { const float *src; int ih, iw, cin, k, stride, pad; const float *w, *bias; int cout, relu; float *out; int ow; } ant_vjob_small;
/// Items: bands of `band` output rows of the convolution, each computing the stem rows it reads into the thread's buffer.
typedef struct {
    ant_vjob_small stem; int stemOH; const ant_conv *conv; int oh, ow, chunk, band; uint8_t *bandbuf; size_t bandStride; uint8_t *scratch;
    size_t stride;
} ant_vjob_stem;
/// Items: output rows of a depthwise convolution quantized into the 1x1 convolution's tiles.
typedef struct {
    const void *src; int half, ih, iw, cout, k, stride, pad; const float *w, *b; int relu, oh, ow; const ant_conv *conv; int8_t *qx; float *qs;
    uint8_t *scratch; size_t rowStride;
} ant_vjob_dwq;
void ant_vision_items(int op, const void *ctx, int a, int b, int me);
/// Items [a, b) of `op` on the page's kernel threads when it has them, here otherwise.
void ant_wasm_vision(int op, const void *ctx, int a, int b);
/// The page's kernel threads, this one included: 1 without them.
int ant_par_threads(void);
#endif

/// Waveform networks (audio.c), tensors [frames][channels]. Rows [t0, t1) of a convolution's windows over channels
/// [c0, c0 + cg) of x [T][C]: kernel frames from t * stride - pad_left, zero outside x, each row [kernel][cg].
void ant_audio_windows(const float *x, int T, int C, int kernel, int stride, int pad_left, int c0, int cg, int t0, int t1,
                       float *rows);
/// Output frames [t0, t1) of a convolution in f32 over x [T][C]: weights [groups][kernel][C / groups][cout / groups], zero
/// outside x.
void ant_audio_conv_f32(const float *x, int T, int C, const float *w, const float *b, int cout, int groups, int kernel,
                        int stride, int pad_left, int t0, int t1, float *y);
/// Each channel's sum and sum of squares over frames [t0, t1) of x [T][C], in double.
void ant_audio_channel_sums(const float *x, int C, int t0, int t1, double *sum, double *squares);
/// y = x * scale[c] + shift[c] over frames [t0, t1).
void ant_audio_channel_apply(const float *x, int C, const float *scale, const float *shift, int t0, int t1, float *y);

/// Runs a small fixed input through `k` and the scalar set `r`: 0 when they agree (integer results exactly, LayerNorm,
/// SiLU and GELU within rounding on x86), otherwise the first stage that differs.
int ant_self_test(const ant_kernels *k, const ant_kernels *r);

/// The scalar c16 product, for tests.
void ant_ref_i8_quantize_c16(const float *x, int n, int K, int t0, int t1, int8_t *out, float *xs);
void ant_ref_i8_mul_c16(const int8_t *wp, const float *ws, const float *bias, int rows, int K, const int8_t *xp, const float *xs,
                        int n, float *y, int g0, int g1);

/// Voz's log-mel front end (mel.c): the bundle's mel graph (mel.tflite) as Ant Kernels C, its tables computed from the
/// featurizer's definition. rows: the pipeline's staged window [160][rows] (sample i at (i % 160) * rows + i / 160);
/// out: features [128][frames], frames past the window's valid ones zero. rows must be frames + 3. NULL on any other
/// geometry or when memory runs out.
typedef struct ant_mel ant_mel;
ant_mel *ant_mel_new(int rows, int frames);
ant_mel *ant_mel_new_isa(int rows, int frames, ant_isa isa, int matrix);
void ant_mel_free(ant_mel *m);
int ant_mel_frames_count(const ant_mel *m);
/// The whole window on the calling thread; returns the valid frames (the mask's leading ones). samples: past this
/// many samples of the window (after the 256 of left padding) the preemphasized signal is zero, as training's
/// featurizer pads a window (preemphasis over the 15s window, then the STFT's zero padding), without the pipeline's
/// powf tail; -1 runs the rows as they are, as the graph does.
int ant_mel_run(ant_mel *m, const float *rows, const float *mask, int samples, float *out);
/// The same in three steps, for callers that spread a window over threads: prepare (one thread) preemphasizes the rows
/// and returns the valid frames n; frames [t0, t1) of the log mel into out, each thread with its own scratch of
/// ant_mel_scratch_bytes() (NULL: the object's own, for one thread); then bins [b0, b1) normalized over n frames.
int ant_mel_prepare(ant_mel *m, const float *rows, const float *mask, int samples);
size_t ant_mel_scratch_bytes(void);
void ant_mel_frames(const ant_mel *m, int t0, int t1, float *out, void *scratch);
void ant_mel_normalize(const ant_mel *m, int n, float *out, int b0, int b1);

// The image transformer family (ViT.swift), f32 throughout. Activations as the file numbers them: 0 none, 1 ReLU,
// 2 GELU (erf), 3 sigmoid, 4 ReLU6, 5 softplus.
/// Floats a packed M x K matrix takes: panels of eight rows, [M / 8 rounded up][K rounded up to 4][8], zero padded.
size_t ant_vit_packed_floats(int M, int K);
/// Panels [p0, p1) of the matrix whose (m, k) element is w[m sm + k sk], packed.
void ant_vit_pack(const float *w, ptrdiff_t sm, ptrdiff_t sk, int M, int K, float *out, int p0, int p1);
/// y[r][m] = act(x[r] . W[m] + bias[m]) (+ res[r][m], res with y's stride) for rows [r0, r1) and the outputs of panels
/// [p0, p1). Each row of x is read to K rounded up to 4, and those extra inputs must be zero.
void ant_vit_gemm(const float *x, ptrdiff_t ldx, const float *wp, const float *bias, const float *res, int M, int K, float *y, ptrdiff_t ldy,
                  int r0, int r1, int p0, int p1, int act);
/// Output pixels [q0, q1) of a k x k convolution's inputs on in [H][W][C], one row of K = k k C floats a pixel in (row,
/// column, channel) order, zero padded to a multiple of 4.
void ant_vit_im2col(const float *in, int H, int W, int C, int k, int stride, int pad, int dil, int OW, int q0, int q1, float *cols);
/// ant_vit_im2col then ant_vit_gemm on positions [q0, q1) into y [q][M] (+ res [q][M]), with y and res whole and q0 a
/// multiple of 8: the same bits. On AVX-512 at stride 1, with one channel, or with 24 outputs and channels a multiple of
/// 8, runs of 16 positions skip im2col. cols holds (q1 - q0) rows of K4.
void ant_vit_conv(const float *in, int H, int W, int C, int k, int stride, int pad, int dil, int OW, const float *wp, const float *bias,
                  const float *res, int M, int K, float *y, int q0, int q1, int act, float *cols);
/// ant_vit_im2col with its own kernel, stride, pad and dilation per axis (CONVR): rows of K = kh x kw x C, (row, column,
/// channel) order, zero padded to a multiple of 4.
void ant_vit_im2col_r(const float *in, int H, int W, int C, int kh, int kw, int sh, int sw, int ph, int pw, int dh, int dw, int OW,
                      int q0, int q1, float *cols);
/// Whether this CPU has Armv8.2 FP16 arithmetic, for the half products below (none elsewhere: they return INFINITY).
int ant_vit_fp16(void);
// Whether the FP16 product runs: the CPU has it (hw) and ANT_VIT_FP16 (env) isn't "0".
int ant_vit_fp16_allowed(const char *env, int hw);
/// Halves ant_vit_pack_h writes for an M x K matrix: [M / 8][K rounded up to 8][8].
size_t ant_vit_packed_halves(int M, int K);
/// Panels p0..<p1 of w (w[m * sm + k * sk]) in f16.
void ant_vit_pack_h(const float *w, ptrdiff_t sm, ptrdiff_t sk, int M, int K, uint16_t *out, int p0, int p1);
/// Rows of x [rows][K] to f16 [rows][ldy], zero past K to a multiple of 8; returns the largest magnitude.
float ant_vit_to_half(const float *x, ptrdiff_t ldx, int rows, int K, uint16_t *y, ptrdiff_t ldy);
/// ant_vit_im2col in f16 with rows of K rounded up to 8; returns the largest magnitude.
float ant_vit_im2col_h(const float *in, int H, int W, int C, int k, int stride, int pad, int dil, int OW, int q0, int q1, uint16_t *cols);
/// Rows y0..<y1 of x [H][W][C] in f16 with a zero border of `pad` pixels ([H + 2 pad][W + 2 pad][C]); returns the
/// largest magnitude.
float ant_vit_pad_half(const float *in, int H, int W, int C, int pad, uint16_t *out, int y0, int y1);
/// The largest kernel ant_vit_conv_h takes, k x k: the reader's limit.
#define ANT_VIT_CONV_H_MAX_K 16
/// A convolution's output rows oy0..<oy1 [.][OW][M] straight from ant_vit_pad_half's image (Wp wide, C a multiple of 8)
/// and ant_vit_pack_h's panels: f32 sums every 32 inputs, then bias, act and residual as ant_vit_gemm's. OW at least 8,
/// k at most ANT_VIT_CONV_H_MAX_K. Returns 0, or -1 without writing y when k, C or OW is outside that.
int ant_vit_conv_h(const uint16_t *in, int Wp, int C, int k, int stride, int dil, int OW, const uint16_t *wp, const float *bias,
                    const float *res, int M, float *y, int oy0, int oy1, int act);
/// ant_vit_gemm on f16 inputs and f16 panels, f32 sums every 32 inputs.
void ant_vit_gemm_h(const uint16_t *x, ptrdiff_t ldx, const uint16_t *wp, const float *bias, const float *res, int M, int K, float *y, ptrdiff_t ldy,
                    int r0, int r1, int p0, int p1, int act);
/// Output pixels [q0, q1) of a depthwise convolution, w [k k][C]: act(sum + bias) (+ res).
void ant_vit_dw(const float *in, int H, int W, int C, int k, int stride, int pad, int dil, const float *w, const float *bias,
                const float *res, int OW, int act, float *out, int q0, int q1);
void ant_vit_act(float *x, ptrdiff_t n, int act);
/// Output pixels q0..<q1 of a depthwise convolution with its own kernel, stride, padding and dilation per axis (DWR):
/// w [kh * kw][C], then bias, act and an optional residual added after it.
void ant_vit_dwr(const float *in, int H, int W, int C, int kh, int kw, int sh, int sw, int ph, int pw, int dh, int dw,
                 const float *w, const float *bias, const float *res, int OW, int act, float *out, int q0, int q1);
/// Rows y0..<y1 of in [H][W][C] times scale[y] plus shift[y], then act (ROWAFFINE). In place when out is in.
void ant_vit_row_affine(const float *in, int W, int C, const float *scale, const float *shift, int act, float *out,
                        int y0, int y1);
/// e^v by ant_exp, the exponential vit.c's softmax uses: the same bits on every platform, where libm's expf differs in
/// the last bit between glibc, Darwin, bionic and the UCRT. For the runner's own softmaxes and pools.
float ant_vit_exp(float v);
/// LayerNorm of rows [r0, r1) over C channels; y may alias x.
void ant_vit_layer_norm(const float *x, ptrdiff_t ldx, const float *w, const float *b, int C, float eps, float *y, ptrdiff_t ldy, int r0, int r1);
/// Rotary positions on tokens [t0, t1) of qkv [S][3 W], query and key, rotate-half per head, rope [S][2 D].
void ant_vit_rope(float *qkv, int S, int W, int heads, const float *rope, int t0, int t1);
/// Head h's keys and values of qkv [S][3 W] packed for ant_vit_attention (kp, vp: heads x their packed sizes).
void ant_vit_attention_pack(const float *qkv, int S, int W, int heads, float *kp, float *vp, int h);
/// Softmax of row s [T] in place after scaling by `scale`, the max subtracted first, zeros past T up to ld: the
/// attention's own, ant_exp's bits on every CPU.
void ant_vit_softmax(float *s, int T, int ld, float scale);
/// Floats of work ant_vit_attention takes for `rows` query rows.
size_t ant_vit_attention_work(int S, int rows);
/// Head h's keys and values in f16 panels for ant_vit_attention_h, and the largest magnitude of its queries, keys and
/// values in tops [3] (INFINITY without FP16).
void ant_vit_attention_pack_h(const float *qkv, int S, int W, int heads, uint16_t *kp, uint16_t *vp, int h, float *tops);
/// Floats of work ant_vit_attention_h takes for `rows` query rows.
size_t ant_vit_attention_work_h(int S, int D, int rows);
/// ant_vit_attention on FP16: queries, keys, probabilities and values in f16, f32 sums every 32 products, the softmax
/// in f32. The caller keeps each 32-product sum inside f16's range from the pack's tops.
void ant_vit_attention_h(const float *qkv, int S, int W, int heads, const uint16_t *kp, const uint16_t *vp, float scale, float *work,
                         float *out, int h, int i0, int i1);
/// Query rows [i0, i1) of head h: softmax(q k^T scale) v into out [S][W] at the head's columns, all f32.
void ant_vit_attention(const float *qkv, int S, int W, int heads, const float *kp, const float *vp, float scale, float *work,
                       float *out, int h, int i0, int i1);

#include "antkernels_enhance.h"

/* Precompiled Metal bytecode lookup embedded into binary XCFramework slices.
 * Returns NULL in source builds (where metallibs load from Resources or disk). */
const void *ant_embedded_metallib(const char *name, size_t *out_size);
