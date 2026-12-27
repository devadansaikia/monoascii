#ifndef MA_INTERNAL_H
#define MA_INTERNAL_H

#include "monoascii.h"
#include <stddef.h>
#include <stdlib.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#ifdef _MSC_VER
#include <intrin.h>
#endif

typedef HANDLE ma_thread_t;
typedef CRITICAL_SECTION ma_mutex_t;
typedef CONDITION_VARIABLE ma_cond_t;
typedef long ma_atomic_int;

typedef struct {
    void *(*fn)(void *);
    void *arg;
} MaWinThreadStart;

static DWORD WINAPI ma_win_thread_trampoline(LPVOID lp) {
    MaWinThreadStart *st = (MaWinThreadStart *)lp;
    void *(*fn)(void *) = st->fn;
    void *arg = st->arg;
    free(st);
    (void)fn(arg);
    return 0;
}

static inline int ma_thread_create(ma_thread_t *t, void *(*fn)(void *), void *arg) {
    MaWinThreadStart *st = (MaWinThreadStart *)malloc(sizeof(*st));
    if (!st) return -1;
    st->fn = fn;
    st->arg = arg;
    HANDLE h = CreateThread(NULL, 0, ma_win_thread_trampoline, st, 0, NULL);
    if (!h) {
        free(st);
        return -1;
    }
    *t = h;
    return 0;
}

static inline void ma_thread_join(ma_thread_t t) {
    if (t) {
        WaitForSingleObject(t, INFINITE);
        CloseHandle(t);
    }
}

static inline void ma_mutex_init(ma_mutex_t *m) { InitializeCriticalSection(m); }
static inline void ma_mutex_destroy(ma_mutex_t *m) { DeleteCriticalSection(m); }
static inline void ma_mutex_lock(ma_mutex_t *m) { EnterCriticalSection(m); }
static inline void ma_mutex_unlock(ma_mutex_t *m) { LeaveCriticalSection(m); }

static inline void ma_cond_init(ma_cond_t *c) { InitializeConditionVariable(c); }
static inline void ma_cond_destroy(ma_cond_t *c) { (void)c; }
static inline void ma_cond_wait(ma_cond_t *c, ma_mutex_t *m) { SleepConditionVariableCS(c, m, INFINITE); }
static inline void ma_cond_signal(ma_cond_t *c) { WakeConditionVariable(c); }
static inline void ma_cond_broadcast(ma_cond_t *c) { WakeAllConditionVariable(c); }

static inline int ma_atomic_fetch_add(volatile ma_atomic_int *ptr, int val) {
    return (int)InterlockedExchangeAdd(ptr, (long)val);
}

static inline void ma_atomic_store_release(volatile ma_atomic_int *ptr, int val) {
    (void)InterlockedExchange(ptr, (long)val);
}

static inline double ma_now_ms(void) {
    static LARGE_INTEGER freq = {0};
    LARGE_INTEGER counter;
    if (freq.QuadPart == 0) {
        QueryPerformanceFrequency(&freq);
    }
    QueryPerformanceCounter(&counter);
    return (freq.QuadPart > 0) ? ((double)counter.QuadPart * 1000.0 / (double)freq.QuadPart) : 0.0;
}
#else
#include <pthread.h>
#include <time.h>

typedef pthread_t ma_thread_t;
typedef pthread_mutex_t ma_mutex_t;
typedef pthread_cond_t ma_cond_t;
typedef int ma_atomic_int;

static inline int ma_thread_create(ma_thread_t *t, void *(*fn)(void *), void *arg) {
    return pthread_create(t, NULL, fn, arg);
}

static inline void ma_thread_join(ma_thread_t t) {
    pthread_join(t, NULL);
}

static inline void ma_mutex_init(ma_mutex_t *m) { pthread_mutex_init(m, NULL); }
static inline void ma_mutex_destroy(ma_mutex_t *m) { pthread_mutex_destroy(m); }
static inline void ma_mutex_lock(ma_mutex_t *m) { pthread_mutex_lock(m); }
static inline void ma_mutex_unlock(ma_mutex_t *m) { pthread_mutex_unlock(m); }

static inline void ma_cond_init(ma_cond_t *c) { pthread_cond_init(c, NULL); }
static inline void ma_cond_destroy(ma_cond_t *c) { pthread_cond_destroy(c); }
static inline void ma_cond_wait(ma_cond_t *c, ma_mutex_t *m) { pthread_cond_wait(c, m); }
static inline void ma_cond_signal(ma_cond_t *c) { pthread_cond_signal(c); }
static inline void ma_cond_broadcast(ma_cond_t *c) { pthread_cond_broadcast(c); }

static inline int ma_atomic_fetch_add(volatile ma_atomic_int *ptr, int val) {
    return __atomic_fetch_add(ptr, val, __ATOMIC_RELAXED);
}

static inline void ma_atomic_store_release(volatile ma_atomic_int *ptr, int val) {
    __atomic_store_n(ptr, val, __ATOMIC_RELEASE);
}

static inline double ma_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}
#endif

/* Portable x86-64 runtime AVX2+FMA dispatch (zero -mavx2 required in CFLAGS). */
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#define MA_HAS_RUNTIME_AVX2 1
#define MA_TARGET_AVX2 __attribute__((target("avx2,fma")))
static inline bool ma_cpu_avx2_fma(void) {
    static int cached = -1;
    if (cached < 0) {
        cached = (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) ? 1 : 0;
    }
    return cached != 0;
}
#else
#define MA_HAS_RUNTIME_AVX2 0
static inline bool ma_cpu_avx2_fma(void) { return false; }
#endif

typedef struct MaWorkerPool MaWorkerPool;
typedef void (*MaWorkFn)(void *ctx, int start, int end, int tid);

MaWorkerPool *ma_pool_create(int nthreads);
void ma_pool_destroy(MaWorkerPool *pool);
int ma_pool_threads(const MaWorkerPool *pool);
void ma_pool_run(MaWorkerPool *pool, int count, MaWorkFn fn, void *ctx);
void ma_pool_run_steal(MaWorkerPool *pool, int count, int chunk, MaWorkFn fn, void *ctx);

/* Gamma-accurate precomputed sRGB / Grayscale render LUT */
typedef struct {
    uint8_t srgb[256][256][3]; /* [intensity][glyph_alpha][rgb] */
    uint8_t gray[256][256];    /* [intensity][glyph_alpha] */
    float s2l[256];            /* sRGB byte -> linear [0..1] */
    uint8_t l2s[4096];         /* linear [0..1] -> sRGB byte */
    uint8_t bg[3];
    uint8_t fg[3];
    bool is_gray;
} MaRenderCache;

void ma_render_cache_init(MaRenderCache *rc, const MaConfig *cfg);

/* Persistent state for temporal video preprocessing + matching + dirty-only blitting */
typedef struct {
    int grid_w;
    int grid_h;
    int cols;
    int rows;
    int out_w;
    int out_h;
    int pad_x;
    int pad_y;
    int cell_w;
    int cell_h;

    /* Work buffers (grid_w * grid_h) */
    float *lum;
    float *alpha;
    float *ink;
    float *grad_mag;
    float *jxx;
    float *jxy;
    float *jyy;
    float *motion;
    float *cell_mot;          /* cols * rows per-cell max motion [0..1] */
    float *prev_lum;
    float *work_a;
    float *work_b;
    float *work_c;
    float *blur_scratch;      /* nthreads * 7 * grid_w aligned row ring scratch */
    int blur_scratch_threads;
    bool full_box;
    bool temporal_active;
    bool color_active;
    uint8_t *cell_rgb;        /* Optional per-cell sampled sRGB [cols*rows*3] */
    float *cell_rgb_ema;      /* Optional per-cell smoothed styled RGB [cols*rows*3] */
    bool cell_rgb_valid;
    int yuv_stride_w;         /* Active committed_yuv dimensions for per-pixel mask blit */
    int yuv_stride_h;
    bool yuv_pc_range;
    float *bloom_lo;          /* Lazy half-res bloom buffers (only when cfg->bloom > 0.005) */
    float *bloom_tmp;
    int bloom_w;
    int bloom_h;

    /* 16 x cell_h dilated temporal block cache for frame prep+match skip */
    uint8_t *committed_yuv;
    size_t committed_yuv_bytes;
    int blk_nbx;
    int blk_nby;
    uint8_t *blk_raw_dirty;
    uint8_t *blk_prep_dirty;
    uint8_t *blk_had_mot;
    uint8_t *row_dirty;
    bool blk_cache_ready;
    bool blk_cache_used;
    bool blk_tone_reset;
    bool blk_bypass;
    float blk_dirty_frac;
    float committed_tlut[1024];
    float committed_gains[6 * 8];
    float *edge_tmp;          /* Lazy scratch buffer for MA_MODE_EDGE DoG */
    float ink_ref_paper;
    bool ink_ref_valid;
    bool ink_dark_paper;

    /* Integrated step=3 YUV histogram (eliminates extra hist pass) */
    uint32_t yuv_hist[256];
    uint32_t yuv_op_cnt;
    uint32_t yuv_dk_cnt;
    uint32_t yuv_br_cnt;
    bool yuv_hist_valid;

    /* CLAHE temporal smoothing */
    float clahe_cdfs[6 * 8 * 128];
    float clahe_gains[6 * 8];
    bool clahe_ema_valid;

    /* Pre-allocated CLAHE x-table & reusable scratch contexts (zero per-frame malloc) */
    int *clahe_tx0;
    int *clahe_tx1;
    float *clahe_wx;
    void *scratch_hist;
    void *scratch_clahe;
    void *scratch_tone;
    bool alpha_initialized;

    /* AutoTone EMA & mode lock */
    float ema_p[6];
    bool ema_valid;
    bool mode_locked;
    MaRenderMode locked_mode;
    bool locked_light_paper;

    /* Temporal cell match buffers */
    void *feats;              /* CellFeat[cols * rows] */
    float *committed_ink;     /* grid_w * grid_h */
    float *committed_edge;    /* grid_w * grid_h */
    MaGridCell *cells;        /* cols * rows */
    MaGridCell *prev_cells;   /* cols * rows */
    uint8_t *cell_dirty;      /* cols * rows */
    bool has_prev_frame;

    /* Persistent output canvas + render cache */
    MaRenderCache rcache;
    uint8_t *clean_buf;       /* out_w * out_h * (1 or 3) */
    uint8_t *out_buf;         /* out_w * out_h * (1 or 3) */
    bool out_is_gray;

    /* Diagnostics */
    uint64_t total_cells_seen;
    uint64_t skipped_cells;
    uint64_t prof_blk_total;
    uint64_t prof_blk_dirty;
    uint64_t prof_full_resets;
    double prof_yuv_ms;
    double prof_hist_ms;
    double prof_lut_ms;
    double prof_clahe_ms;
    double prof_blur_ms;
    double prof_scharr_ms;
} MaVideoState;

MaError ma_video_state_init(MaVideoState *vs, const MaConfig *cfg, const MaFontAtlas *atlas,
                            int cols, int rows, int pad_x, int pad_y, int out_w, int out_h,
                            int nthreads);
void ma_video_state_free(MaVideoState *vs);

/* Fast LUT / parallel preprocess & match entrypoints */
void ma_sample_still_cell_rgb_mt(MaWorkerPool *pool, const MaImage *src, const MaConfig *cfg,
                                 int grid_w, int grid_h, float focus_x, float focus_y,
                                 int cols, int rows, int cw, int ch,
                                 uint8_t *out_rgb);
void ma_sample_still_px_rgb_mt(MaWorkerPool *pool, const MaImage *src, const MaConfig *cfg,
                               int grid_w, int grid_h, float focus_x, float focus_y,
                               uint8_t *out_rgb);
void ma_sample_still_cell_rgb(const MaImage *src, const MaConfig *cfg,
                              int grid_w, int grid_h, float focus_x, float focus_y,
                              int cols, int rows, int cw, int ch,
                              uint8_t *out_rgb);
void ma_sample_still_px_rgb(const MaImage *src, const MaConfig *cfg,
                            int grid_w, int grid_h, float focus_x, float focus_y,
                            uint8_t *out_rgb);
void ma_srgb_rgb24_to_lstar_mt(MaWorkerPool *pool, const uint8_t *rgb, int w, int h,
                               float *out_lum, float *out_alpha);
void ma_yuv420_to_lstar_mt(MaWorkerPool *pool, const uint8_t *yuv, int stride_w, int stride_h,
                           int grid_w, int grid_h, bool pc_range,
                           int fit_active_x0, int fit_active_y0,
                           int fit_active_x1, int fit_active_y1,
                           float *out_lum, float *out_alpha, bool write_alpha,
                           MaVideoState *vs);

MaError ma_preprocess_work(const MaImage *src, const MaConfig *cfg,
                           int grid_w, int grid_h, float focus_x, float focus_y,
                           MaWorkerPool *pool, MaVideoState *vs, MaWorkField *out);
MaError ma_preprocess_still_bufs(const MaImage *src, const MaConfig *cfg,
                                 int grid_w, int grid_h, float focus_x, float focus_y,
                                 MaWorkerPool *pool,
                                 float *lum, float *alpha, float *ink, float *grad_mag,
                                 float *jxx, float *jxy, float *jyy,
                                 float *work_a, float *work_b, float *work_c,
                                 MaWorkField *out);

MaError ma_match_grid_fast(const MaWorkField *wf, const MaFontAtlas *atlas,
                           const MaConfig *cfg, int cols, int rows,
                           int pad_x, int pad_y, int out_w, int out_h,
                           MaWorkerPool *pool, MaVideoState *vs, MaGrid *out);

MaError ma_render_video_frame(const MaGrid *grid, const MaFontAtlas *atlas,
                              const MaConfig *cfg, MaWorkerPool *pool, MaVideoState *vs);

#endif /* MA_INTERNAL_H */
