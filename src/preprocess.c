#include "monoascii.h"
#include "ma_internal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#if MA_HAS_RUNTIME_AVX2 || defined(__AVX2__)
#include <immintrin.h>
#endif

static float g_srgb_lut[256];
static float g_lstar_lut[2048];
static float g_yuv_tv_lstar[256];
static float g_yuv_pc_lstar[256];
static bool g_lut_init = false;

static void init_srgb_lut(void) {
    if (g_lut_init) return;
    for (int i = 0; i < 256; i++) {
        float c = (float)i / 255.0f;
        g_srgb_lut[i] = (c <= 0.04045f)
            ? (c / 12.92f)
            : powf((c + 0.055f) / 1.055f, 2.4f);
    }
    for (int i = 0; i < 2048; i++) {
        float lum = (float)i / 2047.0f;
        float ls = (lum <= 0.008856f) ? (9.03296f * lum) : (1.16f * cbrtf(lum) - 0.16f);
        g_lstar_lut[i] = ls < 0.0f ? 0.0f : (ls > 1.0f ? 1.0f : ls);
    }
    for (int y = 0; y < 256; y++) {
        int c_tv = ((y - 16) * 298 + 128) >> 8;
        if (c_tv < 0) c_tv = 0; else if (c_tv > 255) c_tv = 255;
        float l_tv = g_srgb_lut[c_tv];
        g_yuv_tv_lstar[y] = g_lstar_lut[(int)(l_tv * 2047.0f + 0.5f)];
        float l_pc = g_srgb_lut[y];
        g_yuv_pc_lstar[y] = g_lstar_lut[(int)(l_pc * 2047.0f + 0.5f)];
    }
    g_lut_init = true;
}

static inline float clampf(float v, float lo, float hi) {
    return fminf(fmaxf(v, lo), hi);
}

static inline float lerpf(float a, float b, float t) {
    return a + (b - a) * t;
}

static inline float smooth01(float v, float lo, float hi) {
    if (hi <= lo) return v >= hi ? 1.0f : 0.0f;
    float t = clampf((v - lo) / (hi - lo), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

/* Mitchell-Netravali cubic filter (B=1/3, C=1/3): crisp with minimal ringing */
static inline float mitchell(float x) {
    x = fabsf(x);
    if (x < 1.0f) {
        return ((7.0f / 6.0f) * x - 2.0f) * x * x + (8.0f / 9.0f);
    }
    if (x < 2.0f) {
        return (((-7.0f / 18.0f) * x + 2.0f) * x - (10.0f / 3.0f)) * x + (16.0f / 9.0f);
    }
    return 0.0f;
}

typedef struct {
    const uint8_t *rgba;
    int sw;
    int sh;
    int dst_w;
    int dst_h;
    float *out_y;
    float *out_a;
    float *tmp_ya;
    const int *x_ix0;
    const int *x_klen;
    const float *x_weights;
    int max_klen_x;
    int x_start;
    int x_end;
    double sy0;
    double s_span_h;
    double dy0;
    double d_span_h;
    double inv_sy;
    double rad_y;
} ResampleCtx;

static void resample_1to1_worker(void *arg, int y0, int y1, int tid) {
    (void)tid;
    const ResampleCtx *c = (const ResampleCtx *)arg;
    int w = c->dst_w;
    for (int y = y0; y < y1; y++) {
        const uint8_t * restrict p = c->rgba + (size_t)y * (size_t)w * 4;
        float * restrict oy = c->out_y + (size_t)y * (size_t)w;
        float * restrict oa = c->out_a + (size_t)y * (size_t)w;
        for (int x = 0; x < w; x++) {
            const uint8_t *px = p + (size_t)x * 4;
            float r = g_srgb_lut[px[0]];
            float g = g_srgb_lut[px[1]];
            float b = g_srgb_lut[px[2]];
            float a = (float)px[3] * (1.0f / 255.0f);
            float lum = clampf(0.2126f * r + 0.7152f * g + 0.0722f * b, 0.0f, 1.0f);
            oy[x] = g_lstar_lut[(int)(lum * 2047.0f + 0.5f)];
            oa[x] = a;
        }
    }
}

static void resample_horiz_worker(void *arg, int y0, int y1, int tid) {
    (void)tid;
    const ResampleCtx *c = (const ResampleCtx *)arg;
    int sw = c->sw, dst_w = c->dst_w;
    int x_start = c->x_start, x_end = c->x_end, max_kx = c->max_klen_x;
    float srow_stack[4096 * 2];
    float *src_row_ya = (sw <= 4096) ? srow_stack : malloc((size_t)sw * 2 * sizeof(float));
    if (!src_row_ya) return;
    for (int y = y0; y < y1; y++) {
        const uint8_t * restrict rgba_row = c->rgba + ((size_t)y * (size_t)sw) * 4;
        for (int sx = 0; sx < sw; sx++) {
            const uint8_t *p = rgba_row + (size_t)sx * 4;
            float r = g_srgb_lut[p[0]];
            float g = g_srgb_lut[p[1]];
            float b = g_srgb_lut[p[2]];
            float a = (float)p[3] * (1.0f / 255.0f);
            float lum = 0.2126f * r + 0.7152f * g + 0.0722f * b;
            src_row_ya[sx * 2 + 0] = lum * a;
            src_row_ya[sx * 2 + 1] = a;
        }
        float * restrict trow = c->tmp_ya + ((size_t)y * (size_t)dst_w) * 2;
        if (x_start > 0) memset(trow, 0, (size_t)x_start * 2 * sizeof(float));
        if (x_end < dst_w) memset(trow + (size_t)x_end * 2, 0, (size_t)(dst_w - x_end) * 2 * sizeof(float));
        for (int x = x_start; x < x_end; x++) {
            int ix0 = c->x_ix0[x];
            int klen = c->x_klen[x];
            const float * restrict wptr = c->x_weights + (size_t)x * (size_t)max_kx;
            float ay = 0.0f, aa = 0.0f;
            for (int k = 0; k < klen; k++) {
                float w = wptr[k];
                const float *sp = src_row_ya + (size_t)(ix0 + k) * 2;
                ay += sp[0] * w;
                aa += sp[1] * w;
            }
            trow[x * 2 + 0] = clampf(ay, 0.0f, 1.0f);
            trow[x * 2 + 1] = clampf(aa, 0.0f, 1.0f);
        }
    }
    if (src_row_ya != srow_stack) free(src_row_ya);
}

static void resample_vert_worker(void *arg, int y0, int y1, int tid) {
    (void)tid;
    const ResampleCtx *c = (const ResampleCtx *)arg;
    int sh = c->sh, dst_w = c->dst_w;
    int y_lo = (int)floor(c->dy0), y_hi = (int)ceil(c->dy0 + c->d_span_h);
    float rya_stack[4096 * 2];
    float *row_ya = (dst_w <= 4096) ? rya_stack : malloc((size_t)dst_w * 2 * sizeof(float));
    if (!row_ya) return;
    for (int y = y0; y < y1; y++) {
        float * restrict oy = c->out_y + (size_t)y * (size_t)dst_w;
        float * restrict oa = c->out_a + (size_t)y * (size_t)dst_w;
        if (y < y_lo || y >= y_hi) {
            memset(oy, 0, (size_t)dst_w * sizeof(float));
            memset(oa, 0, (size_t)dst_w * sizeof(float));
            continue;
        }
        double cy = c->sy0 + (((double)y + 0.5 - c->dy0) / c->d_span_h) * c->s_span_h - 0.5;
        int iy0 = (int)floor(cy - c->rad_y);
        int iy1 = (int)ceil(cy + c->rad_y);
        if (iy0 < 0) iy0 = 0;
        if (iy1 >= sh) iy1 = sh - 1;
        int klen = iy1 - iy0 + 1;
        float wstack[128];
        float *weights = (klen <= 128) ? wstack : malloc((size_t)klen * sizeof(float));
        if (!weights) continue;
        float wsum = 0.0f;
        for (int iy = iy0; iy <= iy1; iy++) {
            float w = mitchell((float)((iy - cy) * c->inv_sy));
            weights[iy - iy0] = w;
            wsum += w;
        }
        if (fabsf(wsum) > 1e-6f) {
            for (int k = 0; k < klen; k++) weights[k] /= wsum;
        }
        memset(row_ya, 0, (size_t)dst_w * 2 * sizeof(float));
        for (int k = 0; k < klen; k++) {
            float w = weights[k];
            const float * restrict trow = c->tmp_ya + ((size_t)(iy0 + k) * (size_t)dst_w) * 2;
            for (int x = 0; x < dst_w; x++) {
                row_ya[x * 2 + 0] += trow[x * 2 + 0] * w;
                row_ya[x * 2 + 1] += trow[x * 2 + 1] * w;
            }
        }
        for (int x = 0; x < dst_w; x++) {
            float ay = row_ya[x * 2 + 0];
            float aa = clampf(row_ya[x * 2 + 1], 0.0f, 1.0f);
            float lum = (aa > 1e-4f) ? clampf(ay / aa, 0.0f, 1.0f) : 0.0f;
            oy[x] = g_lstar_lut[(int)(lum * 2047.0f + 0.5f)];
            oa[x] = aa;
        }
        if (weights != wstack) free(weights);
    }
    if (row_ya != rya_stack) free(row_ya);
}

static void resample_fit_mt(MaWorkerPool *pool, const MaImage *src, const MaConfig *cfg,
                            int dst_w, int dst_h,
                            float focus_x, float focus_y,
                            float *out_y, float *out_a) {
    init_srgb_lut();

    int sw = src->width;
    int sh = src->height;

    /* Compute source region mapped onto [0..dst_w] x [0..dst_h] */
    double sx0 = 0.0, sy0 = 0.0, s_span_w = sw, s_span_h = sh;
    double dx0 = 0.0, dy0 = 0.0, d_span_w = dst_w, d_span_h = dst_h;

    if (cfg->fit == MA_FIT_COVER) {
        double scale = fmax((double)dst_w / sw, (double)dst_h / sh);
        s_span_w = (double)dst_w / scale;
        s_span_h = (double)dst_h / scale;
        sx0 = ((double)sw - s_span_w) * focus_x;
        sy0 = ((double)sh - s_span_h) * focus_y;
        if (sx0 < 0.0) sx0 = 0.0;
        if (sy0 < 0.0) sy0 = 0.0;
        if (sx0 + s_span_w > sw) sx0 = (double)sw - s_span_w;
        if (sy0 + s_span_h > sh) sy0 = (double)sh - s_span_h;
    } else if (cfg->fit == MA_FIT_CONTAIN) {
        double scale = fmin((double)dst_w / sw, (double)dst_h / sh);
        d_span_w = sw * scale;
        d_span_h = sh * scale;
        dx0 = ((double)dst_w - d_span_w) * focus_x;
        dy0 = ((double)dst_h - d_span_h) * focus_y;
    }

    /* Fast path: exact 1:1 pixel correspondence (parallelized with dynamic chunks) */
    if (sw == dst_w && sh == dst_h && fabs(sx0) < 1e-6 && fabs(sy0) < 1e-6 &&
        fabs(dx0) < 1e-6 && fabs(dy0) < 1e-6 &&
        fabs(s_span_w - sw) < 1e-3 && fabs(s_span_h - sh) < 1e-3 &&
        fabs(d_span_w - dst_w) < 1e-3 && fabs(d_span_h - dst_h) < 1e-3) {
        ResampleCtx rctx = {
            .rgba = src->rgba, .sw = sw, .sh = sh, .dst_w = dst_w, .dst_h = dst_h,
            .out_y = out_y, .out_a = out_a
        };
        ma_pool_run_steal(pool, dst_h, 16, resample_1to1_worker, &rctx);
        return;
    }

    /* Separable pass 1 (parallel dynamic chunks) */
    float *tmp_ya = malloc((size_t)dst_w * (size_t)sh * 2 * sizeof(float));
    if (!tmp_ya) return;

    double step_x = s_span_w / d_span_w;
    double inv_sx = (step_x > 1.0) ? (1.0 / step_x) : 1.0;
    double rad_x = 2.0 / inv_sx;

    int x_start = (int)floor(dx0);
    int x_end = (int)ceil(dx0 + d_span_w);
    if (x_start < 0) x_start = 0;
    if (x_end > dst_w) x_end = dst_w;

    int max_klen_x = (int)ceil(2.0 * rad_x) + 4;
    int *x_ix0 = malloc((size_t)dst_w * sizeof(int));
    int *x_klen = calloc((size_t)dst_w, sizeof(int));
    float *x_weights = malloc((size_t)dst_w * (size_t)max_klen_x * sizeof(float));
    if (!x_ix0 || !x_klen || !x_weights) {
        free(x_ix0); free(x_klen); free(x_weights);
        free(tmp_ya);
        return;
    }

    for (int x = x_start; x < x_end; x++) {
        double cx = sx0 + (((double)x + 0.5 - dx0) / d_span_w) * s_span_w - 0.5;
        int ix0 = (int)floor(cx - rad_x);
        int ix1 = (int)ceil(cx + rad_x);
        if (ix0 < 0) ix0 = 0;
        if (ix1 >= sw) ix1 = sw - 1;
        int klen = ix1 - ix0 + 1;
        if (klen > max_klen_x) klen = max_klen_x;

        x_ix0[x] = ix0;
        x_klen[x] = klen;
        float *wptr = x_weights + (size_t)x * (size_t)max_klen_x;
        float wsum = 0.0f;
        for (int k = 0; k < klen; k++) {
            float w = mitchell((float)(((ix0 + k) - cx) * inv_sx));
            wptr[k] = w;
            wsum += w;
        }
        if (fabsf(wsum) > 1e-6f) {
            for (int k = 0; k < klen; k++) wptr[k] /= wsum;
        }
    }

    double step_y = s_span_h / d_span_h;
    double inv_sy = (step_y > 1.0) ? (1.0 / step_y) : 1.0;
    double rad_y = 2.0 / inv_sy;

    ResampleCtx rctx = {
        .rgba = src->rgba, .sw = sw, .sh = sh, .dst_w = dst_w, .dst_h = dst_h,
        .out_y = out_y, .out_a = out_a, .tmp_ya = tmp_ya,
        .x_ix0 = x_ix0, .x_klen = x_klen, .x_weights = x_weights,
        .max_klen_x = max_klen_x, .x_start = x_start, .x_end = x_end,
        .sy0 = sy0, .s_span_h = s_span_h, .dy0 = dy0, .d_span_h = d_span_h,
        .inv_sy = inv_sy, .rad_y = rad_y
    };
    ma_pool_run_steal(pool, sh, 16, resample_horiz_worker, &rctx);
    ma_pool_run_steal(pool, dst_h, 16, resample_vert_worker, &rctx);

    free(x_ix0);
    free(x_klen);
    free(x_weights);
    free(tmp_ya);
}

/* Fast parallel block temporal diff + YUV420p -> CIE L* + alpha + integrated strided histogram */
typedef struct {
    const uint8_t *y_new;
    const uint8_t *u_new;
    const uint8_t *v_new;
    const uint8_t *y_old;
    const uint8_t *u_old;
    const uint8_t *v_old;
    const uint8_t *had_mot;
    uint8_t *raw_dirty;
    int stride_w;
    int uv_stride;
    int grid_w;
    int grid_h;
    int cell_h;
    int nbx;
} DirtyDetectCtx;

#if MA_HAS_RUNTIME_AVX2
static MA_TARGET_AVX2 uint16_t blk_row_diff_mask_avx2(const uint8_t *a, const uint8_t *b, int len, int thr, uint32_t *sad_acc) {
    if (len == 16) {
        __m128i va = _mm_loadu_si128((const __m128i *)a);
        __m128i vb = _mm_loadu_si128((const __m128i *)b);
        __m128i diff = _mm_max_epu8(_mm_subs_epu8(va, vb), _mm_subs_epu8(vb, va));
        __m128i z = _mm_setzero_si128();
        __m128i sad = _mm_sad_epu8(diff, z);
        *sad_acc += (uint32_t)_mm_cvtsi128_si32(sad) + (uint32_t)_mm_extract_epi32(sad, 2);
        __m128i gt = _mm_subs_epu8(diff, _mm_set1_epi8((char)thr));
        return (uint16_t)((unsigned)_mm_movemask_epi8(_mm_cmpeq_epi8(gt, z)) ^ 0xFFFFu);
    } else if (len == 8) {
        __m128i va = _mm_loadl_epi64((const __m128i *)a);
        __m128i vb = _mm_loadl_epi64((const __m128i *)b);
        __m128i diff = _mm_max_epu8(_mm_subs_epu8(va, vb), _mm_subs_epu8(vb, va));
        __m128i z = _mm_setzero_si128();
        __m128i sad = _mm_sad_epu8(diff, z);
        *sad_acc += (uint32_t)_mm_cvtsi128_si32(sad);
        __m128i gt = _mm_subs_epu8(diff, _mm_set1_epi8((char)thr));
        return (uint16_t)(((unsigned)_mm_movemask_epi8(_mm_cmpeq_epi8(gt, z)) & 0xFFu) ^ 0xFFu);
    }
    uint16_t mask = 0;
    uint32_t s = 0;
    for (int i = 0; i < len; i++) {
        int d = (int)a[i] - (int)b[i];
        int ad = (d < 0) ? -d : d;
        s += (uint32_t)ad;
        if (ad > thr) mask |= (uint16_t)(1u << i);
    }
    *sad_acc += s;
    return mask;
}
#endif

static inline uint16_t blk_row_diff_mask(const uint8_t *a, const uint8_t *b, int len, int thr, uint32_t *sad_acc) {
#if MA_HAS_RUNTIME_AVX2
    if ((len == 16 || len == 8) && ma_cpu_avx2_fma()) {
        return blk_row_diff_mask_avx2(a, b, len, thr, sad_acc);
    }
#elif defined(__AVX2__)
    if (len == 16) {
        __m128i va = _mm_loadu_si128((const __m128i *)a);
        __m128i vb = _mm_loadu_si128((const __m128i *)b);
        __m128i diff = _mm_max_epu8(_mm_subs_epu8(va, vb), _mm_subs_epu8(vb, va));
        __m128i z = _mm_setzero_si128();
        __m128i sad = _mm_sad_epu8(diff, z);
        *sad_acc += (uint32_t)_mm_cvtsi128_si32(sad) + (uint32_t)_mm_extract_epi32(sad, 2);
        __m128i gt = _mm_subs_epu8(diff, _mm_set1_epi8((char)thr));
        return (uint16_t)((unsigned)_mm_movemask_epi8(_mm_cmpeq_epi8(gt, z)) ^ 0xFFFFu);
    } else if (len == 8) {
        __m128i va = _mm_loadl_epi64((const __m128i *)a);
        __m128i vb = _mm_loadl_epi64((const __m128i *)b);
        __m128i diff = _mm_max_epu8(_mm_subs_epu8(va, vb), _mm_subs_epu8(vb, va));
        __m128i z = _mm_setzero_si128();
        __m128i sad = _mm_sad_epu8(diff, z);
        *sad_acc += (uint32_t)_mm_cvtsi128_si32(sad);
        __m128i gt = _mm_subs_epu8(diff, _mm_set1_epi8((char)thr));
        return (uint16_t)(((unsigned)_mm_movemask_epi8(_mm_cmpeq_epi8(gt, z)) & 0xFFu) ^ 0xFFu);
    }
#endif
    uint16_t mask = 0;
    uint32_t s = 0;
    for (int i = 0; i < len; i++) {
        int d = (int)a[i] - (int)b[i];
        int ad = (d < 0) ? -d : d;
        s += (uint32_t)ad;
        if (ad > thr) mask |= (uint16_t)(1u << i);
    }
    *sad_acc += s;
    return mask;
}

static void detect_dirty_blocks_worker(void *arg, int gy0, int gy1, int tid) {
    (void)tid;
    const DirtyDetectCtx *c = (const DirtyDetectCtx *)arg;
    int sw = c->stride_w, uvs = c->uv_stride;
    int gw = c->grid_w, gh = c->grid_h;
    int ch = c->cell_h, nbx = c->nbx;

    for (int gy = gy0; gy < gy1; gy++) {
        int y0 = gy * ch;
        int y1 = y0 + ch;
        if (y1 > gh) y1 = gh;
        int rows_h = y1 - y0;
        for (int bx = 0; bx < nbx; bx++) {
            size_t bidx = (size_t)gy * (size_t)nbx + (size_t)bx;
            if (c->had_mot[bidx]) {
                c->raw_dirty[bidx] = 0x1Fu;
                continue;
            }
            int x0 = bx << 4;
            int len = gw - x0;
            if (len > 16) len = 16;

            uint32_t sad_y = 0;
            uint16_t col_mask = 0;
            uint8_t flags = 0;
            for (int y = y0; y < y1; y++) {
                uint16_t mm = blk_row_diff_mask(c->y_new + (size_t)y * (size_t)sw + x0,
                                                c->y_old + (size_t)y * (size_t)sw + x0, len, 5, &sad_y);
                if (mm) {
                    col_mask |= mm;
                    if (y < y0 + 3) flags |= 0x08u;
                    if (y >= y1 - 3) flags |= 0x10u;
                }
            }
            uint32_t sad_thr = (uint32_t)len * (uint32_t)rows_h * 3u;
            if (sad_y > sad_thr) {
                flags = 0x1Fu;
            } else if (col_mask) {
                flags |= 0x01u;
                if (col_mask & 0x0007u) flags |= 0x02u;
                int rshift = (len >= 3) ? (len - 3) : 0;
                if (col_mask & (0x07u << rshift)) flags |= 0x04u;
            } else {
                int uv_len = (len + 1) >> 1;
                int ux0 = x0 >> 1;
                int uvy0 = y0 >> 1;
                int uvy1 = (y1 - 1) >> 1;
                uint32_t sad_uv = 0;
                uint16_t uv_col = 0;
                for (int uy = uvy0; uy <= uvy1; uy++) {
                    uint16_t mu = blk_row_diff_mask(c->u_new + (size_t)uy * (size_t)uvs + ux0,
                                                    c->u_old + (size_t)uy * (size_t)uvs + ux0, uv_len, 6, &sad_uv);
                    uint16_t mv = blk_row_diff_mask(c->v_new + (size_t)uy * (size_t)uvs + ux0,
                                                    c->v_old + (size_t)uy * (size_t)uvs + ux0, uv_len, 6, &sad_uv);
                    uint16_t muv = mu | mv;
                    if (muv) {
                        uv_col |= muv;
                        if (uy <= uvy0 + 1) flags |= 0x08u;
                        if (uy >= uvy1 - 1) flags |= 0x10u;
                    }
                }
                if (sad_uv > (uint32_t)uv_len * (uint32_t)(uvy1 - uvy0 + 1) * 4u) {
                    flags = 0x1Fu;
                } else if (uv_col) {
                    flags |= 0x01u;
                    if (uv_col & 0x03u) flags |= 0x02u;
                    int ur = (uv_len >= 2) ? (uv_len - 2) : 0;
                    if (uv_col & (0x03u << ur)) flags |= 0x04u;
                }
            }
            c->raw_dirty[bidx] = flags;
        }
    }
}

typedef struct {
    const uint8_t *y_plane;
    const uint8_t *u_plane;
    const uint8_t *v_plane;
    uint8_t *comm_y;
    uint8_t *comm_u;
    uint8_t *comm_v;
    const uint8_t *raw_dirty;
    const uint8_t *prep_dirty;
    const uint8_t *row_dirty;
    float *prev_lum;
    bool save_prev;
    bool use_blk_skip;
    int cell_h;
    int nbx;
    int stride_w;
    int uv_stride;
    int grid_w;
    int grid_h;
    bool pc_range;
    int ax0, ay0, ax1, ay1;
    float *out_lum;
    float *out_alpha;
    bool write_alpha;
    int hist_step;
    uint32_t hist[32][256];
    uint32_t op_cnt[32];
    uint32_t dark_cnt[32];
    uint32_t bright_cnt[32];
} YuvToLstarCtx;

static inline float luma_rgb_to_lstar(int r, int g, int b) {
    if (r < 0) r = 0; else if (r > 255) r = 255;
    if (g < 0) g = 0; else if (g > 255) g = 255;
    if (b < 0) b = 0; else if (b > 255) b = 255;
    float lum = 0.2126f * g_srgb_lut[r] + 0.7152f * g_srgb_lut[g] + 0.0722f * g_srgb_lut[b];
    if (lum < 0.0f) lum = 0.0f; else if (lum > 1.0f) lum = 1.0f;
    return g_lstar_lut[(int)(lum * 2047.0f + 0.5f)];
}

static void yuv_convert_span(const uint8_t * restrict yp, const uint8_t * restrict up,
                                    const uint8_t * restrict vp, float * restrict dlum,
                                    float * restrict dalpha, float * restrict pl,
                                    const float *gray_lut, bool pc_range, bool save_prev,
                                    int x0, int x1) {
    int x = x0;
    if (pc_range) {
        for (; x + 1 < x1; x += 2) {
            if (save_prev) { pl[x] = dlum[x]; pl[x + 1] = dlum[x + 1]; }
            int uu = (int)up[x >> 1] - 128;
            int vv = (int)vp[x >> 1] - 128;
            if ((unsigned)(uu + 1) <= 2u && (unsigned)(vv + 1) <= 2u) {
                dlum[x]     = gray_lut[yp[x]];
                dlum[x + 1] = gray_lut[yp[x + 1]];
            } else {
                int cr = 403 * vv + 128;
                int cg = -48 * uu - 120 * vv + 128;
                int cb = 475 * uu + 128;
                int cy0 = (int)yp[x] << 8;
                int cy1 = (int)yp[x + 1] << 8;
                dlum[x]     = luma_rgb_to_lstar((cy0 + cr) >> 8, (cy0 + cg) >> 8, (cy0 + cb) >> 8);
                dlum[x + 1] = luma_rgb_to_lstar((cy1 + cr) >> 8, (cy1 + cg) >> 8, (cy1 + cb) >> 8);
            }
            if (dalpha) { dalpha[x] = 1.0f; dalpha[x + 1] = 1.0f; }
        }
        if (x < x1) {
            if (save_prev) pl[x] = dlum[x];
            int uu = (int)up[x >> 1] - 128, vv = (int)vp[x >> 1] - 128;
            int cy = (int)yp[x] << 8;
            dlum[x] = luma_rgb_to_lstar((cy + 403 * vv + 128) >> 8,
                                        (cy - 48 * uu - 120 * vv + 128) >> 8,
                                        (cy + 475 * uu + 128) >> 8);
            if (dalpha) dalpha[x] = 1.0f;
        }
    } else {
        for (; x + 1 < x1; x += 2) {
            if (save_prev) { pl[x] = dlum[x]; pl[x + 1] = dlum[x + 1]; }
            int uu = (int)up[x >> 1] - 128;
            int vv = (int)vp[x >> 1] - 128;
            if ((unsigned)(uu + 1) <= 2u && (unsigned)(vv + 1) <= 2u) {
                dlum[x]     = gray_lut[yp[x]];
                dlum[x + 1] = gray_lut[yp[x + 1]];
            } else {
                int cr = 459 * vv + 128;
                int cg = -55 * uu - 136 * vv + 128;
                int cb = 541 * uu + 128;
                int cy0 = ((int)yp[x] - 16) * 298;
                int cy1 = ((int)yp[x + 1] - 16) * 298;
                dlum[x]     = luma_rgb_to_lstar((cy0 + cr) >> 8, (cy0 + cg) >> 8, (cy0 + cb) >> 8);
                dlum[x + 1] = luma_rgb_to_lstar((cy1 + cr) >> 8, (cy1 + cg) >> 8, (cy1 + cb) >> 8);
            }
            if (dalpha) { dalpha[x] = 1.0f; dalpha[x + 1] = 1.0f; }
        }
        if (x < x1) {
            if (save_prev) pl[x] = dlum[x];
            int uu = (int)up[x >> 1] - 128, vv = (int)vp[x >> 1] - 128;
            int cy = ((int)yp[x] - 16) * 298;
            dlum[x] = luma_rgb_to_lstar((cy + 459 * vv + 128) >> 8,
                                        (cy - 55 * uu - 136 * vv + 128) >> 8,
                                        (cy + 541 * uu + 128) >> 8);
            if (dalpha) dalpha[x] = 1.0f;
        }
    }
}

static void yuv_to_lstar_row(void *arg, int y0, int y1, int tid) {
    YuvToLstarCtx *c = (YuvToLstarCtx *)arg;
    int gw = c->grid_w, gh = c->grid_h;
    int sw = c->stride_w;
    int uvs = c->uv_stride;
    bool wa = c->write_alpha;
    bool full_box = (c->ax0 == 0 && c->ay0 == 0 && c->ax1 == gw);
    bool sp = c->save_prev && (c->prev_lum != NULL);
    bool blk_skip = c->use_blk_skip && full_box && (c->prep_dirty != NULL) && (c->row_dirty != NULL);
    int hstep = c->hist_step;
    uint32_t *hh = c->hist[tid];
    uint32_t hop = 0, hdk = 0, hbr = 0;
    const float *gray_lut = c->pc_range ? g_yuv_pc_lstar : g_yuv_tv_lstar;

    for (int y = y0; y < y1; y++) {
        float * restrict dlum = c->out_lum + (size_t)y * (size_t)gw;
        float * restrict dalpha = wa ? (c->out_alpha + (size_t)y * (size_t)gw) : NULL;
        float * restrict pl = sp ? (c->prev_lum + (size_t)y * (size_t)gw) : NULL;
        if (y < c->ay0 || y >= c->ay1) {
            if (sp) memcpy(pl, dlum, (size_t)gw * sizeof(float));
            memset(dlum, 0, (size_t)gw * sizeof(float));
            if (dalpha) memset(dalpha, 0, (size_t)gw * sizeof(float));
            continue;
        }
        const uint8_t * restrict yp = c->y_plane + (size_t)y * (size_t)sw;
        const uint8_t * restrict up = c->u_plane + (size_t)(y >> 1) * (size_t)uvs;
        const uint8_t * restrict vp = c->v_plane + (size_t)(y >> 1) * (size_t)uvs;

        if (blk_skip) {
            int gy = y / c->cell_h;
            if (c->row_dirty[gy]) {
                int nbx = c->nbx;
                const uint8_t *pd = c->prep_dirty + (size_t)gy * (size_t)nbx;
                const uint8_t *rd = c->raw_dirty + (size_t)gy * (size_t)nbx;
                const uint8_t *rd2 = (y + 1 < gh) ? (c->raw_dirty + (size_t)((y + 1) / c->cell_h) * (size_t)nbx) : NULL;
                int bx = 0;
                while (bx < nbx) {
                    while (bx < nbx && !pd[bx]) bx++;
                    if (bx >= nbx) break;
                    int rx0 = bx << 4;
                    while (bx < nbx && pd[bx]) bx++;
                    int rx1 = bx << 4;
                    if (rx1 > gw) rx1 = gw;
                    yuv_convert_span(yp, up, vp, dlum, dalpha, pl, gray_lut, c->pc_range, sp, rx0, rx1);
                }
                if (c->comm_y) {
                    uint8_t *cy_dst = c->comm_y + (size_t)y * (size_t)sw;
                    int k = 0;
                    while (k < nbx) {
                        while (k < nbx && !rd[k]) k++;
                        if (k >= nbx) break;
                        int x0 = k << 4;
                        while (k < nbx && rd[k]) k++;
                        int x1 = k << 4;
                        if (x1 > gw) x1 = gw;
                        memcpy(cy_dst + x0, yp + x0, (size_t)(x1 - x0));
                    }
                    if ((y & 1) == 0 && c->comm_u) {
                        uint8_t *cu_dst = c->comm_u + (size_t)(y >> 1) * (size_t)uvs;
                        uint8_t *cv_dst = c->comm_v + (size_t)(y >> 1) * (size_t)uvs;
                        k = 0;
                        while (k < nbx) {
                            while (k < nbx && !(rd[k] || (rd2 && rd2[k]))) k++;
                            if (k >= nbx) break;
                            int ux0 = (k << 4) >> 1;
                            while (k < nbx && (rd[k] || (rd2 && rd2[k]))) k++;
                            int x1 = k << 4;
                            if (x1 > gw) x1 = gw;
                            int ux1 = (x1 + 1) >> 1;
                            memcpy(cu_dst + ux0, up + ux0, (size_t)(ux1 - ux0));
                            memcpy(cv_dst + ux0, vp + ux0, (size_t)(ux1 - ux0));
                        }
                    }
                }
            }
        } else if (full_box) {
            yuv_convert_span(yp, up, vp, dlum, dalpha, pl, gray_lut, c->pc_range, sp, 0, gw);
        } else {
            for (int x = 0; x < gw; x++) {
                if (sp) pl[x] = dlum[x];
                if (x < c->ax0 || x >= c->ax1) {
                    dlum[x] = 0.0f;
                    if (dalpha) dalpha[x] = 0.0f;
                    continue;
                }
                int yy = (int)yp[x];
                int uu = (int)up[x >> 1] - 128;
                int vv = (int)vp[x >> 1] - 128;
                int r, g, b;
                if (c->pc_range) {
                    int cy = yy << 8;
                    r = (cy + 403 * vv + 128) >> 8;
                    g = (cy - 48 * uu - 120 * vv + 128) >> 8;
                    b = (cy + 475 * uu + 128) >> 8;
                } else {
                    int cy = (yy - 16) * 298;
                    r = (cy + 459 * vv + 128) >> 8;
                    g = (cy - 55 * uu - 136 * vv + 128) >> 8;
                    b = (cy + 541 * uu + 128) >> 8;
                }
                dlum[x] = luma_rgb_to_lstar(r, g, b);
                if (dalpha) dalpha[x] = 1.0f;
            }
        }

        if (hstep > 0 && (y % hstep) == 0) {
            for (int x = c->ax0; x < c->ax1; x += hstep) {
                float lv = dlum[x];
                int b = (int)(lv * 255.0f + 0.5f);
                if (b < 0) b = 0;
                if (b > 255) b = 255;
                hh[b]++;
                hop++;
                if (lv < 0.08f) hdk++;
                if (lv > 0.92f) hbr++;
            }
        }
    }
    if (hstep > 0) {
        c->op_cnt[tid] += hop;
        c->dark_cnt[tid] += hdk;
        c->bright_cnt[tid] += hbr;
    }
}

void ma_yuv420_to_lstar_mt(MaWorkerPool *pool, const uint8_t *yuv, int stride_w, int stride_h,
                           int grid_w, int grid_h, bool pc_range,
                           int fit_active_x0, int fit_active_y0,
                           int fit_active_x1, int fit_active_y1,
                           float *out_lum, float *out_alpha, bool write_alpha,
                           MaVideoState *vs) {
    init_srgb_lut();
    size_t y_bytes = (size_t)stride_w * (size_t)stride_h;
    size_t uv_bytes = (size_t)(stride_w >> 1) * (size_t)(stride_h >> 1);
    size_t yuv_total = y_bytes + 2 * uv_bytes;
    YuvToLstarCtx *ctx = vs ? (YuvToLstarCtx *)vs->scratch_hist : calloc(1, sizeof(YuvToLstarCtx));
    if (!ctx) return;

    bool blk_eligible = (vs != NULL && vs->full_box && vs->temporal_active &&
                         vs->blk_nbx > 0 && vs->blk_nby > 0 && vs->cell_h >= 4 &&
                         vs->blk_raw_dirty && vs->blk_prep_dirty && vs->blk_had_mot && vs->row_dirty &&
                         fit_active_x0 == 0 && fit_active_y0 == 0 &&
                         fit_active_x1 == grid_w && fit_active_y1 == grid_h &&
                         vs->blk_nby * vs->cell_h == grid_h);

    bool use_blk = false;
    if (blk_eligible) {
        if (!vs->committed_yuv || vs->committed_yuv_bytes != yuv_total) {
            free(vs->committed_yuv);
            vs->committed_yuv = malloc(yuv_total);
            vs->committed_yuv_bytes = vs->committed_yuv ? yuv_total : 0;
        }
        size_t nblks = (size_t)vs->blk_nbx * (size_t)vs->blk_nby;
        if (vs->committed_yuv) {
            if (!vs->has_prev_frame || !vs->blk_cache_ready) {
                memcpy(vs->committed_yuv, yuv, yuv_total);
                memset(vs->blk_raw_dirty, 1, nblks);
                memset(vs->blk_prep_dirty, 1, nblks);
                memset(vs->blk_had_mot, 0, nblks);
                memset(vs->row_dirty, 1, (size_t)vs->blk_nby);
                vs->blk_cache_ready = true;
                vs->blk_bypass = false;
                vs->blk_dirty_frac = 1.0f;
            } else {
                DirtyDetectCtx dctx = {
                    .y_new = yuv,
                    .u_new = yuv + y_bytes,
                    .v_new = yuv + y_bytes + uv_bytes,
                    .y_old = vs->committed_yuv,
                    .u_old = vs->committed_yuv + y_bytes,
                    .v_old = vs->committed_yuv + y_bytes + uv_bytes,
                    .had_mot = vs->blk_had_mot,
                    .raw_dirty = vs->blk_raw_dirty,
                    .stride_w = stride_w,
                    .uv_stride = stride_w >> 1,
                    .grid_w = grid_w,
                    .grid_h = grid_h,
                    .cell_h = vs->cell_h,
                    .nbx = vs->blk_nbx
                };
                ma_pool_run(pool, vs->blk_nby, detect_dirty_blocks_worker, &dctx);

                /* 3px border-exact dilation for 5x5 blur + 3x3 Scharr */
                int nbx = vs->blk_nbx, nby = vs->blk_nby;
                memset(vs->blk_prep_dirty, 0, nblks);
                memset(vs->row_dirty, 0, (size_t)nby);
                for (int gy = 0; gy < nby; gy++) {
                    const uint8_t *rd = vs->blk_raw_dirty + (size_t)gy * (size_t)nbx;
                    for (int bx = 0; bx < nbx; bx++) {
                        uint8_t f = rd[bx];
                        if (!f) continue;
                        int lx = ((f & 0x02u) && bx > 0) ? (bx - 1) : bx;
                        int rx = ((f & 0x04u) && bx + 1 < nbx) ? (bx + 1) : bx;
                        int ty = ((f & 0x08u) && gy > 0) ? (gy - 1) : gy;
                        int by = ((f & 0x10u) && gy + 1 < nby) ? (gy + 1) : gy;
                        for (int yy = ty; yy <= by; yy++) {
                            vs->row_dirty[yy] = 1;
                            uint8_t *pd = vs->blk_prep_dirty + (size_t)yy * (size_t)nbx;
                            for (int xx = lx; xx <= rx; xx++) pd[xx] = 1;
                        }
                    }
                }
                size_t dirty_blks = 0;
                for (size_t i = 0; i < nblks; i++) dirty_blks += vs->blk_prep_dirty[i];
                vs->blk_dirty_frac = (nblks > 0) ? ((float)dirty_blks / (float)nblks) : 1.0f;
                if (vs->blk_dirty_frac > 0.75f) {
                    /* High dirty coverage (e.g. camera panning): bypass block-skip bookkeeping
                     * and keep committed_yuv synced with a single linear memcpy. */
                    memcpy(vs->committed_yuv, yuv, yuv_total);
                    memset(vs->blk_had_mot, 0, nblks);
                    vs->blk_bypass = true;
                    use_blk = false;
                } else {
                    vs->blk_bypass = false;
                    use_blk = true;
                }
            }
        }
    } else if (vs) {
        vs->blk_cache_ready = false;
    }

    int nt = ma_pool_threads(pool);
    int step = (grid_w >= 960 && grid_h >= 540) ? 6 : 1;
    if (vs) {
        memset(ctx->hist, 0, (size_t)nt * sizeof(ctx->hist[0]));
        memset(ctx->op_cnt, 0, (size_t)nt * sizeof(uint32_t));
        memset(ctx->dark_cnt, 0, (size_t)nt * sizeof(uint32_t));
        memset(ctx->bright_cnt, 0, (size_t)nt * sizeof(uint32_t));
    }
    ctx->y_plane = yuv;
    ctx->u_plane = yuv + y_bytes;
    ctx->v_plane = yuv + y_bytes + uv_bytes;
    ctx->comm_y = (use_blk && vs->committed_yuv) ? vs->committed_yuv : NULL;
    ctx->comm_u = (use_blk && vs->committed_yuv) ? (vs->committed_yuv + y_bytes) : NULL;
    ctx->comm_v = (use_blk && vs->committed_yuv) ? (vs->committed_yuv + y_bytes + uv_bytes) : NULL;
    ctx->raw_dirty = use_blk ? vs->blk_raw_dirty : NULL;
    ctx->prep_dirty = use_blk ? vs->blk_prep_dirty : NULL;
    ctx->row_dirty = use_blk ? vs->row_dirty : NULL;
    ctx->prev_lum = vs ? vs->prev_lum : NULL;
    ctx->save_prev = (vs != NULL && vs->has_prev_frame);
    ctx->use_blk_skip = use_blk;
    ctx->cell_h = vs ? vs->cell_h : 1;
    ctx->nbx = vs ? vs->blk_nbx : 0;
    ctx->stride_w = stride_w;
    ctx->uv_stride = stride_w >> 1;
    ctx->grid_w = grid_w;
    ctx->grid_h = grid_h;
    ctx->pc_range = pc_range;
    ctx->ax0 = fit_active_x0;
    ctx->ay0 = fit_active_y0;
    ctx->ax1 = fit_active_x1;
    ctx->ay1 = fit_active_y1;
    ctx->out_lum = out_lum;
    ctx->out_alpha = out_alpha;
    ctx->write_alpha = write_alpha;
    ctx->hist_step = vs ? step : 0;

    ma_pool_run_steal(pool, grid_h, 32, yuv_to_lstar_row, ctx);

    if (vs && vs->color_active) {
        if (!vs->committed_yuv || vs->committed_yuv_bytes != yuv_total) {
            free(vs->committed_yuv);
            vs->committed_yuv = malloc(yuv_total);
            vs->committed_yuv_bytes = vs->committed_yuv ? yuv_total : 0;
            vs->blk_cache_ready = false;
        }
        if (vs->committed_yuv && !use_blk && !vs->blk_bypass && vs->has_prev_frame) {
            memcpy(vs->committed_yuv, yuv, yuv_total);
        }
        vs->yuv_stride_w = stride_w;
        vs->yuv_stride_h = stride_h;
        vs->yuv_pc_range = pc_range;
    }

    if (vs && vs->color_active && vs->cell_rgb && vs->cols > 0 && vs->rows > 0) {
        int cols = vs->cols, rows = vs->rows;
        int cw = vs->cell_w, ch = vs->cell_h;
        int uvs = stride_w >> 1;
        const uint8_t *yp_base = yuv;
        const uint8_t *up_base = yuv + y_bytes;
        const uint8_t *vp_base = yuv + y_bytes + uv_bytes;
        bool full_sample = (!use_blk || !vs->cell_rgb_valid);
        int nbx = vs->blk_nbx;
        for (int gy = 0; gy < rows; gy++) {
            if (!full_sample && !vs->row_dirty[gy]) continue;
            const uint8_t *bdirty = full_sample ? NULL : (vs->blk_prep_dirty + (size_t)gy * (size_t)nbx);
            int py0 = gy * ch;
            int y0 = (py0 > fit_active_y0) ? py0 : fit_active_y0;
            int y1 = (py0 + ch < fit_active_y1) ? (py0 + ch) : fit_active_y1;
            for (int gx = 0; gx < cols; gx++) {
                int px0 = gx * cw;
                if (bdirty) {
                    int bx0 = px0 >> 4;
                    int bx1 = (px0 + cw - 1) >> 4;
                    bool clean = true;
                    for (int bx = bx0; bx <= bx1; bx++) {
                        if (bdirty[bx]) { clean = false; break; }
                    }
                    if (clean) continue;
                }
                int x0 = (px0 > fit_active_x0) ? px0 : fit_active_x0;
                int x1 = (px0 + cw < fit_active_x1) ? (px0 + cw) : fit_active_x1;
                uint32_t sr = 0, sg = 0, sb = 0, cnt = 0;
                for (int y = y0; y < y1; y++) {
                    const uint8_t *yr = yp_base + (size_t)y * (size_t)stride_w;
                    const uint8_t *ur = up_base + (size_t)(y >> 1) * (size_t)uvs;
                    const uint8_t *vr = vp_base + (size_t)(y >> 1) * (size_t)uvs;
                    for (int x = x0; x < x1; x++) {
                        int yy = (int)yr[x];
                        int uu = (int)ur[x >> 1] - 128;
                        int vv = (int)vr[x >> 1] - 128;
                        int r, g, b;
                        if (pc_range) {
                            int cy = yy << 8;
                            r = (cy + 403 * vv + 128) >> 8;
                            g = (cy - 48 * uu - 120 * vv + 128) >> 8;
                            b = (cy + 475 * uu + 128) >> 8;
                        } else {
                            int cy = (yy - 16) * 298;
                            r = (cy + 459 * vv + 128) >> 8;
                            g = (cy - 55 * uu - 136 * vv + 128) >> 8;
                            b = (cy + 541 * uu + 128) >> 8;
                        }
                        if (r < 0) r = 0; else if (r > 255) r = 255;
                        if (g < 0) g = 0; else if (g > 255) g = 255;
                        if (b < 0) b = 0; else if (b > 255) b = 255;
                        sr += (uint32_t)r;
                        sg += (uint32_t)g;
                        sb += (uint32_t)b;
                        cnt++;
                    }
                }
                uint8_t *dst = vs->cell_rgb + ((size_t)gy * (size_t)cols + (size_t)gx) * 3;
                if (cnt > 0) {
                    dst[0] = (uint8_t)((sr + (cnt >> 1)) / cnt);
                    dst[1] = (uint8_t)((sg + (cnt >> 1)) / cnt);
                    dst[2] = (uint8_t)((sb + (cnt >> 1)) / cnt);
                } else {
                    dst[0] = dst[1] = dst[2] = 0;
                }
            }
        }
        vs->cell_rgb_valid = true;
    }

    if (vs) {
        memset(vs->yuv_hist, 0, sizeof(vs->yuv_hist));
        uint32_t op = 0, dk = 0, br = 0;
        for (int t = 0; t < nt; t++) {
            op += ctx->op_cnt[t];
            dk += ctx->dark_cnt[t];
            br += ctx->bright_cnt[t];
            for (int b = 0; b < 256; b++) vs->yuv_hist[b] += ctx->hist[t][b];
        }
        vs->yuv_op_cnt = op;
        vs->yuv_dk_cnt = dk;
        vs->yuv_br_cnt = br;
        vs->yuv_hist_valid = true;
    } else {
        free(ctx);
    }
}

typedef struct {
    const uint8_t *rgb;
    int w;
    float *out_lum;
    float *out_alpha;
} RgbToLstarCtx;

static void rgb24_to_lstar_row(void *arg, int y0, int y1, int tid) {
    (void)tid;
    const RgbToLstarCtx *c = (const RgbToLstarCtx *)arg;
    int w = c->w;
    for (int y = y0; y < y1; y++) {
        const uint8_t *src = c->rgb + ((size_t)y * (size_t)w) * 3;
        float *dlum = c->out_lum + (size_t)y * (size_t)w;
        float *dalpha = c->out_alpha + (size_t)y * (size_t)w;
        for (int x = 0; x < w; x++) {
            float lum = 0.2126f * g_srgb_lut[src[x * 3 + 0]]
                      + 0.7152f * g_srgb_lut[src[x * 3 + 1]]
                      + 0.0722f * g_srgb_lut[src[x * 3 + 2]];
            if (lum < 0.0f) lum = 0.0f; else if (lum > 1.0f) lum = 1.0f;
            dlum[x] = g_lstar_lut[(int)(lum * 2047.0f + 0.5f)];
            dalpha[x] = 1.0f;
        }
    }
}

typedef struct {
    const uint8_t *rgba;
    int sw;
    int grid_w;
    int cols;
    int rows;
    int cw;
    int ch;
    const int *sx_lut;
    const int *sy_lut;
    uint8_t *out_rgb;
} StillRgbCtx;

static void sample_still_cell_rgb_worker(void *arg, int gy0, int gy1, int tid) {
    (void)tid;
    const StillRgbCtx *c = (const StillRgbCtx *)arg;
    int sw = c->sw, cols = c->cols, cw = c->cw, ch = c->ch;
    for (int gy = gy0; gy < gy1; gy++) {
        int py0 = gy * ch;
        for (int gx = 0; gx < cols; gx++) {
            int px0 = gx * cw;
            uint32_t sr = 0, sg = 0, sb = 0, sa = 0;
            for (int cy = 0; cy < ch; cy++) {
                int sy = c->sy_lut[py0 + cy];
                if (sy < 0) continue;
                const uint8_t *srow = c->rgba + (size_t)sy * (size_t)sw * 4;
                for (int cx = 0; cx < cw; cx++) {
                    int sx = c->sx_lut[px0 + cx];
                    if (sx < 0) continue;
                    const uint8_t *p = srow + (size_t)sx * 4;
                    uint32_t a = p[3];
                    sr += (uint32_t)p[0] * a;
                    sg += (uint32_t)p[1] * a;
                    sb += (uint32_t)p[2] * a;
                    sa += a;
                }
            }
            uint8_t *dst = c->out_rgb + ((size_t)gy * (size_t)cols + (size_t)gx) * 3;
            if (sa > 0) {
                dst[0] = (uint8_t)((sr + (sa >> 1)) / sa);
                dst[1] = (uint8_t)((sg + (sa >> 1)) / sa);
                dst[2] = (uint8_t)((sb + (sa >> 1)) / sa);
            } else {
                dst[0] = dst[1] = dst[2] = 0;
            }
        }
    }
}

static void sample_still_px_rgb_worker(void *arg, int y0, int y1, int tid) {
    (void)tid;
    const StillRgbCtx *c = (const StillRgbCtx *)arg;
    int sw = c->sw, gw = c->grid_w;
    for (int y = y0; y < y1; y++) {
        uint8_t * restrict dst = c->out_rgb + (size_t)y * (size_t)gw * 3;
        int sy = c->sy_lut[y];
        if (sy < 0) {
            memset(dst, 0, (size_t)gw * 3);
            continue;
        }
        const uint8_t * restrict srow = c->rgba + (size_t)sy * (size_t)sw * 4;
        for (int x = 0; x < gw; x++) {
            int sx = c->sx_lut[x];
            if (sx < 0) {
                dst[x * 3 + 0] = 0;
                dst[x * 3 + 1] = 0;
                dst[x * 3 + 2] = 0;
            } else {
                const uint8_t *p = srow + (size_t)sx * 4;
                dst[x * 3 + 0] = p[0];
                dst[x * 3 + 1] = p[1];
                dst[x * 3 + 2] = p[2];
            }
        }
    }
}

static void build_fit_xy_luts(const MaImage *src, const MaConfig *cfg,
                              int grid_w, int grid_h, float focus_x, float focus_y,
                              int *sx_lut, int *sy_lut) {
    int sw = src->width, sh = src->height;
    double sx0 = 0.0, sy0 = 0.0, s_span_w = sw, s_span_h = sh;
    double dx0 = 0.0, dy0 = 0.0, d_span_w = grid_w, d_span_h = grid_h;
    if (cfg->fit == MA_FIT_COVER) {
        double scale = fmax((double)grid_w / sw, (double)grid_h / sh);
        s_span_w = (double)grid_w / scale;
        s_span_h = (double)grid_h / scale;
        sx0 = ((double)sw - s_span_w) * focus_x;
        sy0 = ((double)sh - s_span_h) * focus_y;
        if (sx0 < 0.0) sx0 = 0.0;
        if (sy0 < 0.0) sy0 = 0.0;
        if (sx0 + s_span_w > sw) sx0 = (double)sw - s_span_w;
        if (sy0 + s_span_h > sh) sy0 = (double)sh - s_span_h;
    } else if (cfg->fit == MA_FIT_CONTAIN) {
        double scale = fmin((double)grid_w / sw, (double)grid_h / sh);
        d_span_w = sw * scale;
        d_span_h = sh * scale;
        dx0 = ((double)grid_w - d_span_w) * focus_x;
        dy0 = ((double)grid_h - d_span_h) * focus_y;
    }
    for (int x = 0; x < grid_w; x++) {
        double fx = (double)x + 0.5;
        if (fx < dx0 || fx >= dx0 + d_span_w) {
            sx_lut[x] = -1;
        } else {
            int sx = (int)floor(sx0 + ((fx - dx0) / d_span_w) * s_span_w);
            if (sx < 0) sx = 0;
            if (sx >= sw) sx = sw - 1;
            sx_lut[x] = sx;
        }
    }
    for (int y = 0; y < grid_h; y++) {
        double fy = (double)y + 0.5;
        if (fy < dy0 || fy >= dy0 + d_span_h) {
            sy_lut[y] = -1;
        } else {
            int sy = (int)floor(sy0 + ((fy - dy0) / d_span_h) * s_span_h);
            if (sy < 0) sy = 0;
            if (sy >= sh) sy = sh - 1;
            sy_lut[y] = sy;
        }
    }
}

void ma_sample_still_cell_rgb_mt(MaWorkerPool *pool, const MaImage *src, const MaConfig *cfg,
                                 int grid_w, int grid_h, float focus_x, float focus_y,
                                 int cols, int rows, int cw, int ch,
                                 uint8_t *out_rgb) {
    if (!src || !src->rgba || !cfg || !out_rgb || cols <= 0 || rows <= 0 || cw <= 0 || ch <= 0) return;
    int *sx_lut = malloc((size_t)grid_w * sizeof(int));
    int *sy_lut = malloc((size_t)grid_h * sizeof(int));
    if (!sx_lut || !sy_lut) { free(sx_lut); free(sy_lut); return; }
    build_fit_xy_luts(src, cfg, grid_w, grid_h, focus_x, focus_y, sx_lut, sy_lut);
    StillRgbCtx ctx = {
        .rgba = src->rgba, .sw = src->width, .grid_w = grid_w,
        .cols = cols, .rows = rows, .cw = cw, .ch = ch,
        .sx_lut = sx_lut, .sy_lut = sy_lut, .out_rgb = out_rgb
    };
    ma_pool_run_steal(pool, rows, 4, sample_still_cell_rgb_worker, &ctx);
    free(sx_lut);
    free(sy_lut);
}

void ma_sample_still_cell_rgb(const MaImage *src, const MaConfig *cfg,
                              int grid_w, int grid_h, float focus_x, float focus_y,
                              int cols, int rows, int cw, int ch,
                              uint8_t *out_rgb) {
    ma_sample_still_cell_rgb_mt(NULL, src, cfg, grid_w, grid_h, focus_x, focus_y,
                                cols, rows, cw, ch, out_rgb);
}

void ma_sample_still_px_rgb_mt(MaWorkerPool *pool, const MaImage *src, const MaConfig *cfg,
                               int grid_w, int grid_h, float focus_x, float focus_y,
                               uint8_t *out_rgb) {
    if (!src || !src->rgba || !cfg || !out_rgb || grid_w <= 0 || grid_h <= 0) return;
    int *sx_lut = malloc((size_t)grid_w * sizeof(int));
    int *sy_lut = malloc((size_t)grid_h * sizeof(int));
    if (!sx_lut || !sy_lut) { free(sx_lut); free(sy_lut); return; }
    build_fit_xy_luts(src, cfg, grid_w, grid_h, focus_x, focus_y, sx_lut, sy_lut);
    StillRgbCtx ctx = {
        .rgba = src->rgba, .sw = src->width, .grid_w = grid_w,
        .sx_lut = sx_lut, .sy_lut = sy_lut, .out_rgb = out_rgb
    };
    ma_pool_run_steal(pool, grid_h, 16, sample_still_px_rgb_worker, &ctx);
    free(sx_lut);
    free(sy_lut);
}

void ma_sample_still_px_rgb(const MaImage *src, const MaConfig *cfg,
                            int grid_w, int grid_h, float focus_x, float focus_y,
                            uint8_t *out_rgb) {
    ma_sample_still_px_rgb_mt(NULL, src, cfg, grid_w, grid_h, focus_x, focus_y, out_rgb);
}

void ma_srgb_rgb24_to_lstar_mt(MaWorkerPool *pool, const uint8_t *rgb, int w, int h,
                               float *out_lum, float *out_alpha) {
    init_srgb_lut();
    RgbToLstarCtx ctx = { .rgb = rgb, .w = w, .out_lum = out_lum, .out_alpha = out_alpha };
    ma_pool_run(pool, h, rgb24_to_lstar_row, &ctx);
}

/* Fast separable 5-tap Gaussian blur [1 4 6 4 1]/16 */
typedef struct {
    const float *src;
    float *dst;
    float *tmp;
    int w;
    int h;
} Blur5Ctx;

static void blur5_horiz_worker(void *arg, int y0, int y1, int tid) {
    (void)tid;
    const Blur5Ctx *c = (const Blur5Ctx *)arg;
    int w = c->w;
    const float inv16 = 1.0f / 16.0f;
    for (int y = y0; y < y1; y++) {
        const float * restrict r = c->src + (size_t)y * (size_t)w;
        float * restrict t = c->tmp + (size_t)y * (size_t)w;
        if (w < 6) {
            for (int x = 0; x < w; x++) {
                int xm2 = (x >= 2) ? x - 2 : 0;
                int xm1 = (x >= 1) ? x - 1 : 0;
                int xp1 = (x + 1 < w) ? x + 1 : w - 1;
                int xp2 = (x + 2 < w) ? x + 2 : w - 1;
                t[x] = (r[xm2] + 4.0f * r[xm1] + 6.0f * r[x] + 4.0f * r[xp1] + r[xp2]) * inv16;
            }
            continue;
        }
        t[0] = (r[0] + 4.0f * r[0] + 6.0f * r[0] + 4.0f * r[1] + r[2]) * inv16;
        t[1] = (r[0] + 4.0f * r[0] + 6.0f * r[1] + 4.0f * r[2] + r[3]) * inv16;
        for (int x = 2; x < w - 2; x++) {
            t[x] = (r[x - 2] + 4.0f * r[x - 1] + 6.0f * r[x] + 4.0f * r[x + 1] + r[x + 2]) * inv16;
        }
        t[w - 2] = (r[w - 4] + 4.0f * r[w - 3] + 6.0f * r[w - 2] + 4.0f * r[w - 1] + r[w - 1]) * inv16;
        t[w - 1] = (r[w - 3] + 4.0f * r[w - 2] + 6.0f * r[w - 1] + 4.0f * r[w - 1] + r[w - 1]) * inv16;
    }
}

static void blur5_vert_worker(void *arg, int y0, int y1, int tid) {
    (void)tid;
    const Blur5Ctx *c = (const Blur5Ctx *)arg;
    int w = c->w;
    int h = c->h;
    const float inv16 = 1.0f / 16.0f;
    for (int y = y0; y < y1; y++) {
        int ym2 = (y >= 2) ? y - 2 : 0;
        int ym1 = (y >= 1) ? y - 1 : 0;
        int yp1 = (y + 1 < h) ? y + 1 : h - 1;
        int yp2 = (y + 2 < h) ? y + 2 : h - 1;
        const float * restrict rm2 = c->tmp + (size_t)ym2 * (size_t)w;
        const float * restrict rm1 = c->tmp + (size_t)ym1 * (size_t)w;
        const float * restrict r0  = c->tmp + (size_t)y   * (size_t)w;
        const float * restrict rp1 = c->tmp + (size_t)yp1 * (size_t)w;
        const float * restrict rp2 = c->tmp + (size_t)yp2 * (size_t)w;
        float * restrict d = c->dst + (size_t)y * (size_t)w;
        for (int x = 0; x < w; x++) {
            d[x] = (rm2[x] + 4.0f * rm1[x] + 6.0f * r0[x] + 4.0f * rp1[x] + rp2[x]) * inv16;
        }
    }
}

static void blur5_mt(MaWorkerPool *pool, const float *src, float *dst, float *tmp, int w, int h) {
    Blur5Ctx ctx = { .src = src, .dst = dst, .tmp = tmp, .w = w, .h = h };
    ma_pool_run_steal(pool, h, 16, blur5_horiz_worker, &ctx);
    ma_pool_run_steal(pool, h, 16, blur5_vert_worker, &ctx);
}

/* Tile-based Contrast Limited Adaptive Histogram Equalization + Fused Stretch & Tone LUT */
typedef struct {
    const float *lum;
    const float *alpha;
    float *out;
    int w;
    int h;
    float strength;
    int step;
    float lo_anchor;
    float inv_span;
    float stretch_blend;
    bool do_stretch;
    bool do_tone;
    bool full_box;
    float cdfs[6 * 128 * 8]; /* [ty][bin][tx] layout for contiguous L1 row CDF interp */
    float tile_gain[6 * 8];
    const int *tx0;
    const int *tx1;
    const float *wx;
    const float *tone_lut;
    int seg_x0[16];
    int seg_x1[16];
    int seg_tx0[16];
    int seg_tx1[16];
    int n_seg;
    const uint8_t *prep_dirty;
    const uint8_t *row_dirty;
    bool use_blk_skip;
    int cell_h;
    int nbx;
} ClaheCtx;

static void clahe_tile_worker(void *arg, int t0, int t1, int tid) {
    (void)tid;
    ClaheCtx *c = (ClaheCtx *)arg;
    const int TX = 8, TY = 6, BINS = 128;
    int w = c->w, h = c->h, st = c->step;
    bool ds = c->do_stretch, fb = c->full_box;
    float lo = c->lo_anchor, invs = c->inv_span, sb = c->stretch_blend;

    for (int tile = t0; tile < t1; tile++) {
        int ty = tile / TX;
        int tx = tile % TX;
        int y0 = (ty * h) / TY;
        int y1 = ((ty + 1) * h) / TY;
        int x0 = (tx * w) / TX;
        int x1 = ((tx + 1) * w) / TX;

        uint32_t hist[128] = {0};
        uint32_t cnt = 0;
        for (int y = y0; y < y1; y += st) {
            const float *lrow = c->lum + (size_t)y * (size_t)w;
            const float *arow = c->alpha + (size_t)y * (size_t)w;
            for (int x = x0; x < x1; x += st) {
                if (!fb && arow[x] < 0.2f) continue;
                float v = lrow[x];
                if (ds) v = lerpf(v, clampf((v - lo) * invs, 0.0f, 1.0f), sb);
                int b = (int)(v * (BINS - 1) + 0.5f);
                if (b < 0) b = 0;
                if (b >= BINS) b = BINS - 1;
                hist[b]++;
                cnt++;
            }
        }

        float *cdf_base = &c->cdfs[(size_t)ty * (BINS * TX) + (size_t)tx];
        if (cnt < 16) {
            for (int i = 0; i < BINS; i++) {
                cdf_base[(size_t)i * TX] = (float)i / (BINS - 1);
            }
            c->tile_gain[tile] = 0.0f;
            continue;
        }

        uint32_t acc_s = 0, t_lo = (uint32_t)(cnt * 0.02f), t_hi = (uint32_t)(cnt * 0.98f);
        int b_lo = 0, b_hi = BINS - 1;
        bool got_lo = false;
        for (int i = 0; i < BINS; i++) {
            acc_s += hist[i];
            if (!got_lo && acc_s >= t_lo) { b_lo = i; got_lo = true; }
            if (acc_s >= t_hi) { b_hi = i; break; }
        }
        float tspan = (float)(b_hi - b_lo) / (float)(BINS - 1);
        c->tile_gain[tile] = clampf((tspan - 0.03f) / 0.14f, 0.0f, 1.0f);

        uint32_t clip = (uint32_t)fmaxf(2.0f, 2.0f * (float)cnt / BINS);
        uint32_t excess = 0;
        for (int i = 0; i < BINS; i++) {
            if (hist[i] > clip) {
                excess += hist[i] - clip;
                hist[i] = clip;
            }
        }
        uint32_t add = excess / BINS;
        uint32_t rem = excess % BINS;
        for (int i = 0; i < BINS; i++) {
            hist[i] += add + (i < (int)rem ? 1 : 0);
        }

        uint32_t acc = 0;
        float inv_cnt = 1.0f / (float)cnt;
        for (int i = 0; i < BINS; i++) {
            acc += hist[i];
            cdf_base[(size_t)i * TX] = (float)acc * inv_cnt;
        }
    }
}

#if MA_HAS_RUNTIME_AVX2
static MA_TARGET_AVX2 int clahe_interp_seg_span_avx2(
    const float * restrict lrow, float * restrict orow,
    const float * restrict row_cdf, const float * restrict wx, const float * restrict tlut,
    int tx0, int tx1, float rg0, float drg, float str,
    bool ds, float lo, float invs, float sb, bool dt, int sx, int ex) {
    const int BINS = 128;
    int x = sx;
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_one = _mm256_set1_ps(1.0f);
    const __m256 v_006 = _mm256_set1_ps(0.06f);
    const __m256 v_inv018 = _mm256_set1_ps(1.0f / 0.18f);
    const __m256 v_145 = _mm256_set1_ps(1.45f);
    const __m256 v_005 = _mm256_set1_ps(0.05f);
    const __m256 v_127 = _mm256_set1_ps((float)(BINS - 1));
    const __m256 v_1023 = _mm256_set1_ps(1023.0f);
    const __m256 v_lo = _mm256_set1_ps(lo);
    const __m256 v_invs = _mm256_set1_ps(invs);
    const __m256 v_sb = _mm256_set1_ps(sb);
    const __m256 v_str = _mm256_set1_ps(str);
    const __m256 v_rg0 = _mm256_set1_ps(rg0);
    const __m256 v_drg = _mm256_set1_ps(drg);

    for (; x + 8 <= ex; x += 8) {
        __m256 v = _mm256_loadu_ps(lrow + x);
        if (ds) {
            __m256 vs = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(v, v_lo), v_invs), v_zero), v_one);
            v = _mm256_fmadd_ps(v_sb, _mm256_sub_ps(vs, v), v);
        }
        __m256 m_gt = _mm256_cmp_ps(v, v_006, _CMP_GT_OQ);
        if (_mm256_movemask_ps(m_gt) != 0) {
            __m256 vc = _mm256_max_ps(_mm256_min_ps(v, v_one), v_zero);
            __m256i bin = _mm256_cvtps_epi32(_mm256_mul_ps(vc, v_127));
            __m256i idx8 = _mm256_slli_epi32(bin, 3);
            __m256 c0 = _mm256_i32gather_ps(row_cdf + tx0, idx8, 4);
            __m256 c1 = _mm256_i32gather_ps(row_cdf + tx1, idx8, 4);
            __m256 wxf = _mm256_loadu_ps(wx + x);
            __m256 eq = _mm256_fmadd_ps(wxf, _mm256_sub_ps(c1, c0), c0);
            __m256 lg = _mm256_fmadd_ps(wxf, v_drg, v_rg0);
            __m256 dg = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(v, v_006), v_inv018), v_zero), v_one);
            __m256 max_eq = _mm256_fmadd_ps(v, v_145, v_005);
            eq = _mm256_min_ps(eq, max_eq);
            __m256 veq = _mm256_min_ps(_mm256_max_ps(_mm256_fmadd_ps(_mm256_mul_ps(v_str, _mm256_mul_ps(lg, dg)), _mm256_sub_ps(eq, v), v), v_zero), v_one);
            v = _mm256_blendv_ps(v, veq, m_gt);
        }
        if (dt) {
            __m256 vc = _mm256_max_ps(_mm256_min_ps(v, v_one), v_zero);
            __m256i ti = _mm256_cvtps_epi32(_mm256_mul_ps(vc, v_1023));
            v = _mm256_i32gather_ps(tlut, ti, 4);
        }
        _mm256_storeu_ps(orow + x, v);
    }
    return x;
}
#endif

static void clahe_interp_seg_span(
    const float * restrict lrow, const float * restrict arow, float * restrict orow,
    const float * restrict row_cdf, const float * restrict wx, const float * restrict tlut,
    int tx0, int tx1, float rg0, float drg, float str,
    bool ds, float lo, float invs, float sb, bool dt, bool fb, int sx, int ex) {
    const int TX = 8, BINS = 128;
    int x = sx;
#if MA_HAS_RUNTIME_AVX2
    if (fb && ma_cpu_avx2_fma()) {
        x = clahe_interp_seg_span_avx2(lrow, orow, row_cdf, wx, tlut,
                                       tx0, tx1, rg0, drg, str,
                                       ds, lo, invs, sb, dt, sx, ex);
    }
#elif defined(__AVX2__)
    if (fb) {
        const __m256 v_zero = _mm256_setzero_ps();
        const __m256 v_one = _mm256_set1_ps(1.0f);
        const __m256 v_006 = _mm256_set1_ps(0.06f);
        const __m256 v_inv018 = _mm256_set1_ps(1.0f / 0.18f);
        const __m256 v_145 = _mm256_set1_ps(1.45f);
        const __m256 v_005 = _mm256_set1_ps(0.05f);
        const __m256 v_127 = _mm256_set1_ps((float)(BINS - 1));
        const __m256 v_1023 = _mm256_set1_ps(1023.0f);
        const __m256 v_lo = _mm256_set1_ps(lo);
        const __m256 v_invs = _mm256_set1_ps(invs);
        const __m256 v_sb = _mm256_set1_ps(sb);
        const __m256 v_str = _mm256_set1_ps(str);
        const __m256 v_rg0 = _mm256_set1_ps(rg0);
        const __m256 v_drg = _mm256_set1_ps(drg);

        for (; x + 8 <= ex; x += 8) {
            __m256 v = _mm256_loadu_ps(lrow + x);
            if (ds) {
                __m256 vs = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(v, v_lo), v_invs), v_zero), v_one);
                v = _mm256_fmadd_ps(v_sb, _mm256_sub_ps(vs, v), v);
            }
            __m256 m_gt = _mm256_cmp_ps(v, v_006, _CMP_GT_OQ);
            if (_mm256_movemask_ps(m_gt) != 0) {
                __m256 vc = _mm256_max_ps(_mm256_min_ps(v, v_one), v_zero);
                __m256i bin = _mm256_cvtps_epi32(_mm256_mul_ps(vc, v_127));
                __m256i idx8 = _mm256_slli_epi32(bin, 3);
                __m256 c0 = _mm256_i32gather_ps(row_cdf + tx0, idx8, 4);
                __m256 c1 = _mm256_i32gather_ps(row_cdf + tx1, idx8, 4);
                __m256 wxf = _mm256_loadu_ps(wx + x);
                __m256 eq = _mm256_fmadd_ps(wxf, _mm256_sub_ps(c1, c0), c0);
                __m256 lg = _mm256_fmadd_ps(wxf, v_drg, v_rg0);
                __m256 dg = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(v, v_006), v_inv018), v_zero), v_one);
                __m256 max_eq = _mm256_fmadd_ps(v, v_145, v_005);
                eq = _mm256_min_ps(eq, max_eq);
                __m256 veq = _mm256_min_ps(_mm256_max_ps(_mm256_fmadd_ps(_mm256_mul_ps(v_str, _mm256_mul_ps(lg, dg)), _mm256_sub_ps(eq, v), v), v_zero), v_one);
                v = _mm256_blendv_ps(v, veq, m_gt);
            }
            if (dt) {
                __m256 vc = _mm256_max_ps(_mm256_min_ps(v, v_one), v_zero);
                __m256i ti = _mm256_cvtps_epi32(_mm256_mul_ps(vc, v_1023));
                v = _mm256_i32gather_ps(tlut, ti, 4);
            }
            _mm256_storeu_ps(orow + x, v);
        }
    }
#endif
    for (; x < ex; x++) {
        float v = lrow[x];
        if (ds) v = lerpf(v, clampf((v - lo) * invs, 0.0f, 1.0f), sb);
        if ((fb || arow[x] >= 0.05f) && v > 0.06f) {
            float vc = (v < 1.0f) ? v : 1.0f;
            int bin = (int)(vc * (BINS - 1) + 0.5f);
            const float *rc = row_cdf + bin * TX;
            float wxf = wx[x];
            float eq = rc[tx0] + wxf * (rc[tx1] - rc[tx0]);
            float lg = rg0 + wxf * drg;
            float dark_gate = (v < 0.24f) ? ((v - 0.06f) * (1.0f / 0.18f)) : 1.0f;
            float max_eq = v * 1.45f + 0.05f;
            if (eq > max_eq) eq = max_eq;
            v = clampf(v + (eq - v) * (str * lg * dark_gate), 0.0f, 1.0f);
        }
        if (dt) v = tlut[(int)(clampf(v, 0.0f, 1.0f) * 1023.0f + 0.5f)];
        orow[x] = v;
    }
}

static void clahe_interp_worker(void *arg, int y0, int y1, int tid) {
    (void)tid;
    ClaheCtx *c = (ClaheCtx *)arg;
    const int TX = 8, TY = 6, BINS = 128;
    int w = c->w, h = c->h;
    float tile_h = (float)h / TY;
    float str = c->strength;
    bool do_clahe = (str > 0.001f && w >= 32 && h >= 32);
    bool ds = c->do_stretch, dt = c->do_tone, fb = c->full_box;
    bool blk_skip = c->use_blk_skip && fb && c->prep_dirty && c->row_dirty;
    float lo = c->lo_anchor, invs = c->inv_span, sb = c->stretch_blend;
    const float * restrict tlut = c->tone_lut;
    const float * restrict wx = c->wx;

    float row_cdf[128 * 8];
    float row_gain[8];
    int last_cdf_y = -100, last_ty0 = -1, last_ty1 = -1;

    for (int y = y0; y < y1; y++) {
        int gy = blk_skip ? (y / c->cell_h) : 0;
        if (blk_skip && !c->row_dirty[gy]) continue;

        const float * restrict lrow = c->lum + (size_t)y * (size_t)w;
        const float * restrict arow = fb ? NULL : (c->alpha + (size_t)y * (size_t)w);
        float * restrict orow = c->out + (size_t)y * (size_t)w;

        if (!do_clahe) {
            if (blk_skip) {
                int nbx = c->nbx;
                const uint8_t *pd = c->prep_dirty + (size_t)gy * (size_t)nbx;
                int bx = 0;
                while (bx < nbx) {
                    while (bx < nbx && !pd[bx]) bx++;
                    if (bx >= nbx) break;
                    int rx0 = bx << 4;
                    while (bx < nbx && pd[bx]) bx++;
                    int rx1 = bx << 4;
                    if (rx1 > w) rx1 = w;
                    for (int x = rx0; x < rx1; x++) {
                        float v = lrow[x];
                        if (ds) v = lerpf(v, clampf((v - lo) * invs, 0.0f, 1.0f), sb);
                        if (dt) v = tlut[(int)(clampf(v, 0.0f, 1.0f) * 1023.0f + 0.5f)];
                        orow[x] = v;
                    }
                }
            } else {
                for (int x = 0; x < w; x++) {
                    float v = lrow[x];
                    if (ds) v = lerpf(v, clampf((v - lo) * invs, 0.0f, 1.0f), sb);
                    if (dt) v = tlut[(int)(clampf(v, 0.0f, 1.0f) * 1023.0f + 0.5f)];
                    orow[x] = v;
                }
            }
            continue;
        }

        float fy = ((float)y + 0.5f) / tile_h - 0.5f;
        int ty0 = (int)floorf(fy);
        int ty1 = ty0 + 1;
        float wy = fy - ty0;
        if (ty0 < 0) { ty0 = 0; ty1 = 0; wy = 0.0f; }
        if (ty1 >= TY) { ty1 = TY - 1; if (ty0 >= TY) ty0 = TY - 1; wy = 0.0f; }

        if (ty0 != last_ty0 || ty1 != last_ty1 || (y - last_cdf_y) >= 4 || y < y0 + 2) {
            const float * restrict c0 = c->cdfs + (size_t)ty0 * (BINS * TX);
            const float * restrict c1 = c->cdfs + (size_t)ty1 * (BINS * TX);
            for (int i = 0; i < BINS * TX; i++) {
                row_cdf[i] = c0[i] + wy * (c1[i] - c0[i]);
            }
            const float *g0p = c->tile_gain + ty0 * TX;
            const float *g1p = c->tile_gain + ty1 * TX;
            for (int tx = 0; tx < TX; tx++) {
                row_gain[tx] = g0p[tx] + wy * (g1p[tx] - g0p[tx]);
            }
            last_ty0 = ty0;
            last_ty1 = ty1;
            last_cdf_y = y;
        }

        if (blk_skip) {
            int nbx = c->nbx;
            const uint8_t *pd = c->prep_dirty + (size_t)gy * (size_t)nbx;
            int bx = 0;
            while (bx < nbx) {
                while (bx < nbx && !pd[bx]) bx++;
                if (bx >= nbx) break;
                int rx0 = bx << 4;
                while (bx < nbx && pd[bx]) bx++;
                int rx1 = bx << 4;
                if (rx1 > w) rx1 = w;
                for (int seg = 0; seg < c->n_seg; seg++) {
                    int sx = (c->seg_x0[seg] > rx0) ? c->seg_x0[seg] : rx0;
                    int ex = (c->seg_x1[seg] < rx1) ? c->seg_x1[seg] : rx1;
                    if (sx >= ex) continue;
                    int tx0 = c->seg_tx0[seg], tx1 = c->seg_tx1[seg];
                    clahe_interp_seg_span(lrow, arow, orow, row_cdf, wx, tlut,
                                          tx0, tx1, row_gain[tx0], row_gain[tx1] - row_gain[tx0],
                                          str, ds, lo, invs, sb, dt, true, sx, ex);
                }
            }
        } else {
            for (int seg = 0; seg < c->n_seg; seg++) {
                int tx0 = c->seg_tx0[seg], tx1 = c->seg_tx1[seg];
                clahe_interp_seg_span(lrow, arow, orow, row_cdf, wx, tlut,
                                      tx0, tx1, row_gain[tx0], row_gain[tx1] - row_gain[tx0],
                                      str, ds, lo, invs, sb, dt, fb,
                                      c->seg_x0[seg], c->seg_x1[seg]);
            }
        }
    }
}

static void init_clahe_xtable(int w, int *tx0, int *tx1, float *wx) {
    const int TX = 8;
    float tile_w = (float)w / TX;
    for (int x = 0; x < w; x++) {
        float fx = ((float)x + 0.5f) / tile_w - 0.5f;
        int x0 = (int)floorf(fx);
        int x1 = x0 + 1;
        float wxf = fx - x0;
        if (x0 < 0) { x0 = 0; x1 = 0; wxf = 0.0f; }
        if (x1 >= TX) { x1 = TX - 1; if (x0 >= TX) x0 = TX - 1; wxf = 0.0f; }
        tx0[x] = x0;
        tx1[x] = x1;
        wx[x] = wxf;
    }
}

static void build_clahe_segments(ClaheCtx *c, int w, const int *tx0, const int *tx1) {
    int n = 0;
    int x = 0;
    while (x < w && n < 16) {
        int t0 = tx0[x], t1 = tx1[x], s = x;
        while (x < w && tx0[x] == t0 && tx1[x] == t1) x++;
        c->seg_x0[n] = s;
        c->seg_x1[n] = x;
        c->seg_tx0[n] = t0;
        c->seg_tx1[n] = t1;
        n++;
    }
    c->n_seg = n;
}

static uint32_t hist_percentile_bin(const uint32_t hist[256], uint32_t total, float q) {
    if (total == 0) return 128;
    uint32_t target = (uint32_t)(q * (float)total);
    if (target == 0) target = 1;
    uint32_t acc = 0;
    for (uint32_t i = 0; i < 256; i++) {
        acc += hist[i];
        if (acc >= target) return i;
    }
    return 255;
}

static bool detect_light_paper(const float *lum, const float *alpha, int w, int h,
                               float *out_paper_l) {
    uint32_t hist[256] = {0};
    uint32_t border_hist[256] = {0};
    uint32_t top_hist[256] = {0};
    uint32_t total = 0, border_total = 0, top_total = 0;
    int bw = (w / 12 > 4) ? w / 12 : 4;
    int bh = (h / 12 > 4) ? h / 12 : 4;
    int step = (w >= 960 && h >= 540) ? 4 : 1;

    for (int y = 0; y < h; y += step) {
        bool is_top = (y < bh);
        bool is_by = is_top || (y >= h - bh);
        bool upper_half = (y < h / 2);
        for (int x = 0; x < w; x += step) {
            size_t idx = (size_t)y * w + x;
            if (alpha[idx] < 0.5f) continue;
            int b = (int)(lum[idx] * 255.0f + 0.5f);
            if (b < 0) b = 0;
            if (b > 255) b = 255;
            hist[b]++;
            total++;
            bool is_bx = (x < bw || x >= w - bw);
            if (is_by || is_bx) {
                border_hist[b]++;
                border_total++;
            }
            if (is_top || (upper_half && is_bx)) {
                top_hist[b]++;
                top_total++;
            }
        }
    }

    if (total < 64) {
        *out_paper_l = 1.0f;
        return false;
    }

    const uint32_t *ref_h = (top_total >= 16) ? top_hist : ((border_total > 0) ? border_hist : hist);
    uint32_t ref_tot = (top_total >= 16) ? top_total : ((border_total > 0) ? border_total : total);
    uint32_t t25_b = hist_percentile_bin(ref_h, ref_tot, 0.25f);
    uint32_t t50_b = hist_percentile_bin(ref_h, ref_tot, 0.50f);
    uint32_t t75_b = hist_percentile_bin(ref_h, ref_tot, 0.75f);
    float b50 = (border_total > 0) ? ((float)hist_percentile_bin(border_hist, border_total, 0.50f) / 255.0f) : 0.5f;

    float t25 = (float)t25_b / 255.0f;
    float t50 = (float)t50_b / 255.0f;
    float t75 = (float)t75_b / 255.0f;
    float p02 = (float)hist_percentile_bin(hist, total, 0.02f) / 255.0f;

    uint32_t near_cnt = 0, dark_cnt = 0, mid_cnt = 0;
    uint32_t bright_legacy = 0, dark_legacy = 0, mid_legacy = 0;
    int near_lo = (int)t50_b - 31;
    int near_hi = (int)t50_b + 31;
    for (int i = 0; i < 256; i++) {
        if (i >= near_lo && i <= near_hi) near_cnt += hist[i];
        if (i <= 89) dark_cnt += hist[i];
        else if (i < near_lo && i > 76) mid_cnt += hist[i];

        if (i >= 210) bright_legacy += hist[i];
        else if (i <= 70) dark_legacy += hist[i];
        else mid_legacy += hist[i];
    }

    float near_paper = (float)near_cnt / (float)total;
    float f_dark = (float)dark_cnt / (float)total;
    float f_mid = (float)mid_cnt / (float)total;
    float f_bright_leg = (float)bright_legacy / (float)total;
    float f_dark_leg = (float)dark_legacy / (float)total;
    float f_mid_leg = (float)mid_legacy / (float)total;

    *out_paper_l = t50;

    /* Uniform bright-paper / light-backdrop art (white paper, off-white, or clean light-gray sky) */
    bool uniform_light_paper =
        (t50 >= 0.76f && (t75 - t25) <= 0.085f && near_paper >= 0.48f &&
         f_mid <= 0.32f && (f_dark > 0.003f || (t50 - p02) > 0.22f));

    bool legacy_light_paper =
        (b50 > 0.84f && f_bright_leg > 0.55f && f_dark_leg > 0.004f && f_mid_leg < 0.32f);

    return uniform_light_paper || legacy_light_paper;
}

typedef struct {
    const float *lum;
    const float *alpha;
    int w;
    int step;
    uint32_t hist[32][256];
    uint32_t op_cnt[32];
    uint32_t dark_cnt[32];
    uint32_t bright_cnt[32];
} HistMtCtx;

static void hist_mt_worker(void *arg, int y0, int y1, int tid) {
    HistMtCtx *c = (HistMtCtx *)arg;
    uint32_t *h = c->hist[tid];
    uint32_t op = 0, dk = 0, br = 0;
    int w = c->w, st = c->step;
    for (int y = y0; y < y1; y += st) {
        const float *lrow = c->lum + (size_t)y * (size_t)w;
        const float *arow = c->alpha + (size_t)y * (size_t)w;
        for (int x = 0; x < w; x += st) {
            if (arow[x] < 0.2f) continue;
            float lv = lrow[x];
            int b = (int)(lv * 255.0f + 0.5f);
            if (b < 0) b = 0;
            if (b > 255) b = 255;
            h[b]++;
            op++;
            if (lv < 0.08f) dk++;
            if (lv > 0.92f) br++;
        }
    }
    c->op_cnt[tid] += op;
    c->dark_cnt[tid] += dk;
    c->bright_cnt[tid] += br;
}

typedef struct {
    float lut[1024];
} ToneLutCtx;

typedef struct {
    const float *work_a;
    const float *work_b;
    const float *alpha;
    const float *lum;
    const float *prev_lum;
    float *grad_mag;
    float *jxx;
    float *jxy;
    float *jyy;
    float *work_c;
    float *ink;
    float *motion;
    float *cell_mot;
    float *blur_scratch;
    const uint8_t *prep_dirty;
    const uint8_t *row_dirty;
    uint8_t *had_mot;
    bool use_blk_skip;
    int nbx;
    int w;
    int h;
    int cols;
    int rows;
    int cell_w;
    int cell_h;
    float sharpness;
    float motion_boost;
    bool fuse_hybrid_ink;
    bool full_box;
    bool light_theme;
    bool invert;
    float bf;
    float lo;
    float hi;
} ScharrMotionCtx;

static inline void blur5_horiz_row(const float * restrict r, float * restrict t, int w) {
    const float inv16 = 1.0f / 16.0f;
    t[0] = (r[0] + 4.0f * r[0] + 6.0f * r[0] + 4.0f * r[1] + r[2]) * inv16;
    t[1] = (r[0] + 4.0f * r[0] + 6.0f * r[1] + 4.0f * r[2] + r[3]) * inv16;
    for (int x = 2; x < w - 2; x++) {
        t[x] = (r[x - 2] + 4.0f * r[x - 1] + 6.0f * r[x] + 4.0f * r[x + 1] + r[x + 2]) * inv16;
    }
    t[w - 2] = (r[w - 4] + 4.0f * r[w - 3] + 6.0f * r[w - 2] + 4.0f * r[w - 1] + r[w - 1]) * inv16;
    t[w - 1] = (r[w - 3] + 4.0f * r[w - 2] + 6.0f * r[w - 1] + 4.0f * r[w - 1] + r[w - 1]) * inv16;
}

static inline void blur5_horiz_row_span(const float * restrict r, float * restrict t, int w, int rx0, int rx1) {
    if (rx0 <= 0 && rx1 >= w) {
        blur5_horiz_row(r, t, w);
        return;
    }
    const float inv16 = 1.0f / 16.0f;
    if (w < 8) {
        for (int x = rx0; x < rx1; x++) {
            int xm2 = (x >= 2) ? (x - 2) : 0;
            int xm1 = (x >= 1) ? (x - 1) : 0;
            int xp1 = (x + 1 < w) ? (x + 1) : (w - 1);
            int xp2 = (x + 2 < w) ? (x + 2) : (w - 1);
            t[x] = (r[xm2] + 4.0f * r[xm1] + 6.0f * r[x] + 4.0f * r[xp1] + r[xp2]) * inv16;
        }
        return;
    }
    if (rx0 <= 0 && rx1 > 0) {
        t[0] = (r[0] + 4.0f * r[0] + 6.0f * r[0] + 4.0f * r[1] + r[2]) * inv16;
    }
    if (rx0 <= 1 && rx1 > 1) {
        t[1] = (r[0] + 4.0f * r[0] + 6.0f * r[1] + 4.0f * r[2] + r[3]) * inv16;
    }
    int xs = (rx0 > 2) ? rx0 : 2;
    int xe = (rx1 < w - 2) ? rx1 : (w - 2);
    for (int x = xs; x < xe; x++) {
        t[x] = (r[x - 2] + 4.0f * r[x - 1] + 6.0f * r[x] + 4.0f * r[x + 1] + r[x + 2]) * inv16;
    }
    if (rx0 <= w - 2 && rx1 > w - 2) {
        t[w - 2] = (r[w - 4] + 4.0f * r[w - 3] + 6.0f * r[w - 2] + 4.0f * r[w - 1] + r[w - 1]) * inv16;
    }
    if (rx0 <= w - 1 && rx1 > w - 1) {
        t[w - 1] = (r[w - 3] + 4.0f * r[w - 2] + 6.0f * r[w - 1] + 4.0f * r[w - 1] + r[w - 1]) * inv16;
    }
}

static void fused_blur_scharr_edge_px(
    const float *rm, const float *r0, const float *rp, int x, int xm, int xp,
    float local_b, float a, float l_cur, float l_prev, bool has_mot,
    float sharp, float mb, bool use_bf, float lo, float hi, float lt_off, float lt_sign,
    float *out_gm, float *out_ink, float *out_mot) {
    float gx = (3.0f * (rm[xp] - rm[xm]) + 10.0f * (r0[xp] - r0[xm]) + 3.0f * (rp[xp] - rp[xm])) * (1.0f / 16.0f);
    float gy = (3.0f * (rp[xm] - rm[xm]) + 10.0f * (rp[x]  - rm[x])  + 3.0f * (rp[xp] - rm[xp])) * (1.0f / 16.0f);
    float gm = sqrtf(gx * gx + gy * gy);
    float weber = gm / (local_b + 0.18f);
    float e_raw = (gm * 2.5f > weber * 0.90f) ? (gm * 2.5f) : (weber * 0.90f);
    float edge_norm = (local_b < 0.03f && gm < 0.025f)
        ? 0.0f
        : clampf((e_raw - 0.085f) / 0.85f, 0.0f, 1.0f);
    float mot = 0.0f;
    if (has_mot) {
        float diff = fabsf(l_cur - l_prev);
        mot = smooth01(diff, 0.025f, 0.16f);
        if (mot > 0.01f && mb > 0.001f) {
            float g_act = smooth01(gm, 0.012f, 0.075f);
            edge_norm = clampf(edge_norm * (1.0f + 0.55f * mb * mot) + 0.22f * mb * mot * g_act, 0.0f, 1.0f);
        }
    }
    *out_gm = edge_norm * a;
    float loc_sharp = (mot > 0.01f) ? (sharp * (1.0f + 0.35f * mb * mot)) : sharp;
    float wc = clampf(r0[x] + loc_sharp * (r0[x] - local_b), 0.0f, 1.0f);
    float v = clampf(lt_off + lt_sign * wc, 0.0f, 1.0f);
    if (use_bf) {
        float loc_lo = lo * (1.0f - 0.55f * mot);
        float loc_hi = hi * (1.0f - 0.35f * mot);
        if (v <= loc_lo) {
            v = 0.0f;
        } else if (v < loc_hi) {
            float den = loc_hi - loc_lo;
            float t = (v - loc_lo) / (den > 1e-4f ? den : 1e-4f);
            v = loc_hi * (t * t * (3.0f - 2.0f * t));
        }
    }
    *out_ink = v * a;
    if (out_mot) *out_mot = mot;
}

static void fused_blur_scharr_span(
    const float * restrict rm, const float * restrict r0, const float * restrict rp,
    const float * restrict brow, const float * restrict al,
    const float * restrict ll, const float * restrict pl,
    float * restrict ogm, float * restrict oink, float * restrict mot_row,
    bool fb, bool has_mot, float sharp, float mb, bool use_bf,
    float lo, float hi, float lt_off, float lt_sign, int xs, int xe) {
    int x = xs;
    if (fb && !has_mot) {
#ifdef __AVX2__
        {
            float den = (hi - lo > 1e-4f) ? (hi - lo) : 1e-4f;
            float inv_den = 1.0f / den;
            const __m256 v_c3 = _mm256_set1_ps(3.0f / 16.0f);
            const __m256 v_c10 = _mm256_set1_ps(10.0f / 16.0f);
            const __m256 v_2p5 = _mm256_set1_ps(2.5f);
            const __m256 v_0p9 = _mm256_set1_ps(0.90f);
            const __m256 v_018 = _mm256_set1_ps(0.18f);
            const __m256 v_eoff = _mm256_set1_ps(0.085f);
            const __m256 v_einv = _mm256_set1_ps(1.0f / 0.85f);
            const __m256 v_lbmin = _mm256_set1_ps(0.03f);
            const __m256 v_gmmin = _mm256_set1_ps(0.025f);
            const __m256 v_zero = _mm256_setzero_ps();
            const __m256 v_one = _mm256_set1_ps(1.0f);
            const __m256 v_three = _mm256_set1_ps(3.0f);
            const __m256 v_two = _mm256_set1_ps(2.0f);
            const __m256 v_sharp = _mm256_set1_ps(sharp);
            const __m256 v_ltoff = _mm256_set1_ps(lt_off);
            const __m256 v_ltsign = _mm256_set1_ps(lt_sign);
            const __m256 v_lo = _mm256_set1_ps(lo);
            const __m256 v_hi = _mm256_set1_ps(hi);
            const __m256 v_inv_den = _mm256_set1_ps(inv_den);

            for (; x + 8 <= xe; x += 8) {
                __m256 rm_m = _mm256_loadu_ps(rm + x - 1);
                __m256 rm_p = _mm256_loadu_ps(rm + x + 1);
                __m256 r0_m = _mm256_loadu_ps(r0 + x - 1);
                __m256 r0_c = _mm256_loadu_ps(r0 + x);
                __m256 r0_p = _mm256_loadu_ps(r0 + x + 1);
                __m256 rp_m = _mm256_loadu_ps(rp + x - 1);
                __m256 rp_p = _mm256_loadu_ps(rp + x + 1);
                __m256 rm_c = _mm256_loadu_ps(rm + x);
                __m256 rp_c = _mm256_loadu_ps(rp + x);

                __m256 gx = _mm256_fmadd_ps(v_c10, _mm256_sub_ps(r0_p, r0_m),
                              _mm256_mul_ps(v_c3, _mm256_add_ps(_mm256_sub_ps(rm_p, rm_m), _mm256_sub_ps(rp_p, rp_m))));
                __m256 gy = _mm256_fmadd_ps(v_c10, _mm256_sub_ps(rp_c, rm_c),
                              _mm256_mul_ps(v_c3, _mm256_add_ps(_mm256_sub_ps(rp_m, rm_m), _mm256_sub_ps(rp_p, rm_p))));
                __m256 gm = _mm256_sqrt_ps(_mm256_fmadd_ps(gx, gx, _mm256_mul_ps(gy, gy)));
                __m256 lb = _mm256_loadu_ps(brow + x);

                __m256 weber = _mm256_div_ps(_mm256_mul_ps(gm, v_0p9), _mm256_add_ps(lb, v_018));
                __m256 eraw = _mm256_max_ps(_mm256_mul_ps(gm, v_2p5), weber);
                __m256 en = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(eraw, v_eoff), v_einv), v_zero), v_one);
                __m256 active = _mm256_max_ps(_mm256_sub_ps(lb, v_lbmin), _mm256_sub_ps(gm, v_gmmin));
                __m256 m_act = _mm256_cmp_ps(active, v_zero, _CMP_GE_OQ);
                _mm256_storeu_ps(ogm + x, _mm256_and_ps(en, m_act));

                __m256 wc = _mm256_min_ps(_mm256_max_ps(_mm256_fmadd_ps(v_sharp, _mm256_sub_ps(r0_c, lb), r0_c), v_zero), v_one);
                __m256 v = _mm256_min_ps(_mm256_max_ps(_mm256_fmadd_ps(v_ltsign, wc, v_ltoff), v_zero), v_one);
                if (use_bf) {
                    __m256 t = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(v, v_lo), v_inv_den), v_zero), v_one);
                    __m256 sm = _mm256_mul_ps(v_hi, _mm256_mul_ps(_mm256_mul_ps(t, t), _mm256_fnmadd_ps(v_two, t, v_three)));
                    __m256 m_bf = _mm256_cmp_ps(v, v_hi, _CMP_LT_OQ);
                    v = _mm256_blendv_ps(v, sm, m_bf);
                }
                _mm256_storeu_ps(oink + x, v);
            }
        }
#endif
        for (; x < xe; x++) {
            fused_blur_scharr_edge_px(rm, r0, rp, x, x - 1, x + 1, brow[x], 1.0f,
                                      ll[x], 0.0f, false, sharp, mb,
                                      use_bf, lo, hi, lt_off, lt_sign, &ogm[x], &oink[x], NULL);
        }
    } else if (fb && has_mot) {
#ifdef __AVX2__
        {
            const __m256 v_c3 = _mm256_set1_ps(3.0f / 16.0f);
            const __m256 v_c10 = _mm256_set1_ps(10.0f / 16.0f);
            const __m256 v_2p5 = _mm256_set1_ps(2.5f);
            const __m256 v_0p9 = _mm256_set1_ps(0.90f);
            const __m256 v_018 = _mm256_set1_ps(0.18f);
            const __m256 v_eoff = _mm256_set1_ps(0.085f);
            const __m256 v_einv = _mm256_set1_ps(1.0f / 0.85f);
            const __m256 v_lbmin = _mm256_set1_ps(0.03f);
            const __m256 v_gmmin = _mm256_set1_ps(0.025f);
            const __m256 v_abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
            const __m256 v_moff = _mm256_set1_ps(0.025f);
            const __m256 v_minv = _mm256_set1_ps(1.0f / 0.135f);
            const __m256 v_goff = _mm256_set1_ps(0.012f);
            const __m256 v_ginv = _mm256_set1_ps(1.0f / 0.063f);
            const __m256 v_mb = _mm256_set1_ps(mb);
            const __m256 v_055 = _mm256_set1_ps(0.55f);
            const __m256 v_022 = _mm256_set1_ps(0.22f);
            const __m256 v_035 = _mm256_set1_ps(0.35f);
            const __m256 v_zero = _mm256_setzero_ps();
            const __m256 v_one = _mm256_set1_ps(1.0f);
            const __m256 v_three = _mm256_set1_ps(3.0f);
            const __m256 v_two = _mm256_set1_ps(2.0f);
            const __m256 v_sharp = _mm256_set1_ps(sharp);
            const __m256 v_ltoff = _mm256_set1_ps(lt_off);
            const __m256 v_ltsign = _mm256_set1_ps(lt_sign);
            const __m256 v_lo = _mm256_set1_ps(lo);
            const __m256 v_hi = _mm256_set1_ps(hi);
            const __m256 v_eps = _mm256_set1_ps(1e-4f);

            for (; x + 8 <= xe; x += 8) {
                __m256 rm_m = _mm256_loadu_ps(rm + x - 1);
                __m256 rm_p = _mm256_loadu_ps(rm + x + 1);
                __m256 r0_m = _mm256_loadu_ps(r0 + x - 1);
                __m256 r0_c = _mm256_loadu_ps(r0 + x);
                __m256 r0_p = _mm256_loadu_ps(r0 + x + 1);
                __m256 rp_m = _mm256_loadu_ps(rp + x - 1);
                __m256 rp_p = _mm256_loadu_ps(rp + x + 1);
                __m256 rm_c = _mm256_loadu_ps(rm + x);
                __m256 rp_c = _mm256_loadu_ps(rp + x);

                __m256 gx = _mm256_fmadd_ps(v_c10, _mm256_sub_ps(r0_p, r0_m),
                              _mm256_mul_ps(v_c3, _mm256_add_ps(_mm256_sub_ps(rm_p, rm_m), _mm256_sub_ps(rp_p, rp_m))));
                __m256 gy = _mm256_fmadd_ps(v_c10, _mm256_sub_ps(rp_c, rm_c),
                              _mm256_mul_ps(v_c3, _mm256_add_ps(_mm256_sub_ps(rp_m, rm_m), _mm256_sub_ps(rp_p, rm_p))));
                __m256 gm = _mm256_sqrt_ps(_mm256_fmadd_ps(gx, gx, _mm256_mul_ps(gy, gy)));
                __m256 lb = _mm256_loadu_ps(brow + x);

                __m256 weber = _mm256_div_ps(_mm256_mul_ps(gm, v_0p9), _mm256_add_ps(lb, v_018));
                __m256 eraw = _mm256_max_ps(_mm256_mul_ps(gm, v_2p5), weber);
                __m256 en_raw = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(eraw, v_eoff), v_einv), v_zero), v_one);
                __m256 active = _mm256_max_ps(_mm256_sub_ps(lb, v_lbmin), _mm256_sub_ps(gm, v_gmmin));
                __m256 en = _mm256_and_ps(en_raw, _mm256_cmp_ps(active, v_zero, _CMP_GE_OQ));

                __m256 diff = _mm256_and_ps(_mm256_sub_ps(_mm256_loadu_ps(ll + x), _mm256_loadu_ps(pl + x)), v_abs_mask);
                __m256 tm = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(diff, v_moff), v_minv), v_zero), v_one);
                __m256 mot = _mm256_mul_ps(_mm256_mul_ps(tm, tm), _mm256_fnmadd_ps(v_two, tm, v_three));
                _mm256_storeu_ps(mot_row + x, mot);

                __m256 tg = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(gm, v_goff), v_ginv), v_zero), v_one);
                __m256 gact = _mm256_mul_ps(_mm256_mul_ps(tg, tg), _mm256_fnmadd_ps(v_two, tg, v_three));
                __m256 boost = _mm256_mul_ps(v_mb, mot);
                __m256 en_b = _mm256_fmadd_ps(en, _mm256_fmadd_ps(v_055, boost, v_one), _mm256_mul_ps(_mm256_mul_ps(v_022, boost), gact));
                _mm256_storeu_ps(ogm + x, _mm256_min_ps(_mm256_max_ps(en_b, v_zero), v_one));

                __m256 lsharp = _mm256_mul_ps(v_sharp, _mm256_fmadd_ps(v_035, boost, v_one));
                __m256 wc = _mm256_min_ps(_mm256_max_ps(_mm256_fmadd_ps(lsharp, _mm256_sub_ps(r0_c, lb), r0_c), v_zero), v_one);
                __m256 v = _mm256_min_ps(_mm256_max_ps(_mm256_fmadd_ps(v_ltsign, wc, v_ltoff), v_zero), v_one);
                if (use_bf) {
                    __m256 loc_lo = _mm256_mul_ps(v_lo, _mm256_fnmadd_ps(v_055, mot, v_one));
                    __m256 loc_hi = _mm256_mul_ps(v_hi, _mm256_fnmadd_ps(v_035, mot, v_one));
                    __m256 den = _mm256_max_ps(v_eps, _mm256_sub_ps(loc_hi, loc_lo));
                    __m256 tb = _mm256_min_ps(_mm256_max_ps(_mm256_div_ps(_mm256_sub_ps(v, loc_lo), den), v_zero), v_one);
                    __m256 sm = _mm256_mul_ps(loc_hi, _mm256_mul_ps(_mm256_mul_ps(tb, tb), _mm256_fnmadd_ps(v_two, tb, v_three)));
                    __m256 m_bf = _mm256_cmp_ps(v, loc_hi, _CMP_LT_OQ);
                    v = _mm256_blendv_ps(v, sm, m_bf);
                }
                _mm256_storeu_ps(oink + x, v);
            }
        }
#endif
        for (; x < xe; x++) {
            fused_blur_scharr_edge_px(rm, r0, rp, x, x - 1, x + 1, brow[x], 1.0f,
                                      ll[x], pl[x], true, sharp, mb,
                                      use_bf, lo, hi, lt_off, lt_sign, &ogm[x], &oink[x], &mot_row[x]);
        }
    } else {
        for (; x < xe; x++) {
            fused_blur_scharr_edge_px(rm, r0, rp, x, x - 1, x + 1, brow[x], al[x],
                                      ll[x], pl ? pl[x] : 0.0f, has_mot, sharp, mb,
                                      use_bf, lo, hi, lt_off, lt_sign, &ogm[x], &oink[x], &mot_row[x]);
        }
    }
}

static void fused_blur_scharr_row_worker(void *arg, int gy0, int gy1, int tid) {
    const ScharrMotionCtx *c = (const ScharrMotionCtx *)arg;
    int gw = c->w, gh = c->h;
    int cols = c->cols, cw = c->cell_w, ch = c->cell_h;
    bool has_mot = (c->prev_lum != NULL);
    bool fb = c->full_box;
    bool blk_skip = c->use_blk_skip && fb && c->prep_dirty && c->row_dirty;
    bool use_bf = (c->bf > 0.001f);
    float lo = c->lo, hi = c->hi;
    float mb = clampf(c->motion_boost, 0.0f, 1.0f);
    float sharp = c->sharpness;
    bool flip = (c->light_theme != c->invert);
    float lt_off = flip ? 1.0f : 0.0f;
    float lt_sign = flip ? -1.0f : 1.0f;
    const float inv16 = 1.0f / 16.0f;

    float *scratch = c->blur_scratch + (size_t)tid * 7 * (size_t)gw;
    float *hr[5] = {
        scratch,
        scratch + (size_t)gw,
        scratch + (size_t)gw * 2,
        scratch + (size_t)gw * 3,
        scratch + (size_t)gw * 4
    };
    float * restrict brow = scratch + (size_t)gw * 5;
    float * restrict mot_row = scratch + (size_t)gw * 6;
    bool need_warmup = true;
    int slot = 4;

    for (int gy = gy0; gy < gy1; gy++) {
        if (blk_skip && !c->row_dirty[gy]) {
            need_warmup = true;
            continue;
        }
        const uint8_t *pd = blk_skip ? (c->prep_dirty + (size_t)gy * (size_t)c->nbx) : NULL;
        int run_x0[256], run_x1[256];
        int n_runs = 0;
        if (pd) {
            int nbx = c->nbx, bx = 0;
            while (bx < nbx) {
                while (bx < nbx && !pd[bx]) bx++;
                if (bx >= nbx) break;
                int rx0 = bx << 4;
                while (bx < nbx && pd[bx]) bx++;
                int rx1 = bx << 4;
                if (rx1 > gw) rx1 = gw;
                if (n_runs < 256) {
                    run_x0[n_runs] = rx0;
                    run_x1[n_runs] = rx1;
                    n_runs++;
                } else {
                    run_x0[0] = 0;
                    run_x1[0] = gw;
                    n_runs = 1;
                    break;
                }
            }
            if (n_runs == 0) {
                need_warmup = true;
                continue;
            }
        } else {
            run_x0[0] = 0;
            run_x1[0] = gw;
            n_runs = 1;
        }

        int y_start = gy * ch;
        if (need_warmup) {
            int warm_y[4] = { y_start - 2, y_start - 1, y_start, y_start + 1 };
            for (int k = 0; k < 4; k++) {
                int ry = warm_y[k];
                if (ry < 0) ry = 0;
                if (ry >= gh) ry = gh - 1;
                const float *src_r = c->work_a + (size_t)ry * (size_t)gw;
                for (int r = 0; r < n_runs; r++) {
                    blur5_horiz_row_span(src_r, hr[k], gw, run_x0[r], run_x1[r]);
                }
            }
            slot = 4;
            need_warmup = false;
        } else if (pd && gy > gy0) {
            /* Fill only newly dirty spans missing from row gy-1's ring slots */
            const uint8_t *prev_pd = c->prep_dirty + (size_t)(gy - 1) * (size_t)c->nbx;
            int nbx = c->nbx, bx = 0;
            int warm_y[4] = { y_start - 2, y_start - 1, y_start, y_start + 1 };
            while (bx < nbx) {
                while (bx < nbx && !(pd[bx] && !prev_pd[bx])) bx++;
                if (bx >= nbx) break;
                int mx0 = bx << 4;
                while (bx < nbx && (pd[bx] && !prev_pd[bx])) bx++;
                int mx1 = bx << 4;
                if (mx1 > gw) mx1 = gw;
                for (int k = 0; k < 4; k++) {
                    int ry = warm_y[k];
                    if (ry < 0) ry = 0;
                    if (ry >= gh) ry = gh - 1;
                    blur5_horiz_row_span(c->work_a + (size_t)ry * (size_t)gw,
                                         hr[(slot + 1 + k) % 5], gw, mx0, mx1);
                }
            }
        }

        float *cmot = (has_mot && c->cell_mot) ? (c->cell_mot + (size_t)gy * (size_t)cols) : NULL;
        if (cmot) memset(cmot, 0, (size_t)cols * sizeof(float));

        for (int cy = 0; cy < ch; cy++) {
            int y = gy * ch + cy;
            int yp2 = (y + 2 < gh) ? (y + 2) : (gh - 1);
            const float *src_yp2 = c->work_a + (size_t)yp2 * (size_t)gw;
            for (int r = 0; r < n_runs; r++) {
                blur5_horiz_row_span(src_yp2, hr[slot], gw, run_x0[r], run_x1[r]);
            }

            const float * restrict h0 = hr[(slot + 1) % 5];
            const float * restrict h1 = hr[(slot + 2) % 5];
            const float * restrict h2 = hr[(slot + 3) % 5];
            const float * restrict h3 = hr[(slot + 4) % 5];
            const float * restrict h4 = hr[slot];
            slot = (slot + 1) % 5;

            for (int r = 0; r < n_runs; r++) {
                int rx0 = run_x0[r], rx1 = run_x1[r];
                for (int x = rx0; x < rx1; x++) {
                    brow[x] = (h0[x] + 4.0f * h1[x] + 6.0f * h2[x] + 4.0f * h3[x] + h4[x]) * inv16;
                }
            }

            int ym = (y > 0) ? y - 1 : 0;
            int yp = (y + 1 < gh) ? y + 1 : gh - 1;
            const float * restrict rm = c->work_a + (size_t)ym * (size_t)gw;
            const float * restrict r0 = c->work_a + (size_t)y  * (size_t)gw;
            const float * restrict rp = c->work_a + (size_t)yp * (size_t)gw;
            float * restrict ogm  = c->grad_mag + (size_t)y * (size_t)gw;
            float * restrict oink = c->ink + (size_t)y * (size_t)gw;
            const float * restrict al = fb ? NULL : (c->alpha + (size_t)y * (size_t)gw);
            const float * restrict ll = c->lum + (size_t)y * (size_t)gw;
            const float * restrict pl = has_mot ? (c->prev_lum + (size_t)y * (size_t)gw) : NULL;

            if (pd) {
                for (int r = 0; r < n_runs; r++) {
                    int rx0 = run_x0[r], rx1 = run_x1[r];
                    if (rx0 == 0) {
                        fused_blur_scharr_edge_px(rm, r0, rp, 0, 0, 1, brow[0], 1.0f,
                                                  ll[0], pl ? pl[0] : 0.0f, has_mot, sharp, mb,
                                                  use_bf, lo, hi, lt_off, lt_sign, &ogm[0], &oink[0], &mot_row[0]);
                    }
                    int xs = (rx0 < 1) ? 1 : rx0;
                    int xe = (rx1 > gw - 1) ? (gw - 1) : rx1;
                    if (xs < xe) {
                        fused_blur_scharr_span(rm, r0, rp, brow, al, ll, pl, ogm, oink, mot_row,
                                               true, has_mot, sharp, mb, use_bf, lo, hi,
                                               lt_off, lt_sign, xs, xe);
                    }
                    if (rx1 == gw) {
                        fused_blur_scharr_edge_px(rm, r0, rp, gw - 1, gw - 2, gw - 1, brow[gw - 1], 1.0f,
                                                  ll[gw - 1], pl ? pl[gw - 1] : 0.0f, has_mot, sharp, mb,
                                                  use_bf, lo, hi, lt_off, lt_sign,
                                                  &ogm[gw - 1], &oink[gw - 1], &mot_row[gw - 1]);
                    }
                    if (cmot) {
                        int gx0_c = rx0 / cw;
                        int gx1_c = (rx1 - 1) / cw;
                        if (gx1_c >= cols) gx1_c = cols - 1;
                        for (int gx = gx0_c; gx <= gx1_c; gx++) {
                            int px0 = gx * cw;
                            float m = cmot[gx];
                            for (int cx = 0; cx < cw; cx++) {
                                if (mot_row[px0 + cx] > m) m = mot_row[px0 + cx];
                            }
                            cmot[gx] = m;
                        }
                    }
                }
            } else {
                fused_blur_scharr_edge_px(rm, r0, rp, 0, 0, 1, brow[0], fb ? 1.0f : al[0],
                                          ll[0], pl ? pl[0] : 0.0f, has_mot, sharp, mb,
                                          use_bf, lo, hi, lt_off, lt_sign, &ogm[0], &oink[0], &mot_row[0]);
                fused_blur_scharr_span(rm, r0, rp, brow, al, ll, pl, ogm, oink, mot_row,
                                       fb, has_mot, sharp, mb, use_bf, lo, hi,
                                       lt_off, lt_sign, 1, gw - 1);
                fused_blur_scharr_edge_px(rm, r0, rp, gw - 1, gw - 2, gw - 1, brow[gw - 1],
                                          fb ? 1.0f : al[gw - 1], ll[gw - 1], pl ? pl[gw - 1] : 0.0f,
                                          has_mot, sharp, mb, use_bf, lo, hi, lt_off, lt_sign,
                                          &ogm[gw - 1], &oink[gw - 1], &mot_row[gw - 1]);
                if (cmot) {
                    for (int gx = 0; gx < cols; gx++) {
                        int px0 = gx * cw;
                        float m = cmot[gx];
                        for (int cx = 0; cx < cw; cx++) {
                            if (mot_row[px0 + cx] > m) m = mot_row[px0 + cx];
                        }
                        cmot[gx] = m;
                    }
                }
            }
        }

        if (cmot && c->had_mot && c->nbx > 0) {
            uint8_t *hm = c->had_mot + (size_t)gy * (size_t)c->nbx;
            for (int bx = 0; bx < c->nbx; bx++) {
                int rx0 = bx << 4;
                int rx1 = rx0 + 16;
                if (rx1 > gw) rx1 = gw;
                int gx0_c = rx0 / cw;
                int gx1_c = (rx1 - 1) / cw;
                if (gx1_c >= cols) gx1_c = cols - 1;
                uint8_t active_m = 0;
                for (int gx = gx0_c; gx <= gx1_c; gx++) {
                    if (cmot[gx] > 0.04f) { active_m = 1; break; }
                }
                hm[bx] = active_m;
            }
        }
    }
}

static void scharr_motion_worker(void *arg, int y0, int y1, int tid) {
    (void)tid;
    const ScharrMotionCtx *c = (const ScharrMotionCtx *)arg;
    int gw = c->w, gh = c->h;
    bool has_mot = (c->motion != NULL && c->prev_lum != NULL);
    bool write_j = (c->jxx != NULL);
    bool fuse_ink = c->fuse_hybrid_ink;
    bool lt = c->light_theme, inv = c->invert;
    float bf = c->bf, lo = c->lo, hi = c->hi;
    float mb = clampf(c->motion_boost, 0.0f, 1.0f);
    float sharp = c->sharpness;

    for (int y = y0; y < y1; y++) {
        int ym = (y > 0) ? y - 1 : 0;
        int yp = (y + 1 < gh) ? y + 1 : gh - 1;
        const float *rm = c->work_a + (size_t)ym * (size_t)gw;
        const float *r0 = c->work_a + (size_t)y  * (size_t)gw;
        const float *rp = c->work_a + (size_t)yp * (size_t)gw;

        for (int x = 0; x < gw; x++) {
            int xm = (x > 0) ? x - 1 : 0;
            int xp = (x + 1 < gw) ? x + 1 : gw - 1;

            float gx = (3.0f * (rm[xp] - rm[xm]) + 10.0f * (r0[xp] - r0[xm]) + 3.0f * (rp[xp] - rp[xm])) * (1.0f / 16.0f);
            float gy = (3.0f * (rp[xm] - rm[xm]) + 10.0f * (rp[x]  - rm[x])  + 3.0f * (rp[xp] - rm[xp])) * (1.0f / 16.0f);
            float gm = sqrtf(gx * gx + gy * gy);

            size_t idx = (size_t)y * (size_t)gw + (size_t)x;
            float a = c->alpha[idx];
            float local_b = c->work_b[idx];
            float weber = gm / (local_b + 0.18f);
            float e_raw = fmaxf(gm * 2.5f, weber * 0.90f);
            float edge_norm = (local_b < 0.03f && gm < 0.025f)
                ? 0.0f
                : clampf((e_raw - 0.085f) / 0.85f, 0.0f, 1.0f);

            float mot = 0.0f;
            if (has_mot) {
                float diff = fabsf(c->lum[idx] - c->prev_lum[idx]);
                mot = smooth01(diff, 0.025f, 0.16f);
                c->motion[idx] = mot;
                if (mot > 0.01f && mb > 0.001f) {
                    float g_act = smooth01(gm, 0.012f, 0.075f);
                    edge_norm = clampf(edge_norm * (1.0f + 0.55f * mb * mot) + 0.22f * mb * mot * g_act, 0.0f, 1.0f);
                }
            }

            c->grad_mag[idx] = edge_norm * a;
            if (write_j) {
                c->jxx[idx] = gx * gx * a;
                c->jxy[idx] = gx * gy * a;
                c->jyy[idx] = gy * gy * a;
            }

            float loc_sharp = (mot > 0.01f) ? (sharp * (1.0f + 0.35f * mb * mot)) : sharp;
            float wc = clampf(r0[x] + loc_sharp * (r0[x] - local_b), 0.0f, 1.0f);

            if (fuse_ink) {
                float v = lt ? (1.0f - wc) : wc;
                if (inv) v = 1.0f - v;
                v = clampf(v, 0.0f, 1.0f);
                if (bf > 0.001f) {
                    float loc_lo = lo * (1.0f - 0.55f * mot);
                    float loc_hi = hi * (1.0f - 0.35f * mot);
                    if (v <= loc_lo) {
                        v = 0.0f;
                    } else if (v < loc_hi) {
                        float t = (v - loc_lo) / fmaxf(1e-4f, loc_hi - loc_lo);
                        float sm = t * t * (3.0f - 2.0f * t);
                        v = loc_hi * sm;
                    }
                }
                c->ink[idx] = v * a;
            } else {
                c->work_c[idx] = wc;
            }
        }
    }
}

static MaError preprocess_work_inner(const MaImage *src, const MaConfig *cfg,
                                     int grid_w, int grid_h, float focus_x, float focus_y,
                                     MaWorkerPool *pool, MaVideoState *vs,
                                     float *ext_lum, float *ext_alpha, float *ext_ink,
                                     float *ext_grad, float *ext_jxx, float *ext_jxy, float *ext_jyy,
                                     float *ext_wa, float *ext_wb, float *ext_wc,
                                     MaWorkField *out) {
    if ((!src && !vs) || (src && !src->rgba) || !cfg || !out || grid_w <= 2 || grid_h <= 2) {
        return MA_ERR_ARG;
    }
    memset(out, 0, sizeof(*out));

    size_t n = (size_t)grid_w * (size_t)grid_h;
    float *lum, *alpha, *ink, *grad_mag, *jxx, *jxy, *jyy, *work_a, *work_b, *work_c;
    float *motion = NULL;
    bool using_ext = (ext_lum != NULL);

    if (vs) {
        lum = vs->lum; alpha = vs->alpha; ink = vs->ink;
        grad_mag = vs->grad_mag;
        jxx = NULL; jxy = NULL; jyy = NULL; /* computed in-register for active structured cells */
        work_a = vs->work_a; work_b = vs->work_b; work_c = vs->work_c;
        motion = vs->motion;
    } else if (using_ext) {
        lum = ext_lum; alpha = ext_alpha; ink = ext_ink; grad_mag = ext_grad;
        jxx = ext_jxx; jxy = ext_jxy; jyy = ext_jyy;
        work_a = ext_wa; work_b = ext_wb; work_c = ext_wc;
    } else {
        lum = calloc(n, sizeof(float));
        alpha = calloc(n, sizeof(float));
        ink = calloc(n, sizeof(float));
        grad_mag = calloc(n, sizeof(float));
        jxx = calloc(n, sizeof(float));
        jxy = calloc(n, sizeof(float));
        jyy = calloc(n, sizeof(float));
        work_a = calloc(n, sizeof(float));
        work_b = calloc(n, sizeof(float));
        work_c = calloc(n, sizeof(float));
        if (!lum || !alpha || !ink || !grad_mag || !jxx || !jxy || !jyy ||
            !work_a || !work_b || !work_c) {
            free(lum); free(alpha); free(ink); free(grad_mag);
            free(jxx); free(jxy); free(jyy);
            free(work_a); free(work_b); free(work_c);
            return MA_ERR_MEM;
        }
    }

    if (src) {
        resample_fit_mt(pool, src, cfg, grid_w, grid_h, focus_x, focus_y, lum, alpha);
    }

    bool is_opaque_still = false;
    if (src && cfg->fit != MA_FIT_CONTAIN) {
        /* Quick strided opacity check (sample ~1024 pixels) to unlock AVX2 full_box CLAHE fast path */
        is_opaque_still = true;
        size_t total_px = (size_t)src->width * (size_t)src->height;
        size_t step_px = (total_px > 1024) ? (total_px / 1024) : 1;
        for (size_t pi = 0; pi < total_px; pi += step_px) {
            if (src->rgba[pi * 4 + 3] < 250) { is_opaque_still = false; break; }
        }
        if (is_opaque_still) {
            for (int y = 0; y < grid_h; y += 16) {
                if (alpha[(size_t)y * (size_t)grid_w] < 0.99f ||
                    alpha[(size_t)y * (size_t)grid_w + (size_t)(grid_w - 1)] < 0.99f) {
                    is_opaque_still = false; break;
                }
            }
        }
    }
    bool full_box_fast = (vs != NULL && vs->full_box) || is_opaque_still;

    float paper_l = 1.0f;
    bool is_light_paper = false;
    MaRenderMode rmode = cfg->mode;
    if (vs && vs->mode_locked) {
        is_light_paper = vs->locked_light_paper;
        rmode = vs->locked_mode;
    } else {
        is_light_paper = detect_light_paper(lum, alpha, grid_w, grid_h, &paper_l);
        if (rmode == MA_MODE_AUTO) {
            rmode = is_light_paper ? MA_MODE_INK : MA_MODE_HYBRID;
        }
        if (vs) {
            vs->locked_light_paper = is_light_paper;
            vs->locked_mode = rmode;
            vs->mode_locked = true;
        }
    }

    /* Parallel histogram (integrated into YUV->L* pass when available) & percentiles */
    double tp0 = ma_now_ms();
    uint32_t hist[256] = {0};
    uint32_t op_cnt = 0, dark_cnt = 0, bright_cnt = 0;
    if (vs && vs->yuv_hist_valid) {
        memcpy(hist, vs->yuv_hist, sizeof(hist));
        op_cnt = vs->yuv_op_cnt;
        dark_cnt = vs->yuv_dk_cnt;
        bright_cnt = vs->yuv_br_cnt;
        vs->yuv_hist_valid = false;
    } else {
        HistMtCtx *hctx = vs ? (HistMtCtx *)vs->scratch_hist : calloc(1, sizeof(*hctx));
        if (hctx && vs) memset(hctx, 0, sizeof(*hctx));
        if (hctx) {
            hctx->lum = lum;
            hctx->alpha = alpha;
            hctx->w = grid_w;
            hctx->step = (grid_w >= 960 && grid_h >= 540) ? 3 : 1;
            ma_pool_run(pool, grid_h, hist_mt_worker, hctx);
            int nt = ma_pool_threads(pool);
            for (int t = 0; t < nt; t++) {
                op_cnt += hctx->op_cnt[t];
                dark_cnt += hctx->dark_cnt[t];
                bright_cnt += hctx->bright_cnt[t];
                for (int b = 0; b < 256; b++) hist[b] += hctx->hist[t][b];
            }
            if (!vs) free(hctx);
        }
    }
    double tp1 = ma_now_ms();
    if (vs) vs->prof_hist_ms += (tp1 - tp0);

    float p01 = 0.0f, p05 = 0.0f, p50 = 0.5f, p75 = 0.75f, p95 = 0.95f, p99 = 1.0f;
    if (op_cnt > 64) {
        const float targets[6] = { 0.01f, 0.05f, 0.50f, 0.75f, 0.95f, 0.99f };
        float vals[6] = { 0.0f, 0.0f, 0.5f, 0.75f, 0.95f, 1.0f };
        uint32_t acc = 0;
        int ti = 0;
        for (int i = 0; i < 256 && ti < 6; i++) {
            acc += hist[i];
            while (ti < 6 && acc >= (uint32_t)(op_cnt * targets[ti])) {
                vals[ti] = (float)i / 255.0f;
                ti++;
            }
        }
        p01 = vals[0]; p05 = vals[1]; p50 = vals[2];
        p75 = vals[3]; p95 = vals[4]; p99 = vals[5];
    }

    bool scene_cut = false;
    float pan_w = (vs && vs->has_prev_frame) ? smooth01(vs->blk_dirty_frac, 0.35f, 0.80f) : 0.0f;
    if (vs) {
        float cur_p[6] = { p01, p05, p50, p75, p95, p99 };
        scene_cut = (!vs->ema_valid || fabsf(p50 - vs->ema_p[2]) > 0.18f);
        if (scene_cut) {
            memcpy(vs->ema_p, cur_p, sizeof(cur_p));
            vs->ema_valid = true;
            vs->ink_ref_valid = false;
        } else {
            float alpha_ema = lerpf(0.35f, 0.12f, clampf(cfg->temporal_stability, 0.0f, 1.0f));
            alpha_ema *= lerpf(1.0f, 0.25f, pan_w);
            for (int k = 0; k < 6; k++) {
                vs->ema_p[k] = lerpf(vs->ema_p[k], cur_p[k], alpha_ema);
            }
        }
        p01 = vs->ema_p[0]; p05 = vs->ema_p[1]; p50 = vs->ema_p[2];
        p75 = vs->ema_p[3]; p95 = vs->ema_p[4]; p99 = vs->ema_p[5];
    }

    float dark_frac = (op_cnt > 0) ? (float)dark_cnt / (float)op_cnt : 0.0f;
    float bright_frac = (op_cnt > 0) ? (float)bright_cnt / (float)op_cnt : 0.0f;

    float lo_anchor = (p05 < 0.04f || dark_frac > 0.22f || p50 < 0.32f)
        ? 0.0f
        : fminf(0.05f, fmaxf(0.0f, p01 - 0.03f));
    float hi_anchor = (p99 - lo_anchor > 0.14f && p99 < 0.94f)
        ? lerpf(1.0f, fmaxf(p99, 0.38f), 0.65f)
        : 1.0f;
    float span = hi_anchor - lo_anchor;
    float stretch_blend = (rmode == MA_MODE_INK) ? 0.22f : (cfg->auto_tone ? 0.60f : 0.45f);

    /* Per-image autoTone (contrast / gamma / brightness calibration) */
    float auto_contrast = 1.0f, auto_gamma = 1.0f, auto_brightness = 0.0f;
    if (cfg->auto_tone && op_cnt > 64 && rmode != MA_MODE_INK) {
        float dyn90 = p95 - p05;
        if (dyn90 > 0.10f && dyn90 < 0.56f) {
            auto_contrast *= clampf(0.62f / dyn90, 1.0f, 1.32f);
        }
        if (dyn90 > 0.07f && p50 < 0.34f && !is_light_paper) {
            if (p05 < 0.015f && p50 < 0.05f) {
                auto_gamma *= 0.88f;
            } else {
                float t = clampf((p50 - 0.07f) / 0.27f, 0.0f, 1.0f);
                auto_gamma *= lerpf(0.72f, 0.94f, t);
            }
        } else if (p50 > 0.54f && p75 > 0.68f && !is_light_paper) {
            float hk = clampf((p50 - 0.54f) / 0.24f, 0.0f, 1.0f);
            auto_gamma *= lerpf(1.10f, 1.30f, hk);
            auto_brightness -= 0.03f * hk;
        }
        (void)bright_frac;
    }

    float eff_contrast = clampf(cfg->contrast * auto_contrast, 0.40f, 2.50f);
    float eff_brightness = clampf(cfg->brightness + auto_brightness, -0.50f, 0.50f);
    float bf_guard = clampf(cfg->black_floor, 0.0f, 0.45f);
    float toe_lo = bf_guard * 0.70f;
    float toe_hi = fmaxf(bf_guard * 2.20f, 0.10f);
    float c_piv = cfg->auto_tone
        ? clampf(lerpf(0.20f, 0.50f, smooth01(p50, 0.12f, 0.55f)), 0.18f, 0.50f)
        : 0.50f;

    (void)sizeof(char[sizeof(YuvToLstarCtx) <= 49152 ? 1 : -1]);
    ToneLutCtx *tctx = vs ? (ToneLutCtx *)vs->scratch_tone : malloc(sizeof(*tctx));
    if (tctx) {
        for (int i = 0; i < 1024; i++) {
            float vb = (float)i / 1023.0f;
            float w_con = (eff_contrast > 1.0f && vb > 0.001f) ? smooth01(vb, 0.035f, 0.16f) : 1.0f;
            float c_loc = lerpf(1.0f, eff_contrast, w_con);
            float v = clampf((vb - c_piv) * c_loc + c_piv + eff_brightness, 0.0f, 1.0f);
            float w_auto = (auto_gamma < 1.0f && bf_guard > 0.005f) ? smooth01(v, toe_lo, toe_hi) : 1.0f;
            float eff_gamma = clampf(cfg->gamma * lerpf(1.0f, auto_gamma, w_auto), 0.20f, 4.00f);
            if (fabsf(eff_gamma - 1.0f) > 1e-3f) v = powf(v, eff_gamma);
            tctx->lut[i] = v;
        }
    }

    /* Fused Pass: Stretch + Dark-Gated CLAHE + Tone LUT -> work_a */
    double tp2 = ma_now_ms();
    if (vs) vs->prof_lut_ms += (tp2 - tp1);
    float clahe_amt = (rmode == MA_MODE_INK) ? cfg->clahe * 0.25f : cfg->clahe;
    ClaheCtx *cctx = vs ? (ClaheCtx *)vs->scratch_clahe : calloc(1, sizeof(*cctx));
    int *tx0 = vs ? vs->clahe_tx0 : malloc((size_t)grid_w * sizeof(int));
    int *tx1 = vs ? vs->clahe_tx1 : malloc((size_t)grid_w * sizeof(int));
    float *wx = vs ? vs->clahe_wx : malloc((size_t)grid_w * sizeof(float));

    bool fuse_hybrid = (rmode != MA_MODE_INK && rmode != MA_MODE_EDGE);
    float bf = clampf(cfg->black_floor, 0.0f, 0.45f);
    bool use_fused_ring = (vs && vs->blur_scratch && fuse_hybrid &&
                           vs->blur_scratch_threads >= ma_pool_threads(pool) &&
                           grid_w >= 8 && grid_h >= 8 && vs->rows > 0 && vs->cols > 0);
    bool use_blk_skip = false;

    if (cctx && tx0 && tx1 && wx && tctx) {
        cctx->lum = lum;
        cctx->alpha = alpha;
        cctx->out = work_a;
        cctx->w = grid_w;
        cctx->h = grid_h;
        cctx->strength = clahe_amt;
        cctx->step = (grid_w >= 960 && grid_h >= 540) ? 5 : 1;
        cctx->do_stretch = (span > 0.10f);
        cctx->lo_anchor = lo_anchor;
        cctx->inv_span = (span > 0.10f) ? (1.0f / span) : 1.0f;
        cctx->stretch_blend = stretch_blend;
        cctx->do_tone = true;
        cctx->full_box = full_box_fast;
        cctx->tone_lut = tctx->lut;
        cctx->tx0 = tx0;
        cctx->tx1 = tx1;
        cctx->wx = wx;

        if (clahe_amt > 0.001f && grid_w >= 32 && grid_h >= 32) {
            if (!vs || !vs->clahe_ema_valid) {
                init_clahe_xtable(grid_w, tx0, tx1, wx);
            }
            build_clahe_segments(cctx, grid_w, tx0, tx1);
            ma_pool_run_steal(pool, 48, 2, clahe_tile_worker, cctx);
            if (vs) {
                if (vs->clahe_ema_valid && !scene_cut) {
                    float clahe_alpha = lerpf(0.25f, 0.08f, pan_w);
                    for (int i = 0; i < 6 * 128 * 8; i++) {
                        cctx->cdfs[i] = lerpf(vs->clahe_cdfs[i], cctx->cdfs[i], clahe_alpha);
                    }
                    for (int i = 0; i < 6 * 8; i++) {
                        cctx->tile_gain[i] = lerpf(vs->clahe_gains[i], cctx->tile_gain[i], clahe_alpha);
                    }
                }
                memcpy(vs->clahe_cdfs, cctx->cdfs, sizeof(cctx->cdfs));
                memcpy(vs->clahe_gains, cctx->tile_gain, sizeof(cctx->tile_gain));
                vs->clahe_ema_valid = true;
            }
        } else if (vs) {
            memset(cctx->tile_gain, 0, sizeof(cctx->tile_gain));
        }

        if (vs) {
            float max_td = 0.0f, max_gd = 0.0f;
            if (vs->has_prev_frame) {
                for (int k = 0; k < 1024; k += 4) {
                    float d = fabsf(tctx->lut[k] - vs->committed_tlut[k]);
                    if (d > max_td) max_td = d;
                }
                for (int k = 0; k < 48; k++) {
                    float d = fabsf(cctx->tile_gain[k] - vs->committed_gains[k]);
                    if (d > max_gd) max_gd = d;
                }
            }
            bool allow_skip = (use_fused_ring && vs->blk_cache_ready && vs->has_prev_frame &&
                               vs->full_box && vs->temporal_active && !vs->blk_bypass &&
                               vs->blk_prep_dirty && vs->row_dirty);
            float td_thr = lerpf(0.025f, 0.085f, pan_w);
            float gd_thr = lerpf(0.150f, 0.380f, pan_w);
            bool tone_changed = !vs->has_prev_frame || scene_cut || (max_td > td_thr) || (max_gd > gd_thr);
            use_blk_skip = allow_skip && !tone_changed;
            vs->blk_tone_reset = !vs->has_prev_frame || tone_changed;
            if (tone_changed) {
                memcpy(vs->committed_tlut, tctx->lut, sizeof(vs->committed_tlut));
                memcpy(vs->committed_gains, cctx->tile_gain, sizeof(vs->committed_gains));
                if (vs->blk_tone_reset) vs->prof_full_resets++;
            }
            if (vs->blk_prep_dirty && vs->blk_nbx > 0 && vs->blk_nby > 0) {
                size_t nb = (size_t)vs->blk_nbx * (size_t)vs->blk_nby;
                uint64_t dc = 0;
                if (use_blk_skip) {
                    for (size_t i = 0; i < nb; i++) dc += vs->blk_prep_dirty[i];
                } else {
                    dc = (uint64_t)nb;
                }
                vs->prof_blk_dirty += dc;
                vs->prof_blk_total += (uint64_t)nb;
            }
            vs->blk_cache_used = use_blk_skip;
        }

        cctx->prep_dirty = vs ? vs->blk_prep_dirty : NULL;
        cctx->row_dirty = vs ? vs->row_dirty : NULL;
        cctx->use_blk_skip = use_blk_skip;
        cctx->cell_h = vs ? vs->cell_h : 1;
        cctx->nbx = vs ? vs->blk_nbx : 0;

        ma_pool_run_steal(pool, grid_h, 32, clahe_interp_worker, cctx);
    }
    if (!vs) {
        free(cctx);
        free(tctx);
        free(tx0);
        free(tx1);
        free(wx);
    }

    /* Local blurred reference for Weber contrast & unsharp mask */
    double tp3 = ma_now_ms();
    if (vs) vs->prof_clahe_ms += (tp3 - tp2);

    float fg_l = (0.2126f * cfg->fg[0] + 0.7152f * cfg->fg[1] + 0.0722f * cfg->fg[2]) / 255.0f;
    float bg_l = (0.2126f * cfg->bg[0] + 0.7152f * cfg->bg[1] + 0.0722f * cfg->bg[2]) / 255.0f;
    bool light_theme = (fg_l < bg_l);

    if (use_fused_ring) {
        if (vs->cell_mot && (!vs->has_prev_frame || vs->blk_tone_reset)) {
            memset(vs->cell_mot, 0, (size_t)vs->cols * (size_t)vs->rows * sizeof(float));
        }
        ScharrMotionCtx smctx = {
            .work_a = work_a, .work_b = work_b, .alpha = alpha,
            .lum = lum, .prev_lum = (vs->has_prev_frame && !vs->blk_tone_reset) ? vs->prev_lum : NULL,
            .grad_mag = grad_mag, .jxx = NULL, .jxy = NULL, .jyy = NULL,
            .work_c = work_c, .ink = ink, .motion = NULL,
            .cell_mot = vs->cell_mot, .blur_scratch = vs->blur_scratch,
            .prep_dirty = vs->blk_prep_dirty, .row_dirty = vs->row_dirty,
            .had_mot = vs->blk_had_mot, .use_blk_skip = use_blk_skip,
            .nbx = vs->blk_nbx,
            .w = grid_w, .h = grid_h, .cols = vs->cols, .rows = vs->rows,
            .cell_w = vs->cell_w, .cell_h = vs->cell_h,
            .sharpness = cfg->sharpness, .motion_boost = cfg->motion_boost,
            .fuse_hybrid_ink = true, .full_box = vs->full_box,
            .light_theme = light_theme, .invert = cfg->invert,
            .bf = bf, .lo = bf * 0.65f, .hi = bf * 1.65f
        };
        ma_pool_run_steal(pool, vs->rows, 4, fused_blur_scharr_row_worker, &smctx);
        double tp5 = ma_now_ms();
        vs->prof_scharr_ms += (tp5 - tp3);
    } else {
        blur5_mt(pool, work_a, work_b, work_c, grid_w, grid_h);
        double tp4 = ma_now_ms();
        if (vs) vs->prof_blur_ms += (tp4 - tp3);

        if (motion && (!vs || !vs->has_prev_frame)) {
            memset(motion, 0, n * sizeof(float));
        }
        if (vs && vs->cell_mot && !vs->has_prev_frame) {
            memset(vs->cell_mot, 0, (size_t)vs->cols * (size_t)vs->rows * sizeof(float));
        }
        ScharrMotionCtx smctx = {
            .work_a = work_a, .work_b = work_b, .alpha = alpha,
            .lum = lum, .prev_lum = (vs && vs->has_prev_frame) ? vs->prev_lum : NULL,
            .grad_mag = grad_mag, .jxx = jxx, .jxy = jxy, .jyy = jyy,
            .work_c = work_c, .ink = ink, .motion = motion,
            .w = grid_w, .h = grid_h,
            .sharpness = cfg->sharpness, .motion_boost = cfg->motion_boost,
            .fuse_hybrid_ink = fuse_hybrid,
            .light_theme = light_theme, .invert = cfg->invert,
            .bf = bf, .lo = bf * 0.65f, .hi = bf * 1.65f
        };
        ma_pool_run_steal(pool, grid_h, 16, scharr_motion_worker, &smctx);
        double tp5 = ma_now_ms();
        if (vs) vs->prof_scharr_ms += (tp5 - tp4);
    }

    if (rmode == MA_MODE_INK) {
        uint32_t b_hist[256] = {0};
        uint32_t cnt_b = 0;
        int bw = (grid_w / 14 > 2) ? grid_w / 14 : 2;
        int bh = (grid_h / 14 > 2) ? grid_h / 14 : 2;
        for (int y = 0; y < grid_h; y++) {
            bool is_top = (y < bh);
            bool upper_half = (y < grid_h / 2);
            for (int x = 0; x < grid_w; x++) {
                bool is_side = (x < bw || x >= grid_w - bw);
                if (!is_top && !(upper_half && is_side)) continue;
                size_t idx = (size_t)y * grid_w + x;
                if (alpha[idx] < 0.5f) continue;
                int b = (int)(work_a[idx] * 255.0f + 0.5f);
                if (b < 0) b = 0;
                if (b > 255) b = 255;
                b_hist[b]++;
                cnt_b++;
            }
        }
        float ref_paper = (cnt_b > 0)
            ? ((float)hist_percentile_bin(b_hist, cnt_b, 0.50f) / 255.0f)
            : paper_l;
        bool dark_paper = (ref_paper < 0.40f);
        if (vs) {
            if (!vs->ink_ref_valid) {
                vs->ink_ref_paper = ref_paper;
                vs->ink_dark_paper = dark_paper;
                vs->ink_ref_valid = true;
            } else {
                float r_alpha = lerpf(0.20f, 0.06f, pan_w);
                vs->ink_ref_paper = lerpf(vs->ink_ref_paper, ref_paper, r_alpha);
                ref_paper = vs->ink_ref_paper;
                /* Hysteresis around 0.40 avoids flipping an entire clip on border noise */
                if (vs->ink_dark_paper && ref_paper > 0.48f) vs->ink_dark_paper = false;
                else if (!vs->ink_dark_paper && ref_paper < 0.32f) vs->ink_dark_paper = true;
                dark_paper = vs->ink_dark_paper;
            }
        }

        uint32_t c_hist[256] = {0};
        uint32_t c_cnt = 0;
        int step = (grid_w >= 960) ? 2 : 1;
        for (int y = 0; y < grid_h; y += step) {
            for (int x = 0; x < grid_w; x += step) {
                size_t idx = (size_t)y * (size_t)grid_w + (size_t)x;
                if (alpha[idx] < 0.5f) continue;
                int b = (int)(work_c[idx] * 255.0f + 0.5f);
                if (b < 0) b = 0;
                if (b > 255) b = 255;
                c_hist[b]++;
                c_cnt++;
            }
        }
        float p01_c = (c_cnt > 0) ? ((float)hist_percentile_bin(c_hist, c_cnt, 0.01f) / 255.0f) : 0.0f;
        float light_span = fmaxf(0.32f, ref_paper - fminf(p01_c, ref_paper * 0.65f));
        float dark_span = fmaxf(0.20f, 1.0f - ref_paper);

        for (size_t i = 0; i < n; i++) {
            float raw_ink = dark_paper
                ? clampf((work_c[i] - ref_paper) / dark_span, 0.0f, 1.0f)
                : clampf((ref_paper - work_c[i]) / light_span, 0.0f, 1.0f);
            if (raw_ink < 0.028f) raw_ink = 0.0f;
            float e = grad_mag[i];
            float v = clampf(fmaxf(raw_ink, e * 0.85f), 0.0f, 1.0f);
            if (cfg->invert) v = 1.0f - v;
            ink[i] = v * alpha[i];
        }
    } else if (rmode == MA_MODE_EDGE) {
        float *tmp2 = NULL;
        if (vs) {
            if (!vs->edge_tmp) vs->edge_tmp = malloc(n * sizeof(float));
            tmp2 = vs->edge_tmp;
        } else {
            tmp2 = calloc(n, sizeof(float));
        }
        if (tmp2) {
            blur5_mt(pool, work_b, work_a, tmp2, grid_w, grid_h);
            blur5_mt(pool, work_a, tmp2, work_c, grid_w, grid_h);
            float tone_mix = clampf((1.0f - cfg->edge_focus) * 0.35f, 0.0f, 0.16f);
            for (size_t i = 0; i < n; i++) {
                float dog = clampf((fabsf(work_b[i] - tmp2[i]) - 0.015f) * 5.0f, 0.0f, 1.0f);
                float edge = grad_mag[i];
                float base = light_theme ? (1.0f - work_a[i]) : work_a[i];
                if (base < cfg->black_floor) base = 0.0f;
                float v = clampf(fmaxf(edge, dog) * 0.92f + base * tone_mix, 0.0f, 1.0f);
                if (cfg->invert) v = 1.0f - v;
                ink[i] = v * alpha[i];
            }
            if (!vs) free(tmp2);
        }
    }

    if (!vs && !using_ext) {
        free(work_a);
        free(work_b);
        free(work_c);
    }

    out->lum = lum;
    out->ink = ink;
    out->alpha = alpha;
    out->grad_mag = grad_mag;
    out->jxx = jxx;
    out->jxy = jxy;
    out->jyy = jyy;
    out->motion = motion;
    out->cell_mot = vs ? vs->cell_mot : NULL;
    out->mot_cols = vs ? vs->cols : 0;
    out->grid_w = grid_w;
    out->grid_h = grid_h;
    out->resolved_mode = rmode;
    out->source_is_light_paper = is_light_paper;
    out->light_theme = light_theme;
    out->full_box = full_box_fast;
    out->owns_buffers = (vs == NULL && !using_ext);
    out->cell_rgb = (vs && vs->color_active) ? vs->cell_rgb : NULL;
    return MA_OK;
}

MaError ma_preprocess_work(const MaImage *src, const MaConfig *cfg,
                           int grid_w, int grid_h, float focus_x, float focus_y,
                           MaWorkerPool *pool, MaVideoState *vs, MaWorkField *out) {
    return preprocess_work_inner(src, cfg, grid_w, grid_h, focus_x, focus_y, pool, vs,
                                 NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, out);
}

MaError ma_preprocess_still_bufs(const MaImage *src, const MaConfig *cfg,
                                 int grid_w, int grid_h, float focus_x, float focus_y,
                                 MaWorkerPool *pool,
                                 float *lum, float *alpha, float *ink, float *grad_mag,
                                 float *jxx, float *jxy, float *jyy,
                                 float *work_a, float *work_b, float *work_c,
                                 MaWorkField *out) {
    return preprocess_work_inner(src, cfg, grid_w, grid_h, focus_x, focus_y, pool, NULL,
                                 lum, alpha, ink, grad_mag, jxx, jxy, jyy, work_a, work_b, work_c, out);
}

MaError ma_preprocess(const MaImage *src, const MaConfig *cfg,
                      int grid_w, int grid_h,
                      float focus_x, float focus_y,
                      MaWorkField *out) {
    return ma_preprocess_work(src, cfg, grid_w, grid_h, focus_x, focus_y, NULL, NULL, out);
}

void ma_work_field_free(MaWorkField *wf) {
    if (!wf) return;
    if (wf->owns_buffers) {
        free(wf->lum);
        free(wf->ink);
        free(wf->alpha);
        free(wf->grad_mag);
        free(wf->jxx);
        free(wf->jxy);
        free(wf->jyy);
    }
    memset(wf, 0, sizeof(*wf));
}
