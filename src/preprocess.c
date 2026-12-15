#include "monoascii.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static float g_srgb_lut[256];
static float g_lstar_lut[4096];
static bool g_lut_init = false;

static void init_srgb_lut(void) {
    if (g_lut_init) return;
    for (int i = 0; i < 256; i++) {
        float c = (float)i / 255.0f;
        g_srgb_lut[i] = (c <= 0.04045f)
            ? (c / 12.92f)
            : powf((c + 0.055f) / 1.055f, 2.4f);
    }
    for (int i = 0; i < 4096; i++) {
        float lum = (float)i / 4095.0f;
        float ls = (lum <= 0.008856f) ? (9.03296f * lum) : (1.16f * cbrtf(lum) - 0.16f);
        g_lstar_lut[i] = ls < 0.0f ? 0.0f : (ls > 1.0f ? 1.0f : ls);
    }
    g_lut_init = true;
}

static inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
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

static void resample_fit(const MaImage *src, const MaConfig *cfg,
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

    /* Fast path: exact 1:1 pixel correspondence (no resampling blur or temp buffer needed) */
    if (sw == dst_w && sh == dst_h && fabs(sx0) < 1e-6 && fabs(sy0) < 1e-6 &&
        fabs(dx0) < 1e-6 && fabs(dy0) < 1e-6 &&
        fabs(s_span_w - sw) < 1e-3 && fabs(s_span_h - sh) < 1e-3 &&
        fabs(d_span_w - dst_w) < 1e-3 && fabs(d_span_h - dst_h) < 1e-3) {
        size_t n = (size_t)dst_w * (size_t)dst_h;
        for (size_t i = 0; i < n; i++) {
            const uint8_t *p = src->rgba + i * 4;
            float r = g_srgb_lut[p[0]];
            float g = g_srgb_lut[p[1]];
            float b = g_srgb_lut[p[2]];
            float a = (float)p[3] * (1.0f / 255.0f);
            float lum = clampf(0.2126f * r + 0.7152f * g + 0.0722f * b, 0.0f, 1.0f);
            out_y[i] = g_lstar_lut[(int)(lum * 4095.0f + 0.5f)];
            out_a[i] = a;
        }
        return;
    }

    /* Separable pass 1: convert RGBA row-by-row in L1 cache, no giant sw*sh float copy */
    float *tmp_ya = calloc((size_t)dst_w * (size_t)sh * 2, sizeof(float));
    float *src_row_ya = malloc((size_t)sw * 2 * sizeof(float));
    if (!tmp_ya || !src_row_ya) {
        free(tmp_ya);
        free(src_row_ya);
        return;
    }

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
        free(tmp_ya); free(src_row_ya);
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

    for (int y = 0; y < sh; y++) {
        const uint8_t *rgba_row = src->rgba + ((size_t)y * sw) * 4;
        for (int sx = 0; sx < sw; sx++) {
            const uint8_t *p = rgba_row + sx * 4;
            float r = g_srgb_lut[p[0]];
            float g = g_srgb_lut[p[1]];
            float b = g_srgb_lut[p[2]];
            float a = (float)p[3] * (1.0f / 255.0f);
            float lum = 0.2126f * r + 0.7152f * g + 0.0722f * b;
            src_row_ya[sx * 2 + 0] = lum * a;
            src_row_ya[sx * 2 + 1] = a;
        }
        float *trow = tmp_ya + ((size_t)y * dst_w) * 2;
        for (int x = x_start; x < x_end; x++) {
            int ix0 = x_ix0[x];
            int klen = x_klen[x];
            const float *wptr = x_weights + (size_t)x * (size_t)max_klen_x;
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

    free(x_ix0);
    free(x_klen);
    free(x_weights);
    free(src_row_ya);

    /* Separable pass 2: vertical resample tmp(dst_w, sh) -> out(dst_w, dst_h) row-major */
    double step_y = s_span_h / d_span_h;
    double inv_sy = (step_y > 1.0) ? (1.0 / step_y) : 1.0;
    double rad_y = 2.0 / inv_sy;
    float *row_ya = malloc((size_t)dst_w * 2 * sizeof(float));
    if (!row_ya) {
        free(tmp_ya);
        return;
    }

    for (int y = 0; y < dst_h; y++) {
        if (y < (int)floor(dy0) || y >= (int)ceil(dy0 + d_span_h)) {
            for (int x = 0; x < dst_w; x++) {
                out_y[(size_t)y * dst_w + x] = 0.0f;
                out_a[(size_t)y * dst_w + x] = 0.0f;
            }
            continue;
        }
        double cy = sy0 + (((double)y + 0.5 - dy0) / d_span_h) * s_span_h - 0.5;
        int iy0 = (int)floor(cy - rad_y);
        int iy1 = (int)ceil(cy + rad_y);
        if (iy0 < 0) iy0 = 0;
        if (iy1 >= sh) iy1 = sh - 1;

        int klen = iy1 - iy0 + 1;
        float wstack[128];
        float *weights = (klen <= 128) ? wstack : malloc((size_t)klen * sizeof(float));
        if (!weights) continue;
        float wsum = 0.0f;
        for (int iy = iy0; iy <= iy1; iy++) {
            float w = mitchell((float)((iy - cy) * inv_sy));
            weights[iy - iy0] = w;
            wsum += w;
        }
        if (fabsf(wsum) > 1e-6f) {
            for (int k = 0; k < klen; k++) weights[k] /= wsum;
        }

        memset(row_ya, 0, (size_t)dst_w * 2 * sizeof(float));
        for (int k = 0; k < klen; k++) {
            float w = weights[k];
            const float *trow = tmp_ya + ((size_t)(iy0 + k) * dst_w) * 2;
            for (int x = 0; x < dst_w; x++) {
                row_ya[x * 2 + 0] += trow[x * 2 + 0] * w;
                row_ya[x * 2 + 1] += trow[x * 2 + 1] * w;
            }
        }

        for (int x = 0; x < dst_w; x++) {
            float ay = row_ya[x * 2 + 0];
            float aa = clampf(row_ya[x * 2 + 1], 0.0f, 1.0f);
            float lum = (aa > 1e-4f) ? clampf(ay / aa, 0.0f, 1.0f) : 0.0f;
            int idx_l = (int)(lum * 4095.0f + 0.5f);
            out_y[(size_t)y * dst_w + x] = g_lstar_lut[idx_l];
            out_a[(size_t)y * dst_w + x] = aa;
        }
        if (weights != wstack) free(weights);
    }

    free(row_ya);
    free(tmp_ya);
}

/* Fast separable 5-tap Gaussian blur [1 4 6 4 1]/16 */
static void blur5(const float *src, float *dst, float *tmp, int w, int h) {
    for (int y = 0; y < h; y++) {
        const float *r = src + (size_t)y * w;
        float *t = tmp + (size_t)y * w;
        for (int x = 0; x < w; x++) {
            int xm2 = (x >= 2) ? x - 2 : 0;
            int xm1 = (x >= 1) ? x - 1 : 0;
            int xp1 = (x + 1 < w) ? x + 1 : w - 1;
            int xp2 = (x + 2 < w) ? x + 2 : w - 1;
            t[x] = (r[xm2] + 4.0f * r[xm1] + 6.0f * r[x] + 4.0f * r[xp1] + r[xp2]) * (1.0f / 16.0f);
        }
    }
    for (int y = 0; y < h; y++) {
        int ym2 = (y >= 2) ? y - 2 : 0;
        int ym1 = (y >= 1) ? y - 1 : 0;
        int yp1 = (y + 1 < h) ? y + 1 : h - 1;
        int yp2 = (y + 2 < h) ? y + 2 : h - 1;
        const float *rm2 = tmp + (size_t)ym2 * w;
        const float *rm1 = tmp + (size_t)ym1 * w;
        const float *r0  = tmp + (size_t)y * w;
        const float *rp1 = tmp + (size_t)yp1 * w;
        const float *rp2 = tmp + (size_t)yp2 * w;
        float *d = dst + (size_t)y * w;
        for (int x = 0; x < w; x++) {
            d[x] = (rm2[x] + 4.0f * rm1[x] + 6.0f * r0[x] + 4.0f * rp1[x] + rp2[x]) * (1.0f / 16.0f);
        }
    }
}

/* Tile-based Contrast Limited Adaptive Histogram Equalization (8x6 tiles, 128 bins) */
static void apply_clahe(const float *lum, const float *alpha, int w, int h,
                        float strength, float *out) {
    size_t n = (size_t)w * (size_t)h;
    if (strength <= 0.001f || w < 32 || h < 32) {
        memcpy(out, lum, n * sizeof(float));
        return;
    }

    const int TX = 8;
    const int TY = 6;
    const int BINS = 128;
    float cdfs[6 * 8 * 128];
    float tile_gain[6 * 8];

    for (int ty = 0; ty < TY; ty++) {
        int y0 = (ty * h) / TY;
        int y1 = ((ty + 1) * h) / TY;
        for (int tx = 0; tx < TX; tx++) {
            int x0 = (tx * w) / TX;
            int x1 = ((tx + 1) * w) / TX;

            uint32_t hist[128] = {0};
            uint32_t cnt = 0;
            for (int y = y0; y < y1; y++) {
                for (int x = x0; x < x1; x++) {
                    size_t idx = (size_t)y * w + x;
                    if (alpha[idx] < 0.2f) continue;
                    int b = (int)(lum[idx] * (BINS - 1) + 0.5f);
                    if (b < 0) b = 0;
                    if (b >= BINS) b = BINS - 1;
                    hist[b]++;
                    cnt++;
                }
            }

            float *cdf = &cdfs[(ty * TX + tx) * BINS];
            if (cnt < 16) {
                for (int i = 0; i < BINS; i++) cdf[i] = (float)i / (BINS - 1);
                tile_gain[ty * TX + tx] = 0.0f;
                continue;
            }

            /* Measure tile dynamic span so near-uniform black/white tiles don't amplify compression noise */
            uint32_t acc_s = 0, t_lo = (uint32_t)(cnt * 0.02f), t_hi = (uint32_t)(cnt * 0.98f);
            int b_lo = 0, b_hi = BINS - 1;
            bool got_lo = false;
            for (int i = 0; i < BINS; i++) {
                acc_s += hist[i];
                if (!got_lo && acc_s >= t_lo) { b_lo = i; got_lo = true; }
                if (acc_s >= t_hi) { b_hi = i; break; }
            }
            float tspan = (float)(b_hi - b_lo) / (float)(BINS - 1);
            tile_gain[ty * TX + tx] = clampf((tspan - 0.03f) / 0.14f, 0.0f, 1.0f);

            /* Clip limit ~ 2.0x uniform density */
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
            for (int i = 0; i < BINS; i++) {
                acc += hist[i];
                cdf[i] = (float)acc / (float)cnt;
            }
        }
    }

    float tile_w = (float)w / TX;
    float tile_h = (float)h / TY;

    for (int y = 0; y < h; y++) {
        float fy = ((float)y + 0.5f) / tile_h - 0.5f;
        int ty0 = (int)floorf(fy);
        int ty1 = ty0 + 1;
        float wy = fy - ty0;
        if (ty0 < 0) { ty0 = 0; ty1 = 0; wy = 0.0f; }
        if (ty1 >= TY) { ty1 = TY - 1; if (ty0 >= TY) ty0 = TY - 1; wy = 0.0f; }

        for (int x = 0; x < w; x++) {
            size_t idx = (size_t)y * w + x;
            float v = lum[idx];
            if (alpha[idx] < 0.05f) {
                out[idx] = v;
                continue;
            }
            int bin = (int)(v * (BINS - 1) + 0.5f);
            if (bin < 0) bin = 0;
            if (bin >= BINS) bin = BINS - 1;

            float fx = ((float)x + 0.5f) / tile_w - 0.5f;
            int tx0 = (int)floorf(fx);
            int tx1 = tx0 + 1;
            float wx = fx - tx0;
            if (tx0 < 0) { tx0 = 0; tx1 = 0; wx = 0.0f; }
            if (tx1 >= TX) { tx1 = TX - 1; if (tx0 >= TX) tx0 = TX - 1; wx = 0.0f; }

            float c00 = cdfs[(ty0 * TX + tx0) * BINS + bin];
            float c10 = cdfs[(ty0 * TX + tx1) * BINS + bin];
            float c01 = cdfs[(ty1 * TX + tx0) * BINS + bin];
            float c11 = cdfs[(ty1 * TX + tx1) * BINS + bin];
            float eq = lerpf(lerpf(c00, c10, wx), lerpf(c01, c11, wx), wy);

            float g00 = tile_gain[ty0 * TX + tx0];
            float g10 = tile_gain[ty0 * TX + tx1];
            float g01 = tile_gain[ty1 * TX + tx0];
            float g11 = tile_gain[ty1 * TX + tx1];
            float local_gain = lerpf(lerpf(g00, g10, wx), lerpf(g01, g11, wx), wy);

            /* Protect dark shadows from getting lifted into gray background noise */
            float dark_gate = clampf((v - 0.06f) / 0.18f, 0.0f, 1.0f);
            float max_eq = v * 1.45f + 0.05f;
            if (eq > max_eq) eq = max_eq;

            out[idx] = clampf(lerpf(v, eq, strength * local_gain * dark_gate), 0.0f, 1.0f);
        }
    }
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

    for (int y = 0; y < h; y++) {
        bool is_top = (y < bh);
        bool is_by = is_top || (y >= h - bh);
        bool upper_half = (y < h / 2);
        for (int x = 0; x < w; x++) {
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

MaError ma_preprocess(const MaImage *src, const MaConfig *cfg,
                      int grid_w, int grid_h,
                      float focus_x, float focus_y,
                      MaWorkField *out) {
    if (!src || !src->rgba || !cfg || !out || grid_w <= 2 || grid_h <= 2) {
        return MA_ERR_ARG;
    }
    memset(out, 0, sizeof(*out));

    size_t n = (size_t)grid_w * (size_t)grid_h;
    float *lum = calloc(n, sizeof(float));
    float *alpha = calloc(n, sizeof(float));
    float *ink = calloc(n, sizeof(float));
    float *grad_mag = calloc(n, sizeof(float));
    float *jxx = calloc(n, sizeof(float));
    float *jxy = calloc(n, sizeof(float));
    float *jyy = calloc(n, sizeof(float));
    float *work_a = calloc(n, sizeof(float));
    float *work_b = calloc(n, sizeof(float));
    float *work_c = calloc(n, sizeof(float));

    if (!lum || !alpha || !ink || !grad_mag || !jxx || !jxy || !jyy ||
        !work_a || !work_b || !work_c) {
        free(lum); free(alpha); free(ink); free(grad_mag);
        free(jxx); free(jxy); free(jyy);
        free(work_a); free(work_b); free(work_c);
        return MA_ERR_MEM;
    }

    resample_fit(src, cfg, grid_w, grid_h, focus_x, focus_y, lum, alpha);

    float paper_l = 1.0f;
    bool is_light_paper = detect_light_paper(lum, alpha, grid_w, grid_h, &paper_l);
    MaRenderMode rmode = cfg->mode;
    if (rmode == MA_MODE_AUTO) {
        rmode = is_light_paper ? MA_MODE_INK : MA_MODE_HYBRID;
    }

    /* Compute histogram & percentiles for scene-adaptive autoTone calibration */
    uint32_t hist[256] = {0};
    uint32_t op_cnt = 0;
    uint32_t dark_cnt = 0, bright_cnt = 0;
    for (size_t i = 0; i < n; i++) {
        if (alpha[i] < 0.2f) continue;
        float lv = lum[i];
        int b = (int)(lv * 255.0f + 0.5f);
        if (b < 0) b = 0;
        if (b > 255) b = 255;
        hist[b]++;
        op_cnt++;
        if (lv < 0.08f) dark_cnt++;
        if (lv > 0.92f) bright_cnt++;
    }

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

    float dark_frac = (op_cnt > 0) ? (float)dark_cnt / (float)op_cnt : 0.0f;
    float bright_frac = (op_cnt > 0) ? (float)bright_cnt / (float)op_cnt : 0.0f;

    /* Protect genuine deep black voids & moody low-key artwork while lifting washed blacks */
    float lo_anchor = (p05 < 0.04f || dark_frac > 0.22f || p50 < 0.32f)
        ? 0.0f
        : fminf(0.05f, fmaxf(0.0f, p01 - 0.03f));
    float hi_anchor = (p99 - lo_anchor > 0.14f && p99 < 0.94f)
        ? lerpf(1.0f, fmaxf(p99, 0.38f), 0.65f)
        : 1.0f;
    float span = hi_anchor - lo_anchor;
    float stretch_blend = (rmode == MA_MODE_INK) ? 0.22f : (cfg->auto_tone ? 0.60f : 0.45f);
    for (size_t i = 0; i < n; i++) {
        float v = lum[i];
        if (span > 0.10f) {
            float s = clampf((v - lo_anchor) / span, 0.0f, 1.0f);
            v = lerpf(v, s, stretch_blend);
        }
        work_a[i] = v;
    }

    /* Local contrast via dark-gated CLAHE */
    float clahe_amt = (rmode == MA_MODE_INK) ? cfg->clahe * 0.25f : cfg->clahe;
    apply_clahe(work_a, alpha, grid_w, grid_h, clahe_amt, work_b);

    /* Per-image autoTone (contrast / gamma / brightness calibration) */
    float auto_contrast = 1.0f, auto_gamma = 1.0f, auto_brightness = 0.0f;
    if (cfg->auto_tone && op_cnt > 64 && rmode != MA_MODE_INK) {
        float dyn90 = p95 - p05;
        /* Narrow/misty dynamic range: expand tonal separation cleanly */
        if (dyn90 > 0.10f && dyn90 < 0.56f) {
            auto_contrast *= clampf(0.62f / dyn90, 1.0f, 1.32f);
        }
        if (dyn90 > 0.07f && p50 < 0.34f && !is_light_paper) {
            if (p05 < 0.015f && p50 < 0.05f) {
                /* Minimalist true-black silhouettes / space scenes: preserve #000 void, gently lift dim terrain */
                auto_gamma *= 0.88f;
            } else {
                /* Rich dark/moody scenes (mist, waves, night streets): reveal subtle shades above true black */
                float t = clampf((p50 - 0.07f) / 0.27f, 0.0f, 1.0f);
                auto_gamma *= lerpf(0.72f, 0.94f, t);
            }
        } else if (p50 > 0.54f && p75 > 0.68f && !is_light_paper) {
            /* Bright high-key daytime scenes on dark ground: keep clouds/snow below saturation so detail pops */
            float hk = clampf((p50 - 0.54f) / 0.24f, 0.0f, 1.0f);
            auto_gamma *= lerpf(1.10f, 1.30f, hk);
            auto_brightness -= 0.03f * hk;
        }
        (void)bright_frac;
    }

    /* Shadow-preserving adaptive-pivot contrast / brightness / gamma */
    float eff_contrast = clampf(cfg->contrast * auto_contrast, 0.40f, 2.50f);
    float eff_brightness = clampf(cfg->brightness + auto_brightness, -0.50f, 0.50f);
    float bf_guard = clampf(cfg->black_floor, 0.0f, 0.45f);
    float toe_lo = bf_guard * 0.70f;
    float toe_hi = fmaxf(bf_guard * 2.20f, 0.10f);
    float c_piv = cfg->auto_tone
        ? clampf(lerpf(0.20f, 0.50f, smooth01(p50, 0.12f, 0.55f)), 0.18f, 0.50f)
        : 0.50f;
    for (size_t i = 0; i < n; i++) {
        float vb = work_b[i];
        float w_con = (eff_contrast > 1.0f && vb > 0.001f) ? smooth01(vb, 0.035f, 0.16f) : 1.0f;
        float c_loc = lerpf(1.0f, eff_contrast, w_con);
        float v = (vb - c_piv) * c_loc + c_piv + eff_brightness;
        v = clampf(v, 0.0f, 1.0f);
        float w_auto = (auto_gamma < 1.0f && bf_guard > 0.005f)
            ? smooth01(v, toe_lo, toe_hi)
            : 1.0f;
        float eff_gamma = clampf(cfg->gamma * lerpf(1.0f, auto_gamma, w_auto), 0.20f, 4.00f);
        if (fabsf(eff_gamma - 1.0f) > 1e-3f) {
            v = powf(v, eff_gamma);
        }
        work_a[i] = v;
    }

    /* Compute local blurred reference for Weber contrast & unsharp mask */
    blur5(work_a, work_b, work_c, grid_w, grid_h);

    /* Compute Scharr gradients, Structure Tensor, and Weber-contrast edge map */
    for (int y = 0; y < grid_h; y++) {
        int ym = (y > 0) ? y - 1 : 0;
        int yp = (y + 1 < grid_h) ? y + 1 : grid_h - 1;
        for (int x = 0; x < grid_w; x++) {
            int xm = (x > 0) ? x - 1 : 0;
            int xp = (x + 1 < grid_w) ? x + 1 : grid_w - 1;

            float tl = work_a[(size_t)ym * grid_w + xm];
            float tc = work_a[(size_t)ym * grid_w + x];
            float tr = work_a[(size_t)ym * grid_w + xp];
            float ml = work_a[(size_t)y * grid_w + xm];
            float mr = work_a[(size_t)y * grid_w + xp];
            float bl = work_a[(size_t)yp * grid_w + xm];
            float bc = work_a[(size_t)yp * grid_w + x];
            float br = work_a[(size_t)yp * grid_w + xp];

            float gx = (3.0f * (tr - tl) + 10.0f * (mr - ml) + 3.0f * (br - bl)) * (1.0f / 16.0f);
            float gy = (3.0f * (bl - tl) + 10.0f * (bc - tc) + 3.0f * (br - tr)) * (1.0f / 16.0f);
            float gm = hypotf(gx, gy);

            size_t idx = (size_t)y * grid_w + x;
            float a = alpha[idx];
            float local_b = work_b[idx];
            float weber = gm / (local_b + 0.18f);
            float e_raw = fmaxf(gm * 2.5f, weber * 0.90f);
            float edge_norm = (local_b < 0.03f && gm < 0.025f)
                ? 0.0f
                : clampf((e_raw - 0.085f) / 0.85f, 0.0f, 1.0f);

            grad_mag[idx] = edge_norm * a;
            jxx[idx] = gx * gx * a;
            jxy[idx] = gx * gy * a;
            jyy[idx] = gy * gy * a;
        }
    }

    /* Unsharp mask for crisp details prior to cell matching */
    for (size_t i = 0; i < n; i++) {
        work_c[i] = clampf(work_a[i] + cfg->sharpness * (work_a[i] - work_b[i]), 0.0f, 1.0f);
    }

    /* Determine theme polarity: light_theme means dark ink on bright background */
    float fg_l = (0.2126f * cfg->fg[0] + 0.7152f * cfg->fg[1] + 0.0722f * cfg->fg[2]) / 255.0f;
    float bg_l = (0.2126f * cfg->bg[0] + 0.7152f * cfg->bg[1] + 0.0722f * cfg->bg[2]) / 255.0f;
    bool light_theme = (fg_l < bg_l);

    if (rmode == MA_MODE_INK) {
        /* Measure paper brightness via upper/side border median (immune to dark foreground at bottom) */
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

        uint32_t c_hist[256] = {0};
        uint32_t c_cnt = 0;
        for (size_t i = 0; i < n; i++) {
            if (alpha[i] < 0.5f) continue;
            int b = (int)(work_c[i] * 255.0f + 0.5f);
            if (b < 0) b = 0;
            if (b > 255) b = 255;
            c_hist[b]++;
            c_cnt++;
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
        /* Multi-scale DoG + Weber Scharr etching respecting edge_focus */
        float *tmp2 = calloc(n, sizeof(float));
        if (tmp2) {
            blur5(work_b, work_a, tmp2, grid_w, grid_h);
            blur5(work_a, tmp2, work_c, grid_w, grid_h);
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
            free(tmp2);
        }
    } else {
        /* HYBRID / PURE / TONAL with clean pure-black preservation toe */
        float bf = clampf(cfg->black_floor, 0.0f, 0.45f);
        float lo = bf * 0.65f;
        float hi = bf * 1.65f;
        for (size_t i = 0; i < n; i++) {
            float v = light_theme ? (1.0f - work_c[i]) : work_c[i];
            if (cfg->invert) v = 1.0f - v;
            v = clampf(v, 0.0f, 1.0f);
            if (bf > 0.001f) {
                if (v <= lo) {
                    v = 0.0f;
                } else if (v < hi) {
                    float t = (v - lo) / (hi - lo);
                    float sm = t * t * (3.0f - 2.0f * t);
                    v = hi * sm;
                }
            }
            ink[i] = v * alpha[i];
        }
    }

    free(work_a);
    free(work_b);
    free(work_c);

    out->lum = lum;
    out->ink = ink;
    out->alpha = alpha;
    out->grad_mag = grad_mag;
    out->jxx = jxx;
    out->jxy = jxy;
    out->jyy = jyy;
    out->grid_w = grid_w;
    out->grid_h = grid_h;
    out->resolved_mode = rmode;
    out->source_is_light_paper = is_light_paper;
    out->light_theme = light_theme;
    return MA_OK;
}

void ma_work_field_free(MaWorkField *wf) {
    if (!wf) return;
    free(wf->lum);
    free(wf->ink);
    free(wf->alpha);
    free(wf->grad_mag);
    free(wf->jxx);
    free(wf->jxy);
    free(wf->jyy);
    memset(wf, 0, sizeof(*wf));
}
