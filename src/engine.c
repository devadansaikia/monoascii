#include "monoascii.h"
#include "ma_internal.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif

#ifdef __AVX2__
static inline float hsum256_ps(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    return _mm_cvtss_f32(s1);
}
static inline float hsum128_ps(__m128 s4) {
    __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    return _mm_cvtss_f32(s1);
}
#endif

static inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline float lerpf(float a, float b, float t) {
    return a + (b - a) * t;
}

static int build_calm_ramp(const MaGlyph *glyphs, int ng, int *out_idx, int max_out) {
    int count = 0;
    for (int gi = 0; gi < ng && count < max_out; gi++) {
        if (gi == 0 || glyphs[gi].shading_safe) {
            out_idx[count++] = gi;
        }
    }
    if (count < 2) {
        count = 0;
        for (int gi = 0; gi < ng && count < max_out; gi++) {
            out_idx[count++] = gi;
        }
    }
    for (int i = 1; i < count; i++) {
        int key = out_idx[i];
        float kd = glyphs[key].pure_density;
        int j = i - 1;
        while (j >= 0 && glyphs[out_idx[j]].pure_density > kd) {
            out_idx[j + 1] = out_idx[j];
            j--;
        }
        out_idx[j + 1] = key;
    }
    return count;
}

static size_t encode_utf8(uint32_t cp, char out[5]) {
    if (cp < 0x80) {
        out[0] = (char)cp;
        out[1] = '\0';
        return 1;
    }
    if (cp < 0x800) {
        out[0] = (char)(0xC0 | (cp >> 6));
        out[1] = (char)(0x80 | (cp & 0x3F));
        out[2] = '\0';
        return 2;
    }
    if (cp < 0x10000) {
        out[0] = (char)(0xE0 | (cp >> 12));
        out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[2] = (char)(0x80 | (cp & 0x3F));
        out[3] = '\0';
        return 3;
    }
    out[0] = (char)(0xF0 | (cp >> 18));
    out[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
    out[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
    out[3] = (char)(0x80 | (cp & 0x3F));
    out[4] = '\0';
    return 4;
}

void ma_render_cache_init(MaRenderCache *rc, const MaConfig *cfg) {
    memset(rc, 0, sizeof(*rc));
    memcpy(rc->bg, cfg->bg, 3);
    memcpy(rc->fg, cfg->fg, 3);

    float s2l[256];
    for (int i = 0; i < 256; i++) {
        float c = (float)i / 255.0f;
        s2l[i] = (c <= 0.04045f) ? (c / 12.92f) : powf((c + 0.055f) / 1.055f, 2.4f);
    }
    uint8_t l2s[4096];
    for (int i = 0; i < 4096; i++) {
        float l = (float)i / 4095.0f;
        float s = (l <= 0.0031308f) ? (12.92f * l) : (1.055f * powf(l, 1.0f / 2.4f) - 0.055f);
        int v = (int)(clampf(s, 0.0f, 1.0f) * 255.0f + 0.5f);
        l2s[i] = (uint8_t)v;
    }

    float bg_lr = s2l[cfg->bg[0]], bg_lg = s2l[cfg->bg[1]], bg_lb = s2l[cfg->bg[2]];
    for (int inten = 0; inten < 256; inten++) {
        float fg_t = (float)inten / 255.0f;
        uint8_t cr = (uint8_t)roundf(lerpf((float)cfg->bg[0], (float)cfg->fg[0], fg_t));
        uint8_t cg = (uint8_t)roundf(lerpf((float)cfg->bg[1], (float)cfg->fg[1], fg_t));
        uint8_t cb = (uint8_t)roundf(lerpf((float)cfg->bg[2], (float)cfg->fg[2], fg_t));
        float fg_lr = s2l[cr], fg_lg = s2l[cg], fg_lb = s2l[cb];

        for (int a = 0; a < 256; a++) {
            float af = (float)a / 255.0f;
            float lr = lerpf(bg_lr, fg_lr, af);
            float lg = lerpf(bg_lg, fg_lg, af);
            float lb = lerpf(bg_lb, fg_lb, af);
            uint8_t r8 = l2s[(int)(clampf(lr, 0.0f, 1.0f) * 4095.0f)];
            uint8_t g8 = l2s[(int)(clampf(lg, 0.0f, 1.0f) * 4095.0f)];
            uint8_t b8 = l2s[(int)(clampf(lb, 0.0f, 1.0f) * 4095.0f)];
            rc->srgb[inten][a][0] = r8;
            rc->srgb[inten][a][1] = g8;
            rc->srgb[inten][a][2] = b8;
            rc->gray[inten][a] = r8;
        }
    }

    rc->is_gray = (cfg->fg[0] == cfg->fg[1] && cfg->fg[1] == cfg->fg[2] &&
                   cfg->bg[0] == cfg->bg[1] && cfg->bg[1] == cfg->bg[2] &&
                   cfg->bloom <= 0.005f && cfg->vignette <= 0.005f && cfg->grain <= 0.005f);
}

static float g_pow_082[1024];
static float g_pow_058[1024];
static float g_pow_044[1024];
static float g_pow_072[1024];
static bool g_pow_lut_init = false;

static void init_pow_luts(void) {
    if (g_pow_lut_init) return;
    for (int i = 0; i < 1024; i++) {
        float x = (float)i / 1023.0f;
        g_pow_082[i] = powf(x, 0.82f);
        g_pow_058[i] = powf(x, 0.58f);
        g_pow_044[i] = powf(x, 0.44f);
        g_pow_072[i] = powf(x, 0.72f);
    }
    g_pow_lut_init = true;
}

static inline float lut_pow(const float lut[1024], float x) {
    if (x <= 0.0f) return 0.0f;
    if (x >= 1.0f) return 1.0f;
    return lut[(int)(x * 1023.0f + 0.5f)];
}

static inline float frac01(float x) {
    return x - floorf(x);
}

static inline float fast_log2f_p(float x) {
    union { float f; uint32_t i; } v = { x };
    int e = (int)(v.i >> 23) - 127;
    union { uint32_t i; float f; } m = { (v.i & 0x007FFFFFu) | 0x3F800000u };
    float r = (m.f - 1.0f) / (m.f + 1.0f);
    float r2 = r * r;
    return (float)e + r * (2.88539008f + r2 * (0.96179669f + r2 * 0.5920f));
}

static inline float fast_pow2f_p(float p) {
    if (p < -24.0f) return 0.0f;
    if (p >= 0.0f) return 1.0f;
    int k = (int)floorf(p);
    float zl = (p - (float)k - 0.5f) * 0.69314718f;
    float e2 = 1.41421356f * (1.0f + zl * (1.0f + zl * (0.5f + zl * (0.1666667f + zl * 0.0416667f))));
    union { uint32_t i; float f; } sc = { (uint32_t)((k + 127) << 23) };
    return e2 * sc.f;
}

static inline float fast_pow01(float x, float e) {
    if (x <= 1e-6f) return 0.0f;
    if (x >= 1.0f) return 1.0f;
    return clampf(fast_pow2f_p(e * fast_log2f_p(x)), 0.0f, 1.0f);
}

static inline float fast_atan_pi(float sx, float sy) {
    float ax = fabsf(sx), ay = fabsf(sy);
    float t, q;
    if (ax <= ay) {
        t = ax / (ay + 1e-12f);
        q = 0.25f * t + 0.0869f * t * (1.0f - t);
    } else {
        t = ay / (ax + 1e-12f);
        q = 0.5f - (0.25f * t + 0.0869f * t * (1.0f - t));
    }
    float ang = ((sx >= 0.0f) != (sy >= 0.0f)) ? (1.0f - q) : q;
    return (ang >= 1.0f) ? (ang - 1.0f) : ang;
}

typedef struct {
    float t_raw;
    float alpha;
    float shape12[12];
    float shape_enh[12];
    float hog16[16];
    float hog_gate;
    float shape_gate;
    float edge_str;
    float coh;
    float ux;
    float uy;
    float max_mot;
    bool fast_void;
    bool fast_smooth;
} CellFeat;

static float sample_ext_patch(const float *ink, int gw, int gh, int cx, int cy) {
    double sum = 0.0;
    for (int dy = -1; dy <= 1; dy++) {
        int y = cy + dy;
        if (y < 0) y = 0;
        if (y >= gh) y = gh - 1;
        for (int dx = -1; dx <= 1; dx++) {
            int x = cx + dx;
            if (x < 0) x = 0;
            if (x >= gw) x = gw - 1;
            sum += ink[(size_t)y * (size_t)gw + (size_t)x];
        }
    }
    return (float)(sum / 9.0);
}

static void extract_cell_features(const MaWorkField *wf, const MaFontAtlas *atlas,
                                const MaConfig *cfg, int gx, int gy,
                                float black_gate, CellFeat *f) {
    int cw = atlas->cell_w, ch = atlas->cell_h;
    int gw = wf->grid_w, gh = wf->grid_h;
    size_t cell_px = (size_t)cw * (size_t)ch;
    int px0 = gx * cw, py0 = gy * ch;
    const float *zw = atlas->zone_weights;
    const float *zwt = atlas->zone_weights_t;
    float ef = clampf(cfg->edge_focus, 0.0f, 1.0f);

    double sum_ink = 0.0, sum_a = 0.0, sum_g = 0.0;
    float peak_g = 0.0f, min_ink = 1.0f, max_ink = 0.0f;
    float max_mot = wf->cell_mot ? wf->cell_mot[(size_t)gy * (size_t)wf->mot_cols + (size_t)gx] : 0.0f;
    bool fb = wf->full_box;
    bool read_mot = (!wf->cell_mot && wf->motion != NULL);

    for (int cy = 0; cy < ch; cy++) {
        size_t row_off = (size_t)(py0 + cy) * (size_t)gw + (size_t)px0;
        for (int cx = 0; cx < cw; cx++) {
            size_t idx = row_off + (size_t)cx;
            float v = wf->ink[idx];
            float gm = wf->grad_mag[idx];
            sum_ink += v;
            if (!fb) sum_a += wf->alpha[idx];
            sum_g += gm;
            if (gm > peak_g) peak_g = gm;
            if (v < min_ink) min_ink = v;
            if (v > max_ink) max_ink = v;
            if (read_mot) {
                float m = wf->motion[idx];
                if (m > max_mot) max_mot = m;
            }
        }
    }
    if (fb) sum_a = (double)cell_px;

    f->t_raw = clampf((float)(sum_ink / (double)cell_px), 0.0f, 1.0f);
    f->alpha = clampf((float)(sum_a / (double)cell_px), 0.0f, 1.0f);
    float mean_g = (float)(sum_g / (double)cell_px);
    float edge_str = clampf(0.60f * peak_g + 0.40f * fminf(1.0f, mean_g * 1.6f), 0.0f, 1.0f);
    if (max_mot > 0.08f && edge_str > 0.05f) {
        edge_str = clampf(edge_str + max_mot * cfg->motion_boost * 0.22f, 0.0f, 1.0f);
    }
    f->edge_str = edge_str;
    f->max_mot = max_mot;
    float edge_g = clampf((edge_str - 0.08f) * 1.45f, 0.0f, 1.0f);

    f->fast_void = (f->alpha < 0.08f) ||
        (f->t_raw < black_gate && edge_g < 0.22f && max_mot < 0.20f);
    if (f->fast_void) {
        f->fast_smooth = false;
        return;
    }

    if (wf->resolved_mode != MA_MODE_TONAL && wf->resolved_mode != MA_MODE_EDGE &&
        edge_g <= 0.22f && (max_ink - min_ink) <= 0.085f) {
        f->fast_smooth = true;
        f->shape_gate = 0.0f;
        f->hog_gate = 0.0f;
        f->coh = 0.0f;
        f->ux = 1.0f;
        f->uy = 0.0f;
        for (int z = 0; z < 12; z++) {
            f->shape12[z] = f->t_raw;
            f->shape_enh[z] = f->t_raw;
        }
        return;
    }
    f->fast_smooth = false;

    float sum_xx = 0.0f, sum_xy = 0.0f, sum_yy = 0.0f;
    float z_acc[12] = {0};
#ifdef __AVX2__
    __m256 z_lo = _mm256_setzero_ps();
    __m128 z_hi = _mm_setzero_ps();
#endif
    float hog[16] = {0};
    bool interior = (px0 > 0 && px0 + cw < gw && py0 > 0 && py0 + ch < gh);
    bool no_j = (wf->jxx == NULL);
    int x_split = cw >> 1;

    for (int cy = 0; cy < ch; cy++) {
        int y = py0 + cy;
        int ym = interior ? (y - 1) : ((y > 0) ? y - 1 : 0);
        int yp = interior ? (y + 1) : ((y + 1 < gh) ? y + 1 : gh - 1);
        const float *rm = wf->ink + (size_t)ym * (size_t)gw;
        const float *r0 = wf->ink + (size_t)y  * (size_t)gw;
        const float *rp = wf->ink + (size_t)yp * (size_t)gw;
        size_t row_off = (size_t)y * (size_t)gw + (size_t)px0;
        size_t z_row = (size_t)cy * (size_t)cw;
        int qy = (2 * cy + 1 >= ch) ? 1 : 0;

        for (int cx = 0; cx < cw; cx++) {
            int x = px0 + cx;
            size_t idx = row_off + (size_t)cx;
            float v = r0[x];
            if (!no_j) {
                sum_xx += wf->jxx[idx];
                sum_xy += wf->jxy[idx];
                sum_yy += wf->jyy[idx];
            }

            size_t zp = z_row + (size_t)cx;
            if (zwt) {
                const float *zp_w = zwt + zp * 16;
#ifdef __AVX2__
                __m256 vv = _mm256_set1_ps(v);
                z_lo = _mm256_fmadd_ps(vv, _mm256_loadu_ps(zp_w), z_lo);
                z_hi = _mm_fmadd_ps(_mm256_castps256_ps128(vv), _mm_loadu_ps(zp_w + 8), z_hi);
#else
                for (int z = 0; z < 12; z++) z_acc[z] += v * zp_w[z];
#endif
            } else {
                for (int z = 0; z < 12; z++) {
                    z_acc[z] += v * zw[(size_t)z * cell_px + zp];
                }
            }

            int xm = interior ? (x - 1) : ((x > 0) ? x - 1 : 0);
            int xp = interior ? (x + 1) : ((x + 1 < gw) ? x + 1 : gw - 1);
            float tl = rm[xm], tc = rm[x], tr = rm[xp];
            float ml = r0[xm],            mr = r0[xp];
            float bl = rp[xm], bc = rp[x], br = rp[xp];
            float gx_i = (3.0f * (tr - tl) + 10.0f * (mr - ml) + 3.0f * (br - bl)) * (1.0f / 16.0f);
            float gy_i = (3.0f * (bl - tl) + 10.0f * (bc - tc) + 3.0f * (br - tr)) * (1.0f / 16.0f);
            if (no_j) {
                sum_xx += gx_i * gx_i;
                sum_xy += gx_i * gy_i;
                sum_yy += gy_i * gy_i;
            }
            float mag2_i = gx_i * gx_i + gy_i * gy_i;
            if (mag2_i > 1e-8f) {
                float mag_i = sqrtf(mag2_i);
                int qx = (cx >= x_split) ? 1 : 0;
                float bin_f = fast_atan_pi(gx_i, -gy_i) * 4.0f;
                int b0 = (int)bin_f & 3;
                int b1 = (b0 + 1) & 3;
                float frac = bin_f - (float)(int)bin_f;
                int qbase = (qy * 2 + qx) * 4;
                hog[qbase + b0] += mag_i * (1.0f - frac);
                hog[qbase + b1] += mag_i * frac;
            }
        }
    }
#ifdef __AVX2__
    if (zwt) {
        _mm256_storeu_ps(z_acc, z_lo);
        _mm_storeu_ps(z_acc + 8, z_hi);
    }
#endif

    float hog_norm2 = 0.0f;
    for (int i = 0; i < 16; i++) hog_norm2 += hog[i] * hog[i];
    float hog_energy = sqrtf(hog_norm2) / fmaxf(1.0f, (float)cell_px * 0.15f);
    f->hog_gate = clampf((hog_energy - 0.04f) * 2.2f, 0.0f, 1.0f);
    if (hog_norm2 > 1e-6f) {
        float inv_h = 1.0f / sqrtf(hog_norm2);
        for (int i = 0; i < 16; i++) f->hog16[i] = hog[i] * inv_h;
    } else {
        memset(f->hog16, 0, sizeof(f->hog16));
    }

    float smin = (float)z_acc[0], smax = (float)z_acc[0];
    for (int z = 0; z < 12; z++) {
        float sz = clampf((float)z_acc[z], 0.0f, 1.0f);
        f->shape12[z] = sz;
        if (sz < smin) smin = sz;
        if (sz > smax) smax = sz;
    }
    f->shape_gate = clampf((smax - smin - 0.012f) * 3.5f, 0.0f, 1.0f);

    double trace = sum_xx + sum_yy;
    if (trace > 0.0012 || f->edge_str > 0.15f) {
        double diff = sum_xx - sum_yy;
        double disc = sqrt(diff * diff + 4.0 * sum_xy * sum_xy);
        double l1 = 0.5 * (trace + disc);
        double l2 = 0.5 * (trace - disc);
        f->coh = (float)((l1 - l2) / (l1 + l2 + 1e-9));
        double len = disc;
        if (len > 1e-9) {
            f->ux = (float)(-diff / len);
            f->uy = (float)(-(2.0 * sum_xy) / len);
        } else {
            f->ux = 1.0f; f->uy = 0.0f; f->coh = 0.0f;
        }
    } else {
        f->ux = 1.0f; f->uy = 0.0f; f->coh = 0.0f;
    }

    float mx = fmaxf(1.0f, cw * 0.35f), my = fmaxf(1.0f, ch * 0.25f);
    int cx_m = px0 + cw / 2, cy_m = py0 + ch / 2;
    float ext_N  = sample_ext_patch(wf->ink, gw, gh, cx_m, py0 - (int)my);
    float ext_S  = sample_ext_patch(wf->ink, gw, gh, cx_m, py0 + ch - 1 + (int)my);
    float ext_W  = sample_ext_patch(wf->ink, gw, gh, px0 - (int)mx, cy_m);
    float ext_E  = sample_ext_patch(wf->ink, gw, gh, px0 + cw - 1 + (int)mx, cy_m);
    float ext_NW = sample_ext_patch(wf->ink, gw, gh, px0 - (int)mx, py0 - (int)my);
    float ext_NE = sample_ext_patch(wf->ink, gw, gh, px0 + cw - 1 + (int)mx, py0 - (int)my);
    float ext_SW = sample_ext_patch(wf->ink, gw, gh, px0 - (int)mx, py0 + ch - 1 + (int)my);
    float ext_SE = sample_ext_patch(wf->ink, gw, gh, px0 + cw - 1 + (int)mx, py0 + ch - 1 + (int)my);

    float g_exp = 1.0f + 1.3f * fmaxf(f->shape_gate, edge_g);
    float d_exp = 1.0f + 1.8f * edge_g * ef;
    for (int z = 0; z < 12; z++) {
        float v = f->shape12[z];
        if (smax > 0.01f) {
            v = fast_pow01(clampf(v / smax, 0.0f, 1.0f), g_exp) * smax;
        }
        int zx = z % 3, zy = z / 3;
        float ext_ref = smax;
        if (zy == 0 && zx == 0) ext_ref = fmaxf(ext_N, fmaxf(ext_W, ext_NW));
        else if (zy == 0 && zx == 2) ext_ref = fmaxf(ext_N, fmaxf(ext_E, ext_NE));
        else if (zy == 3 && zx == 0) ext_ref = fmaxf(ext_S, fmaxf(ext_W, ext_SW));
        else if (zy == 3 && zx == 2) ext_ref = fmaxf(ext_S, fmaxf(ext_E, ext_SE));
        else if (zy == 0) ext_ref = ext_N;
        else if (zy == 3) ext_ref = ext_S;
        else if (zx == 0) ext_ref = ext_W;
        else if (zx == 2) ext_ref = ext_E;

        float ref = fmaxf(v, ext_ref);
        if (ref > 0.03f && d_exp > 1.01f) {
            v = fast_pow01(clampf(v / ref, 0.0f, 1.0f), d_exp) * ref;
        }
        f->shape_enh[z] = clampf(v, 0.0f, 1.0f);
    }
}

static void match_one_cell(const CellFeat *f, const MaFontAtlas *atlas,
                           const MaConfig *cfg, MaRenderMode rmode,
                           bool light_theme, int gx, int gy,
                           float t_cell, float black_gate,
                           const int *calm_idx, int n_calm,
                           MaGridCell *out_cell,
                           float *out_achieved, float *out_edge_gate,
                           bool *out_structured, float *out_smooth_dither) {
    const MaGlyph *glyphs = atlas->glyphs;
    int ng = atlas->count;
    bool pure_binary = (rmode == MA_MODE_PURE);
    bool tonal_only  = (rmode == MA_MODE_TONAL);
    float ef = clampf(cfg->edge_focus, 0.0f, 1.0f);

    if (f->fast_void ||
        ((f->t_raw < black_gate || t_cell < black_gate * 0.85f) &&
         clampf((f->edge_str - 0.08f) * 1.45f, 0.0f, 1.0f) < 0.22f && f->max_mot < 0.20f)) {
        out_cell->glyph_idx = 0;
        out_cell->codepoint = glyphs[0].codepoint;
        out_cell->intensity = 0;
        out_cell->r = cfg->bg[0];
        out_cell->g = cfg->bg[1];
        out_cell->b = cfg->bg[2];
        if (out_achieved) *out_achieved = 0.0f;
        if (out_edge_gate) *out_edge_gate = 0.0f;
        if (out_structured) *out_structured = false;
        if (out_smooth_dither) *out_smooth_dither = 0.0f;
        return;
    }

    float edge_gate = clampf((f->edge_str - 0.08f) * 1.45f, 0.0f, 1.0f);
    bool structured = false;
    if (!f->fast_smooth && !tonal_only) {
        float mean12 = 0.0f;
        for (int z = 0; z < 12; z++) mean12 += f->shape12[z];
        mean12 *= (1.0f / 12.0f);
        float var12 = 0.0f;
        for (int z = 0; z < 12; z++) {
            float d = f->shape12[z] - mean12;
            var12 += d * d;
        }
        float shape_std = sqrtf(var12 * (1.0f / 12.0f));
        structured = (edge_gate > 0.22f || shape_std > 0.072f * (f->t_raw + 0.08f) || f->hog_gate > 0.32f);
    }

    float ign_raw = frac01(52.9829189f * frac01(0.06711056f * (float)gx + 0.00583715f * (float)gy));
    float r2 = frac01(0.7548776662f * (float)gx + 0.5698402910f * (float)gy);
    float detail_gate = fmaxf(edge_gate, f->shape_gate);
    float smooth_mask = clampf(1.0f - detail_gate * 1.15f, 0.0f, 1.0f);
    float smooth_dither = clampf(fmaxf(cfg->dither * 1.85f, (cfg->dither > 0.05f ? 0.72f : 0.0f)), 0.0f, 1.0f);
    float t_match = clampf(t_cell + (ign_raw - 0.5f) * 0.045f * cfg->dither * smooth_mask, 0.0f, 1.0f);
    if (!structured && !tonal_only && n_calm >= 2) {
        float d_ref = pure_binary ? t_cell : clampf(0.08f + 0.80f * lut_pow(g_pow_082, t_cell), 0.0f, 1.0f);
        int lo_b = 0, hi_b = n_calm;
        while (lo_b < hi_b) {
            int mid = (lo_b + hi_b) >> 1;
            float gd = pure_binary ? glyphs[calm_idx[mid]].pure_density : glyphs[calm_idx[mid]].density;
            if (gd < d_ref) lo_b = mid + 1; else hi_b = mid;
        }
        int pos = lo_b;
        int k_lo = (pos > 0) ? (pos - 1) : 0;
        int k_hi = (pos < n_calm) ? pos : (n_calm - 1);
        float d_lo = pure_binary ? glyphs[calm_idx[k_lo]].pure_density : glyphs[calm_idx[k_lo]].density;
        float d_hi = pure_binary ? glyphs[calm_idx[k_hi]].pure_density : glyphs[calm_idx[k_hi]].density;
        float d_prev = (k_lo > 0)
            ? (pure_binary ? glyphs[calm_idx[k_lo - 1]].pure_density : glyphs[calm_idx[k_lo - 1]].density)
            : d_lo;
        float d_next = (k_hi + 1 < n_calm)
            ? (pure_binary ? glyphs[calm_idx[k_hi + 1]].pure_density : glyphs[calm_idx[k_hi + 1]].density)
            : d_hi;
        float wide_span = 0.5f * (d_next - d_prev);
        float j_width = clampf(1.40f * fmaxf(d_hi - d_lo, wide_span), 0.12f, 0.28f);
        if (k_lo == 0) {
            j_width = fminf(j_width, fmaxf(0.035f, 1.6f * d_ref));
        }
        float u_noise = 0.72f * ign_raw + 0.28f * r2;
        t_match = clampf(t_cell + (u_noise - 0.5f) * j_width * smooth_dither, 0.0f, 1.0f);
    }

    float fg_t = 1.0f;
    float b_target = t_match;
    float s_target[12];
    if (!structured) {
        for (int z = 0; z < 12; z++) s_target[z] = f->shape12[z];
    }

    if (!pure_binary) {
        float fl = clampf(cfg->tone_floor, 0.0f, 1.0f);
        float flat_cap = light_theme ? 1.00f : 0.86f;
        float base_op = (t_cell > 0.005f)
            ? clampf(fl + (flat_cap - fl) * lut_pow(light_theme ? g_pow_044 : g_pow_058, t_cell), 0.0f, 1.0f)
            : 0.0f;
        float mot_lift = f->max_mot * cfg->motion_boost * 0.22f;
        float edge_lift = base_op + edge_gate * (cfg->edge_boost + mot_lift) * 0.36f;
        float strong_edge = edge_gate * (0.28f + 0.44f * (cfg->edge_boost + mot_lift)) * clampf(0.35f + t_cell * 1.15f, 0.0f, 1.0f);
        fg_t = clampf(fmaxf(base_op, fmaxf(edge_lift, strong_edge)), 0.08f, 1.0f);

        float b_lo = light_theme ? 0.12f : 0.08f;
        float b_hi = light_theme ? 1.00f : 0.88f;
        float b_base = clampf(b_lo + (b_hi - b_lo) * lut_pow(light_theme ? g_pow_072 : g_pow_082, t_match), 0.0f, b_hi);
        float b_raw = clampf(t_match / fg_t, 0.0f, 1.0f);
        b_target = lerpf(b_base, b_raw, edge_gate * 0.70f);

        if (structured) {
            float s_peak = 0.0f;
            float s_min = f->shape_enh[0];
            for (int z = 0; z < 12; z++) {
                if (f->shape_enh[z] > s_peak) s_peak = f->shape_enh[z];
                if (f->shape_enh[z] < s_min) s_min = f->shape_enh[z];
            }
            float edge_norm_den = fmaxf(0.28f, s_peak);
            float rel_den = fmaxf(0.22f, s_peak - s_min * 0.70f);
            float edge_blend = 0.60f * edge_gate * ef;
            float rel_blend = 0.70f * clampf(edge_gate + f->shape_gate * 0.50f, 0.0f, 1.0f);
            for (int z = 0; z < 12; z++) {
                float v_op = clampf(f->shape_enh[z] / fg_t, 0.0f, 1.0f);
                float v_pk = clampf(f->shape_enh[z] / edge_norm_den, 0.0f, 1.0f);
                float v_rel = clampf((f->shape_enh[z] - s_min * 0.70f) / rel_den, 0.0f, 1.0f);
                float v_edge = lerpf(v_pk, v_rel, rel_blend);
                s_target[z] = lerpf(v_op, v_edge, edge_blend);
            }
        }
    } else if (structured) {
        float s_peak = 0.20f;
        for (int z = 0; z < 12; z++) {
            if (f->shape_enh[z] > s_peak) s_peak = f->shape_enh[z];
        }
        float raw_norm[12];
        for (int z = 0; z < 12; z++) {
            raw_norm[z] = clampf(f->shape_enh[z] / s_peak, 0.0f, 1.0f);
        }
        for (int zy = 0; zy < 4; zy++) {
            for (int zx = 0; zx < 3; zx++) {
                float self_v = raw_norm[zy * 3 + zx];
                float l_v = (zx > 0) ? raw_norm[zy * 3 + zx - 1] : self_v;
                float r_v = (zx < 2) ? raw_norm[zy * 3 + zx + 1] : self_v;
                float u_v = (zy > 0) ? raw_norm[(zy - 1) * 3 + zx] : self_v;
                float d_v = (zy < 3) ? raw_norm[(zy + 1) * 3 + zx] : self_v;
                s_target[zy * 3 + zx] = 0.72f * self_v + 0.07f * (l_v + r_v + u_v + d_v);
            }
        }
    }

    int best_idx = 0;
    float best_cost = 1e30f;

    if (!tonal_only && !structured && n_calm > 0) {
        int lo_c = 0, hi_c = n_calm;
        while (lo_c < hi_c) {
            int mid = (lo_c + hi_c) >> 1;
            float g_d = pure_binary ? glyphs[calm_idx[mid]].pure_density : glyphs[calm_idx[mid]].density;
            if (g_d < b_target) lo_c = mid + 1; else hi_c = mid;
        }
        if (lo_c < n_calm) {
            int gi = calm_idx[lo_c];
            float g_d = pure_binary ? glyphs[gi].pure_density : glyphs[gi].density;
            best_cost = fabsf(b_target - g_d);
            best_idx = gi;
        }
        if (lo_c > 0) {
            int gi = calm_idx[lo_c - 1];
            float g_d = pure_binary ? glyphs[gi].pure_density : glyphs[gi].density;
            float dt = fabsf(b_target - g_d);
            if (dt < best_cost) {
                best_cost = dt;
                best_idx = gi;
            }
        }
    } else {
        float w_tone   = tonal_only ? 1.0f
                       : (pure_binary ? lerpf(1.45f, 0.72f, edge_gate * ef)
                                      : lerpf(0.70f, 0.06f, edge_gate * ef));
        float w_shape  = tonal_only ? 0.12f
                       : (pure_binary ? (cfg->shape_weight * (0.45f + 0.85f * fmaxf(f->shape_gate, edge_gate * ef)))
                                      : (cfg->shape_weight * (0.35f + 1.30f * fmaxf(f->shape_gate, edge_gate * ef))));
        float w_hog    = tonal_only ? 0.0f
                       : ((pure_binary ? 0.42f : 0.45f) * cfg->edge_weight * f->hog_gate * fmaxf(edge_gate, f->shape_gate * 0.70f) * (0.6f + 0.8f * ef));
        float w_orient = tonal_only ? 0.0f
                       : ((pure_binary ? 0.45f : 0.50f) * cfg->edge_weight * edge_gate * f->coh * (0.5f + ef));
        if (rmode == MA_MODE_EDGE) {
            w_tone *= 0.30f;
            w_shape *= 1.35f;
            w_hog *= 1.40f;
            w_orient *= 1.40f;
        }

        const int *s_order = pure_binary ? atlas->sorted_pure_idx : atlas->sorted_idx;
        int lo_s = 0, hi_s = ng;
        if (s_order) {
            int l = 0, r = ng;
            while (l < r) {
                int m = (l + r) >> 1;
                float gd = pure_binary ? glyphs[s_order[m]].pure_density : glyphs[s_order[m]].density;
                if (gd < b_target) l = m + 1; else r = m;
            }
            hi_s = l;
            lo_s = l - 1;
        }
#ifdef __AVX2__
        __m256 v_st0 = _mm256_loadu_ps(s_target);
        __m128 v_st1 = _mm_loadu_ps(s_target + 8);
        __m256 v_hg0 = _mm256_loadu_ps(f->hog16);
        __m256 v_hg1 = _mm256_loadu_ps(f->hog16 + 8);
#endif

        int linear_i = 0;
        while (s_order ? (lo_s >= 0 || hi_s < ng) : (linear_i < ng)) {
            int gi;
            if (!s_order) {
                gi = linear_i++;
            } else {
                bool pick_hi = (hi_s < ng) &&
                    (lo_s < 0 ||
                     ((pure_binary ? glyphs[s_order[hi_s]].pure_density : glyphs[s_order[hi_s]].density) - b_target <=
                      b_target - (pure_binary ? glyphs[s_order[lo_s]].pure_density : glyphs[s_order[lo_s]].density)));
                if (pick_hi) {
                    gi = s_order[hi_s];
                    const MaGlyph *g = &glyphs[gi];
                    float g_d = pure_binary ? g->pure_density : g->density;
                    float dt = b_target - g_d;
                    if (w_tone * (dt * dt) >= best_cost) { hi_s = ng; continue; }
                    hi_s++;
                } else {
                    gi = s_order[lo_s];
                    const MaGlyph *g = &glyphs[gi];
                    float g_d = pure_binary ? g->pure_density : g->density;
                    float dt = b_target - g_d;
                    if (w_tone * (dt * dt) >= best_cost) { lo_s = -1; continue; }
                    lo_s--;
                }
            }

            const MaGlyph *g = &glyphs[gi];
            if (gi == 0 && edge_gate > 0.22f) continue;

            float g_d = pure_binary ? g->pure_density : g->density;
            float dt = b_target - g_d;
            float cost = w_tone * (dt * dt);
            if (cost >= best_cost) continue;

            if (!pure_binary && smooth_mask > 0.32f) {
                if (!g->shading_safe) cost += 0.030f * smooth_mask;
                if (gi > 0) cost += 0.014f * smooth_mask * g->coherence;
                if (cost >= best_cost) continue;
            }

            if (w_orient > 0.02f) {
                float dot2 = f->ux * g->ux + f->uy * g->uy;
                float align = 0.5f + 0.5f * dot2;
                float e_ori = 1.0f - g->coherence * align;
                cost += w_orient * e_ori;
                if (cost >= best_cost) continue;
            }

            if (w_hog > 0.01f) {
                float hdot;
#ifdef __AVX2__
                {
                    __m256 hd = _mm256_fmadd_ps(v_hg1, _mm256_loadu_ps(g->hog16 + 8),
                                                _mm256_mul_ps(v_hg0, _mm256_loadu_ps(g->hog16)));
                    hdot = hsum256_ps(hd);
                }
#else
                hdot = 0.0f;
                for (int h = 0; h < 16; h++) {
                    hdot += f->hog16[h] * g->hog16[h];
                }
#endif
                float hdiff = 1.0f - hdot;
                if (hdiff < 0.0f) hdiff = 0.0f;
                cost += w_hog * (0.5f * hdiff);
                if (cost >= best_cost) continue;
            }

            if (w_shape > 0.01f) {
                float ds0;
                const float *sh0 = g->shape_sh[1];
#ifdef __AVX2__
                {
                    __m256 d0 = _mm256_sub_ps(v_st0, _mm256_loadu_ps(sh0));
                    __m128 d1 = _mm_sub_ps(v_st1, _mm_loadu_ps(sh0 + 8));
                    __m256 sq8 = _mm256_mul_ps(d0, d0);
                    __m128 s4 = _mm_fmadd_ps(d1, d1, _mm_add_ps(_mm256_castps256_ps128(sq8), _mm256_extractf128_ps(sq8, 1)));
                    ds0 = hsum128_ps(s4);
                }
#else
                ds0 = 0.0f;
                for (int z = 0; z < 12; z++) {
                    float d = s_target[z] - sh0[z];
                    ds0 += d * d;
                }
#endif
                float best_ds = ds0 * (1.0f / 12.0f);
                if ((pure_binary || (structured && edge_gate > 0.25f)) &&
                    (cost + w_shape * 0.058f < best_cost)) {
                    const float *shm = g->shape_sh[0];
                    const float *shp = g->shape_sh[2];
                    float dsm, dsp;
#ifdef __AVX2__
                    {
                        __m256 dm0 = _mm256_sub_ps(v_st0, _mm256_loadu_ps(shm));
                        __m128 dm1 = _mm_sub_ps(v_st1, _mm_loadu_ps(shm + 8));
                        __m256 dp0 = _mm256_sub_ps(v_st0, _mm256_loadu_ps(shp));
                        __m128 dp1 = _mm_sub_ps(v_st1, _mm_loadu_ps(shp + 8));
                        __m256 sqm = _mm256_mul_ps(dm0, dm0);
                        __m256 sqp = _mm256_mul_ps(dp0, dp0);
                        __m128 sm4 = _mm_fmadd_ps(dm1, dm1, _mm_add_ps(_mm256_castps256_ps128(sqm), _mm256_extractf128_ps(sqm, 1)));
                        __m128 sp4 = _mm_fmadd_ps(dp1, dp1, _mm_add_ps(_mm256_castps256_ps128(sqp), _mm256_extractf128_ps(sqp, 1)));
                        dsm = hsum128_ps(sm4);
                        dsp = hsum128_ps(sp4);
                    }
#else
                    dsm = 0.0f; dsp = 0.0f;
                    for (int z = 0; z < 12; z++) {
                        float dm = s_target[z] - shm[z];
                        float dp = s_target[z] - shp[z];
                        dsm += dm * dm;
                        dsp += dp * dp;
                    }
#endif
                    float c_m = 0.058f + dsm * (1.0f / 12.0f);
                    float c_p = 0.058f + dsp * (1.0f / 12.0f);
                    if (c_m < best_ds) best_ds = c_m;
                    if (c_p < best_ds) best_ds = c_p;
                }
                cost += w_shape * best_ds;
                if (cost >= best_cost) continue;
            }

            if (cost < best_cost) {
                best_cost = cost;
                best_idx = gi;
            }
        }
    }

    if (out_achieved) {
        float eff_gd = glyphs[best_idx].density;
        float t_hyb_rep = powf(clampf((eff_gd - 0.08f) / 0.80f, 0.0f, 1.0f), 1.0f / 0.82f);
        float t_op_rep = clampf(fg_t * eff_gd, 0.0f, 1.0f);
        *out_achieved = pure_binary ? glyphs[best_idx].pure_density : lerpf(t_hyb_rep, t_op_rep, edge_gate * 0.70f);
    }
    if (out_edge_gate) *out_edge_gate = edge_gate;
    if (out_structured) *out_structured = structured;
    if (out_smooth_dither) *out_smooth_dither = smooth_dither;

    out_cell->glyph_idx = (uint16_t)best_idx;
    out_cell->codepoint = glyphs[best_idx].codepoint;
    out_cell->intensity = (uint8_t)roundf(fg_t * 255.0f);
    out_cell->r = (uint8_t)roundf(lerpf((float)cfg->bg[0], (float)cfg->fg[0], fg_t));
    out_cell->g = (uint8_t)roundf(lerpf((float)cfg->bg[1], (float)cfg->fg[1], fg_t));
    out_cell->b = (uint8_t)roundf(lerpf((float)cfg->bg[2], (float)cfg->fg[2], fg_t));
}

typedef struct {
    const MaWorkField *wf;
    const MaFontAtlas *atlas;
    const MaConfig *cfg;
    MaVideoState *vs;
    int cols;
    int rows;
    const int *calm_idx;
    int n_calm;
    float black_gate;
    float thr_mean;
    float thr_max;
    float thr_edge;
    float thr_mot;
    uint64_t skipped[32];
} VideoMatchCtx;

static void video_match_row_worker(void *arg, int gy0, int gy1, int tid) {
    VideoMatchCtx *c = (VideoMatchCtx *)arg;
    const MaWorkField *wf = c->wf;
    const MaFontAtlas *atlas = c->atlas;
    const MaConfig *cfg = c->cfg;
    MaVideoState *vs = c->vs;
    int cols = c->cols;
    int cw = atlas->cell_w, ch = atlas->cell_h;
    int gw = wf->grid_w;
    size_t cell_px = (size_t)cw * (size_t)ch;
    bool has_prev = vs->has_prev_frame;
    bool check_reuse = has_prev && (cfg->temporal_stability > 0.02f);
    bool use_blk = check_reuse && vs->blk_cache_used && !vs->blk_tone_reset && vs->blk_prep_dirty && vs->row_dirty;
    int nbx = vs->blk_nbx;
    uint64_t loc_skip = 0;

    for (int gy = gy0; gy < gy1; gy++) {
        if (use_blk && !vs->row_dirty[gy]) {
            size_t row_cell = (size_t)gy * (size_t)cols;
            memcpy(&vs->cells[row_cell], &vs->prev_cells[row_cell], (size_t)cols * sizeof(MaGridCell));
            memset(&vs->cell_dirty[row_cell], 0, (size_t)cols);
            loc_skip += (uint64_t)cols;
            continue;
        }
        const uint8_t *bdirty = use_blk ? (vs->blk_prep_dirty + (size_t)gy * (size_t)nbx) : NULL;
        int py0 = gy * ch;
        for (int gx = 0; gx < cols; gx++) {
            size_t cell_idx = (size_t)gy * (size_t)cols + (size_t)gx;
            MaGridCell *out_cell = &vs->cells[cell_idx];
            int px0 = gx * cw;

            if (bdirty) {
                int bx0 = px0 >> 4;
                int bx1 = (px0 + cw - 1) >> 4;
                bool clean = true;
                for (int bx = bx0; bx <= bx1; bx++) {
                    if (bdirty[bx]) { clean = false; break; }
                }
                if (clean) {
                    *out_cell = vs->prev_cells[cell_idx];
                    vs->cell_dirty[cell_idx] = 0;
                    loc_skip++;
                    continue;
                }
            }

            if (check_reuse) {
                float max_mot = wf->cell_mot ? wf->cell_mot[cell_idx] : 0.0f;
                if (max_mot < c->thr_mot) {
                    float diff_ink = 0.0f, max_di = 0.0f;
                    for (int cy = 0; cy < ch; cy++) {
                        size_t row_off = (size_t)(py0 + cy) * (size_t)gw + (size_t)px0;
                        const float *wi = wf->ink + row_off;
                        const float *ci = vs->committed_ink + row_off;
                        for (int cx = 0; cx < cw; cx++) {
                            float di = fabsf(wi[cx] - ci[cx]);
                            diff_ink += di;
                            if (di > max_di) max_di = di;
                        }
                    }
                    float mean_di = diff_ink / (float)cell_px;
                    if (mean_di < c->thr_mean && max_di < c->thr_max) {
                        float diff_edge = 0.0f;
                        for (int cy = 0; cy < ch; cy++) {
                            size_t row_off = (size_t)(py0 + cy) * (size_t)gw + (size_t)px0;
                            const float *wg = wf->grad_mag + row_off;
                            const float *ce = vs->committed_edge + row_off;
                            for (int cx = 0; cx < cw; cx++) {
                                diff_edge += fabsf(wg[cx] - ce[cx]);
                            }
                        }
                        if ((diff_edge / (float)cell_px) < c->thr_edge) {
                            *out_cell = vs->prev_cells[cell_idx];
                            vs->cell_dirty[cell_idx] = 0;
                            loc_skip++;
                            continue;
                        }
                    }
                }
            }

            /* Commit updated cell features before matching */
            for (int cy = 0; cy < ch; cy++) {
                size_t row_off = (size_t)(py0 + cy) * (size_t)gw + (size_t)px0;
                memcpy(vs->committed_ink + row_off, wf->ink + row_off, (size_t)cw * sizeof(float));
                memcpy(vs->committed_edge + row_off, wf->grad_mag + row_off, (size_t)cw * sizeof(float));
            }

            CellFeat feat;
            extract_cell_features(wf, atlas, cfg, gx, gy, c->black_gate, &feat);
            match_one_cell(&feat, atlas, cfg, wf->resolved_mode, wf->light_theme,
                           gx, gy, feat.t_raw, c->black_gate, c->calm_idx, c->n_calm,
                           out_cell, NULL, NULL, NULL, NULL);

            if (!has_prev ||
                out_cell->glyph_idx != vs->prev_cells[cell_idx].glyph_idx ||
                out_cell->intensity != vs->prev_cells[cell_idx].intensity) {
                vs->cell_dirty[cell_idx] = 1;
            } else {
                vs->cell_dirty[cell_idx] = 0;
            }
            vs->prev_cells[cell_idx] = *out_cell;
        }
    }
    c->skipped[tid] += loc_skip;
}

typedef struct {
    const MaWorkField *wf;
    const MaFontAtlas *atlas;
    const MaConfig *cfg;
    CellFeat *feats;
    int cols;
    float black_gate;
} StillFeatCtx;

static void still_feat_worker(void *arg, int gy0, int gy1, int tid) {
    (void)tid;
    StillFeatCtx *c = (StillFeatCtx *)arg;
    for (int gy = gy0; gy < gy1; gy++) {
        for (int gx = 0; gx < c->cols; gx++) {
            extract_cell_features(c->wf, c->atlas, c->cfg, gx, gy, c->black_gate,
                                  &c->feats[(size_t)gy * (size_t)c->cols + (size_t)gx]);
        }
    }
}

MaError ma_match_grid_fast(const MaWorkField *wf, const MaFontAtlas *atlas,
                           const MaConfig *cfg, int cols, int rows,
                           int pad_x, int pad_y, int out_w, int out_h,
                           MaWorkerPool *pool, MaVideoState *vs, MaGrid *out) {
    if (!wf || !atlas || !cfg || !out || cols <= 0 || rows <= 0 ||
        atlas->count <= 0 || !atlas->zone_weights) {
        return MA_ERR_ARG;
    }
    memset(out, 0, sizeof(*out));
    init_pow_luts();

    int cw = atlas->cell_w;
    int ch = atlas->cell_h;
    int gw = wf->grid_w;
    int gh = wf->grid_h;
    if (gw < cols * cw || gh < rows * ch) return MA_ERR_ARG;

    MaRenderMode rmode = wf->resolved_mode;
    bool pure_binary = (rmode == MA_MODE_PURE);
    bool tonal_only  = (rmode == MA_MODE_TONAL);

    const MaGlyph *glyphs = atlas->glyphs;
    int ng = atlas->count;
    int calm_idx[256];
    int n_calm = !tonal_only ? build_calm_ramp(glyphs, ng, calm_idx, 256) : 0;
    float black_gate = pure_binary ? fmaxf(0.022f, cfg->black_floor * 0.30f) : fmaxf(0.012f, cfg->black_floor * 0.32f);

    if (vs) {
        float ts = clampf(cfg->temporal_stability, 0.0f, 1.0f);
        float thr_mean = lerpf(0.004f, 0.018f, ts);
        float thr_max  = lerpf(0.015f, 0.062f, ts);
        float thr_edge = lerpf(0.012f, 0.045f, ts);
        float thr_mot  = lerpf(0.060f, 0.180f, ts);
        if (ts > 0.05f) {
            if (rmode == MA_MODE_PURE) {
                /* Binary full-opacity transitions are visually harsher; add modest hysteresis */
                thr_mean *= 1.35f;
                thr_max  *= 1.25f;
                thr_edge *= 1.30f;
            } else if (rmode == MA_MODE_EDGE || rmode == MA_MODE_INK) {
                /* Stabilize threshold-gated DoG/ink contours against sub-threshold boiling */
                thr_mean *= 1.30f;
                thr_max  *= 1.25f;
                thr_edge *= 1.35f;
            }
        }
        VideoMatchCtx vctx = {
            .wf = wf, .atlas = atlas, .cfg = cfg, .vs = vs,
            .cols = cols, .rows = rows, .calm_idx = calm_idx, .n_calm = n_calm,
            .black_gate = black_gate,
            .thr_mean = thr_mean,
            .thr_max  = thr_max,
            .thr_edge = thr_edge,
            .thr_mot  = thr_mot,
            .skipped = {0}
        };
        ma_pool_run_steal(pool, rows, 2, video_match_row_worker, &vctx);
        int nt = ma_pool_threads(pool);
        for (int t = 0; t < nt; t++) vs->skipped_cells += vctx.skipped[t];
        vs->total_cells_seen += (uint64_t)cols * (uint64_t)rows;

        out->cols = cols;
        out->rows = rows;
        out->cell_w = cw;
        out->cell_h = ch;
        out->pad_x = pad_x;
        out->pad_y = pad_y;
        out->out_w = out_w;
        out->out_h = out_h;
        memcpy(out->bg, cfg->bg, 3);
        out->cells = vs->cells;
        return MA_OK;
    }

    size_t n_cells = (size_t)cols * (size_t)rows;
    MaGridCell *cells = calloc(n_cells, sizeof(MaGridCell));
    CellFeat *feats = calloc(n_cells, sizeof(CellFeat));
    float *err_curr = calloc((size_t)cols, sizeof(float));
    float *err_next = calloc((size_t)cols, sizeof(float));
    if (!cells || !feats || !err_curr || !err_next) {
        free(cells); free(feats); free(err_curr); free(err_next);
        return MA_ERR_MEM;
    }

    StillFeatCtx sctx = { .wf = wf, .atlas = atlas, .cfg = cfg, .feats = feats, .cols = cols, .black_gate = black_gate };
    ma_pool_run(pool, rows, still_feat_worker, &sctx);

    for (int gy = 0; gy < rows; gy++) {
        memset(err_next, 0, (size_t)cols * sizeof(float));
        bool rev = (gy & 1) != 0;
        int start = rev ? (cols - 1) : 0;
        int end = rev ? -1 : cols;
        int dir = rev ? -1 : 1;

        for (int gx = start; gx != end; gx += dir) {
            const CellFeat *f = &feats[(size_t)gy * cols + gx];
            MaGridCell *out_cell = &cells[(size_t)gy * cols + gx];

            float t_cell = clampf(f->t_raw + err_curr[gx], 0.0f, 1.0f);
            float achieved = 0.0f, edge_gate = 0.0f, smooth_dither = 0.0f;
            bool structured = false;
            match_one_cell(f, atlas, cfg, rmode, wf->light_theme,
                           gx, gy, t_cell, black_gate, calm_idx, n_calm,
                           out_cell, &achieved, &edge_gate, &structured, &smooth_dither);

            if (f->t_raw >= black_gate && out_cell->intensity > 0) {
                float eff_dither = (pure_binary && !structured)
                    ? smooth_dither
                    : (!structured ? clampf(cfg->dither * 1.35f, 0.0f, 0.75f) : clampf(cfg->dither, 0.0f, 1.0f));
                float edge_att = (!structured) ? 1.0f : (1.0f - 0.68f * edge_gate);
                float q_err = clampf(t_cell - achieved, -0.32f, 0.32f) * eff_dither * edge_att;
                if (fabsf(q_err) > 1e-4f) {
                    const int n_dx[4] = { dir, -dir, 0, dir };
                    const int n_dy[4] = { 0, 1, 1, 1 };
                    const float n_w[4] = { 7.0f / 16.0f, 3.0f / 16.0f, 5.0f / 16.0f, 1.0f / 16.0f };
                    float jump_den = (!structured) ? 0.24f : 0.14f;
                    for (int k = 0; k < 4; k++) {
                        int nx = gx + n_dx[k];
                        int ny = gy + n_dy[k];
                        if (nx < 0 || nx >= cols || ny < 0 || ny >= rows) continue;
                        const CellFeat *nf = &feats[(size_t)ny * cols + nx];
                        if (nf->t_raw < black_gate) continue;
                        float dw = clampf(1.0f - fabsf(nf->t_raw - f->t_raw) / jump_den, 0.0f, 1.0f);
                        if (dw <= 1e-4f) continue;
                        if (ny == gy) err_curr[nx] += q_err * n_w[k] * dw;
                        else err_next[nx] += q_err * n_w[k] * dw;
                    }
                }
            }
        }

        float *tmp = err_curr;
        err_curr = err_next;
        err_next = tmp;
    }

    free(feats);
    free(err_curr);
    free(err_next);

    out->cols = cols;
    out->rows = rows;
    out->cell_w = cw;
    out->cell_h = ch;
    out->pad_x = pad_x;
    out->pad_y = pad_y;
    out->out_w = out_w;
    out->out_h = out_h;
    memcpy(out->bg, cfg->bg, 3);
    out->cells = cells;
    return MA_OK;
}

MaError ma_match_grid(const MaWorkField *wf, const MaFontAtlas *atlas,
                      const MaConfig *cfg, int cols, int rows,
                      int pad_x, int pad_y, int out_w, int out_h,
                      MaGrid *out) {
    return ma_match_grid_fast(wf, atlas, cfg, cols, rows, pad_x, pad_y, out_w, out_h, NULL, NULL, out);
}

void ma_grid_free(MaGrid *grid) {
    if (!grid) return;
    free(grid->cells);
    memset(grid, 0, sizeof(*grid));
}

/* Fast separable 9-tap Gaussian-like blur for optional phosphor bloom */
static void bloom_blur(float *buf, float *tmp, int w, int h) {
    static const float K[5] = { 0.227027f, 0.194594f, 0.121622f, 0.054054f, 0.016216f };
    for (int pass = 0; pass < 2; pass++) {
        for (int y = 0; y < h; y++) {
            const float *s = buf + (size_t)y * w * 3;
            float *d = tmp + (size_t)y * w * 3;
            for (int x = 0; x < w; x++) {
                float r = s[x * 3 + 0] * K[0];
                float g = s[x * 3 + 1] * K[0];
                float b = s[x * 3 + 2] * K[0];
                for (int k = 1; k <= 4; k++) {
                    int xl = (x - k >= 0) ? (x - k) : 0;
                    int xr = (x + k < w) ? (x + k) : (w - 1);
                    r += (s[xl * 3 + 0] + s[xr * 3 + 0]) * K[k];
                    g += (s[xl * 3 + 1] + s[xr * 3 + 1]) * K[k];
                    b += (s[xl * 3 + 2] + s[xr * 3 + 2]) * K[k];
                }
                d[x * 3 + 0] = r; d[x * 3 + 1] = g; d[x * 3 + 2] = b;
            }
        }
        for (int y = 0; y < h; y++) {
            float *d = buf + (size_t)y * w * 3;
            for (int x = 0; x < w; x++) {
                const float *s0 = tmp + ((size_t)y * w + x) * 3;
                float r = s0[0] * K[0], g = s0[1] * K[0], b = s0[2] * K[0];
                for (int k = 1; k <= 4; k++) {
                    int yt = (y - k >= 0) ? (y - k) : 0;
                    int yb = (y + k < h) ? (y + k) : (h - 1);
                    const float *st = tmp + ((size_t)yt * w + x) * 3;
                    const float *sb = tmp + ((size_t)yb * w + x) * 3;
                    r += (st[0] + sb[0]) * K[k];
                    g += (st[1] + sb[1]) * K[k];
                    b += (st[2] + sb[2]) * K[k];
                }
                d[x * 3 + 0] = r; d[x * 3 + 1] = g; d[x * 3 + 2] = b;
            }
        }
    }
}

typedef struct {
    const MaGrid *grid;
    const MaFontAtlas *atlas;
    MaVideoState *vs;
} VideoBlitCtx;

static void video_blit_row_worker(void *arg, int gy0, int gy1, int tid) {
    (void)tid;
    const VideoBlitCtx *c = (const VideoBlitCtx *)arg;
    const MaGrid *grid = c->grid;
    const MaFontAtlas *atlas = c->atlas;
    MaVideoState *vs = c->vs;
    int W = grid->out_w, H = grid->out_h;
    int cw = grid->cell_w, ch = grid->cell_h;
    int cols = grid->cols;
    bool is_gray = vs->out_is_gray;
    bool full_redraw = !vs->has_prev_frame;

    for (int gy = gy0; gy < gy1; gy++) {
        int y0 = grid->pad_y + gy * ch;
        for (int gx = 0; gx < cols; gx++) {
            size_t cell_idx = (size_t)gy * (size_t)cols + (size_t)gx;
            if (!full_redraw && !vs->cell_dirty[cell_idx]) continue;

            const MaGridCell *cell = &grid->cells[cell_idx];
            int x0 = grid->pad_x + gx * cw;
            bool is_space = (cell->codepoint == ' ' || cell->intensity == 0);
            const uint8_t *bmp = (!is_space) ? atlas->glyphs[cell->glyph_idx].bitmap : NULL;
            if (!bmp) is_space = true;

            if (is_gray) {
                uint8_t bg_g = vs->rcache.bg[0];
                const uint8_t *gl = vs->rcache.gray[cell->intensity];
                for (int cy = 0; cy < ch; cy++) {
                    int py = y0 + cy;
                    if (py < 0 || py >= H) continue;
                    uint8_t *dst = vs->clean_buf + (size_t)py * (size_t)W + (size_t)x0;
                    if (is_space) {
                        int max_cx = (x0 + cw <= W) ? cw : (W - x0);
                        if (max_cx > 0) memset(dst, bg_g, (size_t)max_cx);
                    } else {
                        const uint8_t *brow = bmp + (size_t)cy * (size_t)cw;
                        int max_cx = (x0 + cw <= W) ? cw : (W - x0);
                        for (int cx = 0; cx < max_cx; cx++) {
                            dst[cx] = gl[brow[cx]];
                        }
                    }
                }
            } else {
                const uint8_t *bg = vs->rcache.bg;
                for (int cy = 0; cy < ch; cy++) {
                    int py = y0 + cy;
                    if (py < 0 || py >= H) continue;
                    uint8_t *dst = vs->clean_buf + ((size_t)py * (size_t)W + (size_t)x0) * 3;
                    int max_cx = (x0 + cw <= W) ? cw : (W - x0);
                    if (is_space) {
                        for (int cx = 0; cx < max_cx; cx++) {
                            dst[cx * 3 + 0] = bg[0];
                            dst[cx * 3 + 1] = bg[1];
                            dst[cx * 3 + 2] = bg[2];
                        }
                    } else {
                        const uint8_t *brow = bmp + (size_t)cy * (size_t)cw;
                        for (int cx = 0; cx < max_cx; cx++) {
                            const uint8_t *rgb = vs->rcache.srgb[cell->intensity][brow[cx]];
                            dst[cx * 3 + 0] = rgb[0];
                            dst[cx * 3 + 1] = rgb[1];
                            dst[cx * 3 + 2] = rgb[2];
                        }
                    }
                }
            }
        }
    }
}

MaError ma_video_state_init(MaVideoState *vs, const MaConfig *cfg, const MaFontAtlas *atlas,
                            int cols, int rows, int pad_x, int pad_y, int out_w, int out_h,
                            int nthreads) {
    if (!vs || !cfg || !atlas || cols <= 0 || rows <= 0 || out_w <= 0 || out_h <= 0) {
        return MA_ERR_ARG;
    }
    memset(vs, 0, sizeof(*vs));
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 32) nthreads = 32;

    int gw = cols * atlas->cell_w;
    int gh = rows * atlas->cell_h;
    size_t n = (size_t)gw * (size_t)gh;
    size_t nc = (size_t)cols * (size_t)rows;
    size_t npx = (size_t)out_w * (size_t)out_h;

    vs->grid_w = gw; vs->grid_h = gh;
    vs->cols = cols; vs->rows = rows;
    vs->out_w = out_w; vs->out_h = out_h;
    vs->pad_x = pad_x; vs->pad_y = pad_y;
    vs->cell_w = atlas->cell_w; vs->cell_h = atlas->cell_h;

    ma_render_cache_init(&vs->rcache, cfg);
    vs->out_is_gray = vs->rcache.is_gray;
    size_t ch = vs->out_is_gray ? 1 : 3;

    vs->lum = calloc(n, sizeof(float));
    vs->alpha = calloc(n, sizeof(float));
    vs->ink = calloc(n, sizeof(float));
    vs->grad_mag = calloc(n, sizeof(float));
    vs->cell_mot = calloc(nc, sizeof(float));
    vs->prev_lum = calloc(n, sizeof(float));
    vs->committed_ink = calloc(n, sizeof(float));
    vs->committed_edge = calloc(n, sizeof(float));
    vs->work_a = calloc(n, sizeof(float));
    vs->work_b = calloc(n, sizeof(float));
    vs->work_c = calloc(n, sizeof(float));
    vs->blur_scratch_threads = nthreads;
    vs->blur_scratch = malloc((size_t)nthreads * 7 * (size_t)gw * sizeof(float));

    vs->clahe_tx0 = malloc((size_t)gw * sizeof(int));
    vs->clahe_tx1 = malloc((size_t)gw * sizeof(int));
    vs->clahe_wx  = malloc((size_t)gw * sizeof(float));
    vs->scratch_hist  = calloc(1, 49152);
    vs->scratch_clahe = calloc(1, 32768);
    vs->scratch_tone  = calloc(1, 8192);

    vs->cells = calloc(nc, sizeof(MaGridCell));
    vs->prev_cells = calloc(nc, sizeof(MaGridCell));
    vs->cell_dirty = calloc(nc, sizeof(uint8_t));

    vs->blk_nbx = (gw + 15) >> 4;
    vs->blk_nby = rows;
    size_t nblks = (size_t)vs->blk_nbx * (size_t)vs->blk_nby;
    vs->blk_raw_dirty = malloc(nblks);
    vs->blk_prep_dirty = malloc(nblks);
    vs->blk_had_mot = calloc(nblks, 1);
    vs->row_dirty = malloc((size_t)vs->blk_nby);

    vs->clean_buf = malloc(npx * ch);
    bool need_fx = (cfg->bloom > 0.005f || cfg->vignette > 0.005f || cfg->grain > 0.005f);
    vs->out_buf = need_fx ? malloc(npx * ch) : vs->clean_buf;

    if (!vs->lum || !vs->alpha || !vs->ink || !vs->grad_mag ||
        !vs->cell_mot || !vs->prev_lum || !vs->blur_scratch ||
        !vs->committed_ink || !vs->committed_edge || !vs->work_a || !vs->work_b ||
        !vs->work_c || !vs->clahe_tx0 || !vs->clahe_tx1 || !vs->clahe_wx ||
        !vs->scratch_hist || !vs->scratch_clahe || !vs->scratch_tone ||
        !vs->cells || !vs->prev_cells || !vs->cell_dirty ||
        !vs->blk_raw_dirty || !vs->blk_prep_dirty || !vs->blk_had_mot || !vs->row_dirty ||
        !vs->clean_buf || !vs->out_buf) {
        ma_video_state_free(vs);
        return MA_ERR_MEM;
    }
    return MA_OK;
}

void ma_video_state_free(MaVideoState *vs) {
    if (!vs) return;
    free(vs->lum); free(vs->alpha); free(vs->ink);
    free(vs->grad_mag); free(vs->jxx); free(vs->jxy); free(vs->jyy);
    free(vs->motion); free(vs->cell_mot); free(vs->prev_lum); free(vs->blur_scratch);
    free(vs->committed_ink); free(vs->committed_edge);
    free(vs->work_a); free(vs->work_b); free(vs->work_c);
    free(vs->clahe_tx0); free(vs->clahe_tx1); free(vs->clahe_wx);
    free(vs->scratch_hist); free(vs->scratch_clahe); free(vs->scratch_tone);
    free(vs->cells); free(vs->prev_cells); free(vs->cell_dirty);
    free(vs->committed_yuv);
    free(vs->blk_raw_dirty); free(vs->blk_prep_dirty); free(vs->blk_had_mot); free(vs->row_dirty);
    free(vs->edge_tmp);
    if (vs->out_buf && vs->out_buf != vs->clean_buf) free(vs->out_buf);
    free(vs->clean_buf);
    memset(vs, 0, sizeof(*vs));
}

MaError ma_render_video_frame(const MaGrid *grid, const MaFontAtlas *atlas,
                              const MaConfig *cfg, MaWorkerPool *pool, MaVideoState *vs) {
    if (!grid || !atlas || !cfg || !vs || !grid->cells) return MA_ERR_ARG;

    int W = grid->out_w, H = grid->out_h;
    size_t npx = (size_t)W * (size_t)H;

    if (!vs->has_prev_frame) {
        if (vs->out_is_gray) {
            memset(vs->clean_buf, vs->rcache.bg[0], npx);
        } else {
            for (size_t i = 0; i < npx; i++) {
                vs->clean_buf[i * 3 + 0] = vs->rcache.bg[0];
                vs->clean_buf[i * 3 + 1] = vs->rcache.bg[1];
                vs->clean_buf[i * 3 + 2] = vs->rcache.bg[2];
            }
        }
    }

    VideoBlitCtx ctx = { .grid = grid, .atlas = atlas, .vs = vs };
    ma_pool_run(pool, grid->rows, video_blit_row_worker, &ctx);

    if (vs->out_buf != vs->clean_buf) {
        size_t ch = vs->out_is_gray ? 1 : 3;
        memcpy(vs->out_buf, vs->clean_buf, npx * ch);
        if (!vs->out_is_gray && cfg->vignette > 0.005f) {
            float half_w = 0.5f * W, half_h = 0.5f * H;
            float vig = clampf(cfg->vignette, 0.0f, 1.0f);
            for (int y = 0; y < H; y++) {
                float dy = ((float)y + 0.5f - half_h) / half_h;
                for (int x = 0; x < W; x++) {
                    float dx = ((float)x + 0.5f - half_w) / half_w;
                    float r2 = (dx * dx + dy * dy) * 0.5f;
                    float fade = clampf(1.0f - vig * 0.55f * powf(r2, 1.3f), 0.25f, 1.0f);
                    size_t idx = ((size_t)y * (size_t)W + (size_t)x) * 3;
                    for (int c = 0; c < 3; c++) {
                        vs->out_buf[idx + c] = (uint8_t)roundf(lerpf((float)vs->rcache.bg[c], (float)vs->out_buf[idx + c], fade));
                    }
                }
            }
        }
        if (cfg->grain > 0.005f) {
            uint32_t rng = 0x19582026u ^ (uint32_t)(vs->total_cells_seen & 0xFFFFFFFFu);
            int amp = (int)roundf(clampf(cfg->grain, 0.0f, 1.0f) * 20.0f);
            if (amp > 0) {
                for (size_t i = 0; i < npx * ch; i++) {
                    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                    int delta = (int)(rng % (uint32_t)(2 * amp + 1)) - amp;
                    int v = (int)vs->out_buf[i] + delta;
                    vs->out_buf[i] = (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
                }
            }
        }
    }

    vs->has_prev_frame = true;
    return MA_OK;
}

MaError ma_render_image(const MaGrid *grid, const MaFontAtlas *atlas,
                        const MaConfig *cfg, MaImage *out) {
    if (!grid || !atlas || !cfg || !out || !grid->cells) return MA_ERR_ARG;
    memset(out, 0, sizeof(*out));
    init_pow_luts();

    int W = grid->out_w;
    int H = grid->out_h;
    size_t npx = (size_t)W * (size_t)H;
    uint8_t *rgba = malloc(npx * 4);
    if (!rgba) return MA_ERR_MEM;

    bool need_lin_canvas = (cfg->bloom > 0.005f || cfg->vignette > 0.005f);
    if (!need_lin_canvas) {
        MaRenderCache *rc = malloc(sizeof(*rc));
        if (!rc) { free(rgba); return MA_ERR_MEM; }
        ma_render_cache_init(rc, cfg);
        for (size_t i = 0; i < npx; i++) {
            rgba[i * 4 + 0] = grid->bg[0];
            rgba[i * 4 + 1] = grid->bg[1];
            rgba[i * 4 + 2] = grid->bg[2];
            rgba[i * 4 + 3] = 255;
        }
        int cw = grid->cell_w, ch = grid->cell_h;
        for (int gy = 0; gy < grid->rows; gy++) {
            int y0 = grid->pad_y + gy * ch;
            for (int gx = 0; gx < grid->cols; gx++) {
                const MaGridCell *cell = &grid->cells[(size_t)gy * grid->cols + gx];
                if (cell->codepoint == ' ' || cell->intensity == 0) continue;
                const uint8_t *bmp = atlas->glyphs[cell->glyph_idx].bitmap;
                if (!bmp) continue;
                int x0 = grid->pad_x + gx * cw;
                for (int cy = 0; cy < ch; cy++) {
                    int py = y0 + cy;
                    if (py < 0 || py >= H) continue;
                    const uint8_t *brow = bmp + (size_t)cy * cw;
                    uint8_t *dst = rgba + ((size_t)py * W + x0) * 4;
                    for (int cx = 0; cx < cw; cx++) {
                        int px = x0 + cx;
                        if (px < 0 || px >= W) continue;
                        uint8_t a = brow[cx];
                        if (a == 0) continue;
                        const uint8_t *rgb = rc->srgb[cell->intensity][a];
                        dst[cx * 4 + 0] = rgb[0];
                        dst[cx * 4 + 1] = rgb[1];
                        dst[cx * 4 + 2] = rgb[2];
                    }
                }
            }
        }
        free(rc);
    } else {
        float s2l[256];
        for (int i = 0; i < 256; i++) {
            float c = (float)i / 255.0f;
            s2l[i] = (c <= 0.04045f) ? (c / 12.92f) : powf((c + 0.055f) / 1.055f, 2.4f);
        }
        uint8_t l2s[4096];
        for (int i = 0; i < 4096; i++) {
            float l = (float)i / 4095.0f;
            float s = (l <= 0.0031308f) ? (12.92f * l) : (1.055f * powf(l, 1.0f / 2.4f) - 0.055f);
            int v = (int)(clampf(s, 0.0f, 1.0f) * 255.0f + 0.5f);
            l2s[i] = (uint8_t)v;
        }

        float bg_lr = s2l[grid->bg[0]], bg_lg = s2l[grid->bg[1]], bg_lb = s2l[grid->bg[2]];
        float *lin_buf = malloc(npx * 3 * sizeof(float));
        if (!lin_buf) { free(rgba); return MA_ERR_MEM; }
        for (size_t i = 0; i < npx; i++) {
            lin_buf[i * 3 + 0] = bg_lr;
            lin_buf[i * 3 + 1] = bg_lg;
            lin_buf[i * 3 + 2] = bg_lb;
        }

        int cw = grid->cell_w, ch = grid->cell_h;
        for (int gy = 0; gy < grid->rows; gy++) {
            int y0 = grid->pad_y + gy * ch;
            for (int gx = 0; gx < grid->cols; gx++) {
                const MaGridCell *cell = &grid->cells[(size_t)gy * grid->cols + gx];
                if (cell->codepoint == ' ' || cell->intensity == 0) continue;
                const uint8_t *bmp = atlas->glyphs[cell->glyph_idx].bitmap;
                if (!bmp) continue;
                int x0 = grid->pad_x + gx * cw;
                float fg_lr = s2l[cell->r], fg_lg = s2l[cell->g], fg_lb = s2l[cell->b];
                for (int cy = 0; cy < ch; cy++) {
                    int py = y0 + cy;
                    if (py < 0 || py >= H) continue;
                    const uint8_t *brow = bmp + (size_t)cy * cw;
                    float *dst = lin_buf + ((size_t)py * W + x0) * 3;
                    for (int cx = 0; cx < cw; cx++) {
                        int px = x0 + cx;
                        if (px < 0 || px >= W) continue;
                        uint8_t a = brow[cx];
                        if (a == 0) continue;
                        float af = (float)a / 255.0f;
                        dst[cx * 3 + 0] = lerpf(bg_lr, fg_lr, af);
                        dst[cx * 3 + 1] = lerpf(bg_lg, fg_lg, af);
                        dst[cx * 3 + 2] = lerpf(bg_lb, fg_lb, af);
                    }
                }
            }
        }

        if (cfg->bloom > 0.005f) {
            float *glow = malloc(npx * 3 * sizeof(float));
            float *tmp = malloc(npx * 3 * sizeof(float));
            if (glow && tmp) {
                for (size_t i = 0; i < npx; i++) {
                    glow[i * 3 + 0] = fmaxf(0.0f, lin_buf[i * 3 + 0] - bg_lr);
                    glow[i * 3 + 1] = fmaxf(0.0f, lin_buf[i * 3 + 1] - bg_lg);
                    glow[i * 3 + 2] = fmaxf(0.0f, lin_buf[i * 3 + 2] - bg_lb);
                }
                bloom_blur(glow, tmp, W, H);
                float amt = cfg->bloom * 0.70f;
                for (size_t i = 0; i < npx * 3; i++) {
                    lin_buf[i] = clampf(lin_buf[i] + glow[i] * amt, 0.0f, 1.0f);
                }
            }
            free(glow);
            free(tmp);
        }

        if (cfg->vignette > 0.005f) {
            float half_w = 0.5f * W, half_h = 0.5f * H;
            float vig = clampf(cfg->vignette, 0.0f, 1.0f);
            for (int y = 0; y < H; y++) {
                float dy = ((float)y + 0.5f - half_h) / half_h;
                for (int x = 0; x < W; x++) {
                    float dx = ((float)x + 0.5f - half_w) / half_w;
                    float r2 = (dx * dx + dy * dy) * 0.5f;
                    float fade = clampf(1.0f - vig * 0.55f * powf(r2, 1.3f), 0.25f, 1.0f);
                    size_t idx = ((size_t)y * W + x) * 3;
                    lin_buf[idx + 0] = lerpf(bg_lr, lin_buf[idx + 0], fade);
                    lin_buf[idx + 1] = lerpf(bg_lg, lin_buf[idx + 1], fade);
                    lin_buf[idx + 2] = lerpf(bg_lb, lin_buf[idx + 2], fade);
                }
            }
        }

        for (size_t i = 0; i < npx; i++) {
            rgba[i * 4 + 0] = l2s[(int)(clampf(lin_buf[i * 3 + 0], 0.0f, 1.0f) * 4095.0f)];
            rgba[i * 4 + 1] = l2s[(int)(clampf(lin_buf[i * 3 + 1], 0.0f, 1.0f) * 4095.0f)];
            rgba[i * 4 + 2] = l2s[(int)(clampf(lin_buf[i * 3 + 2], 0.0f, 1.0f) * 4095.0f)];
            rgba[i * 4 + 3] = 255;
        }
        free(lin_buf);
    }

    if (cfg->grain > 0.005f) {
        uint32_t rng = 0x19582026u;
        int amp = (int)roundf(clampf(cfg->grain, 0.0f, 1.0f) * 20.0f);
        if (amp > 0) {
            for (size_t i = 0; i < npx; i++) {
                rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                int delta = (int)(rng % (uint32_t)(2 * amp + 1)) - amp;
                for (int c = 0; c < 3; c++) {
                    int v = (int)rgba[i * 4 + c] + delta;
                    rgba[i * 4 + c] = (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
                }
            }
        }
    }

    out->width = W;
    out->height = H;
    out->rgba = rgba;
    return MA_OK;
}

MaError ma_export_text(const char *path, const MaGrid *grid) {
    if (!path || !grid || !grid->cells) return MA_ERR_ARG;
    FILE *fp = (strcmp(path, "-") == 0) ? stdout : fopen(path, "wb");
    if (!fp) return MA_ERR_IO;

    char utf8[5];
    for (int gy = 0; gy < grid->rows; gy++) {
        for (int gx = 0; gx < grid->cols; gx++) {
            uint32_t cp = grid->cells[(size_t)gy * grid->cols + gx].codepoint;
            size_t len = encode_utf8(cp, utf8);
            fwrite(utf8, 1, len, fp);
        }
        fputc('\n', fp);
    }
    if (fp != stdout) fclose(fp);
    return MA_OK;
}

MaError ma_export_ansi(const char *path, const MaGrid *grid, bool to_stdout) {
    if (!grid || !grid->cells) return MA_ERR_ARG;
    FILE *fp = to_stdout ? stdout : fopen(path, "wb");
    if (!fp) return MA_ERR_IO;

    char utf8[5];
    for (int gy = 0; gy < grid->rows; gy++) {
        fprintf(fp, "\x1b[48;2;%u;%u;%um", grid->bg[0], grid->bg[1], grid->bg[2]);
        int last_r = -1, last_g = -1, last_b = -1;
        for (int gx = 0; gx < grid->cols; gx++) {
            const MaGridCell *c = &grid->cells[(size_t)gy * grid->cols + gx];
            if (c->codepoint != ' ' && (c->r != last_r || c->g != last_g || c->b != last_b)) {
                fprintf(fp, "\x1b[38;2;%u;%u;%um", c->r, c->g, c->b);
                last_r = c->r; last_g = c->g; last_b = c->b;
            }
            size_t len = encode_utf8(c->codepoint, utf8);
            fwrite(utf8, 1, len, fp);
        }
        fputs("\x1b[0m\n", fp);
    }
    if (!to_stdout && fp != stdout) fclose(fp);
    return MA_OK;
}

MaError ma_export_svg(const char *path, const MaGrid *grid, const MaFontAtlas *atlas) {
    if (!path || !grid || !atlas || !grid->cells) return MA_ERR_ARG;
    FILE *fp = fopen(path, "wb");
    if (!fp) return MA_ERR_IO;

    fprintf(fp,
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"%d\" height=\"%d\" viewBox=\"0 0 %d %d\">\n"
        "  <rect width=\"100%%\" height=\"100%%\" fill=\"#%02x%02x%02x\"/>\n"
        "  <g font-family=\"'%s', monospace\" font-size=\"%dpx\" xml:space=\"preserve\">\n",
        grid->out_w, grid->out_h, grid->out_w, grid->out_h,
        grid->bg[0], grid->bg[1], grid->bg[2],
        atlas->family_name[0] ? atlas->family_name : "monospace",
        atlas->px_size);

    char utf8[5];
    for (int gy = 0; gy < grid->rows; gy++) {
        int py = grid->pad_y + gy * grid->cell_h + atlas->baseline;
        int run_start = -1;
        uint8_t rr = 0, rg = 0, rb = 0;

        for (int gx = 0; gx <= grid->cols; gx++) {
            bool is_end = (gx == grid->cols);
            const MaGridCell *c = is_end ? NULL : &grid->cells[(size_t)gy * grid->cols + gx];
            bool visible = c && (c->codepoint != ' ') && (c->intensity > 0);
            bool same = (run_start >= 0 && visible && c->r == rr && c->g == rg && c->b == rb);

            if (run_start >= 0 && (!visible || !same)) {
                int px = grid->pad_x + run_start * grid->cell_w;
                fprintf(fp, "    <text x=\"%d\" y=\"%d\" fill=\"#%02x%02x%02x\">",
                        px, py, rr, rg, rb);
                for (int rx = run_start; rx < gx; rx++) {
                    uint32_t cp = grid->cells[(size_t)gy * grid->cols + rx].codepoint;
                    if (cp == '<') fputs("&lt;", fp);
                    else if (cp == '>') fputs("&gt;", fp);
                    else if (cp == '&') fputs("&amp;", fp);
                    else {
                        size_t len = encode_utf8(cp, utf8);
                        fwrite(utf8, 1, len, fp);
                    }
                }
                fputs("</text>\n", fp);
                run_start = -1;
            }
            if (visible && run_start < 0) {
                run_start = gx;
                rr = c->r; rg = c->g; rb = c->b;
            }
        }
    }

    fputs("  </g>\n</svg>\n", fp);
    fclose(fp);
    return MA_OK;
}

static void resolve_focus(const MaConfig *cfg, float *fx, float *fy) {
    *fx = 0.5f;
    *fy = 0.5f;
    switch (cfg->gravity) {
    case MA_GRAVITY_TOP:    *fy = 0.0f; break;
    case MA_GRAVITY_BOTTOM: *fy = 1.0f; break;
    case MA_GRAVITY_LEFT:   *fx = 0.0f; break;
    case MA_GRAVITY_RIGHT:  *fx = 1.0f; break;
    default: break;
    }
    if (cfg->focus_x >= 0.0f && cfg->focus_x <= 1.0f) *fx = cfg->focus_x;
    if (cfg->focus_y >= 0.0f && cfg->focus_y <= 1.0f) *fy = cfg->focus_y;
}

MaError ma_process_file(const char *in_path, const char *out_path,
                        const MaConfig *cfg, MaStats *stats) {
    if (!in_path || !out_path || !cfg) return MA_ERR_ARG;

    double t_start = ma_now_ms();
    MaError err = MA_OK;

    int out_w = cfg->width;
    int out_h = cfg->height;
    if (out_w <= 0 || out_h <= 0) {
        int dw = 1920, dh = 1080;
        ma_detect_screen_size(&dw, &dh);
        if (out_w <= 0) out_w = dw;
        if (out_h <= 0) out_h = dh;
    }

    int charset_cnt = 0;
    uint32_t *cps = ma_build_charset(cfg->charset, cfg->custom_chars, &charset_cnt);
    if (!cps) return MA_ERR_MEM;

    /* Determine font pixel size (either explicit font_size or derived from cols) */
    int px_size = (cfg->font_size > 0) ? cfg->font_size : 14;
    MaFontAtlas atlas = {0};

    if (cfg->cols > 0) {
        MaFontAtlas probe = {0};
        err = ma_font_build_atlas(cfg, 20, cps, charset_cnt, &probe);
        if (err != MA_OK) { free(cps); return err; }
        double cw_ratio = (double)probe.cell_w / 20.0;
        ma_font_atlas_free(&probe);
        double target_cw = (double)out_w / (double)cfg->cols;
        px_size = (int)round(target_cw / cw_ratio);
        if (px_size < 5) px_size = 5;
        if (px_size > 96) px_size = 96;
    }

    err = ma_font_build_atlas(cfg, px_size, cps, charset_cnt, &atlas);
    free(cps);
    if (err != MA_OK) return err;

    int cols = out_w / atlas.cell_w;
    int rows = out_h / atlas.cell_h;
    if (cols < 4 || rows < 4) {
        ma_font_atlas_free(&atlas);
        return MA_ERR_ARG;
    }
    int grid_w = cols * atlas.cell_w;
    int grid_h = rows * atlas.cell_h;
    int pad_x = (out_w - grid_w) / 2;
    int pad_y = (out_h - grid_h) / 2;

    double t0 = ma_now_ms();
    MaImage src = {0};
    err = ma_image_load(in_path, grid_w, grid_h, &src);
    double t1 = ma_now_ms();
    if (err != MA_OK) {
        ma_font_atlas_free(&atlas);
        return err;
    }

    float fx = 0.5f, fy = 0.5f;
    resolve_focus(cfg, &fx, &fy);

    MaWorkerPool *pool = ma_pool_create(cfg->threads);

    MaWorkField wf = {0};
    err = ma_preprocess_work(&src, cfg, grid_w, grid_h, fx, fy, pool, NULL, &wf);
    double t2 = ma_now_ms();
    int src_w = src.width, src_h = src.height;
    ma_image_free(&src);
    if (err != MA_OK) {
        ma_pool_destroy(pool);
        ma_font_atlas_free(&atlas);
        return err;
    }

    MaGrid grid = {0};
    err = ma_match_grid_fast(&wf, &atlas, cfg, cols, rows, pad_x, pad_y, out_w, out_h, pool, NULL, &grid);
    double t3 = ma_now_ms();
    MaRenderMode rmode = wf.resolved_mode;
    ma_work_field_free(&wf);
    ma_pool_destroy(pool);
    if (err != MA_OK) {
        ma_font_atlas_free(&atlas);
        return err;
    }

    if (cfg->preview_ansi) {
        ma_export_ansi(NULL, &grid, true);
    }

    MaOutputFormat fmt = cfg->out_format;
    if (fmt == MA_OUT_AUTO) fmt = ma_infer_format(out_path);

    double t4 = t3, t5 = t3;
    if (fmt == MA_OUT_TXT) {
        err = ma_export_text(out_path, &grid);
        t5 = ma_now_ms();
    } else if (fmt == MA_OUT_ANSI) {
        err = ma_export_ansi(out_path, &grid, strcmp(out_path, "-") == 0);
        t5 = ma_now_ms();
    } else if (fmt == MA_OUT_SVG) {
        err = ma_export_svg(out_path, &grid, &atlas);
        t5 = ma_now_ms();
    } else {
        MaImage rendered = {0};
        err = ma_render_image(&grid, &atlas, cfg, &rendered);
        t4 = ma_now_ms();
        if (err == MA_OK) {
            if (fmt == MA_OUT_JPEG) err = ma_image_save_jpeg(out_path, &rendered, cfg->jpeg_quality);
            else if (fmt == MA_OUT_WEBP) err = ma_image_save_webp(out_path, &rendered);
            else if (fmt == MA_OUT_PPM) err = ma_image_save_ppm(out_path, &rendered);
            else err = ma_image_save_png(out_path, &rendered);
            ma_image_free(&rendered);
        }
        t5 = ma_now_ms();
    }

    if (stats) {
        stats->src_w = src_w;
        stats->src_h = src_h;
        stats->out_w = out_w;
        stats->out_h = out_h;
        stats->cols = cols;
        stats->rows = rows;
        stats->cell_w = atlas.cell_w;
        stats->cell_h = atlas.cell_h;
        stats->resolved_mode = rmode;
        stats->decode_ms = t1 - t0;
        stats->prep_ms = t2 - t1;
        stats->match_ms = t3 - t2;
        stats->render_ms = t4 - t3;
        stats->encode_ms = t5 - t4;
        stats->total_ms = t5 - t_start;
    }

    ma_grid_free(&grid);
    ma_font_atlas_free(&atlas);
    return err;
}
