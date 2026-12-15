#include "monoascii.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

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

MaError ma_match_grid(const MaWorkField *wf, const MaFontAtlas *atlas,
                      const MaConfig *cfg, int cols, int rows,
                      int pad_x, int pad_y, int out_w, int out_h,
                      MaGrid *out) {
    if (!wf || !atlas || !cfg || !out || cols <= 0 || rows <= 0 ||
        atlas->count <= 0 || !atlas->zone_weights) {
        return MA_ERR_ARG;
    }
    memset(out, 0, sizeof(*out));

    int cw = atlas->cell_w;
    int ch = atlas->cell_h;
    int gw = wf->grid_w;
    int gh = wf->grid_h;
    if (gw < cols * cw || gh < rows * ch) return MA_ERR_ARG;

    size_t n_cells = (size_t)cols * (size_t)rows;
    MaGridCell *cells = calloc(n_cells, sizeof(MaGridCell));
    CellFeat *feats = calloc(n_cells, sizeof(CellFeat));
    float *err_curr = calloc((size_t)cols, sizeof(float));
    float *err_next = calloc((size_t)cols, sizeof(float));
    if (!cells || !feats || !err_curr || !err_next) {
        free(cells); free(feats); free(err_curr); free(err_next);
        return MA_ERR_MEM;
    }

    size_t cell_px = (size_t)cw * (size_t)ch;
    const float *zw = atlas->zone_weights;
    const float PI = 3.14159265358979323846f;
    float ef = clampf(cfg->edge_focus, 0.0f, 1.0f);

    /* 1. Extract per-cell 12-zone shape vectors, Harri external directional contrast, and 16-bin HOG */
    for (int gy = 0; gy < rows; gy++) {
        int py0 = gy * ch;
        for (int gx = 0; gx < cols; gx++) {
            int px0 = gx * cw;
            CellFeat *f = &feats[(size_t)gy * cols + gx];

            double sum_ink = 0.0, sum_a = 0.0, sum_g = 0.0;
            double sum_xx = 0.0, sum_xy = 0.0, sum_yy = 0.0;
            float peak_g = 0.0f;
            double z_acc[12] = {0};
            float hog[16] = {0};

            for (int cy = 0; cy < ch; cy++) {
                int y = py0 + cy;
                int ym = (y > 0) ? y - 1 : 0;
                int yp = (y + 1 < gh) ? y + 1 : gh - 1;
                size_t row_off = (size_t)y * (size_t)gw + (size_t)px0;
                size_t z_row = (size_t)cy * (size_t)cw;
                int qy = (((float)cy + 0.5f) / (float)ch >= 0.5f) ? 1 : 0;

                for (int cx = 0; cx < cw; cx++) {
                    int x = px0 + cx;
                    size_t idx = row_off + (size_t)cx;
                    float v = wf->ink[idx];
                    float a = wf->alpha[idx];
                    float gm = wf->grad_mag[idx];

                    sum_ink += v;
                    sum_a += a;
                    sum_g += gm;
                    sum_xx += wf->jxx[idx];
                    sum_xy += wf->jxy[idx];
                    sum_yy += wf->jyy[idx];
                    if (gm > peak_g) peak_g = gm;

                    size_t zp = z_row + (size_t)cx;
                    for (int z = 0; z < 12; z++) {
                        z_acc[z] += (double)v * (double)zw[(size_t)z * cell_px + zp];
                    }

                    /* Local 2x2 x 4-orientation HOG on ink map for sub-cell curves & corners */
                    int xm = (x > 0) ? x - 1 : 0;
                    int xp = (x + 1 < gw) ? x + 1 : gw - 1;
                    float tl = wf->ink[(size_t)ym * gw + xm], tc = wf->ink[(size_t)ym * gw + x], tr = wf->ink[(size_t)ym * gw + xp];
                    float ml = wf->ink[(size_t)y  * gw + xm],                                       mr = wf->ink[(size_t)y  * gw + xp];
                    float bl = wf->ink[(size_t)yp * gw + xm], bc = wf->ink[(size_t)yp * gw + x], br = wf->ink[(size_t)yp * gw + xp];
                    float gx_i = (3.0f * (tr - tl) + 10.0f * (mr - ml) + 3.0f * (br - bl)) * (1.0f / 16.0f);
                    float gy_i = (3.0f * (bl - tl) + 10.0f * (bc - tc) + 3.0f * (br - tr)) * (1.0f / 16.0f);
                    float mag_i = hypotf(gx_i, gy_i);
                    if (mag_i > 1e-4f) {
                        int qx = (((float)cx + 0.5f) / (float)cw >= 0.5f) ? 1 : 0;
                        float ang = atan2f(gx_i, -gy_i);
                        if (ang < 0.0f) ang += PI;
                        if (ang >= PI) ang -= PI;
                        float bin_f = (ang / PI) * 4.0f;
                        int b0 = (int)floorf(bin_f) & 3;
                        int b1 = (b0 + 1) & 3;
                        float frac = bin_f - floorf(bin_f);
                        int qbase = (qy * 2 + qx) * 4;
                        hog[qbase + b0] += mag_i * (1.0f - frac);
                        hog[qbase + b1] += mag_i * frac;
                    }
                }
            }

            f->t_raw = clampf((float)(sum_ink / (double)cell_px), 0.0f, 1.0f);
            f->alpha = clampf((float)(sum_a / (double)cell_px), 0.0f, 1.0f);

            float hog_norm2 = 0.0f;
            for (int i = 0; i < 16; i++) hog_norm2 += hog[i] * hog[i];
            float hog_energy = sqrtf(hog_norm2) / fmaxf(1.0f, (float)cell_px * 0.15f);
            f->hog_gate = clampf((hog_energy - 0.04f) * 2.2f, 0.0f, 1.0f);
            if (hog_norm2 > 1e-6f) {
                float inv_h = 1.0f / sqrtf(hog_norm2);
                for (int i = 0; i < 16; i++) f->hog16[i] = hog[i] * inv_h;
            }

            float smin = (float)z_acc[0], smax = (float)z_acc[0];
            for (int z = 0; z < 12; z++) {
                float sz = clampf((float)z_acc[z], 0.0f, 1.0f);
                f->shape12[z] = sz;
                if (sz < smin) smin = sz;
                if (sz > smax) smax = sz;
            }
            float sspan = smax - smin;
            f->shape_gate = clampf((sspan - 0.012f) * 3.5f, 0.0f, 1.0f);

            /* Weber-contrast edge strength + Structure tensor orientation & coherence */
            double trace = sum_xx + sum_yy;
            float mean_g = (float)(sum_g / (double)cell_px);
            f->edge_str = clampf(0.60f * peak_g + 0.40f * fminf(1.0f, mean_g * 1.6f), 0.0f, 1.0f);
            if (trace > 0.0012 || f->edge_str > 0.15f) {
                double diff = sum_xx - sum_yy;
                double disc = sqrt(diff * diff + 4.0 * sum_xy * sum_xy);
                double l1 = 0.5 * (trace + disc);
                double l2 = 0.5 * (trace - disc);
                f->coh = (float)((l1 - l2) / (l1 + l2 + 1e-9));
                double len = hypot(diff, 2.0 * sum_xy);
                if (len > 1e-9) {
                    f->ux = (float)(-diff / len);
                    f->uy = (float)(-(2.0 * sum_xy) / len);
                } else {
                    f->ux = 1.0f; f->uy = 0.0f; f->coh = 0.0f;
                }
            } else {
                f->ux = 1.0f; f->uy = 0.0f; f->coh = 0.0f;
            }

            /* Alex Harri Global + External Directional Contrast Enhancement */
            float edge_g = clampf((f->edge_str - 0.08f) * 1.45f, 0.0f, 1.0f);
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
                    v = powf(clampf(v / smax, 0.0f, 1.0f), g_exp) * smax;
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
                    v = powf(clampf(v / ref, 0.0f, 1.0f), d_exp) * ref;
                }
                f->shape_enh[z] = clampf(v, 0.0f, 1.0f);
            }
        }
    }

    /* 2. Shape+AISS/HOG+Opacity-Aware Serpentine Matching */
    MaRenderMode rmode = wf->resolved_mode;
    bool pure_binary = (rmode == MA_MODE_PURE);
    bool tonal_only  = (rmode == MA_MODE_TONAL);

    const MaGlyph *glyphs = atlas->glyphs;
    int ng = atlas->count;
    int calm_idx[256];
    int n_calm = !tonal_only ? build_calm_ramp(glyphs, ng, calm_idx, 256) : 0;

    for (int gy = 0; gy < rows; gy++) {
        memset(err_next, 0, (size_t)cols * sizeof(float));
        bool rev = (gy & 1) != 0;
        int start = rev ? (cols - 1) : 0;
        int end = rev ? -1 : cols;
        int dir = rev ? -1 : 1;

        for (int gx = start; gx != end; gx += dir) {
            const CellFeat *f = &feats[(size_t)gy * cols + gx];
            MaGridCell *out_cell = &cells[(size_t)gy * cols + gx];

            if (f->alpha < 0.08f) {
                out_cell->glyph_idx = 0;
                out_cell->codepoint = glyphs[0].codepoint;
                out_cell->intensity = 0;
                out_cell->r = cfg->bg[0];
                out_cell->g = cfg->bg[1];
                out_cell->b = cfg->bg[2];
                continue;
            }

            float edge_gate = clampf((f->edge_str - 0.08f) * 1.45f, 0.0f, 1.0f);
            float black_gate = pure_binary ? fmaxf(0.022f, cfg->black_floor * 0.30f) : fmaxf(0.012f, cfg->black_floor * 0.32f);
            float t_cell = clampf(f->t_raw + err_curr[gx], 0.0f, 1.0f);

            /* Preserve only genuine near-black voids cleanly while keeping subtle dark tints intact */
            if ((f->t_raw < black_gate || t_cell < black_gate * 0.85f) && edge_gate < 0.22f) {
                out_cell->glyph_idx = 0;
                out_cell->codepoint = glyphs[0].codepoint;
                out_cell->intensity = 0;
                out_cell->r = cfg->bg[0];
                out_cell->g = cfg->bg[1];
                out_cell->b = cfg->bg[2];
                continue;
            }

            /* Internal variance distinguishes smooth washes from structured contours/shapes */
            float mean12 = 0.0f;
            for (int z = 0; z < 12; z++) mean12 += f->shape12[z];
            mean12 *= (1.0f / 12.0f);
            float var12 = 0.0f;
            for (int z = 0; z < 12; z++) {
                float d = f->shape12[z] - mean12;
                var12 += d * d;
            }
            float shape_std = sqrtf(var12 * (1.0f / 12.0f));
            bool structured = !tonal_only &&
                (edge_gate > 0.22f || shape_std > 0.072f * (f->t_raw + 0.08f) || f->hog_gate > 0.32f);

            /* Isotropic IGN + R2 quasirandom threshold perturbation in smooth gradients (zero row bias) */
            float ign_raw = fmodf(52.9829189f * fmodf(0.06711056f * (float)gx + 0.00583715f * (float)gy, 1.0f), 1.0f);
            float r2 = fmodf(0.7548776662f * (float)gx + 0.5698402910f * (float)gy, 1.0f);
            float detail_gate = fmaxf(edge_gate, f->shape_gate);
            float smooth_mask = clampf(1.0f - detail_gate * 1.15f, 0.0f, 1.0f);
            float smooth_dither = clampf(fmaxf(cfg->dither * 1.85f, (cfg->dither > 0.05f ? 0.72f : 0.0f)), 0.0f, 1.0f);
            float t_match = clampf(t_cell + (ign_raw - 0.5f) * 0.045f * cfg->dither * smooth_mask, 0.0f, 1.0f);
            if (!structured && !tonal_only && n_calm >= 2) {
                float d_ref = pure_binary ? t_cell : clampf(0.08f + 0.80f * powf(t_cell, 0.82f), 0.0f, 1.0f);
                int pos = 0;
                while (pos < n_calm) {
                    float gd = pure_binary ? glyphs[calm_idx[pos]].pure_density : glyphs[calm_idx[pos]].density;
                    if (gd >= d_ref) break;
                    pos++;
                }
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

            if (!pure_binary) {
                float fl = clampf(cfg->tone_floor, 0.0f, 1.0f);
                float flat_cap = wf->light_theme ? 1.00f : 0.86f;
                float op_pow = wf->light_theme ? 0.44f : 0.58f;
                float base_op = (t_cell > 0.005f)
                    ? clampf(fl + (flat_cap - fl) * powf(t_cell, op_pow), 0.0f, 1.0f)
                    : 0.0f;
                float edge_lift = base_op + edge_gate * cfg->edge_boost * 0.36f;
                float strong_edge = edge_gate * (0.28f + 0.44f * cfg->edge_boost) * clampf(0.35f + t_cell * 1.15f, 0.0f, 1.0f);
                fg_t = clampf(fmaxf(base_op, fmaxf(edge_lift, strong_edge)), 0.08f, 1.0f);

                float b_lo = wf->light_theme ? 0.12f : 0.08f;
                float b_hi = wf->light_theme ? 1.00f : 0.88f;
                float b_pow = wf->light_theme ? 0.72f : 0.82f;
                float b_base = clampf(b_lo + (b_hi - b_lo) * powf(t_match, b_pow), 0.0f, b_hi);
                float b_raw = clampf(t_match / fg_t, 0.0f, 1.0f);
                b_target = lerpf(b_base, b_raw, edge_gate * 0.70f);

                /* Scale enhanced 12D spatial vector with local relief extraction inside bright fills */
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
            } else {
                float s_peak = 0.20f;
                for (int z = 0; z < 12; z++) {
                    if (f->shape_enh[z] > s_peak) s_peak = f->shape_enh[z];
                }
                float raw_norm[12];
                for (int z = 0; z < 12; z++) {
                    raw_norm[z] = clampf(f->shape_enh[z] / s_peak, 0.0f, 1.0f);
                }
                /* Subtle 3x4 neighbor smoothing prevents subpixel aliasing jitter against strokes */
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

            /* Balance tone + 3-shift shape12 + sub-cell HOG + directional orientation */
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

            int best_idx = 0;
            float best_cost = 1e30f;

            if (!tonal_only && !structured && n_calm > 0) {
                /* Featureless gradient wash: pick cleanly along sorted calm halftone ramp */
                for (int ci = 0; ci < n_calm; ci++) {
                    int gi = calm_idx[ci];
                    float g_d = pure_binary ? glyphs[gi].pure_density : glyphs[gi].density;
                    float dt = fabsf(b_target - g_d);
                    if (dt < best_cost) {
                        best_cost = dt;
                        best_idx = gi;
                    }
                }
            } else {
                for (int gi = 0; gi < ng; gi++) {
                    const MaGlyph *g = &glyphs[gi];
                    if (gi == 0 && edge_gate > 0.22f) continue;

                    float g_d = pure_binary ? g->pure_density : g->density;
                    float dt = b_target - g_d;
                    float cost = w_tone * (dt * dt);
                    if (cost >= best_cost) continue;

                    /* Calm shading guard in non-pure flat skies */
                    if (!pure_binary && smooth_mask > 0.32f) {
                        if (!g->shading_safe) cost += 0.030f * smooth_mask;
                        if (gi > 0) cost += 0.014f * smooth_mask * g->coherence;
                        if (cost >= best_cost) continue;
                    }

                    if (w_shape > 0.01f) {
                        float best_ds = 0.0f;
                        if (pure_binary || (structured && edge_gate > 0.25f)) {
                            /* 3-shift horizontal tolerance (-1, 0, +1 zone col) for hairline alignment */
                            best_ds = 1e30f;
                            for (int sh = -1; sh <= 1; sh++) {
                                float ds = (sh != 0) ? 0.058f : 0.0f;
                                for (int zy = 0; zy < 4; zy++) {
                                    for (int zx = 0; zx < 3; zx++) {
                                        int gzx = zx - sh;
                                        float gv = (gzx >= 0 && gzx < 3) ? g->shape12[zy * 3 + gzx] : 0.0f;
                                        float d = s_target[zy * 3 + zx] - gv;
                                        ds += d * d * (1.0f / 12.0f);
                                    }
                                }
                                if (ds < best_ds) best_ds = ds;
                            }
                        } else {
                            float ds = 0.0f;
                            for (int z = 0; z < 12; z++) {
                                float d = s_target[z] - g->shape12[z];
                                ds += d * d;
                            }
                            best_ds = ds * (1.0f / 12.0f);
                        }
                        cost += w_shape * best_ds;
                        if (cost >= best_cost) continue;
                    }

                    if (w_hog > 0.01f) {
                        float hdot = 0.0f;
                        for (int h = 0; h < 16; h++) {
                            hdot += f->hog16[h] * g->hog16[h];
                        }
                        float hdiff = 1.0f - hdot;
                        if (hdiff < 0.0f) hdiff = 0.0f;
                        cost += w_hog * (0.5f * hdiff);
                        if (cost >= best_cost) continue;
                    }

                    if (w_orient > 0.02f) {
                        float dot2 = f->ux * g->ux + f->uy * g->uy;
                        float align = 0.5f + 0.5f * dot2;
                        float e_ori = 1.0f - g->coherence * align;
                        cost += w_orient * e_ori;
                    }

                    if (cost < best_cost) {
                        best_cost = cost;
                        best_idx = gi;
                    }
                }
            }

            float eff_gd = glyphs[best_idx].density;
            float t_hyb_rep = powf(clampf((eff_gd - 0.08f) / 0.80f, 0.0f, 1.0f), 1.0f / 0.82f);
            float t_op_rep = clampf(fg_t * eff_gd, 0.0f, 1.0f);
            float achieved = pure_binary
                ? glyphs[best_idx].pure_density
                : lerpf(t_hyb_rep, t_op_rep, edge_gate * 0.70f);
            float eff_dither = (pure_binary && !structured)
                ? smooth_dither
                : (!structured ? clampf(cfg->dither * 1.35f, 0.0f, 0.75f) : clampf(cfg->dither, 0.0f, 1.0f));
            float edge_att = (!structured)
                ? 1.0f
                : (1.0f - 0.68f * edge_gate);
            float q_err = (f->t_raw >= black_gate)
                ? clampf(t_cell - achieved, -0.32f, 0.32f) * eff_dither * edge_att
                : 0.0f;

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

            out_cell->glyph_idx = (uint16_t)best_idx;
            out_cell->codepoint = glyphs[best_idx].codepoint;
            out_cell->intensity = (uint8_t)roundf(fg_t * 255.0f);
            out_cell->r = (uint8_t)roundf(lerpf((float)cfg->bg[0], (float)cfg->fg[0], fg_t));
            out_cell->g = (uint8_t)roundf(lerpf((float)cfg->bg[1], (float)cfg->fg[1], fg_t));
            out_cell->b = (uint8_t)roundf(lerpf((float)cfg->bg[2], (float)cfg->fg[2], fg_t));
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

MaError ma_render_image(const MaGrid *grid, const MaFontAtlas *atlas,
                        const MaConfig *cfg, MaImage *out) {
    if (!grid || !atlas || !cfg || !out || !grid->cells) return MA_ERR_ARG;
    memset(out, 0, sizeof(*out));

    int W = grid->out_w;
    int H = grid->out_h;
    size_t npx = (size_t)W * (size_t)H;
    uint8_t *rgba = malloc(npx * 4);
    if (!rgba) return MA_ERR_MEM;

    /* Precompute sRGB <-> linear LUTs for gamma-accurate font stroke blending */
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

    float bg_lr = s2l[grid->bg[0]];
    float bg_lg = s2l[grid->bg[1]];
    float bg_lb = s2l[grid->bg[2]];

    /* Work in linear RGB if bloom or vignette is requested, else direct LUT fast path */
    bool need_lin_canvas = (cfg->bloom > 0.005f || cfg->vignette > 0.005f);
    float *lin_buf = NULL;
    if (need_lin_canvas) {
        lin_buf = malloc(npx * 3 * sizeof(float));
        if (!lin_buf) { free(rgba); return MA_ERR_MEM; }
        for (size_t i = 0; i < npx; i++) {
            lin_buf[i * 3 + 0] = bg_lr;
            lin_buf[i * 3 + 1] = bg_lg;
            lin_buf[i * 3 + 2] = bg_lb;
        }
    } else {
        for (size_t i = 0; i < npx; i++) {
            rgba[i * 4 + 0] = grid->bg[0];
            rgba[i * 4 + 1] = grid->bg[1];
            rgba[i * 4 + 2] = grid->bg[2];
            rgba[i * 4 + 3] = 255;
        }
    }

    int cw = grid->cell_w;
    int ch = grid->cell_h;
    for (int gy = 0; gy < grid->rows; gy++) {
        int y0 = grid->pad_y + gy * ch;
        for (int gx = 0; gx < grid->cols; gx++) {
            const MaGridCell *cell = &grid->cells[(size_t)gy * grid->cols + gx];
            if (cell->codepoint == ' ' || cell->intensity == 0) continue;
            const uint8_t *bmp = atlas->glyphs[cell->glyph_idx].bitmap;
            if (!bmp) continue;

            int x0 = grid->pad_x + gx * cw;
            float fg_lr = s2l[cell->r];
            float fg_lg = s2l[cell->g];
            float fg_lb = s2l[cell->b];

            for (int cy = 0; cy < ch; cy++) {
                int py = y0 + cy;
                if (py < 0 || py >= H) continue;
                const uint8_t *brow = bmp + (size_t)cy * cw;
                if (need_lin_canvas) {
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
                } else {
                    uint8_t *dst = rgba + ((size_t)py * W + x0) * 4;
                    for (int cx = 0; cx < cw; cx++) {
                        int px = x0 + cx;
                        if (px < 0 || px >= W) continue;
                        uint8_t a = brow[cx];
                        if (a == 0) continue;
                        float af = (float)a / 255.0f;
                        float lr = lerpf(bg_lr, fg_lr, af);
                        float lg = lerpf(bg_lg, fg_lg, af);
                        float lb = lerpf(bg_lb, fg_lb, af);
                        dst[cx * 4 + 0] = l2s[(int)(clampf(lr, 0.0f, 1.0f) * 4095.0f)];
                        dst[cx * 4 + 1] = l2s[(int)(clampf(lg, 0.0f, 1.0f) * 4095.0f)];
                        dst[cx * 4 + 2] = l2s[(int)(clampf(lb, 0.0f, 1.0f) * 4095.0f)];
                    }
                }
            }
        }
    }

    if (need_lin_canvas) {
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
            float half_w = 0.5f * W;
            float half_h = 0.5f * H;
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

    double t_start = now_ms();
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

    double t0 = now_ms();
    MaImage src = {0};
    err = ma_image_load(in_path, grid_w, grid_h, &src);
    double t1 = now_ms();
    if (err != MA_OK) {
        ma_font_atlas_free(&atlas);
        return err;
    }

    float fx = 0.5f, fy = 0.5f;
    resolve_focus(cfg, &fx, &fy);

    MaWorkField wf = {0};
    err = ma_preprocess(&src, cfg, grid_w, grid_h, fx, fy, &wf);
    double t2 = now_ms();
    int src_w = src.width, src_h = src.height;
    ma_image_free(&src);
    if (err != MA_OK) {
        ma_font_atlas_free(&atlas);
        return err;
    }

    MaGrid grid = {0};
    err = ma_match_grid(&wf, &atlas, cfg, cols, rows, pad_x, pad_y, out_w, out_h, &grid);
    double t3 = now_ms();
    MaRenderMode rmode = wf.resolved_mode;
    ma_work_field_free(&wf);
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
        t5 = now_ms();
    } else if (fmt == MA_OUT_ANSI) {
        err = ma_export_ansi(out_path, &grid, strcmp(out_path, "-") == 0);
        t5 = now_ms();
    } else if (fmt == MA_OUT_SVG) {
        err = ma_export_svg(out_path, &grid, &atlas);
        t5 = now_ms();
    } else {
        MaImage rendered = {0};
        err = ma_render_image(&grid, &atlas, cfg, &rendered);
        t4 = now_ms();
        if (err == MA_OK) {
            if (fmt == MA_OUT_JPEG) err = ma_image_save_jpeg(out_path, &rendered, cfg->jpeg_quality);
            else if (fmt == MA_OUT_WEBP) err = ma_image_save_webp(out_path, &rendered);
            else if (fmt == MA_OUT_PPM) err = ma_image_save_ppm(out_path, &rendered);
            else err = ma_image_save_png(out_path, &rendered);
            ma_image_free(&rendered);
        }
        t5 = now_ms();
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
