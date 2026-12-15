#include "monoascii.h"

#include <fontconfig/fontconfig.h>
#include <ft2build.h>
#include FT_FREETYPE_H

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static bool file_exists_readable(const char *path) {
    return path && access(path, R_OK) == 0;
}

static bool resolve_font_fc(const char *query, char *out_path, size_t path_cap,
                            char *out_family, size_t fam_cap) {
    FcPattern *pat = FcNameParse((const FcChar8 *)(query ? query : "monospace"));
    if (!pat) return false;

    FcPatternAddInteger(pat, FC_SPACING, FC_MONO);
    FcConfigSubstitute(NULL, pat, FcMatchPattern);
    FcDefaultSubstitute(pat);

    FcResult res = FcResultNoMatch;
    FcPattern *match = FcFontMatch(NULL, pat, &res);
    FcPatternDestroy(pat);
    if (!match) return false;

    FcChar8 *file = NULL;
    FcChar8 *fam = NULL;
    bool ok = false;
    if (FcPatternGetString(match, FC_FILE, 0, &file) == FcResultMatch && file) {
        snprintf(out_path, path_cap, "%s", (const char *)file);
        if (FcPatternGetString(match, FC_FAMILY, 0, &fam) == FcResultMatch && fam) {
            snprintf(out_family, fam_cap, "%s", (const char *)fam);
        } else {
            snprintf(out_family, fam_cap, "%s", query ? query : "monospace");
        }
        ok = file_exists_readable(out_path);
    }
    FcPatternDestroy(match);
    return ok;
}

static bool resolve_font(const char *requested, char *out_path, size_t path_cap,
                         char *out_family, size_t fam_cap) {
    if (requested && requested[0] != '\0') {
        if (file_exists_readable(requested)) {
            snprintf(out_path, path_cap, "%s", requested);
            snprintf(out_family, fam_cap, "%s", requested);
            return true;
        }
        if (resolve_font_fc(requested, out_path, path_cap, out_family, fam_cap)) {
            return true;
        }
        return false;
    }

    static const char *CANDIDATES[] = {
        "JetBrains Mono",
        "Hack",
        "DejaVu Sans Mono",
        "Liberation Mono",
        "Noto Sans Mono",
        "monospace"
    };
    if (!FcInit()) return false;
    for (size_t i = 0; i < sizeof(CANDIDATES) / sizeof(CANDIDATES[0]); i++) {
        if (resolve_font_fc(CANDIDATES[i], out_path, path_cap, out_family, fam_cap)) {
            return true;
        }
    }
    return false;
}

/* Precompute 12 staggered Gaussian sub-cell zone kernels (3 cols x 4 rows) */
static float *build_zone_weights(int cw, int ch) {
    size_t cell_px = (size_t)cw * (size_t)ch;
    float *zw = calloc(12 * cell_px, sizeof(float));
    if (!zw) return NULL;

    const float cx[3] = { 0.19f * cw, 0.50f * cw, 0.81f * cw };
    const float cy_base[4] = { 0.14f * ch, 0.38f * ch, 0.62f * ch, 0.86f * ch };
    const float sx = fmaxf(0.75f, 0.21f * cw);
    const float sy = fmaxf(0.75f, 0.16f * ch);

    for (int z = 0; z < 12; z++) {
        int zx = z % 3;
        int zy = z / 3;
        float stagger = (zx == 1) ? (0.025f * ch) : (-0.012f * ch);
        float cy = cy_base[zy] + stagger;
        if (cy < 0.08f * ch) cy = 0.08f * ch;
        if (cy > 0.92f * ch) cy = 0.92f * ch;

        float sum = 0.0f;
        float *k = zw + (size_t)z * cell_px;
        for (int y = 0; y < ch; y++) {
            float dy = ((float)y + 0.5f - cy) / sy;
            for (int x = 0; x < cw; x++) {
                float dx = ((float)x + 0.5f - cx[zx]) / sx;
                float w = expf(-0.5f * (dx * dx + dy * dy));
                k[y * cw + x] = w;
                sum += w;
            }
        }
        if (sum > 1e-6f) {
            for (size_t i = 0; i < cell_px; i++) k[i] /= sum;
        }
    }
    return zw;
}

static bool is_calm_shading_cp(uint32_t cp) {
    if (cp >= 0x2580 && cp <= 0x259F) return true;
    if (cp >= 0x2800 && cp <= 0x28FF) return true;
    if (cp >= 128) return false;
    static const char *CALM = " .'`^\",:;+*#%@";
    return strchr(CALM, (int)cp) != NULL;
}

static void compute_glyph_orientation_and_hog(const uint8_t *bmp, int cw, int ch,
                                              float *out_ux, float *out_uy, float *out_coh,
                                              float out_hog16[16]) {
    memset(out_hog16, 0, 16 * sizeof(float));
    if (cw < 3 || ch < 3) {
        *out_ux = 1.0f;
        *out_uy = 0.0f;
        *out_coh = 0.0f;
        return;
    }

    const float PI = 3.14159265358979323846f;
    double gxx = 0.0, gxy = 0.0, gyy = 0.0;
    float hog[16] = {0};

    for (int y = 0; y < ch; y++) {
        int ym = (y > 0) ? y - 1 : 0;
        int yp = (y + 1 < ch) ? y + 1 : ch - 1;
        float qy_f = ((float)y + 0.5f) / (float)ch;
        int qy = (qy_f >= 0.5f) ? 1 : 0;

        for (int x = 0; x < cw; x++) {
            int xm = (x > 0) ? x - 1 : 0;
            int xp = (x + 1 < cw) ? x + 1 : cw - 1;
            float qx_f = ((float)x + 0.5f) / (float)cw;
            int qx = (qx_f >= 0.5f) ? 1 : 0;

            #define PX(yy, xx) ((float)bmp[(yy) * cw + (xx)] / 255.0f)
            float tl = PX(ym, xm), tc = PX(ym, x), tr = PX(ym, xp);
            float ml = PX(y,  xm),                 mr = PX(y,  xp);
            float bl = PX(yp, xm), bc = PX(yp, x), br = PX(yp, xp);
            #undef PX

            float gx = (3.0f * (tr - tl) + 10.0f * (mr - ml) + 3.0f * (br - bl)) * (1.0f / 16.0f);
            float gy = (3.0f * (bl - tl) + 10.0f * (bc - tc) + 3.0f * (br - tr)) * (1.0f / 16.0f);
            gxx += gx * gx;
            gxy += gx * gy;
            gyy += gy * gy;

            float mag = hypotf(gx, gy);
            if (mag > 1e-4f) {
                /* Stroke tangent perpendicular to gradient */
                float ang = atan2f(gx, -gy);
                if (ang < 0.0f) ang += PI;
                if (ang >= PI) ang -= PI;
                float bin_f = (ang / PI) * 4.0f;
                int b0 = (int)floorf(bin_f) & 3;
                int b1 = (b0 + 1) & 3;
                float frac = bin_f - floorf(bin_f);
                int qbase = (qy * 2 + qx) * 4;
                hog[qbase + b0] += mag * (1.0f - frac);
                hog[qbase + b1] += mag * frac;
            }
        }
    }

    float norm2 = 0.0f;
    for (int i = 0; i < 16; i++) norm2 += hog[i] * hog[i];
    if (norm2 > 1e-6f) {
        float inv = 1.0f / sqrtf(norm2);
        for (int i = 0; i < 16; i++) out_hog16[i] = hog[i] * inv;
    }

    double trace = gxx + gyy;
    if (trace < 1e-4) {
        *out_ux = 1.0f;
        *out_uy = 0.0f;
        *out_coh = 0.0f;
        return;
    }

    double diff = gxx - gyy;
    double disc = sqrt(diff * diff + 4.0 * gxy * gxy);
    double l1 = 0.5 * (trace + disc);
    double l2 = 0.5 * (trace - disc);
    double coh = (l1 - l2) / (l1 + l2 + 1e-9);

    /* Gradient double-angle = atan2(2*gxy, gxx-gyy). Tangent (+90 deg) negates (cos2phi, sin2phi). */
    double len = hypot(diff, 2.0 * gxy);
    if (len < 1e-9) {
        *out_ux = 1.0f;
        *out_uy = 0.0f;
        *out_coh = 0.0f;
    } else {
        *out_ux = (float)(-diff / len);
        *out_uy = (float)(-(2.0 * gxy) / len);
        *out_coh = (float)coh;
    }
}

MaError ma_font_build_atlas(const MaConfig *cfg, int target_px_size,
                            const uint32_t *codepoints, int num_codepoints,
                            MaFontAtlas *out) {
    if (!cfg || !codepoints || num_codepoints <= 0 || !out || target_px_size < 4) {
        return MA_ERR_ARG;
    }
    memset(out, 0, sizeof(*out));

    if (!FcInit()) return MA_ERR_FONT;
    if (!resolve_font(cfg->font_name, out->font_path, sizeof(out->font_path),
                      out->family_name, sizeof(out->family_name))) {
        return MA_ERR_FONT;
    }

    FT_Library ft = NULL;
    if (FT_Init_FreeType(&ft) != 0) return MA_ERR_FONT;

    FT_Face face = NULL;
    if (FT_New_Face(ft, out->font_path, 0, &face) != 0) {
        FT_Done_FreeType(ft);
        return MA_ERR_FONT;
    }

    if (FT_Set_Pixel_Sizes(face, 0, (FT_UInt)target_px_size) != 0) {
        FT_Done_Face(face);
        FT_Done_FreeType(ft);
        return MA_ERR_FONT;
    }

    /* Measure uniform monospace cell dimensions from reference glyphs */
    int max_adv = 0;
    const uint32_t ref_cps[4] = { 'M', 'W', '0', '@' };
    for (int i = 0; i < 4; i++) {
        if (FT_Load_Char(face, ref_cps[i], FT_LOAD_DEFAULT) == 0) {
            int adv = (int)((face->glyph->advance.x + 32) >> 6);
            if (adv > max_adv) max_adv = adv;
        }
    }
    if (max_adv < 3) max_adv = (target_px_size * 6 + 5) / 10;
    if (max_adv < 3) max_adv = 3;

    int asc = (int)ceil((double)face->size->metrics.ascender / 64.0);
    int desc = (int)ceil((double)(-face->size->metrics.descender) / 64.0);
    if (asc < target_px_size * 7 / 10) asc = target_px_size * 8 / 10;
    if (desc < 1) desc = target_px_size / 5;
    int tight_h = asc + desc;
    if (tight_h < target_px_size) tight_h = target_px_size;

    float lh = (cfg->line_height > 0.5f) ? cfg->line_height : 1.0f;
    int cell_w = max_adv;
    int cell_h = (int)roundf((float)tight_h * lh);
    if (cell_h < cell_w) cell_h = cell_w;
    int baseline = asc + (cell_h - tight_h) / 2;

    float *zw = build_zone_weights(cell_w, cell_h);
    size_t cell_px_init = (size_t)cell_w * (size_t)cell_h;
    float *zwt = zw ? malloc(cell_px_init * 16 * sizeof(float)) : NULL;
    if (zw && zwt) {
        for (size_t p = 0; p < cell_px_init; p++) {
            for (int z = 0; z < 12; z++) zwt[p * 16 + (size_t)z] = zw[(size_t)z * cell_px_init + p];
            for (int z = 12; z < 16; z++) zwt[p * 16 + (size_t)z] = 0.0f;
        }
    }
    MaGlyph *glyphs = calloc((size_t)num_codepoints, sizeof(MaGlyph));
    if (!zw || !zwt || !glyphs) {
        free(zw);
        free(zwt);
        free(glyphs);
        FT_Done_Face(face);
        FT_Done_FreeType(ft);
        return MA_ERR_MEM;
    }

    out->cell_w = cell_w;
    out->cell_h = cell_h;
    out->baseline = baseline;
    out->px_size = target_px_size;
    out->count = num_codepoints;
    out->glyphs = glyphs;
    out->zone_weights = zw;
    out->zone_weights_t = zwt;

    size_t cell_px = (size_t)cell_w * (size_t)cell_h;
    float max_raw = 0.0f;
    float max_zp = 0.0f;

    for (int i = 0; i < num_codepoints; i++) {
        uint32_t cp = codepoints[i];
        glyphs[i].codepoint = cp;
        glyphs[i].shading_safe = is_calm_shading_cp(cp);
        glyphs[i].bitmap = calloc(cell_px, 1);
        if (!glyphs[i].bitmap) {
            ma_font_atlas_free(out);
            FT_Done_Face(face);
            FT_Done_FreeType(ft);
            return MA_ERR_MEM;
        }

        if (cp == ' ') {
            glyphs[i].raw_density = 0.0f;
            continue;
        }

        FT_UInt gidx = FT_Get_Char_Index(face, cp);
        if (gidx == 0) continue;
        if (FT_Load_Glyph(face, gidx, FT_LOAD_RENDER | FT_LOAD_TARGET_LIGHT) != 0) {
            continue;
        }

        FT_Bitmap *bm = &face->glyph->bitmap;
        int bw = (int)bm->width;
        int bh = (int)bm->rows;
        int x0 = face->glyph->bitmap_left;
        int y0 = baseline - face->glyph->bitmap_top;

        /* Clamp position inside cell without losing edge strokes when slightly wide */
        if (bw <= cell_w) {
            if (x0 < 0) x0 = 0;
            if (x0 + bw > cell_w) x0 = cell_w - bw;
        } else {
            x0 = (cell_w - bw) / 2;
        }
        if (bh <= cell_h) {
            if (y0 < 0) y0 = 0;
            if (y0 + bh > cell_h) y0 = cell_h - bh;
        } else {
            y0 = (cell_h - bh) / 2;
        }

        double sum = 0.0;
        for (int by = 0; by < bh; by++) {
            int dy = y0 + by;
            if (dy < 0 || dy >= cell_h) continue;
            const uint8_t *srow = bm->buffer + (size_t)by * (size_t)abs(bm->pitch);
            uint8_t *drow = glyphs[i].bitmap + (size_t)dy * (size_t)cell_w;
            for (int bx = 0; bx < bw; bx++) {
                int dx = x0 + bx;
                if (dx < 0 || dx >= cell_w) continue;
                uint8_t a = srow[bx];
                drow[dx] = a;
                sum += (double)a / 255.0;
            }
        }

        float raw_d = (float)(sum / (double)cell_px);
        glyphs[i].raw_density = raw_d;
        if (raw_d > max_raw) max_raw = raw_d;

        /* Compute 12-zone staggered shape vector & 16-bin HOG descriptor */
        for (int z = 0; z < 12; z++) {
            const float *k = zw + (size_t)z * cell_px;
            double acc = 0.0;
            for (size_t p = 0; p < cell_px; p++) {
                acc += ((double)glyphs[i].bitmap[p] / 255.0) * (double)k[p];
            }
            float val = (float)acc;
            glyphs[i].shape12[z] = val;
            if (val > max_zp) max_zp = val;
        }

        compute_glyph_orientation_and_hog(glyphs[i].bitmap, cell_w, cell_h,
                                          &glyphs[i].ux, &glyphs[i].uy, &glyphs[i].coherence,
                                          glyphs[i].hog16);
    }

    if (max_raw < 1e-4f) max_raw = 1.0f;
    if (max_zp < 1e-4f) max_zp = 1.0f;
    out->max_raw_density = max_raw;
    out->max_zone_peak = max_zp;

    /* Globally normalize density, perceptual pure_density, and 12-zone shape vectors */
    for (int i = 0; i < num_codepoints; i++) {
        float norm_d = glyphs[i].raw_density / max_raw;
        if (norm_d > 1.0f) norm_d = 1.0f;
        glyphs[i].density = powf(norm_d, 0.88f);
        glyphs[i].pure_density = powf(norm_d, 0.68f);

        for (int z = 0; z < 12; z++) {
            float v = glyphs[i].shape12[z] / max_zp;
            glyphs[i].shape12[z] = (v > 1.0f) ? 1.0f : v;
        }
        for (int si = 0; si < 3; si++) {
            int sh = si - 1;
            for (int zy = 0; zy < 4; zy++) {
                for (int zx = 0; zx < 3; zx++) {
                    int gzx = zx - sh;
                    glyphs[i].shape_sh[si][zy * 3 + zx] =
                        (gzx >= 0 && gzx < 3) ? glyphs[i].shape12[zy * 3 + gzx] : 0.0f;
                }
            }
        }

        /* Populate 2x3 summary into legacy shape[6] */
        for (int zy = 0; zy < 3; zy++) {
            int r0 = zy, r1 = zy + 1;
            glyphs[i].shape[zy * 2 + 0] = 0.25f * (glyphs[i].shape12[r0 * 3 + 0] + glyphs[i].shape12[r0 * 3 + 1] +
                                                   glyphs[i].shape12[r1 * 3 + 0] + glyphs[i].shape12[r1 * 3 + 1]);
            glyphs[i].shape[zy * 2 + 1] = 0.25f * (glyphs[i].shape12[r0 * 3 + 1] + glyphs[i].shape12[r0 * 3 + 2] +
                                                   glyphs[i].shape12[r1 * 3 + 1] + glyphs[i].shape12[r1 * 3 + 2]);
        }
    }

    int *sorted_idx = malloc((size_t)num_codepoints * sizeof(int));
    int *sorted_pure = malloc((size_t)num_codepoints * sizeof(int));
    if (!sorted_idx || !sorted_pure) {
        free(sorted_idx);
        free(sorted_pure);
        ma_font_atlas_free(out);
        FT_Done_Face(face);
        FT_Done_FreeType(ft);
        return MA_ERR_MEM;
    }
    for (int i = 0; i < num_codepoints; i++) {
        sorted_idx[i] = i;
        sorted_pure[i] = i;
    }
    for (int i = 1; i < num_codepoints; i++) {
        int ki = sorted_idx[i];
        float kd = glyphs[ki].density;
        int j = i - 1;
        while (j >= 0 && glyphs[sorted_idx[j]].density > kd) {
            sorted_idx[j + 1] = sorted_idx[j];
            j--;
        }
        sorted_idx[j + 1] = ki;

        int kp = sorted_pure[i];
        float kpd = glyphs[kp].pure_density;
        j = i - 1;
        while (j >= 0 && glyphs[sorted_pure[j]].pure_density > kpd) {
            sorted_pure[j + 1] = sorted_pure[j];
            j--;
        }
        sorted_pure[j + 1] = kp;
    }
    out->sorted_idx = sorted_idx;
    out->sorted_pure_idx = sorted_pure;

    FT_Done_Face(face);
    FT_Done_FreeType(ft);
    return MA_OK;
}

void ma_font_atlas_free(MaFontAtlas *atlas) {
    if (!atlas) return;
    if (atlas->glyphs) {
        for (int i = 0; i < atlas->count; i++) {
            free(atlas->glyphs[i].bitmap);
        }
        free(atlas->glyphs);
    }
    free(atlas->zone_weights);
    free(atlas->zone_weights_t);
    free(atlas->sorted_idx);
    free(atlas->sorted_pure_idx);
    memset(atlas, 0, sizeof(*atlas));
}
