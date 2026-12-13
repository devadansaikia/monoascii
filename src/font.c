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

/* Precompute 6 Gaussian sub-cell zone kernels (2 cols x 3 rows) */
static float *build_zone_weights(int cw, int ch) {
    size_t cell_px = (size_t)cw * (size_t)ch;
    float *zw = calloc(6 * cell_px, sizeof(float));
    if (!zw) return NULL;

    const float cx[2] = { 0.27f * cw, 0.73f * cw };
    const float cy[3] = { 0.18f * ch, 0.50f * ch, 0.82f * ch };
    const float sx = fmaxf(0.8f, 0.28f * cw);
    const float sy = fmaxf(0.8f, 0.21f * ch);

    for (int z = 0; z < 6; z++) {
        int zx = z % 2;
        int zy = z / 2;
        float sum = 0.0f;
        float *k = zw + (size_t)z * cell_px;
        for (int y = 0; y < ch; y++) {
            float dy = ((float)y + 0.5f - cy[zy]) / sy;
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

static void compute_glyph_orientation(const uint8_t *bmp, int cw, int ch,
                                      float *out_ux, float *out_uy, float *out_coh) {
    if (cw < 3 || ch < 3) {
        *out_ux = 1.0f;
        *out_uy = 0.0f;
        *out_coh = 0.0f;
        return;
    }
    double gxx = 0.0, gxy = 0.0, gyy = 0.0;
    for (int y = 0; y < ch; y++) {
        int ym = (y > 0) ? y - 1 : 0;
        int yp = (y + 1 < ch) ? y + 1 : ch - 1;
        for (int x = 0; x < cw; x++) {
            int xm = (x > 0) ? x - 1 : 0;
            int xp = (x + 1 < cw) ? x + 1 : cw - 1;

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
        }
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
    MaGlyph *glyphs = calloc((size_t)num_codepoints, sizeof(MaGlyph));
    if (!zw || !glyphs) {
        free(zw);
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

    size_t cell_px = (size_t)cell_w * (size_t)cell_h;
    float max_raw = 0.0f;

    for (int i = 0; i < num_codepoints; i++) {
        uint32_t cp = codepoints[i];
        glyphs[i].codepoint = cp;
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

        /* Compute 6-zone shape vector & orientation */
        for (int z = 0; z < 6; z++) {
            const float *k = zw + (size_t)z * cell_px;
            double acc = 0.0;
            for (size_t p = 0; p < cell_px; p++) {
                acc += ((double)glyphs[i].bitmap[p] / 255.0) * (double)k[p];
            }
            glyphs[i].shape[z] = (float)acc;
        }

        compute_glyph_orientation(glyphs[i].bitmap, cell_w, cell_h,
                                  &glyphs[i].ux, &glyphs[i].uy, &glyphs[i].coherence);
    }

    if (max_raw < 1e-4f) max_raw = 1.0f;
    out->max_raw_density = max_raw;

    /* Normalize global perceptual density & contrast-normalized shape profile */
    for (int i = 0; i < num_codepoints; i++) {
        float norm_d = glyphs[i].raw_density / max_raw;
        if (norm_d > 1.0f) norm_d = 1.0f;
        /* Gentle perceptual exponent spreads mid-weight ASCII ramps cleanly */
        glyphs[i].density = powf(norm_d, 0.88f);

        /* Normalize shape[6] to [0..1] by glyph's own peak so directional structure compares cleanly */
        float smin = glyphs[i].shape[0], smax = glyphs[i].shape[0];
        for (int z = 1; z < 6; z++) {
            if (glyphs[i].shape[z] < smin) smin = glyphs[i].shape[z];
            if (glyphs[i].shape[z] > smax) smax = glyphs[i].shape[z];
        }
        float sspan = smax - smin;
        if (sspan > 0.015f) {
            for (int z = 0; z < 6; z++) {
                glyphs[i].shape[z] = (glyphs[i].shape[z] - smin) / sspan;
            }
        } else {
            /* Uniform/isotropic glyph -> flat 0.5 profile */
            for (int z = 0; z < 6; z++) {
                glyphs[i].shape[z] = 0.5f;
            }
        }
    }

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
    memset(atlas, 0, sizeof(*atlas));
}
