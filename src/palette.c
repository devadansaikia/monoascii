#include "monoascii.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#define strcasecmp _stricmp
#define strncasecmp _strnicmp
#else
#include <strings.h>
#endif
#ifdef __linux__
#include <dirent.h>
#endif

static const MaTheme g_themes[] = {
    { "obsidian",  "Crisp alabaster ink on deep carbon (#0B0B0B)",   {236, 236, 236}, { 11,  11,  11} },
    { "pure",      "Pure white ink on true black (#000000)",          {255, 255, 255}, {  0,   0,   0} },
    { "graphite",  "Soft silver ink on matte slate (#161616)",        {214, 214, 214}, { 22,  22,  22} },
    { "paper",     "Charcoal ink on warm archival paper (#EDEAE4)",   { 22,  22,  22}, {237, 234, 228} },
    { "newsprint", "Deep graphite ink on cool newsprint (#E3E1DB)",   { 28,  28,  28}, {227, 225, 219} },
    { "phosphor",  "P31 monochrome terminal green (#39FF7A)",         { 57, 255, 122}, {  5,  12,   7} },
    { "amber",     "P3 monochrome terminal amber (#FFB347)",          {255, 179,  71}, { 12,   9,   4} },
    { "ice",       "Cool silver moonlight on midnight blue-slate",    {220, 231, 245}, { 10,  15,  22} },
    { "sepia",     "Warm silver gelatin darkroom print",              {230, 221, 208}, { 17,  14,  11} }
};

const char *ma_strerror(MaError err) {
    switch (err) {
    case MA_OK:           return "success";
    case MA_ERR_ARG:      return "invalid argument or configuration";
    case MA_ERR_IO:       return "file I/O error";
    case MA_ERR_FORMAT:   return "unsupported or corrupt image format";
    case MA_ERR_MEM:      return "out of memory";
    case MA_ERR_FONT:     return "failed to load or rasterize font";
    case MA_ERR_INTERNAL: return "internal engine error";
    default:              return "unknown error";
    }
}

void ma_config_default(MaConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->width = 0;         /* auto-detect */
    cfg->height = 0;
    cfg->font_name = NULL;  /* auto monospace */
    cfg->font_size = 10;
    cfg->cols = 0;
    cfg->line_height = 0.90f;

    cfg->fit = MA_FIT_COVER;
    cfg->gravity = MA_GRAVITY_CENTER;
    cfg->focus_x = -1.0f;
    cfg->focus_y = -1.0f;

    cfg->mode = MA_MODE_AUTO;
    cfg->charset = MA_CHARSET_STANDARD;
    cfg->custom_chars = NULL;

    cfg->fg[0] = 236; cfg->fg[1] = 236; cfg->fg[2] = 236;
    cfg->bg[0] = 11;  cfg->bg[1] = 11;  cfg->bg[2] = 11;
    cfg->invert = false;
    cfg->color_mode = MA_COLOR_NONE;
    cfg->color_sat = -1.0f;

    cfg->contrast = 1.06f;
    cfg->brightness = 0.0f;
    cfg->gamma = 1.0f;
    cfg->auto_tone = true;
    cfg->clahe = 0.22f;
    cfg->sharpness = 0.42f;
    cfg->dither = 0.42f;
    cfg->shape_weight = 0.95f;
    cfg->edge_weight = 1.15f;
    cfg->tone_floor = 0.04f;
    cfg->edge_boost = 0.65f;
    cfg->black_floor = 0.045f;
    cfg->edge_focus = 0.72f;

    cfg->vignette = 0.0f;
    cfg->bloom = 0.0f;
    cfg->grain = 0.0f;

    cfg->out_format = MA_OUT_AUTO;
    cfg->jpeg_quality = 95;
    cfg->preview_ansi = false;
    cfg->verbose = false;

    cfg->threads = 0;
    cfg->video_crf = 31;
    cfg->video_preset = NULL;
    cfg->video_codec = NULL;
    cfg->video_pix_fmt = NULL;
    cfg->temporal_stability = 0.75f;
    cfg->motion_boost = 0.65f;
    cfg->no_audio = false;
}

const MaTheme *ma_find_theme(const char *name) {
    if (!name) return NULL;
    size_t n = sizeof(g_themes) / sizeof(g_themes[0]);
    for (size_t i = 0; i < n; i++) {
        if (strcasecmp(name, g_themes[i].name) == 0) {
            return &g_themes[i];
        }
    }
    return NULL;
}

const MaTheme *ma_list_themes(size_t *count) {
    if (count) *count = sizeof(g_themes) / sizeof(g_themes[0]);
    return g_themes;
}

bool ma_apply_preset(MaConfig *cfg, const char *preset_name) {
    if (!cfg || !preset_name) return false;

    if (strcasecmp(preset_name, "wallpaper") == 0) {
        cfg->mode = MA_MODE_AUTO;
        cfg->charset = MA_CHARSET_STANDARD;
        cfg->font_size = 10;
        cfg->line_height = 0.90f;
        cfg->contrast = 1.06f;
        cfg->auto_tone = true;
        cfg->clahe = 0.22f;
        cfg->sharpness = 0.42f;
        cfg->dither = 0.42f;
        cfg->shape_weight = 0.95f;
        cfg->edge_weight = 1.15f;
        cfg->tone_floor = 0.04f;
        cfg->edge_boost = 0.65f;
        cfg->black_floor = 0.045f;
        cfg->edge_focus = 0.72f;
        return true;
    }
    if (strcasecmp(preset_name, "crisp") == 0) {
        cfg->mode = MA_MODE_PURE;
        cfg->charset = MA_CHARSET_STANDARD;
        cfg->font_size = 10;
        cfg->line_height = 0.90f;
        cfg->contrast = 1.12f;
        cfg->auto_tone = true;
        cfg->clahe = 0.18f;
        cfg->sharpness = 0.46f;
        cfg->dither = 0.55f;
        cfg->shape_weight = 0.95f;
        cfg->edge_weight = 1.15f;
        cfg->tone_floor = 1.0f;
        cfg->black_floor = 0.10f;
        cfg->edge_focus = 0.72f;
        return true;
    }
    if (strcasecmp(preset_name, "fine") == 0) {
        cfg->mode = MA_MODE_AUTO;
        cfg->charset = MA_CHARSET_STANDARD;
        cfg->font_size = 8;
        cfg->line_height = 0.88f;
        cfg->contrast = 1.08f;
        cfg->auto_tone = true;
        cfg->clahe = 0.22f;
        cfg->sharpness = 0.45f;
        cfg->dither = 0.40f;
        cfg->shape_weight = 0.95f;
        cfg->edge_weight = 1.18f;
        cfg->tone_floor = 0.04f;
        cfg->edge_boost = 0.68f;
        cfg->black_floor = 0.045f;
        cfg->edge_focus = 0.74f;
        return true;
    }
    if (strcasecmp(preset_name, "bold") == 0) {
        cfg->mode = MA_MODE_HYBRID;
        cfg->charset = MA_CHARSET_MINIMAL;
        cfg->font_size = 12;
        cfg->line_height = 0.92f;
        cfg->contrast = 1.20f;
        cfg->clahe = 0.22f;
        cfg->sharpness = 0.42f;
        cfg->dither = 0.28f;
        cfg->shape_weight = 0.78f;
        cfg->edge_weight = 1.15f;
        cfg->tone_floor = 0.06f;
        cfg->black_floor = 0.10f;
        cfg->edge_focus = 0.70f;
        return true;
    }
    if (strcasecmp(preset_name, "etching") == 0) {
        cfg->mode = MA_MODE_EDGE;
        cfg->charset = MA_CHARSET_MINIMAL;
        cfg->font_size = 8;
        cfg->line_height = 0.90f;
        cfg->contrast = 1.22f;
        cfg->clahe = 0.18f;
        cfg->sharpness = 0.55f;
        cfg->dither = 0.15f;
        cfg->shape_weight = 1.00f;
        cfg->edge_weight = 1.60f;
        cfg->tone_floor = 0.05f;
        cfg->edge_boost = 0.75f;
        cfg->black_floor = 0.06f;
        cfg->edge_focus = 0.90f;
        return true;
    }
    if (strcasecmp(preset_name, "crt") == 0) {
        const MaTheme *t = ma_find_theme("phosphor");
        if (t) {
            memcpy(cfg->fg, t->fg, 3);
            memcpy(cfg->bg, t->bg, 3);
        }
        cfg->mode = MA_MODE_HYBRID;
        cfg->charset = MA_CHARSET_STANDARD;
        cfg->font_size = 9;
        cfg->line_height = 0.90f;
        cfg->bloom = 0.26f;
        cfg->vignette = 0.28f;
        cfg->grain = 0.04f;
        cfg->tone_floor = 0.04f;
        cfg->black_floor = 0.10f;
        cfg->edge_focus = 0.68f;
        return true;
    }
    if (strcasecmp(preset_name, "print") == 0) {
        const MaTheme *t = ma_find_theme("paper");
        if (t) {
            memcpy(cfg->fg, t->fg, 3);
            memcpy(cfg->bg, t->bg, 3);
        }
        cfg->mode = MA_MODE_HYBRID;
        cfg->charset = MA_CHARSET_STANDARD;
        cfg->font_size = 9;
        cfg->line_height = 0.90f;
        cfg->contrast = 1.18f;
        cfg->clahe = 0.20f;
        cfg->dither = 0.26f;
        cfg->grain = 0.03f;
        cfg->tone_floor = 0.06f;
        cfg->black_floor = 0.08f;
        cfg->edge_focus = 0.72f;
        return true;
    }
    if (strcasecmp(preset_name, "editorial") == 0) {
        cfg->font_size = 14;
        cfg->charset = MA_CHARSET_EDITORIAL;
        cfg->line_height = 0.92f;
        cfg->color_mode = MA_COLOR_MASK;
        cfg->bloom = 0.25f;
        return true;
    }
    return false;
}

const char *ma_preset_help(void) {
    return
        "  wallpaper  Balanced 10px shape+opacity ASCII with 94-glyph detail (default)\n"
        "  crisp      Pure 2-color 10px binary ink with strong shape/edge fidelity\n"
        "  fine       High-resolution 8px lattice for dense photography & crosshatch\n"
        "  bold       Graphic 12px poster typography with minimal charset\n"
        "  etching    Directional 8px edge line-art for manga, sketches, architecture\n"
        "  crt        Monochrome P31 phosphor green (9px) with bloom & vignette\n"
        "  print      Archival dark ink on warm paper (9px) with subtle micro-grain\n"
        "  editorial  14px editorial charset with mask color & subtle bloom (0.25)";
}

static size_t decode_utf8(const char *s, uint32_t *cp) {
    const unsigned char *p = (const unsigned char *)s;
    if (p[0] < 0x80) {
        *cp = p[0];
        return 1;
    }
    if ((p[0] & 0xE0) == 0xC0 && (p[1] & 0xC0) == 0x80) {
        *cp = ((uint32_t)(p[0] & 0x1F) << 6) | (p[1] & 0x3F);
        return 2;
    }
    if ((p[0] & 0xF0) == 0xE0 && (p[1] & 0xC0) == 0x80 && (p[2] & 0xC0) == 0x80) {
        *cp = ((uint32_t)(p[0] & 0x0F) << 12) | ((uint32_t)(p[1] & 0x3F) << 6) | (p[2] & 0x3F);
        return 3;
    }
    if ((p[0] & 0xF8) == 0xF0 && (p[1] & 0xC0) == 0x80 &&
        (p[2] & 0xC0) == 0x80 && (p[3] & 0xC0) == 0x80) {
        *cp = ((uint32_t)(p[0] & 0x07) << 18) | ((uint32_t)(p[1] & 0x3F) << 12) |
              ((uint32_t)(p[2] & 0x3F) << 6) | (p[3] & 0x3F);
        return 4;
    }
    *cp = 0xFFFD;
    return 1;
}

uint32_t *ma_build_charset(MaCharsetPreset preset, const char *custom, int *out_count) {
    /* STANDARD now includes the full rich 94-char printable ASCII palette
     * (curves c/r/u/n/m/w, loops b/d/p/q, corners L/7/J/V/Y/A, diagonals, punctuation, fills).
     * Flat featureless gradients gently prefer calm shading marks, while shapes & outlines
     * draw from the entire 94-character typographic vocabulary. */
    static const char *SET_STANDARD =
        " .'`^\",:;!~-_=+|/\\()[]{}<>?abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789*#%&@";
    static const char *SET_MINIMAL =
        " .,'`^\":;-~=+*!|/\\()[]{}<>_#%@";
    static const char *SET_EDITORIAL =
        " .'`^\",:;!~-_=+|/\\()[]{}<>?bpdqLJ7YVArcunmwZSKCG1tfjvxzoO0#MW&8%@";
    static const char *SET_BLOCKS =
        " .'`^\",:;~+_-|/\\()[]{}<>*#MW&8%B@ \xE2\x96\x91\xE2\x96\x92\xE2\x96\x93\xE2\x96\x88\xE2\x96\x80\xE2\x96\x84\xE2\x96\x8C\xE2\x96\x90";

    char full_buf[96];
    const char *src = SET_STANDARD;
    if (preset == MA_CHARSET_FULL) {
        for (int c = 32; c <= 126; c++) full_buf[c - 32] = (char)c;
        full_buf[95] = '\0';
        src = full_buf;
    } else if (preset == MA_CHARSET_MINIMAL) {
        src = SET_MINIMAL;
    } else if (preset == MA_CHARSET_EDITORIAL) {
        src = SET_EDITORIAL;
    } else if (preset == MA_CHARSET_BLOCKS) {
        src = SET_BLOCKS;
    } else if (preset == MA_CHARSET_CUSTOM && custom && custom[0] != '\0') {
        src = custom;
    }

    size_t max_chars = strlen(src) + 2;
    uint32_t *cps = malloc(max_chars * sizeof(uint32_t));
    if (!cps) return NULL;

    int count = 0;
    cps[count++] = ' '; /* guarantee space at index 0 */

    const char *p = src;
    while (*p) {
        uint32_t cp = 0;
        size_t adv = decode_utf8(p, &cp);
        p += adv;
        if (cp < 32 || cp == 0xFFFD) continue;
        bool dup = false;
        for (int i = 0; i < count; i++) {
            if (cps[i] == cp) { dup = true; break; }
        }
        if (!dup) {
            cps[count++] = cp;
        }
    }

    if (count < 2) {
        cps[count++] = '@';
    }
    *out_count = count;
    return cps;
}

MaOutputFormat ma_infer_format(const char *path) {
    if (!path) return MA_OUT_PNG;
    const char *dot = strrchr(path, '.');
    if (!dot) return MA_OUT_PNG;
    if (strcasecmp(dot, ".png") == 0) return MA_OUT_PNG;
    if (strcasecmp(dot, ".jpg") == 0 || strcasecmp(dot, ".jpeg") == 0) return MA_OUT_JPEG;
    if (strcasecmp(dot, ".webp") == 0) return MA_OUT_WEBP;
    if (strcasecmp(dot, ".txt") == 0) return MA_OUT_TXT;
    if (strcasecmp(dot, ".ansi") == 0 || strcasecmp(dot, ".ans") == 0) return MA_OUT_ANSI;
    if (strcasecmp(dot, ".svg") == 0) return MA_OUT_SVG;
    if (strcasecmp(dot, ".ppm") == 0) return MA_OUT_PPM;
    if (strcasecmp(dot, ".mp4") == 0) return MA_OUT_MP4;
    if (strcasecmp(dot, ".mkv") == 0) return MA_OUT_MKV;
    if (strcasecmp(dot, ".webm") == 0) return MA_OUT_WEBM;
    if (strcasecmp(dot, ".mov") == 0) return MA_OUT_MOV;
    return MA_OUT_PNG;
}

bool ma_is_video_path(const char *path) {
    if (!path) return false;
    const char *dot = strrchr(path, '.');
    if (!dot) return false;
    return strcasecmp(dot, ".mp4") == 0 || strcasecmp(dot, ".mkv") == 0 ||
           strcasecmp(dot, ".webm") == 0 || strcasecmp(dot, ".mov") == 0 ||
           strcasecmp(dot, ".m4v") == 0 || strcasecmp(dot, ".avi") == 0 ||
           strcasecmp(dot, ".gif") == 0;
}

void ma_detect_screen_size(int *out_w, int *out_h) {
    int best_w = 1920, best_h = 1080;
#ifdef __linux__
    DIR *d = opendir("/sys/class/drm");
    if (d) {
        struct dirent *ent;
        while ((ent = readdir(d)) != NULL) {
            if (strncmp(ent->d_name, "card", 4) != 0) continue;
            if (!strchr(ent->d_name, '-')) continue;

            char path[512];
            snprintf(path, sizeof(path), "/sys/class/drm/%s/status", ent->d_name);
            FILE *fs = fopen(path, "r");
            if (!fs) continue;
            char status[64] = {0};
            if (fgets(status, sizeof(status), fs)) {
                fclose(fs);
                if (strncmp(status, "connected", 9) != 0) continue;
            } else {
                fclose(fs);
                continue;
            }

            snprintf(path, sizeof(path), "/sys/class/drm/%s/modes", ent->d_name);
            FILE *fm = fopen(path, "r");
            if (!fm) continue;
            char mode[64] = {0};
            if (fgets(mode, sizeof(mode), fm)) {
                int w = 0, h = 0;
                if (sscanf(mode, "%dx%d", &w, &h) == 2 && w >= 320 && h >= 200) {
                    best_w = w;
                    best_h = h;
                    fclose(fm);
                    break;
                }
            }
            fclose(fm);
        }
        closedir(d);
    }
#elif defined(_WIN32)
    int w = GetSystemMetrics(SM_CXSCREEN);
    int h = GetSystemMetrics(SM_CYSCREEN);
    if (w >= 320 && h >= 200) {
        best_w = w;
        best_h = h;
    }
#endif
    *out_w = best_w;
    *out_h = best_h;
}
