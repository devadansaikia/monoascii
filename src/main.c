#include "monoascii.h"

#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <direct.h>
#include <windows.h>
#define strcasecmp _stricmp
#define strncasecmp _strnicmp
#else
#include <dirent.h>
#include <strings.h>
#endif

#define MONOASCII_VERSION "0.1.0"

static void print_usage(const char *prog) {
    printf(
        "monoascii %s - Lightweight local monochrome ASCII wallpaper engine\n\n"
        "Usage:\n"
        "  %s <input> [output] [options]\n"
        "  %s --batch <input_dir> --outdir <out_dir> [options]\n\n"
        "Core Options:\n"
        "  -o, --output <path>       Output path (.png .jpg .webp .svg .txt .ansi .ppm)\n"
        "  -s, --size <WxH|auto>     Target resolution (default: auto-detected screen)\n"
        "  -p, --preset <name>       Preset: wallpaper crisp fine bold etching crt print editorial\n"
        "  -t, --theme <name>        Monochrome theme (see --list-themes)\n"
        "  -m, --mode <name>         auto | hybrid | pure | tonal | edge | ink\n"
        "      --fg <#RRGGBB>        Foreground ink hex color\n"
        "      --bg <#RRGGBB>        Background hex color\n"
        "      --color <mode>        none | vivid (peak-norm cell) | mask (per-pixel stencil) (default: none)\n"
        "      --color-sat <f>       Color saturation 0..2 (default: 1.15 for vivid/mask)\n"
        "      --invert              Flip ink polarity\n\n"
        "Typography & Grid:\n"
        "  -f, --font <name|path>    Monospace font (default: JetBrains Mono / monospace)\n"
        "      --font-size <px>      Glyph pixel height (default: 10)\n"
        "      --cols <N>            Target columns (overrides --font-size)\n"
        "      --line-height <f>     Row tightness multiplier (default: 0.90)\n"
        "  -c, --charset <name>      standard | full | minimal | editorial | blocks\n"
        "      --chars <str>         Custom character set string\n\n"
        "Framing & Image Tuning:\n"
        "      --fit <mode>          cover | contain | stretch (default: cover)\n"
        "      --gravity <pos>       center | top | bottom | left | right\n"
        "      --focus <x,y>         Normalized focal point 0..1,0..1\n"
        "      --contrast <f>        Contrast multiplier (default: 1.06)\n"
        "      --brightness <f>      Brightness offset -0.5..0.5 (default: 0.0)\n"
        "      --gamma <f>           Tone gamma (default: 1.0)\n"
        "      --auto | --no-auto    Per-image auto exposure/contrast calibration (default: on)\n"
        "      --clahe <f>           Local contrast blend 0..1 (default: 0.22)\n"
        "      --sharpness <f>       Pre-quantize unsharp boost 0..1.5 (default: 0.42)\n"
        "      --dither <f>          Edge-aware error diffusion 0..1 (default: 0.42)\n"
        "      --shape <f>           Sub-cell structural match weight (default: 0.95)\n"
        "      --edge <f>            Directional orientation weight (default: 1.15)\n"
        "      --floor <f>           Min fg opacity floor 0..1 (default: 0.04)\n"
        "      --black-floor <f>     Pure black preservation toe 0..0.4 (default: 0.045)\n"
        "      --edge-focus <f>      Outline priority over fill 0..1 (default: 0.72)\n"
        "      --edge-boost <f>      Extra opacity boost on edges 0..1 (default: 0.65)\n\n"
        "Finish Effects & Output:\n"
        "      --vignette <f>        Subtle corner vignette 0..1 (default: 0.0)\n"
        "      --bloom <f>           Hue-preserving phosphor glow 0..1 (default: 0.0)\n"
        "      --grain <f>           Monochrome micro-grain 0..1 (default: 0.0)\n"
        "      --format <fmt>        auto | png | jpg | webp | svg | txt | ansi | ppm | mp4 | mkv | webm | mov\n"
        "      --quality <1..100>    JPEG quality (default: 95)\n"
        "      --threads <N>         Worker threads (0 = auto CPU cores)\n"
        "      --crf <0..51>         Video CRF quality (default: 31)\n"
        "      --video-preset <name> Video encoder preset (default: fast)\n"
        "      --video-codec <name>  Video encoder codec (default: libx264)\n"
        "      --pix-fmt <fmt>       Video pixel format: yuv420p | yuv444p (default: yuv420p)\n"
        "      --temporal <0..1>     Temporal cell stability / anti-flicker (default: 0.75)\n"
        "      --motion-boost <0..1> Dynamic moving edge clarity boost (default: 0.65)\n"
        "      --no-audio            Drop audio stream on video conversion\n"
        "      --batch <dir>         Convert all images/videos inside directory\n"
        "      --outdir <dir>        Output directory for --batch (required with --batch)\n"
        "      --preview             Print ANSI preview to terminal\n"
        "      --list-themes         Show built-in monochrome palettes\n"
        "      --list-presets        Show built-in rendering presets\n"
        "  -v, --verbose             Print pipeline timings and dimensions\n"
        "  -h, --help                Show help\n"
        "      --version             Show version\n",
        MONOASCII_VERSION, prog, prog);
}

static bool parse_hex_rgb(const char *s, uint8_t rgb[3]) {
    if (!s) return false;
    if (s[0] == '#') s++;
    if (strlen(s) != 6) return false;
    for (int i = 0; i < 6; i++) {
        if (!isxdigit((unsigned char)s[i])) return false;
    }
    unsigned int r = 0, g = 0, b = 0;
    if (sscanf(s, "%02x%02x%02x", &r, &g, &b) != 3) return false;
    rgb[0] = (uint8_t)r;
    rgb[1] = (uint8_t)g;
    rgb[2] = (uint8_t)b;
    return true;
}

static bool parse_float(const char *s, float *out) {
    if (!s || !s[0]) return false;
    char *end = NULL;
    float v = strtof(s, &end);
    if (end == s || *end != '\0') return false;
    *out = v;
    return true;
}

static bool parse_int(const char *s, int *out) {
    if (!s || !s[0]) return false;
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (end == s || *end != '\0') return false;
    *out = (int)v;
    return true;
}

static const char *mode_name(MaRenderMode m) {
    switch (m) {
    case MA_MODE_AUTO:   return "auto";
    case MA_MODE_HYBRID: return "hybrid";
    case MA_MODE_PURE:   return "pure";
    case MA_MODE_TONAL:  return "tonal";
    case MA_MODE_EDGE:   return "edge";
    case MA_MODE_INK:    return "ink";
    default:             return "unknown";
    }
}

static bool is_image_ext(const char *name) {
    const char *dot = strrchr(name, '.');
    if (!dot) return false;
    return strcasecmp(dot, ".png") == 0 || strcasecmp(dot, ".jpg") == 0 ||
           strcasecmp(dot, ".jpeg") == 0 || strcasecmp(dot, ".webp") == 0 ||
           strcasecmp(dot, ".bmp") == 0 || strcasecmp(dot, ".ppm") == 0 ||
           strcasecmp(dot, ".pgm") == 0;
}

static void default_out_name(const char *in_path, char *out, size_t cap, const char *ext) {
    const char *slash = strrchr(in_path, '/');
    const char *base = slash ? slash + 1 : in_path;
    const char *dot = strrchr(base, '.');
    size_t stem_len = dot ? (size_t)(dot - base) : strlen(base);
    if (stem_len == 0) stem_len = strlen(base);
    snprintf(out, cap, "%.*s-ascii.%s", (int)stem_len, base, ext);
}

static const char *ext_for_fmt(MaOutputFormat fmt) {
    switch (fmt) {
    case MA_OUT_JPEG: return "jpg";
    case MA_OUT_WEBP: return "webp";
    case MA_OUT_TXT:  return "txt";
    case MA_OUT_ANSI: return "ansi";
    case MA_OUT_SVG:  return "svg";
    case MA_OUT_PPM:  return "ppm";
    case MA_OUT_MP4:  return "mp4";
    case MA_OUT_MKV:  return "mkv";
    case MA_OUT_WEBM: return "webm";
    case MA_OUT_MOV:  return "mov";
    default:          return "png";
    }
}

static bool is_video_fmt(MaOutputFormat fmt) {
    return fmt == MA_OUT_MP4 || fmt == MA_OUT_MKV || fmt == MA_OUT_WEBM || fmt == MA_OUT_MOV;
}

typedef struct {
    char name[256];
    bool is_link;
    bool is_vid;
#ifndef _WIN32
    dev_t dev;
    ino_t ino;
#endif
} BatchEntry;

static int cmp_batch_entry(const void *a, const void *b) {
    const BatchEntry *ea = (const BatchEntry *)a;
    const BatchEntry *eb = (const BatchEntry *)b;
    if (ea->is_link != eb->is_link) return ea->is_link ? 1 : -1;
    return strcmp(ea->name, eb->name);
}

static int run_batch(const char *in_dir, const char *out_dir, const MaConfig *cfg) {
#ifdef _WIN32
    _mkdir(out_dir);
#else
    mkdir(out_dir, 0755);
#endif
    size_t count = 0, cap = 32;
    BatchEntry *entries = malloc(cap * sizeof(*entries));
    if (!entries) return 1;

    int ok_cnt = 0, fail_cnt = 0;

#ifdef _WIN32
    char pattern[1024];
    snprintf(pattern, sizeof(pattern), "%s\\*", in_dir);
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(pattern, &fd);
    if (h == INVALID_HANDLE_VALUE) {
        free(entries);
        fprintf(stderr, "error: cannot open directory '%s'\n", in_dir);
        return 1;
    }
    do {
        if (fd.cFileName[0] == '.') continue;
        if ((fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0) continue;
        bool is_vid = ma_is_video_path(fd.cFileName);
        if (!is_vid && !is_image_ext(fd.cFileName)) continue;

        if (count == cap) {
            size_t ncap = cap * 2;
            BatchEntry *tmp = realloc(entries, ncap * sizeof(*entries));
            if (!tmp) break;
            entries = tmp;
            cap = ncap;
        }
        BatchEntry *be = &entries[count++];
        snprintf(be->name, sizeof(be->name), "%s", fd.cFileName);
        be->is_link = (fd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0;
        be->is_vid = is_vid;
    } while (FindNextFileA(h, &fd));
    FindClose(h);
#else
    DIR *d = opendir(in_dir);
    if (!d) {
        free(entries);
        fprintf(stderr, "error: cannot open directory '%s': %s\n", in_dir, strerror(errno));
        return 1;
    }

    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (ent->d_name[0] == '.') continue;
        bool is_vid = ma_is_video_path(ent->d_name);
        if (!is_vid && !is_image_ext(ent->d_name)) continue;

        char in_path[1024];
        snprintf(in_path, sizeof(in_path), "%s/%s", in_dir, ent->d_name);

        struct stat lst, st;
        bool is_link = (lstat(in_path, &lst) == 0 && S_ISLNK(lst.st_mode));
        if (stat(in_path, &st) != 0 || !S_ISREG(st.st_mode)) {
            fprintf(stderr, "warn: skipping '%s' (%s)\n", in_path, strerror(errno));
            fail_cnt++;
            continue;
        }

        if (count == cap) {
            size_t ncap = cap * 2;
            BatchEntry *tmp = realloc(entries, ncap * sizeof(*entries));
            if (!tmp) break;
            entries = tmp;
            cap = ncap;
        }
        BatchEntry *be = &entries[count++];
        snprintf(be->name, sizeof(be->name), "%s", ent->d_name);
        be->is_link = is_link;
        be->is_vid = is_vid;
        be->dev = st.st_dev;
        be->ino = st.st_ino;
    }
    closedir(d);
#endif

    qsort(entries, count, sizeof(*entries), cmp_batch_entry);

    for (size_t i = 0; i < count; i++) {
#ifndef _WIN32
        bool dup = false;
        for (size_t j = 0; j < i; j++) {
            if (entries[j].dev == entries[i].dev && entries[j].ino == entries[i].ino) {
                dup = true;
                break;
            }
        }
        if (dup) continue;
#endif

        char in_path[1024], out_path[1024], out_name[512];
        snprintf(in_path, sizeof(in_path), "%s/%s", in_dir, entries[i].name);

        const char *ext = (cfg->out_format != MA_OUT_AUTO)
            ? ext_for_fmt(cfg->out_format)
            : (entries[i].is_vid ? "mp4" : "png");
        default_out_name(entries[i].name, out_name, sizeof(out_name), ext);
        snprintf(out_path, sizeof(out_path), "%s/%s", out_dir, out_name);

        MaStats stats = {0};
        MaError err = (entries[i].is_vid || is_video_fmt(cfg->out_format))
            ? ma_process_video(in_path, out_path, cfg, &stats)
            : ma_process_file(in_path, out_path, cfg, &stats);
        if (err == MA_OK) {
            ok_cnt++;
            if (stats.frames > 0) {
                printf("[%d] %s -> %s (%dx%d @ %.2ffps, %d frames, %.1f ms/f, %.2f MB -> %.2f MB)\n",
                       ok_cnt, entries[i].name, out_path, stats.out_w, stats.out_h,
                       stats.fps, stats.frames, stats.total_ms / stats.frames,
                       (double)stats.src_bytes / (1024.0 * 1024.0),
                       (double)stats.out_bytes / (1024.0 * 1024.0));
            } else {
                printf("[%d] %s -> %s (%dx%d, %dx%d cells, mode=%s, %.1f ms)\n",
                       ok_cnt, entries[i].name, out_path, stats.out_w, stats.out_h,
                       stats.cols, stats.rows, mode_name(stats.resolved_mode), stats.total_ms);
            }
        } else {
            fail_cnt++;
            fprintf(stderr, "warn: failed '%s': %s\n", in_path, ma_strerror(err));
        }
    }
    free(entries);
    printf("Batch complete: %d succeeded, %d failed/skipped.\n", ok_cnt, fail_cnt);
    return (ok_cnt > 0 && fail_cnt == 0) ? 0 : (ok_cnt == 0 ? 1 : 0);
}

int main(int argc, char **argv) {
    MaConfig cfg;
    ma_config_default(&cfg);

    const char *in_path = NULL;
    const char *out_path = NULL;
    const char *batch_dir = NULL;
    const char *out_dir = NULL;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        #define NEED_ARG() do { \
            if (i + 1 >= argc) { \
                fprintf(stderr, "error: missing value for '%s'\n", a); \
                return 2; \
            } \
        } while (0)

        if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (strcmp(a, "--version") == 0) {
            printf("monoascii %s\n", MONOASCII_VERSION);
            return 0;
        } else if (strcmp(a, "--list-themes") == 0) {
            size_t n = 0;
            const MaTheme *t = ma_list_themes(&n);
            for (size_t k = 0; k < n; k++) {
                printf("  %-10s fg=#%02x%02x%02x bg=#%02x%02x%02x  %s\n",
                       t[k].name,
                       t[k].fg[0], t[k].fg[1], t[k].fg[2],
                       t[k].bg[0], t[k].bg[1], t[k].bg[2],
                       t[k].description);
            }
            return 0;
        } else if (strcmp(a, "--list-presets") == 0) {
            printf("%s\n", ma_preset_help());
            return 0;
        } else if (strcmp(a, "-o") == 0 || strcmp(a, "--output") == 0) {
            NEED_ARG();
            out_path = argv[++i];
        } else if (strcmp(a, "--batch") == 0) {
            NEED_ARG();
            batch_dir = argv[++i];
        } else if (strcmp(a, "--outdir") == 0) {
            NEED_ARG();
            out_dir = argv[++i];
        } else if (strcmp(a, "-s") == 0 || strcmp(a, "--size") == 0) {
            NEED_ARG();
            const char *s = argv[++i];
            if (strcasecmp(s, "auto") == 0) {
                cfg.width = 0; cfg.height = 0;
            } else {
                int w = 0, h = 0;
                if (sscanf(s, "%dx%d", &w, &h) != 2 && sscanf(s, "%dX%d", &w, &h) != 2) {
                    fprintf(stderr, "error: invalid --size '%s' (expected WxH or auto)\n", s);
                    return 2;
                }
                if (w < 64 || h < 64 || w > 16384 || h > 16384) {
                    fprintf(stderr, "error: --size out of range 64..16384\n");
                    return 2;
                }
                cfg.width = w; cfg.height = h;
            }
        } else if (strcmp(a, "-p") == 0 || strcmp(a, "--preset") == 0) {
            NEED_ARG();
            const char *p = argv[++i];
            if (!ma_apply_preset(&cfg, p)) {
                fprintf(stderr, "error: unknown preset '%s'\n%s\n", p, ma_preset_help());
                return 2;
            }
        } else if (strcmp(a, "-t") == 0 || strcmp(a, "--theme") == 0) {
            NEED_ARG();
            const char *tname = argv[++i];
            const MaTheme *t = ma_find_theme(tname);
            if (!t) {
                fprintf(stderr, "error: unknown theme '%s' (run --list-themes)\n", tname);
                return 2;
            }
            memcpy(cfg.fg, t->fg, 3);
            memcpy(cfg.bg, t->bg, 3);
        } else if (strcmp(a, "-m") == 0 || strcmp(a, "--mode") == 0) {
            NEED_ARG();
            const char *m = argv[++i];
            if (strcasecmp(m, "auto") == 0) cfg.mode = MA_MODE_AUTO;
            else if (strcasecmp(m, "hybrid") == 0) cfg.mode = MA_MODE_HYBRID;
            else if (strcasecmp(m, "pure") == 0 || strcasecmp(m, "binary") == 0) cfg.mode = MA_MODE_PURE;
            else if (strcasecmp(m, "tonal") == 0) cfg.mode = MA_MODE_TONAL;
            else if (strcasecmp(m, "edge") == 0 || strcasecmp(m, "sketch") == 0) cfg.mode = MA_MODE_EDGE;
            else if (strcasecmp(m, "ink") == 0) cfg.mode = MA_MODE_INK;
            else {
                fprintf(stderr, "error: unknown mode '%s'\n", m);
                return 2;
            }
        } else if (strcmp(a, "--fg") == 0) {
            NEED_ARG();
            if (!parse_hex_rgb(argv[++i], cfg.fg)) {
                fprintf(stderr, "error: --fg wants #RRGGBB\n");
                return 2;
            }
        } else if (strcmp(a, "--bg") == 0) {
            NEED_ARG();
            if (!parse_hex_rgb(argv[++i], cfg.bg)) {
                fprintf(stderr, "error: --bg wants #RRGGBB\n");
                return 2;
            }
        } else if (strcmp(a, "--color") == 0) {
            NEED_ARG();
            const char *cm = argv[++i];
            if (strcasecmp(cm, "none") == 0) cfg.color_mode = MA_COLOR_NONE;
            else if (strcasecmp(cm, "vivid") == 0) cfg.color_mode = MA_COLOR_VIVID;
            else if (strcasecmp(cm, "mask") == 0) cfg.color_mode = MA_COLOR_MASK;
            else { fprintf(stderr, "error: --color must be none, vivid, or mask\n"); return 2; }
        } else if (strcmp(a, "--color-sat") == 0) {
            NEED_ARG();
            if (!parse_float(argv[++i], &cfg.color_sat) || cfg.color_sat < 0.0f || cfg.color_sat > 2.0f) {
                fprintf(stderr, "error: --color-sat must be 0..2\n");
                return 2;
            }
        } else if (strcmp(a, "--invert") == 0) {
            cfg.invert = !cfg.invert;
        } else if (strcmp(a, "-f") == 0 || strcmp(a, "--font") == 0) {
            NEED_ARG();
            cfg.font_name = argv[++i];
        } else if (strcmp(a, "--font-size") == 0) {
            NEED_ARG();
            if (!parse_int(argv[++i], &cfg.font_size) || cfg.font_size < 5 || cfg.font_size > 128) {
                fprintf(stderr, "error: --font-size must be 5..128\n");
                return 2;
            }
            cfg.cols = 0;
        } else if (strcmp(a, "--cols") == 0) {
            NEED_ARG();
            if (!parse_int(argv[++i], &cfg.cols) || cfg.cols < 16 || cfg.cols > 1000) {
                fprintf(stderr, "error: --cols must be 16..1000\n");
                return 2;
            }
        } else if (strcmp(a, "--line-height") == 0) {
            NEED_ARG();
            if (!parse_float(argv[++i], &cfg.line_height) || cfg.line_height < 0.6f || cfg.line_height > 2.5f) {
                fprintf(stderr, "error: --line-height must be 0.6..2.5\n");
                return 2;
            }
        } else if (strcmp(a, "-c") == 0 || strcmp(a, "--charset") == 0) {
            NEED_ARG();
            const char *c = argv[++i];
            if (strcasecmp(c, "standard") == 0) cfg.charset = MA_CHARSET_STANDARD;
            else if (strcasecmp(c, "full") == 0) cfg.charset = MA_CHARSET_FULL;
            else if (strcasecmp(c, "minimal") == 0) cfg.charset = MA_CHARSET_MINIMAL;
            else if (strcasecmp(c, "editorial") == 0) cfg.charset = MA_CHARSET_EDITORIAL;
            else if (strcasecmp(c, "blocks") == 0) cfg.charset = MA_CHARSET_BLOCKS;
            else {
                fprintf(stderr, "error: unknown charset '%s'\n", c);
                return 2;
            }
        } else if (strcmp(a, "--chars") == 0) {
            NEED_ARG();
            cfg.charset = MA_CHARSET_CUSTOM;
            cfg.custom_chars = argv[++i];
        } else if (strcmp(a, "--fit") == 0) {
            NEED_ARG();
            const char *f = argv[++i];
            if (strcasecmp(f, "cover") == 0) cfg.fit = MA_FIT_COVER;
            else if (strcasecmp(f, "contain") == 0) cfg.fit = MA_FIT_CONTAIN;
            else if (strcasecmp(f, "stretch") == 0) cfg.fit = MA_FIT_STRETCH;
            else { fprintf(stderr, "error: unknown fit '%s'\n", f); return 2; }
        } else if (strcmp(a, "--gravity") == 0) {
            NEED_ARG();
            const char *g = argv[++i];
            if (strcasecmp(g, "center") == 0) cfg.gravity = MA_GRAVITY_CENTER;
            else if (strcasecmp(g, "top") == 0) cfg.gravity = MA_GRAVITY_TOP;
            else if (strcasecmp(g, "bottom") == 0) cfg.gravity = MA_GRAVITY_BOTTOM;
            else if (strcasecmp(g, "left") == 0) cfg.gravity = MA_GRAVITY_LEFT;
            else if (strcasecmp(g, "right") == 0) cfg.gravity = MA_GRAVITY_RIGHT;
            else { fprintf(stderr, "error: unknown gravity '%s'\n", g); return 2; }
        } else if (strcmp(a, "--focus") == 0) {
            NEED_ARG();
            float fx = 0.5f, fy = 0.5f;
            if (sscanf(argv[++i], "%f,%f", &fx, &fy) != 2 || fx < 0.0f || fx > 1.0f || fy < 0.0f || fy > 1.0f) {
                fprintf(stderr, "error: --focus wants x,y in 0..1\n");
                return 2;
            }
            cfg.focus_x = fx; cfg.focus_y = fy;
        } else if (strcmp(a, "--contrast") == 0) {
            NEED_ARG(); if (!parse_float(argv[++i], &cfg.contrast)) return 2;
        } else if (strcmp(a, "--brightness") == 0) {
            NEED_ARG(); if (!parse_float(argv[++i], &cfg.brightness)) return 2;
        } else if (strcmp(a, "--gamma") == 0) {
            NEED_ARG(); if (!parse_float(argv[++i], &cfg.gamma) || cfg.gamma <= 0.05f) return 2;
        } else if (strcmp(a, "--auto") == 0) {
            cfg.auto_tone = true;
        } else if (strcmp(a, "--no-auto") == 0) {
            cfg.auto_tone = false;
        } else if (strcmp(a, "--clahe") == 0) {
            NEED_ARG(); if (!parse_float(argv[++i], &cfg.clahe)) return 2;
        } else if (strcmp(a, "--sharpness") == 0) {
            NEED_ARG(); if (!parse_float(argv[++i], &cfg.sharpness)) return 2;
        } else if (strcmp(a, "--dither") == 0) {
            NEED_ARG(); if (!parse_float(argv[++i], &cfg.dither)) return 2;
        } else if (strcmp(a, "--shape") == 0) {
            NEED_ARG(); if (!parse_float(argv[++i], &cfg.shape_weight)) return 2;
        } else if (strcmp(a, "--edge") == 0) {
            NEED_ARG(); if (!parse_float(argv[++i], &cfg.edge_weight)) return 2;
        } else if (strcmp(a, "--floor") == 0) {
            NEED_ARG(); if (!parse_float(argv[++i], &cfg.tone_floor)) return 2;
        } else if (strcmp(a, "--black-floor") == 0) {
            NEED_ARG(); if (!parse_float(argv[++i], &cfg.black_floor)) return 2;
        } else if (strcmp(a, "--edge-focus") == 0) {
            NEED_ARG(); if (!parse_float(argv[++i], &cfg.edge_focus)) return 2;
        } else if (strcmp(a, "--edge-boost") == 0) {
            NEED_ARG(); if (!parse_float(argv[++i], &cfg.edge_boost)) return 2;
        } else if (strcmp(a, "--vignette") == 0) {
            NEED_ARG(); if (!parse_float(argv[++i], &cfg.vignette)) return 2;
        } else if (strcmp(a, "--bloom") == 0) {
            NEED_ARG(); if (!parse_float(argv[++i], &cfg.bloom)) return 2;
        } else if (strcmp(a, "--grain") == 0) {
            NEED_ARG(); if (!parse_float(argv[++i], &cfg.grain)) return 2;
        } else if (strcmp(a, "--format") == 0) {
            NEED_ARG();
            const char *f = argv[++i];
            if (strcasecmp(f, "auto") == 0) cfg.out_format = MA_OUT_AUTO;
            else if (strcasecmp(f, "png") == 0) cfg.out_format = MA_OUT_PNG;
            else if (strcasecmp(f, "jpg") == 0 || strcasecmp(f, "jpeg") == 0) cfg.out_format = MA_OUT_JPEG;
            else if (strcasecmp(f, "webp") == 0) cfg.out_format = MA_OUT_WEBP;
            else if (strcasecmp(f, "txt") == 0) cfg.out_format = MA_OUT_TXT;
            else if (strcasecmp(f, "ansi") == 0) cfg.out_format = MA_OUT_ANSI;
            else if (strcasecmp(f, "svg") == 0) cfg.out_format = MA_OUT_SVG;
            else if (strcasecmp(f, "ppm") == 0) cfg.out_format = MA_OUT_PPM;
            else if (strcasecmp(f, "mp4") == 0) cfg.out_format = MA_OUT_MP4;
            else if (strcasecmp(f, "mkv") == 0) cfg.out_format = MA_OUT_MKV;
            else if (strcasecmp(f, "webm") == 0) cfg.out_format = MA_OUT_WEBM;
            else if (strcasecmp(f, "mov") == 0) cfg.out_format = MA_OUT_MOV;
            else { fprintf(stderr, "error: unknown format '%s'\n", f); return 2; }
        } else if (strcmp(a, "--quality") == 0) {
            NEED_ARG();
            if (!parse_int(argv[++i], &cfg.jpeg_quality) || cfg.jpeg_quality < 1 || cfg.jpeg_quality > 100) {
                fprintf(stderr, "error: --quality must be 1..100\n");
                return 2;
            }
        } else if (strcmp(a, "--threads") == 0) {
            NEED_ARG();
            if (!parse_int(argv[++i], &cfg.threads) || cfg.threads < 0 || cfg.threads > 64) {
                fprintf(stderr, "error: --threads must be 0..64\n");
                return 2;
            }
        } else if (strcmp(a, "--crf") == 0) {
            NEED_ARG();
            if (!parse_int(argv[++i], &cfg.video_crf) || cfg.video_crf < 0 || cfg.video_crf > 51) {
                fprintf(stderr, "error: --crf must be 0..51\n");
                return 2;
            }
        } else if (strcmp(a, "--video-preset") == 0) {
            NEED_ARG(); cfg.video_preset = argv[++i];
        } else if (strcmp(a, "--video-codec") == 0) {
            NEED_ARG(); cfg.video_codec = argv[++i];
        } else if (strcmp(a, "--pix-fmt") == 0) {
            NEED_ARG();
            const char *pf = argv[++i];
            if (strcmp(pf, "yuv420p") != 0 && strcmp(pf, "yuv444p") != 0) {
                fprintf(stderr, "error: --pix-fmt must be yuv420p or yuv444p\n");
                return 2;
            }
            cfg.video_pix_fmt = pf;
        } else if (strcmp(a, "--temporal") == 0) {
            NEED_ARG(); if (!parse_float(argv[++i], &cfg.temporal_stability)) return 2;
        } else if (strcmp(a, "--motion-boost") == 0) {
            NEED_ARG(); if (!parse_float(argv[++i], &cfg.motion_boost)) return 2;
        } else if (strcmp(a, "--no-audio") == 0) {
            cfg.no_audio = true;
        } else if (strcmp(a, "--preview") == 0) {
            cfg.preview_ansi = true;
        } else if (strcmp(a, "-v") == 0 || strcmp(a, "--verbose") == 0) {
            cfg.verbose = true;
        } else if (a[0] == '-' && a[1] != '\0') {
            fprintf(stderr, "error: unknown option '%s'\n", a);
            return 2;
        } else if (!in_path) {
            in_path = a;
        } else if (!out_path) {
            out_path = a;
        } else {
            fprintf(stderr, "error: unexpected positional argument '%s'\n", a);
            return 2;
        }
        #undef NEED_ARG
    }

    if (batch_dir) {
        if (!out_dir) {
            fprintf(stderr, "error: --batch requires --outdir <dir>\n");
            return 2;
        }
        return run_batch(batch_dir, out_dir, &cfg);
    }

    if (!in_path) {
        print_usage(argv[0]);
        return 2;
    }

    bool video_mode = ma_is_video_path(in_path) ||
                      (out_path && ma_is_video_path(out_path)) ||
                      is_video_fmt(cfg.out_format);

    char out_buf[1024];
    if (!out_path) {
        if (cfg.preview_ansi && cfg.out_format == MA_OUT_AUTO && !video_mode) {
            /* Preview-only quick mode without writing disk file */
            cfg.out_format = MA_OUT_ANSI;
            out_path = "-";
            cfg.preview_ansi = false;
        } else {
            const char *ext = (cfg.out_format != MA_OUT_AUTO)
                ? ext_for_fmt(cfg.out_format)
                : (video_mode ? "mp4" : "png");
            default_out_name(in_path, out_buf, sizeof(out_buf), ext);
            out_path = out_buf;
        }
    }

    MaStats stats = {0};
    MaError err = video_mode
        ? ma_process_video(in_path, out_path, &cfg, &stats)
        : ma_process_file(in_path, out_path, &cfg, &stats);
    if (err != MA_OK) {
        fprintf(stderr, "error: %s (%s -> %s)\n", ma_strerror(err), in_path, out_path);
        return 1;
    }

    if (cfg.verbose || strcmp(out_path, "-") != 0) {
        if (video_mode && stats.frames > 0) {
            double proc_fps = (stats.total_ms > 0.0) ? ((double)stats.frames * 1000.0 / stats.total_ms) : 0.0;
            double compute_ms = stats.prep_ms + stats.match_ms + stats.render_ms;
            double compute_fps = (compute_ms > 0.0) ? ((double)stats.frames * 1000.0 / compute_ms) : 0.0;
            double skip_pct = (stats.total_cells > 0)
                ? (100.0 * (double)stats.skipped_cells / (double)stats.total_cells)
                : 0.0;
            fprintf(stderr,
                    "%s  %dx%d@%.2ffps (%d frames)  %dx%d cells (%dx%dpx)  mode=%s  %.2f s (wall=%.1f fps, compute=%.1f fps, skip=%.1f%%, %.2fMB->%.2fMB)",
                    out_path, stats.out_w, stats.out_h, stats.fps, stats.frames,
                    stats.cols, stats.rows, stats.cell_w, stats.cell_h,
                    mode_name(stats.resolved_mode),
                    stats.total_ms / 1000.0, proc_fps, compute_fps, skip_pct,
                    (double)stats.src_bytes / (1024.0 * 1024.0),
                    (double)stats.out_bytes / (1024.0 * 1024.0));
            if (cfg.verbose) {
                fprintf(stderr,
                        " [dec_wait=%.1fms/f prep=%.2fms/f match=%.2fms/f render=%.2fms/f enc_wait=%.1fms/f]",
                        stats.decode_ms / stats.frames,
                        stats.prep_ms / stats.frames,
                        stats.match_ms / stats.frames,
                        stats.render_ms / stats.frames,
                        stats.encode_ms / stats.frames);
            }
            fputc('\n', stderr);
        } else {
            fprintf(stderr,
                    "%s  %dx%d  %dx%d cells (%dx%dpx)  mode=%s  %.1f ms",
                    out_path, stats.out_w, stats.out_h, stats.cols, stats.rows,
                    stats.cell_w, stats.cell_h, mode_name(stats.resolved_mode), stats.total_ms);
            if (cfg.verbose) {
                fprintf(stderr,
                        " [decode=%.1f prep=%.1f match=%.1f render=%.1f encode=%.1f]",
                        stats.decode_ms, stats.prep_ms, stats.match_ms,
                        stats.render_ms, stats.encode_ms);
            }
            fputc('\n', stderr);
        }
    }
    return 0;
}
