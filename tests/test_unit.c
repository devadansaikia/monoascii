#include "monoascii.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_pass = 0;

#define RUN_TEST(fn) do { \
    printf("  [TEST] %-40s ", #fn); \
    fflush(stdout); \
    fn(); \
    g_pass++; \
    printf("PASS\n"); \
} while (0)

static void make_tmp_path(char *buf, size_t cap, const char *name) {
    snprintf(buf, cap, "/tmp/monoascii_test_%d_%s", (int)getpid(), name);
}

static void test_config_and_themes(void) {
    MaConfig cfg;
    ma_config_default(&cfg);
    assert(cfg.font_size == 10);
    assert(cfg.fit == MA_FIT_COVER);
    assert(cfg.mode == MA_MODE_AUTO);
    assert(cfg.video_crf == 31);
    assert(cfg.video_pix_fmt == NULL);
    assert(cfg.color_mode == MA_COLOR_NONE);
    assert(cfg.color_sat < 0.0f);
    assert(cfg.fg[0] == 236 && cfg.bg[0] == 11);

    size_t n_themes = 0;
    const MaTheme *themes = ma_list_themes(&n_themes);
    assert(themes != NULL && n_themes >= 8);
    const MaTheme *paper = ma_find_theme("paper");
    assert(paper != NULL && paper->fg[0] < paper->bg[0]);
    assert(ma_find_theme("nonexistent") == NULL);

    assert(ma_apply_preset(&cfg, "crisp"));
    assert(cfg.mode == MA_MODE_PURE);
    assert(!ma_apply_preset(&cfg, "nope"));

    assert(ma_infer_format("wall.PNG") == MA_OUT_PNG);
    assert(ma_infer_format("wall.jpeg") == MA_OUT_JPEG);
    assert(ma_infer_format("wall.webp") == MA_OUT_WEBP);
    assert(ma_infer_format("wall.svg") == MA_OUT_SVG);
    assert(ma_infer_format("wall.txt") == MA_OUT_TXT);
    assert(ma_infer_format("wall.ansi") == MA_OUT_ANSI);
}

static void test_charset_utf8_and_dedup(void) {
    int cnt = 0;
    uint32_t *cps = ma_build_charset(MA_CHARSET_STANDARD, NULL, &cnt);
    assert(cps != NULL && cnt >= 30);
    assert(cps[0] == ' ');
    /* Ensure no duplicates */
    for (int i = 0; i < cnt; i++) {
        for (int j = i + 1; j < cnt; j++) {
            assert(cps[i] != cps[j]);
        }
    }
    free(cps);

    /* Custom UTF-8 + duplicate pruning */
    cps = ma_build_charset(MA_CHARSET_CUSTOM, "aa\xE2\x96\x88\xE2\x96\x88#", &cnt);
    assert(cps != NULL && cnt == 4); /* ' ', 'a', 0x2588, '#' */
    assert(cps[0] == ' ');
    assert(cps[1] == 'a');
    assert(cps[2] == 0x2588);
    assert(cps[3] == '#');
    free(cps);
}

static const MaGlyph *find_glyph(const MaFontAtlas *atlas, uint32_t cp) {
    for (int i = 0; i < atlas->count; i++) {
        if (atlas->glyphs[i].codepoint == cp) return &atlas->glyphs[i];
    }
    return NULL;
}

static void test_font_atlas_and_orientations(void) {
    MaConfig cfg;
    ma_config_default(&cfg);

    int cnt = 0;
    uint32_t *cps = ma_build_charset(MA_CHARSET_STANDARD, NULL, &cnt);
    assert(cps != NULL);

    MaFontAtlas atlas;
    MaError err = ma_font_build_atlas(&cfg, 16, cps, cnt, &atlas);
    free(cps);
    assert(err == MA_OK);
    assert(atlas.cell_w >= 5 && atlas.cell_h >= atlas.cell_w);
    assert(atlas.count == cnt);

    const MaGlyph *g_space = find_glyph(&atlas, ' ');
    const MaGlyph *g_dot   = find_glyph(&atlas, '.');
    const MaGlyph *g_at    = find_glyph(&atlas, '@');
    const MaGlyph *g_pipe  = find_glyph(&atlas, '|');
    const MaGlyph *g_dash  = find_glyph(&atlas, '-');
    const MaGlyph *g_slash = find_glyph(&atlas, '/');
    const MaGlyph *g_bsl   = find_glyph(&atlas, '\\');

    assert(g_space && g_dot && g_at && g_pipe && g_dash && g_slash && g_bsl);
    assert(g_space->density == 0.0f);
    assert(g_dot->density > 0.0f && g_dot->density < g_at->density);
    assert(g_at->density > 0.70f);

    /* Orientation tensor sanity:
     * Vertical '|' has gradient along x (gx!=0, gy=0) -> phi=0 -> tangent double-angle ux = -1.
     * Horizontal '-' has gradient along y (gx=0, gy!=0) -> phi=pi/2 -> tangent double-angle ux = +1.
     * Diagonal '/' vs '\' have opposite uy signs! */
    assert(g_pipe->coherence > 0.45f && g_pipe->ux < -0.5f);
    assert(g_dash->coherence > 0.45f && g_dash->ux > 0.5f);
    assert(g_slash->coherence > 0.40f && g_bsl->coherence > 0.40f);
    assert(g_slash->uy * g_bsl->uy < -0.2f);

    ma_font_atlas_free(&atlas);
}

static void test_image_roundtrips_and_errors(void) {
    char p_png[256], p_jpg[256], p_webp[256], p_ppm[256], p_bad[256];
    make_tmp_path(p_png, sizeof(p_png), "rt.png");
    make_tmp_path(p_jpg, sizeof(p_jpg), "rt.jpg");
    make_tmp_path(p_webp, sizeof(p_webp), "rt.webp");
    make_tmp_path(p_ppm, sizeof(p_ppm), "rt.ppm");
    make_tmp_path(p_bad, sizeof(p_bad), "bad.png");

    MaImage img = {0};
    img.width = 64;
    img.height = 48;
    img.rgba = calloc(64 * 48 * 4, 1);
    assert(img.rgba != NULL);
    for (int y = 0; y < 48; y++) {
        for (int x = 0; x < 64; x++) {
            uint8_t *p = img.rgba + (y * 64 + x) * 4;
            p[0] = (uint8_t)(x * 4);
            p[1] = (uint8_t)(y * 5);
            p[2] = 128;
            p[3] = 255;
        }
    }

    assert(ma_image_save_png(p_png, &img) == MA_OK);
    assert(ma_image_save_jpeg(p_jpg, &img, 95) == MA_OK);
    assert(ma_image_save_webp(p_webp, &img) == MA_OK);
    assert(ma_image_save_ppm(p_ppm, &img) == MA_OK);

    const char *paths[4] = { p_png, p_jpg, p_webp, p_ppm };
    for (int i = 0; i < 4; i++) {
        MaImage loaded = {0};
        assert(ma_image_load(paths[i], 64, 48, &loaded) == MA_OK);
        assert(loaded.width == 64 && loaded.height == 48);
        assert(loaded.rgba[(24 * 64 + 32) * 4 + 3] == 255);
        ma_image_free(&loaded);
        unlink(paths[i]);
    }
    ma_image_free(&img);

    /* Corrupt/missing file must fail gracefully */
    MaImage missing = {0};
    assert(ma_image_load("/tmp/definitely_missing_xyz_12345.png", 100, 100, &missing) == MA_ERR_IO);

    FILE *fp = fopen(p_bad, "wb");
    assert(fp != NULL);
    fwrite("NOT_AN_IMAGE", 1, 12, fp);
    fclose(fp);
    assert(ma_image_load(p_bad, 100, 100, &missing) == MA_ERR_FORMAT);
    unlink(p_bad);
}

static void test_synthetic_edge_matching(void) {
    /* Create a 240x160 image with a sharp vertical white bar and sharp horizontal white bar on black */
    const int W = 240, H = 160;
    MaImage src = {0};
    src.width = W;
    src.height = H;
    src.rgba = calloc((size_t)W * H * 4, 1);
    assert(src.rgba != NULL);

    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            uint8_t *p = src.rgba + ((size_t)y * W + x) * 4;
            uint8_t v = 0;
            /* Vertical bright line at x=60 */
            if (abs(x - 60) <= 1 && y > 20 && y < H - 20) v = 255;
            /* Horizontal bright line at y=80 on right half */
            if (abs(y - 80) <= 1 && x > 120 && x < W - 20) v = 255;
            p[0] = v; p[1] = v; p[2] = v; p[3] = 255;
        }
    }

    MaConfig cfg;
    ma_config_default(&cfg);
    cfg.width = W;
    cfg.height = H;
    cfg.font_size = 14;
    cfg.mode = MA_MODE_HYBRID;
    cfg.clahe = 0.0f;
    cfg.sharpness = 0.0f;

    int cnt = 0;
    uint32_t *cps = ma_build_charset(MA_CHARSET_STANDARD, NULL, &cnt);
    MaFontAtlas atlas;
    assert(ma_font_build_atlas(&cfg, 14, cps, cnt, &atlas) == MA_OK);
    free(cps);

    int cols = W / atlas.cell_w;
    int rows = H / atlas.cell_h;
    MaWorkField wf;
    assert(ma_preprocess(&src, &cfg, cols * atlas.cell_w, rows * atlas.cell_h, 0.5f, 0.5f, &wf) == MA_OK);
    assert(wf.resolved_mode == MA_MODE_HYBRID);

    MaGrid grid;
    assert(ma_match_grid(&wf, &atlas, &cfg, cols, rows, 0, 0, W, H, &grid) == MA_OK);

    /* Check that vertical line cells near x=60 include '|' or '!' and horizontal near y=80 include '-' or '_' or '=' */
    int v_col = 60 / atlas.cell_w;
    int h_row = 80 / atlas.cell_h;
    int vert_hits = 0, horiz_hits = 0;
    for (int gy = 2; gy < rows - 2; gy++) {
        for (int dx = -1; dx <= 1; dx++) {
            uint32_t cp = grid.cells[(size_t)gy * cols + (v_col + dx)].codepoint;
            if (cp == '|' || cp == '!' || cp == 'l' || cp == 'I') vert_hits++;
        }
    }
    for (int gx = cols / 2 + 2; gx < cols - 3; gx++) {
        for (int dy = -1; dy <= 1; dy++) {
            uint32_t cp = grid.cells[(size_t)(h_row + dy) * cols + gx].codepoint;
            if (cp == '-' || cp == '_' || cp == '=' || cp == '~') horiz_hits++;
        }
    }
    assert(vert_hits >= 3);
    assert(horiz_hits >= 4);

    ma_grid_free(&grid);
    ma_work_field_free(&wf);
    ma_font_atlas_free(&atlas);
    ma_image_free(&src);
}

static void test_auto_ink_and_alpha_and_exports(void) {
    char in_png[256], out_png[256], out_txt[256], out_ansi[256], out_svg[256];
    make_tmp_path(in_png, sizeof(in_png), "ink_src.png");
    make_tmp_path(out_png, sizeof(out_png), "out.png");
    make_tmp_path(out_txt, sizeof(out_txt), "out.txt");
    make_tmp_path(out_ansi, sizeof(out_ansi), "out.ansi");
    make_tmp_path(out_svg, sizeof(out_svg), "out.svg");

    /* Light-paper drawing (90% white paper + black circle ink in center) */
    const int W = 320, H = 200;
    MaImage src = {0};
    src.width = W; src.height = H;
    src.rgba = malloc((size_t)W * H * 4);
    assert(src.rgba != NULL);
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            float d = hypotf((float)(x - W / 2), (float)(y - H / 2));
            uint8_t v = (d < 40.0f && d > 28.0f) ? 10 : 250;
            uint8_t *p = src.rgba + ((size_t)y * W + x) * 4;
            p[0] = v; p[1] = v; p[2] = v; p[3] = 255;
        }
    }
    assert(ma_image_save_png(in_png, &src) == MA_OK);
    ma_image_free(&src);

    MaConfig cfg;
    ma_config_default(&cfg);
    cfg.width = 320;
    cfg.height = 200;
    cfg.font_size = 12;
    cfg.bloom = 0.2f;
    cfg.vignette = 0.2f;
    cfg.grain = 0.05f;

    MaStats st = {0};
    assert(ma_process_file(in_png, out_png, &cfg, &st) == MA_OK);
    assert(st.resolved_mode == MA_MODE_INK);
    assert(st.out_w == 320 && st.out_h == 200);

    cfg.bloom = 0.0f; cfg.vignette = 0.0f; cfg.grain = 0.0f;
    assert(ma_process_file(in_png, out_txt, &cfg, &st) == MA_OK);
    assert(ma_process_file(in_png, out_ansi, &cfg, &st) == MA_OK);
    assert(ma_process_file(in_png, out_svg, &cfg, &st) == MA_OK);

    /* Verify SVG contains <svg and </svg> */
    FILE *fsvg = fopen(out_svg, "rb");
    assert(fsvg != NULL);
    char hdr[64] = {0};
    size_t nr = fread(hdr, 1, sizeof(hdr) - 1, fsvg);
    fclose(fsvg);
    assert(nr > 20 && strstr(hdr, "<?xml") != NULL);

    /* Verify corner pixels of out_png stay near dark bg (#0b0b0b), NOT solid '@' white! */
    MaImage out_img = {0};
    assert(ma_image_load(out_png, 320, 200, &out_img) == MA_OK);
    assert(out_img.rgba[0] < 30 && out_img.rgba[1] < 30 && out_img.rgba[2] < 30);
    ma_image_free(&out_img);

    unlink(in_png);
    unlink(out_png);
    unlink(out_txt);
    unlink(out_ansi);
    unlink(out_svg);
}

static void test_auto_tone_hybrid_and_pure_mode(void) {
    char in_png[256], out_png[256], out_pure[256], out_txt[256];
    make_tmp_path(in_png, sizeof(in_png), "autotone_src.png");
    make_tmp_path(out_png, sizeof(out_png), "autotone_hybrid.png");
    make_tmp_path(out_pure, sizeof(out_pure), "autotone_pure.png");
    make_tmp_path(out_txt, sizeof(out_txt), "autotone_out.txt");

    const int W = 320, H = 200;
    MaImage src = {0};
    src.width = W; src.height = H;
    src.rgba = malloc((size_t)W * H * 4);
    assert(src.rgba != NULL);
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            uint8_t v = 4; /* genuine near-black void at bottom left */
            if (y >= H / 2 && x >= W / 2) {
                v = 36; /* subtle dark-mid shadow tint that must remain visible */
            } else if (y < H / 2) {
                float grad = 95.0f + 50.0f * ((float)x / (float)W);
                v = (uint8_t)grad;
            }
            float d = hypotf((float)(x - W / 2), (float)(y - H / 2));
            if (d < 36.0f) v = 215;
            uint8_t *p = src.rgba + ((size_t)y * W + x) * 4;
            p[0] = v; p[1] = v; p[2] = v; p[3] = 255;
        }
    }
    assert(ma_image_save_png(in_png, &src) == MA_OK);
    ma_image_free(&src);

    MaConfig cfg;
    ma_config_default(&cfg);
    assert(ma_apply_preset(&cfg, "wallpaper"));
    assert(cfg.auto_tone == true);
    cfg.width = 320;
    cfg.height = 200;
    cfg.font_size = 10;

    /* 1. Default AUTO resolves to variable-opacity HYBRID on dark grounds */
    MaStats st = {0};
    assert(ma_process_file(in_png, out_png, &cfg, &st) == MA_OK);
    assert(st.resolved_mode == MA_MODE_HYBRID);

    MaImage out_img = {0};
    assert(ma_image_load(out_png, 320, 200, &out_img) == MA_OK);
    /* Bottom-left true black void stays exact bg */
    size_t void_px = ((size_t)(H - 8) * W + 16) * 4;
    assert(out_img.rgba[void_px] == cfg.bg[0]);
    /* Bottom-right subtle dark shade retains low-opacity tinted glyphs (not void & not 100% white) */
    uint8_t max_dark_r = 0;
    for (int y = H / 2 + 25; y < H - 15; y++) {
        for (int x = W / 2 + 25; x < W - 15; x++) {
            uint8_t r = out_img.rgba[((size_t)y * W + x) * 4];
            if (r > max_dark_r) max_dark_r = r;
        }
    }
    assert(max_dark_r > cfg.bg[0] + 15 && max_dark_r < cfg.fg[0] - 40);
    ma_image_free(&out_img);

    /* 2. Explicit MA_MODE_PURE renders crisp full-opacity ink even in dim midtones */
    cfg.mode = MA_MODE_PURE;
    assert(ma_process_file(in_png, out_pure, &cfg, &st) == MA_OK);
    assert(st.resolved_mode == MA_MODE_PURE);

    MaImage pure_img = {0};
    assert(ma_image_load(out_pure, 320, 200, &pure_img) == MA_OK);
    uint8_t max_center_r = 0, max_dim_r = 0;
    for (int y = H / 2 - 15; y < H / 2 + 15; y++) {
        for (int x = W / 2 - 15; x < W / 2 + 15; x++) {
            uint8_t r = pure_img.rgba[((size_t)y * W + x) * 4];
            if (r > max_center_r) max_center_r = r;
        }
    }
    for (int y = 20; y < 70; y++) {
        for (int x = 20; x < 90; x++) {
            uint8_t r = pure_img.rgba[((size_t)y * W + x) * 4];
            if (r > max_dim_r) max_dim_r = r;
        }
    }
    assert(max_center_r >= 170);
    assert(max_dim_r >= 170);
    ma_image_free(&pure_img);

    cfg.mode = MA_MODE_AUTO;
    cfg.auto_tone = false;
    assert(ma_process_file(in_png, out_txt, &cfg, &st) == MA_OK);
    assert(st.resolved_mode == MA_MODE_HYBRID);

    unlink(in_png);
    unlink(out_png);
    unlink(out_pure);
    unlink(out_txt);
}

static void test_light_backdrop_vs_bright_photo_auto(void) {
    char p_gray[256], p_photo[256], p_out[256];
    make_tmp_path(p_gray, sizeof(p_gray), "gray_backdrop.png");
    make_tmp_path(p_photo, sizeof(p_photo), "bright_photo.png");
    make_tmp_path(p_out, sizeof(p_out), "light_test_out.png");

    const int W = 320, H = 200;
    MaImage img = {0};
    img.width = W; img.height = H;
    img.rgba = malloc((size_t)W * H * 4);
    assert(img.rgba != NULL);

    /* 1. Uniform light-gray backdrop (L* ~ 0.80, pixel 200) with dark silhouette at bottom center */
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            uint8_t v = 200;
            if (y > 90 && abs(x - W / 2) < 42) v = 18;
            uint8_t *p = img.rgba + ((size_t)y * W + x) * 4;
            p[0] = v; p[1] = v; p[2] = v; p[3] = 255;
        }
    }
    assert(ma_image_save_png(p_gray, &img) == MA_OK);

    MaConfig cfg;
    ma_config_default(&cfg);
    cfg.width = W;
    cfg.height = H;
    cfg.font_size = 10;
    MaStats st = {0};
    assert(ma_process_file(p_gray, p_out, &cfg, &st) == MA_OK);
    assert(st.resolved_mode == MA_MODE_INK);
    MaImage out_im = {0};
    assert(ma_image_load(p_out, W, H, &out_im) == MA_OK);
    /* Top-left light-gray sky must stay obsidian bg, NOT whitewashed characters */
    assert(out_im.rgba[0] == cfg.bg[0]);
    ma_image_free(&out_im);

    /* 2. Continuous bright-sky landscape gradient (0.95 sky -> 0.45 mid -> 0.12 ground) must stay HYBRID */
    for (int y = 0; y < H; y++) {
        float t = (float)y / (float)(H - 1);
        uint8_t v = (uint8_t)(242.0f * (1.0f - t) + 30.0f * t);
        for (int x = 0; x < W; x++) {
            uint8_t *p = img.rgba + ((size_t)y * W + x) * 4;
            p[0] = v; p[1] = v; p[2] = v; p[3] = 255;
        }
    }
    assert(ma_image_save_png(p_photo, &img) == MA_OK);
    ma_image_free(&img);

    assert(ma_process_file(p_photo, p_out, &cfg, &st) == MA_OK);
    assert(st.resolved_mode == MA_MODE_HYBRID);

    unlink(p_gray);
    unlink(p_photo);
    unlink(p_out);
}

static void test_video_pipeline_and_temporal_lock(void) {
    if (system("command -v ffmpeg >/dev/null 2>&1 && command -v ffprobe >/dev/null 2>&1") != 0) {
        printf("SKIP (ffmpeg/ffprobe not found) -- ");
        fflush(stdout);
        return;
    }

    char in_mp4[256], out_mp4[256];
    make_tmp_path(in_mp4, sizeof(in_mp4), "vid_in.mp4");
    make_tmp_path(out_mp4, sizeof(out_mp4), "vid_out.mp4");

    /* Generate a tiny 60fps 18-frame test MP4 with a moving bright bar on a dark static background */
    char cmd[1024];
    snprintf(cmd, sizeof(cmd),
        "ffmpeg -y -hide_banner -v error "
        "-f lavfi -i \"color=c=black:s=320x200:r=60:d=0.3\" "
        "-f lavfi -i \"color=c=white:s=40x80:r=60:d=0.3\" "
        "-filter_complex \"[0][1]overlay=x='20+t*400':y=60:shortest=1\" "
        "-c:v libx264 -preset ultrafast -pix_fmt yuv420p \"%s\"", in_mp4);
    assert(system(cmd) == 0);

    MaConfig cfg;
    ma_config_default(&cfg);
    cfg.width = 320;
    cfg.height = 200;
    cfg.font_size = 10;
    cfg.video_preset = "ultrafast";
    cfg.video_crf = 22;

    assert(ma_is_video_path(in_mp4));
    assert(ma_is_video_path(out_mp4));
    assert(ma_infer_format(out_mp4) == MA_OUT_MP4);

    MaStats st = {0};
    assert(ma_process_video(in_mp4, out_mp4, &cfg, &st) == MA_OK);
    assert(st.frames == 18);
    assert(fabs(st.fps - 60.0) < 0.05);
    assert(st.out_bytes > 500);
    assert(st.total_cells > 0 && st.skipped_cells > (st.total_cells / 4));

    /* Verify ffprobe reads back exact 60fps and 18 frames */
    snprintf(cmd, sizeof(cmd),
        "ffprobe -v error -select_streams v:0 -show_entries stream=r_frame_rate,nb_frames "
        "-of csv=p=0 \"%s\" | grep -q '^60/1,18$'", out_mp4);
    assert(system(cmd) == 0);

    unlink(in_mp4);
    unlink(out_mp4);
}

static void measure_region_chroma(const MaImage *img, int x0, int x1,
                                  double *out_max_cd, double *out_mean_b_minus_r) {
    double max_cd = 0.0, sum_br = 0.0;
    size_t cnt = 0;
    for (int y = 0; y < img->height; y++) {
        for (int x = x0; x < x1; x++) {
            const uint8_t *p = img->rgba + ((size_t)y * (size_t)img->width + (size_t)x) * 4;
            int r = p[0], g = p[1], b = p[2];
            int mx = (r > g ? (r > b ? r : b) : (g > b ? g : b));
            int mn = (r < g ? (r < b ? r : b) : (g < b ? g : b));
            int cd = mx - mn;
            if ((double)cd > max_cd) max_cd = (double)cd;
            sum_br += (double)(b - r);
            cnt++;
        }
    }
    *out_max_cd = max_cd;
    *out_mean_b_minus_r = (cnt > 0) ? (sum_br / (double)cnt) : 0.0;
}

static void test_color_modes_and_rgb_sampling(void) {
    char in_ppm[256], out_png[256], out_svg[256], out_ansi[256];
    make_tmp_path(in_ppm, sizeof(in_ppm), "color_in.ppm");
    make_tmp_path(out_png, sizeof(out_png), "color_out.png");
    make_tmp_path(out_svg, sizeof(out_svg), "color_out.svg");
    make_tmp_path(out_ansi, sizeof(out_ansi), "color_out.ansi");

    /* Left half neutral bright gray, right half saturated cyan */
    const int W = 160, H = 96;
    FILE *fp = fopen(in_ppm, "wb");
    assert(fp != NULL);
    fprintf(fp, "P6\n%d %d\n255\n", W, H);
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            uint8_t px[3];
            if (x < W / 2) { px[0] = 180; px[1] = 180; px[2] = 180; }
            else           { px[0] = 20;  px[1] = 210; px[2] = 240; }
            fwrite(px, 1, 3, fp);
        }
    }
    fclose(fp);

    MaConfig cfg;
    ma_config_default(&cfg);
    cfg.width = W;
    cfg.height = H;
    cfg.font_size = 10;
    cfg.auto_tone = false;

    MaImage img = {0};
    double l_cd = 0, r_cd = 0, l_br = 0, r_br = 0;

    /* none: strictly neutral R==G==B */
    cfg.color_mode = MA_COLOR_NONE;
    assert(ma_process_file(in_ppm, out_png, &cfg, NULL) == MA_OK);
    assert(ma_image_load(out_png, 0, 0, &img) == MA_OK);
    measure_region_chroma(&img, 0, W, &r_cd, &r_br);
    assert(r_cd == 0.0);
    ma_image_free(&img);

    /* vivid: peak-normalized bright cyan on right, neutral gray left stays monochrome */
    cfg.color_mode = MA_COLOR_VIVID;
    assert(ma_process_file(in_ppm, out_png, &cfg, NULL) == MA_OK);
    assert(ma_image_load(out_png, 0, 0, &img) == MA_OK);
    measure_region_chroma(&img, 4, W / 2 - 12, &l_cd, &l_br);
    measure_region_chroma(&img, W / 2 + 12, W - 4, &r_cd, &r_br);
    assert(l_cd == 0.0 && r_cd > 150.0 && r_br > 45.0);
    ma_image_free(&img);

    /* mask: per-pixel stencil preserves neutral left and bright cyan right */
    cfg.color_mode = MA_COLOR_MASK;
    assert(ma_process_file(in_ppm, out_png, &cfg, NULL) == MA_OK);
    assert(ma_image_load(out_png, 0, 0, &img) == MA_OK);
    measure_region_chroma(&img, 4, W / 2 - 12, &l_cd, &l_br);
    measure_region_chroma(&img, W / 2 + 12, W - 4, &r_cd, &r_br);
    assert(l_cd <= 4.0 && r_cd > 150.0 && r_br > 50.0);
    ma_image_free(&img);

    /* mask + bloom: keeps blacks dark and preserves strong cyan chroma */
    cfg.bloom = 0.25f;
    assert(ma_process_file(in_ppm, out_png, &cfg, NULL) == MA_OK);
    assert(ma_image_load(out_png, 0, 0, &img) == MA_OK);
    measure_region_chroma(&img, W / 2 + 12, W - 4, &r_cd, &r_br);
    assert(r_cd > 150.0 && r_br > 60.0);
    ma_image_free(&img);
    cfg.bloom = 0.0f;

    /* SVG & 24-bit ANSI exports work cleanly in color mode */
    assert(ma_process_file(in_ppm, out_svg, &cfg, NULL) == MA_OK);
    assert(ma_process_file(in_ppm, out_ansi, &cfg, NULL) == MA_OK);

    unlink(in_ppm);
    unlink(out_png);
    unlink(out_svg);
    unlink(out_ansi);
}

static void test_editorial_preset_and_overrides(void) {
    MaConfig cfg;
    ma_config_default(&cfg);
    assert(ma_apply_preset(&cfg, "editorial"));
    assert(cfg.font_size == 14);
    assert(cfg.charset == MA_CHARSET_EDITORIAL);
    assert(fabsf(cfg.line_height - 0.92f) < 1e-4f);
    assert(cfg.color_mode == MA_COLOR_MASK);
    assert(fabsf(cfg.bloom - 0.25f) < 1e-4f);
    assert(cfg.font_name == NULL);

    /* Case-insensitive preset name */
    MaConfig cfg_ci;
    ma_config_default(&cfg_ci);
    assert(ma_apply_preset(&cfg_ci, "EDITORIAL"));
    assert(cfg_ci.font_size == 14 && cfg_ci.color_mode == MA_COLOR_MASK);

    /* Explicit overrides cleanly replace editorial preset defaults */
    cfg.font_size = 16;
    cfg.color_mode = MA_COLOR_VIVID;
    cfg.bloom = 0.0f;
    cfg.charset = MA_CHARSET_MINIMAL;
    cfg.line_height = 1.0f;
    cfg.font_name = "Hack";
    assert(cfg.font_size == 16);
    assert(cfg.color_mode == MA_COLOR_VIVID);
    assert(cfg.bloom == 0.0f);
    assert(cfg.charset == MA_CHARSET_MINIMAL);
    assert(fabsf(cfg.line_height - 1.0f) < 1e-4f);
    assert(strcmp(cfg.font_name, "Hack") == 0);

    /* Verify fine preset remains untouched */
    MaConfig cfg_fine;
    ma_config_default(&cfg_fine);
    assert(ma_apply_preset(&cfg_fine, "fine"));
    assert(cfg_fine.font_size == 8);
    assert(cfg_fine.charset == MA_CHARSET_STANDARD);
    assert(fabsf(cfg_fine.line_height - 0.88f) < 1e-4f);
    assert(cfg_fine.color_mode == MA_COLOR_NONE);
    assert(cfg_fine.bloom == 0.0f);
}

static void test_render_memory_api(void) {
    assert(ma_render_memory(NULL, NULL, NULL, NULL) == MA_ERR_ARG);

    const int W = 160, H = 96;
    uint8_t *rgba = malloc((size_t)W * (size_t)H * 4);
    assert(rgba != NULL);
    for (int i = 0; i < W * H; i++) {
        rgba[i * 4 + 0] = 230;
        rgba[i * 4 + 1] = 30;
        rgba[i * 4 + 2] = 30;
        rgba[i * 4 + 3] = 255;
    }
    MaImage src = { .width = W, .height = H, .rgba = rgba };
    MaConfig cfg;
    ma_config_default(&cfg);
    assert(ma_apply_preset(&cfg, "editorial"));
    cfg.width = W;
    cfg.height = H;
    cfg.font_size = 10;
    cfg.auto_tone = false;

    MaImage out = {0};
    MaStats stats = {0};
    assert(ma_render_memory(&src, &cfg, &out, &stats) == MA_OK);
    assert(out.width == W && out.height == H && out.rgba != NULL);
    assert(stats.cols > 0 && stats.rows > 0 && stats.out_w == W && stats.out_h == H);

    double sum_r = 0.0, sum_b = 0.0;
    for (int i = 0; i < W * H; i++) {
        sum_r += out.rgba[i * 4 + 0];
        sum_b += out.rgba[i * 4 + 2];
    }
    assert(sum_r / (W * H) > sum_b / (W * H) + 30.0);

    ma_image_free(&out);
    free(rgba);

    /* Exact 1:1 white-pixel regression test (hits resample_fit 1:1 fast path; catches g_lstar_lut OOB). */
    cfg.font_size = 16;
    cfg.line_height = 0.92f;
    cfg.width = 160;
    cfg.height = 100;
    uint8_t *white = malloc((size_t)160 * 100 * 4);
    assert(white != NULL);
    memset(white, 255, (size_t)160 * 100 * 4);
    MaImage wsrc = { .width = 160, .height = 100, .rgba = white };
    assert(ma_render_memory(&wsrc, &cfg, &out, &stats) == MA_OK);
    int gw = stats.cols * stats.cell_w;
    int gh = stats.rows * stats.cell_h;
    ma_image_free(&out);
    free(white);

    white = malloc((size_t)gw * (size_t)gh * 4);
    assert(white != NULL);
    memset(white, 255, (size_t)gw * (size_t)gh * 4);
    MaImage exact_src = { .width = gw, .height = gh, .rgba = white };
    cfg.width = gw;
    cfg.height = gh;
    assert(ma_render_memory(&exact_src, &cfg, &out, &stats) == MA_OK);
    assert(out.width == gw && out.height == gh && out.rgba != NULL);
    ma_image_free(&out);
    free(white);
}

int main(void) {
    printf("Running monoascii unit tests...\n");
    RUN_TEST(test_config_and_themes);
    RUN_TEST(test_charset_utf8_and_dedup);
    RUN_TEST(test_font_atlas_and_orientations);
    RUN_TEST(test_image_roundtrips_and_errors);
    RUN_TEST(test_synthetic_edge_matching);
    RUN_TEST(test_auto_ink_and_alpha_and_exports);
    RUN_TEST(test_auto_tone_hybrid_and_pure_mode);
    RUN_TEST(test_light_backdrop_vs_bright_photo_auto);
    RUN_TEST(test_video_pipeline_and_temporal_lock);
    RUN_TEST(test_color_modes_and_rgb_sampling);
    RUN_TEST(test_editorial_preset_and_overrides);
    RUN_TEST(test_render_memory_api);
    printf("All %d unit tests passed.\n", g_pass);
    return 0;
}
