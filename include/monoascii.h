#ifndef MONOASCII_H
#define MONOASCII_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    MA_OK = 0,
    MA_ERR_ARG = 1,
    MA_ERR_IO = 2,
    MA_ERR_FORMAT = 3,
    MA_ERR_MEM = 4,
    MA_ERR_FONT = 5,
    MA_ERR_INTERNAL = 6
} MaError;

typedef enum {
    MA_FIT_COVER = 0,
    MA_FIT_CONTAIN = 1,
    MA_FIT_STRETCH = 2
} MaFitMode;

typedef enum {
    MA_GRAVITY_CENTER = 0,
    MA_GRAVITY_TOP = 1,
    MA_GRAVITY_BOTTOM = 2,
    MA_GRAVITY_LEFT = 3,
    MA_GRAVITY_RIGHT = 4
} MaGravity;

typedef enum {
    MA_MODE_AUTO = 0,
    MA_MODE_HYBRID = 1,
    MA_MODE_PURE = 2,
    MA_MODE_TONAL = 3,
    MA_MODE_EDGE = 4,
    MA_MODE_INK = 5
} MaRenderMode;

typedef enum {
    MA_CHARSET_STANDARD = 0,
    MA_CHARSET_FULL = 1,
    MA_CHARSET_MINIMAL = 2,
    MA_CHARSET_EDITORIAL = 3,
    MA_CHARSET_BLOCKS = 4,
    MA_CHARSET_CUSTOM = 5
} MaCharsetPreset;

typedef enum {
    MA_OUT_AUTO = 0,
    MA_OUT_PNG = 1,
    MA_OUT_JPEG = 2,
    MA_OUT_WEBP = 3,
    MA_OUT_TXT = 4,
    MA_OUT_ANSI = 5,
    MA_OUT_SVG = 6,
    MA_OUT_PPM = 7,
    MA_OUT_MP4 = 8,
    MA_OUT_MKV = 9,
    MA_OUT_WEBM = 10,
    MA_OUT_MOV = 11
} MaOutputFormat;

typedef enum {
    MA_COLOR_NONE = 0,
    MA_COLOR_VIVID = 1,
    MA_COLOR_MASK = 2
} MaColorMode;

typedef struct {
    const char *name;
    const char *description;
    uint8_t fg[3];
    uint8_t bg[3];
} MaTheme;

typedef struct {
    int width;                  /* 0 = auto-detect display (fallback 1920) */
    int height;                 /* 0 = auto-detect display (fallback 1080) */
    const char *font_name;      /* Fontconfig name or file path; NULL = auto monospace */
    int font_size;              /* Pixel height (default 10); 0 if driven by cols */
    int cols;                   /* Target columns (0 = derived from font_size) */
    float line_height;          /* Tightness multiplier (default 0.90) */

    MaFitMode fit;
    MaGravity gravity;
    float focus_x;              /* -1.0 = derive from gravity; 0..1 overrides */
    float focus_y;

    MaRenderMode mode;
    MaCharsetPreset charset;
    const char *custom_chars;

    uint8_t fg[3];
    uint8_t bg[3];
    bool invert;
    MaColorMode color_mode;     /* Default MA_COLOR_NONE (zero overhead mono path) */
    float color_sat;            /* <0 = mode default (vivid=1.15, mask=1.15) */

    float contrast;             /* Default 1.06 */
    float brightness;           /* Default 0.0 (-0.5..0.5) */
    float gamma;                /* Default 1.0 */
    bool auto_tone;             /* Per-image auto exposure/contrast/gamma calibration */
    float clahe;                /* Local contrast blend 0..1 (default 0.22) */
    float sharpness;            /* Pre-quantize unsharp boost 0..1.5 (default 0.42) */
    float dither;               /* Error diffusion strength 0..1 (default 0.42) */
    float shape_weight;         /* Sub-cell shape cost weight (default 0.95) */
    float edge_weight;          /* Directional orientation cost weight (default 1.15) */
    float tone_floor;           /* Min fg opacity 0..1 in tonal/hybrid (default 0.04) */
    float edge_boost;           /* Extra opacity lift on strong edges (default 0.65) */
    float black_floor;          /* Pure black preservation toe 0..0.4 (default 0.045) */
    float edge_focus;           /* Outline priority over tonal fill 0..1 (default 0.72) */

    float vignette;             /* Optional edge vignette 0..1 (default 0.0) */
    float bloom;                /* Optional phosphor glow 0..1 (default 0.0) */
    float grain;                /* Optional subtle monochrome film grain 0..1 (default 0.0) */

    MaOutputFormat out_format;
    int jpeg_quality;           /* 1..100, default 95 */
    bool preview_ansi;
    bool verbose;

    int threads;                /* 0 = auto CPU cores */
    int video_crf;              /* 0..51, default 31 */
    const char *video_preset;   /* NULL = "fast" */
    const char *video_codec;    /* NULL = "libx264" */
    const char *video_pix_fmt;  /* NULL = "yuv420p" ("yuv420p" | "yuv444p") */
    float temporal_stability;   /* 0..1 temporal cell deadband & EMA (default 0.75) */
    float motion_boost;         /* 0..1 moving edge/detail boost (default 0.65) */
    bool no_audio;              /* Drop audio track when converting video */
} MaConfig;

typedef struct {
    int width;
    int height;
    uint8_t *rgba;              /* Non-premultiplied RGBA, width * height * 4 */
} MaImage;

typedef struct {
    uint32_t codepoint;
    uint8_t *bitmap;            /* cell_w * cell_h grayscale alpha */
    float raw_density;          /* Mean raw alpha in cell [0..1] */
    float density;              /* Normalized opacity-domain glyph weight [0..1] */
    float pure_density;         /* Perceptual full-opacity luminance weight [0..1] */
    float shape[6];             /* Legacy 2x3 summary (kept for API compatibility) */
    float shape12[12];          /* 3x4 staggered Gaussian zone coverages (globally normalized) */
    float shape_sh[3][12];      /* Pre-shifted shape12 for sh=-1 (0), sh=0 (1), sh=+1 (2) */
    float hog16[16];            /* 2x2 quadrants x 4 unsigned orientations (AISS/HOG) */
    float ux;                   /* Double-angle tangent cos(2*theta) */
    float uy;                   /* Double-angle tangent sin(2*theta) */
    float coherence;            /* Orientation anisotropy [0..1] */
    bool shading_safe;          /* Calm punctuation/shading glyph for flat featureless skies */
} MaGlyph;

typedef struct {
    int cell_w;
    int cell_h;
    int baseline;
    int px_size;
    char font_path[512];
    char family_name[128];
    int count;
    MaGlyph *glyphs;
    float *zone_weights;        /* 12 * cell_w * cell_h normalized 3x4 zone kernels */
    float *zone_weights_t;      /* cell_px * 12 transposed [zp * 12 + z] for SIMD extraction */
    int *sorted_idx;            /* Indices sorted ascending by density */
    int *sorted_pure_idx;       /* Indices sorted ascending by pure_density */
    float max_raw_density;
    float max_zone_peak;
} MaFontAtlas;

typedef struct {
    float *lum;                 /* Perceptual L* [0..1], grid_w * grid_h */
    float *ink;                 /* Mapped ink target [0..1], grid_w * grid_h */
    float *alpha;               /* Mask [0..1], grid_w * grid_h */
    float *grad_mag;            /* Full-res Scharr magnitude, grid_w * grid_h */
    float *jxx;                 /* Structure tensor xx, grid_w * grid_h */
    float *jxy;                 /* Structure tensor xy, grid_w * grid_h */
    float *jyy;                 /* Structure tensor yy, grid_w * grid_h */
    float *motion;              /* Optional temporal motion [0..1], grid_w * grid_h */
    float *cell_mot;            /* Optional per-cell max motion [0..1], mot_cols * rows */
    int mot_cols;
    int grid_w;
    int grid_h;
    MaRenderMode resolved_mode;
    bool source_is_light_paper;
    bool light_theme;
    bool full_box;
    bool owns_buffers;
    uint8_t *cell_rgb;          /* Optional per-cell mean sRGB [cols*rows*3] when color != none */
} MaWorkField;

typedef struct {
    uint16_t glyph_idx;
    uint32_t codepoint;
    uint8_t intensity;          /* 0..255 foreground modulation */
    uint8_t r, g, b;            /* Computed glyph RGB */
} MaGridCell;

typedef struct {
    int cols;
    int rows;
    int cell_w;
    int cell_h;
    int pad_x;
    int pad_y;
    int out_w;
    int out_h;
    uint8_t bg[3];
    MaGridCell *cells;
} MaGrid;

typedef struct {
    int src_w;
    int src_h;
    int out_w;
    int out_h;
    int cols;
    int rows;
    int cell_w;
    int cell_h;
    MaRenderMode resolved_mode;
    double decode_ms;
    double prep_ms;
    double match_ms;
    double render_ms;
    double encode_ms;
    double total_ms;
    int frames;
    double fps;
    uint64_t src_bytes;
    uint64_t out_bytes;
    uint64_t skipped_cells;
    uint64_t total_cells;
} MaStats;

/* Configuration & presets */
void ma_config_default(MaConfig *cfg);
const char *ma_strerror(MaError err);
const MaTheme *ma_find_theme(const char *name);
const MaTheme *ma_list_themes(size_t *count);
bool ma_apply_preset(MaConfig *cfg, const char *preset_name);
const char *ma_preset_help(void);
uint32_t *ma_build_charset(MaCharsetPreset preset, const char *custom, int *out_count);
MaOutputFormat ma_infer_format(const char *path);
void ma_detect_screen_size(int *out_w, int *out_h);

/* Image I/O */
MaError ma_image_load(const char *path, int hint_w, int hint_h, MaImage *out);
MaError ma_image_save_png(const char *path, const MaImage *img);
MaError ma_image_save_jpeg(const char *path, const MaImage *img, int quality);
MaError ma_image_save_webp(const char *path, const MaImage *img);
MaError ma_image_save_ppm(const char *path, const MaImage *img);
void ma_image_free(MaImage *img);

/* Font & Glyph Atlas */
MaError ma_font_build_atlas(const MaConfig *cfg, int target_px_size,
                            const uint32_t *codepoints, int num_codepoints,
                            MaFontAtlas *out);
void ma_font_atlas_free(MaFontAtlas *atlas);

/* Preprocessing & Feature Extraction */
MaError ma_preprocess(const MaImage *src, const MaConfig *cfg,
                      int grid_w, int grid_h,
                      float focus_x, float focus_y,
                      MaWorkField *out);
void ma_work_field_free(MaWorkField *wf);

/* Matching, Rendering, Export */
MaError ma_match_grid(const MaWorkField *wf, const MaFontAtlas *atlas,
                      const MaConfig *cfg, int cols, int rows,
                      int pad_x, int pad_y, int out_w, int out_h,
                      MaGrid *out);
void ma_grid_free(MaGrid *grid);

MaError ma_render_image(const MaGrid *grid, const MaFontAtlas *atlas,
                        const MaConfig *cfg, MaImage *out);
MaError ma_export_text(const char *path, const MaGrid *grid);
MaError ma_export_ansi(const char *path, const MaGrid *grid, bool to_stdout);
MaError ma_export_svg(const char *path, const MaGrid *grid, const MaFontAtlas *atlas);

/* High-level pipeline */
typedef struct MaSession MaSession;
MaSession *ma_session_create(int threads);
void ma_session_destroy(MaSession *sess);
/* Persistent reusable render session (zero steady-state malloc, cached font atlas & pool).
 * When out_bgra is true, writes BGRA8 directly (fused into the final composite/bloom pass).
 * *out_ptr points into session-owned memory valid until the next render or destroy call. */
MaError ma_session_render(MaSession *sess, const MaImage *src, const MaConfig *cfg,
                          bool out_bgra, const uint8_t **out_ptr,
                          int *out_w, int *out_h, MaStats *stats);
/* Fast WYSIWYG preview/playback path: identical grid/tone/color/bloom, parallel matching
 * (matches ma_process_video), zero sequential error-diffusion stall. */
MaError ma_session_render_fast(MaSession *sess, const MaImage *src, const MaConfig *cfg,
                               bool out_bgra, const uint8_t **out_ptr,
                               int *out_w, int *out_h, MaStats *stats);

/* Read-only view of session-owned preprocessed & matched frame data for GPU blit/bloom.
 * Pointers remain valid until the next session render/prepare/destroy call. */
typedef struct {
    int cols;
    int rows;
    int cell_w;
    int cell_h;
    int pad_x;
    int pad_y;
    int out_w;
    int out_h;
    int grid_w;
    int grid_h;
    MaRenderMode resolved_mode;
    bool light_theme;
    uint64_t atlas_gen;
    int glyph_count;
    const MaGlyph *glyphs;
    const MaGridCell *cells;
    const uint8_t *px_rgb;       /* Optional grid_w * grid_h * 3 (mask mode resampled) */
    const uint8_t *px_rgba;      /* Optional grid_w * grid_h * 4 (mask mode 1:1 zero-copy) */
    double prep_ms;
    double match_ms;
} MaPreparedFrame;

MaError ma_session_prepare_grid(MaSession *sess, const MaImage *src, const MaConfig *cfg,
                                bool fast_match, MaPreparedFrame *out);

typedef struct {
    uint64_t atlas_gen;
    int cell_w;
    int cell_h;
    int glyph_count;
    const MaGlyph *glyphs;
    const float *zone_weights_t; /* cell_w * cell_h * 16 floats (12 zone weights + 4 pad) */
} MaAtlasInfo;

MaError ma_session_get_atlas(MaSession *sess, const MaConfig *cfg, int out_w, MaAtlasInfo *out);

bool ma_is_video_path(const char *path);
MaError ma_render_memory(const MaImage *src, const MaConfig *cfg,
                         MaImage *out, MaStats *stats);
MaError ma_process_file(const char *in_path, const char *out_path,
                        const MaConfig *cfg, MaStats *stats);
MaError ma_process_video(const char *in_path, const char *out_path,
                         const MaConfig *cfg, MaStats *stats);

#ifdef __cplusplus
}
#endif

#endif /* MONOASCII_H */
