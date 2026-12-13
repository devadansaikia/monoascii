#include "monoascii.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <setjmp.h>
#include <jpeglib.h>
#include <png.h>
#include <webp/decode.h>
#include <webp/encode.h>

#define MA_MAX_PIXELS (268435456ULL) /* 256 MP safety cap */
#define MA_MAX_FILE_BYTES (256ULL * 1024ULL * 1024ULL)

typedef enum {
    FMT_UNKNOWN = 0,
    FMT_PNG,
    FMT_JPEG,
    FMT_WEBP,
    FMT_BMP,
    FMT_PPM,
    FMT_PGM
} InputFmt;

static bool safe_mul_size(size_t a, size_t b, size_t *out) {
    if (a != 0 && b > SIZE_MAX / a) return false;
    *out = a * b;
    return true;
}

static uint8_t *alloc_rgba(int w, int h) {
    if (w <= 0 || h <= 0) return NULL;
    uint64_t px = (uint64_t)w * (uint64_t)h;
    if (px > MA_MAX_PIXELS) return NULL;
    size_t bytes = 0;
    if (!safe_mul_size((size_t)px, 4, &bytes)) return NULL;
    return calloc(1, bytes);
}

static InputFmt detect_fmt(FILE *fp) {
    uint8_t hdr[16] = {0};
    size_t n = fread(hdr, 1, sizeof(hdr), fp);
    rewind(fp);
    if (n >= 8 && memcmp(hdr, "\x89PNG\r\n\x1a\n", 8) == 0) return FMT_PNG;
    if (n >= 3 && hdr[0] == 0xFF && hdr[1] == 0xD8 && hdr[2] == 0xFF) return FMT_JPEG;
    if (n >= 12 && memcmp(hdr, "RIFF", 4) == 0 && memcmp(hdr + 8, "WEBP", 4) == 0) return FMT_WEBP;
    if (n >= 2 && hdr[0] == 'B' && hdr[1] == 'M') return FMT_BMP;
    if (n >= 2 && hdr[0] == 'P' && hdr[1] == '6') return FMT_PPM;
    if (n >= 2 && hdr[0] == 'P' && hdr[1] == '5') return FMT_PGM;
    return FMT_UNKNOWN;
}

/* Parse EXIF APP1 orientation tag (1..8). Returns 1 if absent/invalid. */
static int parse_exif_orientation(jpeg_saved_marker_ptr markers) {
    for (jpeg_saved_marker_ptr m = markers; m != NULL; m = m->next) {
        if (m->marker != JPEG_APP0 + 1 || m->data_length < 14) continue;
        const uint8_t *d = m->data;
        if (memcmp(d, "Exif\0\0", 6) != 0) continue;
        const uint8_t *tiff = d + 6;
        size_t tlen = m->data_length - 6;
        if (tlen < 8) continue;

        bool le = false;
        if (tiff[0] == 'I' && tiff[1] == 'I') le = true;
        else if (tiff[0] == 'M' && tiff[1] == 'M') le = false;
        else continue;

        #define RD16(p) (le ? ((uint16_t)(p)[0] | ((uint16_t)(p)[1] << 8)) \
                            : (((uint16_t)(p)[0] << 8) | (uint16_t)(p)[1]))
        #define RD32(p) (le ? ((uint32_t)(p)[0] | ((uint32_t)(p)[1] << 8) | \
                               ((uint32_t)(p)[2] << 16) | ((uint32_t)(p)[3] << 24)) \
                            : (((uint32_t)(p)[0] << 24) | ((uint32_t)(p)[1] << 16) | \
                               ((uint32_t)(p)[2] << 8) | (uint32_t)(p)[3]))

        if (RD16(tiff + 2) != 42) continue;
        uint32_t ifd_off = RD32(tiff + 4);
        if (ifd_off > tlen - 2) continue;
        uint16_t count = RD16(tiff + ifd_off);
        size_t pos = ifd_off + 2;
        for (uint16_t i = 0; i < count && pos + 12 <= tlen; i++, pos += 12) {
            uint16_t tag = RD16(tiff + pos);
            uint16_t type = RD16(tiff + pos + 2);
            uint32_t cnt = RD32(tiff + pos + 4);
            if (tag == 0x0112 && type == 3 && cnt == 1) {
                uint16_t val = RD16(tiff + pos + 8);
                if (val >= 1 && val <= 8) return (int)val;
            }
        }
        #undef RD16
        #undef RD32
    }
    return 1;
}

static MaError apply_orientation(MaImage *img, int orientation) {
    if (orientation <= 1 || orientation > 8) return MA_OK;
    int w = img->width;
    int h = img->height;
    bool swap = (orientation >= 5);
    int nw = swap ? h : w;
    int nh = swap ? w : h;

    uint8_t *dst = alloc_rgba(nw, nh);
    if (!dst) return MA_ERR_MEM;

    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            int dx = x, dy = y;
            switch (orientation) {
            case 2: dx = w - 1 - x; dy = y; break;
            case 3: dx = w - 1 - x; dy = h - 1 - y; break;
            case 4: dx = x; dy = h - 1 - y; break;
            case 5: dx = y; dy = x; break;
            case 6: dx = h - 1 - y; dy = x; break;
            case 7: dx = h - 1 - y; dy = w - 1 - x; break;
            case 8: dx = y; dy = w - 1 - x; break;
            default: break;
            }
            const uint8_t *sp = img->rgba + ((size_t)y * w + x) * 4;
            uint8_t *dp = dst + ((size_t)dy * nw + dx) * 4;
            memcpy(dp, sp, 4);
        }
    }
    free(img->rgba);
    img->rgba = dst;
    img->width = nw;
    img->height = nh;
    return MA_OK;
}

/* Box downsample by integer factor k >= 2 to keep huge PNG/WebP RSS tiny */
static MaError downsample_box(MaImage *img, int factor) {
    if (factor <= 1) return MA_OK;
    int nw = img->width / factor;
    int nh = img->height / factor;
    if (nw < 1) nw = 1;
    if (nh < 1) nh = 1;
    uint8_t *dst = alloc_rgba(nw, nh);
    if (!dst) return MA_ERR_MEM;

    uint32_t area = (uint32_t)(factor * factor);
    for (int y = 0; y < nh; y++) {
        for (int x = 0; x < nw; x++) {
            uint32_t r = 0, g = 0, b = 0, a = 0;
            int sy0 = y * factor;
            int sx0 = x * factor;
            for (int dy = 0; dy < factor; dy++) {
                int sy = sy0 + dy;
                if (sy >= img->height) sy = img->height - 1;
                const uint8_t *row = img->rgba + ((size_t)sy * img->width) * 4;
                for (int dx = 0; dx < factor; dx++) {
                    int sx = sx0 + dx;
                    if (sx >= img->width) sx = img->width - 1;
                    const uint8_t *p = row + sx * 4;
                    uint32_t pa = p[3];
                    r += p[0] * pa;
                    g += p[1] * pa;
                    b += p[2] * pa;
                    a += pa;
                }
            }
            uint8_t *dp = dst + ((size_t)y * nw + x) * 4;
            uint32_t avg_a = (a + area / 2) / area;
            if (a > 0) {
                dp[0] = (uint8_t)((r + a / 2) / a);
                dp[1] = (uint8_t)((g + a / 2) / a);
                dp[2] = (uint8_t)((b + a / 2) / a);
            }
            dp[3] = (uint8_t)avg_a;
        }
    }
    free(img->rgba);
    img->rgba = dst;
    img->width = nw;
    img->height = nh;
    return MA_OK;
}

static int compute_pre_shrink(int w, int h, int hint_w, int hint_h) {
    if (hint_w <= 0 || hint_h <= 0) return 1;
    int factor = 1;
    int min_w = (hint_w * 5) / 4;
    int min_h = (hint_h * 5) / 4;
    while ((w / (factor * 2)) >= min_w && (h / (factor * 2)) >= min_h && factor < 8) {
        factor *= 2;
    }
    return factor;
}

typedef struct {
    struct jpeg_error_mgr pub;
    jmp_buf env;
} JpgErr;

static void jpg_error_exit(j_common_ptr cinfo) {
    JpgErr *err = (JpgErr *)cinfo->err;
    longjmp(err->env, 1);
}

static MaError load_jpeg(FILE *fp, int hint_w, int hint_h, MaImage *out) {
    struct jpeg_decompress_struct cinfo;
    JpgErr jerr;
    uint8_t *rgba = NULL;
    uint8_t *scan = NULL;

    cinfo.err = jpeg_std_error(&jerr.pub);
    jerr.pub.error_exit = jpg_error_exit;
    if (setjmp(jerr.env)) {
        jpeg_destroy_decompress(&cinfo);
        free(scan);
        free(rgba);
        return MA_ERR_FORMAT;
    }

    jpeg_create_decompress(&cinfo);
    jpeg_stdio_src(&cinfo, fp);
    jpeg_save_markers(&cinfo, JPEG_APP0 + 1, 0xFFFF);
    jpeg_read_header(&cinfo, TRUE);

    int ori = parse_exif_orientation(cinfo.marker_list);

    int pre = compute_pre_shrink((int)cinfo.image_width, (int)cinfo.image_height, hint_w, hint_h);
    cinfo.scale_num = 1;
    cinfo.scale_denom = (unsigned int)pre;

    if (cinfo.jpeg_color_space == JCS_CMYK || cinfo.jpeg_color_space == JCS_YCCK) {
        cinfo.out_color_space = JCS_CMYK;
    } else {
        cinfo.out_color_space = JCS_RGB;
    }

    jpeg_start_decompress(&cinfo);

    int w = (int)cinfo.output_width;
    int h = (int)cinfo.output_height;
    int comps = cinfo.output_components;

    rgba = alloc_rgba(w, h);
    scan = malloc((size_t)w * (size_t)comps);
    if (!rgba || !scan) {
        jpeg_destroy_decompress(&cinfo);
        free(scan);
        free(rgba);
        return MA_ERR_MEM;
    }

    while (cinfo.output_scanline < cinfo.output_height) {
        int y = (int)cinfo.output_scanline;
        JSAMPROW row = scan;
        jpeg_read_scanlines(&cinfo, &row, 1);
        uint8_t *dst = rgba + ((size_t)y * w) * 4;
        if (comps == 3) {
            for (int x = 0; x < w; x++) {
                dst[x * 4 + 0] = scan[x * 3 + 0];
                dst[x * 4 + 1] = scan[x * 3 + 1];
                dst[x * 4 + 2] = scan[x * 3 + 2];
                dst[x * 4 + 3] = 255;
            }
        } else if (comps == 4) {
            /* Inverted Adobe CMYK -> RGB */
            for (int x = 0; x < w; x++) {
                int c = scan[x * 4 + 0];
                int m = scan[x * 4 + 1];
                int yk = scan[x * 4 + 2];
                int k = scan[x * 4 + 3];
                dst[x * 4 + 0] = (uint8_t)((c * k) / 255);
                dst[x * 4 + 1] = (uint8_t)((m * k) / 255);
                dst[x * 4 + 2] = (uint8_t)((yk * k) / 255);
                dst[x * 4 + 3] = 255;
            }
        } else {
            for (int x = 0; x < w; x++) {
                uint8_t v = scan[x];
                dst[x * 4 + 0] = v;
                dst[x * 4 + 1] = v;
                dst[x * 4 + 2] = v;
                dst[x * 4 + 3] = 255;
            }
        }
    }

    jpeg_finish_decompress(&cinfo);
    jpeg_destroy_decompress(&cinfo);
    free(scan);

    out->width = w;
    out->height = h;
    out->rgba = rgba;
    return apply_orientation(out, ori);
}

static MaError load_png(FILE *fp, int hint_w, int hint_h, MaImage *out) {
    png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, NULL, NULL, NULL);
    if (!png) return MA_ERR_MEM;
    png_infop info = png_create_info_struct(png);
    if (!info) {
        png_destroy_read_struct(&png, NULL, NULL);
        return MA_ERR_MEM;
    }

    uint8_t *rgba = NULL;
    png_bytep *rows = NULL;
    if (setjmp(png_jmpbuf(png))) {
        png_destroy_read_struct(&png, &info, NULL);
        free(rows);
        free(rgba);
        return MA_ERR_FORMAT;
    }

    png_init_io(png, fp);
    png_read_info(png, info);

    png_uint_32 w = png_get_image_width(png, info);
    png_uint_32 h = png_get_image_height(png, info);
    png_byte color_type = png_get_color_type(png, info);
    png_byte bit_depth = png_get_bit_depth(png, info);

    if (w == 0 || h == 0 || (uint64_t)w * (uint64_t)h > MA_MAX_PIXELS) {
        png_destroy_read_struct(&png, &info, NULL);
        return MA_ERR_FORMAT;
    }

    if (bit_depth == 16) png_set_strip_16(png);
    if (color_type == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png);
    if (color_type == PNG_COLOR_TYPE_GRAY && bit_depth < 8) png_set_expand_gray_1_2_4_to_8(png);
    if (png_get_valid(png, info, PNG_INFO_tRNS)) png_set_tRNS_to_alpha(png);
    if (color_type == PNG_COLOR_TYPE_GRAY || color_type == PNG_COLOR_TYPE_GRAY_ALPHA) {
        png_set_gray_to_rgb(png);
    }
    if (color_type == PNG_COLOR_TYPE_RGB || color_type == PNG_COLOR_TYPE_GRAY ||
        color_type == PNG_COLOR_TYPE_PALETTE) {
        png_set_filler(png, 0xFF, PNG_FILLER_AFTER);
    }

    png_set_interlace_handling(png);
    png_read_update_info(png, info);

    rgba = alloc_rgba((int)w, (int)h);
    rows = malloc((size_t)h * sizeof(png_bytep));
    if (!rgba || !rows) {
        png_destroy_read_struct(&png, &info, NULL);
        free(rows);
        free(rgba);
        return MA_ERR_MEM;
    }
    for (png_uint_32 y = 0; y < h; y++) {
        rows[y] = rgba + ((size_t)y * w) * 4;
    }

    png_read_image(png, rows);
    png_read_end(png, NULL);
    png_destroy_read_struct(&png, &info, NULL);
    free(rows);

    out->width = (int)w;
    out->height = (int)h;
    out->rgba = rgba;
    int factor = compute_pre_shrink((int)w, (int)h, hint_w, hint_h);
    return downsample_box(out, factor);
}

static MaError load_webp(FILE *fp, int hint_w, int hint_h, MaImage *out) {
    if (fseek(fp, 0, SEEK_END) != 0) return MA_ERR_IO;
    long sz = ftell(fp);
    if (sz <= 0 || (uint64_t)sz > MA_MAX_FILE_BYTES) return MA_ERR_FORMAT;
    rewind(fp);

    uint8_t *buf = malloc((size_t)sz);
    if (!buf) return MA_ERR_MEM;
    if (fread(buf, 1, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        return MA_ERR_IO;
    }

    int w = 0, h = 0;
    if (!WebPGetInfo(buf, (size_t)sz, &w, &h) || w <= 0 || h <= 0) {
        free(buf);
        return MA_ERR_FORMAT;
    }

    uint8_t *rgba = alloc_rgba(w, h);
    if (!rgba) {
        free(buf);
        return MA_ERR_MEM;
    }

    if (!WebPDecodeRGBAInto(buf, (size_t)sz, rgba, (size_t)w * h * 4, w * 4)) {
        free(rgba);
        free(buf);
        return MA_ERR_FORMAT;
    }
    free(buf);

    out->width = w;
    out->height = h;
    out->rgba = rgba;
    int factor = compute_pre_shrink(w, h, hint_w, hint_h);
    return downsample_box(out, factor);
}

static MaError load_netpbm(FILE *fp, bool is_ppm, MaImage *out) {
    int ch = fgetc(fp); /* P */
    (void)ch;
    int kind = fgetc(fp);
    (void)kind;

    int vals[3] = {0, 0, 0};
    int vi = 0;
    while (vi < 3) {
        int c = fgetc(fp);
        if (c == EOF) return MA_ERR_FORMAT;
        if (c == '#') {
            while ((c = fgetc(fp)) != '\n' && c != EOF) {}
            continue;
        }
        if (c <= ' ') continue;
        if (c < '0' || c > '9') return MA_ERR_FORMAT;
        int v = c - '0';
        while ((c = fgetc(fp)) != EOF && c >= '0' && c <= '9') {
            v = v * 10 + (c - '0');
            if (v > 65535) return MA_ERR_FORMAT;
        }
        vals[vi++] = v;
        if (c == '#') {
            while ((c = fgetc(fp)) != '\n' && c != EOF) {}
        }
    }

    int w = vals[0], h = vals[1], maxv = vals[2];
    if (w <= 0 || h <= 0 || maxv <= 0 || maxv > 255) return MA_ERR_FORMAT;

    uint8_t *rgba = alloc_rgba(w, h);
    if (!rgba) return MA_ERR_MEM;

    size_t n = (size_t)w * (size_t)h;
    size_t comps = is_ppm ? 3 : 1;
    uint8_t *raw = malloc(n * comps);
    if (!raw) {
        free(rgba);
        return MA_ERR_MEM;
    }
    if (fread(raw, 1, n * comps, fp) != n * comps) {
        free(raw);
        free(rgba);
        return MA_ERR_FORMAT;
    }
    for (size_t i = 0; i < n; i++) {
        if (is_ppm) {
            rgba[i * 4 + 0] = (uint8_t)((raw[i * 3 + 0] * 255) / maxv);
            rgba[i * 4 + 1] = (uint8_t)((raw[i * 3 + 1] * 255) / maxv);
            rgba[i * 4 + 2] = (uint8_t)((raw[i * 3 + 2] * 255) / maxv);
        } else {
            uint8_t g = (uint8_t)((raw[i] * 255) / maxv);
            rgba[i * 4 + 0] = g;
            rgba[i * 4 + 1] = g;
            rgba[i * 4 + 2] = g;
        }
        rgba[i * 4 + 3] = 255;
    }
    free(raw);
    out->width = w;
    out->height = h;
    out->rgba = rgba;
    return MA_OK;
}

static uint16_t rd_le16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static int32_t rd_le32s(const uint8_t *p) {
    uint32_t u = (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
                 ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    return (int32_t)u;
}

static uint32_t rd_le32u(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static MaError load_bmp(FILE *fp, MaImage *out) {
    uint8_t hdr[54];
    if (fread(hdr, 1, 54, fp) != 54) return MA_ERR_FORMAT;
    uint32_t data_off = rd_le32u(hdr + 10);
    uint32_t dib_size = rd_le32u(hdr + 14);
    if (dib_size < 40 || data_off < 54) return MA_ERR_FORMAT;

    int32_t w = rd_le32s(hdr + 18);
    int32_t h_raw = rd_le32s(hdr + 22);
    uint16_t bpp = rd_le16(hdr + 28);
    uint32_t comp = rd_le32u(hdr + 30);
    if (w <= 0 || h_raw == 0 || (bpp != 24 && bpp != 32) || comp != 0) return MA_ERR_FORMAT;

    bool top_down = h_raw < 0;
    int h = top_down ? -h_raw : h_raw;
    if ((uint64_t)w * (uint64_t)h > MA_MAX_PIXELS) return MA_ERR_FORMAT;

    if (fseek(fp, (long)data_off, SEEK_SET) != 0) return MA_ERR_FORMAT;
    size_t row_bytes = (size_t)w * (bpp / 8);
    size_t stride = (row_bytes + 3) & ~(size_t)3;

    uint8_t *rgba = alloc_rgba(w, h);
    uint8_t *row = malloc(stride);
    if (!rgba || !row) {
        free(row);
        free(rgba);
        return MA_ERR_MEM;
    }

    for (int i = 0; i < h; i++) {
        if (fread(row, 1, stride, fp) != stride) {
            free(row);
            free(rgba);
            return MA_ERR_FORMAT;
        }
        int y = top_down ? i : (h - 1 - i);
        uint8_t *dst = rgba + ((size_t)y * w) * 4;
        for (int x = 0; x < w; x++) {
            int sc = bpp / 8;
            dst[x * 4 + 0] = row[x * sc + 2];
            dst[x * 4 + 1] = row[x * sc + 1];
            dst[x * 4 + 2] = row[x * sc + 0];
            dst[x * 4 + 3] = (bpp == 32) ? row[x * sc + 3] : 255;
        }
    }
    free(row);
    out->width = w;
    out->height = h;
    out->rgba = rgba;
    return MA_OK;
}

MaError ma_image_load(const char *path, int hint_w, int hint_h, MaImage *out) {
    if (!path || !out) return MA_ERR_ARG;
    memset(out, 0, sizeof(*out));
    FILE *fp = fopen(path, "rb");
    if (!fp) return MA_ERR_IO;

    InputFmt fmt = detect_fmt(fp);
    MaError err = MA_ERR_FORMAT;
    switch (fmt) {
    case FMT_PNG:  err = load_png(fp, hint_w, hint_h, out); break;
    case FMT_JPEG: err = load_jpeg(fp, hint_w, hint_h, out); break;
    case FMT_WEBP: err = load_webp(fp, hint_w, hint_h, out); break;
    case FMT_BMP:  err = load_bmp(fp, out); break;
    case FMT_PPM:  err = load_netpbm(fp, true, out); break;
    case FMT_PGM:  err = load_netpbm(fp, false, out); break;
    default:       err = MA_ERR_FORMAT; break;
    }
    fclose(fp);
    return err;
}

MaError ma_image_save_png(const char *path, const MaImage *img) {
    if (!path || !img || !img->rgba || img->width <= 0 || img->height <= 0) return MA_ERR_ARG;
    FILE *fp = fopen(path, "wb");
    if (!fp) return MA_ERR_IO;

    png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, NULL, NULL, NULL);
    if (!png) { fclose(fp); return MA_ERR_MEM; }
    png_infop info = png_create_info_struct(png);
    if (!info) {
        png_destroy_write_struct(&png, NULL);
        fclose(fp);
        return MA_ERR_MEM;
    }

    uint8_t *rgb_row = malloc((size_t)img->width * 3);
    if (!rgb_row) {
        png_destroy_write_struct(&png, &info);
        fclose(fp);
        return MA_ERR_MEM;
    }

    if (setjmp(png_jmpbuf(png))) {
        free(rgb_row);
        png_destroy_write_struct(&png, &info);
        fclose(fp);
        return MA_ERR_IO;
    }

    png_init_io(png, fp);
    png_set_compression_level(png, 3);
    png_set_filter(png, 0, PNG_FILTER_SUB);
    png_set_IHDR(png, info, (png_uint_32)img->width, (png_uint_32)img->height,
                 8, PNG_COLOR_TYPE_RGB, PNG_INTERLACE_NONE,
                 PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
    png_write_info(png, info);

    for (int y = 0; y < img->height; y++) {
        const uint8_t *src = img->rgba + ((size_t)y * img->width) * 4;
        for (int x = 0; x < img->width; x++) {
            rgb_row[x * 3 + 0] = src[x * 4 + 0];
            rgb_row[x * 3 + 1] = src[x * 4 + 1];
            rgb_row[x * 3 + 2] = src[x * 4 + 2];
        }
        png_write_row(png, rgb_row);
    }

    png_write_end(png, NULL);
    free(rgb_row);
    png_destroy_write_struct(&png, &info);
    fclose(fp);
    return MA_OK;
}

MaError ma_image_save_jpeg(const char *path, const MaImage *img, int quality) {
    if (!path || !img || !img->rgba || img->width <= 0 || img->height <= 0) return MA_ERR_ARG;
    if (quality < 1) quality = 1;
    if (quality > 100) quality = 100;

    FILE *fp = fopen(path, "wb");
    if (!fp) return MA_ERR_IO;

    struct jpeg_compress_struct cinfo;
    JpgErr jerr;
    uint8_t *rgb_row = malloc((size_t)img->width * 3);
    if (!rgb_row) { fclose(fp); return MA_ERR_MEM; }

    cinfo.err = jpeg_std_error(&jerr.pub);
    jerr.pub.error_exit = jpg_error_exit;
    if (setjmp(jerr.env)) {
        jpeg_destroy_compress(&cinfo);
        free(rgb_row);
        fclose(fp);
        return MA_ERR_IO;
    }

    jpeg_create_compress(&cinfo);
    jpeg_stdio_dest(&cinfo, fp);
    cinfo.image_width = (JDIMENSION)img->width;
    cinfo.image_height = (JDIMENSION)img->height;
    cinfo.input_components = 3;
    cinfo.in_color_space = JCS_RGB;
    jpeg_set_defaults(&cinfo);
    jpeg_set_quality(&cinfo, quality, TRUE);
    jpeg_start_compress(&cinfo, TRUE);

    for (int y = 0; y < img->height; y++) {
        const uint8_t *src = img->rgba + ((size_t)y * img->width) * 4;
        for (int x = 0; x < img->width; x++) {
            rgb_row[x * 3 + 0] = src[x * 4 + 0];
            rgb_row[x * 3 + 1] = src[x * 4 + 1];
            rgb_row[x * 3 + 2] = src[x * 4 + 2];
        }
        JSAMPROW row = rgb_row;
        jpeg_write_scanlines(&cinfo, &row, 1);
    }

    jpeg_finish_compress(&cinfo);
    jpeg_destroy_compress(&cinfo);
    free(rgb_row);
    fclose(fp);
    return MA_OK;
}

MaError ma_image_save_webp(const char *path, const MaImage *img) {
    if (!path || !img || !img->rgba || img->width <= 0 || img->height <= 0) return MA_ERR_ARG;
    size_t n = (size_t)img->width * (size_t)img->height;
    uint8_t *rgb = malloc(n * 3);
    if (!rgb) return MA_ERR_MEM;
    for (size_t i = 0; i < n; i++) {
        rgb[i * 3 + 0] = img->rgba[i * 4 + 0];
        rgb[i * 3 + 1] = img->rgba[i * 4 + 1];
        rgb[i * 3 + 2] = img->rgba[i * 4 + 2];
    }

    uint8_t *encoded = NULL;
    size_t out_sz = WebPEncodeLosslessRGB(rgb, img->width, img->height, img->width * 3, &encoded);
    free(rgb);
    if (out_sz == 0 || !encoded) return MA_ERR_INTERNAL;

    FILE *fp = fopen(path, "wb");
    if (!fp) {
        WebPFree(encoded);
        return MA_ERR_IO;
    }
    bool ok = fwrite(encoded, 1, out_sz, fp) == out_sz;
    fclose(fp);
    WebPFree(encoded);
    return ok ? MA_OK : MA_ERR_IO;
}

MaError ma_image_save_ppm(const char *path, const MaImage *img) {
    if (!path || !img || !img->rgba || img->width <= 0 || img->height <= 0) return MA_ERR_ARG;
    FILE *fp = fopen(path, "wb");
    if (!fp) return MA_ERR_IO;
    fprintf(fp, "P6\n%d %d\n255\n", img->width, img->height);
    size_t n = (size_t)img->width * (size_t)img->height;
    uint8_t *rgb = malloc(n * 3);
    if (!rgb) { fclose(fp); return MA_ERR_MEM; }
    for (size_t i = 0; i < n; i++) {
        rgb[i * 3 + 0] = img->rgba[i * 4 + 0];
        rgb[i * 3 + 1] = img->rgba[i * 4 + 1];
        rgb[i * 3 + 2] = img->rgba[i * 4 + 2];
    }
    bool ok = fwrite(rgb, 1, n * 3, fp) == n * 3;
    free(rgb);
    fclose(fp);
    return ok ? MA_OK : MA_ERR_IO;
}

void ma_image_free(MaImage *img) {
    if (!img) return;
    free(img->rgba);
    img->rgba = NULL;
    img->width = 0;
    img->height = 0;
}
