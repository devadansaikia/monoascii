#ifndef _WIN32
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#endif
#include "monoascii.h"
#include "ma_internal.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#ifdef _WIN32
#include <io.h>
#include <process.h>
#include <stddef.h>
typedef ptrdiff_t ma_ssize_t;
#define ma_unlink _unlink
#define ma_strtok strtok_s
#define ma_stat _stat
#define ma_stat_t struct _stat
#else
#include <fcntl.h>
#include <signal.h>
#include <strings.h>
#include <sys/wait.h>
#include <unistd.h>
typedef ssize_t ma_ssize_t;
#define ma_unlink unlink
#define ma_strtok strtok_r
#define ma_stat stat
#define ma_stat_t struct stat
#endif

typedef struct {
    int src_w;
    int src_h;
    char r_fps[64];
    char avg_fps[64];
    double fps;
    int64_t nb_frames;
    double duration;
    bool pc_range;
    bool has_audio;
} VideoProbe;

static double parse_ratio(const char *s) {
    if (!s || !s[0]) return 0.0;
    double num = 0.0, den = 1.0;
    if (sscanf(s, "%lf/%lf", &num, &den) == 2 && den > 0.0) {
        return num / den;
    }
    double v = strtod(s, NULL);
    return (v > 0.0) ? v : 0.0;
}

#ifdef _WIN32
static bool write_all(FILE *fp, const uint8_t *buf, size_t n) {
    return fwrite(buf, 1, n, fp) == n;
}

static ma_ssize_t read_all(FILE *fp, uint8_t *buf, size_t n) {
    size_t got = fread(buf, 1, n, fp);
    if (got < n && ferror(fp)) return -1;
    return (ma_ssize_t)got;
}

static bool win_append_cmd_arg(char *dst, size_t cap, size_t *pos, const char *arg) {
    if (*pos > 0) {
        if (*pos + 1 >= cap) return false;
        dst[(*pos)++] = ' ';
    }
    bool need_quote = (arg[0] == '\0');
    for (const char *p = arg; *p; p++) {
        if (*p == ' ' || *p == '\t' || *p == '"' || *p == '&' || *p == '|' ||
            *p == '<' || *p == '>' || *p == '^' || *p == '(' || *p == ')') {
            need_quote = true;
            break;
        }
    }
    if (!need_quote) {
        size_t n = strlen(arg);
        if (*pos + n >= cap) return false;
        memcpy(dst + *pos, arg, n);
        *pos += n;
        dst[*pos] = '\0';
        return true;
    }
    if (*pos + 1 >= cap) return false;
    dst[(*pos)++] = '"';
    for (const char *p = arg; *p; p++) {
        if (*p == '"') {
            if (*pos + 2 >= cap) return false;
            dst[(*pos)++] = '\\';
            dst[(*pos)++] = '"';
        } else {
            if (*pos + 1 >= cap) return false;
            dst[(*pos)++] = *p;
        }
    }
    if (*pos + 1 >= cap) return false;
    dst[(*pos)++] = '"';
    dst[*pos] = '\0';
    return true;
}

typedef FILE *MaPipeHandle;
#define MA_PIPE_INVALID NULL
#define ma_pipe_valid(h) ((h) != NULL)
#define ma_sig_save() do { } while (0)
#define ma_sig_restore() do { } while (0)
#else
static bool write_all(int fd, const uint8_t *buf, size_t n) {
    size_t off = 0;
    while (off < n) {
        ssize_t w = write(fd, buf + off, n - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        off += (size_t)w;
    }
    return true;
}

static ma_ssize_t read_all(int fd, uint8_t *buf, size_t n) {
    size_t off = 0;
    while (off < n) {
        ssize_t r = read(fd, buf + off, n - off);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) break;
        off += (size_t)r;
    }
    return (ma_ssize_t)off;
}

static void enlarge_pipe(int fd) {
#ifdef F_SETPIPE_SZ
    (void)fcntl(fd, F_SETPIPE_SZ, 4 * 1024 * 1024);
#else
    (void)fd;
#endif
}

typedef int MaPipeHandle;
#define MA_PIPE_INVALID (-1)
#define ma_pipe_valid(h) ((h) >= 0)
#define ma_sig_save() sigaction(SIGPIPE, &ign_sa, &old_sa)
#define ma_sig_restore() sigaction(SIGPIPE, &old_sa, NULL)
#endif

static MaError probe_video(const char *in_path, VideoProbe *vp) {
    memset(vp, 0, sizeof(*vp));
    snprintf(vp->r_fps, sizeof(vp->r_fps), "30/1");
    snprintf(vp->avg_fps, sizeof(vp->avg_fps), "30/1");

    char buf[8192];
    size_t len = 0;

#ifdef _WIN32
    char cmd[2048];
    size_t pos = 0;
    cmd[0] = '\0';
    if (!win_append_cmd_arg(cmd, sizeof(cmd), &pos, "ffprobe") ||
        !win_append_cmd_arg(cmd, sizeof(cmd), &pos, "-v") ||
        !win_append_cmd_arg(cmd, sizeof(cmd), &pos, "error") ||
        !win_append_cmd_arg(cmd, sizeof(cmd), &pos, "-show_entries") ||
        !win_append_cmd_arg(cmd, sizeof(cmd), &pos,
            "stream=codec_type,width,height,r_frame_rate,avg_frame_rate,nb_frames,duration,color_range") ||
        !win_append_cmd_arg(cmd, sizeof(cmd), &pos, "-of") ||
        !win_append_cmd_arg(cmd, sizeof(cmd), &pos, "default=noprint_wrappers=1") ||
        !win_append_cmd_arg(cmd, sizeof(cmd), &pos, in_path)) {
        return MA_ERR_ARG;
    }
    FILE *fp = _popen(cmd, "rb");
    if (!fp) return MA_ERR_IO;
    len = fread(buf, 1, sizeof(buf) - 1, fp);
    buf[len] = '\0';
    if (_pclose(fp) != 0) {
        return MA_ERR_IO;
    }
#else
    int pfd[2];
    if (pipe(pfd) != 0) return MA_ERR_IO;

    pid_t pid = fork();
    if (pid < 0) {
        close(pfd[0]);
        close(pfd[1]);
        return MA_ERR_IO;
    }
    if (pid == 0) {
        close(pfd[0]);
        dup2(pfd[1], STDOUT_FILENO);
        close(pfd[1]);
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            dup2(devnull, STDERR_FILENO);
            close(devnull);
        }
        char *const argv[] = {
            "ffprobe", "-v", "error",
            "-show_entries",
            "stream=codec_type,width,height,r_frame_rate,avg_frame_rate,nb_frames,duration,color_range",
            "-of", "default=noprint_wrappers=1",
            (char *)in_path,
            NULL
        };
        execvp("ffprobe", argv);
        _exit(127);
    }

    close(pfd[1]);
    for (;;) {
        if (len + 1 >= sizeof(buf)) break;
        ssize_t r = read(pfd[0], buf + len, sizeof(buf) - 1 - len);
        if (r < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (r == 0) break;
        len += (size_t)r;
    }
    buf[len] = '\0';
    close(pfd[0]);

    int status = 0;
    if (waitpid(pid, &status, 0) < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        return MA_ERR_IO;
    }
#endif

    /* Parse stream blocks separated by codec_type= */
    bool in_video = false;
    bool got_video = false;
    char *save = NULL;
    for (char *line = ma_strtok(buf, "\r\n", &save); line; line = ma_strtok(NULL, "\r\n", &save)) {
        char *eq = strchr(line, '=');
        if (!eq) continue;
        *eq = '\0';
        const char *k = line;
        const char *v = eq + 1;

        if (strcmp(k, "codec_type") == 0) {
            if (strcmp(v, "video") == 0 && !got_video) {
                in_video = true;
                got_video = true;
            } else {
                in_video = false;
                if (strcmp(v, "audio") == 0) vp->has_audio = true;
            }
            continue;
        }
        if (!in_video) continue;

        if (strcmp(k, "width") == 0) vp->src_w = atoi(v);
        else if (strcmp(k, "height") == 0) vp->src_h = atoi(v);
        else if (strcmp(k, "r_frame_rate") == 0) snprintf(vp->r_fps, sizeof(vp->r_fps), "%s", v);
        else if (strcmp(k, "avg_frame_rate") == 0) snprintf(vp->avg_fps, sizeof(vp->avg_fps), "%s", v);
        else if (strcmp(k, "nb_frames") == 0 && strcmp(v, "N/A") != 0) vp->nb_frames = atoll(v);
        else if (strcmp(k, "duration") == 0 && strcmp(v, "N/A") != 0) vp->duration = strtod(v, NULL);
        else if (strcmp(k, "color_range") == 0 && strcmp(v, "pc") == 0) vp->pc_range = true;
    }

    if (!got_video || vp->src_w <= 0 || vp->src_h <= 0) {
        return MA_ERR_FORMAT;
    }

    double r_fps = parse_ratio(vp->r_fps);
    double a_fps = parse_ratio(vp->avg_fps);
    if ((r_fps <= 0.0 || r_fps > 240.0) && a_fps > 0.0 && a_fps <= 240.0) {
        snprintf(vp->r_fps, sizeof(vp->r_fps), "%s", vp->avg_fps);
        vp->fps = a_fps;
    } else if (r_fps > 0.0) {
        vp->fps = r_fps;
    } else {
        snprintf(vp->r_fps, sizeof(vp->r_fps), "30/1");
        vp->fps = 30.0;
    }
    return MA_OK;
}

static void resolve_video_focus(const MaConfig *cfg, float *fx, float *fy) {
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

/* Async double-buffered decoder reader & encoder writer threads */
typedef struct {
    MaPipeHandle fd;
    size_t frame_bytes;
    uint8_t *buf[2];
    ma_ssize_t bytes_read[2];
    bool eof[2];
    bool ready[2];
    bool stop;
    ma_mutex_t mu;
    ma_cond_t cv;
    ma_thread_t th;
} AsyncReader;

static void *reader_thread(void *arg) {
    AsyncReader *ar = (AsyncReader *)arg;
    int slot = 0;
    for (;;) {
        ma_mutex_lock(&ar->mu);
        while (!ar->stop && ar->ready[slot]) {
            ma_cond_wait(&ar->cv, &ar->mu);
        }
        if (ar->stop) {
            ma_mutex_unlock(&ar->mu);
            break;
        }
        ma_mutex_unlock(&ar->mu);

        ma_ssize_t n = read_all(ar->fd, ar->buf[slot], ar->frame_bytes);
        bool is_eof = (n <= 0 || (size_t)n < ar->frame_bytes);

        ma_mutex_lock(&ar->mu);
        ar->bytes_read[slot] = n;
        ar->eof[slot] = is_eof;
        ar->ready[slot] = true;
        ma_cond_signal(&ar->cv);
        ma_mutex_unlock(&ar->mu);

        if (is_eof) break;
        slot ^= 1;
    }
    return NULL;
}

typedef struct {
    MaPipeHandle fd;
    size_t frame_bytes;
    uint8_t *buf[2];
    bool pending[2];
    int write_idx;
    bool stop;
    bool err;
    ma_mutex_t mu;
    ma_cond_t cv;
    ma_thread_t th;
} AsyncWriter;

static void *writer_thread(void *arg) {
    AsyncWriter *aw = (AsyncWriter *)arg;
    int slot = 0;
    for (;;) {
        ma_mutex_lock(&aw->mu);
        while (!aw->pending[slot] && !aw->stop) {
            ma_cond_wait(&aw->cv, &aw->mu);
        }
        if (!aw->pending[slot] && aw->stop) {
            ma_mutex_unlock(&aw->mu);
            break;
        }
        ma_mutex_unlock(&aw->mu);

        if (!aw->err && !write_all(aw->fd, aw->buf[slot], aw->frame_bytes)) {
            ma_mutex_lock(&aw->mu);
            aw->err = true;
            ma_mutex_unlock(&aw->mu);
        }

        ma_mutex_lock(&aw->mu);
        aw->pending[slot] = false;
        ma_cond_signal(&aw->cv);
        ma_mutex_unlock(&aw->mu);

        slot ^= 1;
    }
    return NULL;
}

#ifndef _WIN32
static void print_log_tail(const char *path, const char *label) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return;
    char tmp[1024];
    size_t n = fread(tmp, 1, sizeof(tmp) - 1, fp);
    fclose(fp);
    if (n > 0) {
        tmp[n] = '\0';
        fprintf(stderr, "%s stderr:\n%s\n", label, tmp);
    }
}
#endif

MaError ma_process_video(const char *in_path, const char *out_path,
                         const MaConfig *cfg, MaStats *stats) {
    if (!in_path || !out_path || !cfg) return MA_ERR_ARG;

    double t_start = ma_now_ms();
#ifndef _WIN32
    struct sigaction old_sa, ign_sa;
    memset(&ign_sa, 0, sizeof(ign_sa));
    ign_sa.sa_handler = SIG_IGN;
#endif
    ma_sig_save();

    VideoProbe vp;
    MaError err = probe_video(in_path, &vp);
    if (err != MA_OK) {
        ma_sig_restore();
        return err;
    }

    int out_w = cfg->width;
    int out_h = cfg->height;
    if (out_w <= 0 || out_h <= 0) {
        int dw = 1920, dh = 1080;
        ma_detect_screen_size(&dw, &dh);
        if (out_w <= 0) out_w = dw;
        if (out_h <= 0) out_h = dh;
    }
    out_w &= ~1;
    out_h &= ~1;
    if (out_w < 64 || out_h < 64) {
        ma_sig_restore();
        return MA_ERR_ARG;
    }

    int charset_cnt = 0;
    uint32_t *cps = ma_build_charset(cfg->charset, cfg->custom_chars, &charset_cnt);
    if (!cps) {
        ma_sig_restore();
        return MA_ERR_MEM;
    }

    int px_size = (cfg->font_size > 0) ? cfg->font_size : 14;
    MaFontAtlas atlas = {0};
    if (cfg->cols > 0) {
        MaFontAtlas probe = {0};
        err = ma_font_build_atlas(cfg, 20, cps, charset_cnt, &probe);
        if (err != MA_OK) { free(cps); ma_sig_restore(); return err; }
        double cw_ratio = (double)probe.cell_w / 20.0;
        ma_font_atlas_free(&probe);
        px_size = (int)round(((double)out_w / (double)cfg->cols) / cw_ratio);
        if (px_size < 5) px_size = 5;
        if (px_size > 96) px_size = 96;
    }

    err = ma_font_build_atlas(cfg, px_size, cps, charset_cnt, &atlas);
    free(cps);
    if (err != MA_OK) {
        ma_sig_restore();
        return err;
    }

    int cols = out_w / atlas.cell_w;
    int rows = out_h / atlas.cell_h;
    if (cols < 4 || rows < 4) {
        ma_font_atlas_free(&atlas);
        ma_sig_restore();
        return MA_ERR_ARG;
    }
    int grid_w = cols * atlas.cell_w;
    int grid_h = rows * atlas.cell_h;
    int pad_x = (out_w - grid_w) / 2;
    int pad_y = (out_h - grid_h) / 2;

    int pipe_w = (grid_w + 1) & ~1;
    int pipe_h = (grid_h + 1) & ~1;

    float fx = 0.5f, fy = 0.5f;
    resolve_video_focus(cfg, &fx, &fy);

    /* Build exact decode scale/crop filter matching fit mode */
    char vf_in[512];
    int ax0 = 0, ay0 = 0, ax1 = grid_w, ay1 = grid_h;
    double src_ar = (double)vp.src_w / (double)vp.src_h;
    double dst_ar = (double)grid_w / (double)grid_h;
    if (cfg->fit == MA_FIT_COVER) {
        int sw, sh;
        if (src_ar >= dst_ar) {
            sh = pipe_h;
            sw = ((int)ceil((double)pipe_h * src_ar) + 1) & ~1;
            if (sw < pipe_w) sw = pipe_w;
        } else {
            sw = pipe_w;
            sh = ((int)ceil((double)pipe_w / src_ar) + 1) & ~1;
            if (sh < pipe_h) sh = pipe_h;
        }
        int cx = (int)round((double)(sw - pipe_w) * fx);
        int cy = (int)round((double)(sh - pipe_h) * fy);
        if (cx < 0) cx = 0;
        if (cx > sw - pipe_w) cx = sw - pipe_w;
        if (cy < 0) cy = 0;
        if (cy > sh - pipe_h) cy = sh - pipe_h;
        snprintf(vf_in, sizeof(vf_in), "scale=%d:%d:flags=bicubic,crop=%d:%d:%d:%d",
                 sw, sh, pipe_w, pipe_h, cx, cy);
    } else if (cfg->fit == MA_FIT_CONTAIN) {
        double sc = fmin((double)grid_w / (double)vp.src_w, (double)grid_h / (double)vp.src_h);
        int sw = ((int)round((double)vp.src_w * sc) + 1) & ~1;
        int sh = ((int)round((double)vp.src_h * sc) + 1) & ~1;
        if (sw > pipe_w) sw = pipe_w;
        if (sh > pipe_h) sh = pipe_h;
        if (sw < 2) sw = 2;
        if (sh < 2) sh = 2;
        int px = ((int)round((double)(pipe_w - sw) * fx)) & ~1;
        int py = ((int)round((double)(pipe_h - sh) * fy)) & ~1;
        if (px < 0) px = 0;
        if (px > pipe_w - sw) px = pipe_w - sw;
        if (py < 0) py = 0;
        if (py > pipe_h - sh) py = pipe_h - sh;
        snprintf(vf_in, sizeof(vf_in), "scale=%d:%d:flags=bicubic,pad=%d:%d:%d:%d:color=black",
                 sw, sh, pipe_w, pipe_h, px, py);
        ax0 = px; ay0 = py;
        ax1 = (px + sw < grid_w) ? (px + sw) : grid_w;
        ay1 = (py + sh < grid_h) ? (py + sh) : grid_h;
    } else {
        snprintf(vf_in, sizeof(vf_in), "scale=%d:%d:flags=bicubic", pipe_w, pipe_h);
    }

    MaWorkerPool *pool = ma_pool_create(cfg->threads);
    MaVideoState vs;
    err = ma_video_state_init(&vs, cfg, &atlas, cols, rows, pad_x, pad_y, out_w, out_h,
                              ma_pool_threads(pool));
    vs.full_box = (ax0 == 0 && ay0 == 0 && ax1 == grid_w && ay1 == grid_h);
    vs.temporal_active = (cfg->temporal_stability > 0.02f);
    if (err != MA_OK || !pool) {
        ma_video_state_free(&vs);
        ma_pool_destroy(pool);
        ma_font_atlas_free(&atlas);
        ma_sig_restore();
        return (err != MA_OK) ? err : MA_ERR_MEM;
    }

    size_t in_frame_bytes = (size_t)pipe_w * (size_t)pipe_h * 3 / 2;
    size_t out_frame_bytes = (size_t)out_w * (size_t)out_h * (vs.out_is_gray ? 1 : 3);

    char size_str[32], crf_str[16];
    snprintf(size_str, sizeof(size_str), "%dx%d", out_w, out_h);
    int crf = (cfg->video_crf >= 0 && cfg->video_crf <= 51) ? cfg->video_crf : 31;
    snprintf(crf_str, sizeof(crf_str), "%d", crf);
    const char *vcodec = (cfg->video_codec && cfg->video_codec[0]) ? cfg->video_codec : "libx264";
    const char *vpreset = (cfg->video_preset && cfg->video_preset[0]) ? cfg->video_preset : "fast";
    const char *vpixfmt = (cfg->video_pix_fmt && cfg->video_pix_fmt[0]) ? cfg->video_pix_fmt : "yuv420p";
    if (strcmp(vpixfmt, "yuv420p") != 0 && strcmp(vpixfmt, "yuv444p") != 0) {
        ma_video_state_free(&vs);
        ma_pool_destroy(pool);
        ma_font_atlas_free(&atlas);
        ma_sig_restore();
        return MA_ERR_ARG;
    }
    bool is_x264 = (strcmp(vcodec, "libx264") == 0);
    bool is_x265 = (strcmp(vcodec, "libx265") == 0);
    bool is_vaapi = (strstr(vcodec, "_vaapi") != NULL);
    if (is_vaapi && strcmp(vpixfmt, "yuv444p") == 0) {
        fprintf(stderr, "error: --pix-fmt yuv444p is incompatible with VAAPI codec '%s'\n", vcodec);
        ma_video_state_free(&vs);
        ma_pool_destroy(pool);
        ma_font_atlas_free(&atlas);
        ma_sig_restore();
        return MA_ERR_ARG;
    }

    MaOutputFormat fmt = cfg->out_format;
    if (fmt == MA_OUT_AUTO) fmt = ma_infer_format(out_path);
    bool keep_audio = vp.has_audio && !cfg->no_audio && (fmt != MA_OUT_WEBM);

    char dec_err_log[256], enc_err_log[256];
#ifdef _WIN32
    const char *tmpdir = getenv("TEMP");
    if (!tmpdir || !tmpdir[0]) tmpdir = getenv("TMP");
    if (!tmpdir || !tmpdir[0]) tmpdir = ".";
    snprintf(dec_err_log, sizeof(dec_err_log), "%s\\monoascii_dec_%d.log", tmpdir, (int)_getpid());
    snprintf(enc_err_log, sizeof(enc_err_log), "%s\\monoascii_enc_%d.log", tmpdir, (int)_getpid());

    char dec_cmd[4096], enc_cmd[4096];
    size_t dpos = 0, epos = 0;
    dec_cmd[0] = '\0';
    enc_cmd[0] = '\0';
    bool cmd_ok =
        win_append_cmd_arg(dec_cmd, sizeof(dec_cmd), &dpos, "ffmpeg") &&
        win_append_cmd_arg(dec_cmd, sizeof(dec_cmd), &dpos, "-hide_banner") &&
        win_append_cmd_arg(dec_cmd, sizeof(dec_cmd), &dpos, "-v") &&
        win_append_cmd_arg(dec_cmd, sizeof(dec_cmd), &dpos, "error") &&
        win_append_cmd_arg(dec_cmd, sizeof(dec_cmd), &dpos, "-i") &&
        win_append_cmd_arg(dec_cmd, sizeof(dec_cmd), &dpos, in_path) &&
        win_append_cmd_arg(dec_cmd, sizeof(dec_cmd), &dpos, "-vf") &&
        win_append_cmd_arg(dec_cmd, sizeof(dec_cmd), &dpos, vf_in) &&
        win_append_cmd_arg(dec_cmd, sizeof(dec_cmd), &dpos, "-f") &&
        win_append_cmd_arg(dec_cmd, sizeof(dec_cmd), &dpos, "rawvideo") &&
        win_append_cmd_arg(dec_cmd, sizeof(dec_cmd), &dpos, "-pix_fmt") &&
        win_append_cmd_arg(dec_cmd, sizeof(dec_cmd), &dpos, "yuv420p") &&
        win_append_cmd_arg(dec_cmd, sizeof(dec_cmd), &dpos, "-");

    cmd_ok = cmd_ok &&
        win_append_cmd_arg(enc_cmd, sizeof(enc_cmd), &epos, "ffmpeg") &&
        win_append_cmd_arg(enc_cmd, sizeof(enc_cmd), &epos, "-y") &&
        win_append_cmd_arg(enc_cmd, sizeof(enc_cmd), &epos, "-hide_banner") &&
        win_append_cmd_arg(enc_cmd, sizeof(enc_cmd), &epos, "-v") &&
        win_append_cmd_arg(enc_cmd, sizeof(enc_cmd), &epos, "error") &&
        win_append_cmd_arg(enc_cmd, sizeof(enc_cmd), &epos, "-f") &&
        win_append_cmd_arg(enc_cmd, sizeof(enc_cmd), &epos, "rawvideo") &&
        win_append_cmd_arg(enc_cmd, sizeof(enc_cmd), &epos, "-pix_fmt") &&
        win_append_cmd_arg(enc_cmd, sizeof(enc_cmd), &epos, vs.out_is_gray ? "gray" : "rgb24") &&
        win_append_cmd_arg(enc_cmd, sizeof(enc_cmd), &epos, "-s") &&
        win_append_cmd_arg(enc_cmd, sizeof(enc_cmd), &epos, size_str) &&
        win_append_cmd_arg(enc_cmd, sizeof(enc_cmd), &epos, "-r") &&
        win_append_cmd_arg(enc_cmd, sizeof(enc_cmd), &epos, vp.r_fps) &&
        win_append_cmd_arg(enc_cmd, sizeof(enc_cmd), &epos, "-i") &&
        win_append_cmd_arg(enc_cmd, sizeof(enc_cmd), &epos, "-");
    if (cmd_ok && keep_audio) {
        cmd_ok =
            win_append_cmd_arg(enc_cmd, sizeof(enc_cmd), &epos, "-i") &&
            win_append_cmd_arg(enc_cmd, sizeof(enc_cmd), &epos, in_path) &&
            win_append_cmd_arg(enc_cmd, sizeof(enc_cmd), &epos, "-map") &&
            win_append_cmd_arg(enc_cmd, sizeof(enc_cmd), &epos, "0:v:0") &&
            win_append_cmd_arg(enc_cmd, sizeof(enc_cmd), &epos, "-map") &&
            win_append_cmd_arg(enc_cmd, sizeof(enc_cmd), &epos, "1:a:0?") &&
            win_append_cmd_arg(enc_cmd, sizeof(enc_cmd), &epos, "-c:a") &&
            win_append_cmd_arg(enc_cmd, sizeof(enc_cmd), &epos, "copy");
    } else if (cmd_ok) {
        cmd_ok = win_append_cmd_arg(enc_cmd, sizeof(enc_cmd), &epos, "-an");
    }
    if (cmd_ok) {
        cmd_ok =
            win_append_cmd_arg(enc_cmd, sizeof(enc_cmd), &epos, "-c:v") &&
            win_append_cmd_arg(enc_cmd, sizeof(enc_cmd), &epos, vcodec);
    }
    if (cmd_ok && (is_x264 || is_x265)) {
        cmd_ok =
            win_append_cmd_arg(enc_cmd, sizeof(enc_cmd), &epos, "-preset") &&
            win_append_cmd_arg(enc_cmd, sizeof(enc_cmd), &epos, vpreset) &&
            win_append_cmd_arg(enc_cmd, sizeof(enc_cmd), &epos, "-crf") &&
            win_append_cmd_arg(enc_cmd, sizeof(enc_cmd), &epos, crf_str);
    }
    if (cmd_ok && is_x264) {
        cmd_ok =
            win_append_cmd_arg(enc_cmd, sizeof(enc_cmd), &epos, "-x264-params") &&
            win_append_cmd_arg(enc_cmd, sizeof(enc_cmd), &epos,
                "deblock=-1,-1:aq-mode=2:bframes=8:ref=3:psy-rd=0.4,0.0");
    } else if (cmd_ok && is_x265) {
        cmd_ok =
            win_append_cmd_arg(enc_cmd, sizeof(enc_cmd), &epos, "-tag:v") &&
            win_append_cmd_arg(enc_cmd, sizeof(enc_cmd), &epos, "hvc1");
    }
    if (cmd_ok) {
        cmd_ok =
            win_append_cmd_arg(enc_cmd, sizeof(enc_cmd), &epos, "-pix_fmt") &&
            win_append_cmd_arg(enc_cmd, sizeof(enc_cmd), &epos, vpixfmt);
    }
    if (cmd_ok && (fmt == MA_OUT_MP4 || fmt == MA_OUT_MOV)) {
        cmd_ok =
            win_append_cmd_arg(enc_cmd, sizeof(enc_cmd), &epos, "-movflags") &&
            win_append_cmd_arg(enc_cmd, sizeof(enc_cmd), &epos, "+faststart");
    }
    if (cmd_ok) {
        cmd_ok = win_append_cmd_arg(enc_cmd, sizeof(enc_cmd), &epos, out_path);
    }

    MaPipeHandle dec_in = MA_PIPE_INVALID;
    MaPipeHandle enc_out = MA_PIPE_INVALID;
    if (cmd_ok) {
        dec_in = _popen(dec_cmd, "rb");
        enc_out = _popen(enc_cmd, "wb");
    }
    if (!ma_pipe_valid(dec_in) || !ma_pipe_valid(enc_out)) {
        if (ma_pipe_valid(dec_in)) _pclose(dec_in);
        if (ma_pipe_valid(enc_out)) _pclose(enc_out);
        ma_video_state_free(&vs);
        ma_pool_destroy(pool);
        ma_font_atlas_free(&atlas);
        ma_sig_restore();
        return MA_ERR_IO;
    }
#else
    snprintf(dec_err_log, sizeof(dec_err_log), "/tmp/monoascii_dec_%d.log", (int)getpid());
    snprintf(enc_err_log, sizeof(enc_err_log), "/tmp/monoascii_enc_%d.log", (int)getpid());

    int dec_pipe[2] = {-1, -1};
    int enc_pipe[2] = {-1, -1};
    if (pipe(dec_pipe) != 0 || pipe(enc_pipe) != 0) {
        if (dec_pipe[0] >= 0) { close(dec_pipe[0]); close(dec_pipe[1]); }
        if (enc_pipe[0] >= 0) { close(enc_pipe[0]); close(enc_pipe[1]); }
        ma_video_state_free(&vs);
        ma_pool_destroy(pool);
        ma_font_atlas_free(&atlas);
        ma_sig_restore();
        return MA_ERR_IO;
    }
    enlarge_pipe(dec_pipe[0]);
    enlarge_pipe(enc_pipe[1]);

    pid_t dec_pid = fork();
    if (dec_pid == 0) {
        close(dec_pipe[0]);
        close(enc_pipe[0]);
        close(enc_pipe[1]);
        dup2(dec_pipe[1], STDOUT_FILENO);
        close(dec_pipe[1]);
        int ferr = open(dec_err_log, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (ferr >= 0) { dup2(ferr, STDERR_FILENO); close(ferr); }
        char *const argv[] = {
            "ffmpeg", "-hide_banner", "-v", "error",
            "-i", (char *)in_path,
            "-vf", vf_in,
            "-f", "rawvideo", "-pix_fmt", "yuv420p", "-",
            NULL
        };
        execvp("ffmpeg", argv);
        _exit(127);
    }

    pid_t enc_pid = fork();
    if (enc_pid == 0) {
        close(dec_pipe[0]);
        close(dec_pipe[1]);
        close(enc_pipe[1]);
        dup2(enc_pipe[0], STDIN_FILENO);
        close(enc_pipe[0]);
        int ferr = open(enc_err_log, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (ferr >= 0) { dup2(ferr, STDERR_FILENO); close(ferr); }

        const char *argv[48];
        int ac = 0;
        argv[ac++] = "ffmpeg";
        argv[ac++] = "-y";
        argv[ac++] = "-hide_banner";
        argv[ac++] = "-v";
        argv[ac++] = "error";
        if (is_vaapi) {
            argv[ac++] = "-vaapi_device";
            argv[ac++] = "/dev/dri/renderD128";
        }
        argv[ac++] = "-f";
        argv[ac++] = "rawvideo";
        argv[ac++] = "-pix_fmt";
        argv[ac++] = vs.out_is_gray ? "gray" : "rgb24";
        argv[ac++] = "-s";
        argv[ac++] = size_str;
        argv[ac++] = "-r";
        argv[ac++] = vp.r_fps;
        argv[ac++] = "-i";
        argv[ac++] = "-";
        if (keep_audio) {
            argv[ac++] = "-i";
            argv[ac++] = in_path;
            argv[ac++] = "-map";
            argv[ac++] = "0:v:0";
            argv[ac++] = "-map";
            argv[ac++] = "1:a:0?";
            argv[ac++] = "-c:a";
            argv[ac++] = "copy";
        } else {
            argv[ac++] = "-an";
        }

        if (is_vaapi) {
            argv[ac++] = "-vf";
            argv[ac++] = "format=nv12,hwupload";
            argv[ac++] = "-c:v";
            argv[ac++] = vcodec;
            argv[ac++] = "-qp";
            argv[ac++] = crf_str;
        } else {
            argv[ac++] = "-c:v";
            argv[ac++] = vcodec;
            if (is_x264 || is_x265) {
                argv[ac++] = "-preset";
                argv[ac++] = vpreset;
                argv[ac++] = "-crf";
                argv[ac++] = crf_str;
            }
            if (is_x264) {
                argv[ac++] = "-x264-params";
                argv[ac++] = "deblock=-1,-1:aq-mode=2:bframes=8:ref=3:psy-rd=0.4,0.0";
            } else if (is_x265) {
                argv[ac++] = "-tag:v";
                argv[ac++] = "hvc1";
            }
            argv[ac++] = "-pix_fmt";
            argv[ac++] = vpixfmt;
        }
        if (fmt == MA_OUT_MP4 || fmt == MA_OUT_MOV) {
            argv[ac++] = "-movflags";
            argv[ac++] = "+faststart";
        }
        argv[ac++] = out_path;
        argv[ac] = NULL;
        execvp("ffmpeg", (char *const *)argv);
        _exit(127);
    }

    close(dec_pipe[1]);
    close(enc_pipe[0]);

    if (dec_pid < 0 || enc_pid < 0) {
        close(dec_pipe[0]);
        close(enc_pipe[1]);
        if (dec_pid > 0) waitpid(dec_pid, NULL, 0);
        if (enc_pid > 0) waitpid(enc_pid, NULL, 0);
        ma_unlink(dec_err_log);
        ma_unlink(enc_err_log);
        ma_video_state_free(&vs);
        ma_pool_destroy(pool);
        ma_font_atlas_free(&atlas);
        ma_sig_restore();
        return MA_ERR_IO;
    }

    MaPipeHandle dec_in = dec_pipe[0];
    MaPipeHandle enc_out = enc_pipe[1];
#endif

    AsyncReader ar = { .fd = dec_in, .frame_bytes = in_frame_bytes };
    AsyncWriter aw = { .fd = enc_out, .frame_bytes = out_frame_bytes };
    ar.buf[0] = malloc(in_frame_bytes);
    ar.buf[1] = malloc(in_frame_bytes);
    aw.buf[0] = malloc(out_frame_bytes);
    aw.buf[1] = malloc(out_frame_bytes);
    ma_mutex_init(&ar.mu);
    ma_cond_init(&ar.cv);
    ma_mutex_init(&aw.mu);
    ma_cond_init(&aw.cv);

    if (!ar.buf[0] || !ar.buf[1] || !aw.buf[0] || !aw.buf[1]) {
        free(ar.buf[0]); free(ar.buf[1]); free(aw.buf[0]); free(aw.buf[1]);
        ma_mutex_destroy(&ar.mu);
        ma_cond_destroy(&ar.cv);
        ma_mutex_destroy(&aw.mu);
        ma_cond_destroy(&aw.cv);
#ifdef _WIN32
        _pclose(dec_in);
        _pclose(enc_out);
#else
        close(dec_pipe[0]); close(enc_pipe[1]);
        waitpid(dec_pid, NULL, 0); waitpid(enc_pid, NULL, 0);
#endif
        ma_unlink(dec_err_log); ma_unlink(enc_err_log);
        ma_video_state_free(&vs);
        ma_pool_destroy(pool);
        ma_font_atlas_free(&atlas);
        ma_sig_restore();
        return MA_ERR_MEM;
    }

    ma_thread_create(&ar.th, reader_thread, &ar);
    ma_thread_create(&aw.th, writer_thread, &aw);

    int frames = 0;
    const char *prog_env = getenv("MA_PROGRESS");
    bool emit_progress = (prog_env && prog_env[0] == '1');
    int64_t total_est = (vp.nb_frames > 0)
        ? vp.nb_frames
        : (int64_t)llround(vp.duration * vp.fps);
    double sum_wait_dec = 0.0, sum_prep = 0.0, sum_match = 0.0, sum_render = 0.0, sum_wait_enc = 0.0;
    MaRenderMode rmode = cfg->mode;
    int rslot = 0, wslot = 0;

    for (;;) {
        double t0 = ma_now_ms();
        ma_mutex_lock(&ar.mu);
        while (!ar.ready[rslot]) {
            ma_cond_wait(&ar.cv, &ar.mu);
        }
        bool is_eof = ar.eof[rslot];
        ma_ssize_t nread = ar.bytes_read[rslot];
        ma_mutex_unlock(&ar.mu);
        double t1 = ma_now_ms();
        sum_wait_dec += (t1 - t0);

        if (is_eof) {
            if (nread < 0) err = MA_ERR_IO;
            break;
        }

        bool write_alpha = !vs.alpha_initialized || !vs.full_box;
        ma_yuv420_to_lstar_mt(pool, ar.buf[rslot], pipe_w, pipe_h, grid_w, grid_h,
                              vp.pc_range, ax0, ay0, ax1, ay1, vs.lum, vs.alpha, write_alpha, &vs);
        vs.alpha_initialized = true;
        double tyuv = ma_now_ms();
        vs.prof_yuv_ms += (tyuv - t1);

        ma_mutex_lock(&ar.mu);
        ar.ready[rslot] = false;
        ma_cond_signal(&ar.cv);
        ma_mutex_unlock(&ar.mu);
        rslot ^= 1;

        MaWorkField wf = {0};
        err = ma_preprocess_work(NULL, cfg, grid_w, grid_h, fx, fy, pool, &vs, &wf);
        double t2 = ma_now_ms();
        sum_prep += (t2 - t1);
        if (err != MA_OK) break;

        rmode = wf.resolved_mode;
        MaGrid grid = {0};
        err = ma_match_grid_fast(&wf, &atlas, cfg, cols, rows, pad_x, pad_y, out_w, out_h,
                                 pool, &vs, &grid);
        double t3 = ma_now_ms();
        sum_match += (t3 - t2);
        ma_work_field_free(&wf);
        if (err != MA_OK) break;

        err = ma_render_video_frame(&grid, &atlas, cfg, pool, &vs);
        double t4 = ma_now_ms();
        sum_render += (t4 - t3);
        if (err != MA_OK) break;

        ma_mutex_lock(&aw.mu);
        while (aw.pending[wslot] && !aw.err) {
            ma_cond_wait(&aw.cv, &aw.mu);
        }
        bool werr = aw.err;
        ma_mutex_unlock(&aw.mu);
        if (werr) {
            err = MA_ERR_IO;
            break;
        }

        memcpy(aw.buf[wslot], vs.out_buf, out_frame_bytes);
        ma_mutex_lock(&aw.mu);
        aw.pending[wslot] = true;
        ma_cond_signal(&aw.cv);
        ma_mutex_unlock(&aw.mu);
        double t5 = ma_now_ms();
        sum_wait_enc += (t5 - t4);

        wslot ^= 1;
        frames++;
        if (emit_progress && (frames == 1 || (frames & 3) == 0)) {
            fprintf(stderr, "PROGRESS %d/%lld\n", frames, (long long)total_est);
            fflush(stderr);
        }
    }
    if (emit_progress && frames > 0) {
        fprintf(stderr, "PROGRESS %d/%lld\n", frames, (long long)(total_est > frames ? total_est : frames));
        fflush(stderr);
    }

    ma_mutex_lock(&ar.mu);
    ar.stop = true;
    ma_cond_broadcast(&ar.cv);
    ma_mutex_unlock(&ar.mu);
    ma_thread_join(ar.th);

    ma_mutex_lock(&aw.mu);
    aw.stop = true;
    ma_cond_broadcast(&aw.cv);
    ma_mutex_unlock(&aw.mu);
    ma_thread_join(aw.th);

    bool write_failed = aw.err;

    ma_mutex_destroy(&ar.mu);
    ma_cond_destroy(&ar.cv);
    ma_mutex_destroy(&aw.mu);
    ma_cond_destroy(&aw.cv);
    free(ar.buf[0]); free(ar.buf[1]);
    free(aw.buf[0]); free(aw.buf[1]);

#ifdef _WIN32
    int dec_st = _pclose(dec_in);
    int enc_st = _pclose(enc_out);
    if (write_failed || enc_st != 0) {
        if (err == MA_OK) err = MA_ERR_IO;
    }
    if (dec_st != 0) {
        if (err == MA_OK) err = MA_ERR_IO;
    }
#else
    close(dec_pipe[0]);
    close(enc_pipe[1]);

    int dec_st = 0, enc_st = 0;
    waitpid(dec_pid, &dec_st, 0);
    waitpid(enc_pid, &enc_st, 0);

    if (write_failed || !WIFEXITED(enc_st) || WEXITSTATUS(enc_st) != 0) {
        print_log_tail(enc_err_log, "ffmpeg encode");
        if (err == MA_OK) err = MA_ERR_IO;
    }
    if (!WIFEXITED(dec_st) || WEXITSTATUS(dec_st) != 0) {
        print_log_tail(dec_err_log, "ffmpeg decode");
        if (err == MA_OK) err = MA_ERR_IO;
    }
#endif
    if (frames == 0 && err == MA_OK) err = MA_ERR_FORMAT;

    ma_unlink(dec_err_log);
    ma_unlink(enc_err_log);

    double total_ms = ma_now_ms() - t_start;
    const char *prof_env = getenv("MA_PROFILE");
    if (prof_env && prof_env[0] == '1' && frames > 0) {
        double bd_pct = vs.prof_blk_total ? (100.0 * (double)vs.prof_blk_dirty / (double)vs.prof_blk_total) : 100.0;
        fprintf(stderr,
                "PROFILE prep/f: yuv=%.2fms hist=%.2fms lut=%.2fms clahe=%.2fms blur=%.2fms scharr=%.2fms (match=%.2fms rend=%.2fms) blk_dirty=%.1f%% resets=%llu\n",
                vs.prof_yuv_ms / frames, vs.prof_hist_ms / frames, vs.prof_lut_ms / frames,
                vs.prof_clahe_ms / frames, vs.prof_blur_ms / frames, vs.prof_scharr_ms / frames,
                sum_match / frames, sum_render / frames, bd_pct,
                (unsigned long long)vs.prof_full_resets);
    }
    if (stats) {
        ma_stat_t st_in = {0}, st_out = {0};
        ma_stat(in_path, &st_in);
        ma_stat(out_path, &st_out);
        stats->src_w = vp.src_w;
        stats->src_h = vp.src_h;
        stats->out_w = out_w;
        stats->out_h = out_h;
        stats->cols = cols;
        stats->rows = rows;
        stats->cell_w = atlas.cell_w;
        stats->cell_h = atlas.cell_h;
        stats->resolved_mode = rmode;
        stats->decode_ms = sum_wait_dec;
        stats->prep_ms = sum_prep;
        stats->match_ms = sum_match;
        stats->render_ms = sum_render;
        stats->encode_ms = sum_wait_enc;
        stats->total_ms = total_ms;
        stats->frames = frames;
        stats->fps = vp.fps;
        stats->src_bytes = (uint64_t)st_in.st_size;
        stats->out_bytes = (uint64_t)st_out.st_size;
        stats->skipped_cells = vs.skipped_cells;
        stats->total_cells = vs.total_cells_seen;
    }

    ma_video_state_free(&vs);
    ma_pool_destroy(pool);
    ma_font_atlas_free(&atlas);
    ma_sig_restore();
    return err;
}
