use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use gpui::RenderImage;

use crate::export::{exe_name, hide_console_window};
use crate::gpu::{RenderBackend, gpu_is_active};
use crate::state::{StudioParams, playback_dims_and_font_for_backend};
use crate::worker::{SourceImage, bgra_to_render_image, rgba_to_render_image};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MediaKind {
    Image,
    Video,
    PresetJson,
}

/// Classify a dropped or opened file path by extension (case-insensitive).
/// Video extensions match `ma_is_video_path()` in `src/palette.c`.
pub fn classify_path(path: &Path) -> Option<MediaKind> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    match ext.as_str() {
        "json" => Some(MediaKind::PresetJson),
        "mp4" | "mkv" | "webm" | "mov" | "m4v" | "avi" | "gif" => Some(MediaKind::Video),
        "png" | "jpg" | "jpeg" | "webp" | "bmp" | "ppm" | "pgm" => Some(MediaKind::Image),
        _ => None,
    }
}

#[derive(Clone, Debug)]
pub struct VideoInfo {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub duration_secs: f64,
    pub frame_count: u64,
    pub has_audio: bool,
}

fn parse_ratio(s: &str) -> f64 {
    let trimmed = s.trim();
    if trimmed.is_empty() || trimmed == "N/A" {
        return 0.0;
    }
    if let Some((n, d)) = trimmed.split_once('/') {
        let num: f64 = n.trim().parse().unwrap_or(0.0);
        let den: f64 = d.trim().parse().unwrap_or(0.0);
        if den > 0.0 && num.is_finite() && den.is_finite() {
            return num / den;
        }
        return 0.0;
    }
    let v: f64 = trimmed.parse().unwrap_or(0.0);
    if v.is_finite() && v > 0.0 { v } else { 0.0 }
}

/// Parse `ffprobe -of default=noprint_wrappers=1` stream + format output into `VideoInfo`.
pub fn parse_ffprobe_output(raw: &str) -> Result<VideoInfo, String> {
    let mut width = 0u32;
    let mut height = 0u32;
    let mut r_fps = 0.0f64;
    let mut avg_fps = 0.0f64;
    let mut stream_dur = 0.0f64;
    let mut format_dur = 0.0f64;
    let mut nb_frames = 0u64;
    let mut has_audio = false;
    let mut got_video = false;
    let mut in_video = false;

    for line in raw.lines() {
        let Some((k, v)) = line.trim().split_once('=') else {
            continue;
        };
        let v = v.trim();
        match k {
            "codec_type" => {
                if v == "video" && !got_video {
                    in_video = true;
                    got_video = true;
                } else {
                    in_video = false;
                    if v == "audio" {
                        has_audio = true;
                    }
                }
            }
            "duration" if v != "N/A" => {
                let d: f64 = v.parse().unwrap_or(0.0);
                if d.is_finite() && d > 0.0 {
                    if in_video {
                        stream_dur = d;
                    } else if format_dur <= 0.0 {
                        format_dur = d;
                    }
                }
            }
            "width" if in_video => {
                width = v.parse().unwrap_or(0);
            }
            "height" if in_video => {
                height = v.parse().unwrap_or(0);
            }
            "r_frame_rate" if in_video => {
                r_fps = parse_ratio(v);
            }
            "avg_frame_rate" if in_video => {
                avg_fps = parse_ratio(v);
            }
            "nb_frames" if in_video && v != "N/A" => {
                nb_frames = v.parse().unwrap_or(0);
            }
            _ => {}
        }
    }

    if !got_video || width == 0 || height == 0 {
        return Err("No readable video stream found".to_string());
    }

    let fps = if r_fps > 0.0 && r_fps <= 240.0 {
        r_fps
    } else if avg_fps > 0.0 && avg_fps <= 240.0 {
        avg_fps
    } else {
        30.0
    };

    let mut duration_secs = if stream_dur > 0.0 {
        stream_dur
    } else {
        format_dur
    };
    if duration_secs <= 0.0 && nb_frames > 0 && fps > 0.0 {
        duration_secs = nb_frames as f64 / fps;
    }
    let frame_count = if nb_frames > 0 {
        nb_frames
    } else if duration_secs > 0.0 {
        (duration_secs * fps).round().max(1.0) as u64
    } else {
        1
    };

    Ok(VideoInfo {
        width,
        height,
        fps,
        duration_secs,
        frame_count,
        has_audio,
    })
}

pub fn probe_video(path: &Path) -> Result<VideoInfo, String> {
    let mut cmd = Command::new(exe_name("ffprobe"));
    hide_console_window(&mut cmd);
    let out = cmd
        .args([
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=codec_type,width,height,r_frame_rate,avg_frame_rate,nb_frames,duration",
            "-of",
            "default=noprint_wrappers=1",
        ])
        .arg(path)
        .output()
        .map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                "ffprobe not found — install ffmpeg".to_string()
            } else {
                format!("failed to run ffprobe: {e}")
            }
        })?;

    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(if stderr.is_empty() {
            "ffprobe failed to read video metadata".to_string()
        } else {
            format!("ffprobe error: {stderr}")
        });
    }
    let text = String::from_utf8_lossy(&out.stdout);
    parse_ffprobe_output(&text)
}

pub fn format_timestamp(secs: f64) -> String {
    let s = if secs.is_finite() && secs > 0.0 {
        secs
    } else {
        0.0
    };
    let total_tenths = (s * 10.0).round() as u64;
    let tenths = total_tenths % 10;
    let total_secs = total_tenths / 10;
    let mins = total_secs / 60;
    let rem_secs = total_secs % 60;
    format!("{mins:02}:{rem_secs:02}.{tenths}")
}

pub fn rgb24_to_rgba(rgb: &[u8], out: &mut Vec<u8>) {
    let pixels = rgb.len() / 3;
    let needed = pixels * 4;
    if out.len() != needed {
        out.resize(needed, 255);
    }
    for (src, dst) in rgb.chunks_exact(3).zip(out.chunks_exact_mut(4)) {
        dst[0] = src[0];
        dst[1] = src[1];
        dst[2] = src[2];
    }
}

pub fn preview_decode_dims(info: &VideoInfo, target_w: u32, target_h: u32) -> (u32, u32) {
    let max_w = (target_w / 2).max(160).min(info.width.max(160));
    let max_h = (target_h / 2).max(90).min(info.height.max(90));
    let ar = info.width as f64 / info.height.max(1) as f64;
    let mut pw = max_w;
    let mut ph = (pw as f64 / ar).round() as u32;
    if ph > max_h {
        ph = max_h;
        pw = (ph as f64 * ar).round() as u32;
    }
    pw = (pw.max(64)) & !1;
    ph = (ph.max(64)) & !1;
    (pw, ph)
}

fn read_exact_or_eof(reader: &mut impl Read, buf: &mut [u8]) -> std::io::Result<bool> {
    let mut off = 0usize;
    while off < buf.len() {
        match reader.read(&mut buf[off..]) {
            Ok(0) => return Ok(false),
            Ok(n) => off += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(true)
}

pub fn decode_single_frame(
    path: &Path,
    info: &VideoInfo,
    timestamp_secs: f64,
    decode_w: u32,
    decode_h: u32,
) -> Result<SourceImage, String> {
    let dw = decode_w.max(2) & !1;
    let dh = decode_h.max(2) & !1;
    let clamped_t = if info.duration_secs > 0.0 {
        timestamp_secs.clamp(0.0, (info.duration_secs - 0.001).max(0.0))
    } else {
        timestamp_secs.max(0.0)
    };
    let ts = format!("{clamped_t:.4}");
    let vf = format!("scale={dw}:{dh}:flags=fast_bilinear");

    let mut cmd = Command::new(exe_name("ffmpeg"));
    hide_console_window(&mut cmd);
    let mut child = cmd
        .args(["-hide_banner", "-v", "error", "-ss", &ts, "-i"])
        .arg(path)
        .args([
            "-frames:v",
            "1",
            "-vf",
            &vf,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                "ffmpeg not found — install ffmpeg".to_string()
            } else {
                format!("failed to spawn ffmpeg: {e}")
            }
        })?;

    let expected = (dw as usize) * (dh as usize) * 3;
    let mut rgb = vec![0u8; expected];
    let got_frame = if let Some(mut stdout) = child.stdout.take() {
        read_exact_or_eof(&mut stdout, &mut rgb).unwrap_or(false)
    } else {
        false
    };
    let mut err_text = String::new();
    if let Some(mut stderr) = child.stderr.take() {
        let _ = stderr.read_to_string(&mut err_text);
    }
    let _ = child.wait();

    if !got_frame {
        let msg = err_text.trim();
        return Err(if msg.is_empty() {
            "Could not decode video frame at timestamp".to_string()
        } else {
            format!("ffmpeg frame error: {msg}")
        });
    }

    let mut rgba = Vec::with_capacity((dw as usize) * (dh as usize) * 4);
    rgb24_to_rgba(&rgb, &mut rgba);
    let preview_image = rgba_to_render_image(&rgba, dw, dh)?;
    Ok(SourceImage {
        width: dw,
        height: dh,
        rgba,
        preview_image,
    })
}

pub struct SeekJob {
    pub generation: u64,
    pub path: PathBuf,
    pub info: VideoInfo,
    pub timestamp_secs: f64,
    pub decode_w: u32,
    pub decode_h: u32,
    pub preview: bool,
}

pub struct SeekResult {
    pub generation: u64,
    pub timestamp_secs: f64,
    pub source: Result<SourceImage, String>,
    pub preview: bool,
}

struct SeekSlot {
    pending: Option<SeekJob>,
    shutdown: bool,
}

/// Latest-wins single-frame seeker thread so timeline scrubbing never queues stale ffmpeg calls.
pub struct VideoFrameWorker {
    slot: Arc<(Mutex<SeekSlot>, Condvar)>,
}

impl VideoFrameWorker {
    pub fn spawn() -> (Self, mpsc::Receiver<SeekResult>) {
        let slot = Arc::new((
            Mutex::new(SeekSlot {
                pending: None,
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let (tx, rx) = mpsc::channel::<SeekResult>();
        let worker_slot = Arc::clone(&slot);

        thread::Builder::new()
            .name("monoascii-seek".into())
            .spawn(move || {
                loop {
                    let job = {
                        let (lock, cv) = &*worker_slot;
                        let mut guard = lock.lock().unwrap();
                        while guard.pending.is_none() && !guard.shutdown {
                            guard = cv.wait(guard).unwrap();
                        }
                        if guard.shutdown {
                            break;
                        }
                        guard.pending.take()
                    };
                    let Some(job) = job else { continue };
                    let source = decode_single_frame(
                        &job.path,
                        &job.info,
                        job.timestamp_secs,
                        job.decode_w,
                        job.decode_h,
                    );
                    if tx
                        .send(SeekResult {
                            generation: job.generation,
                            timestamp_secs: job.timestamp_secs,
                            source,
                            preview: job.preview,
                        })
                        .is_err()
                    {
                        break;
                    }
                }
            })
            .expect("failed to spawn video seek worker");

        (Self { slot }, rx)
    }

    pub fn submit(&self, job: SeekJob) {
        let (lock, cv) = &*self.slot;
        let mut guard = lock.lock().unwrap();
        guard.pending = Some(job);
        cv.notify_one();
    }
}

impl Drop for VideoFrameWorker {
    fn drop(&mut self) {
        let (lock, cv) = &*self.slot;
        let mut guard = lock.lock().unwrap();
        guard.shutdown = true;
        cv.notify_one();
    }
}

pub struct PlaybackFrame {
    pub rendered: Arc<RenderImage>,
    pub source_preview: Option<Arc<RenderImage>>,
    pub timestamp_secs: f64,
    pub cols: i32,
    pub rows: i32,
    pub out_w: u32,
    pub out_h: u32,
    pub render_ms: f64,
    pub is_preview: bool,
    pub used_gpu: bool,
}

/// Smooth looped WYSIWYG player using a persistent `MaSession` + fused BGRA output.
/// Killing/dropping `VideoPlayer` immediately kills and reaps the streaming `ffmpeg` process.
pub struct VideoPlayer {
    stop_flag: Arc<AtomicBool>,
    child_slot: Arc<Mutex<Option<Child>>>,
    thread: Option<thread::JoinHandle<()>>,
}

/// Cap preview playback frame rate to 30 fps so `ffmpeg` never software-scales
/// 60 fps frames that would just be discarded by the live preview loop.
pub fn playback_fps(source_fps: f64) -> f64 {
    let f = if source_fps.is_finite() && source_fps > 0.0 {
        source_fps
    } else {
        30.0
    };
    f.clamp(1.0, 30.0)
}

/// Reserve headroom for `ffmpeg -threads 2` and the compositor during live playback.
/// Empirically on a 12-thread Intel Core 5 210H, 6 threads runs 1080p CRT at 32.0 fps
/// with -29.9% total CPU work vs. 12 threads (164 vs 234 ms/f).
pub fn playback_session_threads(online_cpus: usize) -> i32 {
    online_cpus.saturating_sub(2).clamp(2, 6) as i32
}

/// Build arguments for the preview streaming `ffmpeg` child process.
/// Note: `-hwaccel auto` / VAAPI was empirically slower + higher CPU on rawvideo RGB24 pipe
/// output due to GPU->CPU readback (4K60: 1.30s/2.49s vs SW 0.56s/2.18s), so stay SW.
pub fn build_preview_ffmpeg_args(
    path: &Path,
    start_secs: f64,
    source_fps: f64,
    dw: u32,
    dh: u32,
) -> Vec<String> {
    let ts = format!("{start_secs:.4}");
    let vf = if source_fps > 30.0 {
        format!("fps=30,scale={dw}:{dh}:flags=fast_bilinear")
    } else {
        format!("scale={dw}:{dh}:flags=fast_bilinear")
    };
    vec![
        "-hide_banner".to_string(),
        "-v".to_string(),
        "error".to_string(),
        "-threads".to_string(),
        "2".to_string(),
        "-ss".to_string(),
        ts,
        "-i".to_string(),
        path.to_string_lossy().into_owned(),
        "-vf".to_string(),
        vf,
        "-f".to_string(),
        "rawvideo".to_string(),
        "-pix_fmt".to_string(),
        "rgb24".to_string(),
        "-".to_string(),
    ]
}

impl VideoPlayer {
    pub fn start(
        path: PathBuf,
        info: VideoInfo,
        start_secs: f64,
        params_ref: Arc<Mutex<StudioParams>>,
        compare_active: Arc<AtomicBool>,
        latest_frame: Arc<Mutex<Option<PlaybackFrame>>>,
        wake_tx: mpsc::SyncSender<()>,
    ) -> Self {
        let stop_flag = Arc::new(AtomicBool::new(false));
        let child_slot: Arc<Mutex<Option<Child>>> = Arc::new(Mutex::new(None));

        let stop_bg = Arc::clone(&stop_flag);
        let child_bg = Arc::clone(&child_slot);

        let handle = thread::Builder::new()
            .name("monoascii-player".into())
            .spawn(move || {
                let cpus = thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4);
                let sess_threads = playback_session_threads(cpus);
                let mut backend = RenderBackend::new(sess_threads).ok();
                let fps = playback_fps(info.fps);
                let frame_interval = Duration::from_secs_f64(1.0 / fps);
                let mut cur_t = if info.duration_secs > 0.0 {
                    start_secs.clamp(0.0, (info.duration_secs - 0.001).max(0.0))
                } else {
                    start_secs.max(0.0)
                };

                let mut rgb: Vec<u8> = Vec::new();
                let mut rgba: Vec<u8> = Vec::new();

                while !stop_bg.load(Ordering::Acquire) {
                    let init_params = params_ref.lock().unwrap().clone();
                    let (init_tw, init_th) = init_params.output.dimensions(info.width, info.height);
                    let (init_pw, init_ph, _, _) = playback_dims_and_font_for_backend(
                        init_tw,
                        init_th,
                        init_params.font_size,
                        gpu_is_active(),
                    );
                    let dw = init_pw.min(info.width.max(64)).max(2) & !1;
                    let dh = init_ph.min(info.height.max(64)).max(2) & !1;
                    let frame_bytes = (dw as usize) * (dh as usize) * 3;
                    rgb.resize(frame_bytes, 0);
                    rgba.resize((dw as usize) * (dh as usize) * 4, 255);

                    let ff_args = build_preview_ffmpeg_args(&path, cur_t, info.fps, dw, dh);
                    let mut cmd = Command::new(exe_name("ffmpeg"));
                    hide_console_window(&mut cmd);
                    let spawn_res = cmd
                        .args(&ff_args)
                        .stdout(Stdio::piped())
                        .stderr(Stdio::null())
                        .spawn();

                    let Ok(mut child) = spawn_res else {
                        break;
                    };
                    let Some(mut stdout) = child.stdout.take() else {
                        let _ = child.kill();
                        let _ = child.wait();
                        break;
                    };
                    *child_bg.lock().unwrap() = Some(child);

                    let pass_start_t = cur_t;
                    let mut pass_frames = 0u64;
                    let mut next_deadline = Instant::now();
                    let mut restart_for_resize = false;

                    while !stop_bg.load(Ordering::Acquire) {
                        match read_exact_or_eof(&mut stdout, &mut rgb) {
                            Ok(true) => {}
                            _ => break,
                        }
                        if stop_bg.load(Ordering::Acquire) {
                            break;
                        }

                        let frame_t = pass_start_t + (pass_frames as f64) / fps;
                        cur_t = if info.duration_secs > 0.0 {
                            frame_t % info.duration_secs
                        } else {
                            frame_t
                        };
                        pass_frames += 1;

                        // Drop up to 2 frames if behind wall-clock pacing so playback never lags.
                        let now = Instant::now();
                        if now > next_deadline + frame_interval {
                            let mut dropped = 0;
                            while dropped < 2 && Instant::now() > next_deadline + frame_interval {
                                if stop_bg.load(Ordering::Acquire) {
                                    break;
                                }
                                if !matches!(read_exact_or_eof(&mut stdout, &mut rgb), Ok(true)) {
                                    break;
                                }
                                let ft = pass_start_t + (pass_frames as f64) / fps;
                                cur_t = if info.duration_secs > 0.0 {
                                    ft % info.duration_secs
                                } else {
                                    ft
                                };
                                pass_frames += 1;
                                next_deadline += frame_interval;
                                dropped += 1;
                            }
                            if next_deadline < Instant::now() {
                                next_deadline = Instant::now();
                            }
                        }

                        let live_params = params_ref.lock().unwrap().clone();
                        let (tw, th) = live_params.output.dimensions(info.width, info.height);
                        let (pw, ph, p_font, is_scaled) = playback_dims_and_font_for_backend(
                            tw,
                            th,
                            live_params.font_size,
                            gpu_is_active(),
                        );
                        let want_dw = pw.min(info.width.max(64)).max(2) & !1;
                        let want_dh = ph.min(info.height.max(64)).max(2) & !1;
                        if want_dw != dw || want_dh != dh {
                            restart_for_resize = true;
                            break;
                        }
                        let cfg = live_params.to_ma_config_scaled(pw, ph, p_font);

                        rgb24_to_rgba(&rgb, &mut rgba);
                        let source_preview = if compare_active.load(Ordering::Acquire) {
                            rgba_to_render_image(&rgba, dw, dh).ok()
                        } else {
                            None
                        };

                        if backend.is_none() {
                            backend = RenderBackend::new(sess_threads).ok();
                        }
                        if let Some(be) = backend.as_mut()
                            && let Ok(rendered) = be.render_bgra(
                                &rgba,
                                dw,
                                dh,
                                cfg,
                                live_params.font_path.as_deref(),
                                true,
                            )
                            && let Ok(ri) = bgra_to_render_image(
                                rendered.bgra,
                                rendered.width,
                                rendered.height,
                            )
                        {
                            *latest_frame.lock().unwrap() = Some(PlaybackFrame {
                                rendered: ri,
                                source_preview,
                                timestamp_secs: cur_t,
                                cols: rendered.cols,
                                rows: rendered.rows,
                                out_w: tw,
                                out_h: th,
                                render_ms: rendered.total_ms,
                                is_preview: is_scaled,
                                used_gpu: rendered.used_gpu,
                            });
                            let _ = wake_tx.try_send(());
                        }

                        next_deadline += frame_interval;
                        while !stop_bg.load(Ordering::Acquire) {
                            let now = Instant::now();
                            if now >= next_deadline {
                                break;
                            }
                            let rem = next_deadline - now;
                            thread::sleep(rem.min(Duration::from_millis(10)));
                        }
                    }

                    // Reap child before looping or exiting.
                    if let Some(mut c) = child_bg.lock().unwrap().take() {
                        let _ = c.kill();
                        let _ = c.wait();
                    }

                    // Clean loop back to 0.0 on EOF (unless stopped or restarting for target change).
                    if stop_bg.load(Ordering::Acquire) {
                        break;
                    }
                    if restart_for_resize {
                        continue;
                    }
                    if pass_frames == 0 {
                        // Avoid tight spin on unreadable video
                        break;
                    }
                    cur_t = 0.0;
                }
            })
            .expect("failed to spawn video player thread");

        Self {
            stop_flag,
            child_slot,
            thread: Some(handle),
        }
    }

    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        if let Some(mut c) = self.child_slot.lock().unwrap().take() {
            let _ = c.kill();
            let _ = c.wait();
        }
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
    }
}

impl Drop for VideoPlayer {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn media_kind_classification_case_insensitive() {
        assert_eq!(classify_path(Path::new("wall.PNG")), Some(MediaKind::Image));
        assert_eq!(classify_path(Path::new("wall.webp")), Some(MediaKind::Image));
        assert_eq!(classify_path(Path::new("loop.mp4")), Some(MediaKind::Video));
        assert_eq!(classify_path(Path::new("LOOP.MKV")), Some(MediaKind::Video));
        assert_eq!(classify_path(Path::new("clip.webm")), Some(MediaKind::Video));
        assert_eq!(classify_path(Path::new("clip.mov")), Some(MediaKind::Video));
        assert_eq!(classify_path(Path::new("anim.gif")), Some(MediaKind::Video));
        assert_eq!(classify_path(Path::new("crt.monoascii.json")), Some(MediaKind::PresetJson));
        assert_eq!(classify_path(Path::new("notes.txt")), None);
    }

    #[test]
    fn ffprobe_parser_handles_rational_fps_and_audio() {
        let sample = "\
codec_type=video
width=1920
height=1080
r_frame_rate=30000/1001
avg_frame_rate=30000/1001
duration=8.008000
nb_frames=240
codec_type=audio
duration=8.000000
";
        let info = parse_ffprobe_output(sample).expect("parse ok");
        assert_eq!(info.width, 1920);
        assert_eq!(info.height, 1080);
        assert!((info.fps - 29.97).abs() < 0.01);
        assert!((info.duration_secs - 8.008).abs() < 0.001);
        assert_eq!(info.frame_count, 240);
        assert!(info.has_audio);

        // No audio, stream duration N/A -> falls back to format duration
        let sample_no_audio = "\
codec_type=video
width=1280
height=720
r_frame_rate=24/1
avg_frame_rate=24/1
duration=N/A
nb_frames=N/A
duration=5.500000
";
        let info2 = parse_ffprobe_output(sample_no_audio).expect("parse ok");
        assert!(!info2.has_audio);
        assert!((info2.duration_secs - 5.5).abs() < 0.001);
        assert_eq!(info2.frame_count, 132);
        assert!(parse_ffprobe_output("codec_type=audio\n").is_err());
    }

    #[test]
    fn timestamp_formatting() {
        assert_eq!(format_timestamp(0.0), "00:00.0");
        assert_eq!(format_timestamp(2.44), "00:02.4");
        assert_eq!(format_timestamp(83.52), "01:23.5");
        assert_eq!(format_timestamp(f64::NAN), "00:00.0");
    }

    #[test]
    fn preview_ffmpeg_args_cap_fps_and_threads() {
        assert_eq!(playback_fps(60.0), 30.0);
        assert_eq!(playback_fps(24.0), 24.0);
        assert_eq!(playback_fps(0.0), 30.0);
        assert_eq!(playback_session_threads(12), 6);
        assert_eq!(playback_session_threads(4), 2);

        let args60 = build_preview_ffmpeg_args(Path::new("loop.mp4"), 1.25, 60.0, 1920, 1080);
        assert!(args60.windows(2).any(|w| w == ["-threads", "2"]));
        assert!(args60.iter().any(|a| a == "fps=30,scale=1920:1080:flags=fast_bilinear"));

        let args24 = build_preview_ffmpeg_args(Path::new("film.mp4"), 0.0, 24.0, 1920, 1080);
        assert!(args24.windows(2).any(|w| w == ["-threads", "2"]));
        assert!(args24.iter().any(|a| a == "scale=1920:1080:flags=fast_bilinear"));
    }
}
