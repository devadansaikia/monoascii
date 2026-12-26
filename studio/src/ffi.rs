use std::ffi::{CStr, CString, c_char, c_int};
use std::ptr::{self, NonNull};
use std::sync::Mutex;

/// Serialize calls into `libmonoascii.a` (Fontconfig init/match and lazy static LUT init).
static ENGINE_LOCK: Mutex<()> = Mutex::new(());

pub const MA_OK: c_int = 0;

#[allow(dead_code)]
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MaFitMode {
    Cover = 0,
    Contain = 1,
    Stretch = 2,
}

#[allow(dead_code)]
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MaGravity {
    Center = 0,
    Top = 1,
    Bottom = 2,
    Left = 3,
    Right = 4,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MaRenderMode {
    Auto = 0,
    Hybrid = 1,
    Pure = 2,
    Tonal = 3,
    Edge = 4,
    Ink = 5,
}

#[allow(dead_code)]
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MaCharsetPreset {
    Standard = 0,
    Full = 1,
    Minimal = 2,
    Editorial = 3,
    Blocks = 4,
    Custom = 5,
}

#[allow(dead_code)]
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MaOutputFormat {
    Auto = 0,
    Png = 1,
    Jpeg = 2,
    Webp = 3,
    Txt = 4,
    Ansi = 5,
    Svg = 6,
    Ppm = 7,
    Mp4 = 8,
    Mkv = 9,
    Webm = 10,
    Mov = 11,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MaColorMode {
    None = 0,
    Vivid = 1,
    Mask = 2,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct MaConfig {
    pub width: c_int,
    pub height: c_int,
    pub font_name: *const c_char,
    pub font_size: c_int,
    pub cols: c_int,
    pub line_height: f32,

    pub fit: MaFitMode,
    pub gravity: MaGravity,
    pub focus_x: f32,
    pub focus_y: f32,

    pub mode: MaRenderMode,
    pub charset: MaCharsetPreset,
    pub custom_chars: *const c_char,

    pub fg: [u8; 3],
    pub bg: [u8; 3],
    pub invert: bool,
    pub color_mode: MaColorMode,
    pub color_sat: f32,

    pub contrast: f32,
    pub brightness: f32,
    pub gamma: f32,
    pub auto_tone: bool,
    pub clahe: f32,
    pub sharpness: f32,
    pub dither: f32,
    pub shape_weight: f32,
    pub edge_weight: f32,
    pub tone_floor: f32,
    pub edge_boost: f32,
    pub black_floor: f32,
    pub edge_focus: f32,

    pub vignette: f32,
    pub bloom: f32,
    pub grain: f32,

    pub out_format: MaOutputFormat,
    pub jpeg_quality: c_int,
    pub preview_ansi: bool,
    pub verbose: bool,

    pub threads: c_int,
    pub video_crf: c_int,
    pub video_preset: *const c_char,
    pub video_codec: *const c_char,
    pub video_pix_fmt: *const c_char,
    pub temporal_stability: f32,
    pub motion_boost: f32,
    pub no_audio: bool,
}

#[repr(C)]
pub struct MaImage {
    pub width: c_int,
    pub height: c_int,
    pub rgba: *mut u8,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct MaStats {
    pub src_w: c_int,
    pub src_h: c_int,
    pub out_w: c_int,
    pub out_h: c_int,
    pub cols: c_int,
    pub rows: c_int,
    pub cell_w: c_int,
    pub cell_h: c_int,
    pub resolved_mode: MaRenderMode,
    pub decode_ms: f64,
    pub prep_ms: f64,
    pub match_ms: f64,
    pub render_ms: f64,
    pub encode_ms: f64,
    pub total_ms: f64,
    pub frames: c_int,
    pub fps: f64,
    pub src_bytes: u64,
    pub out_bytes: u64,
    pub skipped_cells: u64,
    pub total_cells: u64,
}

enum MaSession {}

unsafe extern "C" {
    fn ma_config_default(cfg: *mut MaConfig);
    fn ma_apply_preset(cfg: *mut MaConfig, preset_name: *const c_char) -> bool;
    fn ma_strerror(err: c_int) -> *const c_char;
    fn ma_image_free(img: *mut MaImage);
    fn ma_session_create(threads: c_int) -> *mut MaSession;
    fn ma_session_destroy(sess: *mut MaSession);
    fn ma_session_render(
        sess: *mut MaSession,
        src: *const MaImage,
        cfg: *const MaConfig,
        out_bgra: bool,
        out_ptr: *mut *const u8,
        out_w: *mut c_int,
        out_h: *mut c_int,
        stats: *mut MaStats,
    ) -> c_int;
    fn ma_session_render_fast(
        sess: *mut MaSession,
        src: *const MaImage,
        cfg: *const MaConfig,
        out_bgra: bool,
        out_ptr: *mut *const u8,
        out_w: *mut c_int,
        out_h: *mut c_int,
        stats: *mut MaStats,
    ) -> c_int;
    fn ma_render_memory(
        src: *const MaImage,
        cfg: *const MaConfig,
        out: *mut MaImage,
        stats: *mut MaStats,
    ) -> c_int;
}

impl Default for MaConfig {
    fn default() -> Self {
        let mut cfg = std::mem::MaybeUninit::<MaConfig>::uninit();
        unsafe {
            ma_config_default(cfg.as_mut_ptr());
            cfg.assume_init()
        }
    }
}

impl Default for MaStats {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

pub fn apply_preset(cfg: &mut MaConfig, name: &str) -> bool {
    let Ok(cname) = CString::new(name) else {
        return false;
    };
    unsafe { ma_apply_preset(cfg, cname.as_ptr()) }
}

pub fn strerror(err: c_int) -> String {
    unsafe {
        let p = ma_strerror(err);
        if p.is_null() {
            format!("error {err}")
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }
}

/// Safe owned RGBA buffer returned from the C99 engine.
pub struct RenderedRgba {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    #[cfg_attr(not(test), allow(dead_code))]
    pub stats: MaStats,
}

/// Safe owned BGRA8 buffer written directly by `MaSession` (zero RGB->BGRA swizzle).
pub struct RenderedBgra {
    pub width: u32,
    pub height: u32,
    pub bgra: Vec<u8>,
    pub stats: MaStats,
}

/// Persistent reusable C99 render session (cached thread pool, font atlas, and scratch buffers).
pub struct Session {
    ptr: NonNull<MaSession>,
}

// `MaSession` owns all mutable buffers privately; callers serialize Fontconfig via `ENGINE_LOCK`.
unsafe impl Send for Session {}

impl Session {
    pub fn new(threads: i32) -> Result<Self, String> {
        let _guard = ENGINE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let raw = unsafe { ma_session_create(threads as c_int) };
        NonNull::new(raw)
            .map(|ptr| Self { ptr })
            .ok_or_else(|| "failed to create monoascii render session".to_string())
    }

    /// Render an already-decoded RGBA source image directly to BGRA8 (fused in C).
    /// When `fast` is true, uses parallel cell matching (WYSIWYG preview/playback path).
    pub fn render_bgra(
        &mut self,
        src_rgba: &[u8],
        src_w: u32,
        src_h: u32,
        mut cfg: MaConfig,
        font_override: Option<&str>,
        fast: bool,
    ) -> Result<RenderedBgra, String> {
        let expected = (src_w as usize)
            .checked_mul(src_h as usize)
            .and_then(|p| p.checked_mul(4))
            .ok_or_else(|| "source dimensions overflow".to_string())?;
        if src_rgba.len() != expected {
            return Err("source RGBA buffer length mismatch".to_string());
        }

        let font_cstr = match font_override {
            Some(f) if !f.is_empty() => {
                Some(CString::new(f).map_err(|_| "invalid font path".to_string())?)
            }
            _ => None,
        };
        cfg.font_name = font_cstr.as_ref().map_or(ptr::null(), |s| s.as_ptr());

        let src = MaImage {
            width: src_w as c_int,
            height: src_h as c_int,
            rgba: src_rgba.as_ptr() as *mut u8,
        };
        let mut out_ptr: *const u8 = ptr::null();
        let mut out_w: c_int = 0;
        let mut out_h: c_int = 0;
        let mut stats = MaStats::default();

        let _guard = ENGINE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rc = unsafe {
            if fast {
                ma_session_render_fast(
                    self.ptr.as_ptr(),
                    &src,
                    &cfg,
                    true,
                    &mut out_ptr,
                    &mut out_w,
                    &mut out_h,
                    &mut stats,
                )
            } else {
                ma_session_render(
                    self.ptr.as_ptr(),
                    &src,
                    &cfg,
                    true,
                    &mut out_ptr,
                    &mut out_w,
                    &mut out_h,
                    &mut stats,
                )
            }
        };
        if rc != MA_OK {
            return Err(strerror(rc));
        }
        if out_ptr.is_null() || out_w <= 0 || out_h <= 0 {
            return Err("engine session returned empty output image".to_string());
        }
        let ow = out_w as u32;
        let oh = out_h as u32;
        let out_len = (ow as usize) * (oh as usize) * 4;
        let bgra = unsafe { std::slice::from_raw_parts(out_ptr, out_len) }.to_vec();

        Ok(RenderedBgra {
            width: ow,
            height: oh,
            bgra,
            stats,
        })
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        unsafe { ma_session_destroy(self.ptr.as_ptr()) };
    }
}

/// Render an already-decoded RGBA source image through `libmonoascii.a`.
/// No raw pointers cross out of this module.
pub fn render_memory(
    src_rgba: &[u8],
    src_w: u32,
    src_h: u32,
    mut cfg: MaConfig,
    font_override: Option<&str>,
) -> Result<RenderedRgba, String> {
    let expected = (src_w as usize)
        .checked_mul(src_h as usize)
        .and_then(|p| p.checked_mul(4))
        .ok_or_else(|| "source dimensions overflow".to_string())?;
    if src_rgba.len() != expected {
        return Err("source RGBA buffer length mismatch".to_string());
    }

    let font_cstr = match font_override {
        Some(f) if !f.is_empty() => Some(CString::new(f).map_err(|_| "invalid font path".to_string())?),
        _ => None,
    };
    cfg.font_name = font_cstr.as_ref().map_or(ptr::null(), |s| s.as_ptr());

    let src = MaImage {
        width: src_w as c_int,
        height: src_h as c_int,
        // C API reads src->rgba strictly as const (MaImage is shared for input & output).
        rgba: src_rgba.as_ptr() as *mut u8,
    };
    let mut out = MaImage {
        width: 0,
        height: 0,
        rgba: ptr::null_mut(),
    };
    let mut stats = MaStats::default();

    let _guard = ENGINE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let rc = unsafe { ma_render_memory(&src, &cfg, &mut out, &mut stats) };
    if rc != MA_OK {
        unsafe { ma_image_free(&mut out) };
        return Err(strerror(rc));
    }

    let out_w = out.width as u32;
    let out_h = out.height as u32;
    let out_len = (out_w as usize) * (out_h as usize) * 4;
    let rgba = if out.rgba.is_null() || out_len == 0 {
        unsafe { ma_image_free(&mut out) };
        return Err("engine returned empty output image".to_string());
    } else {
        let slice = unsafe { std::slice::from_raw_parts(out.rgba, out_len) };
        let v = slice.to_vec();
        unsafe { ma_image_free(&mut out) };
        v
    };

    Ok(RenderedRgba {
        width: out_w,
        height: out_h,
        rgba,
        stats,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ffi_defaults_and_presets_sync() {
        let mut cfg = MaConfig::default();
        assert_eq!(cfg.font_size, 10);
        assert_eq!(cfg.color_mode, MaColorMode::None);
        assert!(apply_preset(&mut cfg, "editorial"));
        assert_eq!(cfg.font_size, 14);
        assert_eq!(cfg.charset, MaCharsetPreset::Editorial);
        assert_eq!(cfg.color_mode, MaColorMode::Mask);
        assert!((cfg.bloom - 0.25).abs() < 1e-4);
        assert!((cfg.line_height - 0.92).abs() < 1e-4);
    }

    #[test]
    fn ffi_render_memory_red_stays_red() {
        let w = 160u32;
        let h = 96u32;
        let mut src = vec![0u8; (w * h * 4) as usize];
        for px in src.chunks_exact_mut(4) {
            px[0] = 230;
            px[1] = 24;
            px[2] = 24;
            px[3] = 255;
        }
        let mut cfg = MaConfig::default();
        assert!(apply_preset(&mut cfg, "editorial"));
        cfg.width = w as c_int;
        cfg.height = h as c_int;
        cfg.font_size = 10;
        cfg.auto_tone = false;

        let out = render_memory(&src, w, h, cfg, None).expect("render_memory failed");
        assert_eq!(out.width, w);
        assert_eq!(out.height, h);
        assert!(out.stats.cols > 0 && out.stats.rows > 0);
        let (mut sr, mut sb) = (0f64, 0f64);
        for px in out.rgba.chunks_exact(4) {
            sr += px[0] as f64;
            sb += px[2] as f64;
        }
        assert!(sr > sb + (w * h) as f64 * 30.0);
    }

    #[test]
    fn ffi_render_memory_exact_1to1_white_no_oob() {
        // First probe actual cell_w x cell_h for font_size=16, line_height=0.92 (10x20 -> 160x100 exact 1:1).
        let mut cfg = MaConfig::default();
        assert!(apply_preset(&mut cfg, "editorial"));
        cfg.font_size = 16;
        cfg.line_height = 0.92;
        cfg.auto_tone = false;

        let probe_w = 160u32;
        let probe_h = 100u32;
        let src = vec![255u8; (probe_w * probe_h * 4) as usize];
        cfg.width = probe_w as c_int;
        cfg.height = probe_h as c_int;
        let probe = render_memory(&src, probe_w, probe_h, cfg, None).expect("probe render failed");

        // Now render with exact grid_w x grid_h matching src dims (triggers resample_fit 1:1 fast path).
        let gw = (probe.stats.cols * probe.stats.cell_w) as u32;
        let gh = (probe.stats.rows * probe.stats.cell_h) as u32;
        let exact_src = vec![255u8; (gw * gh * 4) as usize];
        cfg.width = gw as c_int;
        cfg.height = gh as c_int;
        let out = render_memory(&exact_src, gw, gh, cfg, None).expect("1:1 render failed");
        assert_eq!(out.width, gw);
        assert_eq!(out.height, gh);
    }

    #[test]
    fn ffi_render_memory_6px_high_contrast_and_bloom() {
        let w = 192u32;
        let h = 108u32;
        let mut src = vec![0u8; (w * h * 4) as usize];
        for (i, px) in src.chunks_exact_mut(4).enumerate() {
            let v = ((i * 7) % 255) as u8;
            px[0] = v;
            px[1] = 255 - v;
            px[2] = 180;
            px[3] = 255;
        }
        let mut cfg = MaConfig::default();
        assert!(apply_preset(&mut cfg, "editorial"));
        cfg.width = w as c_int;
        cfg.height = h as c_int;
        cfg.font_size = 6;
        cfg.contrast = 2.20;
        cfg.bloom = 0.80;
        let out = render_memory(&src, w, h, cfg, None).expect("6px high-contrast render failed");
        assert_eq!(out.width, w);
        assert_eq!(out.height, h);
        assert!(out.stats.cols > 0 && out.stats.rows > 0);
    }

    #[test]
    fn ffi_session_bgra_matches_render_memory_and_fast_grid() {
        let w = 192u32;
        let h = 108u32;
        let mut src = vec![0u8; (w * h * 4) as usize];
        for px in src.chunks_exact_mut(4) {
            px[0] = 240;
            px[1] = 20;
            px[2] = 16;
            px[3] = 255;
        }
        let mut cfg = MaConfig::default();
        assert!(apply_preset(&mut cfg, "editorial"));
        cfg.width = w as c_int;
        cfg.height = h as c_int;
        cfg.font_size = 10;
        cfg.auto_tone = false;

        let rgba_ref = render_memory(&src, w, h, cfg, None).expect("render_memory failed");
        let mut sess = Session::new(0).expect("session create failed");
        let exact = sess
            .render_bgra(&src, w, h, cfg, None, false)
            .expect("session exact bgra failed");
        let fast = sess
            .render_bgra(&src, w, h, cfg, None, true)
            .expect("session fast bgra failed");

        assert_eq!(exact.width, rgba_ref.width);
        assert_eq!(exact.height, rgba_ref.height);
        assert_eq!(exact.stats.cols, rgba_ref.stats.cols);
        assert_eq!(exact.stats.rows, rgba_ref.stats.rows);
        assert_eq!(fast.stats.cols, exact.stats.cols);
        assert_eq!(fast.stats.rows, exact.stats.rows);

        // Verify direct BGRA byte order: R at index 2, B at index 0, max diff <= 1 LSB vs RGBA ref.
        let (mut sr, mut sb, mut max_diff) = (0f64, 0f64, 0u8);
        for (bpx, rpx) in exact
            .bgra
            .chunks_exact(4)
            .zip(rgba_ref.rgba.chunks_exact(4))
        {
            sb += bpx[0] as f64;
            sr += bpx[2] as f64;
            max_diff = max_diff.max(bpx[0].abs_diff(rpx[2]));
            max_diff = max_diff.max(bpx[1].abs_diff(rpx[1]));
            max_diff = max_diff.max(bpx[2].abs_diff(rpx[0]));
            assert_eq!(bpx[3], 255);
        }
        assert!(sr > sb + (w * h) as f64 * 30.0, "expected red dominance in BGRA");
        assert!(max_diff <= 1, "expected <=1 LSB diff, got {max_diff}");
    }
}
