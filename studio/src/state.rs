use std::path::{Path, PathBuf};
use std::process::Command;

use crate::ffi::{self, MaCharsetPreset, MaColorMode, MaConfig, MaRenderMode};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PresetId {
    EditorialColor,
    EditorialMono,
    FineColor,
    FineMono,
    Coarse16,
    VividPoster,
}

impl PresetId {
    pub const ALL: [PresetId; 6] = [
        PresetId::EditorialColor,
        PresetId::EditorialMono,
        PresetId::FineColor,
        PresetId::FineMono,
        PresetId::Coarse16,
        PresetId::VividPoster,
    ];

    pub fn store_id(self) -> &'static str {
        match self {
            PresetId::EditorialColor => "builtin:editorial_color",
            PresetId::EditorialMono => "builtin:editorial_mono",
            PresetId::FineColor => "builtin:fine_color",
            PresetId::FineMono => "builtin:fine_mono",
            PresetId::Coarse16 => "builtin:coarse_16",
            PresetId::VividPoster => "builtin:vivid_poster",
        }
    }

    pub fn from_store_id(id: &str) -> Option<Self> {
        match id {
            "builtin:editorial_color" => Some(Self::EditorialColor),
            "builtin:editorial_mono" => Some(Self::EditorialMono),
            "builtin:fine_color" => Some(Self::FineColor),
            "builtin:fine_mono" => Some(Self::FineMono),
            "builtin:coarse_16" => Some(Self::Coarse16),
            "builtin:vivid_poster" => Some(Self::VividPoster),
            _ => None,
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            PresetId::EditorialColor => "Editorial Color",
            PresetId::EditorialMono => "Editorial Mono",
            PresetId::FineColor => "Fine Color",
            PresetId::FineMono => "Fine Mono",
            PresetId::Coarse16 => "Coarse 16px",
            PresetId::VividPoster => "Vivid Poster",
        }
    }

    pub fn subtitle(self) -> &'static str {
        match self {
            PresetId::EditorialColor => "14px · mask · glow",
            PresetId::EditorialMono => "14px · mono · clean",
            PresetId::FineColor => "10px · mask · detail",
            PresetId::FineMono => "10px · crisp B&W",
            PresetId::Coarse16 => "16px · bold skyline",
            PresetId::VividPoster => "14px · vivid · neon",
        }
    }

    /// Underlying C preset name when this preset maps directly to a CLI preset.
    pub fn cli_preset_name(self) -> Option<&'static str> {
        match self {
            PresetId::EditorialColor => Some("editorial"),
            PresetId::FineMono => Some("fine"),
            _ => None,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum OutputTarget {
    P1080,
    P1440,
    Source,
}

impl OutputTarget {
    pub fn dimensions(self, src_w: u32, src_h: u32) -> (u32, u32) {
        match self {
            OutputTarget::P1080 => (1920, 1080),
            OutputTarget::P1440 => (2560, 1440),
            OutputTarget::Source => (src_w.max(64), src_h.max(64)),
        }
    }
}

#[derive(Clone, Debug)]
pub struct FontOption {
    pub label: String,
    /// `None` lets monoascii pick its default monospace font (Regular).
    pub path: Option<String>,
}

fn scan_font_dir_recursive(dir: &Path, depth: usize, seen: &mut std::collections::BTreeSet<String>, out: &mut Vec<(String, String)>) {
    if depth == 0 {
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_dir() {
            scan_font_dir_recursive(&p, depth - 1, seen, out);
            continue;
        }
        let Some(fname) = p.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let lower = fname.to_ascii_lowercase();
        if !(lower.ends_with(".ttf") || lower.ends_with(".otf")) {
            continue;
        }
        if lower.contains("emoji")
            || lower.contains("italic")
            || lower.contains("oblique")
            || lower.contains("signwriting")
        {
            continue;
        }
        let is_mono = lower.contains("mono")
            || lower.contains("consol")
            || lower.contains("courier")
            || lower.contains("menlo")
            || lower.contains("monaco")
            || lower.contains("iosevka")
            || lower.contains("fira")
            || lower.contains("cascadia")
            || lower.contains("hack")
            || lower.contains("inconsolata")
            || lower.contains("sourcecode");
        if !is_mono {
            continue;
        }
        let path_str = p.to_string_lossy().into_owned();
        if !seen.insert(path_str.clone()) {
            continue;
        }
        let label = p
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(fname)
            .replace(['-', '_'], " ");
        out.push((label, path_str));
    }
}

pub fn scan_mono_fonts_in_dirs(dirs: &[PathBuf]) -> Vec<(String, String)> {
    let mut seen = std::collections::BTreeSet::new();
    let mut entries = Vec::new();
    for dir in dirs {
        scan_font_dir_recursive(dir, 4, &mut seen, &mut entries);
    }
    entries.sort_by(|a, b| {
        let aj = a.0.to_ascii_lowercase().contains("jetbrains");
        let bj = b.0.to_ascii_lowercase().contains("jetbrains");
        bj.cmp(&aj).then_with(|| a.0.cmp(&b.0))
    });
    entries
}

fn platform_font_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    #[cfg(target_os = "windows")]
    {
        if let Some(win) = std::env::var_os("WINDIR") {
            dirs.push(PathBuf::from(win).join("Fonts"));
        }
        if let Some(local) = std::env::var_os("LOCALAPPDATA") {
            dirs.push(PathBuf::from(local).join("Microsoft").join("Windows").join("Fonts"));
        }
    }
    #[cfg(target_os = "macos")]
    {
        dirs.push(PathBuf::from("/System/Library/Fonts"));
        dirs.push(PathBuf::from("/Library/Fonts"));
        if let Some(home) = std::env::var_os("HOME") {
            dirs.push(PathBuf::from(home).join("Library").join("Fonts"));
        }
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        dirs.push(PathBuf::from("/usr/share/fonts"));
        dirs.push(PathBuf::from("/usr/local/share/fonts"));
        if let Some(home) = std::env::var_os("HOME") {
            let h = PathBuf::from(home);
            dirs.push(h.join(".local").join("share").join("fonts"));
            dirs.push(h.join(".fonts"));
        }
    }
    dirs
}

/// Enumerate installed monospace fonts via `fc-list` (primary on Unix) with a
/// cross-platform filesystem fallback scanner for Linux, macOS, and Windows.
pub fn enumerate_mono_fonts() -> Vec<FontOption> {
    let mut fonts = vec![FontOption {
        label: "Default (Mono Regular)".to_string(),
        path: None,
    }];
    let mut entries: Vec<(String, String)> = Vec::new();

    if let Ok(output) = Command::new("fc-list")
        .args([":spacing=100", "file", "family", "style"])
        .output()
        && output.status.success()
    {
        let mut seen = std::collections::BTreeSet::new();
        let text = String::from_utf8_lossy(&output.stdout);
        for line in text.lines() {
            let mut parts = line.splitn(2, ':');
            let Some(path) = parts.next().map(str::trim) else {
                continue;
            };
            let rest = parts.next().unwrap_or("").trim();
            let lower = path.to_ascii_lowercase();
            if !(lower.ends_with(".ttf") || lower.ends_with(".otf")) {
                continue;
            }
            if lower.contains("emoji") || lower.contains("signwriting") || lower.contains("italic") || lower.contains("oblique") {
                continue;
            }
            if !seen.insert(path.to_string()) {
                continue;
            }
            let family = rest
                .split(":style=")
                .next()
                .unwrap_or("")
                .split(',')
                .next()
                .unwrap_or("")
                .trim();
            let style = rest
                .split(":style=")
                .nth(1)
                .unwrap_or("")
                .split(',')
                .next()
                .unwrap_or("")
                .trim();
            let label = if family.is_empty() {
                Path::new(path)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or(path)
                    .to_string()
            } else if style.is_empty() || style == "Regular" {
                family.to_string()
            } else {
                format!("{family} {style}")
            };
            entries.push((label, path.to_string()));
        }
    }

    if entries.is_empty() {
        entries = scan_mono_fonts_in_dirs(&platform_font_dirs());
    } else {
        // Put JetBrains Mono weights near the top for quick editorial tuning.
        entries.sort_by(|a, b| {
            let aj = a.0.to_ascii_lowercase().contains("jetbrains");
            let bj = b.0.to_ascii_lowercase().contains("jetbrains");
            bj.cmp(&aj).then_with(|| a.0.cmp(&b.0))
        });
    }
    for (label, path) in entries {
        fonts.push(FontOption {
            label,
            path: Some(path),
        });
    }
    fonts
}

#[derive(Clone, Debug)]
pub struct StudioParams {
    pub active_preset_id: Option<String>,
    pub output: OutputTarget,
    pub font_size: i32,
    pub line_height: f32,
    pub color_mode: MaColorMode,
    pub color_sat: f32,
    pub bloom: f32,
    pub contrast: f32,
    pub brightness: f32,
    pub gamma: f32,
    pub auto_tone: bool,
    pub edge_focus: f32,
    pub black_floor: f32,
    pub charset: MaCharsetPreset,
    pub render_mode: MaRenderMode,
    pub invert: bool,
    pub fg: [u8; 3],
    pub bg: [u8; 3],
    pub font_index: usize,
    pub font_path: Option<String>,
}

impl Default for StudioParams {
    fn default() -> Self {
        let mut p = Self {
            active_preset_id: Some(PresetId::EditorialColor.store_id().to_string()),
            output: OutputTarget::P1080,
            font_size: 14,
            line_height: 0.92,
            color_mode: MaColorMode::Mask,
            color_sat: 1.15,
            bloom: 0.25,
            contrast: 1.06,
            brightness: 0.0,
            gamma: 1.0,
            auto_tone: true,
            edge_focus: 0.72,
            black_floor: 0.045,
            charset: MaCharsetPreset::Editorial,
            render_mode: MaRenderMode::Auto,
            invert: false,
            fg: [236, 236, 236],
            bg: [11, 11, 11],
            font_index: 0,
            font_path: None,
        };
        p.apply_preset(PresetId::EditorialColor);
        p
    }
}

impl StudioParams {
    pub fn apply_preset(&mut self, preset: PresetId) {
        let mut cfg = MaConfig::default();
        match preset {
            PresetId::EditorialColor => {
                let _ = ffi::apply_preset(&mut cfg, "editorial");
            }
            PresetId::EditorialMono => {
                let _ = ffi::apply_preset(&mut cfg, "editorial");
                cfg.color_mode = MaColorMode::None;
                cfg.bloom = 0.0;
            }
            PresetId::FineColor => {
                let _ = ffi::apply_preset(&mut cfg, "fine");
                cfg.font_size = 10;
                cfg.color_mode = MaColorMode::Mask;
                cfg.bloom = 0.20;
            }
            PresetId::FineMono => {
                let _ = ffi::apply_preset(&mut cfg, "fine");
                cfg.font_size = 10;
            }
            PresetId::Coarse16 => {
                let _ = ffi::apply_preset(&mut cfg, "editorial");
                cfg.font_size = 16;
            }
            PresetId::VividPoster => {
                let _ = ffi::apply_preset(&mut cfg, "editorial");
                cfg.color_mode = MaColorMode::Vivid;
                cfg.bloom = 0.20;
            }
        }
        self.active_preset_id = Some(preset.store_id().to_string());
        self.font_size = cfg.font_size;
        self.line_height = cfg.line_height;
        self.color_mode = cfg.color_mode;
        self.color_sat = if cfg.color_sat < 0.0 { 1.15 } else { cfg.color_sat };
        self.bloom = cfg.bloom;
        self.contrast = cfg.contrast;
        self.brightness = cfg.brightness;
        self.gamma = cfg.gamma;
        self.auto_tone = cfg.auto_tone;
        self.edge_focus = cfg.edge_focus;
        self.black_floor = cfg.black_floor;
        self.charset = cfg.charset;
        self.render_mode = cfg.mode;
        self.invert = cfg.invert;
        self.fg = cfg.fg;
        self.bg = cfg.bg;
    }

    pub fn active_builtin_preset(&self) -> Option<PresetId> {
        self.active_preset_id
            .as_deref()
            .and_then(PresetId::from_store_id)
    }

    pub fn to_ma_config(&self, out_w: u32, out_h: u32, preview: bool) -> MaConfig {
        if preview {
            let scale = 0.5f32;
            let pw = ((out_w as f32) * scale).round().max(160.0) as u32;
            let ph = ((out_h as f32) * scale).round().max(90.0) as u32;
            let pf = ((self.font_size as f32) * scale).round().max(4.0) as i32;
            self.to_ma_config_scaled(pw, ph, pf)
        } else {
            self.to_ma_config_scaled(out_w, out_h, self.font_size)
        }
    }

    pub fn to_ma_config_scaled(&self, out_w: u32, out_h: u32, font_size: i32) -> MaConfig {
        let mut cfg = MaConfig::default();
        if let Some(p) = self.active_builtin_preset()
            && let Some(name) = p.cli_preset_name()
        {
            let _ = ffi::apply_preset(&mut cfg, name);
        } else {
            // Match base wallpaper defaults for fields not surfaced in Studio.
            let _ = ffi::apply_preset(&mut cfg, "wallpaper");
        }
        cfg.width = out_w as i32;
        cfg.height = out_h as i32;
        cfg.font_size = font_size.max(4);
        cfg.line_height = self.line_height;
        cfg.color_mode = self.color_mode;
        cfg.color_sat = self.color_sat;
        cfg.bloom = if self.color_mode == MaColorMode::None {
            0.0
        } else {
            self.bloom
        };
        cfg.contrast = self.contrast;
        cfg.brightness = self.brightness;
        cfg.gamma = self.gamma;
        cfg.auto_tone = self.auto_tone;
        cfg.edge_focus = self.edge_focus;
        cfg.black_floor = self.black_floor;
        cfg.charset = self.charset;
        cfg.mode = self.render_mode;
        cfg.invert = self.invert;
        cfg.fg = self.fg;
        cfg.bg = self.bg;
        cfg
    }
}

/// Choose WYSIWYG video playback `(out_w, out_h, font_size, is_scaled)`.
/// - GPU backend (Stage 3A-2 verified ~20ms / 34 FPS @ 1440p CRT on AC): native up to `2560x1440`.
/// - CPU fallback: native up to `1920x1080`, proportional scaling above so density matches paused output.
pub fn playback_dims_and_font_for_backend(
    target_w: u32,
    target_h: u32,
    font_size: i32,
    gpu_active: bool,
) -> (u32, u32, i32, bool) {
    let (cap_w, cap_h) = if gpu_active { (2560, 1440) } else { (1920, 1080) };
    if target_w <= cap_w && target_h <= cap_h {
        return (target_w.max(64), target_h.max(64), font_size.max(4), false);
    }
    let scale = (cap_w as f32 / target_w as f32)
        .min(cap_h as f32 / target_h as f32)
        .min(1.0);
    let pw = (((target_w as f32) * scale).round() as u32).max(160) & !1;
    let ph = (((target_h as f32) * scale).round() as u32).max(90) & !1;
    let pf = ((font_size as f32) * scale).round().max(4.0) as i32;
    (pw, ph, pf, true)
}

#[cfg_attr(not(test), allow(dead_code))]
pub fn playback_dims_and_font(target_w: u32, target_h: u32, font_size: i32) -> (u32, u32, i32, bool) {
    playback_dims_and_font_for_backend(target_w, target_h, font_size, false)
}

pub fn color_mode_cli(m: MaColorMode) -> &'static str {
    match m {
        MaColorMode::None => "none",
        MaColorMode::Vivid => "vivid",
        MaColorMode::Mask => "mask",
    }
}

pub fn charset_cli(c: MaCharsetPreset) -> &'static str {
    match c {
        MaCharsetPreset::Standard => "standard",
        MaCharsetPreset::Full => "full",
        MaCharsetPreset::Minimal => "minimal",
        MaCharsetPreset::Editorial => "editorial",
        MaCharsetPreset::Blocks => "blocks",
        MaCharsetPreset::Custom => "standard",
    }
}

pub fn render_mode_cli(m: MaRenderMode) -> &'static str {
    match m {
        MaRenderMode::Auto => "auto",
        MaRenderMode::Hybrid => "hybrid",
        MaRenderMode::Pure => "pure",
        MaRenderMode::Tonal => "tonal",
        MaRenderMode::Edge => "edge",
        MaRenderMode::Ink => "ink",
    }
}

pub fn format_hex(rgb: [u8; 3]) -> String {
    format!("#{:02x}{:02x}{:02x}", rgb[0], rgb[1], rgb[2])
}

fn shell_quote(s: &str) -> String {
    if !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_./:=@+".contains(&b))
    {
        s.to_string()
    } else {
        format!("'{}'", s.replace('\'', "'\\''"))
    }
}

/// Build CLI arguments (without executable name) shared by `Copy CLI` and the video export runner.
pub fn build_cli_args(
    input_path: Option<&Path>,
    output_path: Option<&Path>,
    src_dims: Option<(u32, u32)>,
    params: &StudioParams,
) -> Vec<String> {
    let mut parts: Vec<String> = Vec::new();

    let in_str = input_path
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|| "input.png".to_string());
    let out_buf: PathBuf = output_path.map(Path::to_path_buf).unwrap_or_else(|| {
        let stem = input_path
            .and_then(|p| p.file_stem())
            .and_then(|s| s.to_str())
            .unwrap_or("wallpaper");
        PathBuf::from(format!("{stem}_ascii.png"))
    });
    parts.push(in_str);
    parts.push("-o".to_string());
    parts.push(out_buf.to_string_lossy().into_owned());

    if let Some((sw, sh)) = src_dims {
        let (ow, oh) = params.output.dimensions(sw, sh);
        parts.push("-s".to_string());
        parts.push(format!("{ow}x{oh}"));
    } else {
        match params.output {
            OutputTarget::P1080 => {
                parts.push("-s".to_string());
                parts.push("1920x1080".to_string());
            }
            OutputTarget::P1440 => {
                parts.push("-s".to_string());
                parts.push("2560x1440".to_string());
            }
            OutputTarget::Source => {}
        }
    }

    // Emit canonical preset ONLY when an unmodified built-in CLI preset is active.
    let mut base = MaConfig::default();
    if let Some(pid) = params.active_builtin_preset()
        && let Some(cname) = pid.cli_preset_name()
    {
        let mut probe = StudioParams::default();
        probe.apply_preset(pid);
        let unmodified = crate::presets::SavedParams::from_studio(&probe).matches_studio_params(params);
        if unmodified {
            parts.push("--preset".to_string());
            parts.push(cname.to_string());
            let _ = ffi::apply_preset(&mut base, cname);
        }
    }

    if params.font_size != base.font_size {
        parts.push("--font-size".to_string());
        parts.push(params.font_size.to_string());
    }
    if (params.line_height - base.line_height).abs() > 0.005 {
        parts.push("--line-height".to_string());
        parts.push(format!("{:.2}", params.line_height));
    }
    if params.charset != base.charset {
        parts.push("--charset".to_string());
        parts.push(charset_cli(params.charset).to_string());
    }
    if params.render_mode != base.mode {
        parts.push("--mode".to_string());
        parts.push(render_mode_cli(params.render_mode).to_string());
    }
    if params.color_mode != base.color_mode {
        parts.push("--color".to_string());
        parts.push(color_mode_cli(params.color_mode).to_string());
    }
    if params.color_mode != MaColorMode::None && (params.color_sat - 1.15).abs() > 0.01 {
        parts.push("--color-sat".to_string());
        parts.push(format!("{:.2}", params.color_sat));
    }
    let effective_bloom = if params.color_mode == MaColorMode::None {
        0.0
    } else {
        params.bloom
    };
    if (effective_bloom - base.bloom).abs() > 0.005 {
        parts.push("--bloom".to_string());
        parts.push(format!("{:.2}", effective_bloom));
    }
    if (params.contrast - base.contrast).abs() > 0.005 {
        parts.push("--contrast".to_string());
        parts.push(format!("{:.2}", params.contrast));
    }
    if (params.brightness - base.brightness).abs() > 0.005 {
        parts.push("--brightness".to_string());
        parts.push(format!("{:.2}", params.brightness));
    }
    if (params.gamma - base.gamma).abs() > 0.005 {
        parts.push("--gamma".to_string());
        parts.push(format!("{:.2}", params.gamma));
    }
    if !params.auto_tone && base.auto_tone {
        parts.push("--no-auto".to_string());
    }
    if (params.edge_focus - base.edge_focus).abs() > 0.005 {
        parts.push("--edge-focus".to_string());
        parts.push(format!("{:.2}", params.edge_focus));
    }
    if (params.black_floor - base.black_floor).abs() > 0.005 {
        parts.push("--black-floor".to_string());
        parts.push(format!("{:.3}", params.black_floor));
    }
    if params.invert != base.invert {
        parts.push("--invert".to_string());
    }
    if params.fg != base.fg {
        parts.push("--fg".to_string());
        parts.push(format_hex(params.fg));
    }
    if params.bg != base.bg {
        parts.push("--bg".to_string());
        parts.push(format_hex(params.bg));
    }
    if let Some(ref fp) = params.font_path {
        parts.push("--font".to_string());
        parts.push(fp.clone());
    }

    parts
}

/// Build exact CLI arguments for video export (shared by `Copy CLI` and `VideoExportHandle`).
pub fn build_video_cli_args(
    input_path: &Path,
    output_path: &Path,
    src_dims: Option<(u32, u32)>,
    params: &StudioParams,
    opts: crate::export::VideoExportOptions,
) -> Vec<String> {
    let mut args = build_cli_args(Some(input_path), Some(output_path), src_dims, params);
    args.push("--format".to_string());
    args.push(opts.format.ext().to_string());
    if opts.quality.crf() != 31 {
        args.push("--crf".to_string());
        args.push(opts.quality.crf().to_string());
    }
    if opts.pix_fmt != crate::export::VideoPixFmt::Yuv420p {
        args.push("--pix-fmt".to_string());
        args.push(opts.pix_fmt.cli_name().to_string());
    }
    if opts.mute_audio && opts.format != crate::export::VideoFormat::Webm {
        args.push("--no-audio".to_string());
    }
    args
}

/// Format an exact reproducible `monoascii` CLI invocation matching the Studio state.
pub fn format_cli_command(
    input_path: Option<&Path>,
    output_path: Option<&Path>,
    src_dims: Option<(u32, u32)>,
    params: &StudioParams,
) -> String {
    let mut parts = vec!["monoascii".to_string()];
    for a in build_cli_args(input_path, output_path, src_dims, params) {
        parts.push(shell_quote(&a));
    }
    parts.join(" ")
}

/// Format an exact reproducible `monoascii` video CLI invocation matching Studio state & video export options.
pub fn format_video_cli_command(
    input_path: &Path,
    output_path: Option<&Path>,
    src_dims: Option<(u32, u32)>,
    params: &StudioParams,
    opts: crate::export::VideoExportOptions,
) -> String {
    let out_buf = output_path.map(Path::to_path_buf).unwrap_or_else(|| {
        let stem = input_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("wallpaper");
        PathBuf::from(format!("{stem}_ascii.{}", opts.format.ext()))
    });
    let mut parts = vec!["monoascii".to_string()];
    for a in build_video_cli_args(input_path, &out_buf, src_dims, params, opts) {
        parts.push(shell_quote(&a));
    }
    parts.join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_formatter_preset_and_customized() {
        let params = StudioParams::default(); // EditorialColor preset
        let cmd = format_cli_command(
            Some(Path::new("/tmp/my wall.png")),
            None,
            Some((3840, 2160)),
            &params,
        );
        assert!(cmd.contains("'/tmp/my wall.png'"), "expected quoted input: {cmd}");
        assert!(cmd.contains("-s 1920x1080"), "expected size: {cmd}");
        assert!(cmd.contains("--preset editorial"), "expected preset: {cmd}");
        assert!(!cmd.contains("--color "), "preset should cover color: {cmd}");

        let mut custom = params.clone();
        custom.active_preset_id = Some("custom:neon-1".to_string());
        custom.font_size = 16;
        custom.color_mode = MaColorMode::Vivid;
        custom.bloom = 0.30;
        custom.output = OutputTarget::P1440;
        let cmd2 = format_cli_command(Some(Path::new("a.webp")), Some(Path::new("out.png")), None, &custom);
        assert!(!cmd2.contains("--preset"), "custom should omit preset: {cmd2}");
        assert!(cmd2.contains("-s 2560x1440"), "expected 1440p: {cmd2}");
        assert!(cmd2.contains("--font-size 16"), "expected font-size: {cmd2}");
        assert!(cmd2.contains("--color vivid"), "expected vivid: {cmd2}");
        assert!(cmd2.contains("--bloom 0.30"), "expected bloom: {cmd2}");
        assert!(cmd2.contains("--charset editorial"), "expected charset: {cmd2}");

        let mut opts = crate::export::VideoExportOptions::default();
        opts.format = crate::export::VideoFormat::Mp4;
        opts.quality = crate::export::VideoQuality::Crisp;
        opts.pix_fmt = crate::export::VideoPixFmt::Yuv444p;
        opts.mute_audio = true;
        let vcmd = format_video_cli_command(
            Path::new("/tmp/my loop.mp4"),
            None,
            Some((1920, 1080)),
            &params,
            opts,
        );
        assert!(vcmd.contains("'/tmp/my loop.mp4'"), "expected quoted video path: {vcmd}");
        assert!(vcmd.contains("--preset editorial"), "expected preset: {vcmd}");
        assert!(vcmd.contains("--format mp4"), "expected format: {vcmd}");
        assert!(vcmd.contains("--crf 24"), "expected crf: {vcmd}");
        assert!(vcmd.contains("--pix-fmt yuv444p"), "expected yuv444p: {vcmd}");
        assert!(vcmd.contains("--no-audio"), "expected no-audio: {vcmd}");
        assert!(vcmd.contains("my loop_ascii.mp4"), "expected default out name: {vcmd}");
    }

    #[test]
    fn wysiwyg_playback_and_preview_scaling() {
        // 1080p plays directly at full resolution with exact font_size.
        assert_eq!(playback_dims_and_font(1920, 1080, 8), (1920, 1080, 8, false));
        // 1440p scales proportionally by 0.75 on CPU fallback -> 1920x1080 with 6px font.
        assert_eq!(playback_dims_and_font(2560, 1440, 8), (1920, 1080, 6, true));
        // On GPU backend, 1440p plays natively (zero 6px darkening/scanline shift), while 4K scales to 1440p.
        assert_eq!(
            playback_dims_and_font_for_backend(2560, 1440, 8, true),
            (2560, 1440, 8, false)
        );
        assert_eq!(
            playback_dims_and_font_for_backend(3840, 2160, 12, true),
            (2560, 1440, 8, true)
        );
        // Preview slider drag scales 8px -> 4px instead of clamping to 6px.
        let mut p = StudioParams::default();
        p.font_size = 8;
        let cfg = p.to_ma_config(1920, 1080, true);
        assert_eq!((cfg.width, cfg.height, cfg.font_size), (960, 540, 4));
    }

    #[test]
    fn fallback_font_scanner_finds_mono_and_skips_italic_emoji() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("monoascii_fonts_{nanos}"));
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        for name in [
            "sub/JetBrainsMono-Regular.ttf",
            "sub/FiraCode-Bold.otf",
            "sub/JetBrainsMono-Italic.ttf",
            "NotoColorEmoji.ttf",
            "Arial.ttf",
        ] {
            std::fs::write(dir.join(name), b"x").unwrap();
        }
        let found = scan_mono_fonts_in_dirs(&[dir.clone()]);
        let labels: Vec<&str> = found.iter().map(|(l, _)| l.as_str()).collect();
        assert_eq!(labels, vec!["JetBrainsMono Regular", "FiraCode Bold"]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
