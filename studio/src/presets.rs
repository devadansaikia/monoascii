use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::ffi::{MaCharsetPreset, MaColorMode, MaRenderMode};
use crate::state::{OutputTarget, PresetId, StudioParams, charset_cli, color_mode_cli, render_mode_cli};

pub const PRESET_STORE_VERSION: u32 = 1;
pub const PRESET_BUNDLE_FORMAT: &str = "monoascii-presets";
pub const PRESET_BUNDLE_VERSION: u32 = 1;
pub const MAX_PINNED_PRESETS: usize = 6;
pub const UI_SCALE_DEFAULT: f32 = 1.0;
pub const UI_SCALE_MIN: f32 = 0.85;
pub const UI_SCALE_MAX: f32 = 1.40;
pub const UI_SCALE_STEP: f32 = 0.05;

pub fn clamp_ui_scale(scale: f32) -> f32 {
    if !scale.is_finite() {
        return UI_SCALE_DEFAULT;
    }
    ((scale * 100.0).round() / 100.0).clamp(UI_SCALE_MIN, UI_SCALE_MAX)
}

pub fn step_ui_scale(current: f32, dir: f32) -> f32 {
    clamp_ui_scale(current + dir * UI_SCALE_STEP)
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PresetFilter {
    All,
    Mine,
    BuiltIn,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SerColorMode {
    None,
    Mask,
    Vivid,
}

impl From<MaColorMode> for SerColorMode {
    fn from(m: MaColorMode) -> Self {
        match m {
            MaColorMode::None => Self::None,
            MaColorMode::Mask => Self::Mask,
            MaColorMode::Vivid => Self::Vivid,
        }
    }
}

impl From<SerColorMode> for MaColorMode {
    fn from(m: SerColorMode) -> Self {
        match m {
            SerColorMode::None => Self::None,
            SerColorMode::Mask => Self::Mask,
            SerColorMode::Vivid => Self::Vivid,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SerCharset {
    Standard,
    Full,
    Minimal,
    Editorial,
    Blocks,
}

impl From<MaCharsetPreset> for SerCharset {
    fn from(c: MaCharsetPreset) -> Self {
        match c {
            MaCharsetPreset::Standard | MaCharsetPreset::Custom => Self::Standard,
            MaCharsetPreset::Full => Self::Full,
            MaCharsetPreset::Minimal => Self::Minimal,
            MaCharsetPreset::Editorial => Self::Editorial,
            MaCharsetPreset::Blocks => Self::Blocks,
        }
    }
}

impl From<SerCharset> for MaCharsetPreset {
    fn from(c: SerCharset) -> Self {
        match c {
            SerCharset::Standard => Self::Standard,
            SerCharset::Full => Self::Full,
            SerCharset::Minimal => Self::Minimal,
            SerCharset::Editorial => Self::Editorial,
            SerCharset::Blocks => Self::Blocks,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SerRenderMode {
    Auto,
    Hybrid,
    Pure,
    Tonal,
    Edge,
    Ink,
}

impl From<MaRenderMode> for SerRenderMode {
    fn from(m: MaRenderMode) -> Self {
        match m {
            MaRenderMode::Auto => Self::Auto,
            MaRenderMode::Hybrid => Self::Hybrid,
            MaRenderMode::Pure => Self::Pure,
            MaRenderMode::Tonal => Self::Tonal,
            MaRenderMode::Edge => Self::Edge,
            MaRenderMode::Ink => Self::Ink,
        }
    }
}

impl From<SerRenderMode> for MaRenderMode {
    fn from(m: SerRenderMode) -> Self {
        match m {
            SerRenderMode::Auto => Self::Auto,
            SerRenderMode::Hybrid => Self::Hybrid,
            SerRenderMode::Pure => Self::Pure,
            SerRenderMode::Tonal => Self::Tonal,
            SerRenderMode::Edge => Self::Edge,
            SerRenderMode::Ink => Self::Ink,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SerOutputTarget {
    P1080,
    P1440,
    Source,
}

impl From<OutputTarget> for SerOutputTarget {
    fn from(t: OutputTarget) -> Self {
        match t {
            OutputTarget::P1080 => Self::P1080,
            OutputTarget::P1440 => Self::P1440,
            OutputTarget::Source => Self::Source,
        }
    }
}

impl From<SerOutputTarget> for OutputTarget {
    fn from(t: SerOutputTarget) -> Self {
        match t {
            SerOutputTarget::P1080 => Self::P1080,
            SerOutputTarget::P1440 => Self::P1440,
            SerOutputTarget::Source => Self::Source,
        }
    }
}

fn serialize_round3<S: serde::Serializer>(v: &f32, s: S) -> Result<S::Ok, S::Error> {
    let r = if v.is_finite() {
        ((*v as f64) * 1000.0).round() / 1000.0
    } else {
        0.0
    };
    s.serialize_f64(r)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SavedParams {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_preset_id: Option<String>,
    pub output: SerOutputTarget,
    pub font_size: i32,
    #[serde(serialize_with = "serialize_round3")]
    pub line_height: f32,
    pub color_mode: SerColorMode,
    #[serde(serialize_with = "serialize_round3")]
    pub color_sat: f32,
    #[serde(serialize_with = "serialize_round3")]
    pub bloom: f32,
    #[serde(serialize_with = "serialize_round3")]
    pub contrast: f32,
    #[serde(serialize_with = "serialize_round3")]
    pub brightness: f32,
    #[serde(serialize_with = "serialize_round3")]
    pub gamma: f32,
    pub auto_tone: bool,
    #[serde(serialize_with = "serialize_round3")]
    pub edge_focus: f32,
    #[serde(serialize_with = "serialize_round3")]
    pub black_floor: f32,
    pub charset: SerCharset,
    pub render_mode: SerRenderMode,
    pub invert: bool,
    pub fg: [u8; 3],
    pub bg: [u8; 3],
    #[serde(default)]
    pub font_path: Option<String>,
}

impl SavedParams {
    pub fn from_studio(p: &StudioParams) -> Self {
        Self {
            active_preset_id: p.active_preset_id.clone(),
            output: p.output.into(),
            font_size: p.font_size,
            line_height: p.line_height,
            color_mode: p.color_mode.into(),
            color_sat: p.color_sat,
            bloom: p.bloom,
            contrast: p.contrast,
            brightness: p.brightness,
            gamma: p.gamma,
            auto_tone: p.auto_tone,
            edge_focus: p.edge_focus,
            black_floor: p.black_floor,
            charset: p.charset.into(),
            render_mode: p.render_mode.into(),
            invert: p.invert,
            fg: p.fg,
            bg: p.bg,
            font_path: p.font_path.clone(),
        }
    }

    pub fn from_builtin(preset: PresetId) -> Self {
        let mut p = StudioParams::default();
        p.apply_preset(preset);
        Self::from_studio(&p)
    }

    pub fn apply_to(&self, p: &mut StudioParams, fonts: &[crate::state::FontOption]) {
        p.active_preset_id = self.active_preset_id.clone();
        p.output = self.output.clone().into();
        p.font_size = self.font_size.clamp(6, 24);
        p.line_height = self.line_height.clamp(0.75, 1.20);
        p.color_mode = self.color_mode.clone().into();
        p.color_sat = self.color_sat.clamp(0.0, 2.00);
        p.bloom = self.bloom.clamp(0.0, 0.80);
        p.contrast = self.contrast.clamp(0.50, 2.50);
        p.brightness = self.brightness.clamp(-0.40, 0.40);
        p.gamma = self.gamma.clamp(0.50, 2.00);
        p.auto_tone = self.auto_tone;
        p.edge_focus = self.edge_focus.clamp(0.0, 1.00);
        p.black_floor = self.black_floor.clamp(0.0, 0.30);
        p.charset = self.charset.clone().into();
        p.render_mode = self.render_mode.clone().into();
        p.invert = self.invert;
        p.fg = self.fg;
        p.bg = self.bg;
        if let Some(ref fp) = self.font_path
            && let Some(idx) = fonts.iter().position(|f| f.path.as_deref() == Some(fp.as_str()))
        {
            p.font_index = idx;
            p.font_path = Some(fp.clone());
        } else {
            p.font_index = 0;
            p.font_path = None;
        }
    }

    /// Compare visual parameters (excluding output resolution & active_preset_id) with float epsilon `1e-4`.
    pub fn matches_studio_params(&self, p: &StudioParams) -> bool {
        const EPS: f32 = 1e-4;
        let cm: MaColorMode = self.color_mode.clone().into();
        let cs: MaCharsetPreset = self.charset.clone().into();
        let rm: MaRenderMode = self.render_mode.clone().into();
        self.font_size == p.font_size
            && (self.line_height - p.line_height).abs() <= EPS
            && cm == p.color_mode
            && (self.color_sat - p.color_sat).abs() <= EPS
            && (self.bloom - p.bloom).abs() <= EPS
            && (self.contrast - p.contrast).abs() <= EPS
            && (self.brightness - p.brightness).abs() <= EPS
            && (self.gamma - p.gamma).abs() <= EPS
            && self.auto_tone == p.auto_tone
            && (self.edge_focus - p.edge_focus).abs() <= EPS
            && (self.black_floor - p.black_floor).abs() <= EPS
            && cs == p.charset
            && rm == p.render_mode
            && self.invert == p.invert
            && self.fg == p.fg
            && self.bg == p.bg
            && self.font_path == p.font_path
    }

    /// Compare two `SavedParams` records (excluding `active_preset_id`) with float epsilon `1e-4`.
    pub fn matches_saved_params(&self, other: &SavedParams) -> bool {
        const EPS: f32 = 1e-4;
        self.output == other.output
            && self.font_size == other.font_size
            && (self.line_height - other.line_height).abs() <= EPS
            && self.color_mode == other.color_mode
            && (self.color_sat - other.color_sat).abs() <= EPS
            && (self.bloom - other.bloom).abs() <= EPS
            && (self.contrast - other.contrast).abs() <= EPS
            && (self.brightness - other.brightness).abs() <= EPS
            && (self.gamma - other.gamma).abs() <= EPS
            && self.auto_tone == other.auto_tone
            && (self.edge_focus - other.edge_focus).abs() <= EPS
            && (self.black_floor - other.black_floor).abs() <= EPS
            && self.charset == other.charset
            && self.render_mode == other.render_mode
            && self.invert == other.invert
            && self.fg == other.fg
            && self.bg == other.bg
            && self.font_path == other.font_path
    }

    /// Clamp numeric values to safe studio slider bounds (guarding non-finite inputs).
    pub fn clamp_in_place(&mut self) {
        fn clamp_f(v: f32, min: f32, max: f32, fallback: f32) -> f32 {
            if v.is_finite() { v.clamp(min, max) } else { fallback }
        }
        self.font_size = self.font_size.clamp(6, 24);
        self.line_height = clamp_f(self.line_height, 0.75, 1.20, 0.92);
        self.color_sat = clamp_f(self.color_sat, 0.0, 2.00, 1.15);
        self.bloom = clamp_f(self.bloom, 0.0, 0.80, 0.25);
        self.contrast = clamp_f(self.contrast, 0.50, 2.50, 1.06);
        self.brightness = clamp_f(self.brightness, -0.40, 0.40, 0.0);
        self.gamma = clamp_f(self.gamma, 0.50, 2.00, 1.0);
        self.edge_focus = clamp_f(self.edge_focus, 0.0, 1.00, 0.72);
        self.black_floor = clamp_f(self.black_floor, 0.0, 0.30, 0.045);
    }

    pub fn auto_subtitle(&self) -> String {
        let color = match self.color_mode {
            SerColorMode::None => "mono",
            SerColorMode::Mask => "mask",
            SerColorMode::Vivid => "vivid",
        };
        let extra = if self.color_mode != SerColorMode::None && self.bloom > 0.01 {
            "glow"
        } else {
            match self.charset {
                SerCharset::Editorial => "edit",
                SerCharset::Minimal => "min",
                SerCharset::Blocks => "blk",
                SerCharset::Full => "full",
                SerCharset::Standard => "std",
            }
        };
        format!("{}px · {color} · {extra}", self.font_size.clamp(6, 24))
    }

    pub fn searchable_text(&self) -> String {
        let cm: MaColorMode = self.color_mode.clone().into();
        let cs: MaCharsetPreset = self.charset.clone().into();
        let rm: MaRenderMode = self.render_mode.clone().into();
        let font = self
            .font_path
            .as_deref()
            .and_then(|p| Path::new(p).file_stem().and_then(|s| s.to_str()))
            .unwrap_or("default regular");
        format!(
            "{}px {} {} {} {}",
            self.font_size,
            color_mode_cli(cm),
            charset_cli(cs),
            render_mode_cli(rm),
            font
        )
        .to_ascii_lowercase()
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CustomPreset {
    pub id: String,
    pub name: String,
    pub subtitle: String,
    pub params: SavedParams,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BundlePreset {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subtitle: Option<String>,
    pub params: SavedParams,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PresetBundle {
    pub format: String,
    pub version: u32,
    pub presets: Vec<BundlePreset>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ImportSummary {
    pub imported_ids: Vec<String>,
    pub skipped_duplicates: usize,
    pub font_fallbacks: usize,
}

pub fn slug_filename(name: &str) -> String {
    let raw: String = name
        .trim()
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect();
    let collapsed: String = raw
        .split('-')
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("-");
    let slug = if collapsed.is_empty() {
        "preset".to_string()
    } else {
        collapsed.chars().take(40).collect()
    };
    format!("{slug}.monoascii.json")
}

pub fn format_import_toast(summary: &ImportSummary) -> String {
    let n = summary.imported_ids.len();
    if n == 0 && summary.skipped_duplicates > 0 {
        let s = if summary.skipped_duplicates == 1 {
            "duplicate"
        } else {
            "duplicates"
        };
        return format!("Already imported ({} {s} skipped)", summary.skipped_duplicates);
    }
    if n == 0 {
        return "No presets found in file".to_string();
    }
    let noun = if n == 1 { "preset" } else { "presets" };
    let mut msg = format!("Imported {n} {noun}");
    if summary.font_fallbacks > 0 {
        let fb = if summary.font_fallbacks == 1 {
            "default font fallback"
        } else {
            "font fallbacks"
        };
        if summary.font_fallbacks == 1 {
            msg.push_str(&format!(" ({fb})"));
        } else {
            msg.push_str(&format!(" ({} {fb})", summary.font_fallbacks));
        }
    } else if summary.skipped_duplicates > 0 {
        let d = if summary.skipped_duplicates == 1 {
            "duplicate"
        } else {
            "duplicates"
        };
        msg.push_str(&format!(" ({} {d} skipped)", summary.skipped_duplicates));
    }
    msg
}

fn resolve_portable_font(
    font_path: Option<String>,
    available_fonts: &[crate::state::FontOption],
) -> (Option<String>, bool) {
    let Some(fp) = font_path else {
        return (None, false);
    };
    if Path::new(&fp).exists() {
        return (Some(fp), false);
    }
    let target_name = Path::new(&fp).file_name().and_then(|n| n.to_str());
    if let Some(fname) = target_name {
        if let Some(found) = available_fonts.iter().find_map(|opt| {
            let p = opt.path.as_deref()?;
            let cand = Path::new(p).file_name().and_then(|n| n.to_str())?;
            cand.eq_ignore_ascii_case(fname).then(|| p.to_string())
        }) {
            return (Some(found), false);
        }
    }
    (None, true)
}

fn make_unique_custom_id(existing: &[CustomPreset], name: &str) -> String {
    let slug: String = name
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect::<String>()
        .trim_matches('-')
        .chars()
        .take(28)
        .collect();
    let base_slug = if slug.is_empty() {
        "preset"
    } else {
        slug.as_str()
    };
    let mut n = 1usize;
    loop {
        let candidate = format!("custom:{base_slug}-{n}");
        if !existing.iter().any(|c| c.id == candidate) {
            return candidate;
        }
        n += 1;
    }
}

fn parse_import_presets(json: &str) -> Result<Vec<BundlePreset>, String> {
    let value: serde_json::Value =
        serde_json::from_str(json).map_err(|e| format!("Invalid JSON: {e}"))?;
    let obj = value
        .as_object()
        .ok_or_else(|| "Expected a JSON object".to_string())?;

    // 1. Portable `PresetBundle`
    if obj.contains_key("presets") {
        let bundle: PresetBundle =
            serde_json::from_value(value).map_err(|e| format!("Invalid bundle: {e}"))?;
        if bundle.format != PRESET_BUNDLE_FORMAT {
            return Err(format!("Unsupported format \"{}\"", bundle.format));
        }
        return Ok(bundle.presets);
    }

    // 2. Full `presets.json` store file
    if obj.contains_key("custom_presets") {
        let store: PresetStore =
            serde_json::from_value(value).map_err(|e| format!("Invalid preset store: {e}"))?;
        return Ok(store
            .custom_presets
            .into_iter()
            .map(|c| BundlePreset {
                name: c.name,
                subtitle: Some(c.subtitle),
                params: c.params,
            })
            .collect());
    }

    // 3. Bare single preset object `{ name, params }`
    if obj.contains_key("name") && obj.contains_key("params") {
        let single: BundlePreset =
            serde_json::from_value(value).map_err(|e| format!("Invalid preset: {e}"))?;
        return Ok(vec![single]);
    }

    Err("Unrecognized preset JSON schema".to_string())
}

fn serialize_bundle(presets: Vec<BundlePreset>) -> Result<String, String> {
    let bundle = PresetBundle {
        format: PRESET_BUNDLE_FORMAT.to_string(),
        version: PRESET_BUNDLE_VERSION,
        presets,
    };
    let mut s = serde_json::to_string_pretty(&bundle)
        .map_err(|e| format!("Failed to serialize preset bundle: {e}"))?;
    s.push('\n');
    Ok(s)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PresetStore {
    #[serde(default = "default_version")]
    pub version: u32,
    #[serde(default = "default_pinned_ids")]
    pub pinned_ids: Vec<String>,
    #[serde(default)]
    pub custom_presets: Vec<CustomPreset>,
    #[serde(default)]
    pub last_state: Option<SavedParams>,
    #[serde(default = "default_true")]
    pub left_panel_open: bool,
    #[serde(default = "default_true")]
    pub right_panel_open: bool,
    #[serde(default = "default_ui_scale")]
    pub ui_scale: f32,
}

fn default_version() -> u32 {
    PRESET_STORE_VERSION
}

fn default_true() -> bool {
    true
}

fn default_ui_scale() -> f32 {
    UI_SCALE_DEFAULT
}

pub fn default_pinned_ids() -> Vec<String> {
    PresetId::ALL.iter().map(|p| p.store_id().to_string()).collect()
}

impl Default for PresetStore {
    fn default() -> Self {
        Self {
            version: PRESET_STORE_VERSION,
            pinned_ids: default_pinned_ids(),
            custom_presets: Vec::new(),
            last_state: None,
            left_panel_open: true,
            right_panel_open: true,
            ui_scale: UI_SCALE_DEFAULT,
        }
    }
}

#[derive(Clone, Debug)]
pub struct PresetDisplay {
    pub id: String,
    pub title: String,
    pub subtitle: String,
    pub is_custom: bool,
    pub is_pinned: bool,
    pub search_blob: String,
}

impl PresetDisplay {
    pub fn matches_query(&self, query: &str) -> bool {
        let q = query.trim().to_ascii_lowercase();
        if q.is_empty() {
            return true;
        }
        q.split_whitespace().all(|tok| self.search_blob.contains(tok))
    }
}

impl PresetStore {
    pub fn config_path() -> Option<PathBuf> {
        #[cfg(target_os = "windows")]
        {
            if let Some(appdata) = std::env::var_os("APPDATA")
                && !appdata.is_empty()
            {
                return Some(PathBuf::from(appdata).join("monoascii").join("presets.json"));
            }
            return std::env::var_os("USERPROFILE")
                .filter(|h| !h.is_empty())
                .map(|h| {
                    PathBuf::from(h)
                        .join("AppData")
                        .join("Roaming")
                        .join("monoascii")
                        .join("presets.json")
                });
        }
        #[cfg(target_os = "macos")]
        {
            return std::env::var_os("HOME")
                .filter(|h| !h.is_empty())
                .map(|h| {
                    PathBuf::from(h)
                        .join("Library")
                        .join("Application Support")
                        .join("monoascii")
                        .join("presets.json")
                });
        }
        #[cfg(not(any(target_os = "windows", target_os = "macos")))]
        {
            if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME")
                && !xdg.is_empty()
            {
                return Some(PathBuf::from(xdg).join("monoascii").join("presets.json"));
            }
            std::env::var_os("HOME")
                .filter(|h| !h.is_empty())
                .map(|h| PathBuf::from(h).join(".config").join("monoascii").join("presets.json"))
        }
    }

    pub fn load_default() -> Self {
        match Self::config_path() {
            Some(p) => Self::load_from(&p),
            None => Self::default(),
        }
    }

    pub fn save_default(&self) -> Result<(), String> {
        let path = Self::config_path().ok_or_else(|| "could not resolve config dir".to_string())?;
        self.save_to(&path)
    }

    pub fn load_from(path: &Path) -> Self {
        let Ok(raw) = fs::read_to_string(path) else {
            return Self::default();
        };
        let Ok(mut store) = serde_json::from_str::<Self>(&raw) else {
            return Self::default();
        };
        store.version = PRESET_STORE_VERSION;
        store.sanitize();
        store
    }

    /// Atomic write: write temp file in same directory, sync, then rename over destination.
    pub fn save_to(&self, path: &Path) -> Result<(), String> {
        let parent = path
            .parent()
            .ok_or_else(|| "preset path has no parent directory".to_string())?;
        fs::create_dir_all(parent).map_err(|e| format!("failed to create config dir: {e}"))?;

        let json = serde_json::to_vec_pretty(self)
            .map_err(|e| format!("failed to serialize presets: {e}"))?;
        let tmp_name = format!(
            ".{}.tmp.{}",
            path.file_name().and_then(|n| n.to_str()).unwrap_or("presets"),
            std::process::id()
        );
        let tmp_path = parent.join(tmp_name);
        {
            let mut f =
                fs::File::create(&tmp_path).map_err(|e| format!("failed to write temp file: {e}"))?;
            f.write_all(&json)
                .map_err(|e| format!("failed to write presets JSON: {e}"))?;
            let _ = f.sync_all();
        }
        fs::rename(&tmp_path, path).map_err(|e| {
            let _ = fs::remove_file(&tmp_path);
            format!("failed to replace presets.json: {e}")
        })
    }

    fn sanitize(&mut self) {
        self.ui_scale = clamp_ui_scale(self.ui_scale);
        let mut seen = std::collections::BTreeSet::new();
        let valid_custom: std::collections::BTreeSet<String> =
            self.custom_presets.iter().map(|c| c.id.clone()).collect();
        self.pinned_ids.retain(|id| {
            let exists = PresetId::from_store_id(id).is_some() || valid_custom.contains(id);
            exists && seen.insert(id.clone())
        });
        if self.pinned_ids.is_empty() {
            self.pinned_ids = default_pinned_ids();
        }
        self.pinned_ids.truncate(MAX_PINNED_PRESETS);
        if let Some(ref mut last) = self.last_state
            && let Some(ref pid) = last.active_preset_id
        {
            let exists = PresetId::from_store_id(pid).is_some() || valid_custom.contains(pid);
            if !exists {
                last.active_preset_id = None;
            }
        }
    }

    pub fn resolve_display(&self, id: &str) -> Option<PresetDisplay> {
        let is_pinned = self.is_pinned(id);
        if let Some(b) = PresetId::from_store_id(id) {
            let saved = SavedParams::from_builtin(b);
            let blob = format!(
                "{} {} {} builtin",
                b.title(),
                b.subtitle(),
                saved.searchable_text()
            )
            .to_ascii_lowercase();
            return Some(PresetDisplay {
                id: id.to_string(),
                title: b.title().to_string(),
                subtitle: b.subtitle().to_string(),
                is_custom: false,
                is_pinned,
                search_blob: blob,
            });
        }
        self.custom_presets.iter().find(|c| c.id == id).map(|c| {
            let blob = format!(
                "{} {} {} custom mine",
                c.name,
                c.subtitle,
                c.params.searchable_text()
            )
            .to_ascii_lowercase();
            PresetDisplay {
                id: c.id.clone(),
                title: c.name.clone(),
                subtitle: c.subtitle.clone(),
                is_custom: true,
                is_pinned,
                search_blob: blob,
            }
        })
    }

    pub fn all_displays(&self, filter: PresetFilter, query: &str) -> Vec<PresetDisplay> {
        let mut out = Vec::new();
        if matches!(filter, PresetFilter::All | PresetFilter::Mine) {
            for c in &self.custom_presets {
                if let Some(d) = self.resolve_display(&c.id)
                    && d.matches_query(query)
                {
                    out.push(d);
                }
            }
        }
        if matches!(filter, PresetFilter::All | PresetFilter::BuiltIn) {
            for b in PresetId::ALL {
                if let Some(d) = self.resolve_display(b.store_id())
                    && d.matches_query(query)
                {
                    out.push(d);
                }
            }
        }
        out
    }

    /// Partition presets with zero overlap for the Left `Presets` panel.
    /// When `filter == All` and `query` is empty: returns `(pinned, unpinned_only)`.
    /// Otherwise returns `(empty, unified_filtered_list)`.
    pub fn partition_for_library(
        &self,
        filter: PresetFilter,
        query: &str,
    ) -> (Vec<PresetDisplay>, Vec<PresetDisplay>) {
        if filter == PresetFilter::All && query.trim().is_empty() {
            let pinned: Vec<PresetDisplay> = self
                .pinned_ids
                .iter()
                .filter_map(|id| self.resolve_display(id))
                .collect();
            let unpinned: Vec<PresetDisplay> = self
                .all_displays(PresetFilter::All, "")
                .into_iter()
                .filter(|d| !d.is_pinned)
                .collect();
            (pinned, unpinned)
        } else {
            (Vec::new(), self.all_displays(filter, query))
        }
    }

    /// Partition presets with zero overlap for the centered `Ctrl+K` Preset Palette.
    pub fn partition_for_palette(&self, query: &str) -> (Vec<PresetDisplay>, Vec<PresetDisplay>) {
        self.partition_for_library(PresetFilter::All, query)
    }

    pub fn find_custom(&self, id: &str) -> Option<&CustomPreset> {
        self.custom_presets.iter().find(|c| c.id == id)
    }

    pub fn preset_saved_params(&self, id: &str) -> Option<SavedParams> {
        if let Some(b) = PresetId::from_store_id(id) {
            return Some(SavedParams::from_builtin(b));
        }
        self.find_custom(id).map(|c| c.params.clone())
    }

    pub fn is_modified(&self, params: &StudioParams) -> bool {
        let Some(ref id) = params.active_preset_id else {
            return false;
        };
        match self.preset_saved_params(id) {
            Some(saved) => !saved.matches_studio_params(params),
            None => false,
        }
    }

    pub fn is_pinned(&self, id: &str) -> bool {
        self.pinned_ids.iter().any(|p| p == id)
    }

    pub fn is_default_pins(&self) -> bool {
        self.pinned_ids == default_pinned_ids()
    }

    /// Returns the name of the 6th pinned preset that would be rotated out (not deleted)
    /// when pinning a new preset into a full 6-slot grid.
    pub fn displaced_pin_name(&self) -> Option<String> {
        if self.pinned_ids.len() < MAX_PINNED_PRESETS {
            return None;
        }
        let id = self.pinned_ids.get(MAX_PINNED_PRESETS - 1)?;
        self.resolve_display(id).map(|d| d.title)
    }

    pub fn add_custom(&mut self, name: &str, params: &StudioParams, pin_to_grid: bool) -> String {
        let trimmed = name.trim();
        let display_name = if trimmed.is_empty() {
            "Custom Preset"
        } else {
            trimmed
        };
        let slug: String = display_name
            .to_ascii_lowercase()
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
            .collect::<String>()
            .trim_matches('-')
            .chars()
            .take(28)
            .collect();
        let base_slug = if slug.is_empty() { "preset" } else { slug.as_str() };
        let mut n = 1usize;
        let id = loop {
            let candidate = format!("custom:{base_slug}-{n}");
            if !self.custom_presets.iter().any(|c| c.id == candidate) {
                break candidate;
            }
            n += 1;
        };

        let mut saved = SavedParams::from_studio(params);
        saved.active_preset_id = Some(id.clone());
        let subtitle = saved.auto_subtitle();
        self.custom_presets.push(CustomPreset {
            id: id.clone(),
            name: display_name.to_string(),
            subtitle,
            params: saved,
        });
        if pin_to_grid {
            self.pin(&id);
        }
        id
    }

    pub fn update_custom_preset(&mut self, id: &str, params: &StudioParams) -> bool {
        let Some(c) = self.custom_presets.iter_mut().find(|c| c.id == id) else {
            return false;
        };
        let mut saved = SavedParams::from_studio(params);
        saved.active_preset_id = Some(id.to_string());
        c.subtitle = saved.auto_subtitle();
        c.params = saved;
        true
    }

    pub fn rename_custom_preset(&mut self, id: &str, new_name: &str) -> bool {
        let trimmed = new_name.trim();
        if trimmed.is_empty() {
            return false;
        }
        let Some(c) = self.custom_presets.iter_mut().find(|c| c.id == id) else {
            return false;
        };
        c.name = trimmed.to_string();
        true
    }

    pub fn pin(&mut self, id: &str) {
        if self.is_pinned(id) {
            return;
        }
        if self.pinned_ids.len() < MAX_PINNED_PRESETS {
            self.pinned_ids.push(id.to_string());
        } else {
            self.pinned_ids[MAX_PINNED_PRESETS - 1] = id.to_string();
        }
    }

    pub fn toggle_pin(&mut self, id: &str) {
        if let Some(pos) = self.pinned_ids.iter().position(|p| p == id) {
            self.pinned_ids.remove(pos);
        } else {
            self.pin(id);
        }
    }

    pub fn delete_custom(&mut self, id: &str) -> bool {
        let before = self.custom_presets.len();
        self.custom_presets.retain(|c| c.id != id);
        if self.custom_presets.len() != before {
            self.pinned_ids.retain(|p| p != id);
            if let Some(ref mut last) = self.last_state
                && last.active_preset_id.as_deref() == Some(id)
            {
                last.active_preset_id = None;
            }
            true
        } else {
            false
        }
    }

    pub fn reset_grid(&mut self) {
        self.pinned_ids = default_pinned_ids();
    }

    /// Export a single preset (custom or built-in) as a pretty `PresetBundle` JSON string.
    /// Excludes machine-local state and internal IDs.
    pub fn export_single_preset_json(&self, id: &str) -> Result<String, String> {
        let disp = self
            .resolve_display(id)
            .ok_or_else(|| "Preset not found".to_string())?;
        let mut params = self
            .preset_saved_params(id)
            .ok_or_else(|| "Preset parameters not found".to_string())?;
        params.active_preset_id = None;
        params.clamp_in_place();
        let subtitle = if disp.subtitle.trim().is_empty() {
            params.auto_subtitle()
        } else {
            disp.subtitle
        };
        serialize_bundle(vec![BundlePreset {
            name: disp.title,
            subtitle: Some(subtitle),
            params,
        }])
    }

    /// Export all custom presets as a single dotfile-friendly `PresetBundle` JSON string.
    pub fn export_custom_presets_json(&self) -> Result<String, String> {
        if self.custom_presets.is_empty() {
            return Err("No custom presets to export".to_string());
        }
        let items = self
            .custom_presets
            .iter()
            .map(|c| {
                let mut params = c.params.clone();
                params.active_preset_id = None;
                params.clamp_in_place();
                let subtitle = if c.subtitle.trim().is_empty() {
                    params.auto_subtitle()
                } else {
                    c.subtitle.clone()
                };
                BundlePreset {
                    name: c.name.clone(),
                    subtitle: Some(subtitle),
                    params,
                }
            })
            .collect();
        serialize_bundle(items)
    }

    /// Non-destructively import presets from a `PresetBundle`, a bare single preset object,
    /// or a full `presets.json` store file. Clamps values, resolves missing fonts against
    /// `available_fonts`, skips exact duplicates, and auto-suffixes colliding names.
    /// Note: caller is responsible for persisting `self` when `!summary.imported_ids.is_empty()`.
    pub fn import_presets_json(
        &mut self,
        json: &str,
        available_fonts: &[crate::state::FontOption],
    ) -> Result<ImportSummary, String> {
        let parsed = parse_import_presets(json)?;
        let mut summary = ImportSummary::default();

        for item in parsed {
            let trimmed = item.name.trim();
            let base_name = if trimmed.is_empty() {
                "Imported Preset"
            } else {
                trimmed
            };

            let mut params = item.params;
            params.active_preset_id = None;
            params.clamp_in_place();

            let (resolved_font, used_fallback) =
                resolve_portable_font(params.font_path.take(), available_fonts);
            params.font_path = resolved_font;
            if used_fallback {
                summary.font_fallbacks += 1;
            }

            let is_dup = self.custom_presets.iter().any(|c| {
                c.name.eq_ignore_ascii_case(base_name) && c.params.matches_saved_params(&params)
            });
            if is_dup {
                summary.skipped_duplicates += 1;
                continue;
            }

            let final_name = if self
                .custom_presets
                .iter()
                .any(|c| c.name.eq_ignore_ascii_case(base_name))
            {
                let mut n = 2usize;
                loop {
                    let cand = format!("{base_name} ({n})");
                    if !self
                        .custom_presets
                        .iter()
                        .any(|c| c.name.eq_ignore_ascii_case(&cand))
                    {
                        break cand;
                    }
                    n += 1;
                }
            } else {
                base_name.to_string()
            };

            let id = make_unique_custom_id(&self.custom_presets, &final_name);
            params.active_preset_id = Some(id.clone());
            let subtitle = item
                .subtitle
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| params.auto_subtitle());
            self.custom_presets.push(CustomPreset {
                id: id.clone(),
                name: final_name,
                subtitle,
                params,
            });
            summary.imported_ids.push(id);
        }

        Ok(summary)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_path(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "monoascii_studio_test_{}_{}.json",
            std::process::id(),
            name
        ))
    }

    #[test]
    fn preset_store_backward_compat_without_left_panel_open() {
        let old_json = r#"{
            "version": 1,
            "pinned_ids": ["builtin:editorial_color", "custom:crt-1"],
            "custom_presets": [
                {
                    "id": "custom:crt-1",
                    "name": "CRT",
                    "subtitle": "8px · mask · glow",
                    "params": {
                        "active_preset_id": "custom:crt-1",
                        "output": "p1440",
                        "font_size": 8,
                        "line_height": 0.8,
                        "color_mode": "mask",
                        "color_sat": 1.15,
                        "bloom": 0.3,
                        "contrast": 1.8,
                        "brightness": 0.0,
                        "gamma": 1.1,
                        "auto_tone": true,
                        "edge_focus": 1.0,
                        "black_floor": 0.045,
                        "charset": "standard",
                        "render_mode": "tonal",
                        "invert": false,
                        "fg": [236, 236, 236],
                        "bg": [11, 11, 11],
                        "font_path": "/usr/share/fonts/TTF/JetBrainsMonoNerdFontMono-Bold.ttf"
                    }
                }
            ],
            "last_state": null
        }"#;
        let path = temp_path("compat");
        fs::write(&path, old_json).unwrap();
        let store = PresetStore::load_from(&path);
        assert!(store.left_panel_open, "missing left_panel_open should default true");
        assert!(store.right_panel_open, "missing right_panel_open should default true");
        assert!((store.ui_scale - 1.0).abs() < 1e-4, "missing ui_scale should default 1.0");
        assert_eq!(store.custom_presets.len(), 1);
        assert_eq!(store.custom_presets[0].name, "CRT");
        assert!(store.is_pinned("custom:crt-1"));
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn preset_store_roundtrip_and_fallback() {
        let missing = temp_path("does_not_exist");
        let _ = fs::remove_file(&missing);
        let fallback = PresetStore::load_from(&missing);
        assert_eq!(fallback.pinned_ids.len(), 6);
        assert!(fallback.custom_presets.is_empty());

        let corrupt = temp_path("corrupt");
        fs::write(&corrupt, "{not valid json!!!").unwrap();
        let recovered = PresetStore::load_from(&corrupt);
        assert_eq!(recovered.pinned_ids.len(), 6);
        let _ = fs::remove_file(&corrupt);

        let rt = temp_path("roundtrip");
        let mut store = PresetStore::default();
        store.left_panel_open = false;
        store.right_panel_open = false;
        let mut p = StudioParams::default();
        p.font_size = 8;
        p.contrast = 2.1;
        let id = store.add_custom("Neon Alley", &p, true);
        store.last_state = Some(SavedParams::from_studio(&p));
        store.save_to(&rt).expect("atomic save failed");

        let loaded = PresetStore::load_from(&rt);
        assert!(!loaded.left_panel_open);
        assert!(!loaded.right_panel_open);
        assert_eq!(loaded.custom_presets.len(), 1);
        assert_eq!(loaded.custom_presets[0].name, "Neon Alley");
        assert!(loaded.is_pinned(&id));
        assert_eq!(loaded.last_state.as_ref().unwrap().font_size, 8);
        assert!((loaded.last_state.as_ref().unwrap().contrast - 2.1).abs() < 1e-4);
        let _ = fs::remove_file(&rt);
    }

    #[test]
    fn update_rename_dirty_tracking_displaced_pin_and_search() {
        let mut store = PresetStore::default();
        assert_eq!(
            store.displaced_pin_name().as_deref(),
            Some(PresetId::VividPoster.title())
        );

        let mut p = StudioParams::default();
        p.font_size = 8;
        p.color_mode = MaColorMode::Mask;
        p.render_mode = MaRenderMode::Tonal;
        p.bloom = 0.30;
        let cid = store.add_custom("Retro Terminal", &p, true);
        p.active_preset_id = Some(cid.clone());

        assert!(!store.is_modified(&p));
        // Tiny float jitter under epsilon is NOT modified
        p.bloom = 0.30005;
        assert!(!store.is_modified(&p));
        // Real tweak marks modified
        p.bloom = 0.45;
        assert!(store.is_modified(&p));
        // Sliding back clears modified automatically
        p.bloom = 0.30;
        assert!(!store.is_modified(&p));

        // Update in place refreshes subtitle
        p.font_size = 12;
        p.bloom = 0.0;
        p.color_mode = MaColorMode::None;
        assert!(store.update_custom_preset(&cid, &p));
        assert!(!store.is_modified(&p));
        assert!(store.find_custom(&cid).unwrap().subtitle.contains("12px · mono"));

        // Rename works cleanly
        assert!(store.rename_custom_preset(&cid, "  Noir Ink  "));
        assert_eq!(store.find_custom(&cid).unwrap().name, "Noir Ink");
        assert!(!store.rename_custom_preset(&cid, "   "));

        // Search & filters (All / Mine / BuiltIn + spec tags)
        let mine = store.all_displays(PresetFilter::Mine, "12px tonal");
        assert_eq!(mine.len(), 1);
        assert_eq!(mine[0].title, "Noir Ink");
        assert!(store.all_displays(PresetFilter::BuiltIn, "noir ink").is_empty());
        assert!(!store.all_displays(PresetFilter::BuiltIn, "vivid").is_empty());
        assert_eq!(store.all_displays(PresetFilter::All, "").len(), 7);

        // Delete cleans up pinned_ids
        assert!(store.delete_custom(&cid));
        assert!(!store.is_pinned(&cid));
        assert!(!store.delete_custom(PresetId::EditorialColor.store_id()));
    }

    #[test]
    fn deduped_partitioning_and_ui_scale_helpers() {
        let mut store = PresetStore::default();
        // Default: all 6 built-ins are pinned, so unpinned library is empty (zero overlap)
        let (pin0, unpin0) = store.partition_for_library(PresetFilter::All, "");
        assert_eq!(pin0.len(), 6);
        assert!(unpin0.is_empty());

        // Add one pinned custom preset (rotates out 6th built-in) and one unpinned custom preset
        let p = StudioParams::default();
        let c_pin = store.add_custom("Pinned Custom", &p, true);
        let c_unpin = store.add_custom("Unpinned Custom", &p, false);
        let (pin1, unpin1) = store.partition_for_library(PresetFilter::All, "");
        assert_eq!(pin1.len(), 6);
        let pin_ids: std::collections::BTreeSet<_> = pin1.iter().map(|d| d.id.as_str()).collect();
        let unpin_ids: std::collections::BTreeSet<_> = unpin1.iter().map(|d| d.id.as_str()).collect();
        assert!(pin_ids.is_disjoint(&unpin_ids));
        assert!(pin_ids.contains(c_pin.as_str()));
        assert!(unpin_ids.contains(c_unpin.as_str()));
        assert!(unpin_ids.contains(PresetId::VividPoster.store_id()));

        // Search or filter returns a single flat unified list
        let (ps, flat_search) = store.partition_for_palette("custom");
        assert!(ps.is_empty());
        assert_eq!(flat_search.len(), 2);
        let (pf, flat_mine) = store.partition_for_library(PresetFilter::Mine, "");
        assert!(pf.is_empty());
        assert_eq!(flat_mine.len(), 2);

        // UI scale clamping & stepping
        assert_eq!(clamp_ui_scale(0.5), UI_SCALE_MIN);
        assert_eq!(clamp_ui_scale(2.5), UI_SCALE_MAX);
        assert_eq!(clamp_ui_scale(f32::NAN), UI_SCALE_DEFAULT);
        assert!((step_ui_scale(1.0, 1.0) - 1.05).abs() < 1e-4);
        assert!((step_ui_scale(1.0, -1.0) - 0.95).abs() < 1e-4);
        assert!((step_ui_scale(1.40, 1.0) - 1.40).abs() < 1e-4);
        assert!((step_ui_scale(0.85, -1.0) - 0.85).abs() < 1e-4);
    }

    #[test]
    fn preset_bundle_export_import_roundtrip_and_no_machine_state() {
        let mut src = PresetStore::default();
        let mut p1 = StudioParams::default();
        p1.font_size = 8;
        p1.bloom = 0.30;
        p1.contrast = 1.80;
        let id1 = src.add_custom("CRT", &p1, true);
        let mut p2 = StudioParams::default();
        p2.font_size = 16;
        p2.color_mode = MaColorMode::Vivid;
        let _id2 = src.add_custom("Neon", &p2, false);

        // Single export
        let mut p_round = StudioParams::default();
        p_round.font_size = 8;
        p_round.bloom = 0.29999998;
        p_round.gamma = 1.0999999;
        let id_round = src.add_custom("RoundCheck", &p_round, false);
        let round_json = src.export_single_preset_json(&id_round).expect("round export");
        assert!(round_json.contains("\"bloom\": 0.3"), "expected rounded bloom: {round_json}");
        assert!(round_json.contains("\"gamma\": 1.1"), "expected rounded gamma: {round_json}");
        assert!(!round_json.contains("0.29999998"), "unexpected f32 noise: {round_json}");
        assert!(!round_json.contains("1.0999999"), "unexpected f32 noise: {round_json}");
        src.delete_custom(&id_round);

        let single_json = src.export_single_preset_json(&id1).expect("single export");
        assert!(single_json.ends_with('\n'));
        assert!(single_json.contains("\"format\": \"monoascii-presets\""));
        assert!(single_json.contains("\"version\": 1"));
        assert!(!single_json.contains("ui_scale"));
        assert!(!single_json.contains("last_state"));
        assert!(!single_json.contains("left_panel_open"));
        assert!(!single_json.contains("pinned_ids"));
        assert!(!single_json.contains("active_preset_id"));
        assert_eq!(slug_filename("CRT / Warm!"), "crt-warm.monoascii.json");

        // Multi export
        let multi_json = src.export_custom_presets_json().expect("multi export");
        let mut dst = PresetStore::default();
        let s1 = dst.import_presets_json(&multi_json, &[]).expect("import multi");
        assert_eq!(s1.imported_ids.len(), 2);
        assert_eq!(s1.skipped_duplicates, 0);
        assert_eq!(dst.custom_presets.len(), 2);
        assert_eq!(dst.custom_presets[0].name, "CRT");
        assert_eq!(dst.custom_presets[0].params.font_size, 8);
        assert_eq!(dst.custom_presets[1].name, "Neon");
        assert_eq!(dst.custom_presets[1].params.font_size, 16);

        // Re-importing the exact same bundle skips duplicates
        let s2 = dst.import_presets_json(&single_json, &[]).expect("reimport dup");
        assert!(s2.imported_ids.is_empty());
        assert_eq!(s2.skipped_duplicates, 1);
        assert_eq!(format_import_toast(&s2), "Already imported (1 duplicate skipped)");

        // Same name with DIFFERENT params auto-suffixes to "CRT (2)"
        let mut modified_bundle: PresetBundle = serde_json::from_str(&single_json).unwrap();
        modified_bundle.presets[0].params.font_size = 12;
        let mod_json = serde_json::to_string_pretty(&modified_bundle).unwrap();
        let s3 = dst.import_presets_json(&mod_json, &[]).expect("collision import");
        assert_eq!(s3.imported_ids.len(), 1);
        assert_eq!(dst.custom_presets.last().unwrap().name, "CRT (2)");
        assert_eq!(dst.custom_presets.last().unwrap().params.font_size, 12);

        // Same name with third distinct params gets "CRT (3)"
        modified_bundle.presets[0].params.font_size = 14;
        let mod_json2 = serde_json::to_string_pretty(&modified_bundle).unwrap();
        let _ = dst.import_presets_json(&mod_json2, &[]).expect("collision 3");
        assert_eq!(dst.custom_presets.last().unwrap().name, "CRT (3)");

        // Built-in export also works cleanly
        let bi_json = src
            .export_single_preset_json(PresetId::EditorialColor.store_id())
            .expect("builtin export");
        assert!(bi_json.contains("\"Editorial Color\""));
        assert!(!bi_json.contains("builtin:"));
    }

    #[test]
    fn preset_import_legacy_store_clamping_and_font_fallback() {
        let store_json = r#"{
            "version": 1,
            "ui_scale": 1.25,
            "pinned_ids": ["custom:old-1"],
            "custom_presets": [
                {
                    "id": "custom:old-1",
                    "name": "Legacy CRT",
                    "subtitle": "99px · mask",
                    "params": {
                        "output": "p1080",
                        "font_size": 99,
                        "line_height": 5.0,
                        "color_mode": "mask",
                        "color_sat": -2.0,
                        "bloom": 4.0,
                        "contrast": 9.0,
                        "brightness": -3.0,
                        "gamma": 0.05,
                        "auto_tone": true,
                        "edge_focus": 2.0,
                        "black_floor": 1.5,
                        "charset": "standard",
                        "render_mode": "tonal",
                        "invert": false,
                        "fg": [236, 236, 236],
                        "bg": [11, 11, 11],
                        "font_path": "/nonexistent/other-distro/FakeMono-Bold.ttf"
                    }
                }
            ]
        }"#;

        // Case 1: font filename found on this machine -> remapped, no fallback counted
        let fonts = vec![crate::state::FontOption {
            label: "FakeMono Bold".to_string(),
            path: Some("/usr/share/fonts/FakeMono-Bold.ttf".to_string()),
        }];
        let mut dst = PresetStore::default();
        let sum = dst.import_presets_json(store_json, &fonts).expect("legacy import");
        assert_eq!(sum.imported_ids.len(), 1);
        assert_eq!(sum.font_fallbacks, 0);
        let p = &dst.custom_presets[0].params;
        assert_eq!(p.font_size, 24);
        assert!((p.line_height - 1.20).abs() < 1e-4);
        assert!((p.color_sat - 0.0).abs() < 1e-4);
        assert!((p.bloom - 0.80).abs() < 1e-4);
        assert!((p.contrast - 2.50).abs() < 1e-4);
        assert!((p.brightness - (-0.40)).abs() < 1e-4);
        assert!((p.gamma - 0.50).abs() < 1e-4);
        assert!((p.edge_focus - 1.0).abs() < 1e-4);
        assert!((p.black_floor - 0.30).abs() < 1e-4);
        assert_eq!(p.font_path.as_deref(), Some("/usr/share/fonts/FakeMono-Bold.ttf"));
        // Machine-local ui_scale must NOT have been copied
        assert!((dst.ui_scale - UI_SCALE_DEFAULT).abs() < 1e-4);

        // Case 2: font not found -> falls back to None and increments font_fallbacks
        let mut dst2 = PresetStore::default();
        let sum2 = dst2.import_presets_json(store_json, &[]).expect("fallback import");
        assert_eq!(sum2.font_fallbacks, 1);
        assert_eq!(dst2.custom_presets[0].params.font_path, None);
        assert_eq!(format_import_toast(&sum2), "Imported 1 preset (default font fallback)");

        // Case 3: bare single preset object
        let bare = r#"{
            "name": "Bare One",
            "params": {
                "output": "p1080",
                "font_size": 10,
                "line_height": 0.9,
                "color_mode": "none",
                "color_sat": 1.0,
                "bloom": 0.0,
                "contrast": 1.0,
                "brightness": 0.0,
                "gamma": 1.0,
                "auto_tone": true,
                "edge_focus": 0.5,
                "black_floor": 0.045,
                "charset": "minimal",
                "render_mode": "auto",
                "invert": false,
                "fg": [236, 236, 236],
                "bg": [11, 11, 11]
            }
        }"#;
        let sum3 = dst2.import_presets_json(bare, &[]).expect("bare import");
        assert_eq!(sum3.imported_ids.len(), 1);
        assert_eq!(dst2.custom_presets.last().unwrap().name, "Bare One");
    }
}
