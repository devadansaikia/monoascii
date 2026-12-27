use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

use gpui::{
    App, ClipboardItem, Context, ExternalPaths, FocusHandle, KeyDownEvent, KeyUpEvent,
    MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent, ObjectFit, Pixels, Point,
    RenderImage, ScrollDelta, ScrollEvent, SharedString, Window, div, img, prelude::*, px, rems,
    rgb, rgba,
};

use crate::export::{
    ExportProgress, VideoExportHandle, VideoExportOptions, VideoFormat, VideoPixFmt, VideoQuality,
};
use crate::ffi::{self, MaCharsetPreset, MaColorMode, MaRenderMode};
use crate::folder::{FolderIndex, ThumbCache, ThumbState, ThumbWorker, quick_save_path};
use crate::presets::{
    PresetDisplay, PresetFilter, PresetStore, SavedParams, UI_SCALE_DEFAULT, format_import_toast,
    slug_filename, step_ui_scale,
};
use crate::state::{
    FontOption, OutputTarget, PresetId, StudioParams, enumerate_mono_fonts, format_cli_command,
    format_hex, format_video_cli_command,
};
use crate::ui::checkbox::render_checkbox;
use crate::ui::looks_panel::{LooksPanelCallbacks, LooksPanelState, render_looks_panel};
use crate::ui::segmented::render_segmented;
use crate::ui::slider::{
    SliderProps, SliderTrackRef, accumulate_scroll_steps, parse_clamped_value, render_slider,
    snap_slider_value, step_slider_value,
};
use crate::ui::text_input::{TextInputProps, TextInputState, render_text_input};
use crate::ui::tooltip::{icon, make_tooltip};
use crate::ui::transport::{TransportCallbacks, TransportProps, render_transport_bar};
use crate::video::{
    MediaKind, PlaybackFrame, SeekJob, VideoFrameWorker, VideoInfo, VideoPlayer, classify_path,
    preview_decode_dims, probe_video,
};
use crate::worker::{RenderJob, RenderWorker, SourceImage};

/// +5% larger baseline rem size over original 16.0px so `ui_scale = 1.0` ("100%") feels balanced on 15.6" 1080p.
pub const BASE_REM_PX: f32 = 16.8;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CtrlKAction {
    FocusLeftSearch,
    OpenPalette,
}

pub fn resolve_ctrl_k_action(left_panel_open: bool, zen_mode: bool) -> CtrlKAction {
    if left_panel_open && !zen_mode {
        CtrlKAction::FocusLeftSearch
    } else {
        CtrlKAction::OpenPalette
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BareKeyAction {
    None,
    CompareHold,
    TogglePlay,
    PrevFile,
    NextFile,
}

pub fn resolve_bare_key_action(
    key: &str,
    has_video: bool,
    shortcuts_blocked: bool,
    has_modifier: bool,
) -> BareKeyAction {
    if shortcuts_blocked || has_modifier {
        return BareKeyAction::None;
    }
    match key {
        "c" => BareKeyAction::CompareHold,
        "space" if has_video => BareKeyAction::TogglePlay,
        "[" => BareKeyAction::PrevFile,
        "]" => BareKeyAction::NextFile,
        _ => BareKeyAction::None,
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum SliderId {
    FontSize,
    LineHeight,
    Bloom,
    ColorSat,
    Contrast,
    Brightness,
    Gamma,
    EdgeFocus,
    BlackFloor,
}

impl SliderId {
    fn spec(self) -> (f32, f32, f32, f32) {
        match self {
            SliderId::FontSize => (6.0, 24.0, 1.0, 14.0),
            SliderId::LineHeight => (0.75, 1.20, 0.01, 0.92),
            SliderId::Bloom => (0.0, 0.80, 0.01, 0.25),
            SliderId::ColorSat => (0.0, 2.00, 0.05, 1.15),
            SliderId::Contrast => (0.50, 2.50, 0.02, 1.06),
            SliderId::Brightness => (-0.40, 0.40, 0.01, 0.0),
            SliderId::Gamma => (0.50, 2.00, 0.02, 1.0),
            SliderId::EdgeFocus => (0.0, 1.00, 0.02, 0.72),
            SliderId::BlackFloor => (0.0, 0.30, 0.005, 0.045),
        }
    }

    fn arrow_steps(self) -> (f32, f32) {
        match self {
            SliderId::FontSize => (1.0, 2.0),
            SliderId::BlackFloor => (0.01, 0.005),
            _ => (0.05, 0.01),
        }
    }

    fn is_int(self) -> bool {
        matches!(self, SliderId::FontSize)
    }

    fn raw_edit_string(self, val: f32) -> String {
        match self {
            SliderId::FontSize => format!("{}", val.round() as i32),
            SliderId::BlackFloor => format!("{val:.3}"),
            _ => format!("{val:.2}"),
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum FocusedInput {
    None,
    SliderEdit(SliderId),
    LookSearch,
    PickerSearch,
    FolderSearch,
    SaveName,
    RenameName,
    FontSearch,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Overlay {
    None,
    OpenMenu,
    FolderBrowser,
    LookPicker,
    PresetsMenu,
    SavePreset,
    RenamePreset { id: String },
    FontPicker,
    ExportVideo,
}

fn slider_value_from_saved(id: SliderId, s: &SavedParams) -> f32 {
    match id {
        SliderId::FontSize => s.font_size as f32,
        SliderId::LineHeight => s.line_height,
        SliderId::Bloom => s.bloom,
        SliderId::ColorSat => s.color_sat,
        SliderId::Contrast => s.contrast,
        SliderId::Brightness => s.brightness,
        SliderId::Gamma => s.gamma,
        SliderId::EdgeFocus => s.edge_focus,
        SliderId::BlackFloor => s.black_floor,
    }
}

fn section_color_dirty_vs(params: &StudioParams, b: &SavedParams) -> bool {
    let b_mode: MaColorMode = b.color_mode.clone().into();
    params.color_mode != b_mode
        || (params.bloom - b.bloom).abs() > 1e-4
        || (params.color_sat - b.color_sat).abs() > 1e-4
}

fn section_grid_dirty_vs(params: &StudioParams, b: &SavedParams) -> bool {
    let b_cs: MaCharsetPreset = b.charset.clone().into();
    let b_rm: MaRenderMode = b.render_mode.clone().into();
    params.font_size != b.font_size
        || (params.line_height - b.line_height).abs() > 1e-4
        || params.charset != b_cs
        || params.render_mode != b_rm
        || params.font_path != b.font_path
}

fn section_tone_dirty_vs(params: &StudioParams, b: &SavedParams) -> bool {
    (params.contrast - b.contrast).abs() > 1e-4
        || (params.brightness - b.brightness).abs() > 1e-4
        || (params.gamma - b.gamma).abs() > 1e-4
        || (params.edge_focus - b.edge_focus).abs() > 1e-4
        || (params.black_floor - b.black_floor).abs() > 1e-4
        || params.auto_tone != b.auto_tone
        || params.invert != b.invert
        || params.fg != b.fg
        || params.bg != b.bg
}

fn apply_section_color_reset(params: &mut StudioParams, b: &SavedParams) {
    params.color_mode = b.color_mode.clone().into();
    params.bloom = b.bloom;
    params.color_sat = b.color_sat;
}

fn apply_section_grid_reset(params: &mut StudioParams, b: &SavedParams, fonts: &[FontOption]) {
    params.font_size = b.font_size;
    params.line_height = b.line_height;
    params.charset = b.charset.clone().into();
    params.render_mode = b.render_mode.clone().into();
    if let Some(ref fp) = b.font_path
        && let Some(idx) = fonts.iter().position(|f| f.path.as_deref() == Some(fp.as_str()))
    {
        params.font_index = idx;
        params.font_path = Some(fp.clone());
    } else {
        params.font_index = 0;
        params.font_path = None;
    }
}

fn apply_section_tone_reset(params: &mut StudioParams, b: &SavedParams) {
    params.contrast = b.contrast;
    params.brightness = b.brightness;
    params.gamma = b.gamma;
    params.edge_focus = b.edge_focus;
    params.black_floor = b.black_floor;
    params.auto_tone = b.auto_tone;
    params.invert = b.invert;
    params.fg = b.fg;
    params.bg = b.bg;
}

struct SliderTracks {
    font_size: SliderTrackRef,
    line_height: SliderTrackRef,
    bloom: SliderTrackRef,
    color_sat: SliderTrackRef,
    contrast: SliderTrackRef,
    brightness: SliderTrackRef,
    gamma: SliderTrackRef,
    edge_focus: SliderTrackRef,
    black_floor: SliderTrackRef,
}

impl SliderTracks {
    fn new() -> Self {
        Self {
            font_size: SliderTrackRef::default(),
            line_height: SliderTrackRef::default(),
            bloom: SliderTrackRef::default(),
            color_sat: SliderTrackRef::default(),
            contrast: SliderTrackRef::default(),
            brightness: SliderTrackRef::default(),
            gamma: SliderTrackRef::default(),
            edge_focus: SliderTrackRef::default(),
            black_floor: SliderTrackRef::default(),
        }
    }

    fn get(&self, id: SliderId) -> &SliderTrackRef {
        match id {
            SliderId::FontSize => &self.font_size,
            SliderId::LineHeight => &self.line_height,
            SliderId::Bloom => &self.bloom,
            SliderId::ColorSat => &self.color_sat,
            SliderId::Contrast => &self.contrast,
            SliderId::Brightness => &self.brightness,
            SliderId::Gamma => &self.gamma,
            SliderId::EdgeFocus => &self.edge_focus,
            SliderId::BlackFloor => &self.black_floor,
        }
    }
}

const FG_SWATCHES: [[u8; 3]; 5] = [
    [236, 236, 236],
    [255, 255, 255],
    [57, 255, 122],
    [255, 179, 71],
    [22, 22, 22],
];

const BG_SWATCHES: [[u8; 3]; 5] = [
    [11, 11, 11],
    [0, 0, 0],
    [22, 22, 22],
    [10, 15, 22],
    [237, 234, 228],
];

pub struct MonoasciiStudio {
    focus_handle: FocusHandle,
    worker: RenderWorker,
    store: PresetStore,
    params: StudioParams,
    fonts: Vec<FontOption>,
    tracks: SliderTracks,

    input_path: Option<PathBuf>,
    folder: FolderIndex,
    folder_search: TextInputState,
    folder_highlight: usize,
    thumb_cache: ThumbCache,
    thumb_worker: ThumbWorker,
    thumb_gen: u64,
    source: Option<std::sync::Arc<SourceImage>>,
    rendered: Option<std::sync::Arc<RenderImage>>,
    playback_source_preview: Option<std::sync::Arc<RenderImage>>,
    video_info: Option<VideoInfo>,
    video_current_secs: f64,
    video_playing: bool,
    video_scrubbing: bool,
    video_track: SliderTrackRef,
    video_player: Option<VideoPlayer>,
    seek_worker: VideoFrameWorker,
    seek_gen: u64,
    live_params: Arc<Mutex<StudioParams>>,
    playback_frame_slot: Arc<Mutex<Option<PlaybackFrame>>>,
    playback_wake_tx: mpsc::SyncSender<()>,
    export_opts: VideoExportOptions,
    export_handle: Option<VideoExportHandle>,
    export_progress: Option<ExportProgress>,
    cols: i32,
    rows: i32,
    out_w: u32,
    out_h: u32,
    render_ms: f64,
    is_preview: bool,
    used_gpu: bool,
    status_msg: Option<String>,
    copied_flash: bool,
    saved_flash: bool,
    exporting: bool,

    ui_scale: f32,
    zoom_badge: Option<String>,
    zoom_badge_gen: u64,
    toast_msg: Option<String>,
    toast_gen: u64,

    zoom_one_to_one: bool,
    compare_toggle: bool,
    compare_held: bool,
    compare_active: Arc<AtomicBool>,
    pan_offset: Point<Pixels>,
    pan_drag_origin: Option<(Point<Pixels>, Point<Pixels>)>,

    left_panel_open: bool,
    right_panel_open: bool,
    zen_mode: bool,
    look_filter: PresetFilter,
    look_search: TextInputState,

    active_slider: Option<SliderId>,
    focused_slider: Option<SliderId>,
    scroll_slider: Option<SliderId>,
    scroll_accum_px: f32,
    focused_input: FocusedInput,
    slider_edit_input: TextInputState,

    overlay: Overlay,
    picker_search: TextInputState,
    picker_highlight: usize,
    save_name_input: TextInputState,
    save_pin_to_grid: bool,
    rename_name_input: TextInputState,
    font_search: TextInputState,
    font_highlight: usize,

    render_gen: u64,
    settle_gen: u64,
    status_gen: u64,
    drop_active: bool,
    logged_first_render: bool,
}

impl MonoasciiStudio {
    pub fn new(initial_path: Option<PathBuf>, cx: &mut Context<Self>) -> Self {
        let (worker, rx) = RenderWorker::spawn();
        let (seek_worker, seek_rx) = VideoFrameWorker::spawn();
        let (thumb_worker, thumb_rx) = ThumbWorker::spawn();
        let (wake_tx, wake_rx) = mpsc::sync_channel::<()>(1);
        let playback_frame_slot: Arc<Mutex<Option<PlaybackFrame>>> = Arc::new(Mutex::new(None));
        let fonts = enumerate_mono_fonts();
        let store = PresetStore::load_default();
        // Always start every session with both panels open cleanly.
        let left_panel_open = true;
        let right_panel_open = true;
        let ui_scale = store.ui_scale;
        let mut params = StudioParams::default();
        if let Some(ref last) = store.last_state {
            last.apply_to(&mut params, &fonts);
        }
        let live_params = Arc::new(Mutex::new(params.clone()));
        let focus_handle = cx.focus_handle();

        // Still/paused render worker consumer
        cx.spawn(async move |this, cx| {
            let mut rx = rx;
            loop {
                let (next, returned_rx) = cx
                    .background_executor()
                    .spawn(async move {
                        let item = rx.recv().ok();
                        (item, rx)
                    })
                    .await;
                rx = returned_rx;
                let Some(out) = next else { break };
                let ok = this.update(cx, |studio, cx| {
                    if studio.video_playing {
                        return;
                    }
                    if out.generation < studio.render_gen && !out.is_preview {
                        return;
                    }
                    match out.image {
                        Ok(new_img) => {
                            if let Some(old) = studio.rendered.replace(new_img) {
                                cx.drop_image(old, None);
                            }
                            studio.cols = out.cols;
                            studio.rows = out.rows;
                            studio.out_w = out.out_w;
                            studio.out_h = out.out_h;
                            studio.render_ms = out.render_ms;
                            studio.is_preview = out.is_preview;
                            studio.used_gpu = out.used_gpu;
                        }
                        Err(err) => studio.set_status(format!("Render error: {err}"), cx),
                    }
                    cx.notify();
                });
                if ok.is_err() {
                    break;
                }
            }
        })
        .detach();

        // Single-frame video seeker consumer
        cx.spawn(async move |this, cx| {
            let mut seek_rx = seek_rx;
            loop {
                let (next, ret_rx) = cx
                    .background_executor()
                    .spawn(async move {
                        let item = seek_rx.recv().ok();
                        (item, seek_rx)
                    })
                    .await;
                seek_rx = ret_rx;
                let Some(res) = next else { break };
                let ok = this.update(cx, |studio, cx| {
                    if studio.video_playing || res.generation < studio.seek_gen {
                        return;
                    }
                    match res.source {
                        Ok(src) => {
                            if let Some(old) = studio.source.replace(Arc::new(src)) {
                                cx.drop_image(old.preview_image.clone(), None);
                            }
                            studio.video_current_secs = res.timestamp_secs;
                            studio.submit_render(res.preview);
                        }
                        Err(err) => studio.show_toast(err, 2600, cx),
                    }
                    cx.notify();
                });
                if ok.is_err() {
                    break;
                }
            }
        })
        .detach();

        // Live playback wakeup consumer (latest-only frame slot)
        let frame_slot_ui = Arc::clone(&playback_frame_slot);
        cx.spawn(async move |this, cx| {
            let mut wake_rx = wake_rx;
            loop {
                let (got, ret_rx) = cx
                    .background_executor()
                    .spawn(async move {
                        let ok = wake_rx.recv().is_ok();
                        (ok, wake_rx)
                    })
                    .await;
                wake_rx = ret_rx;
                if !got {
                    break;
                }
                let frame_opt = frame_slot_ui.lock().unwrap().take();
                let Some(frame) = frame_opt else { continue };
                let ok = this.update(cx, |studio, cx| {
                    if !studio.video_playing {
                        return;
                    }
                    if let Some(old) = studio.rendered.replace(frame.rendered) {
                        cx.drop_image(old, None);
                    }
                    if let Some(src_prev) = frame.source_preview
                        && let Some(old_src) = studio.playback_source_preview.replace(src_prev)
                    {
                        cx.drop_image(old_src, None);
                    }
                    studio.video_current_secs = frame.timestamp_secs;
                    studio.cols = frame.cols;
                    studio.rows = frame.rows;
                    studio.out_w = frame.out_w;
                    studio.out_h = frame.out_h;
                    studio.render_ms = frame.render_ms;
                    studio.is_preview = frame.is_preview;
                    studio.used_gpu = frame.used_gpu;
                    cx.notify();
                });
                if ok.is_err() {
                    break;
                }
            }
        })
        .detach();

        // Lazy thumbnail completion consumer (updates cache; refreshes UI only when browser open)
        cx.spawn(async move |this, cx| {
            let mut thumb_rx = thumb_rx;
            loop {
                let (res, ret_rx) = cx
                    .background_executor()
                    .spawn(async move {
                        let r = thumb_rx.recv().ok();
                        (r, thumb_rx)
                    })
                    .await;
                thumb_rx = ret_rx;
                let Some(t) = res else { break };
                let ok = this.update(cx, |studio, cx| {
                    if t.generation != studio.thumb_gen {
                        if let Some(img) = t.image {
                            cx.drop_image(img, None);
                        }
                        return;
                    }
                    if let Some(old) = studio.thumb_cache.insert_result(t.path, t.image) {
                        cx.drop_image(old, None);
                    }
                    if studio.overlay == Overlay::FolderBrowser {
                        cx.notify();
                    }
                });
                if ok.is_err() {
                    break;
                }
            }
        })
        .detach();

        let mut studio = Self {
            focus_handle,
            worker,
            store,
            params,
            fonts,
            tracks: SliderTracks::new(),
            input_path: None,
            folder: FolderIndex::default(),
            folder_search: TextInputState::new("", 64, false, false),
            folder_highlight: 0,
            thumb_cache: ThumbCache::default(),
            thumb_gen: thumb_worker.current_gen(),
            thumb_worker,
            source: None,
            rendered: None,
            playback_source_preview: None,
            video_info: None,
            video_current_secs: 0.0,
            video_playing: false,
            video_scrubbing: false,
            video_track: SliderTrackRef::default(),
            video_player: None,
            seek_worker,
            seek_gen: 0,
            live_params,
            playback_frame_slot,
            playback_wake_tx: wake_tx,
            export_opts: VideoExportOptions::default(),
            export_handle: None,
            export_progress: None,
            cols: 0,
            rows: 0,
            out_w: 1920,
            out_h: 1080,
            render_ms: 0.0,
            is_preview: false,
            used_gpu: false,
            status_msg: None,
            copied_flash: false,
            saved_flash: false,
            exporting: false,
            ui_scale,
            zoom_badge: None,
            zoom_badge_gen: 0,
            toast_msg: None,
            toast_gen: 0,
            zoom_one_to_one: false,
            compare_toggle: false,
            compare_held: false,
            compare_active: Arc::new(AtomicBool::new(false)),
            pan_offset: Point::default(),
            pan_drag_origin: None,
            left_panel_open,
            right_panel_open,
            zen_mode: false,
            look_filter: PresetFilter::All,
            look_search: TextInputState::new("", 48, false, false),
            active_slider: None,
            focused_slider: None,
            scroll_slider: None,
            scroll_accum_px: 0.0,
            focused_input: FocusedInput::None,
            slider_edit_input: TextInputState::new("", 12, true, true),
            overlay: Overlay::None,
            picker_search: TextInputState::new("", 48, false, false),
            picker_highlight: 0,
            save_name_input: TextInputState::new("", 36, false, false),
            save_pin_to_grid: true,
            rename_name_input: TextInputState::new("", 36, false, true),
            font_search: TextInputState::new("", 48, false, false),
            font_highlight: 0,
            render_gen: 0,
            settle_gen: 0,
            status_gen: 0,
            drop_active: false,
            logged_first_render: false,
        };

        if let Some(path) = initial_path {
            studio.open_media_path(path, cx);
        }
        studio
    }

    pub fn focus_handle_clone(&self) -> FocusHandle {
        self.focus_handle.clone()
    }

    fn shortcuts_blocked(&self) -> bool {
        self.focused_input != FocusedInput::None || self.overlay != Overlay::None
    }

    fn persist_store(&mut self) {
        self.store.left_panel_open = self.left_panel_open;
        self.store.right_panel_open = self.right_panel_open;
        self.store.ui_scale = self.ui_scale;
        self.store.last_state = Some(SavedParams::from_studio(&self.params));
        if let Err(err) = self.store.save_default() {
            self.status_msg = Some(format!("Save config error: {err}"));
        }
    }

    fn set_ui_scale(&mut self, next: f32, cx: &mut Context<Self>) {
        if (next - self.ui_scale).abs() < 1e-4 {
            return;
        }
        self.ui_scale = next;
        self.persist_store();
        self.zoom_badge_gen = self.zoom_badge_gen.wrapping_add(1);
        let token = self.zoom_badge_gen;
        self.zoom_badge = Some(format!("UI {}%", (self.ui_scale * 100.0).round() as i32));
        cx.notify();
        cx.spawn(async move |this, cx| {
            cx.background_executor()
                .timer(Duration::from_millis(1200))
                .await;
            let _ = this.update(cx, |s, cx| {
                if s.zoom_badge_gen == token {
                    s.zoom_badge = None;
                    cx.notify();
                }
            });
        })
        .detach();
    }

    fn visible_sliders(&self) -> Vec<SliderId> {
        let is_mono = self.params.color_mode == MaColorMode::None;
        let mut v = Vec::with_capacity(9);
        if self.zen_mode {
            return v;
        }
        // Left sidebar first (Grid & Type)
        if self.left_panel_open {
            v.push(SliderId::FontSize);
            v.push(SliderId::LineHeight);
        }
        // Right sidebar next (Color & Glow, then Tone)
        if self.right_panel_open {
            if !is_mono {
                v.push(SliderId::Bloom);
                v.push(SliderId::ColorSat);
            }
            v.push(SliderId::Contrast);
            v.push(SliderId::Brightness);
            v.push(SliderId::Gamma);
            v.push(SliderId::EdgeFocus);
            v.push(SliderId::BlackFloor);
        }
        v
    }

    fn close_overlay_and_inputs(&mut self) {
        self.overlay = Overlay::None;
        self.focused_input = FocusedInput::None;
        self.compare_held = false;
    }

    fn open_look_picker(&mut self, cx: &mut Context<Self>) {
        self.overlay = Overlay::LookPicker;
        self.picker_search.clear();
        self.picker_highlight = 0;
        self.focused_input = FocusedInput::PickerSearch;
        self.compare_held = false;
        cx.notify();
    }

    fn open_save_preset(&mut self, cx: &mut Context<Self>) {
        self.overlay = Overlay::SavePreset;
        self.save_name_input.clear();
        self.save_pin_to_grid = true;
        self.focused_input = FocusedInput::SaveName;
        self.compare_held = false;
        cx.notify();
    }

    fn open_rename_preset(&mut self, id: String, cx: &mut Context<Self>) {
        let Some(c) = self.store.find_custom(&id) else {
            return;
        };
        let cur_name = c.name.clone();
        self.overlay = Overlay::RenamePreset { id };
        self.rename_name_input.set(&cur_name, true);
        self.focused_input = FocusedInput::RenameName;
        self.compare_held = false;
        cx.notify();
    }

    fn open_font_picker(&mut self, cx: &mut Context<Self>) {
        self.overlay = Overlay::FontPicker;
        self.font_search.clear();
        self.font_highlight = self.params.font_index;
        self.focused_input = FocusedInput::FontSearch;
        self.compare_held = false;
        cx.notify();
    }

    fn open_export_video_modal(&mut self, cx: &mut Context<Self>) {
        if self.video_info.is_none() || self.export_handle.is_some() {
            return;
        }
        self.overlay = Overlay::ExportVideo;
        self.focused_input = FocusedInput::None;
        self.compare_held = false;
        cx.notify();
    }

    fn stop_playback_silent(&mut self) {
        if let Some(mut p) = self.video_player.take() {
            p.stop();
        }
        self.video_playing = false;
        self.playback_frame_slot.lock().unwrap().take();
        self.playback_source_preview = None;
    }

    fn sync_live_params(&self) {
        *self.live_params.lock().unwrap() = self.params.clone();
    }

    fn request_video_seek(&mut self, timestamp_secs: f64, preview: bool) {
        let (Some(path), Some(info)) = (self.input_path.clone(), self.video_info.clone()) else {
            return;
        };
        let (tw, th) = self.params.output.dimensions(info.width, info.height);
        let (dw, dh) = if preview {
            preview_decode_dims(&info, tw, th)
        } else {
            (info.width.max(2) & !1, info.height.max(2) & !1)
        };
        self.seek_gen = self.seek_gen.wrapping_add(1);
        self.seek_worker.submit(SeekJob {
            generation: self.seek_gen,
            path,
            info,
            timestamp_secs,
            decode_w: dw,
            decode_h: dh,
            preview,
        });
    }

    fn toggle_video_playback(&mut self, cx: &mut Context<Self>) {
        let (Some(path), Some(info)) = (self.input_path.clone(), self.video_info.clone()) else {
            return;
        };
        if self.video_playing {
            self.stop_playback_silent();
            self.request_video_seek(self.video_current_secs, false);
            cx.notify();
            return;
        }
        self.sync_live_params();
        self.compare_active
            .store(self.compare_toggle || self.compare_held, Ordering::Release);
        self.video_playing = true;
        let player = VideoPlayer::start(
            path,
            info,
            self.video_current_secs,
            Arc::clone(&self.live_params),
            Arc::clone(&self.compare_active),
            Arc::clone(&self.playback_frame_slot),
            self.playback_wake_tx.clone(),
        );
        self.video_player = Some(player);
        cx.notify();
    }

    fn open_folder_path(&mut self, dir: PathBuf, cx: &mut Context<Self>) {
        let idx = FolderIndex::scan_dir(&dir);
        if idx.is_empty() {
            self.show_toast("No supported images or videos in folder".to_string(), 2400, cx);
            return;
        }
        let first_path = idx.entries[0].path.clone();
        self.folder = idx;
        self.open_media_file_only(first_path, cx);
    }

    fn open_media_file_only(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        match classify_path(&path) {
            Some(MediaKind::PresetJson) => self.import_presets_from_path(path, cx),
            Some(MediaKind::Video) => self.load_video(path, cx),
            Some(MediaKind::Image) | None => self.load_image(path, cx),
        }
    }

    fn open_media_path(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        if path.is_dir() {
            self.open_folder_path(path, cx);
            return;
        }
        if matches!(classify_path(&path), Some(MediaKind::Image | MediaKind::Video)) {
            self.folder = FolderIndex::index_for_file(&path);
        }
        self.open_media_file_only(path, cx);
    }

    fn step_folder_file(&mut self, dir: i32, cx: &mut Context<Self>) {
        let Some((next_idx, entry)) = self.folder.step_entry(dir) else {
            return;
        };
        if next_idx == self.folder.current && self.folder.len() <= 1 {
            return;
        }
        let path = entry.path.clone();
        self.folder.current = next_idx;
        self.open_media_file_only(path, cx);
    }

    fn open_folder_browser(&mut self, cx: &mut Context<Self>) {
        self.overlay = Overlay::FolderBrowser;
        self.folder_search.clear();
        self.folder_highlight = self.folder.current;
        self.focused_input = FocusedInput::FolderSearch;
        self.compare_held = false;

        // Lazily request thumbnails ONLY when FolderBrowser opens.
        let dropped = self.thumb_cache.reset_if_dir_changed(self.folder.dir.as_deref());
        if !dropped.is_empty() {
            for img in dropped {
                cx.drop_image(img, None);
            }
            self.thumb_gen = self.thumb_worker.cancel_active();
        }
        let tgen = self.thumb_gen;
        for entry in &self.folder.entries {
            if self.thumb_cache.get(&entry.path).is_none() {
                self.thumb_cache.map.insert(entry.path.clone(), ThumbState::Pending);
                self.thumb_worker.enqueue(tgen, entry.path.clone(), entry.kind);
            }
        }
        cx.notify();
    }

    fn active_preset_slug(&self) -> String {
        self.params
            .active_preset_id
            .as_deref()
            .and_then(|id| self.store.resolve_display(id))
            .map(|d| slug_filename(&d.title))
            .filter(|s| !s.is_empty() && s != "preset")
            .unwrap_or_else(|| "custom".to_string())
    }

    fn load_video(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        self.stop_playback_silent();
        let display_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("video")
            .to_string();
        self.status_msg = Some(format!("Probing {display_name}..."));
        cx.notify();

        let p_bg = path.clone();
        cx.spawn(async move |this, cx| {
            let probed = cx
                .background_executor()
                .spawn(async move { probe_video(&p_bg) })
                .await;
            let _ = this.update(cx, |s, cx| match probed {
                Ok(info) => {
                    s.input_path = Some(path);
                    s.video_info = Some(info);
                    s.video_current_secs = 0.0;
                    s.pan_offset = Point::default();
                    s.status_msg = None;
                    s.request_video_seek(0.0, false);
                    cx.notify();
                }
                Err(err) => {
                    s.status_msg = None;
                    s.show_toast(err, 2800, cx);
                }
            });
        })
        .detach();
    }

    fn launch_video_export(
        &mut self,
        in_path: PathBuf,
        info: VideoInfo,
        out_path: PathBuf,
        params: StudioParams,
        opts: VideoExportOptions,
        toast_label: String,
        cx: &mut Context<Self>,
    ) {
        if self.export_handle.is_some() {
            return;
        }
        match VideoExportHandle::spawn(
            &in_path,
            out_path.clone(),
            (info.width, info.height),
            info.frame_count,
            &params,
            opts,
        ) {
            Ok(handle) => {
                let p_init = handle.progress.lock().unwrap().clone();
                self.export_progress = Some(p_init);
                self.export_handle = Some(handle);
                cx.notify();
            }
            Err(err) => {
                self.show_toast(err, 2800, cx);
                return;
            }
        }

        cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(100))
                    .await;
                let done = this.update(cx, |s, cx| {
                    let Some(ref handle) = s.export_handle else {
                        return true;
                    };
                    let snap = handle.progress.lock().unwrap().clone();
                    if snap.finished {
                        s.export_handle = None;
                        s.export_progress = None;
                        if snap.cancelled {
                            s.show_toast("Export cancelled".to_string(), 1800, cx);
                        } else if let Some(err) = snap.error {
                            s.show_toast(format!("Export failed: {err}"), 3000, cx);
                        } else {
                            s.show_toast(toast_label.clone(), 2400, cx);
                        }
                        cx.notify();
                        return true;
                    }
                    s.export_progress = Some(snap);
                    cx.notify();
                    false
                });
                if !matches!(done, Ok(false)) {
                    break;
                }
            }
        })
        .detach();
    }

    fn start_video_export(&mut self, cx: &mut Context<Self>) {
        let (Some(in_path), Some(info)) = (self.input_path.clone(), self.video_info.clone()) else {
            return;
        };
        if self.export_handle.is_some() {
            return;
        }
        let opts = self.export_opts;
        let ext = opts.format.ext();
        let default_name = in_path
            .file_stem()
            .and_then(|s| s.to_str())
            .map(|s| format!("{s}_ascii.{ext}"))
            .unwrap_or_else(|| format!("monoascii_wallpaper.{ext}"));
        let params = self.params.clone();
        self.close_overlay_and_inputs();
        cx.notify();

        cx.spawn(async move |this, cx| {
            let target = cx
                .background_executor()
                .spawn(async move {
                    rfd::FileDialog::new()
                        .set_file_name(&default_name)
                        .add_filter("Video", &[ext])
                        .save_file()
                })
                .await;
            let Some(out_path) = target else { return };
            let out_name = out_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("video")
                .to_string();
            let _ = this.update(cx, |s, cx| {
                s.launch_video_export(
                    in_path,
                    info,
                    out_path,
                    params,
                    opts,
                    format!("Exported {out_name}"),
                    cx,
                );
            });
        })
        .detach();
    }

    fn quick_save(&mut self, cx: &mut Context<Self>) {
        let Some(in_path) = self.input_path.clone() else {
            self.show_toast("Open an image or video first".to_string(), 1800, cx);
            return;
        };
        let slug = self.active_preset_slug();

        if let Some(info) = self.video_info.clone() {
            if self.export_handle.is_some() {
                return;
            }
            let opts = self.export_opts;
            let out_path = quick_save_path(&in_path, &slug, opts.format.ext());
            if let Some(parent) = out_path.parent()
                && let Err(e) = std::fs::create_dir_all(parent)
            {
                self.show_toast(format!("Quick Save failed: {e}"), 2600, cx);
                return;
            }
            let fname = out_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("video")
                .to_string();
            let params = self.params.clone();
            self.launch_video_export(
                in_path,
                info,
                out_path,
                params,
                opts,
                format!("Saved monoascii/{fname}"),
                cx,
            );
            return;
        }

        let Some(src) = self.source.clone() else {
            self.show_toast("Open an image before saving".to_string(), 1800, cx);
            return;
        };
        if self.exporting {
            return;
        }
        let out_path = quick_save_path(&in_path, &slug, "png");
        let params = self.params.clone();
        self.exporting = true;
        self.status_msg = Some("Quick saving...".to_string());
        cx.notify();

        let path_for_write = out_path.clone();
        cx.spawn(async move |this, cx| {
            let result = cx
                .background_executor()
                .spawn(async move {
                    if let Some(parent) = path_for_write.parent() {
                        std::fs::create_dir_all(parent)
                            .map_err(|e| format!("failed to create output dir: {e}"))?;
                    }
                    let (tw, th) = params.output.dimensions(src.width, src.height);
                    let cfg = params.to_ma_config(tw, th, false);
                    let rendered = ffi::render_memory(
                        &src.rgba,
                        src.width,
                        src.height,
                        cfg,
                        params.font_path.as_deref(),
                    )?;
                    let img_buf =
                        image::RgbaImage::from_raw(rendered.width, rendered.height, rendered.rgba)
                            .ok_or_else(|| "failed to build PNG buffer".to_string())?;
                    img_buf
                        .save_with_format(&path_for_write, image::ImageFormat::Png)
                        .map_err(|e| format!("failed to write PNG: {e}"))?;
                    Ok::<(), String>(())
                })
                .await;

            let _ = this.update(cx, |s, cx| {
                s.exporting = false;
                s.status_msg = None;
                match result {
                    Ok(()) => {
                        let fname = out_path
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or("output.png");
                        s.show_toast(format!("Saved monoascii/{fname}"), 2200, cx);
                    }
                    Err(err) => s.show_toast(format!("Quick Save failed: {err}"), 2800, cx),
                }
            });
        })
        .detach();
    }

    fn cancel_video_export(&mut self, cx: &mut Context<Self>) {
        if let Some(mut handle) = self.export_handle.take() {
            handle.cancel();
        }
        self.export_progress = None;
        self.show_toast("Export cancelled".to_string(), 1800, cx);
    }

    fn apply_preset_by_id(&mut self, id: &str, cx: &mut Context<Self>) {
        let keep_output = self.params.output;
        if let Some(b) = PresetId::from_store_id(id) {
            self.params.apply_preset(b);
            self.params.output = keep_output;
        } else if let Some(custom) = self.store.find_custom(id).cloned() {
            custom.params.apply_to(&mut self.params, &self.fonts);
            self.params.active_preset_id = Some(custom.id);
        } else {
            return;
        }
        self.close_overlay_and_inputs();
        self.submit_render(false);
        self.persist_store();
        cx.notify();
    }

    fn revert_active_preset(&mut self, cx: &mut Context<Self>) {
        let Some(id) = self.params.active_preset_id.clone() else {
            return;
        };
        self.apply_preset_by_id(&id, cx);
        self.set_status("Reverted to saved preset".to_string(), cx);
    }

    fn update_active_custom_preset(&mut self, cx: &mut Context<Self>) {
        let Some(id) = self.params.active_preset_id.clone() else {
            return;
        };
        if !self.store.update_custom_preset(&id, &self.params) {
            return;
        }
        self.saved_flash = true;
        self.persist_store();
        self.set_status("Updated preset".to_string(), cx);
        cx.spawn(async move |this, cx| {
            cx.background_executor()
                .timer(Duration::from_millis(1400))
                .await;
            let _ = this.update(cx, |s, cx| {
                s.saved_flash = false;
                cx.notify();
            });
        })
        .detach();
    }

    fn commit_save_preset(&mut self, cx: &mut Context<Self>) {
        let raw = self.save_name_input.text.trim().to_string();
        let display = if raw.is_empty() {
            "Custom Preset".to_string()
        } else {
            raw
        };
        let id = self
            .store
            .add_custom(&display, &self.params, self.save_pin_to_grid);
        self.params.active_preset_id = Some(id);
        self.close_overlay_and_inputs();
        self.persist_store();
        self.set_status(format!("Saved preset \"{display}\""), cx);
    }

    fn commit_rename_preset(&mut self, cx: &mut Context<Self>) {
        let Overlay::RenamePreset { id } = self.overlay.clone() else {
            return;
        };
        let name = self.rename_name_input.text.trim().to_string();
        if self.store.rename_custom_preset(&id, &name) {
            self.persist_store();
            self.set_status(format!("Renamed to \"{name}\""), cx);
        }
        self.close_overlay_and_inputs();
        cx.notify();
    }

    fn commit_slider_edit(&mut self, cx: &mut Context<Self>) {
        let FocusedInput::SliderEdit(id) = self.focused_input else {
            return;
        };
        let (min, max, _, _) = id.spec();
        if let Some(parsed) = parse_clamped_value(&self.slider_edit_input.text, min, max, id.is_int()) {
            self.set_slider_value(id, parsed);
            self.submit_render(false);
            self.persist_store();
        }
        self.focused_input = FocusedInput::None;
        cx.notify();
    }

    /// Deduplicated palette items: when search is empty, `PINNED` followed by `OTHER` (unpinned only).
    fn picker_items(&self) -> Vec<(Option<String>, PresetDisplay)> {
        let q = self.picker_search.text.trim();
        let (pinned, other) = self.store.partition_for_palette(q);
        let mut out: Vec<(Option<String>, PresetDisplay)> = Vec::new();
        for (i, d) in pinned.into_iter().enumerate() {
            out.push((if i == 0 { Some("PINNED".to_string()) } else { None }, d));
        }
        for (i, d) in other.into_iter().enumerate() {
            out.push((
                if i == 0 {
                    Some(if q.is_empty() { "OTHER" } else { "RESULTS" }.to_string())
                } else {
                    None
                },
                d,
            ));
        }
        out
    }

    fn filtered_fonts(&self) -> Vec<(usize, &FontOption)> {
        let q = self.font_search.text.trim().to_ascii_lowercase();
        self.fonts
            .iter()
            .enumerate()
            .filter(|(_, f)| {
                if q.is_empty() {
                    return true;
                }
                let hay = format!(
                    "{} {}",
                    f.label,
                    f.path.as_deref().unwrap_or("default regular")
                )
                .to_ascii_lowercase();
                q.split_whitespace().all(|t| hay.contains(t))
            })
            .collect()
    }

    fn set_status(&mut self, msg: String, cx: &mut Context<Self>) {
        self.status_gen = self.status_gen.wrapping_add(1);
        let token = self.status_gen;
        self.status_msg = Some(msg);
        cx.notify();
        cx.spawn(async move |this, cx| {
            cx.background_executor()
                .timer(Duration::from_secs(3))
                .await;
            let _ = this.update(cx, |s, cx| {
                if s.status_gen == token {
                    s.status_msg = None;
                    cx.notify();
                }
            });
        })
        .detach();
    }

    fn show_toast(&mut self, msg: String, duration_ms: u64, cx: &mut Context<Self>) {
        self.toast_gen = self.toast_gen.wrapping_add(1);
        let token = self.toast_gen;
        self.toast_msg = Some(msg);
        cx.notify();
        cx.spawn(async move |this, cx| {
            cx.background_executor()
                .timer(Duration::from_millis(duration_ms))
                .await;
            let _ = this.update(cx, |s, cx| {
                if s.toast_gen == token {
                    s.toast_msg = None;
                    cx.notify();
                }
            });
        })
        .detach();
    }

    fn import_presets_from_path(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        let json = match std::fs::read_to_string(&path) {
            Ok(s) => s,
            Err(e) => {
                self.show_toast(format!("Invalid preset file: {e}"), 2400, cx);
                return;
            }
        };
        match self.store.import_presets_json(&json, &self.fonts) {
            Ok(summary) => {
                let toast = format_import_toast(&summary);
                if !summary.imported_ids.is_empty() {
                    if summary.imported_ids.len() == 1 {
                        let new_id = summary.imported_ids[0].clone();
                        self.apply_preset_by_id(&new_id, cx);
                    } else {
                        self.persist_store();
                        cx.notify();
                    }
                }
                self.show_toast(toast, 2200, cx);
            }
            Err(reason) => {
                self.show_toast(format!("Invalid preset file: {reason}"), 2600, cx);
            }
        }
    }

    fn import_presets_dialog(&mut self, cx: &mut Context<Self>) {
        cx.spawn(async move |this, cx| {
            let picked = cx
                .background_executor()
                .spawn(async move {
                    rfd::FileDialog::new()
                        .add_filter("Preset JSON", &["json"])
                        .pick_file()
                })
                .await;
            if let Some(path) = picked {
                let _ = this.update(cx, |s, cx| s.import_presets_from_path(path, cx));
            }
        })
        .detach();
    }

    fn export_single_preset_dialog(&mut self, id: String, cx: &mut Context<Self>) {
        let Some(disp) = self.store.resolve_display(&id) else {
            self.show_toast("Preset not found".to_string(), 2000, cx);
            return;
        };
        let json = match self.store.export_single_preset_json(&id) {
            Ok(j) => j,
            Err(e) => {
                self.show_toast(format!("Export failed: {e}"), 2200, cx);
                return;
            }
        };
        let default_name = slug_filename(&disp.title);
        cx.spawn(async move |this, cx| {
            let target = cx
                .background_executor()
                .spawn(async move {
                    rfd::FileDialog::new()
                        .set_file_name(&default_name)
                        .add_filter("Preset JSON", &["json"])
                        .save_file()
                })
                .await;
            let Some(out_path) = target else { return };
            let write_path = out_path.clone();
            let res = cx
                .background_executor()
                .spawn(async move { std::fs::write(&write_path, json) })
                .await;
            let _ = this.update(cx, |s, cx| match res {
                Ok(()) => {
                    let fname = out_path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("preset.monoascii.json");
                    s.show_toast(format!("Exported {fname}"), 2000, cx);
                }
                Err(e) => s.show_toast(format!("Export failed: {e}"), 2400, cx),
            });
        })
        .detach();
    }

    fn export_custom_presets_dialog(&mut self, cx: &mut Context<Self>) {
        let json = match self.store.export_custom_presets_json() {
            Ok(j) => j,
            Err(e) => {
                self.show_toast(e, 2000, cx);
                return;
            }
        };
        let count = self.store.custom_presets.len();
        cx.spawn(async move |this, cx| {
            let target = cx
                .background_executor()
                .spawn(async move {
                    rfd::FileDialog::new()
                        .set_file_name("monoascii-presets.json")
                        .add_filter("Preset JSON", &["json"])
                        .save_file()
                })
                .await;
            let Some(out_path) = target else { return };
            let write_path = out_path.clone();
            let res = cx
                .background_executor()
                .spawn(async move { std::fs::write(&write_path, json) })
                .await;
            let _ = this.update(cx, |s, cx| match res {
                Ok(()) => {
                    let fname = out_path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("monoascii-presets.json");
                    let noun = if count == 1 { "preset" } else { "presets" };
                    s.show_toast(format!("Exported {count} {noun} to {fname}"), 2200, cx);
                }
                Err(e) => s.show_toast(format!("Export failed: {e}"), 2400, cx),
            });
        })
        .detach();
    }

    fn load_image(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        self.stop_playback_silent();
        let display_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("image")
            .to_string();
        self.status_msg = Some(format!("Loading {display_name}..."));
        cx.notify();

        let path_for_bg = path.clone();
        cx.spawn(async move |this, cx| {
            let decoded = cx
                .background_executor()
                .spawn(async move { SourceImage::load_from_path(&path_for_bg) })
                .await;
            let _ = this.update(cx, |s, cx| match decoded {
                Ok(src) => {
                    if let Some(old_src) = s.source.replace(std::sync::Arc::new(src)) {
                        cx.drop_image(old_src.preview_image.clone(), None);
                    }
                    s.input_path = Some(path);
                    s.video_info = None;
                    s.video_current_secs = 0.0;
                    s.pan_offset = Point::default();
                    s.status_msg = None;
                    s.submit_render(false);
                    cx.notify();
                }
                Err(err) => s.set_status(err, cx),
            });
        })
        .detach();
    }

    fn open_file_dialog(&mut self, cx: &mut Context<Self>) {
        cx.spawn(async move |this, cx| {
            let picked = cx
                .background_executor()
                .spawn(async move {
                    rfd::FileDialog::new()
                        .add_filter(
                            "Images & Videos",
                            &[
                                "png", "jpg", "jpeg", "webp", "bmp", "mp4", "mkv", "webm", "mov",
                                "m4v", "avi", "gif",
                            ],
                        )
                        .add_filter("Images", &["png", "jpg", "jpeg", "webp", "bmp"])
                        .add_filter("Videos", &["mp4", "mkv", "webm", "mov", "m4v", "avi", "gif"])
                        .pick_file()
                })
                .await;
            if let Some(path) = picked {
                let _ = this.update(cx, |s, cx| s.open_media_path(path, cx));
            }
        })
        .detach();
    }

    fn open_image_dialog(&mut self, cx: &mut Context<Self>) {
        cx.spawn(async move |this, cx| {
            let picked = cx
                .background_executor()
                .spawn(async move {
                    rfd::FileDialog::new()
                        .add_filter("Images", &["png", "jpg", "jpeg", "webp", "bmp"])
                        .pick_file()
                })
                .await;
            if let Some(path) = picked {
                let _ = this.update(cx, |s, cx| s.open_media_path(path, cx));
            }
        })
        .detach();
    }

    fn open_video_dialog(&mut self, cx: &mut Context<Self>) {
        cx.spawn(async move |this, cx| {
            let picked = cx
                .background_executor()
                .spawn(async move {
                    rfd::FileDialog::new()
                        .add_filter("Videos", &["mp4", "mkv", "webm", "mov", "m4v", "avi", "gif"])
                        .pick_file()
                })
                .await;
            if let Some(path) = picked {
                let _ = this.update(cx, |s, cx| s.open_media_path(path, cx));
            }
        })
        .detach();
    }

    fn open_folder_dialog(&mut self, cx: &mut Context<Self>) {
        cx.spawn(async move |this, cx| {
            let picked = cx
                .background_executor()
                .spawn(async move { rfd::FileDialog::new().pick_folder() })
                .await;
            if let Some(dir) = picked {
                let _ = this.update(cx, |s, cx| s.open_folder_path(dir, cx));
            }
        })
        .detach();
    }

    fn export_png(&mut self, cx: &mut Context<Self>) {
        let Some(src) = self.source.clone() else {
            self.set_status("Open an image before exporting".to_string(), cx);
            return;
        };
        if self.exporting {
            return;
        }
        let default_name = self
            .input_path
            .as_ref()
            .and_then(|p| p.file_stem())
            .and_then(|s| s.to_str())
            .map(|s| format!("{s}_ascii.png"))
            .unwrap_or_else(|| "monoascii_wallpaper.png".to_string());
        let params = self.params.clone();
        self.exporting = true;
        self.status_msg = Some("Choosing export path...".to_string());
        cx.notify();

        cx.spawn(async move |this, cx| {
            let target_path = cx
                .background_executor()
                .spawn(async move {
                    rfd::FileDialog::new()
                        .set_file_name(&default_name)
                        .add_filter("PNG Image", &["png"])
                        .save_file()
                })
                .await;
            let Some(out_path) = target_path else {
                let _ = this.update(cx, |s, cx| {
                    s.exporting = false;
                    s.status_msg = None;
                    cx.notify();
                });
                return;
            };

            let _ = this.update(cx, |s, cx| {
                s.status_msg = Some("Rendering full-res PNG...".to_string());
                cx.notify();
            });

            let path_for_write = out_path.clone();
            let result = cx
                .background_executor()
                .spawn(async move {
                    let (tw, th) = params.output.dimensions(src.width, src.height);
                    let cfg = params.to_ma_config(tw, th, false);
                    let rendered = ffi::render_memory(
                        &src.rgba,
                        src.width,
                        src.height,
                        cfg,
                        params.font_path.as_deref(),
                    )?;
                    let img_buf =
                        image::RgbaImage::from_raw(rendered.width, rendered.height, rendered.rgba)
                            .ok_or_else(|| "failed to build PNG buffer".to_string())?;
                    img_buf
                        .save_with_format(&path_for_write, image::ImageFormat::Png)
                        .map_err(|e| format!("failed to write PNG: {e}"))?;
                    Ok::<(u32, u32), String>((rendered.width, rendered.height))
                })
                .await;

            let _ = this.update(cx, |s, cx| {
                s.exporting = false;
                match result {
                    Ok((w, h)) => {
                        let fname = out_path
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or("output.png");
                        s.set_status(format!("Saved {fname} ({w}×{h})"), cx);
                    }
                    Err(err) => s.set_status(format!("Export failed: {err}"), cx),
                }
            });
        })
        .detach();
    }

    fn copy_cli(&mut self, cx: &mut Context<Self>) {
        let cmd = if let (Some(in_path), Some(info)) =
            (self.input_path.as_deref(), self.video_info.as_ref())
        {
            format_video_cli_command(
                in_path,
                None,
                Some((info.width, info.height)),
                &self.params,
                self.export_opts,
            )
        } else {
            let src_dims = self.source.as_ref().map(|s| (s.width, s.height));
            format_cli_command(self.input_path.as_deref(), None, src_dims, &self.params)
        };
        cx.write_to_clipboard(ClipboardItem::new_string(cmd));
        self.copied_flash = true;
        self.set_status("Copied CLI command".to_string(), cx);
        cx.spawn(async move |this, cx| {
            cx.background_executor()
                .timer(Duration::from_millis(1600))
                .await;
            let _ = this.update(cx, |s, cx| {
                s.copied_flash = false;
                cx.notify();
            });
        })
        .detach();
    }

    fn submit_render(&mut self, preview: bool) {
        self.sync_live_params();
        if self.video_playing {
            return;
        }
        let Some(src) = self.source.clone() else {
            return;
        };
        self.render_gen = self.render_gen.wrapping_add(1);
        let fast = preview || self.video_info.is_some();
        self.worker.submit(RenderJob {
            generation: self.render_gen,
            source: src,
            params: self.params.clone(),
            preview,
            fast,
        });
    }

    fn schedule_full_settle(&mut self, cx: &mut Context<Self>) {
        self.settle_gen = self.settle_gen.wrapping_add(1);
        let token = self.settle_gen;
        cx.spawn(async move |this, cx| {
            cx.background_executor()
                .timer(Duration::from_millis(120))
                .await;
            let _ = this.update(cx, |s, cx| {
                if s.settle_gen == token && s.active_slider.is_none() {
                    s.submit_render(false);
                    s.persist_store();
                    cx.notify();
                }
            });
        })
        .detach();
    }

    fn set_slider_value(&mut self, id: SliderId, val: f32) {
        match id {
            SliderId::FontSize => self.params.font_size = val.round() as i32,
            SliderId::LineHeight => self.params.line_height = val,
            SliderId::Bloom => self.params.bloom = val,
            SliderId::ColorSat => self.params.color_sat = val,
            SliderId::Contrast => self.params.contrast = val,
            SliderId::Brightness => self.params.brightness = val,
            SliderId::Gamma => self.params.gamma = val,
            SliderId::EdgeFocus => self.params.edge_focus = val,
            SliderId::BlackFloor => self.params.black_floor = val,
        }
    }

    fn slider_value(&self, id: SliderId) -> f32 {
        match id {
            SliderId::FontSize => self.params.font_size as f32,
            SliderId::LineHeight => self.params.line_height,
            SliderId::Bloom => self.params.bloom,
            SliderId::ColorSat => self.params.color_sat,
            SliderId::Contrast => self.params.contrast,
            SliderId::Brightness => self.params.brightness,
            SliderId::Gamma => self.params.gamma,
            SliderId::EdgeFocus => self.params.edge_focus,
            SliderId::BlackFloor => self.params.black_floor,
        }
    }

    fn active_preset_baseline(&self) -> SavedParams {
        if let Some(ref id) = self.params.active_preset_id
            && let Some(saved) = self.store.preset_saved_params(id)
        {
            return saved;
        }
        SavedParams::from_builtin(PresetId::EditorialColor)
    }

    fn active_preset_title(&self) -> Option<String> {
        self.params
            .active_preset_id
            .as_deref()
            .and_then(|id| self.store.resolve_display(id))
            .map(|d| d.title)
    }

    fn reset_tooltip(&self, section: &str) -> SharedString {
        match self.active_preset_title() {
            Some(name) => format!("Reset {section} to {name}").into(),
            None => format!("Reset {section}").into(),
        }
    }

    fn section_color_dirty(&self) -> bool {
        section_color_dirty_vs(&self.params, &self.active_preset_baseline())
    }

    fn section_grid_dirty(&self) -> bool {
        section_grid_dirty_vs(&self.params, &self.active_preset_baseline())
    }

    fn section_tone_dirty(&self) -> bool {
        section_tone_dirty_vs(&self.params, &self.active_preset_baseline())
    }

    fn slider_mouse_down(&mut self, id: SliderId, ev: &MouseDownEvent, cx: &mut Context<Self>) {
        self.close_overlay_and_inputs();
        self.focused_slider = Some(id);
        let (min, max, step, _) = id.spec();
        if ev.click_count >= 2 {
            self.active_slider = None;
            let baseline_v = slider_value_from_saved(id, &self.active_preset_baseline());
            self.set_slider_value(id, baseline_v);
            self.submit_render(false);
            self.persist_store();
            cx.notify();
            return;
        }
        self.active_slider = Some(id);
        if let Some(ratio) = self.tracks.get(id).ratio_for_x(ev.position.x) {
            let v = snap_slider_value(ratio, min, max, step);
            self.set_slider_value(id, v);
            self.submit_render(true);
        }
        cx.notify();
    }

    fn slider_scroll(&mut self, id: SliderId, ev: &ScrollEvent, cx: &mut Context<Self>) {
        if self.shortcuts_blocked() {
            return;
        }
        cx.stop_propagation();
        let (is_pixels, axis_value) = match ev.delta {
            ScrollDelta::Pixels(d) => {
                let y: f32 = d.y.into();
                let x: f32 = d.x.into();
                let v = if ev.modifiers.shift && y.abs() < 1e-4 && x.abs() > 1e-4 {
                    x
                } else {
                    y
                };
                (true, v)
            }
            ScrollDelta::Lines(d) => {
                let v = if ev.modifiers.shift && d.y.abs() < 1e-4 && d.x.abs() > 1e-4 {
                    d.x
                } else {
                    d.y
                };
                (false, v)
            }
        };
        if self.scroll_slider != Some(id) {
            self.scroll_slider = Some(id);
            self.scroll_accum_px = 0.0;
        }
        let steps = accumulate_scroll_steps(&mut self.scroll_accum_px, is_pixels, axis_value);
        if steps == 0 {
            return;
        }
        let (min, max, _, _) = id.spec();
        let (nstep, sstep) = id.arrow_steps();
        let cur = self.slider_value(id);
        let dir = steps.signum() as f32;
        let mut next = cur;
        for _ in 0..steps.abs() {
            next = step_slider_value(next, dir, min, max, id.is_int(), nstep, sstep, ev.modifiers.shift);
        }
        if (next - cur).abs() > 1e-4 {
            self.focused_slider = Some(id);
            self.set_slider_value(id, next);
            self.submit_render(true);
            self.schedule_full_settle(cx);
            cx.notify();
        }
    }

    fn start_slider_edit(&mut self, id: SliderId, cx: &mut Context<Self>) {
        self.overlay = Overlay::None;
        self.active_slider = None;
        self.focused_slider = Some(id);
        self.focused_input = FocusedInput::SliderEdit(id);
        self.slider_edit_input
            .set(&id.raw_edit_string(self.slider_value(id)), true);
        self.compare_held = false;
        cx.notify();
    }

    fn handle_mouse_move(&mut self, ev: &MouseMoveEvent, cx: &mut Context<Self>) {
        if self.video_scrubbing
            && let Some(ref info) = self.video_info
            && let Some(ratio) = self.video_track.ratio_for_x(ev.position.x)
        {
            let target_t = (ratio as f64) * info.duration_secs.max(0.0);
            self.video_current_secs = target_t;
            self.request_video_seek(target_t, true);
            cx.notify();
            return;
        }
        if let Some(id) = self.active_slider {
            if let Some(ratio) = self.tracks.get(id).ratio_for_x(ev.position.x) {
                let (min, max, step, _) = id.spec();
                let v = snap_slider_value(ratio, min, max, step);
                if (v - self.slider_value(id)).abs() > 1e-4 {
                    self.set_slider_value(id, v);
                    self.submit_render(true);
                    cx.notify();
                }
            }
            return;
        }
        if let Some((start_cursor, start_pan)) = self.pan_drag_origin {
            let dx = ev.position.x - start_cursor.x;
            let dy = ev.position.y - start_cursor.y;
            self.pan_offset = Point::new(start_pan.x + dx, start_pan.y + dy);
            cx.notify();
        }
    }

    fn handle_mouse_up(&mut self, _ev: &MouseUpEvent, cx: &mut Context<Self>) {
        if self.video_scrubbing {
            self.video_scrubbing = false;
            self.request_video_seek(self.video_current_secs, false);
            cx.notify();
        }
        if self.active_slider.take().is_some() {
            self.schedule_full_settle(cx);
            cx.notify();
        }
        if self.pan_drag_origin.take().is_some() {
            cx.notify();
        }
    }

    fn handle_key_down(&mut self, ev: &KeyDownEvent, cx: &mut Context<Self>) {
        let key = ev.keystroke.key.as_str();
        let ctrl = ev.keystroke.modifiers.control;

        // Global UI zoom shortcuts
        if ctrl && (key == "=" || key == "+") {
            self.set_ui_scale(step_ui_scale(self.ui_scale, 1.0), cx);
            return;
        }
        if ctrl && key == "-" {
            self.set_ui_scale(step_ui_scale(self.ui_scale, -1.0), cx);
            return;
        }
        if ctrl && key == "0" {
            self.set_ui_scale(UI_SCALE_DEFAULT, cx);
            return;
        }

        // Context-aware Ctrl+K: focus Left search when Left panel open & not Zen;
        // otherwise open centered floating Quick Look Palette.
        if ctrl && key == "k" {
            match resolve_ctrl_k_action(self.left_panel_open, self.zen_mode) {
                CtrlKAction::FocusLeftSearch => {
                    self.overlay = Overlay::None;
                    self.focused_input = FocusedInput::LookSearch;
                    self.compare_held = false;
                }
                CtrlKAction::OpenPalette => {
                    if self.overlay == Overlay::LookPicker {
                        self.close_overlay_and_inputs();
                    } else {
                        self.open_look_picker(cx);
                    }
                }
            }
            cx.notify();
            return;
        }
        if ctrl && key == "o" {
            self.close_overlay_and_inputs();
            if ev.keystroke.modifiers.shift {
                self.open_folder_dialog(cx);
            } else {
                self.open_file_dialog(cx);
            }
            cx.notify();
            return;
        }
        if ctrl && key == "s" && !self.shortcuts_blocked() {
            if ev.keystroke.modifiers.shift {
                if self.video_info.is_some() {
                    self.open_export_video_modal(cx);
                } else {
                    self.export_png(cx);
                }
            } else {
                self.quick_save(cx);
            }
            return;
        }
        if ctrl && (key == "b" || key == "[") {
            self.zen_mode = false;
            self.left_panel_open = !self.left_panel_open;
            self.persist_store();
            cx.notify();
            return;
        }
        if ctrl && key == "]" {
            self.zen_mode = false;
            self.right_panel_open = !self.right_panel_open;
            self.persist_store();
            cx.notify();
            return;
        }
        if ctrl && key == "\\" {
            self.zen_mode = !self.zen_mode;
            self.close_overlay_and_inputs();
            cx.notify();
            return;
        }

        if key == "escape" && self.shortcuts_blocked() {
            self.close_overlay_and_inputs();
            cx.notify();
            return;
        }

        match self.focused_input {
            FocusedInput::SliderEdit(_) => {
                if key == "enter" {
                    self.commit_slider_edit(cx);
                } else if self.slider_edit_input.handle_key_event(ev) {
                    cx.notify();
                }
                return;
            }
            FocusedInput::SaveName => {
                if key == "enter" {
                    self.commit_save_preset(cx);
                } else if self.save_name_input.handle_key_event(ev) {
                    cx.notify();
                }
                return;
            }
            FocusedInput::RenameName => {
                if key == "enter" {
                    self.commit_rename_preset(cx);
                } else if self.rename_name_input.handle_key_event(ev) {
                    cx.notify();
                }
                return;
            }
            FocusedInput::LookSearch => {
                if key == "enter" {
                    self.focused_input = FocusedInput::None;
                    cx.notify();
                } else if self.look_search.handle_key_event(ev) {
                    cx.notify();
                }
                return;
            }
            FocusedInput::FolderSearch => {
                let query = self.folder_search.text.clone();
                let items: Vec<(usize, PathBuf)> = self
                    .folder
                    .filtered(&query)
                    .into_iter()
                    .map(|(i, e)| (i, e.path.clone()))
                    .collect();
                if key == "down" {
                    if !items.is_empty() {
                        self.folder_highlight = (self.folder_highlight + 1) % items.len();
                    }
                    cx.notify();
                } else if key == "up" {
                    if !items.is_empty() {
                        self.folder_highlight =
                            (self.folder_highlight + items.len() - 1) % items.len();
                    }
                    cx.notify();
                } else if key == "enter" {
                    if let Some((real_idx, path)) = items.get(self.folder_highlight).cloned() {
                        self.folder.current = real_idx;
                        self.close_overlay_and_inputs();
                        self.open_media_file_only(path, cx);
                        cx.notify();
                    }
                } else if self.folder_search.handle_key_event(ev) {
                    self.folder_highlight = 0;
                    cx.notify();
                }
                return;
            }
            FocusedInput::PickerSearch => {
                let items = self.picker_items();
                if key == "down" {
                    if !items.is_empty() {
                        self.picker_highlight = (self.picker_highlight + 1) % items.len();
                    }
                    cx.notify();
                } else if key == "up" {
                    if !items.is_empty() {
                        self.picker_highlight =
                            (self.picker_highlight + items.len() - 1) % items.len();
                    }
                    cx.notify();
                } else if key == "enter" {
                    if let Some((_, disp)) = items.get(self.picker_highlight) {
                        let id = disp.id.clone();
                        self.apply_preset_by_id(&id, cx);
                    } else {
                        self.close_overlay_and_inputs();
                        cx.notify();
                    }
                } else if self.picker_search.handle_key_event(ev) {
                    self.picker_highlight = 0;
                    cx.notify();
                }
                return;
            }
            FocusedInput::FontSearch => {
                let items = self.filtered_fonts();
                if key == "down" {
                    if !items.is_empty() {
                        self.font_highlight = (self.font_highlight + 1) % items.len();
                    }
                    cx.notify();
                } else if key == "up" {
                    if !items.is_empty() {
                        self.font_highlight =
                            (self.font_highlight + items.len() - 1) % items.len();
                    }
                    cx.notify();
                } else if key == "enter" {
                    if let Some(&(real_idx, fopt)) = items.get(self.font_highlight) {
                        let fp = fopt.path.clone();
                        self.params.font_index = real_idx;
                        self.params.font_path = fp;
                        self.close_overlay_and_inputs();
                        self.submit_render(false);
                        self.persist_store();
                        cx.notify();
                    }
                } else if self.font_search.handle_key_event(ev) {
                    self.font_highlight = 0;
                    cx.notify();
                }
                return;
            }
            FocusedInput::None => {}
        }

        if self.overlay != Overlay::None {
            if self.overlay == Overlay::ExportVideo && key == "enter" {
                self.start_video_export(cx);
            }
            return;
        }

        if key == "tab" {
            let list = self.visible_sliders();
            if !list.is_empty() {
                let next_idx = match self
                    .focused_slider
                    .and_then(|f| list.iter().position(|&s| s == f))
                {
                    Some(i) if ev.keystroke.modifiers.shift => (i + list.len() - 1) % list.len(),
                    Some(i) => (i + 1) % list.len(),
                    None if ev.keystroke.modifiers.shift => list.len() - 1,
                    None => 0,
                };
                self.focused_slider = Some(list[next_idx]);
                cx.notify();
            }
            return;
        }

        if let Some(id) = self.focused_slider {
            let (min, max, _, _) = id.spec();
            let (nstep, sstep) = id.arrow_steps();
            let cur = self.slider_value(id);
            match key {
                "left" | "right" => {
                    let dir = if key == "right" { 1.0 } else { -1.0 };
                    let next = step_slider_value(
                        cur,
                        dir,
                        min,
                        max,
                        id.is_int(),
                        nstep,
                        sstep,
                        ev.keystroke.modifiers.shift,
                    );
                    if (next - cur).abs() > 1e-4 {
                        self.set_slider_value(id, next);
                        self.submit_render(true);
                        self.schedule_full_settle(cx);
                        cx.notify();
                    }
                    return;
                }
                "home" => {
                    self.set_slider_value(id, min);
                    self.submit_render(false);
                    self.persist_store();
                    cx.notify();
                    return;
                }
                "end" => {
                    self.set_slider_value(id, max);
                    self.submit_render(false);
                    self.persist_store();
                    cx.notify();
                    return;
                }
                "backspace" | "delete" => {
                    let baseline_v = slider_value_from_saved(id, &self.active_preset_baseline());
                    self.set_slider_value(id, baseline_v);
                    self.submit_render(false);
                    self.persist_store();
                    cx.notify();
                    return;
                }
                "escape" => {
                    self.focused_slider = None;
                    cx.notify();
                    return;
                }
                _ => {}
            }
        }

        let has_mod = ctrl || ev.keystroke.modifiers.alt || ev.keystroke.modifiers.platform;
        match resolve_bare_key_action(key, self.video_info.is_some(), self.shortcuts_blocked(), has_mod) {
            BareKeyAction::CompareHold => {
                if !self.compare_held {
                    self.compare_held = true;
                    self.compare_active.store(true, Ordering::Release);
                    cx.notify();
                }
            }
            BareKeyAction::TogglePlay => {
                self.toggle_video_playback(cx);
            }
            BareKeyAction::PrevFile => {
                if self.folder.len() > 1 {
                    self.step_folder_file(-1, cx);
                }
            }
            BareKeyAction::NextFile => {
                if self.folder.len() > 1 {
                    self.step_folder_file(1, cx);
                }
            }
            BareKeyAction::None => {}
        }
    }

    fn handle_key_up(&mut self, ev: &KeyUpEvent, cx: &mut Context<Self>) {
        if ev.keystroke.key == "c" && self.compare_held {
            self.compare_held = false;
            self.compare_active
                .store(self.compare_toggle, Ordering::Release);
            cx.notify();
        }
    }

    fn render_top_bar(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let filename = self
            .input_path
            .as_ref()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .unwrap_or("No media loaded")
            .to_string();

        let mut telemetry = if let Some(ref info) = self.video_info {
            let fps_s = if (info.fps - info.fps.round()).abs() < 0.05 {
                format!("{:.0}fps", info.fps)
            } else {
                format!("{:.2}fps", info.fps)
            };
            if self.cols > 0 {
                format!(
                    "{}×{}  ·  {}  ·  {:.1}s  ·  {}×{}  ·  {:.0}ms",
                    info.width,
                    info.height,
                    fps_s,
                    info.duration_secs,
                    self.cols,
                    self.rows,
                    self.render_ms
                )
            } else {
                format!("{}×{}  ·  {}  ·  {:.1}s", info.width, info.height, fps_s, info.duration_secs)
            }
        } else if self.source.is_some() && self.cols > 0 {
            format!(
                "{}×{}  ·  {}×{}  ·  {:.0}ms",
                self.cols, self.rows, self.out_w, self.out_h, self.render_ms
            )
        } else {
            String::new()
        };
        if self.used_gpu && !telemetry.is_empty() {
            telemetry.push_str("  ·  GPU");
        }

        let comparing = self.compare_toggle || self.compare_held;

        div()
            .h(rems(2.6))
            .w_full()
            .flex_shrink_0()
            .bg(rgb(0x111114))
            .border_b_1()
            .border_color(rgb(0x1f1f23))
            .px(rems(0.65))
            .flex()
            .items_center()
            .justify_between()
            .gap(rems(0.65))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(rems(0.45))
                    .min_w_0()
                    .child(icon_button(
                        "toggle-presets-panel-btn",
                        "icons/panel-left.svg",
                        "Toggle Presets Panel · Ctrl+[",
                        self.left_panel_open,
                        cx.listener(|this, _ev, _win, cx| {
                            cx.stop_propagation();
                            this.left_panel_open = !this.left_panel_open;
                            this.persist_store();
                            cx.notify();
                        }),
                    ))
                    .when(!self.left_panel_open, |el| {
                        let is_modified = self.store.is_modified(&self.params);
                        let active_name = self
                            .params
                            .active_preset_id
                            .as_deref()
                            .and_then(|id| self.store.resolve_display(id))
                            .map(|d| d.title)
                            .unwrap_or_else(|| "Custom".to_string());
                        let label = if is_modified {
                            format!("{active_name} *")
                        } else {
                            active_name
                        };
                        el.child(
                            div()
                                .id("topbar-active-preset-pill")
                                .h(rems(1.8))
                                .px(rems(0.5))
                                .max_w(rems(11.0))
                                .rounded(px(4.0))
                                .bg(rgb(0x18181c))
                                .border_1()
                                .border_color(if self.overlay == Overlay::LookPicker {
                                    rgb(0x71717a)
                                } else {
                                    rgb(0x27272a)
                                })
                                .flex()
                                .items_center()
                                .gap(rems(0.3))
                                .cursor_pointer()
                                .hover(|h| h.border_color(rgb(0x3f3f46)).bg(rgb(0x1d1d24)))
                                .tooltip(make_tooltip("Quick Preset Palette · Ctrl+K"))
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(|this, _ev, _win, cx| {
                                        cx.stop_propagation();
                                        if this.overlay == Overlay::LookPicker {
                                            this.close_overlay_and_inputs();
                                        } else {
                                            this.open_look_picker(cx);
                                        }
                                        cx.notify();
                                    }),
                                )
                                .child(
                                    div()
                                        .text_size(rems(0.74))
                                        .text_color(rgb(0xe4e4e7))
                                        .truncate()
                                        .child(label),
                                )
                                .child(icon("icons/chevron-down.svg", 0.72, rgb(0x71717a))),
                        )
                    })
                    .child(
                        div()
                            .id("open-image-btn")
                            .h(rems(1.8))
                            .px(rems(0.6))
                            .rounded(px(4.0))
                            .bg(rgb(0x1a1a1f))
                            .border_1()
                            .border_color(rgb(0x2a2a32))
                            .flex()
                            .items_center()
                            .gap(rems(0.35))
                            .text_size(rems(0.76))
                            .text_color(rgb(0xf4f4f5))
                            .cursor_pointer()
                            .hover(|h| h.bg(rgb(0x25252c)).border_color(rgb(0x3a3a44)))
                            .tooltip(make_tooltip("Open Image, Video, or Folder"))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _ev, _win, cx| {
                                    cx.stop_propagation();
                                    if this.overlay == Overlay::OpenMenu {
                                        this.close_overlay_and_inputs();
                                    } else {
                                        this.overlay = Overlay::OpenMenu;
                                        this.focused_input = FocusedInput::None;
                                        this.compare_held = false;
                                    }
                                    cx.notify();
                                }),
                            )
                            .child(icon("icons/folder-open.svg", 0.88, rgb(0xe4e4e7)))
                            .child("Open")
                            .child(icon("icons/chevron-down.svg", 0.68, rgb(0x71717a))),
                    )
                    .child({
                        let qs_disabled =
                            self.input_path.is_none() || self.exporting || self.export_handle.is_some();
                        div()
                            .id("quick-save-top-btn")
                            .w(rems(1.8))
                            .h(rems(1.8))
                            .flex_shrink_0()
                            .rounded(px(4.0))
                            .bg(rgb(0x16161a))
                            .border_1()
                            .border_color(rgb(0x25252c))
                            .flex()
                            .items_center()
                            .justify_center()
                            .when(qs_disabled, |d| d.opacity(0.4))
                            .when(!qs_disabled, |d| {
                                d.cursor_pointer()
                                    .hover(|h| h.bg(rgb(0x22222a)).border_color(rgb(0x3a3a44)))
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _ev, _win, cx| {
                                            cx.stop_propagation();
                                            this.quick_save(cx);
                                        }),
                                    )
                            })
                            .tooltip(make_tooltip("Quick Save Copy · Ctrl+S"))
                            .child(icon("icons/save.svg", 0.84, rgb(0xd4d4d8)))
                    })
                    .child(
                        div()
                            .text_size(rems(0.78))
                            .text_color(rgb(0xd4d4d8))
                            .truncate()
                            .child(filename),
                    )
                    .when(self.folder.len() > 1, |el| {
                        let count_label = format!(
                            "{} / {}",
                            self.folder.current + 1,
                            self.folder.len()
                        );
                        el.child(
                            div()
                                .flex()
                                .items_center()
                                .flex_shrink_0()
                                .gap(px(2.0))
                                .child(icon_button(
                                    "folder-prev-btn",
                                    "icons/chevron-left.svg",
                                    "Previous File · [",
                                    false,
                                    cx.listener(|this, _ev, _win, cx| {
                                        cx.stop_propagation();
                                        this.step_folder_file(-1, cx);
                                    }),
                                ))
                                .child(
                                    div()
                                        .id("folder-browser-pill")
                                        .h(rems(1.55))
                                        .px(rems(0.4))
                                        .rounded(px(4.0))
                                        .bg(rgb(0x18181c))
                                        .border_1()
                                        .border_color(if self.overlay == Overlay::FolderBrowser {
                                            rgb(0x71717a)
                                        } else {
                                            rgb(0x25252c)
                                        })
                                        .flex()
                                        .items_center()
                                        .gap(rems(0.2))
                                        .text_size(rems(0.68))
                                        .font_family("monospace")
                                        .text_color(rgb(0xd4d4d8))
                                        .cursor_pointer()
                                        .hover(|h| h.border_color(rgb(0x3f3f46)).bg(rgb(0x202028)))
                                        .tooltip(make_tooltip("Browse Folder"))
                                        .on_mouse_down(
                                            MouseButton::Left,
                                            cx.listener(|this, _ev, _win, cx| {
                                                cx.stop_propagation();
                                                if this.overlay == Overlay::FolderBrowser {
                                                    this.close_overlay_and_inputs();
                                                    cx.notify();
                                                } else {
                                                    this.open_folder_browser(cx);
                                                }
                                            }),
                                        )
                                        .child(count_label)
                                        .child(icon("icons/chevron-down.svg", 0.62, rgb(0x71717a))),
                                )
                                .child(icon_button(
                                    "folder-next-btn",
                                    "icons/chevron-right.svg",
                                    "Next File · ]",
                                    false,
                                    cx.listener(|this, _ev, _win, cx| {
                                        cx.stop_propagation();
                                        this.step_folder_file(1, cx);
                                    }),
                                )),
                        )
                    })
                    .when(!telemetry.is_empty(), |el| {
                        el.child(
                            div()
                                .px(rems(0.45))
                                .py(rems(0.14))
                                .rounded(px(4.0))
                                .bg(rgb(0x18181c))
                                .border_1()
                                .border_color(rgb(0x222227))
                                .text_size(rems(0.70))
                                .font_family("monospace")
                                .text_color(rgb(0x9ca3af))
                                .child(telemetry),
                        )
                    })
                    .when(self.is_preview, |el| {
                        el.child(
                            div()
                                .px(rems(0.38))
                                .py(rems(0.12))
                                .rounded(px(4.0))
                                .bg(rgb(0x27272e))
                                .text_size(rems(0.65))
                                .text_color(rgb(0xe4e4e7))
                                .child("preview"),
                        )
                    }),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(rems(0.4))
                    .flex_shrink_0()
                    .child(
                        div()
                            .flex()
                            .p(px(2.0))
                            .h(rems(1.8))
                            .items_center()
                            .rounded(px(4.0))
                            .bg(rgb(0x16161a))
                            .border_1()
                            .border_color(rgb(0x222227))
                            .child(
                                div()
                                    .px(rems(0.55))
                                    .h_full()
                                    .flex()
                                    .items_center()
                                    .rounded(px(3.0))
                                    .text_size(rems(0.74))
                                    .cursor_pointer()
                                    .when(!self.zoom_one_to_one, |el| {
                                        el.bg(rgb(0x2b2b33)).text_color(rgb(0xffffff))
                                    })
                                    .when(self.zoom_one_to_one, |el| {
                                        el.text_color(rgb(0x8e8e98))
                                            .hover(|h| h.text_color(rgb(0xd4d4d8)))
                                    })
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _ev, _win, cx| {
                                            cx.stop_propagation();
                                            this.zoom_one_to_one = false;
                                            this.pan_offset = Point::default();
                                            cx.notify();
                                        }),
                                    )
                                    .child("Fit"),
                            )
                            .child(
                                div()
                                    .px(rems(0.55))
                                    .h_full()
                                    .flex()
                                    .items_center()
                                    .rounded(px(3.0))
                                    .text_size(rems(0.74))
                                    .cursor_pointer()
                                    .when(self.zoom_one_to_one, |el| {
                                        el.bg(rgb(0x2b2b33)).text_color(rgb(0xffffff))
                                    })
                                    .when(!self.zoom_one_to_one, |el| {
                                        el.text_color(rgb(0x8e8e98))
                                            .hover(|h| h.text_color(rgb(0xd4d4d8)))
                                    })
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _ev, _win, cx| {
                                            cx.stop_propagation();
                                            this.zoom_one_to_one = true;
                                            cx.notify();
                                        }),
                                    )
                                    .child("1:1"),
                            ),
                    )
                    .child(icon_button(
                        "compare-btn",
                        "icons/eye.svg",
                        "Compare Original · Hold C",
                        comparing,
                        cx.listener(|this, _ev, _win, cx| {
                            cx.stop_propagation();
                            this.compare_toggle = !this.compare_toggle;
                            this.compare_active
                                .store(this.compare_toggle || this.compare_held, Ordering::Release);
                            cx.notify();
                        }),
                    ))
                    .child(icon_button(
                        "zen-btn",
                        "icons/maximize.svg",
                        "Zen Mode · Ctrl+\\",
                        false,
                        cx.listener(|this, _ev, _win, cx| {
                            cx.stop_propagation();
                            this.zen_mode = true;
                            this.close_overlay_and_inputs();
                            cx.notify();
                        }),
                    ))
                    .child(div().w(px(1.0)).h(rems(1.1)).bg(rgb(0x27272a)).mx(rems(0.08)))
                    .child(icon_button(
                        "toggle-right-panel-btn",
                        "icons/panel-right.svg",
                        "Toggle Color & Export Panel · Ctrl+]",
                        self.right_panel_open,
                        cx.listener(|this, _ev, _win, cx| {
                            cx.stop_propagation();
                            this.right_panel_open = !this.right_panel_open;
                            this.persist_store();
                            cx.notify();
                        }),
                    )),
            )
    }

    fn render_canvas(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let show_original = self.compare_toggle || self.compare_held;
        let active_img = if show_original {
            if self.video_playing {
                self.playback_source_preview
                    .clone()
                    .or_else(|| self.source.as_ref().map(|s| s.preview_image.clone()))
            } else {
                self.source.as_ref().map(|s| s.preview_image.clone())
            }
        } else {
            self.rendered.clone()
        };
        let show_transport = self.video_info.is_some() && !self.zen_mode;
        let transport_el = if show_transport
            && let Some(ref info) = self.video_info
        {
            let entity = cx.entity().clone();
            let ent_play = entity.clone();
            let ent_scrub = entity.clone();
            Some(render_transport_bar(
                TransportProps {
                    playing: self.video_playing,
                    current_secs: self.video_current_secs,
                    duration_secs: info.duration_secs,
                    scrubbing: self.video_scrubbing,
                    track: self.video_track.clone(),
                },
                TransportCallbacks {
                    on_toggle_play: Box::new(move |_win, cx| {
                        ent_play.update(cx, |s, cx| s.toggle_video_playback(cx));
                    }),
                    on_scrub_down: Box::new(move |ev, _win, cx| {
                        ent_scrub.update(cx, |s, cx| {
                            s.close_overlay_and_inputs();
                            if s.video_playing {
                                s.stop_playback_silent();
                            }
                            s.video_scrubbing = true;
                            if let Some(ref vinfo) = s.video_info
                                && let Some(ratio) = s.video_track.ratio_for_x(ev.position.x)
                            {
                                let t = (ratio as f64) * vinfo.duration_secs.max(0.0);
                                s.video_current_secs = t;
                                s.request_video_seek(t, true);
                            }
                            cx.notify();
                        });
                    }),
                },
            ))
        } else {
            None
        };

        div()
            .flex_1()
            .h_full()
            .min_w_0()
            .bg(rgb(0x09090b))
            .flex()
            .flex_col()
            .child(
                div()
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .relative()
                    .overflow_hidden()
                    .bg(rgb(0x09090b))
                    .flex()
                    .items_center()
                    .justify_center()
                    .when(self.drop_active, |el| {
                        el.border_2().border_color(rgb(0xe4e4e7))
                    })
                    .when(self.zoom_one_to_one, |el| {
                        el.cursor_grab().on_mouse_down(
                            MouseButton::Left,
                            cx.listener(|this, ev: &MouseDownEvent, _win, _cx| {
                                this.pan_drag_origin = Some((ev.position, this.pan_offset));
                            }),
                        )
                    })
                    .child(match active_img {
                        Some(image_arc) => {
                            if self.zoom_one_to_one {
                                let sz = image_arc.size(0);
                                let iw = sz.width.0 as f32;
                                let ih = sz.height.0 as f32;
                                div()
                                    .relative()
                                    .left(self.pan_offset.x)
                                    .top(self.pan_offset.y)
                                    .flex_shrink_0()
                                    .child(img(image_arc).w(px(iw)).h(px(ih)))
                            } else {
                                div()
                                    .size_full()
                                    .p(rems(0.85))
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .child(img(image_arc).size_full().object_fit(ObjectFit::Contain))
                            }
                        }
                        None => div()
                            .flex()
                            .flex_col()
                            .items_center()
                            .gap(rems(0.45))
                            .child(
                                div()
                                    .text_size(rems(0.95))
                                    .text_color(rgb(0xe4e4e7))
                                    .child("MonoASCII Studio"),
                            )
                            .child(
                                div()
                                    .text_size(rems(0.76))
                                    .text_color(rgb(0x71717a))
                                    .child("Open an image or video, drop one here, or pass a path via CLI"),
                            ),
                    })
                    .when(show_original && (self.source.is_some() || self.playback_source_preview.is_some()), |el| {
                        el.child(
                            div()
                                .absolute()
                                .top(rems(0.75))
                                .left(rems(0.75))
                                .px(rems(0.5))
                                .py(rems(0.2))
                                .rounded(px(4.0))
                                .bg(rgb(0x111114))
                                .border_1()
                                .border_color(rgb(0x3f3f49))
                                .text_size(rems(0.66))
                                .text_color(rgb(0xf4f4f5))
                                .child("SOURCE ORIGINAL"),
                        )
                    })
                    .when(self.zen_mode, |el| {
                        el.child(
                            div()
                                .id("exit-zen-pill")
                                .absolute()
                                .top(rems(0.75))
                                .right(rems(0.75))
                                .px(rems(0.55))
                                .py(rems(0.28))
                                .rounded(px(999.0))
                                .bg(rgba(0x141416cc))
                                .border_1()
                                .border_color(rgba(0x3f3f46aa))
                                .flex()
                                .items_center()
                                .gap(rems(0.3))
                                .text_size(rems(0.68))
                                .text_color(rgb(0xa1a1aa))
                                .opacity(0.65)
                                .cursor_pointer()
                                .hover(|h| h.opacity(1.0).text_color(rgb(0xffffff)).bg(rgb(0x1a1a1f)))
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(|this, _ev, _win, cx| {
                                        cx.stop_propagation();
                                        this.zen_mode = false;
                                        cx.notify();
                                    }),
                                )
                                .child(icon("icons/minimize.svg", 0.78, rgb(0xd4d4d8)))
                                .child("Exit Zen · Ctrl+\\"),
                        )
                    })
                    .when(self.toast_msg.is_some() || self.zoom_badge.is_some(), |el| {
                        let text = self
                            .toast_msg
                            .clone()
                            .or_else(|| self.zoom_badge.clone())
                            .unwrap_or_default();
                        el.child(
                            div()
                                .absolute()
                                .bottom(rems(0.85))
                                .left_0()
                                .right_0()
                                .flex()
                                .justify_center()
                                .child(
                                    div()
                                        .px(rems(0.7))
                                        .py(rems(0.28))
                                        .rounded(px(999.0))
                                        .bg(rgba(0x141416eb))
                                        .border_1()
                                        .border_color(rgb(0x3f3f46))
                                        .shadow_md()
                                        .text_size(rems(0.70))
                                        .font_family("monospace")
                                        .text_color(rgb(0xf4f4f5))
                                        .child(text),
                                ),
                        )
                    }),
            )
            .when_some(transport_el, |el, bar| el.child(bar))
    }

    fn make_slider_el(
        &self,
        entity: &gpui::Entity<MonoasciiStudio>,
        id: SliderId,
        label: &'static str,
        value_text: String,
        disabled: bool,
        value: f32,
    ) -> impl IntoElement {
        let (min, max, _, _) = id.spec();
        let ent_down = entity.clone();
        let ent_val = entity.clone();
        let ent_scroll = entity.clone();
        let is_editing = self.focused_input == FocusedInput::SliderEdit(id);
        render_slider(
            SliderProps {
                label: label.into(),
                value_text: value_text.into(),
                value,
                min,
                max,
                disabled,
                active: self.active_slider == Some(id),
                focused: self.focused_slider == Some(id) && !is_editing,
                editing: is_editing,
                edit_state: if is_editing {
                    Some(&self.slider_edit_input)
                } else {
                    None
                },
                track: self.tracks.get(id).clone(),
            },
            move |ev, _win, cx| {
                ent_down.update(cx, |s, cx| s.slider_mouse_down(id, ev, cx));
            },
            move |_ev, _win, cx| {
                ent_val.update(cx, |s, cx| s.start_slider_edit(id, cx));
            },
            move |ev, _win, cx| {
                ent_scroll.update(cx, |s, cx| s.slider_scroll(id, ev, cx));
            },
        )
    }

    fn render_grid_type_section(&self, cx: &mut Context<Self>) -> gpui::AnyElement {
        let entity = cx.entity().clone();
        let grid_dirty = self.section_grid_dirty();
        let font_label = self
            .fonts
            .get(self.params.font_index)
            .map(|f| f.label.clone())
            .unwrap_or_else(|| "Default (Mono Regular)".to_string());

        div()
            .flex()
            .flex_col()
            .gap(rems(0.38))
            .child(section_header(
                "grid-reset",
                "GRID & TYPE",
                grid_dirty,
                self.reset_tooltip("Grid & Type"),
                {
                    let ent = entity.clone();
                    move |_win, cx| {
                        ent.update(cx, |s, cx| {
                            let b = s.active_preset_baseline();
                            apply_section_grid_reset(&mut s.params, &b, &s.fonts);
                            s.submit_render(false);
                            s.persist_store();
                            cx.notify();
                        });
                    }
                },
            ))
            .child(self.make_slider_el(
                &entity,
                SliderId::FontSize,
                "Grid Size",
                format!("{} px", self.params.font_size),
                false,
                self.params.font_size as f32,
            ))
            .child(self.make_slider_el(
                &entity,
                SliderId::LineHeight,
                "Line Height",
                format!("{:.2}", self.params.line_height),
                false,
                self.params.line_height,
            ))
            .child(render_segmented(
                "Charset",
                &[
                    (MaCharsetPreset::Standard, "Std"),
                    (MaCharsetPreset::Editorial, "Edt"),
                    (MaCharsetPreset::Minimal, "Min"),
                    (MaCharsetPreset::Blocks, "Blk"),
                    (MaCharsetPreset::Full, "Full"),
                ],
                self.params.charset,
                {
                    let ent = entity.clone();
                    move |cs, cx| {
                        ent.update(cx, |s, cx| {
                            s.close_overlay_and_inputs();
                            s.params.charset = cs;
                            s.submit_render(false);
                            s.persist_store();
                            cx.notify();
                        });
                    }
                },
            ))
            .child(render_segmented(
                "Render Mode",
                &[
                    (MaRenderMode::Auto, "Auto"),
                    (MaRenderMode::Hybrid, "Hyb"),
                    (MaRenderMode::Pure, "Pure"),
                    (MaRenderMode::Tonal, "Tone"),
                    (MaRenderMode::Edge, "Edge"),
                    (MaRenderMode::Ink, "Ink"),
                ],
                self.params.render_mode,
                {
                    let ent = entity.clone();
                    move |rm, cx| {
                        ent.update(cx, |s, cx| {
                            s.close_overlay_and_inputs();
                            s.params.render_mode = rm;
                            s.submit_render(false);
                            s.persist_store();
                            cx.notify();
                        });
                    }
                },
            ))
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(rems(0.22))
                    .child(
                        div()
                            .text_size(rems(0.74))
                            .text_color(rgb(0xa1a1aa))
                            .child("Font"),
                    )
                    .child(
                        div()
                            .id("font-picker-trigger")
                            .w_full()
                            .h(rems(1.75))
                            .px(rems(0.48))
                            .rounded(px(4.0))
                            .bg(rgb(0x16161a))
                            .border_1()
                            .border_color(if self.overlay == Overlay::FontPicker {
                                rgb(0x71717a)
                            } else {
                                rgb(0x222227)
                            })
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(rems(0.35))
                            .cursor_pointer()
                            .hover(|h| h.border_color(rgb(0x3f3f46)))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _ev, _win, cx| {
                                    cx.stop_propagation();
                                    if this.overlay == Overlay::FontPicker {
                                        this.close_overlay_and_inputs();
                                    } else {
                                        this.open_font_picker(cx);
                                    }
                                    cx.notify();
                                }),
                            )
                            .child(
                                div()
                                    .text_size(rems(0.73))
                                    .text_color(rgb(0xe4e4e7))
                                    .truncate()
                                    .child(font_label),
                            )
                            .child(icon("icons/chevron-down.svg", 0.76, rgb(0x71717a))),
                    ),
            )
            .into_any_element()
    }

    fn render_right_inspector(&mut self, cx: &mut Context<Self>) -> impl IntoElement {
        let entity = cx.entity().clone();
        let is_mono = self.params.color_mode == MaColorMode::None;
        let color_dirty = self.section_color_dirty();
        let tone_dirty = self.section_tone_dirty();

        div()
            .w(rems(17.5))
            .h_full()
            .flex_shrink_0()
            .bg(rgb(0x111114))
            .border_l_1()
            .border_color(rgb(0x1f1f23))
            .flex()
            .flex_col()
            // Right Sidebar strictly hosts COLOR & GLOW + TONE + sticky Export footer
            .child(
                div()
                    .id("inspector-scroll")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .px(rems(0.7))
                    .py(rems(0.55))
                    .flex()
                    .flex_col()
                    .gap(rems(0.62))
                    // Group 1: Color & Glow
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(rems(0.35))
                            .child(section_header(
                                "color-reset",
                                "COLOR & GLOW",
                                color_dirty,
                                self.reset_tooltip("Color & Glow"),
                                {
                                    let ent = entity.clone();
                                    move |_win, cx| {
                                        ent.update(cx, |s, cx| {
                                            let b = s.active_preset_baseline();
                                            apply_section_color_reset(&mut s.params, &b);
                                            s.submit_render(false);
                                            s.persist_store();
                                            cx.notify();
                                        });
                                    }
                                },
                            ))
                            .child(render_segmented(
                                "Color",
                                &[
                                    (MaColorMode::None, "Mono"),
                                    (MaColorMode::Mask, "Mask"),
                                    (MaColorMode::Vivid, "Vivid"),
                                ],
                                self.params.color_mode,
                                {
                                    let ent = entity.clone();
                                    move |mode, cx| {
                                        ent.update(cx, |s, cx| {
                                            s.close_overlay_and_inputs();
                                            s.params.color_mode = mode;
                                            s.submit_render(false);
                                            s.persist_store();
                                            cx.notify();
                                        });
                                    }
                                },
                            ))
                            .child(self.make_slider_el(
                                &entity,
                                SliderId::Bloom,
                                "Bloom",
                                if is_mono {
                                    "off".to_string()
                                } else {
                                    format!("{:.2}", self.params.bloom)
                                },
                                is_mono,
                                self.params.bloom,
                            ))
                            .child(self.make_slider_el(
                                &entity,
                                SliderId::ColorSat,
                                "Color Sat",
                                if is_mono {
                                    "off".to_string()
                                } else {
                                    format!("{:.2}", self.params.color_sat)
                                },
                                is_mono,
                                self.params.color_sat,
                            )),
                    )
                    .child(div().h(px(1.0)).w_full().bg(rgb(0x1f1f23)))
                    // Group 2: Tone
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(rems(0.28))
                            .child(section_header(
                                "tone-reset",
                                "TONE",
                                tone_dirty,
                                self.reset_tooltip("Tone"),
                                {
                                    let ent = entity.clone();
                                    move |_win, cx| {
                                        ent.update(cx, |s, cx| {
                                            let b = s.active_preset_baseline();
                                            apply_section_tone_reset(&mut s.params, &b);
                                            s.submit_render(false);
                                            s.persist_store();
                                            cx.notify();
                                        });
                                    }
                                },
                            ))
                            .child(self.make_slider_el(
                                &entity,
                                SliderId::Contrast,
                                "Contrast",
                                format!("{:.2}", self.params.contrast),
                                false,
                                self.params.contrast,
                            ))
                            .child(self.make_slider_el(
                                &entity,
                                SliderId::Brightness,
                                "Brightness",
                                format!("{:+.2}", self.params.brightness),
                                false,
                                self.params.brightness,
                            ))
                            .child(self.make_slider_el(
                                &entity,
                                SliderId::Gamma,
                                "Gamma",
                                format!("{:.2}", self.params.gamma),
                                false,
                                self.params.gamma,
                            ))
                            .child(self.make_slider_el(
                                &entity,
                                SliderId::EdgeFocus,
                                "Edge Focus",
                                format!("{:.2}", self.params.edge_focus),
                                false,
                                self.params.edge_focus,
                            ))
                            .child(self.make_slider_el(
                                &entity,
                                SliderId::BlackFloor,
                                "Black Floor",
                                format!("{:.3}", self.params.black_floor),
                                false,
                                self.params.black_floor,
                            ))
                            .child(
                                div()
                                    .flex()
                                    .gap(rems(0.35))
                                    .pt(rems(0.15))
                                    .child(render_toggle_chip("Auto Tone", self.params.auto_tone, {
                                        let ent = entity.clone();
                                        move |_win, cx| {
                                            ent.update(cx, |s, cx| {
                                                s.close_overlay_and_inputs();
                                                s.params.auto_tone = !s.params.auto_tone;
                                                s.submit_render(false);
                                                s.persist_store();
                                                cx.notify();
                                            });
                                        }
                                    }))
                                    .child(render_toggle_chip("Invert", self.params.invert, {
                                        let ent = entity.clone();
                                        move |_win, cx| {
                                            ent.update(cx, |s, cx| {
                                                s.close_overlay_and_inputs();
                                                s.params.invert = !s.params.invert;
                                                s.submit_render(false);
                                                s.persist_store();
                                                cx.notify();
                                            });
                                        }
                                    })),
                            )
                            .child(render_swatch_row(
                                "FG Ink",
                                &FG_SWATCHES,
                                self.params.fg,
                                entity.clone(),
                                true,
                            ))
                            .child(render_swatch_row(
                                "BG Surface",
                                &BG_SWATCHES,
                                self.params.bg,
                                entity.clone(),
                                false,
                            )),
                    ),
            )
            // Sticky Footer
            .child(
                div()
                    .flex_shrink_0()
                    .border_t_1()
                    .border_color(rgb(0x1f1f23))
                    .bg(rgb(0x111114))
                    .p(rems(0.62))
                    .flex()
                    .flex_col()
                    .gap(rems(0.45))
                    .when_some(self.export_progress.clone(), |el, ep| {
                        let frac = ep.fraction().unwrap_or(0.0);
                        el.child(
                            div()
                                .flex()
                                .flex_col()
                                .gap(rems(0.28))
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .justify_between()
                                        .gap(rems(0.35))
                                        .child(
                                            div()
                                                .text_size(rems(0.68))
                                                .font_family("monospace")
                                                .text_color(rgb(0xd4d4d8))
                                                .truncate()
                                                .child(ep.label()),
                                        )
                                        .child(
                                            div()
                                                .id("cancel-video-export-btn")
                                                .px(rems(0.38))
                                                .py(rems(0.1))
                                                .rounded(px(3.0))
                                                .bg(rgb(0x231a1a))
                                                .border_1()
                                                .border_color(rgb(0x4f2a2a))
                                                .text_size(rems(0.66))
                                                .text_color(rgb(0xf87171))
                                                .cursor_pointer()
                                                .hover(|h| h.bg(rgb(0x332020)))
                                                .on_mouse_down(
                                                    MouseButton::Left,
                                                    cx.listener(|this, _ev, _win, cx| {
                                                        cx.stop_propagation();
                                                        this.cancel_video_export(cx);
                                                    }),
                                                )
                                                .child("Cancel"),
                                        ),
                                )
                                .child(
                                    div()
                                        .w_full()
                                        .h(px(3.0))
                                        .rounded(px(2.0))
                                        .bg(rgb(0x26262d))
                                        .child(
                                            div()
                                                .h_full()
                                                .rounded(px(2.0))
                                                .bg(rgb(0xf4f4f5))
                                                .w(gpui::relative(if ep.fraction().is_some() {
                                                    frac
                                                } else {
                                                    0.35
                                                })),
                                        ),
                                ),
                        )
                    })
                    .when(self.export_progress.is_none() && self.status_msg.is_some(), |el| {
                        el.child(
                            div()
                                .text_size(rems(0.70))
                                .text_color(rgb(0xa1a1aa))
                                .truncate()
                                .child(self.status_msg.clone().unwrap_or_default()),
                        )
                    })
                    .child(render_segmented(
                        "Output",
                        &[
                            (OutputTarget::P1080, "1080p"),
                            (OutputTarget::P1440, "1440p"),
                            (OutputTarget::Source, "Source"),
                        ],
                        self.params.output,
                        {
                            let ent = entity.clone();
                            move |target, cx| {
                                ent.update(cx, |s, cx| {
                                    s.close_overlay_and_inputs();
                                    s.params.output = target;
                                    s.pan_offset = Point::default();
                                    s.submit_render(false);
                                    s.persist_store();
                                    cx.notify();
                                });
                            }
                        },
                    ))
                    .child(
                        div()
                            .flex()
                            .gap(rems(0.36))
                            .when(self.video_info.is_some(), |el| {
                                el.child(
                                    div()
                                        .id("snapshot-frame-png-btn")
                                        .w(rems(1.95))
                                        .h(rems(1.95))
                                        .flex_shrink_0()
                                        .rounded(px(5.0))
                                        .bg(rgb(0x1a1a1f))
                                        .border_1()
                                        .border_color(rgb(0x2a2a32))
                                        .flex()
                                        .items_center()
                                        .justify_center()
                                        .cursor_pointer()
                                        .hover(|h| h.bg(rgb(0x25252d)).border_color(rgb(0x3a3a44)))
                                        .tooltip(make_tooltip("Save Current Frame as PNG"))
                                        .on_mouse_down(
                                            MouseButton::Left,
                                            cx.listener(|this, _ev, _win, cx| {
                                                cx.stop_propagation();
                                                if this.video_playing {
                                                    this.stop_playback_silent();
                                                }
                                                this.export_png(cx);
                                            }),
                                        )
                                        .child(icon("icons/camera.svg", 0.86, rgb(0xe4e4e7))),
                                )
                            })
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .h(rems(1.95))
                                    .px(rems(0.5))
                                    .rounded(px(5.0))
                                    .bg(rgb(0x1a1a1f))
                                    .border_1()
                                    .border_color(if self.copied_flash {
                                        rgb(0xe4e4e7)
                                    } else {
                                        rgb(0x2a2a32)
                                    })
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .gap(rems(0.32))
                                    .text_size(rems(0.74))
                                    .whitespace_nowrap()
                                    .text_color(rgb(0xe4e4e7))
                                    .cursor_pointer()
                                    .hover(|h| h.bg(rgb(0x25252d)).border_color(rgb(0x3a3a44)))
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _ev, _win, cx| {
                                            cx.stop_propagation();
                                            this.copy_cli(cx);
                                        }),
                                    )
                                    .child(icon(
                                        if self.copied_flash {
                                            "icons/check.svg"
                                        } else {
                                            "icons/terminal.svg"
                                        },
                                        0.82,
                                        rgb(0xe4e4e7),
                                    ))
                                    .child(if self.copied_flash {
                                        "Copied!"
                                    } else {
                                        "Copy CLI"
                                    }),
                            )
                            .when(self.video_info.is_some(), |el| {
                                el.child(
                                    div()
                                        .flex_shrink_0()
                                        .h(rems(1.95))
                                        .px(rems(0.68))
                                        .rounded(px(5.0))
                                        .bg(if self.export_handle.is_some() {
                                            rgb(0xa1a1aa)
                                        } else {
                                            rgb(0xf4f4f5)
                                        })
                                        .flex()
                                        .items_center()
                                        .justify_center()
                                        .gap(rems(0.32))
                                        .text_size(rems(0.74))
                                        .whitespace_nowrap()
                                        .text_color(rgb(0x09090b))
                                        .cursor_pointer()
                                        .hover(|h| h.bg(rgb(0xffffff)))
                                        .on_mouse_down(
                                            MouseButton::Left,
                                            cx.listener(|this, _ev, _win, cx| {
                                                cx.stop_propagation();
                                                this.open_export_video_modal(cx);
                                            }),
                                        )
                                        .child(icon("icons/film.svg", 0.82, rgb(0x09090b)))
                                        .child(if self.export_handle.is_some() {
                                            "Exporting..."
                                        } else {
                                            "Export Video"
                                        }),
                                )
                            })
                            .when(self.video_info.is_none(), |el| {
                                el.child(
                                    div()
                                        .flex_1()
                                        .h(rems(1.95))
                                        .px(rems(0.65))
                                        .rounded(px(5.0))
                                        .bg(if self.exporting {
                                            rgb(0xa1a1aa)
                                        } else {
                                            rgb(0xf4f4f5)
                                        })
                                        .flex()
                                        .items_center()
                                        .justify_center()
                                        .gap(rems(0.35))
                                        .text_size(rems(0.76))
                                        .whitespace_nowrap()
                                        .text_color(rgb(0x09090b))
                                        .cursor_pointer()
                                        .hover(|h| h.bg(rgb(0xffffff)))
                                        .on_mouse_down(
                                            MouseButton::Left,
                                            cx.listener(|this, _ev, _win, cx| {
                                                cx.stop_propagation();
                                                this.export_png(cx);
                                            }),
                                        )
                                        .child(icon("icons/download.svg", 0.85, rgb(0x09090b)))
                                        .child(if self.exporting {
                                            "Exporting..."
                                        } else {
                                            "Export PNG"
                                        }),
                                )
                            }),
                    ),
            )
    }

    fn render_overlay(&self, cx: &mut Context<Self>) -> Option<gpui::AnyElement> {
        let entity = cx.entity().clone();
        match &self.overlay {
            Overlay::None => None,
            Overlay::OpenMenu => {
                let ent_bg = entity.clone();
                let ent_img = entity.clone();
                let ent_vid = entity.clone();
                let ent_dir = entity.clone();
                let open_item = |id: &'static str,
                                 svg_path: &'static str,
                                 label: &'static str,
                                 hint: &'static str,
                                 on_click: Box<dyn Fn(&mut Window, &mut App)>| {
                    div()
                        .id(id)
                        .w_full()
                        .px(rems(0.55))
                        .py(rems(0.4))
                        .rounded(px(4.0))
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(rems(0.6))
                        .text_size(rems(0.74))
                        .text_color(rgb(0xe4e4e7))
                        .cursor_pointer()
                        .hover(|h| h.bg(rgb(0x23232b)).text_color(rgb(0xffffff)))
                        .on_mouse_down(MouseButton::Left, move |_ev, win, cx| {
                            cx.stop_propagation();
                            on_click(win, cx);
                        })
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(rems(0.45))
                                .child(icon(svg_path, 0.78, rgb(0xb4b4be)))
                                .child(label),
                        )
                        .when(!hint.is_empty(), |d| {
                            d.child(
                                div()
                                    .text_size(rems(0.64))
                                    .font_family("monospace")
                                    .text_color(rgb(0x71717a))
                                    .child(hint),
                            )
                        })
                };

                Some(
                    div()
                        .absolute()
                        .inset_0()
                        .bg(rgba(0x00000001))
                        .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                            cx.stop_propagation();
                            ent_bg.update(cx, |s, cx| {
                                s.close_overlay_and_inputs();
                                cx.notify();
                            });
                        })
                        .child(
                            div()
                                .pt(rems(2.65))
                                .pl(rems(2.75))
                                .child(
                                    div()
                                        .flex_none()
                                        .w(rems(14.5))
                                        .p(rems(0.3))
                                        .rounded(px(6.0))
                                        .bg(rgb(0x141416))
                                        .border_1()
                                        .border_color(rgb(0x3f3f46))
                                        .shadow_lg()
                                        .flex()
                                        .flex_col()
                                        .gap(px(2.0))
                                        .on_mouse_down(MouseButton::Left, |_ev, _win, cx| {
                                            cx.stop_propagation();
                                        })
                                        .child(open_item(
                                            "open-menu-image",
                                            "icons/image.svg",
                                            "Open Image...",
                                            "",
                                            Box::new(move |_win, cx| {
                                                ent_img.update(cx, |s, cx| {
                                                    s.close_overlay_and_inputs();
                                                    s.open_image_dialog(cx);
                                                    cx.notify();
                                                });
                                            }),
                                        ))
                                        .child(open_item(
                                            "open-menu-video",
                                            "icons/film.svg",
                                            "Open Video...",
                                            "",
                                            Box::new(move |_win, cx| {
                                                ent_vid.update(cx, |s, cx| {
                                                    s.close_overlay_and_inputs();
                                                    s.open_video_dialog(cx);
                                                    cx.notify();
                                                });
                                            }),
                                        ))
                                        .child(div().h(px(1.0)).w_full().bg(rgb(0x27272a)).my(px(2.0)))
                                        .child(open_item(
                                            "open-menu-folder",
                                            "icons/folder.svg",
                                            "Open Folder...",
                                            "Ctrl+Shift+O",
                                            Box::new(move |_win, cx| {
                                                ent_dir.update(cx, |s, cx| {
                                                    s.close_overlay_and_inputs();
                                                    s.open_folder_dialog(cx);
                                                    cx.notify();
                                                });
                                            }),
                                        )),
                                ),
                        )
                        .into_any_element(),
                )
            }
            Overlay::FolderBrowser => {
                let query = self.folder_search.text.clone();
                let filtered: Vec<(usize, String, PathBuf, MediaKind)> = self
                    .folder
                    .filtered(&query)
                    .into_iter()
                    .map(|(i, e)| (i, e.name.clone(), e.path.clone(), e.kind))
                    .collect();
                let dir_label = format!("{} ({})", self.folder.dir_name(), self.folder.len());
                let cur_idx = self.folder.current;
                let hi = self.folder_highlight;
                let ent_bg = entity.clone();
                let ent_search = entity.clone();
                let ent_clear = entity.clone();

                let mut list = div()
                    .id("folder-browser-list")
                    .max_h(rems(18.0))
                    .overflow_y_scroll()
                    .flex()
                    .flex_col()
                    .gap(px(2.0));

                if filtered.is_empty() {
                    list = list.child(
                        div()
                            .px(rems(0.55))
                            .py(rems(0.6))
                            .text_size(rems(0.72))
                            .text_color(rgb(0x71717a))
                            .child("No matching files"),
                    );
                } else {
                    for (row_i, (real_idx, name, path, kind)) in filtered.into_iter().enumerate() {
                        let is_active = real_idx == cur_idx;
                        let is_hi = row_i == hi;
                        let thumb_img = match self.thumb_cache.get(&path) {
                            Some(ThumbState::Ready(ri)) => Some(Arc::clone(ri)),
                            _ => None,
                        };
                        let has_thumb = thumb_img.is_some();
                        let ent_row = entity.clone();
                        list = list.child(
                            div()
                                .id(("folder-item", real_idx))
                                .w_full()
                                .px(rems(0.45))
                                .py(rems(0.28))
                                .rounded(px(5.0))
                                .flex()
                                .items_center()
                                .gap(rems(0.5))
                                .bg(if is_hi {
                                    rgb(0x27272f)
                                } else if is_active {
                                    rgb(0x1d1d24)
                                } else {
                                    rgb(0x141416)
                                })
                                .hover(|h| h.bg(rgb(0x23232b)))
                                .cursor_pointer()
                                .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                                    cx.stop_propagation();
                                    let p = path.clone();
                                    ent_row.update(cx, |s, cx| {
                                        s.folder.current = real_idx;
                                        s.close_overlay_and_inputs();
                                        s.open_media_file_only(p, cx);
                                        cx.notify();
                                    });
                                })
                                .child(
                                    div()
                                        .relative()
                                        .w(rems(3.2))
                                        .h(rems(1.8))
                                        .flex_shrink_0()
                                        .rounded(px(3.0))
                                        .overflow_hidden()
                                        .bg(rgb(0x18181b))
                                        .border_1()
                                        .border_color(if is_active {
                                            rgb(0x52525b)
                                        } else {
                                            rgb(0x27272a)
                                        })
                                        .flex()
                                        .items_center()
                                        .justify_center()
                                        .when_some(thumb_img, |box_el, ri| {
                                            box_el
                                                .child(
                                                    img(ri)
                                                        .w_full()
                                                        .h_full()
                                                        .object_fit(ObjectFit::Cover),
                                                )
                                                .when(kind == MediaKind::Video, |v| {
                                                    v.child(
                                                        div()
                                                            .absolute()
                                                            .right(px(2.0))
                                                            .bottom(px(2.0))
                                                            .p(px(2.0))
                                                            .rounded(px(2.0))
                                                            .bg(rgba(0x09090bcc))
                                                            .child(icon(
                                                                "icons/film.svg",
                                                                0.52,
                                                                rgb(0xf4f4f5),
                                                            )),
                                                    )
                                                })
                                        })
                                        .when(
                                            !has_thumb,
                                            |box_el| {
                                                box_el.child(icon(
                                                    if kind == MediaKind::Video {
                                                        "icons/film.svg"
                                                    } else {
                                                        "icons/image.svg"
                                                    },
                                                    0.78,
                                                    rgb(0x71717a),
                                                ))
                                            },
                                        ),
                                )
                                .child(
                                    div()
                                        .flex_1()
                                        .min_w_0()
                                        .text_size(rems(0.73))
                                        .text_color(if is_active || is_hi {
                                            rgb(0xf4f4f5)
                                        } else {
                                            rgb(0xd4d4d8)
                                        })
                                        .truncate()
                                        .child(name),
                                )
                                .when(is_active, |d| {
                                    d.child(
                                        div()
                                            .w(px(5.0))
                                            .h(px(5.0))
                                            .rounded_full()
                                            .flex_shrink_0()
                                            .bg(rgb(0xf4f4f5)),
                                    )
                                }),
                        );
                    }
                }

                Some(
                    div()
                        .absolute()
                        .inset_0()
                        .bg(rgba(0x00000001))
                        .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                            cx.stop_propagation();
                            ent_bg.update(cx, |s, cx| {
                                s.close_overlay_and_inputs();
                                cx.notify();
                            });
                        })
                        .child(
                            div()
                                .pt(rems(2.65))
                                .pl(rems(10.0))
                                .child(
                                    div()
                                        .flex_none()
                                        .w(rems(22.5))
                                        .p(rems(0.45))
                                        .rounded(px(7.0))
                                        .bg(rgb(0x141416))
                                        .border_1()
                                        .border_color(rgb(0x3f3f46))
                                        .shadow_lg()
                                        .flex()
                                        .flex_col()
                                        .gap(rems(0.4))
                                        .on_mouse_down(MouseButton::Left, |_ev, _win, cx| {
                                            cx.stop_propagation();
                                        })
                                        .child(
                                            div()
                                                .flex()
                                                .items_center()
                                                .gap(rems(0.35))
                                                .px(rems(0.15))
                                                .text_size(rems(0.70))
                                                .text_color(rgb(0xa1a1aa))
                                                .child(icon("icons/folder.svg", 0.72, rgb(0x8e8e98)))
                                                .child(div().truncate().child(dir_label)),
                                        )
                                        .child(
                                            div()
                                                .relative()
                                                .w_full()
                                                .child(render_text_input(
                                                    &self.folder_search,
                                                    TextInputProps {
                                                        placeholder: "Filter files...".into(),
                                                        focused: self.focused_input == FocusedInput::FolderSearch,
                                                        compact: true,
                                                        mono: false,
                                                        align_end: false,
                                                        leading_icon: Some("icons/search.svg"),
                                                    },
                                                    move |_ev, _win, cx| {
                                                        ent_search.update(cx, |s, cx| {
                                                            s.focused_input = FocusedInput::FolderSearch;
                                                            cx.notify();
                                                        });
                                                    },
                                                ))
                                                .when(!query.is_empty(), |d| {
                                                    d.child(
                                                        div()
                                                            .id("folder-search-clear")
                                                            .absolute()
                                                            .right(rems(0.28))
                                                            .top(rems(0.22))
                                                            .p(px(2.0))
                                                            .rounded(px(3.0))
                                                            .cursor_pointer()
                                                            .hover(|h| h.bg(rgb(0x27272f)))
                                                            .on_mouse_down(
                                                                MouseButton::Left,
                                                                move |_ev, _win, cx| {
                                                                    cx.stop_propagation();
                                                                    ent_clear.update(cx, |s, cx| {
                                                                        s.folder_search.clear();
                                                                        s.folder_highlight = 0;
                                                                        s.focused_input = FocusedInput::FolderSearch;
                                                                        cx.notify();
                                                                    });
                                                                },
                                                            )
                                                            .child(icon("icons/x.svg", 0.68, rgb(0x8e8e98))),
                                                    )
                                                }),
                                        )
                                        .child(list),
                                ),
                        )
                        .into_any_element(),
                )
            }
            // Overflow menu anchored cleanly beneath the `⋯` button in the PRESETS header
            Overlay::PresetsMenu => {
                let has_custom = !self.store.custom_presets.is_empty();
                let is_default_pins = self.store.is_default_pins();
                let ent_bg = entity.clone();
                let ent_imp = entity.clone();
                let ent_exp = entity.clone();
                let ent_rst = entity.clone();

                let menu_item = |id: &'static str,
                                 svg_path: &'static str,
                                 label: &'static str,
                                 disabled: bool,
                                 on_click: Box<dyn Fn(&mut Window, &mut App)>| {
                    div()
                        .id(id)
                        .w_full()
                        .px(rems(0.55))
                        .py(rems(0.38))
                        .rounded(px(4.0))
                        .flex()
                        .items_center()
                        .gap(rems(0.45))
                        .text_size(rems(0.74))
                        .when(disabled, |d| d.text_color(rgb(0x52525b)).opacity(0.65))
                        .when(!disabled, |d| {
                            d.text_color(rgb(0xe4e4e7))
                                .cursor_pointer()
                                .hover(|h| h.bg(rgb(0x23232b)).text_color(rgb(0xffffff)))
                                .on_mouse_down(MouseButton::Left, move |_ev, win, cx| {
                                    cx.stop_propagation();
                                    on_click(win, cx);
                                })
                        })
                        .child(icon(
                            svg_path,
                            0.78,
                            if disabled {
                                rgb(0x52525b)
                            } else {
                                rgb(0xb4b4be)
                            },
                        ))
                        .child(label)
                };

                Some(
                    div()
                        .absolute()
                        .inset_0()
                        .bg(rgba(0x00000001))
                        .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                            cx.stop_propagation();
                            ent_bg.update(cx, |s, cx| {
                                s.close_overlay_and_inputs();
                                cx.notify();
                            });
                        })
                        .child(
                            div()
                                .pt(rems(4.85))
                                .pl(rems(14.9))
                                .child(
                                    div()
                                        .flex_none()
                                        .w(rems(14.6))
                                        .p(rems(0.3))
                                        .rounded(px(6.0))
                                        .bg(rgb(0x141416))
                                        .border_1()
                                        .border_color(rgb(0x3f3f46))
                                        .shadow_lg()
                                        .flex()
                                        .flex_col()
                                        .gap(px(2.0))
                                        .on_mouse_down(MouseButton::Left, |_ev, _win, cx| {
                                            cx.stop_propagation();
                                        })
                                        .child(menu_item(
                                            "menu-import-presets",
                                            "icons/import.svg",
                                            "Import Presets (.json)...",
                                            false,
                                            Box::new(move |_win, cx| {
                                                ent_imp.update(cx, |s, cx| {
                                                    s.close_overlay_and_inputs();
                                                    s.import_presets_dialog(cx);
                                                });
                                            }),
                                        ))
                                        .child(menu_item(
                                            "menu-export-custom",
                                            "icons/export.svg",
                                            "Export Custom (.json)...",
                                            !has_custom,
                                            Box::new(move |_win, cx| {
                                                ent_exp.update(cx, |s, cx| {
                                                    s.close_overlay_and_inputs();
                                                    s.export_custom_presets_dialog(cx);
                                                });
                                            }),
                                        ))
                                        .child(
                                            div()
                                                .my(rems(0.18))
                                                .h(px(1.0))
                                                .w_full()
                                                .bg(rgb(0x222227)),
                                        )
                                        .child(menu_item(
                                            "menu-reset-pins",
                                            "icons/rotate-ccw.svg",
                                            "Reset Pinned Grid",
                                            is_default_pins,
                                            Box::new(move |_win, cx| {
                                                ent_rst.update(cx, |s, cx| {
                                                    s.store.reset_grid();
                                                    s.close_overlay_and_inputs();
                                                    s.persist_store();
                                                    s.show_toast("Reset pinned grid".into(), 1800, cx);
                                                });
                                            }),
                                        )),
                                ),
                        )
                        .into_any_element(),
                )
            }
            // Centered Zed-style Quick Preset Palette (Ctrl+K) — zero overlap duplicates
            Overlay::LookPicker => {
                let items = self.picker_items();
                let highlight = self.picker_highlight.min(items.len().saturating_sub(1));
                let mut list = div()
                    .id("picker-list")
                    .max_h(rems(22.0))
                    .overflow_y_scroll()
                    .flex()
                    .flex_col()
                    .gap(px(2.0));

                for (i, (section_header_opt, disp)) in items.into_iter().enumerate() {
                    if let Some(hdr) = section_header_opt {
                        list = list.child(
                            div()
                                .px(rems(0.42))
                                .pt(rems(if i == 0 { 0.15 } else { 0.55 }))
                                .pb(rems(0.18))
                                .text_size(rems(0.62))
                                .text_color(rgb(0x71717a))
                                .child(hdr),
                        );
                    }
                    let is_hl = i == highlight;
                    let is_active =
                        self.params.active_preset_id.as_deref() == Some(disp.id.as_str());
                    let pid = disp.id.clone();
                    let ent = entity.clone();
                    list = list.child(
                        div()
                            .px(rems(0.55))
                            .py(rems(0.36))
                            .rounded(px(4.0))
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(rems(0.5))
                            .cursor_pointer()
                            .when(is_hl, |d| d.bg(rgb(0x26262e)))
                            .when(!is_hl, |d| d.hover(|h| h.bg(rgb(0x1d1d24))))
                            .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                                cx.stop_propagation();
                                let id_c = pid.clone();
                                ent.update(cx, |s, cx| s.apply_preset_by_id(&id_c, cx));
                            })
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(rems(0.42))
                                    .min_w_0()
                                    .child(
                                        div()
                                            .text_size(rems(0.80))
                                            .text_color(if is_active || is_hl {
                                                rgb(0xffffff)
                                            } else {
                                                rgb(0xe4e4e7)
                                            })
                                            .truncate()
                                            .child(disp.title),
                                    )
                                    .when(disp.is_custom, |d| {
                                        d.child(
                                            div()
                                                .text_size(rems(0.64))
                                                .text_color(rgb(0x71717a))
                                                .child("Custom"),
                                        )
                                    }),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(rems(0.4))
                                    .flex_shrink_0()
                                    .child(
                                        div()
                                            .text_size(rems(0.68))
                                            .text_color(rgb(0x71717a))
                                            .child(disp.subtitle),
                                    )
                                    .when(disp.is_pinned, |d| {
                                        d.child(icon(
                                            "icons/pin-filled.svg",
                                            0.72,
                                            rgb(0xd4d4d8),
                                        ))
                                    }),
                            ),
                    );
                }

                let ent_bg = entity.clone();
                let ent_inp = entity.clone();
                Some(
                    div()
                        .absolute()
                        .inset_0()
                        .bg(rgba(0x00000055))
                        .flex()
                        .flex_col()
                        .items_center()
                        .pt(rems(4.5))
                        .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                            cx.stop_propagation();
                            ent_bg.update(cx, |s, cx| {
                                s.close_overlay_and_inputs();
                                cx.notify();
                            });
                        })
                        .child(
                            div()
                                .flex_none()
                                .w(rems(26.5))
                                .p(rems(0.55))
                                .rounded(px(8.0))
                                .bg(rgb(0x141416))
                                .border_1()
                                .border_color(rgb(0x3f3f46))
                                .shadow_lg()
                                .flex()
                                .flex_col()
                                .gap(rems(0.45))
                                .on_mouse_down(MouseButton::Left, |_ev, _win, cx| {
                                    cx.stop_propagation();
                                })
                                .child(render_text_input(
                                    &self.picker_search,
                                    TextInputProps {
                                        placeholder: "Search presets...".into(),
                                        focused: self.focused_input == FocusedInput::PickerSearch,
                                        compact: false,
                                        mono: false,
                                        align_end: false,
                                        leading_icon: Some("icons/search.svg"),
                                    },
                                    move |_ev, _win, cx| {
                                        ent_inp.update(cx, |s, cx| {
                                            s.focused_input = FocusedInput::PickerSearch;
                                            cx.notify();
                                        });
                                    },
                                ))
                                .child(list),
                        )
                        .into_any_element(),
                )
            }
            // Centered tight-height Export Video modal (strictly real monoascii CLI flags)
            Overlay::ExportVideo => {
                let Some(ref info) = self.video_info else {
                    return None;
                };
                let (tw, th) = self.params.output.dimensions(info.width, info.height);
                let fps_s = if (info.fps - info.fps.round()).abs() < 0.05 {
                    format!("{:.0}", info.fps)
                } else {
                    format!("{:.2}", info.fps)
                };
                let has_audio = info.has_audio;
                let webm = self.export_opts.format == VideoFormat::Webm;
                let ent_bg = entity.clone();
                let ent_fmt = entity.clone();
                let ent_q = entity.clone();
                let ent_pf = entity.clone();
                let ent_chk = entity.clone();
                let ent_cancel = entity.clone();
                let ent_go = entity.clone();

                Some(
                    div()
                        .absolute()
                        .inset_0()
                        .bg(rgba(0x00000088))
                        .flex()
                        .items_center()
                        .justify_center()
                        .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                            cx.stop_propagation();
                            ent_bg.update(cx, |s, cx| {
                                s.close_overlay_and_inputs();
                                cx.notify();
                            });
                        })
                        .child(
                            div()
                                .flex_none()
                                .w(rems(22.5))
                                .p(rems(1.05))
                                .rounded(px(8.0))
                                .bg(rgb(0x141416))
                                .border_1()
                                .border_color(rgb(0x3f3f46))
                                .shadow_lg()
                                .flex()
                                .flex_col()
                                .gap(rems(0.68))
                                .on_mouse_down(MouseButton::Left, |_ev, _win, cx| {
                                    cx.stop_propagation();
                                })
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .justify_between()
                                        .child(
                                            div()
                                                .flex()
                                                .items_center()
                                                .gap(rems(0.4))
                                                .child(icon("icons/film.svg", 0.9, rgb(0xe4e4e7)))
                                                .child(
                                                    div()
                                                        .text_size(rems(0.86))
                                                        .text_color(rgb(0xf4f4f5))
                                                        .child("Export Video"),
                                                ),
                                        )
                                        .child(icon_button_small(
                                            "close-export-video-modal",
                                            "icons/x.svg",
                                            "Close · Esc",
                                            false,
                                            cx.listener(|this, _ev, _win, cx| {
                                                cx.stop_propagation();
                                                this.close_overlay_and_inputs();
                                                cx.notify();
                                            }),
                                        )),
                                )
                                .child(render_segmented(
                                    "Format",
                                    &[
                                        (VideoFormat::Mp4, "MP4"),
                                        (VideoFormat::Mkv, "MKV"),
                                        (VideoFormat::Webm, "WebM"),
                                        (VideoFormat::Mov, "MOV"),
                                    ],
                                    self.export_opts.format,
                                    move |fmt, cx| {
                                        ent_fmt.update(cx, |s, cx| {
                                            s.export_opts.format = fmt;
                                            cx.notify();
                                        });
                                    },
                                ))
                                .child(render_segmented(
                                    "Quality (CRF)",
                                    &[
                                        (VideoQuality::Crisp, "Crisp 24"),
                                        (VideoQuality::Balanced, "Balanced 31"),
                                        (VideoQuality::Small, "Small 36"),
                                    ],
                                    self.export_opts.quality,
                                    move |q, cx| {
                                        ent_q.update(cx, |s, cx| {
                                            s.export_opts.quality = q;
                                            cx.notify();
                                        });
                                    },
                                ))
                                .child(render_segmented(
                                    "Chroma",
                                    &[
                                        (VideoPixFmt::Yuv420p, "yuv420p"),
                                        (VideoPixFmt::Yuv444p, "yuv444p"),
                                    ],
                                    self.export_opts.pix_fmt,
                                    move |pf, cx| {
                                        ent_pf.update(cx, |s, cx| {
                                            s.export_opts.pix_fmt = pf;
                                            cx.notify();
                                        });
                                    },
                                ))
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .justify_between()
                                        .text_size(rems(0.68))
                                        .font_family("monospace")
                                        .text_color(rgb(0x71717a))
                                        .child(format!("Output · {tw}×{th} · Source {fps_s}fps")),
                                )
                                .child(if has_audio && !webm {
                                    render_checkbox(
                                        "Mute audio (wallpaper)",
                                        self.export_opts.mute_audio,
                                        move |_win, cx| {
                                            ent_chk.update(cx, |s, cx| {
                                                s.export_opts.mute_audio = !s.export_opts.mute_audio;
                                                cx.notify();
                                            });
                                        },
                                    )
                                    .into_any_element()
                                } else {
                                    div()
                                        .text_size(rems(0.70))
                                        .text_color(rgb(0x71717a))
                                        .child(if webm {
                                            "WebM output drops audio track"
                                        } else {
                                            "No audio track in source video"
                                        })
                                        .into_any_element()
                                })
                                .child(
                                    div()
                                        .flex()
                                        .justify_end()
                                        .gap(rems(0.42))
                                        .pt(rems(0.15))
                                        .child(
                                            div()
                                                .h(rems(1.85))
                                                .px(rems(0.75))
                                                .rounded(px(4.0))
                                                .bg(rgb(0x1f1f26))
                                                .border_1()
                                                .border_color(rgb(0x2e2e36))
                                                .flex()
                                                .items_center()
                                                .text_size(rems(0.76))
                                                .text_color(rgb(0xa1a1aa))
                                                .cursor_pointer()
                                                .hover(|h| h.text_color(rgb(0xffffff)))
                                                .on_mouse_down(
                                                    MouseButton::Left,
                                                    move |_ev, _win, cx| {
                                                        cx.stop_propagation();
                                                        ent_cancel.update(cx, |s, cx| {
                                                            s.close_overlay_and_inputs();
                                                            cx.notify();
                                                        });
                                                    },
                                                )
                                                .child("Cancel"),
                                        )
                                        .child(
                                            div()
                                                .h(rems(1.85))
                                                .px(rems(0.9))
                                                .rounded(px(4.0))
                                                .bg(rgb(0xf4f4f5))
                                                .flex()
                                                .items_center()
                                                .text_size(rems(0.76))
                                                .text_color(rgb(0x09090b))
                                                .cursor_pointer()
                                                .hover(|h| h.bg(rgb(0xffffff)))
                                                .on_mouse_down(
                                                    MouseButton::Left,
                                                    move |_ev, _win, cx| {
                                                        cx.stop_propagation();
                                                        ent_go.update(cx, |s, cx| {
                                                            s.start_video_export(cx);
                                                        });
                                                    },
                                                )
                                                .child("Export..."),
                                        ),
                                ),
                        )
                        .into_any_element(),
                )
            }
            // Centered tight-height Save Preset modal (flex_none — NEVER stretches)
            Overlay::SavePreset => {
                let displaced = if self.save_pin_to_grid {
                    self.store.displaced_pin_name()
                } else {
                    None
                };
                let ent_bg = entity.clone();
                let ent_inp = entity.clone();
                let ent_chk = entity.clone();
                let ent_cancel = entity.clone();
                let ent_save = entity.clone();
                Some(
                    div()
                        .absolute()
                        .inset_0()
                        .bg(rgba(0x00000088))
                        .flex()
                        .items_center()
                        .justify_center()
                        .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                            cx.stop_propagation();
                            ent_bg.update(cx, |s, cx| {
                                s.close_overlay_and_inputs();
                                cx.notify();
                            });
                        })
                        .child(
                            div()
                                .flex_none()
                                .w(rems(21.0))
                                .p(rems(1.05))
                                .rounded(px(8.0))
                                .bg(rgb(0x141416))
                                .border_1()
                                .border_color(rgb(0x3f3f46))
                                .shadow_lg()
                                .flex()
                                .flex_col()
                                .gap(rems(0.72))
                                .on_mouse_down(MouseButton::Left, |_ev, _win, cx| {
                                    cx.stop_propagation();
                                })
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .justify_between()
                                        .child(
                                            div()
                                                .text_size(rems(0.86))
                                                .text_color(rgb(0xf4f4f5))
                                                .child("Save Preset"),
                                        )
                                        .child(icon_button_small(
                                            "close-save-modal",
                                            "icons/x.svg",
                                            "Close · Esc",
                                            false,
                                            cx.listener(|this, _ev, _win, cx| {
                                                cx.stop_propagation();
                                                this.close_overlay_and_inputs();
                                                cx.notify();
                                            }),
                                        )),
                                )
                                .child(render_text_input(
                                    &self.save_name_input,
                                    TextInputProps {
                                        placeholder: "Preset name...".into(),
                                        focused: self.focused_input == FocusedInput::SaveName,
                                        compact: false,
                                        mono: false,
                                        align_end: false,
                                        leading_icon: None,
                                    },
                                    move |_ev, _win, cx| {
                                        ent_inp.update(cx, |s, cx| {
                                            s.focused_input = FocusedInput::SaveName;
                                            cx.notify();
                                        });
                                    },
                                ))
                                .child(render_checkbox(
                                    "Pin to grid",
                                    self.save_pin_to_grid,
                                    move |_win, cx| {
                                        ent_chk.update(cx, |s, cx| {
                                            s.save_pin_to_grid = !s.save_pin_to_grid;
                                            cx.notify();
                                        });
                                    },
                                ))
                                .when_some(displaced, |el, name| {
                                    el.child(
                                        div()
                                            .text_size(rems(0.68))
                                            .text_color(rgb(0x71717a))
                                            .child(format!("Replaces slot 6: {name}")),
                                    )
                                })
                                .child(
                                    div()
                                        .flex()
                                        .justify_end()
                                        .gap(rems(0.42))
                                        .pt(rems(0.15))
                                        .child(
                                            div()
                                                .h(rems(1.85))
                                                .px(rems(0.75))
                                                .rounded(px(4.0))
                                                .bg(rgb(0x1f1f26))
                                                .border_1()
                                                .border_color(rgb(0x2e2e36))
                                                .flex()
                                                .items_center()
                                                .text_size(rems(0.76))
                                                .text_color(rgb(0xa1a1aa))
                                                .cursor_pointer()
                                                .hover(|h| h.text_color(rgb(0xffffff)))
                                                .on_mouse_down(
                                                    MouseButton::Left,
                                                    move |_ev, _win, cx| {
                                                        cx.stop_propagation();
                                                        ent_cancel.update(cx, |s, cx| {
                                                            s.close_overlay_and_inputs();
                                                            cx.notify();
                                                        });
                                                    },
                                                )
                                                .child("Cancel"),
                                        )
                                        .child(
                                            div()
                                                .h(rems(1.85))
                                                .px(rems(0.9))
                                                .rounded(px(4.0))
                                                .bg(rgb(0xf4f4f5))
                                                .flex()
                                                .items_center()
                                                .text_size(rems(0.76))
                                                .text_color(rgb(0x09090b))
                                                .cursor_pointer()
                                                .hover(|h| h.bg(rgb(0xffffff)))
                                                .on_mouse_down(
                                                    MouseButton::Left,
                                                    move |_ev, _win, cx| {
                                                        cx.stop_propagation();
                                                        ent_save.update(cx, |s, cx| {
                                                            s.commit_save_preset(cx);
                                                        });
                                                    },
                                                )
                                                .child("Save"),
                                        ),
                                ),
                        )
                        .into_any_element(),
                )
            }
            // Centered tight-height Rename Preset modal (flex_none)
            Overlay::RenamePreset { .. } => {
                let ent_bg = entity.clone();
                let ent_inp = entity.clone();
                let ent_cancel = entity.clone();
                let ent_ok = entity.clone();
                Some(
                    div()
                        .absolute()
                        .inset_0()
                        .bg(rgba(0x00000088))
                        .flex()
                        .items_center()
                        .justify_center()
                        .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                            cx.stop_propagation();
                            ent_bg.update(cx, |s, cx| {
                                s.close_overlay_and_inputs();
                                cx.notify();
                            });
                        })
                        .child(
                            div()
                                .flex_none()
                                .w(rems(20.0))
                                .p(rems(1.05))
                                .rounded(px(8.0))
                                .bg(rgb(0x141416))
                                .border_1()
                                .border_color(rgb(0x3f3f46))
                                .shadow_lg()
                                .flex()
                                .flex_col()
                                .gap(rems(0.72))
                                .on_mouse_down(MouseButton::Left, |_ev, _win, cx| {
                                    cx.stop_propagation();
                                })
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .justify_between()
                                        .child(
                                            div()
                                                .text_size(rems(0.86))
                                                .text_color(rgb(0xf4f4f5))
                                                .child("Rename Preset"),
                                        )
                                        .child(icon_button_small(
                                            "close-rename-modal",
                                            "icons/x.svg",
                                            "Close · Esc",
                                            false,
                                            cx.listener(|this, _ev, _win, cx| {
                                                cx.stop_propagation();
                                                this.close_overlay_and_inputs();
                                                cx.notify();
                                            }),
                                        )),
                                )
                                .child(render_text_input(
                                    &self.rename_name_input,
                                    TextInputProps {
                                        placeholder: "New name...".into(),
                                        focused: self.focused_input == FocusedInput::RenameName,
                                        compact: false,
                                        mono: false,
                                        align_end: false,
                                        leading_icon: None,
                                    },
                                    move |_ev, _win, cx| {
                                        ent_inp.update(cx, |s, cx| {
                                            s.focused_input = FocusedInput::RenameName;
                                            cx.notify();
                                        });
                                    },
                                ))
                                .child(
                                    div()
                                        .flex()
                                        .justify_end()
                                        .gap(rems(0.42))
                                        .child(
                                            div()
                                                .h(rems(1.85))
                                                .px(rems(0.75))
                                                .rounded(px(4.0))
                                                .bg(rgb(0x1f1f26))
                                                .flex()
                                                .items_center()
                                                .text_size(rems(0.76))
                                                .text_color(rgb(0xa1a1aa))
                                                .cursor_pointer()
                                                .hover(|h| h.text_color(rgb(0xffffff)))
                                                .on_mouse_down(
                                                    MouseButton::Left,
                                                    move |_ev, _win, cx| {
                                                        cx.stop_propagation();
                                                        ent_cancel.update(cx, |s, cx| {
                                                            s.close_overlay_and_inputs();
                                                            cx.notify();
                                                        });
                                                    },
                                                )
                                                .child("Cancel"),
                                        )
                                        .child(
                                            div()
                                                .h(rems(1.85))
                                                .px(rems(0.9))
                                                .rounded(px(4.0))
                                                .bg(rgb(0xf4f4f5))
                                                .flex()
                                                .items_center()
                                                .text_size(rems(0.76))
                                                .text_color(rgb(0x09090b))
                                                .cursor_pointer()
                                                .hover(|h| h.bg(rgb(0xffffff)))
                                                .on_mouse_down(
                                                    MouseButton::Left,
                                                    move |_ev, _win, cx| {
                                                        cx.stop_propagation();
                                                        ent_ok.update(cx, |s, cx| {
                                                            s.commit_rename_preset(cx);
                                                        });
                                                    },
                                                )
                                                .child("Rename"),
                                        ),
                                ),
                        )
                        .into_any_element(),
                )
            }
            // Centered searchable Font Picker
            Overlay::FontPicker => {
                let items = self.filtered_fonts();
                let highlight = self.font_highlight.min(items.len().saturating_sub(1));
                let mut list = div()
                    .id("font-overlay-list")
                    .max_h(rems(22.0))
                    .overflow_y_scroll()
                    .flex()
                    .flex_col()
                    .gap(px(2.0));
                for (i, (real_idx, fopt)) in items.into_iter().enumerate() {
                    let is_hl = i == highlight;
                    let is_cur = real_idx == self.params.font_index;
                    let fp = fopt.path.clone();
                    let ent = entity.clone();
                    list = list.child(
                        div()
                            .px(rems(0.55))
                            .py(rems(0.32))
                            .rounded(px(4.0))
                            .flex()
                            .items_center()
                            .justify_between()
                            .text_size(rems(0.78))
                            .cursor_pointer()
                            .when(is_hl || is_cur, |d| {
                                d.bg(rgb(0x26262e)).text_color(rgb(0xffffff))
                            })
                            .when(!is_hl && !is_cur, |d| {
                                d.text_color(rgb(0xa1a1aa))
                                    .hover(|h| h.bg(rgb(0x1d1d24)).text_color(rgb(0xf4f4f5)))
                            })
                            .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                                cx.stop_propagation();
                                let path_c = fp.clone();
                                ent.update(cx, |s, cx| {
                                    s.params.font_index = real_idx;
                                    s.params.font_path = path_c;
                                    s.close_overlay_and_inputs();
                                    s.submit_render(false);
                                    s.persist_store();
                                    cx.notify();
                                });
                            })
                            .child(fopt.label.clone())
                            .when(is_cur, |d| {
                                d.child(icon("icons/check.svg", 0.78, rgb(0xe4e4e7)))
                            }),
                    );
                }

                let ent_bg = entity.clone();
                let ent_inp = entity.clone();
                Some(
                    div()
                        .absolute()
                        .inset_0()
                        .bg(rgba(0x00000055))
                        .flex()
                        .flex_col()
                        .items_center()
                        .pt(rems(4.5))
                        .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                            cx.stop_propagation();
                            ent_bg.update(cx, |s, cx| {
                                s.close_overlay_and_inputs();
                                cx.notify();
                            });
                        })
                        .child(
                            div()
                                .flex_none()
                                .w(rems(25.0))
                                .p(rems(0.55))
                                .rounded(px(8.0))
                                .bg(rgb(0x141416))
                                .border_1()
                                .border_color(rgb(0x3f3f46))
                                .shadow_lg()
                                .flex()
                                .flex_col()
                                .gap(rems(0.45))
                                .on_mouse_down(MouseButton::Left, |_ev, _win, cx| {
                                    cx.stop_propagation();
                                })
                                .child(render_text_input(
                                    &self.font_search,
                                    TextInputProps {
                                        placeholder: "Filter monospace fonts...".into(),
                                        focused: self.focused_input == FocusedInput::FontSearch,
                                        compact: false,
                                        mono: false,
                                        align_end: false,
                                        leading_icon: Some("icons/search.svg"),
                                    },
                                    move |_ev, _win, cx| {
                                        ent_inp.update(cx, |s, cx| {
                                            s.focused_input = FocusedInput::FontSearch;
                                            cx.notify();
                                        });
                                    },
                                ))
                                .child(list),
                        )
                        .into_any_element(),
                )
            }
        }
    }
}

fn icon_button(
    id: &'static str,
    svg_path: &'static str,
    tip: &'static str,
    active: bool,
    on_click: impl Fn(&MouseDownEvent, &mut Window, &mut App) + 'static,
) -> impl IntoElement {
    div()
        .id(id)
        .w(rems(1.8))
        .h(rems(1.8))
        .flex_shrink_0()
        .rounded(px(4.0))
        .border_1()
        .flex()
        .items_center()
        .justify_center()
        .cursor_pointer()
        .when(active, |d| {
            d.bg(rgb(0x26262e)).border_color(rgb(0x52525b))
        })
        .when(!active, |d| {
            d.bg(rgb(0x16161a))
                .border_color(rgb(0x222227))
                .hover(|h| h.bg(rgb(0x1f1f26)).border_color(rgb(0x34343d)))
        })
        .tooltip(make_tooltip(tip))
        .on_mouse_down(MouseButton::Left, on_click)
        .child(icon(
            svg_path,
            0.92,
            if active { rgb(0xffffff) } else { rgb(0xa1a1aa) },
        ))
}

fn icon_button_small(
    id: &'static str,
    svg_path: &'static str,
    tip: &'static str,
    emphasis: bool,
    on_click: impl Fn(&MouseDownEvent, &mut Window, &mut App) + 'static,
) -> impl IntoElement {
    div()
        .id(id)
        .w(rems(1.72))
        .h(rems(1.72))
        .flex_shrink_0()
        .rounded(px(4.0))
        .border_1()
        .flex()
        .items_center()
        .justify_center()
        .cursor_pointer()
        .when(emphasis, |d| {
            d.bg(rgb(0xf4f4f5))
                .border_color(rgb(0xf4f4f5))
                .hover(|h| h.bg(rgb(0xffffff)))
        })
        .when(!emphasis, |d| {
            d.bg(rgb(0x18181c))
                .border_color(rgb(0x27272a))
                .hover(|h| h.bg(rgb(0x22222a)).border_color(rgb(0x3f3f46)))
        })
        .tooltip(make_tooltip(tip))
        .on_mouse_down(MouseButton::Left, on_click)
        .child(icon(
            svg_path,
            0.84,
            if emphasis {
                rgb(0x09090b)
            } else {
                rgb(0xc4c4cc)
            },
        ))
}

fn section_header(
    id: &'static str,
    title: &'static str,
    dirty: bool,
    reset_tip: SharedString,
    on_reset: impl Fn(&mut Window, &mut App) + 'static,
) -> impl IntoElement {
    div()
        .flex()
        .items_center()
        .justify_between()
        .child(
            div()
                .text_size(rems(0.64))
                .text_color(rgb(0x71717a))
                .child(title),
        )
        .when(dirty, |d| {
            d.child(
                div()
                    .id(id)
                    .w(rems(1.25))
                    .h(rems(1.25))
                    .rounded(px(3.0))
                    .flex()
                    .items_center()
                    .justify_center()
                    .cursor_pointer()
                    .hover(|h| h.bg(rgb(0x1d1d24)))
                    .tooltip(make_tooltip(reset_tip))
                    .on_mouse_down(MouseButton::Left, move |_ev, win, cx| {
                        cx.stop_propagation();
                        on_reset(win, cx);
                    })
                    .child(icon("icons/rotate-ccw.svg", 0.68, rgb(0x8e8e98))),
            )
        })
}

fn render_toggle_chip(
    label: &'static str,
    active: bool,
    on_toggle: impl Fn(&mut Window, &mut App) + 'static,
) -> impl IntoElement {
    div()
        .flex_1()
        .py(rems(0.24))
        .rounded(px(4.0))
        .border_1()
        .flex()
        .items_center()
        .justify_center()
        .text_size(rems(0.73))
        .cursor_pointer()
        .when(active, |el| {
            el.bg(rgb(0x23232a))
                .border_color(rgb(0xe4e4e7))
                .text_color(rgb(0xffffff))
        })
        .when(!active, |el| {
            el.bg(rgb(0x16161a))
                .border_color(rgb(0x222227))
                .text_color(rgb(0x8e8e98))
                .hover(|h| h.bg(rgb(0x1f1f25)).text_color(rgb(0xd4d4d8)))
        })
        .on_mouse_down(MouseButton::Left, move |_ev, win, cx| {
            cx.stop_propagation();
            on_toggle(win, cx);
        })
        .child(label)
}

fn render_swatch_row(
    label: &'static str,
    swatches: &[[u8; 3]],
    current: [u8; 3],
    entity: gpui::Entity<MonoasciiStudio>,
    is_fg: bool,
) -> impl IntoElement {
    let mut row = div().flex().items_center().gap(rems(0.32));
    for &rgb_val in swatches {
        let hex_u32 =
            ((rgb_val[0] as u32) << 16) | ((rgb_val[1] as u32) << 8) | (rgb_val[2] as u32);
        let active = rgb_val == current;
        let ent = entity.clone();
        row = row.child(
            div()
                .w(rems(1.2))
                .h(rems(0.95))
                .rounded(px(3.0))
                .bg(rgb(hex_u32))
                .border_1()
                .border_color(if active { rgb(0xffffff) } else { rgb(0x3a3a44) })
                .cursor_pointer()
                .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                    cx.stop_propagation();
                    ent.update(cx, |s, cx| {
                        s.close_overlay_and_inputs();
                        if is_fg {
                            s.params.fg = rgb_val;
                        } else {
                            s.params.bg = rgb_val;
                        }
                        s.submit_render(false);
                        s.persist_store();
                        cx.notify();
                    });
                }),
        );
    }
    row = row.child(
        div()
            .ml_auto()
            .text_size(rems(0.66))
            .font_family("monospace")
            .text_color(rgb(0x71717a))
            .child(format_hex(current)),
    );

    div()
        .flex()
        .flex_col()
        .gap(rems(0.18))
        .child(
            div()
                .text_size(rems(0.74))
                .text_color(rgb(0xa1a1aa))
                .child(label),
        )
        .child(row)
}

impl Render for MonoasciiStudio {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if !self.logged_first_render {
            self.logged_first_render = true;
            crate::boot_trace("first_render");
        }

        // Apply dynamic UI zoom via rem scaling so all chrome scales proportionally (+5% default baseline).
        window.set_rem_size(px(BASE_REM_PX * self.ui_scale));

        let entity = cx.entity().clone();
        let show_left = !self.zen_mode && self.left_panel_open;
        let show_right = !self.zen_mode && self.right_panel_open;
        let overlay_el = self.render_overlay(cx);

        let left_panel = if show_left {
            let is_modified = self.store.is_modified(&self.params);
            let active_id = self.params.active_preset_id.as_deref();
            let active_is_custom =
                active_id.is_some_and(|id| self.store.find_custom(id).is_some());
            let active_name = active_id
                .and_then(|id| self.store.resolve_display(id))
                .map(|d| d.title)
                .unwrap_or_else(|| "Custom".to_string());
            let active_preset_label = if is_modified {
                format!("{active_name} *")
            } else {
                active_name
            };
            let grid_type_el = self.render_grid_type_section(cx);

            let ent_f = entity.clone();
            let ent_c = entity.clone();
            let ent_flt = entity.clone();
            let ent_a = entity.clone();
            let ent_p = entity.clone();
            let ent_exp1 = entity.clone();
            let ent_r = entity.clone();
            let ent_d = entity.clone();
            let ent_upd = entity.clone();
            let ent_sav = entity.clone();
            let ent_rev = entity.clone();
            let ent_menu = entity.clone();

            Some(render_looks_panel(
                LooksPanelState {
                    store: &self.store,
                    active_preset_id: active_id,
                    active_preset_label,
                    active_is_custom,
                    is_modified,
                    saved_flash: self.saved_flash,
                    menu_open: self.overlay == Overlay::PresetsMenu,
                    search: &self.look_search,
                    search_focused: self.focused_input == FocusedInput::LookSearch,
                    filter: self.look_filter,
                },
                LooksPanelCallbacks {
                    on_focus_search: Box::new(move |_win, cx| {
                        ent_f.update(cx, |s, cx| {
                            s.focused_input = FocusedInput::LookSearch;
                            s.compare_held = false;
                            cx.notify();
                        });
                    }),
                    on_clear_search: Box::new(move |_win, cx| {
                        ent_c.update(cx, |s, cx| {
                            s.look_search.clear();
                            cx.notify();
                        });
                    }),
                    on_filter: Box::new(move |f, _win, cx| {
                        ent_flt.update(cx, |s, cx| {
                            s.look_filter = f;
                            cx.notify();
                        });
                    }),
                    on_apply: Box::new(move |id, _win, cx| {
                        ent_a.update(cx, |s, cx| s.apply_preset_by_id(&id, cx));
                    }),
                    on_toggle_pin: Box::new(move |id, _win, cx| {
                        ent_p.update(cx, |s, cx| {
                            s.store.toggle_pin(&id);
                            s.persist_store();
                            cx.notify();
                        });
                    }),
                    on_export_one: Box::new(move |id, _win, cx| {
                        ent_exp1.update(cx, |s, cx| s.export_single_preset_dialog(id, cx));
                    }),
                    on_rename: Box::new(move |id, _win, cx| {
                        ent_r.update(cx, |s, cx| s.open_rename_preset(id, cx));
                    }),
                    on_delete: Box::new(move |id, _win, cx| {
                        ent_d.update(cx, |s, cx| {
                            s.store.delete_custom(&id);
                            if s.params.active_preset_id.as_deref() == Some(id.as_str()) {
                                s.params.active_preset_id = None;
                            }
                            s.persist_store();
                            cx.notify();
                        });
                    }),
                    on_update_active: Box::new(move |_win, cx| {
                        ent_upd.update(cx, |s, cx| s.update_active_custom_preset(cx));
                    }),
                    on_save_new: Box::new(move |_win, cx| {
                        ent_sav.update(cx, |s, cx| s.open_save_preset(cx));
                    }),
                    on_revert_active: Box::new(move |_win, cx| {
                        ent_rev.update(cx, |s, cx| s.revert_active_preset(cx));
                    }),
                    on_open_menu: Box::new(move |_win, cx| {
                        ent_menu.update(cx, |s, cx| {
                            if s.overlay == Overlay::PresetsMenu {
                                s.close_overlay_and_inputs();
                            } else {
                                s.overlay = Overlay::PresetsMenu;
                                s.focused_input = FocusedInput::None;
                                s.compare_held = false;
                            }
                            cx.notify();
                        });
                    }),
                },
                grid_type_el,
            ))
        } else {
            None
        };

        div()
            .relative()
            .track_focus(&self.focus_handle)
            .size_full()
            .bg(rgb(0x09090b))
            .text_color(rgb(0xf4f4f5))
            .flex()
            .flex_col()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _ev, _win, cx| {
                    if matches!(
                        this.focused_input,
                        FocusedInput::SliderEdit(_) | FocusedInput::LookSearch
                    ) {
                        this.focused_input = FocusedInput::None;
                        cx.notify();
                    }
                }),
            )
            .on_key_down(cx.listener(|this, ev: &KeyDownEvent, _win, cx| {
                this.handle_key_down(ev, cx);
            }))
            .on_key_up(cx.listener(|this, ev: &KeyUpEvent, _win, cx| {
                this.handle_key_up(ev, cx);
            }))
            .on_mouse_move(cx.listener(|this, ev: &MouseMoveEvent, _win, cx| {
                this.handle_mouse_move(ev, cx);
            }))
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|this, ev: &MouseUpEvent, _win, cx| {
                    this.handle_mouse_up(ev, cx);
                }),
            )
            .on_mouse_up_out(
                MouseButton::Left,
                cx.listener(|this, ev: &MouseUpEvent, _win, cx| {
                    this.handle_mouse_up(ev, cx);
                }),
            )
            .on_drop(cx.listener(|this, paths: &ExternalPaths, _win, cx| {
                this.drop_active = false;
                if let Some(first) = paths.paths().first() {
                    this.open_media_path(first.clone(), cx);
                }
            }))
            .when(!self.zen_mode, |el| el.child(self.render_top_bar(cx)))
            .child(
                div()
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .flex()
                    .when_some(left_panel, |el, panel| el.child(panel))
                    .child(self.render_canvas(cx))
                    .when(show_right, |el| el.child(self.render_right_inspector(cx))),
            )
            .when_some(overlay_el, |el, ov| el.child(ov))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base_rem_scale_is_five_percent_larger() {
        assert!((BASE_REM_PX - 16.8).abs() < 1e-4);
        assert!((BASE_REM_PX * UI_SCALE_DEFAULT - 16.8).abs() < 1e-4);
        assert!((BASE_REM_PX * 1.10 - 18.48).abs() < 1e-3);
    }

    #[test]
    fn ctrl_k_routing_avoids_duplicating_open_left_panel() {
        assert_eq!(resolve_ctrl_k_action(true, false), CtrlKAction::FocusLeftSearch);
        assert_eq!(resolve_ctrl_k_action(false, false), CtrlKAction::OpenPalette);
        assert_eq!(resolve_ctrl_k_action(true, true), CtrlKAction::OpenPalette);
        assert_eq!(resolve_ctrl_k_action(false, true), CtrlKAction::OpenPalette);
    }

    #[test]
    fn contextual_section_resets_anchor_to_active_preset() {
        let mut p = StudioParams::default();
        // Simulate saved CRT baseline (distinct from Editorial Color default)
        p.font_size = 8;
        p.line_height = 0.80;
        p.contrast = 1.80;
        p.bloom = 0.30;
        p.gamma = 1.10;
        p.render_mode = MaRenderMode::Tonal;
        let crt_baseline = SavedParams::from_studio(&p);

        // Freshly applied CRT: all 3 sections are clean!
        assert!(!section_color_dirty_vs(&p, &crt_baseline));
        assert!(!section_grid_dirty_vs(&p, &crt_baseline));
        assert!(!section_tone_dirty_vs(&p, &crt_baseline));

        // Tweak only contrast -> ONLY Tone is dirty
        p.contrast = 2.20;
        assert!(!section_color_dirty_vs(&p, &crt_baseline));
        assert!(!section_grid_dirty_vs(&p, &crt_baseline));
        assert!(section_tone_dirty_vs(&p, &crt_baseline));

        // Reset Tone -> restores CRT's 1.80, NOT Editorial Color's default
        apply_section_tone_reset(&mut p, &crt_baseline);
        assert!((p.contrast - 1.80).abs() < 1e-4);
        assert!(!section_tone_dirty_vs(&p, &crt_baseline));

        // Tweak only font_size -> ONLY Grid & Type is dirty; reset restores CRT's 8px
        p.font_size = 16;
        assert!(section_grid_dirty_vs(&p, &crt_baseline));
        assert!(!section_color_dirty_vs(&p, &crt_baseline));
        assert!(!section_tone_dirty_vs(&p, &crt_baseline));
        apply_section_grid_reset(&mut p, &crt_baseline, &[]);
        assert_eq!(p.font_size, 8);
        assert!(!section_grid_dirty_vs(&p, &crt_baseline));

        // Per-slider baseline lookup matches CRT
        assert!((slider_value_from_saved(SliderId::Contrast, &crt_baseline) - 1.80).abs() < 1e-4);
        assert_eq!(slider_value_from_saved(SliderId::FontSize, &crt_baseline), 8.0);
    }

    #[test]
    fn bare_key_shortcut_routing() {
        // Compare works on both images and videos, blocked on modifiers/overlays/inputs
        assert_eq!(resolve_bare_key_action("c", false, false, false), BareKeyAction::CompareHold);
        assert_eq!(resolve_bare_key_action("c", true, false, false), BareKeyAction::CompareHold);
        assert_eq!(resolve_bare_key_action("c", true, false, true), BareKeyAction::None); // Ctrl+C
        assert_eq!(resolve_bare_key_action("c", true, true, false), BareKeyAction::None); // input/overlay

        // Space works on videos ONLY
        assert_eq!(resolve_bare_key_action("space", false, false, false), BareKeyAction::None);
        assert_eq!(resolve_bare_key_action("space", true, false, false), BareKeyAction::TogglePlay);
        assert_eq!(resolve_bare_key_action("space", true, true, false), BareKeyAction::None);

        // Bare [ and ] navigate folder files; Ctrl+[ / Ctrl+] stay sidebar toggles
        assert_eq!(resolve_bare_key_action("[", false, false, false), BareKeyAction::PrevFile);
        assert_eq!(resolve_bare_key_action("]", true, false, false), BareKeyAction::NextFile);
        assert_eq!(resolve_bare_key_action("[", false, false, true), BareKeyAction::None);
        assert_eq!(resolve_bare_key_action("]", false, false, true), BareKeyAction::None);
        assert_eq!(resolve_bare_key_action("[", false, true, false), BareKeyAction::None);
        assert_eq!(resolve_bare_key_action("]", false, true, false), BareKeyAction::None);
    }
}
