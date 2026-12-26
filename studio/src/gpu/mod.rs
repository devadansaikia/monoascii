use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use bytemuck::{Pod, Zeroable};

use crate::ffi::{self, AtlasView, MaColorMode, MaConfig, MaFitMode, MaGravity, PreparedGridView};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BackendPref {
    Auto,
    Gpu,
    Cpu,
}

pub fn parse_backend_pref(raw: Option<&str>) -> BackendPref {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("cpu") => BackendPref::Cpu,
        Some("gpu") => BackendPref::Gpu,
        _ => BackendPref::Auto,
    }
}

pub fn backend_pref_from_env() -> BackendPref {
    let raw = std::env::var("MONOASCII_BACKEND").ok();
    parse_backend_pref(raw.as_deref())
}

/// Reject software rasterizers (Lavapipe/llvmpipe/SwiftShader) everywhere.
pub fn is_hardware_adapter(device_type: wgpu::DeviceType) -> bool {
    !matches!(device_type, wgpu::DeviceType::Cpu)
}

/// Vendor-neutral auto backend policy: prefer hardware GPUs (DiscreteGpu and IntegratedGpu),
/// rejecting software adapters (`DeviceType::Cpu`). Updated once Stage 3A-2 empirically beats CPU
/// end-to-end on integrated hardware.
pub fn is_auto_gpu_preferred(device_type: wgpu::DeviceType) -> bool {
    matches!(
        device_type,
        wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu
    )
}

#[derive(Clone, Debug)]
pub struct GpuAdapterInfo {
    pub name: String,
    pub backend: String,
    pub device_type: String,
}

#[derive(Copy, Clone, Debug, Default)]
pub struct GpuTiming {
    #[cfg_attr(not(test), allow(dead_code))]
    pub upload_ms: f64,
    #[cfg_attr(not(test), allow(dead_code))]
    pub prep_ms: f64,
    #[cfg_attr(not(test), allow(dead_code))]
    pub match_ms: f64,
    #[cfg_attr(not(test), allow(dead_code))]
    pub blit_ms: f64,
    #[cfg_attr(not(test), allow(dead_code))]
    pub readback_ms: f64,
    pub total_ms: f64,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct BlitParams {
    out_w: u32,
    out_h: u32,
    cols: u32,
    rows: u32,
    cell_w: u32,
    cell_h: u32,
    pad_x: i32,
    pad_y: i32,
    grid_w: u32,
    grid_h: u32,
    bloom_w: u32,
    bloom_h: u32,
    color_mode: u32,
    light_theme: u32,
    px_is_rgba: u32,
    has_bloom: u32,
    bg_r: u32,
    bg_g: u32,
    bg_b: u32,
    bg_bgra: u32,
    bg_lr: f32,
    bg_lg: f32,
    bg_lb: f32,
    color_sat: f32,
    bloom_amt: f32,
    bloom_toe: f32,
    vignette: f32,
    _pad1: f32,
    s2l: [[f32; 4]; 64],
    mask_gain: [[f32; 4]; 64],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct PrepParams {
    sw: u32,
    sh: u32,
    grid_w: u32,
    grid_h: u32,
    cols: u32,
    rows: u32,
    cell_w: u32,
    cell_h: u32,
    mode: u32,
    color_mode: u32,
    auto_tone: u32,
    invert: u32,
    light_theme: u32,
    is_1to1: u32,
    need_fit_rgb: u32,
    fit_contain: u32,
    glyph_count: u32,
    n_calm: u32,
    hist_step: u32,
    paper_step: u32,
    bw_paper: u32,
    bh_paper: u32,
    bw_ink: u32,
    bh_ink: u32,
    bg_r: u32,
    bg_g: u32,
    bg_b: u32,
    fg_r: u32,
    fg_g: u32,
    fg_b: u32,
    sx0: f32,
    sy0: f32,
    s_span_w: f32,
    s_span_h: f32,
    dx0: f32,
    dy0: f32,
    d_span_w: f32,
    d_span_h: f32,
    inv_sx: f32,
    rad_x: f32,
    inv_sy: f32,
    rad_y: f32,
    contrast: f32,
    brightness: f32,
    gamma: f32,
    clahe: f32,
    sharpness: f32,
    dither: f32,
    shape_weight: f32,
    edge_weight: f32,
    tone_floor: f32,
    edge_boost: f32,
    black_floor: f32,
    edge_focus: f32,
    color_sat: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
    _pad3: f32,
    _pad4: f32,
    s2l: [[f32; 4]; 64],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct GlyphData {
    d_u: [f32; 4],
    meta: [f32; 4],
    hog: [[f32; 4]; 4],
    sh_m: [[f32; 4]; 3],
    sh_0: [[f32; 4]; 3],
    sh_p: [[f32; 4]; 3],
}

const TONE_META_BYTES: u64 = (16 * 256 + 4 * 256 + 8 + 1024) as u64 * 4;
const CLAHE_BUF_BYTES: u64 = (6 * 128 * 8 + 48 + 16) as u64 * 4;

fn debug_log(msg: &str) {
    if std::env::var_os("MONOASCII_DEBUG").is_some() {
        eprintln!("[gpu] {msg}");
    }
}

fn srgb_u8_to_lin(u: u8) -> f32 {
    let c = (u as f32) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn build_luts() -> ([[f32; 4]; 64], [[f32; 4]; 64], [[f32; 4]; 64]) {
    let mut s2l = [[0.0f32; 4]; 64];
    let mut mg_dark = [[0.0f32; 4]; 64];
    let mut mg_light = [[0.0f32; 4]; 64];
    for i in 0..256usize {
        s2l[i >> 2][i & 3] = srgb_u8_to_lin(i as u8);
        if i >= 2 {
            let max_c = (i as f32) / 255.0;
            let lift_d = (max_c.powf(0.36) * 1.08).clamp(0.35, 1.0);
            let lift_l = max_c.powf(1.10).clamp(0.0, 0.85);
            mg_dark[i >> 2][i & 3] = (lift_d / max_c) / 255.0;
            mg_light[i >> 2][i & 3] = (lift_l / max_c) / 255.0;
        }
    }
    (s2l, mg_dark, mg_light)
}

fn resolve_color_sat(cfg: &MaConfig) -> f32 {
    if cfg.color_sat >= 0.0 {
        cfg.color_sat.clamp(0.0, 2.0)
    } else {
        match cfg.color_mode {
            MaColorMode::Vivid | MaColorMode::Mask => 1.15,
            MaColorMode::None => 0.0,
        }
    }
}

fn resolve_focus(cfg: &MaConfig) -> (f32, f32) {
    let (mut fx, mut fy) = (0.5f32, 0.5f32);
    match cfg.gravity {
        MaGravity::Top => fy = 0.0,
        MaGravity::Bottom => fy = 1.0,
        MaGravity::Left => fx = 0.0,
        MaGravity::Right => fx = 1.0,
        MaGravity::Center => {}
    }
    if cfg.focus_x >= 0.0 && cfg.focus_x <= 1.0 {
        fx = cfg.focus_x;
    }
    if cfg.focus_y >= 0.0 && cfg.focus_y <= 1.0 {
        fy = cfg.focus_y;
    }
    (fx, fy)
}

fn is_source_opaque(src_rgba: &[u8]) -> bool {
    let total_px = src_rgba.len() / 4;
    if total_px == 0 {
        return true;
    }
    let step = (total_px / 1024).max(1);
    let mut i = 0usize;
    while i < total_px {
        if src_rgba[i * 4 + 3] < 250 {
            return false;
        }
        i += step;
    }
    true
}

fn div_ceil_u32(n: u32, d: u32) -> u32 {
    n.div_ceil(d).max(1)
}

/// Shared hardware GPU device + compiled strict-baseline WGSL pipelines (`Features::empty()`,
/// `Limits::default()`, `Backends::PRIMARY`).
pub struct GpuDevice {
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: GpuAdapterInfo,
    unhealthy: AtomicBool,
    // Precomputed LUTs
    s2l: [[f32; 4]; 64],
    mg_dark: [[f32; 4]; 64],
    mg_light: [[f32; 4]; 64],
    // Shared sampler (linear, clamp-to-edge)
    bloom_sampler: wgpu::Sampler,
    // Blit + bloom pipelines & layout
    blit_bgl: wgpu::BindGroupLayout,
    p_blit_srgb: wgpu::ComputePipeline,
    p_blit_lin_down: wgpu::ComputePipeline,
    p_bloom_h: wgpu::ComputePipeline,
    p_bloom_v: wgpu::ComputePipeline,
    p_bloom_comp: wgpu::ComputePipeline,
    // Prep pipelines & layout
    prep_bgl: wgpu::BindGroupLayout,
    p_clear_hists: wgpu::ComputePipeline,
    p_luma_1to1: wgpu::ComputePipeline,
    p_resample_h: wgpu::ComputePipeline,
    p_resample_v: wgpu::ComputePipeline,
    p_tone_params: wgpu::ComputePipeline,
    p_clahe_tiles: wgpu::ComputePipeline,
    p_clahe_apply: wgpu::ComputePipeline,
    p_blur_scharr: wgpu::ComputePipeline,
    p_ink_hists: wgpu::ComputePipeline,
    p_ink_params: wgpu::ComputePipeline,
    p_ink_finalize: wgpu::ComputePipeline,
    p_edge_blur1: wgpu::ComputePipeline,
    p_edge_blur2: wgpu::ComputePipeline,
    // Match pipeline & layout
    match_bgl: wgpu::BindGroupLayout,
    p_match_cells: wgpu::ComputePipeline,
}

fn buf_entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn compile_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    entry_point: &str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module,
        entry_point: Some(entry_point),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

fn init_gpu_device(pref: BackendPref) -> Result<Arc<GpuDevice>, String> {
    if pref == BackendPref::Cpu {
        return Err("disabled via MONOASCII_BACKEND=cpu".to_string());
    }

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::PRIMARY,
        flags: wgpu::InstanceFlags::empty(),
        memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
        backend_options: wgpu::BackendOptions::default(),
        display: None,
    });

    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }))
    .map_err(|e| format!("no compatible GPU adapter: {e}"))?;

    let raw_info = adapter.get_info();
    if !is_hardware_adapter(raw_info.device_type) {
        return Err(format!(
            "rejecting software adapter '{}' ({:?})",
            raw_info.name, raw_info.device_type
        ));
    }
    if pref == BackendPref::Auto && !is_auto_gpu_preferred(raw_info.device_type) {
        return Err(format!(
            "adapter '{}' ({:?}) skipped in auto mode (set MONOASCII_BACKEND=gpu to force)",
            raw_info.name, raw_info.device_type
        ));
    }

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("monoascii-gpu"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        trace: wgpu::Trace::Off,
        default_queue: Default::default(),
    }))
    .map_err(|e| format!("request_device failed: {e}"))?;

    let (s2l, mg_dark, mg_light) = build_luts();
    let info = GpuAdapterInfo {
        name: raw_info.name.clone(),
        backend: format!("{:?}", raw_info.backend),
        device_type: format!("{:?}", raw_info.device_type),
    };

    // Guard shader compile + pipeline creation with validation error scope (zero panics).
    let scope_v = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let scope_o = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);

    let blit_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("blit_bloom"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/blit_bloom.wgsl").into()),
    });
    let prep_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("prep"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/prep.wgsl").into()),
    });
    let match_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("match"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/match.wgsl").into()),
    });

    let blit_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("blit_bgl"),
        entries: &[
            buf_entry(0, wgpu::BufferBindingType::Uniform),
            buf_entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
            buf_entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
            buf_entry(3, wgpu::BufferBindingType::Storage { read_only: true }),
            buf_entry(4, wgpu::BufferBindingType::Storage { read_only: false }),
            buf_entry(5, wgpu::BufferBindingType::Storage { read_only: false }),
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 7,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: wgpu::TextureFormat::Rgba16Float,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 8,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    });

    let prep_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("prep_bgl"),
        entries: &[
            buf_entry(0, wgpu::BufferBindingType::Uniform),
            buf_entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
            buf_entry(2, wgpu::BufferBindingType::Storage { read_only: false }),
            buf_entry(3, wgpu::BufferBindingType::Storage { read_only: false }),
            buf_entry(4, wgpu::BufferBindingType::Storage { read_only: false }),
            buf_entry(5, wgpu::BufferBindingType::Storage { read_only: false }),
            buf_entry(6, wgpu::BufferBindingType::Storage { read_only: false }),
            buf_entry(7, wgpu::BufferBindingType::Storage { read_only: false }),
            buf_entry(8, wgpu::BufferBindingType::Storage { read_only: false }),
        ],
    });

    let match_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("match_bgl"),
        entries: &[
            buf_entry(0, wgpu::BufferBindingType::Uniform),
            buf_entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
            buf_entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
            buf_entry(3, wgpu::BufferBindingType::Storage { read_only: true }),
            buf_entry(4, wgpu::BufferBindingType::Storage { read_only: true }),
            buf_entry(5, wgpu::BufferBindingType::Storage { read_only: true }),
            buf_entry(6, wgpu::BufferBindingType::Storage { read_only: true }),
            buf_entry(7, wgpu::BufferBindingType::Storage { read_only: false }),
            buf_entry(8, wgpu::BufferBindingType::Storage { read_only: true }),
        ],
    });

    let blit_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("blit_pl"),
        bind_group_layouts: &[Some(&blit_bgl)],
        immediate_size: 0,
    });
    let prep_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("prep_pl"),
        bind_group_layouts: &[Some(&prep_bgl)],
        immediate_size: 0,
    });
    let match_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("match_pl"),
        bind_group_layouts: &[Some(&match_bgl)],
        immediate_size: 0,
    });

    let p_blit_srgb = compile_pipeline(&device, "blit_srgb", &blit_pl, &blit_mod, "blit_srgb_bgra");
    let p_blit_lin_down =
        compile_pipeline(&device, "blit_lin_down", &blit_pl, &blit_mod, "blit_lin_down");
    let p_bloom_h = compile_pipeline(&device, "bloom_h", &blit_pl, &blit_mod, "bloom_blur_h");
    let p_bloom_v = compile_pipeline(&device, "bloom_v", &blit_pl, &blit_mod, "bloom_blur_v");
    let p_bloom_comp =
        compile_pipeline(&device, "bloom_comp", &blit_pl, &blit_mod, "bloom_composite_bgra");

    let p_clear_hists = compile_pipeline(&device, "clear_hists", &prep_pl, &prep_mod, "clear_hists");
    let p_luma_1to1 = compile_pipeline(&device, "luma_1to1", &prep_pl, &prep_mod, "luma_1to1_hist");
    let p_resample_h = compile_pipeline(&device, "resample_h", &prep_pl, &prep_mod, "resample_h");
    let p_resample_v =
        compile_pipeline(&device, "resample_v", &prep_pl, &prep_mod, "resample_v_luma_hist");
    let p_tone_params =
        compile_pipeline(&device, "tone_params", &prep_pl, &prep_mod, "compute_tone_params");
    let p_clahe_tiles = compile_pipeline(&device, "clahe_tiles", &prep_pl, &prep_mod, "clahe_tiles");
    let p_clahe_apply =
        compile_pipeline(&device, "clahe_apply", &prep_pl, &prep_mod, "clahe_tone_apply");
    let p_blur_scharr =
        compile_pipeline(&device, "blur_scharr", &prep_pl, &prep_mod, "blur_scharr_ink");
    let p_ink_hists = compile_pipeline(&device, "ink_hists", &prep_pl, &prep_mod, "ink_hists");
    let p_ink_params = compile_pipeline(&device, "ink_params", &prep_pl, &prep_mod, "ink_params");
    let p_ink_finalize =
        compile_pipeline(&device, "ink_finalize", &prep_pl, &prep_mod, "ink_finalize");
    let p_edge_blur1 = compile_pipeline(&device, "edge_blur1", &prep_pl, &prep_mod, "edge_dog_blur1");
    let p_edge_blur2 =
        compile_pipeline(&device, "edge_blur2", &prep_pl, &prep_mod, "edge_dog_blur2_finalize");

    let p_match_cells = compile_pipeline(&device, "match_cells", &match_pl, &match_mod, "match_cells");

    let bloom_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("bloom_sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Nearest,
        ..Default::default()
    });

    if let Some(err) = pollster::block_on(scope_o.pop()) {
        return Err(format!("GPU OOM during init: {err}"));
    }
    let gpu_err = pollster::block_on(scope_v.pop());
    if let Some(err) = gpu_err {
        for (name, m) in [("blit_bloom", &blit_mod), ("prep", &prep_mod), ("match", &match_mod)] {
            let info = pollster::block_on(m.get_compilation_info());
            for msg in info.messages {
                eprintln!("[gpu-wgsl:{name}] {:?}: {}", msg.message_type, msg.message);
            }
        }
        return Err(format!("GPU validation error during init: {err}"));
    }

    let gpu = Arc::new(GpuDevice {
        device,
        queue,
        info,
        unhealthy: AtomicBool::new(false),
        s2l,
        mg_dark,
        mg_light,
        bloom_sampler,
        blit_bgl,
        p_blit_srgb,
        p_blit_lin_down,
        p_bloom_h,
        p_bloom_v,
        p_bloom_comp,
        prep_bgl,
        p_clear_hists,
        p_luma_1to1,
        p_resample_h,
        p_resample_v,
        p_tone_params,
        p_clahe_tiles,
        p_clahe_apply,
        p_blur_scharr,
        p_ink_hists,
        p_ink_params,
        p_ink_finalize,
        p_edge_blur1,
        p_edge_blur2,
        match_bgl,
        p_match_cells,
    });

    let g_err = Arc::downgrade(&gpu);
    gpu.device.on_uncaptured_error(Arc::new(move |err| {
        debug_log(&format!("uncaptured wgpu error, falling back to CPU: {err}"));
        if let Some(g) = g_err.upgrade() {
            g.unhealthy.store(true, Ordering::Relaxed);
        }
    }));

    debug_log(&format!(
        "ready: {} ({}, {})",
        gpu.info.name, gpu.info.backend, gpu.info.device_type
    ));
    Ok(gpu)
}

static SHARED_GPU: OnceLock<Option<Arc<GpuDevice>>> = OnceLock::new();

pub fn shared_gpu() -> Option<Arc<GpuDevice>> {
    SHARED_GPU
        .get_or_init(|| match init_gpu_device(backend_pref_from_env()) {
            Ok(g) => Some(g),
            Err(reason) => {
                debug_log(&format!("fallback to CPU: {reason}"));
                None
            }
        })
        .clone()
}

pub fn gpu_is_active() -> bool {
    shared_gpu().is_some_and(|g| !g.unhealthy.load(Ordering::Relaxed))
}

fn make_buf(dev: &wgpu::Device, label: &str, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    dev.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16).div_ceil(4) * 4,
        usage,
        mapped_at_creation: false,
    })
}

fn make_bloom_tex(dev: &wgpu::Device, label: &str, w: u32, h: u32) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = dev.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: w.max(1),
            height: h.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn pack_glyph_data_and_orders(view: &AtlasView<'_>) -> (Vec<GlyphData>, Vec<u32>, u32) {
    let ng = view.glyphs.len();
    let mut gdata = Vec::with_capacity(ng);
    let mut sorted_idx: Vec<u32> = (0..ng as u32).collect();
    let mut sorted_pure: Vec<u32> = (0..ng as u32).collect();
    let mut calm_idx: Vec<u32> = Vec::with_capacity(ng);

    for (i, g) in view.glyphs.iter().enumerate() {
        let mut sh_m = [[0.0f32; 4]; 3];
        let mut sh_0 = [[0.0f32; 4]; 3];
        let mut sh_p = [[0.0f32; 4]; 3];
        for v in 0..3 {
            sh_m[v] = [
                g.shape_sh[0][v * 4],
                g.shape_sh[0][v * 4 + 1],
                g.shape_sh[0][v * 4 + 2],
                g.shape_sh[0][v * 4 + 3],
            ];
            sh_0[v] = [
                g.shape_sh[1][v * 4],
                g.shape_sh[1][v * 4 + 1],
                g.shape_sh[1][v * 4 + 2],
                g.shape_sh[1][v * 4 + 3],
            ];
            sh_p[v] = [
                g.shape_sh[2][v * 4],
                g.shape_sh[2][v * 4 + 1],
                g.shape_sh[2][v * 4 + 2],
                g.shape_sh[2][v * 4 + 3],
            ];
        }
        let mut hog = [[0.0f32; 4]; 4];
        for q in 0..4 {
            hog[q] = [
                g.hog16[q * 4],
                g.hog16[q * 4 + 1],
                g.hog16[q * 4 + 2],
                g.hog16[q * 4 + 3],
            ];
        }
        gdata.push(GlyphData {
            d_u: [g.density, g.pure_density, g.ux, g.uy],
            meta: [g.coherence, if g.shading_safe { 1.0 } else { 0.0 }, 0.0, 0.0],
            hog,
            sh_m,
            sh_0,
            sh_p,
        });
        if i == 0 || g.shading_safe {
            calm_idx.push(i as u32);
        }
    }
    if calm_idx.len() < 2 {
        calm_idx = (0..ng as u32).collect();
    }
    sorted_idx.sort_by(|&a, &b| {
        view.glyphs[a as usize]
            .density
            .total_cmp(&view.glyphs[b as usize].density)
    });
    sorted_pure.sort_by(|&a, &b| {
        view.glyphs[a as usize]
            .pure_density
            .total_cmp(&view.glyphs[b as usize].pure_density)
    });
    calm_idx.sort_by(|&a, &b| {
        view.glyphs[a as usize]
            .pure_density
            .total_cmp(&view.glyphs[b as usize].pure_density)
    });
    let n_calm = calm_idx.len() as u32;
    let mut orders = Vec::with_capacity(ng * 2 + calm_idx.len());
    orders.extend_from_slice(&sorted_idx);
    orders.extend_from_slice(&sorted_pure);
    orders.extend_from_slice(&calm_idx);
    (gdata, orders, n_calm)
}

/// Persistent per-worker GPU resource cache (zero buffer/texture churn on steady-state playback).
pub struct GpuSession {
    gpu: Arc<GpuDevice>,
    // Uniform buffers
    blit_params_buf: wgpu::Buffer,
    prep_params_buf: wgpu::Buffer,
    // Fixed-size prep state buffers
    tone_meta_buf: wgpu::Buffer,
    clahe_buf: wgpu::Buffer,
    // Cached atlas buffers (keyed on atlas_gen; tracked separately from hybrid blit atlas)
    atlas_gen: u64,
    full_atlas_gen: u64,
    glyph_count: u32,
    n_calm: u32,
    atlas_buf: wgpu::Buffer,
    atlas_cap: u64,
    zone_w_buf: wgpu::Buffer,
    zone_w_cap: u64,
    glyph_buf: wgpu::Buffer,
    glyph_cap: u64,
    order_buf: wgpu::Buffer,
    order_cap: u64,
    // Resolution-keyed buffers
    src_buf: wgpu::Buffer,
    src_cap: u64,
    tmp_ya_buf: wgpu::Buffer,
    tmp_ya_cap: u64,
    fit_luma_buf: wgpu::Buffer,
    fit_luma_cap: u64,
    fit_rgb_buf: wgpu::Buffer,
    fit_rgb_cap: u64,
    work_a_buf: wgpu::Buffer,
    work_a_cap: u64,
    ink_edge_buf: wgpu::Buffer,
    ink_edge_cap: u64,
    cells_buf: wgpu::Buffer,
    cells_cap: u64,
    lin_buf: wgpu::Buffer,
    lin_cap: u64,
    out_buf: wgpu::Buffer,
    out_cap: u64,
    read_buf: wgpu::Buffer,
    read_cap: u64,
    bloom_w: u32,
    bloom_h: u32,
    _bloom_tex_a: wgpu::Texture,
    bloom_view_a: wgpu::TextureView,
    _bloom_tex_b: wgpu::Texture,
    bloom_view_b: wgpu::TextureView,
    // CPU staging vec for hybrid cell packing
    cell_pack_scratch: Vec<[u32; 2]>,
    // Cached BindGroups
    bg_version: u64,
    // Cached full-pipeline bind groups
    full_bg_key: (u64, bool, bool), // (buf_version, use_src_as_px, _unused)
    bg_prep: Option<wgpu::BindGroup>,
    bg_match: Option<wgpu::BindGroup>,
    bg_blit_ab: Option<wgpu::BindGroup>,
    bg_blit_ba: Option<wgpu::BindGroup>,
    hybrid_src_buf: wgpu::Buffer,
    hybrid_src_cap: u64,
}

impl GpuSession {
    pub fn new(gpu: Arc<GpuDevice>) -> Self {
        let d = &gpu.device;
        let rw = wgpu::BufferUsages::STORAGE;
        let rw_copy = rw | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let ro_copy = rw | wgpu::BufferUsages::COPY_DST;
        let (bloom_tex_a, bloom_view_a) = make_bloom_tex(d, "bloom_a", 16, 16);
        let (bloom_tex_b, bloom_view_b) = make_bloom_tex(d, "bloom_b", 16, 16);
        Self {
            blit_params_buf: make_buf(
                d,
                "blit_params",
                std::mem::size_of::<BlitParams>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            prep_params_buf: make_buf(
                d,
                "prep_params",
                std::mem::size_of::<PrepParams>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            tone_meta_buf: make_buf(d, "tone_meta", TONE_META_BYTES, rw_copy),
            clahe_buf: make_buf(d, "clahe_buf", CLAHE_BUF_BYTES, rw_copy),
            atlas_gen: u64::MAX,
            full_atlas_gen: u64::MAX,
            glyph_count: 0,
            n_calm: 0,
            atlas_buf: make_buf(d, "atlas", 64, ro_copy),
            atlas_cap: 64,
            zone_w_buf: make_buf(d, "zone_w", 64, ro_copy),
            zone_w_cap: 64,
            glyph_buf: make_buf(d, "glyphs", 256, ro_copy),
            glyph_cap: 256,
            order_buf: make_buf(d, "orders", 256, ro_copy),
            order_cap: 256,
            src_buf: make_buf(d, "src_rgba", 64, ro_copy),
            src_cap: 64,
            tmp_ya_buf: make_buf(d, "tmp_ya", 64, rw),
            tmp_ya_cap: 64,
            fit_luma_buf: make_buf(d, "fit_luma", 64, rw),
            fit_luma_cap: 64,
            fit_rgb_buf: make_buf(d, "fit_rgb", 64, rw),
            fit_rgb_cap: 64,
            work_a_buf: make_buf(d, "work_a", 64, rw),
            work_a_cap: 64,
            ink_edge_buf: make_buf(d, "ink_edge", 64, rw),
            ink_edge_cap: 64,
            cells_buf: make_buf(d, "cells", 64, rw_copy),
            cells_cap: 64,
            lin_buf: make_buf(d, "lin_buf", 64, rw),
            lin_cap: 64,
            out_buf: make_buf(d, "out_bgra", 64, rw_copy),
            out_cap: 64,
            read_buf: make_buf(
                d,
                "read_bgra",
                64,
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            ),
            read_cap: 64,
            bloom_w: 16,
            bloom_h: 16,
            _bloom_tex_a: bloom_tex_a,
            bloom_view_a,
            _bloom_tex_b: bloom_tex_b,
            bloom_view_b,
            cell_pack_scratch: Vec::new(),
            bg_version: 1,
            full_bg_key: (0, false, false),
            bg_prep: None,
            bg_match: None,
            bg_blit_ab: None,
            bg_blit_ba: None,
            hybrid_src_buf: make_buf(d, "hybrid_src", 64, ro_copy),
            hybrid_src_cap: 64,
            gpu,
        }
    }

    pub fn is_healthy(&self) -> bool {
        !self.gpu.unhealthy.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub fn adapter_info(&self) -> &GpuAdapterInfo {
        &self.gpu.info
    }

    fn grow_buf(
        dev: &wgpu::Device,
        buf: &mut wgpu::Buffer,
        cap: &mut u64,
        need: u64,
        label: &str,
        usage: wgpu::BufferUsages,
        changed: &mut bool,
    ) {
        let aligned = need.max(64).div_ceil(4) * 4;
        if aligned > *cap {
            *buf = make_buf(dev, label, aligned, usage);
            *cap = aligned;
            *changed = true;
        }
    }

    fn ensure_atlas(&mut self, atlas: &AtlasView<'_>) -> Result<bool, String> {
        if self.full_atlas_gen == atlas.atlas_gen && self.atlas_gen == atlas.atlas_gen {
            return Ok(false);
        }
        let d = &self.gpu.device;
        let q = &self.gpu.queue;
        let ro_copy = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let mut changed = false;

        let scope_o = d.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let scope_v = d.push_error_scope(wgpu::ErrorFilter::Validation);

        let atlas_bytes = atlas.pack_atlas_u8();
        Self::grow_buf(d, &mut self.atlas_buf, &mut self.atlas_cap, atlas_bytes.len() as u64, "atlas", ro_copy, &mut changed);
        q.write_buffer(&self.atlas_buf, 0, &atlas_bytes);

        let zw = atlas.pack_zone_weights_vec4();
        let zw_bytes: &[u8] = bytemuck::cast_slice(&zw);
        Self::grow_buf(d, &mut self.zone_w_buf, &mut self.zone_w_cap, zw_bytes.len() as u64, "zone_w", ro_copy, &mut changed);
        q.write_buffer(&self.zone_w_buf, 0, zw_bytes);

        let (gdata, orders, n_calm) = pack_glyph_data_and_orders(atlas);
        let g_bytes: &[u8] = bytemuck::cast_slice(&gdata);
        Self::grow_buf(d, &mut self.glyph_buf, &mut self.glyph_cap, g_bytes.len() as u64, "glyphs", ro_copy, &mut changed);
        q.write_buffer(&self.glyph_buf, 0, g_bytes);

        let o_bytes: &[u8] = bytemuck::cast_slice(&orders);
        Self::grow_buf(d, &mut self.order_buf, &mut self.order_cap, o_bytes.len() as u64, "orders", ro_copy, &mut changed);
        q.write_buffer(&self.order_buf, 0, o_bytes);

        if let Some(err) = pollster::block_on(scope_v.pop()) {
            self.gpu.unhealthy.store(true, Ordering::Relaxed);
            return Err(format!("atlas upload validation error: {err}"));
        }
        if let Some(err) = pollster::block_on(scope_o.pop()) {
            self.gpu.unhealthy.store(true, Ordering::Relaxed);
            return Err(format!("atlas upload OOM: {err}"));
        }

        self.atlas_gen = atlas.atlas_gen;
        self.full_atlas_gen = atlas.atlas_gen;
        self.glyph_count = atlas.glyphs.len() as u32;
        self.n_calm = n_calm;
        if changed {
            self.bg_version = self.bg_version.wrapping_add(1);
        }
        Ok(changed)
    }

    fn ensure_full_buffers(
        &mut self,
        sw: u32,
        sh: u32,
        grid_w: u32,
        grid_h: u32,
        out_w: u32,
        out_h: u32,
        ncells: u64,
        need_lin: bool,
        need_fit_rgb: bool,
        is_1to1: bool,
    ) -> Result<(), String> {
        let d = &self.gpu.device;
        let rw = wgpu::BufferUsages::STORAGE;
        let rw_copy = rw | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let ro_copy = rw | wgpu::BufferUsages::COPY_DST;
        let mut changed = false;

        let scope_o = d.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let scope_v = d.push_error_scope(wgpu::ErrorFilter::Validation);

        let src_bytes = (sw as u64) * (sh as u64) * 4;
        let gpx = (grid_w as u64) * (grid_h as u64);
        let opx = (out_w as u64) * (out_h as u64);
        let tmp_ya_bytes = gpx.max((grid_w as u64) * (sh as u64)) * 4;
        let fit_rgb_bytes = if need_fit_rgb { gpx * 4 } else { 64 };
        let lin_bytes = if need_lin { opx * 8 } else { 64 };
        let out_bytes = opx * 4;

        Self::grow_buf(d, &mut self.src_buf, &mut self.src_cap, src_bytes, "src_rgba", ro_copy, &mut changed);
        Self::grow_buf(d, &mut self.tmp_ya_buf, &mut self.tmp_ya_cap, tmp_ya_bytes, "tmp_ya", rw, &mut changed);
        Self::grow_buf(d, &mut self.fit_luma_buf, &mut self.fit_luma_cap, gpx * 4, "fit_luma", rw, &mut changed);
        Self::grow_buf(d, &mut self.fit_rgb_buf, &mut self.fit_rgb_cap, fit_rgb_bytes, "fit_rgb", rw, &mut changed);
        Self::grow_buf(d, &mut self.work_a_buf, &mut self.work_a_cap, gpx * 4, "work_a", rw, &mut changed);
        Self::grow_buf(d, &mut self.ink_edge_buf, &mut self.ink_edge_cap, gpx * 4, "ink_edge", rw, &mut changed);
        Self::grow_buf(d, &mut self.cells_buf, &mut self.cells_cap, ncells * 8, "cells", rw_copy, &mut changed);
        Self::grow_buf(d, &mut self.lin_buf, &mut self.lin_cap, lin_bytes, "lin_buf", rw, &mut changed);
        Self::grow_buf(d, &mut self.out_buf, &mut self.out_cap, out_bytes, "out_bgra", rw_copy, &mut changed);
        Self::grow_buf(
            d,
            &mut self.read_buf,
            &mut self.read_cap,
            out_bytes,
            "read_bgra",
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            &mut changed,
        );

        let bw = out_w.div_ceil(2).max(1);
        let bh = out_h.div_ceil(2).max(1);
        if need_lin && (bw > self.bloom_w || bh > self.bloom_h) {
            let (ta, va) = make_bloom_tex(d, "bloom_a", bw, bh);
            let (tb, vb) = make_bloom_tex(d, "bloom_b", bw, bh);
            self._bloom_tex_a = ta;
            self.bloom_view_a = va;
            self._bloom_tex_b = tb;
            self.bloom_view_b = vb;
            self.bloom_w = bw;
            self.bloom_h = bh;
            changed = true;
        }

        if let Some(err) = pollster::block_on(scope_v.pop()) {
            self.gpu.unhealthy.store(true, Ordering::Relaxed);
            return Err(format!("GPU buffer validation error: {err}"));
        }
        if let Some(err) = pollster::block_on(scope_o.pop()) {
            self.gpu.unhealthy.store(true, Ordering::Relaxed);
            return Err(format!("GPU buffer OOM: {err}"));
        }

        if changed {
            self.bg_version = self.bg_version.wrapping_add(1);
        }
        let key = (self.bg_version, is_1to1, false);
        if self.full_bg_key != key {
            let px_buf = if is_1to1 { &self.src_buf } else { &self.fit_rgb_buf };
            self.bg_prep = Some(d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_prep"),
                layout: &self.gpu.prep_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.prep_params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: self.src_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: self.tmp_ya_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: self.fit_luma_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: self.fit_rgb_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: self.tone_meta_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: self.clahe_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: self.work_a_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: self.ink_edge_buf.as_entire_binding() },
                ],
            }));
            self.bg_match = Some(d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_match"),
                layout: &self.gpu.match_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.prep_params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: self.ink_edge_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: self.fit_luma_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: px_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: self.glyph_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: self.zone_w_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: self.clahe_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: self.cells_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: self.order_buf.as_entire_binding() },
                ],
            }));
            self.bg_blit_ab = Some(d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_blit_ab"),
                layout: &self.gpu.blit_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.blit_params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: self.cells_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: self.atlas_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: px_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: self.lin_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: self.out_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&self.bloom_view_a) },
                    wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&self.bloom_view_b) },
                    wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::Sampler(&self.gpu.bloom_sampler) },
                ],
            }));
            self.bg_blit_ba = Some(d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_blit_ba"),
                layout: &self.gpu.blit_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.blit_params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: self.cells_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: self.atlas_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: px_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: self.lin_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: self.out_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&self.bloom_view_b) },
                    wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&self.bloom_view_a) },
                    wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::Sampler(&self.gpu.bloom_sampler) },
                ],
            }));
            self.full_bg_key = key;
        }
        Ok(())
    }

    fn build_uniforms(
        &self,
        src_w: u32,
        src_h: u32,
        out_w: u32,
        out_h: u32,
        cols: u32,
        rows: u32,
        cell_w: u32,
        cell_h: u32,
        is_1to1: bool,
        is_opaque: bool,
        cfg: &MaConfig,
    ) -> (PrepParams, BlitParams, bool, bool) {
        let grid_w = cols * cell_w;
        let grid_h = rows * cell_h;
        let pad_x = ((out_w as i32) - (grid_w as i32)) / 2;
        let pad_y = ((out_h as i32) - (grid_h as i32)) / 2;
        let (focus_x, focus_y) = resolve_focus(cfg);

        let (mut sx0, mut sy0, mut s_span_w, mut s_span_h) = (0.0f64, 0.0f64, src_w as f64, src_h as f64);
        let (mut dx0, mut dy0, mut d_span_w, mut d_span_h) = (0.0f64, 0.0f64, grid_w as f64, grid_h as f64);
        if cfg.fit == MaFitMode::Cover {
            let scale = ((grid_w as f64) / (src_w as f64)).max((grid_h as f64) / (src_h as f64));
            s_span_w = (grid_w as f64) / scale;
            s_span_h = (grid_h as f64) / scale;
            sx0 = (((src_w as f64) - s_span_w) * (focus_x as f64)).clamp(0.0, (src_w as f64) - s_span_w);
            sy0 = (((src_h as f64) - s_span_h) * (focus_y as f64)).clamp(0.0, (src_h as f64) - s_span_h);
        } else if cfg.fit == MaFitMode::Contain {
            let scale = ((grid_w as f64) / (src_w as f64)).min((grid_h as f64) / (src_h as f64));
            d_span_w = (src_w as f64) * scale;
            d_span_h = (src_h as f64) * scale;
            dx0 = ((grid_w as f64) - d_span_w) * (focus_x as f64);
            dy0 = ((grid_h as f64) - d_span_h) * (focus_y as f64);
        }
        let step_x = s_span_w / d_span_w;
        let inv_sx = if step_x > 1.0 { 1.0 / step_x } else { 1.0 };
        let rad_x = 2.0 / inv_sx;
        let step_y = s_span_h / d_span_h;
        let inv_sy = if step_y > 1.0 { 1.0 / step_y } else { 1.0 };
        let rad_y = 2.0 / inv_sy;

        let fg_l = (0.2126 * cfg.fg[0] as f32 + 0.7152 * cfg.fg[1] as f32 + 0.0722 * cfg.fg[2] as f32) / 255.0;
        let bg_l = (0.2126 * cfg.bg[0] as f32 + 0.7152 * cfg.bg[1] as f32 + 0.0722 * cfg.bg[2] as f32) / 255.0;
        let light_theme = fg_l < bg_l;
        let has_bloom = cfg.bloom > 0.005;
        let need_lin = has_bloom || cfg.vignette > 0.005;
        let need_fit_rgb = !is_1to1 && cfg.color_mode != MaColorMode::None;

        let prep = PrepParams {
            sw: src_w,
            sh: src_h,
            grid_w,
            grid_h,
            cols,
            rows,
            cell_w,
            cell_h,
            mode: cfg.mode as u32,
            color_mode: cfg.color_mode as u32,
            auto_tone: cfg.auto_tone as u32,
            invert: cfg.invert as u32,
            light_theme: light_theme as u32,
            is_1to1: is_1to1 as u32,
            need_fit_rgb: need_fit_rgb as u32,
            fit_contain: (cfg.fit == MaFitMode::Contain || !is_opaque) as u32,
            glyph_count: self.glyph_count,
            n_calm: self.n_calm,
            hist_step: if grid_w >= 960 && grid_h >= 540 { 3 } else { 1 },
            paper_step: if grid_w >= 960 && grid_h >= 540 { 4 } else { 1 },
            bw_paper: (grid_w / 12).max(4),
            bh_paper: (grid_h / 12).max(4),
            bw_ink: (grid_w / 14).max(2),
            bh_ink: (grid_h / 14).max(2),
            bg_r: cfg.bg[0] as u32,
            bg_g: cfg.bg[1] as u32,
            bg_b: cfg.bg[2] as u32,
            fg_r: cfg.fg[0] as u32,
            fg_g: cfg.fg[1] as u32,
            fg_b: cfg.fg[2] as u32,
            sx0: sx0 as f32,
            sy0: sy0 as f32,
            s_span_w: s_span_w as f32,
            s_span_h: s_span_h as f32,
            dx0: dx0 as f32,
            dy0: dy0 as f32,
            d_span_w: d_span_w as f32,
            d_span_h: d_span_h as f32,
            inv_sx: inv_sx as f32,
            rad_x: rad_x as f32,
            inv_sy: inv_sy as f32,
            rad_y: rad_y as f32,
            contrast: cfg.contrast,
            brightness: cfg.brightness,
            gamma: cfg.gamma,
            clahe: cfg.clahe,
            sharpness: cfg.sharpness,
            dither: cfg.dither,
            shape_weight: cfg.shape_weight,
            edge_weight: cfg.edge_weight,
            tone_floor: cfg.tone_floor,
            edge_boost: cfg.edge_boost,
            black_floor: cfg.black_floor,
            edge_focus: cfg.edge_focus,
            color_sat: resolve_color_sat(cfg),
            _pad0: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
            _pad3: 0.0,
            _pad4: 0.0,
            s2l: self.gpu.s2l,
        };

        let bg_bgra = (cfg.bg[2] as u32)
            | ((cfg.bg[1] as u32) << 8)
            | ((cfg.bg[0] as u32) << 16)
            | (255u32 << 24);
        let blit = BlitParams {
            out_w,
            out_h,
            cols,
            rows,
            cell_w,
            cell_h,
            pad_x,
            pad_y,
            grid_w,
            grid_h,
            bloom_w: out_w.div_ceil(2).max(1),
            bloom_h: out_h.div_ceil(2).max(1),
            color_mode: cfg.color_mode as u32,
            light_theme: light_theme as u32,
            px_is_rgba: 1,
            has_bloom: has_bloom as u32,
            bg_r: cfg.bg[0] as u32,
            bg_g: cfg.bg[1] as u32,
            bg_b: cfg.bg[2] as u32,
            bg_bgra,
            bg_lr: self.gpu.s2l[cfg.bg[0] as usize >> 2][cfg.bg[0] as usize & 3],
            bg_lg: self.gpu.s2l[cfg.bg[1] as usize >> 2][cfg.bg[1] as usize & 3],
            bg_lb: self.gpu.s2l[cfg.bg[2] as usize >> 2][cfg.bg[2] as usize & 3],
            color_sat: resolve_color_sat(cfg),
            bloom_amt: cfg.bloom.clamp(0.0, 1.5) * 0.75,
            bloom_toe: 0.04,
            vignette: cfg.vignette,
            _pad1: 0.0,
            s2l: self.gpu.s2l,
            mask_gain: if light_theme { self.gpu.mg_light } else { self.gpu.mg_dark },
        };
        (prep, blit, has_bloom, need_lin)
    }

    fn encode_prep(
        &self,
        enc: &mut wgpu::CommandEncoder,
        bg_prep: &wgpu::BindGroup,
        src_w: u32,
        src_h: u32,
        grid_w: u32,
        grid_h: u32,
        is_1to1: bool,
        mode: ffi::MaRenderMode,
    ) {
        let mut p = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("prep"),
            timestamp_writes: None,
        });
        p.set_bind_group(0, bg_prep, &[]);
        p.set_pipeline(&self.gpu.p_clear_hists);
        p.dispatch_workgroups(1, 1, 1);

        if is_1to1 {
            p.set_pipeline(&self.gpu.p_luma_1to1);
            p.dispatch_workgroups(div_ceil_u32(grid_w, 16), div_ceil_u32(grid_h, 16), 1);
        } else {
            p.set_pipeline(&self.gpu.p_resample_h);
            p.dispatch_workgroups(div_ceil_u32(grid_w, 16), div_ceil_u32(src_h, 16), 1);
            p.set_pipeline(&self.gpu.p_resample_v);
            p.dispatch_workgroups(div_ceil_u32(grid_w, 16), div_ceil_u32(grid_h, 16), 1);
        }
        let _ = src_w;

        p.set_pipeline(&self.gpu.p_tone_params);
        p.dispatch_workgroups(1, 1, 1);

        p.set_pipeline(&self.gpu.p_clahe_tiles);
        p.dispatch_workgroups(48, 1, 1);

        p.set_pipeline(&self.gpu.p_clahe_apply);
        p.dispatch_workgroups(div_ceil_u32(grid_w, 16), div_ceil_u32(grid_h, 16), 1);

        p.set_pipeline(&self.gpu.p_blur_scharr);
        p.dispatch_workgroups(div_ceil_u32(grid_w, 16), div_ceil_u32(grid_h, 16), 1);

        // Optional mode-specific finalizers (also run for AUTO because AUTO can resolve to INK).
        if matches!(mode, ffi::MaRenderMode::Auto | ffi::MaRenderMode::Ink) {
            p.set_pipeline(&self.gpu.p_ink_hists);
            p.dispatch_workgroups(div_ceil_u32(grid_w, 16), div_ceil_u32(grid_h, 16), 1);
            p.set_pipeline(&self.gpu.p_ink_params);
            p.dispatch_workgroups(1, 1, 1);
            p.set_pipeline(&self.gpu.p_ink_finalize);
            p.dispatch_workgroups(div_ceil_u32(grid_w, 16), div_ceil_u32(grid_h, 16), 1);
        }
        if mode == ffi::MaRenderMode::Edge {
            p.set_pipeline(&self.gpu.p_edge_blur1);
            p.dispatch_workgroups(div_ceil_u32(grid_w, 16), div_ceil_u32(grid_h, 16), 1);
            p.set_pipeline(&self.gpu.p_edge_blur2);
            p.dispatch_workgroups(div_ceil_u32(grid_w, 16), div_ceil_u32(grid_h, 16), 1);
        }
    }

    fn encode_match(&self, enc: &mut wgpu::CommandEncoder, bg_match: &wgpu::BindGroup, ncells: u32) {
        let mut p = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("match"),
            timestamp_writes: None,
        });
        p.set_bind_group(0, bg_match, &[]);
        p.set_pipeline(&self.gpu.p_match_cells);
        p.dispatch_workgroups(div_ceil_u32(ncells, 64), 1, 1);
    }

    fn encode_blit_bloom(
        &self,
        enc: &mut wgpu::CommandEncoder,
        bg_ab: &wgpu::BindGroup,
        bg_ba: &wgpu::BindGroup,
        out_w: u32,
        out_h: u32,
        has_bloom: bool,
        need_lin: bool,
    ) {
        let owg_x = div_ceil_u32(out_w, 16);
        let owg_y = div_ceil_u32(out_h, 16);
        let bw = out_w.div_ceil(2).max(1);
        let bh = out_h.div_ceil(2).max(1);
        let bwg_x = div_ceil_u32(bw, 16);
        let bwg_y = div_ceil_u32(bh, 16);
        let mut p = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("blit_bloom"),
            timestamp_writes: None,
        });
        if !need_lin {
            p.set_bind_group(0, bg_ab, &[]);
            p.set_pipeline(&self.gpu.p_blit_srgb);
            p.dispatch_workgroups(owg_x, owg_y, 1);
        } else {
            // blit_lin_down writes bloom_view_a (storage binding 7 in bg_ba).
            p.set_bind_group(0, bg_ba, &[]);
            p.set_pipeline(&self.gpu.p_blit_lin_down);
            p.dispatch_workgroups(owg_x, owg_y, 1);
            if has_bloom {
                // Pass 1: bloom_a -> bloom_b (H), bloom_b -> bloom_a (V)
                p.set_bind_group(0, bg_ab, &[]);
                p.set_pipeline(&self.gpu.p_bloom_h);
                p.dispatch_workgroups(bwg_x, bwg_y, 1);
                p.set_bind_group(0, bg_ba, &[]);
                p.set_pipeline(&self.gpu.p_bloom_v);
                p.dispatch_workgroups(bwg_x, bwg_y, 1);
                // Pass 2: bloom_a -> bloom_b (H), bloom_b -> bloom_a (V)
                p.set_bind_group(0, bg_ab, &[]);
                p.set_pipeline(&self.gpu.p_bloom_h);
                p.dispatch_workgroups(bwg_x, bwg_y, 1);
                p.set_bind_group(0, bg_ba, &[]);
                p.set_pipeline(&self.gpu.p_bloom_v);
                p.dispatch_workgroups(bwg_x, bwg_y, 1);
            }
            // composite reads bloom_view_a (sampled binding 6 in bg_ab).
            p.set_bind_group(0, bg_ab, &[]);
            p.set_pipeline(&self.gpu.p_bloom_comp);
            p.dispatch_workgroups(owg_x, owg_y, 1);
        }
    }

    fn readback_out(&self, out_bytes: u64) -> Result<Vec<u8>, String> {
        let slice = self.read_buf.slice(0..out_bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.gpu.device.poll(wgpu::PollType::wait_indefinitely());
        match rx.recv() {
            Ok(Ok(())) => {}
            _ => {
                self.read_buf.unmap();
                return Err("GPU readback map failed".to_string());
            }
        }
        let bgra = {
            let mapped = slice
                .get_mapped_range()
                .map_err(|e| format!("GPU readback range failed: {e}"))?;
            mapped.to_vec()
        };
        self.read_buf.unmap();
        Ok(bgra)
    }

    /// Stage 3A-2 Full End-to-End GPU render (single CommandEncoder + single queue.submit).
    pub fn render_full_gpu(
        &mut self,
        atlas: &AtlasView<'_>,
        src_rgba: &[u8],
        src_w: u32,
        src_h: u32,
        out_w: u32,
        out_h: u32,
        cfg: &MaConfig,
    ) -> Result<(Vec<u8>, u32, u32, GpuTiming), String> {
        let t0 = Instant::now();
        if !self.is_healthy() {
            return Err("GPU unhealthy".to_string());
        }
        let cols = out_w / atlas.cell_w;
        let rows = out_h / atlas.cell_h;
        if cols < 4 || rows < 4 {
            return Err("grid too small".to_string());
        }
        let grid_w = cols * atlas.cell_w;
        let grid_h = rows * atlas.cell_h;
        let is_1to1 = src_w == grid_w && src_h == grid_h && cfg.fit != MaFitMode::Contain;
        let is_opaque = is_source_opaque(src_rgba);
        self.ensure_atlas(atlas)?;
        let (prep_p, blit_p, has_bloom, need_lin) =
            self.build_uniforms(src_w, src_h, out_w, out_h, cols, rows, atlas.cell_w, atlas.cell_h, is_1to1, is_opaque, cfg);
        let ncells = (cols as u64) * (rows as u64);
        let out_bytes = (out_w as u64) * (out_h as u64) * 4;

        self.ensure_full_buffers(
            src_w,
            src_h,
            grid_w,
            grid_h,
            out_w,
            out_h,
            ncells,
            need_lin,
            prep_p.need_fit_rgb != 0,
            is_1to1,
        )?;

        let q = &self.gpu.queue;
        let d = &self.gpu.device;
        q.write_buffer(&self.src_buf, 0, src_rgba);
        q.write_buffer(&self.prep_params_buf, 0, bytemuck::bytes_of(&prep_p));
        q.write_buffer(&self.blit_params_buf, 0, bytemuck::bytes_of(&blit_p));
        let t_up = Instant::now();

        let (Some(bg_prep), Some(bg_match), Some(bg_ab), Some(bg_ba)) = (
            self.bg_prep.as_ref(),
            self.bg_match.as_ref(),
            self.bg_blit_ab.as_ref(),
            self.bg_blit_ba.as_ref(),
        ) else {
            return Err("GPU bind groups missing".to_string());
        };

        let scope_v = d.push_error_scope(wgpu::ErrorFilter::Validation);
        let scope_o = d.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("monoascii_full_gpu"),
        });
        self.encode_prep(&mut enc, bg_prep, src_w, src_h, grid_w, grid_h, is_1to1, cfg.mode);
        self.encode_match(&mut enc, bg_match, ncells as u32);
        self.encode_blit_bloom(&mut enc, bg_ab, bg_ba, out_w, out_h, has_bloom, need_lin);
        enc.copy_buffer_to_buffer(&self.out_buf, 0, &self.read_buf, 0, out_bytes);
        q.submit(Some(enc.finish()));
        let t_sub = Instant::now();

        let bgra = self.readback_out(out_bytes)?;
        if let Some(err) = pollster::block_on(scope_o.pop()) {
            self.gpu.unhealthy.store(true, Ordering::Relaxed);
            return Err(format!("GPU OOM during render: {err}"));
        }
        if let Some(err) = pollster::block_on(scope_v.pop()) {
            self.gpu.unhealthy.store(true, Ordering::Relaxed);
            return Err(format!("GPU validation error during render: {err}"));
        }
        let t_done = Instant::now();

        Ok((
            bgra,
            cols,
            rows,
            GpuTiming {
                upload_ms: (t_up - t0).as_secs_f64() * 1000.0,
                prep_ms: 0.0,
                match_ms: 0.0,
                blit_ms: (t_sub - t_up).as_secs_f64() * 1000.0,
                readback_ms: (t_done - t_sub).as_secs_f64() * 1000.0,
                total_ms: (t_done - t0).as_secs_f64() * 1000.0,
            },
        ))
    }

    /// Stage 3A-1 Hybrid GPU blit+bloom (used for exact serpentine comparison / fallback).
    pub fn render_prepared(
        &mut self,
        view: &PreparedGridView<'_>,
        cfg: &MaConfig,
    ) -> Result<(Vec<u8>, GpuTiming), String> {
        let t0 = Instant::now();
        if !self.is_healthy() {
            return Err("GPU unhealthy".to_string());
        }
        let d = &self.gpu.device;
        let q = &self.gpu.queue;
        let ro_copy = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let rw = wgpu::BufferUsages::STORAGE;
        let rw_copy = rw | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let opx = (view.out_w as u64) * (view.out_h as u64);
        let out_bytes = opx * 4;
        let has_bloom = cfg.bloom > 0.005;
        let need_lin = has_bloom || cfg.vignette > 0.005;
        let mut changed = false;

        if self.atlas_gen != view.atlas_gen {
            let bytes = view.pack_atlas_u8();
            Self::grow_buf(d, &mut self.atlas_buf, &mut self.atlas_cap, bytes.len() as u64, "atlas", ro_copy, &mut changed);
            q.write_buffer(&self.atlas_buf, 0, &bytes);
            self.atlas_gen = view.atlas_gen;
            self.full_atlas_gen = u64::MAX;
        }
        let ncells = view.cells.len() as u64;
        Self::grow_buf(d, &mut self.cells_buf, &mut self.cells_cap, ncells * 8, "cells", rw_copy, &mut changed);
        Self::grow_buf(d, &mut self.lin_buf, &mut self.lin_cap, if need_lin { opx * 8 } else { 64 }, "lin_buf", rw, &mut changed);
        Self::grow_buf(d, &mut self.out_buf, &mut self.out_cap, out_bytes, "out_bgra", rw_copy, &mut changed);
        Self::grow_buf(
            d,
            &mut self.read_buf,
            &mut self.read_cap,
            out_bytes,
            "read_bgra",
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            &mut changed,
        );
        let src_bytes = if let Some(rgba) = view.px_rgba {
            rgba.len() as u64
        } else if let Some(rgb) = view.px_rgb {
            (rgb.len() as u64).div_ceil(4) * 4
        } else {
            64
        };
        Self::grow_buf(d, &mut self.hybrid_src_buf, &mut self.hybrid_src_cap, src_bytes, "hybrid_src", ro_copy, &mut changed);
        let bw = view.out_w.div_ceil(2).max(1);
        let bh = view.out_h.div_ceil(2).max(1);
        if need_lin && (bw > self.bloom_w || bh > self.bloom_h) {
            let (ta, va) = make_bloom_tex(d, "bloom_a", bw, bh);
            let (tb, vb) = make_bloom_tex(d, "bloom_b", bw, bh);
            self._bloom_tex_a = ta;
            self.bloom_view_a = va;
            self._bloom_tex_b = tb;
            self.bloom_view_b = vb;
            self.bloom_w = bw;
            self.bloom_h = bh;
            changed = true;
        }
        if changed {
            self.bg_version = self.bg_version.wrapping_add(1);
        }

        view.pack_cells_into(&mut self.cell_pack_scratch);
        q.write_buffer(&self.cells_buf, 0, bytemuck::cast_slice(&self.cell_pack_scratch));
        let px_is_rgba = if let Some(rgba) = view.px_rgba {
            q.write_buffer(&self.hybrid_src_buf, 0, rgba);
            1u32
        } else if let Some(rgb) = view.px_rgb {
            let pad = (4 - (rgb.len() & 3)) & 3;
            if pad == 0 {
                q.write_buffer(&self.hybrid_src_buf, 0, rgb);
            } else {
                let mut padded = Vec::with_capacity(rgb.len() + pad);
                padded.extend_from_slice(rgb);
                padded.resize(rgb.len() + pad, 0);
                q.write_buffer(&self.hybrid_src_buf, 0, &padded);
            }
            0u32
        } else {
            1u32
        };

        let bg_bgra = (cfg.bg[2] as u32)
            | ((cfg.bg[1] as u32) << 8)
            | ((cfg.bg[0] as u32) << 16)
            | (255u32 << 24);
        let blit_p = BlitParams {
            out_w: view.out_w,
            out_h: view.out_h,
            cols: view.cols,
            rows: view.rows,
            cell_w: view.cell_w,
            cell_h: view.cell_h,
            pad_x: view.pad_x,
            pad_y: view.pad_y,
            grid_w: view.grid_w,
            grid_h: view.grid_h,
            bloom_w: bw,
            bloom_h: bh,
            color_mode: cfg.color_mode as u32,
            light_theme: view.light_theme as u32,
            px_is_rgba,
            has_bloom: has_bloom as u32,
            bg_r: cfg.bg[0] as u32,
            bg_g: cfg.bg[1] as u32,
            bg_b: cfg.bg[2] as u32,
            bg_bgra,
            bg_lr: self.gpu.s2l[cfg.bg[0] as usize >> 2][cfg.bg[0] as usize & 3],
            bg_lg: self.gpu.s2l[cfg.bg[1] as usize >> 2][cfg.bg[1] as usize & 3],
            bg_lb: self.gpu.s2l[cfg.bg[2] as usize >> 2][cfg.bg[2] as usize & 3],
            color_sat: resolve_color_sat(cfg),
            bloom_amt: cfg.bloom.clamp(0.0, 1.5) * 0.75,
            bloom_toe: 0.04,
            vignette: cfg.vignette,
            _pad1: 0.0,
            s2l: self.gpu.s2l,
            mask_gain: if view.light_theme { self.gpu.mg_light } else { self.gpu.mg_dark },
        };
        q.write_buffer(&self.blit_params_buf, 0, bytemuck::bytes_of(&blit_p));

        let bg_ab = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hyb_ab"),
            layout: &self.gpu.blit_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.blit_params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.cells_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.atlas_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.hybrid_src_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: self.lin_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: self.out_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&self.bloom_view_a) },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&self.bloom_view_b) },
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::Sampler(&self.gpu.bloom_sampler) },
            ],
        });
        let bg_ba = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hyb_ba"),
            layout: &self.gpu.blit_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.blit_params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.cells_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.atlas_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.hybrid_src_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: self.lin_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: self.out_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&self.bloom_view_b) },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&self.bloom_view_a) },
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::Sampler(&self.gpu.bloom_sampler) },
            ],
        });
        let t_up = Instant::now();
        let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("monoascii_hybrid_gpu"),
        });
        self.encode_blit_bloom(&mut enc, &bg_ab, &bg_ba, view.out_w, view.out_h, has_bloom, need_lin);
        enc.copy_buffer_to_buffer(&self.out_buf, 0, &self.read_buf, 0, out_bytes);
        q.submit(Some(enc.finish()));
        let t_sub = Instant::now();
        let bgra = self.readback_out(out_bytes)?;
        let t_done = Instant::now();
        Ok((
            bgra,
            GpuTiming {
                upload_ms: (t_up - t0).as_secs_f64() * 1000.0,
                prep_ms: view.prep_ms,
                match_ms: view.match_ms,
                blit_ms: (t_sub - t_up).as_secs_f64() * 1000.0,
                readback_ms: (t_done - t_sub).as_secs_f64() * 1000.0,
                total_ms: view.prep_ms + view.match_ms + (t_done - t0).as_secs_f64() * 1000.0,
            },
        ))
    }

    #[cfg(test)]
    fn bench_full_stages(
        &mut self,
        atlas: &AtlasView<'_>,
        src_rgba: &[u8],
        src_w: u32,
        src_h: u32,
        out_w: u32,
        out_h: u32,
        cfg: &MaConfig,
    ) -> Result<GpuTiming, String> {
        let cols = out_w / atlas.cell_w;
        let rows = out_h / atlas.cell_h;
        let grid_w = cols * atlas.cell_w;
        let grid_h = rows * atlas.cell_h;
        let is_1to1 = src_w == grid_w && src_h == grid_h && cfg.fit != MaFitMode::Contain;
        let is_opaque = is_source_opaque(src_rgba);
        self.ensure_atlas(atlas)?;
        let (prep_p, blit_p, has_bloom, need_lin) =
            self.build_uniforms(src_w, src_h, out_w, out_h, cols, rows, atlas.cell_w, atlas.cell_h, is_1to1, is_opaque, cfg);
        let ncells = (cols as u64) * (rows as u64);
        let out_bytes = (out_w as u64) * (out_h as u64) * 4;
        self.ensure_full_buffers(src_w, src_h, grid_w, grid_h, out_w, out_h, ncells, need_lin, prep_p.need_fit_rgb != 0, is_1to1)?;

        let q = &self.gpu.queue;
        let d = &self.gpu.device;
        let (Some(bg_prep), Some(bg_match), Some(bg_ab), Some(bg_ba)) = (
            self.bg_prep.as_ref(),
            self.bg_match.as_ref(),
            self.bg_blit_ab.as_ref(),
            self.bg_blit_ba.as_ref(),
        ) else {
            return Err("bind groups missing".to_string());
        };

        let t0 = Instant::now();
        q.write_buffer(&self.src_buf, 0, src_rgba);
        q.write_buffer(&self.prep_params_buf, 0, bytemuck::bytes_of(&prep_p));
        q.write_buffer(&self.blit_params_buf, 0, bytemuck::bytes_of(&blit_p));
        let _ = d.poll(wgpu::PollType::wait_indefinitely());
        let t1 = Instant::now();

        let mut e1 = d.create_command_encoder(&Default::default());
        self.encode_prep(&mut e1, bg_prep, src_w, src_h, grid_w, grid_h, is_1to1, cfg.mode);
        q.submit(Some(e1.finish()));
        let _ = d.poll(wgpu::PollType::wait_indefinitely());
        let t2 = Instant::now();

        let mut e2 = d.create_command_encoder(&Default::default());
        self.encode_match(&mut e2, bg_match, ncells as u32);
        q.submit(Some(e2.finish()));
        let _ = d.poll(wgpu::PollType::wait_indefinitely());
        let t3 = Instant::now();

        let mut e3 = d.create_command_encoder(&Default::default());
        self.encode_blit_bloom(&mut e3, bg_ab, bg_ba, out_w, out_h, has_bloom, need_lin);
        q.submit(Some(e3.finish()));
        let _ = d.poll(wgpu::PollType::wait_indefinitely());
        let t4 = Instant::now();

        let mut e4 = d.create_command_encoder(&Default::default());
        e4.copy_buffer_to_buffer(&self.out_buf, 0, &self.read_buf, 0, out_bytes);
        q.submit(Some(e4.finish()));
        let _ = self.readback_out(out_bytes)?;
        let t5 = Instant::now();

        Ok(GpuTiming {
            upload_ms: (t1 - t0).as_secs_f64() * 1000.0,
            prep_ms: (t2 - t1).as_secs_f64() * 1000.0,
            match_ms: (t3 - t2).as_secs_f64() * 1000.0,
            blit_ms: (t4 - t3).as_secs_f64() * 1000.0,
            readback_ms: (t5 - t4).as_secs_f64() * 1000.0,
            total_ms: (t5 - t0).as_secs_f64() * 1000.0,
        })
    }
}

/// Unified render backend holding CPU `MaSession` plus optional hardware `GpuSession`.
pub struct RenderBackend {
    cpu: ffi::Session,
    gpu: Option<GpuSession>,
}

pub struct BackendOutput {
    pub width: u32,
    pub height: u32,
    pub bgra: Vec<u8>,
    pub cols: i32,
    pub rows: i32,
    pub total_ms: f64,
    pub used_gpu: bool,
}

impl RenderBackend {
    pub fn new(cpu_threads: i32) -> Result<Self, String> {
        let cpu = ffi::Session::new(cpu_threads)?;
        let gpu = shared_gpu().map(GpuSession::new);
        Ok(Self { cpu, gpu })
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub fn has_gpu(&self) -> bool {
        self.gpu.as_ref().is_some_and(GpuSession::is_healthy)
    }

    pub fn render_bgra(
        &mut self,
        src_rgba: &[u8],
        src_w: u32,
        src_h: u32,
        cfg: MaConfig,
        font_override: Option<&str>,
        fast: bool,
    ) -> Result<BackendOutput, String> {
        if let Some(ref mut gs) = self.gpu
            && gs.is_healthy()
            && cfg.grain <= 0.005
            && cfg.width > 0
            && cfg.height > 0
        {
            if fast {
                let ow = cfg.width as u32;
                let oh = cfg.height as u32;
                let full_res = self.cpu.with_atlas(cfg, ow, font_override, |atlas| {
                    gs.render_full_gpu(&atlas, src_rgba, src_w, src_h, ow, oh, &cfg)
                });
                match full_res {
                    Ok((bgra, cols, rows, timing)) => {
                        return Ok(BackendOutput {
                            width: ow,
                            height: oh,
                            bgra,
                            cols: cols as i32,
                            rows: rows as i32,
                            total_ms: timing.total_ms,
                            used_gpu: true,
                        });
                    }
                    Err(err) => {
                        debug_log(&format!("full GPU fallback to CPU: {err}"));
                    }
                }
            } else {
                // Exact serpentine still settle: CPU match + GPU blit/bloom/BGRA.
                let hyb_res = self.cpu.with_prepared_grid(
                    src_rgba,
                    src_w,
                    src_h,
                    cfg,
                    font_override,
                    false,
                    |view| {
                        let (bgra, timing) = gs.render_prepared(&view, &cfg)?;
                        Ok((bgra, view.out_w, view.out_h, view.cols as i32, view.rows as i32, timing))
                    },
                );
                match hyb_res {
                    Ok((bgra, width, height, cols, rows, timing)) => {
                        return Ok(BackendOutput {
                            width,
                            height,
                            bgra,
                            cols,
                            rows,
                            total_ms: timing.total_ms,
                            used_gpu: true,
                        });
                    }
                    Err(err) => {
                        debug_log(&format!("hybrid GPU fallback to CPU: {err}"));
                    }
                }
            }
        }

        let rendered = self
            .cpu
            .render_bgra(src_rgba, src_w, src_h, cfg, font_override, fast)?;
        Ok(BackendOutput {
            width: rendered.width,
            height: rendered.height,
            bgra: rendered.bgra,
            cols: rendered.stats.cols,
            rows: rendered.stats.rows,
            total_ms: rendered.stats.total_ms,
            used_gpu: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_pref_and_software_adapter_rejection() {
        assert_eq!(parse_backend_pref(None), BackendPref::Auto);
        assert_eq!(parse_backend_pref(Some("cpu")), BackendPref::Cpu);
        assert_eq!(parse_backend_pref(Some("GPU")), BackendPref::Gpu);
        assert_eq!(parse_backend_pref(Some("auto")), BackendPref::Auto);
        assert!(is_hardware_adapter(wgpu::DeviceType::IntegratedGpu));
        assert!(is_hardware_adapter(wgpu::DeviceType::DiscreteGpu));
        assert!(!is_hardware_adapter(wgpu::DeviceType::Cpu));
        assert!(is_auto_gpu_preferred(wgpu::DeviceType::DiscreteGpu));
        assert!(is_auto_gpu_preferred(wgpu::DeviceType::IntegratedGpu));
        assert!(!is_auto_gpu_preferred(wgpu::DeviceType::Cpu));
    }

    fn psnr_mae(a: &[u8], b: &[u8]) -> (u8, f64, f64) {
        let mut md = 0u8;
        let mut sa = 0f64;
        let mut ss = 0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let d = x.abs_diff(y);
            if d > md {
                md = d;
            }
            sa += d as f64;
            ss += (d as f64) * (d as f64);
        }
        let n = a.len() as f64;
        let mae = sa / n;
        let mse = ss / n;
        let psnr = if mse <= 1e-12 {
            999.0
        } else {
            10.0 * ((255.0 * 255.0) / mse).log10()
        };
        (md, mae, psnr)
    }

    fn make_synth_rgba(w: u32, h: u32) -> Vec<u8> {
        let mut src = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                let fx = x as f32 / w as f32;
                let fy = y as f32 / h as f32;
                let dx = fx - 0.52;
                let dy = fy - 0.45;
                let ring = ((dx * dx + dy * dy).sqrt() * 24.0).sin() * 0.5 + 0.5;
                let wave = (fx * 18.0 + fy * 7.0).sin() * 0.5 + 0.5;
                let bar = if (y % 48) < 3 { 1.0 } else { 0.0 };
                let r = ((0.10 + 0.78 * fx * ring + 0.35 * bar) * 255.0).clamp(0.0, 255.0) as u8;
                let g = ((0.06 + 0.65 * (1.0 - fy) * wave + 0.15 * bar) * 255.0).clamp(0.0, 255.0) as u8;
                let b = ((0.14 + 0.80 * (1.0 - fx) * ring + 0.40 * wave) * 255.0).clamp(0.0, 255.0) as u8;
                src[i] = r;
                src[i + 1] = g;
                src[i + 2] = b;
                src[i + 3] = 255;
            }
        }
        src
    }

    fn median_ms(mut samples: Vec<f64>) -> f64 {
        samples.sort_by(|a, b| a.total_cmp(b));
        samples[samples.len() / 2]
    }

    #[test]
    fn gpu_stage3a2_fidelity_and_benchmarks() {
        if backend_pref_from_env() == BackendPref::Cpu {
            eprintln!("[gpu-test] skipped (MONOASCII_BACKEND=cpu)");
            return;
        }
        let gpu = match init_gpu_device(BackendPref::Gpu) {
            Ok(g) => g,
            Err(e) => {
                if e.contains("validation error") || e.contains("parsing error") {
                    panic!("WGSL shader failed to compile: {e}");
                }
                eprintln!("[gpu-test] skipped (no hardware GPU): {e}");
                return;
            }
        };
        eprintln!(
            "[gpu-test] adapter: {} ({}, {})",
            gpu.info.name, gpu.info.backend, gpu.info.device_type
        );
        let mut cpu = ffi::Session::new(0).expect("cpu session");
        let mut gs = GpuSession::new(gpu);

        let src_1080 = make_synth_rgba(1920, 1080);
        let src_1440 = make_synth_rgba(2560, 1440);
        let src_720 = make_synth_rgba(1280, 720);

        struct Case<'a> {
            name: &'a str,
            src: &'a [u8],
            sw: u32,
            sh: u32,
            cfg: MaConfig,
        }

        let mut c1440_crt = MaConfig::default();
        c1440_crt.width = 2560;
        c1440_crt.height = 1440;
        c1440_crt.font_size = 8;
        c1440_crt.line_height = 0.80;
        c1440_crt.mode = ffi::MaRenderMode::Tonal;
        c1440_crt.color_mode = MaColorMode::Mask;
        c1440_crt.color_sat = 1.15;
        c1440_crt.contrast = 1.80;
        c1440_crt.gamma = 1.10;
        c1440_crt.edge_focus = 1.0;
        c1440_crt.bloom = 0.30;

        let mut c1080_crt = c1440_crt;
        c1080_crt.width = 1920;
        c1080_crt.height = 1080;

        let mut c1080_ed_mono = MaConfig::default();
        assert!(ffi::apply_preset(&mut c1080_ed_mono, "editorial"));
        c1080_ed_mono.width = 1920;
        c1080_ed_mono.height = 1080;
        c1080_ed_mono.color_mode = MaColorMode::None;
        c1080_ed_mono.bloom = 0.0;

        let mut c1440_vivid = MaConfig::default();
        c1440_vivid.width = 2560;
        c1440_vivid.height = 1440;
        c1440_vivid.font_size = 14;
        c1440_vivid.color_mode = MaColorMode::Vivid;
        c1440_vivid.color_sat = 1.25;
        c1440_vivid.bloom = 0.25;

        let mut c1080_1to1 = MaConfig::default();
        c1080_1to1.width = 1920;
        c1080_1to1.height = 1080;
        c1080_1to1.font_size = 10;
        c1080_1to1.color_mode = MaColorMode::Mask;
        c1080_1to1.bloom = 0.25;
        c1080_1to1.fit = MaFitMode::Stretch;

        let mut c720_edge = MaConfig::default();
        c720_edge.width = 1280;
        c720_edge.height = 720;
        c720_edge.font_size = 10;
        c720_edge.mode = ffi::MaRenderMode::Edge;
        c720_edge.color_mode = MaColorMode::None;
        c720_edge.invert = true;
        c720_edge.auto_tone = false;
        c720_edge.bloom = 0.0;

        let mut c720_ink = MaConfig::default();
        c720_ink.width = 1280;
        c720_ink.height = 720;
        c720_ink.font_size = 12;
        c720_ink.mode = ffi::MaRenderMode::Ink;
        c720_ink.color_mode = MaColorMode::Mask;
        c720_ink.bloom = 0.20;

        let cases = [
            Case { name: "1440p_crt_8px_mask_bloom", src: &src_1440, sw: 2560, sh: 1440, cfg: c1440_crt },
            Case { name: "1080p_crt_8px_mask_bloom", src: &src_1080, sw: 1920, sh: 1080, cfg: c1080_crt },
            Case { name: "1080p_editorial_mono", src: &src_1080, sw: 1920, sh: 1080, cfg: c1080_ed_mono },
            Case { name: "1440p_vivid_poster", src: &src_1440, sw: 2560, sh: 1440, cfg: c1440_vivid },
            Case { name: "1080p_1to1_mask_bloom", src: &src_1080, sw: 1920, sh: 1080, cfg: c1080_1to1 },
            Case { name: "720p_edge_invert_noauto", src: &src_720, sw: 1280, sh: 720, cfg: c720_edge },
            Case { name: "720p_ink_mask_bloom", src: &src_720, sw: 1280, sh: 720, cfg: c720_ink },
        ];

        let mut cpu_refs = Vec::new();
        let mut cpu_meds = Vec::new();
        for c in &cases {
            let mut ref_img = cpu
                .render_bgra(c.src, c.sw, c.sh, c.cfg, None, true)
                .expect("cpu ref");
            let mut ts = Vec::with_capacity(20);
            for _ in 0..2 {
                let _ = cpu.render_bgra(c.src, c.sw, c.sh, c.cfg, None, true).unwrap();
            }
            for _ in 0..20 {
                let r = cpu.render_bgra(c.src, c.sw, c.sh, c.cfg, None, true).unwrap();
                ts.push(r.stats.total_ms);
                ref_img = r;
            }
            cpu_meds.push(median_ms(ts));
            cpu_refs.push(ref_img);
        }

        // Hybrid Stage 3A-1 (with optimized blit_bloom.wgsl) isolated loop.
        let mut hyb_meds = Vec::new();
        for c in &cases {
            let _ = cpu.with_prepared_grid(c.src, c.sw, c.sh, c.cfg, None, true, |v| gs.render_prepared(&v, &c.cfg)).unwrap();
            let mut ts = Vec::with_capacity(10);
            for _ in 0..10 {
                let (_, t) = cpu
                    .with_prepared_grid(c.src, c.sw, c.sh, c.cfg, None, true, |v| gs.render_prepared(&v, &c.cfg))
                    .unwrap();
                ts.push(t.total_ms);
            }
            hyb_meds.push(median_ms(ts));
        }

        // Full Stage 3A-2 GPU isolated loop (zero CPU contention!).
        for (idx, c) in cases.iter().enumerate() {
            let ow = c.cfg.width as u32;
            let oh = c.cfg.height as u32;
            let (gpu_bgra, gcols, grows, _) = cpu
                .with_atlas(c.cfg, ow, None, |atlas| {
                    gs.render_full_gpu(&atlas, c.src, c.sw, c.sh, ow, oh, &c.cfg)
                })
                .expect("gpu full warmup");
            let (md, mae, psnr) = psnr_mae(&cpu_refs[idx].bgra, &gpu_bgra);
            // Measure cell-match agreement (discrete argmin glyphs cap pixel PSNR at ~36-45 dB
            // even with MAE < 0.17/255 and >98.9% identical glyphs).
            let cbytes = (gcols * grows * 8) as u64;
            let tmp_c = gs.gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("verify_cells"),
                size: cbytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut enc = gs.gpu.device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(&gs.cells_buf, 0, &tmp_c, 0, cbytes);
            gs.gpu.queue.submit(Some(enc.finish()));
            let sl = tmp_c.slice(0..cbytes);
            let (tx, rx) = std::sync::mpsc::channel();
            sl.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            let _ = gs.gpu.device.poll(wgpu::PollType::wait_indefinitely());
            rx.recv().unwrap().unwrap();
            let raw = sl.get_mapped_range().unwrap();
            let gcells_vec: Vec<[u32; 2]> = bytemuck::cast_slice(&raw).to_vec();
            drop(raw);
            tmp_c.unmap();

            let mut g_diff_cnt = 0usize;
            let mut max_idiff = 0u8;
            let (h_bgra, _) = cpu
                .with_prepared_grid(c.src, c.sw, c.sh, c.cfg, None, true, |view| {
                    for (ci, cc) in view.cells.iter().enumerate() {
                        let gg = (gcells_vec[ci][0] & 0xFFFF) as u16;
                        let gi = ((gcells_vec[ci][0] >> 16) & 255) as u8;
                        max_idiff = max_idiff.max(gi.abs_diff(cc.intensity));
                        if gg != cc.glyph_idx {
                            g_diff_cnt += 1;
                        }
                    }
                    gs.render_prepared(&view, &c.cfg)
                })
                .unwrap();
            let (hmd, hmae, hpsnr) = psnr_mae(&cpu_refs[idx].bgra, &h_bgra);
            let g_diff_pct = (g_diff_cnt as f64 / (gcols * grows) as f64) * 100.0;
            assert!(
                hpsnr >= 48.0 && hmae < 0.5,
                "{} blit/bloom hybrid failed fidelity gate: max={hmd} MAE={hmae:.4} PSNR={hpsnr:.2}dB",
                c.name
            );
            assert!(
                mae < 0.5 && g_diff_pct <= 1.5,
                "{} full GPU failed fidelity bounds: max={md} MAE={mae:.4} PSNR={psnr:.2}dB g_diff={g_diff_pct:.2}%",
                c.name
            );

            let mut full_ts = Vec::with_capacity(20);
            for _ in 0..3 {
                let _ = cpu
                    .with_atlas(c.cfg, ow, None, |atlas| {
                        gs.render_full_gpu(&atlas, c.src, c.sw, c.sh, ow, oh, &c.cfg)
                    })
                    .unwrap();
            }
            for _ in 0..20 {
                let (_, _, _, t) = cpu
                    .with_atlas(c.cfg, ow, None, |atlas| {
                        gs.render_full_gpu(&atlas, c.src, c.sw, c.sh, ow, oh, &c.cfg)
                    })
                    .unwrap();
                full_ts.push(t.total_ms);
            }
            let full_med = median_ms(full_ts);

            let st = cpu
                .with_atlas(c.cfg, ow, None, |atlas| {
                    gs.bench_full_stages(&atlas, c.src, c.sw, c.sh, ow, oh, &c.cfg)
                })
                .unwrap();

            eprintln!(
                "[3a2] {:26} hyb={:5.2}dB full(max={:3} MAE={:.4} PSNR={:5.2}dB g_diff={:.2}% max_id={:2}) | cpu={:6.2}ms hyb={:6.2}ms full={:6.2}ms | up={:.2} prep={:.2} match={:.2} blit={:.2} rb={:.2}",
                c.name, hpsnr, md, mae, psnr, g_diff_pct, max_idiff,
                cpu_meds[idx], hyb_meds[idx], full_med,
                st.upload_ms, st.prep_ms, st.match_ms, st.blit_ms, st.readback_ms
            );
        }
    }

    fn bgra_luma_stats(bgra: &[u8]) -> (f64, f64) {
        let px = (bgra.len() / 4).max(1) as f64;
        let mut sum = 0.0f64;
        let mut lit = 0u64;
        for c in bgra.chunks_exact(4) {
            let b = c[0] as f64;
            let g = c[1] as f64;
            let r = c[2] as f64;
            let l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            sum += l;
            if r > 12.0 || g > 12.0 || b > 12.0 {
                lit += 1;
            }
        }
        (sum / px, (lit as f64 / px) * 100.0)
    }

    fn proc_cpu_secs() -> f64 {
        let Ok(s) = std::fs::read_to_string("/proc/self/stat") else {
            return 0.0;
        };
        let Some(after) = s.rfind(')') else {
            return 0.0;
        };
        let fields: Vec<&str> = s[after + 2..].split_whitespace().collect();
        let utime: f64 = fields.get(11).and_then(|v| v.parse().ok()).unwrap_or(0.0);
        let stime: f64 = fields.get(12).and_then(|v| v.parse().ok()).unwrap_or(0.0);
        (utime + stime) / 100.0
    }

    #[test]
    #[ignore]
    fn ac_bench_and_playing_vs_paused_diag() {
        let gpu = init_gpu_device(BackendPref::Gpu).expect("hardware GPU required");
        eprintln!(
            "[ac-bench] adapter: {} ({}, {})",
            gpu.info.name, gpu.info.backend, gpu.info.device_type
        );
        let mut cpu = ffi::Session::new(0).expect("cpu session");
        let mut gs = GpuSession::new(gpu);

        // Quick memcpy bandwidth sanity check (64 MiB).
        {
            let src = vec![42u8; 64 * 1024 * 1024];
            let mut dst = vec![0u8; 64 * 1024 * 1024];
            dst.copy_from_slice(&src);
            let t0 = Instant::now();
            for _ in 0..8 {
                dst.copy_from_slice(&src);
                std::hint::black_box(&dst);
            }
            let dt = t0.elapsed().as_secs_f64();
            let gbs = (8.0 * 128.0 / 1024.0) / dt; // read + write
            eprintln!("[ac-bench] memcpy_rw_bw: {gbs:.2} GB/s");
        }

        let src_1080 = make_synth_rgba(1920, 1080);
        let src_1440 = make_synth_rgba(2560, 1440);
        let src_720 = make_synth_rgba(1280, 720);

        let mut c1440_crt = MaConfig::default();
        c1440_crt.width = 2560;
        c1440_crt.height = 1440;
        c1440_crt.font_size = 8;
        c1440_crt.line_height = 0.80;
        c1440_crt.mode = ffi::MaRenderMode::Tonal;
        c1440_crt.color_mode = MaColorMode::Mask;
        c1440_crt.color_sat = 1.15;
        c1440_crt.contrast = 1.80;
        c1440_crt.gamma = 1.10;
        c1440_crt.edge_focus = 1.0;
        c1440_crt.black_floor = 0.045;
        c1440_crt.auto_tone = true;
        c1440_crt.bloom = 0.30;

        let mut c1080_crt = c1440_crt;
        c1080_crt.width = 1920;
        c1080_crt.height = 1080;

        let mut c1080_ed_mono = MaConfig::default();
        assert!(ffi::apply_preset(&mut c1080_ed_mono, "editorial"));
        c1080_ed_mono.width = 1920;
        c1080_ed_mono.height = 1080;
        c1080_ed_mono.color_mode = MaColorMode::None;
        c1080_ed_mono.bloom = 0.0;

        let mut c1440_vivid = MaConfig::default();
        c1440_vivid.width = 2560;
        c1440_vivid.height = 1440;
        c1440_vivid.font_size = 14;
        c1440_vivid.color_mode = MaColorMode::Vivid;
        c1440_vivid.color_sat = 1.25;
        c1440_vivid.bloom = 0.25;

        let mut c1080_1to1 = MaConfig::default();
        c1080_1to1.width = 1920;
        c1080_1to1.height = 1080;
        c1080_1to1.font_size = 10;
        c1080_1to1.color_mode = MaColorMode::Mask;
        c1080_1to1.bloom = 0.25;
        c1080_1to1.fit = MaFitMode::Stretch;

        let mut c720_edge = MaConfig::default();
        c720_edge.width = 1280;
        c720_edge.height = 720;
        c720_edge.font_size = 10;
        c720_edge.mode = ffi::MaRenderMode::Edge;
        c720_edge.color_mode = MaColorMode::None;
        c720_edge.invert = true;
        c720_edge.auto_tone = false;
        c720_edge.bloom = 0.0;

        let mut c720_ink = MaConfig::default();
        c720_ink.width = 1280;
        c720_ink.height = 720;
        c720_ink.font_size = 12;
        c720_ink.mode = ffi::MaRenderMode::Ink;
        c720_ink.color_mode = MaColorMode::Mask;
        c720_ink.bloom = 0.20;

        let cases = [
            ("1440p_crt_8px_mask_bloom", &src_1440[..], 2560u32, 1440u32, c1440_crt),
            ("1080p_crt_8px_mask_bloom", &src_1080[..], 1920u32, 1080u32, c1080_crt),
            ("1080p_editorial_mono", &src_1080[..], 1920u32, 1080u32, c1080_ed_mono),
            ("1440p_vivid_poster", &src_1440[..], 2560u32, 1440u32, c1440_vivid),
            ("1080p_1to1_mask_bloom", &src_1080[..], 1920u32, 1080u32, c1080_1to1),
            ("720p_edge_invert_noauto", &src_720[..], 1280u32, 720u32, c720_edge),
            ("720p_ink_mask_bloom", &src_720[..], 1280u32, 720u32, c720_ink),
        ];

        for (name, src, sw, sh, cfg) in cases {
            let ow = cfg.width as u32;
            let oh = cfg.height as u32;
            for _ in 0..3 {
                let _ = cpu.render_bgra(src, sw, sh, cfg, None, true).unwrap();
            }
            let mut ts_fast = Vec::with_capacity(20);
            for _ in 0..20 {
                ts_fast.push(cpu.render_bgra(src, sw, sh, cfg, None, true).unwrap().stats.total_ms);
            }
            let _ = cpu.render_bgra(src, sw, sh, cfg, None, false).unwrap();
            let mut ts_exact = Vec::with_capacity(10);
            for _ in 0..10 {
                ts_exact.push(cpu.render_bgra(src, sw, sh, cfg, None, false).unwrap().stats.total_ms);
            }
            for _ in 0..3 {
                let _ = cpu.with_atlas(cfg, ow, None, |a| gs.render_full_gpu(&a, src, sw, sh, ow, oh, &cfg)).unwrap();
            }
            let mut ts_gpu = Vec::with_capacity(20);
            for _ in 0..20 {
                let (_, _, _, t) = cpu.with_atlas(cfg, ow, None, |a| gs.render_full_gpu(&a, src, sw, sh, ow, oh, &cfg)).unwrap();
                ts_gpu.push(t.total_ms);
            }
            let st = cpu.with_atlas(cfg, ow, None, |a| gs.bench_full_stages(&a, src, sw, sh, ow, oh, &cfg)).unwrap();
            eprintln!(
                "[ac-7] {:26} cpu_fast={:6.2}ms cpu_exact={:6.2}ms gpu_full={:6.2}ms ({:.2}x vs fast, {:.2}x vs exact) | up={:.2} prep={:.2} match={:.2} blit={:.2} rb={:.2}",
                name, median_ms(ts_fast.clone()), median_ms(ts_exact.clone()), median_ms(ts_gpu.clone()),
                median_ms(ts_fast) / median_ms(ts_gpu.clone()),
                median_ms(ts_exact) / median_ms(ts_gpu),
                st.upload_ms, st.prep_ms, st.match_ms, st.blit_ms, st.readback_ms
            );
        }

        // Step 2: Playing vs Paused A/B/C/D brightness & latency on the EXACT same video frame.
        let vpath = std::path::Path::new("/tmp/ma_1440p_diag.mp4");
        if vpath.exists() {
            let probe = crate::video::probe_video(vpath).expect("probe diag video");
            let font_path = std::env::var("MA_DIAG_FONT").ok();
            let font_opt = font_path.as_deref();
            let mut c_base = c1440_crt;
            c_base.width = 2560;
            c_base.height = 1440;
            let mut c_prev = c1440_crt;
            c_prev.width = 1920;
            c_prev.height = 1080;
            c_prev.font_size = 6;

            let f_1080 = crate::video::decode_single_frame(vpath, &probe, 0.5, 1920, 1080).unwrap();
            let f_1440 = crate::video::decode_single_frame(vpath, &probe, 0.5, 2560, 1440).unwrap();

            // Also verify preview streaming pipe frame 0 vs decode_single_frame at t=0.5s
            let (a_bgra, a_cols, a_rows, a_t) = cpu
                .with_atlas(c_prev, 1920, font_opt, |a| gs.render_full_gpu(&a, &f_1080.rgba, 1920, 1080, 1920, 1080, &c_prev))
                .unwrap();
            let (b_bgra, b_cols, b_rows, b_t) = cpu
                .with_atlas(c_base, 2560, font_opt, |a| gs.render_full_gpu(&a, &f_1440.rgba, 2560, 1440, 2560, 1440, &c_base))
                .unwrap();
            let (c_bgra, c_cols, c_rows, c_t) = cpu
                .with_prepared_grid(&f_1440.rgba, 2560, 1440, c_base, font_opt, false, |v| {
                    let (out, t) = gs.render_prepared(&v, &c_base)?;
                    Ok((out, v.cols, v.rows, t))
                })
                .unwrap();
            let d_img = cpu.render_bgra(&f_1440.rgba, 2560, 1440, c_base, font_opt, false).unwrap();
            let e_img = cpu.render_bgra(&f_1440.rgba, 2560, 1440, c_base, font_opt, true).unwrap();

            let (a_l, a_lit) = bgra_luma_stats(&a_bgra);
            let (b_l, b_lit) = bgra_luma_stats(&b_bgra);
            let (c_l, c_lit) = bgra_luma_stats(&c_bgra);
            let (d_l, d_lit) = bgra_luma_stats(&d_img.bgra);
            let (e_l, e_lit) = bgra_luma_stats(&e_img.bgra);
            let (src_l, _) = bgra_luma_stats(&f_1440.rgba);
            eprintln!("[diag-src] 1440p frame t=0.5s mean_luma_raw={src_l:.2}");
            eprintln!("[diag-A] playing_prev  1920x1080@6px fast=true  GPU : {a_cols}x{a_rows} | {a_t:.2}ms | mean_luma={a_l:.2}/255 lit={a_lit:.1}%", a_t = a_t.total_ms);
            eprintln!("[diag-B] fullres_fast  2560x1440@8px fast=true  GPU : {b_cols}x{b_rows} | {b_t:.2}ms | mean_luma={b_l:.2}/255 lit={b_lit:.1}%", b_t = b_t.total_ms);
            eprintln!("[diag-C] paused_hybrid 2560x1440@8px fast=false HYB : {c_cols}x{c_rows} | {c_t:.2}ms | mean_luma={c_l:.2}/255 lit={c_lit:.1}%", c_t = c_t.total_ms);
            eprintln!("[diag-D] paused_cpu_ex 2560x1440@8px fast=false CPU : {}x{} | {:.2}ms | mean_luma={d_l:.2}/255 lit={d_lit:.1}%", d_img.stats.cols, d_img.stats.rows, d_img.stats.total_ms);
            eprintln!("[diag-E] fullres_cpu_f 2560x1440@8px fast=true  CPU : {}x{} | {:.2}ms | mean_luma={e_l:.2}/255 lit={e_lit:.1}%", e_img.stats.cols, e_img.stats.rows, e_img.stats.total_ms);
            let (md_bc, mae_bc, psnr_bc) = psnr_mae(&c_bgra, &b_bgra);
            let (md_be, mae_be, psnr_be) = psnr_mae(&e_img.bgra, &b_bgra);
            eprintln!("[diag-diff] B(full fast GPU) vs C(paused exact HYB): max={md_bc} MAE={mae_bc:.4} PSNR={psnr_bc:.2}dB");
            eprintln!("[diag-diff] B(full fast GPU) vs E(full fast CPU) : max={md_be} MAE={mae_be:.4} PSNR={psnr_be:.2}dB");

            // Check atlas cell dims for 6px vs 8px
            cpu.with_atlas(c_prev, 1920, font_opt, |a| {
                eprintln!("[diag-atlas] 6px@1080p: cw={} ch={} ng={} max_d={:.3}", a.cell_w, a.cell_h, a.glyphs.len(), a.glyphs.iter().map(|g| g.raw_density).fold(0.0f32, f32::max));
                Ok(())
            }).unwrap();
            cpu.with_atlas(c_base, 2560, font_opt, |a| {
                eprintln!("[diag-atlas] 8px@1440p: cw={} ch={} ng={} max_d={:.3}", a.cell_w, a.cell_h, a.glyphs.len(), a.glyphs.iter().map(|g| g.raw_density).fold(0.0f32, f32::max));
                Ok(())
            }).unwrap();

            // Continuous 5s playback loop (ffmpeg rawvideo -> RenderBackend::render_bgra(fast=true))
            for (label, ow, oh, fs, use_gpu) in [
                ("1080p_crt_6px_gpu", 1920u32, 1080u32, 6i32, true),
                ("1080p_crt_6px_cpu", 1920u32, 1080u32, 6i32, false),
                ("1440p_crt_8px_gpu", 2560u32, 1440u32, 8i32, true),
                ("1440p_crt_8px_cpu", 2560u32, 1440u32, 8i32, false),
            ] {
                let mut pcfg = c1440_crt;
                pcfg.width = ow as i32;
                pcfg.height = oh as i32;
                pcfg.font_size = fs;
                let ff_args = crate::video::build_preview_ffmpeg_args(vpath, 0.0, probe.fps, ow, oh);
                let mut child = std::process::Command::new("ffmpeg")
                    .args(&ff_args)
                    .stdout(std::process::Stdio::piped())
                    .stderr(std::process::Stdio::null())
                    .spawn()
                    .expect("spawn ffmpeg");
                let mut stdout = child.stdout.take().unwrap();
                let mut rgb = vec![0u8; (ow * oh * 3) as usize];
                let mut rgba = vec![255u8; (ow * oh * 4) as usize];
                let mut sess_cpu = ffi::Session::new(crate::video::playback_session_threads(12)).unwrap();
                let t0 = Instant::now();
                let c0 = proc_cpu_secs();
                let mut frames = 0u32;
                let mut sum_ms = 0.0f64;
                while t0.elapsed().as_secs_f64() < 4.0 {
                    use std::io::Read;
                    if stdout.read_exact(&mut rgb).is_err() {
                        break;
                    }
                    crate::video::rgb24_to_rgba(&rgb, &mut rgba);
                    let tf = Instant::now();
                    if use_gpu {
                        let _ = sess_cpu.with_atlas(pcfg, ow, font_opt, |a| gs.render_full_gpu(&a, &rgba, ow, oh, ow, oh, &pcfg)).unwrap();
                    } else {
                        let _ = sess_cpu.render_bgra(&rgba, ow, oh, pcfg, font_opt, true).unwrap();
                    }
                    sum_ms += tf.elapsed().as_secs_f64() * 1000.0;
                    frames += 1;
                }
                let wall = t0.elapsed().as_secs_f64();
                let c_used = proc_cpu_secs() - c0;
                let _ = child.kill();
                let _ = child.wait();
                eprintln!(
                    "[play-5s] {:18} frames={:3} fps={:5.1} avg_rend={:5.2}ms proc_cpu={:5.1}%",
                    label,
                    frames,
                    frames as f64 / wall,
                    if frames > 0 { sum_ms / frames as f64 } else { 0.0 },
                    (c_used / wall) * 100.0
                );
            }
        }
    }
}
