use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use bytemuck::{Pod, Zeroable};

use crate::ffi::{self, MaColorMode, MaConfig, PreparedGridView};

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

/// Reject software rasterizers (Lavapipe/llvmpipe/SwiftShader) in `auto` mode.
/// On `auto`, prefer `DiscreteGpu` only because integrated GPUs sharing system DDR5 + package
/// TDP were empirically slower than runtime-AVX2 C99 in hybrid Stage 3A-1 benchmarks.
/// `MONOASCII_BACKEND=gpu` explicitly forces any hardware adapter (including `IntegratedGpu`).
pub fn is_auto_gpu_preferred(device_type: wgpu::DeviceType) -> bool {
    matches!(device_type, wgpu::DeviceType::DiscreteGpu)
}

pub fn is_hardware_adapter(device_type: wgpu::DeviceType) -> bool {
    !matches!(device_type, wgpu::DeviceType::Cpu)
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
    pub dispatch_ms: f64,
    #[cfg_attr(not(test), allow(dead_code))]
    pub readback_ms: f64,
    pub total_ms: f64,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct GpuParams {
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

fn build_s2l_table() -> [[f32; 4]; 64] {
    let mut t = [[0.0f32; 4]; 64];
    for i in 0..256usize {
        t[i >> 2][i & 3] = srgb_u8_to_lin(i as u8);
    }
    t
}

fn build_mask_gain_table(light_theme: bool) -> [[f32; 4]; 64] {
    let mut t = [[0.0f32; 4]; 64];
    for i in 2..256usize {
        let max_c = i as f32 / 255.0;
        let lift = if light_theme {
            max_c.powf(1.10).clamp(0.0, 0.85)
        } else {
            (max_c.powf(0.36) * 1.08).clamp(0.35, 1.0)
        };
        t[i >> 2][i & 3] = (lift / max_c) / 255.0;
    }
    t
}

fn srgb_u8_to_lin(u: u8) -> f32 {
    let c = u as f32 / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn debug_log(msg: &str) {
    if std::env::var_os("MONOASCII_DEBUG").is_some() {
        eprintln!("[gpu] {msg}");
    }
}

/// Shared hardware GPU device/queue initialized once per process (None when unavailable or CPU-only).
pub struct GpuDevice {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub info: GpuAdapterInfo,
    pub failed: Arc<AtomicBool>,
    bgl: wgpu::BindGroupLayout,
    p_blit_srgb: wgpu::ComputePipeline,
    p_blit_lin: wgpu::ComputePipeline,
    p_bloom_down: wgpu::ComputePipeline,
    p_bloom_h: wgpu::ComputePipeline,
    p_bloom_v: wgpu::ComputePipeline,
    p_bloom_comp: wgpu::ComputePipeline,
}

static SHARED_GPU: OnceLock<Option<Arc<GpuDevice>>> = OnceLock::new();

pub fn shared_gpu() -> Option<Arc<GpuDevice>> {
    SHARED_GPU
        .get_or_init(|| {
            let pref = backend_pref_from_env();
            if pref == BackendPref::Cpu {
                debug_log("disabled via MONOASCII_BACKEND=cpu");
                return None;
            }
            match init_gpu_device(pref) {
                Ok(dev) => {
                    debug_log(&format!(
                        "ready: {} ({}, {})",
                        dev.info.name, dev.info.backend, dev.info.device_type
                    ));
                    Some(Arc::new(dev))
                }
                Err(reason) => {
                    debug_log(&format!("fallback to CPU: {reason}"));
                    None
                }
            }
        })
        .clone()
}

fn init_gpu_device(pref: BackendPref) -> Result<GpuDevice, String> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
        apply_limit_buckets: false,
    }))
    .map_err(|e| format!("no adapter: {e:?}"))?;

    let ainfo = adapter.get_info();
    if !is_hardware_adapter(ainfo.device_type) && pref == BackendPref::Auto {
        return Err(format!(
            "rejected software adapter '{}' ({:?})",
            ainfo.name, ainfo.device_type
        ));
    }
    if pref == BackendPref::Auto && !is_auto_gpu_preferred(ainfo.device_type) {
        return Err(format!(
            "integrated GPU '{}' ({:?}) shares CPU DDR5/TDP; keeping faster AVX2 CPU in auto mode (set MONOASCII_BACKEND=gpu to force)",
            ainfo.name, ainfo.device_type
        ));
    }

    let has_ts = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
    let req_features = if has_ts {
        wgpu::Features::TIMESTAMP_QUERY
    } else {
        wgpu::Features::empty()
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("monoascii-compute"),
        required_features: req_features,
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        ..Default::default()
    }))
    .map_err(|e| format!("request_device failed: {e}"))?;

    let failed = Arc::new(AtomicBool::new(false));
    let failed_cb = Arc::clone(&failed);
    device.on_uncaptured_error(Arc::new(move |err| {
        failed_cb.store(true, Ordering::Release);
        debug_log(&format!("uncaptured wgpu error: {err}"));
    }));

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("monoascii-blit-bloom"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/blit_bloom.wgsl").into()),
    });

    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("monoascii-bgl"),
        entries: &[
            // 0: uniform Params
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // 1: cells (ro)
            ro_storage(1),
            // 2: atlas_u32 (ro)
            ro_storage(2),
            // 3: src_px (ro)
            ro_storage(3),
            // 4: lin_buf (rw)
            rw_storage(4),
            // 5: bloom_lo (rw)
            rw_storage(5),
            // 6: bloom_tmp (rw)
            rw_storage(6),
            // 7: out_bgra (rw)
            rw_storage(7),
            // 8: l2s_u32 (ro, 4 KiB)
            ro_storage(8),
        ],
    });

    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("monoascii-pl"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });

    let mk = |entry: &str| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
    };

    let p_blit_srgb = mk("blit_srgb_bgra");
    let p_blit_lin = mk("blit_lin");
    let p_bloom_down = mk("bloom_down");
    let p_bloom_h = mk("bloom_blur_h");
    let p_bloom_v = mk("bloom_blur_v");
    let p_bloom_comp = mk("bloom_composite_bgra");

    Ok(GpuDevice {
        device,
        queue,
        info: GpuAdapterInfo {
            name: ainfo.name,
            backend: format!("{:?}", ainfo.backend),
            device_type: format!("{:?}", ainfo.device_type),
        },
        failed,
        bgl,
        p_blit_srgb,
        p_blit_lin,
        p_bloom_down,
        p_bloom_h,
        p_bloom_v,
        p_bloom_comp,
    })
}

fn ro_storage(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn rw_storage(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn build_l2s_bytes() -> Vec<u8> {
    let mut out = vec![0u8; 4096];
    for (i, dst) in out.iter_mut().enumerate() {
        let l = i as f32 / 4095.0;
        let s = if l <= 0.0031308 {
            12.92 * l
        } else {
            1.055 * l.powf(1.0 / 2.4) - 0.055
        };
        *dst = (s.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    }
    out
}

/// Persistent GPU session holding reusable buffers, bind group, and cached font atlas.
pub struct GpuSession {
    gpu: Arc<GpuDevice>,
    uniform_buf: wgpu::Buffer,
    l2s_buf: wgpu::Buffer,
    cells_buf: wgpu::Buffer,
    cells_cap: u64,
    atlas_buf: wgpu::Buffer,
    atlas_cap: u64,
    atlas_gen: u64,
    src_buf: wgpu::Buffer,
    src_cap: u64,
    lin_buf: wgpu::Buffer,
    lin_cap: u64,
    bloom_lo: wgpu::Buffer,
    bloom_tmp: wgpu::Buffer,
    bloom_cap: u64,
    out_buf: wgpu::Buffer,
    read_buf: wgpu::Buffer,
    out_cap: u64,
    bind_group: Option<wgpu::BindGroup>,
    packed_cells: Vec<[u32; 2]>,
    padded_src_rgb: Vec<u8>,
}

impl GpuSession {
    pub fn new(gpu: Arc<GpuDevice>) -> Self {
        let mk_buf = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(16),
                usage,
                mapped_at_creation: false,
            })
        };
        let uniform_buf = mk_buf(
            "ma-uniform",
            std::mem::size_of::<GpuParams>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let ro_usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let rw_usage = wgpu::BufferUsages::STORAGE;
        let cells_buf = mk_buf("ma-cells", 64, ro_usage);
        let atlas_buf = mk_buf("ma-atlas", 64, ro_usage);
        let src_buf = mk_buf("ma-src", 64, ro_usage);
        let lin_buf = mk_buf("ma-lin", 64, rw_usage);
        let bloom_lo = mk_buf("ma-bloom-lo", 64, rw_usage);
        let bloom_tmp = mk_buf("ma-bloom-tmp", 64, rw_usage);
        let out_buf = mk_buf("ma-out", 64, rw_usage | wgpu::BufferUsages::COPY_SRC);
        let l2s_buf = mk_buf("ma-l2s", 4096, ro_usage);
        gpu.queue.write_buffer(&l2s_buf, 0, &build_l2s_bytes());
        let read_buf = mk_buf(
            "ma-read",
            64,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );

        Self {
            gpu,
            uniform_buf,
            l2s_buf,
            cells_buf,
            cells_cap: 64,
            atlas_buf,
            atlas_cap: 64,
            atlas_gen: u64::MAX,
            src_buf,
            src_cap: 64,
            lin_buf,
            lin_cap: 64,
            bloom_lo,
            bloom_tmp,
            bloom_cap: 64,
            out_buf,
            read_buf,
            out_cap: 64,
            bind_group: None,
            packed_cells: Vec::new(),
            padded_src_rgb: Vec::new(),
        }
    }

    pub fn is_healthy(&self) -> bool {
        !self.gpu.failed.load(Ordering::Acquire)
    }

    pub fn render_prepared(
        &mut self,
        view: &PreparedGridView<'_>,
        cfg: &MaConfig,
    ) -> Result<(Vec<u8>, GpuTiming), String> {
        if !self.is_healthy() {
            return Err("GPU device unhealthy".to_string());
        }
        // Grain uses sequential PRNG on CPU; route cleanly to fallback.
        if cfg.grain > 0.005 {
            return Err("grain handled by CPU fallback".to_string());
        }

        let t_start = Instant::now();
        let dev = &self.gpu.device;
        let q = &self.gpu.queue;
        let mut dirty_bg = self.bind_group.is_none();

        let cells_bytes = (view.cells.len() * 8) as u64;
        if cells_bytes > self.cells_cap {
            self.cells_cap = cells_bytes.next_power_of_two().max(64);
            self.cells_buf = dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ma-cells"),
                size: self.cells_cap,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            dirty_bg = true;
        }

        let atlas_changed = self.atlas_gen != view.atlas_gen;
        let packed_atlas = if atlas_changed {
            let b = view.pack_atlas_u8();
            let sz = b.len() as u64;
            if sz > self.atlas_cap {
                self.atlas_cap = sz.next_power_of_two().max(64);
                self.atlas_buf = dev.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("ma-atlas"),
                    size: self.atlas_cap,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                dirty_bg = true;
            }
            Some(b)
        } else {
            None
        };

        let use_mask = cfg.color_mode == MaColorMode::Mask && (view.px_rgba.is_some() || view.px_rgb.is_some());
        let px_is_rgba = use_mask && view.px_rgba.is_some();
        let src_bytes = if use_mask {
            if let Some(s) = view.px_rgba {
                s.len() as u64
            } else if let Some(s) = view.px_rgb {
                ((s.len() + 3) & !3) as u64
            } else {
                0
            }
        } else {
            0
        };
        if src_bytes > self.src_cap {
            self.src_cap = src_bytes.next_power_of_two().max(64);
            self.src_buf = dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ma-src"),
                size: self.src_cap,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            dirty_bg = true;
        }

        let opx = (view.out_w as u64) * (view.out_h as u64);
        let out_bytes = opx * 4;
        if out_bytes > self.out_cap {
            self.out_cap = out_bytes;
            self.out_buf = dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ma-out"),
                size: self.out_cap,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            self.read_buf = dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ma-read"),
                size: self.out_cap,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            dirty_bg = true;
        }

        let need_lin = cfg.bloom > 0.005 || cfg.vignette > 0.005;
        let has_bloom = cfg.bloom > 0.005;
        let bw = view.out_w.div_ceil(2);
        let bh = view.out_h.div_ceil(2);
        if need_lin {
            let lin_bytes = opx * 8;
            if lin_bytes > self.lin_cap {
                self.lin_cap = lin_bytes;
                self.lin_buf = dev.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("ma-lin"),
                    size: self.lin_cap,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
                dirty_bg = true;
            }
        }
        if has_bloom {
            let b_bytes = (bw as u64) * (bh as u64) * 8;
            if b_bytes > self.bloom_cap {
                self.bloom_cap = b_bytes;
                self.bloom_lo = dev.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("ma-bloom-lo"),
                    size: self.bloom_cap,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
                self.bloom_tmp = dev.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("ma-bloom-tmp"),
                    size: self.bloom_cap,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
                dirty_bg = true;
            }
        }

        if dirty_bg {
            self.bind_group = Some(dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ma-bg"),
                layout: &self.gpu.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.cells_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.atlas_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.src_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.lin_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: self.bloom_lo.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: self.bloom_tmp.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: self.out_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: self.l2s_buf.as_entire_binding(),
                    },
                ],
            }));
        }

        let sat = if cfg.color_sat >= 0.0 {
            cfg.color_sat.clamp(0.0, 2.0)
        } else if cfg.color_mode == MaColorMode::None {
            0.0
        } else {
            1.15
        };
        let params = GpuParams {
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
            px_is_rgba: px_is_rgba as u32,
            has_bloom: has_bloom as u32,
            bg_r: cfg.bg[0] as u32,
            bg_g: cfg.bg[1] as u32,
            bg_b: cfg.bg[2] as u32,
            bg_bgra: (cfg.bg[2] as u32)
                | ((cfg.bg[1] as u32) << 8)
                | ((cfg.bg[0] as u32) << 16)
                | (255u32 << 24),
            bg_lr: srgb_u8_to_lin(cfg.bg[0]),
            bg_lg: srgb_u8_to_lin(cfg.bg[1]),
            bg_lb: srgb_u8_to_lin(cfg.bg[2]),
            color_sat: sat,
            bloom_amt: cfg.bloom * 0.75,
            bloom_toe: 0.04,
            vignette: cfg.vignette.clamp(0.0, 1.0),
            _pad1: 0.0,
            s2l: build_s2l_table(),
            mask_gain: build_mask_gain_table(view.light_theme),
        };

        q.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&params));
        view.pack_cells_into(&mut self.packed_cells);
        q.write_buffer(&self.cells_buf, 0, bytemuck::cast_slice(&self.packed_cells));
        if let Some(ref ab) = packed_atlas {
            q.write_buffer(&self.atlas_buf, 0, ab);
            self.atlas_gen = view.atlas_gen;
        }
        if use_mask {
            if let Some(s) = view.px_rgba {
                q.write_buffer(&self.src_buf, 0, s);
            } else if let Some(s) = view.px_rgb {
                let padded_len = (s.len() + 3) & !3;
                if self.padded_src_rgb.len() != padded_len {
                    self.padded_src_rgb.resize(padded_len, 0);
                }
                self.padded_src_rgb[..s.len()].copy_from_slice(s);
                q.write_buffer(&self.src_buf, 0, &self.padded_src_rgb);
            }
        }
        let t_upload = Instant::now();

        let bg = self.bind_group.as_ref().unwrap();
        let gx_full = view.out_w.div_ceil(16);
        let gy_full = view.out_h.div_ceil(16);
        let gx_half = bw.div_ceil(16);
        let gy_half = bh.div_ceil(16);

        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ma-enc"),
        });
        if !need_lin {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ma-blit-srgb"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&self.gpu.p_blit_srgb);
            cp.set_bind_group(0, bg, &[]);
            cp.dispatch_workgroups(gx_full, gy_full, 1);
        } else {
            {
                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("ma-blit-lin"),
                    timestamp_writes: None,
                });
                cp.set_pipeline(&self.gpu.p_blit_lin);
                cp.set_bind_group(0, bg, &[]);
                cp.dispatch_workgroups(gx_full, gy_full, 1);
            }
            if has_bloom {
                {
                    let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("ma-bloom-down"),
                        timestamp_writes: None,
                    });
                    cp.set_pipeline(&self.gpu.p_bloom_down);
                    cp.set_bind_group(0, bg, &[]);
                    cp.dispatch_workgroups(gx_half, gy_half, 1);
                }
                for _ in 0..2 {
                    {
                        let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("ma-bloom-h"),
                            timestamp_writes: None,
                        });
                        cp.set_pipeline(&self.gpu.p_bloom_h);
                        cp.set_bind_group(0, bg, &[]);
                        cp.dispatch_workgroups(bw.div_ceil(128), bh, 1);
                    }
                    {
                        let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("ma-bloom-v"),
                            timestamp_writes: None,
                        });
                        cp.set_pipeline(&self.gpu.p_bloom_v);
                        cp.set_bind_group(0, bg, &[]);
                        cp.dispatch_workgroups(gx_half, gy_half, 1);
                    }
                }
            }
            {
                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("ma-bloom-comp"),
                    timestamp_writes: None,
                });
                cp.set_pipeline(&self.gpu.p_bloom_comp);
                cp.set_bind_group(0, bg, &[]);
                cp.dispatch_workgroups(gx_full, gy_full, 1);
            }
        }
        enc.copy_buffer_to_buffer(&self.out_buf, 0, &self.read_buf, 0, out_bytes);
        q.submit(Some(enc.finish()));
        let slice = self.read_buf.slice(0..out_bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = dev.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        let t_dispatch = Instant::now();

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
        let t_done = Instant::now();

        let timing = GpuTiming {
            upload_ms: (t_upload - t_start).as_secs_f64() * 1000.0,
            dispatch_ms: (t_dispatch - t_upload).as_secs_f64() * 1000.0,
            readback_ms: (t_done - t_dispatch).as_secs_f64() * 1000.0,
            total_ms: view.prep_ms + view.match_ms + (t_done - t_start).as_secs_f64() * 1000.0,
        };
        Ok((bgra, timing))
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
        {
            let gpu_res = self.cpu.with_prepared_grid(
                src_rgba,
                src_w,
                src_h,
                cfg,
                font_override,
                fast,
                |view| {
                    let (bgra, timing) = gs.render_prepared(&view, &cfg)?;
                    Ok((bgra, view.out_w, view.out_h, view.cols as i32, view.rows as i32, timing))
                },
            );
            match gpu_res {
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
                    debug_log(&format!("frame fallback to CPU: {err}"));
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
        assert!(!is_auto_gpu_preferred(wgpu::DeviceType::IntegratedGpu));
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
                let gx = ((x * 255) / w.max(1)) as u8;
                let gy = ((y * 255) / h.max(1)) as u8;
                let ring = (((x as i32 - w as i32 / 2).pow(2) + (y as i32 - h as i32 / 2).pow(2)) as f32).sqrt();
                let band = ((ring * 0.12).sin() * 0.5 + 0.5) * 255.0;
                src[i] = gx.saturating_add((band as u8) / 3);
                src[i + 1] = gy;
                src[i + 2] = 255 - gx;
                src[i + 3] = 255;
            }
        }
        src
    }

    #[test]
    fn gpu_fidelity_and_timing_against_cpu_reference() {
        let Ok(dev_raw) = init_gpu_device(BackendPref::Gpu) else {
            eprintln!("[gpu-test] no hardware wgpu adapter available; skipping GPU parity assertions");
            return;
        };
        if !is_hardware_adapter(wgpu::DeviceType::IntegratedGpu) {
            return;
        }
        let dev = Arc::new(dev_raw);
        eprintln!(
            "[gpu-test] adapter: {} ({}, {})",
            dev.info.name, dev.info.backend, dev.info.device_type
        );

        let mut cpu = ffi::Session::new(0).expect("cpu session");
        let mut gpu = GpuSession::new(dev);

        let cases: &[(&str, u32, u32, &str, i32, MaColorMode, f32, ffi::MaRenderMode, bool, bool, bool)] = &[
            ("1440p_crt_8px_mask_bloom", 2560, 1440, "editorial", 8, MaColorMode::Mask, 0.30, ffi::MaRenderMode::Tonal, true, false, false),
            ("1080p_crt_8px_mask_bloom", 1920, 1080, "editorial", 8, MaColorMode::Mask, 0.30, ffi::MaRenderMode::Tonal, true, false, false),
            ("1080p_editorial_mono",     1920, 1080, "editorial", 14, MaColorMode::None, 0.0, ffi::MaRenderMode::Auto, true, false, false),
            ("1440p_vivid_poster",       2560, 1440, "editorial", 14, MaColorMode::Vivid, 0.25, ffi::MaRenderMode::Auto, true, false, false),
            ("1080p_1to1_mask_bloom",    1920, 1080, "editorial", 10, MaColorMode::Mask, 0.25, ffi::MaRenderMode::Hybrid, false, false, true),
            ("720p_edge_invert_noauto",  1280, 720,  "editorial", 12, MaColorMode::None, 0.0, ffi::MaRenderMode::Edge, false, true, false),
            ("720p_ink_mask_bloom",      1280, 720,  "editorial", 12, MaColorMode::Mask, 0.20, ffi::MaRenderMode::Ink, true, false, false),
        ];

        for &(name, w, h, preset, fsz, cm, bloom, rmode, auto_tone, invert, _exact11) in cases {
            let src = make_synth_rgba(w, h);
            let mut cfg = MaConfig::default();
            assert!(ffi::apply_preset(&mut cfg, preset));
            cfg.width = w as i32;
            cfg.height = h as i32;
            cfg.font_size = fsz;
            cfg.color_mode = cm;
            cfg.bloom = bloom;
            cfg.mode = rmode;
            cfg.auto_tone = auto_tone;
            cfg.invert = invert;
            if name.contains("crt") {
                cfg.line_height = 0.80;
                cfg.contrast = 1.80;
            }

            // Run CPU reference separately first so iGPU and CPU don't fight the 45W package TDP inside the loop.
            let mut cpu_totals = Vec::with_capacity(20);
            let mut cpu_rends = Vec::with_capacity(20);
            let mut cpu_ref = cpu.render_bgra(&src, w, h, cfg, None, true).expect("cpu ref render");
            for it in -3..20 {
                let cr = cpu.render_bgra(&src, w, h, cfg, None, true).expect("cpu warm");
                if it >= 0 {
                    cpu_totals.push(cr.stats.total_ms);
                    cpu_rends.push(cr.stats.render_ms);
                    if it == 19 {
                        cpu_ref = cr;
                    }
                }
            }
            let mut last_gpu = Vec::new();
            let mut gpu_totals = Vec::with_capacity(20);
            let mut gpu_ups = Vec::with_capacity(20);
            let mut gpu_disps = Vec::with_capacity(20);
            let mut gpu_rbs = Vec::with_capacity(20);
            for it in -3..20 {
                let (gb, t) = cpu
                    .with_prepared_grid(&src, w, h, cfg, None, true, |view| gpu.render_prepared(&view, &cfg))
                    .expect("gpu render");
                if it >= 0 {
                    gpu_totals.push(t.total_ms);
                    gpu_ups.push(t.upload_ms);
                    gpu_disps.push(t.dispatch_ms);
                    gpu_rbs.push(t.readback_ms);
                    if it == 19 {
                        last_gpu = gb;
                    }
                }
            }
            let med = |v: &mut Vec<f64>| {
                v.sort_by(|a, b| a.total_cmp(b));
                v[v.len() / 2]
            };
            let (md, mae, psnr) = psnr_mae(&cpu_ref.bgra, &last_gpu);
            if mae >= 0.5 || psnr < 48.0 {
                for px in 0..(w * h) as usize {
                    let i = px * 4;
                    if cpu_ref.bgra[i].abs_diff(last_gpu[i]) > 0
                        || cpu_ref.bgra[i + 1].abs_diff(last_gpu[i + 1]) > 0
                        || cpu_ref.bgra[i + 2].abs_diff(last_gpu[i + 2]) > 0
                    {
                        eprintln!(
                            "  sample diff px={px} ({},{}): cpu={:?} gpu={:?}",
                            px % w as usize,
                            px / w as usize,
                            &cpu_ref.bgra[i..i + 4],
                            &last_gpu[i..i + 4]
                        );
                        break;
                    }
                }
            }
            let gpu_rend_med = med(&mut gpu_ups.clone()) + med(&mut gpu_disps.clone()) + med(&mut gpu_rbs.clone());
            eprintln!(
                "[gpu-warm] {:26} max={:3} MAE={:.4} PSNR={:6.2}dB | cpu={:5.2}ms (rend={:5.2}ms) | gpu_rend={:5.2}ms (up={:.2} disp={:.2} rb={:.2}) tot={:5.2}ms",
                name,
                md,
                mae,
                psnr,
                med(&mut cpu_totals),
                med(&mut cpu_rends),
                gpu_rend_med,
                med(&mut gpu_ups),
                med(&mut gpu_disps),
                med(&mut gpu_rbs),
                med(&mut gpu_totals),
            );
            assert!(
                psnr >= 48.0 && mae < 0.5,
                "{name} failed fidelity gate: max={md} MAE={mae:.4} PSNR={psnr:.2}dB"
            );
        }
    }
}
