use std::path::Path;
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread;

use gpui::RenderImage;
use image::{Frame, RgbaImage};
use smallvec::smallvec;

use crate::gpu::RenderBackend;
use crate::state::StudioParams;

/// Cached decoded source image kept in memory across parameter edits.
pub struct SourceImage {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub preview_image: Arc<RenderImage>,
}

impl SourceImage {
    pub fn load_from_path(path: &Path) -> Result<Self, String> {
        let dyn_img = image::open(path).map_err(|e| format!("failed to decode image: {e}"))?;
        let rgba_img = dyn_img.to_rgba8();
        let (width, height) = rgba_img.dimensions();
        let rgba = rgba_img.into_raw();
        let preview_image = rgba_to_render_image(&rgba, width, height)?;
        Ok(Self {
            width,
            height,
            rgba,
            preview_image,
        })
    }
}

/// Convert non-premultiplied RGBA8 pixels into the BGRA8 byte order required by `gpui::RenderImage`.
/// Verified from `gpui-0.3.0/src/assets.rs:42` ("A cached and processed image, in BGRA format").
pub fn rgba_to_bgra(rgba: &[u8]) -> Vec<u8> {
    let mut bgra = Vec::with_capacity(rgba.len());
    for px in rgba.chunks_exact(4) {
        let a = px[3];
        if a == 255 {
            bgra.extend_from_slice(&[px[2], px[1], px[0], 255]);
        } else if a == 0 {
            bgra.extend_from_slice(&[0, 0, 0, 0]);
        } else {
            let af = a as u16;
            let r = ((px[0] as u16 * af + 127) / 255) as u8;
            let g = ((px[1] as u16 * af + 127) / 255) as u8;
            let b = ((px[2] as u16 * af + 127) / 255) as u8;
            bgra.extend_from_slice(&[b, g, r, a]);
        }
    }
    bgra
}

pub fn bgra_to_render_image(bgra: Vec<u8>, width: u32, height: u32) -> Result<Arc<RenderImage>, String> {
    let buf = RgbaImage::from_raw(width, height, bgra)
        .ok_or_else(|| "invalid buffer dimensions for RenderImage".to_string())?;
    Ok(Arc::new(RenderImage::new(smallvec![Frame::new(buf)])))
}

pub fn rgba_to_render_image(rgba: &[u8], width: u32, height: u32) -> Result<Arc<RenderImage>, String> {
    bgra_to_render_image(rgba_to_bgra(rgba), width, height)
}

pub struct RenderJob {
    pub generation: u64,
    pub source: Arc<SourceImage>,
    pub params: StudioParams,
    pub preview: bool,
    /// Use fast parallel matching (`true` for previews & video frames; `false` for exact serpentine still settle).
    pub fast: bool,
}

pub struct RenderOutput {
    pub generation: u64,
    pub image: Result<Arc<RenderImage>, String>,
    pub cols: i32,
    pub rows: i32,
    pub out_w: u32,
    pub out_h: u32,
    pub render_ms: f64,
    pub is_preview: bool,
    pub used_gpu: bool,
}

struct SharedSlot {
    pending: Option<RenderJob>,
    shutdown: bool,
}

/// Dedicated background render worker with a latest-only job slot.
/// Submitting a new job overwrites any unstarted job so slider drags never queue stale work.
pub struct RenderWorker {
    slot: Arc<(Mutex<SharedSlot>, Condvar)>,
}

impl RenderWorker {
    pub fn spawn() -> (Self, mpsc::Receiver<RenderOutput>) {
        let slot = Arc::new((
            Mutex::new(SharedSlot {
                pending: None,
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let (tx, rx) = mpsc::channel::<RenderOutput>();
        let worker_slot = Arc::clone(&slot);

        thread::Builder::new()
            .name("monoascii-render".into())
            .spawn(move || {
                let mut backend = RenderBackend::new(0).ok();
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

                    let (target_w, target_h) =
                        job.params.output.dimensions(job.source.width, job.source.height);
                    let cfg = job.params.to_ma_config(target_w, target_h, job.preview);
                    if backend.is_none() {
                        backend = RenderBackend::new(0).ok();
                    }
                    let res = match backend.as_mut() {
                        Some(be) => be.render_bgra(
                            &job.source.rgba,
                            job.source.width,
                            job.source.height,
                            cfg,
                            job.params.font_path.as_deref(),
                            job.fast,
                        ),
                        None => Err("failed to create monoascii render backend".to_string()),
                    };
                    let output = match res {
                        Ok(rendered) => {
                            let img = bgra_to_render_image(
                                rendered.bgra,
                                rendered.width,
                                rendered.height,
                            );
                            RenderOutput {
                                generation: job.generation,
                                image: img,
                                cols: rendered.cols,
                                rows: rendered.rows,
                                out_w: target_w,
                                out_h: target_h,
                                render_ms: rendered.total_ms,
                                is_preview: job.preview,
                                used_gpu: rendered.used_gpu,
                            }
                        }
                        Err(err) => RenderOutput {
                            generation: job.generation,
                            image: Err(err),
                            cols: 0,
                            rows: 0,
                            out_w: target_w,
                            out_h: target_h,
                            render_ms: 0.0,
                            is_preview: job.preview,
                            used_gpu: false,
                        },
                    };
                    if tx.send(output).is_err() {
                        break;
                    }
                }
            })
            .expect("failed to spawn monoascii render worker thread");

        (Self { slot }, rx)
    }

    pub fn submit(&self, job: RenderJob) {
        let (lock, cv) = &*self.slot;
        let mut guard = lock.lock().unwrap();
        guard.pending = Some(job);
        cv.notify_one();
    }
}

impl Drop for RenderWorker {
    fn drop(&mut self) {
        let (lock, cv) = &*self.slot;
        let mut guard = lock.lock().unwrap();
        guard.shutdown = true;
        cv.notify_one();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bgra_conversion_swaps_r_and_b_correctly() {
        // Pure red (RGBA: 255, 0, 0, 255) -> BGRA: (0, 0, 255, 255)
        let src_red = [255u8, 0, 0, 255, 10, 20, 200, 255];
        let bgra = rgba_to_bgra(&src_red);
        assert_eq!(&bgra[0..4], &[0, 0, 255, 255]);
        assert_eq!(&bgra[4..8], &[200, 20, 10, 255]);

        // Ensure RenderImage::as_bytes preserves BGRA ordering
        let ri = rgba_to_render_image(&src_red, 2, 1).expect("RenderImage creation");
        let bytes = ri.as_bytes(0).expect("frame bytes");
        assert_eq!(&bytes[0..4], &[0, 0, 255, 255]); // B=0, G=0, R=255, A=255
    }
}
