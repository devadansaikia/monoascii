use std::cmp::Ordering;
use std::collections::{HashMap, VecDeque};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread;

use gpui::RenderImage;

use crate::export::{exe_name, hide_console_window};
use crate::video::{MediaKind, classify_path};
use crate::worker::bgra_to_render_image;

pub const THUMB_W: u32 = 96;
pub const THUMB_H: u32 = 54;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FolderEntry {
    pub path: PathBuf,
    pub name: String,
    pub kind: MediaKind,
}

/// Natural case-insensitive comparator (`img2.png` < `img10.png`).
pub fn natural_cmp(a: &str, b: &str) -> Ordering {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    let (mut i, mut j) = (0usize, 0usize);
    while i < ab.len() && j < bb.len() {
        let ca = ab[i];
        let cb = bb[j];
        if ca.is_ascii_digit() && cb.is_ascii_digit() {
            let mut ai = i;
            while ai < ab.len() && ab[ai].is_ascii_digit() {
                ai += 1;
            }
            let mut bj = j;
            while bj < bb.len() && bb[bj].is_ascii_digit() {
                bj += 1;
            }
            let sa = &ab[i..ai];
            let sb = &bb[j..bj];
            let ta = sa.iter().position(|&c| c != b'0').unwrap_or(sa.len());
            let tb = sb.iter().position(|&c| c != b'0').unwrap_or(sb.len());
            let na = &sa[ta..];
            let nb = &sb[tb..];
            match na.len().cmp(&nb.len()).then_with(|| na.cmp(nb)) {
                Ordering::Equal => match sa.len().cmp(&sb.len()) {
                    Ordering::Equal => {
                        i = ai;
                        j = bj;
                    }
                    ord => return ord,
                },
                ord => return ord,
            }
        } else {
            let la = ca.to_ascii_lowercase();
            let lb = cb.to_ascii_lowercase();
            match la.cmp(&lb) {
                Ordering::Equal => {
                    i += 1;
                    j += 1;
                }
                ord => return ord,
            }
        }
    }
    ab.len().cmp(&bb.len()).then_with(|| a.cmp(b))
}

#[derive(Clone, Debug, Default)]
pub struct FolderIndex {
    pub dir: Option<PathBuf>,
    pub entries: Vec<FolderEntry>,
    pub current: usize,
}

impl FolderIndex {
    /// Non-recursively scan `dir` for supported image and video files, sorted naturally.
    pub fn scan_dir(dir: &Path) -> Self {
        let mut entries = Vec::new();
        if let Ok(rd) = std::fs::read_dir(dir) {
            for item in rd.flatten() {
                let p = item.path();
                if !p.is_file() {
                    continue;
                }
                let Some(kind) = classify_path(&p) else {
                    continue;
                };
                if !matches!(kind, MediaKind::Image | MediaKind::Video) {
                    continue;
                }
                let Some(name) = p.file_name().and_then(|s| s.to_str()).map(str::to_string) else {
                    continue;
                };
                entries.push(FolderEntry {
                    path: p,
                    name,
                    kind,
                });
            }
        }
        entries.sort_by(|a, b| natural_cmp(&a.name, &b.name));
        Self {
            dir: Some(dir.to_path_buf()),
            entries,
            current: 0,
        }
    }

    pub fn index_for_file(file: &Path) -> Self {
        let Some(parent) = file.parent() else {
            return Self::default();
        };
        let mut idx = Self::scan_dir(parent);
        idx.select_path(file);
        idx
    }

    pub fn select_path(&mut self, file: &Path) {
        if let Some(pos) = self.entries.iter().position(|e| e.path == file) {
            self.current = pos;
        } else if let Some(fname) = file.file_name() {
            if let Some(pos) = self
                .entries
                .iter()
                .position(|e| e.path.file_name() == Some(fname))
            {
                self.current = pos;
            }
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn dir_name(&self) -> &str {
        self.dir
            .as_deref()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or("Folder")
    }

    /// Wrap-around sibling navigation (`dir = -1` prev, `dir = +1` next).
    pub fn step_entry(&self, dir: i32) -> Option<(usize, &FolderEntry)> {
        if self.entries.is_empty() {
            return None;
        }
        let n = self.entries.len() as isize;
        let next = ((self.current as isize + dir as isize).rem_euclid(n)) as usize;
        Some((next, &self.entries[next]))
    }

    pub fn filtered(&self, query: &str) -> Vec<(usize, &FolderEntry)> {
        let q = query.trim().to_ascii_lowercase();
        self.entries
            .iter()
            .enumerate()
            .filter(|(_, e)| q.is_empty() || e.name.to_ascii_lowercase().contains(&q))
            .collect()
    }
}

/// Build a non-destructive collision-safe destination path:
/// `<parent>/monoascii/<stem>_<preset_slug>.<ext>`, appending `_2`, `_3`, ... if needed.
pub fn quick_save_path(source_path: &Path, preset_slug: &str, ext: &str) -> PathBuf {
    let parent = source_path.parent().unwrap_or_else(|| Path::new("."));
    let out_dir = parent.join("monoascii");
    let stem = source_path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("wallpaper");
    let clean_slug = if preset_slug.is_empty() {
        "custom"
    } else {
        preset_slug
    };
    let clean_ext = ext.trim_start_matches('.');
    let base = out_dir.join(format!("{stem}_{clean_slug}.{clean_ext}"));
    if !base.exists() {
        return base;
    }
    for n in 2..=9999u32 {
        let cand = out_dir.join(format!("{stem}_{clean_slug}_{n}.{clean_ext}"));
        if !cand.exists() {
            return cand;
        }
    }
    out_dir.join(format!("{stem}_{clean_slug}_copy.{clean_ext}"))
}

#[derive(Clone)]
pub enum ThumbState {
    Pending,
    Ready(Arc<RenderImage>),
    Failed,
}

#[derive(Default)]
pub struct ThumbCache {
    pub dir: Option<PathBuf>,
    pub map: HashMap<PathBuf, ThumbState>,
}

impl ThumbCache {
    /// Switch cache scope if `dir` changed, returning any replaced `RenderImage`s to drop on UI.
    pub fn reset_if_dir_changed(&mut self, dir: Option<&Path>) -> Vec<Arc<RenderImage>> {
        if self.dir.as_deref() == dir {
            return Vec::new();
        }
        self.dir = dir.map(Path::to_path_buf);
        self.drain_images()
    }

    pub fn drain_images(&mut self) -> Vec<Arc<RenderImage>> {
        let mut dropped = Vec::new();
        for (_, state) in self.map.drain() {
            if let ThumbState::Ready(img) = state {
                dropped.push(img);
            }
        }
        dropped
    }

    pub fn get(&self, path: &Path) -> Option<&ThumbState> {
        self.map.get(path)
    }

    pub fn insert_result(&mut self, path: PathBuf, img: Option<Arc<RenderImage>>) -> Option<Arc<RenderImage>> {
        let next = match img {
            Some(ri) => ThumbState::Ready(ri),
            None => ThumbState::Failed,
        };
        match self.map.insert(path, next) {
            Some(ThumbState::Ready(old)) => Some(old),
            _ => None,
        }
    }
}

/// Center-crop cover resize of non-premultiplied RGBA8 into BGRA8 `(dst_w x dst_h)`.
pub fn cover_crop_resize_rgba_to_bgra(
    src: &[u8],
    sw: u32,
    sh: u32,
    dst_w: u32,
    dst_h: u32,
) -> Vec<u8> {
    let mut out = vec![0u8; (dst_w as usize) * (dst_h as usize) * 4];
    if sw == 0 || sh == 0 || dst_w == 0 || dst_h == 0 || src.len() < (sw as usize) * (sh as usize) * 4 {
        return out;
    }
    let src_ar = sw as f32 / sh as f32;
    let dst_ar = dst_w as f32 / dst_h as f32;
    let (cw, ch, ox, oy) = if src_ar > dst_ar {
        let cw = (sh as f32 * dst_ar).clamp(1.0, sw as f32);
        (cw, sh as f32, (sw as f32 - cw) * 0.5, 0.0)
    } else {
        let ch = (sw as f32 / dst_ar).clamp(1.0, sh as f32);
        (sw as f32, ch, 0.0, (sh as f32 - ch) * 0.5)
    };
    for y in 0..dst_h {
        let sy = (oy + ((y as f32 + 0.5) / dst_h as f32) * ch).clamp(0.0, (sh - 1) as f32) as usize;
        for x in 0..dst_w {
            let sx = (ox + ((x as f32 + 0.5) / dst_w as f32) * cw).clamp(0.0, (sw - 1) as f32) as usize;
            let si = (sy * sw as usize + sx) * 4;
            let di = ((y * dst_w + x) as usize) * 4;
            out[di] = src[si + 2];
            out[di + 1] = src[si + 1];
            out[di + 2] = src[si];
            out[di + 3] = 255;
        }
    }
    out
}

pub fn build_thumb_ffmpeg_args(path: &Path, seek_secs: f64) -> Vec<String> {
    let ss = if seek_secs > 0.0 {
        format!("{seek_secs:.2}")
    } else {
        "0".to_string()
    };
    vec![
        "-nostdin".to_string(),
        "-loglevel".to_string(),
        "error".to_string(),
        "-ss".to_string(),
        ss,
        "-i".to_string(),
        path.to_string_lossy().into_owned(),
        "-frames:v".to_string(),
        "1".to_string(),
        "-threads".to_string(),
        "1".to_string(),
        "-vf".to_string(),
        format!(
            "scale={THUMB_W}:{THUMB_H}:force_original_aspect_ratio=increase,crop={THUMB_W}:{THUMB_H}"
        ),
        "-f".to_string(),
        "rawvideo".to_string(),
        "-pix_fmt".to_string(),
        "bgra".to_string(),
        "-".to_string(),
    ]
}

fn decode_video_thumb_at(
    path: &Path,
    seek_secs: f64,
    active_children: &Arc<Mutex<Vec<(u64, Child)>>>,
    gen_flag: &Arc<AtomicU64>,
    job_gen: u64,
    child_id: u64,
) -> Option<Vec<u8>> {
    if gen_flag.load(AtomicOrdering::Acquire) != job_gen {
        return None;
    }
    let mut cmd = Command::new(exe_name("ffmpeg"));
    hide_console_window(&mut cmd);
    let mut child = cmd
        .args(build_thumb_ffmpeg_args(path, seek_secs))
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let mut stdout = child.stdout.take()?;
    active_children.lock().unwrap().push((child_id, child));

    let expected = (THUMB_W as usize) * (THUMB_H as usize) * 4;
    let mut buf = vec![0u8; expected];
    let mut off = 0usize;
    let mut ok = true;
    while off < expected {
        if gen_flag.load(AtomicOrdering::Acquire) != job_gen {
            ok = false;
            break;
        }
        match stdout.read(&mut buf[off..]) {
            Ok(0) => {
                ok = false;
                break;
            }
            Ok(n) => off += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => {
                ok = false;
                break;
            }
        }
    }
    drop(stdout);

    let mut slot = active_children.lock().unwrap();
    if let Some(pos) = slot.iter().position(|(id, _)| *id == child_id) {
        let (_, mut c) = slot.swap_remove(pos);
        if !ok {
            let _ = c.kill();
        }
        let _ = c.wait();
    }
    if ok { Some(buf) } else { None }
}

struct ThumbJob {
    generation: u64,
    path: PathBuf,
    kind: MediaKind,
}

pub struct ThumbResult {
    pub generation: u64,
    pub path: PathBuf,
    pub image: Option<Arc<RenderImage>>,
}

struct ThumbQueue {
    jobs: VecDeque<ThumbJob>,
    shutdown: bool,
}

/// Small 2-thread lazy async thumbnail generator with generation cancellation
/// and tracked `ffmpeg` child reaping (zero orphan processes on folder change or exit).
pub struct ThumbWorker {
    queue: Arc<(Mutex<ThumbQueue>, Condvar)>,
    generation: Arc<AtomicU64>,
    active_children: Arc<Mutex<Vec<(u64, Child)>>>,
    threads: Vec<thread::JoinHandle<()>>,
}

impl ThumbWorker {
    pub fn spawn() -> (Self, mpsc::Receiver<ThumbResult>) {
        let queue = Arc::new((
            Mutex::new(ThumbQueue {
                jobs: VecDeque::new(),
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let generation = Arc::new(AtomicU64::new(1));
        let next_child_id = Arc::new(AtomicU64::new(1));
        let active_children: Arc<Mutex<Vec<(u64, Child)>>> = Arc::new(Mutex::new(Vec::new()));
        let (tx, rx) = mpsc::channel::<ThumbResult>();

        let mut threads = Vec::with_capacity(2);
        for idx in 0..2 {
            let q = Arc::clone(&queue);
            let g = Arc::clone(&generation);
            let cid = Arc::clone(&next_child_id);
            let ac = Arc::clone(&active_children);
            let tx_i = tx.clone();
            let h = thread::Builder::new()
                .name(format!("monoascii-thumb-{idx}"))
                .spawn(move || loop {
                    let job = {
                        let (lock, cv) = &*q;
                        let mut guard = lock.lock().unwrap();
                        while guard.jobs.is_empty() && !guard.shutdown {
                            guard = cv.wait(guard).unwrap();
                        }
                        if guard.shutdown {
                            break;
                        }
                        guard.jobs.pop_front()
                    };
                    let Some(job) = job else { continue };
                    if g.load(AtomicOrdering::Acquire) != job.generation {
                        continue;
                    }
                    let bgra_opt = match job.kind {
                        MediaKind::Image => image::open(&job.path).ok().map(|img| {
                            let rgba = img.to_rgba8();
                            let (sw, sh) = rgba.dimensions();
                            cover_crop_resize_rgba_to_bgra(rgba.as_raw(), sw, sh, THUMB_W, THUMB_H)
                        }),
                        MediaKind::Video => {
                            let id1 = cid.fetch_add(1, AtomicOrdering::Relaxed);
                            decode_video_thumb_at(&job.path, 0.5, &ac, &g, job.generation, id1)
                                .or_else(|| {
                                    if g.load(AtomicOrdering::Acquire) != job.generation {
                                        return None;
                                    }
                                    let id2 = cid.fetch_add(1, AtomicOrdering::Relaxed);
                                    decode_video_thumb_at(
                                        &job.path,
                                        0.0,
                                        &ac,
                                        &g,
                                        job.generation,
                                        id2,
                                    )
                                })
                        }
                        MediaKind::PresetJson => None,
                    };
                    if g.load(AtomicOrdering::Acquire) != job.generation {
                        continue;
                    }
                    let image = bgra_opt.and_then(|b| bgra_to_render_image(b, THUMB_W, THUMB_H).ok());
                    if tx_i
                        .send(ThumbResult {
                            generation: job.generation,
                            path: job.path,
                            image,
                        })
                        .is_err()
                    {
                        break;
                    }
                })
                .expect("failed to spawn thumbnail worker");
            threads.push(h);
        }

        (
            Self {
                queue,
                generation,
                active_children,
                threads,
            },
            rx,
        )
    }

    pub fn current_gen(&self) -> u64 {
        self.generation.load(AtomicOrdering::Acquire)
    }

    pub fn cancel_active(&self) -> u64 {
        let next = self.generation.fetch_add(1, AtomicOrdering::AcqRel) + 1;
        {
            let (lock, _) = &*self.queue;
            lock.lock().unwrap().jobs.clear();
        }
        let mut slot = self.active_children.lock().unwrap();
        for (_, mut c) in slot.drain(..) {
            let _ = c.kill();
            let _ = c.wait();
        }
        next
    }

    pub fn enqueue(&self, generation: u64, path: PathBuf, kind: MediaKind) {
        let (lock, cv) = &*self.queue;
        let mut guard = lock.lock().unwrap();
        if guard.jobs.len() < 256 {
            guard.jobs.push_back(ThumbJob {
                generation,
                path,
                kind,
            });
            cv.notify_one();
        }
    }
}

impl Drop for ThumbWorker {
    fn drop(&mut self) {
        self.cancel_active();
        {
            let (lock, cv) = &*self.queue;
            lock.lock().unwrap().shutdown = true;
            cv.notify_all();
        }
        for h in self.threads.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("monoascii_folder_{tag}_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn natural_sort_filtering_and_wrap_around() {
        let dir = make_temp_dir("scan");
        for name in [
            "wall10.png",
            "wall2.png",
            "Alpha.WEBP",
            "clip.mp4",
            "notes.txt",
            "preset.json",
        ] {
            fs::write(dir.join(name), b"x").unwrap();
        }
        fs::create_dir_all(dir.join("nested")).unwrap();
        fs::write(dir.join("nested/ignored.png"), b"x").unwrap();

        let mut idx = FolderIndex::scan_dir(&dir);
        let names: Vec<&str> = idx.entries.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(names, vec!["Alpha.WEBP", "clip.mp4", "wall2.png", "wall10.png"]);

        idx.select_path(&dir.join("Alpha.WEBP"));
        assert_eq!(idx.current, 0);
        assert_eq!(idx.step_entry(-1).unwrap().0, 3);
        assert_eq!(idx.step_entry(1).unwrap().0, 1);

        let f = idx.filtered("wall");
        assert_eq!(f.len(), 2);
        assert_eq!(f[0].1.name, "wall2.png");
        assert_eq!(f[1].1.name, "wall10.png");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn quick_save_path_collision_suffixing() {
        let dir = make_temp_dir("qsave");
        let src = dir.join("sunset.webp");
        fs::write(&src, b"orig").unwrap();

        let p1 = quick_save_path(&src, "crt", "png");
        assert_eq!(p1, dir.join("monoascii").join("sunset_crt.png"));
        fs::create_dir_all(p1.parent().unwrap()).unwrap();
        fs::write(&p1, b"1").unwrap();

        let p2 = quick_save_path(&src, "crt", "png");
        assert_eq!(p2, dir.join("monoascii").join("sunset_crt_2.png"));
        fs::write(&p2, b"2").unwrap();

        let p3 = quick_save_path(&src, "crt", "png");
        assert_eq!(p3, dir.join("monoascii").join("sunset_crt_3.png"));

        let pv = quick_save_path(&src, "", ".mp4");
        assert_eq!(pv, dir.join("monoascii").join("sunset_custom.mp4"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn thumb_cache_lifecycle_and_cover_crop() {
        // 4x2 pure red RGBA -> 2x2 BGRA cover crop
        let mut src = vec![0u8; 4 * 2 * 4];
        for px in src.chunks_exact_mut(4) {
            px[0] = 250;
            px[1] = 10;
            px[2] = 5;
            px[3] = 255;
        }
        let bgra = cover_crop_resize_rgba_to_bgra(&src, 4, 2, 2, 2);
        assert_eq!(bgra.len(), 2 * 2 * 4);
        assert_eq!(&bgra[0..4], &[5, 10, 250, 255]);

        let args = build_thumb_ffmpeg_args(Path::new("clip.mp4"), 0.5);
        assert!(args.windows(2).any(|w| w == ["-threads", "1"]));
        assert!(args.windows(2).any(|w| w == ["-ss", "0.50"]));
        let args0 = build_thumb_ffmpeg_args(Path::new("clip.mp4"), 0.0);
        assert!(args0.windows(2).any(|w| w == ["-ss", "0"]));

        let mut cache = ThumbCache::default();
        let p = PathBuf::from("/tmp/a/x.png");
        let ri = bgra_to_render_image(vec![0u8; (THUMB_W * THUMB_H * 4) as usize], THUMB_W, THUMB_H).unwrap();
        assert!(cache.reset_if_dir_changed(Some(Path::new("/tmp/a"))).is_empty());
        assert!(cache.insert_result(p.clone(), Some(ri)).is_none());
        assert!(matches!(cache.get(&p), Some(ThumbState::Ready(_))));
        // Same dir keeps cache intact; different dir drains and clears.
        assert!(cache.reset_if_dir_changed(Some(Path::new("/tmp/a"))).is_empty());
        assert_eq!(cache.reset_if_dir_changed(Some(Path::new("/tmp/b"))).len(), 1);
        assert!(cache.get(&p).is_none());
    }
}
