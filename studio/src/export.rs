use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use crate::state::{StudioParams, build_video_cli_args};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum VideoFormat {
    Mp4,
    Mkv,
    Webm,
    Mov,
}

impl VideoFormat {
    pub fn ext(self) -> &'static str {
        match self {
            VideoFormat::Mp4 => "mp4",
            VideoFormat::Mkv => "mkv",
            VideoFormat::Webm => "webm",
            VideoFormat::Mov => "mov",
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum VideoPixFmt {
    Yuv420p,
    Yuv444p,
}

impl VideoPixFmt {
    pub fn cli_name(self) -> &'static str {
        match self {
            VideoPixFmt::Yuv420p => "yuv420p",
            VideoPixFmt::Yuv444p => "yuv444p",
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum VideoQuality {
    Crisp,
    Balanced,
    Small,
}

impl VideoQuality {
    pub fn crf(self) -> i32 {
        match self {
            VideoQuality::Crisp => 24,
            VideoQuality::Balanced => 31,
            VideoQuality::Small => 36,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct VideoExportOptions {
    pub format: VideoFormat,
    pub quality: VideoQuality,
    pub pix_fmt: VideoPixFmt,
    pub mute_audio: bool,
}

impl Default for VideoExportOptions {
    fn default() -> Self {
        Self {
            format: VideoFormat::Mp4,
            quality: VideoQuality::Balanced,
            pix_fmt: VideoPixFmt::Yuv420p,
            mute_audio: true,
        }
    }
}

pub fn exe_name(base: &str) -> String {
    format!("{base}{}", std::env::consts::EXE_SUFFIX)
}

pub fn hide_console_window(cmd: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    #[cfg(not(windows))]
    {
        let _ = cmd;
    }
}

/// Locate the native `monoascii` CLI binary cleanly.
/// Precedence: `MONOASCII_BIN` env -> exe-relative repo `build/monoascii` -> `./build/monoascii` -> `PATH`.
pub fn discover_monoascii_bin() -> Option<PathBuf> {
    let bin_name = exe_name("monoascii");
    if let Some(env_bin) = std::env::var_os("MONOASCII_BIN") {
        let p = PathBuf::from(env_bin);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let cands = [
            format!("../../build/{bin_name}"),
            format!("../../../build/{bin_name}"),
            format!("../build/{bin_name}"),
            bin_name.clone(),
        ];
        for rel in &cands {
            if let Some(dir) = exe.parent() {
                let cand = dir.join(rel);
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
    }
    let cwd_cand = PathBuf::from("build").join(&bin_name);
    if cwd_cand.is_file() {
        return Some(cwd_cand);
    }
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join(&bin_name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

/// Parse progress lines emitted by `monoascii` (`MA_PROGRESS=1` -> `PROGRESS 142/240`)
/// or fallback `frame=142` / `59%` patterns.
pub fn parse_progress_line(line: &str) -> Option<(u64, u64)> {
    let t = line.trim();
    if let Some(rest) = t.strip_prefix("PROGRESS ") {
        let (done_s, total_s) = rest.split_once('/')?;
        let done: u64 = done_s.trim().parse().ok()?;
        let total: u64 = total_s.trim().parse().ok()?;
        return Some((done, total));
    }
    if let Some(pos) = t.find("frame=") {
        let digits: String = t[pos + 6..]
            .trim_start()
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .collect();
        if let Ok(done) = digits.parse::<u64>() {
            return Some((done, 0));
        }
    }
    if let Some(pos) = t.find('%') {
        let prefix = t[..pos].trim_end();
        let num_str: String = prefix
            .chars()
            .rev()
            .take_while(|c| c.is_ascii_digit())
            .collect::<String>()
            .chars()
            .rev()
            .collect();
        if let Ok(pct) = num_str.parse::<u64>()
            && pct <= 100
        {
            return Some((pct, 100));
        }
    }
    None
}

#[derive(Clone, Debug)]
pub struct ExportProgress {
    pub done_frames: u64,
    pub total_frames: u64,
    pub elapsed_secs: f64,
    pub finished: bool,
    pub cancelled: bool,
    pub error: Option<String>,
}

impl ExportProgress {
    pub fn fraction(&self) -> Option<f32> {
        if self.total_frames > 0 {
            Some((self.done_frames as f32 / self.total_frames as f32).clamp(0.0, 1.0))
        } else {
            None
        }
    }

    pub fn label(&self) -> String {
        if let Some(f) = self.fraction() {
            let pct = (f * 100.0).round() as u32;
            if self.total_frames > 0 && self.total_frames != 100 {
                format!("Exporting · {pct}% ({}/{})", self.done_frames, self.total_frames)
            } else {
                format!("Exporting · {pct}%")
            }
        } else if self.done_frames > 0 {
            format!("Exporting · frame {} ({:.1}s)", self.done_frames, self.elapsed_secs)
        } else {
            format!("Exporting · {:.1}s", self.elapsed_secs)
        }
    }
}

pub struct VideoExportHandle {
    cancel_flag: Arc<AtomicBool>,
    child_slot: Arc<Mutex<Option<Child>>>,
    output_path: PathBuf,
    pub progress: Arc<Mutex<ExportProgress>>,
    thread: Option<thread::JoinHandle<()>>,
}

impl VideoExportHandle {
    pub fn spawn(
        input_path: &Path,
        output_path: PathBuf,
        src_dims: (u32, u32),
        total_frames_hint: u64,
        params: &StudioParams,
        opts: VideoExportOptions,
    ) -> Result<Self, String> {
        let bin = discover_monoascii_bin()
            .ok_or_else(|| "monoascii binary not found — run make first".to_string())?;
        let args = build_video_cli_args(input_path, &output_path, Some(src_dims), params, opts);

        let mut cmd = Command::new(&bin);
        hide_console_window(&mut cmd);
        cmd.args(&args)
            .env("MA_PROGRESS", "1")
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("failed to spawn {}: {e}", bin.display()))?;
        let stderr = child.stderr.take();

        let cancel_flag = Arc::new(AtomicBool::new(false));
        let child_slot: Arc<Mutex<Option<Child>>> = Arc::new(Mutex::new(Some(child)));
        let progress = Arc::new(Mutex::new(ExportProgress {
            done_frames: 0,
            total_frames: total_frames_hint,
            elapsed_secs: 0.0,
            finished: false,
            cancelled: false,
            error: None,
        }));

        let cancel_bg = Arc::clone(&cancel_flag);
        let child_bg = Arc::clone(&child_slot);
        let prog_bg = Arc::clone(&progress);
        let out_bg = output_path.clone();

        let handle = thread::Builder::new()
            .name("monoascii-export".into())
            .spawn(move || {
                let start = Instant::now();
                let mut last_err_line = String::new();
                if let Some(err_stream) = stderr {
                    let reader = BufReader::new(err_stream);
                    for line in reader.lines().map_while(Result::ok) {
                        if cancel_bg.load(Ordering::Acquire) {
                            break;
                        }
                        if let Some((done, total)) = parse_progress_line(&line) {
                            let mut p = prog_bg.lock().unwrap();
                            p.done_frames = done;
                            if total > 0 {
                                p.total_frames = total;
                            }
                            p.elapsed_secs = start.elapsed().as_secs_f64();
                        } else if !line.trim().is_empty() {
                            last_err_line = line;
                        }
                    }
                }

                let status = if let Some(mut c) = child_bg.lock().unwrap().take() {
                    if cancel_bg.load(Ordering::Acquire) {
                        let _ = c.kill();
                    }
                    c.wait().ok()
                } else {
                    None
                };

                let was_cancelled = cancel_bg.load(Ordering::Acquire);
                let ok = !was_cancelled && status.is_some_and(|s| s.success());
                if !ok {
                    let _ = std::fs::remove_file(&out_bg);
                }

                let mut p = prog_bg.lock().unwrap();
                p.elapsed_secs = start.elapsed().as_secs_f64();
                p.cancelled = was_cancelled;
                p.finished = true;
                if !was_cancelled && !ok {
                    p.error = Some(if last_err_line.is_empty() {
                        "monoascii video export failed".to_string()
                    } else {
                        last_err_line
                    });
                }
            })
            .expect("failed to spawn video export thread");

        Ok(Self {
            cancel_flag,
            child_slot,
            output_path,
            progress,
            thread: Some(handle),
        })
    }

    pub fn cancel(&mut self) {
        self.cancel_flag.store(true, Ordering::Release);
        if let Some(mut c) = self.child_slot.lock().unwrap().take() {
            let _ = c.kill();
            let _ = c.wait();
        }
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
        let finished_ok = {
            let p = self.progress.lock().unwrap();
            p.finished && p.error.is_none() && !p.cancelled
        };
        if !finished_ok {
            let _ = std::fs::remove_file(&self.output_path);
        }
    }
}

impl Drop for VideoExportHandle {
    fn drop(&mut self) {
        let still_running = !self.progress.lock().unwrap().finished;
        if still_running {
            self.cancel();
        } else if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_line_parser_matches_cli_and_fallbacks() {
        assert_eq!(parse_progress_line("PROGRESS 142/240"), Some((142, 240)));
        assert_eq!(parse_progress_line("PROGRESS 1/15\n"), Some((1, 15)));
        assert_eq!(parse_progress_line("frame= 88 fps=24.0"), Some((88, 0)));
        assert_eq!(parse_progress_line("Encoding 59%"), Some((59, 100)));
        assert_eq!(parse_progress_line("random log line"), None);
    }

    #[test]
    fn exe_name_uses_platform_suffix() {
        let name = exe_name("monoascii");
        assert!(name.starts_with("monoascii"));
        assert!(name.ends_with(std::env::consts::EXE_SUFFIX));
    }
}
