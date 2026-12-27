#![cfg_attr(
    all(target_os = "windows", not(debug_assertions)),
    windows_subsystem = "windows"
)]

mod app;
mod assets;
mod export;
mod ffi;
mod folder;
mod gpu;
mod presets;
mod state;
mod ui;
mod video;
mod worker;

use std::path::PathBuf;
use std::sync::OnceLock;

use gpui::{App, Bounds, TitlebarOptions, WindowBounds, WindowOptions, prelude::*, px, size};

use crate::app::MonoasciiStudio;

pub fn boot_trace(stage: &str) {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    if *ENABLED.get_or_init(|| std::env::var_os("MONOASCII_DEBUG").is_some_and(|v| v == "1")) {
        eprintln!("[boot] {stage}");
    }
}

fn main() {
    boot_trace("start");
    let initial_path: Option<PathBuf> = std::env::args_os().nth(1).map(PathBuf::from);

    gpui_platform::application()
        .with_assets(assets::StudioAssets)
        .run(move |cx: &mut App| {
        boot_trace("app.run");
        let bounds = Bounds::centered(None, size(px(1440.0), px(880.0)), cx);
        let init_path = initial_path.clone();
        boot_trace("open_window");
        let open_task = cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                titlebar: Some(TitlebarOptions {
                    title: Some("MonoASCII Studio".into()),
                    ..Default::default()
                }),
                app_id: Some("monoascii-studio".to_string()),
                window_min_size: Some(size(px(960.0), px(620.0))),
                ..Default::default()
            },
            |window, cx| {
                let view = cx.new(|cx| MonoasciiStudio::new(init_path, cx));
                let fh = view.read(cx).focus_handle_clone();
                window.focus(&fh, cx);
                view
            },
        );
        cx.spawn(async move |_cx| match open_task.await {
            Ok(_) => boot_trace("window_opened"),
            Err(err) => {
                eprintln!("monoascii-studio: failed to open window: {err:#}");
                std::process::exit(1);
            }
        })
        .detach();
        cx.activate(true);
    });
}
