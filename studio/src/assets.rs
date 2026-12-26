use std::borrow::Cow;

use gpui::{AssetSource, Result, SharedString};

pub struct StudioAssets;

pub const ALL_ICONS: &[(&str, &[u8])] = &[
    ("icons/panel-left.svg", include_bytes!("../assets/icons/panel-left.svg")),
    ("icons/panel-right.svg", include_bytes!("../assets/icons/panel-right.svg")),
    ("icons/more-horizontal.svg", include_bytes!("../assets/icons/more-horizontal.svg")),
    ("icons/folder-open.svg", include_bytes!("../assets/icons/folder-open.svg")),
    ("icons/folder.svg", include_bytes!("../assets/icons/folder.svg")),
    ("icons/image.svg", include_bytes!("../assets/icons/image.svg")),
    ("icons/eye.svg", include_bytes!("../assets/icons/eye.svg")),
    ("icons/maximize.svg", include_bytes!("../assets/icons/maximize.svg")),
    ("icons/minimize.svg", include_bytes!("../assets/icons/minimize.svg")),
    ("icons/search.svg", include_bytes!("../assets/icons/search.svg")),
    ("icons/x.svg", include_bytes!("../assets/icons/x.svg")),
    ("icons/plus.svg", include_bytes!("../assets/icons/plus.svg")),
    ("icons/save.svg", include_bytes!("../assets/icons/save.svg")),
    ("icons/check.svg", include_bytes!("../assets/icons/check.svg")),
    ("icons/rotate-ccw.svg", include_bytes!("../assets/icons/rotate-ccw.svg")),
    ("icons/pin.svg", include_bytes!("../assets/icons/pin.svg")),
    ("icons/pin-filled.svg", include_bytes!("../assets/icons/pin-filled.svg")),
    ("icons/pencil.svg", include_bytes!("../assets/icons/pencil.svg")),
    ("icons/trash.svg", include_bytes!("../assets/icons/trash.svg")),
    ("icons/chevron-down.svg", include_bytes!("../assets/icons/chevron-down.svg")),
    ("icons/chevron-left.svg", include_bytes!("../assets/icons/chevron-left.svg")),
    ("icons/chevron-right.svg", include_bytes!("../assets/icons/chevron-right.svg")),
    ("icons/terminal.svg", include_bytes!("../assets/icons/terminal.svg")),
    ("icons/download.svg", include_bytes!("../assets/icons/download.svg")),
    ("icons/import.svg", include_bytes!("../assets/icons/import.svg")),
    ("icons/export.svg", include_bytes!("../assets/icons/export.svg")),
    ("icons/play.svg", include_bytes!("../assets/icons/play.svg")),
    ("icons/pause.svg", include_bytes!("../assets/icons/pause.svg")),
    ("icons/film.svg", include_bytes!("../assets/icons/film.svg")),
    ("icons/camera.svg", include_bytes!("../assets/icons/camera.svg")),
];

impl AssetSource for StudioAssets {
    fn load(&self, path: &str) -> Result<Option<Cow<'static, [u8]>>> {
        Ok(ALL_ICONS
            .iter()
            .find(|(p, _)| *p == path)
            .map(|(_, bytes)| Cow::Borrowed(*bytes)))
    }

    fn list(&self, path: &str) -> Result<Vec<SharedString>> {
        Ok(ALL_ICONS
            .iter()
            .filter(|(p, _)| p.starts_with(path))
            .map(|(p, _)| SharedString::from(*p))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_embedded_svgs_load_valid_bytes() {
        let src = StudioAssets;
        let listed = src.list("icons/").expect("list failed");
        assert_eq!(listed.len(), ALL_ICONS.len());
        for (path, _) in ALL_ICONS {
            let bytes = src
                .load(path)
                .expect("load failed")
                .expect("missing asset");
            let text = std::str::from_utf8(&bytes).expect("utf8 svg");
            assert!(text.contains("<svg") && text.contains("</svg>"), "invalid svg: {path}");
            assert!(text.contains("currentColor"), "svg should use currentColor: {path}");
        }
    }
}
