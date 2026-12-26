use gpui::{MouseButton, SharedString, Window, div, prelude::*, px, rems, rgb};

use crate::ui::tooltip::icon;

/// Unambiguous rounded checkbox with a crisp embedded SVG checkmark when checked.
pub fn render_checkbox(
    label: impl Into<SharedString>,
    checked: bool,
    on_toggle: impl Fn(&mut Window, &mut gpui::App) + 'static,
) -> impl IntoElement {
    div()
        .flex()
        .items_center()
        .gap(rems(0.45))
        .cursor_pointer()
        .text_size(rems(0.78))
        .text_color(if checked { rgb(0xe4e4e7) } else { rgb(0xa1a1aa) })
        .hover(|h| h.text_color(rgb(0xffffff)))
        .on_mouse_down(MouseButton::Left, move |_ev, win, cx| {
            cx.stop_propagation();
            on_toggle(win, cx);
        })
        .child(
            div()
                .w(rems(0.92))
                .h(rems(0.92))
                .rounded(px(3.0))
                .border_1()
                .flex()
                .items_center()
                .justify_center()
                .flex_shrink_0()
                .when(checked, |d| {
                    d.bg(rgb(0xf4f4f5))
                        .border_color(rgb(0xf4f4f5))
                        .child(icon("icons/check.svg", 0.68, rgb(0x09090b)))
                })
                .when(!checked, |d| {
                    d.bg(rgb(0x141416)).border_color(rgb(0x3f3f46))
                }),
        )
        .child(label.into())
}
