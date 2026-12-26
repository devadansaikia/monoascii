use std::rc::Rc;

use gpui::{App, MouseButton, SharedString, div, prelude::*, px, rems, rgb};

pub fn render_segmented<T: Copy + PartialEq + 'static>(
    label: impl Into<SharedString>,
    options: &[(T, &'static str)],
    selected: T,
    on_select: impl Fn(T, &mut App) + 'static,
) -> impl IntoElement {
    let cb = Rc::new(on_select);
    let mut row = div()
        .flex()
        .w_full()
        .p(px(2.0))
        .gap(px(2.0))
        .rounded(px(5.0))
        .bg(rgb(0x16161a))
        .border_1()
        .border_color(rgb(0x222227));

    for &(val, text) in options {
        let is_active = val == selected;
        let cb_clone = Rc::clone(&cb);
        row = row.child(
            div()
                .flex_1()
                .min_w_0()
                .py(rems(0.24))
                .px(rems(0.25))
                .rounded(px(4.0))
                .flex()
                .items_center()
                .justify_center()
                .text_size(rems(0.71))
                .cursor_pointer()
                .when(is_active, |el| {
                    el.bg(rgb(0x2b2b33))
                        .text_color(rgb(0xffffff))
                        .border_1()
                        .border_color(rgb(0x3f3f49))
                })
                .when(!is_active, |el| {
                    el.text_color(rgb(0x8e8e98))
                        .border_1()
                        .border_color(rgb(0x16161a))
                        .hover(|h| h.bg(rgb(0x1f1f25)).text_color(rgb(0xd4d4d8)))
                })
                .on_mouse_down(MouseButton::Left, move |_ev, _win, cx| {
                    cx.stop_propagation();
                    cb_clone(val, cx);
                })
                .child(text),
        );
    }

    div()
        .flex()
        .flex_col()
        .gap(rems(0.28))
        .child(
            div()
                .text_size(rems(0.76))
                .text_color(rgb(0xa1a1aa))
                .child(label.into()),
        )
        .child(row)
}
