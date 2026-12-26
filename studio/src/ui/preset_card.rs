use gpui::{MouseButton, SharedString, Window, div, prelude::*, px, rems, rgb};

pub fn render_preset_card(
    title: impl Into<SharedString>,
    subtitle: impl Into<SharedString>,
    active: bool,
    on_click: impl Fn(&mut Window, &mut gpui::App) + 'static,
) -> impl IntoElement {
    div()
        .flex()
        .flex_col()
        .gap(rems(0.14))
        .p(rems(0.48))
        .rounded(px(5.0))
        .border_1()
        .cursor_pointer()
        .when(active, |el| {
            el.bg(rgb(0x23232a)).border_color(rgb(0xe4e4e7))
        })
        .when(!active, |el| {
            el.bg(rgb(0x17171b))
                .border_color(rgb(0x222227))
                .hover(|h| h.bg(rgb(0x1f1f25)).border_color(rgb(0x34343d)))
        })
        .on_mouse_down(MouseButton::Left, move |_ev, win, cx| {
            cx.stop_propagation();
            on_click(win, cx);
        })
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap(rems(0.25))
                .child(
                    div()
                        .text_size(rems(0.76))
                        .truncate()
                        .text_color(if active { rgb(0xffffff) } else { rgb(0xe4e4e7) })
                        .child(title.into()),
                )
                .when(active, |el| {
                    el.child(
                        div()
                            .flex_shrink_0()
                            .w(rems(0.32))
                            .h(rems(0.32))
                            .rounded_full()
                            .bg(rgb(0xf4f4f5)),
                    )
                }),
        )
        .child(
            div()
                .text_color(if active { rgb(0xb4b4be) } else { rgb(0x71717a) })
                .text_size(rems(0.64))
                .truncate()
                .child(subtitle.into()),
        )
}
