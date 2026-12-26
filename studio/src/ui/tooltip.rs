use gpui::{AnyView, App, Context, Hsla, SharedString, Svg, Window, div, prelude::*, px, rems, rgb, svg};

pub struct TooltipView {
    text: SharedString,
}

impl Render for TooltipView {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .px(rems(0.5))
            .py(rems(0.25))
            .rounded(px(4.0))
            .bg(rgb(0x18181c))
            .border_1()
            .border_color(rgb(0x3f3f46))
            .shadow_md()
            .text_size(rems(0.68))
            .text_color(rgb(0xe4e4e7))
            .child(self.text.clone())
    }
}

pub fn make_tooltip(text: impl Into<SharedString>) -> impl Fn(&mut Window, &mut App) -> AnyView + 'static {
    let text: SharedString = text.into();
    move |_window, cx| {
        let t = text.clone();
        cx.new(|_| TooltipView { text: t }).into()
    }
}

pub fn icon(path: &'static str, size_rem: f32, color: impl Into<Hsla>) -> Svg {
    svg()
        .path(path)
        .size(rems(size_rem))
        .flex_shrink_0()
        .text_color(color)
}
