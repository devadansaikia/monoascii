use gpui::{MouseButton, MouseDownEvent, Window, div, prelude::*, px, rems, rgb};

use crate::ui::slider::SliderTrackRef;
use crate::ui::tooltip::{icon, make_tooltip};
use crate::video::format_timestamp;

pub struct TransportProps {
    pub playing: bool,
    pub current_secs: f64,
    pub duration_secs: f64,
    pub scrubbing: bool,
    pub track: SliderTrackRef,
}

pub struct TransportCallbacks {
    pub on_toggle_play: Box<dyn Fn(&mut Window, &mut gpui::App)>,
    pub on_scrub_down: Box<dyn Fn(&MouseDownEvent, &mut Window, &mut gpui::App)>,
}

fn transport_btn(
    id: impl Into<gpui::ElementId>,
    svg_path: &'static str,
    tip: &'static str,
    emphasis: bool,
    on_click: impl Fn(&mut Window, &mut gpui::App) + 'static,
) -> impl IntoElement {
    div()
        .id(id)
        .w(rems(1.65))
        .h(rems(1.65))
        .flex_shrink_0()
        .rounded(px(4.0))
        .border_1()
        .flex()
        .items_center()
        .justify_center()
        .cursor_pointer()
        .when(emphasis, |d| {
            d.bg(rgb(0xf4f4f5))
                .border_color(rgb(0xf4f4f5))
                .hover(|h| h.bg(rgb(0xffffff)))
        })
        .when(!emphasis, |d| {
            d.bg(rgb(0x16161a))
                .border_color(rgb(0x25252c))
                .hover(|h| h.bg(rgb(0x202027)).border_color(rgb(0x3f3f46)))
        })
        .tooltip(make_tooltip(tip))
        .on_mouse_down(MouseButton::Left, move |_ev, win, cx| {
            cx.stop_propagation();
            on_click(win, cx);
        })
        .child(icon(
            svg_path,
            0.78,
            if emphasis {
                rgb(0x09090b)
            } else {
                rgb(0xd4d4d8)
            },
        ))
}

/// Minimalist canvas-docked video transport bar (only mounted when a video is loaded).
pub fn render_transport_bar(props: TransportProps, cb: TransportCallbacks) -> impl IntoElement {
    let frac = if props.duration_secs > 0.001 {
        (props.current_secs / props.duration_secs).clamp(0.0, 1.0) as f32
    } else {
        0.0
    };
    let track_ref = props.track.0.clone();
    let time_label = format!(
        "{} / {}",
        format_timestamp(props.current_secs),
        format_timestamp(props.duration_secs)
    );
    let on_play = cb.on_toggle_play;
    let on_scrub = cb.on_scrub_down;

    div()
        .h(rems(2.5))
        .w_full()
        .flex_shrink_0()
        .bg(rgb(0x0e0e10))
        .border_t_1()
        .border_color(rgb(0x1f1f23))
        .px(rems(0.75))
        .flex()
        .items_center()
        .gap(rems(0.55))
        .on_mouse_down(MouseButton::Left, |_ev, _win, cx| {
            cx.stop_propagation();
        })
        .child(transport_btn(
            ("transport-play-pause", props.playing as usize),
            if props.playing {
                "icons/pause.svg"
            } else {
                "icons/play.svg"
            },
            if props.playing {
                "Pause · Space"
            } else {
                "Play · Space"
            },
            props.playing,
            move |win, cx| on_play(win, cx),
        ))
        // Interactive timeline scrubber inset by thumb radius (0.34rem) so thumb never clips
        .child(
            div()
                .flex_1()
                .min_w_0()
                .h(rems(1.4))
                .px(rems(0.34))
                .flex()
                .items_center()
                .cursor_pointer()
                .on_mouse_down(MouseButton::Left, move |ev, win, cx| {
                    cx.stop_propagation();
                    on_scrub(ev, win, cx);
                })
                .child(
                    div()
                        .relative()
                        .w_full()
                        .h_full()
                        .flex()
                        .items_center()
                        .child(
                            gpui::canvas(
                                move |bounds, _window, _cx| {
                                    *track_ref.borrow_mut() = Some(bounds);
                                },
                                |_bounds, _, _window, _cx| {},
                            )
                            .absolute()
                            .size_full(),
                        )
                        .child(
                            div()
                                .relative()
                                .w_full()
                                .h(px(3.0))
                                .rounded(px(2.0))
                                .bg(rgb(0x26262d))
                                .child(
                                    div()
                                        .absolute()
                                        .left_0()
                                        .top_0()
                                        .h_full()
                                        .rounded(px(2.0))
                                        .bg(if props.scrubbing || props.playing {
                                            rgb(0xffffff)
                                        } else {
                                            rgb(0xd4d4d8)
                                        })
                                        .w(gpui::relative(frac)),
                                ),
                        )
                        .child(
                            div()
                                .absolute()
                                .left(gpui::relative(frac))
                                .ml(rems(-0.34))
                                .w(rems(0.68))
                                .h(rems(0.68))
                                .rounded_full()
                                .bg(rgb(0x0e0e10))
                                .border_1()
                                .border_color(if props.scrubbing {
                                    rgb(0xffffff)
                                } else {
                                    rgb(0xe4e4e7)
                                }),
                        ),
                ),
        )
        .child(
            div()
                .flex_shrink_0()
                .min_w(rems(6.6))
                .text_right()
                .font_family("monospace")
                .text_size(rems(0.70))
                .text_color(rgb(0xa1a1aa))
                .child(time_label),
        )
}
