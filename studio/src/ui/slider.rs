use std::cell::RefCell;
use std::rc::Rc;

use gpui::{
    Bounds, MouseButton, MouseDownEvent, Pixels, ScrollEvent, SharedString, Window, div,
    prelude::*, px, rems, rgb,
};

use crate::ui::text_input::{TextInputProps, TextInputState, render_text_input};

pub const SCROLL_PIXEL_STEP: f32 = 20.0;

/// Pure helper turning a GPUI scroll delta into discrete slider steps (+N = scroll up/increase, -N = scroll down/decrease).
/// On Wayland (`gpui_platform_linux`), `vertical_modifier = -1.0` and `horizontal_modifier = -1.0`,
/// so scroll-up arrives positive (`> 0.0`) and scroll-down arrives negative (`< 0.0`).
/// Discrete wheel notches emit `SCROLL_LINES = 3.0`, so we use `signum()` for 1 crisp step per notch.
pub fn accumulate_scroll_steps(accum: &mut f32, is_pixels: bool, axis_value: f32) -> i32 {
    if !axis_value.is_finite() || axis_value.abs() < 1e-4 {
        return 0;
    }
    if !is_pixels {
        *accum = 0.0;
        return if axis_value > 0.0 { 1 } else { -1 };
    }
    if *accum != 0.0 && accum.signum() != axis_value.signum() {
        *accum = 0.0;
    }
    *accum += axis_value;
    let steps = (*accum / SCROLL_PIXEL_STEP).trunc() as i32;
    if steps != 0 {
        *accum -= steps as f32 * SCROLL_PIXEL_STEP;
    }
    steps
}

#[derive(Clone, Default)]
pub struct SliderTrackRef(pub Rc<RefCell<Option<Bounds<Pixels>>>>);

impl SliderTrackRef {
    pub fn ratio_for_x(&self, x: Pixels) -> Option<f32> {
        let b = (*self.0.borrow())?;
        let left: f32 = b.origin.x.into();
        let width: f32 = b.size.width.into();
        if width <= 1.0 {
            return None;
        }
        let px_x: f32 = x.into();
        Some(((px_x - left) / width).clamp(0.0, 1.0))
    }
}

pub fn snap_slider_value(ratio: f32, min: f32, max: f32, step: f32) -> f32 {
    let raw = min + ratio.clamp(0.0, 1.0) * (max - min);
    let snapped = if step > 0.0 {
        ((raw - min) / step).round() * step + min
    } else {
        raw
    };
    snapped.clamp(min, max)
}

pub fn step_slider_value(
    current: f32,
    dir: f32,
    min: f32,
    max: f32,
    is_int: bool,
    normal_step: f32,
    shift_step: f32,
    shift: bool,
) -> f32 {
    let step = if shift { shift_step } else { normal_step };
    let next = current + dir * step;
    if is_int {
        next.round().clamp(min, max)
    } else {
        ((next * 1000.0).round() / 1000.0).clamp(min, max)
    }
}

pub fn parse_clamped_value(text: &str, min: f32, max: f32, is_int: bool) -> Option<f32> {
    let trimmed = text.trim();
    if trimmed.is_empty() || trimmed == "-" || trimmed == "." || trimmed == "-." {
        return None;
    }
    let val: f32 = trimmed.parse().ok()?;
    if !val.is_finite() {
        return None;
    }
    let clamped = val.clamp(min, max);
    if is_int {
        Some(clamped.round())
    } else {
        Some((clamped * 1000.0).round() / 1000.0)
    }
}

pub struct SliderProps<'a> {
    pub label: SharedString,
    pub value_text: SharedString,
    pub value: f32,
    pub min: f32,
    pub max: f32,
    pub disabled: bool,
    pub active: bool,
    pub focused: bool,
    pub editing: bool,
    pub edit_state: Option<&'a TextInputState>,
    pub track: SliderTrackRef,
}

pub fn render_slider(
    props: SliderProps<'_>,
    on_down: impl Fn(&MouseDownEvent, &mut Window, &mut gpui::App) + 'static,
    on_value_click: impl Fn(&MouseDownEvent, &mut Window, &mut gpui::App) + 'static,
    on_scroll: impl Fn(&ScrollEvent, &mut Window, &mut gpui::App) + 'static,
) -> impl IntoElement {
    let frac = if props.max > props.min {
        ((props.value - props.min) / (props.max - props.min)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let track_ref = props.track.0.clone();
    let label_color = if props.disabled {
        rgb(0x52525b)
    } else if props.focused {
        rgb(0xe4e4e7)
    } else {
        rgb(0xa1a1aa)
    };
    let val_color = if props.disabled {
        rgb(0x52525b)
    } else if props.active || props.focused {
        rgb(0xffffff)
    } else {
        rgb(0xe4e4e7)
    };
    let fill_color = if props.disabled {
        rgb(0x2e2e36)
    } else if props.active || props.focused {
        rgb(0xffffff)
    } else {
        rgb(0xd4d4d8)
    };
    let thumb_border = if props.disabled {
        rgb(0x3f3f46)
    } else if props.active || props.focused {
        rgb(0xffffff)
    } else {
        rgb(0xe4e4e7)
    };

    let readout = if props.editing
        && let Some(es) = props.edit_state
    {
        render_text_input(
            es,
            TextInputProps {
                placeholder: "".into(),
                focused: true,
                compact: true,
                mono: true,
                align_end: true,
                leading_icon: None,
            },
            |_ev, _win, _cx| {},
        )
        .into_any_element()
    } else {
        div()
            .px(rems(0.28))
            .py(px(1.0))
            .rounded(px(3.0))
            .text_size(rems(0.73))
            .text_color(val_color)
            .font_family("monospace")
            .when(!props.disabled, |d| {
                d.cursor_text()
                    .hover(|h| h.bg(rgb(0x1d1d23)).text_color(rgb(0xffffff)))
                    .on_mouse_down(MouseButton::Left, move |ev, win, cx| {
                        cx.stop_propagation();
                        on_value_click(ev, win, cx);
                    })
            })
            .child(props.value_text)
            .into_any_element()
    };

    div()
        .flex()
        .flex_col()
        .gap(rems(0.14))
        .px(rems(0.26))
        .py(rems(0.12))
        .mx(rems(-0.26))
        .rounded(px(4.0))
        .border_1()
        .border_color(if props.focused && !props.disabled {
            rgb(0x52525b)
        } else {
            rgb(0x111114)
        })
        .when(props.disabled, |el| el.opacity(0.55))
        .when(!props.disabled, |el| {
            el.on_scroll(move |ev: &ScrollEvent, win, cx| {
                on_scroll(ev, win, cx);
            })
        })
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .text_size(rems(0.76))
                .child(div().text_color(label_color).child(props.label))
                .child(readout),
        )
        .child(
            // Inset horizontally by thumb radius (0.34rem) so thumbs at 0% / 100% never clip past panel edges.
            div()
                .w_full()
                .h(rems(0.88))
                .px(rems(0.34))
                .flex()
                .items_center()
                .when(!props.disabled, |el| el.cursor_ew_resize())
                .when(!props.disabled, |el| {
                    el.on_mouse_down(MouseButton::Left, move |ev, win, cx| {
                        cx.stop_propagation();
                        on_down(ev, win, cx);
                    })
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
                                        .bg(fill_color)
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
                                .bg(rgb(0x111114))
                                .border_1()
                                .border_color(thumb_border),
                        ),
                ),
        )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slider_stepping_normal_shift_and_clamping() {
        assert_eq!(step_slider_value(14.0, 1.0, 6.0, 24.0, true, 1.0, 2.0, false), 15.0);
        assert_eq!(step_slider_value(14.0, -1.0, 6.0, 24.0, true, 1.0, 2.0, false), 13.0);
        assert_eq!(step_slider_value(14.0, 1.0, 6.0, 24.0, true, 1.0, 2.0, true), 16.0);
        assert_eq!(step_slider_value(6.0, -1.0, 6.0, 24.0, true, 1.0, 2.0, true), 6.0);
        assert_eq!(step_slider_value(24.0, 1.0, 6.0, 24.0, true, 1.0, 2.0, false), 24.0);

        assert!((step_slider_value(1.0, 1.0, 0.5, 2.5, false, 0.05, 0.01, false) - 1.05).abs() < 1e-4);
        assert!((step_slider_value(1.0, -1.0, 0.5, 2.5, false, 0.05, 0.01, true) - 0.99).abs() < 1e-4);
        assert!((step_slider_value(2.49, 1.0, 0.5, 2.5, false, 0.05, 0.01, false) - 2.50).abs() < 1e-4);
        assert!((step_slider_value(0.50, -1.0, 0.5, 2.5, false, 0.05, 0.01, false) - 0.50).abs() < 1e-4);

        assert!((step_slider_value(0.045, 1.0, 0.0, 0.30, false, 0.01, 0.005, false) - 0.055).abs() < 1e-4);
        assert!((step_slider_value(0.045, -1.0, 0.0, 0.30, false, 0.01, 0.005, true) - 0.040).abs() < 1e-4);
        assert!((step_slider_value(0.002, -1.0, 0.0, 0.30, false, 0.01, 0.005, true) - 0.0).abs() < 1e-4);
    }

    #[test]
    fn slider_numeric_parsing_validation_and_clamping() {
        assert_eq!(parse_clamped_value("12", 6.0, 24.0, true), Some(12.0));
        assert_eq!(parse_clamped_value("2", 6.0, 24.0, true), Some(6.0));
        assert_eq!(parse_clamped_value("99", 6.0, 24.0, true), Some(24.0));
        assert_eq!(parse_clamped_value("12.6", 6.0, 24.0, true), Some(13.0));
        assert_eq!(parse_clamped_value("  -0.25 ", -0.4, 0.4, false), Some(-0.25));
        assert_eq!(parse_clamped_value("9.5", 0.5, 2.5, false), Some(2.5));
        assert_eq!(parse_clamped_value("", 0.0, 1.0, false), None);
        assert_eq!(parse_clamped_value("-", -1.0, 1.0, false), None);
        assert_eq!(parse_clamped_value("abc", 0.0, 1.0, false), None);
        assert_eq!(parse_clamped_value("NaN", 0.0, 1.0, false), None);
        assert_eq!(parse_clamped_value("inf", 0.0, 1.0, false), None);
    }

    #[test]
    fn slider_scroll_delta_lines_and_pixels_accumulation() {
        let mut acc = 0.0_f32;
        // Discrete wheel notches (Wayland sends SCROLL_LINES = 3.0 per click)
        assert_eq!(accumulate_scroll_steps(&mut acc, false, 3.0), 1);
        assert_eq!(acc, 0.0);
        assert_eq!(accumulate_scroll_steps(&mut acc, false, -3.0), -1);
        assert_eq!(accumulate_scroll_steps(&mut acc, false, 0.0), 0);

        // Touchpad pixel deltas: accumulate until 20px threshold
        assert_eq!(accumulate_scroll_steps(&mut acc, true, 8.0), 0);
        assert_eq!(accumulate_scroll_steps(&mut acc, true, 10.0), 0);
        assert_eq!(accumulate_scroll_steps(&mut acc, true, 5.0), 1);
        assert!((acc - 3.0).abs() < 1e-4);

        // Direction reversal resets accumulator immediately
        assert_eq!(accumulate_scroll_steps(&mut acc, true, -10.0), 0);
        assert!((acc - (-10.0)).abs() < 1e-4);
        assert_eq!(accumulate_scroll_steps(&mut acc, true, -12.0), -1);
        assert!((acc - (-2.0)).abs() < 1e-4);

        // Large single pixel swipe emits multiple steps proportionally
        acc = 0.0;
        assert_eq!(accumulate_scroll_steps(&mut acc, true, 45.0), 2);
        assert!((acc - 5.0).abs() < 1e-4);
    }
}
