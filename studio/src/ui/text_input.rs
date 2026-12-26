use gpui::{
    KeyDownEvent, MouseButton, MouseDownEvent, SharedString, Window, div, prelude::*, px, rems,
    rgb,
};

use crate::ui::tooltip::icon;

/// Character-indexed text input state supporting caret navigation,
/// insertion/deletion at cursor, and optional select-all replacement on first key.
#[derive(Clone, Debug, Default)]
pub struct TextInputState {
    pub text: String,
    pub cursor: usize,
    pub select_all: bool,
    pub max_len: usize,
    pub numeric_only: bool,
}

impl TextInputState {
    pub fn new(initial: &str, max_len: usize, numeric_only: bool, select_all: bool) -> Self {
        let len = initial.chars().count();
        Self {
            text: initial.to_string(),
            cursor: len,
            select_all,
            max_len,
            numeric_only,
        }
    }

    pub fn clear(&mut self) {
        self.text.clear();
        self.cursor = 0;
        self.select_all = false;
    }

    pub fn set(&mut self, value: &str, select_all: bool) {
        self.text = value.to_string();
        self.cursor = value.chars().count();
        self.select_all = select_all;
    }

    fn byte_idx(&self, char_idx: usize) -> usize {
        self.text
            .char_indices()
            .nth(char_idx)
            .map(|(b, _)| b)
            .unwrap_or(self.text.len())
    }

    pub fn split_at_cursor(&self) -> (&str, &str) {
        let b = self.byte_idx(self.cursor);
        (&self.text[..b], &self.text[b..])
    }

    pub fn move_left(&mut self) {
        if self.select_all {
            self.select_all = false;
            self.cursor = 0;
        } else if self.cursor > 0 {
            self.cursor -= 1;
        }
    }

    pub fn move_right(&mut self) {
        let len = self.text.chars().count();
        if self.select_all {
            self.select_all = false;
            self.cursor = len;
        } else if self.cursor < len {
            self.cursor += 1;
        }
    }

    pub fn move_home(&mut self) {
        self.select_all = false;
        self.cursor = 0;
    }

    pub fn move_end(&mut self) {
        self.select_all = false;
        self.cursor = self.text.chars().count();
    }

    pub fn backspace(&mut self) {
        if self.select_all {
            self.clear();
            return;
        }
        if self.cursor == 0 {
            return;
        }
        let start = self.byte_idx(self.cursor - 1);
        let end = self.byte_idx(self.cursor);
        self.text.replace_range(start..end, "");
        self.cursor -= 1;
    }

    pub fn delete_forward(&mut self) {
        if self.select_all {
            self.clear();
            return;
        }
        let len = self.text.chars().count();
        if self.cursor >= len {
            return;
        }
        let start = self.byte_idx(self.cursor);
        let end = self.byte_idx(self.cursor + 1);
        self.text.replace_range(start..end, "");
    }

    pub fn insert_str(&mut self, s: &str) {
        let filtered: String = s
            .chars()
            .filter(|c| {
                if self.numeric_only {
                    c.is_ascii_digit() || *c == '.' || *c == '-'
                } else {
                    !c.is_control()
                }
            })
            .collect();
        if filtered.is_empty() {
            return;
        }
        if self.select_all {
            self.text.clear();
            self.cursor = 0;
            self.select_all = false;
        }
        let cur_len = self.text.chars().count();
        let avail = self.max_len.saturating_sub(cur_len);
        if avail == 0 {
            return;
        }
        let to_insert: String = filtered.chars().take(avail).collect();
        let insert_chars = to_insert.chars().count();
        let at = self.byte_idx(self.cursor);
        self.text.insert_str(at, &to_insert);
        self.cursor += insert_chars;
    }

    pub fn handle_key_event(&mut self, ev: &KeyDownEvent) -> bool {
        let key = ev.keystroke.key.as_str();
        match key {
            "left" => {
                self.move_left();
                true
            }
            "right" => {
                self.move_right();
                true
            }
            "home" => {
                self.move_home();
                true
            }
            "end" => {
                self.move_end();
                true
            }
            "backspace" => {
                self.backspace();
                true
            }
            "delete" => {
                self.delete_forward();
                true
            }
            "space" if !self.numeric_only => {
                self.insert_str(" ");
                true
            }
            _ => {
                if !ev.keystroke.modifiers.control
                    && !ev.keystroke.modifiers.alt
                    && !ev.keystroke.modifiers.platform
                    && let Some(ref kc) = ev.keystroke.key_char
                {
                    let before = self.text.len();
                    let before_sel = self.select_all;
                    self.insert_str(kc);
                    return self.text.len() != before || self.select_all != before_sel;
                }
                false
            }
        }
    }
}

pub struct TextInputProps {
    pub placeholder: SharedString,
    pub focused: bool,
    pub compact: bool,
    pub mono: bool,
    pub align_end: bool,
    pub leading_icon: Option<&'static str>,
}

/// Render a crisp dark-mode text input with unmistakable focus state,
/// optional leading SVG icon, and an explicit 1.5px caret.
pub fn render_text_input(
    state: &TextInputState,
    props: TextInputProps,
    on_click: impl Fn(&MouseDownEvent, &mut Window, &mut gpui::App) + 'static,
) -> impl IntoElement {
    let (before, after) = state.split_at_cursor();
    let is_empty = state.text.is_empty();

    let bg = if props.focused {
        rgb(0x18181b)
    } else {
        rgb(0x121215)
    };
    let border = if props.focused {
        rgb(0xa1a1aa)
    } else {
        rgb(0x27272a)
    };

    let caret = div()
        .w(px(1.5))
        .h(rems(if props.compact { 0.78 } else { 0.88 }))
        .flex_shrink_0()
        .bg(rgb(0xf4f4f5));

    let content = if is_empty {
        div()
            .flex()
            .items_center()
            .min_w_0()
            .when(props.focused, |d| d.child(caret))
            .child(
                div()
                    .text_color(rgb(0x52525b))
                    .truncate()
                    .child(props.placeholder),
            )
            .into_any_element()
    } else if state.select_all && props.focused {
        div()
            .flex()
            .items_center()
            .min_w_0()
            .child(
                div()
                    .bg(rgb(0x3f3f4f))
                    .text_color(rgb(0xffffff))
                    .px(px(2.0))
                    .rounded(px(2.0))
                    .child(SharedString::from(state.text.clone())),
            )
            .into_any_element()
    } else {
        div()
            .flex()
            .items_center()
            .min_w_0()
            .when(!before.is_empty(), |d| {
                d.child(
                    div()
                        .text_color(rgb(0xf4f4f5))
                        .child(SharedString::from(before.to_string())),
                )
            })
            .when(props.focused, |d| d.child(caret))
            .when(!after.is_empty(), |d| {
                d.child(
                    div()
                        .text_color(rgb(0xf4f4f5))
                        .child(SharedString::from(after.to_string())),
                )
            })
            .into_any_element()
    };

    div()
        .flex()
        .items_center()
        .gap(rems(0.38))
        .when(props.align_end, |d| d.justify_end())
        .when(props.compact, |d| {
            d.px(rems(0.32))
                .py(px(1.0))
                .min_w(rems(3.1))
                .rounded(px(3.0))
                .text_size(rems(0.72))
        })
        .when(!props.compact, |d| {
            d.px(rems(0.55))
                .py(rems(0.38))
                .w_full()
                .rounded(px(5.0))
                .text_size(rems(0.78))
        })
        .when(props.mono, |d| d.font_family("monospace"))
        .bg(bg)
        .border_1()
        .border_color(border)
        .cursor_text()
        .hover(|h| {
            if props.focused {
                h.border_color(rgb(0xa1a1aa))
            } else {
                h.border_color(rgb(0x3f3f46))
            }
        })
        .on_mouse_down(MouseButton::Left, move |ev, win, cx| {
            cx.stop_propagation();
            on_click(ev, win, cx);
        })
        .when_some(props.leading_icon, |d, ic| {
            d.child(icon(
                ic,
                0.82,
                if props.focused {
                    rgb(0xa1a1aa)
                } else {
                    rgb(0x71717a)
                },
            ))
        })
        .child(div().flex_1().min_w_0().flex().when(props.align_end, |d| d.justify_end()).child(content))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_input_cursor_insert_delete_and_select_all() {
        let mut ti = TextInputState::new("14.0", 12, true, true);
        assert_eq!(ti.cursor, 4);
        assert!(ti.select_all);

        ti.insert_str("8");
        assert_eq!(ti.text, "8");
        assert_eq!(ti.cursor, 1);
        assert!(!ti.select_all);

        ti.insert_str("a.5b");
        assert_eq!(ti.text, "8.5");
        assert_eq!(ti.cursor, 3);

        ti.move_left();
        ti.insert_str("2");
        assert_eq!(ti.text, "8.25");
        assert_eq!(ti.cursor, 3);
        assert_eq!(ti.split_at_cursor(), ("8.2", "5"));

        ti.move_home();
        ti.delete_forward();
        assert_eq!(ti.text, ".25");
        ti.move_end();
        ti.backspace();
        assert_eq!(ti.text, ".2");

        let mut t2 = TextInputState::new("hello", 32, false, true);
        t2.move_left();
        assert!(!t2.select_all);
        assert_eq!(t2.cursor, 0);
        assert_eq!(t2.text, "hello");
        t2.move_right();
        t2.insert_str("X");
        assert_eq!(t2.text, "hXello");
    }
}
