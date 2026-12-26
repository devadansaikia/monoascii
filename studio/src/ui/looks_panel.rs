use gpui::{AnyElement, MouseButton, SharedString, Window, div, prelude::*, px, rems, rgb};

use crate::presets::{PresetFilter, PresetStore};
use crate::ui::preset_card::render_preset_card;
use crate::ui::text_input::{TextInputProps, TextInputState, render_text_input};
use crate::ui::tooltip::{icon, make_tooltip};

pub struct LooksPanelState<'a> {
    pub store: &'a PresetStore,
    pub active_preset_id: Option<&'a str>,
    pub active_preset_label: String,
    pub active_is_custom: bool,
    pub is_modified: bool,
    pub saved_flash: bool,
    pub menu_open: bool,
    pub search: &'a TextInputState,
    pub search_focused: bool,
    pub filter: PresetFilter,
}

pub struct LooksPanelCallbacks {
    pub on_focus_search: Box<dyn Fn(&mut Window, &mut gpui::App)>,
    pub on_clear_search: Box<dyn Fn(&mut Window, &mut gpui::App)>,
    pub on_filter: Box<dyn Fn(PresetFilter, &mut Window, &mut gpui::App)>,
    pub on_apply: Box<dyn Fn(String, &mut Window, &mut gpui::App)>,
    pub on_toggle_pin: Box<dyn Fn(String, &mut Window, &mut gpui::App)>,
    pub on_export_one: Box<dyn Fn(String, &mut Window, &mut gpui::App)>,
    pub on_rename: Box<dyn Fn(String, &mut Window, &mut gpui::App)>,
    pub on_delete: Box<dyn Fn(String, &mut Window, &mut gpui::App)>,
    pub on_update_active: Box<dyn Fn(&mut Window, &mut gpui::App)>,
    pub on_save_new: Box<dyn Fn(&mut Window, &mut gpui::App)>,
    pub on_revert_active: Box<dyn Fn(&mut Window, &mut gpui::App)>,
    pub on_open_menu: Box<dyn Fn(&mut Window, &mut gpui::App)>,
}

fn header_icon_btn(
    id: &'static str,
    svg_path: &'static str,
    tip: &'static str,
    emphasis: bool,
    active: bool,
    on_click: impl Fn(&mut Window, &mut gpui::App) + 'static,
) -> impl IntoElement {
    div()
        .id(id)
        .w(rems(1.5))
        .h(rems(1.5))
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
        .when(!emphasis && active, |d| {
            d.bg(rgb(0x26262e)).border_color(rgb(0x52525b))
        })
        .when(!emphasis && !active, |d| {
            d.bg(rgb(0x18181c))
                .border_color(rgb(0x27272a))
                .hover(|h| h.bg(rgb(0x22222a)).border_color(rgb(0x3f3f46)))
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
            } else if active {
                rgb(0xffffff)
            } else {
                rgb(0xc4c4cc)
            },
        ))
}

/// Left Sidebar (`Style & Structure`, `17.0rem` wide):
/// - Single canonical `PRESETS` section with active preset actions + `⋯` overflow menu + full-width search
/// - Bounded scrollable library (`max_h(rems(20.5))`) so `GRID & TYPE` below stays anchored & visible
/// - `GRID & TYPE` section slot below the divider
pub fn render_looks_panel(
    state: LooksPanelState<'_>,
    cb: LooksPanelCallbacks,
    grid_type_section: AnyElement,
) -> impl IntoElement {
    let store = state.store;
    let active_preset_id = state.active_preset_id;
    let search = state.search;
    let search_focused = state.search_focused;
    let filter = state.filter;

    let query = search.text.trim();
    let show_pinned_grid = filter == PresetFilter::All && query.is_empty();
    let (pinned_displays, library_items) = store.partition_for_library(filter, query);

    let on_focus = std::rc::Rc::new(cb.on_focus_search);
    let on_clear = std::rc::Rc::new(cb.on_clear_search);
    let on_filter = std::rc::Rc::new(cb.on_filter);
    let on_apply = std::rc::Rc::new(cb.on_apply);
    let on_pin = std::rc::Rc::new(cb.on_toggle_pin);
    let on_export_one = std::rc::Rc::new(cb.on_export_one);
    let on_rename = std::rc::Rc::new(cb.on_rename);
    let on_delete = std::rc::Rc::new(cb.on_delete);
    let on_save_new = std::rc::Rc::new(cb.on_save_new);
    let on_revert = std::rc::Rc::new(cb.on_revert_active);
    let on_update = std::rc::Rc::new(cb.on_update_active);
    let on_open_menu = cb.on_open_menu;

    // Pinned 2x3 grid
    let mut pinned_grid = div().flex().flex_col().gap(rems(0.28));
    for row in pinned_displays.chunks(2) {
        let mut r = div().flex().gap(rems(0.28));
        for disp in row {
            let pid = disp.id.clone();
            let active = active_preset_id == Some(disp.id.as_str());
            let apply_cb = std::rc::Rc::clone(&on_apply);
            r = r.child(div().flex_1().min_w_0().child(render_preset_card(
                disp.title.clone(),
                disp.subtitle.clone(),
                active,
                move |win, cx| apply_cb(pid.clone(), win, cx),
            )));
        }
        if row.len() == 1 {
            r = r.child(div().flex_1());
        }
        pinned_grid = pinned_grid.child(r);
    }

    // Unified or unpinned-only list
    let total_count = library_items.len();
    let mut list = div().flex().flex_col().gap(px(2.0));
    for (idx, item) in library_items.into_iter().enumerate() {
        let is_active = active_preset_id == Some(item.id.as_str());
        let group_name = SharedString::from(format!("preset-row-{idx}"));
        let pid_a = item.id.clone();
        let pid_p = item.id.clone();
        let pid_e = item.id.clone();
        let pid_r = item.id.clone();
        let pid_d = item.id.clone();
        let apply_cb = std::rc::Rc::clone(&on_apply);
        let pin_cb = std::rc::Rc::clone(&on_pin);
        let exp_cb = std::rc::Rc::clone(&on_export_one);
        let ren_cb = std::rc::Rc::clone(&on_rename);
        let del_cb = std::rc::Rc::clone(&on_delete);
        let is_pinned = item.is_pinned;
        let is_custom = item.is_custom;

        list = list.child(
            div()
                .group(group_name.clone())
                .w_full()
                .px(rems(0.4))
                .py(rems(0.28))
                .rounded(px(4.0))
                .flex()
                .items_center()
                .justify_between()
                .gap(rems(0.3))
                .cursor_pointer()
                .when(is_active, |d| {
                    d.bg(rgb(0x202027)).border_1().border_color(rgb(0x3f3f46))
                })
                .when(!is_active, |d| {
                    d.border_1()
                        .border_color(rgb(0x111114))
                        .hover(|h| h.bg(rgb(0x19191f)))
                })
                .on_mouse_down(MouseButton::Left, move |_ev, win, cx| {
                    cx.stop_propagation();
                    apply_cb(pid_a.clone(), win, cx);
                })
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .min_w_0()
                        .flex_1()
                        .gap(px(1.0))
                        .child(
                            div()
                                .text_size(rems(0.74))
                                .truncate()
                                .text_color(if is_active {
                                    rgb(0xffffff)
                                } else {
                                    rgb(0xe4e4e7)
                                })
                                .child(item.title),
                        )
                        .child(
                            div()
                                .text_size(rems(0.63))
                                .truncate()
                                .text_color(rgb(0x71717a))
                                .child(item.subtitle),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(rems(0.1))
                        .flex_shrink_0()
                        .child(
                            div()
                                .id(SharedString::from(format!("exp-{idx}")))
                                .w(rems(1.22))
                                .h(rems(1.22))
                                .rounded(px(3.0))
                                .flex()
                                .items_center()
                                .justify_center()
                                .opacity(0.0)
                                .group_hover(group_name.clone(), |h| h.opacity(1.0))
                                .hover(|h| h.bg(rgb(0x27272f)))
                                .tooltip(make_tooltip("Export preset as .json"))
                                .on_mouse_down(MouseButton::Left, move |_ev, win, cx| {
                                    cx.stop_propagation();
                                    exp_cb(pid_e.clone(), win, cx);
                                })
                                .child(icon("icons/export.svg", 0.68, rgb(0xa1a1aa))),
                        )
                        .when(is_custom, |d| {
                            d.child(
                                div()
                                    .id(SharedString::from(format!("ren-{idx}")))
                                    .w(rems(1.22))
                                    .h(rems(1.22))
                                    .rounded(px(3.0))
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .opacity(0.0)
                                    .group_hover(group_name.clone(), |h| h.opacity(1.0))
                                    .hover(|h| h.bg(rgb(0x27272f)))
                                    .tooltip(make_tooltip("Rename preset"))
                                    .on_mouse_down(MouseButton::Left, move |_ev, win, cx| {
                                        cx.stop_propagation();
                                        ren_cb(pid_r.clone(), win, cx);
                                    })
                                    .child(icon("icons/pencil.svg", 0.68, rgb(0xa1a1aa))),
                            )
                            .child(
                                div()
                                    .id(SharedString::from(format!("del-{idx}")))
                                    .w(rems(1.22))
                                    .h(rems(1.22))
                                    .rounded(px(3.0))
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .opacity(0.0)
                                    .group_hover(group_name.clone(), |h| h.opacity(1.0))
                                    .hover(|h| h.bg(rgb(0x2d1b1b)))
                                    .tooltip(make_tooltip("Delete preset"))
                                    .on_mouse_down(MouseButton::Left, move |_ev, win, cx| {
                                        cx.stop_propagation();
                                        del_cb(pid_d.clone(), win, cx);
                                    })
                                    .child(icon("icons/trash.svg", 0.68, rgb(0xf87171))),
                            )
                        })
                        .child(
                            div()
                                .id(SharedString::from(format!("pin-{idx}")))
                                .w(rems(1.22))
                                .h(rems(1.22))
                                .rounded(px(3.0))
                                .flex()
                                .items_center()
                                .justify_center()
                                .when(!is_pinned, |d| {
                                    d.opacity(0.0)
                                        .group_hover(group_name.clone(), |h| h.opacity(1.0))
                                })
                                .hover(|h| h.bg(rgb(0x27272f)))
                                .tooltip(make_tooltip(if is_pinned {
                                    "Unpin from grid"
                                } else {
                                    "Pin to grid"
                                }))
                                .on_mouse_down(MouseButton::Left, move |_ev, win, cx| {
                                    cx.stop_propagation();
                                    pin_cb(pid_p.clone(), win, cx);
                                })
                                .child(icon(
                                    if is_pinned {
                                        "icons/pin-filled.svg"
                                    } else {
                                        "icons/pin.svg"
                                    },
                                    0.72,
                                    if is_pinned {
                                        rgb(0xe4e4e7)
                                    } else {
                                        rgb(0x8e8e98)
                                    },
                                )),
                        ),
                ),
        );
    }

    if total_count == 0 {
        list = list.child(
            div()
                .py(rems(0.65))
                .flex()
                .justify_center()
                .text_size(rems(0.68))
                .text_color(rgb(0x52525b))
                .child(if show_pinned_grid {
                    "All presets pinned"
                } else {
                    "No matching presets"
                }),
        );
    }

    let filter_pills = [
        (PresetFilter::All, "All"),
        (PresetFilter::Mine, "Mine"),
        (PresetFilter::BuiltIn, "Built-in"),
    ];
    let mut frow = div().flex().items_center().gap(rems(0.16));
    for (f, label) in filter_pills {
        let active = f == filter;
        let fcb = std::rc::Rc::clone(&on_filter);
        frow = frow.child(
            div()
                .px(rems(0.36))
                .py(rems(0.12))
                .rounded(px(3.0))
                .text_size(rems(0.64))
                .cursor_pointer()
                .when(active, |d| {
                    d.bg(rgb(0x26262e)).text_color(rgb(0xffffff))
                })
                .when(!active, |d| {
                    d.text_color(rgb(0x71717a))
                        .hover(|h| h.bg(rgb(0x1a1a20)).text_color(rgb(0xd4d4d8)))
                })
                .on_mouse_down(MouseButton::Left, move |_ev, win, cx| {
                    cx.stop_propagation();
                    fcb(f, win, cx);
                })
                .child(label),
        );
    }

    div()
        .w(rems(17.0))
        .h_full()
        .flex_shrink_0()
        .bg(rgb(0x111114))
        .border_r_1()
        .border_color(rgb(0x1f1f23))
        .flex()
        .flex_col()
        // Canonical PRESETS Header Block: Row 1 (label + active pill + actions + overflow menu), Row 2 (full-width search)
        .child(
            div()
                .flex_shrink_0()
                .px(rems(0.6))
                .pt(rems(0.5))
                .pb(rems(0.5))
                .border_b_1()
                .border_color(rgb(0x1f1f23))
                .flex()
                .flex_col()
                .gap(rems(0.42))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(rems(0.3))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(rems(0.35))
                                .min_w_0()
                                .flex_1()
                                .child(
                                    div()
                                        .flex_shrink_0()
                                        .text_size(rems(0.62))
                                        .text_color(rgb(0x71717a))
                                        .child("PRESETS"),
                                )
                                .child(
                                    div()
                                        .px(rems(0.38))
                                        .py(rems(0.1))
                                        .rounded(px(3.0))
                                        .bg(rgb(0x19191f))
                                        .border_1()
                                        .border_color(if state.is_modified {
                                            rgb(0x52525b)
                                        } else {
                                            rgb(0x27272d)
                                        })
                                        .text_size(rems(0.68))
                                        .text_color(if state.is_modified {
                                            rgb(0xffffff)
                                        } else {
                                            rgb(0xd4d4d8)
                                        })
                                        .truncate()
                                        .child(state.active_preset_label),
                                ),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(rems(0.18))
                                .flex_shrink_0()
                                .when(state.active_is_custom && state.is_modified, |d| {
                                    let upd = std::rc::Rc::clone(&on_update);
                                    let sav = std::rc::Rc::clone(&on_save_new);
                                    let rev = std::rc::Rc::clone(&on_revert);
                                    d.child(header_icon_btn(
                                        "presets-update-btn",
                                        "icons/check.svg",
                                        if state.saved_flash {
                                            "Saved!"
                                        } else {
                                            "Update preset"
                                        },
                                        true,
                                        false,
                                        move |win, cx| upd(win, cx),
                                    ))
                                    .child(header_icon_btn(
                                        "presets-save-as-btn",
                                        "icons/plus.svg",
                                        "Save as new preset",
                                        false,
                                        false,
                                        move |win, cx| sav(win, cx),
                                    ))
                                    .child(header_icon_btn(
                                        "presets-revert-btn",
                                        "icons/rotate-ccw.svg",
                                        "Revert to saved preset",
                                        false,
                                        false,
                                        move |win, cx| rev(win, cx),
                                    ))
                                })
                                .when(!state.active_is_custom && state.is_modified, |d| {
                                    let sav = std::rc::Rc::clone(&on_save_new);
                                    let rev = std::rc::Rc::clone(&on_revert);
                                    d.child(header_icon_btn(
                                        "presets-save-mod-btn",
                                        "icons/plus.svg",
                                        "Save preset",
                                        true,
                                        false,
                                        move |win, cx| sav(win, cx),
                                    ))
                                    .child(header_icon_btn(
                                        "presets-revert-bi-btn",
                                        "icons/rotate-ccw.svg",
                                        "Revert to preset defaults",
                                        false,
                                        false,
                                        move |win, cx| rev(win, cx),
                                    ))
                                })
                                .when(!state.is_modified, |d| {
                                    let sav = std::rc::Rc::clone(&on_save_new);
                                    d.child(header_icon_btn(
                                        "presets-save-btn",
                                        "icons/plus.svg",
                                        "Save preset",
                                        false,
                                        false,
                                        move |win, cx| sav(win, cx),
                                    ))
                                })
                                .child(header_icon_btn(
                                    "presets-menu-btn",
                                    "icons/more-horizontal.svg",
                                    "Preset Library Options",
                                    false,
                                    state.menu_open,
                                    move |win, cx| on_open_menu(win, cx),
                                )),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(rems(0.24))
                        .child(
                            div().flex_1().min_w_0().child(render_text_input(
                                search,
                                TextInputProps {
                                    placeholder: "Search presets... (Ctrl+K)".into(),
                                    focused: search_focused,
                                    compact: false,
                                    mono: false,
                                    align_end: false,
                                    leading_icon: Some("icons/search.svg"),
                                },
                                move |_ev, win, cx| on_focus(win, cx),
                            )),
                        )
                        .when(!search.text.is_empty(), |d| {
                            let clr = std::rc::Rc::clone(&on_clear);
                            d.child(header_icon_btn(
                                "clear-presets-search",
                                "icons/x.svg",
                                "Clear search",
                                false,
                                false,
                                move |win, cx| clr(win, cx),
                            ))
                        }),
                ),
        )
        // Bounded scrollable pinned grid + deduplicated library list
        .child(
            div()
                .id("presets-scroll")
                .flex_shrink_1()
                .min_h(rems(7.5))
                .max_h(rems(20.5))
                .overflow_y_scroll()
                .px(rems(0.6))
                .py(rems(0.5))
                .flex()
                .flex_col()
                .gap(rems(0.58))
                .when(show_pinned_grid, |el| {
                    el.child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(rems(0.32))
                            .child(
                                div()
                                    .text_size(rems(0.62))
                                    .text_color(rgb(0x71717a))
                                    .child("PINNED"),
                            )
                            .child(pinned_grid),
                    )
                })
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(rems(0.3))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .gap(rems(0.22))
                                .child(
                                    div()
                                        .text_size(rems(0.62))
                                        .text_color(rgb(0x71717a))
                                        .child(if show_pinned_grid {
                                            "LIBRARY"
                                        } else {
                                            "RESULTS"
                                        }),
                                )
                                .child(
                                    div()
                                        .text_size(rems(0.62))
                                        .font_family("monospace")
                                        .text_color(rgb(0x52525b))
                                        .child(format!("{total_count}")),
                                ),
                        )
                        .child(frow)
                        .child(list),
                ),
        )
        // Divider separating PRESETS from GRID & TYPE
        .child(div().flex_shrink_0().h(px(1.0)).w_full().bg(rgb(0x1f1f23)))
        // GRID & TYPE anchored cleanly in the Left Sidebar
        .child(
            div()
                .id("left-grid-type-scroll")
                .flex_1()
                .min_h_0()
                .overflow_y_scroll()
                .px(rems(0.65))
                .py(rems(0.55))
                .child(grid_type_section),
        )
}
