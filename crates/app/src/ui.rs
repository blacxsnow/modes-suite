//! Immediate-mode UI: menu bar, item list (expressions/notes/tables/folders),
//! parameters, keypad, the central graph and dialogs.

use crate::graph2d;
use crate::inference::Inference;
use crate::state::{classify_source, ExprKind, Item, Mode, State};
use gpu::Renderer;

#[derive(Clone, Default)]
pub struct Diagnostics {
    pub adapter: String,
    pub backend: String,
    pub device_type: String,
    pub driver: String,
    pub format: String,
    pub present: String,
    pub surface: String,
    pub scale: f32,
    pub target: String,
    pub fps: f32,
    pub frame_ms: f32,
    pub captures: String,
    pub status: String,
    pub idle: String,
    pub gpu_scene: Option<f32>,
    pub gpu_mesh: Option<f32>,
    pub has_timestamps: bool,
    pub bench: String,
    pub bench_running: bool,
    pub lod_scale: f32,
}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub enum SettingsTab {
    #[default]
    General,
    Three,
    Two,
}

pub struct UiActions {
    pub graph_rect: egui::Rect,
    pub texture: Option<egui::TextureId>,
    pub texture_uv: egui::Rect,
    pub scene_dirty: bool,
    pub scene_now: bool,
    pub colors_changed: bool,
    pub alpha_changed: bool,
    pub points_dirty: bool,
    pub options_dirty: bool,
    pub slice_dirty: bool,
    pub params_dirty: bool,
    pub reset_view: bool,
    pub export_png: bool,
    pub export_json: bool,
    pub import_json: bool,
    pub quit: bool,
    pub save: bool,
    pub undo: bool,
    pub redo: bool,
    pub set_mode: Option<Mode>,
    pub run_benchmark: bool,
    pub preset_open: Option<&'static str>,
    pub preset_insert: Option<&'static str>,
    pub open_simulation: bool,
}

impl Default for UiActions {
    fn default() -> Self {
        Self {
            graph_rect: egui::Rect::NOTHING,
            texture: None,
            texture_uv: egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
            scene_dirty: false,
            scene_now: false,
            colors_changed: false,
            alpha_changed: false,
            points_dirty: false,
            options_dirty: false,
            slice_dirty: false,
            params_dirty: false,
            reset_view: false,
            export_png: false,
            export_json: false,
            import_json: false,
            quit: false,
            save: false,
            undo: false,
            redo: false,
            set_mode: None,
            run_benchmark: false,
            preset_open: None,
            preset_insert: None,
            open_simulation: false,
        }
    }
}

pub fn expr_field_id(id: u64) -> egui::Id {
    egui::Id::unique(("expr_field", id))
}

#[allow(clippy::too_many_arguments)]
pub fn build(
    root: &mut egui::Ui,
    state: &mut State,
    simulation: &mut crate::simulation::Simulation,
    graph: &Renderer,
    errors: &[(u64, String)],
    diag: &Diagnostics,
    actions: &mut UiActions,
    show_settings: &mut bool,
    show_diag: &mut bool,
    show_help: &mut bool,
    show_guide: &mut bool,
    show_keypad: &mut bool,
    show_about: &mut bool,
    preset_library: &mut crate::presets::Library,
    editing_expr: &mut Option<u64>,
    settings_tab: &mut SettingsTab,
    inference: &mut Inference,
    can_undo: bool,
    can_redo: bool,
) {
    // ------------------------------------------------------------------ menu
    egui::Panel::top("menubar")
        .exact_size(27.0)
        .frame(
            egui::Frame::NONE
                .fill(egui::Color32::from_rgb(247, 248, 250))
                .inner_margin(egui::Margin::symmetric(8, 2)),
        )
        .show(root, |ui| {
            ui.horizontal_centered(|ui| {
                ui.menu_button("File", |ui| {
                    if ui.button("Export PNG…").clicked() {
                        actions.export_png = true;
                        ui.close();
                    }
                    if ui.button("Export JSON…").clicked() {
                        actions.export_json = true;
                        ui.close();
                    }
                    if ui.button("Import JSON…").clicked() {
                        actions.import_json = true;
                        ui.close();
                    }
                    ui.separator();
                    if ui.button("Save state").clicked() {
                        actions.save = true;
                        ui.close();
                    }
                    ui.separator();
                    if ui.button("Quit").clicked() {
                        actions.quit = true;
                        ui.close();
                    }
                });
                ui.menu_button("Edit", |ui| {
                    if ui
                        .add_enabled(can_undo, egui::Button::new("Undo"))
                        .clicked()
                    {
                        actions.undo = true;
                        ui.close();
                    }
                    if ui
                        .add_enabled(can_redo, egui::Button::new("Redo"))
                        .clicked()
                    {
                        actions.redo = true;
                        ui.close();
                    }
                });
                ui.menu_button("View", |ui| {
                    if ui
                        .selectable_label(state.mode == Mode::Three, "3D graph")
                        .clicked()
                    {
                        actions.set_mode = Some(Mode::Three);
                        simulation.open = false;
                        simulation.running = false;
                        ui.close();
                    }
                    if ui
                        .selectable_label(state.mode == Mode::Two, "2D graph")
                        .clicked()
                    {
                        actions.set_mode = Some(Mode::Two);
                        simulation.open = false;
                        simulation.running = false;
                        ui.close();
                    }
                    if ui
                        .selectable_label(state.mode == Mode::N, "ND graph")
                        .clicked()
                    {
                        actions.set_mode = Some(Mode::N);
                        simulation.open = false;
                        simulation.running = false;
                        ui.close();
                    }
                    ui.separator();
                    ui.checkbox(show_keypad, "Keypad");
                    if ui.button("Reset view").clicked() {
                        actions.reset_view = true;
                        ui.close();
                    }
                });
                ui.menu_button("Settings", |ui| {
                    if ui.button("Graph settings…").clicked() {
                        *show_settings = true;
                        ui.close();
                    }
                });
                ui.menu_button("Tools", |ui| {
                    if simulation.open {
                        if ui.button("Graph workspace…").clicked() {
                            simulation.open = false;
                            simulation.running = false;
                            ui.close();
                        }
                    } else if ui.button("Simulation workbench…").clicked() {
                        actions.open_simulation = true;
                        ui.close();
                    }
                    if ui.button("Preset library…").clicked() {
                        preset_library.open = true;
                        ui.close();
                    }
                    if ui.button("Expression guide…").clicked() {
                        *show_guide = true;
                        ui.close();
                    }
                    if ui.button("Inference…").clicked() {
                        inference.open = true;
                        ui.close();
                    }
                    if ui.button("Diagnostics…").clicked() {
                        *show_diag = true;
                        ui.close();
                    }
                });
                ui.menu_button("Help", |ui| {
                    if ui.button("Controls…").clicked() {
                        *show_help = true;
                        ui.close();
                    }
                    if ui.button("About Modes…").clicked() {
                        *show_about = true;
                        ui.close();
                    }
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.weak(format!("{:.0} fps", diag.fps));
                    ui.separator();
                    ui.weak(state.mode.label());
                });
            });
        });

    if actions.open_simulation {
        simulation.open = true;
    }
    if simulation.open {
        crate::simulation::show(root, simulation);
        return;
    }

    // --------------------------------------------------------------- sidebar
    egui::Panel::left("sidebar")
        .resizable(false)
        .exact_size(340.0)
        .show(root, |ui| {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label("Title");
                if ui.text_edit_singleline(&mut state.title).changed() {
                    actions.save = true;
                }
            });
            ui.separator();

            ui.horizontal(|ui| {
                ui.strong("Items");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.menu_button("+ Add", |ui| {
                        let full = state.count_exprs() >= gpu::MAX_EXPR;
                        let resp = ui
                            .add_enabled(!full, egui::Button::new("Expression"))
                            .on_disabled_hover_text(format!(
                                "Limit of {} expressions reached",
                                gpu::MAX_EXPR
                            ));
                        if resp.clicked() {
                            let id = state.add_expr();
                            *editing_expr = Some(id);
                            actions.scene_now = true;
                            ui.memory_mut(|m| m.request_focus(expr_field_id(id)));
                            ui.close();
                        }
                        if ui.button("Note").clicked() {
                            state.add_note();
                            actions.save = true;
                            ui.close();
                        }
                        if ui.button("Table").clicked() {
                            state.add_table();
                            actions.points_dirty = true;
                            ui.close();
                        }
                        if ui.button("Folder").clicked() {
                            state.add_folder();
                            actions.save = true;
                            ui.close();
                        }
                    });
                });
            });

            let mut removals: Vec<u64> = Vec::new();
            let mut focus_order: Vec<u64> = Vec::new();
            let mut enter_nav = false;
            let mode = state.mode;
            let any_params = state.used_params.iter().any(|u| *u);

            // One continuous list: expressions, parameter rows, keypad. The
            // scroll area fills the sidebar down to the pinned status line, so
            // there is never a second scrollbar or a fixed-height item panel.
            let footer_h = 58.0;
            let scroll_h = (ui.available_height() - footer_h).max(120.0);
            // Solid, light-gray scrollbar with room between it and the rows.
            let normal_style = ui.style().clone();
            let mut list_style = (*normal_style).clone();
            let mut scroll = egui::style::ScrollStyle::solid();
            scroll.bar_width = 8.0;
            scroll.bar_inner_margin = 14.0;
            scroll.bar_outer_margin = 3.0;
            scroll.content_margin = egui::Margin::symmetric(8, 6);
            scroll.foreground_color = true;
            list_style.spacing.scroll = scroll;
            list_style.visuals.widgets.inactive.fg_stroke.color = egui::Color32::from_gray(150);
            list_style.visuals.widgets.hovered.fg_stroke.color = egui::Color32::from_gray(115);
            list_style.visuals.widgets.active.fg_stroke.color = egui::Color32::from_gray(90);
            ui.set_style(list_style);
            egui::ScrollArea::vertical()
                .id_salt("sidebar_scroll")
                .max_height(scroll_h)
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.set_style(normal_style.clone());
                    render_items(
                        ui,
                        &mut state.items,
                        0,
                        errors,
                        actions,
                        &mut removals,
                        &mut focus_order,
                        &mut enter_nav,
                        editing_expr,
                        mode,
                    );

                    if any_params {
                        ui.add_space(6.0);
                        ui.separator();
                        ui.horizontal(|ui| {
                            ui.strong("Parameters");
                        });
                        for i in 0..8 {
                            if state.used_params[i] {
                                parameter_row(ui, state, i, actions);
                            }
                        }
                    }

                    slice_panel(ui, state, actions, mode);

                    if *show_keypad {
                        ui.add_space(6.0);
                        ui.separator();
                        egui::CollapsingHeader::new("Keypad")
                            .default_open(true)
                            .show(ui, |ui| {
                                keypad(ui, state, actions);
                            });
                    }
                });
            ui.set_style(normal_style);
            for id in removals {
                if *editing_expr == Some(id) {
                    *editing_expr = None;
                }
                state.remove_item(id);
                actions.scene_now = true;
                actions.points_dirty = true;
            }

            // Keyboard movement between expression fields.
            keyboard_nav(ui, &focus_order, enter_nav, editing_expr);

            ui.separator();
            ui.horizontal(|ui| {
                if state.mode.is_3d() {
                    ui.weak(format!("domain {:.2}", state.settings.domain));
                    if let Some((w, h)) = graph.target_dims() {
                        ui.weak(format!("{w}×{h}"));
                    }
                } else {
                    let v = state.view2d;
                    ui.weak(format!(
                        "x [{:.1}, {:.1}]  y [{:.1}, {:.1}]",
                        v.xmin, v.xmax, v.ymin, v.ymax
                    ));
                }
            });
            ui.add_space(4.0);
            ui.label(egui::RichText::new(&diag.status).small().weak());
        });

    // --------------------------------------------------------------- central
    egui::CentralPanel::no_frame().show(root, |ui| {
        if state.mode.is_2d() {
            graph2d::show(ui, state, &mut actions.graph_rect);
        } else {
            let rect = ui.max_rect();
            actions.graph_rect = rect;
            ui.painter()
                .rect_filled(rect, 0.0, egui::Color32::from_rgb(252, 253, 253));
            match actions.texture {
                Some(tex) => {
                    ui.painter().image(
                        tex,
                        rect,
                        actions.texture_uv,
                        egui::Color32::WHITE,
                    );
                }
                None => {
                    ui.painter().text(
                        rect.center(),
                        egui::Align2::CENTER_CENTER,
                        "Initialising GPU…",
                        egui::FontId::proportional(16.0),
                        egui::Color32::GRAY,
                    );
                }
            }
        }
    });

    // -------------------------------------------------------------- dialogs
    if *show_settings {
        let mut open = true;
        egui::Window::new("Graph settings")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .fixed_size(egui::vec2(430.0, 540.0))
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(root.ctx(), |ui| {
                ui.horizontal(|ui| {
                    ui.selectable_value(settings_tab, SettingsTab::General, "General");
                    ui.selectable_value(settings_tab, SettingsTab::Three, "3D");
                    ui.selectable_value(settings_tab, SettingsTab::Two, "2D");
                });
                ui.separator();
                match settings_tab {
                    SettingsTab::General => general_tab(ui, state, diag, actions),
                    SettingsTab::Three => three_d_tab(ui, state, actions),
                    SettingsTab::Two => two_d_tab(ui, state, actions),
                }
            });
        *show_settings = open;
    }

    if *show_diag {
        let mut open = true;
        egui::Window::new("Diagnostics")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_width(520.0)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(root.ctx(), |ui| {
                egui::Grid::new("diag-grid")
                    .num_columns(2)
                    .spacing([12.0, 4.0])
                    .show(ui, |ui| {
                        for (k, v) in [
                            ("Adapter", diag.adapter.clone()),
                            ("Backend", diag.backend.clone()),
                            ("Device", diag.device_type.clone()),
                            ("Driver", diag.driver.clone()),
                            ("Surface", diag.surface.clone()),
                            ("Format", diag.format.clone()),
                            ("Present", diag.present.clone()),
                            ("Scale", format!("{:.2}", diag.scale)),
                            ("Target", diag.target.clone()),
                            ("Frame", format!("{:.2} ms · {:.1} fps", diag.frame_ms, diag.fps)),
                            ("Power", diag.idle.clone()),
                            (
                                "GPU scene",
                                diag.gpu_scene
                                    .map(|v| format!("{v:.2} ms"))
                                    .unwrap_or_else(|| {
                                        if diag.has_timestamps { "—".into() } else { "unsupported".into() }
                                    }),
                            ),
                            (
                                "GPU mesh",
                                diag.gpu_mesh
                                    .map(|v| format!("{v:.2} ms"))
                                    .unwrap_or_else(|| "—".into()),
                            ),
                            (
                                "Render scale",
                                if state.settings.adaptive && !state.settings.lock_resolution {
                                    format!("{:.2}× (adaptive)", diag.lod_scale)
                                } else {
                                    "1.00× (locked)".to_string()
                                },
                            ),
                            ("Captures", diag.captures.clone()),
                        ] {
                            ui.weak(k);
                            ui.label(v);
                            ui.end_row();
                        }
                    });
                ui.separator();
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(!diag.bench_running, egui::Button::new("Run benchmark"))
                        .clicked()
                    {
                        actions.run_benchmark = true;
                    }
                    ui.weak(format!("{:.0} frames", 150));
                });
                if !diag.bench.is_empty() {
                    ui.label(egui::RichText::new(&diag.bench).monospace().small());
                }
            });
        *show_diag = open;
    }

    if *show_help {
        let mut open = true;
        egui::Window::new("Controls")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_width(400.0)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(root.ctx(), |ui| {
                ui.label("3D");
                ui.weak("Left drag: orbit (flick inertia, axis-snapped)");
                ui.weak("Shift + left drag / middle drag: pan");
                ui.weak("Wheel: zoom · double click: reset view");
                ui.weak("Right drag is disabled");
                ui.add_space(6.0);
                ui.label("2D");
                ui.weak("Drag: pan · wheel: zoom · double click: reset");
                ui.add_space(6.0);
                ui.label("Expression fields");
                ui.weak("Rows show a typeset preview; click one to edit its source");
                ui.weak("Parameter value boxes accept exact decimals; typing outside the range widens it");
                ui.weak("Tab / Shift+Tab, Enter, ↑ / ↓ move between expressions");
                ui.add_space(6.0);
                ui.weak("Tools → Preset library has complete 2D/3D/ND scenes; Tools → Simulation workbench opens the physics lab.");
                ui.add_space(4.0);
                ui.label("Expression syntax");
                ui.weak("z = sin(x)cos(y)                    surface");
                ui.weak("z = sin(x)cos(y)\\{-2<x<2\\}          restriction");
                ui.weak("(x,y,z) = (sin(u)cos(v), cos(u), sin(u)sin(v))   parametric (u/v ranges under the row)");
                ui.weak("field = (-y, x, 0)                  vector field (density/scale under the row)");
                ui.weak("2D: y = f(x), x = g(y), (x(t), y(t)), r = f(t)");
                ui.weak("2D shading: y < x^2-2   or   x^2+y^2 < 9");
                ui.weak("Y(x) = f(x)   or   Z(x,y) = f(x,y)      axis function definitions");
                ui.weak("Greek symbols (\\sigma, \\alpha, …) get a free parameter slider automatically");
                ui.weak("Display math \\[ … \\] and \\left( … \\right) are accepted");
                ui.weak("Matching brackets highlight while editing; unmatched brackets turn red");
                ui.weak("The box next to each expression sets its opacity.");
                ui.weak("Fields grow in height when the text wraps (Shift+Enter for a newline).");
                ui.add_space(6.0);
                ui.label("Keyboard");
                ui.weak("Ctrl+S save · Ctrl+E export PNG · Ctrl+Z / Ctrl+Shift+Z undo/redo");
            });
        *show_help = open;
    }

    if *show_about {
        let mut open = true;
        egui::Window::new("About Modes")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_width(420.0)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(root.ctx(), |ui| {
                ui.heading("Modes");
                ui.weak(format!("Version {}", env!("CARGO_PKG_VERSION")));
                ui.add_space(6.0);
                ui.label("An offline 2D/3D/ND graphing calculator built with Rust, wgpu and egui.");
                ui.add_space(6.0);
                ui.label("License: MIT");
                ui.label("Credits: blacxsnow (see AUTHORS)");
                ui.weak("Third-party crates and bundled fonts are described in THIRD_PARTY_LICENSES.md.");
                ui.add_space(4.0);
                ui.weak("This is an independent project and is not affiliated with any third-party graphing-calculator product.");
            });
        *show_about = open;
    }

    inference.window(root.ctx());
    crate::presets::window(
        root.ctx(),
        preset_library,
        actions,
        state.count_exprs(),
    );
    crate::guide::window(root.ctx(), show_guide, state, actions);
}

/// A light divider between two sibling items in the expression list.
fn item_divider(ui: &mut egui::Ui) {
    ui.add_space(4.0);
    ui.separator();
    ui.add_space(6.0);
}

/// A tinted, indented panel for a row's secondary controls (field density,
/// parametric ranges, 2D parameter range). Keeping these visually attached to
/// the item above avoids the list looking like a wall of unrelated controls.
fn settings_panel(ui: &mut egui::Ui, accent: [u8; 3], add: impl FnOnce(&mut egui::Ui)) {
    let fill = ui.visuals().faint_bg_color;
    let accent = egui::Color32::from_rgb(accent[0], accent[1], accent[2]);
    ui.horizontal(|ui| {
        ui.add_space(26.0);
        egui::Frame::new()
            .fill(fill)
            .stroke(egui::Stroke::new(1.0, accent.gamma_multiply(0.22)))
            .corner_radius(4.0)
            .inner_margin(egui::Margin::symmetric(7, 4))
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width().max(120.0));
                ui.horizontal(add);
            });
    });
}

/// Paint matching-bracket and unmatched-bracket highlights over an already
/// laid-out text editor.
///
/// The highlights are translucent and are painted after the text, so they act
/// like a marker without changing the text layout or the editing behaviour.
fn paint_brackets(
    ui: &egui::Ui,
    galley: &egui::Galley,
    galley_pos: egui::Pos2,
    clip: egui::Rect,
    caret: Option<usize>,
    source: &str,
) {
    let analysis = crate::brackets::analyze(source);
    if analysis.matches.is_empty() {
        return;
    }
    let dark = ui.visuals().dark_mode;
    let match_color = if dark {
        egui::Color32::from_rgba_unmultiplied(120, 130, 70, 90)
    } else {
        egui::Color32::from_rgba_unmultiplied(255, 214, 90, 95)
    };
    let error_color = if dark {
        egui::Color32::from_rgba_unmultiplied(160, 60, 60, 120)
    } else {
        egui::Color32::from_rgba_unmultiplied(235, 90, 90, 95)
    };

    let mut marks: Vec<(usize, egui::Color32)> = Vec::new();
    if let Some(caret) = caret {
        if let Some(index) = crate::brackets::caret_bracket(source, caret) {
            if let Some(Some(partner)) = analysis.matches.get(index) {
                marks.push((index, match_color));
                marks.push((*partner, match_color));
            }
        }
    }
    for &index in &analysis.unmatched {
        marks.push((index, error_color));
    }
    if marks.is_empty() {
        return;
    }

    let painter = ui.painter().with_clip_rect(clip);
    for (index, color) in marks {
        let start = galley.pos_from_cursor(egui::text::CCursor::new(index));
        let end = galley.pos_from_cursor(egui::text::CCursor::new(index + 1));
        let rect = start.union(end).translate(galley_pos.to_vec2());
        painter.rect_filled(
            rect.expand2(egui::vec2(1.0, 1.0)),
            egui::CornerRadius::same(2),
            color,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn render_items(
    ui: &mut egui::Ui,
    items: &mut [Item],
    depth: usize,
    errors: &[(u64, String)],
    actions: &mut UiActions,
    removals: &mut Vec<u64>,
    focus_order: &mut Vec<u64>,
    enter_nav: &mut bool,
    editing_expr: &mut Option<u64>,
    mode: Mode,
) {
    let item_count = items.len();
    for (index, item) in items.iter_mut().enumerate() {
        match item {
            Item::Expr(e) => {
                let row_w = ui.max_rect().width();
                let text_w = (row_w - 176.0).max(80.0);
                // Empty rows stay in raw-edit mode; otherwise the row shows a
                // typeset formula until the user clicks it.
                let editing = *editing_expr == Some(e.id) || e.source.trim().is_empty();
                ui.horizontal(|ui| {
                    if ui.color_edit_button_srgb(&mut e.color).changed() {
                        actions.colors_changed = true;
                    }
                    if editing {
                        // Grow the field with wrapped text.
                        let font = ui
                            .style()
                            .text_styles
                            .get(&egui::TextStyle::Monospace)
                            .cloned()
                            .unwrap_or_else(|| egui::FontId::monospace(14.0));
                        let inner_w = (text_w - 14.0).max(24.0);
                        let rows = ui
                            .ctx()
                            .fonts_mut(|f| {
                                f.layout(
                                    e.source.clone(),
                                    font.clone(),
                                    egui::Color32::WHITE,
                                    inner_w,
                                )
                                .rows
                                .len()
                            })
                            .clamp(1, 10);
                        // Enter moves to the next expression; Shift+Enter
                        // inserts a newline. Consume it before the field sees it.
                        let focused =
                            Some(expr_field_id(e.id)) == ui.memory(|m| m.focused());
                        if focused
                            && ui.input(|i| {
                                i.key_pressed(egui::Key::Enter) && !i.modifiers.shift
                            })
                        {
                            ui.input_mut(|i| {
                                i.consume_key(egui::Modifiers::NONE, egui::Key::Enter);
                            });
                            *enter_nav = true;
                        }
                        let output = egui::TextEdit::multiline(&mut e.source)
                            .id(expr_field_id(e.id))
                            .font(egui::TextStyle::Monospace)
                            .desired_rows(rows)
                            .desired_width(text_w)
                            .hint_text("z = \\sin(x)\\cos(y)")
                            .show(ui);
                        let resp = &output.response;
                        paint_brackets(
                            ui,
                            output.galley.as_ref(),
                            output.galley_pos,
                            output.text_clip_rect,
                            output.cursor_range.map(|range| range.primary.index.0),
                            &e.source,
                        );
                        if resp.changed() {
                            actions.scene_dirty = true;
                        }
                        if resp.gained_focus() {
                            *editing_expr = Some(e.id);
                        }
                        // Clicking another row (or the graph) leaves edit mode.
                        // The guard keeps this row from clearing a newer choice.
                        if resp.lost_focus() && *editing_expr == Some(e.id) {
                            *editing_expr = None;
                        }
                    } else {
                        let preview = crate::mathview::show(ui, &e.source, text_w)
                            .on_hover_text("Click to edit the source");
                        if preview.hovered() {
                            ui.ctx().set_cursor_icon(egui::CursorIcon::Text);
                        }
                        if preview.clicked() {
                            *editing_expr = Some(e.id);
                            ui.memory_mut(|m| m.request_focus(expr_field_id(e.id)));
                        }
                    }
                    focus_order.push(e.id);
                    // Keep the opacity / visibility / delete controls in fixed
                    // right-aligned columns so every row lines up regardless of
                    // how wide its typeset formula is.
                    ui.with_layout(
                        egui::Layout::right_to_left(egui::Align::Center),
                        |ui| {
                            if ui
                                .add_sized([22.0, 20.0], egui::Button::new("x"))
                                .on_hover_text("Delete")
                                .clicked()
                            {
                                removals.push(e.id);
                            }
                            let eye = if e.visible { "on" } else { "off" };
                            if ui
                                .add_sized([34.0, 20.0], egui::Button::new(eye))
                                .on_hover_text("Show / hide")
                                .clicked()
                            {
                                e.visible = !e.visible;
                                actions.scene_now = true;
                            }
                            if ui
                                .add_sized(
                                    [42.0, 20.0],
                                    egui::DragValue::new(&mut e.alpha)
                                        .speed(0.02)
                                        .range(0.0..=1.0)
                                        .max_decimals(2),
                                )
                                .on_hover_text("Opacity (0 transparent … 1 opaque)")
                                .changed()
                            {
                                actions.alpha_changed = true;
                            }
                        },
                    );
                });
                if editing && !e.source.trim().is_empty() {
                    ui.horizontal(|ui| {
                        ui.add_space(28.0);
                        crate::mathview::show(ui, &e.source, (row_w - 40.0).max(80.0));
                    });
                }
                if let Some((_, err)) = errors.iter().find(|(id, _)| *id == e.id) {
                    ui.colored_label(egui::Color32::from_rgb(180, 40, 40), err);
                }
                if mode == Mode::Two && math::classify_2d(&e.source).is_some() {
                    let accent = e.color;
                    let mut ch = false;
                    settings_panel(ui, accent, |ui| {
                        ui.weak("t");
                        ch |= ui
                            .add_sized([56.0, 18.0], egui::DragValue::new(&mut e.u[0]).speed(0.05))
                            .changed();
                        ch |= ui
                            .add_sized([56.0, 18.0], egui::DragValue::new(&mut e.u[1]).speed(0.05))
                            .changed();
                    });
                    if ch {
                        actions.scene_now = true;
                    }
                }
                match classify_source(&e.source) {
                    ExprKind::Parametric if mode.is_3d() => {
                        let accent = e.color;
                        let mut ch = false;
                        settings_panel(ui, accent, |ui| {
                            ui.weak("u");
                            ch |= ui
                                .add_sized(
                                    [52.0, 18.0],
                                    egui::DragValue::new(&mut e.u[0]).speed(0.1),
                                )
                                .changed();
                            ch |= ui
                                .add_sized(
                                    [52.0, 18.0],
                                    egui::DragValue::new(&mut e.u[1]).speed(0.1),
                                )
                                .changed();
                            ui.add_space(6.0);
                            ui.weak("v");
                            ch |= ui
                                .add_sized(
                                    [52.0, 18.0],
                                    egui::DragValue::new(&mut e.v[0]).speed(0.1),
                                )
                                .changed();
                            ch |= ui
                                .add_sized(
                                    [52.0, 18.0],
                                    egui::DragValue::new(&mut e.v[1]).speed(0.1),
                                )
                                .changed();
                        });
                        if ch {
                            actions.scene_now = true;
                        }
                    }
                    ExprKind::Vector => {
                        let accent = e.color;
                        let mut ch = false;
                        settings_panel(ui, accent, |ui| {
                            ui.weak("density");
                            ch |= ui
                                .add_sized(
                                    [44.0, 18.0],
                                    egui::DragValue::new(&mut e.density).range(2..=12),
                                )
                                .on_hover_text(
                                    "Samples per axis: d³ arrows in 3D, d² in 2D",
                                )
                                .changed();
                            let d = e.density.clamp(2, 12);
                            let count = if mode == Mode::Two {
                                format!("{} arrows", d * d)
                            } else {
                                format!("{} arrows", d * d * d)
                            };
                            ui.weak(count);
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    ch |= ui
                                        .add_sized(
                                            [48.0, 18.0],
                                            egui::DragValue::new(&mut e.vscale)
                                                .speed(0.05)
                                                .range(0.05..=4.0),
                                        )
                                        .changed();
                                    ui.weak("scale");
                                },
                            );
                        });
                        if ch {
                            actions.scene_now = true;
                        }
                    }
                    _ => {}
                }
            }
            Item::Note(n) => {
                ui.horizontal(|ui| {
                    ui.label("Note");
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("x").clicked() {
                            removals.push(n.id);
                        }
                    });
                });
                if ui
                    .add(
                        egui::TextEdit::multiline(&mut n.text)
                            .desired_rows(2)
                            .desired_width(f32::INFINITY)
                            .hint_text("Note…"),
                    )
                    .changed()
                {
                    actions.save = true;
                }
            }
            Item::Table(t) => {
                ui.horizontal(|ui| {
                    if ui.color_edit_button_srgb(&mut t.color).changed() {
                        actions.points_dirty = true;
                    }
                    ui.label("Table");
                    let eye = if t.visible { "on" } else { "off" };
                    if ui.small_button(eye).clicked() {
                        t.visible = !t.visible;
                        actions.points_dirty = true;
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("x").clicked() {
                            removals.push(t.id);
                        }
                    });
                });
                let mut remove_row = None;
                let cell_w = ((ui.available_width() - 44.0) / 3.0).max(42.0);
                egui::Grid::new(("table", t.id))
                    .num_columns(4)
                    .spacing([4.0, 2.0])
                    .show(ui, |ui| {
                        ui.weak("x");
                        ui.weak("y");
                        ui.weak("z");
                        ui.label("");
                        ui.end_row();
                        for (ri, row) in t.rows.iter_mut().enumerate() {
                            let mut changed = false;
                            changed |= ui
                                .add(
                                    egui::TextEdit::singleline(&mut row.x)
                                        .desired_width(cell_w)
                                        .hint_text("x"),
                                )
                                .changed();
                            changed |= ui
                                .add(
                                    egui::TextEdit::singleline(&mut row.y)
                                        .desired_width(cell_w)
                                        .hint_text("y"),
                                )
                                .changed();
                            changed |= ui
                                .add(
                                    egui::TextEdit::singleline(&mut row.z)
                                        .desired_width(cell_w)
                                        .hint_text("z"),
                                )
                                .changed();
                            if changed {
                                actions.points_dirty = true;
                            }
                            if ui.small_button("−").clicked() {
                                remove_row = Some(ri);
                            }
                            ui.end_row();
                        }
                    });
                if let Some(ri) = remove_row {
                    t.rows.remove(ri);
                    actions.points_dirty = true;
                }
                if ui.small_button("+ row").clicked() {
                    t.rows.push(crate::state::TableRow::default());
                    actions.points_dirty = true;
                }
            }
            Item::Folder(f) => {
                ui.horizontal(|ui| {
                    let arrow = if f.open { "▾" } else { "▸" };
                    if ui.small_button(arrow).clicked() {
                        f.open = !f.open;
                    }
                    let w = (ui.available_width() - 80.0).max(80.0);
                    ui.add(egui::TextEdit::singleline(&mut f.title).desired_width(w));
                    let eye = if f.visible { "on" } else { "off" };
                    if ui.small_button(eye).clicked() {
                        f.visible = !f.visible;
                        actions.scene_now = true;
                        actions.points_dirty = true;
                    }
                    if ui.small_button("x").clicked() {
                        removals.push(f.id);
                    }
                });
                if f.open {
                    ui.indent(("folder", f.id), |ui| {
                        if f.items.is_empty() {
                            ui.weak("empty folder");
                        }
                        render_items(
                            ui,
                            &mut f.items,
                            depth + 1,
                            errors,
                            actions,
                            removals,
                            focus_order,
                            enter_nav,
                            editing_expr,
                            mode,
                        );
                    });
                }
            }
        }
        if index + 1 < item_count {
            item_divider(ui);
        }
        let _ = depth;
    }
}

fn keyboard_nav(
    ui: &egui::Ui,
    order: &[u64],
    enter_nav: bool,
    editing_expr: &mut Option<u64>,
) {
    let focused = ui.memory(|m| m.focused());
    let mut idx = order
        .iter()
        .position(|id| Some(expr_field_id(*id)) == focused);
    if idx.is_none() {
        // egui may already have moved focus on Tab (to the next focusable
        // widget); fall back to the expression that had focus last frame.
        idx = order
            .iter()
            .position(|id| ui.memory(|m| m.had_focus_last_frame(expr_field_id(*id))));
    }
    let Some(idx) = idx else {
        return;
    };
    let (next, prev) = ui.input(|i| {
        (
            (i.key_pressed(egui::Key::Tab) && !i.modifiers.shift)
                || i.key_pressed(egui::Key::Enter)
                || i.key_pressed(egui::Key::ArrowDown)
                || enter_nav,
            (i.key_pressed(egui::Key::Tab) && i.modifiers.shift)
                || i.key_pressed(egui::Key::ArrowUp),
        )
    });
    let target = if next {
        Some((idx + 1).min(order.len().saturating_sub(1)))
    } else if prev {
        Some(idx.saturating_sub(1))
    } else {
        None
    };
    if let Some(t) = target {
        if t != idx {
            *editing_expr = Some(order[t]);
            let id = expr_field_id(order[t]);
            ui.ctx().memory_mut(|m| m.request_focus(id));
            log::debug!(
                "expression focus {} -> {} (tab={} enter={} down={} up={})",
                idx,
                t,
                ui.input(|i| i.key_pressed(egui::Key::Tab)),
                ui.input(|i| i.key_pressed(egui::Key::Enter)),
                ui.input(|i| i.key_pressed(egui::Key::ArrowDown)),
                ui.input(|i| i.key_pressed(egui::Key::ArrowUp)),
            );
        }
    }
}

fn format_param_value(value: f64) -> String {
    if !value.is_finite() {
        return "—".to_string();
    }
    // Values inherited from old f32 state files print cleanly via f32; values
    // the user typed as f64 keep their decimal digits.
    let as_f32 = value as f32;
    let mut text = if (as_f32 as f64) == value {
        format!("{as_f32}")
    } else {
        format!("{value:.12}")
    };
    if text.contains('.') {
        text = text
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_string();
    }
    if text == "-0" {
        "0".to_string()
    } else {
        text
    }
}

fn slice_panel(ui: &mut egui::Ui, state: &mut State, actions: &mut UiActions, mode: Mode) {
    let hidden: &[usize] = match mode {
        Mode::Three | Mode::N => &[3, 4, 5], // w, q, r
        Mode::Two => &[2, 3, 4, 5],          // z, w, q, r
    };
    if !hidden.iter().any(|i| state.used_slices[*i]) && !state.has_parametric4 {
        return;
    }
    ui.add_space(6.0);
    ui.separator();
    egui::CollapsingHeader::new("ND dimensions")
        .default_open(true)
        .show(ui, |ui| {
            ui.weak("Hidden dimensions are held constant.");
            for &i in hidden {
                if !state.used_slices[i] {
                    continue;
                }
                let label = math::SPATIAL_VARS[i].name();
                let mut value = match i {
                    2 => state.settings.slice_z,
                    3 => state.settings.slice_w,
                    4 => state.settings.slice_q,
                    5 => state.settings.slice_r,
                    _ => continue,
                };
                ui.horizontal(|ui| {
                    if i == 3 {
                        let playing = state.settings.slice_w_playing;
                        if ui
                            .small_button(if playing { "pause" } else { "play" })
                            .on_hover_text("Animate the w slice")
                            .clicked()
                        {
                            state.settings.slice_w_playing = !playing;
                            if state.settings.slice_w_playing {
                                state.settings.slice_w_dir =
                                    if value >= 9.99 { -1.0 } else { 1.0 };
                            }
                            actions.save = true;
                        }
                    }
                    let changed = ui
                        .add(
                            egui::Slider::new(&mut value, -10.0..=10.0)
                                .text(label)
                                .clamping(egui::SliderClamping::Never),
                        )
                        .changed();
                    if changed {
                        match i {
                            2 => state.settings.slice_z = value,
                            3 => state.settings.slice_w = value,
                            4 => state.settings.slice_q = value,
                            5 => state.settings.slice_r = value,
                            _ => {}
                        }
                        if i == 3 {
                            state.settings.slice_w_playing = false;
                        }
                        actions.slice_dirty = true;
                        actions.save = true;
                    }
                });
            }

            if hidden.iter().any(|i| state.used_slices[*i]) {
                let changed = ui
                    .checkbox(
                        &mut state.settings.shadow4,
                        "ND shadow projection",
                    )
                    .on_hover_text(
                        "Project the full ND implicit solution set onto 3D by \
                         minimizing |F| over the w range.",
                    )
                    .changed();
                if changed {
                    actions.scene_now = true;
                    actions.save = true;
                }
            }

            if state.has_parametric4 {
                ui.add_space(4.0);
                ui.strong("4D rotation");
                let mut xw = state.settings.rot_xw.to_degrees();
                let mut yw = state.settings.rot_yw.to_degrees();
                let mut zw = state.settings.rot_zw.to_degrees();
                let mut changed = false;
                changed |= ui
                    .add(egui::Slider::new(&mut xw, -180.0..=180.0).text("XW"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut yw, -180.0..=180.0).text("YW"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut zw, -180.0..=180.0).text("ZW"))
                    .changed();
                if changed {
                    state.settings.rot_xw = xw.to_radians();
                    state.settings.rot_yw = yw.to_radians();
                    state.settings.rot_zw = zw.to_radians();
                    state.settings.rot_playing = false;
                    actions.slice_dirty = true;
                    actions.save = true;
                }
                let playing = state.settings.rot_playing;
                if ui
                    .checkbox(&mut state.settings.rot_playing, "spin")
                    .changed()
                {
                    if state.settings.rot_playing && !playing {
                        actions.save = true;
                    }
                }

                ui.add_space(4.0);
                ui.strong("Visible axes");
                for (slot, label) in [(0usize, "X"), (1, "Y"), (2, "Z")] {
                    let mut value = state.settings.axes3[slot];
                    let before = value;
                    egui::ComboBox::from_id_salt(("axes3", slot))
                        .selected_text(axis_name(value))
                        .show_ui(ui, |ui| {
                            for axis in 0..math::MAX_VARS as u8 {
                                ui.selectable_value(&mut value, axis, axis_name(axis));
                            }
                        });
                    if value != before {
                        state.settings.axes3[slot] = value;
                        actions.slice_dirty = true;
                        actions.save = true;
                    }
                    let _ = label;
                }
            }
        });
}

fn axis_name(axis: u8) -> &'static str {
    math::SPATIAL_VARS
        .get(axis as usize)
        .map(|v| v.name())
        .unwrap_or("x")
}

fn parameter_row(ui: &mut egui::Ui, state: &mut State, i: usize, actions: &mut UiActions) {
    let key = state.param_label(i);
    ui.push_id(("param", i), |ui| {
        // Repair a degenerate saved/imported range before drawing the slider.
        state.param_meta[i].sanitize(&mut state.params[i]);

        ui.horizontal(|ui| {
            let play = state.param_meta[i].playing;
            if ui
                .small_button(if play { "pause" } else { "play" })
                .on_hover_text("Animate this parameter")
                .clicked()
            {
                let meta = &mut state.param_meta[i];
                let value = &mut state.params[i];
                meta.sanitize(value);
                meta.playing = !play;
                if meta.playing {
                    meta.dir = if *value >= meta.max - 1e-9 { -1.0 } else { 1.0 };
                }
                actions.save = true;
            }

            let meta = state.param_meta[i].clone();
            let rail_w = (ui.available_width() - 112.0).max(70.0);
            let slider = ui.add_sized(
                [rail_w, 20.0],
                egui::Slider::new(
                    &mut state.params[i],
                    meta.min.min(meta.max)..=meta.max.max(meta.min),
                )
                .show_value(false)
                // The rail may be step-quantized while dragging, but it must
                // not round the exact value when the row is merely drawn.
                .clamping(egui::SliderClamping::Never)
                .step_by(if meta.step > 0.0 { meta.step } else { 0.0 }),
            );
            // The box beside the rail is intentionally separate from the
            // slider: it accepts exact typed values without step or range
            // rounding. Typing outside the range widens the range below.
            let exact = ui
                .add_sized(
                    [82.0, 18.0],
                    egui::DragValue::new(&mut state.params[i])
                        .speed(0.01)
                        .custom_formatter(|n, _| format_param_value(n)),
                )
                .on_hover_text("Exact value (accepts arbitrary decimals)");
            ui.label(&key);

            if slider.changed() || slider.drag_started() || exact.changed() {
                actions.params_dirty = true;
                if exact.changed() {
                    let value = state.params[i];
                    let meta = &mut state.param_meta[i];
                    meta.include(value);
                    actions.save = true;
                }
                // Never let an animation fight the user's edit.
                if state.param_meta[i].playing {
                    state.param_meta[i].playing = false;
                    actions.save = true;
                }
            }
        });

        egui::CollapsingHeader::new(format!("{key} settings"))
            .id_salt(("param_cfg", i))
            .show(ui, |ui| {
                let mut changed = false;
                {
                    let meta = &mut state.param_meta[i];
                    ui.horizontal(|ui| {
                        ui.label("min");
                        changed |= ui
                            .add(
                                egui::DragValue::new(&mut meta.min)
                                    .speed(0.05)
                                    .range(-1.0e9..=meta.max - 1.0e-9),
                            )
                            .changed();
                        ui.label("max");
                        changed |= ui
                            .add(
                                egui::DragValue::new(&mut meta.max)
                                    .speed(0.05)
                                    .range(meta.min + 1.0e-9..=1.0e9),
                            )
                            .changed();
                        ui.label("step");
                        changed |= ui
                            .add(
                                egui::DragValue::new(&mut meta.step)
                                    .speed(0.005)
                                    .range(0.0..=10.0),
                            )
                            .changed();
                    });
                }
                if changed {
                    let (params, metas) = (&mut state.params, &mut state.param_meta);
                    metas[i].sanitize(&mut params[i]);
                    actions.save = true;
                    actions.params_dirty = true;
                }
                if ui
                    .small_button("reset range")
                    .on_hover_text("Set min = -10, max = 10 and clamp the value")
                    .clicked()
                {
                    let meta = &mut state.param_meta[i];
                    meta.min = -10.0;
                    meta.max = 10.0;
                    meta.sanitize(&mut state.params[i]);
                    actions.save = true;
                    actions.params_dirty = true;
                }
            });
    });
}

fn focused_expr_id(ui: &egui::Ui, state: &State) -> Option<u64> {
    let focused = ui.memory(|m| m.focused())?;
    state
        .expr_ids()
        .into_iter()
        .find(|id| expr_field_id(*id) == focused)
}

fn keypad(ui: &mut egui::Ui, state: &mut State, actions: &mut UiActions) {
    let Some(fid) = focused_expr_id(ui, state) else {
        ui.weak("Click an expression field, then use the keypad.");
        return;
    };
    let mut insert = String::new();
    let mut backspace = false;
    let rows: [[(&str, &str); 5]; 5] = [
        [("7", "7"), ("8", "8"), ("9", "9"), ("/", "÷"), ("^", "^")],
        [("4", "4"), ("5", "5"), ("6", "6"), ("*", "×"), ("(", "(")],
        [("1", "1"), ("2", "2"), ("3", "3"), ("-", "−"), (")", ")")],
        [("0", "0"), (".", "."), ("+", "+"), ("=", "="), (",", ",")],
        [("sin(", "sin"), ("cos(", "cos"), ("tan(", "tan"), ("sqrt(", "√"), ("pi", "π")],
    ];
    for row in rows {
        ui.horizontal(|ui| {
            for (tok, label) in row {
                if ui.small_button(label).clicked() {
                    insert.push_str(tok);
                }
            }
        });
    }
    ui.horizontal(|ui| {
        for tok in ["x", "y", "z", "a", "b", "ln("] {
            if ui.small_button(tok).clicked() {
                insert.push_str(tok);
            }
        }
        if ui.small_button("⌫").clicked() {
            backspace = true;
        }
    });
    if !insert.is_empty() || backspace {
        if let Some(e) = state.expr_mut(fid) {
            if backspace {
                e.source.pop();
            } else {
                e.source.push_str(&insert);
            }
            actions.scene_dirty = true;
        }
    }
}

fn general_tab(ui: &mut egui::Ui, state: &mut State, diag: &Diagnostics, actions: &mut UiActions) {
    ui.label("Title");
    if ui.text_edit_singleline(&mut state.title).changed() {
        actions.save = true;
    }
    ui.add_space(6.0);
    ui.weak("Captures");
    ui.label(&diag.captures);
    ui.add_space(6.0);
    ui.weak(format!("Modes native · {}", diag.adapter));
    ui.weak(format!("{} · {}", diag.backend, diag.present));
}

fn three_d_tab(ui: &mut egui::Ui, state: &mut State, actions: &mut UiActions) {
    let mut changed = false;
    egui::Grid::new("settings-grid")
        .num_columns(2)
        .spacing([8.0, 4.0])
        .show(ui, |ui| {
            ui.label("Grid");
            changed |= ui.checkbox(&mut state.settings.grid, "").changed();
            ui.end_row();
            ui.label("Axes");
            changed |= ui.checkbox(&mut state.settings.axes, "").changed();
            ui.end_row();
            ui.label("Bounding cube");
            changed |= ui.checkbox(&mut state.settings.cube, "").changed();
            ui.end_row();
            ui.label("Subgrid");
            changed |= ui.checkbox(&mut state.settings.subgrid, "").changed();
            ui.end_row();
        });

    egui::ComboBox::from_label("Projection")
        .selected_text(if state.settings.ortho {
            "Orthographic"
        } else {
            "Perspective"
        })
        .show_ui(ui, |ui| {
            changed |= ui
                .selectable_value(&mut state.settings.ortho, false, "Perspective")
                .changed();
            changed |= ui
                .selectable_value(&mut state.settings.ortho, true, "Orthographic")
                .changed();
        });

    egui::ComboBox::from_label("Resolution")
        .selected_text(match state.settings.render_height {
            0 => "Native".to_string(),
            h => format!("{h}p"),
        })
        .show_ui(ui, |ui| {
            for (value, label) in [
                (0u32, "Native"),
                (2160, "2160p"),
                (1440, "1440p"),
                (1080, "1080p"),
                (720, "720p"),
            ] {
                changed |= ui
                    .selectable_value(&mut state.settings.render_height, value, label)
                    .changed();
            }
        });

    changed |= ui
        .add(
            egui::Slider::new(&mut state.settings.ray_steps, 16..=512)
                .text("Ray steps")
                .step_by(8.0),
        )
        .changed();
    changed |= ui
        .add(
            egui::Slider::new(&mut state.settings.field_size, 64..=1024)
                .text("Field size")
                .step_by(32.0),
        )
        .changed();
    changed |= ui
        .add(egui::Slider::new(&mut state.settings.point_size, 0.02..=1.0).text("Point size"))
        .changed();
    changed |= ui
        .checkbox(
            &mut state.settings.adaptive,
            "Adaptive resolution (lower detail to hold the frame rate)",
        )
        .on_hover_text(
            "Scales the graph render target when its GPU pass exceeds ~12 ms.              Screen-recording overhead is ignored.",
        )
        .changed();
    changed |= ui
        .checkbox(
            &mut state.settings.lock_resolution,
            "Lock render resolution (never scale)",
        )
        .on_hover_text("Keeps the graph at full target resolution, e.g. while recording.")
        .changed();

    if changed {
        actions.options_dirty = true;
    }
    ui.separator();
    if ui.button("Reset 3D view").clicked() {
        actions.reset_view = true;
    }
}

fn two_d_tab(ui: &mut egui::Ui, state: &mut State, actions: &mut UiActions) {
    let mut changed = false;
    changed |= ui.checkbox(&mut state.settings.grid_2d, "Grid").changed();
    changed |= ui.checkbox(&mut state.settings.axes_2d, "Axes and ticks").changed();
    if changed {
        actions.save = true;
    }
    ui.add_space(4.0);
    let v = state.view2d;
    ui.weak(format!("x ∈ [{:.3}, {:.3}]", v.xmin, v.xmax));
    ui.weak(format!("y ∈ [{:.3}, {:.3}]", v.ymin, v.ymax));
    ui.add_space(4.0);
    if ui.button("Reset 2D view").clicked() {
        state.view2d = crate::state::View2D::default();
        actions.save = true;
    }
}

#[cfg(test)]
mod tests {
    use super::format_param_value;

    #[test]
    fn parameter_values_format_without_step_rounding() {
        assert_eq!(format_param_value(0.234124), "0.234124");
        assert_eq!(format_param_value(5.3412314), "5.3412314");
        assert_eq!(format_param_value(5.123123), "5.123123");
        assert_eq!(format_param_value(10.5), "10.5");
        assert_eq!(format_param_value(22.0), "22");
    }
}
