//! Native 2D graphing mode, drawn with egui shapes.
//!
//! Explicit `y = f(x)` / `x = f(y)` curves are sampled; implicit equations use
//! grid marching squares. Grid, axes, ticks and labels follow the 2D
//! mode's styling.

use crate::state::{classify_source, ExprKind, State};
use egui::{Color32, FontId, Painter, Pos2, Rect, Sense, Stroke};

const BG: Color32 = Color32::from_rgb(252, 253, 253);
const MINOR: Color32 = Color32::from_rgb(231, 234, 239);
const MAJOR: Color32 = Color32::from_rgb(214, 219, 226);
const AXIS: Color32 = Color32::from_rgb(58, 58, 61);
const TICK: Color32 = Color32::from_rgb(74, 81, 91);
const LETTER: Color32 = Color32::from_rgb(95, 102, 112);

fn nice_step(raw: f32) -> f32 {
    if !raw.is_finite() || raw <= 0.0 {
        return 1.0;
    }
    let e = raw.log10().floor();
    let f = raw / 10f32.powf(e);
    let m = if f <= 1.0 {
        1.0
    } else if f <= 2.0 {
        2.0
    } else if f <= 5.0 {
        5.0
    } else {
        10.0
    };
    m * 10f32.powf(e)
}

fn fmt_tick(v: f32, step: f32) -> String {
    let decimals = if step >= 1.0 {
        0
    } else if step >= 0.1 {
        1
    } else if step >= 0.01 {
        2
    } else {
        3
    };
    let s = format!("{v:.decimals$}");
    if s.starts_with("-0.") && s[1..].parse::<f32>().unwrap_or(0.0) == 0.0 {
        s.trim_start_matches('-').to_string()
    } else {
        s
    }
}

#[derive(Clone, Copy)]
struct Hidden {
    z: f64,
    w: f64,
    q: f64,
    r: f64,
}

impl Hidden {
    fn from_state(state: &State) -> Self {
        Self {
            z: state.settings.slice_z as f64,
            w: state.settings.slice_w as f64,
            q: state.settings.slice_q as f64,
            r: state.settings.slice_r as f64,
        }
    }

    fn eval(
        &self,
        program: &math::Program,
        x: f64,
        y: f64,
        t: f64,
        params: &[f64; 8],
    ) -> f64 {
        math::eval_program_nd(
            program,
            &math::vars_at(x, y, self.z, self.w, self.q, self.r, t),
            params,
        )
    }
}

struct Map {
    rect: Rect,
    xmin: f32,
    xmax: f32,
    ymin: f32,
    ymax: f32,
}

impl Map {
    fn sx(&self, x: f32) -> f32 {
        self.rect.left() + (x - self.xmin) / (self.xmax - self.xmin) * self.rect.width()
    }
    fn sy(&self, y: f32) -> f32 {
        self.rect.bottom() - (y - self.ymin) / (self.ymax - self.ymin) * self.rect.height()
    }
    fn wx(&self, px: f32) -> f32 {
        self.xmin + (px - self.rect.left()) / self.rect.width() * (self.xmax - self.xmin)
    }
    fn wy(&self, py: f32) -> f32 {
        self.ymin + (self.rect.bottom() - py) / self.rect.height() * (self.ymax - self.ymin)
    }
}

pub fn show(ui: &mut egui::Ui, state: &mut State, graph_rect: &mut Rect) {
    let (rect, response) = ui.allocate_exact_size(ui.available_size(), Sense::click_and_drag());
    *graph_rect = rect;
    if rect.width() < 2.0 || rect.height() < 2.0 {
        return;
    }
    let aspect = rect.height() / rect.width();
    state.view2d.fix_aspect(aspect);

    let mut v = state.view2d;

    // Pan.
    if response.dragged() {
        let d = response.drag_delta();
        let dx = d.x / rect.width() * (v.xmax - v.xmin);
        let dy = d.y / rect.height() * (v.ymax - v.ymin);
        v.xmin -= dx;
        v.xmax -= dx;
        v.ymin += dy;
        v.ymax += dy;
    }

    // Zoom around the cursor.
    if response.hovered() {
        let scroll = ui.input(|i| i.smooth_scroll_delta.y);
        if scroll.abs() > 0.01 {
            let factor = (-scroll * 0.0015).exp();
            let anchor = response
                .hover_pos()
                .unwrap_or_else(|| rect.center());
            let mx = v.xmin + (anchor.x - rect.left()) / rect.width() * (v.xmax - v.xmin);
            let my = v.ymin + (rect.bottom() - anchor.y) / rect.height() * (v.ymax - v.ymin);
            v.xmin = mx + (v.xmin - mx) * factor;
            v.xmax = mx + (v.xmax - mx) * factor;
            v.ymin = my + (v.ymin - my) * factor;
            v.ymax = my + (v.ymax - my) * factor;
        }
    }

    if response.double_clicked() {
        v = crate::state::View2D::default();
        v.reset_aspect(aspect);
    }

    state.view2d = v;
    let map = Map {
        rect,
        xmin: v.xmin,
        xmax: v.xmax,
        ymin: v.ymin,
        ymax: v.ymax,
    };

    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 0.0, BG);

    if state.settings.grid_2d || state.settings.axes_2d {
        draw_grid(
            &painter,
            &map,
            state.settings.grid_2d,
            state.settings.axes_2d,
        );
    }
    draw_curves(&painter, &map, state);

    // Points from tables (x/y coordinates).
    for p in state.collect_points() {
        let pos = Pos2::new(map.sx(p.x), map.sy(p.y));
        if map.rect.expand(4.0).contains(pos) {
            painter.circle_filled(
                pos,
                3.5,
                Color32::from_rgb(
                    (p.color[0] * 255.0) as u8,
                    (p.color[1] * 255.0) as u8,
                    (p.color[2] * 255.0) as u8,
                ),
            );
        }
    }
}

fn draw_grid(painter: &Painter, map: &Map, grid: bool, axes: bool) {
    let step = nice_step((map.xmax - map.xmin) / 10.0);
    let minor = step / 5.0;

    if grid {
    // Minor grid.
    let mut minor_lines = Vec::new();
    let mut x = (map.xmin / minor).floor() * minor;
    while x <= map.xmax {
        let px = map.sx(x);
        minor_lines.push(egui::Shape::line_segment(
            [Pos2::new(px, map.rect.top()), Pos2::new(px, map.rect.bottom())],
            Stroke::new(1.0, MINOR),
        ));
        x += minor;
    }
    let mut y = (map.ymin / minor).floor() * minor;
    while y <= map.ymax {
        let py = map.sy(y);
        minor_lines.push(egui::Shape::line_segment(
            [Pos2::new(map.rect.left(), py), Pos2::new(map.rect.right(), py)],
            Stroke::new(1.0, MINOR),
        ));
        y += minor;
    }
    painter.extend(minor_lines);

    // Major grid.
    let mut major_lines = Vec::new();
    let mut x = (map.xmin / step).floor() * step;
    while x <= map.xmax {
        let px = map.sx(x);
        major_lines.push(egui::Shape::line_segment(
            [Pos2::new(px, map.rect.top()), Pos2::new(px, map.rect.bottom())],
            Stroke::new(1.0, MAJOR),
        ));
        x += step;
    }
    let mut y = (map.ymin / step).floor() * step;
    while y <= map.ymax {
        let py = map.sy(y);
        major_lines.push(egui::Shape::line_segment(
            [Pos2::new(map.rect.left(), py), Pos2::new(map.rect.right(), py)],
            Stroke::new(1.0, MAJOR),
        ));
        y += step;
    }
    painter.extend(major_lines);
    }

    if !axes {
        return;
    }

    // Axes.
    if map.ymin <= 0.0 && map.ymax >= 0.0 {
        let py = map.sy(0.0);
        painter.line_segment(
            [Pos2::new(map.rect.left(), py), Pos2::new(map.rect.right(), py)],
            Stroke::new(1.6, AXIS),
        );
    }
    if map.xmin <= 0.0 && map.xmax >= 0.0 {
        let px = map.sx(0.0);
        painter.line_segment(
            [Pos2::new(px, map.rect.top()), Pos2::new(px, map.rect.bottom())],
            Stroke::new(1.6, AXIS),
        );
    }

    // Tick labels.
    let font = FontId::proportional(13.0);
    let axis_y = map.sy(0.0).clamp(map.rect.top() + 12.0, map.rect.bottom() - 16.0);
    let axis_x = map.sx(0.0).clamp(map.rect.left() + 26.0, map.rect.right() - 8.0);
    let mut x = (map.xmin / step).ceil() * step;
    while x <= map.xmax {
        if x.abs() > step * 0.01 {
            painter.text(
                Pos2::new(map.sx(x), axis_y + 4.0),
                egui::Align2::CENTER_TOP,
                fmt_tick(x, step),
                font.clone(),
                TICK,
            );
        }
        x += step;
    }
    let mut y = (map.ymin / step).ceil() * step;
    while y <= map.ymax {
        if y.abs() > step * 0.01 {
            painter.text(
                Pos2::new(axis_x - 6.0, map.sy(y)),
                egui::Align2::RIGHT_CENTER,
                fmt_tick(y, step),
                font.clone(),
                TICK,
            );
        }
        y += step;
    }
    painter.text(
        Pos2::new(map.rect.right() - 12.0, axis_y + 12.0),
        egui::Align2::LEFT_CENTER,
        "x",
        FontId::proportional(17.0),
        LETTER,
    );
    painter.text(
        Pos2::new(axis_x + 10.0, map.rect.top() + 12.0),
        egui::Align2::LEFT_CENTER,
        "y",
        FontId::proportional(17.0),
        LETTER,
    );
}

fn cond_ok(cond: &math::Condition, x: f64, y: f64, hidden: Hidden, params: &[f64; 8]) -> bool {
    for c in &cond.comparisons {
        let a = hidden.eval(&c.left, x, y, 0.0, params);
        let b = hidden.eval(&c.right, x, y, 0.0, params);
        let ok = match c.op {
            math::Cmp::Lt => a < b,
            math::Cmp::Le => a <= b,
            math::Cmp::Gt => a > b,
            math::Cmp::Ge => a >= b,
            math::Cmp::Eq => (a - b).abs() < 1e-9,
        };
        if !ok {
            return false;
        }
    }
    true
}

fn draw_vector_arrows(
    painter: &Painter,
    map: &Map,
    source: &str,
    color: Color32,
    hidden: Hidden,
    params: &[f64; 8],
    density: u32,
    scale: f32,
) {
    let Ok(f) = math::compile_vector(source) else {
        return;
    };
    let d = density.clamp(2, 12);
    let stepx = (map.xmax - map.xmin) / d as f32;
    let stepy = (map.ymax - map.ymin) / d as f32;
    let len = (scale.clamp(0.05, 4.0) * stepx.min(stepy) * 0.8) as f64;
    for j in 0..d {
        for i in 0..d {
            let x = map.xmin + (i as f32 + 0.5) * stepx;
            let y = map.ymin + (j as f32 + 0.5) * stepy;
            let fx = hidden.eval(&f.x, x as f64, y as f64, 0.0, params);
            let fy = hidden.eval(&f.y, x as f64, y as f64, 0.0, params);
            let mag = (fx * fx + fy * fy).sqrt();
            if !mag.is_finite() || mag < 1e-9 {
                continue;
            }
            let ex = x as f64 + fx / mag * len;
            let ey = y as f64 + fy / mag * len;
            let a = Pos2::new(map.sx(x), map.sy(y));
            let b = Pos2::new(map.sx(ex as f32), map.sy(ey as f32));
            painter.line_segment([a, b], Stroke::new(1.4, color));
            // Arrow head in screen space.
            let dir = b - a;
            let l = dir.length();
            if l > 4.0 {
                let u = dir / l;
                let n = egui::vec2(-u.y, u.x);
                let h = (l * 0.25).min(7.0);
                painter.line_segment(
                    [b, b - u * h + n * h * 0.55],
                    Stroke::new(1.2, color),
                );
                painter.line_segment(
                    [b, b - u * h - n * h * 0.55],
                    Stroke::new(1.2, color),
                );
            }
        }
    }
}

fn draw_parametric_xy(
    painter: &Painter,
    map: &Map,
    source: &str,
    color: Color32,
    u: [f32; 2],
    v: [f32; 2],
    hidden: Hidden,
    params: &[f64; 8],
    rotation4: [f64; 3],
) {
    let Ok(p) = math::compile_parametric(source) else {
        return;
    };
    let n = 28usize;
    let stroke = Stroke::new(1.6, color);
    let eval_xy = |uu: f64, vv: f64| -> Option<(f64, f64)> {
        let x = hidden.eval(&p.x, uu, vv, 0.0, params);
        let y = hidden.eval(&p.y, uu, vv, 0.0, params);
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        if let Some(wp) = &p.w {
            let z = hidden.eval(&p.z, uu, vv, 0.0, params);
            let w = hidden.eval(wp, uu, vv, 0.0, params);
            if !z.is_finite() || !w.is_finite() {
                return None;
            }
            let q = math::project4(x, y, z, w, rotation4, 4.0);
            Some((q[0], q[1]))
        } else {
            Some((x, y))
        }
    };
    for i in 0..=n {
        let tu = i as f64 / n as f64;
        let uu = u[0] as f64 + tu * (u[1] - u[0]) as f64;
        let mut run: Vec<Pos2> = Vec::new();
        for j in 0..=n {
            let tvin = j as f64 / n as f64;
            let vv = v[0] as f64 + tvin * (v[1] - v[0]) as f64;
            let Some((x, y)) = eval_xy(uu, vv) else {
                if run.len() >= 2 {
                    painter.add(egui::Shape::line(std::mem::take(&mut run), stroke));
                } else {
                    run.clear();
                }
                continue;
            };
            run.push(Pos2::new(map.sx(x as f32), map.sy(y as f32)));
        }
        if run.len() >= 2 {
            painter.add(egui::Shape::line(run, stroke));
        }
    }
    for j in 0..=n {
        let tv = j as f64 / n as f64;
        let vv = v[0] as f64 + tv * (v[1] - v[0]) as f64;
        let mut run: Vec<Pos2> = Vec::new();
        for i in 0..=n {
            let tu = i as f64 / n as f64;
            let uu = u[0] as f64 + tu * (u[1] - u[0]) as f64;
            let Some((x, y)) = eval_xy(uu, vv) else {
                if run.len() >= 2 {
                    painter.add(egui::Shape::line(std::mem::take(&mut run), stroke));
                } else {
                    run.clear();
                }
                continue;
            };
            run.push(Pos2::new(map.sx(x as f32), map.sy(y as f32)));
        }
        if run.len() >= 2 {
            painter.add(egui::Shape::line(run, stroke));
        }
    }
}

fn draw_curve_2d(
    painter: &Painter,
    map: &Map,
    source: &str,
    color: Color32,
    t: [f32; 2],
    hidden: Hidden,
    params: &[f64; 8],
) {
    let kind = match math::classify_2d(source) {
        Some(k) => k,
        None => return,
    };
    let (fx, fy) = match kind {
        math::Curve2D::Parametric => match math::compile_2d_parametric(source) {
            Ok(p) => (Some(p.0), Some(p.1)),
            Err(_) => return,
        },
        math::Curve2D::Polar => match math::compile_2d_polar(source) {
            Ok(p) => (Some(p), None),
            Err(_) => return,
        },
    };
    let n = map.rect.width().clamp(300.0, 1600.0) as usize;
    let (t0, t1) = (t[0] as f64, t[1] as f64);
    let mut run: Vec<Pos2> = Vec::new();
    let stroke = Stroke::new(2.0, color);
    for i in 0..n {
        let tt = t0 + (t1 - t0) * (i as f64 / (n - 1) as f64);
        let (x, y) = match kind {
            math::Curve2D::Parametric => (
                hidden.eval(fx.as_ref().unwrap(), 0.0, 0.0, tt, params),
                hidden.eval(fy.as_ref().unwrap(), 0.0, 0.0, tt, params),
            ),
            math::Curve2D::Polar => {
                let r = hidden.eval(fx.as_ref().unwrap(), 0.0, 0.0, tt, params);
                (r * tt.cos(), r * tt.sin())
            }
        };
        if !x.is_finite() || !y.is_finite() {
            if run.len() >= 2 {
                painter.add(egui::Shape::line(std::mem::take(&mut run), stroke));
            } else {
                run.clear();
            }
            continue;
        }
        // Break on huge jumps (asymptotes).
        if let Some(last) = run.last() {
            if last.distance(Pos2::new(map.sx(x as f32), map.sy(y as f32))) > map.rect.width() * 1.5 {
                if run.len() >= 2 {
                    painter.add(egui::Shape::line(std::mem::take(&mut run), stroke));
                } else {
                    run.clear();
                }
            }
        }
        run.push(Pos2::new(map.sx(x as f32), map.sy(y as f32)));
    }
    if run.len() >= 2 {
        painter.add(egui::Shape::line(run, stroke));
    }
}

fn has_var(side: &str, name: char) -> bool {
    side.split(|c: char| !c.is_alphanumeric() && c != '_')
        .any(|w| w.len() == 1 && w.chars().next() == Some(name))
}

fn draw_inequality(
    painter: &Painter,
    map: &Map,
    ineq: &math::Inequality,
    color: Color32,
    hidden: Hidden,
    params: &[f64; 8],
) {
    let Ok(lhs) = math::compile_value(&ineq.left) else {
        return;
    };
    let Ok(rhs) = math::compile_value(&ineq.right) else {
        return;
    };
    let fill = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 42);
    let edge_col = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 210);

    // Normalise so the variable is on the left:  y OP f(x)  /  x OP g(y).
    let variable: u8;
    let mut op = ineq.op;
    let (curve, _) = if has_var(&ineq.left, 'y') && !has_var(&ineq.right, 'y') {
        variable = 1;
        (&rhs, &lhs)
    } else if has_var(&ineq.right, 'y') && !has_var(&ineq.left, 'y') {
        variable = 1;
        op = match ineq.op {
            math::Cmp::Lt => math::Cmp::Gt,
            math::Cmp::Le => math::Cmp::Ge,
            math::Cmp::Gt => math::Cmp::Lt,
            math::Cmp::Ge => math::Cmp::Le,
            math::Cmp::Eq => math::Cmp::Eq,
        };
        (&lhs, &rhs)
    } else if has_var(&ineq.left, 'x') && !has_var(&ineq.right, 'x') {
        variable = 2;
        (&rhs, &lhs)
    } else if has_var(&ineq.right, 'x') && !has_var(&ineq.left, 'x') {
        variable = 2;
        op = match ineq.op {
            math::Cmp::Lt => math::Cmp::Gt,
            math::Cmp::Le => math::Cmp::Ge,
            math::Cmp::Gt => math::Cmp::Lt,
            math::Cmp::Ge => math::Cmp::Le,
            math::Cmp::Eq => math::Cmp::Eq,
        };
        (&lhs, &rhs)
    } else {
        // General implicit region.
        draw_implicit_region(painter, map, &lhs, &rhs, op, fill, edge_col, hidden, params);
        return;
    };

    if variable == 1 {
        let below = matches!(op, math::Cmp::Lt | math::Cmp::Le);
        let n = (map.rect.width() * 1.5).clamp(160.0, 900.0) as usize;
        let edge_y = if below { map.rect.bottom() } else { map.rect.top() };
        let mut mesh = egui::Mesh::default();
        let mut prev: Option<(Pos2, Pos2)> = None;
        for i in 0..n {
            let tx = i as f64 / (n - 1) as f64;
            let x = map.xmin as f64 + tx * (map.xmax - map.xmin) as f64;
            let y = hidden.eval(curve, x, 0.0, 0.0, params);
            if !y.is_finite() {
                prev = None;
                continue;
            }
            let cx = map.sx(x as f32);
            let cur = (Pos2::new(cx, edge_y), Pos2::new(cx, map.sy(y as f32)));
            if let Some(p) = prev {
                let base = mesh.vertices.len() as u32;
                for p in [p.0, p.1, cur.0, cur.1] {
                    mesh.colored_vertex(p, fill);
                }
                mesh.add_triangle(base, base + 1, base + 2);
                mesh.add_triangle(base + 1, base + 3, base + 2);
            }
            prev = Some(cur);
        }
        painter.add(egui::Shape::mesh(mesh));
        // Boundary.
        let mut run: Vec<Pos2> = Vec::new();
        for i in 0..n {
            let tx = i as f64 / (n - 1) as f64;
            let x = map.xmin as f64 + tx * (map.xmax - map.xmin) as f64;
            let y = hidden.eval(curve, x, 0.0, 0.0, params);
            if !y.is_finite() {
                flush(painter, &mut run, Stroke::new(1.6, edge_col));
                continue;
            }
            run.push(Pos2::new(map.sx(x as f32), map.sy(y as f32)));
        }
        flush(painter, &mut run, Stroke::new(1.6, edge_col));
    } else {
        let left = matches!(op, math::Cmp::Lt | math::Cmp::Le);
        let n = (map.rect.height() * 1.5).clamp(160.0, 900.0) as usize;
        let edge_x = if left { map.rect.left() } else { map.rect.right() };
        let mut mesh = egui::Mesh::default();
        let mut prev: Option<(Pos2, Pos2)> = None;
        for i in 0..n {
            let ty = i as f64 / (n - 1) as f64;
            let y = map.ymin as f64 + ty * (map.ymax - map.ymin) as f64;
            let x = hidden.eval(curve, 0.0, y, 0.0, params);
            if !x.is_finite() {
                prev = None;
                continue;
            }
            let cy = map.sy(y as f32);
            let cur = (Pos2::new(edge_x, cy), Pos2::new(map.sx(x as f32), cy));
            if let Some(p) = prev {
                let base = mesh.vertices.len() as u32;
                for p in [p.0, p.1, cur.0, cur.1] {
                    mesh.colored_vertex(p, fill);
                }
                mesh.add_triangle(base, base + 1, base + 2);
                mesh.add_triangle(base + 1, base + 3, base + 2);
            }
            prev = Some(cur);
        }
        painter.add(egui::Shape::mesh(mesh));
        let mut run: Vec<Pos2> = Vec::new();
        for i in 0..n {
            let ty = i as f64 / (n - 1) as f64;
            let y = map.ymin as f64 + ty * (map.ymax - map.ymin) as f64;
            let x = hidden.eval(curve, 0.0, y, 0.0, params);
            if !x.is_finite() {
                flush(painter, &mut run, Stroke::new(1.6, edge_col));
                continue;
            }
            run.push(Pos2::new(map.sx(x as f32), map.sy(y as f32)));
        }
        flush(painter, &mut run, Stroke::new(1.6, edge_col));
    }
}

fn draw_implicit_region(
    painter: &Painter,
    map: &Map,
    lhs: &math::Program,
    rhs: &math::Program,
    op: math::Cmp,
    fill: Color32,
    edge_col: Color32,
    hidden: Hidden,
    params: &[f64; 8],
) {
    let cell = 5.0f32;
    let cols = (map.rect.width() / cell).ceil() as usize;
    let rows = (map.rect.height() / cell).ceil() as usize;
    let eval = |x: f64, y: f64| {
        hidden.eval(lhs, x, y, 0.0, params) - hidden.eval(rhs, x, y, 0.0, params)
    };
    let mut mesh = egui::Mesh::default();
    for j in 0..rows {
        for i in 0..cols {
            let x0 = map.rect.left() + i as f32 * cell;
            let y0 = map.rect.top() + j as f32 * cell;
            let wx = map.wx(x0 + cell * 0.5) as f64;
            let wy = map.wy(y0 + cell * 0.5) as f64;
            let v = eval(wx, wy);
            if !v.is_finite() {
                continue;
            }
            let inside = match op {
                math::Cmp::Lt | math::Cmp::Le => v < 0.0,
                math::Cmp::Gt | math::Cmp::Ge => v > 0.0,
                math::Cmp::Eq => v.abs() < 1e-9,
            };
            if !inside {
                continue;
            }
            let base = mesh.vertices.len() as u32;
            for p in [
                Pos2::new(x0, y0),
                Pos2::new(x0 + cell, y0),
                Pos2::new(x0 + cell, y0 + cell),
                Pos2::new(x0, y0 + cell),
            ] {
                mesh.colored_vertex(p, fill);
            }
            mesh.add_triangle(base, base + 1, base + 2);
            mesh.add_triangle(base, base + 2, base + 3);
        }
    }
    painter.add(egui::Shape::mesh(mesh));
    // Boundary: zero set of lhs - rhs via marching squares.
    let n = (map.rect.width() / 5.0).clamp(80.0, 220.0) as usize;
    let mut values = vec![0.0f64; n * n];
    for j in 0..n {
        let ty = j as f64 / (n - 1) as f64;
        let y = map.ymin as f64 + ty * (map.ymax - map.ymin) as f64;
        for i in 0..n {
            let tx = i as f64 / (n - 1) as f64;
            let x = map.xmin as f64 + tx * (map.xmax - map.xmin) as f64;
            values[j * n + i] = eval(x, y);
        }
    }
    let wx = |i: usize| map.xmin + (i as f32 / (n - 1) as f32) * (map.xmax - map.xmin);
    let wy = |j: usize| map.ymin + (j as f32 / (n - 1) as f32) * (map.ymax - map.ymin);
    let stroke = Stroke::new(1.6, edge_col);
    let mut shapes = Vec::new();
    for j in 0..n - 1 {
        for i in 0..n - 1 {
            let a = values[j * n + i];
            let b = values[j * n + i + 1];
            let c = values[(j + 1) * n + i + 1];
            let d = values[(j + 1) * n + i];
            if !(a.is_finite() && b.is_finite() && c.is_finite() && d.is_finite()) {
                continue;
            }
            let corners = [
                (wx(i), wy(j), a),
                (wx(i + 1), wy(j), b),
                (wx(i + 1), wy(j + 1), c),
                (wx(i), wy(j + 1), d),
            ];
            let mut pts: Vec<Pos2> = Vec::new();
            for k in 0..4 {
                let p0 = corners[k];
                let p1 = corners[(k + 1) % 4];
                if (p0.2 < 0.0) != (p1.2 < 0.0) {
                    let denom = p0.2 - p1.2;
                    let t = if denom.abs() < 1e-12 {
                        0.5
                    } else {
                        (p0.2 / denom) as f32
                    };
                    pts.push(Pos2::new(
                        map.sx(p0.0 + (p1.0 - p0.0) * t),
                        map.sy(p0.1 + (p1.1 - p0.1) * t),
                    ));
                }
            }
            if pts.len() >= 2 {
                shapes.push(egui::Shape::line_segment([pts[0], pts[1]], stroke));
                if pts.len() == 4 {
                    shapes.push(egui::Shape::line_segment([pts[2], pts[3]], stroke));
                }
            }
        }
    }
    painter.extend(shapes);
}

fn draw_shadow_region(
    painter: &Painter,
    map: &Map,
    program: &math::Program,
    color: Color32,
    hidden: Hidden,
    params: &[f64; 8],
    w_range: f64,
) {
    let cell = 5.0f32;
    let cols = (map.rect.width() / cell).ceil() as usize;
    let rows = (map.rect.height() / cell).ceil() as usize;
    let eps = (w_range * 0.02).max(0.001);
    let fill = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 42);
    let mut mesh = egui::Mesh::default();
    const STEPS: usize = 24;
    for j in 0..rows {
        for i in 0..cols {
            let x0 = map.rect.left() + i as f32 * cell;
            let y0 = map.rect.top() + j as f32 * cell;
            let x = map.wx(x0 + cell * 0.5) as f64;
            let y = map.wy(y0 + cell * 0.5) as f64;
            let eval = |w: f64| {
                let vars = math::vars_at(x, y, hidden.z, w, hidden.q, hidden.r, 0.0);
                math::eval_program_nd(program, &vars, params).abs()
            };
            let mut best = f64::INFINITY;
            let mut best_w = 0.0;
            for s in 0..STEPS {
                let t = s as f64 / (STEPS - 1) as f64;
                let w = -w_range + 2.0 * w_range * t;
                let value = eval(w);
                if value < best {
                    best = value;
                    best_w = w;
                }
            }
            // Refine around the best coarse sample with a ternary search.
            let step = 2.0 * w_range / (STEPS - 1) as f64;
            let mut lo = (best_w - step).max(-w_range);
            let mut hi = (best_w + step).min(w_range);
            for _ in 0..18 {
                let m1 = lo + (hi - lo) / 3.0;
                let m2 = hi - (hi - lo) / 3.0;
                if eval(m1) < eval(m2) {
                    hi = m2;
                } else {
                    lo = m1;
                }
            }
            best = best.min(eval((lo + hi) * 0.5));
            if best.is_finite() && best < eps {
                let base = mesh.vertices.len() as u32;
                for (px, py) in [
                    (x0, y0),
                    (x0 + cell, y0),
                    (x0 + cell, y0 + cell),
                    (x0, y0 + cell),
                ] {
                    mesh.colored_vertex(Pos2::new(px, py), fill);
                }
                mesh.add_triangle(base, base + 1, base + 2);
                mesh.add_triangle(base, base + 2, base + 3);
            }
        }
    }
    painter.add(egui::Shape::mesh(mesh));
}

fn draw_curves(painter: &Painter, map: &Map, state: &State) {
    let params: [f64; 8] = state.params;
    let hidden = Hidden::from_state(state);
    let rotation4 = [
        state.settings.rot_xw as f64,
        state.settings.rot_yw as f64,
        state.settings.rot_zw as f64,
    ];
    let clip = map.rect.expand(8.0);

    let mut exprs = Vec::new();
    state.for_each_expr(|e| exprs.push(e.clone()));
    for e in exprs
        .iter()
        .filter(|e| e.visible && !e.source.trim().is_empty())
    {
        let source = state.source_for_compile(&e.source);
        let alpha = (e.alpha.clamp(0.0, 1.0) * 255.0) as u8;
        let color = Color32::from_rgba_unmultiplied(e.color[0], e.color[1], e.color[2], alpha);
        if let Some(ineq) = math::split_inequality(&source) {
            draw_inequality(painter, map, &ineq, color, hidden, &params);
            continue;
        }
        if math::classify_2d(&source).is_some() {
            draw_curve_2d(painter, map, &source, color, e.u, hidden, &params);
            continue;
        }
        let (main, restriction) = math::split_restriction(&source);
        let cond = restriction
            .as_deref()
            .and_then(|r| math::compile_condition(r).ok());
        match classify_source(&source) {
            ExprKind::Vector => {
                draw_vector_arrows(painter, map, &main, color, hidden, &params, e.density, e.vscale);
                continue;
            }
            ExprKind::Parametric => {
                draw_parametric_xy(
                    painter, map, &main, color, e.u, e.v, hidden, &params, rotation4,
                );
                continue;
            }
            ExprKind::Surface => {}
        }
        let Ok(curve) = math::compile_2d(&main) else {
            continue;
        };
        let stroke = Stroke::new(2.0, color);
        if state.settings.shadow4
            && matches!(curve.kind, math::CurveKind::Implicit)
            && curve.program.uses[3]
        {
            draw_shadow_region(
                painter,
                map,
                &curve.program,
                color,
                hidden,
                &params,
                state.settings.domain.max(1.0) as f64,
            );
            continue;
        }
        // Constant expressions have no zero-set in 2D (e.g. "1" is not a curve).
        if matches!(curve.kind, math::CurveKind::Implicit) {
            if curve.program.uses[..math::MAX_VARS]
                .iter()
                .all(|used| !used)
            {
                let v = hidden.eval(&curve.program, 0.0, 0.0, 0.0, &params);
                if v.abs() > 1e-9 || v == 0.0 {
                    continue;
                }
            }
        }
        match curve.kind {
            math::CurveKind::ExplicitY => {
                let n = map.rect.width().clamp(300.0, 1600.0) as usize;
                let mut run: Vec<Pos2> = Vec::new();
                let mut prev_y = f64::NAN;
                for i in 0..n {
                    let t = i as f64 / (n - 1) as f64;
                    let x = map.xmin as f64 + t * (map.xmax - map.xmin) as f64;
                    let y = hidden.eval(&curve.program, x, 0.0, 0.0, &params);
                    let jump = y.is_finite()
                        && prev_y.is_finite()
                        && (y - prev_y).abs() > 2.0 * (map.ymax - map.ymin) as f64;
                    if !y.is_finite() || jump {
                        flush(painter, &mut run, stroke);
                        prev_y = y;
                        continue;
                    }
                    prev_y = y;
                    if let Some(c) = &cond {
                        if !cond_ok(c, x, y, hidden, &params) {
                            flush(painter, &mut run, stroke);
                            continue;
                        }
                    }
                    let p = Pos2::new(map.sx(x as f32), map.sy(y as f32));
                    if clip.contains(p) || !run.is_empty() {
                        run.push(p);
                    }
                }
                flush(painter, &mut run, stroke);
            }
            math::CurveKind::ExplicitX => {
                let n = map.rect.height().clamp(300.0, 1600.0) as usize;
                let mut run: Vec<Pos2> = Vec::new();
                let mut prev_x = f64::NAN;
                for i in 0..n {
                    let t = i as f64 / (n - 1) as f64;
                    let y = map.ymin as f64 + t * (map.ymax - map.ymin) as f64;
                    let x = hidden.eval(&curve.program, 0.0, y, 0.0, &params);
                    let jump = x.is_finite()
                        && prev_x.is_finite()
                        && (x - prev_x).abs() > 2.0 * (map.xmax - map.xmin) as f64;
                    if !x.is_finite() || jump {
                        flush(painter, &mut run, stroke);
                        prev_x = x;
                        continue;
                    }
                    prev_x = x;
                    if let Some(c) = &cond {
                        if !cond_ok(c, x, y, hidden, &params) {
                            flush(painter, &mut run, stroke);
                            continue;
                        }
                    }
                    let p = Pos2::new(map.sx(x as f32), map.sy(y as f32));
                    if clip.contains(p) || !run.is_empty() {
                        run.push(p);
                    }
                }
                flush(painter, &mut run, stroke);
            }
            math::CurveKind::Implicit => {
                // Cheap probe: if the function has the same sign at several
                // points spread through the view, assume no contour here.
                let mut sign = 0i32;
                let mut crosses = false;
                for (fx, fy) in [
                    (0.5f32, 0.5f32),
                    (0.1, 0.1),
                    (0.9, 0.1),
                    (0.1, 0.9),
                    (0.9, 0.9),
                    (0.5, 0.15),
                    (0.15, 0.5),
                ] {
                    let x = map.xmin + fx * (map.xmax - map.xmin);
                    let y = map.ymin + fy * (map.ymax - map.ymin);
                    let v = hidden.eval(&curve.program, x as f64, y as f64, 0.0, &params);
                    if !v.is_finite() {
                        continue;
                    }
                    let s = if v > 0.0 { 1 } else if v < 0.0 { -1 } else { 0 };
                    if s == 0 {
                        crosses = true;
                        break;
                    }
                    if sign == 0 {
                        sign = s;
                    } else if s != sign {
                        crosses = true;
                        break;
                    }
                }
                if !crosses {
                    continue;
                }
                let n = (map.rect.width() / 7.0).clamp(72.0, 200.0) as usize;
                let mut values = vec![0.0f64; n * n];
                for j in 0..n {
                    let ty = j as f64 / (n - 1) as f64;
                    let y = map.ymin as f64 + ty * (map.ymax - map.ymin) as f64;
                    for i in 0..n {
                        let tx = i as f64 / (n - 1) as f64;
                        let x = map.xmin as f64 + tx * (map.xmax - map.xmin) as f64;
                        values[j * n + i] =
                            hidden.eval(&curve.program, x, y, 0.0, &params);
                    }
                }
                let wx = |i: usize| map.xmin + (i as f32 / (n - 1) as f32) * (map.xmax - map.xmin);
                let wy = |j: usize| map.ymin + (j as f32 / (n - 1) as f32) * (map.ymax - map.ymin);
                let mut shapes = Vec::new();
                for j in 0..n - 1 {
                    for i in 0..n - 1 {
                        if let Some(c) = &cond {
                            let mx = 0.5 * (wx(i) + wx(i + 1));
                            let my = 0.5 * (wy(j) + wy(j + 1));
                            if !cond_ok(c, mx as f64, my as f64, hidden, &params) {
                                continue;
                            }
                        }
                        let a = values[j * n + i];
                        let b = values[j * n + i + 1];
                        let c = values[(j + 1) * n + i + 1];
                        let d = values[(j + 1) * n + i];
                        if !(a.is_finite() && b.is_finite() && c.is_finite() && d.is_finite()) {
                            continue;
                        }
                        let corners = [
                            (wx(i), wy(j), a),
                            (wx(i + 1), wy(j), b),
                            (wx(i + 1), wy(j + 1), c),
                            (wx(i), wy(j + 1), d),
                        ];
                        let mut pts: Vec<Pos2> = Vec::new();
                        for k in 0..4 {
                            let p0 = corners[k];
                            let p1 = corners[(k + 1) % 4];
                            if (p0.2 < 0.0) != (p1.2 < 0.0) {
                                let denom = p0.2 - p1.2;
                                let t = if denom.abs() < 1e-12 {
                                    0.5
                                } else {
                                    (p0.2 / denom) as f32
                                };
                                pts.push(Pos2::new(
                                    map.sx(p0.0 + (p1.0 - p0.0) * t),
                                    map.sy(p0.1 + (p1.1 - p0.1) * t),
                                ));
                            }
                        }
                        if pts.len() >= 2 {
                            shapes.push(egui::Shape::line_segment([pts[0], pts[1]], stroke));
                            if pts.len() == 4 {
                                shapes.push(egui::Shape::line_segment([pts[2], pts[3]], stroke));
                            }
                        }
                    }
                }
                painter.extend(shapes);
            }
        }
    }
}

fn flush(painter: &Painter, run: &mut Vec<Pos2>, stroke: Stroke) {
    if run.len() >= 2 {
        painter.add(egui::Shape::line(std::mem::take(run), stroke));
    } else {
        run.clear();
    }
}
