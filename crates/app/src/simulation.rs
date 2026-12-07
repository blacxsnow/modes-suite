//! Simulation workbench: model library, run controls, canvas, plots and
//! diagnostics. The numerical core lives in the `sim` crate.

use std::collections::VecDeque;

use egui::{Color32, FontId, Pos2, Rect, Stroke};
use sim::{
    step, Field2D, Frame, Model, ModelInfo, Observables, Palette, Recorder, SimulationPreset,
    SimulationSpec, SolverKind,
};

const TRAIL_CAP: usize = 2400;

pub struct Simulation {
    pub open: bool,
    model: Box<dyn Model>,
    custom: sim::models::custom::CustomOde,
    pub spec: SimulationSpec,
    pub state: Vec<f64>,
    pub time: f64,
    pub steps: u64,
    pub running: bool,
    pub speed: f64,
    pub accumulator: f64,
    pub recorder: Recorder,
    pub step_ms: f64,
    record_stride: u64,
    pub energy0: Option<f64>,
    pub trail: VecDeque<[f64; 3]>,
    pub plot_key: String,
    pub status: String,
}

impl Default for Simulation {
    fn default() -> Self {
        let model = sim::models::all_models()
            .into_iter()
            .next()
            .expect("at least one simulation model");
        let spec = SimulationSpec::new(model.as_ref(), 1);
        let state = spec.initial.clone();
        let mut recorder = Recorder::default();
        recorder.record(0.0, &model.observables(0.0, &state, &spec.params));
        Self {
            open: false,
            model,
            custom: sim::models::custom::CustomOde::default(),
            spec,
            state,
            time: 0.0,
            steps: 0,
            running: false,
            speed: 1.0,
            accumulator: 0.0,
            recorder,
            step_ms: 0.0,
            record_stride: 1,
            energy0: None,
            trail: VecDeque::new(),
            plot_key: "energy".into(),
            status: "Ready".into(),
        }
    }
}

impl Simulation {
    pub fn info(&self) -> ModelInfo {
        self.model.info()
    }

    pub fn apply_preset(&mut self, preset: &SimulationPreset) {
        self.set_model(preset.model_id);
        for (key, value) in preset.params {
            self.spec.params.set(key, *value);
        }
        self.spec.solver.dt = preset.dt;
        self.reset();
        self.status = format!("Loaded {}", preset.name);
    }

    pub fn set_model(&mut self, id: &str) {
        if id == "custom.ode" {
            self.model = Box::new(self.custom.clone());
            self.spec = SimulationSpec::new(self.model.as_ref(), self.spec.seed);
            self.spec.solver.dt = suggested_dt(id);
            self.record_stride = 1;
            self.reset();
            self.status = "Loaded Custom ODE system".into();
            return;
        }
        let Some(model) = sim::models::find_model(id) else {
            return;
        };
        self.model = model;
        self.spec = SimulationSpec::new(self.model.as_ref(), self.spec.seed);
        self.spec.solver.dt = suggested_dt(self.info().id);
        self.record_stride = suggested_record_stride(self.info().id);
        self.reset();
        self.status = format!("Loaded {}", self.info().name);
    }

    pub fn reset(&mut self) {
        self.spec.params.ensure_defaults(self.info().params);
        self.state = self.model.initial(&self.spec.params);
        self.spec.initial = self.state.clone();
        self.time = 0.0;
        self.steps = 0;
        self.accumulator = 0.0;
        self.trail.clear();
        self.recorder.clear();
        let obs = self.observables();
        self.energy0 = obs.energy;
        self.recorder.record(0.0, &obs);
        self.recorder.record_state(&self.state);
        self.plot_key = self
            .recorder
            .series_keys()
            .next()
            .cloned()
            .unwrap_or_default();
        self.push_trail();
        self.status = "Reset".into();
    }

    pub fn observables(&self) -> Observables {
        self.model.observables(self.time, &self.state, &self.spec.params)
    }

    pub fn frame(&self) -> Frame {
        self.model.render(self.time, &self.state, &self.spec.params)
    }

    pub fn step_once(&mut self) -> f64 {
        let started = std::time::Instant::now();
        let h = step(
            self.model.as_ref(),
            self.time,
            &mut self.state,
            &self.spec.params,
            &self.spec.solver,
        );
        self.time += h;
        self.steps += 1;
        if self.record_stride <= 1 || self.steps % self.record_stride == 0 {
            let mut obs = self.observables();
            let names = self.info().state_names;
            for (i, value) in self.state.iter().enumerate() {
                let name = names.get(i).copied().unwrap_or("state");
                if !obs.values.contains_key(name) {
                    obs.set(name, *value);
                }
            }
            self.recorder.record(self.time, &obs);
            self.recorder.record_state(&self.state);
            if !matches!(
                self.info().id.split('.').next(),
                Some("waves") | Some("thermo") | Some("fluids") | Some("quantum") | Some("statmech")
            ) {
                self.push_trail();
            }
        }
        self.step_ms = started.elapsed().as_secs_f64() * 1000.0;
        h
    }

    /// Advance by wall-clock time. Fixed-step solvers use an accumulator.
    pub fn advance(&mut self, real_dt: f64) {
        if !self.running {
            return;
        }
        let dt = self.spec.solver.dt.clamp(
            self.spec.solver.min_dt,
            self.spec.solver.max_dt,
        );
        self.accumulator += real_dt * self.speed;
        let mut guard = 0;
        while self.accumulator >= dt && guard < 2000 {
            let used = self.step_once();
            self.accumulator = (self.accumulator - used).max(0.0);
            guard += 1;
        }
        if guard >= 2000 {
            self.status = "Simulation is behind real time".into();
        }
    }

    fn push_trail(&mut self) {
        let frame = self.frame();
        let point = frame
            .points
            .last()
            .map(|p| p.p)
            .or_else(|| frame.lines.last().map(|l| l.b))
            .or_else(|| frame.circles.last().map(|c| c.center));
        if let Some(p) = point {
            self.trail.push_back(p);
            if self.trail.len() > TRAIL_CAP {
                self.trail.pop_front();
            }
        }
    }
}

fn suggested_record_stride(id: &str) -> u64 {
    if id.starts_with("quantum.")
        || id.starts_with("waves.")
        || id.starts_with("fluids.")
        || id.starts_with("thermo.")
        || id.starts_with("statmech.")
    {
        20
    } else {
        1
    }
}

fn suggested_dt(id: &str) -> f64 {
    if id.starts_with("quantum.") {
        0.00005
    } else if id.starts_with("waves.") || id.starts_with("fluids.") || id.starts_with("statmech.") {
        0.001
    } else if id.starts_with("thermo.") {
        0.002
    } else if id.starts_with("control.") {
        0.005
    } else {
        0.01
    }
}

pub fn window(ctx: &egui::Context, sim: &mut Simulation) {
    if !sim.open {
        return;
    }
    let mut open = sim.open;
    let screen = ctx.content_rect().size();
    let size = egui::vec2(
        (screen.x - 40.0).clamp(680.0, 1120.0),
        (screen.y - 40.0).clamp(520.0, 820.0),
    );
    egui::Window::new("Simulation workbench")
        .open(&mut open)
        .collapsible(false)
        .resizable(true)
        .default_size(size)
        .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
        .show(ctx, |ui| {
            top_bar(ui, sim);
            ui.separator();
            ui.horizontal_top(|ui| {
                ui.allocate_ui_with_layout(
                    egui::vec2(310.0, ui.available_height()),
                    egui::Layout::top_down(egui::Align::Min),
                    |ui| {
                        egui::ScrollArea::vertical()
                            .id_salt("sim_controls")
                            .show(ui, |ui| controls(ui, sim));
                    },
                );
                ui.separator();
                ui.vertical(|ui| {
                    canvas(ui, sim);
                    ui.separator();
                    plots(ui, sim);
                });
            });
        });
    sim.open = open;
    if !open {
        sim.running = false;
    }
}

fn top_bar(ui: &mut egui::Ui, sim: &mut Simulation) {
    ui.horizontal(|ui| {
        let run_label = if sim.running { "Pause" } else { "Run" };
        if ui.button(run_label).clicked() {
            sim.running = !sim.running;
        }
        if ui.button("Step").clicked() {
            sim.running = false;
            sim.step_once();
        }
        if ui.button("Reset").clicked() {
            sim.reset();
        }
        ui.separator();
        ui.label("speed");
        ui.add(egui::Slider::new(&mut sim.speed, 0.05..=8.0).logarithmic(true));
        ui.separator();
        ui.monospace(format!("t = {:.4}", sim.time));
        ui.monospace(format!("{} steps", sim.steps));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.weak(&sim.status);
        });
    });
}

fn controls(ui: &mut egui::Ui, sim: &mut Simulation) {
    let models = sim::models::all_models();
    let current = sim.info();
    ui.collapsing("Featured experiments", |ui| {
        for preset in sim::PRESETS {
            if ui.button(preset.name).clicked() {
                sim.apply_preset(preset);
            }
        }
    });
    let mut selected: Option<&'static str> = None;
    egui::CollapsingHeader::new(format!("Model library — {}", current.name))
        .default_open(true)
        .show(ui, |ui| {
            let mut categories: std::collections::BTreeMap<&'static str, Vec<ModelInfo>> =
                std::collections::BTreeMap::new();
            for model in &models {
                categories.entry(model.info().category).or_default().push(model.info());
            }
            for (category, infos) in categories {
                ui.add_space(3.0);
                ui.strong(category);
                for info in infos {
                    if ui
                        .selectable_label(info.id == current.id, format!("  {}", info.name))
                        .on_hover_text(info.description)
                        .clicked()
                    {
                        selected = Some(info.id);
                    }
                }
            }
        });
    if let Some(id) = selected {
        sim.set_model(id);
    }
    let current = sim.info();
    ui.weak(current.category);
    ui.label(current.description);

    ui.add_space(4.0);
    ui.strong("Parameters");
    let defs = current.params;
    for def in defs {
        let mut value = sim.spec.params.get_or(def.key, def.default);
        let response = ui.add(
            egui::Slider::new(&mut value, def.min..=def.max)
                .text(format!("{} ({})", def.label, def.unit))
                .step_by(def.step)
                .clamping(egui::SliderClamping::Never),
        );
        if response.changed() {
            sim.spec.params.set(def.key, def.clamp(value));
        }
    }

    if current.id == "custom.ode" {
        ui.add_space(4.0);
        ui.collapsing("Equations", |ui| {
            ui.weak("Six first-order ODEs. Use x y z w q r, time t, and parameters a…p.");
            for i in 0..6 {
                let mut text = sim.custom.exprs[i].clone();
                ui.horizontal(|ui| {
                    ui.monospace(format!("d{}/dt =", sim::models::custom::STATE_NAMES[i]));
                    if ui
                        .add(egui::TextEdit::singleline(&mut text).desired_width(210.0))
                        .changed()
                    {
                        sim.custom.set_expr(i, text);
                        sim.model = Box::new(sim.custom.clone());
                        sim.reset();
                    }
                });
            }
            if let Some(err) = &sim.custom.error {
                ui.colored_label(Color32::from_rgb(180, 50, 45), err);
            }
            if ui.button("Recompile").clicked() {
                sim.custom.recompile();
                sim.model = Box::new(sim.custom.clone());
                sim.reset();
            }
        });
    }

    ui.add_space(4.0);
    ui.collapsing("Solver", |ui| {
        let mut kind = sim.spec.solver.kind;
        egui::ComboBox::from_id_salt("sim_solver")
            .selected_text(kind.label())
            .show_ui(ui, |ui| {
                for k in [SolverKind::Rk4, SolverKind::Euler, SolverKind::Rk45] {
                    ui.selectable_value(&mut kind, k, k.label());
                }
            });
        sim.spec.solver.kind = kind;
        ui.add(
            egui::DragValue::new(&mut sim.spec.solver.dt)
                .speed(0.001)
                .range(0.000001..=0.25)
                .prefix("dt "),
        );
        ui.add(
            egui::DragValue::new(&mut sim.spec.solver.tolerance)
                .speed(1e-7)
                .range(1e-12..=1e-2)
                .prefix("tol "),
        );
    });

    ui.collapsing("Initial state", |ui| {
        let names = current.state_names;
        let mut init = sim.state.clone();
        for (i, value) in init.iter_mut().enumerate() {
            let label = names.get(i).copied().unwrap_or("state");
            ui.horizontal(|ui| {
                ui.label(label);
                ui.add(egui::DragValue::new(value).speed(0.01));
            });
        }
        if ui.button("Apply initial state").clicked() {
            sim.state = init.clone();
            sim.spec.initial = init;
            sim.time = 0.0;
            sim.accumulator = 0.0;
            sim.recorder.clear();
            sim.trail.clear();
            let obs = sim.observables();
            sim.energy0 = obs.energy;
            sim.recorder.record(0.0, &obs);
            sim.recorder.record_state(&sim.state);
            sim.push_trail();
            sim.status = "Initial state applied".into();
        }
    });

    ui.collapsing("Diagnostics", |ui| {
        let obs = sim.observables();
        ui.monospace(format!("t = {:.6}", sim.time));
        ui.monospace(format!("steps = {}", sim.steps));
        ui.monospace(format!("step = {:.3} ms", sim.step_ms));
        if let Some(e) = obs.energy {
            ui.monospace(format!("energy = {:.8}", e));
            if let Some(e0) = sim.energy0 {
                ui.monospace(format!("Δenergy = {:+.3e}", e - e0));
            }
        }
        if let Some(p) = obs.momentum {
            ui.monospace(format!("p = ({:.4}, {:.4}, {:.4})", p[0], p[1], p[2]));
        }
        for (key, value) in &obs.values {
            ui.monospace(format!("{key} = {value:.6}"));
        }
    });

    if ui.button("Copy simulation spec").clicked() {
        if let Ok(json) = serde_json::to_string_pretty(&sim.spec) {
            ui.ctx().copy_text(json);
            sim.status = "Spec copied to clipboard".into();
        }
    }
}

fn canvas(ui: &mut egui::Ui, sim: &Simulation) {
    let (rect, _) = ui.allocate_exact_size(
        egui::vec2(ui.available_width(), (ui.available_height() - 220.0).max(240.0)),
        egui::Sense::hover(),
    );
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 0.0, Color32::from_rgb(252, 253, 253));

    let frame = sim.frame();
    let (mut min, mut max) = frame
        .bounds
        .unwrap_or(([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]));
    for p in &frame.points {
        for k in 0..2 {
            min[k] = min[k].min(p.p[k]);
            max[k] = max[k].max(p.p[k]);
        }
    }
    for c in &frame.circles {
        for k in 0..2 {
            min[k] = min[k].min(c.center[k] - c.radius);
            max[k] = max[k].max(c.center[k] + c.radius);
        }
    }
    if min[0] >= max[0] {
        min[0] = -1.0;
        max[0] = 1.0;
    }
    if min[1] >= max[1] {
        min[1] = -1.0;
        max[1] = 1.0;
    }
    let pad = 0.08 * (max[1] - min[1]).max(max[0] - min[0]).max(1e-6);
    min[0] -= pad;
    min[1] -= pad;
    max[0] += pad;
    max[1] += pad;
    let map = |p: [f64; 3]| -> Pos2 {
        let x = rect.left()
            + ((p[0] - min[0]) / (max[0] - min[0]).max(1e-12)) as f32 * rect.width();
        let y = rect.bottom()
            - ((p[1] - min[1]) / (max[1] - min[1]).max(1e-12)) as f32 * rect.height();
        Pos2::new(x, y)
    };

    // Axes.
    let origin = map([0.0, 0.0, 0.0]);
    painter.line_segment(
        [Pos2::new(rect.left(), origin.y), Pos2::new(rect.right(), origin.y)],
        Stroke::new(1.0, Color32::from_gray(210)),
    );
    painter.line_segment(
        [Pos2::new(origin.x, rect.top()), Pos2::new(origin.x, rect.bottom())],
        Stroke::new(1.0, Color32::from_gray(210)),
    );

    // Trail.
    if sim.trail.len() >= 2 {
        let pts: Vec<Pos2> = sim.trail.iter().map(|p| map(*p)).collect();
        painter.add(egui::Shape::line(
            pts,
            Stroke::new(1.2, Color32::from_rgb(80, 130, 190)),
        ));
    }

    for field in &frame.fields {
        draw_field(&painter, field, &map);
    }
    for line in &frame.lines {
        painter.line_segment(
            [map(line.a), map(line.b)],
            Stroke::new(line.width, color(line.color)),
        );
    }
    for arrow in &frame.arrows {
        let a = map(arrow.from);
        let b = map(arrow.to);
        painter.line_segment([a, b], Stroke::new(arrow.width, color(arrow.color)));
        let dir = b - a;
        let l = dir.length();
        if l > 4.0 {
            let u = dir / l;
            let n = egui::vec2(-u.y, u.x);
            let h = (l * 0.25).min(8.0);
            painter.line_segment(
                [b, b - u * h + n * h * 0.5],
                Stroke::new(arrow.width, color(arrow.color)),
            );
            painter.line_segment(
                [b, b - u * h - n * h * 0.5],
                Stroke::new(arrow.width, color(arrow.color)),
            );
        }
    }
    for circle in &frame.circles {
        let c = map(circle.center);
        let r = (circle.radius / (max[0] - min[0]).max(1e-12) * rect.width() as f64) as f32;
        if circle.filled {
            painter.circle_filled(c, r.max(1.0), color(circle.color));
        } else {
            painter.circle_stroke(c, r.max(1.0), Stroke::new(1.5, color(circle.color)));
        }
    }
    for point in &frame.points {
        painter.circle_filled(map(point.p), point.size, color(point.color));
    }
    for label in &frame.labels {
        painter.text(
            map(label.p) + egui::vec2(6.0, -6.0),
            egui::Align2::LEFT_BOTTOM,
            &label.text,
            FontId::proportional(12.0),
            color(label.color),
        );
    }
}

fn plots(ui: &mut egui::Ui, sim: &mut Simulation) {
    ui.horizontal(|ui| {
        ui.strong("Time series");
        let keys: Vec<String> = sim.recorder.series_keys().cloned().collect();
        egui::ComboBox::from_id_salt("sim_plot")
            .selected_text(if sim.plot_key.is_empty() {
                "—".to_string()
            } else {
                sim.plot_key.clone()
            })
            .show_ui(ui, |ui| {
                for key in keys {
                    ui.selectable_value(&mut sim.plot_key, key.clone(), key);
                }
            });
        ui.weak(format!("{} samples", sim.recorder.len()));
    });
    let height = 180.0;
    let (rect, _) = ui.allocate_exact_size(
        egui::vec2(ui.available_width(), height),
        egui::Sense::hover(),
    );
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 0.0, Color32::from_rgb(252, 253, 253));
    painter.rect_stroke(
        rect,
        0.0,
        Stroke::new(1.0, Color32::from_gray(220)),
        egui::StrokeKind::Inside,
    );
    if sim.recorder.series(&sim.plot_key).is_none() {
        if let Some(key) = sim.recorder.series_keys().next().cloned() {
            sim.plot_key = key;
        }
    }
    let Some(series) = sim.recorder.series(&sim.plot_key) else {
        painter.text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            "No data yet",
            FontId::proportional(14.0),
            Color32::GRAY,
        );
        return;
    };
    let times = sim.recorder.times();
    if series.len() < 2 || times.len() < 2 {
        return;
    }
    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    for v in series {
        if v.is_finite() {
            ymin = ymin.min(*v);
            ymax = ymax.max(*v);
        }
    }
    if !ymin.is_finite() || !ymax.is_finite() {
        return;
    }
    if (ymax - ymin).abs() < 1e-12 {
        ymin -= 1.0;
        ymax += 1.0;
    }
    let t0 = times.front().copied().unwrap_or(0.0);
    let t1 = times.back().copied().unwrap_or(1.0);
    let map = |t: f64, v: f64| -> Pos2 {
        let x = rect.left()
            + ((t - t0) / (t1 - t0).max(1e-12)) as f32 * rect.width();
        let y = rect.bottom()
            - ((v - ymin) / (ymax - ymin).max(1e-12)) as f32 * rect.height();
        Pos2::new(x, y)
    };
    let n = times.len().min(series.len());
    let stride = (n / 2400).max(1);
    let pts: Vec<Pos2> = times
        .iter()
        .zip(series.iter())
        .filter(|(_, v)| v.is_finite())
        .step_by(stride)
        .map(|(t, v)| map(*t, *v))
        .collect();
    if pts.len() >= 2 {
        painter.add(egui::Shape::line(
            pts,
            Stroke::new(1.4, Color32::from_rgb(60, 120, 180)),
        ));
    }
    painter.text(
        rect.left_top() + egui::vec2(6.0, 4.0),
        egui::Align2::LEFT_TOP,
        format!("{}  [{:.3e}, {:.3e}]", sim.plot_key, ymin, ymax),
        FontId::proportional(12.0),
        Color32::from_gray(90),
    );
}

fn draw_field(painter: &egui::Painter, field: &Field2D, map: &impl Fn([f64; 3]) -> Pos2) {
    if field.nx < 2 || field.ny < 2 || field.values.len() < field.nx * field.ny {
        return;
    }
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    for v in &field.values {
        if v.is_finite() {
            min = min.min(*v);
            max = max.max(*v);
        }
    }
    if !min.is_finite() || !max.is_finite() {
        return;
    }
    if (max - min).abs() < 1e-12 {
        max = min + 1.0;
    }
    let dx = (field.xmax - field.xmin) / (field.nx - 1) as f64;
    let dy = (field.ymax - field.ymin) / (field.ny - 1) as f64;
    for j in 0..field.ny - 1 {
        for i in 0..field.nx - 1 {
            let idx = j * field.nx + i;
            let v = field.values[idx];
            if !v.is_finite() {
                continue;
            }
            let t = ((v - min) / (max - min)) as f32;
            let x0 = field.xmin + i as f64 * dx;
            let y0 = field.ymin + j as f64 * dy;
            let a = map([x0, y0, 0.0]);
            let b = map([x0 + dx, y0 + dy, 0.0]);
            let rect = Rect::from_two_pos(a, b);
            painter.rect_filled(rect, 0.0, palette(field.palette, t));
        }
    }
}

fn palette(palette: Palette, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let mix = |a: [f32; 3], b: [f32; 3], u: f32| -> Color32 {
        Color32::from_rgb(
            ((a[0] + (b[0] - a[0]) * u) * 255.0) as u8,
            ((a[1] + (b[1] - a[1]) * u) * 255.0) as u8,
            ((a[2] + (b[2] - a[2]) * u) * 255.0) as u8,
        )
    };
    match palette {
        Palette::BlueWhiteRed => {
            if t < 0.5 {
                mix([0.10, 0.28, 0.75], [0.98, 0.98, 0.98], t * 2.0)
            } else {
                mix([0.98, 0.98, 0.98], [0.78, 0.12, 0.10], (t - 0.5) * 2.0)
            }
        }
        Palette::Heat => {
            if t < 0.5 {
                mix([0.03, 0.02, 0.10], [0.85, 0.18, 0.05], t * 2.0)
            } else {
                mix([0.85, 0.18, 0.05], [1.0, 0.95, 0.55], (t - 0.5) * 2.0)
            }
        }
        Palette::Viridis => {
            if t < 0.5 {
                mix([0.27, 0.00, 0.33], [0.13, 0.57, 0.55], t * 2.0)
            } else {
                mix([0.13, 0.57, 0.55], [0.99, 0.91, 0.14], (t - 0.5) * 2.0)
            }
        }
    }
}

fn color([r, g, b]: [u8; 3]) -> Color32 {
    Color32::from_rgb(r, g, b)
}
