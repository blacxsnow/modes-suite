use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Named scalar parameters shared by a simulation and its UI.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Params {
    pub values: BTreeMap<String, f64>,
}

impl Params {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get(&self, key: &str) -> Option<f64> {
        self.values.get(key).copied()
    }

    pub fn get_or(&self, key: &str, default: f64) -> f64 {
        self.values.get(key).copied().unwrap_or(default)
    }

    pub fn set(&mut self, key: &str, value: f64) {
        self.values.insert(key.to_string(), value);
    }

    pub fn ensure_defaults(&mut self, defs: &[ParamDef]) {
        for def in defs {
            self.values.entry(def.key.to_string()).or_insert(def.default);
        }
    }
}

/// A parameter definition used to build the workbench controls.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParamDef {
    pub key: &'static str,
    pub label: &'static str,
    pub default: f64,
    pub min: f64,
    pub max: f64,
    pub step: f64,
    pub unit: &'static str,
}

impl ParamDef {
    pub const fn new(
        key: &'static str,
        label: &'static str,
        default: f64,
        min: f64,
        max: f64,
        step: f64,
        unit: &'static str,
    ) -> Self {
        Self {
            key,
            label,
            default,
            min,
            max,
            step,
            unit,
        }
    }

    pub fn clamp(&self, value: f64) -> f64 {
        value.clamp(self.min, self.max)
    }
}

/// Static description of a simulation model.
#[derive(Clone, Copy, Debug)]
pub struct ModelInfo {
    pub id: &'static str,
    pub name: &'static str,
    pub category: &'static str,
    pub description: &'static str,
    pub state_names: &'static [&'static str],
    pub params: &'static [ParamDef],
}

#[derive(Clone, Debug, Default)]
pub struct Observables {
    pub energy: Option<f64>,
    pub momentum: Option<[f64; 3]>,
    pub values: BTreeMap<String, f64>,
}

impl Observables {
    pub fn with_energy(energy: f64) -> Self {
        Self {
            energy: Some(energy),
            ..Self::default()
        }
    }

    pub fn set(&mut self, key: impl Into<String>, value: f64) {
        self.values.insert(key.into(), value);
    }
}

/// Visual primitives produced by a model for one simulation frame.
#[derive(Clone, Debug)]
pub struct Point {
    pub p: [f64; 3],
    pub color: [u8; 3],
    pub size: f32,
}

#[derive(Clone, Debug)]
pub struct Line {
    pub a: [f64; 3],
    pub b: [f64; 3],
    pub color: [u8; 3],
    pub width: f32,
}

#[derive(Clone, Debug)]
pub struct Arrow {
    pub from: [f64; 3],
    pub to: [f64; 3],
    pub color: [u8; 3],
    pub width: f32,
}

#[derive(Clone, Debug)]
pub struct Circle {
    pub center: [f64; 3],
    pub radius: f64,
    pub color: [u8; 3],
    pub filled: bool,
}

#[derive(Clone, Debug)]
pub struct Label {
    pub p: [f64; 3],
    pub text: String,
    pub color: [u8; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Palette {
    BlueWhiteRed,
    Viridis,
    Heat,
}

#[derive(Clone, Debug)]
pub struct Field2D {
    pub nx: usize,
    pub ny: usize,
    pub xmin: f64,
    pub xmax: f64,
    pub ymin: f64,
    pub ymax: f64,
    pub values: Vec<f64>,
    pub palette: Palette,
}

#[derive(Clone, Debug, Default)]
pub struct Frame {
    pub points: Vec<Point>,
    pub lines: Vec<Line>,
    pub arrows: Vec<Arrow>,
    pub circles: Vec<Circle>,
    pub labels: Vec<Label>,
    pub fields: Vec<Field2D>,
    /// Optional view bounds (min, max) in simulation coordinates.
    pub bounds: Option<([f64; 3], [f64; 3])>,
}

impl Frame {
    pub fn point(&mut self, p: [f64; 3], color: [u8; 3], size: f32) {
        self.points.push(Point { p, color, size });
    }

    pub fn line(&mut self, a: [f64; 3], b: [f64; 3], color: [u8; 3], width: f32) {
        self.lines.push(Line { a, b, color, width });
    }

    pub fn arrow(&mut self, from: [f64; 3], to: [f64; 3], color: [u8; 3], width: f32) {
        self.arrows.push(Arrow { from, to, color, width });
    }

    pub fn circle(&mut self, center: [f64; 3], radius: f64, color: [u8; 3], filled: bool) {
        self.circles.push(Circle {
            center,
            radius,
            color,
            filled,
        });
    }

    pub fn label(&mut self, p: [f64; 3], text: impl Into<String>, color: [u8; 3]) {
        self.labels.push(Label {
            p,
            text: text.into(),
            color,
        });
    }

    pub fn field(&mut self, field: Field2D) {
        self.fields.push(field);
    }
}

/// A simulation model. State vectors are small and owned by the workbench.
pub trait Model: Send + Sync {
    fn info(&self) -> ModelInfo;

    fn initial(&self, params: &Params) -> Vec<f64>;

    fn derivative(&self, t: f64, y: &[f64], params: &Params, dy: &mut [f64]);

    /// If the state is `[positions..., velocities...]`, return the number of
    /// positions. Symplectic solvers use this split.
    fn second_order(&self) -> Option<usize> {
        None
    }

    /// State labels for this model. Dynamic models override this.
    fn state_labels(&self) -> Vec<String> {
        self.info().state_names.iter().map(|s| s.to_string()).collect()
    }

    /// Suggested solver for this model. Users can always override it.
    fn preferred_solver(&self) -> crate::solver::SolverKind {
        crate::solver::SolverKind::Rk4
    }

    /// Largest explicit timestep this model can take stably, if known.
    ///
    /// Models with a CFL/diffusion restriction should return it here so the UI
    /// and callers can avoid unstable configurations.
    fn max_stable_dt(&self, _params: &Params) -> Option<f64> {
        None
    }

    /// Advance one step. Models that need operator splitting or semi-Lagrangian
    /// updates can override this; the default is the configured ODE solver.
    ///
    /// Errors are explicit: a solver that cannot meet its tolerance or whose
    /// nonlinear solve fails must return `Err` rather than leave a silently
    /// invalid state behind.
    fn step(
        &self,
        t: f64,
        y: &mut [f64],
        params: &Params,
        cfg: &crate::solver::SolverConfig,
        state: &mut crate::solver::SolverState,
    ) -> Result<crate::solver::StepReport, crate::solver::StepError> {
        crate::solver::step(self, t, y, params, cfg, state)
    }

    fn observables(&self, _t: f64, y: &[f64], params: &Params) -> Observables {
        let _ = (y, params);
        Observables::default()
    }

    fn render(&self, _t: f64, _y: &[f64], _params: &Params) -> Frame {
        Frame::default()
    }

    /// Optional state labels for the initial-condition editor.
    fn state_names(&self) -> &'static [&'static str] {
        self.info().state_names
    }
}
