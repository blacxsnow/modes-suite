//! Backend-independent simulation core.
//!
//! This crate owns numerical state, models, solvers, recording and diagnostics.
//! It deliberately has no dependency on wgpu, egui or the graph renderer.

pub mod analysis;
pub mod expr;
pub mod fem;
pub mod model;
pub mod pde;
pub mod models;
pub mod presets;
pub mod record;
pub mod rng;
pub mod solver;
pub mod spec;
pub mod units;
pub mod validation;

pub use model::{
    Arrow, Circle, Field2D, Frame, Label, Line, Model, ModelInfo, Observables, Palette, ParamDef,
    Params, Point,
};
pub use presets::{SimulationPreset, PRESETS};
pub use record::Recorder;
pub use rng::Rng;
pub use solver::{step, SolverConfig, SolverKind, SolverState, StepError, StepReport};
pub use spec::SimulationSpec;
