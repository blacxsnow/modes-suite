use crate::model::{Frame, Model, ModelInfo, Observables, ParamDef, Params};

/// Electron plasma oscillation in a fixed ion background.
pub struct PlasmaOscillation;

const PARAMS: &[ParamDef] = &[
    ParamDef::new("omega_p", "plasma frequency", 2.0, 0.1, 20.0, 0.1, "rad/s"),
    ParamDef::new("damping", "damping", 0.0, 0.0, 2.0, 0.01, "1/s"),
];

impl Model for PlasmaOscillation {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "plasma.oscillation",
            name: "Plasma oscillation",
            category: "Plasma physics",
            description: "Cold electron plasma oscillation about a fixed ion background.",
            state_names: &["displacement", "velocity"],
            params: PARAMS,
        }
    }

    fn initial(&self, _p: &Params) -> Vec<f64> {
        vec![0.1, 0.0]
    }

    fn derivative(&self, _t: f64, y: &[f64], p: &Params, dy: &mut [f64]) {
        let wp = p.get_or("omega_p", 2.0);
        let c = p.get_or("damping", 0.0);
        dy[0] = y[1];
        dy[1] = -wp * wp * y[0] - c * y[1];
    }

    fn observables(&self, _t: f64, y: &[f64], p: &Params) -> Observables {
        let wp = p.get_or("omega_p", 2.0);
        let mut obs = Observables::with_energy(0.5 * (y[1] * y[1] + wp * wp * y[0] * y[0]));
        obs.set("displacement", y[0]);
        obs
    }

    fn render(&self, _t: f64, y: &[f64], _p: &Params) -> Frame {
        let mut f = Frame::default();
        f.circle([y[0], y[1], 0.0], 0.04, [45, 112, 179], true);
        f.bounds = Some(([-0.5, -0.5, -1.0], [0.5, 0.5, 1.0]));
        f
    }
}
