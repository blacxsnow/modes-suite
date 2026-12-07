use crate::model::{Frame, Model, ModelInfo, Observables, ParamDef, Params};

/// Coupled lumped thermal expansion and mechanical oscillation.
pub struct Thermoelastic;

const PARAMS: &[ParamDef] = &[
    ParamDef::new("ambient", "ambient temperature", 1.0, -2.0, 5.0, 0.05, "K"),
    ParamDef::new("rate", "thermal rate", 1.0, 0.01, 5.0, 0.01, "1/s"),
    ParamDef::new("expansion", "thermal expansion", 0.25, 0.0, 2.0, 0.01, "m/K"),
    ParamDef::new("stiffness", "stiffness", 2.0, 0.1, 20.0, 0.1, "N/m"),
    ParamDef::new("damping", "damping", 0.3, 0.0, 5.0, 0.01, "N·s/m"),
    ParamDef::new("mass", "mass", 1.0, 0.1, 10.0, 0.1, "kg"),
];

impl Model for Thermoelastic {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "multiphysics.thermoelastic",
            name: "Thermoelastic oscillator",
            category: "Multiphysics",
            description: "Thermal expansion coupled to a damped mechanical oscillator.",
            state_names: &["temperature", "displacement", "velocity"],
            params: PARAMS,
        }
    }

    fn initial(&self, _p: &Params) -> Vec<f64> {
        vec![0.0, 0.0, 0.0]
    }

    fn derivative(&self, _t: f64, y: &[f64], p: &Params, dy: &mut [f64]) {
        let ambient = p.get_or("ambient", 1.0);
        let rate = p.get_or("rate", 1.0);
        let expansion = p.get_or("expansion", 0.25);
        let stiffness = p.get_or("stiffness", 2.0);
        let damping = p.get_or("damping", 0.3);
        let mass = p.get_or("mass", 1.0).max(1e-6);
        dy[0] = -rate * (y[0] - ambient);
        dy[1] = y[2];
        dy[2] = (expansion * (y[0] - ambient) - stiffness * y[1] - damping * y[2]) / mass;
    }

    fn observables(&self, _t: f64, y: &[f64], p: &Params) -> Observables {
        let stiffness = p.get_or("stiffness", 2.0);
        let mass = p.get_or("mass", 1.0);
        let mut obs = Observables::with_energy(
            0.5 * mass * y[2] * y[2] + 0.5 * stiffness * y[1] * y[1],
        );
        obs.set("temperature", y[0]);
        obs.set("displacement", y[1]);
        obs
    }

    fn render(&self, _t: f64, y: &[f64], _p: &Params) -> Frame {
        let mut f = Frame::default();
        f.line([-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [130, 130, 135], 1.0);
        f.line([0.0, 0.0, 0.0], [1.0 + y[1], 0.0, 0.0], [199, 68, 64], 2.5);
        f.circle([1.0 + y[1], 0.0, 0.0], 0.08, [45, 112, 179], true);
        f.label([0.0, 0.2, 0.0], format!("T = {:.2}", y[0]), [60, 60, 65]);
        f.bounds = Some(([-1.2, -0.8, -1.0], [2.0, 0.8, 1.0]));
        f
    }
}
