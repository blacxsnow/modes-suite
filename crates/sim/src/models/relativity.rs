use crate::model::{Frame, Model, ModelInfo, Observables, ParamDef, Params};

/// Spacetime diagram with a light cone and a boosted observer worldline.
pub struct LightCone;

const LIGHT_PARAMS: &[ParamDef] = &[
    ParamDef::new("beta", "velocity β", 0.5, 0.0, 0.95, 0.01, "c"),
    ParamDef::new("grid", "grid spacing", 0.25, 0.1, 1.0, 0.05, "ct"),
];

impl Model for LightCone {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "relativity.light_cone",
            name: "Light cone and boost",
            category: "Relativity",
            description: "Minkowski light cone with the worldline of a boosted observer.",
            state_names: &["phase"],
            params: LIGHT_PARAMS,
        }
    }

    fn initial(&self, _p: &Params) -> Vec<f64> {
        vec![0.0]
    }

    fn derivative(&self, _t: f64, _y: &[f64], _p: &Params, dy: &mut [f64]) {
        dy.fill(0.0);
    }

    fn observables(&self, _t: f64, _y: &[f64], p: &Params) -> Observables {
        let beta = p.get_or("beta", 0.5);
        let gamma = 1.0 / (1.0 - beta * beta).sqrt();
        let mut obs = Observables::default();
        obs.set("beta", beta);
        obs.set("gamma", gamma);
        obs
    }

    fn render(&self, _t: f64, _y: &[f64], p: &Params) -> Frame {
        let beta = p.get_or("beta", 0.5).clamp(0.0, 0.95);
        let step = p.get_or("grid", 0.25).clamp(0.05, 1.0);
        let mut f = Frame::default();
        f.line([-1.1, 0.0, 0.0], [1.1, 0.0, 0.0], [150, 150, 155], 1.0);
        f.line([0.0, -1.1, 0.0], [0.0, 1.1, 0.0], [150, 150, 155], 1.0);
        // Light cone.
        f.line([0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [199, 68, 64], 2.0);
        f.line([0.0, 0.0, 0.0], [-1.0, 1.0, 0.0], [199, 68, 64], 2.0);
        f.line([0.0, 0.0, 0.0], [1.0, -1.0, 0.0], [199, 68, 64], 1.0);
        f.line([0.0, 0.0, 0.0], [-1.0, -1.0, 0.0], [199, 68, 64], 1.0);
        // Observer worldline: x = beta * ct.
        f.line(
            [-1.0 * beta, -1.0, 0.0],
            [1.0 * beta, 1.0, 0.0],
            [45, 112, 179],
            2.0,
        );
        // Spacetime grid.
        let mut v = -1.0;
        while v <= 1.0 + 1e-9 {
            f.line([-1.0, v, 0.0], [1.0, v, 0.0], [225, 228, 232], 0.7);
            f.line([v, -1.0, 0.0], [v, 1.0, 0.0], [225, 228, 232], 0.7);
            v += step;
        }
        f.label([0.9, 0.9, 0.0], "light", [199, 68, 64]);
        f.label([0.9 * beta, 0.9, 0.0], "observer", [45, 112, 179]);
        f.bounds = Some(([-1.1, -1.1, -1.0], [1.1, 1.1, 1.0]));
        f
    }
}
