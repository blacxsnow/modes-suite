use crate::model::{Frame, Model, ModelInfo, Observables, ParamDef, Params};

pub struct Lorenz;

const LORENZ_PARAMS: &[ParamDef] = &[
    ParamDef::new("sigma", "σ", 10.0, 0.1, 30.0, 0.1, ""),
    ParamDef::new("rho", "ρ", 28.0, 0.1, 60.0, 0.1, ""),
    ParamDef::new("beta", "β", 8.0 / 3.0, 0.1, 10.0, 0.01, ""),
];

impl Model for Lorenz {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "chaos.lorenz",
            name: "Lorenz attractor",
            category: "Mathematical modelling",
            description: "The Lorenz system: a classic three-dimensional chaotic flow.",
            state_names: &["x", "y", "z"],
            params: LORENZ_PARAMS,
        }
    }

    fn initial(&self, _p: &Params) -> Vec<f64> {
        vec![0.1, 0.0, 0.0]
    }

    fn derivative(&self, _t: f64, y: &[f64], p: &Params, dy: &mut [f64]) {
        let sigma = p.get_or("sigma", 10.0);
        let rho = p.get_or("rho", 28.0);
        let beta = p.get_or("beta", 8.0 / 3.0);
        dy[0] = sigma * (y[1] - y[0]);
        dy[1] = y[0] * (rho - y[2]) - y[1];
        dy[2] = y[0] * y[1] - beta * y[2];
    }

    fn observables(&self, _t: f64, y: &[f64], _p: &Params) -> Observables {
        let mut obs = Observables::default();
        obs.set("x", y[0]);
        obs.set("y", y[1]);
        obs.set("z", y[2]);
        obs
    }

    fn render(&self, _t: f64, y: &[f64], _p: &Params) -> Frame {
        let mut f = Frame::default();
        f.circle([y[0], y[1], y[2]], 0.15, [199, 68, 64], true);
        f.bounds = Some(([-25.0, -30.0, 0.0], [25.0, 30.0, 50.0]));
        f
    }
}
