use crate::model::{Frame, Model, ModelInfo, Observables, ParamDef, Params};

/// Two-stage radioactive decay chain.
pub struct DecayChain;

const PARAMS: &[ParamDef] = &[
    ParamDef::new("half1", "parent half-life", 1.0, 0.01, 100.0, 0.01, "s"),
    ParamDef::new("half2", "daughter half-life", 3.0, 0.01, 100.0, 0.01, "s"),
    ParamDef::new("N0", "initial parent", 100.0, 1.0, 10000.0, 1.0, ""),
];

impl Model for DecayChain {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "nuclear.decay_chain",
            name: "Radioactive decay chain",
            category: "Nuclear physics",
            description: "Two-stage Bateman decay chain with half-lives.",
            state_names: &["parent", "daughter"],
            params: PARAMS,
        }
    }

    fn initial(&self, p: &Params) -> Vec<f64> {
        vec![p.get_or("N0", 100.0), 0.0]
    }

    fn derivative(&self, _t: f64, y: &[f64], p: &Params, dy: &mut [f64]) {
        let l1 = std::f64::consts::LN_2 / p.get_or("half1", 1.0).max(1e-6);
        let l2 = std::f64::consts::LN_2 / p.get_or("half2", 3.0).max(1e-6);
        dy[0] = -l1 * y[0];
        dy[1] = l1 * y[0] - l2 * y[1];
    }

    fn observables(&self, _t: f64, y: &[f64], _p: &Params) -> Observables {
        let mut obs = Observables::default();
        obs.set("parent", y[0]);
        obs.set("daughter", y[1]);
        obs.set("total", y[0] + y[1]);
        obs
    }

    fn render(&self, _t: f64, y: &[f64], _p: &Params) -> Frame {
        let mut f = Frame::default();
        f.circle([y[0], y[1], 0.0], 0.04, [199, 68, 64], true);
        f.bounds = Some(([0.0, 0.0, -1.0], [100.0, 100.0, 1.0]));
        f
    }
}
