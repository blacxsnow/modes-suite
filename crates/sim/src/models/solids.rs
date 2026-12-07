use crate::model::{Frame, Model, ModelInfo, Observables, ParamDef, Params};

/// Static cantilever deflection under a tip load.
pub struct Cantilever;

const CANTILEVER_PARAMS: &[ParamDef] = &[
    ParamDef::new("length", "length", 1.0, 0.2, 3.0, 0.05, "m"),
    ParamDef::new("load", "tip load", 1.0, 0.0, 10.0, 0.1, "N"),
    ParamDef::new("ei", "EI", 1.0, 0.05, 10.0, 0.05, "N·m²"),
];

impl Model for Cantilever {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "solids.cantilever",
            name: "Cantilever beam",
            category: "Solid mechanics",
            description: "Euler–Bernoulli cantilever deflection under a tip load.",
            state_names: &["phase"],
            params: CANTILEVER_PARAMS,
        }
    }

    fn initial(&self, _p: &Params) -> Vec<f64> {
        vec![0.0]
    }

    fn derivative(&self, _t: f64, _y: &[f64], _p: &Params, dy: &mut [f64]) {
        dy.fill(0.0);
    }

    fn observables(&self, _t: f64, _y: &[f64], p: &Params) -> Observables {
        let l = p.get_or("length", 1.0);
        let load = p.get_or("load", 1.0);
        let ei = p.get_or("ei", 1.0).max(1e-6);
        let mut obs = Observables::default();
        obs.set("tip_deflection", load * l.powi(3) / (3.0 * ei));
        obs.set("max_moment", load * l);
        obs
    }

    fn render(&self, _t: f64, _y: &[f64], p: &Params) -> Frame {
        let l = p.get_or("length", 1.0);
        let load = p.get_or("load", 1.0);
        let ei = p.get_or("ei", 1.0).max(1e-6);
        let mut f = Frame::default();
        f.line([-1.1, 0.0, 0.0], [1.1, 0.0, 0.0], [210, 210, 214], 1.0);
        let n = 80;
        let mut prev = [0.0, 0.0, 0.0];
        for i in 0..=n {
            let x = l * i as f64 / n as f64;
            let defl = -load * x * x * (3.0 * l - x) / (6.0 * ei);
            let p = [x, defl, 0.0];
            if i > 0 {
                f.line(prev, p, [199, 68, 64], 3.0);
            }
            prev = p;
        }
        f.line([0.0, 0.0, 0.0], [0.0, -0.25, 0.0], [90, 90, 95], 2.0);
        f.circle([l, -load * l.powi(3) / (3.0 * ei), 0.0], 0.035, [45, 112, 179], true);
        f.label([l, 0.12, 0.0], "tip", [45, 112, 179]);
        f.bounds = Some(([-0.1, -1.2, -1.0], [l + 0.2, 0.3, 1.0]));
        f
    }
}
