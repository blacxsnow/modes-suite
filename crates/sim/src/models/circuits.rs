use crate::model::{Frame, Model, ModelInfo, Observables, ParamDef, Params};

/// Series RLC circuit driven by a DC step.
pub struct Rlc;

const RLC_PARAMS: &[ParamDef] = &[
    ParamDef::new("R", "resistance", 2.0, 0.0, 100.0, 0.1, "Ω"),
    ParamDef::new("L", "inductance", 1.0, 0.01, 20.0, 0.01, "H"),
    ParamDef::new("C", "capacitance", 0.5, 0.001, 10.0, 0.001, "F"),
    ParamDef::new("V", "source voltage", 0.0, -20.0, 20.0, 0.1, "V"),
];

impl Model for Rlc {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "circuits.rlc",
            name: "Series RLC",
            category: "Electromagnetism",
            description: "Series RLC transient response with a DC source.",
            state_names: &["charge", "current"],
            params: RLC_PARAMS,
        }
    }

    fn initial(&self, _p: &Params) -> Vec<f64> {
        vec![0.0, 0.0]
    }

    fn derivative(&self, _t: f64, y: &[f64], p: &Params, dy: &mut [f64]) {
        let r = p.get_or("R", 2.0);
        let l = p.get_or("L", 1.0).max(1e-6);
        let c = p.get_or("C", 0.5).max(1e-6);
        let v = p.get_or("V", 0.0);
        dy[0] = y[1];
        dy[1] = (v - r * y[1] - y[0] / c) / l;
    }

    fn observables(&self, _t: f64, y: &[f64], p: &Params) -> Observables {
        let l = p.get_or("L", 1.0);
        let c = p.get_or("C", 0.5);
        let mut obs = Observables::with_energy(0.5 * l * y[1] * y[1] + 0.5 * y[0] * y[0] / c);
        obs.set("charge", y[0]);
        obs.set("current", y[1]);
        obs
    }

    fn render(&self, _t: f64, y: &[f64], _p: &Params) -> Frame {
        let mut f = Frame::default();
        f.line([-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [150, 150, 155], 1.0);
        f.line([0.0, -1.0, 0.0], [0.0, 1.0, 0.0], [150, 150, 155], 1.0);
        f.circle([y[0], y[1], 0.0], 0.05, [45, 112, 179], true);
        f.label([y[0], y[1], 0.0], "state", [60, 60, 65]);
        f.bounds = Some(([-2.0, -2.0, -1.0], [2.0, 2.0, 1.0]));
        f
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::{step, SolverConfig, SolverKind};

    #[test]
    fn rlc_response_is_finite() {
        let model = Rlc;
        let mut p = Params::new();
        p.set("V", 1.0);
        p.set("R", 0.2);
        let mut y = model.initial(&p);
        let cfg = SolverConfig {
            kind: SolverKind::Rk4,
            dt: 0.001,
            ..Default::default()
        };
        let mut t = 0.0;
        for _ in 0..2000 {
            t += step(&model, t, &mut y, &p, &cfg, &mut Default::default())
                .unwrap()
                .h;
        }
        assert!(y.iter().all(|v| v.is_finite()));
        assert!(model.observables(t, &y, &p).energy.is_some());
    }
}
