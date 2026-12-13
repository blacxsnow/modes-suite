use crate::model::{Frame, Model, ModelInfo, Observables, ParamDef, Params};

/// Hamiltonian Duffing oscillator: H = p²/2m + kq²/2 + λq⁴/4.
pub struct Duffing;

const PARAMS: &[ParamDef] = &[
    ParamDef::new("mass", "mass", 1.0, 0.1, 10.0, 0.1, "kg"),
    ParamDef::new("k", "linear k", 2.0, -5.0, 20.0, 0.1, "N/m"),
    ParamDef::new("lambda", "nonlinear λ", 1.0, 0.0, 10.0, 0.05, "N/m³"),
];

impl Model for Duffing {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "mechanics.duffing",
            name: "Hamiltonian Duffing",
            category: "Classical mechanics",
            description: "Canonical q–p system with linear and nonlinear stiffness.",
            state_names: &["q", "p"],
            params: PARAMS,
        }
    }

    fn initial(&self, _p: &Params) -> Vec<f64> {
        vec![1.0, 0.0]
    }

    fn derivative(&self, _t: f64, y: &[f64], p: &Params, dy: &mut [f64]) {
        let m = p.get_or("mass", 1.0).max(1e-6);
        let k = p.get_or("k", 2.0);
        let lambda = p.get_or("lambda", 1.0);
        dy[0] = y[1] / m;
        dy[1] = -k * y[0] - lambda * y[0].powi(3);
    }

    fn second_order(&self) -> Option<usize> {
        // q and p are not a velocity split; canonical integration uses RK4 here.
        None
    }

    fn observables(&self, _t: f64, y: &[f64], p: &Params) -> Observables {
        let m = p.get_or("mass", 1.0);
        let k = p.get_or("k", 2.0);
        let lambda = p.get_or("lambda", 1.0);
        Observables::with_energy(
            y[1] * y[1] / (2.0 * m) + 0.5 * k * y[0] * y[0] + 0.25 * lambda * y[0].powi(4),
        )
    }

    fn render(&self, _t: f64, y: &[f64], _p: &Params) -> Frame {
        let mut f = Frame::default();
        f.line([-2.5, 0.0, 0.0], [2.5, 0.0, 0.0], [160, 160, 165], 1.0);
        f.line([0.0, -2.5, 0.0], [0.0, 2.5, 0.0], [160, 160, 165], 1.0);
        f.circle([y[0], y[1], 0.0], 0.04, [199, 68, 64], true);
        f.bounds = Some(([-2.5, -2.5, -1.0], [2.5, 2.5, 1.0]));
        f
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::{step, SolverConfig, SolverKind};
    #[test]
    fn energy_is_bounded() {
        let m = Duffing;
        let p = Params::new();
        let mut y = m.initial(&p);
        let e0 = m.observables(0.0, &y, &p).energy.unwrap();
        let cfg = SolverConfig { kind: SolverKind::Rk4, dt: 0.001, ..Default::default() };
        let mut t = 0.0;
        let mut state = crate::solver::SolverState::default();
        for _ in 0..5000 {
            t += step(&m, t, &mut y, &p, &cfg, &mut state).unwrap().h;
        }
        let e1 = m.observables(t, &y, &p).energy.unwrap();
        assert!((e1 - e0).abs() < 1e-3);
    }
}
