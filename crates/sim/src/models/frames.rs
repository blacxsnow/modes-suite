use crate::model::{Frame, Model, ModelInfo, Observables, ParamDef, Params};

/// Small-angle Foucault pendulum in a rotating frame.
pub struct Foucault;

const PARAMS: &[ParamDef] = &[
    ParamDef::new("length", "length", 1.0, 0.1, 5.0, 0.05, "m"),
    ParamDef::new("gravity", "gravity", 9.80665, 0.0, 30.0, 0.01, "m/s²"),
    ParamDef::new("omega", "frame rotation Ω", 0.1, 0.0, 2.0, 0.005, "1/s"),
    ParamDef::new("damping", "damping", 0.02, 0.0, 1.0, 0.005, "1/s"),
];

impl Model for Foucault {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "mechanics.foucault",
            name: "Foucault pendulum",
            category: "Classical mechanics",
            description: "Small-angle pendulum in a rotating frame with Coriolis and centrifugal terms.",
            state_names: &["x", "y", "vx", "vy"],
            params: PARAMS,
        }
    }

    fn initial(&self, _p: &Params) -> Vec<f64> {
        vec![0.08, 0.0, 0.0, 0.0]
    }

    fn derivative(&self, _t: f64, y: &[f64], p: &Params, dy: &mut [f64]) {
        let l = p.get_or("length", 1.0).max(0.01);
        let g = p.get_or("gravity", 9.80665);
        let omega = p.get_or("omega", 0.1);
        let c = p.get_or("damping", 0.02);
        dy[0] = y[2];
        dy[1] = y[3];
        dy[2] = 2.0 * omega * y[3] + omega * omega * y[0] - (g / l) * y[0] - c * y[2];
        dy[3] = -2.0 * omega * y[2] + omega * omega * y[1] - (g / l) * y[1] - c * y[3];
    }

    fn observables(&self, _t: f64, y: &[f64], p: &Params) -> Observables {
        let g = p.get_or("gravity", 9.80665);
        let l = p.get_or("length", 1.0);
        let mut obs = Observables::with_energy(
            0.5 * (y[2] * y[2] + y[3] * y[3]) + 0.5 * (g / l) * (y[0] * y[0] + y[1] * y[1]),
        );
        obs.set("radius", (y[0] * y[0] + y[1] * y[1]).sqrt());
        obs
    }

    fn render(&self, _t: f64, y: &[f64], _p: &Params) -> Frame {
        let mut f = Frame::default();
        f.line([-0.1, 0.0, 0.0], [0.1, 0.0, 0.0], [170, 170, 175], 1.0);
        f.line([0.0, -0.1, 0.0], [0.0, 0.1, 0.0], [170, 170, 175], 1.0);
        f.circle([y[0], y[1], 0.0], 0.008, [199, 68, 64], true);
        f.line([0.0, 0.0, 0.0], [y[0], y[1], 0.0], [199, 68, 64], 1.0);
        f.bounds = Some(([-0.12, -0.12, -1.0], [0.12, 0.12, 1.0]));
        f
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::{step, SolverConfig, SolverKind};
    #[test]
    fn foucault_stays_finite() {
        let m = Foucault;
        let p = Params::new();
        let mut y = m.initial(&p);
        let cfg = SolverConfig { kind: SolverKind::Rk4, dt: 0.001, ..Default::default() };
        let mut t = 0.0;
        let mut state = crate::solver::SolverState::default();
        for _ in 0..5000 {
            t += step(&m, t, &mut y, &p, &cfg, &mut state).unwrap().h;
        }
        assert!(y.iter().all(|v| v.is_finite()));
    }
}
