use crate::model::{Frame, Model, ModelInfo, Observables, ParamDef, Params};

/// Relativistic charged particle in constant electric fields (c = 1).
pub struct RelativisticParticle;

const PARAMS: &[ParamDef] = &[
    ParamDef::new("mass", "mass", 1.0, 0.1, 10.0, 0.1, "kg"),
    ParamDef::new("charge", "charge", 1.0, -5.0, 5.0, 0.1, "C"),
    ParamDef::new("Ex", "Eₓ", 0.5, -5.0, 5.0, 0.05, "V/m"),
    ParamDef::new("Ey", "E_y", 0.0, -5.0, 5.0, 0.05, "V/m"),
];

impl Model for RelativisticParticle {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "relativity.particle",
            name: "Relativistic particle",
            category: "Relativity",
            description: "Relativistic momentum update in constant electric fields (c = 1).",
            state_names: &["x", "y", "px", "py"],
            params: PARAMS,
        }
    }

    fn initial(&self, _p: &Params) -> Vec<f64> {
        vec![0.0, 0.0, 0.2, 0.1]
    }

    fn derivative(&self, _t: f64, y: &[f64], p: &Params, dy: &mut [f64]) {
        let m = p.get_or("mass", 1.0).max(1e-6);
        let q = p.get_or("charge", 1.0);
        let ex = p.get_or("Ex", 0.5);
        let ey = p.get_or("Ey", 0.0);
        let p2 = y[2] * y[2] + y[3] * y[3];
        let gamma = (1.0 + p2 / (m * m)).sqrt();
        dy[0] = y[2] / (m * gamma);
        dy[1] = y[3] / (m * gamma);
        dy[2] = q * ex;
        dy[3] = q * ey;
    }

    fn observables(&self, _t: f64, y: &[f64], p: &Params) -> Observables {
        let m = p.get_or("mass", 1.0);
        let e = (m * m + y[2] * y[2] + y[3] * y[3]).sqrt();
        let mut obs = Observables::default();
        obs.set("energy", e);
        obs.set("gamma", e / m.max(1e-9));
        obs.set("speed", (y[2] * y[2] + y[3] * y[3]).sqrt() / e.max(1e-9));
        obs
    }

    fn render(&self, _t: f64, y: &[f64], _p: &Params) -> Frame {
        let mut f = Frame::default();
        f.circle([y[0], y[1], 0.0], 0.03, [45, 112, 179], true);
        f.arrow(
            [y[0], y[1], 0.0],
            [y[0] + y[2] * 0.1, y[1] + y[3] * 0.1, 0.0],
            [199, 68, 64],
            1.2,
        );
        f.bounds = Some(([-2.0, -2.0, -1.0], [4.0, 4.0, 1.0]));
        f
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::{step, SolverConfig, SolverKind};
    #[test]
    fn speed_stays_below_light() {
        let m = RelativisticParticle;
        let p = Params::new();
        let mut y = m.initial(&p);
        let cfg = SolverConfig { kind: SolverKind::Rk4, dt: 0.001, ..Default::default() };
        let mut t = 0.0;
        let mut state = crate::solver::SolverState::default();
        for _ in 0..2000 {
            t += step(&m, t, &mut y, &p, &cfg, &mut state).unwrap().h;
        }
        let s = m.observables(t, &y, &p).values["speed"];
        assert!(s < 1.0 && s.is_finite(), "speed {s}");
    }
}
