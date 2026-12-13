use crate::model::{Frame, Model, ModelInfo, Observables, ParamDef, Params};

/// Torque-free asymmetric rigid body in body-frame angular velocity.
pub struct RigidBody;

const PARAMS: &[ParamDef] = &[
    ParamDef::new("I1", "I₁", 1.0, 0.1, 10.0, 0.05, "kg·m²"),
    ParamDef::new("I2", "I₂", 2.0, 0.1, 10.0, 0.05, "kg·m²"),
    ParamDef::new("I3", "I₃", 3.0, 0.1, 10.0, 0.05, "kg·m²"),
];

impl Model for RigidBody {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "mechanics.rigid_body",
            name: "Free rigid body",
            category: "Classical mechanics",
            description: "Euler equations for torque-free asymmetric rigid-body rotation.",
            state_names: &["ω₁", "ω₂", "ω₃"],
            params: PARAMS,
        }
    }

    fn initial(&self, _p: &Params) -> Vec<f64> {
        vec![1.0, 0.7, 0.2]
    }

    fn derivative(&self, _t: f64, y: &[f64], p: &Params, dy: &mut [f64]) {
        let i1 = p.get_or("I1", 1.0).max(1e-6);
        let i2 = p.get_or("I2", 2.0).max(1e-6);
        let i3 = p.get_or("I3", 3.0).max(1e-6);
        dy[0] = (i2 - i3) / i1 * y[1] * y[2];
        dy[1] = (i3 - i1) / i2 * y[2] * y[0];
        dy[2] = (i1 - i2) / i3 * y[0] * y[1];
    }

    fn observables(&self, _t: f64, y: &[f64], p: &Params) -> Observables {
        let i1 = p.get_or("I1", 1.0);
        let i2 = p.get_or("I2", 2.0);
        let i3 = p.get_or("I3", 3.0);
        let mut obs = Observables::with_energy(
            0.5 * (i1 * y[0] * y[0] + i2 * y[1] * y[1] + i3 * y[2] * y[2]),
        );
        obs.set("omega1", y[0]);
        obs.set("omega2", y[1]);
        obs.set("omega3", y[2]);
        obs
    }

    fn render(&self, _t: f64, y: &[f64], _p: &Params) -> Frame {
        let mut f = Frame::default();
        f.circle([y[0], y[1], y[2]], 0.04, [199, 68, 64], true);
        f.bounds = Some(([-2.5, -2.5, -2.5], [2.5, 2.5, 2.5]));
        f
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::{step, SolverConfig, SolverKind};

    #[test]
    fn energy_is_bounded() {
        let m = RigidBody;
        let p = Params::new();
        let mut y = m.initial(&p);
        let e0 = m.observables(0.0, &y, &p).energy.unwrap();
        let cfg = SolverConfig {
            kind: SolverKind::Rk4,
            dt: 0.001,
            ..Default::default()
        };
        let mut t = 0.0;
        for _ in 0..5000 {
            t += step(&m, t, &mut y, &p, &cfg, &mut Default::default())
                .unwrap()
                .h;
        }
        let e1 = m.observables(t, &y, &p).energy.unwrap();
        assert!((e1 - e0).abs() < 1e-3, "energy drift {}", (e1 - e0).abs());
    }
}
