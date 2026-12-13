use crate::model::{Frame, Model, ModelInfo, Observables, ParamDef, Params};
use crate::solver::{SolverConfig, SolverState, StepError, StepReport};

/// Bouncing ball with a coefficient of restitution.
pub struct BouncingBall;

const PARAMS: &[ParamDef] = &[
    ParamDef::new("gravity", "gravity", 9.80665, 0.0, 30.0, 0.01, "m/s²"),
    ParamDef::new("restitution", "restitution", 0.8, 0.0, 1.0, 0.01, ""),
    ParamDef::new("height", "initial height", 1.0, 0.0, 10.0, 0.05, "m"),
];

impl Model for BouncingBall {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "mechanics.bouncing_ball",
            name: "Bouncing ball",
            category: "Classical mechanics",
            description: "Vertical ball with gravity and inelastic floor impact.",
            state_names: &["height", "velocity"],
            params: PARAMS,
        }
    }

    fn initial(&self, p: &Params) -> Vec<f64> {
        vec![p.get_or("height", 1.0), 0.0]
    }

    fn derivative(&self, _t: f64, _y: &[f64], p: &Params, dy: &mut [f64]) {
        dy[0] = _y[1];
        dy[1] = -p.get_or("gravity", 9.80665);
    }

    fn step(
        &self,
        t: f64,
        y: &mut [f64],
        p: &Params,
        cfg: &SolverConfig,
        state: &mut SolverState,
    ) -> Result<StepReport, StepError> {
        let report = crate::solver::step(self, t, y, p, cfg, state)?;
        if y[0] < 0.0 {
            y[0] = -y[0];
            y[1] = -y[1] * p.get_or("restitution", 0.8);
        }
        Ok(report)
    }

    fn observables(&self, _t: f64, y: &[f64], p: &Params) -> Observables {
        let g = p.get_or("gravity", 9.80665);
        let mut obs = Observables::with_energy(0.5 * y[1] * y[1] + g * y[0].max(0.0));
        obs.set("height", y[0]);
        obs.set("velocity", y[1]);
        obs
    }

    fn render(&self, _t: f64, y: &[f64], _p: &Params) -> Frame {
        let mut f = Frame::default();
        f.line([-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [120, 120, 125], 2.0);
        f.circle([0.0, y[0].max(0.0), 0.0], 0.06, [199, 68, 64], true);
        f.bounds = Some(([-1.1, -0.2, -1.0], [1.1, 2.0, 1.0]));
        f
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::{SolverConfig, SolverKind};
    #[test]
    fn ball_bounces_and_stays_above_floor() {
        let m = BouncingBall;
        let p = Params::new();
        let mut y = m.initial(&p);
        let cfg = SolverConfig { kind: SolverKind::Rk4, dt: 0.001, ..Default::default() };
        let mut t = 0.0;
        let mut state = SolverState::default();
        for _ in 0..5000 {
            t += m.step(t, &mut y, &p, &cfg, &mut state).unwrap().h;
        }
        assert!(y[0] >= -1e-9 && y[0].is_finite());
    }
}
