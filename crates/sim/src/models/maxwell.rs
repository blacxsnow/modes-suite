use crate::model::{Frame, Model, ModelInfo, Observables, ParamDef, Params};
use crate::solver::{SolverConfig, SolverState, StepError, StepReport};

const N: usize = 240;

/// One-dimensional FDTD Maxwell solver (Ez / Hy polarization).
pub struct Maxwell1D;

const MAXWELL_PARAMS: &[ParamDef] = &[
    ParamDef::new("courant", "Courant", 0.7, 0.05, 0.95, 0.01, ""),
    ParamDef::new("width", "pulse width", 0.08, 0.02, 0.3, 0.005, "m"),
    ParamDef::new("damping", "damping", 0.0, 0.0, 0.1, 0.001, "1/s"),
];

impl Model for Maxwell1D {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "em.maxwell1d",
            name: "Maxwell 1D",
            category: "Electromagnetism",
            description: "FDTD update of a 1D electromagnetic pulse (Ez, Hy).",
            state_names: &["Ez", "Hy"],
            params: MAXWELL_PARAMS,
        }
    }

    fn initial(&self, p: &Params) -> Vec<f64> {
        let width = p.get_or("width", 0.08).max(1e-3);
        let mut y = vec![0.0; N * 2];
        for i in 0..N {
            let x = -1.0 + 2.0 * i as f64 / (N - 1) as f64;
            y[i] = (-((x + 0.25) / width).powi(2)).exp();
        }
        y
    }

    fn derivative(&self, _t: f64, _y: &[f64], _p: &Params, dy: &mut [f64]) {
        dy.fill(0.0);
    }

    fn step(
        &self,
        _t: f64,
        y: &mut [f64],
        p: &Params,
        cfg: &SolverConfig,
        _state: &mut SolverState,
    ) -> Result<StepReport, StepError> {
        cfg.validate()?;
        if !y.iter().all(|v| v.is_finite()) {
            return Err(StepError::NonFinite {
                h: cfg.clamped_dt(),
            });
        }
        let dx = 2.0 / (N - 1) as f64;
        let courant = p.get_or("courant", 0.7).clamp(0.02, 0.95);
        let dt = (courant * dx).min(cfg.clamped_dt());
        let damping = p.get_or("damping", 0.0);
        let e_old: Vec<f64> = y[..N].to_vec();
        let h_old: Vec<f64> = y[N..].to_vec();
        for i in 0..N - 1 {
            y[N + i] = h_old[i] + (dt / dx) * (e_old[i + 1] - e_old[i]);
        }
        for i in 1..N {
            y[i] = e_old[i] + (dt / dx) * (y[N + i] - y[N + i - 1]) - damping * dt * e_old[i];
        }
        y[0] = 0.0;
        y[N - 1] = 0.0;
        if !y.iter().all(|v| v.is_finite()) {
            return Err(StepError::NonFinite { h: dt });
        }
        Ok(StepReport::fixed(dt))
    }

    fn observables(&self, _t: f64, y: &[f64], _p: &Params) -> Observables {
        let dx = 2.0 / (N - 1) as f64;
        let mut energy = 0.0;
        let mut emax = 0.0_f64;
        for i in 0..N {
            let e = y[i];
            let h = y[N + i];
            energy += 0.5 * (e * e + h * h) * dx;
            emax = emax.max(e.abs());
        }
        let mut obs = Observables::with_energy(energy);
        obs.set("max_E", emax);
        obs
    }

    fn render(&self, _t: f64, y: &[f64], _p: &Params) -> Frame {
        let mut f = Frame::default();
        for i in 0..N - 1 {
            let x0 = -1.0 + 2.0 * i as f64 / (N - 1) as f64;
            let x1 = -1.0 + 2.0 * (i + 1) as f64 / (N - 1) as f64;
            f.line([x0, y[i] * 3.0, 0.0], [x1, y[i + 1] * 3.0, 0.0], [199, 68, 64], 1.6);
            f.line(
                [x0, y[N + i] * 3.0, 0.0],
                [x1, y[N + i + 1] * 3.0, 0.0],
                [45, 112, 179],
                1.2,
            );
        }
        f.bounds = Some(([-1.05, -1.2, -1.0], [1.05, 1.2, 1.0]));
        f
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maxwell_pulse_stays_finite() {
        let model = Maxwell1D;
        let p = Params::new();
        let mut y = model.initial(&p);
        let cfg = SolverConfig {
            dt: 0.005,
            ..Default::default()
        };
        let mut t = 0.0;
        let mut state = SolverState::default();
        for _ in 0..200 {
            t += model.step(t, &mut y, &p, &cfg, &mut state).unwrap().h;
        }
        assert!(y.iter().all(|v| v.is_finite()));
        assert!(model.observables(t, &y, &p).values["max_E"] > 0.0);
    }
}
