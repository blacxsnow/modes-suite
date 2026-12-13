use crate::model::{Field2D, Frame, Model, ModelInfo, Observables, Palette, ParamDef, Params};
use crate::rng::Rng;
use crate::solver::{SolverConfig, SolverState, StepError, StepReport};
use std::sync::Mutex;

const N: usize = 32;

/// 2D Ising model with Metropolis updates.
pub struct Ising2D {
    rng: Mutex<Rng>,
}

impl Default for Ising2D {
    fn default() -> Self {
        Self {
            rng: Mutex::new(Rng::new(1234)),
        }
    }
}

const PARAMS: &[ParamDef] = &[
    ParamDef::new("temperature", "temperature", 2.2, 0.05, 6.0, 0.01, "J/kB"),
    ParamDef::new("J", "coupling J", 1.0, 0.0, 5.0, 0.05, "J"),
    ParamDef::new("field", "field h", 0.0, -2.0, 2.0, 0.01, "J"),
    ParamDef::new("sweeps", "sweeps/step", 1.0, 1.0, 10.0, 1.0, ""),
];

fn idx(i: usize, j: usize) -> usize {
    j * N + i
}

impl Ising2D {
    fn neighbor_sum(y: &[f64], i: usize, j: usize) -> f64 {
        let up = y[idx(i, (j + N - 1) % N)];
        let down = y[idx(i, (j + 1) % N)];
        let left = y[idx((i + N - 1) % N, j)];
        let right = y[idx((i + 1) % N, j)];
        up + down + left + right
    }

    fn energy(y: &[f64], j_couple: f64, field: f64) -> f64 {
        let mut e = 0.0;
        for j in 0..N {
            for i in 0..N {
                let s = y[idx(i, j)];
                let right = y[idx((i + 1) % N, j)];
                let down = y[idx(i, (j + 1) % N)];
                e -= j_couple * s * (right + down) + field * s;
            }
        }
        e
    }
}

impl Model for Ising2D {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "statmech.ising2d",
            name: "2D Ising model",
            category: "Statistical mechanics",
            description: "Metropolis Monte Carlo on a 32×32 periodic spin lattice.",
            state_names: &["spins"],
            params: PARAMS,
        }
    }

    fn initial(&self, _p: &Params) -> Vec<f64> {
        // Deterministic checkerboard so the first frame is structured.
        let mut y = vec![0.0; N * N];
        for j in 0..N {
            for i in 0..N {
                y[idx(i, j)] = if (i + j) % 2 == 0 { 1.0 } else { -1.0 };
            }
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
        let temp = p.get_or("temperature", 2.2).max(1e-6);
        let j_couple = p.get_or("J", 1.0);
        let field = p.get_or("field", 0.0);
        let sweeps = p.get_or("sweeps", 1.0).round().clamp(1.0, 10.0) as usize;
        let attempts = N * N * sweeps;
        let mut rng = match self.rng.lock() {
            Ok(r) => r,
            Err(poisoned) => poisoned.into_inner(),
        };
        for _ in 0..attempts {
            let i = (rng.next_u64() as usize) % N;
            let j = (rng.next_u64() as usize) % N;
            let k = idx(i, j);
            let s = y[k];
            let neighbors = Self::neighbor_sum(y, i, j);
            let delta = 2.0 * s * (j_couple * neighbors + field);
            if delta <= 0.0 || rng.f64() < (-delta / temp).exp() {
                y[k] = -s;
            }
        }
        let h = cfg.clamped_dt().min(0.05);
        if !y.iter().all(|v| v.is_finite()) {
            return Err(StepError::NonFinite { h });
        }
        Ok(StepReport::fixed(h))
    }

    fn observables(&self, _t: f64, y: &[f64], p: &Params) -> Observables {
        let j_couple = p.get_or("J", 1.0);
        let field = p.get_or("field", 0.0);
        let magnetization = y.iter().sum::<f64>() / y.len() as f64;
        let energy = Self::energy(y, j_couple, field);
        let mut obs = Observables::with_energy(energy);
        obs.set("magnetization", magnetization);
        obs.set("absolute_magnetization", magnetization.abs());
        obs
    }

    fn render(&self, _t: f64, y: &[f64], _p: &Params) -> Frame {
        let mut f = Frame::default();
        let values: Vec<f64> = y.iter().map(|s| 0.5 * (s + 1.0)).collect();
        f.field(Field2D {
            nx: N,
            ny: N,
            xmin: -1.0,
            xmax: 1.0,
            ymin: -1.0,
            ymax: 1.0,
            values,
            palette: Palette::Heat,
        });
        f.bounds = Some(([-1.02, -1.02, -1.0], [1.02, 1.02, 1.0]));
        f
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metropolis_updates_are_finite() {
        let m = Ising2D::default();
        let mut p = Params::new();
        p.set("temperature", 2.4);
        let mut y = m.initial(&p);
        let cfg = SolverConfig::default();
        for _ in 0..20 {
            m.step(0.0, &mut y, &p, &cfg, &mut SolverState::default())
                .unwrap();
        }
        assert!(y.iter().all(|v| *v == 1.0 || *v == -1.0));
        let obs = m.observables(0.0, &y, &p);
        assert!(obs.values["magnetization"].abs() <= 1.0);
    }
}
