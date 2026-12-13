use crate::model::{Field2D, Frame, Model, ModelInfo, Observables, Palette, ParamDef, Params};
use crate::solver::{SolverConfig, SolverKind, SolverState, StepError, StepReport};

const N: usize = 18;

fn idx(i: usize, j: usize, k: usize) -> usize {
    (k * N + j) * N + i
}

/// Three-dimensional heat diffusion, rendered as a mid-plane slice.
pub struct Heat3D;

const PARAMS: &[ParamDef] = &[
    ParamDef::new("alpha", "diffusivity", 0.08, 0.001, 1.0, 0.001, "m²/s"),
    ParamDef::new("width", "hot spot width", 0.22, 0.05, 0.6, 0.01, "m"),
];

impl Model for Heat3D {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "thermo.heat3d",
            name: "3D heat diffusion",
            category: "Thermodynamics",
            description: "Three-dimensional heat equation shown as a mid-plane slice.",
            state_names: &["temperature"],
            params: PARAMS,
        }
    }

    fn initial(&self, p: &Params) -> Vec<f64> {
        let width = p.get_or("width", 0.22).max(1e-3);
        let mut t = vec![0.0; N * N * N];
        for k in 0..N {
            let z = -1.0 + 2.0 * k as f64 / (N - 1) as f64;
            for j in 0..N {
                let y = -1.0 + 2.0 * j as f64 / (N - 1) as f64;
                for i in 0..N {
                    let x = -1.0 + 2.0 * i as f64 / (N - 1) as f64;
                    t[idx(i, j, k)] =
                        (-(x * x + y * y + z * z) / (width * width)).exp();
                }
            }
        }
        t
    }

    fn derivative(&self, _t: f64, y: &[f64], p: &Params, dy: &mut [f64]) {
        let alpha = p.get_or("alpha", 0.08);
        let dx = 2.0 / (N - 1) as f64;
        dy.fill(0.0);
        for k in 1..N - 1 {
            for j in 1..N - 1 {
                for i in 1..N - 1 {
                    let c = idx(i, j, k);
                    let lap = (y[idx(i - 1, j, k)]
                        + y[idx(i + 1, j, k)]
                        + y[idx(i, j - 1, k)]
                        + y[idx(i, j + 1, k)]
                        + y[idx(i, j, k - 1)]
                        + y[idx(i, j, k + 1)]
                        - 6.0 * y[c])
                        / (dx * dx);
                    dy[c] = alpha * lap;
                }
            }
        }
    }

    fn max_stable_dt(&self, p: &Params) -> Option<f64> {
        let alpha = p.get_or("alpha", 0.08);
        if alpha <= 0.0 {
            return None;
        }
        // Forward-Euler diffusion limit in 3D on a uniform grid:
        // dt <= dx^2 / (6 alpha). Use a 10% safety margin.
        let dx = 2.0 / (N - 1) as f64;
        Some(0.9 * dx * dx / (6.0 * alpha))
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
        let target = cfg.clamped_dt();
        let limit = self.max_stable_dt(p).unwrap_or(target);
        if !limit.is_finite() || limit <= 0.0 {
            return Err(StepError::NonFinite { h: target });
        }
        let substeps = ((target / limit).ceil() as usize).max(1).min(10_000);
        let h = target / substeps as f64;
        let sub_cfg = SolverConfig {
            kind: SolverKind::Rk4,
            dt: h,
            min_dt: h,
            max_dt: h,
            ..*cfg
        };
        let mut local = SolverState::default();
        for _ in 0..substeps {
            crate::solver::step(self, _t, y, p, &sub_cfg, &mut local)?;
        }
        if !y.iter().all(|v| v.is_finite()) {
            return Err(StepError::NonFinite { h: target });
        }
        Ok(StepReport::fixed(target))
    }

    fn observables(&self, _t: f64, y: &[f64], _p: &Params) -> Observables {
        let mean = y.iter().sum::<f64>() / y.len() as f64;
        let max = y.iter().copied().fold(0.0_f64, f64::max);
        let mut obs = Observables::default();
        obs.set("mean_temperature", mean);
        obs.set("max_temperature", max);
        obs
    }

    fn render(&self, _t: f64, y: &[f64], _p: &Params) -> Frame {
        let k = N / 2;
        let mut values = vec![0.0; N * N];
        for j in 0..N {
            for i in 0..N {
                values[j * N + i] = y[idx(i, j, k)];
            }
        }
        let mut f = Frame::default();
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

    fn run(dt: f64, t_end: f64) -> Vec<f64> {
        let m = Heat3D;
        let p = Params::new();
        let mut y = m.initial(&p);
        let cfg = SolverConfig {
            dt,
            ..Default::default()
        };
        let mut state = SolverState::default();
        let mut t = 0.0;
        while t < t_end - 1e-12 {
            let report = m.step(t, &mut y, &p, &cfg, &mut state).unwrap();
            t += report.h;
        }
        y
    }

    #[test]
    fn heat3d_is_finite() {
        let m = Heat3D;
        let p = Params::new();
        let y = m.initial(&p);
        assert!(y.iter().all(|v| v.is_finite()));
        assert!(m.observables(0.0, &y, &p).values["max_temperature"] > 0.0);
    }

    #[test]
    fn stability_limit_is_model_provided() {
        let m = Heat3D;
        let p = Params::new();
        let limit = m.max_stable_dt(&p).unwrap();
        // dx^2 / (6 alpha) for N=18, alpha=0.08, with a safety factor.
        let dx = 2.0 / 17.0;
        let expected = 0.9 * dx * dx / (6.0 * 0.08);
        assert!((limit - expected).abs() < 1e-12);
    }

    #[test]
    fn unstable_request_is_substepped_and_stays_bounded() {
        let m = Heat3D;
        let p = Params::new();
        let initial = m.initial(&p);
        let limit = m.max_stable_dt(&p).unwrap();
        // Deliberately request a step several times past the explicit limit.
        let y = run(limit * 4.0, 1.0);
        assert!(y.iter().all(|v| v.is_finite()));
        let peak = y.iter().copied().fold(0.0_f64, f64::max);
        let initial_peak = initial.iter().copied().fold(0.0_f64, f64::max);
        assert!(peak <= initial_peak + 1e-12);
        let mean = y.iter().sum::<f64>() / y.len() as f64;
        assert!(mean.is_finite() && mean >= 0.0);
    }

    #[test]
    fn large_step_matches_small_step_reference() {
        // The model subcycles internally, so a coarse request must agree with a
        // fine reference trajectory over the same physical time.
        let coarse = run(0.1, 0.5);
        let fine = run(0.002, 0.5);
        let diff = coarse
            .iter()
            .zip(&fine)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(diff < 1e-3, "coarse/fine mismatch {diff}");
    }
}
