use crate::model::{Frame, Model, ModelInfo, Observables, ParamDef, Params};
use crate::rng::Rng;
use crate::solver::{SolverConfig, SolverState, StepError, StepReport};

pub const N: usize = 512;

pub struct NBodyGpuModel;

const PARAMS: &[ParamDef] = &[
    ParamDef::new("G", "G", 1.0, 0.0, 10.0, 0.01, ""),
    ParamDef::new("softening", "softening", 0.012, 0.001, 0.2, 0.001, "m"),
    ParamDef::new("radius", "initial radius", 1.1, 0.2, 3.0, 0.05, "m"),
];

impl Model for NBodyGpuModel {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "mechanics.nbody_gpu",
            name: "Large N-body cloud",
            category: "Celestial mechanics",
            description: "512-particle gravitational cloud with an optional GPU force kernel.",
            state_names: &["particles"],
            params: PARAMS,
        }
    }

    fn initial(&self, p: &Params) -> Vec<f64> {
        let mut rng = Rng::new(7);
        let radius = p.get_or("radius", 1.1);
        let mut y = vec![0.0; N * 4];
        for i in 0..N {
            let r = radius * rng.f64().sqrt();
            let a = rng.f64() * std::f64::consts::TAU;
            y[i * 4] = r * a.cos();
            y[i * 4 + 1] = r * a.sin();
            y[i * 4 + 2] = -0.15 * y[i * 4 + 1] + rng.normal() * 0.02;
            y[i * 4 + 3] = 0.15 * y[i * 4] + rng.normal() * 0.02;
        }
        y
    }

    fn derivative(&self, _t: f64, y: &[f64], p: &Params, dy: &mut [f64]) {
        let g = p.get_or("G", 1.0);
        let soft = p.get_or("softening", 0.012).powi(2);
        dy.fill(0.0);
        for i in 0..N {
            let (xi, yi) = (y[i * 4], y[i * 4 + 1]);
            dy[i * 4] = y[i * 4 + 2];
            dy[i * 4 + 1] = y[i * 4 + 3];
            let mut ax = 0.0;
            let mut ay = 0.0;
            for j in 0..N {
                if i == j {
                    continue;
                }
                let dx = y[j * 4] - xi;
                let dyy = y[j * 4 + 1] - yi;
                let r2 = dx * dx + dyy * dyy + soft;
                let inv = g / (r2 * r2.sqrt());
                ax += dx * inv;
                ay += dyy * inv;
            }
            dy[i * 4 + 2] = ax;
            dy[i * 4 + 3] = ay;
        }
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
        let dt = cfg.clamped_dt();
        let g = p.get_or("G", 1.0);
        let soft = p.get_or("softening", 0.012).powi(2);
        let old = y.to_vec();
        for i in 0..N {
            let (xi, yi) = (old[i * 4], old[i * 4 + 1]);
            let mut ax = 0.0;
            let mut ay = 0.0;
            for j in 0..N {
                if i == j {
                    continue;
                }
                let dx = old[j * 4] - xi;
                let dyy = old[j * 4 + 1] - yi;
                let r2 = dx * dx + dyy * dyy + soft;
                let inv = g / (r2 * r2.sqrt());
                ax += dx * inv;
                ay += dyy * inv;
            }
            let vx = old[i * 4 + 2] + ax * dt;
            let vy = old[i * 4 + 3] + ay * dt;
            y[i * 4 + 2] = vx;
            y[i * 4 + 3] = vy;
            y[i * 4] = xi + vx * dt;
            y[i * 4 + 1] = yi + vy * dt;
        }
        if !y.iter().all(|v| v.is_finite()) {
            return Err(StepError::NonFinite { h: dt });
        }
        Ok(StepReport::fixed(dt))
    }

    fn observables(&self, _t: f64, y: &[f64], p: &Params) -> Observables {
        let g = p.get_or("G", 1.0);
        let soft = p.get_or("softening", 0.012).powi(2);
        let mut kinetic = 0.0;
        let mut potential = 0.0;
        let mut px = 0.0;
        let mut py = 0.0;
        for i in 0..N {
            let vx = y[i * 4 + 2];
            let vy = y[i * 4 + 3];
            kinetic += 0.5 * (vx * vx + vy * vy);
            px += vx;
            py += vy;
            for j in (i + 1)..N {
                let dx = y[j * 4] - y[i * 4];
                let dyy = y[j * 4 + 1] - y[i * 4 + 1];
                potential -= g / (dx * dx + dyy * dyy + soft).sqrt();
            }
        }
        let mut obs = Observables::with_energy(kinetic + potential);
        obs.momentum = Some([px, py, 0.0]);
        obs.set("kinetic", kinetic);
        obs.set("potential", potential);
        obs
    }

    fn render(&self, _t: f64, y: &[f64], _p: &Params) -> Frame {
        let mut f = Frame::default();
        for i in 0..N {
            f.point([y[i * 4], y[i * 4 + 1], 0.0], [70, 140, 220], 1.4);
        }
        f.bounds = Some(([-1.4, -1.4, -1.0], [1.4, 1.4, 1.0]));
        f
    }
}
