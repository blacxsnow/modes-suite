use crate::model::{Field2D, Frame, Model, ModelInfo, Observables, Palette, ParamDef, Params};
use crate::solver::{SolverConfig, SolverState, StepError, StepReport};

const N: usize = 40;

fn idx(i: usize, j: usize) -> usize {
    j * N + i
}

fn sample(values: &[f64], x: f64, y: f64) -> f64 {
    // x/y in world [-1, 1] -> grid coordinates.
    let gx = (x + 1.0) * 0.5 * (N - 1) as f64;
    let gy = (y + 1.0) * 0.5 * (N - 1) as f64;
    let x0 = gx.floor().clamp(0.0, (N - 1) as f64) as usize;
    let y0 = gy.floor().clamp(0.0, (N - 1) as f64) as usize;
    let x1 = (x0 + 1).min(N - 1);
    let y1 = (y0 + 1).min(N - 1);
    let tx = (gx - x0 as f64).clamp(0.0, 1.0);
    let ty = (gy - y0 as f64).clamp(0.0, 1.0);
    let a = values[idx(x0, y0)];
    let b = values[idx(x1, y0)];
    let c = values[idx(x0, y1)];
    let d = values[idx(x1, y1)];
    (a * (1.0 - tx) + b * tx) * (1.0 - ty) + (c * (1.0 - tx) + d * tx) * ty
}

/// Largest compact (forward-difference) divergence over the interior.
///
/// The same stencil is used by the projection, so the reported divergence is
/// exactly the residual the pressure solve drives to zero.
fn max_divergence(vx: &[f64], vy: &[f64], dx: f64) -> f64 {
    let mut worst = 0.0_f64;
    for j in 1..N - 1 {
        for i in 1..N - 1 {
            let k = idx(i, j);
            let d = (vx[k + 1] - vx[k] + vy[k + N] - vy[k]) / dx;
            worst = worst.max(d.abs());
        }
    }
    worst
}

/// Project `(vx, vy)` onto an approximately divergence-free field.
///
/// Solves the pressure Poisson equation `∇²p = ∇·u` with homogeneous Neumann
/// pressure on the box boundary, using SOR until the residual is below
/// tolerance. Returns the sweep count and final residual.
///
/// The forward-difference divergence and backward-difference gradient are
/// discrete adjoints, so the composed operator is the compact five-point
/// Laplacian that the SOR loop inverts. That is what makes the post-projection
/// divergence small rather than just bounded.
///
/// The caller clamps wall velocities to no-slip before projection, so the
/// projection sees consistent zero wall velocities.
fn project(vx: &mut [f64], vy: &mut [f64], dx: f64) -> (u32, f64) {
    let n2 = N * N;
    let mut div = vec![0.0; n2];
    let mut scale = 0.0_f64;
    let mut sum = 0.0_f64;
    let mut count = 0usize;
    for j in 1..N - 1 {
        for i in 1..N - 1 {
            let k = idx(i, j);
            let d = (vx[k + 1] - vx[k] + vy[k + N] - vy[k]) / dx;
            div[k] = d;
            scale = scale.max(d.abs());
            sum += d;
            count += 1;
        }
    }
    // The Neumann pressure system has a constant nullspace, so only the
    // zero-mean part of the divergence is reachable by a pressure gradient.
    // Removing the mean keeps the Poisson solve compatible; the remaining
    // (constant) divergence is the net boundary flux and is reported by the
    // divergence observable.
    let mean = if count == 0 { 0.0 } else { sum / count as f64 };
    if mean != 0.0 {
        for j in 1..N - 1 {
            for i in 1..N - 1 {
                div[idx(i, j)] -= mean;
            }
        }
    }
    let tolerance = 1e-9 * scale.max(1e-6);
    let omega = 1.8_f64;
    let mut pressure = vec![0.0; n2];
    let mut residual = f64::INFINITY;
    let mut sweeps = 0u32;
    const MAX_SWEEPS: u32 = 5000;
    for sweep in 0..MAX_SWEEPS {
        sweeps = sweep + 1;
        for j in 1..N - 1 {
            for i in 1..N - 1 {
                let k = idx(i, j);
                // Neumann pressure at the walls: the ghost value equals the
                // adjacent interior value, which is the unknown itself.
                let left = if i == 1 { pressure[k] } else { pressure[k - 1] };
                let right = if i == N - 2 { pressure[k] } else { pressure[k + 1] };
                let down = if j == 1 { pressure[k] } else { pressure[k - N] };
                let up = if j == N - 2 { pressure[k] } else { pressure[k + N] };
                let target = 0.25 * (left + right + down + up - div[k] * dx * dx);
                pressure[k] += omega * (target - pressure[k]);
            }
        }
        if sweep % 20 == 0 || sweep + 1 == MAX_SWEEPS {
            residual = 0.0;
            for j in 1..N - 1 {
                for i in 1..N - 1 {
                    let k = idx(i, j);
                    let left = if i == 1 { pressure[k] } else { pressure[k - 1] };
                    let right = if i == N - 2 { pressure[k] } else { pressure[k + 1] };
                    let down = if j == 1 { pressure[k] } else { pressure[k - N] };
                    let up = if j == N - 2 { pressure[k] } else { pressure[k + N] };
                    let lap = (left + right + down + up - 4.0 * pressure[k]) / (dx * dx);
                    residual = residual.max((lap - div[k]).abs());
                }
            }
            if residual <= tolerance {
                break;
            }
        }
    }
    // Backward differences are the adjoint of the forward-difference
    // divergence, so the composed operator is the same five-point Laplacian
    // (with Neumann ghosts) that was just inverted.
    for j in 1..N - 1 {
        for i in 1..N - 1 {
            let k = idx(i, j);
            let left = if i == 1 { pressure[k] } else { pressure[k - 1] };
            let down = if j == 1 { pressure[k] } else { pressure[k - N] };
            vx[k] -= (pressure[k] - left) / dx;
            vy[k] -= (pressure[k] - down) / dx;
        }
    }
    (sweeps, residual)
}

/// 2D incompressible flow with semi-Lagrangian advection and pressure projection.
pub struct Fluid2D;

const FLUID_PARAMS: &[ParamDef] = &[
    ParamDef::new("dt", "CFL step", 0.002, 0.0002, 0.01, 0.0002, "s"),
    ParamDef::new("swirl", "initial swirl", 1.6, 0.0, 5.0, 0.05, "1/s"),
    ParamDef::new("viscosity", "viscosity", 0.0005, 0.0, 0.02, 0.0001, "m²/s"),
    ParamDef::new("dye_diffusion", "dye diffusion", 0.0008, 0.0, 0.02, 0.0001, "m²/s"),
];

impl Model for Fluid2D {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "fluids.navier_stokes",
            name: "Incompressible flow",
            category: "Fluid mechanics",
            description: "2D stable-fluids solver: advection, diffusion, pressure projection and dye.",
            state_names: &["vx", "vy", "dye"],
            params: FLUID_PARAMS,
        }
    }

    fn initial(&self, p: &Params) -> Vec<f64> {
        let swirl = p.get_or("swirl", 1.6);
        let n2 = N * N;
        let mut y = vec![0.0; n2 * 3];
        for j in 0..N {
            let yv = -1.0 + 2.0 * j as f64 / (N - 1) as f64;
            for i in 0..N {
                let x = -1.0 + 2.0 * i as f64 / (N - 1) as f64;
                let k = idx(i, j);
                y[k] = -swirl * yv;
                y[n2 + k] = swirl * x;
                y[n2 * 2 + k] =
                    (-((x - 0.42).powi(2) + (yv - 0.08).powi(2)) / 0.035).exp();
            }
        }
        y
    }

    fn derivative(&self, _t: f64, _y: &[f64], _p: &Params, dy: &mut [f64]) {
        // The split-step implementation lives in `step`.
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
        let n2 = N * N;
        let visc = p.get_or("viscosity", 0.0005);
        let dye_diff = p.get_or("dye_diffusion", 0.0008);
        let dx = 2.0 / (N - 1) as f64;
        // Explicit diffusion in 2D is stable for dt <= dx^2 / (4 D).
        let target = cfg.clamped_dt().min(p.get_or("dt", 0.002).max(1e-6));
        let diffusion_limit = 0.9 * dx * dx / (4.0 * visc.max(dye_diff).max(1e-12));
        let dt = target.min(diffusion_limit);

        let vx_old: Vec<f64> = y[..n2].to_vec();
        let vy_old: Vec<f64> = y[n2..2 * n2].to_vec();
        let dye_old: Vec<f64> = y[2 * n2..].to_vec();
        let mut vx = vec![0.0; n2];
        let mut vy = vec![0.0; n2];
        let mut dye = vec![0.0; n2];

        // Semi-Lagrangian advection.
        for j in 0..N {
            let yv = -1.0 + 2.0 * j as f64 / (N - 1) as f64;
            for i in 0..N {
                let x = -1.0 + 2.0 * i as f64 / (N - 1) as f64;
                let k = idx(i, j);
                let u = vx_old[k];
                let v = vy_old[k];
                let bx = x - dt * u;
                let by = yv - dt * v;
                vx[k] = sample(&vx_old, bx, by);
                vy[k] = sample(&vy_old, bx, by);
                dye[k] = sample(&dye_old, bx, by);
            }
        }

        // Small explicit diffusion.
        if visc > 0.0 {
            let mut out = vx.clone();
            for j in 1..N - 1 {
                for i in 1..N - 1 {
                    let k = idx(i, j);
                    out[k] = vx[k]
                        + visc * dt
                            * (vx[k - 1] + vx[k + 1] + vx[k - N] + vx[k + N]
                                - 4.0 * vx[k])
                            / (dx * dx);
                }
            }
            vx = out;
            let mut out = vy.clone();
            for j in 1..N - 1 {
                for i in 1..N - 1 {
                    let k = idx(i, j);
                    out[k] = vy[k]
                        + visc * dt
                            * (vy[k - 1] + vy[k + 1] + vy[k - N] + vy[k + N]
                                - 4.0 * vy[k])
                            / (dx * dx);
                }
            }
            vy = out;
        }
        if dye_diff > 0.0 {
            let mut out = dye.clone();
            for j in 1..N - 1 {
                for i in 1..N - 1 {
                    let k = idx(i, j);
                    out[k] = dye[k]
                        + dye_diff * dt
                            * (dye[k - 1] + dye[k + 1] + dye[k - N] + dye[k + N]
                                - 4.0 * dye[k])
                            / (dx * dx);
                }
            }
            dye = out;
        }

        // No-slip walls are imposed before projection so the discrete
        // divergence/gradient pair sees consistent zero wall velocities.
        for i in 0..N {
            vx[idx(i, 0)] = 0.0;
            vx[idx(i, N - 1)] = 0.0;
            vy[idx(i, 0)] = 0.0;
            vy[idx(i, N - 1)] = 0.0;
        }
        for j in 0..N {
            vx[idx(0, j)] = 0.0;
            vx[idx(N - 1, j)] = 0.0;
            vy[idx(0, j)] = 0.0;
            vy[idx(N - 1, j)] = 0.0;
        }

        // Pressure projection: solve the Poisson equation to a residual
        // tolerance before subtracting the pressure gradient.
        let (sweeps, residual) = project(&mut vx, &mut vy, dx);

        y[..n2].copy_from_slice(&vx);
        y[n2..2 * n2].copy_from_slice(&vy);
        y[2 * n2..].copy_from_slice(&dye);
        Ok(StepReport {
            h: dt,
            next_h: dt,
            accepted: true,
            rejected_attempts: 0,
            iterations: Some(sweeps),
            residual: Some(residual),
        })
    }

    fn max_stable_dt(&self, p: &Params) -> Option<f64> {
        let dx = 2.0 / (N - 1) as f64;
        let visc = p.get_or("viscosity", 0.0005);
        let dye = p.get_or("dye_diffusion", 0.0008);
        let d = visc.max(dye);
        if d <= 0.0 {
            None
        } else {
            Some(0.9 * dx * dx / (4.0 * d))
        }
    }

    fn observables(&self, _t: f64, y: &[f64], _p: &Params) -> Observables {
        let n2 = N * N;
        let dx = 2.0 / (N - 1) as f64;
        let mut kinetic = 0.0;
        for j in 1..N - 1 {
            for i in 1..N - 1 {
                let k = idx(i, j);
                let vx = y[k];
                let vy = y[n2 + k];
                kinetic += 0.5 * (vx * vx + vy * vy) * dx * dx;
            }
        }
        let divergence = max_divergence(&y[..n2], &y[n2..2 * n2], dx);
        let mut obs = Observables::with_energy(kinetic);
        obs.set("divergence", divergence);
        obs.set(
            "max_dye",
            y[2 * n2..].iter().copied().fold(0.0_f64, f64::max),
        );
        obs
    }

    fn render(&self, _t: f64, y: &[f64], _p: &Params) -> Frame {
        let n2 = N * N;
        let mut f = Frame::default();
        let mut field = Field2D {
            nx: N,
            ny: N,
            xmin: -1.0,
            xmax: 1.0,
            ymin: -1.0,
            ymax: 1.0,
            values: y[2 * n2..].to_vec(),
            palette: Palette::Viridis,
        };
        field.values.iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));
        f.field(field);
        let arrows = 10;
        for j in 0..arrows {
            for i in 0..arrows {
                let x = -0.9 + 1.8 * i as f64 / (arrows - 1) as f64;
                let yv = -0.9 + 1.8 * j as f64 / (arrows - 1) as f64;
                let gi = ((x + 1.0) * 0.5 * (N - 1) as f64).round() as usize;
                let gj = ((yv + 1.0) * 0.5 * (N - 1) as f64).round() as usize;
                let k = idx(gi.min(N - 1), gj.min(N - 1));
                let vx = y[k];
                let vy = y[n2 + k];
                let mag = (vx * vx + vy * vy).sqrt();
                if mag < 1e-9 {
                    continue;
                }
                let len = 0.07 * (1.0 + mag.ln().max(0.0)).min(1.8);
                f.arrow(
                    [x, yv, 0.0],
                    [x + vx / mag * len, yv + vy / mag * len, 0.0],
                    [235, 235, 240],
                    0.8,
                );
            }
        }
        f.bounds = Some(([-1.02, -1.02, -1.0], [1.02, 1.02, 1.0]));
        f
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn analytic_field() -> (Vec<f64>, Vec<f64>) {
        let mut vx = vec![0.0; N * N];
        let mut vy = vec![0.0; N * N];
        for j in 1..N - 1 {
            for i in 1..N - 1 {
                let x = -1.0 + 2.0 * i as f64 / (N - 1) as f64;
                let y = -1.0 + 2.0 * j as f64 / (N - 1) as f64;
                let k = idx(i, j);
                vy[k] = (PI * x).sin() * (PI * y).sin();
                vx[k] = 0.0;
            }
        }
        (vx, vy)
    }

    #[test]
    fn projection_reduces_divergence_by_orders_of_magnitude() {
        let dx = 2.0 / (N - 1) as f64;
        let (mut vx, mut vy) = analytic_field();
        let before = max_divergence(&vx, &vy, dx);
        assert!(before > 0.1, "test field should be divergent: {before:e}");
        let (sweeps, residual) = project(&mut vx, &mut vy, dx);
        let after = max_divergence(&vx, &vy, dx);
        println!(
            "divergence {before:e} -> {after:e}; poisson residual {residual:e}; sweeps {sweeps}"
        );
        assert!(after < before * 1e-3, "after {after:e} before {before:e}");
        assert!(residual < 1e-5, "poisson residual {residual:e}");
        assert!(sweeps > 0);
    }

    #[test]
    fn step_enforces_no_slip_and_incompressibility() {
        let model = Fluid2D;
        let p = Params::new();
        let (vx, vy) = analytic_field();
        let dx = 2.0 / (N - 1) as f64;
        let before = max_divergence(&vx, &vy, dx);
        let n2 = N * N;
        let mut y = vec![0.0; 3 * n2];
        y[..n2].copy_from_slice(&vx);
        y[n2..2 * n2].copy_from_slice(&vy);
        for k in 0..n2 {
            y[2 * n2 + k] = 0.2;
        }
        let cfg = SolverConfig {
            dt: 0.002,
            ..Default::default()
        };
        let mut state = SolverState::default();
        let report = model.step(0.0, &mut y, &p, &cfg, &mut state).unwrap();
        assert!(report.residual.unwrap() < 1e-5);

        for i in 0..N {
            assert_eq!(y[idx(i, 0)], 0.0);
            assert_eq!(y[idx(i, N - 1)], 0.0);
            assert_eq!(y[n2 + idx(i, 0)], 0.0);
            assert_eq!(y[n2 + idx(i, N - 1)], 0.0);
        }
        for j in 0..N {
            assert_eq!(y[idx(0, j)], 0.0);
            assert_eq!(y[idx(N - 1, j)], 0.0);
            assert_eq!(y[n2 + idx(0, j)], 0.0);
            assert_eq!(y[n2 + idx(N - 1, j)], 0.0);
        }

        let dx = 2.0 / (N - 1) as f64;
        let divergence = max_divergence(&y[..n2], &y[n2..2 * n2], dx);
        assert!(divergence < 1.0, "divergence {divergence:e}");
        assert!(
            divergence < before * 0.05,
            "divergence {divergence:e} before {before:e}"
        );
        assert!(y.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn diffusion_limits_timestep() {
        let model = Fluid2D;
        let mut p = Params::new();
        p.set("viscosity", 1.0);
        p.set("dye_diffusion", 0.0);
        let mut y = model.initial(&p);
        let cfg = SolverConfig {
            dt: 0.01,
            ..Default::default()
        };
        let mut state = SolverState::default();
        let report = model.step(0.0, &mut y, &p, &cfg, &mut state).unwrap();
        let limit = model.max_stable_dt(&p).unwrap();
        assert!(report.h <= limit + 1e-12, "h={} limit={}", report.h, limit);
        assert!(report.h < cfg.dt);
        assert!(y.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn stable_fluids_step_stays_finite() {
        let model = Fluid2D;
        let p = Params::new();
        let mut y = model.initial(&p);
        let cfg = SolverConfig {
            dt: 0.002,
            ..Default::default()
        };
        let mut t = 0.0;
        let mut state = SolverState::default();
        for _ in 0..100 {
            t += model.step(t, &mut y, &p, &cfg, &mut state).unwrap().h;
        }
        assert!(y.iter().all(|v| v.is_finite()));
        let obs = model.observables(t, &y, &p);
        assert!(obs.values["max_dye"] > 0.0);
        assert!(
            obs.values["divergence"] < 1.0,
            "divergence {}",
            obs.values["divergence"]
        );
    }
}
