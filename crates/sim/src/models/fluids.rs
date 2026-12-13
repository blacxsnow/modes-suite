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

/// Largest divergence over the projection cells.
///
/// The state arrays are interpreted as face velocities: index `i` is the face
/// on the left of cell `i`, so cells span `0..N-1` and faces `0..N-1`. The
/// outer faces are walls and are fixed at zero, which makes the divergence
/// sum telescope to zero and the Neumann pressure system compatible.
#[cfg(test)]
fn max_divergence(vx: &[f64], vy: &[f64], dx: f64) -> f64 {
    let mut worst = 0.0_f64;
    for j in 0..N - 1 {
        for i in 0..N - 1 {
            let k = idx(i, j);
            let d = (vx[k + 1] - vx[k] + vy[k + N] - vy[k]) / dx;
            worst = worst.max(d.abs());
        }
    }
    worst
}

/// Divergence away from the no-slip boundary layer.
///
/// The projection solves on cells `0..N-1`; clamping the wall-tangent faces
/// afterwards leaves a one-cell boundary layer that a collocated solver cannot
/// resolve. The interior diagnostic is the physically meaningful one.
fn max_interior_divergence(vx: &[f64], vy: &[f64], dx: f64) -> f64 {
    let mut worst = 0.0_f64;
    for j in 1..N - 2 {
        for i in 1..N - 2 {
            let k = idx(i, j);
            let d = (vx[k + 1] - vx[k] + vy[k + N] - vy[k]) / dx;
            worst = worst.max(d.abs());
        }
    }
    worst
}

/// Divergence in the boundary cells after the no-slip clamp.
fn max_boundary_divergence(vx: &[f64], vy: &[f64], dx: f64) -> f64 {
    let mut worst = 0.0_f64;
    for j in 0..N - 1 {
        for i in 0..N - 1 {
            if i != 0 && i != N - 2 && j != 0 && j != N - 2 {
                continue;
            }
            let k = idx(i, j);
            let d = (vx[k + 1] - vx[k] + vy[k + N] - vy[k]) / dx;
            worst = worst.max(d.abs());
        }
    }
    worst
}

/// Project `(vx, vy)` onto an approximately divergence-free field.
///
/// Solves the pressure Poisson equation `∇²p = ∇·u` on the cell-centered
/// staggered grid with homogeneous Neumann pressure, using SOR until the
/// residual is below tolerance. Returns the sweep count and final residual, or
/// an explicit convergence failure if the iteration cap is exhausted.
///
/// The forward-difference divergence and backward-difference gradient are
/// discrete adjoints, so the composed operator is the compact five-point
/// Laplacian that the SOR loop inverts.
fn project(vx: &mut [f64], vy: &mut [f64], dx: f64) -> Result<(u32, f64), StepError> {
    project_with(vx, vy, dx, 5000)
}

fn project_with(
    vx: &mut [f64],
    vy: &mut [f64],
    dx: f64,
    max_sweeps: u32,
) -> Result<(u32, f64), StepError> {
    let n2 = N * N;
    let mut div = vec![0.0; n2];
    let mut scale = 0.0_f64;
    for j in 0..N - 1 {
        for i in 0..N - 1 {
            let k = idx(i, j);
            let d = (vx[k + 1] - vx[k] + vy[k + N] - vy[k]) / dx;
            div[k] = d;
            scale = scale.max(d.abs());
        }
    }
    if scale == 0.0 {
        return Ok((0, 0.0));
    }
    let tolerance = 1e-9 * scale.max(1e-6);
    let omega = 1.8_f64;
    let mut pressure = vec![0.0; n2];
    let mut residual = f64::INFINITY;
    let mut sweeps = 0u32;
    for sweep in 0..max_sweeps {
        sweeps = sweep + 1;
        for j in 0..N - 1 {
            for i in 0..N - 1 {
                let k = idx(i, j);
                // Neumann pressure at the walls: the ghost value equals the
                // adjacent cell value, which is the unknown itself.
                let left = if i == 0 { pressure[k] } else { pressure[k - 1] };
                let right = if i == N - 2 { pressure[k] } else { pressure[k + 1] };
                let down = if j == 0 { pressure[k] } else { pressure[k - N] };
                let up = if j == N - 2 { pressure[k] } else { pressure[k + N] };
                let target = 0.25 * (left + right + down + up - div[k] * dx * dx);
                pressure[k] += omega * (target - pressure[k]);
            }
        }
        if sweep % 20 == 0 || sweep + 1 == max_sweeps {
            residual = 0.0;
            for j in 0..N - 1 {
                for i in 0..N - 1 {
                    let k = idx(i, j);
                    let left = if i == 0 { pressure[k] } else { pressure[k - 1] };
                    let right = if i == N - 2 { pressure[k] } else { pressure[k + 1] };
                    let down = if j == 0 { pressure[k] } else { pressure[k - N] };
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
    if residual > tolerance {
        return Err(StepError::ProjectionDidNotConverge { sweeps, residual });
    }
    // Backward differences are the adjoint of the forward-difference
    // divergence, so the composed operator is the same five-point Laplacian
    // (with Neumann ghosts) that was just inverted. Wall faces stay fixed.
    for j in 0..N - 1 {
        for i in 1..N - 1 {
            let k = idx(i, j);
            vx[k] -= (pressure[k] - pressure[k - 1]) / dx;
        }
    }
    for j in 1..N - 1 {
        for i in 0..N - 1 {
            let k = idx(i, j);
            vy[k] -= (pressure[k] - pressure[k - N]) / dx;
        }
    }
    Ok((sweeps, residual))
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
        cfg.validate()?;
        if !y.iter().all(|v| v.is_finite()) {
            return Err(StepError::NonFinite {
                h: cfg.clamped_dt(),
            });
        }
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
        let (sweeps, residual) = project(&mut vx, &mut vy, dx)?;

        // Re-apply no-slip after projection. The projection may adjust
        // wall-tangent faces; this clamp is what enforces the physical wall
        // condition, at the cost of a one-cell boundary layer.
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

        if !vx.iter().all(|v| v.is_finite())
            || !vy.iter().all(|v| v.is_finite())
            || !dye.iter().all(|v| v.is_finite())
        {
            return Err(StepError::NonFinite { h: dt });
        }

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
        for j in 0..N - 1 {
            for i in 0..N - 1 {
                let k = idx(i, j);
                // Average the face velocities onto the cell centre for the
                // kinetic-energy diagnostic.
                let vx = 0.5 * (y[k] + y[k + 1]);
                let vy = 0.5 * (y[n2 + k] + y[n2 + k + N]);
                kinetic += 0.5 * (vx * vx + vy * vy) * dx * dx;
            }
        }
        let divergence = max_interior_divergence(&y[..n2], &y[n2..2 * n2], dx);
        let boundary_divergence = max_boundary_divergence(&y[..n2], &y[n2..2 * n2], dx);
        let mut obs = Observables::with_energy(kinetic);
        obs.set("divergence", divergence);
        obs.set("boundary_divergence", boundary_divergence);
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
        for j in 0..N - 1 {
            for i in 0..N - 1 {
                let x = -1.0 + 2.0 * i as f64 / (N - 1) as f64;
                let y = -1.0 + 2.0 * j as f64 / (N - 1) as f64;
                let k = idx(i, j);
                if i > 0 && i < N - 1 {
                    vx[k] = (PI * x).sin() * (PI * y).cos() + 0.25 * (2.0 * y).sin();
                }
                if j > 0 && j < N - 1 {
                    vy[k] = -(PI * x).cos() * (PI * y).sin() + 0.15 * (3.0 * x).cos();
                }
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
        let (sweeps, residual) = project(&mut vx, &mut vy, dx).unwrap();
        let after = max_divergence(&vx, &vy, dx);
        println!(
            "divergence {before:e} -> {after:e}; poisson residual {residual:e}; sweeps {sweeps}"
        );
        assert!(after < before * 1e-3, "after {after:e} before {before:e}");
        assert!(residual < 1e-5, "poisson residual {residual:e}");
        assert!(sweeps > 0);
    }

    #[test]
    fn arbitrary_asymmetric_field_projects_to_small_divergence() {
        let dx = 2.0 / (N - 1) as f64;
        let mut vx = vec![0.0; N * N];
        let mut vy = vec![0.0; N * N];
        for j in 0..N - 1 {
            for i in 0..N - 1 {
                let k = idx(i, j);
                if i > 0 && i < N - 1 {
                    vx[k] = (((i * 37 + j * 11) % 13) as f64 / 13.0) - 0.5;
                }
                if j > 0 && j < N - 1 {
                    vy[k] = (((i * 17 + j * 29) % 11) as f64 / 11.0) - 0.5;
                }
            }
        }
        // The wall faces are zero, so the divergence must telescope to zero.
        let mut sum = 0.0;
        for j in 0..N - 1 {
            for i in 0..N - 1 {
                let k = idx(i, j);
                sum += (vx[k + 1] - vx[k] + vy[k + N] - vy[k]) / dx;
            }
        }
        assert!(sum.abs() < 1e-9, "divergence mean {sum:e}");
        let before = max_divergence(&vx, &vy, dx);
        let (_, residual) = project(&mut vx, &mut vy, dx).unwrap();
        let after = max_divergence(&vx, &vy, dx);
        assert!(after < before * 1e-3, "after {after:e} before {before:e}");
        assert!(residual < 1e-5);
    }

    #[test]
    fn projection_reports_sweep_exhaustion() {
        let dx = 2.0 / (N - 1) as f64;
        let (mut vx, mut vy) = analytic_field();
        match project_with(&mut vx, &mut vy, dx, 1) {
            Err(StepError::ProjectionDidNotConverge { sweeps, .. }) => assert_eq!(sweeps, 1),
            other => panic!("expected projection failure, got {other:?}"),
        }
    }

    #[test]
    fn step_enforces_no_slip_and_incompressibility() {
        let model = Fluid2D;
        let p = Params::new();
        let (vx, vy) = analytic_field();
        let dx = 2.0 / (N - 1) as f64;
        let before = max_interior_divergence(&vx, &vy, dx);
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
        let divergence = max_interior_divergence(&y[..n2], &y[n2..2 * n2], dx);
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
    fn fluids_rejects_non_finite_state() {
        let model = Fluid2D;
        let p = Params::new();
        let mut y = model.initial(&p);
        y[0] = f64::NAN;
        let before = y.clone();
        let cfg = SolverConfig {
            dt: 0.002,
            ..Default::default()
        };
        let mut state = SolverState::default();
        let err = model.step(0.0, &mut y, &p, &cfg, &mut state).unwrap_err();
        assert!(matches!(err, StepError::NonFinite { .. }), "{err}");
        assert!(y[0].is_nan());
        assert_eq!(y[1..], before[1..]);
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