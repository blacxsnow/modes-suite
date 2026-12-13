use crate::model::{Field2D, Frame, Model, ModelInfo, Observables, Palette, ParamDef, Params};
use crate::solver::{SolverConfig, SolverState, StepError, StepReport};

const N: usize = 40;
/// Cells in each direction. The state keeps `N` rows/columns per component for
/// layout stability, but only `N-1` cells are active.
const CELLS: usize = N - 1;
const N2: usize = N * N;

fn idx(i: usize, j: usize) -> usize {
    j * N + i
}

fn dx() -> f64 {
    2.0 / CELLS as f64
}

// ---------------------------------------------------------------------------
// Staggered (MAC) layout
//
// vx: N x (N-1) active x-faces at (i dx, (j+1/2) dx)
// vy: (N-1) x N active y-faces at ((i+1/2) dx, j dx)
// dye: (N-1) x (N-1) cell centres.
//
// The final row of vx, the final column of vy and the final row/column of dye
// are zero padding and are never used by interpolation, diffusion, projection
// or observables.
// ---------------------------------------------------------------------------

fn vx_coord(i: usize, j: usize) -> (f64, f64) {
    (
        -1.0 + i as f64 * dx(),
        -1.0 + (j as f64 + 0.5) * dx(),
    )
}

fn vy_coord(i: usize, j: usize) -> (f64, f64) {
    (
        -1.0 + (i as f64 + 0.5) * dx(),
        -1.0 + j as f64 * dx(),
    )
}

fn cell_coord(i: usize, j: usize) -> (f64, f64) {
    (
        -1.0 + (i as f64 + 0.5) * dx(),
        -1.0 + (j as f64 + 0.5) * dx(),
    )
}

// ---------------------------------------------------------------------------
// Ghost-aware sampling
// ---------------------------------------------------------------------------

fn vx_at(values: &[f64], i: isize, j: isize) -> f64 {
    if i < 0 || i >= N as isize {
        // Normal wall / outside the normal direction.
        return 0.0;
    }
    if j < 0 {
        // No-slip ghost at the bottom wall: the reconstructed wall value is
        // (vx_first + vx_ghost) / 2 = 0.
        return -values[idx(i as usize, 0)];
    }
    if j >= CELLS as isize {
        // No-slip ghost at the top wall.
        return -values[idx(i as usize, CELLS - 1)];
    }
    values[idx(i as usize, j as usize)]
}

fn vy_at(values: &[f64], i: isize, j: isize) -> f64 {
    if j < 0 || j >= N as isize {
        return 0.0;
    }
    if i < 0 {
        return -values[idx(0, j as usize)];
    }
    if i >= CELLS as isize {
        return -values[idx(CELLS - 1, j as usize)];
    }
    values[idx(i as usize, j as usize)]
}

fn dye_at(values: &[f64], i: isize, j: isize) -> f64 {
    let i = i.clamp(0, CELLS as isize - 1) as usize;
    let j = j.clamp(0, CELLS as isize - 1) as usize;
    values[idx(i, j)]
}

fn sample_grid<F>(
    x: f64,
    y: f64,
    x0: f64,
    y0: f64,
    h: f64,
    fx_max: isize,
    fy_max: isize,
    get: F,
) -> f64
where
    F: Fn(isize, isize) -> f64,
{
    let fx = ((x - x0) / h).clamp(-1.0, fx_max as f64);
    let fy = ((y - y0) / h).clamp(-1.0, fy_max as f64);
    let i0 = fx.floor() as isize;
    let j0 = fy.floor() as isize;
    let tx = fx - i0 as f64;
    let ty = fy - j0 as f64;
    let a = get(i0, j0);
    let b = get(i0 + 1, j0);
    let c = get(i0, j0 + 1);
    let d = get(i0 + 1, j0 + 1);
    (a * (1.0 - tx) + b * tx) * (1.0 - ty) + (c * (1.0 - tx) + d * tx) * ty
}

fn sample_vx(values: &[f64], x: f64, y: f64) -> f64 {
    let h = dx();
    sample_grid(
        x,
        y,
        -1.0,
        -1.0 + 0.5 * h,
        h,
        N as isize - 1,
        CELLS as isize,
        |i, j| vx_at(values, i, j),
    )
}

fn sample_vy(values: &[f64], x: f64, y: f64) -> f64 {
    let h = dx();
    sample_grid(
        x,
        y,
        -1.0 + 0.5 * h,
        -1.0,
        h,
        CELLS as isize,
        N as isize - 1,
        |i, j| vy_at(values, i, j),
    )
}

fn sample_dye(values: &[f64], x: f64, y: f64) -> f64 {
    let h = dx();
    sample_grid(
        x,
        y,
        -1.0 + 0.5 * h,
        -1.0 + 0.5 * h,
        h,
        CELLS as isize - 1,
        CELLS as isize - 1,
        |i, j| dye_at(values, i, j),
    )
}

/// Largest divergence over every active cell.
fn max_divergence(vx: &[f64], vy: &[f64], h: f64) -> f64 {
    let mut worst = 0.0_f64;
    for j in 0..CELLS {
        for i in 0..CELLS {
            let d = (vx[idx(i + 1, j)] - vx[idx(i, j)]
                + vy[idx(i, j + 1)]
                - vy[idx(i, j)])
                / h;
            worst = worst.max(d.abs());
        }
    }
    worst
}

/// Keep the normal wall faces and unused padding at exactly zero.
fn enforce_boundaries(vx: &mut [f64], vy: &mut [f64], dye: &mut [f64]) {
    for j in 0..CELLS {
        vx[idx(0, j)] = 0.0;
        vx[idx(N - 1, j)] = 0.0;
    }
    for i in 0..CELLS {
        vy[idx(i, 0)] = 0.0;
        vy[idx(i, N - 1)] = 0.0;
    }
    // Unused padding.
    for i in 0..N {
        vx[idx(i, N - 1)] = 0.0;
        dye[idx(i, N - 1)] = 0.0;
    }
    for j in 0..N {
        vy[idx(N - 1, j)] = 0.0;
        dye[idx(N - 1, j)] = 0.0;
    }
}

// ---------------------------------------------------------------------------
// Advection and diffusion
// ---------------------------------------------------------------------------

fn advect(
    old_vx: &[f64],
    old_vy: &[f64],
    old_dye: &[f64],
    dt: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut vx = vec![0.0; N2];
    let mut vy = vec![0.0; N2];
    let mut dye = vec![0.0; N2];

    // Interior normal x-faces. Wall faces (i = 0, N-1) stay zero.
    for j in 0..CELLS {
        for i in 1..N - 1 {
            let (x, y) = vx_coord(i, j);
            let u = old_vx[idx(i, j)];
            let v = sample_vy(old_vy, x, y);
            vx[idx(i, j)] = sample_vx(old_vx, x - dt * u, y - dt * v);
        }
    }
    // Interior normal y-faces. Wall faces (j = 0, N-1) stay zero.
    for j in 1..N - 1 {
        for i in 0..CELLS {
            let (x, y) = vy_coord(i, j);
            let u = sample_vx(old_vx, x, y);
            let v = old_vy[idx(i, j)];
            vy[idx(i, j)] = sample_vy(old_vy, x - dt * u, y - dt * v);
        }
    }
    // Dye at cell centres, advected by the averaged face velocity.
    for j in 0..CELLS {
        for i in 0..CELLS {
            let (x, y) = cell_coord(i, j);
            let u = 0.5 * (old_vx[idx(i, j)] + old_vx[idx(i + 1, j)]);
            let v = 0.5
                * (old_vy[idx(i, j)] + old_vy[idx(i, j + 1)]);
            dye[idx(i, j)] = sample_dye(old_dye, x - dt * u, y - dt * v);
        }
    }
    (vx, vy, dye)
}

fn diffuse_vx(vx: &[f64], coefficient: f64, h: f64) -> Vec<f64> {
    let mut out = vx.to_vec();
    if coefficient <= 0.0 {
        return out;
    }
    let c = coefficient * (1.0 / (h * h));
    for j in 0..CELLS {
        for i in 1..N - 1 {
            let k = idx(i, j);
            let lap = vx_at(vx, i as isize - 1, j as isize)
                + vx_at(vx, i as isize + 1, j as isize)
                + vx_at(vx, i as isize, j as isize - 1)
                + vx_at(vx, i as isize, j as isize + 1)
                - 4.0 * vx[k];
            out[k] = vx[k] + c * lap;
        }
    }
    out
}

fn diffuse_vy(vy: &[f64], coefficient: f64, h: f64) -> Vec<f64> {
    let mut out = vy.to_vec();
    if coefficient <= 0.0 {
        return out;
    }
    let c = coefficient * (1.0 / (h * h));
    for j in 1..N - 1 {
        for i in 0..CELLS {
            let k = idx(i, j);
            let lap = vy_at(vy, i as isize - 1, j as isize)
                + vy_at(vy, i as isize + 1, j as isize)
                + vy_at(vy, i as isize, j as isize - 1)
                + vy_at(vy, i as isize, j as isize + 1)
                - 4.0 * vy[k];
            out[k] = vy[k] + c * lap;
        }
    }
    out
}

fn diffuse_dye(dye: &[f64], coefficient: f64, h: f64) -> Vec<f64> {
    let mut out = dye.to_vec();
    if coefficient <= 0.0 {
        return out;
    }
    let c = coefficient * (1.0 / (h * h));
    for j in 0..CELLS {
        for i in 0..CELLS {
            let k = idx(i, j);
            let lap = dye_at(dye, i as isize - 1, j as isize)
                + dye_at(dye, i as isize + 1, j as isize)
                + dye_at(dye, i as isize, j as isize - 1)
                + dye_at(dye, i as isize, j as isize + 1)
                - 4.0 * dye[k];
            out[k] = dye[k] + c * lap;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Pressure projection
// ---------------------------------------------------------------------------

fn project(vx: &mut [f64], vy: &mut [f64], h: f64) -> Result<(u32, f64), StepError> {
    project_with(vx, vy, h, 5000)
}

fn project_with(
    vx: &mut [f64],
    vy: &mut [f64],
    h: f64,
    max_sweeps: u32,
) -> Result<(u32, f64), StepError> {
    let mut div = vec![0.0; N2];
    let mut scale = 0.0_f64;
    for j in 0..CELLS {
        for i in 0..CELLS {
            let k = idx(i, j);
            let d = (vx[idx(i + 1, j)] - vx[idx(i, j)]
                + vy[idx(i, j + 1)]
                - vy[idx(i, j)])
                / h;
            div[k] = d;
            scale = scale.max(d.abs());
        }
    }
    if scale == 0.0 {
        return Ok((0, 0.0));
    }
    let tolerance = 1e-9 * scale.max(1e-6);
    let omega = 1.8_f64;
    let mut pressure = vec![0.0; N2];
    let mut residual = f64::INFINITY;
    let mut sweeps = 0u32;
    for sweep in 0..max_sweeps {
        sweeps = sweep + 1;
        for j in 0..CELLS {
            for i in 0..CELLS {
                let k = idx(i, j);
                let left = if i == 0 { pressure[k] } else { pressure[idx(i - 1, j)] };
                let right = if i == CELLS - 1 {
                    pressure[k]
                } else {
                    pressure[idx(i + 1, j)]
                };
                let down = if j == 0 { pressure[k] } else { pressure[idx(i, j - 1)] };
                let up = if j == CELLS - 1 {
                    pressure[k]
                } else {
                    pressure[idx(i, j + 1)]
                };
                let target = 0.25 * (left + right + down + up - div[k] * h * h);
                pressure[k] += omega * (target - pressure[k]);
            }
        }
        if sweep % 20 == 0 || sweep + 1 == max_sweeps {
            residual = 0.0;
            for j in 0..CELLS {
                for i in 0..CELLS {
                    let k = idx(i, j);
                    let left = if i == 0 { pressure[k] } else { pressure[idx(i - 1, j)] };
                    let right = if i == CELLS - 1 {
                        pressure[k]
                    } else {
                        pressure[idx(i + 1, j)]
                    };
                    let down = if j == 0 { pressure[k] } else { pressure[idx(i, j - 1)] };
                    let up = if j == CELLS - 1 {
                        pressure[k]
                    } else {
                        pressure[idx(i, j + 1)]
                    };
                    let lap = (left + right + down + up - 4.0 * pressure[k]) / (h * h);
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
    // Correct only normal interior faces; wall faces stay fixed.
    for j in 0..CELLS {
        for i in 1..N - 1 {
            let k = idx(i, j);
            vx[k] -= (pressure[k] - pressure[idx(i - 1, j)]) / h;
        }
    }
    for j in 1..N - 1 {
        for i in 0..CELLS {
            let k = idx(i, j);
            vy[k] -= (pressure[k] - pressure[idx(i, j - 1)]) / h;
        }
    }
    Ok((sweeps, residual))
}

/// 2D incompressible flow with semi-Lagrangian advection and MAC projection.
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
            description: "2D stable-fluids solver: MAC advection, diffusion and pressure projection.",
            state_names: &["vx", "vy", "dye"],
            params: FLUID_PARAMS,
        }
    }

    fn initial(&self, p: &Params) -> Vec<f64> {
        let swirl = p.get_or("swirl", 1.6);
        let mut y = vec![0.0; 3 * N2];
        for j in 0..CELLS {
            for i in 0..N {
                let (_, yv) = vx_coord(i, j);
                y[idx(i, j)] = -swirl * yv;
            }
        }
        for j in 0..N {
            for i in 0..CELLS {
                let (x, _) = vy_coord(i, j);
                y[N2 + idx(i, j)] = swirl * x;
            }
        }
        for j in 0..CELLS {
            for i in 0..CELLS {
                let (x, yv) = cell_coord(i, j);
                y[2 * N2 + idx(i, j)] =
                    (-((x - 0.42).powi(2) + (yv - 0.08).powi(2)) / 0.035).exp();
            }
        }
        let (vx, rest) = y.split_at_mut(N2);
        let (vy, dye) = rest.split_at_mut(N2);
        enforce_boundaries(vx, vy, dye);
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
        let h = dx();
        let visc = p.get_or("viscosity", 0.0005);
        let dye_diff = p.get_or("dye_diffusion", 0.0008);
        let target = cfg.clamped_dt().min(p.get_or("dt", 0.002).max(1e-6));
        let diffusion_limit = 0.9 * h * h / (4.0 * visc.max(dye_diff).max(1e-12));
        let dt = target.min(diffusion_limit);

        let old_vx: Vec<f64> = y[..N2].to_vec();
        let old_vy: Vec<f64> = y[N2..2 * N2].to_vec();
        let old_dye: Vec<f64> = y[2 * N2..].to_vec();

        let (mut vx, mut vy, mut dye) = advect(&old_vx, &old_vy, &old_dye, dt);
        vx = diffuse_vx(&vx, visc * dt, h);
        vy = diffuse_vy(&vy, visc * dt, h);
        dye = diffuse_dye(&dye, dye_diff * dt, h);
        enforce_boundaries(&mut vx, &mut vy, &mut dye);

        let (sweeps, residual) = project(&mut vx, &mut vy, h)?;
        // Projection only changes normal interior faces, so the wall and
        // padding entries are already zero. Do not clamp tangential faces here:
        // that is what reintroduced boundary divergence previously.
        enforce_boundaries(&mut vx, &mut vy, &mut dye);

        if !vx.iter().all(|v| v.is_finite())
            || !vy.iter().all(|v| v.is_finite())
            || !dye.iter().all(|v| v.is_finite())
        {
            return Err(StepError::NonFinite { h: dt });
        }
        y[..N2].copy_from_slice(&vx);
        y[N2..2 * N2].copy_from_slice(&vy);
        y[2 * N2..].copy_from_slice(&dye);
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
        let h = dx();
        let visc = p.get_or("viscosity", 0.0005);
        let dye = p.get_or("dye_diffusion", 0.0008);
        let d = visc.max(dye);
        if d <= 0.0 {
            None
        } else {
            Some(0.9 * h * h / (4.0 * d))
        }
    }

    fn observables(&self, _t: f64, y: &[f64], _p: &Params) -> Observables {
        let h = dx();
        let vx = &y[..N2];
        let vy = &y[N2..2 * N2];
        let mut kinetic = 0.0;
        for j in 0..CELLS {
            for i in 0..CELLS {
                let u = 0.5 * (vx[idx(i, j)] + vx[idx(i + 1, j)]);
                let v = 0.5 * (vy[idx(i, j)] + vy[idx(i, j + 1)]);
                kinetic += 0.5 * (u * u + v * v) * h * h;
            }
        }
        let divergence = max_divergence(vx, vy, h);
        // Sampler-based no-slip diagnostic: the reconstructed wall velocity
        // uses the reflected ghost value, not only the stored face value.
        let mut wall_slip = 0.0_f64;
        for i in 1..N - 1 {
            let x = -1.0 + i as f64 * h;
            wall_slip = wall_slip.max(sample_vx(vx, x, -1.0).abs());
            wall_slip = wall_slip.max(sample_vx(vx, x, 1.0).abs());
        }
        for j in 1..N - 1 {
            let yv = -1.0 + j as f64 * h;
            wall_slip = wall_slip.max(sample_vy(vy, -1.0, yv).abs());
            wall_slip = wall_slip.max(sample_vy(vy, 1.0, yv).abs());
        }
        let max_dye = (0..CELLS)
            .flat_map(|j| (0..CELLS).map(move |i| idx(i, j)))
            .map(|k| y[2 * N2 + k])
            .fold(0.0_f64, f64::max);
        let mut obs = Observables::with_energy(kinetic);
        obs.set("divergence", divergence);
        obs.set("wall_slip", wall_slip);
        obs.set("max_dye", max_dye);
        obs
    }

    fn render(&self, _t: f64, y: &[f64], _p: &Params) -> Frame {
        let mut values = Vec::with_capacity(CELLS * CELLS);
        for j in 0..CELLS {
            for i in 0..CELLS {
                values.push(y[2 * N2 + idx(i, j)].clamp(0.0, 1.0));
            }
        }
        let mut f = Frame::default();
        f.field(Field2D {
            nx: CELLS,
            ny: CELLS,
            xmin: -1.0,
            xmax: 1.0,
            ymin: -1.0,
            ymax: 1.0,
            values,
            palette: Palette::Viridis,
        });
        let arrows = 10;
        let vx = &y[..N2];
        let vy = &y[N2..2 * N2];
        for j in 0..arrows {
            for i in 0..arrows {
                let (x, yv) = if arrows > 1 {
                    (
                        -0.9 + 1.8 * i as f64 / (arrows - 1) as f64,
                        -0.9 + 1.8 * j as f64 / (arrows - 1) as f64,
                    )
                } else {
                    (0.0, 0.0)
                };
                let ci = (((x + 1.0) * 0.5 * CELLS as f64).round() as usize).min(CELLS - 1);
                let cj = (((yv + 1.0) * 0.5 * CELLS as f64).round() as usize).min(CELLS - 1);
                let u = 0.5 * (vx[idx(ci, cj)] + vx[idx(ci + 1, cj)]);
                let v = 0.5 * (vy[idx(ci, cj)] + vy[idx(ci, cj + 1)]);
                let mag = (u * u + v * v).sqrt();
                if mag < 1e-9 {
                    continue;
                }
                let len = 0.07 * (1.0 + mag.ln().max(0.0)).min(1.8);
                f.arrow(
                    [x, yv, 0.0],
                    [x + u / mag * len, yv + v / mag * len, 0.0],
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
        let mut vx = vec![0.0; N2];
        let mut vy = vec![0.0; N2];
        let h = dx();
        for j in 0..CELLS {
            for i in 1..N - 1 {
                let (x, y) = vx_coord(i, j);
                vx[idx(i, j)] =
                    (PI * x).sin() * (PI * y).cos() + 0.25 * (2.0 * y).sin();
            }
        }
        for j in 1..N - 1 {
            for i in 0..CELLS {
                let (x, y) = vy_coord(i, j);
                vy[idx(i, j)] =
                    -(PI * x).cos() * (PI * y).sin() + 0.15 * (3.0 * x).cos();
            }
        }
        let _ = h;
        (vx, vy)
    }

    #[test]
    fn sampler_reconstructs_zero_at_no_slip_walls() {
        let mut vx = vec![0.0; N2];
        let mut vy = vec![0.0; N2];
        for i in 1..N - 1 {
            vx[idx(i, 0)] = 1.0;
            vx[idx(i, CELLS - 1)] = 1.0;
        }
        for j in 1..N - 1 {
            vy[idx(0, j)] = 1.0;
            vy[idx(CELLS - 1, j)] = 1.0;
        }
        for i in 1..N - 1 {
            let x = -1.0 + i as f64 * dx();
            assert!(sample_vx(&vx, x, -1.0).abs() < 1e-12);
            assert!(sample_vx(&vx, x, 1.0).abs() < 1e-12);
        }
        for j in 1..N - 1 {
            let y = -1.0 + j as f64 * dx();
            assert!(sample_vy(&vy, -1.0, y).abs() < 1e-12);
            assert!(sample_vy(&vy, 1.0, y).abs() < 1e-12);
        }
    }

    #[test]
    fn projection_reduces_divergence_over_every_cell() {
        let h = dx();
        let (mut vx, mut vy) = analytic_field();
        let before = max_divergence(&vx, &vy, h);
        assert!(before > 0.1, "test field should be divergent: {before:e}");
        let (sweeps, residual) = project(&mut vx, &mut vy, h).unwrap();
        let after = max_divergence(&vx, &vy, h);
        println!(
            "divergence {before:e} -> {after:e}; poisson residual {residual:e}; sweeps {sweeps}"
        );
        assert!(after < before * 1e-3, "after {after:e} before {before:e}");
        assert!(residual < 1e-5, "poisson residual {residual:e}");
        assert!(sweeps > 0);
    }

    #[test]
    fn arbitrary_asymmetric_field_projects_to_small_divergence() {
        let h = dx();
        let mut vx = vec![0.0; N2];
        let mut vy = vec![0.0; N2];
        for j in 0..CELLS {
            for i in 1..N - 1 {
                vx[idx(i, j)] = (((i * 37 + j * 11) % 13) as f64 / 13.0) - 0.5;
            }
        }
        for j in 1..N - 1 {
            for i in 0..CELLS {
                vy[idx(i, j)] = (((i * 17 + j * 29) % 11) as f64 / 11.0) - 0.5;
            }
        }
        let mut sum = 0.0;
        for j in 0..CELLS {
            for i in 0..CELLS {
                sum += (vx[idx(i + 1, j)] - vx[idx(i, j)]
                    + vy[idx(i, j + 1)]
                    - vy[idx(i, j)])
                    / h;
            }
        }
        assert!(sum.abs() < 1e-9, "divergence mean {sum:e}");
        let before = max_divergence(&vx, &vy, h);
        let (_, residual) = project(&mut vx, &mut vy, h).unwrap();
        let after = max_divergence(&vx, &vy, h);
        assert!(after < before * 1e-3, "after {after:e} before {before:e}");
        assert!(residual < 1e-5);
    }

    #[test]
    fn projection_reports_sweep_exhaustion() {
        let h = dx();
        let (mut vx, mut vy) = analytic_field();
        match project_with(&mut vx, &mut vy, h, 1) {
            Err(StepError::ProjectionDidNotConverge { sweeps, .. }) => assert_eq!(sweeps, 1),
            other => panic!("expected projection failure, got {other:?}"),
        }
    }

    #[test]
    fn full_step_divergence_is_small_over_every_cell() {
        let model = Fluid2D;
        let p = Params::new();
        let (vx, vy) = analytic_field();
        let h = dx();
        let before = max_divergence(&vx, &vy, h);
        let n2 = N2;
        let mut y = vec![0.0; 3 * n2];
        y[..n2].copy_from_slice(&vx);
        y[n2..2 * n2].copy_from_slice(&vy);
        for j in 0..CELLS {
            for i in 0..CELLS {
                y[2 * n2 + idx(i, j)] = 0.2;
            }
        }
        let cfg = SolverConfig {
            dt: 0.002,
            ..Default::default()
        };
        let mut state = SolverState::default();
        let report = model.step(0.0, &mut y, &p, &cfg, &mut state).unwrap();
        assert!(report.residual.unwrap() < 1e-5);

        // Normal walls and padding are zero.
        for j in 0..CELLS {
            assert_eq!(y[idx(0, j)], 0.0);
            assert_eq!(y[idx(N - 1, j)], 0.0);
        }
        for i in 0..CELLS {
            assert_eq!(y[n2 + idx(i, 0)], 0.0);
            assert_eq!(y[n2 + idx(i, N - 1)], 0.0);
        }
        let divergence = max_divergence(&y[..n2], &y[n2..2 * n2], h);
        let obs = model.observables(0.0, &y, &p);
        println!(
            "full step divergence {before:e} -> {divergence:e}; wall slip {}",
            obs.values["wall_slip"]
        );
        assert!(divergence < 1e-4, "divergence {divergence:e}");
        assert!(
            divergence < before * 0.05,
            "divergence {divergence:e} before {before:e}"
        );
        assert!(obs.values["wall_slip"] < 1e-9);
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
            obs.values["divergence"] < 1e-4,
            "divergence {}",
            obs.values["divergence"]
        );
        assert!(obs.values["wall_slip"] < 1e-9);
    }
}
