use crate::model::{Field2D, Frame, Model, ModelInfo, Observables, Palette, ParamDef, Params};
use crate::solver::SolverConfig;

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

    fn step(&self, _t: f64, y: &mut [f64], p: &Params, cfg: &SolverConfig) -> f64 {
        let dt = cfg.clamped_dt().min(p.get_or("dt", 0.002).max(1e-6));
        let n2 = N * N;
        let visc = p.get_or("viscosity", 0.0005);
        let dye_diff = p.get_or("dye_diffusion", 0.0008);
        let dx = 2.0 / (N - 1) as f64;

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

        // Pressure projection.
        let mut div = vec![0.0; n2];
        for j in 1..N - 1 {
            for i in 1..N - 1 {
                let k = idx(i, j);
                div[k] = 0.5 * (vx[k + 1] - vx[k - 1] + vy[k + N] - vy[k - N]) / dx;
            }
        }
        let mut pressure = vec![0.0; n2];
        for _ in 0..24 {
            for j in 1..N - 1 {
                for i in 1..N - 1 {
                    let k = idx(i, j);
                    pressure[k] = (pressure[k - 1]
                        + pressure[k + 1]
                        + pressure[k - N]
                        + pressure[k + N]
                        - div[k] * dx * dx)
                        * 0.25;
                }
            }
        }
        for j in 1..N - 1 {
            for i in 1..N - 1 {
                let k = idx(i, j);
                vx[k] -= 0.5 * (pressure[k + 1] - pressure[k - 1]) / dx;
                vy[k] -= 0.5 * (pressure[k + N] - pressure[k - N]) / dx;
            }
        }

        // Walls.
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

        y[..n2].copy_from_slice(&vx);
        y[n2..2 * n2].copy_from_slice(&vy);
        y[2 * n2..].copy_from_slice(&dye);
        dt
    }

    fn observables(&self, _t: f64, y: &[f64], _p: &Params) -> Observables {
        let n2 = N * N;
        let dx = 2.0 / (N - 1) as f64;
        let mut kinetic = 0.0;
        let mut divergence = 0.0_f64;
        for j in 1..N - 1 {
            for i in 1..N - 1 {
                let k = idx(i, j);
                let vx = y[k];
                let vy = y[n2 + k];
                kinetic += 0.5 * (vx * vx + vy * vy) * dx * dx;
                let d = 0.5 * (y[k + 1] - y[k - 1] + y[n2 + k + N] - y[n2 + k - N]) / dx;
                divergence = divergence.max(d.abs());
            }
        }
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
        for _ in 0..100 {
            t += model.step(t, &mut y, &p, &cfg);
        }
        assert!(y.iter().all(|v| v.is_finite()));
        let obs = model.observables(t, &y, &p);
        assert!(obs.values["max_dye"] > 0.0);
        println!("divergence = {}", obs.values["divergence"]);
        assert!(obs.values["divergence"] < 5.0);
    }
}
