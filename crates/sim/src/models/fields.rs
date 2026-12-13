use crate::model::{Field2D, Frame, Model, ModelInfo, Observables, Palette, ParamDef, Params};

const WAVE1_N: usize = 160;
const GRID_N: usize = 44;
const QUANTUM_N: usize = 192;

fn grid_index(i: usize, j: usize, n: usize) -> usize {
    j * n + i
}

fn field_from_grid(
    values: &[f64],
    n: usize,
    domain: f64,
) -> Field2D {
    Field2D {
        nx: n,
        ny: n,
        xmin: -domain,
        xmax: domain,
        ymin: -domain,
        ymax: domain,
        values: values.to_vec(),
        palette: Palette::BlueWhiteRed,
    }
}

pub struct Wave1D;

const WAVE1_PARAMS: &[ParamDef] = &[
    ParamDef::new("c", "wave speed", 1.0, 0.1, 5.0, 0.05, "m/s"),
    ParamDef::new("damping", "damping", 0.02, 0.0, 0.5, 0.005, "1/s"),
    ParamDef::new("width", "pulse width", 0.12, 0.02, 0.5, 0.01, "m"),
];

impl Model for Wave1D {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "waves.wave1d",
            name: "Wave on a string",
            category: "Waves and oscillations",
            description: "Finite-difference wave equation with fixed ends and a Gaussian pulse.",
            state_names: &["displacement", "velocity"],
            params: WAVE1_PARAMS,
        }
    }

    fn initial(&self, p: &Params) -> Vec<f64> {
        let width = p.get_or("width", 0.12).max(1e-3);
        let mut y = vec![0.0; WAVE1_N * 2];
        for i in 0..WAVE1_N {
            let x = -1.0 + 2.0 * i as f64 / (WAVE1_N - 1) as f64;
            y[i] = (-(x / width) * (x / width)).exp();
        }
        y
    }

    fn derivative(&self, _t: f64, y: &[f64], p: &Params, dy: &mut [f64]) {
        let c = p.get_or("c", 1.0);
        let damping = p.get_or("damping", 0.02);
        let dx = 2.0 / (WAVE1_N - 1) as f64;
        let n = WAVE1_N;
        dy[0] = 0.0;
        dy[n - 1] = 0.0;
        for i in 1..n - 1 {
            let lap = (y[i - 1] - 2.0 * y[i] + y[i + 1]) / (dx * dx);
            dy[i] = y[n + i];
            dy[n + i] = c * c * lap - damping * y[n + i];
        }
        dy[n] = 0.0;
        dy[2 * n - 1] = 0.0;
    }

    fn observables(&self, _t: f64, y: &[f64], p: &Params) -> Observables {
        let c = p.get_or("c", 1.0);
        let dx = 2.0 / (WAVE1_N - 1) as f64;
        let n = WAVE1_N;
        let mut kinetic = 0.0;
        let mut potential = 0.0;
        for i in 0..n {
            kinetic += 0.5 * y[n + i] * y[n + i] * dx;
            if i + 1 < n {
                let d = (y[i + 1] - y[i]) / dx;
                potential += 0.5 * c * c * d * d * dx;
            }
        }
        let mut obs = Observables::with_energy(kinetic + potential);
        obs.set("max_displacement", y[..n].iter().fold(0.0_f64, |a, b| a.max(b.abs())));
        obs
    }

    fn render(&self, _t: f64, y: &[f64], pad: &Params) -> Frame {
        let mut f = Frame::default();
        let c = [199, 68, 64];
        for i in 0..WAVE1_N - 1 {
            let x0 = -1.0 + 2.0 * i as f64 / (WAVE1_N - 1) as f64;
            let x1 = -1.0 + 2.0 * (i + 1) as f64 / (WAVE1_N - 1) as f64;
            f.line([x0, y[i], 0.0], [x1, y[i + 1], 0.0], c, 1.8);
        }
        f.bounds = Some(([-1.1, -1.2, -1.0], [1.1, 1.2, 1.0]));
        let _ = pad;
        f
    }
}

pub struct Wave2D;

const WAVE2_PARAMS: &[ParamDef] = &[
    ParamDef::new("c", "wave speed", 1.0, 0.1, 5.0, 0.05, "m/s"),
    ParamDef::new("damping", "damping", 0.03, 0.0, 0.5, 0.005, "1/s"),
    ParamDef::new("width", "pulse width", 0.12, 0.03, 0.5, 0.01, "m"),
];

impl Model for Wave2D {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "waves.wave2d",
            name: "Two-dimensional wave",
            category: "Waves and oscillations",
            description: "2D finite-difference wave equation with fixed boundaries.",
            state_names: &["displacement", "velocity"],
            params: WAVE2_PARAMS,
        }
    }

    fn initial(&self, p: &Params) -> Vec<f64> {
        let width = p.get_or("width", 0.12).max(1e-3);
        let n = GRID_N;
        let mut u = vec![0.0; n * n * 2];
        for j in 0..n {
            let y = -1.0 + 2.0 * j as f64 / (n - 1) as f64;
            for i in 0..n {
                let x = -1.0 + 2.0 * i as f64 / (n - 1) as f64;
                u[grid_index(i, j, n)] = (-(x * x + y * y) / (width * width)).exp();
            }
        }
        u
    }

    fn derivative(&self, _t: f64, y: &[f64], p: &Params, dy: &mut [f64]) {
        let c = p.get_or("c", 1.0);
        let damping = p.get_or("damping", 0.03);
        let n = GRID_N;
        let dx = 2.0 / (n - 1) as f64;
        dy.fill(0.0);
        for j in 1..n - 1 {
            for i in 1..n - 1 {
                let k = grid_index(i, j, n);
                let lap = (y[k - 1] + y[k + 1] + y[k - n] + y[k + n] - 4.0 * y[k])
                    / (dx * dx);
                dy[k] = y[n * n + k];
                dy[n * n + k] = c * c * lap - damping * y[n * n + k];
            }
        }
    }

    fn observables(&self, _t: f64, y: &[f64], p: &Params) -> Observables {
        let n = GRID_N;
        let c = p.get_or("c", 1.0);
        let dx = 2.0 / (n - 1) as f64;
        let mut energy = 0.0;
        for j in 1..n - 1 {
            for i in 1..n - 1 {
                let k = grid_index(i, j, n);
                let gx = (y[k + 1] - y[k - 1]) / (2.0 * dx);
                let gy = (y[k + n] - y[k - n]) / (2.0 * dx);
                energy += 0.5 * (y[n * n + k] * y[n * n + k] + c * c * (gx * gx + gy * gy))
                    * dx
                    * dx;
            }
        }
        let mut obs = Observables::with_energy(energy);
        let max = y[..n * n].iter().fold(0.0_f64, |a, b| a.max(b.abs()));
        obs.set("max_displacement", max);
        obs
    }

    fn render(&self, _t: f64, y: &[f64], _p: &Params) -> Frame {
        let mut f = Frame::default();
        f.field(field_from_grid(&y[..GRID_N * GRID_N], GRID_N, 1.0));
        f.bounds = Some(([-1.1, -1.1, -1.0], [1.1, 1.1, 1.0]));
        f
    }
}

pub struct Heat2D;

const HEAT_PARAMS: &[ParamDef] = &[
    ParamDef::new("alpha", "diffusivity", 0.08, 0.001, 1.0, 0.001, "m²/s"),
    ParamDef::new("width", "hot spot width", 0.16, 0.03, 0.6, 0.01, "m"),
];

impl Model for Heat2D {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "thermo.heat2d",
            name: "Heat diffusion",
            category: "Thermodynamics",
            description: "2D heat equation with a hot spot and fixed cold boundaries.",
            state_names: &["temperature"],
            params: HEAT_PARAMS,
        }
    }

    fn initial(&self, p: &Params) -> Vec<f64> {
        let width = p.get_or("width", 0.16).max(1e-3);
        let n = GRID_N;
        let mut t = vec![0.0; n * n];
        for j in 0..n {
            let y = -1.0 + 2.0 * j as f64 / (n - 1) as f64;
            for i in 0..n {
                let x = -1.0 + 2.0 * i as f64 / (n - 1) as f64;
                t[grid_index(i, j, n)] = (-(x * x + y * y) / (width * width)).exp();
            }
        }
        t
    }

    fn derivative(&self, _t: f64, y: &[f64], p: &Params, dy: &mut [f64]) {
        let alpha = p.get_or("alpha", 0.08);
        let n = GRID_N;
        let dx = 2.0 / (n - 1) as f64;
        dy.fill(0.0);
        for j in 1..n - 1 {
            for i in 1..n - 1 {
                let k = grid_index(i, j, n);
                dy[k] = alpha
                    * (y[k - 1] + y[k + 1] + y[k - n] + y[k + n] - 4.0 * y[k])
                    / (dx * dx);
            }
        }
    }

    fn observables(&self, _t: f64, y: &[f64], _p: &Params) -> Observables {
        let mut obs = Observables::default();
        let min = y.iter().copied().fold(f64::INFINITY, f64::min);
        let max = y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        obs.set("min_temperature", min);
        obs.set("max_temperature", max);
        let mean = y.iter().sum::<f64>() / y.len() as f64;
        obs.set("mean_temperature", mean);
        obs
    }

    fn render(&self, _t: f64, y: &[f64], _p: &Params) -> Frame {
        let mut f = Frame::default();
        let mut field = field_from_grid(y, GRID_N, 1.0);
        field.palette = Palette::Heat;
        f.field(field);
        f.bounds = Some(([-1.1, -1.1, -1.0], [1.1, 1.1, 1.0]));
        f
    }
}

/// Scalar dye advected by a fixed swirling velocity field.
pub struct Vortex2D;

const VORTEX_PARAMS: &[ParamDef] = &[
    ParamDef::new("speed", "flow speed", 1.4, 0.0, 5.0, 0.05, "m/s"),
    ParamDef::new("diffusion", "diffusion", 0.003, 0.0, 0.1, 0.0005, "m²/s"),
    ParamDef::new("damping", "damping", 0.01, 0.0, 0.5, 0.005, "1/s"),
];

impl Model for Vortex2D {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "fluids.vortex2d",
            name: "Vortex advection",
            category: "Fluid mechanics",
            description: "Dye transported by a prescribed swirling velocity field.",
            state_names: &["dye"],
            params: VORTEX_PARAMS,
        }
    }

    fn initial(&self, _p: &Params) -> Vec<f64> {
        let n = GRID_N;
        let mut c = vec![0.0; n * n];
        for j in 0..n {
            let y = -1.0 + 2.0 * j as f64 / (n - 1) as f64;
            for i in 0..n {
                let x = -1.0 + 2.0 * i as f64 / (n - 1) as f64;
                c[grid_index(i, j, n)] = (-((x - 0.45).powi(2) + (y - 0.1).powi(2)) / 0.03).exp();
            }
        }
        c
    }

    fn derivative(&self, _t: f64, y: &[f64], p: &Params, dy: &mut [f64]) {
        let speed = p.get_or("speed", 1.4);
        let diffuse = p.get_or("diffusion", 0.003);
        let damping = p.get_or("damping", 0.01);
        let n = GRID_N;
        let dx = 2.0 / (n - 1) as f64;
        dy.fill(0.0);
        for j in 1..n - 1 {
            for i in 1..n - 1 {
                let x = -1.0 + 2.0 * i as f64 / (n - 1) as f64;
                let yv = -1.0 + 2.0 * j as f64 / (n - 1) as f64;
                let u = -speed * yv;
                let v = speed * x;
                let k = grid_index(i, j, n);
                let dcx = if u >= 0.0 {
                    (y[k] - y[k - 1]) / dx
                } else {
                    (y[k + 1] - y[k]) / dx
                };
                let dcy = if v >= 0.0 {
                    (y[k] - y[k - n]) / dx
                } else {
                    (y[k + n] - y[k]) / dx
                };
                let lap = (y[k - 1] + y[k + 1] + y[k - n] + y[k + n] - 4.0 * y[k]) / (dx * dx);
                dy[k] = -u * dcx - v * dcy + diffuse * lap - damping * y[k];
            }
        }
    }

    fn observables(&self, _t: f64, y: &[f64], _p: &Params) -> Observables {
        let mut obs = Observables::default();
        let mass = y.iter().sum::<f64>() / y.len() as f64;
        obs.set("mean_dye", mass);
        obs.set("max_dye", y.iter().copied().fold(0.0_f64, f64::max));
        obs
    }

    fn render(&self, _t: f64, y: &[f64], _p: &Params) -> Frame {
        let mut f = Frame::default();
        let mut field = field_from_grid(y, GRID_N, 1.0);
        field.palette = Palette::Viridis;
        f.field(field);
        f.bounds = Some(([-1.1, -1.1, -1.0], [1.1, 1.1, 1.0]));
        f
    }
}

/// One-dimensional time-dependent Schrödinger equation with a rectangular barrier.
pub struct Quantum1D;

const QUANTUM_PARAMS: &[ParamDef] = &[
    ParamDef::new("barrier", "barrier height", 200.0, 0.0, 2000.0, 5.0, "E"),
    ParamDef::new("barrier_width", "barrier width", 0.06, 0.0, 0.4, 0.005, "m"),
    ParamDef::new("k0", "initial momentum", 40.0, 0.0, 120.0, 1.0, "1/m"),
    ParamDef::new("sigma", "packet width", 0.06, 0.02, 0.25, 0.005, "m"),
];

impl Model for Quantum1D {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "quantum.schrodinger1d",
            name: "Quantum wave packet",
            category: "Quantum mechanics",
            description: "1D Schrödinger equation with a rectangular potential barrier.",
            state_names: &["real ψ", "imag ψ"],
            params: QUANTUM_PARAMS,
        }
    }

    fn initial(&self, p: &Params) -> Vec<f64> {
        let n = QUANTUM_N;
        let k0 = p.get_or("k0", 40.0);
        let sigma = p.get_or("sigma", 0.06).max(1e-3);
        let x0 = -0.35;
        let mut y = vec![0.0; n * 2];
        let mut norm = 0.0;
        for i in 0..n {
            let x = -1.0 + 2.0 * i as f64 / (n - 1) as f64;
            let env = (-((x - x0) / sigma).powi(2) * 0.5).exp();
            let phase = k0 * x;
            let re = env * phase.cos();
            let im = env * phase.sin();
            y[i] = re;
            y[n + i] = im;
            norm += re * re + im * im;
        }
        norm = (norm * 2.0 / (n - 1) as f64).sqrt().max(1e-12);
        for v in &mut y {
            *v /= norm;
        }
        y
    }

    fn derivative(&self, _t: f64, y: &[f64], p: &Params, dy: &mut [f64]) {
        let n = QUANTUM_N;
        let dx = 2.0 / (n - 1) as f64;
        let barrier = p.get_or("barrier", 200.0);
        let bw = p.get_or("barrier_width", 0.06);
        dy.fill(0.0);
        for i in 1..n - 1 {
            let x = -1.0 + 2.0 * i as f64 / (n - 1) as f64;
            let v = if x.abs() <= bw * 0.5 { barrier } else { 0.0 };
            let hr = -0.5 * (y[i - 1] - 2.0 * y[i] + y[i + 1]) / (dx * dx) + v * y[i];
            let hi = -0.5 * (y[n + i - 1] - 2.0 * y[n + i] + y[n + i + 1]) / (dx * dx)
                + v * y[n + i];
            dy[i] = hi;
            dy[n + i] = -hr;
        }
    }

    fn observables(&self, _t: f64, y: &[f64], _p: &Params) -> Observables {
        let n = QUANTUM_N;
        let dx = 2.0 / (n - 1) as f64;
        let mut norm = 0.0;
        let mut left = 0.0;
        let mut right = 0.0;
        for i in 0..n {
            let x = -1.0 + 2.0 * i as f64 / (n - 1) as f64;
            let p = y[i] * y[i] + y[n + i] * y[n + i];
            norm += p * dx;
            if x < 0.0 {
                left += p * dx;
            } else {
                right += p * dx;
            }
        }
        let mut obs = Observables::default();
        obs.set("norm", norm);
        obs.set("left_probability", left);
        obs.set("right_probability", right);
        obs
    }

    fn render(&self, _t: f64, y: &[f64], _p: &Params) -> Frame {
        let mut f = Frame::default();
        let n = QUANTUM_N;
        let dx = 2.0 / (n - 1) as f64;
        let scale = 1.0 / dx.max(1e-6) * 0.12;
        for i in 0..n - 1 {
            let x0 = -1.0 + 2.0 * i as f64 / (n - 1) as f64;
            let x1 = x0 + dx;
            let p0 = (y[i] * y[i] + y[n + i] * y[n + i]) * scale;
            let p1 = (y[i + 1] * y[i + 1] + y[n + i + 1] * y[n + i + 1]) * scale;
            f.line([x0, p0, 0.0], [x1, p1, 0.0], [96, 66, 166], 1.6);
        }
        f.bounds = Some(([-1.1, -0.1, -1.0], [1.1, 2.5, 1.0]));
        f
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::{step, SolverConfig, SolverKind};

    fn integrate(model: &dyn Model, p: &Params, t_end: f64, dt: f64) -> (Vec<f64>, f64) {
        let mut y = model.initial(p);
        let mut t = 0.0;
        let cfg = SolverConfig {
            kind: SolverKind::Rk4,
            dt,
            ..Default::default()
        };
        while t < t_end {
            t += step(model, t, &mut y, p, &cfg, &mut Default::default())
                .unwrap()
                .h;
        }
        (y, t)
    }

    #[test]
    fn wave1d_energy_is_bounded() {
        let model = Wave1D;
        let mut p = Params::new();
        p.set("damping", 0.0);
        let y0 = model.initial(&p);
        let e0 = model.observables(0.0, &y0, &p).energy.unwrap();
        let (y, t) = integrate(&model, &p, 1.0, 0.0005);
        let e1 = model.observables(t, &y, &p).energy.unwrap();
        assert!((e1 - e0).abs() < 0.02, "wave energy drift {}", (e1 - e0).abs());
    }

    #[test]
    fn wave2d_stays_finite() {
        let model = Wave2D;
        let p = Params::new();
        let (y, _t) = integrate(&model, &p, 0.05, 0.0005);
        assert!(y.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn heat_decays() {
        let model = Heat2D;
        let p = Params::new();
        let y0 = model.initial(&p);
        let m0 = model.observables(0.0, &y0, &p).values["mean_temperature"];
        let (y, t) = integrate(&model, &p, 0.5, 0.001);
        let m1 = model.observables(t, &y, &p).values["mean_temperature"];
        assert!(m1 < m0, "heat did not diffuse: {m0} -> {m1}");
    }

    #[test]
    fn quantum2d_norm_is_conserved() {
        let model = Quantum2D;
        let p = Params::new();
        let y0 = model.initial(&p);
        let n0 = model.observables(0.0, &y0, &p).values["norm"];
        let (y, t) = integrate(&model, &p, 0.002, 0.0001);
        let n1 = model.observables(t, &y, &p).values["norm"];
        assert!((n1 - n0).abs() < 1e-3, "2D norm drift {}", (n1 - n0).abs());
    }

    #[test]
    fn quantum_norm_is_conserved() {
        let model = Quantum1D;
        let p = Params::new();
        let y0 = model.initial(&p);
        let n0 = model.observables(0.0, &y0, &p).values["norm"];
        let (y, t) = integrate(&model, &p, 0.002, 0.00005);
        let n1 = model.observables(t, &y, &p).values["norm"];
        assert!((n1 - n0).abs() < 1e-4, "norm drift {}", (n1 - n0).abs());
    }
}

/// Two-dimensional time-dependent Schrödinger equation in a harmonic trap.
pub struct Quantum2D;

const QUANTUM2_N: usize = 36;

const QUANTUM2_PARAMS: &[ParamDef] = &[
    ParamDef::new("trap", "trap strength", 4.0, 0.0, 20.0, 0.1, ""),
    ParamDef::new("k0", "initial momentum", 8.0, 0.0, 30.0, 0.5, "1/m"),
    ParamDef::new("sigma", "packet width", 0.12, 0.04, 0.3, 0.005, "m"),
];

impl Model for Quantum2D {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "quantum.schrodinger2d",
            name: "Quantum 2D packet",
            category: "Quantum mechanics",
            description: "2D time-dependent Schrödinger equation in a harmonic trap.",
            state_names: &["real ψ", "imag ψ"],
            params: QUANTUM2_PARAMS,
        }
    }

    fn initial(&self, p: &Params) -> Vec<f64> {
        let n = QUANTUM2_N;
        let sigma = p.get_or("sigma", 0.12).max(1e-3);
        let k0 = p.get_or("k0", 8.0);
        let mut y = vec![0.0; n * n * 2];
        let mut norm = 0.0;
        for j in 0..n {
            let yv = -1.0 + 2.0 * j as f64 / (n - 1) as f64;
            for i in 0..n {
                let x = -1.0 + 2.0 * i as f64 / (n - 1) as f64;
                let k = grid_index(i, j, n);
                let env = (-((x + 0.35).powi(2) + yv * yv) / (2.0 * sigma * sigma)).exp();
                let phase = k0 * x;
                y[k] = env * phase.cos();
                y[n * n + k] = env * phase.sin();
                norm += env * env;
            }
        }
        norm = (norm * 4.0 / ((n - 1) * (n - 1)) as f64).sqrt().max(1e-12);
        for v in &mut y {
            *v /= norm;
        }
        y
    }

    fn derivative(&self, _t: f64, y: &[f64], p: &Params, dy: &mut [f64]) {
        let n = QUANTUM2_N;
        let n2 = n * n;
        let dx = 2.0 / (n - 1) as f64;
        let trap = p.get_or("trap", 4.0);
        dy.fill(0.0);
        for j in 1..n - 1 {
            let yv = -1.0 + 2.0 * j as f64 / (n - 1) as f64;
            for i in 1..n - 1 {
                let x = -1.0 + 2.0 * i as f64 / (n - 1) as f64;
                let k = grid_index(i, j, n);
                let v = 0.5 * trap * (x * x + yv * yv);
                let lap_r =
                    (y[k - 1] - 2.0 * y[k] + y[k + 1] + y[k - n] - 2.0 * y[k] + y[k + n])
                        / (dx * dx);
                let lap_i = (y[n2 + k - 1] - 2.0 * y[n2 + k]
                    + y[n2 + k + 1]
                    + y[n2 + k - n]
                    - 2.0 * y[n2 + k]
                    + y[n2 + k + n])
                    / (dx * dx);
                let hr = -0.5 * lap_r + v * y[k];
                let hi = -0.5 * lap_i + v * y[n2 + k];
                dy[k] = hi;
                dy[n2 + k] = -hr;
            }
        }
    }

    fn observables(&self, _t: f64, y: &[f64], _p: &Params) -> Observables {
        let n = QUANTUM2_N;
        let n2 = n * n;
        let dx = 2.0 / (n - 1) as f64;
        let mut norm = 0.0;
        let mut maxp = 0.0_f64;
        for k in 0..n2 {
            let p = y[k] * y[k] + y[n2 + k] * y[n2 + k];
            norm += p * dx * dx;
            maxp = maxp.max(p);
        }
        let mut obs = Observables::default();
        obs.set("norm", norm);
        obs.set("max_probability", maxp);
        obs
    }

    fn render(&self, _t: f64, y: &[f64], _p: &Params) -> Frame {
        let n = QUANTUM2_N;
        let n2 = n * n;
        let mut values = vec![0.0; n2];
        for k in 0..n2 {
            values[k] = y[k] * y[k] + y[n2 + k] * y[n2 + k];
        }
        let mut f = Frame::default();
        let mut field = field_from_grid(&values, n, 1.0);
        field.palette = Palette::Viridis;
        f.field(field);
        f.bounds = Some(([-1.05, -1.05, -1.0], [1.05, 1.05, 1.0]));
        f
    }
}
