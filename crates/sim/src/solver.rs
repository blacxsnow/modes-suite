use crate::model::{Model, Params};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SolverKind {
    Rk4,
    Euler,
    Rk45,
    VelocityVerlet,
    SymplecticEuler,
    Leapfrog,
    ImplicitEuler,
    ImplicitMidpoint,
}

impl SolverKind {
    pub fn label(self) -> &'static str {
        match self {
            SolverKind::Rk4 => "RK4",
            SolverKind::Euler => "Euler",
            SolverKind::Rk45 => "RK45 adaptive",
            SolverKind::VelocityVerlet => "Velocity Verlet",
            SolverKind::SymplecticEuler => "Symplectic Euler",
            SolverKind::Leapfrog => "Leapfrog",
            SolverKind::ImplicitEuler => "Implicit Euler",
            SolverKind::ImplicitMidpoint => "Implicit midpoint",
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct SolverConfig {
    pub kind: SolverKind,
    pub dt: f64,
    pub tolerance: f64,
    pub min_dt: f64,
    pub max_dt: f64,
}

impl Default for SolverConfig {
    fn default() -> Self {
        Self {
            kind: SolverKind::Rk4,
            dt: 0.01,
            tolerance: 1e-6,
            min_dt: 1e-6,
            max_dt: 0.1,
        }
    }
}

impl SolverConfig {
    pub fn clamped_dt(&self) -> f64 {
        self.dt.clamp(self.min_dt, self.max_dt)
    }
}

/// Advance one step. Returns the actual step size used (useful for adaptive
/// solvers).
pub fn step<M: Model + ?Sized>(
    model: &M,
    t: f64,
    y: &mut [f64],
    params: &Params,
    cfg: &SolverConfig,
) -> f64 {
    match cfg.kind {
        SolverKind::Euler => {
            let h = cfg.clamped_dt();
            euler(model, t, y, params, h);
            h
        }
        SolverKind::Rk4 => {
            let h = cfg.clamped_dt();
            rk4(model, t, y, params, h);
            h
        }
        SolverKind::Rk45 => rk45_adaptive(model, t, y, params, cfg),
        SolverKind::VelocityVerlet | SolverKind::Leapfrog => {
            let h = cfg.clamped_dt();
            velocity_verlet(model, t, y, params, h);
            h
        }
        SolverKind::SymplecticEuler => {
            let h = cfg.clamped_dt();
            symplectic_euler(model, t, y, params, h);
            h
        }
        SolverKind::ImplicitEuler => {
            let h = cfg.clamped_dt();
            implicit_step(model, t, y, params, h, false);
            h
        }
        SolverKind::ImplicitMidpoint => {
            let h = cfg.clamped_dt();
            implicit_step(model, t, y, params, h, true);
            h
        }
    }
}

fn velocity_verlet<M: Model + ?Sized>(model: &M, t: f64, y: &mut [f64], p: &Params, h: f64) {
    let Some(nq) = model.second_order() else {
        rk4(model, t, y, p, h);
        return;
    };
    let n = y.len();
    if n != 2 * nq {
        rk4(model, t, y, p, h);
        return;
    }
    let mut dy = vec![0.0; n];
    model.derivative(t, y, p, &mut dy);
    for i in 0..nq {
        y[nq + i] += 0.5 * h * dy[nq + i];
    }
    for i in 0..nq {
        y[i] += h * y[nq + i];
    }
    model.derivative(t + h, y, p, &mut dy);
    for i in 0..nq {
        y[nq + i] += 0.5 * h * dy[nq + i];
    }
}

fn symplectic_euler<M: Model + ?Sized>(model: &M, t: f64, y: &mut [f64], p: &Params, h: f64) {
    let Some(nq) = model.second_order() else {
        euler(model, t, y, p, h);
        return;
    };
    let n = y.len();
    if n != 2 * nq {
        euler(model, t, y, p, h);
        return;
    }
    let mut dy = vec![0.0; n];
    model.derivative(t, y, p, &mut dy);
    for i in 0..nq {
        y[nq + i] += h * dy[nq + i];
    }
    for i in 0..nq {
        y[i] += h * y[nq + i];
    }
}

fn implicit_step<M: Model + ?Sized>(
    model: &M,
    t: f64,
    y: &mut [f64],
    p: &Params,
    h: f64,
    midpoint: bool,
) {
    let n = y.len();
    let mut z = y.to_vec();
    let mut f = vec![0.0; n];
    let mut f2 = vec![0.0; n];
    let mut base = vec![0.0; n];
    let mut jac = vec![vec![0.0; n]; n];
    let eps = 1e-7;
    for _ in 0..12 {
        if midpoint {
            for i in 0..n {
                base[i] = 0.5 * (y[i] + z[i]);
            }
            model.derivative(t + 0.5 * h, &base, p, &mut f);
        } else {
            model.derivative(t + h, &z, p, &mut f);
        }
        let mut residual = vec![0.0; n];
        for i in 0..n {
            residual[i] = z[i] - y[i] - h * f[i];
        }
        let err = residual.iter().fold(0.0_f64, |a, b| a.max(b.abs()));
        if err < 1e-10 {
            break;
        }
        for j in 0..n {
            let old = z[j];
            z[j] = old + eps;
            if midpoint {
                for i in 0..n {
                    base[i] = 0.5 * (y[i] + z[i]);
                }
                model.derivative(t + 0.5 * h, &base, p, &mut f2);
            } else {
                model.derivative(t + h, &z, p, &mut f2);
            }
            z[j] = old;
            let scale = if midpoint { 0.5 } else { 1.0 };
            for i in 0..n {
                jac[i][j] = if i == j { 1.0 } else { 0.0 } - h * scale * (f2[i] - f[i]) / eps;
            }
        }
        let delta = num::solve_linear(jac.clone(), residual.iter().map(|v| -v).collect());
        for i in 0..n {
            z[i] += delta[i];
        }
    }
    y.copy_from_slice(&z);
}

fn euler<M: Model + ?Sized>(model: &M, t: f64, y: &mut [f64], p: &Params, h: f64) {
    let mut dy = vec![0.0; y.len()];
    model.derivative(t, y, p, &mut dy);
    for (yi, di) in y.iter_mut().zip(dy) {
        *yi += h * di;
    }
}

fn rk4<M: Model + ?Sized>(model: &M, t: f64, y: &mut [f64], p: &Params, h: f64) {
    let n = y.len();
    let mut k1 = vec![0.0; n];
    let mut k2 = vec![0.0; n];
    let mut k3 = vec![0.0; n];
    let mut k4 = vec![0.0; n];
    let mut tmp = vec![0.0; n];

    model.derivative(t, y, p, &mut k1);
    for i in 0..n {
        tmp[i] = y[i] + 0.5 * h * k1[i];
    }
    model.derivative(t + 0.5 * h, &tmp, p, &mut k2);
    for i in 0..n {
        tmp[i] = y[i] + 0.5 * h * k2[i];
    }
    model.derivative(t + 0.5 * h, &tmp, p, &mut k3);
    for i in 0..n {
        tmp[i] = y[i] + h * k3[i];
    }
    model.derivative(t + h, &tmp, p, &mut k4);
    for i in 0..n {
        y[i] += h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
    }
}

/// Dormand-Prince 5(4) adaptive step. Returns the accepted step size.
fn rk45_adaptive<M: Model + ?Sized>(model: &M, t: f64, y: &mut [f64], p: &Params, cfg: &SolverConfig) -> f64 {
    let n = y.len();
    let mut h = cfg.clamped_dt();
    let mut k = vec![vec![0.0; n]; 7];
    let mut trial = vec![0.0; n];
    let mut y5 = vec![0.0; n];
    let mut y4 = vec![0.0; n];

    loop {
        model.derivative(t, y, p, &mut k[0]);
        for i in 0..n {
            trial[i] = y[i] + h * (1.0 / 5.0) * k[0][i];
        }
        model.derivative(t + h / 5.0, &trial, p, &mut k[1]);
        for i in 0..n {
            trial[i] = y[i] + h * (3.0 / 40.0 * k[0][i] + 9.0 / 40.0 * k[1][i]);
        }
        model.derivative(t + 3.0 * h / 10.0, &trial, p, &mut k[2]);
        for i in 0..n {
            trial[i] = y[i]
                + h * (44.0 / 45.0 * k[0][i] - 56.0 / 15.0 * k[1][i] + 32.0 / 9.0 * k[2][i]);
        }
        model.derivative(t + 4.0 * h / 5.0, &trial, p, &mut k[3]);
        for i in 0..n {
            trial[i] = y[i]
                + h * (19372.0 / 6561.0 * k[0][i] - 25360.0 / 2187.0 * k[1][i]
                    + 64448.0 / 6561.0 * k[2][i]
                    - 212.0 / 729.0 * k[3][i]);
        }
        model.derivative(t + 8.0 * h / 9.0, &trial, p, &mut k[4]);
        for i in 0..n {
            trial[i] = y[i]
                + h * (9017.0 / 3168.0 * k[0][i] - 355.0 / 33.0 * k[1][i]
                    + 46732.0 / 5247.0 * k[2][i]
                    + 49.0 / 176.0 * k[3][i]
                    - 5103.0 / 18656.0 * k[4][i]);
        }
        model.derivative(t + h, &trial, p, &mut k[5]);
        for i in 0..n {
            y5[i] = y[i]
                + h * (35.0 / 384.0 * k[0][i] + 500.0 / 1113.0 * k[2][i]
                    + 125.0 / 192.0 * k[3][i]
                    - 2187.0 / 6784.0 * k[4][i]
                    + 11.0 / 84.0 * k[5][i]);
        }
        model.derivative(t + h, &y5, p, &mut k[6]);
        for i in 0..n {
            y4[i] = y[i]
                + h * (5179.0 / 57600.0 * k[0][i] + 7571.0 / 16695.0 * k[2][i]
                    + 393.0 / 640.0 * k[3][i]
                    - 92097.0 / 339200.0 * k[4][i]
                    + 187.0 / 2100.0 * k[5][i]
                    + 1.0 / 40.0 * k[6][i]);
        }

        let mut err = 0.0_f64;
        let mut scale = 0.0_f64;
        for i in 0..n {
            let e = (y5[i] - y4[i]).abs() / (cfg.tolerance + cfg.tolerance * y[i].abs());
            err = err.max(e);
            scale = scale.max(y5[i].abs());
        }
        let _ = scale;
        if err <= 1.0 || h <= cfg.min_dt {
            y.copy_from_slice(&y5);
            return h;
        }
        let shrink = (0.9 * err.powf(-0.25)).clamp(0.2, 0.9);
        h = (h * shrink).clamp(cfg.min_dt, cfg.max_dt);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Model, ModelInfo, Observables, Params};

    struct Harmonic;

    impl Model for Harmonic {
        fn info(&self) -> ModelInfo {
            ModelInfo {
                id: "test.harmonic",
                name: "Harmonic",
                category: "test",
                description: "",
                state_names: &["x", "v"],
                params: &[],
            }
        }

        fn initial(&self, _p: &Params) -> Vec<f64> {
            vec![1.0, 0.0]
        }

        fn derivative(&self, _t: f64, y: &[f64], _p: &Params, dy: &mut [f64]) {
            dy[0] = y[1];
            dy[1] = -y[0];
        }

        fn observables(&self, _t: f64, y: &[f64], _p: &Params) -> Observables {
            Observables::with_energy(0.5 * (y[0] * y[0] + y[1] * y[1]))
        }
    }

    #[test]
    fn rk4_harmonic_keeps_energy() {
        let model = Harmonic;
        let p = Params::new();
        let cfg = SolverConfig {
            kind: SolverKind::Rk4,
            dt: 0.01,
            ..Default::default()
        };
        let mut y = model.initial(&p);
        let e0 = model.observables(0.0, &y, &p).energy.unwrap();
        let mut t = 0.0;
        for _ in 0..2000 {
            t += step(&model, t, &mut y, &p, &cfg);
        }
        let e1 = model.observables(t, &y, &p).energy.unwrap();
        assert!((e1 - e0).abs() < 1e-8, "energy drift {}", (e1 - e0).abs());
    }

    #[test]
    fn rk45_matches_rk4_reference() {
        let model = Harmonic;
        let p = Params::new();
        let mut y = model.initial(&p);
        let cfg = SolverConfig {
            kind: SolverKind::Rk45,
            dt: 0.01,
            tolerance: 1e-9,
            ..Default::default()
        };
        let mut t = 0.0;
        for _ in 0..200 {
            t += step(&model, t, &mut y, &p, &cfg);
        }
        let expected = (t).cos();
        assert!((y[0] - expected).abs() < 1e-5, "x={} expected={}", y[0], expected);
    }
}
