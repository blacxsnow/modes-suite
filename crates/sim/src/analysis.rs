use crate::model::{Model, Params};
use crate::solver::{SolverConfig, SolverKind, SolverState};
use num::linalg::{solve_linear, Mat};

/// Numerical Jacobian of the model derivative at `(t, y)`.
pub fn jacobian<M: Model + ?Sized>(model: &M, t: f64, y: &[f64], p: &Params) -> Mat {
    let n = y.len();
    let mut f0 = vec![0.0; n];
    model.derivative(t, y, p, &mut f0);
    let eps = 1e-7;
    let mut out = vec![vec![0.0; n]; n];
    let mut tmp = y.to_vec();
    let mut f1 = vec![0.0; n];
    for j in 0..n {
        let old = tmp[j];
        tmp[j] = old + eps;
        model.derivative(t, &tmp, p, &mut f1);
        tmp[j] = old;
        for i in 0..n {
            out[i][j] = (f1[i] - f0[i]) / eps;
        }
    }
    out
}

/// Find a nearby equilibrium using Newton iteration on `f(y) = 0`.
pub fn equilibrium<M: Model + ?Sized>(
    model: &M,
    t: f64,
    y0: &[f64],
    p: &Params,
    tolerance: f64,
    max_iter: usize,
) -> Option<Vec<f64>> {
    let n = y0.len();
    let mut y = y0.to_vec();
    let mut f = vec![0.0; n];
    for _ in 0..max_iter {
        model.derivative(t, &y, p, &mut f);
        if f.iter().all(|v| v.abs() < tolerance) {
            return Some(y);
        }
        let jac = jacobian(model, t, &y, p);
        let delta = solve_linear(jac, f.iter().map(|v| -v).collect()).ok()?;
        for i in 0..n {
            y[i] += delta[i];
        }
    }
    model.derivative(t, &y, p, &mut f);
    if f.iter().all(|v| v.abs() < tolerance) {
        Some(y)
    } else {
        None
    }
}

/// Eigenvalues of a 2x2 real matrix.
pub fn eigen_2x2(a: f64, b: f64, c: f64, d: f64) -> [(f64, f64); 2] {
    let tr = a + d;
    let det = a * d - b * c;
    let disc = tr * tr - 4.0 * det;
    if disc >= 0.0 {
        let s = disc.sqrt();
        [((tr + s) * 0.5, 0.0), ((tr - s) * 0.5, 0.0)]
    } else {
        let s = (-disc).sqrt() * 0.5;
        [(tr * 0.5, s), (tr * 0.5, -s)]
    }
}

/// Classify a 2D equilibrium from its eigenvalues.
pub fn classify_2d(eig: [(f64, f64); 2]) -> &'static str {
    let re0 = eig[0].0;
    let re1 = eig[1].0;
    let im0 = eig[0].1;
    if im0.abs() > 1e-9 {
        if re0 > 0.0 {
            "unstable focus"
        } else if re0 < 0.0 {
            "stable focus"
        } else {
            "centre"
        }
    } else if re0 * re1 < 0.0 {
        "saddle"
    } else if re0 > 0.0 && re1 > 0.0 {
        "unstable node"
    } else if re0 < 0.0 && re1 < 0.0 {
        "stable node"
    } else {
        "degenerate"
    }
}

/// Rough largest Lyapunov exponent from two nearby trajectories.
pub fn lyapunov<M: Model + ?Sized>(
    model: &M,
    t0: f64,
    y0: &[f64],
    p: &Params,
    perturbation: f64,
    duration: f64,
    dt: f64,
    steps: usize,
) -> Option<f64> {
    let n = y0.len();
    let mut a = y0.to_vec();
    let mut b = y0.to_vec();
    b[0] += perturbation;
    let cfg = SolverConfig {
        kind: SolverKind::Rk4,
        dt,
        ..Default::default()
    };
    let mut state_a = SolverState::default();
    let mut state_b = SolverState::default();
    let mut t = t0;
    let mut sum = 0.0;
    let mut count = 0;
    let nsteps = ((duration / dt) as usize).min(steps).max(1);
    for _ in 0..nsteps {
        let report = crate::solver::step(model, t, &mut a, p, &cfg, &mut state_a).ok()?;
        t += report.h;
        crate::solver::step(model, t, &mut b, p, &cfg, &mut state_b).ok()?;
        let mut norm2 = 0.0;
        for i in 0..n {
            let d = b[i] - a[i];
            norm2 += d * d;
        }
        let norm = norm2.sqrt().max(1e-300);
        sum += (norm / perturbation).ln();
        count += 1;
    }
    if count == 0 {
        None
    } else {
        Some(sum / (count as f64 * dt))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ModelInfo;

    struct Linear;
    impl Model for Linear {
        fn info(&self) -> ModelInfo {
            ModelInfo {
                id: "test.linear",
                name: "linear",
                category: "test",
                description: "",
                state_names: &["x", "y"],
                params: &[],
            }
        }
        fn initial(&self, _p: &Params) -> Vec<f64> {
            vec![1.0, 0.0]
        }
        fn derivative(&self, _t: f64, y: &[f64], _p: &Params, dy: &mut [f64]) {
            dy[0] = y[0];
            dy[1] = -2.0 * y[1];
        }
    }

    #[test]
    fn classifies_saddle() {
        let model = Linear;
        let p = Params::new();
        let y = model.initial(&p);
        let j = jacobian(&model, 0.0, &y, &p);
        let eig = eigen_2x2(j[0][0], j[0][1], j[1][0], j[1][1]);
        assert_eq!(classify_2d(eig), "saddle");
    }

    #[test]
    fn finds_linear_equilibrium() {
        let model = Linear;
        let p = Params::new();
        let e = equilibrium(&model, 0.0, &[0.1, 0.1], &p, 1e-9, 20).unwrap();
        assert!(e.iter().all(|v| v.abs() < 1e-7));
    }
}
