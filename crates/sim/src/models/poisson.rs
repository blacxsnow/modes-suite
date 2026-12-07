use crate::model::{Field2D, Frame, Model, ModelInfo, Observables, Palette, ParamDef, Params};
use crate::pde;

const N: usize = 48;

/// Poisson equation ∇²u = f with a localized source and zero boundaries.
pub struct Poisson2D;

const PARAMS: &[ParamDef] = &[
    ParamDef::new("source", "source strength", 200.0, 0.0, 2000.0, 5.0, ""),
    ParamDef::new("iterations", "SOR iterations", 400.0, 10.0, 4000.0, 10.0, ""),
    ParamDef::new("omega", "SOR ω", 1.7, 0.2, 1.9, 0.01, ""),
];

fn solve(p: &Params) -> (Vec<f64>, f64) {
    let source = p.get_or("source", 200.0);
    let iterations = p.get_or("iterations", 400.0).round() as usize;
    let omega = p.get_or("omega", 1.7);
    let mut f = vec![0.0; N * N];
    let c = N / 2;
    for j in (c - 2)..=(c + 2) {
        for i in (c - 2)..=(c + 2) {
            f[j * N + i] = -source;
        }
    }
    pde::solve_poisson(N, N, &f, iterations, omega)
}

impl Model for Poisson2D {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "pde.poisson2d",
            name: "Poisson equation",
            category: "Mathematical modelling",
            description: "2D Poisson solve with a localized source and Dirichlet boundaries.",
            state_names: &["phase"],
            params: PARAMS,
        }
    }

    fn initial(&self, _p: &Params) -> Vec<f64> {
        vec![0.0]
    }

    fn derivative(&self, _t: f64, _y: &[f64], _p: &Params, dy: &mut [f64]) {
        dy.fill(0.0);
    }

    fn observables(&self, _t: f64, _y: &[f64], p: &Params) -> Observables {
        let (u, residual) = solve(p);
        let max = u.iter().copied().fold(0.0_f64, f64::max);
        let mut obs = Observables::default();
        obs.set("max_value", max);
        obs.set("residual", residual);
        obs
    }

    fn render(&self, _t: f64, _y: &[f64], p: &Params) -> Frame {
        let (u, _) = solve(p);
        let mut f = Frame::default();
        f.field(Field2D {
            nx: N,
            ny: N,
            xmin: -1.0,
            xmax: 1.0,
            ymin: -1.0,
            ymax: 1.0,
            values: u,
            palette: Palette::BlueWhiteRed,
        });
        f.bounds = Some(([-1.02, -1.02, -1.0], [1.02, 1.02, 1.0]));
        f
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn source_produces_positive_solution() {
        let m = Poisson2D;
        let p = Params::new();
        let o = m.observables(0.0, &[0.0], &p);
        assert!(o.values["max_value"] > 0.0);
    }
}
