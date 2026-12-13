use crate::fem;
use crate::model::{Field2D, Frame, Model, ModelInfo, Observables, Palette, ParamDef, Params};

/// 2D Poisson FEM on a structured triangle mesh.
pub struct FemPoisson;

const PARAMS: &[ParamDef] = &[
    ParamDef::new("source", "source strength", 1.0, 0.0, 100.0, 0.1, ""),
    ParamDef::new("n", "mesh subdivisions", 10.0, 4.0, 24.0, 1.0, ""),
];

impl Model for FemPoisson {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "pde.fem_poisson",
            name: "Poisson FEM",
            category: "Numerical PDEs",
            description: "Linear triangular finite-element solve of -Δu = source.",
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
        let n = p.get_or("n", 10.0).round().clamp(4.0, 24.0) as usize;
        let mut obs = Observables::default();
        match fem::solve_poisson_square(n, p.get_or("source", 1.0)) {
            Ok((u, mesh)) => {
                let max = u.iter().copied().fold(0.0_f64, f64::max);
                obs.set("max_value", max);
                obs.set("nodes", mesh.nodes.len() as f64);
                obs.set("triangles", mesh.triangles.len() as f64);
                obs.set("converged", 1.0);
            }
            Err(err) => {
                obs.set("max_value", f64::NAN);
                obs.set("nodes", 0.0);
                obs.set("triangles", 0.0);
                obs.set("converged", 0.0);
                let _ = err;
            }
        }
        obs
    }

    fn render(&self, _t: f64, _y: &[f64], p: &Params) -> Frame {
        let n = p.get_or("n", 10.0).round().clamp(4.0, 24.0) as usize;
        let u = fem::solve_poisson_square(n, p.get_or("source", 1.0))
            .map(|(u, _)| u)
            .unwrap_or_else(|_| vec![0.0; (n + 1) * (n + 1)]);
        let mut f = Frame::default();
        f.field(Field2D {
            nx: n + 1,
            ny: n + 1,
            xmin: 0.0,
            xmax: 1.0,
            ymin: 0.0,
            ymax: 1.0,
            values: u,
            palette: Palette::BlueWhiteRed,
        });
        f.bounds = Some(([-0.02, -0.02, -1.0], [1.02, 1.02, 1.0]));
        f
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fem_solution_is_positive() {
        let m = FemPoisson;
        let p = Params::new();
        let o = m.observables(0.0, &[0.0], &p);
        assert!(o.values["max_value"] > 0.0);
        assert!(o.values["triangles"] > 0.0);
    }
}
