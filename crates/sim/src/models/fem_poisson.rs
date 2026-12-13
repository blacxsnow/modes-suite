use crate::fem;
use crate::model::{Field2D, Frame, Model, ModelInfo, Observables, Palette, ParamDef, Params};
use std::sync::Mutex;

struct FemCache {
    n: usize,
    source_bits: u64,
    u: Vec<f64>,
    mesh: fem::Mesh2D,
}

/// 2D Poisson FEM on a structured triangle mesh.
///
/// The solution depends only on `source` and `n`, so the last result is cached
/// to avoid reassembling the mesh and re-running PCG on every render.
#[derive(Default)]
pub struct FemPoisson {
    cache: Mutex<Option<FemCache>>,
}

const PARAMS: &[ParamDef] = &[
    ParamDef::new("source", "source strength", 1.0, 0.0, 100.0, 0.1, ""),
    ParamDef::new("n", "mesh subdivisions", 10.0, 4.0, 24.0, 1.0, ""),
];

impl FemPoisson {
    fn solve_cached(&self, n: usize, source: f64) -> Result<(Vec<f64>, fem::Mesh2D), fem::FemError> {
        let source_bits = source.to_bits();
        let mut guard = self.cache.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(cache) = guard.as_ref() {
            if cache.n == n && cache.source_bits == source_bits {
                return Ok((cache.u.clone(), cache.mesh.clone()));
            }
        }
        let result = fem::solve_poisson_square(n, source);
        if let Ok((u, mesh)) = &result {
            *guard = Some(FemCache {
                n,
                source_bits,
                u: u.clone(),
                mesh: mesh.clone(),
            });
        }
        result
    }
}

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
        match self.solve_cached(n, p.get_or("source", 1.0)) {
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
        let u = self
            .solve_cached(n, p.get_or("source", 1.0))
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
        let m = FemPoisson::default();
        let p = Params::new();
        let o = m.observables(0.0, &[0.0], &p);
        assert!(o.values["max_value"] > 0.0);
        assert!(o.values["triangles"] > 0.0);
        assert_eq!(o.values["converged"], 1.0);
        // Repeated calls use the cached result consistently.
        assert_eq!(o.values["max_value"], m.observables(0.0, &[0.0], &p).values["max_value"]);
    }

    #[test]
    fn fem_solver_failure_is_visible() {
        let m = FemPoisson::default();
        let mut p = Params::new();
        p.set("source", f64::NAN);
        let o = m.observables(0.0, &[0.0], &p);
        assert_eq!(o.values["converged"], 0.0);
        assert!(o.values["max_value"].is_nan());
    }
}
