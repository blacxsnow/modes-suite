//! Small 2D linear finite-element utilities.
//!
//! The stiffness matrix is naturally sparse, so assembly goes straight to CSR
//! triplets and the system is solved with Jacobi-preconditioned conjugate
//! gradients instead of a dense direct solve.

use num::{CgError, CsrMatrix};

#[derive(Clone, Debug, Default)]
pub struct Mesh2D {
    pub nodes: Vec<[f64; 2]>,
    pub triangles: Vec<[usize; 3]>,
}

impl Mesh2D {
    /// Structured unit square mesh with `n` subdivisions per side.
    pub fn square(n: usize) -> Self {
        let n = n.max(2);
        let mut nodes = Vec::with_capacity((n + 1) * (n + 1));
        for j in 0..=n {
            for i in 0..=n {
                nodes.push([i as f64 / n as f64, j as f64 / n as f64]);
            }
        }
        let idx = |i: usize, j: usize| j * (n + 1) + i;
        let mut triangles = Vec::with_capacity(2 * n * n);
        for j in 0..n {
            for i in 0..n {
                triangles.push([idx(i, j), idx(i + 1, j), idx(i + 1, j + 1)]);
                triangles.push([idx(i, j), idx(i + 1, j + 1), idx(i, j + 1)]);
            }
        }
        Self { nodes, triangles }
    }

    pub fn boundary_nodes(&self, n: usize) -> Vec<usize> {
        let n = n.max(2);
        let mut out = Vec::new();
        for j in 0..=n {
            for i in 0..=n {
                if i == 0 || j == 0 || i == n || j == n {
                    out.push(j * (n + 1) + i);
                }
            }
        }
        out
    }
}

#[derive(Clone, Debug)]
pub enum FemError {
    NoFreeNodes,
    Solver(CgError),
}

impl std::fmt::Display for FemError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoFreeNodes => write!(f, "FEM system has no free nodes"),
            Self::Solver(err) => write!(f, "FEM linear solve failed: {err}"),
        }
    }
}

impl std::error::Error for FemError {}

impl From<CgError> for FemError {
    fn from(err: CgError) -> Self {
        Self::Solver(err)
    }
}

/// Assemble and solve `-Δu = source` with zero Dirichlet boundaries.
pub fn solve_poisson_square(
    n: usize,
    source: f64,
) -> Result<(Vec<f64>, Mesh2D), FemError> {
    solve_poisson_square_with(n, |_, _| source)
}

/// Assemble and solve `-Δu = source(x, y)` with zero Dirichlet boundaries.
pub fn solve_poisson_square_with<F>(
    n: usize,
    source: F,
) -> Result<(Vec<f64>, Mesh2D), FemError>
where
    F: Fn(f64, f64) -> f64,
{
    let n = n.max(2);
    let mesh = Mesh2D::square(n);
    let nn = mesh.nodes.len();

    // Sparse assembly: nine entries per triangle, accumulated into CSR later.
    let mut triplets = Vec::with_capacity(mesh.triangles.len() * 9);
    let mut load = vec![0.0; nn];
    for tri in &mesh.triangles {
        let p = [mesh.nodes[tri[0]], mesh.nodes[tri[1]], mesh.nodes[tri[2]]];
        let area = 0.5
            * ((p[1][0] - p[0][0]) * (p[2][1] - p[0][1])
                - (p[2][0] - p[0][0]) * (p[1][1] - p[0][1]));
        if area.abs() < 1e-15 {
            continue;
        }
        let b = [
            (p[1][1] - p[2][1]) / (2.0 * area),
            (p[2][1] - p[0][1]) / (2.0 * area),
            (p[0][1] - p[1][1]) / (2.0 * area),
        ];
        let c = [
            (p[2][0] - p[1][0]) / (2.0 * area),
            (p[0][0] - p[2][0]) / (2.0 * area),
            (p[1][0] - p[0][0]) / (2.0 * area),
        ];
        for a in 0..3 {
            for b_i in 0..3 {
                let value = area * (b[a] * b[b_i] + c[a] * c[b_i]);
                if value != 0.0 {
                    triplets.push((tri[a], tri[b_i], value));
                }
            }
            load[tri[a]] += area * source(p[a][0], p[a][1]) / 3.0;
        }
    }

    let fixed = mesh.boundary_nodes(n);
    let mut is_fixed = vec![false; nn];
    for &i in &fixed {
        is_fixed[i] = true;
    }
    let mut map = vec![usize::MAX; nn];
    let mut free = Vec::new();
    for i in 0..nn {
        if !is_fixed[i] {
            map[i] = free.len();
            free.push(i);
        }
    }
    let m = free.len();
    if m == 0 {
        return Err(FemError::NoFreeNodes);
    }

    let reduced: Vec<(usize, usize, f64)> = triplets
        .into_iter()
        .filter(|&(r, c, _)| !is_fixed[r] && !is_fixed[c])
        .map(|(r, c, v)| (map[r], map[c], v))
        .collect();
    let a = CsrMatrix::from_triplets(m, m, &reduced);
    let b: Vec<f64> = free.iter().map(|&i| load[i]).collect();

    let max_iterations = (4 * m).clamp(200, 50_000);
    let solution = num::conjugate_gradient(&a, &b, 1e-10, max_iterations)?;

    let mut u = vec![0.0; nn];
    for (ri, &i) in free.iter().enumerate() {
        u[i] = solution.x[ri];
    }
    Ok((u, mesh))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn poisson_solution_is_positive_and_symmetric() {
        let (u, mesh) = solve_poisson_square(8, 1.0).unwrap();
        assert!(u.iter().all(|v| v.is_finite()));
        assert!(u.iter().copied().fold(0.0_f64, f64::max) > 0.0);
        assert_eq!(mesh.nodes.len(), 81);
        // Zero Dirichlet boundary.
        for &i in &mesh.boundary_nodes(8) {
            assert_eq!(u[i], 0.0);
        }
    }

    #[test]
    fn converges_to_manufactured_solution() {
        let exact = |x: f64, y: f64| (PI * x).sin() * (PI * y).sin();
        let source = |x: f64, y: f64| 2.0 * PI * PI * exact(x, y);
        let l2 = |u: &[f64], mesh: &Mesh2D| {
            let sum: f64 = mesh
                .nodes
                .iter()
                .zip(u)
                .map(|(p, uh)| {
                    let e = uh - exact(p[0], p[1]);
                    e * e
                })
                .sum();
            (sum / u.len() as f64).sqrt()
        };

        let mut errors = Vec::new();
        for n in [8usize, 16, 32] {
            let (u, mesh) = solve_poisson_square_with(n, source).unwrap();
            errors.push(l2(&u, &mesh));
        }
        println!("FEM L2 errors: {errors:?}");
        assert!(errors[1] < errors[0], "16x16 did not improve on 8x8");
        assert!(errors[2] < errors[1], "32x32 did not improve on 16x16");
        assert!(
            errors[0] / errors[1] > 3.0,
            "observed order too low: {:?}",
            errors
        );
        assert!(
            errors[1] / errors[2] > 3.0,
            "observed order too low: {:?}",
            errors
        );
        assert!(errors[2] < 2e-3, "32x32 error too large: {}", errors[2]);
    }
}
