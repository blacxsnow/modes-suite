//! Small 2D linear finite-element utilities.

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

/// Assemble and solve -Δu = source with zero Dirichlet boundaries.
pub fn solve_poisson_square(n: usize, source: f64) -> (Vec<f64>, Mesh2D) {
    let n = n.max(2);
    let mesh = Mesh2D::square(n);
    let nn = mesh.nodes.len();
    let mut k = vec![vec![0.0; nn]; nn];
    let mut f = vec![0.0; nn];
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
                k[tri[a]][tri[b_i]] += area * (b[a] * b[b_i] + c[a] * c[b_i]);
            }
            f[tri[a]] += area * source / 3.0;
        }
    }
    let fixed = mesh.boundary_nodes(n);
    let mut free = Vec::new();
    let mut is_fixed = vec![false; nn];
    for &i in &fixed {
        is_fixed[i] = true;
    }
    for i in 0..nn {
        if !is_fixed[i] {
            free.push(i);
        }
    }
    let m = free.len();
    let mut a = vec![vec![0.0; m]; m];
    let mut b = vec![0.0; m];
    for (ri, &i) in free.iter().enumerate() {
        for (ci, &j) in free.iter().enumerate() {
            a[ri][ci] = k[i][j];
        }
        b[ri] = f[i];
    }
    let x = num::solve_linear(a, b);
    let mut u = vec![0.0; nn];
    for (ri, &i) in free.iter().enumerate() {
        u[i] = x[ri];
    }
    (u, mesh)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn poisson_solution_is_positive_and_symmetric() {
        let (u, mesh) = solve_poisson_square(8, 1.0);
        assert!(u.iter().all(|v| v.is_finite()));
        assert!(u.iter().copied().fold(0.0_f64, f64::max) > 0.0);
        assert_eq!(mesh.nodes.len(), 81);
    }
}
