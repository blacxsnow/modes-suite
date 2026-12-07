//! Reusable finite-difference grid helpers for PDE models.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Boundary {
    Dirichlet,
    Neumann,
    Periodic,
}

#[derive(Clone, Debug)]
pub struct Grid2D {
    pub nx: usize,
    pub ny: usize,
    pub xmin: f64,
    pub xmax: f64,
    pub ymin: f64,
    pub ymax: f64,
    pub values: Vec<f64>,
}

impl Grid2D {
    pub fn new(nx: usize, ny: usize, xmin: f64, xmax: f64, ymin: f64, ymax: f64) -> Self {
        Self {
            nx: nx.max(3),
            ny: ny.max(3),
            xmin,
            xmax,
            ymin,
            ymax,
            values: vec![0.0; nx.max(3) * ny.max(3)],
        }
    }

    pub fn dx(&self) -> f64 {
        (self.xmax - self.xmin) / (self.nx - 1) as f64
    }

    pub fn dy(&self) -> f64 {
        (self.ymax - self.ymin) / (self.ny - 1) as f64
    }

    pub fn index(&self, i: usize, j: usize) -> usize {
        j * self.nx + i
    }

    pub fn get(&self, i: usize, j: usize) -> f64 {
        self.values[self.index(i, j)]
    }

    pub fn set(&mut self, i: usize, j: usize, value: f64) {
        let k = self.index(i, j);
        self.values[k] = value;
    }

    pub fn laplacian(&self, boundary: Boundary) -> Vec<f64> {
        let dx2 = self.dx() * self.dx();
        let dy2 = self.dy() * self.dy();
        let mut out = vec![0.0; self.values.len()];
        for j in 0..self.ny {
            for i in 0..self.nx {
                let left = match (i, boundary) {
                    (0, Boundary::Neumann) => self.get(0, j),
                    (0, Boundary::Periodic) => self.get(self.nx - 1, j),
                    _ => self.get(i.saturating_sub(1), j),
                };
                let right = match (i + 1, boundary) {
                    (i, Boundary::Neumann) if i == self.nx => self.get(i - 1, j),
                    (i, Boundary::Periodic) if i == self.nx => self.get(0, j),
                    _ => self.get((i + 1).min(self.nx - 1), j),
                };
                let down = match (j, boundary) {
                    (0, Boundary::Neumann) => self.get(i, 0),
                    (0, Boundary::Periodic) => self.get(i, self.ny - 1),
                    _ => self.get(i, j.saturating_sub(1)),
                };
                let up = match (j + 1, boundary) {
                    (j, Boundary::Neumann) if j == self.ny => self.get(i, j - 1),
                    (j, Boundary::Periodic) if j == self.ny => self.get(i, 0),
                    _ => self.get(i, (j + 1).min(self.ny - 1)),
                };
                out[self.index(i, j)] =
                    (left - 2.0 * self.get(i, j) + right) / dx2 + (down - 2.0 * self.get(i, j) + up) / dy2;
            }
        }
        out
    }
}

/// Solve ∇²u = f with zero Dirichlet boundaries using Jacobi/SOR iterations.
pub fn solve_poisson(
    nx: usize,
    ny: usize,
    f: &[f64],
    iterations: usize,
    omega: f64,
) -> (Vec<f64>, f64) {
    let nx = nx.max(3);
    let ny = ny.max(3);
    let dx = 1.0 / (nx - 1) as f64;
    let dy = 1.0 / (ny - 1) as f64;
    let mut u = vec![0.0; nx * ny];
    let idx = |i: usize, j: usize| j * nx + i;
    let mut residual = f64::INFINITY;
    for _ in 0..iterations {
        residual = 0.0;
        for j in 1..ny - 1 {
            for i in 1..nx - 1 {
                let k = idx(i, j);
                let target = (u[k - 1] / (dx * dx)
                    + u[k + 1] / (dx * dx)
                    + u[k - nx] / (dy * dy)
                    + u[k + nx] / (dy * dy)
                    - f[k])
                    / (2.0 / (dx * dx) + 2.0 / (dy * dy));
                let next = u[k] + omega.clamp(0.1, 1.9) * (target - u[k]);
                residual = residual.max((next - u[k]).abs());
                u[k] = next;
            }
        }
    }
    (u, residual)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn laplacian_of_quadratic() {
        let mut g = Grid2D::new(9, 9, -1.0, 1.0, -1.0, 1.0);
        for j in 0..9 {
            for i in 0..9 {
                let x = -1.0 + 0.25 * i as f64;
                let y = -1.0 + 0.25 * j as f64;
                g.set(i, j, x * x + y * y);
            }
        }
        let l = g.laplacian(Boundary::Dirichlet);
        let mid = l[g.index(4, 4)];
        assert!((mid - 4.0).abs() < 1e-9, "laplacian {mid}");
    }
}
