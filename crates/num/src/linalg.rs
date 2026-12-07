pub type Mat = Vec<Vec<f64>>;
pub type Vec3 = [f64; 3];

pub fn mat_vec(a: &Mat, x: &[f64]) -> Vec<f64> {
    a.iter()
        .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
        .collect()
}

pub fn transpose(a: &Mat) -> Mat {
    if a.is_empty() {
        return Vec::new();
    }
    let cols = a[0].len();
    (0..cols)
        .map(|j| a.iter().map(|row| row[j]).collect())
        .collect()
}

/// Solve `A x = b` with partial-pivot Gaussian elimination.
pub fn solve_linear(mut a: Mat, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for col in 0..n {
        let mut pivot = col;
        for row in (col + 1)..n {
            if a[row][col].abs() > a[pivot][col].abs() {
                pivot = row;
            }
        }
        a.swap(col, pivot);
        b.swap(col, pivot);
        let d = a[col][col];
        if d.abs() < 1e-14 {
            continue;
        }
        for j in col..n {
            a[col][j] /= d;
        }
        b[col] /= d;
        let pivot_row = a[col].clone();
        let pivot_b = b[col];
        for row in 0..n {
            if row == col {
                continue;
            }
            let f = a[row][col];
            if f.abs() < 1e-18 {
                continue;
            }
            for j in col..n {
                a[row][j] -= f * pivot_row[j];
            }
            b[row] -= f * pivot_b;
        }
    }
    b
}

/// Jacobi eigenvalue iteration for a real symmetric matrix.
/// Returns eigenvalues and eigenvectors (columns of the returned matrix).
pub fn jacobi_eigen(mut a: Mat, iterations: usize, tolerance: f64) -> (Vec<f64>, Mat) {
    let n = a.len();
    let mut v = identity(n);
    for _ in 0..iterations {
        let mut p = 0;
        let mut q = 1.min(n.saturating_sub(1));
        let mut max = 0.0;
        for i in 0..n {
            for j in (i + 1)..n {
                let m = a[i][j].abs();
                if m > max {
                    max = m;
                    p = i;
                    q = j;
                }
            }
        }
        if max < tolerance {
            break;
        }
        let theta = 0.5 * (a[q][q] - a[p][p]) / a[p][q];
        let t = theta.signum() / (theta.abs() + (1.0 + theta * theta).sqrt());
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for k in 0..n {
            if k != p && k != q {
                let akp = a[k][p];
                let akq = a[k][q];
                a[k][p] = c * akp - s * akq;
                a[p][k] = a[k][p];
                a[k][q] = s * akp + c * akq;
                a[q][k] = a[k][q];
            }
        }
        for k in 0..n {
            let vkp = v[k][p];
            let vkq = v[k][q];
            v[k][p] = c * vkp - s * vkq;
            v[k][q] = s * vkp + c * vkq;
        }
    }
    let eig = (0..n).map(|i| a[i][i]).collect();
    (eig, v)
}

pub fn eigen_symmetric(a: Mat) -> Vec<f64> {
    jacobi_eigen(a, 100, 1e-12).0
}

fn identity(n: usize) -> Mat {
    (0..n)
        .map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solves_linear_system() {
        let a = vec![vec![2.0, 1.0], vec![1.0, 3.0]];
        let x = solve_linear(a, vec![3.0, 5.0]);
        assert!((x[0] - 0.8).abs() < 1e-12);
        assert!((x[1] - 1.4).abs() < 1e-12);
    }

    #[test]
    fn symmetric_eigenvalues() {
        let a = vec![vec![2.0, 1.0], vec![1.0, 2.0]];
        let mut e = eigen_symmetric(a);
        e.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert!((e[0] - 1.0).abs() < 1e-10);
        assert!((e[1] - 3.0).abs() < 1e-10);
    }
}
