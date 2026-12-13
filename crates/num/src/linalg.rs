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

/// Reasons a dense linear solve can fail.
///
/// Returning an error instead of a vector is deliberate: a silent fallback
/// (for example skipping a singular pivot) hands the caller a vector that does
/// not satisfy `A x = b`.
#[derive(Clone, Debug, PartialEq)]
pub enum LinearSolveError {
    /// The coefficient matrix has rows of unequal length.
    NotSquare { rows: usize, cols: usize },
    /// `b` does not have one entry per matrix row.
    DimensionMismatch { matrix_rows: usize, rhs_len: usize },
    /// The matrix or right-hand side contains NaN or infinity.
    NonFinite,
    /// A pivot is exactly zero: the matrix is singular.
    Singular { column: usize },
    /// A scaled pivot is below the numerical resolution of the matrix.
    IllConditioned { column: usize, pivot_ratio: f64 },
    /// The computed solution does not reproduce `b` to the required accuracy.
    ResidualTooLarge { residual: f64, tolerance: f64 },
}

impl std::fmt::Display for LinearSolveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotSquare { rows, cols } => {
                write!(f, "matrix is not square ({rows} rows, longest row {cols})")
            }
            Self::DimensionMismatch {
                matrix_rows,
                rhs_len,
            } => write!(
                f,
                "right-hand side has {rhs_len} entries for a {matrix_rows}x{matrix_rows} matrix"
            ),
            Self::NonFinite => write!(f, "matrix or right-hand side contains NaN or infinity"),
            Self::Singular { column } => write!(f, "matrix is singular at column {column}"),
            Self::IllConditioned {
                column,
                pivot_ratio,
            } => write!(
                f,
                "matrix is ill-conditioned at column {column} (scaled pivot {pivot_ratio:e})"
            ),
            Self::ResidualTooLarge {
                residual,
                tolerance,
            } => write!(
                f,
                "solution residual {residual:e} exceeds tolerance {tolerance:e}"
            ),
        }
    }
}

impl std::error::Error for LinearSolveError {}

/// Pivots below this fraction of their row scale are treated as numerically
/// singular. The test is scale-invariant, unlike an absolute threshold.
const PIVOT_RATIO_FLOOR: f64 = 1e-14;
/// Relative residual accepted after elimination.
const RESIDUAL_RATIO_CEIL: f64 = 1e-8;

/// Solve `A x = b` with scaled partial-pivot Gauss-Jordan elimination.
///
/// The input matrix must be square and `b` must have one entry per row. A
/// solution is returned only when the pivots are resolvable and the residual
/// passes a relative check.
pub fn solve_linear(mut a: Mat, mut b: Vec<f64>) -> Result<Vec<f64>, LinearSolveError> {
    let n = a.len();
    if b.len() != n {
        return Err(LinearSolveError::DimensionMismatch {
            matrix_rows: n,
            rhs_len: b.len(),
        });
    }
    if let Some(row) = a.iter().find(|row| row.len() != n) {
        return Err(LinearSolveError::NotSquare {
            rows: n,
            cols: row.len(),
        });
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    if !a.iter().flatten().all(|v| v.is_finite()) || !b.iter().all(|v| v.is_finite()) {
        return Err(LinearSolveError::NonFinite);
    }

    // Keep the original system for the residual check below.
    let a0 = a.clone();
    let b0 = b.clone();

    // Row scaling makes pivot selection independent of row units.
    let row_scale: Vec<f64> = a
        .iter()
        .map(|row| row.iter().fold(0.0_f64, |m, v| m.max(v.abs())))
        .collect();
    if let Some((row, _)) = row_scale.iter().enumerate().find(|(_, s)| **s == 0.0) {
        return Err(LinearSolveError::Singular { column: row });
    }
    let mut scale = row_scale.clone();
    let mut pivot_row = vec![0.0; n];

    for col in 0..n {
        // Scaled partial pivoting: compare |a[r][c]| / row_scale[r].
        let mut pivot = col;
        let mut best = a[col][col].abs() / scale[col];
        for row in (col + 1)..n {
            let candidate = a[row][col].abs() / scale[row];
            if candidate > best {
                best = candidate;
                pivot = row;
            }
        }
        if pivot != col {
            a.swap(col, pivot);
            b.swap(col, pivot);
            scale.swap(col, pivot);
        }

        let d = a[col][col];
        if d == 0.0 {
            return Err(LinearSolveError::Singular { column: col });
        }
        let ratio = d.abs() / scale[col];
        if ratio < PIVOT_RATIO_FLOOR {
            return Err(LinearSolveError::IllConditioned {
                column: col,
                pivot_ratio: ratio,
            });
        }

        // Normalise the pivot row, then eliminate this column from every other
        // row. The pivot row is buffered once per column instead of cloned per
        // elimination step.
        for j in col..n {
            a[col][j] /= d;
        }
        b[col] /= d;
        pivot_row[col..].copy_from_slice(&a[col][col..]);
        let pivot_b = b[col];
        for row in 0..n {
            if row == col {
                continue;
            }
            let f = a[row][col];
            if f == 0.0 {
                continue;
            }
            for j in col..n {
                a[row][j] -= f * pivot_row[j];
            }
            b[row] -= f * pivot_b;
        }
    }

    let x = b;
    if !x.iter().all(|v| v.is_finite()) {
        return Err(LinearSolveError::NonFinite);
    }

    // Verify A x = b. This catches growth/rounding failures that pivoting
    // alone cannot detect.
    let mut residual = 0.0_f64;
    for (row_a, rhs) in a0.iter().zip(&b0) {
        let mut sum = 0.0;
        for (a_ij, x_j) in row_a.iter().zip(&x) {
            sum += a_ij * x_j;
        }
        residual = residual.max((sum - rhs).abs());
    }
    let a_norm = a0
        .iter()
        .map(|row| row.iter().map(|v| v.abs()).sum::<f64>())
        .fold(0.0_f64, f64::max);
    let x_norm = x.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let b_norm = b0.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let denominator = a_norm * x_norm + b_norm;
    let tolerance = RESIDUAL_RATIO_CEIL * denominator;
    if residual > tolerance {
        return Err(LinearSolveError::ResidualTooLarge {
            residual,
            tolerance,
        });
    }
    Ok(x)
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

    fn assert_residual(a: &Mat, x: &[f64], b: &[f64]) {
        for (row, rhs) in a.iter().zip(b) {
            let sum: f64 = row.iter().zip(x).map(|(a, x)| a * x).sum();
            assert!((sum - rhs).abs() < 1e-9, "residual {}", (sum - rhs).abs());
        }
    }

    #[test]
    fn solves_linear_system() {
        let a = vec![vec![2.0, 1.0], vec![1.0, 3.0]];
        let x = solve_linear(a.clone(), vec![3.0, 5.0]).unwrap();
        assert!((x[0] - 0.8).abs() < 1e-12);
        assert!((x[1] - 1.4).abs() < 1e-12);
        assert_residual(&a, &x, &[3.0, 5.0]);
    }

    #[test]
    fn solves_scaled_pivoting_problem() {
        // Naive absolute pivoting would select the 1.0 on the diagonal of the
        // badly scaled first row; scaled pivoting selects the well-scaled row.
        let a = vec![vec![1e-18, 1.0], vec![1.0, 1.0]];
        let b = vec![1.0, 2.0];
        let x = solve_linear(a.clone(), b.clone()).unwrap();
        assert_residual(&a, &x, &b);
    }

    #[test]
    fn rejects_singular_matrix() {
        let a = vec![vec![1.0, 2.0], vec![2.0, 4.0]];
        match solve_linear(a, vec![1.0, 2.0]) {
            Err(LinearSolveError::Singular { column }) => assert_eq!(column, 1),
            other => panic!("expected singular error, got {other:?}"),
        }
    }

    #[test]
    fn rejects_near_singular_matrix() {
        let a = vec![vec![1.0, 1.0], vec![1.0, 1.0 + 1e-15]];
        match solve_linear(a, vec![1.0, 2.0]) {
            Err(LinearSolveError::IllConditioned { column, .. }) => assert_eq!(column, 1),
            other => panic!("expected ill-conditioned error, got {other:?}"),
        }
    }

    #[test]
    fn rejects_dimension_mismatch() {
        let a = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        match solve_linear(a, vec![1.0]) {
            Err(LinearSolveError::DimensionMismatch {
                matrix_rows,
                rhs_len,
            }) => {
                assert_eq!(matrix_rows, 2);
                assert_eq!(rhs_len, 1);
            }
            other => panic!("expected dimension mismatch, got {other:?}"),
        }
    }

    #[test]
    fn rejects_non_square_matrix() {
        let a = vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]];
        match solve_linear(a, vec![1.0, 2.0]) {
            Err(LinearSolveError::NotSquare { .. }) => {}
            other => panic!("expected non-square error, got {other:?}"),
        }
    }

    #[test]
    fn rejects_non_finite_input() {
        let a = vec![vec![f64::NAN, 0.0], vec![0.0, 1.0]];
        assert_eq!(solve_linear(a, vec![1.0, 2.0]), Err(LinearSolveError::NonFinite));
        let a = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        assert_eq!(
            solve_linear(a, vec![1.0, f64::INFINITY]),
            Err(LinearSolveError::NonFinite)
        );
    }

    #[test]
    fn solves_larger_system_with_small_residual() {
        let a = vec![
            vec![4.0, -1.0, 0.0, 0.0],
            vec![-1.0, 4.0, -1.0, 0.0],
            vec![0.0, -1.0, 4.0, -1.0],
            vec![0.0, 0.0, -1.0, 4.0],
        ];
        let b = vec![15.0, 10.0, 10.0, 15.0];
        let x = solve_linear(a.clone(), b.clone()).unwrap();
        assert_residual(&a, &x, &b);
    }

    #[test]
    fn empty_system_is_vacuously_solved() {
        assert_eq!(solve_linear(Vec::new(), Vec::new()), Ok(Vec::new()));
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
