//! Sparse matrix storage and a Jacobi-preconditioned conjugate-gradient solve.
//!
//! The finite-element assembly in the simulation crate is naturally sparse;
//! storing it as dense `Vec<Vec<f64>>` turns an `O(n)` assembly into `O(n^2)`
//! memory and an `O(n^3)` solve. This module keeps the same small, dependency
//! free style as the dense routines.

/// Compressed sparse row matrix.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CsrMatrix {
    rows: usize,
    cols: usize,
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    values: Vec<f64>,
}

impl CsrMatrix {
    /// Build a CSR matrix from `(row, column, value)` triplets.
    ///
    /// Duplicate entries are summed, explicit zeros are dropped, and
    /// out-of-range triplets are ignored. Use [`Self::try_from_triplets`] when
    /// malformed indices should be reported.
    pub fn from_triplets(rows: usize, cols: usize, triplets: &[(usize, usize, f64)]) -> Self {
        let triples: Vec<(usize, usize, f64)> = triplets
            .iter()
            .copied()
            .filter(|&(r, c, _)| r < rows && c < cols)
            .collect();
        Self::build(rows, cols, &triples)
    }

    /// Fallible triplet constructor that rejects out-of-range indices.
    pub fn try_from_triplets(
        rows: usize,
        cols: usize,
        triplets: &[(usize, usize, f64)],
    ) -> Result<Self, CgError> {
        if triplets
            .iter()
            .any(|&(r, c, _)| r >= rows || c >= cols)
        {
            return Err(CgError::InvalidMatrix {
                reason: "triplet index out of range",
            });
        }
        Ok(Self::build(rows, cols, triplets))
    }

    fn build(rows: usize, cols: usize, triplets: &[(usize, usize, f64)]) -> Self {
        let mut entries: Vec<(usize, usize, f64)> = triplets
            .iter()
            .copied()
            .filter(|&(r, c, v)| r < rows && c < cols && v != 0.0)
            .collect();
        entries.sort_unstable_by_key(|&(r, c, _)| (r, c));

        let mut row_ptr = vec![0usize; rows + 1];
        let mut col_idx = Vec::with_capacity(entries.len());
        let mut values = Vec::with_capacity(entries.len());
        let mut i = 0usize;
        for row in 0..rows {
            while i < entries.len() && entries[i].0 == row {
                let c = entries[i].1;
                let mut v = 0.0;
                while i < entries.len() && entries[i].0 == row && entries[i].1 == c {
                    v += entries[i].2;
                    i += 1;
                }
                if v != 0.0 {
                    col_idx.push(c);
                    values.push(v);
                }
            }
            row_ptr[row + 1] = col_idx.len();
        }
        Self {
            rows,
            cols,
            row_ptr,
            col_idx,
            values,
        }
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Check that the internal CSR arrays are structurally consistent.
    ///
    /// `conjugate_gradient` calls this before any indexing so a malformed
    /// matrix produces an error instead of a panic.
    pub fn validate(&self) -> Result<(), CgError> {
        if self.row_ptr.len() != self.rows + 1
            || self.row_ptr.first().copied().unwrap_or(0) != 0
            || self.row_ptr.last().copied().unwrap_or(0) != self.values.len()
            || self.values.len() != self.col_idx.len()
        {
            return Err(CgError::InvalidMatrix {
                reason: "CSR row pointers are inconsistent",
            });
        }
        let mut previous = 0usize;
        for row in 0..self.rows {
            let start = self.row_ptr[row];
            let end = self.row_ptr[row + 1];
            if start < previous || end < start || end > self.values.len() {
                return Err(CgError::InvalidMatrix {
                    reason: "CSR row pointers are not monotone",
                });
            }
            for &column in &self.col_idx[start..end] {
                if column >= self.cols {
                    return Err(CgError::InvalidMatrix {
                        reason: "CSR column index out of range",
                    });
                }
            }
            previous = end;
        }
        Ok(())
    }

    /// Value of `A[row, column]`, or zero when absent.
    fn entry(&self, row: usize, column: usize) -> f64 {
        let start = self.row_ptr[row];
        let end = self.row_ptr[row + 1];
        match self.col_idx[start..end].binary_search(&column) {
            Ok(offset) => self.values[start + offset],
            Err(_) => 0.0,
        }
    }

    /// Return the first pair that violates symmetry, if any.
    ///
    /// Uses a relative tolerance based on the largest stored magnitude.
    pub fn symmetry_error(&self) -> Option<(usize, usize, f64)> {
        let scale = self
            .values
            .iter()
            .fold(0.0_f64, |max, value| max.max(value.abs()))
            .max(1.0);
        let tolerance = 1e-12 * scale;
        for row in 0..self.rows {
            for k in self.row_ptr[row]..self.row_ptr[row + 1] {
                let column = self.col_idx[k];
                let difference = (self.values[k] - self.entry(column, row)).abs();
                if difference > tolerance {
                    return Some((row, column, difference));
                }
            }
        }
        None
    }

    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Sparse matrix-vector product `A x`.
    pub fn mul_vec(&self, x: &[f64]) -> Vec<f64> {
        debug_assert_eq!(x.len(), self.cols);
        let mut out = vec![0.0; self.rows];
        for (row, out_row) in out.iter_mut().enumerate() {
            let start = self.row_ptr[row];
            let end = self.row_ptr[row + 1];
            let mut sum = 0.0;
            for k in start..end {
                sum += self.values[k] * x[self.col_idx[k]];
            }
            *out_row = sum;
        }
        out
    }

    /// Main diagonal. Missing diagonal entries are zero.
    pub fn diagonal(&self) -> Vec<f64> {
        let mut diag = vec![0.0; self.rows];
        for row in 0..self.rows {
            for k in self.row_ptr[row]..self.row_ptr[row + 1] {
                if self.col_idx[k] == row {
                    diag[row] = self.values[k];
                }
            }
        }
        diag
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum CgError {
    DimensionMismatch {
        rows: usize,
        cols: usize,
        rhs_len: usize,
    },
    NonFinite,
    InvalidMatrix {
        reason: &'static str,
    },
    NotSymmetric {
        row: usize,
        column: usize,
        difference: f64,
    },
    NotPositiveDefinite {
        pivot: f64,
    },
    Breakdown {
        iteration: usize,
    },
    NotConverged {
        iterations: usize,
        residual: f64,
    },
}

impl std::fmt::Display for CgError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DimensionMismatch {
                rows,
                cols,
                rhs_len,
            } => write!(
                f,
                "CG dimension mismatch: {rows}x{cols} matrix, rhs length {rhs_len}"
            ),
            Self::NonFinite => write!(f, "CG encountered NaN or infinity"),
            Self::InvalidMatrix { reason } => write!(f, "invalid CSR matrix: {reason}"),
            Self::NotSymmetric {
                row,
                column,
                difference,
            } => write!(
                f,
                "matrix is not symmetric at ({row}, {column}); difference {difference:e}"
            ),
            Self::NotPositiveDefinite { pivot } => {
                write!(f, "CG matrix is not positive definite (pivot {pivot:e})")
            }
            Self::Breakdown { iteration } => {
                write!(f, "CG breakdown at iteration {iteration}")
            }
            Self::NotConverged {
                iterations,
                residual,
            } => write!(
                f,
                "CG did not converge after {iterations} iterations (residual {residual:e})"
            ),
        }
    }
}

impl std::error::Error for CgError {}

#[derive(Clone, Debug)]
pub struct CgSolution {
    pub x: Vec<f64>,
    pub iterations: usize,
    pub residual: f64,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm2(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

/// Solve `A x = b` for symmetric positive-definite `A` with Jacobi-preconditioned
/// conjugate gradients.
///
/// Symmetry is validated before iteration. Positive definiteness is a caller
/// precondition: the iteration detects non-positive curvature it encounters
/// (`NotPositiveDefinite`) but cannot prove the whole matrix is SPD.
///
/// `tolerance` is relative to `||b||`; `max_iterations` bounds the work and a
/// failure to converge is returned explicitly rather than exposing an
/// approximate vector as a solution.
pub fn conjugate_gradient(
    a: &CsrMatrix,
    b: &[f64],
    tolerance: f64,
    max_iterations: usize,
) -> Result<CgSolution, CgError> {
    if a.rows != a.cols || a.rows != b.len() {
        return Err(CgError::DimensionMismatch {
            rows: a.rows,
            cols: a.cols,
            rhs_len: b.len(),
        });
    }
    a.validate()?;
    if let Some((row, column, difference)) = a.symmetry_error() {
        return Err(CgError::NotSymmetric {
            row,
            column,
            difference,
        });
    }
    if !b.iter().all(|v| v.is_finite()) || !a.values.iter().all(|v| v.is_finite()) {
        return Err(CgError::NonFinite);
    }
    let n = a.rows;
    if n == 0 {
        return Ok(CgSolution {
            x: Vec::new(),
            iterations: 0,
            residual: 0.0,
        });
    }

    let diag = a.diagonal();
    let mut inv_diag = vec![0.0; n];
    for (i, &d) in diag.iter().enumerate() {
        if !(d > 0.0) || !d.is_finite() {
            return Err(CgError::NotPositiveDefinite { pivot: d });
        }
        inv_diag[i] = 1.0 / d;
    }

    let mut x = vec![0.0; n];
    let mut r = b.to_vec();
    let rhs_norm = norm2(b);
    if rhs_norm == 0.0 {
        return Ok(CgSolution {
            x,
            iterations: 0,
            residual: 0.0,
        });
    }
    let mut z: Vec<f64> = r.iter().zip(&inv_diag).map(|(ri, m)| ri * m).collect();
    let mut p = z.clone();
    let mut rho = dot(&r, &z);
    let target = tolerance.max(1e-15) * rhs_norm.max(f64::MIN_POSITIVE);
    let max_iterations = max_iterations.max(1);

    for iteration in 0..max_iterations {
        let ap = a.mul_vec(&p);
        let denom = dot(&p, &ap);
        if !denom.is_finite() {
            return Err(CgError::NonFinite);
        }
        if denom <= 0.0 {
            return Err(CgError::NotPositiveDefinite { pivot: denom });
        }
        let alpha = rho / denom;
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        let residual = norm2(&r);
        if !residual.is_finite() {
            return Err(CgError::NonFinite);
        }
        if residual <= target {
            return Ok(CgSolution {
                x,
                iterations: iteration + 1,
                residual,
            });
        }
        for i in 0..n {
            z[i] = r[i] * inv_diag[i];
        }
        let rho_new = dot(&r, &z);
        if rho == 0.0 || !rho_new.is_finite() {
            return Err(CgError::Breakdown {
                iteration: iteration + 1,
            });
        }
        let beta = rho_new / rho;
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
        rho = rho_new;
    }

    Err(CgError::NotConverged {
        iterations: max_iterations,
        residual: norm2(&r),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn laplacian_1d(n: usize) -> CsrMatrix {
        let mut trips = Vec::new();
        for i in 0..n {
            trips.push((i, i, 2.0));
            if i > 0 {
                trips.push((i, i - 1, -1.0));
            }
            if i + 1 < n {
                trips.push((i, i + 1, -1.0));
            }
        }
        CsrMatrix::from_triplets(n, n, &trips)
    }

    #[test]
    fn triplets_sum_duplicates_and_sort() {
        let a = CsrMatrix::from_triplets(2, 2, &[(1, 1, 2.0), (0, 0, 1.0), (0, 0, 3.0)]);
        assert_eq!(a.diagonal(), vec![4.0, 2.0]);
        assert_eq!(a.nnz(), 2);
        assert_eq!(a.mul_vec(&[1.0, 1.0]), vec![4.0, 2.0]);
    }

    #[test]
    fn cg_solves_spd_system() {
        let a = laplacian_1d(8);
        let b = vec![1.0; 8];
        let sol = conjugate_gradient(&a, &b, 1e-12, 100).unwrap();
        assert!(sol.residual < 1e-10);
        let ax = a.mul_vec(&sol.x);
        for (lhs, rhs) in ax.iter().zip(&b) {
            assert!((lhs - rhs).abs() < 1e-9);
        }
    }

    #[test]
    fn cg_rejects_indefinite_matrix() {
        let a = CsrMatrix::from_triplets(2, 2, &[(0, 0, -1.0), (1, 1, 2.0)]);
        assert!(matches!(
            conjugate_gradient(&a, &[1.0, 1.0], 1e-10, 10),
            Err(CgError::NotPositiveDefinite { .. })
        ));
    }

    #[test]
    fn cg_reports_dimension_mismatch() {
        let a = laplacian_1d(3);
        assert!(matches!(
            conjugate_gradient(&a, &[1.0, 2.0], 1e-10, 10),
            Err(CgError::DimensionMismatch { .. })
        ));
    }

    #[test]
    fn try_from_triplets_rejects_out_of_range() {
        assert!(matches!(
            CsrMatrix::try_from_triplets(2, 2, &[(2, 0, 1.0)]),
            Err(CgError::InvalidMatrix { .. })
        ));
        assert!(CsrMatrix::try_from_triplets(2, 2, &[(1, 1, 1.0)]).is_ok());
    }

    #[test]
    fn cg_rejects_malformed_csr_instead_of_panicking() {
        // row_ptr says row 0 has three entries, but only two exist.
        let malformed = CsrMatrix {
            rows: 2,
            cols: 2,
            row_ptr: vec![0, 3, 3],
            col_idx: vec![0, 1],
            values: vec![1.0, 1.0],
        };
        assert!(matches!(
            conjugate_gradient(&malformed, &[1.0, 1.0], 1e-10, 10),
            Err(CgError::InvalidMatrix { .. })
        ));

        // Column index out of range.
        let malformed = CsrMatrix {
            rows: 2,
            cols: 2,
            row_ptr: vec![0, 1, 2],
            col_idx: vec![0, 5],
            values: vec![1.0, 1.0],
        };
        assert!(matches!(
            conjugate_gradient(&malformed, &[1.0, 1.0], 1e-10, 10),
            Err(CgError::InvalidMatrix { .. })
        ));
    }

    #[test]
    fn cg_rejects_nonsymmetric_matrices_before_iteration() {
        let a = CsrMatrix::from_triplets(2, 2, &[(0, 0, 2.0), (0, 1, 1.0), (1, 1, 2.0)]);
        assert!(matches!(
            conjugate_gradient(&a, &[1.0, 0.0], 1e-10, 10),
            Err(CgError::NotSymmetric { .. })
        ));

        // Missing transpose entry.
        let a = CsrMatrix::from_triplets(2, 2, &[(0, 0, 1.0), (0, 1, 2.0), (1, 1, 1.0)]);
        assert!(matches!(
            conjugate_gradient(&a, &[1.0, 1.0], 1e-10, 10),
            Err(CgError::NotSymmetric { .. })
        ));
    }
}
