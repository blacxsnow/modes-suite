//! Small numerical methods used by the simulation core.
//!
//! This crate is backend-independent. Dense linear algebra and FFT routines are
//! kept here so solvers, analysis and models share one tested implementation.

pub mod fft;
pub mod linalg;
pub mod roots;
pub mod sparse;

pub use fft::{fft, ifft, Complex, FftError};
pub use linalg::{
    eigen_symmetric, jacobi_eigen, mat_vec, solve_linear, transpose, LinearSolveError, Mat, Vec3,
};
pub use roots::{bisection, newton};
pub use sparse::{conjugate_gradient, CgError, CgSolution, CsrMatrix};
