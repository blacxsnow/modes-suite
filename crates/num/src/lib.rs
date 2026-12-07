//! Small numerical methods used by the simulation core.
//!
//! This crate is backend-independent. Dense linear algebra and FFT routines are
//! kept here so solvers, analysis and models share one tested implementation.

pub mod fft;
pub mod linalg;
pub mod roots;

pub use fft::{fft, ifft, Complex};
pub use linalg::{
    eigen_symmetric, jacobi_eigen, mat_vec, solve_linear, transpose, Mat, Vec3,
};
pub use roots::{bisection, newton};
