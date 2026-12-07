//! Dense scientific computing on finite floating-point data.
//!
//! Use [Vector] and [Matrix] for contiguous storage, [linalg] for
//! reusable factorizations, and [diagnostics] to assess computed solutions.
//!
//! ```
//! use arithyra::{Matrix, Tolerance, Vector, linalg};
//!
//! let a = Matrix::from_rows([[3.0, 2.0], [1.0, 4.0]])?;
//! let b = Vector::from_vec(vec![7.0, 9.0])?;
//! let x = linalg::solve(&a, &b, Tolerance::default())?;
//! assert_eq!(x.as_slice(), &[1.0, 2.0]);
//! # Ok::<(), arithyra::Error>(())
//! ```
#![forbid(unsafe_code)]
#![deny(missing_docs)]

mod complex;
/// Residuals, backward error and numerical rank.
pub mod diagnostics;
mod error;
/// Dense factorizations and linear solvers.
pub mod linalg;
mod matrix;
/// Constants, tolerances, summation, and scaled norms.
pub mod numerics;
mod vector;

pub use complex::Complex64;
pub use error::{Error, Result};
pub use matrix::Matrix;
pub use numerics::Tolerance;
pub use vector::Vector;
