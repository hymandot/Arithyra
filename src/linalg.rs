mod cholesky;
mod lu;
mod qr;
mod triangular;

pub use cholesky::Cholesky;
pub use lu::Lu;
pub use qr::Qr;
pub use triangular::{Triangle, solve_triangular};

use crate::{Error, Matrix, Result, Tolerance, Vector};

/// Solves a square system using partial-pivoting LU.
///
/// Use [Lu::decompose] to reuse the factorization across right-hand sides.
pub fn solve(a: &Matrix, b: &Vector, tolerance: Tolerance) -> Result<Vector> {
    Lu::decompose(a, tolerance)?.solve(b)
}

/// Solves a full-column-rank least-squares problem using pivoted Householder QR.
///
/// Requires at least as many rows as columns and a right-hand side of length
/// equal to the row count. The solution minimizes the Euclidean residual.
pub fn least_squares(a: &Matrix, b: &Vector, tolerance: Tolerance) -> Result<Vector> {
    require_tall(a)?;
    Qr::decompose_pivoted(a)?.least_squares(b, tolerance)
}

/// Computes a square matrix's determinant using partial-pivoting LU.
///
/// Checks pivots for working-precision zero without a numerical tolerance.
/// A zero pivot returns zero. The empty determinant is one. A finite,
/// nonzero determinant may round to signed zero on underflow.
pub fn determinant(a: &Matrix) -> Result<f64> {
    match Lu::decompose(a, Tolerance::EXACT) {
        Ok(factor) => factor.determinant(),
        Err(Error::Singular { .. }) => Ok(0.0),
        Err(error) => Err(error),
    }
}

/// Forms the inverse of a square matrix by solving for identity columns.
///
/// Use [solve] to solve ordinary linear systems with less work and storage.
pub fn inverse(a: &Matrix, tolerance: Tolerance) -> Result<Matrix> {
    Lu::decompose(a, tolerance)?.inverse()
}

fn require_tall(a: &Matrix) -> Result<()> {
    if a.rows() >= a.cols() {
        Ok(())
    } else {
        Err(Error::InvalidDomain {
            requirement: "least squares requires at least as many rows as columns",
        })
    }
}
