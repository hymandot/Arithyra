use crate::numerics::{Wide, dot, exact, linear_div};
use crate::vector::same_len;
use crate::{Error, Matrix, Result, Tolerance, Vector};

use super::triangular::{Triangle, substitute};

/// A lower triangular Cholesky factor with positive diagonal.
///
/// The convention is A = LLᵀ. A matrix accepted by the symmetry test is
/// factored using its lower triangle as the symmetric input.
#[derive(Debug)]
pub struct Cholesky {
    lower: Matrix,
}

impl Cholesky {
    /// Factors a square symmetric positive-definite matrix.
    ///
    /// Symmetry uses the pairwise tolerance comparison. Schur-complement
    /// diagonal values must be positive and exceed the tolerance using the
    /// largest absolute diagonal input as the relative scale. The empty
    /// matrix has an empty valid factorization.
    pub fn decompose(a: &Matrix, tolerance: Tolerance) -> Result<Self> {
        let n = a.square()?;
        let mut scale = 0.0_f64;
        for i in 0..n {
            scale = scale.max(a.at(i, i).abs());
            for j in 0..i {
                if !tolerance.close_finite(a.at(i, j), a.at(j, i)) {
                    return Err(Error::NotSymmetric { row: i, col: j });
                }
            }
        }
        let threshold = Wide::from(scale).mul(Wide::from(tolerance.relative()));
        let absolute = Wide::from(tolerance.absolute());
        let mut lower = Matrix::zeros(n, n)?;
        for i in 0..n {
            for j in 0..=i {
                let pairs = std::iter::once((a.at(i, j), 1.0)).chain(
                    lower.row_at(i)[..j]
                        .iter()
                        .copied()
                        .map(|x| -x)
                        .zip(lower.row_at(j)[..j].iter().copied()),
                );
                let operation = "Cholesky factorization";
                let value = if i == j {
                    let pivot = match dot(pairs.clone(), operation) {
                        Ok(value) if value.is_normal() => Wide::from(value),
                        _ => exact(pairs).wide(),
                    };
                    if pivot.is_negative()
                        || !pivot.cmp_abs(threshold).is_gt()
                        || !pivot.cmp_abs(absolute).is_gt()
                    {
                        return Err(Error::NotPositiveDefinite {
                            pivot: i,
                            value: pivot.value(operation)?,
                        });
                    }
                    pivot.sqrt().value(operation)?
                } else {
                    linear_div(pairs, lower.at(j, j), operation)?
                };
                lower.put(i, j, value);
            }
        }
        Ok(Self { lower })
    }

    /// Borrows the explicit lower triangular factor.
    pub fn l(&self) -> &Matrix {
        &self.lower
    }

    /// Solves Ax = b through the two triangular factors.
    pub fn solve(&self, b: &Vector) -> Result<Vector> {
        same_len(b.len(), self.lower.rows(), "Cholesky solve")?;
        let mut out = b.try_clone()?;
        substitute(&self.lower, &mut out.data, Triangle::Lower, false, false)?;
        substitute(&self.lower, &mut out.data, Triangle::Lower, true, false)?;
        Ok(out)
    }
}
