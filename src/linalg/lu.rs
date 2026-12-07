use crate::numerics::{Wide, buffer, checked};
use crate::vector::same_len;
use crate::{Error, Matrix, Result, Tolerance, Vector};

use super::triangular::{Triangle, substitute};

/// Packed partial-pivoting LU factorization of a square matrix.
///
/// The convention is PA = LU, where row i of PA equals row
/// `permutation()[i]` of A. L is unit lower triangular and U is upper triangular.
/// Ties in pivot magnitude keep the earliest row in the working order.
#[derive(Debug)]
pub struct Lu {
    packed: Matrix,
    permutation: Vec<usize>,
    odd_permutation: bool,
    input_norm: Wide,
}

impl Lu {
    /// Factors a square matrix or reports a numerically singular pivot.
    ///
    /// The reference scale for all pivot tests is the largest absolute input
    /// entry. The 0-by-0 matrix has an empty valid factorization. Elimination
    /// can fail if a finite factor cannot be stored.
    pub fn decompose(a: &Matrix, tolerance: Tolerance) -> Result<Self> {
        let n = a.square()?;
        let mut packed = a.try_clone()?;
        let mut permutation = buffer(n)?;
        permutation.extend(0..n);
        let mut odd_permutation = false;
        let scale = a.max_abs();

        for k in 0..n {
            let mut pivot = k;
            let mut magnitude = packed.at(k, k).abs();
            for i in k + 1..n {
                let candidate = packed.at(i, k).abs();
                if candidate > magnitude {
                    pivot = i;
                    magnitude = candidate;
                }
            }
            if tolerance.small(magnitude, scale) {
                return Err(Error::Singular {
                    pivot: k,
                    magnitude,
                    scale,
                });
            }
            if pivot != k {
                for j in 0..n {
                    packed.data.swap(k * n + j, pivot * n + j);
                }
                permutation.swap(k, pivot);
                odd_permutation = !odd_permutation;
            }
            let (top, below) = packed.data.split_at_mut((k + 1) * n);
            let pivot_row = &top[k * n..];
            for row in below.chunks_exact_mut(n) {
                let multiplier = row[k] / pivot_row[k];
                if multiplier == 0.0 && row[k] != 0.0 {
                    return Err(Error::Underflow {
                        operation: "LU multiplier",
                    });
                }
                row[k] = multiplier;
                for (entry, &upper) in row[k + 1..].iter_mut().zip(&pivot_row[k + 1..]) {
                    *entry = checked((-multiplier).mul_add(upper, *entry), "LU elimination")?;
                }
            }
        }
        Ok(Self {
            packed,
            permutation,
            odd_permutation,
            input_norm: a.wide_inf(),
        })
    }

    /// Returns the dimension of the original square matrix.
    pub fn size(&self) -> usize {
        self.packed.rows()
    }

    /// Borrows the mapping from permuted row indices to original row indices.
    pub fn permutation(&self) -> &[usize] {
        &self.permutation
    }

    /// Extracts the lower triangular factor with explicit unit diagonal.
    pub fn l(&self) -> Result<Matrix> {
        Matrix::from_fn(self.size(), self.size(), |i, j| match i.cmp(&j) {
            std::cmp::Ordering::Greater => self.packed.at(i, j),
            std::cmp::Ordering::Equal => 1.0,
            std::cmp::Ordering::Less => 0.0,
        })
    }

    /// Extracts the upper triangular factor.
    pub fn u(&self) -> Result<Matrix> {
        Matrix::from_fn(self.size(), self.size(), |i, j| {
            if i <= j { self.packed.at(i, j) } else { 0.0 }
        })
    }

    /// Solves Ax = b using the stored permutation and triangular factors.
    pub fn solve(&self, b: &Vector) -> Result<Vector> {
        same_len(b.len(), self.size(), "LU solve")?;
        let mut x = Vector::zeros(self.size())?;
        self.solve_into(b.as_slice(), &mut x.data)?;
        Ok(x)
    }

    /// Solves the transposed system Aᵀx = b.
    pub fn solve_transpose(&self, b: &Vector) -> Result<Vector> {
        same_len(b.len(), self.size(), "transposed LU solve")?;
        let mut work = b.try_clone()?;
        let mut x = Vector::zeros(self.size())?;
        self.solve_transpose_into(&mut work.data, &mut x.data)?;
        Ok(x)
    }

    /// Solves AX = B, treating columns of B as independent right-hand sides.
    pub fn solve_matrix(&self, b: &Matrix) -> Result<Matrix> {
        let n = self.size();
        crate::numerics::shape(b.shape(), (n, b.cols()), "LU matrix solve")?;
        let mut x = Matrix::zeros(n, b.cols())?;
        if x.data.is_empty() {
            return Ok(x);
        }
        let mut column = Vector::zeros(n)?;
        for j in 0..b.cols() {
            for i in 0..n {
                column.data[i] = b.at(self.permutation[i], j);
            }
            self.solve_permuted(&mut column.data)?;
            for (i, &value) in column.data.iter().enumerate() {
                x.put(i, j, value);
            }
        }
        Ok(x)
    }

    /// Returns the determinant from the signed product of the upper pivots.
    ///
    /// Accumulates the exponent separately to avoid premature overflow and
    /// underflow. The final result can overflow or round to signed zero.
    pub fn determinant(&self) -> Result<f64> {
        let mut value = Wide::from(if self.odd_permutation { -1.0 } else { 1.0 });
        for i in 0..self.size() {
            value = value.mul(Wide::from(self.packed.at(i, i)));
        }
        value.value("determinant")
    }

    /// Forms the inverse by solving for identity columns.
    pub fn inverse(&self) -> Result<Matrix> {
        let n = self.size();
        let mut out = Matrix::zeros(n, n)?;
        let mut work = Vector::zeros(n)?;
        for j in 0..n {
            for (value, &source) in work.data.iter_mut().zip(&self.permutation) {
                *value = f64::from(source == j);
            }
            self.solve_permuted(&mut work.data)?;
            for (i, &value) in work.data.iter().enumerate() {
                out.put(i, j, value);
            }
        }
        Ok(out)
    }

    pub(crate) fn input_norm(&self) -> Wide {
        self.input_norm
    }

    pub(crate) fn solve_into(&self, b: &[f64], x: &mut [f64]) -> Result<()> {
        for (value, &source) in x.iter_mut().zip(&self.permutation) {
            *value = b[source];
        }
        self.solve_permuted(x)
    }

    pub(crate) fn solve_transpose_into(&self, work: &mut [f64], x: &mut [f64]) -> Result<()> {
        substitute(&self.packed, work, Triangle::Upper, true, false)?;
        substitute(&self.packed, work, Triangle::Lower, true, true)?;
        for (&value, &source) in work.iter().zip(&self.permutation) {
            x[source] = value;
        }
        Ok(())
    }

    fn solve_permuted(&self, x: &mut [f64]) -> Result<()> {
        substitute(&self.packed, x, Triangle::Lower, false, true)?;
        substitute(&self.packed, x, Triangle::Upper, false, false)
    }
}
