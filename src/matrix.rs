use crate::numerics::{
    Wide, abs_sum, buffer, checked, copy, dot, finite, finite_slice, norm, shape, size,
};
use crate::vector::same_len;
use crate::{Error, Result, Vector};

/// An owned dense matrix with contiguous row-major storage and finite entries.
///
/// Zero-length dimensions retain their exact shape. Public indexing uses
/// checked [Self::get], [Self::row], and [Self::set] methods.
#[derive(Debug, PartialEq)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    pub(crate) data: Vec<f64>,
}

impl Matrix {
    /// Takes ownership of contiguous row-major data after validating it.
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self> {
        let expected = size(rows, cols)?;
        if data.len() != expected {
            return Err(Error::LengthMismatch {
                expected,
                actual: data.len(),
            });
        }
        finite_slice(&data, "matrix")?;
        Ok(Self { rows, cols, data })
    }

    /// Copies a contiguous row-major slice after validating it.
    pub fn from_slice(rows: usize, cols: usize, values: &[f64]) -> Result<Self> {
        let expected = size(rows, cols)?;
        if values.len() != expected {
            return Err(Error::LengthMismatch {
                expected,
                actual: values.len(),
            });
        }
        finite_slice(values, "matrix")?;
        Ok(Self {
            rows,
            cols,
            data: copy(values)?,
        })
    }

    /// Copies a rectangular array into row-major storage.
    pub fn from_rows<const ROWS: usize, const COLS: usize>(
        rows: [[f64; COLS]; ROWS],
    ) -> Result<Self> {
        Self::from_fn(ROWS, COLS, |i, j| rows[i][j])
    }

    /// Evaluates a function once per entry in row-major order.
    ///
    /// The generated entries must be finite.
    pub fn from_fn(
        rows: usize,
        cols: usize,
        mut f: impl FnMut(usize, usize) -> f64,
    ) -> Result<Self> {
        let mut data = buffer(size(rows, cols)?)?;
        if cols != 0 {
            for i in 0..rows {
                for j in 0..cols {
                    let x = f(i, j);
                    if !x.is_finite() {
                        return Err(Error::NonFiniteInput {
                            operand: "generated matrix",
                            index: Some(data.len()),
                        });
                    }
                    data.push(x);
                }
            }
        }
        Ok(Self { rows, cols, data })
    }

    /// Creates a matrix of the requested shape filled with zeros.
    pub fn zeros(rows: usize, cols: usize) -> Result<Self> {
        let count = size(rows, cols)?;
        let mut data = buffer(count)?;
        data.resize(count, 0.0);
        Ok(Self { rows, cols, data })
    }

    /// Creates a square identity matrix.
    pub fn identity(n: usize) -> Result<Self> {
        let mut out = Self::zeros(n, n)?;
        for i in 0..n {
            out.put(i, i, 1.0);
        }
        Ok(out)
    }

    /// Returns an independently owned copy using fallible allocation.
    pub fn try_clone(&self) -> Result<Self> {
        Ok(Self {
            rows: self.rows,
            cols: self.cols,
            data: copy(&self.data)?,
        })
    }

    /// Returns the number of rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Returns the number of columns.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Returns the shape as (rows, columns).
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Borrows the row-major storage.
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Recovers the row-major buffer without reallocation.
    pub fn into_vec(self) -> Vec<f64> {
        self.data
    }

    /// Returns the requested entry if both zero-based indices are in bounds.
    pub fn get(&self, row: usize, col: usize) -> Option<f64> {
        (row < self.rows && col < self.cols).then(|| self.at(row, col))
    }

    /// Borrows a row if its zero-based index is in bounds.
    pub fn row(&self, row: usize) -> Option<&[f64]> {
        (row < self.rows).then(|| self.row_at(row))
    }

    /// Replaces one entry after validating both indices and the value.
    pub fn set(&mut self, row: usize, col: usize, value: f64) -> Result<()> {
        if row >= self.rows || col >= self.cols {
            return Err(Error::IndexOutOfBounds {
                index: (row, col),
                shape: self.shape(),
            });
        }
        finite(value, "matrix entry")?;
        self.put(row, col, value);
        Ok(())
    }

    /// Creates the transpose in independent row-major storage.
    pub fn transpose(&self) -> Result<Self> {
        Self::from_fn(self.cols, self.rows, |i, j| self.at(j, i))
    }

    /// Adds matrices of equal shape.
    pub fn add(&self, other: &Self) -> Result<Self> {
        self.zip_map(other, "matrix addition", |a, b| a + b)
    }

    /// Subtracts matrices of equal shape.
    pub fn sub(&self, other: &Self) -> Result<Self> {
        self.zip_map(other, "matrix subtraction", |a, b| a - b)
    }

    /// Multiplies corresponding elements of matrices of equal shape.
    pub fn hadamard(&self, other: &Self) -> Result<Self> {
        self.zip_map(other, "matrix elementwise multiplication", |a, b| a * b)
    }

    /// Multiplies each entry by a finite scalar.
    pub fn scale(&self, scalar: f64) -> Result<Self> {
        finite(scalar, "scale")?;
        let mut out = buffer(self.data.len())?;
        for &x in &self.data {
            out.push(checked(x * scalar, "matrix scaling")?);
        }
        Ok(Self {
            rows: self.rows,
            cols: self.cols,
            data: out,
        })
    }

    /// Multiplies by a vector whose length matches the column count.
    pub fn mul_vector(&self, rhs: &Vector) -> Result<Vector> {
        same_len(rhs.len(), self.cols, "matrix-vector multiplication")?;
        let mut out = Vector::zeros(self.rows)?;
        if self.cols != 0 {
            for (row, value) in out.data.iter_mut().enumerate() {
                *value = dot(
                    self.row_at(row)
                        .iter()
                        .copied()
                        .zip(rhs.data.iter().copied()),
                    "matrix-vector multiplication",
                )?;
            }
        }
        Ok(out)
    }

    /// Computes the matrix product using compensated inner products.
    ///
    /// The inner dimensions must match. A zero inner dimension produces a
    /// zero matrix. A row-major copy of the transposed right-hand operand
    /// keeps inner product reads contiguous.
    pub fn mul(&self, rhs: &Self) -> Result<Self> {
        shape(rhs.shape(), (self.cols, rhs.cols), "matrix multiplication")?;
        let mut out = Self::zeros(self.rows, rhs.cols)?;
        if out.data.is_empty() || self.cols == 0 {
            return Ok(out);
        }
        let transposed = rhs.transpose()?;
        for i in 0..self.rows {
            let lhs = self.row_at(i);
            for j in 0..rhs.cols {
                let rhs = transposed.row_at(j);
                out.put(
                    i,
                    j,
                    dot(
                        lhs.iter().copied().zip(rhs.iter().copied()),
                        "matrix multiplication",
                    )?,
                );
            }
        }
        Ok(out)
    }

    /// Returns the compensated diagonal sum of a square matrix.
    pub fn trace(&self) -> Result<f64> {
        let n = self.square()?;
        dot((0..n).map(|i| (self.at(i, i), 1.0)), "matrix trace")
    }

    /// Returns the scaled Frobenius norm.
    pub fn norm_frobenius(&self) -> Result<f64> {
        norm(self.data.iter().copied()).value("Frobenius norm")
    }

    /// Returns the maximum absolute row sum, or zero for an empty shape.
    pub fn norm_inf(&self) -> Result<f64> {
        self.wide_inf().value("matrix infinity norm")
    }

    pub(crate) fn wide_inf(&self) -> Wide {
        if self.cols == 0 {
            return Wide::default();
        }
        self.data
            .chunks_exact(self.cols)
            .map(|row| abs_sum(row.iter().copied()))
            .max_by(|a, b| a.cmp_abs(*b))
            .unwrap_or_default()
    }

    pub(crate) fn square(&self) -> Result<usize> {
        if self.rows == self.cols {
            Ok(self.rows)
        } else {
            Err(Error::NotSquare {
                shape: self.shape(),
            })
        }
    }

    pub(crate) fn max_abs(&self) -> f64 {
        self.data.iter().fold(0.0, |max, x| max.max(x.abs()))
    }

    pub(crate) fn row_at(&self, row: usize) -> &[f64] {
        &self.data[row * self.cols..(row + 1) * self.cols]
    }

    pub(crate) fn at(&self, row: usize, col: usize) -> f64 {
        self.data[row * self.cols + col]
    }

    pub(crate) fn put(&mut self, row: usize, col: usize, value: f64) {
        self.data[row * self.cols + col] = value;
    }

    fn zip_map(
        &self,
        other: &Self,
        operation: &'static str,
        f: impl Fn(f64, f64) -> f64,
    ) -> Result<Self> {
        shape(other.shape(), self.shape(), operation)?;
        let mut out = buffer(self.data.len())?;
        for (&a, &b) in self.data.iter().zip(&other.data) {
            out.push(checked(f(a, b), operation)?);
        }
        Ok(Self {
            rows: self.rows,
            cols: self.cols,
            data: out,
        })
    }
}
