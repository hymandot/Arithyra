use crate::numerics::{Wide, buffer, checked, dot, exact, norm};
use crate::vector::same_len;
use crate::{Error, Matrix, Result, Tolerance, Vector};

use super::require_tall;
use super::triangular::{Triangle, substitute};

/// Compact Householder QR of an m-by-n matrix, with k = min(m, n).
///
/// The economy factors have dimensions m-by-k and k-by-n. The convention
/// is A[:, permutation] = QR. The implicit full orthogonal map is m-by-m
/// and is available through [Self::apply_q] and [Self::apply_q_transpose].
#[derive(Debug)]
pub struct Qr {
    packed: Matrix,
    tau: Vec<f64>,
    permutation: Vec<usize>,
    scale: f64,
    pivoted: bool,
}

impl Qr {
    /// Factors A = QR without column pivoting.
    pub fn decompose(a: &Matrix) -> Result<Self> {
        Self::factor(a, false)
    }

    /// Factors a column permutation of A using greedy trailing column norms.
    ///
    /// Norms are recomputed from the current tails at each step. Equal norms
    /// retain the earliest working column.
    pub fn decompose_pivoted(a: &Matrix) -> Result<Self> {
        Self::factor(a, true)
    }

    fn factor(a: &Matrix, pivoted: bool) -> Result<Self> {
        let (m, n) = a.shape();
        let k = m.min(n);
        let mut packed = a.try_clone()?;
        let mut tau = buffer(k)?;
        let mut permutation = buffer(n)?;
        permutation.extend(0..n);

        for j in 0..k {
            let tail_norm = |matrix: &Matrix, col| norm((j..m).map(|i| matrix.at(i, col)));
            let mut selected = j;
            let mut length = tail_norm(&packed, j);
            if pivoted {
                let mut largest = length.wide();
                for col in j + 1..n {
                    let candidate = tail_norm(&packed, col);
                    let magnitude = candidate.wide();
                    if magnitude.cmp_abs(largest).is_gt() {
                        largest = magnitude;
                        selected = col;
                        length = candidate;
                    }
                }
            }
            if selected != j {
                for row in packed.data.chunks_exact_mut(n) {
                    row.swap(j, selected);
                }
                permutation.swap(j, selected);
            }

            let leading = packed.at(j, j);
            if (j + 1..m).all(|i| packed.at(i, j) == 0.0) {
                tau.push(0.0);
                continue;
            }

            let sign = 1.0_f64.copysign(leading);
            let root = length.root();
            let strength = 1.0 + ((leading / length.scale) / root).abs();
            let diagonal = -sign * length.value("QR diagonal")?;
            for i in j + 1..m {
                let input = packed.at(i, j);
                let value = (input / length.scale) / (sign * root * strength);
                if value == 0.0 && input != 0.0 {
                    return Err(Error::Underflow {
                        operation: "Householder reflector",
                    });
                }
                packed.put(i, j, value);
            }
            packed.put(j, j, diagonal);
            tau.push(strength);
            for col in j + 1..n {
                let vector = |i| reflector_entry(&packed, j, i);
                let projection = project(j, m, strength, vector, |i| packed.at(i, col));
                for i in j..m {
                    let coefficient = reflector_entry(&packed, j, i);
                    let entry = transform(projection, coefficient, packed.at(i, col))?;
                    packed.put(i, col, entry);
                }
            }
        }
        Ok(Self {
            packed,
            tau,
            permutation,
            scale: a.max_abs(),
            pivoted,
        })
    }

    /// Maps each working column to its original column index.
    pub fn permutation(&self) -> &[usize] {
        &self.permutation
    }

    /// Materializes the economy orthogonal factor.
    pub fn q(&self) -> Result<Matrix> {
        let mut q = Matrix::zeros(self.packed.rows(), self.tau.len())?;
        for i in 0..self.tau.len() {
            q.put(i, i, 1.0);
        }
        self.apply(&mut q, false)?;
        Ok(q)
    }

    /// Materializes the upper trapezoidal economy factor.
    pub fn r(&self) -> Result<Matrix> {
        Matrix::from_fn(self.tau.len(), self.packed.cols(), |i, j| {
            if i <= j { self.packed.at(i, j) } else { 0.0 }
        })
    }

    /// Applies the full orthogonal map to a vector of length m.
    pub fn apply_q(&self, x: &Vector) -> Result<Vector> {
        self.apply_vector(x, false)
    }

    /// Applies the transpose of the full orthogonal map to a vector of length m.
    pub fn apply_q_transpose(&self, x: &Vector) -> Result<Vector> {
        self.apply_vector(x, true)
    }

    /// Solves a full-column-rank least-squares problem using these factors.
    ///
    /// A right-hand side must match the input's row count. The pivot threshold
    /// uses the largest absolute input entry. For unpivoted factors with a
    /// small diagonal, this method retries with a pivoted factorization of R.
    pub fn least_squares(&self, b: &Vector, tolerance: Tolerance) -> Result<Vector> {
        require_tall(&self.packed)?;
        same_len(b.len(), self.packed.rows(), "least squares")?;
        let n = self.packed.cols();
        let rank = self.leading_rank(tolerance);
        if self.pivoted && rank != n {
            return Err(Error::RankDeficient { rank, required: n });
        }
        if n == 0 {
            return Vector::zeros(0);
        }
        let mut transformed = self.apply_q_transpose(b)?;
        transformed.data.truncate(n);
        if rank != n {
            let mut pivoted = Self::decompose_pivoted(&self.r()?)?;
            pivoted.scale = self.scale;
            return pivoted.least_squares(&transformed, tolerance);
        }
        substitute(
            &self.packed,
            &mut transformed.data,
            Triangle::Upper,
            false,
            false,
        )?;
        if !self.pivoted {
            return Ok(transformed);
        }
        let mut x = Vector::zeros(n)?;
        for (&value, &column) in transformed.data.iter().zip(&self.permutation) {
            x.data[column] = value;
        }
        Ok(x)
    }

    pub(crate) fn leading_rank(&self, tolerance: Tolerance) -> usize {
        (0..self.tau.len())
            .take_while(|&i| !tolerance.small(self.packed.at(i, i).abs(), self.scale))
            .count()
    }

    fn apply_vector(&self, x: &Vector, transpose: bool) -> Result<Vector> {
        let m = self.packed.rows();
        same_len(x.len(), m, "Householder application")?;
        let mut work = Matrix::from_slice(m, 1, x.as_slice())?;
        self.apply(&mut work, transpose)?;
        Ok(Vector {
            data: work.into_vec(),
        })
    }

    fn apply(&self, matrix: &mut Matrix, transpose: bool) -> Result<()> {
        let m = self.packed.rows();
        for step in 0..self.tau.len() {
            let j = if transpose {
                step
            } else {
                self.tau.len() - 1 - step
            };
            let strength = self.tau[j];
            if strength == 0.0 {
                continue;
            }
            for col in 0..matrix.cols() {
                let vector = |i| reflector_entry(&self.packed, j, i);
                let projection = project(j, m, strength, vector, |i| matrix.at(i, col));
                for i in j..m {
                    let entry = transform(projection, vector(i), matrix.at(i, col))?;
                    matrix.put(i, col, entry);
                }
            }
        }
        Ok(())
    }
}

fn reflector_entry(matrix: &Matrix, j: usize, i: usize) -> f64 {
    if i == j { 1.0 } else { matrix.at(i, j) }
}

#[derive(Clone, Copy)]
enum Projection {
    Normal(f64),
    Extended(Wide),
}

fn project(
    j: usize,
    m: usize,
    strength: f64,
    vector: impl Fn(usize) -> f64 + Copy,
    input: impl Fn(usize) -> f64 + Copy,
) -> Projection {
    let pairs = (j..m).map(|i| (vector(i), input(i)));
    if let Ok(value) = dot(pairs.clone(), "Householder projection")
        && value.is_normal()
        && (value * strength).is_finite()
    {
        return Projection::Normal(value * strength);
    }
    Projection::Extended(exact(pairs).wide().mul(Wide::from(strength)))
}

fn transform(projection: Projection, coefficient: f64, value: f64) -> Result<f64> {
    let operation = "Householder update";
    match projection {
        Projection::Normal(product) => checked((-coefficient).mul_add(product, value), operation),
        Projection::Extended(product) => Wide::from(value)
            .add(Wide::from(-coefficient).mul(product))
            .value(operation),
    }
}
