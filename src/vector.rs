use crate::numerics::{self, buffer, checked, copy, dot, finite, finite_slice, norm, shape};
use crate::{Error, Result};

/// An owned contiguous vector of finite binary64 values.
///
/// Indexing through [Self::get] and [Self::set] reports invalid inputs without
/// panicking. Subnormal values and signed zeros are accepted.
#[derive(Debug, PartialEq)]
pub struct Vector {
    pub(crate) data: Vec<f64>,
}

impl Vector {
    /// Takes ownership of a buffer after validating every value and its length.
    pub fn from_vec(data: Vec<f64>) -> Result<Self> {
        numerics::limit(data.len())?;
        finite_slice(&data, "vector")?;
        Ok(Self { data })
    }

    /// Copies finite values from a slice.
    pub fn from_slice(values: &[f64]) -> Result<Self> {
        numerics::limit(values.len())?;
        finite_slice(values, "vector")?;
        Ok(Self {
            data: copy(values)?,
        })
    }

    /// Creates a zero vector using fallible allocation.
    pub fn zeros(len: usize) -> Result<Self> {
        let mut data = buffer(len)?;
        data.resize(len, 0.0);
        Ok(Self { data })
    }

    /// Returns an independently owned copy using fallible allocation.
    pub fn try_clone(&self) -> Result<Self> {
        Ok(Self {
            data: copy(&self.data)?,
        })
    }

    /// Returns the number of entries.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Reports whether the vector has zero entries.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Borrows the contiguous entries.
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Recovers the owned buffer without reallocation.
    pub fn into_vec(self) -> Vec<f64> {
        self.data
    }

    /// Returns a copy of the value at a zero-based index, if present.
    pub fn get(&self, index: usize) -> Option<f64> {
        self.data.get(index).copied()
    }

    /// Replaces a single entry after checking the index and value.
    pub fn set(&mut self, index: usize, value: f64) -> Result<()> {
        let len = self.len();
        let entry = self.data.get_mut(index).ok_or(Error::IndexOutOfBounds {
            index: (index, 0),
            shape: (len, 1),
        })?;
        finite(value, "vector entry")?;
        *entry = value;
        Ok(())
    }

    /// Adds vectors of the same length.
    pub fn add(&self, other: &Self) -> Result<Self> {
        self.zip_map(other, "vector addition", |a, b| a + b)
    }

    /// Subtracts vectors of the same length.
    pub fn sub(&self, other: &Self) -> Result<Self> {
        self.zip_map(other, "vector subtraction", |a, b| a - b)
    }

    /// Multiplies corresponding entries of vectors of the same length.
    pub fn hadamard(&self, other: &Self) -> Result<Self> {
        self.zip_map(other, "vector elementwise multiplication", |a, b| a * b)
    }

    /// Multiplies each entry by a finite scalar.
    pub fn scale(&self, scalar: f64) -> Result<Self> {
        finite(scalar, "scale")?;
        let mut out = buffer(self.len())?;
        for &x in &self.data {
            out.push(checked(x * scalar, "vector scaling")?);
        }
        Ok(Self { data: out })
    }

    /// Computes a compensated inner product of vectors of the same length.
    pub fn dot(&self, other: &Self) -> Result<f64> {
        same_len(other.len(), self.len(), "vector dot product")?;
        dot(
            self.data.iter().copied().zip(other.data.iter().copied()),
            "vector dot product",
        )
    }

    /// Returns the sum of absolute entries, or an overflow error.
    pub fn norm_l1(&self) -> Result<f64> {
        numerics::abs_sum(self.data.iter().copied()).value("vector L1 norm")
    }

    /// Returns the scaled Euclidean norm, or an overflow error.
    pub fn norm_l2(&self) -> Result<f64> {
        norm(self.data.iter().copied()).value("vector L2 norm")
    }

    /// Returns the maximum absolute entry, or zero for an empty vector.
    pub fn norm_inf(&self) -> f64 {
        self.data.iter().fold(0.0, |max, x| max.max(x.abs()))
    }

    /// Returns a vector with Euclidean norm approximately one.
    ///
    /// The zero vector and empty vector are outside the domain. Scaling before
    /// division also handles vectors whose unscaled norm would overflow.
    pub fn normalized(&self) -> Result<Self> {
        let n = norm(self.data.iter().copied());
        if n.scale == 0.0 {
            return Err(Error::InvalidDomain {
                requirement: "normalization requires a nonzero vector",
            });
        }
        let mut out = buffer(self.len())?;
        let root = n.root();
        out.extend(self.data.iter().map(|&x| (x / n.scale) / root));
        Ok(Self { data: out })
    }

    /// Computes the Euclidean distance between vectors of the same length.
    pub fn distance_l2(&self, other: &Self) -> Result<f64> {
        let differences = self.differences(other, "vector L2 distance")?;
        let mut n = numerics::Norm::default();
        for difference in differences {
            n.add(difference?);
        }
        n.value("vector L2 distance")
    }

    /// Computes the L1 distance between vectors of the same length.
    pub fn distance_l1(&self, other: &Self) -> Result<f64> {
        let differences = self.differences(other, "vector L1 distance")?;
        let mut sum = numerics::Sum::default();
        for difference in differences {
            sum.add(difference?.abs());
        }
        checked(sum.value(), "vector L1 distance")
    }

    /// Computes the maximum absolute entrywise difference.
    pub fn distance_inf(&self, other: &Self) -> Result<f64> {
        let mut differences = self.differences(other, "vector infinity distance")?;
        differences.try_fold(0.0_f64, |max, difference| Ok(max.max(difference?.abs())))
    }

    fn differences<'a>(
        &'a self,
        other: &'a Self,
        operation: &'static str,
    ) -> Result<impl Iterator<Item = Result<f64>> + 'a> {
        same_len(other.len(), self.len(), operation)?;
        Ok(self
            .data
            .iter()
            .zip(&other.data)
            .map(move |(&a, &b)| checked(a - b, operation)))
    }

    fn zip_map(
        &self,
        other: &Self,
        operation: &'static str,
        f: impl Fn(f64, f64) -> f64,
    ) -> Result<Self> {
        same_len(other.len(), self.len(), operation)?;
        let mut out = buffer(self.len())?;
        for (&a, &b) in self.data.iter().zip(&other.data) {
            out.push(checked(f(a, b), operation)?);
        }
        Ok(Self { data: out })
    }
}

pub(crate) fn same_len(actual: usize, expected: usize, operation: &'static str) -> Result<()> {
    shape((actual, 1), (expected, 1), operation)
}
