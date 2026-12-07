mod binary;
pub(crate) use binary::{Wide, exact, linear_div};

use crate::{Error, Result};

/// Constants for binary64 computation.
pub mod constants {
    pub use std::f64::consts::{E, FRAC_PI_2, LN_2, LN_10, PI, SQRT_2, TAU};

    /// Gap between one and the next representable binary64 value.
    pub const EPSILON: f64 = f64::EPSILON;
    /// Half the spacing above one, for round-to-nearest analysis.
    pub const UNIT_ROUNDOFF: f64 = f64::EPSILON / 2.0;
    /// Smallest positive normal binary64 value.
    pub const MIN_POSITIVE_NORMAL: f64 = f64::MIN_POSITIVE;
    /// Smallest positive binary64 value, including subnormals.
    pub const MIN_POSITIVE_SUBNORMAL: f64 = f64::from_bits(1);
}

/// Maximum number of elements per owned array and maximum length of each axis.
///
/// A full binary64 buffer at this cap occupies 128 MiB. Individual callers
/// control their total memory use across concurrently live buffers.
pub const MAX_ELEMENTS: usize = 1 << 24;

/// A finite, nonnegative absolute and relative tolerance.
///
/// A magnitude passes the near-zero test if it is at most the greater of the
/// absolute tolerance and the relative tolerance times a reference scale.
/// The default is zero absolute tolerance and eight times machine epsilon
/// relative tolerance. Select a tolerance that matches the scaling and
/// uncertainty of your problem.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tolerance {
    absolute: f64,
    relative: f64,
}

impl Tolerance {
    /// Tests for exact zero in working precision.
    pub const EXACT: Self = Self {
        absolute: 0.0,
        relative: 0.0,
    };

    /// Constructs a tolerance or rejects negative and nonfinite components.
    pub fn new(absolute: f64, relative: f64) -> Result<Self> {
        finite(absolute, "absolute tolerance")?;
        finite(relative, "relative tolerance")?;
        if absolute < 0.0 || relative < 0.0 {
            return Err(Error::InvalidDomain {
                requirement: "tolerances must be nonnegative",
            });
        }
        Ok(Self { absolute, relative })
    }

    /// Returns the absolute tolerance.
    pub fn absolute(self) -> f64 {
        self.absolute
    }

    /// Returns the relative tolerance.
    pub fn relative(self) -> f64 {
        self.relative
    }

    /// Compares finite inputs using the larger of their absolute magnitudes.
    pub fn close(self, a: f64, b: f64) -> Result<bool> {
        finite(a, "first comparison value")?;
        finite(b, "second comparison value")?;
        Ok(self.close_finite(a, b))
    }

    pub(crate) fn close_finite(self, a: f64, b: f64) -> bool {
        let scale = a.abs().max(b.abs());
        let delta = (a - b).abs();
        if delta.is_finite() {
            self.small(delta, scale)
        } else {
            (a * 0.5 - b * 0.5).abs() / (scale * 0.5) <= self.relative
        }
    }

    pub(crate) fn small(self, magnitude: f64, scale: f64) -> bool {
        magnitude <= self.absolute
            || (self.relative > 0.0 && scale > 0.0 && magnitude / scale <= self.relative)
    }
}

impl Default for Tolerance {
    fn default() -> Self {
        Self {
            absolute: 0.0,
            relative: 8.0 * f64::EPSILON,
        }
    }
}

/// Sums finite inputs with Neumaier compensation and an exact overflow fallback.
///
/// Returns zero for empty input and an overflow error if the rounded result
/// exceeds binary64 range.
pub fn compensated_sum(values: &[f64]) -> Result<f64> {
    finite_slice(values, "summands")?;
    dot(values.iter().map(|&x| (x, 1.0)), "sum")
}

/// Computes the Euclidean norm of finite inputs using scaled squares.
///
/// Empty input has norm zero. An unrepresentable norm returns an overflow error.
pub fn scaled_norm(values: &[f64]) -> Result<f64> {
    finite_slice(values, "norm input")?;
    norm(values.iter().copied()).value("Euclidean norm")
}

pub(crate) fn finite(x: f64, operand: &'static str) -> Result<()> {
    if x.is_finite() {
        Ok(())
    } else {
        Err(Error::NonFiniteInput {
            operand,
            index: None,
        })
    }
}

pub(crate) fn finite_slice(xs: &[f64], operand: &'static str) -> Result<()> {
    match xs.iter().position(|x| !x.is_finite()) {
        Some(index) => Err(Error::NonFiniteInput {
            operand,
            index: Some(index),
        }),
        None => Ok(()),
    }
}

pub(crate) fn checked(value: f64, operation: &'static str) -> Result<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(Error::Overflow { operation })
    }
}

pub(crate) fn size(rows: usize, cols: usize) -> Result<usize> {
    let count = rows.checked_mul(cols).ok_or(Error::SizeOverflow)?;
    limit(count.max(rows).max(cols))?;
    Ok(count)
}

pub(crate) fn limit(count: usize) -> Result<()> {
    if count > MAX_ELEMENTS {
        return Err(Error::ResourceLimit {
            requested: count,
            limit: MAX_ELEMENTS,
        });
    }
    Ok(())
}

pub(crate) fn buffer<T>(count: usize) -> Result<Vec<T>> {
    limit(count)?;
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(count)
        .map_err(|_| Error::AllocationFailed { elements: count })?;
    Ok(buffer)
}

pub(crate) fn copy<T: Copy>(values: &[T]) -> Result<Vec<T>> {
    let mut data = buffer(values.len())?;
    data.extend_from_slice(values);
    Ok(data)
}

pub(crate) fn shape(
    actual: (usize, usize),
    expected: (usize, usize),
    operation: &'static str,
) -> Result<()> {
    if actual == expected {
        Ok(())
    } else {
        Err(Error::DimensionMismatch {
            operation,
            expected,
            actual,
        })
    }
}

#[derive(Default)]
pub(crate) struct Sum {
    total: f64,
    correction: f64,
}

impl Sum {
    #[inline]
    pub(crate) fn add(&mut self, x: f64) {
        let next = self.total + x;
        let error = if self.total.abs() >= x.abs() {
            (self.total - next) + x
        } else {
            (x - next) + self.total
        };
        self.correction += error;
        self.total = next;
    }

    pub(crate) fn value(&self) -> f64 {
        self.total + self.correction
    }
}

pub(crate) fn dot(
    pairs: impl Iterator<Item = (f64, f64)> + Clone,
    operation: &'static str,
) -> Result<f64> {
    let mut sum = Sum::default();
    let mut largest = 0.0_f64;
    for (a, b) in pairs.clone() {
        let product = a * b;
        if product.abs() < f64::MIN_POSITIVE && a != 0.0 && b != 0.0 {
            return exact(pairs).value(operation);
        }
        largest = largest.max(product.abs());
        sum.add(product);
    }
    let value = sum.value();
    if !value.is_finite()
        || value.is_subnormal()
        || (largest > 0.0 && value.abs() <= largest * 1.490_116_119_384_765_6e-8)
    {
        return exact(pairs).value(operation);
    }
    Ok(value)
}

#[derive(Default)]
pub(crate) struct Norm {
    pub(crate) scale: f64,
    squares: Sum,
}

impl Norm {
    pub(crate) fn add(&mut self, x: f64) {
        let x = x.abs();
        if x > self.scale {
            let ratio = self.scale / x;
            self.squares = Sum {
                total: self.squares.value() * ratio * ratio,
                correction: 0.0,
            };
            self.scale = x;
        }
        if x != 0.0 {
            let ratio = x / self.scale;
            self.squares.add(ratio * ratio);
        }
    }

    pub(crate) fn root(&self) -> f64 {
        self.squares.value().sqrt()
    }

    pub(crate) fn wide(&self) -> Wide {
        Wide::from(self.scale).mul(Wide::from(self.root()))
    }

    pub(crate) fn value(&self, operation: &'static str) -> Result<f64> {
        checked(self.scale * self.root(), operation)
    }
}

pub(crate) fn norm(values: impl IntoIterator<Item = f64>) -> Norm {
    let mut result = Norm::default();
    for x in values {
        result.add(x);
    }
    result
}

pub(crate) fn abs_sum(values: impl Iterator<Item = f64> + Clone) -> Wide {
    let mut sum = Sum::default();
    for x in values.clone() {
        sum.add(x.abs());
    }
    let value = sum.value();
    if value.is_finite() {
        Wide::from(value)
    } else {
        exact(values.map(|x| (x.abs(), 1.0))).wide()
    }
}
