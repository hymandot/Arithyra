use crate::numerics::{Wide, checked, exact, finite, norm};
use crate::{Error, Result};

/// A complex number with finite binary64 real and imaginary components.
///
/// Arithmetic reports overflow and accepts gradual underflow and signed zeros.
/// The principal argument and logarithm use a cut along the negative real
/// axis. A positive imaginary zero selects the upper side (+π), and a
/// negative imaginary zero selects the lower side (−π).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Complex64 {
    re: f64,
    im: f64,
}

impl Complex64 {
    /// The additive identity.
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };
    /// The multiplicative identity.
    pub const ONE: Self = Self { re: 1.0, im: 0.0 };
    /// The imaginary unit.
    pub const I: Self = Self { re: 0.0, im: 1.0 };

    /// Constructs a complex number from two finite components.
    pub fn new(re: f64, im: f64) -> Result<Self> {
        finite(re, "real component")?;
        finite(im, "imaginary component")?;
        Ok(Self { re, im })
    }

    /// Returns the real component.
    pub fn re(self) -> f64 {
        self.re
    }

    /// Returns the imaginary component.
    pub fn im(self) -> f64 {
        self.im
    }

    /// Returns the complex conjugate, including reversal of imaginary zero.
    pub fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    /// Adds two complex numbers.
    #[allow(clippy::should_implement_trait)]
    pub fn add(self, rhs: Self) -> Result<Self> {
        Self::output(self.re + rhs.re, self.im + rhs.im, "complex addition")
    }

    /// Subtracts two complex numbers.
    #[allow(clippy::should_implement_trait)]
    pub fn sub(self, rhs: Self) -> Result<Self> {
        Self::output(self.re - rhs.re, self.im - rhs.im, "complex subtraction")
    }

    /// Multiplies two complex numbers, accumulating each component before rounding.
    #[allow(clippy::should_implement_trait)]
    pub fn mul(self, rhs: Self) -> Result<Self> {
        let operation = "complex multiplication";
        Ok(Self {
            re: exact([(self.re, rhs.re), (-self.im, rhs.im)]).value(operation)?,
            im: exact([(self.re, rhs.im), (self.im, rhs.re)]).value(operation)?,
        })
    }

    /// Divides by a nonzero complex denominator using extended exponents.
    ///
    /// Exact product sums avoid intermediate overflow and cancellation before
    /// the quotient is rounded. Exact component cancellation produces +0.
    /// Pure-axis denominators use direct scalar division.
    #[allow(clippy::should_implement_trait)]
    pub fn div(self, rhs: Self) -> Result<Self> {
        let operation = "complex division";
        if rhs.im == 0.0 {
            if rhs.re == 0.0 {
                return Err(Error::InvalidDomain {
                    requirement: "complex division requires a nonzero denominator",
                });
            }
            return Self::output(self.re / rhs.re, self.im / rhs.re, operation);
        }
        if rhs.re == 0.0 {
            return Self::output(self.im / rhs.im, -self.re / rhs.im, operation);
        }
        let denominator = exact([(rhs.re, rhs.re), (rhs.im, rhs.im)]).wide();
        let real = exact([(self.re, rhs.re), (self.im, rhs.im)]).wide();
        let imag = exact([(self.im, rhs.re), (-self.re, rhs.im)]).wide();
        Ok(Self {
            re: real.div(denominator).value(operation)?,
            im: imag.div(denominator).value(operation)?,
        })
    }

    /// Returns the scaled Euclidean magnitude.
    pub fn abs(self) -> Result<f64> {
        norm([self.re, self.im]).value("complex magnitude")
    }

    /// Returns the principal argument in [-π, π] with signed-zero endpoints.
    ///
    /// Both components zero have no defined argument.
    pub fn arg(self) -> Result<f64> {
        if self.re == 0.0 && self.im == 0.0 {
            return Err(Error::InvalidDomain {
                requirement: "complex zero has no argument",
            });
        }
        Ok(self.im.atan2(self.re))
    }

    /// Returns exp(z) = exp(Re z)(cos(Im z) + i sin(Im z)).
    ///
    /// The exponential scale is kept separate when it exceeds the normal
    /// binary64 range. Any overflowing output component yields an error.
    pub fn exp(self) -> Result<Self> {
        let operation = "complex exponential";
        if self.re > 1500.0 {
            return Err(Error::Overflow { operation });
        }
        let (sin, cos) = self.im.sin_cos();
        if self.re < -1500.0 {
            return Ok(Self {
                re: 0.0_f64.copysign(cos),
                im: 0.0_f64.copysign(sin),
            });
        }
        let radius = self.re.exp();
        if radius.is_normal() {
            return Self::output(radius * cos, radius * sin, operation);
        }
        let half = Wide::from((self.re * 0.5).exp());
        let radius = half.mul(half);
        Ok(Self {
            re: radius.mul(Wide::from(cos)).value(operation)?,
            im: radius.mul(Wide::from(sin)).value(operation)?,
        })
    }

    /// Returns the principal logarithm ln(|z|) + i arg(z).
    ///
    /// Zero is outside the domain. The magnitude itself need not be
    /// representable as a finite binary64 value.
    pub fn ln(self) -> Result<Self> {
        let arg = self.arg()?;
        let larger = self.re.abs().max(self.im.abs());
        let smaller = self.re.abs().min(self.im.abs());
        let real = if (0.5..=1.5).contains(&larger) {
            let difference = exact([(larger, larger), (smaller, smaller), (-1.0, 1.0)])
                .value("complex logarithm")?;
            0.5 * difference.ln_1p()
        } else {
            let ratio = smaller / larger;
            larger.ln() + 0.5 * (ratio * ratio).ln_1p()
        };
        Self::output(real, arg, "complex logarithm")
    }

    fn output(re: f64, im: f64, operation: &'static str) -> Result<Self> {
        Ok(Self {
            re: checked(re, operation)?,
            im: checked(im, operation)?,
        })
    }
}
