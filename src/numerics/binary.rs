use std::cmp::Ordering;

use super::{checked, dot};
use crate::Result;

fn split(x: f64) -> (u64, i32) {
    let bits = x.to_bits();
    let fraction = bits & ((1 << 52) - 1);
    let exponent = ((bits >> 52) & 0x7ff) as i32;
    if exponent == 0 {
        (fraction, -1074)
    } else {
        (fraction | (1 << 52), exponent - 1075)
    }
}

fn pow2(exponent: i32) -> f64 {
    f64::from_bits(((exponent + 1023) as u64) << 52)
}

fn scale(significand: f64, exponent: i32) -> f64 {
    match exponent {
        ..=-1076 => 0.0_f64.copysign(significand),
        -1075..=-1023 => (significand * pow2(exponent + 1022)) * f64::MIN_POSITIVE,
        -1022..=1023 => significand * pow2(exponent),
        _ => f64::INFINITY.copysign(significand),
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Wide {
    significand: f64,
    exponent: i32,
}

impl From<f64> for Wide {
    fn from(value: f64) -> Self {
        if value == 0.0 {
            return Self {
                significand: value,
                exponent: 0,
            };
        }
        let (bits, shift) = split(value);
        let top = 63 - bits.leading_zeros() as i32;
        Self {
            significand: ((bits as f64) * pow2(-top)).copysign(value),
            exponent: shift + top,
        }
    }
}

impl Wide {
    pub(crate) fn abs(mut self) -> Self {
        self.significand = self.significand.abs();
        self
    }

    pub(crate) fn zero(self) -> bool {
        self.significand == 0.0
    }

    pub(crate) fn cmp_abs(self, other: Self) -> Ordering {
        match (self.zero(), other.zero()) {
            (true, true) => Ordering::Equal,
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            (false, false) => self
                .exponent
                .cmp(&other.exponent)
                .then_with(|| self.significand.abs().total_cmp(&other.significand.abs())),
        }
    }

    fn shifted(mut self, by: i32) -> Self {
        if !self.zero() {
            self.exponent += by;
        }
        self
    }

    pub(crate) fn add(self, other: Self) -> Self {
        if self.zero() {
            return other;
        }
        if other.zero() {
            return self;
        }
        let (large, small) = if self.exponent >= other.exponent {
            (self, other)
        } else {
            (other, self)
        };
        let term = scale(small.significand, small.exponent - large.exponent);
        Self::from(large.significand + term).shifted(large.exponent)
    }

    pub(crate) fn is_negative(self) -> bool {
        self.significand < 0.0
    }

    pub(crate) fn probe_scale(self) -> f64 {
        pow2(self.exponent.clamp(-1022, 1021))
    }

    pub(crate) fn sqrt(self) -> Self {
        let odd = self.exponent.rem_euclid(2);
        Self::from((self.significand * pow2(odd)).sqrt()).shifted((self.exponent - odd) / 2)
    }

    pub(crate) fn mul(self, other: Self) -> Self {
        Self::from(self.significand * other.significand).shifted(self.exponent + other.exponent)
    }

    pub(crate) fn div(self, other: Self) -> Self {
        debug_assert!(!other.zero());
        Self::from(self.significand / other.significand).shifted(self.exponent - other.exponent)
    }

    pub(crate) fn value(self, operation: &'static str) -> Result<f64> {
        checked(scale(self.significand, self.exponent), operation)
    }
}

const ORIGIN: i32 = -2148;
const LIMBS: usize = 68;

#[derive(Clone, Copy)]
struct Bits([u64; LIMBS]);

impl Bits {
    fn add_word(&mut self, mut index: usize, mut word: u64) {
        while word != 0 {
            let (value, carry) = self.0[index].overflowing_add(word);
            self.0[index] = value;
            index += 1;
            word = u64::from(carry);
        }
    }

    fn add(&mut self, product: u128, shift: usize) {
        let limb = shift / 64;
        let offset = shift % 64;
        let lo = product as u64;
        let hi = (product >> 64) as u64;
        if offset == 0 {
            self.add_word(limb, lo);
            self.add_word(limb + 1, hi);
        } else {
            self.add_word(limb, lo << offset);
            self.add_word(limb + 1, (hi << offset) | (lo >> (64 - offset)));
            self.add_word(limb + 2, hi >> (64 - offset));
        }
    }

    fn subtract(mut self, other: Self) -> Self {
        let mut borrow = false;
        for (lhs, rhs) in self.0.iter_mut().zip(other.0) {
            let (partial, b1) = lhs.overflowing_sub(rhs);
            let (value, b2) = partial.overflowing_sub(u64::from(borrow));
            *lhs = value;
            borrow = b1 || b2;
        }
        self
    }

    fn top(&self) -> Option<usize> {
        let index = self.0.iter().rposition(|&word| word != 0)?;
        Some(index * 64 + 63 - self.0[index].leading_zeros() as usize)
    }

    fn rounded(&self, shift: usize) -> u64 {
        let index = shift / 64;
        let offset = shift % 64;
        let mut value = self.0[index] >> offset;
        if offset != 0 {
            value |= self.0.get(index + 1).copied().unwrap_or(0) << (64 - offset);
        }
        if shift > 0 {
            let guard = (shift - 1) / 64;
            let mask = 1 << ((shift - 1) % 64);
            let sticky =
                (self.0[guard] & (mask - 1)) != 0 || self.0[..guard].iter().any(|&word| word != 0);
            if self.0[guard] & mask != 0 && (sticky || value & 1 != 0) {
                value += 1;
            }
        }
        value
    }
}

pub(crate) struct Exact {
    magnitude: Bits,
    negative: bool,
}

impl Exact {
    pub(crate) fn wide(&self) -> Wide {
        let Some(top) = self.magnitude.top() else {
            return Wide::default();
        };
        let shift = top.saturating_sub(52);
        let mantissa = self.magnitude.rounded(shift) as f64;
        Wide::from(if self.negative { -mantissa } else { mantissa }).shifted(shift as i32 + ORIGIN)
    }

    pub(crate) fn value(&self, operation: &'static str) -> Result<f64> {
        let Some(top) = self.magnitude.top() else {
            return Ok(0.0);
        };
        if (top as i32) + ORIGIN >= -1022 {
            return self.wide().value(operation);
        }
        let magnitude = self.magnitude.rounded((-1074 - ORIGIN) as usize);
        Ok(f64::from_bits(magnitude | (u64::from(self.negative) << 63)))
    }
}

pub(crate) fn exact(pairs: impl IntoIterator<Item = (f64, f64)>) -> Exact {
    let mut positive = Bits([0; LIMBS]);
    let mut negative = positive;
    for (a, b) in pairs {
        let (left, left_shift) = split(a);
        let (right, right_shift) = split(b);
        let product = u128::from(left) * u128::from(right);
        if product == 0 {
            continue;
        }
        let target = if a.is_sign_negative() == b.is_sign_negative() {
            &mut positive
        } else {
            &mut negative
        };
        target.add(product, (left_shift + right_shift - ORIGIN) as usize);
    }
    if positive.0.iter().rev().cmp(negative.0.iter().rev()).is_lt() {
        Exact {
            magnitude: negative.subtract(positive),
            negative: true,
        }
    } else {
        Exact {
            magnitude: positive.subtract(negative),
            negative: false,
        }
    }
}

pub(crate) fn linear_div(
    pairs: impl Iterator<Item = (f64, f64)> + Clone,
    divisor: f64,
    operation: &'static str,
) -> Result<f64> {
    if let Ok(numerator) = dot(pairs.clone(), operation)
        && numerator.is_normal()
    {
        return checked(numerator / divisor, operation);
    }
    exact(pairs)
        .wide()
        .div(Wide::from(divisor))
        .value(operation)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Error;

    #[test]
    fn exact_single_products_match_binary64_rounding() {
        let mut state = 0x936a_5c7e_85b2_64d1_u64;
        let mut sample = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            f64::from_bits(state)
        };
        for _ in 0..8192 {
            let (x, y) = (sample(), sample());
            if !x.is_finite() || !y.is_finite() {
                continue;
            }
            let product = x * y;
            let rounded = exact([(x, y)]).value("test product");
            if product.is_finite() {
                assert_eq!(rounded.unwrap().to_bits(), product.to_bits());
            } else {
                assert!(matches!(rounded, Err(Error::Overflow { .. })));
            }
        }
    }

    #[test]
    fn exact_accumulation_rounds_across_the_normal_boundary() {
        let tiny = f64::from_bits(1);
        let last_subnormal = f64::from_bits((1_u64 << 52) - 1);
        assert_eq!(
            exact([(last_subnormal, 1.0), (tiny, 0.5)])
                .value("rounding")
                .unwrap(),
            f64::MIN_POSITIVE
        );
        assert_eq!(
            exact([(f64::MAX, 1.0), (2.0_f64.powi(969), 1.0)])
                .value("rounding")
                .unwrap(),
            f64::MAX
        );
        assert!(
            exact([(f64::MAX, 1.0), (2.0_f64.powi(970), 1.0)])
                .value("rounding")
                .is_err()
        );
    }
}
