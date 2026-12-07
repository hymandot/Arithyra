use crate::numerics::{dot, linear_div};
use crate::vector::same_len;
use crate::{Error, Matrix, Result, Tolerance, Vector};

/// Selects which triangle of a square matrix a triangular solve reads.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Triangle {
    /// Entries on and below the diagonal.
    Lower,
    /// Entries on and above the diagonal.
    Upper,
}

/// Solves a square triangular system with an explicit diagonal.
///
/// Ignores entries outside the selected triangle. The maximum absolute entry
/// of the selected triangle is the scale for diagonal singularity checks.
pub fn solve_triangular(
    a: &Matrix,
    b: &Vector,
    triangle: Triangle,
    tolerance: Tolerance,
) -> Result<Vector> {
    let n = a.square()?;
    same_len(b.len(), n, "triangular solve")?;
    let mut scale = 0.0_f64;
    for i in 0..n {
        let row = a.row_at(i);
        let entries = match triangle {
            Triangle::Lower => &row[..=i],
            Triangle::Upper => &row[i..],
        };
        for entry in entries {
            scale = scale.max(entry.abs());
        }
    }
    for i in 0..n {
        let magnitude = a.at(i, i).abs();
        if tolerance.small(magnitude, scale) {
            return Err(Error::Singular {
                pivot: i,
                magnitude,
                scale,
            });
        }
    }
    let mut out = b.try_clone()?;
    substitute(a, &mut out.data, triangle, false, false)?;
    Ok(out)
}

pub(super) fn substitute(
    a: &Matrix,
    out: &mut [f64],
    triangle: Triangle,
    transposed: bool,
    unit_diagonal: bool,
) -> Result<()> {
    let n = out.len();
    let forward = (triangle == Triangle::Lower) != transposed;
    for step in 0..n {
        let i = if forward { step } else { n - 1 - step };
        let known = if forward { 0..i } else { i + 1..n };
        let pairs = std::iter::once((out[i], 1.0)).chain(known.map(|j| {
            let coefficient = if transposed { a.at(j, i) } else { a.at(i, j) };
            (-coefficient, out[j])
        }));
        let operation = "triangular substitution";
        out[i] = if unit_diagonal || a.at(i, i) == 1.0 {
            dot(pairs, operation)?
        } else {
            linear_div(pairs, a.at(i, i), operation)?
        };
    }
    Ok(())
}
