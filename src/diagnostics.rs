use crate::linalg::{Lu, Qr};
use crate::numerics::{Wide, abs_sum, exact, shape};
use crate::vector::same_len;
use crate::{Matrix, Result, Tolerance, Vector};

/// Forms the signed residual b − Ax.
///
/// Products and sums are accumulated exactly for the supplied binary64 data
/// before rounding each residual entry. An unrepresentable entry is an error.
pub fn residual(a: &Matrix, x: &Vector, b: &Vector) -> Result<Vector> {
    dimensions(a, x, b)?;
    let mut r = Vector::zeros(a.rows())?;
    for (i, value) in r.data.iter_mut().enumerate() {
        *value = exact(residual_pairs(a, x, b, i)).value("residual")?;
    }
    Ok(r)
}

/// The size of a computed residual and a normwise backward error estimate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResidualReport {
    /// Euclidean norm of the rounded residual.
    pub norm_l2: f64,
    /// Infinity norm of the rounded residual.
    pub norm_inf: f64,
    /// Ratio ||b − Ax||∞ / (||A||∞ ||x||∞ + ||b||∞).
    pub backward_error_inf: f64,
}

/// Computes the residual norms and a normwise backward error.
///
/// Uses an extended exponent for the numerator and denominator of the ratio.
/// If both terms of the denominator are zero, the returned ratio is zero.
/// Absolute residuals must fit in binary64. These quantities measure how well
/// the equation is satisfied. Forward accuracy depends on conditioning.
pub fn residual_report(a: &Matrix, x: &Vector, b: &Vector) -> Result<ResidualReport> {
    dimensions(a, x, b)?;
    let mut n = crate::numerics::Norm::default();
    let mut largest = Wide::default();
    let mut norm_inf = 0.0_f64;
    for i in 0..a.rows() {
        let component = exact(residual_pairs(a, x, b, i));
        let rounded = component.value("residual")?;
        n.add(rounded);
        norm_inf = norm_inf.max(rounded.abs());
        let magnitude = component.wide().abs();
        if magnitude.cmp_abs(largest).is_gt() {
            largest = magnitude;
        }
    }
    let denominator = a
        .wide_inf()
        .mul(Wide::from(x.norm_inf()))
        .add(Wide::from(b.norm_inf()));
    let backward_error_inf = if denominator.zero() {
        0.0
    } else {
        largest.div(denominator).value("backward error")?
    };
    Ok(ResidualReport {
        norm_l2: n.value("residual L2 norm")?,
        norm_inf,
        backward_error_inf,
    })
}

/// Estimates numerical rank with column-pivoted Householder QR.
///
/// Counts the leading pivot magnitudes above the absolute or scaled relative
/// threshold (whichever is larger). The scale is the maximum absolute input
/// entry. Rank near the threshold is sensitive to scaling and rounding.
pub fn numerical_rank(a: &Matrix, tolerance: Tolerance) -> Result<usize> {
    Ok(Qr::decompose_pivoted(a)?.leading_rank(tolerance))
}

/// Estimates the infinity-norm condition number from an existing LU factor.
///
/// Uses at most eight Hager iterations and a final alternating-sign probe
/// for the inverse norm. Returns one for the empty matrix. This is a
/// heuristic estimate from computed solves and may underestimate the true
/// condition number. A failed solve or unrepresentable estimate is an error.
pub fn condition_estimate_inf(factor: &Lu) -> Result<f64> {
    let n = factor.size();
    if n == 0 {
        return Ok(1.0);
    }
    let mut work = Vector::zeros(n)?;
    let mut y = Vector::zeros(n)?;
    let mut z = Vector::zeros(n)?;
    let scale = factor.input_norm().probe_scale();
    work.data.fill(scale / n as f64);
    let mut previous = None;
    let mut inverse_norm = Wide::default();

    for _ in 0..8 {
        factor.solve_transpose_into(&mut work.data, &mut y.data)?;
        let estimate = abs_sum(y.data.iter().copied());
        if !estimate.cmp_abs(inverse_norm).is_gt() {
            break;
        }
        inverse_norm = estimate;
        for value in &mut y.data {
            *value = scale.copysign(if *value < 0.0 { -1.0 } else { 1.0 });
        }
        factor.solve_into(&y.data, &mut z.data)?;
        let mut index = 0;
        for i in 1..n {
            if z.data[i].abs() > z.data[index].abs() {
                index = i;
            }
        }
        if previous == Some(index) || Wide::from(z.data[index].abs()).cmp_abs(estimate).is_le() {
            break;
        }
        previous = Some(index);
        work.data.fill(0.0);
        work.data[index] = scale;
    }

    if n > 1 {
        for (i, value) in work.data.iter_mut().enumerate() {
            let magnitude = scale * (1.0 + i as f64 / (n - 1) as f64);
            *value = if i % 2 == 0 { magnitude } else { -magnitude };
        }
        let input_norm = abs_sum(work.data.iter().copied()).div(Wide::from(scale));
        factor.solve_transpose_into(&mut work.data, &mut y.data)?;
        let estimate = abs_sum(y.data.iter().copied()).div(input_norm);
        if estimate.cmp_abs(inverse_norm).is_gt() {
            inverse_norm = estimate;
        }
    }

    Ok(factor
        .input_norm()
        .mul(inverse_norm)
        .div(Wide::from(scale))
        .value("condition estimate")?
        .max(1.0))
}

fn dimensions(a: &Matrix, x: &Vector, b: &Vector) -> Result<()> {
    same_len(x.len(), a.cols(), "residual solution")?;
    shape((b.len(), 1), (a.rows(), 1), "residual right-hand side")
}

fn residual_pairs<'a>(
    a: &'a Matrix,
    x: &'a Vector,
    b: &'a Vector,
    i: usize,
) -> impl Iterator<Item = (f64, f64)> + 'a {
    std::iter::once((b.data[i], 1.0)).chain(
        a.row_at(i)
            .iter()
            .map(|&entry| -entry)
            .zip(x.data.iter().copied()),
    )
}
