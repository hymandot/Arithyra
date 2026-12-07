use arithyra::diagnostics::{condition_estimate_inf, residual_report};
use arithyra::linalg::{Cholesky, Lu, Qr};
use arithyra::{Matrix, Result, Tolerance, Vector};

fn choose(n: usize, k: usize) -> f64 {
    (0..k).fold(1_u64, |c, i| c * (n - i) as u64 / (i + 1) as u64) as f64
}

fn exact_hilbert_condition(n: usize) -> f64 {
    let inverse_norm = (1..=n)
        .map(|i| {
            (1..=n)
                .map(|j| {
                    (i + j - 1) as f64
                        * choose(n + i - 1, n - j)
                        * choose(n + j - 1, n - i)
                        * choose(i + j - 2, i - 1).powi(2)
                })
                .sum::<f64>()
        })
        .fold(0.0, f64::max);
    inverse_norm * (1..=n).map(|j| 1.0 / j as f64).sum::<f64>()
}

fn relative_frobenius(a: &Matrix, b: &Matrix) -> Result<f64> {
    Ok(a.sub(b)?.norm_frobenius()? / a.norm_frobenius()?)
}

fn main() -> Result<()> {
    println!(
        "n,condition_reference,condition_estimate,relative_forward,backward,perturbed_forward,perturbed_backward,lu_reconstruction,qr_reconstruction,qr_orthogonality,cholesky_reconstruction"
    );
    for n in [2, 4, 6, 8, 10, 12] {
        let a = Matrix::from_fn(n, n, |i, j| 1.0 / (i + j + 1) as f64)?;
        let known = Vector::from_vec(vec![1.0; n])?;
        let b = a.mul_vector(&known)?;
        let mut shifted = b.try_clone()?;
        shifted.set(n - 1, b.as_slice()[n - 1] + 1e-10)?;
        let lu = Lu::decompose(&a, Tolerance::EXACT)?;
        let x = lu.solve(&b)?;
        let changed = lu.solve(&shifted)?;
        let pa = Matrix::from_fn(n, n, |i, j| a.row(lu.permutation()[i]).unwrap()[j])?;
        let qr = Qr::decompose(&a)?;
        let q = qr.q()?;
        let chol = Cholesky::decompose(&a, Tolerance::EXACT)?;
        println!(
            "{n},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e}",
            exact_hilbert_condition(n),
            condition_estimate_inf(&lu)?,
            known.distance_inf(&x)? / known.norm_inf(),
            residual_report(&a, &x, &b)?.backward_error_inf,
            x.distance_inf(&changed)? / x.norm_inf(),
            residual_report(&a, &changed, &shifted)?.backward_error_inf,
            relative_frobenius(&pa, &lu.l()?.mul(&lu.u()?)?)?,
            relative_frobenius(&a, &q.mul(&qr.r()?)?)?,
            relative_frobenius(&Matrix::identity(n)?, &q.transpose()?.mul(&q)?)?,
            relative_frobenius(&a, &chol.l().mul(&chol.l().transpose()?)?)?,
        );
    }
    Ok(())
}
