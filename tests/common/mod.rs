#![allow(dead_code)]

use arithyra::{Matrix, Vector};

pub fn mat<const M: usize, const N: usize>(rows: [[f64; N]; M]) -> Matrix {
    Matrix::from_rows(rows).unwrap()
}

pub fn vec(values: &[f64]) -> Vector {
    Vector::from_slice(values).unwrap()
}

pub fn relative_frobenius(a: &Matrix, b: &Matrix) -> f64 {
    a.sub(b).unwrap().norm_frobenius().unwrap() / a.norm_frobenius().unwrap().max(f64::MIN_POSITIVE)
}

pub fn assert_relative(a: f64, b: f64, bound: f64) {
    assert!(
        (a - b).abs() <= bound * b.abs(),
        "{a:e} versus {b:e} (relative tolerance {bound:e})"
    );
}

pub fn hilbert(n: usize) -> Matrix {
    Matrix::from_fn(n, n, |i, j| 1.0 / (i + j + 1) as f64).unwrap()
}

pub fn hilbert_condition(n: usize) -> f64 {
    fn choose(n: usize, k: usize) -> u64 {
        (0..k).fold(1_u64, |c, i| c * (n - i) as u64 / (i + 1) as u64)
    }
    let inverse_norm = (1..=n)
        .map(|i| {
            (1..=n)
                .map(|j| {
                    let c = choose(i + j - 2, i - 1) as f64;
                    (i + j - 1) as f64
                        * choose(n + i - 1, n - j) as f64
                        * choose(n + j - 1, n - i) as f64
                        * c
                        * c
                })
                .sum::<f64>()
        })
        .fold(0.0, f64::max);
    inverse_norm * (1..=n).map(|j| 1.0 / j as f64).sum::<f64>()
}
