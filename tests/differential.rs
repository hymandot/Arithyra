use arithyra::diagnostics::residual_report;
use arithyra::linalg::{self, Cholesky, Lu};
use arithyra::{Complex64, Matrix, Tolerance, Vector};
use faer::prelude::*;
use nalgebra::{DMatrix, DVector};
use ndarray::Array2;

fn data(i: usize, j: usize) -> f64 {
    (((i * 13 + j * 7 + i * j * 3) % 31) as f64 - 15.0) / 16.0
}

#[test]
fn dense_products_match_three_rust_references() {
    let (m, k, n) = (19, 13, 23);
    let a = Matrix::from_fn(m, k, data).unwrap();
    let b = Matrix::from_fn(k, n, |i, j| data(j + 1, i + 2)).unwrap();
    let product = a.mul(&b).unwrap();
    let na = DMatrix::from_row_slice(m, k, a.as_slice());
    let nb = DMatrix::from_row_slice(k, n, b.as_slice());
    let np = na * nb;
    let da = Array2::from_shape_vec((m, k), a.as_slice().to_vec()).unwrap();
    let db = Array2::from_shape_vec((k, n), b.as_slice().to_vec()).unwrap();
    let dp = da.dot(&db);
    let fa = Mat::from_fn(m, k, |i, j| a.get(i, j).unwrap());
    let fb = Mat::from_fn(k, n, |i, j| b.get(i, j).unwrap());
    let fp = &fa * &fb;
    for i in 0..m {
        for j in 0..n {
            let value = product.get(i, j).unwrap();
            assert!((value - np[(i, j)]).abs() <= 8e-15);
            assert!((value - dp[[i, j]]).abs() <= 8e-15);
            assert!((value - fp[(i, j)]).abs() <= 8e-15);
        }
    }
}

#[test]
fn lu_and_cholesky_agree_with_rust_references() {
    let n = 20;
    let a = Matrix::from_fn(n, n, |i, j| if i == j { 30.0 } else { data(i, j) }).unwrap();
    let b = Vector::from_vec((0..n).map(|i| data(i, 0)).collect()).unwrap();
    let na = DMatrix::from_row_slice(n, n, a.as_slice()).lu();
    let nb = DVector::from_row_slice(b.as_slice());
    let fa = Mat::from_fn(n, n, |i, j| a.get(i, j).unwrap()).partial_piv_lu();
    let fb = Mat::from_fn(n, 1, |i, _| b.get(i).unwrap());
    let x_ours = Lu::decompose(&a, Tolerance::default())
        .unwrap()
        .solve(&b)
        .unwrap();
    let x_nalgebra = na.solve(&nb).unwrap();
    let x_faer = fa.solve(&fb);
    for (i, &x) in x_ours.as_slice().iter().enumerate() {
        assert!((x - x_nalgebra[i]).abs() <= 5e-16);
        assert!((x - x_faer[(i, 0)]).abs() <= 5e-16);
    }

    let a = Matrix::from_fn(n, n, |i, j| {
        if i == j {
            30.0
        } else {
            data(i.min(j), i.max(j))
        }
    })
    .unwrap();
    let na = DMatrix::from_row_slice(n, n, a.as_slice())
        .cholesky()
        .unwrap();
    let fa = Mat::from_fn(n, n, |i, j| a.get(i, j).unwrap())
        .llt(faer::Side::Lower)
        .unwrap();
    let x_ours = Cholesky::decompose(&a, Tolerance::default())
        .unwrap()
        .solve(&b)
        .unwrap();
    let x_nalgebra = na.solve(&nb);
    let x_faer = fa.solve(&fb);
    for (i, &x) in x_ours.as_slice().iter().enumerate() {
        assert!((x - x_nalgebra[i]).abs() <= 5e-16);
        assert!((x - x_faer[(i, 0)]).abs() <= 5e-16);
    }
    assert!(residual_report(&a, &x_ours, &b).unwrap().backward_error_inf < 8.0 * f64::EPSILON);
}

#[test]
fn rectangular_least_squares_agrees_with_faer() {
    let (m, n) = (27, 9);
    let a = Matrix::from_fn(m, n, |i, j| if i == j { 10.0 } else { data(i, j) }).unwrap();
    let b = Vector::from_vec((0..m).map(|i| data(i, 0)).collect()).unwrap();
    let x = linalg::least_squares(&a, &b, Tolerance::default()).unwrap();
    let fa = Mat::from_fn(m, n, |i, j| a.get(i, j).unwrap());
    let fb = Mat::from_fn(m, 1, |i, _| b.get(i).unwrap());
    let reference = fa.col_piv_qr().solve_lstsq(&fb);
    for (i, &value) in x.as_slice().iter().enumerate() {
        assert!((value - reference[(i, 0)]).abs() < 5e-16);
    }
}

#[test]
fn complex_functions_match_num_complex_in_regular_range() {
    let z = |i| data(i, i + 1);
    for i in 0..128 {
        let a = Complex64::new(z(i), z(i + 1)).unwrap();
        let b = Complex64::new(z(i + 2) + 1.5, z(i + 3)).unwrap();
        let ca = num_complex::Complex64::new(a.re(), a.im());
        let cb = num_complex::Complex64::new(b.re(), b.im());
        for (observed, expected) in [
            (a.mul(b).unwrap(), ca * cb),
            (a.div(b).unwrap(), ca / cb),
            (a.exp().unwrap(), ca.exp()),
            (b.ln().unwrap(), cb.ln()),
        ] {
            assert!((observed.re() - expected.re).abs() < 3e-15);
            assert!((observed.im() - expected.im).abs() < 3e-15);
        }
    }
}
