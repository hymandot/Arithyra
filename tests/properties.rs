mod common;

use arithyra::diagnostics::residual_report;
use arithyra::linalg::{Cholesky, Lu, Qr};
use arithyra::{Matrix, Tolerance, Vector};
use common::relative_frobenius;
use proptest::prelude::*;
use proptest::test_runner::{Config, RngSeed};

proptest! {
    #![proptest_config(Config {
        cases: 256,
        rng_seed: RngSeed::Fixed(0xa217_0141_06ad_6119),
        failure_persistence: None,
        ..Config::default()
    })]

    #[test]
    fn integer_dot_matches_integer_arithmetic(
        pairs in prop::collection::vec((-8192_i64..8192, -8192_i64..8192), 0..100)
    ) {
        let expected = pairs.iter().map(|(a, b)| a * b).sum::<i64>() as f64;
        let a = Vector::from_vec(pairs.iter().map(|&(x, _)| x as f64).collect()).unwrap();
        let b = Vector::from_vec(pairs.iter().map(|&(_, x)| x as f64).collect()).unwrap();
        prop_assert_eq!(a.dot(&b).unwrap(), expected);
        prop_assert_eq!(a.dot(&b).unwrap(), b.dot(&a).unwrap());
    }

    #[test]
    fn square_factorizations_and_solves(
        n in 1_usize..8,
        values in prop::collection::vec(-16_i32..17, 64),
        shift in -660_i32..661,
    ) {
        let scale = 2.0_f64.powi(shift);
        let a = Matrix::from_fn(n, n, |i,j| {
            (if i == j { 128.0 } else { f64::from(values[i*n+j]) }) * scale
        }).unwrap();
        let x = Vector::from_vec((0..n).map(|i| f64::from(values[56+i]) / 16.0).collect()).unwrap();
        let b = a.mul_vector(&x).unwrap();
        let lu = Lu::decompose(&a, Tolerance::default()).unwrap();
        let solution = lu.solve(&b).unwrap();
        let pa = Matrix::from_fn(n, n, |i,j| a.get(lu.permutation()[i], j).unwrap()).unwrap();
        prop_assert!(relative_frobenius(&pa, &lu.l().unwrap().mul(&lu.u().unwrap()).unwrap()) < 2e-15);
        prop_assert!(x.distance_inf(&solution).unwrap() <= 2e-15 * x.norm_inf());
        prop_assert!(residual_report(&a, &solution, &b).unwrap().backward_error_inf < 8.0 * f64::EPSILON);

        let spd = Matrix::from_fn(n, n, |i,j| {
            (if i == j { 128.0 } else { f64::from(values[i.min(j)*n+i.max(j)]) }) * scale
        }).unwrap();
        let chol = Cholesky::decompose(&spd, Tolerance::default()).unwrap();
        prop_assert!(relative_frobenius(&spd, &chol.l().mul(&chol.l().transpose().unwrap()).unwrap()) < 3e-15);
    }

    #[test]
    fn pivoted_rectangular_qr(
        m in 0_usize..9,
        n in 0_usize..9,
        values in prop::collection::vec(-64_i32..65, 64),
    ) {
        let a = Matrix::from_fn(m, n, |i,j| f64::from(values[i*n+j])).unwrap();
        let qr = Qr::decompose_pivoted(&a).unwrap();
        let q = qr.q().unwrap();
        let ap = Matrix::from_fn(m,n,|i,j| a.get(i,qr.permutation()[j]).unwrap()).unwrap();
        let k = m.min(n);
        prop_assert!(relative_frobenius(&ap, &q.mul(&qr.r().unwrap()).unwrap()) < 4e-15);
        prop_assert!(relative_frobenius(&Matrix::identity(k).unwrap(), &q.transpose().unwrap().mul(&q).unwrap()) < 4e-15);
    }
}
