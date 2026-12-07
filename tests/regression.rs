mod common;

use arithyra::diagnostics::{condition_estimate_inf, numerical_rank, residual, residual_report};
use arithyra::linalg::{self, Cholesky, Lu, Qr, Triangle};
use arithyra::numerics::{MAX_ELEMENTS, compensated_sum, scaled_norm};
use arithyra::{Complex64, Error, Matrix, Tolerance, Vector};
use common::{assert_relative, hilbert, hilbert_condition, mat, relative_frobenius, vec};

#[test]
fn required_two_by_two_solution() {
    let a = mat([[3.0, 2.0], [1.0, 4.0]]);
    let b = vec(&[7.0, 9.0]);
    let x = linalg::solve(&a, &b, Tolerance::default()).unwrap();
    assert_eq!(x.as_slice(), &[1.0, 2.0]);
    assert_eq!(linalg::determinant(&a).unwrap(), 10.0);
    assert_eq!(residual_report(&a, &x, &b).unwrap().backward_error_inf, 0.0);
}

#[test]
fn lu_reconstruction_solves_and_inverse() {
    let a = mat([[0.0, 2.0, 1.0], [0.0, 1.0, 3.0], [3.0, 1.0, -1.0]]);
    let factor = Lu::decompose(&a, Tolerance::default()).unwrap();
    assert_eq!(factor.permutation(), &[2, 0, 1]);
    let pa = Matrix::from_fn(3, 3, |i, j| a.get(factor.permutation()[i], j).unwrap()).unwrap();
    let reconstructed = factor.l().unwrap().mul(&factor.u().unwrap()).unwrap();
    assert!(relative_frobenius(&pa, &reconstructed) <= 8.0 * f64::EPSILON);
    let known = vec(&[1.0, -2.0, 3.0]);
    let b = a.transpose().unwrap().mul_vector(&known).unwrap();
    assert_eq!(factor.solve_transpose(&b).unwrap(), known);
    let inverse = factor.inverse().unwrap();
    assert!(relative_frobenius(&Matrix::identity(3).unwrap(), &a.mul(&inverse).unwrap()) < 2e-15);
    let b = mat([[1.0, 2.0], [3.0, 4.0], [-4.0, 5.0]]);
    assert!(relative_frobenius(&b, &a.mul(&factor.solve_matrix(&b).unwrap()).unwrap()) < 2e-15);
}

#[test]
fn qr_reconstructs_and_is_orthogonal_for_all_shapes() {
    for (m, n) in [(7, 3), (3, 7), (4, 4), (1, 7), (7, 1), (0, 8), (6, 0)] {
        let a = Matrix::from_fn(m, n, |i, j| ((3 * i + 11 * j + i * j) % 17) as f64 - 8.0).unwrap();
        for factor in [
            Qr::decompose(&a).unwrap(),
            Qr::decompose_pivoted(&a).unwrap(),
        ] {
            let k = m.min(n);
            let q = factor.q().unwrap();
            let qtq = q.transpose().unwrap().mul(&q).unwrap();
            let ap =
                Matrix::from_fn(m, n, |i, j| a.get(i, factor.permutation()[j]).unwrap()).unwrap();
            assert_eq!(q.shape(), (m, k));
            assert_eq!(factor.r().unwrap().shape(), (k, n));
            assert!(relative_frobenius(&ap, &q.mul(&factor.r().unwrap()).unwrap()) < 3e-15);
            assert!(relative_frobenius(&Matrix::identity(k).unwrap(), &qtq) < 3e-15);
            let input = Vector::from_vec((0..m).map(|i| i as f64 - 1.0).collect()).unwrap();
            let roundtrip = factor
                .apply_q(&factor.apply_q_transpose(&input).unwrap())
                .unwrap();
            assert!(input.distance_l2(&roundtrip).unwrap() <= 4e-15 * input.norm_l2().unwrap());
        }
    }
}

#[test]
fn least_squares_recovers_line_and_rejects_bad_rank() {
    let a = mat([[1.0, -2.0], [1.0, -1.0], [1.0, 1.0], [1.0, 2.0]]);
    let b = vec(&[-4.0, -2.0, 4.0, 10.0]);
    let x = linalg::least_squares(&a, &b, Tolerance::default()).unwrap();
    assert_relative(x.get(0).unwrap(), 2.0, 2e-15);
    assert_relative(x.get(1).unwrap(), 3.4, 2e-15);
    let r = residual(&a, &x, &b).unwrap();
    let normal = a
        .transpose()
        .unwrap()
        .mul_vector(&r)
        .unwrap()
        .norm_l2()
        .unwrap();
    assert!(normal <= 12.0 * f64::EPSILON * a.norm_frobenius().unwrap() * b.norm_l2().unwrap());
    assert!(matches!(
        linalg::least_squares(
            &mat([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]]),
            &b,
            Tolerance::default()
        ),
        Err(Error::DimensionMismatch { .. })
    ));
    let deficient = mat([[0.0, 1.0], [0.0, 2.0], [0.0, 4.0]]);
    assert_eq!(numerical_rank(&deficient, Tolerance::default()).unwrap(), 1);
    let b = vec(&[1.0, 2.0, 3.0]);
    for factor in [
        Qr::decompose(&deficient).unwrap(),
        Qr::decompose_pivoted(&deficient).unwrap(),
    ] {
        assert!(matches!(
            factor.least_squares(&b, Tolerance::default()),
            Err(Error::RankDeficient {
                rank: 1,
                required: 2
            })
        ));
    }
    assert!(matches!(
        linalg::least_squares(&mat([[1.0, 2.0]]), &vec(&[1.0]), Tolerance::EXACT),
        Err(Error::InvalidDomain { .. })
    ));
}

#[test]
fn cholesky_reconstructs_solves_and_rejects_invalid_input() {
    let a = mat([
        [4.0, 12.0, -16.0],
        [12.0, 37.0, -43.0],
        [-16.0, -43.0, 98.0],
    ]);
    let factor = Cholesky::decompose(&a, Tolerance::default()).unwrap();
    assert_eq!(
        factor.l(),
        &mat([[2.0, 0.0, 0.0], [6.0, 1.0, 0.0], [-8.0, 5.0, 3.0]])
    );
    assert_eq!(factor.l().mul(&factor.l().transpose().unwrap()).unwrap(), a);
    let x = vec(&[2.0, 1.0, -2.0]);
    assert_eq!(factor.solve(&a.mul_vector(&x).unwrap()).unwrap(), x);
    for a in [
        mat([[1.0, 2.0], [2.0, 1.0]]),
        mat([[1.0, 1.0], [1.0, 1.0]]),
        mat([[0.0, 0.0], [0.0, 1.0]]),
    ] {
        assert!(matches!(
            Cholesky::decompose(&a, Tolerance::default()),
            Err(Error::NotPositiveDefinite { .. })
        ));
    }
    let asym = mat([[2.0, 0.0], [1e-12, 2.0]]);
    assert!(matches!(
        Cholesky::decompose(&asym, Tolerance::default()),
        Err(Error::NotSymmetric { row: 1, col: 0 })
    ));
    assert!(Cholesky::decompose(&asym, Tolerance::new(1e-11, 0.0).unwrap()).is_ok());
}

#[test]
fn singularity_and_triangular_contracts() {
    let a = mat([[1.0, 2.0], [2.0, 4.0]]);
    assert!(matches!(
        linalg::solve(&a, &vec(&[0.0, 0.0]), Tolerance::default()),
        Err(Error::Singular { pivot: 1, .. })
    ));
    assert_eq!(linalg::determinant(&a).unwrap(), 0.0);
    let b = vec(&[2.0, 5.0]);
    let lower = mat([[2.0, f64::MAX], [1.0, 4.0]]);
    assert_eq!(
        linalg::solve_triangular(&lower, &b, Triangle::Lower, Tolerance::default()).unwrap(),
        vec(&[1.0, 1.0])
    );
    let upper = mat([[2.0, 2.0], [f64::MAX, 1.0]]);
    assert_eq!(
        linalg::solve_triangular(
            &upper,
            &vec(&[4.0, 1.0]),
            Triangle::Upper,
            Tolerance::default()
        )
        .unwrap(),
        vec(&[1.0, 1.0])
    );
    let near = mat([[1.0, 0.0], [0.0, f64::EPSILON]]);
    assert!(matches!(
        Lu::decompose(&near, Tolerance::default()),
        Err(Error::Singular { pivot: 1, .. })
    ));
    assert!(Lu::decompose(&near, Tolerance::EXACT).is_ok());
    assert_eq!(numerical_rank(&near, Tolerance::default()).unwrap(), 1);
}

#[test]
fn hilbert_perturbation_and_conditioning() {
    let a = hilbert(8);
    let factor = Lu::decompose(&a, Tolerance::default()).unwrap();
    let x = vec(&[1.0; 8]);
    let b = a.mul_vector(&x).unwrap();
    let solution = factor.solve(&b).unwrap();
    let mut perturbed = b.try_clone().unwrap();
    perturbed.set(7, b.get(7).unwrap() + 1e-10).unwrap();
    let changed = factor.solve(&perturbed).unwrap();
    let base = residual_report(&a, &solution, &b).unwrap();
    let altered = residual_report(&a, &changed, &perturbed).unwrap();
    let amplification =
        solution.distance_inf(&changed).unwrap() / perturbed.distance_inf(&b).unwrap();
    let estimate = condition_estimate_inf(&factor).unwrap();
    assert!(base.backward_error_inf < 8.0 * f64::EPSILON);
    assert!(altered.backward_error_inf < 8.0 * f64::EPSILON);
    assert!(amplification > 1e8);
    assert!(solution.distance_inf(&x).unwrap() < 5e-6);
    assert_relative(estimate, hilbert_condition(8), 0.01);
}

#[test]
fn sums_norms_products_and_subnormal_rounding() {
    let max = f64::MAX;
    let tiny = f64::from_bits(1);
    assert_eq!(compensated_sum(&[1e16, 1.0, -1e16]).unwrap(), 1.0);
    assert_eq!(
        compensated_sum(&[max, max, -max, -max, tiny]).unwrap(),
        tiny
    );
    assert!(matches!(
        compensated_sum(&[max, max]),
        Err(Error::Overflow { .. })
    ));
    assert_eq!(
        vec(&[max, -max, tiny]).dot(&vec(&[max, max, 1.0])).unwrap(),
        tiny
    );
    assert_eq!(vec(&[tiny, tiny]).dot(&vec(&[0.5, 0.5])).unwrap(), tiny);
    assert_eq!(vec(&[tiny]).dot(&vec(&[0.5])).unwrap().to_bits(), 0);
    assert_eq!(
        vec(&[-tiny]).dot(&vec(&[0.5])).unwrap().to_bits(),
        (-0.0_f64).to_bits()
    );
    assert_eq!(vec(&[tiny]).dot(&vec(&[1.5])).unwrap().to_bits(), 2);
    assert_relative(scaled_norm(&[3e200, 4e200]).unwrap(), 5e200, 2e-16);
    assert_relative(scaled_norm(&[3e-200, 4e-200]).unwrap(), 5e-200, 2e-16);
    let adjacent = f64::from_bits(f64::MIN_POSITIVE.to_bits() + 1);
    assert_eq!(
        vec(&[adjacent, adjacent]).dot(&vec(&[1.5, -1.0])).unwrap(),
        f64::MIN_POSITIVE / 2.0
    );
    assert_eq!(scaled_norm(&[tiny, tiny]).unwrap(), tiny);
    let unit = vec(&[max, max]).normalized().unwrap();
    assert_relative(unit.norm_l2().unwrap(), 1.0, 2e-16);
    assert!(matches!(
        scaled_norm(&[max, max]),
        Err(Error::Overflow { .. })
    ));
}

#[test]
fn extended_range_linear_algebra_and_diagnostics() {
    let max = f64::MAX;
    let minsub = f64::from_bits(1);
    let a = mat([[1e200, 0.0, 0.0], [0.0, -1e200, 0.0], [0.0, 0.0, 1e-300]]);
    assert_relative(linalg::determinant(&a).unwrap(), -1e100, 4e-16);
    let under = mat([[-1e-200, 0.0], [0.0, 1e-200]]);
    assert_eq!(
        linalg::determinant(&under).unwrap().to_bits(),
        (-0.0_f64).to_bits()
    );
    let a = mat([[max, max]]);
    let x = vec(&[1.0, -1.0]);
    assert!(a.norm_inf().is_err());
    let report = residual_report(&a, &x, &vec(&[1e308])).unwrap();
    let scaled_rhs = 1e308 / max;
    assert_relative(
        report.backward_error_inf,
        scaled_rhs / (2.0 + scaled_rhs),
        3e-15,
    );
    assert_eq!(
        residual(&a, &vec(&[max, -max]), &vec(&[3.0])).unwrap(),
        vec(&[3.0])
    );
    for scale in [minsub, 1e-300, 1.0, 1e300, max] {
        let a = mat([[scale, 0.0], [0.0, scale]]);
        let factor = Lu::decompose(&a, Tolerance::default()).unwrap();
        assert_relative(condition_estimate_inf(&factor).unwrap(), 1.0, 2e-15);
        assert_eq!(
            factor.solve(&vec(&[scale, scale])).unwrap(),
            vec(&[1.0, 1.0])
        );
        let chol = Cholesky::decompose(&a, Tolerance::default()).unwrap();
        let lower = chol.l();
        let rebuilt = lower.mul(&lower.transpose().unwrap()).unwrap();
        assert_relative(rebuilt.get(0, 0).unwrap(), scale, 4e-16);
    }
    let tall = mat([[max * 0.5], [max * 0.5]]);
    let qr = Qr::decompose(&tall).unwrap();
    let restored = qr.q().unwrap().mul(&qr.r().unwrap()).unwrap();
    assert!(relative_frobenius(&tall, &restored) < 6e-16);
}

#[test]
fn zero_shapes_resources_and_invalid_inputs() {
    let z = Matrix::zeros(0, 0).unwrap();
    let e = Vector::zeros(0).unwrap();
    assert_eq!(linalg::solve(&z, &e, Tolerance::default()).unwrap(), e);
    assert_eq!(linalg::determinant(&z).unwrap(), 1.0);
    assert_eq!(linalg::inverse(&z, Tolerance::default()).unwrap(), z);
    assert_eq!(
        Cholesky::decompose(&z, Tolerance::default()).unwrap().l(),
        &z
    );
    assert_eq!(
        condition_estimate_inf(&Lu::decompose(&z, Tolerance::default()).unwrap()).unwrap(),
        1.0
    );
    assert_eq!(
        Matrix::zeros(2, 0)
            .unwrap()
            .mul(&Matrix::zeros(0, 3).unwrap())
            .unwrap(),
        Matrix::zeros(2, 3).unwrap()
    );
    assert_eq!(Matrix::zeros(2, 0).unwrap().row(1), Some([].as_slice()));
    assert_eq!(
        Matrix::zeros(0, 2).unwrap().transpose().unwrap().shape(),
        (2, 0)
    );
    assert_eq!(e.norm_l1().unwrap(), 0.0);
    assert!(e.normalized().is_err());
    assert!(matches!(
        Matrix::zeros(usize::MAX, 2),
        Err(Error::SizeOverflow)
    ));
    assert!(matches!(
        Matrix::zeros(MAX_ELEMENTS + 1, 0),
        Err(Error::ResourceLimit { .. })
    ));
    assert!(matches!(
        Matrix::identity(4097),
        Err(Error::ResourceLimit { .. })
    ));
    assert!(matches!(
        Vector::zeros(MAX_ELEMENTS + 1),
        Err(Error::ResourceLimit { .. })
    ));
    assert!(matches!(
        Matrix::from_vec(2, 2, vec![1.0]),
        Err(Error::LengthMismatch { .. })
    ));
    let mut a = mat([[1.0, 2.0]]);
    assert!(a.set(0, 1, f64::NAN).is_err());
    assert!(a.set(0, usize::MAX, 1.0).is_err());
    assert_eq!(a.row(0), Some([1.0, 2.0].as_slice()));
    assert!(matches!(
        Vector::from_slice(&[0.0, f64::INFINITY]),
        Err(Error::NonFiniteInput { index: Some(1), .. })
    ));
    assert!(scaled_norm(&[f64::NAN]).is_err());
    assert!(Tolerance::new(-1.0, 0.0).is_err());
    assert!(
        Tolerance::new(0.0, 2.0)
            .unwrap()
            .close(f64::MAX, -f64::MAX)
            .unwrap()
    );
    assert!(
        !Tolerance::new(f64::MAX, 1.0)
            .unwrap()
            .close(f64::MAX, -f64::MAX)
            .unwrap()
    );
}

#[test]
fn complex_branch_conventions_and_stable_division() {
    let c = |re, im| Complex64::new(re, im).unwrap();
    let pi = std::f64::consts::PI;
    assert_eq!(c(-2.0, 0.0).ln().unwrap().im(), pi);
    assert_eq!(c(-2.0, -0.0).ln().unwrap().im(), -pi);
    assert_eq!(c(2.0, -0.0).arg().unwrap().to_bits(), (-0.0_f64).to_bits());
    assert!(Complex64::ZERO.arg().is_err());
    assert!(Complex64::ONE.div(Complex64::ZERO).is_err());
    assert_eq!(Complex64::I.mul(Complex64::I).unwrap(), c(-1.0, 0.0));
    assert_eq!(c(3.0, 4.0).abs().unwrap(), 5.0);
    assert_eq!(c(3.0, 4.0).conj(), c(3.0, -4.0));
    assert_eq!(c(2.0, 1.0).add(c(3.0, -5.0)).unwrap(), c(5.0, -4.0));
    assert_eq!(c(2.0, 1.0).sub(c(3.0, -5.0)).unwrap(), c(-1.0, 6.0));
    let huge = c(f64::MAX, f64::MAX);
    let tiny = c(f64::from_bits(1), f64::from_bits(1));
    assert_eq!(huge.div(huge).unwrap(), Complex64::ONE);
    assert_eq!(tiny.div(tiny).unwrap(), Complex64::ONE);
    assert_eq!(huge.div(c(f64::MAX, -f64::MAX)).unwrap(), Complex64::I);
    assert_eq!(
        c(f64::MAX, f64::from_bits(1))
            .div(Complex64::ONE)
            .unwrap()
            .im()
            .to_bits(),
        1
    );
    assert!(huge.abs().is_err());
    assert_relative(
        huge.ln().unwrap().re(),
        f64::MAX.ln() + 0.5 * 2.0_f64.ln(),
        2e-16,
    );
    assert!(c(710.0, pi / 4.0).exp().is_ok());
    assert!(c(711.0, 0.0).exp().is_err());
    assert_eq!(
        c(-1000.0, -0.0).exp().unwrap().im().to_bits(),
        (-0.0_f64).to_bits()
    );
    let just_below_one = f64::from_bits(1.0_f64.to_bits() - 1);
    let tangent = 2.0_f64.powi(-26);
    assert_eq!(
        c(just_below_one, tangent).ln().unwrap().re(),
        2.0_f64.powi(-107)
    );
    assert_relative(c(1.0, 1e-100).ln().unwrap().re(), 5e-201, 2e-16);
}

#[test]
fn vector_and_matrix_arithmetic_contracts() {
    let a = vec(&[2.0, -3.0, 5.0]);
    let b = vec(&[5.0, 1.0, 2.0]);
    assert_eq!(a.add(&b).unwrap(), vec(&[7.0, -2.0, 7.0]));
    assert_eq!(a.sub(&b).unwrap(), vec(&[-3.0, -4.0, 3.0]));
    assert_eq!(a.hadamard(&b).unwrap(), vec(&[10.0, -3.0, 10.0]));
    assert_eq!(b.scale(-2.0).unwrap(), vec(&[-10.0, -2.0, -4.0]));
    assert_eq!(a.norm_l1().unwrap(), 10.0);
    assert_eq!(a.norm_inf(), 5.0);
    assert_eq!(a.distance_l1(&b).unwrap(), 10.0);
    assert_eq!(a.distance_inf(&b).unwrap(), 4.0);
    assert!(matches!(
        a.dot(&vec(&[])),
        Err(Error::DimensionMismatch { .. })
    ));
    assert!(matches!(
        a.scale(f64::INFINITY),
        Err(Error::NonFiniteInput { .. })
    ));
    let m = mat([[1.0, 2.0], [3.0, -4.0]]);
    let n = mat([[2.0, -1.0], [3.0, 1.0]]);
    assert_eq!(m.add(&n).unwrap(), mat([[3.0, 1.0], [6.0, -3.0]]));
    assert_eq!(m.sub(&n).unwrap(), mat([[-1.0, 3.0], [0.0, -5.0]]));
    assert_eq!(m.hadamard(&n).unwrap(), mat([[2.0, -2.0], [9.0, -4.0]]));
    assert_eq!(m.scale(-2.0).unwrap(), mat([[-2.0, -4.0], [-6.0, 8.0]]));
    assert_eq!(m.trace().unwrap(), -3.0);
    assert_eq!(m.norm_inf().unwrap(), 7.0);
    assert_eq!(m.norm_frobenius().unwrap(), 30.0_f64.sqrt());
    assert!(matches!(
        mat([[2.0, 1.0]]).trace(),
        Err(Error::NotSquare { .. })
    ));
    assert!(matches!(
        m.mul(&Matrix::zeros(3, 0).unwrap()),
        Err(Error::DimensionMismatch { .. })
    ));
}

#[test]
fn factor_range_failures_are_explicit() {
    let max = f64::MAX;
    let tiny = f64::from_bits(1);
    let extreme = mat([[max, 0.0], [tiny, 1.0]]);
    assert!(matches!(
        Lu::decompose(&extreme, Tolerance::EXACT),
        Err(Error::Underflow { .. })
    ));
    let extreme = mat([[max, max], [-max, max]]);
    assert!(matches!(
        Lu::decompose(&extreme, Tolerance::EXACT),
        Err(Error::Overflow { .. })
    ));
    let extreme = mat([[max], [tiny]]);
    assert!(matches!(
        Qr::decompose(&extreme),
        Err(Error::Underflow { .. })
    ));
    let extreme = mat([[max], [max]]);
    assert!(matches!(
        Qr::decompose(&extreme),
        Err(Error::Overflow { .. })
    ));
}
