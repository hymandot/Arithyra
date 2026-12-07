use arithyra::diagnostics::{numerical_rank, residual_report};
use arithyra::linalg::{Cholesky, Lu, Qr};
use arithyra::{Complex64, Matrix, Tolerance, Vector};

fn next(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

#[test]
fn fuzz_shapes_indices_and_float_bit_patterns() {
    let count = std::env::var("ARITHYRA_FUZZ_CASES")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(4096);
    let mut state = 0x859a_b75d_440d_82b7;
    let edges = [
        0,
        1,
        2,
        0x8000_0000_0000_0000,
        f64::MAX.to_bits(),
        f64::INFINITY.to_bits(),
        f64::NAN.to_bits(),
        f64::NEG_INFINITY.to_bits(),
        f64::MIN_POSITIVE.to_bits(),
        1.0_f64.to_bits(),
    ];
    for case in 0..count {
        let m = (next(&mut state) % 6) as usize;
        let n = (next(&mut state) % 6) as usize;
        let mut input = || {
            let bits = next(&mut state);
            let selected = match bits % 4 {
                0 => edges[(bits >> 32) as usize % edges.len()],
                1 => bits,
                _ => ((bits >> 48) as f64 / 32768.0 - 1.0).to_bits(),
            };
            f64::from_bits(selected)
        };
        let xs: Vec<_> = (0..m * n).map(|_| input()).collect();
        let bs: Vec<_> = (0..m).map(|_| input()).collect();
        let zs: Vec<_> = (0..n).map(|_| input()).collect();
        let a = Matrix::from_slice(m, n, &xs);
        assert_eq!(a.is_ok(), xs.iter().all(|x| x.is_finite()), "case {case}");
        if let Ok(mut a) = a {
            assert!(a.get(usize::MAX, usize::MAX).is_none());
            assert!(a.set(usize::MAX, 0, input()).is_err());
            assert_eq!(a.transpose().unwrap().transpose().unwrap(), a);
            for qr in [Qr::decompose(&a), Qr::decompose_pivoted(&a)]
                .into_iter()
                .flatten()
            {
                if let Ok(q) = qr.q() {
                    assert!(q.as_slice().iter().all(|x| x.is_finite()));
                }
                if let Ok(b) = Vector::from_slice(&bs)
                    && let Ok(solution) = qr.least_squares(&b, Tolerance::default())
                {
                    assert_eq!(solution.len(), n);
                    assert!(solution.as_slice().iter().all(|x| x.is_finite()));
                }
            }
            let _ = numerical_rank(&a, Tolerance::default());
            if let Ok(b) = Vector::from_slice(&bs) {
                if let Ok(lu) = Lu::decompose(&a, Tolerance::default()) {
                    let _ = lu.solve(&b);
                    let _ = lu.solve_transpose(&b);
                    let _ = lu.determinant();
                    let _ = lu.inverse();
                }
                if let Ok(chol) = Cholesky::decompose(&a, Tolerance::default()) {
                    let _ = chol.solve(&b);
                }
                if let Ok(x) = Vector::from_slice(&zs) {
                    let _ = residual_report(&a, &x, &b);
                }
            }
        }
        let huge = usize::MAX - (next(&mut state) % 32) as usize;
        assert!(Matrix::zeros(huge, n).is_err());
        assert!(Vector::zeros(huge).is_err());
        let mut input = || f64::from_bits(next(&mut state));
        if let (Ok(a), Ok(b)) = (
            Complex64::new(input(), input()),
            Complex64::new(input(), input()),
        ) {
            for result in [a.mul(b), a.div(b), a.exp(), a.ln()].into_iter().flatten() {
                assert!(result.re().is_finite());
                assert!(result.im().is_finite());
            }
        }
    }
}
