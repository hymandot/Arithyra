use arithyra::{Matrix, Vector};

pub(crate) fn product_integer(i: usize, j: usize, salt: usize) -> i32 {
    ((i * 13 + j * 7 + i * j * 3 + salt * (i + 2 * j + 1)) % 127) as i32 - 63
}

pub(crate) fn product_inputs(n: usize) -> (Matrix, Matrix) {
    let a = Matrix::from_fn(n, n, |i, j| f64::from(product_integer(i, j, 1)) / 63.0).unwrap();
    let b = Matrix::from_fn(n, n, |i, j| f64::from(product_integer(i, j, 5)) / 63.0).unwrap();
    (a, b)
}

pub(crate) fn solve_inputs(m: usize, n: usize, symmetric: bool) -> (Matrix, Vector, Vector) {
    let a = Matrix::from_fn(m, n, |i, j| {
        if i == j {
            n as f64 + 2.0
        } else {
            let (row, col) = if symmetric {
                (i.min(j), i.max(j))
            } else {
                (i, j)
            };
            f64::from(product_integer(row, col, 3)) / 63.0
        }
    })
    .unwrap();
    let x = Vector::from_vec(
        (0..n)
            .map(|i| (f64::from((i % 13) as u32) - 6.0) / 8.0)
            .collect(),
    )
    .unwrap();
    let b = a.mul_vector(&x).unwrap();
    (a, b, x)
}
