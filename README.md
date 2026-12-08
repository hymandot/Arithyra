# Arithyra

[![Build and tests](https://github.com/hymandot/Arithyra/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/hymandot/Arithyra/actions/workflows/ci.yml)

Arithyra is a dependency-free Rust library for dense numerical computing. It works with finite `f64` values and provides real vectors and matrices, reusable factorizations, least squares, complex arithmetic, and diagnostics for understanding the quality of a solution.

## Solve a linear system

Clone the repository alongside your application and add a local dependency.

```sh
git clone https://github.com/hymandot/Arithyra.git
```

```toml
[dependencies]
arithyra = { path = "../Arithyra" }
```

Factor the matrix once, solve for a right-hand side, then inspect the residual and conditioning estimate.

```rust
use arithyra::{Matrix, Tolerance, Vector, diagnostics, linalg::Lu};

fn main() -> arithyra::Result<()> {
    let a = Matrix::from_rows([[3.0, 2.0], [1.0, 4.0]])?;
    let b = Vector::from_vec(vec![7.0, 9.0])?;
    let lu = Lu::decompose(&a, Tolerance::default())?;

    let x = lu.solve(&b)?;
    let residual = diagnostics::residual_report(&a, &x, &b)?;
    let condition = diagnostics::condition_estimate_inf(&lu)?;

    assert_eq!(x.as_slice(), &[1.0, 2.0]);
    println!("backward error: {}", residual.backward_error_inf);
    println!("estimated condition number: {condition}");
    Ok(())
}
```

## Numerical scope

| Task | API |
| --- | --- |
| Square linear systems | [Partial-pivoting LU](src/linalg/lu.rs) |
| Symmetric positive-definite systems | [Cholesky](src/linalg/cholesky.rs) |
| Tall or square, full-column-rank least squares | [Householder QR and least squares](src/linalg.rs) |
| Residuals, backward error, and conditioning | [Diagnostics](src/diagnostics.rs) |

Public constructors reject nonfinite values. Each dense buffer is capped at 2²⁴ elements (128 MiB). The default tolerance uses an algorithm-specific scale, and callers can supply a different `Tolerance`. A small residual can coexist with an ill-conditioned system. See the [numerical accuracy report](NUMERICAL_ACCURACY.md) for thresholds, edge cases, and measured examples.

## Reproduce the results

```sh
cargo test --locked
cargo doc --no-deps --locked
cargo run --release --example scientific_validation --locked
cargo bench --locked
```

[Architecture](ARCHITECTURE.md) · [Technical paper](TECHNICAL_PAPER.md) · [Benchmark report](BENCHMARKS.md)

Licensed under [MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE), at your option.
