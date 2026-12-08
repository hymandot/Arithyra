# Arithyra

Arithyra 0.1 is a dense scientific computing library for finite binary64 data.
It provides numerical primitives, real vectors and matrices, reusable dense
factorizations, least squares, complex arithmetic, and solution diagnostics.
The library uses stable, safe Rust and has zero runtime crate dependencies.

## Install from source

Clone the repository beside your application, then add the path dependency.

```sh
git clone https://github.com/hymandot/Arithyra.git
```

```toml
[dependencies]
arithyra = { path = "../Arithyra" }
```

The crate is prepared for crates.io. The installation above uses the supplied
source tree.

## Linear systems and diagnostics

```rust
use arithyra::{Matrix, Tolerance, Vector, diagnostics, linalg::Lu};

fn main() -> arithyra::Result<()> {
    let a = Matrix::from_rows([[3.0, 2.0], [1.0, 4.0]])?;
    let b = Vector::from_vec(vec![7.0, 9.0])?;

    let factor = Lu::decompose(&a, Tolerance::default())?;
    let x = factor.solve(&b)?;
    let report = diagnostics::residual_report(&a, &x, &b)?;
    let condition = diagnostics::condition_estimate_inf(&factor)?;

    assert_eq!(x.as_slice(), &[1.0, 2.0]);
    assert_eq!(report.backward_error_inf, 0.0);
    println!("estimated condition number: {condition}");
    Ok(())
}
```

Use [`linalg::least_squares`](src/linalg.rs) for tall or square full-column-rank
least-squares problems. Use [`Cholesky`](src/linalg/cholesky.rs) for symmetric
positive-definite systems and [`Qr`](src/linalg/qr.rs) to extract economy
factors or apply the full orthogonal map.

```rust
use arithyra::Complex64;

fn main() -> arithyra::Result<()> {
    let z = Complex64::new(-2.0, -0.0)?;
    assert_eq!(z.ln()?.im(), -std::f64::consts::PI);
    assert_eq!(Complex64::I.mul(Complex64::I)?.re(), -1.0);
    Ok(())
}
```

Public constructors reject nonfinite entries. Recoverable errors carry
structured information about the input or numerical failure. Empty shapes
retain both dimensions. Individual dense buffers are capped at 2²⁴ elements
(128 MiB of binary64 storage). The default tolerance is relative to an
algorithm-specific input scale. See the [numerical report](NUMERICAL_ACCURACY.md)
for thresholds, edge cases, and interpretations of residual and condition
diagnostics.

## Architecture

[`src/vector.rs`](src/vector.rs) and [`src/matrix.rs`](src/matrix.rs) define checked dense storage. [`src/linalg/`](src/linalg) implements reusable factorizations and direct solvers. [`src/numerics/`](src/numerics) contains numerical kernels, and [`src/diagnostics.rs`](src/diagnostics.rs) computes residual and conditioning estimates. Pass a `Tolerance` when creating a factorization to tune its numerical thresholds.

## Reproduce the results

```sh
cargo test --locked
cargo doc --no-deps --locked
cargo run --release --example scientific_validation --locked
cargo bench --locked
```

See the [architecture](ARCHITECTURE.md), [technical paper](TECHNICAL_PAPER.md),
and [benchmark report](BENCHMARKS.md).

Licensed under either the [MIT license](LICENSE-MIT) or
[Apache License, Version 2.0](LICENSE-APACHE), at your option.
