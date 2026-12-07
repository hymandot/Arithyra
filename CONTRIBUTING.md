# Contributing

Use a current stable Rust toolchain with rustfmt and Clippy. The repository
includes a lockfile for reproducible contributor and CI runs.

```sh
cargo fmt --all -- --check
cargo check --all-targets --locked
cargo clippy --all-targets --locked -- -D warnings
cargo test --all-targets --locked
cargo test --doc --locked
cargo test --release --locked
cargo doc --no-deps --locked
cargo package --locked
```

Changes to a public kernel should state its shape, domain, tolerance, overflow,
and storage contracts in Rustdoc. Keep mathematical derivations and extended
rationale in the technical documentation. First-party source allows public
Rustdoc, mandatory directives, required safety documentation, and legal notices.

Use deterministic test inputs and independently derived expected values.
For factorization changes, report reconstruction, orthogonality where
applicable, and solve diagnostics. Add a regression for each corrected
numerical failure. To increase bit-pattern fuzz coverage, set
`ARITHYRA_FUZZ_CASES` before running `cargo test --release --test fuzz_inputs`.
Include Criterion configuration and measured error when submitting a
performance change. Keep reference libraries and instrumentation in development
targets.

Contributions are available under MIT OR Apache-2.0.
