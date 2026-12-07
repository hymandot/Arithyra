# Roadmap

Only v0.1 capabilities appear in the public API.

| Release | Status | Acceptance criteria |
| --- | --- | --- |
| 0.1 | Implemented, native platform validation tracked below | Finite checked storage, dense and complex kernels, reusable direct solvers, scientific test suite, measured benchmarks, verified package |
| 0.2 | Planned | Polynomial algebra, interpolation, root finding, differentiation, and adaptive quadrature with analytical, convergence, and failure cases |
| 0.3 | Planned | Descriptive and inferential statistics, distributions, regression, sampling, and special functions with analytical oracles and seeded distribution checks |
| 0.4 | Planned | Gradient descent, BFGS, L-BFGS, constrained optimization, forward and reverse automatic differentiation with independently checked gradients, stationarity, and constraint tests |
| 0.5 | Planned | FFT/IFFT, convolution, correlation, spectral estimation, and filtering with direct-transform references and round-trip tests |
| 0.6 | Planned | CSR/CSC, iterative solvers, and adaptive ODEs with sparse invariants, residual checks, convergence studies, and failure reporting |
| 0.7 | Planned | Geometry, quaternions, graph algorithms, combinatorics, and number theory with exact small cases and boundary tests |
| 0.8 | Planned | N-dimensional tensors, broadcasting, reductions, and contractions with shape, zero-axis, and scalar reference checks |
| 0.9 | Planned | Symbolic expressions, simplification/differentiation, selected PDE solvers, intervals, and uncertainty propagation with domain, convergence, and enclosure tests |
| 1.0 | Planned | Stabilized API, documented tested platform matrix, reproducible numerical and performance evidence, complete release packaging |

## v0.1 acceptance

For thresholds and measured validation, see [NUMERICAL_ACCURACY.md](NUMERICAL_ACCURACY.md).
Benchmark settings and measurements live in [BENCHMARKS.md](BENCHMARKS.md).

| Criterion | Status |
| --- | --- |
| Checked finite binary64 vector, dense matrix, and complex primitives | PASS |
| LU, QR, Cholesky, triangular solves, inverse, determinant, least squares | PASS |
| Residual, normwise backward error, condition estimate, numerical rank | PASS |
| Unit, regression, property, differential, and deterministic bit-pattern fuzz suite | PASS |
| Native Linux x86-64 validation | PASS, including release tests and 100,000 fuzz cases under a 4 GiB virtual address-space limit |
| Windows x86-64 GNU and macOS ARM64 library cross-checks | PASS |
| Native Windows and macOS checks | UNVERIFIED, CI configured |
| Criterion timings, memory, and accuracy comparisons | PASS, 40 timed cases and 15 fresh-process measurement cases |
| Verified Cargo package and crates.io exact index check | PASS, no published index entry found on 2026-12-07 |

The next implementation milestone after v0.1 validation is v0.2.

Arithyra 0.1.0 remains unpublished. The exact crates.io sparse-index request
returned HTTP 404. The public API request returned HTTP 403 from this
environment. The index result is point-in-time evidence of namespace status.
