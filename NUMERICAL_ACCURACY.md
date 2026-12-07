# Numerical accuracy and validation

The recorded runs used Linux x86-64 on an AMD EPYC 9V74 with Rust 1.100.1.
All arithmetic used binary64. The measured errors characterize the inputs
below and are separate from mathematical bounds.

## Acceptance thresholds

Let ε be binary64 machine epsilon. Relative matrix errors use the
Frobenius norm. Solve errors use infinity norms unless specified.

| Check | Acceptance |
| --- | --- |
| Mandatory 2×2 solution and determinant | `[1, 2]`, determinant 10, and zero residual exactly |
| Partial-pivoting LU reconstruction | ‖PA − LU‖ᶠ/‖PA‖ᶠ ≤ 8ε on the row-swap regression and < 2×10⁻¹⁵ on generated scaled systems |
| Householder QR reconstruction and orthogonality | Relative Frobenius errors < 3×10⁻¹⁵ on fixed shapes and < 4×10⁻¹⁵ on generated shapes |
| Cholesky reconstruction | Exact on the integer reference, < 3×10⁻¹⁵ relative on generated scaled systems |
| Well-conditioned generated solves | Relative forward error ≤ 2×10⁻¹⁵ and normwise backward error < 8ε |
| Least-squares first-order condition | ‖Aᵀr‖₂ ≤ 12ε‖A‖ᶠ‖b‖₂ on the inconsistent analytical case |
| Hilbert H₈ | Forward error < 5×10⁻⁶, backward error < 8ε before and after perturbation, condition estimate within 1% of the rational reference |
| Products and sums at extreme magnitudes | Exact results for the analytical cancellation and subnormal tie cases |
| Regular complex differential cases | Componentwise absolute differences < 3×10⁻¹⁵ |
| Complex branches and extreme division | Signed-zero side of the cut and scaled self-division checked exactly |

The property suite uses 256 cases per property and a fixed seed. The
bit-pattern harness mixes random binary64 encodings with selected endpoints
and exercises checked shape and index paths. Differential comparisons use
nalgebra, faer, ndarray, and num-complex as development references. The
reference implementations have different rounding and error contracts.

## Measured Hilbert family

The input has entries fl(1/(i + j + 1)). The planted vector is all ones.
Add 10⁻¹⁰ to the last entry of the computed right-hand side. Report
`‖x̃ − x‖∞/‖x‖∞` for the difference between the perturbed and unperturbed
computed solutions. The reference condition number uses the integer
binomial formula for the inverse of the exact rational Hilbert matrix.
At large n, rounding the matrix entries changes the problem sufficiently
that the reference and the computed condition estimate may differ.

| n | Rational κ∞ | Estimated κ∞ | Base forward error | Base backward error | Perturbed solution change | Perturbed backward error |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 2.70000e1 | 2.70000e1 | 6.66e−16 | 3.70e−17 | 1.20e−9 | 7.40e−27 |
| 4 | 2.83750e4 | 2.83750e4 | 4.47e−13 | 1.02e−17 | 4.20e−7 | 8.44e−18 |
| 6 | 2.90703e7 | 2.90703e7 | 2.75e−11 | 1.17e−17 | 1.75e−4 | 7.01e−18 |
| 8 | 3.38728e10 | 3.38728e10 | 8.05e−8 | 1.46e−17 | 8.56e−2 | 8.78e−18 |
| 10 | 3.53574e13 | 3.53530e13 | 6.04e−4 | 1.81e−17 | 3.88e1 | 3.09e−18 |
| 12 | 4.11545e16 | 3.91982e16 | 2.49e−1 | 1.23e−17 | 1.54e4 | 3.49e−18 |

The example uses `Tolerance::EXACT` for LU and Cholesky to observe
working-precision behavior across the family. The measured maximum
relative Frobenius errors were 1.20e−17 for LU reconstruction,
1.99e−16 for QR reconstruction, 3.62e−16 for QR orthogonality, and
1.07e−17 for Cholesky reconstruction. H₁₂ had a base relative forward
error of 0.249 despite a backward error of 1.23e−17.

## Observed failure cases

| Input | Observed behavior |
| --- | --- |
| Duplicate rows in a square system | `Singular` at the second pivot |
| Column-rank-one least-squares system with two columns | `RankDeficient { rank: 1, required: 2 }` |
| Diagonal (1, ε) | Default LU tolerance returns `Singular`. Exact tolerance accepts a nonzero working-precision pivot |
| Indefinite and semidefinite Cholesky examples | `NotPositiveDefinite` |
| Asymmetric Cholesky example | `NotSymmetric` at the unmatched pair |
| Sum or Euclidean norm of two maximum finite values | `Overflow` |
| Maximum-magnitude LU update and QR column norm | `Overflow` |
| LU multiplier or QR reflector entry smaller than a rounded nonzero binary64 value | `Underflow` |
| Nonfinite input, oversize buffers, dimension product overflow | `NonFiniteInput`, `ResourceLimit`, and `SizeOverflow`, respectively |
| Complex log of zero or division by zero | `InvalidDomain` |
| Complex exp(711 + 0i) | `Overflow` |

An input rejected as numerically singular under a selected tolerance may
be nonsingular over the reals. Condition estimates are heuristic. Systems
can also fail when a factor, intermediate solution, or diagnostic lies
outside binary64 range. Least squares has no minimum-norm solver for
underdetermined or rank-deficient systems in this release.

```sh
cargo test --locked
cargo run --release --example scientific_validation --locked
ARITHYRA_FUZZ_CASES=100000 cargo test --release --locked --test fuzz_inputs
```
