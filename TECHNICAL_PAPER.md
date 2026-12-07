# Arithyra 0.1 technical paper

## Arithmetic model

Arithyra accepts finite IEEE 754 binary64 values and assumes ordinary
round-to-nearest arithmetic with gradual underflow. Input error, rounding
error, and mathematical ill-conditioning are distinct. A representable
subnormal or a rounded zero is ordinarily a valid result. A required LU
multiplier or Householder tail that vanishes during conversion produces
`Underflow`. An unrepresentable finite output or intermediate can produce
`Overflow` even when the abstract operation has a finite solution.

The default near-zero threshold compares a magnitude with the larger of
the absolute threshold and the relative tolerance times a reference scale.
LU and QR use the largest absolute input entry, triangular solve uses the
active triangle, and Cholesky uses the largest absolute input diagonal.
Symmetry uses a separate pairwise comparison. Thresholds control decisions
at working precision. For poorly scaled systems, choose tolerances and
scaling that match the model and its input uncertainty.

## Compensated sum and inner product

For running sum s and addend x, compute t = fl(s + x). Neumaier compensation
accumulates (s − t) + x when |s| ≥ |x|, and (x − t) + s otherwise. The reported
sum is fl(t + accumulated correction). Inner products use rounded products in
the ordinary path. They fall back to exact fixed-width integer accumulation
for overflowing/subnormal products or sums, or when the signed sum is at most
2⁻²⁶ times the largest product magnitude. This restores product information in
severe cancellation cases. Ordinary-path results are compensated
approximations.

The exact accumulator expands each finite input into an integer
significand and a binary exponent. Products use a 106-bit integer
significand or less. All products are multiples of 2⁻²¹⁴⁸, and their
magnitudes are below 2²⁰⁴⁸. Two unsigned accumulators of 68 64-bit limbs
store positive and negative terms and provide headroom for carries even
across a full addressable input slice on a 64-bit platform. Subtraction
produces the signed magnitude. A guard bit, sticky bits, and the final low
bit implement round-to-nearest with ties to even. For algorithms that need
a wider intermediate exponent, the accumulator can instead round to a
normalized significand with a separate exponent.

For Euclidean and Frobenius norms, track a nonnegative scale s and a
compensated sum of squared quotients. When s increases, multiply the
existing sum by the square of the old/new scale ratio. The final norm is
s times the square root of the accumulated squares. Normalization uses
(x/s)/√sum directly. Matrix infinity norm is the maximum absolute row sum.

## Partial-pivoting LU

In column k, choose the remaining row with maximum absolute entry and swap
complete rows. Use lᵢₖ = aᵢₖ/aₖₖ, then update each trailing entry with
aᵢⱼ ← aᵢⱼ − lᵢₖ aₖⱼ using fused multiply-add. The packed matrix stores the
strict lower triangle of L and the upper triangle of U. The row map places
original row permutation[i] at row i of PA, giving PA = LU.

Solve Ax = b by forward substitution on Ly = Pb and backward substitution
on Ux = y. For Aᵀx = b, solve Uᵀy = b and Lᵀz = y, then scatter z with Pᵀ.
The determinant is permutation parity times the product of U pivots, with
exponents tracked separately. The inverse uses identity columns as
right-hand sides. Partial pivoting typically provides small backward error,
but large element growth is possible and can overflow a packed factor.

## Householder QR

With nonzero column tail x, choose β = −sign(x₀)‖x‖₂, v₀ = 1, and
vᵢ = xᵢ/(x₀ − β) for i greater than zero. Compute the ratios using the
scaled norm to avoid forming x₀ − β at the original scale. Set
τ = 1 + |x₀|/‖x‖₂. Then H = I − τvvᵀ maps x to βe₀. A zero strict tail
uses the identity reflector. Applying all reflectors in reverse order to the
first k identity columns materializes economy Q. Forward order applies Qᵀ.
If a projection exceeds the normal exponent range, use a separate exponent
through the update.

Unpivoted QR gives A = QR. Pivoted QR greedily selects the largest remaining
trailing column norm, yielding A[:, permutation] = QR. For least squares,
apply Qᵀ to b, solve the leading upper triangular system, and scatter
according to the column permutation. The rank test uses the leading pivoted
diagonal entries. Column-pivoted QR is a practical rank heuristic with
limitations for matrices near the threshold. Least squares requires m ≥ n
and numerical column rank n.

## Cholesky

After a pairwise symmetry check, the lower triangle defines the symmetric
input. For j ≤ i, form s = aᵢⱼ − ∑ₖ<ⱼ lᵢₖlⱼₖ. For i = j, require a
positive resolved s and set lⱼⱼ = √s. Otherwise set lᵢⱼ = s/lⱼⱼ.
The unscaled dot numerator can use an extended exponent before division.
The positive-diagonal convention gives A = LLᵀ. Two triangular solves
apply the inverse to a right-hand side.

## Complex arithmetic

For (a + ib)/(c + id), accumulate ac + bd, bc − ad, and c² + d² as
separate exact product sums, then divide extended-exponent values. This
avoids overflow from squaring large or tiny finite denominators and
preserves cancellation before the ratios. Pure-axis denominators use
direct scalar division. Quotients are rounded floating-point approximations.

The exponential uses exp(a)(cos b + i sin b). When exp(a) leaves the normal
range, exp(a/2) is squared with a separate exponent. The logarithm uses
atan2(b, a) for its argument and evaluates the real part from
ln(max(|a|, |b|)) + ½ln(1 + (min/max)²). Near unit magnitude, it forms
half of log1p(max² + min² − 1) with an exact argument sum to reduce cancellation.
Both signed sides of the negative real axis are distinguished. The origin
is outside the logarithm and argument domains.

## Diagnostics

Residual entries of b − Ax use exact products and accumulation followed
by one final rounding. The reported backward error divides the maximum
absolute residual by ‖A‖∞‖x‖∞ + ‖b‖∞. The denominator and residual maximum
carry separate exponents. The ratio measures the size of normwise
perturbations consistent with the residual under compatible norms and
joint relative perturbations of A and b. The rounded report is an
estimate. Forward error can be large if the problem is ill-conditioned.

The condition estimate uses ‖A⁻¹‖∞ = ‖A⁻ᵀ‖₁ and a bounded Hager-style
iteration. It applies the transposed inverse, chooses a sign vector of
the output, and applies the inverse to select the next coordinate
direction. A final normalized alternating probe can improve the estimate
on some inputs. The estimate uses computed LU solves and is a heuristic.
It may underestimate the true condition number. Singular pivots and
small QR diagonals indicate numerical singularity or rank deficiency
under the selected tolerance.

## Complexity

| Kernel | Time | Working/output storage |
| --- | --- | --- |
| Vector operations and norms | O(n) | O(1) scratch, O(n) for vector results |
| Matrix-vector multiplication | O(mn) | O(m) output |
| Dense m×k by k×n multiplication | O(mkn) | O(kn) transposed right operand, O(mn) output |
| Square LU or Cholesky | O(n³) | O(n²) factor storage |
| Square solve after factorization | O(n²) per right-hand side | O(n) scratch and output |
| Determinant after LU | O(n) | O(1) scratch |
| Inverse after LU | O(n³) | O(n) scratch, O(n²) output |
| QR with or without column pivoting | O(mnk), k=min(m,n) | O(mn) packed factors, O(k+n) metadata |
| Apply QR to one vector | O(mk) | O(m) output |
| Infinity condition estimate after LU | O(n²) with bounded probe count | O(n) scratch |

## References

- N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, second edition. [SIAM](https://doi.org/10.1137/1.9780898718027)
- G. H. Golub and C. F. Van Loan, *Matrix Computations*, fourth edition. [Johns Hopkins University Press](https://www.press.jhu.edu/books/title/10678/matrix-computations)
- A. Neumaier, “Rundungsfehleranalyse einiger Verfahren zur Summation endlicher Summen,” 1974. [DOI](https://doi.org/10.1002/zamm.19740540106)
- J. L. Blue, “A Portable Fortran Program to Find the Euclidean Norm of a Vector,” 1978. [DOI](https://doi.org/10.1145/355769.355771)
- W. W. Hager, “Condition Estimates,” 1984, and the LAPACK DLACON reference implementation of a one-norm estimate. [Hager](https://doi.org/10.1137/0905023) · [DLACON](https://www.netlib.org/lapack/double/dlacon.f)
