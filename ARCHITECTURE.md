# Architecture

Arithyra is one Rust 2024 crate with a binary64 public API. The library forbids
unsafe code and uses the standard library. The reference libraries, property
runner, allocation instrument, and Criterion appear only in dev-dependencies.

| Area | Representation and responsibilities |
| --- | --- |
| `numerics` | Validated tolerances, compensated scalar operations, scaled squares, checked allocation, and private binary-exponent arithmetic |
| `Vector` and `Matrix` | Owned contiguous storage, checked access, shape contracts, and dense products |
| `linalg` | Packed, reusable LU and QR, explicit lower Cholesky, shared triangular substitution, and high-level solves |
| `Complex64` | Finite real and imaginary components with checked operations and principal branches |
| `diagnostics` | Residuals, backward error, condition estimation from existing LU, and pivoted QR rank estimates |
| `Error` | Recoverable shape, resource, input, and numerical failures |

Data borrows expose immutable slices. Mutation validates a single entry before
writing it. Constructors that take a vector transfer its existing capacity.
The element cap constrains logical lengths and each newly requested buffer.
The library uses fallible reservations for its heap storage and provides
`try_clone` on containers. Operations that produce new storage leave inputs
unchanged when returning an error. The caller controls aggregate memory use.

Dimensions are validated before allocation, including empty shapes. Internal
offsets follow checked shape invariants. A zero inner dimension produces a zero
product of the requested shape. Decompositions accept the empty square matrix,
and economy QR accepts rectangular shapes with a zero axis. Least squares
accepts zero columns with a row-matched right-hand side.

Factors hold their own buffers, so they can be retained without retaining the
input matrix. Solves reuse factors and the triangular kernel. LU inversion
reuses one scratch column. QR stores reflectors below the diagonal and one
strength per reflector. Explicit factors and orthogonal matrices are generated
on demand. A transposed right-hand copy gives dense multiplication contiguous
reads. No factorization calls diagnostics.

There is no platform-specific library code. Stable standard-library binary64
primitives supply square roots, fused multiply-add, and transcendental
functions. Arithyra controls iteration order and uses no runtime threading.
Identical transcendental bits across operating systems are outside the
contract. Native Windows and macOS verification is tracked in the roadmap.
