# Benchmarks

Criterion 0.7.0 measured this release on Linux x86-64, AMD EPYC 9V74,
using stable Rust 1.100.1 and Cargo's default optimized bench profile.
The cloud instance exposed three logical CPUs with a two-CPU quota. Every
benchmark operation used one thread. Faer was explicitly set to sequential
mode. Reference versions were nalgebra 0.34.2, faer 0.22.6, and ndarray 0.17.2.

The harness uses 20 samples, 300 ms warm-up, and a 750 ms target measurement
time per case. Values below are Criterion point estimates. Hardware frequency
and virtualization were uncontrolled. Precision and input data are common
across libraries. Layout conversions take place before timing. Each workload
returns an allocated output through the backend's public API. The LU,
Cholesky, and QR workloads include factor creation except for the explicit
reused LU workload. The QR input has shape 2n×n.

```sh
cargo bench --locked
cargo build --release --example measure_dense --locked
target/release/examples/measure_dense matmul arithyra 192
target/release/examples/measure_dense qr faer 96
```

## Runtime and throughput

Times are in microseconds per operation. Nominal matrix product throughput
counts 2n³ floating-point operations per product. Solver throughput counts
completed solves per second, including factorization where indicated.

| Workload | n | Arithyra µs | nalgebra µs | faer µs | ndarray µs | Arithyra throughput |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matrix multiply | 24 | 43.86 | 1.09 | 0.8873 | 1.135 | 0.63 GFLOP/s |
| Matrix multiply | 96 | 2393 | 46.44 | 40.82 | 43.16 | 0.74 GFLOP/s |
| Matrix multiply | 192 | 2.282e+04 | 341.5 | 302.9 | 334.4 | 0.62 GFLOP/s |
| LU factor and solve | 24 | 18.03 | 2.29 | 3.848 | — | 5.55e+04 solves/s |
| LU factor and solve | 96 | 1015 | 85.08 | 51.12 | — | 985 solves/s |
| LU factor and solve | 192 | 7193 | 613 | 266.9 | — | 139 solves/s |
| Reused LU solve | 24 | 3.257 | 0.4515 | 0.7366 | — | 3.07e+05 solves/s |
| Reused LU solve | 96 | 32.57 | 3.234 | 4.214 | — | 3.07e+04 solves/s |
| Reused LU solve | 192 | 125.8 | 8.689 | 10.45 | — | 7.95e+03 solves/s |
| Pivoted QR least squares | 24 | 152.4 | — | 14.27 | — | 6.56e+03 solves/s |
| Pivoted QR least squares | 96 | 8785 | — | 206.5 | — | 114 solves/s |
| Cholesky factor and solve | 24 | 17.83 | 2.1 | 1.833 | — | 5.61e+04 solves/s |
| Cholesky factor and solve | 96 | 580.9 | 51.45 | 22.66 | — | 1.72e+03 solves/s |

Arithyra was slower than each tested comparator on these workloads.
Its matrix product performs compensated dot products and falls back to
exact accumulation on severe cancellation or range hazards. The reference
kernels use their own numerical contracts, dispatch, and blocking. The
timings support no speed advantage claim.

## Allocation, peak memory, and accuracy

These are single-call, fresh-process measurements on representative sizes
from the same workload generator. The counter covers allocation requests
during the operation, after input construction and, for reused LU, after
factorization. Allocated bytes are cumulative allocator requests, including
the result and temporary storage. Faer can initialize a reusable scratch
buffer on first use. Peak RSS is Linux's whole-process `VmHWM`, including
inputs, setup, loaded pages, and the post-operation reference calculation.
It varies between process runs and is distinct from allocated bytes.

The matrix product error is relative Frobenius error against an
independently evaluated integer-numerator product divided by 63². It
includes binary64 input rounding. Solver forward error is relative
infinity error against the planted solution, and backward error is the
computed normwise residual ratio. Each row recorded zero reallocations.

| Workload | Backend | n | Allocations | Bytes allocated | Peak RSS KiB | Relative error | Backward error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| matmul | arithyra | 192 | 2 | 589824 | 2720 | 1.045e-16 | — |
| matmul | nalgebra | 192 | 2 | 688128 | 3096 | 4.505e-16 | — |
| matmul | faer | 192 | 2 | 4489216 | 3484 | 4.505e-16 | — |
| matmul | ndarray | 192 | 2 | 688128 | 2584 | 4.505e-16 | — |
| lu | arithyra | 192 | 3 | 297984 | 1944 | 1.036e-15 | 3.957e-16 |
| lu | nalgebra | 192 | 3 | 299520 | 2200 | 1.924e-15 | 7.142e-16 |
| lu | faer | 192 | 8 | 4791808 | 3160 | 1.924e-15 | 7.244e-16 |
| reused-lu | arithyra | 192 | 1 | 1536 | 1984 | 1.036e-15 | 3.957e-16 |
| reused-lu | nalgebra | 192 | 1 | 1536 | 1932 | 1.924e-15 | 7.142e-16 |
| reused-lu | faer | 192 | 2 | 3072 | 3232 | 1.924e-15 | 7.244e-16 |
| cholesky | arithyra | 96 | 2 | 74496 | 1676 | 2.961e-16 | 1.110e-16 |
| cholesky | nalgebra | 96 | 2 | 74496 | 1740 | 8.882e-16 | 3.778e-16 |
| cholesky | faer | 96 | 4 | 4269568 | 2156 | 1.184e-15 | 4.264e-16 |
| qr | arithyra | 96 | 5 | 151296 | 1736 | 1.480e-15 | 5.258e-16 |
| qr | faer | 96 | 9 | 4445696 | 2580 | 1.036e-15 | 3.735e-16 |
