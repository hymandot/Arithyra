# Security

Report vulnerabilities to the maintainer through the hosting project's
private vulnerability reporting channel once the crate is hosted. Include
the affected version, a minimal reproducer, and observed resource use or
correctness impact. Keep sensitive data out of reproductions.

Arithyra forbids unsafe code in the library. Shape validation, fallible
allocation, and per-buffer limits apply to checked entry points. Dense
algorithms can consume substantial CPU and aggregate memory on large inputs.
Set workload-level time and memory limits when serving untrusted users.
Numerical results may be unsuitable for a particular model if the problem is
ill-conditioned or its inputs are uncertain.
