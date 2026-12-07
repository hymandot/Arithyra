use std::fmt;

/// A recoverable input, allocation, or numerical failure.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Error {
    /// An operand had an incompatible shape. Vectors use the shape (length, 1).
    DimensionMismatch {
        /// Operation that rejected the shape.
        operation: &'static str,
        /// Required shape.
        expected: (usize, usize),
        /// Supplied shape.
        actual: (usize, usize),
    },
    /// A factorization or diagnostic requires a square matrix.
    NotSquare {
        /// Supplied shape.
        shape: (usize, usize),
    },
    /// The backing buffer has an incompatible length.
    LengthMismatch {
        /// Required number of elements.
        expected: usize,
        /// Supplied number of elements.
        actual: usize,
    },
    /// An index exceeds the corresponding shape.
    IndexOutOfBounds {
        /// Requested coordinates. Vectors use column zero.
        index: (usize, usize),
        /// Shape of the array.
        shape: (usize, usize),
    },
    /// Multiplication of dimensions overflowed usize.
    SizeOverflow,
    /// An axis or element count exceeded the library's per-buffer cap.
    ResourceLimit {
        /// Requested axis length or element count.
        requested: usize,
        /// Maximum permitted count.
        limit: usize,
    },
    /// The allocator could not reserve the requested storage.
    AllocationFailed {
        /// Number of requested elements.
        elements: usize,
    },
    /// An input violated the finite-value policy.
    NonFiniteInput {
        /// Name of the operand.
        operand: &'static str,
        /// Linear element index, if applicable.
        index: Option<usize>,
    },
    /// An intermediate or output exceeded finite floating-point range.
    Overflow {
        /// Operation in which overflow was detected.
        operation: &'static str,
    },
    /// A nonzero internal quantity essential to the algorithm rounded to zero.
    Underflow {
        /// Operation in which underflow was detected.
        operation: &'static str,
    },
    /// An operation was requested outside its mathematical domain.
    InvalidDomain {
        /// Description of the domain requirement.
        requirement: &'static str,
    },
    /// A solve encountered a zero pivot or one below the selected tolerance.
    Singular {
        /// Zero-based pivot position in the factorization.
        pivot: usize,
        /// Absolute pivot value.
        magnitude: f64,
        /// Matrix scale used for the relative test.
        scale: f64,
    },
    /// A least-squares system was numerically rank deficient.
    RankDeficient {
        /// Estimated numerical rank.
        rank: usize,
        /// Required column rank.
        required: usize,
    },
    /// Cholesky detected input asymmetry outside the selected tolerance.
    NotSymmetric {
        /// Row containing the lower-triangular entry.
        row: usize,
        /// Column containing the lower-triangular entry.
        col: usize,
    },
    /// A Cholesky pivot failed the positive-definiteness test.
    NotPositiveDefinite {
        /// Zero-based pivot position.
        pivot: usize,
        /// Computed diagonal before its square root.
        value: f64,
    },
}

/// Result of a checked Arithyra operation.
pub type Result<T> = std::result::Result<T, Error>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionMismatch {
                operation,
                expected,
                actual,
            } => {
                write!(f, "{operation} requires shape {expected:?}, got {actual:?}")
            }
            Self::NotSquare { shape } => write!(f, "expected a square matrix, got {shape:?}"),
            Self::LengthMismatch { expected, actual } => {
                write!(f, "expected {expected} elements, got {actual}")
            }
            Self::IndexOutOfBounds { index, shape } => {
                write!(f, "index {index:?} is outside shape {shape:?}")
            }
            Self::SizeOverflow => f.write_str("array dimensions overflow usize"),
            Self::ResourceLimit { requested, limit } => {
                write!(
                    f,
                    "requested count {requested} exceeds the limit of {limit}"
                )
            }
            Self::AllocationFailed { elements } => {
                write!(f, "could not allocate storage for {elements} elements")
            }
            Self::NonFiniteInput {
                operand,
                index: Some(index),
            } => {
                write!(f, "{operand}[{index}] must be finite")
            }
            Self::NonFiniteInput {
                operand,
                index: None,
            } => write!(f, "{operand} must be finite"),
            Self::Overflow { operation } => write!(f, "floating-point overflow in {operation}"),
            Self::Underflow { operation } => write!(f, "floating-point underflow in {operation}"),
            Self::InvalidDomain { requirement } => f.write_str(requirement),
            Self::Singular {
                pivot,
                magnitude,
                scale,
            } => {
                write!(
                    f,
                    "singular at pivot {pivot} (magnitude {magnitude}, scale {scale})"
                )
            }
            Self::RankDeficient { rank, required } => {
                write!(f, "numerical rank {rank} is below required rank {required}")
            }
            Self::NotSymmetric { row, col } => {
                write!(f, "matrix is not symmetric at ({row}, {col})")
            }
            Self::NotPositiveDefinite { pivot, value } => {
                write!(
                    f,
                    "nonpositive or unresolved Cholesky pivot {pivot} ({value})"
                )
            }
        }
    }
}

impl std::error::Error for Error {}
