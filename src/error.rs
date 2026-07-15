//! Unified error type for mymat operations.
use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum MatError {
    SingularMatrix {
        details: String,
    },
    NotSquare {
        rows: usize,
        cols: usize,
    },
    DimensionMismatch {
        expected: String,
        got: String,
    },
    NotPositiveDefinite {
        details: String,
    },
    ConvergenceFailure {
        iterations: usize,
        residual: Option<f64>,
    },
    NumericalBreakdown {
        location: String,
    },
    NotSymmetric {
        details: String,
    },
    NotImplemented {
        feature: String,
    },
    InvalidParameter {
        param: String,
        reason: String,
    },
}

impl fmt::Display for MatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MatError::SingularMatrix { details } => write!(f, "Matrix is singular: {}", details),
            MatError::NotSquare { rows, cols } => {
                write!(f, "Matrix must be square, got {}x{}", rows, cols)
            }
            MatError::DimensionMismatch { expected, got } => {
                write!(f, "Dimension mismatch: expected {}, got {}", expected, got)
            }
            MatError::NotPositiveDefinite { details } => {
                write!(f, "Matrix is not positive definite: {}", details)
            }
            MatError::ConvergenceFailure {
                iterations,
                residual,
            } => match residual {
                Some(r) => write!(
                    f,
                    "Convergence failure after {} iterations, residual={:.2e}",
                    iterations, r
                ),
                None => write!(f, "Convergence failure after {} iterations", iterations),
            },
            MatError::NumericalBreakdown { location } => {
                write!(f, "Numerical breakdown at {}", location)
            }
            MatError::NotSymmetric { details } => write!(f, "Matrix is not symmetric: {}", details),
            MatError::NotImplemented { feature } => write!(f, "Not implemented: {}", feature),
            MatError::InvalidParameter { param, reason } => {
                write!(f, "Invalid parameter '{}': {}", param, reason)
            }
        }
    }
}

impl std::error::Error for MatError {}

impl From<std::io::Error> for MatError {
    fn from(e: std::io::Error) -> Self {
        MatError::InvalidParameter {
            param: "io".into(),
            reason: e.to_string(),
        }
    }
}

pub type MatResult<T> = Result<T, MatError>;

// Bridge from solver error types — enables ? operator in mixed code
impl From<crate::solvers::interfaces::SolverError> for MatError {
    fn from(e: crate::solvers::interfaces::SolverError) -> Self {
        match e {
            crate::solvers::interfaces::SolverError::SingularMatrix => MatError::SingularMatrix {
                details: "solver reports singular matrix".into(),
            },
            crate::solvers::interfaces::SolverError::IncompatibleDimensions { message } => {
                MatError::DimensionMismatch {
                    expected: "compatible".into(),
                    got: message,
                }
            }
            crate::solvers::interfaces::SolverError::ConvergenceFailed { iterations } => {
                MatError::ConvergenceFailure {
                    iterations,
                    residual: None,
                }
            }
            crate::solvers::interfaces::SolverError::NumericalInstability { reason } => {
                MatError::NumericalBreakdown { location: reason }
            }
            crate::solvers::interfaces::SolverError::NotApplicable => MatError::NotImplemented {
                feature: "solver not applicable".into(),
            },
            crate::solvers::interfaces::SolverError::InvalidParameter { parameter, value } => {
                MatError::InvalidParameter {
                    param: parameter,
                    reason: value,
                }
            }
            crate::solvers::interfaces::SolverError::AnalysisFailed { source } => {
                MatError::InvalidParameter {
                    param: "analysis".into(),
                    reason: format!("{}", source),
                }
            }
            crate::solvers::interfaces::SolverError::Internal { message } => {
                MatError::InvalidParameter {
                    param: "internal".into(),
                    reason: message,
                }
            }
            crate::solvers::interfaces::SolverError::DimensionMismatch { expected, got } => {
                MatError::DimensionMismatch {
                    expected: expected.to_string(),
                    got: got.to_string(),
                }
            }
            crate::solvers::interfaces::SolverError::MatrixNotSquare { rows, cols } => {
                MatError::NotSquare { rows, cols }
            }
        }
    }
}
