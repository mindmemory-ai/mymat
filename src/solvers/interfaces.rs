//! Core interfaces for the MyMat solver system

use crate::{Matrix, Scalar, Vector};
use std::time::{Duration, SystemTime};

use std::fmt;

/// Universal linear system solver interface
pub trait LinearSystemSolver<T: Scalar>: Send + Sync {
    /// Solve linear system Ax = b
    fn solve(&self, a: &Matrix<T>, b: &Vector<T>) -> Result<SolverResult<T>, SolverError>;

    /// Get solver information
    fn info(&self) -> SolverInfo;

    /// Estimate computational complexity for given matrix size
    fn complexity_estimate(&self, matrix_size: (usize, usize)) -> ComplexityEstimate;

    /// Check if solver is applicable to given matrix analysis
    fn is_applicable(&self, analysis: &MatrixAnalysis) -> bool;

    /// Estimate memory requirements in bytes
    fn memory_requirement(&self, matrix_size: (usize, usize)) -> usize;

    /// Check if solver can solve given matrix analysis
    fn can_solve(&self, matrix_analysis: &MatrixAnalysis) -> bool;

    /// Get solver type
    fn solver_type(&self) -> SolverType;

    /// Get expected complexity for given matrix analysis
    fn expected_complexity(&self, matrix_analysis: &MatrixAnalysis) -> f64;

    /// Pre-warm solver if needed (optional)
    fn warmup(&mut self, _a: &Matrix<T>) -> Result<(), SolverError> {
        Ok(()) // Default implementation does nothing
    }
}

/// Result of solving a linear system
#[derive(Debug, Clone)]
pub struct SolverResult<T: Scalar = f64> {
    /// The computed solution vector
    pub solution: Vector<T>,

    /// Diagnostic information about the solution
    pub diagnostics: SolutionDiagnostics,

    /// Performance metrics
    pub performance_metrics: PerformanceMetrics,

    /// Type of solver used
    pub solver_type: SolverType,
}

/// Comprehensive diagnostic information about solver execution
#[derive(Debug, Clone, Default)]
pub struct SolutionDiagnostics {
    /// Residual norm ||Ax - b||
    pub residual_norm: f64,

    /// Relative error estimate (if reference available)
    pub relative_error_estimate: Option<f64>,

    /// Condition number used in computation
    pub condition_number_used: Option<f64>,

    /// Effective rank of matrix
    pub effective_rank: Option<usize>,

    /// Whether regularization was applied
    pub regularization_applied: bool,

    /// Regularization parameter used
    pub regularization_parameter: Option<f64>,

    /// Number of iterations (for iterative methods)
    pub iterations: Option<usize>,

    /// Convergence status
    pub convergence_status: ConvergenceStatus,

    /// Numerical stability warnings
    pub stability_warnings: Vec<StabilityWarning>,

    /// Additional fields for compatibility
    pub iterations_performed: Option<usize>,
    pub condition_number_estimate: Option<f64>,
    pub pivot_growth_factor: Option<f64>,
    pub backward_error: Option<f64>,
    pub forward_error_estimate: Option<f64>,
    pub relative_error: Option<f64>,
}

/// Performance and timing metrics for solver execution
#[derive(Debug, Clone, Default)]
pub struct PerformanceMetrics {
    /// Total computation time
    pub total_time: Duration,

    /// Matrix analysis time
    pub analysis_time: Duration,

    /// Decomposition time (if applicable)
    pub decomposition_time: Option<Duration>,

    /// Solve time
    pub solve_time: Duration,

    /// Peak memory usage in bytes
    pub peak_memory_usage: usize,

    /// Estimated floating point operations
    pub flops_estimate: u64,
}

/// Types of linear system solvers
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SolverType {
    Direct(DirectSolverType),
    Iterative(IterativeSolverType),
    Specialized(SpecializedSolverType),
}

impl fmt::Display for SolverType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SolverType::Direct(d) => write!(f, "Direct({})", d),
            SolverType::Iterative(i) => write!(f, "Iterative({})", i),
            SolverType::Specialized(s) => write!(f, "Specialized({})", s),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DirectSolverType {
    LU,
    QR,
    SVD,
    Cholesky,
}

impl fmt::Display for DirectSolverType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DirectSolverType::LU => write!(f, "LU"),
            DirectSolverType::QR => write!(f, "QR"),
            DirectSolverType::SVD => write!(f, "SVD"),
            DirectSolverType::Cholesky => write!(f, "Cholesky"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IterativeSolverType {
    GMRES,
    BiCGSTAB,
    CG,
    Richardson,
}

impl fmt::Display for IterativeSolverType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IterativeSolverType::GMRES => write!(f, "GMRES"),
            IterativeSolverType::BiCGSTAB => write!(f, "BiCGSTAB"),
            IterativeSolverType::CG => write!(f, "CG"),
            IterativeSolverType::Richardson => write!(f, "Richardson"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpecializedSolverType {
    IllConditioned,
    RankDeficient,
    LargeScale,
    Underdetermined,
    Overdetermined,
    Emergency,
}

impl fmt::Display for SpecializedSolverType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SpecializedSolverType::IllConditioned => write!(f, "IllConditioned"),
            SpecializedSolverType::RankDeficient => write!(f, "RankDeficient"),
            SpecializedSolverType::LargeScale => write!(f, "LargeScale"),
            SpecializedSolverType::Underdetermined => write!(f, "Underdetermined"),
            SpecializedSolverType::Overdetermined => write!(f, "Overdetermined"),
            SpecializedSolverType::Emergency => write!(f, "Emergency"),
        }
    }
}

/// Convergence status for iterative methods
#[derive(Debug, Clone, PartialEq, Eq)]
#[derive(Default)]
pub enum ConvergenceStatus {
    Converged,
    MaxIterationsReached,
    Stagnated,
    SlowConvergence,
    Failed,
    Diverged,
    #[default]
    NotApplicable, // For direct methods
}


/// Numerical stability warnings
#[derive(Debug, Clone)]
pub enum StabilityWarning {
    LargeConditionNumber(f64),
    NearSingular,
    IllConditioned,
    LossOfPrecision,
    RegularizationApplied(f64),
    IterativeStagnation,
}

/// Solver information
#[derive(Debug, Clone)]
pub struct SolverInfo {
    /// Solver name
    pub name: String,

    /// Description
    pub description: String,

    /// Applicable matrix types
    pub applicable_matrix_types: Vec<MatrixStructure>,

    /// Whether this is an iterative method
    pub is_iterative: bool,

    /// Whether solver supports in-place operations
    pub supports_inplace: bool,

    /// Memory complexity class
    pub memory_complexity: ComplexityType,

    /// Time complexity class
    pub time_complexity: ComplexityType,

    /// Numerical stability rating
    pub numerical_stability: StabilityRating,

    /// Whether supports symmetric matrices
    pub supports_symmetric: bool,

    /// Whether supports positive definite matrices
    pub supports_positive_definite: bool,

    /// Whether supports general matrices
    pub supports_general: bool,
}

/// Complexity type classification
#[derive(Debug, Clone)]
pub enum ComplexityType {
    Constant,         // O(1)
    Linear(usize),    // O(n)
    Quadratic(usize), // O(n²)
    Cubic(usize),     // O(n³)
    LogLinear(usize), // O(n log n)
    Custom(String),   // Custom complexity description
}

/// Complexity estimate for specific matrix size
#[derive(Debug, Clone)]
pub struct ComplexityEstimate {
    pub time_complexity: String,
    pub space_complexity: String,
    pub scalability_rating: u8,   // 1-5 scale
    pub parallel_efficiency: f64, // 0-1 scale
}

/// Memory requirement information for solver
#[derive(Debug, Clone)]
pub struct MemoryRequirement {
    /// Peak memory usage in bytes
    pub peak_usage_bytes: usize,
    /// Working set memory in bytes
    pub working_set_bytes: usize,
    /// Description of allocation pattern
    pub allocation_pattern: String,
    /// Whether algorithm can operate in-place
    pub can_use_in_place: bool,
}

/// Numerical stability rating
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum StabilityRating {
    Excellent, // Backward stable
    Good,      // Usually stable
    Fair,      // Conditionally stable
    Poor,      // May be unstable
    Critical,  // Often unstable
}

/// Matrix analysis interface
pub trait MatrixAnalyzer: Send + Sync {
    /// Quick condition number estimate
    fn condition_number_estimate(&self, a: &Matrix) -> Result<f64, AnalysisError>;

    /// Detect matrix structure properties
    fn detect_structure(&self, a: &Matrix) -> Result<MatrixStructure, AnalysisError>;

    /// Assess numerical stability
    fn stability_assessment(&self, a: &Matrix) -> StabilityLevel;

    /// Generate comprehensive analysis
    fn analyze(&self, a: &Matrix) -> Result<MatrixAnalysis, AnalysisError>;
}

/// Comprehensive matrix analysis result
#[derive(Debug, Clone)]
pub struct MatrixAnalysis {
    /// Basic matrix properties
    pub basic_properties: BasicMatrixProperties,

    /// Structural properties
    pub structural_properties: StructuralProperties,

    /// Numerical properties
    pub numerical_properties: NumericalProperties,

    /// Analysis timestamp
    pub analysis_timestamp: SystemTime,
}

/// Basic matrix properties
#[derive(Debug, Clone)]
pub struct BasicMatrixProperties {
    pub rows: usize,
    pub cols: usize,
    pub is_square: bool,
    pub nnz: usize,              // Number of non-zero elements
    pub sparsity_ratio: f64,     // Ratio of non-zero elements to total elements
    pub nonzero_elements: usize, // Alias for nnz
    pub max_element_magnitude: f64,
    pub element_magnitude_spread: f64,
}

/// Structural matrix properties
#[derive(Debug, Clone)]
pub struct StructuralProperties {
    pub matrix_type: MatrixStructure,
    pub is_symmetric: bool,
    pub is_positive_definite: bool,
    pub is_diagonal: bool,
    pub is_triangular: bool,
    pub sparsity_ratio: f64,
    pub bandwidth: Option<usize>,
}

/// Numerical matrix properties
#[derive(Debug, Clone)]
pub struct NumericalProperties {
    pub condition_number: f64,
    pub rank: usize,
    pub determinant: Option<f64>,
    pub trace: f64,
    pub norm_1: f64,
    pub norm_2: f64,
    pub norm_inf: f64,
    pub norm_fro: f64,
    pub min_eigenvalue_estimate: Option<f64>,
    pub max_eigenvalue_estimate: Option<f64>,
}

/// Basic matrix information (legacy compatibility)
#[derive(Debug, Clone)]
pub struct BasicMatrixInfo {
    pub rows: usize,
    pub cols: usize,
    pub is_square: bool,
    pub is_symmetric: Option<bool>,
    pub is_positive_definite: Option<bool>,
    pub sparsity: Option<f64>, // Sparsity ratio [0,1]
    pub bandwidth: Option<usize>,
}

/// Condition number information
#[derive(Debug, Clone)]
pub struct ConditionInfo {
    /// Estimated condition number
    pub estimated_condition_number: f64,

    /// Exact condition number (if computed)
    pub exact_condition_number: Option<f64>,

    /// Confidence interval for estimate
    pub confidence_interval: Option<(f64, f64)>,

    /// Norm type used
    pub norm_type: NormType,
}

/// Norm types for condition number computation
#[derive(Debug, Clone, PartialEq)]
pub enum NormType {
    One,       // 1-norm
    Two,       // 2-norm (spectral)
    Frobenius, // Frobenius norm
    Infinity,  // ∞-norm
}

/// Matrix structure classification
#[derive(Debug, Clone, PartialEq)]
pub enum MatrixStructure {
    Dense,
    Sparse { sparsity: f64 },
    Banded { bandwidth: usize },
    Symmetric,
    PositiveDefinite,
    IllConditioned { severity: IllConditioningSeverity },
    RankDeficient { estimated_rank: usize },
    NearSingular { min_singular_value: f64 },
    Composite(Vec<MatrixStructure>), // Multiple properties
    LowerTriangular,
    UpperTriangular,
    Diagonal,
}

/// Ill-conditioning severity levels
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum IllConditioningSeverity {
    Mild,         // 1e6 <= cond < 1e9
    Moderate,     // 1e9 <= cond < 1e12
    Severe,       // 1e12 <= cond < 1e15
    Extreme,      // 1e15 <= cond < 1e18
    Catastrophic, // cond >= 1e18
}

/// Stability levels for numerical computation
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum StabilityLevel {
    Excellent,    // cond < 1e3
    Good,         // 1e3 <= cond < 1e6
    Moderate,     // 1e6 <= cond < 1e9
    Poor,         // 1e9 <= cond < 1e12
    Critical,     // 1e12 <= cond < 1e15
    Catastrophic, // cond >= 1e15
}

/// Solver preferences for algorithm selection
#[derive(Debug, Clone)]
pub struct SolverPreferences {
    /// Primary optimization priority
    pub priority: Priority,

    /// Maximum iterations for iterative methods
    pub max_iterations: Option<usize>,

    /// Numerical tolerance
    pub tolerance: Option<f64>,

    /// Memory limit in bytes
    pub memory_limit: Option<usize>,

    /// Time limit for computation
    pub time_limit: Option<Duration>,

    /// Allow regularization techniques
    pub allow_regularization: bool,

    /// Require high numerical accuracy
    pub require_high_accuracy: bool,

    /// Preferred solver types (if any)
    pub preferred_solver_types: Vec<SolverType>,

    /// Excluded solver types
    pub excluded_solver_types: Vec<SolverType>,
}

impl Default for SolverPreferences {
    fn default() -> Self {
        Self {
            priority: Priority::Balanced,
            max_iterations: None,
            tolerance: None,
            memory_limit: None,
            time_limit: None,
            allow_regularization: true,
            require_high_accuracy: false,
            preferred_solver_types: Vec::new(),
            excluded_solver_types: Vec::new(),
        }
    }
}

/// Optimization priorities
#[derive(Debug, Clone, PartialEq)]
pub enum Priority {
    Speed,     // Prioritize computation speed
    Accuracy,  // Prioritize numerical precision
    Memory,    // Prioritize memory efficiency
    Stability, // Prioritize numerical stability
    Balanced,  // Balance all factors
}

/// Error types for solver operations
#[derive(Debug)]
pub enum SolverError {
    SingularMatrix,
    IncompatibleDimensions { message: String },
    ConvergenceFailed { iterations: usize },
    NumericalInstability { reason: String },
    NotApplicable,
    InvalidParameter { parameter: String, value: String },
    AnalysisFailed { source: AnalysisError },
    Internal { message: String },
    DimensionMismatch { expected: usize, got: usize },
    MatrixNotSquare { rows: usize, cols: usize },
}

impl fmt::Display for SolverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SolverError::SingularMatrix => write!(f, "Matrix is singular or near-singular"),
            SolverError::IncompatibleDimensions { message } => {
                write!(f, "Matrix dimensions incompatible: {}", message)
            }
            SolverError::ConvergenceFailed { iterations } => {
                write!(f, "Convergence failed after {} iterations", iterations)
            }
            SolverError::NumericalInstability { reason } => {
                write!(f, "Numerical instability detected: {}", reason)
            }
            SolverError::NotApplicable => write!(f, "Solver not applicable to this matrix type"),
            SolverError::DimensionMismatch { expected, got } => write!(
                f,
                "Matrix dimension mismatch: expected {}, got {}",
                expected, got
            ),
            SolverError::MatrixNotSquare { rows, cols } => {
                write!(f, "Matrix is not square: {}x{}", rows, cols)
            }
            SolverError::InvalidParameter { parameter, value } => {
                write!(f, "Invalid parameter: {} = {}", parameter, value)
            }
            SolverError::AnalysisFailed { source } => write!(f, "Analysis failed: {}", source),
            SolverError::Internal { message } => write!(f, "Internal solver error: {}", message),
        }
    }
}

impl std::error::Error for SolverError {}

// Bridge from backend error type
impl From<crate::MatError> for SolverError {
    fn from(e: crate::MatError) -> Self {
        match e {
            crate::MatError::SingularMatrix { details } => SolverError::NumericalInstability {
                reason: format!("singular: {}", details),
            },
            crate::MatError::NotSquare { rows, cols } => {
                SolverError::MatrixNotSquare { rows, cols }
            }
            crate::MatError::DimensionMismatch { expected, got } => {
                SolverError::IncompatibleDimensions {
                    message: format!("expected {}, got {}", expected, got),
                }
            }
            crate::MatError::NotPositiveDefinite { details } => SolverError::NumericalInstability {
                reason: format!("not SPD: {}", details),
            },
            crate::MatError::ConvergenceFailure { iterations, .. } => {
                SolverError::ConvergenceFailed { iterations }
            }
            crate::MatError::NumericalBreakdown { location } => {
                SolverError::NumericalInstability { reason: location }
            }
            crate::MatError::NotSymmetric { .. } => SolverError::NotApplicable,
            crate::MatError::NotImplemented { feature } => SolverError::Internal {
                message: format!("not implemented: {}", feature),
            },
            crate::MatError::InvalidParameter { param, reason } => SolverError::InvalidParameter {
                parameter: param,
                value: reason,
            },
        }
    }
}

/// Error types for matrix analysis
#[derive(Debug)]
pub enum AnalysisError {
    DimensionError { message: String },
    NumericalFailure { reason: String },
    InsufficientData,
    Timeout { seconds: u64 },
}

impl fmt::Display for AnalysisError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AnalysisError::DimensionError { message } => {
                write!(f, "Matrix dimension error: {}", message)
            }
            AnalysisError::NumericalFailure { reason } => {
                write!(f, "Numerical computation failed: {}", reason)
            }
            AnalysisError::InsufficientData => write!(f, "Insufficient data for analysis"),
            AnalysisError::Timeout { seconds } => {
                write!(f, "Analysis timeout after {} seconds", seconds)
            }
        }
    }
}

impl std::error::Error for AnalysisError {}

/// Solver recommendation with confidence and rationale
#[derive(Debug, Clone)]
pub struct SolverRecommendation {
    /// Recommended solver choice
    pub choice: SolverChoice,
    /// Confidence level (0.0 to 1.0)
    pub confidence: f64,

    /// Human-readable explanation
    pub explanation: String,

    /// Performance estimate
    pub performance_estimate: PerformanceEstimate,

    /// Alternative solvers (fallbacks)
    pub alternatives: Vec<SolverChoice>,
}

/// Specific solver choice
#[derive(Debug, Clone, PartialEq)]
pub enum SolverChoice {
    DirectLU,
    DirectQR,
    DirectSVD,
    DirectCholesky,
    IterativeCG,
    IterativeGMRES,
    IterativeBiCGStab,
}

impl SolverChoice {
    pub fn to_solver_type(&self) -> SolverType {
        match self {
            SolverChoice::DirectLU => SolverType::Direct(DirectSolverType::LU),
            SolverChoice::DirectQR => SolverType::Direct(DirectSolverType::QR),
            SolverChoice::DirectSVD => SolverType::Direct(DirectSolverType::SVD),
            SolverChoice::DirectCholesky => SolverType::Direct(DirectSolverType::Cholesky),
            SolverChoice::IterativeCG => SolverType::Iterative(IterativeSolverType::CG),
            SolverChoice::IterativeGMRES => SolverType::Iterative(IterativeSolverType::GMRES),
            SolverChoice::IterativeBiCGStab => SolverType::Iterative(IterativeSolverType::BiCGSTAB),
        }
    }

    pub fn from_solver_type(solver_type: SolverType) -> Self {
        match solver_type {
            SolverType::Direct(DirectSolverType::LU) => SolverChoice::DirectLU,
            SolverType::Direct(DirectSolverType::QR) => SolverChoice::DirectQR,
            SolverType::Direct(DirectSolverType::SVD) => SolverChoice::DirectSVD,
            SolverType::Direct(DirectSolverType::Cholesky) => SolverChoice::DirectCholesky,
            SolverType::Iterative(IterativeSolverType::CG) => SolverChoice::IterativeCG,
            SolverType::Iterative(IterativeSolverType::GMRES) => SolverChoice::IterativeGMRES,
            SolverType::Iterative(IterativeSolverType::BiCGSTAB) => SolverChoice::IterativeBiCGStab,
            _ => SolverChoice::DirectQR, // Default fallback
        }
    }
}

/// Performance estimate for solver choice
#[derive(Debug, Clone)]
pub struct PerformanceEstimate {
    /// Estimated execution time
    pub time_estimate: Duration,

    /// Estimated memory usage in bytes  
    pub memory_estimate: usize,

    /// Numerical stability rating
    pub stability_rating: StabilityRating,

    /// Computational complexity
    pub complexity: ComplexityEstimate,
}

/// Strategy for selecting the optimal solver for a given matrix
pub trait SelectionStrategy: Send + Sync {
    /// Select the best solver based on matrix analysis and user preferences
    fn select_solver(
        &self,
        analysis: &MatrixAnalysis,
        preferences: &SolverPreferences,
    ) -> Result<SolverChoice, SolverError>;
}
