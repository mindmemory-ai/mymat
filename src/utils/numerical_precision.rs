/// Numerical precision utilities for consistent tolerance handling across MyMat
///
/// This module provides configurable precision control for all numerical comparisons,
/// eliminating hardcoded tolerance values and enabling unified precision management.
use crate::{MatError, MatResult};
use std::sync::OnceLock;

/// Global precision configuration
#[derive(Debug, Clone)]
pub struct PrecisionConfig {
    /// General tolerance for floating-point comparisons (default: 1e-12)
    pub general_tolerance: f64,

    /// Machine epsilon level tolerance for critical operations (default: 1e-15)
    pub machine_epsilon: f64,

    /// Tolerance for matrix decomposition operations (default: 1e-14)
    pub decomposition_tolerance: f64,

    /// Tolerance for iterative solver convergence (default: 1e-10)
    pub iterative_tolerance: f64,

    /// Tolerance for rank determination (default: 1e-10)
    pub rank_tolerance: f64,

    /// Tolerance for orthogonality checking (default: 1e-10)
    pub orthogonality_tolerance: f64,

    /// Tolerance for positive definiteness checking (default: 1e-12)
    pub positive_def_tolerance: f64,

    /// Tolerance for sparse matrix operations (default: 1e-14)
    pub sparse_tolerance: f64,

    /// Tolerance for linear algebra property verification (default: 1e-10)
    pub property_tolerance: f64,

    /// Solver-specific tolerances
    /// Tolerance for conjugate gradient solver convergence (default: 1e-10)
    pub cg_tolerance: f64,

    /// Regularization parameters
    /// Minimal regularization for numerical stability (default: 1e-14)
    pub minimal_regularization: f64,

    /// Aggressive regularization factor for extremely ill-conditioned matrices (default: 1e-1)
    pub aggressive_regularization_factor: f64,

    /// Moderate regularization factor for ill-conditioned matrices (default: 1e-3)
    pub moderate_regularization_factor: f64,

    /// Minimum regularization parameter (default: 1e-10)
    pub minimum_regularization: f64,

    /// Tolerance for iterative refinement convergence (default: 1e-12)
    pub iterative_refinement_tolerance: f64,

    /// Machine epsilon level tolerance for critical convergence checks (default: 1e-15)
    pub critical_convergence_tolerance: f64,

    /// Tolerance for SVD truncation in regularized solvers (default: 1e-6)
    pub svd_truncation_tolerance: f64,

    /// Conservative tolerance for rank-deficient operations (default: 1e-14)
    pub rank_deficient_tolerance: f64,

    /// Condition number thresholds for solver routing
    /// Threshold for detecting extremely ill-conditioned matrices (default: 1e8)
    pub extreme_condition_threshold: f64,

    /// Threshold for detecting moderately ill-conditioned matrices (default: 1e6)
    pub moderate_condition_threshold: f64,

    /// Threshold for well-conditioned matrices (default: 1e4)
    pub well_conditioned_threshold: f64,

    /// NumPy-style adaptive parameters
    /// Base machine epsilon for f64 (default: 2.22e-16)
    pub machine_eps: f64,

    /// Safety factor for numerical stability (default: 10.0)
    pub stability_safety_factor: f64,
}

impl Default for PrecisionConfig {
    fn default() -> Self {
        Self {
            general_tolerance: 1e-12,
            machine_epsilon: 1e-15,
            decomposition_tolerance: 1e-14,
            iterative_tolerance: 1e-10,
            rank_tolerance: 1e-10,
            orthogonality_tolerance: 1e-10,
            positive_def_tolerance: 1e-12,
            sparse_tolerance: 1e-14,
            property_tolerance: 1e-10,
            cg_tolerance: 1e-10,
            minimal_regularization: 1e-14,
            aggressive_regularization_factor: 1e-1,
            moderate_regularization_factor: 1e-3,
            minimum_regularization: 1e-10,
            iterative_refinement_tolerance: 1e-12,
            critical_convergence_tolerance: 1e-15,
            svd_truncation_tolerance: 1e-8,
            rank_deficient_tolerance: 1e-12,
            extreme_condition_threshold: 1e6,
            moderate_condition_threshold: 1e4,
            well_conditioned_threshold: 1e2,
            machine_eps: f64::EPSILON,
            stability_safety_factor: 10.0,
        }
    }
}

/// Global precision configuration instance
static PRECISION_CONFIG: OnceLock<PrecisionConfig> = OnceLock::new();

/// Initialize or update the global precision configuration
pub fn set_precision_config(config: PrecisionConfig) -> MatResult<()> {
    PRECISION_CONFIG
        .set(config)
        .map_err(|_| MatError::InvalidParameter {
            param: "precision_config".into(),
            reason: "PrecisionConfig already initialized. Call before any other mymat operations."
                .into(),
        })
}

/// Get the current precision configuration
pub fn get_precision_config() -> &'static PrecisionConfig {
    PRECISION_CONFIG.get_or_init(PrecisionConfig::default)
}

/// Check if two floating-point numbers are approximately equal
///
/// Uses the general tolerance from the global configuration
#[inline]
pub fn approx_eq(a: f64, b: f64) -> bool {
    (a - b).abs() < get_precision_config().general_tolerance
}

/// Check if two floating-point numbers are approximately equal with custom tolerance
#[inline]
pub fn approx_eq_with_tol(a: f64, b: f64, tolerance: f64) -> bool {
    (a - b).abs() < tolerance
}

/// Check if a floating-point number is approximately zero
///
/// Uses the general tolerance from the global configuration
#[inline]
pub fn is_zero(value: f64) -> bool {
    value.abs() < get_precision_config().general_tolerance
}

/// Check if a floating-point number is approximately zero with custom tolerance
#[inline]
pub fn is_zero_with_tol(value: f64, tolerance: f64) -> bool {
    value.abs() < tolerance
}

/// Check if a value is effectively zero for machine epsilon level operations
pub fn is_machine_zero(value: f64) -> bool {
    value.abs() < machine_epsilon()
}

/// Get general tolerance for floating-point comparisons
pub fn general_tolerance() -> f64 {
    get_precision_config().general_tolerance
}

/// Check if two values are equal at machine epsilon level
#[inline]
pub fn machine_eq(a: f64, b: f64) -> bool {
    (a - b).abs() < get_precision_config().machine_epsilon
}

/// Get tolerance for decomposition operations
#[inline]
pub fn decomposition_tolerance() -> f64 {
    get_precision_config().decomposition_tolerance
}

/// Get tolerance for iterative solver operations
#[inline]
pub fn iterative_tolerance() -> f64 {
    get_precision_config().iterative_tolerance
}

/// Get tolerance for rank determination
#[inline]
pub fn rank_tolerance() -> f64 {
    get_precision_config().rank_tolerance
}

/// Get tolerance for orthogonality checking
#[inline]
pub fn orthogonality_tolerance() -> f64 {
    get_precision_config().orthogonality_tolerance
}

/// Get tolerance for positive definiteness checking
#[inline]
pub fn positive_def_tolerance() -> f64 {
    get_precision_config().positive_def_tolerance
}

/// Get tolerance for sparse matrix operations
#[inline]
pub fn sparse_tolerance() -> f64 {
    get_precision_config().sparse_tolerance
}

/// Get tolerance for linear algebra property verification
#[inline]
pub fn property_tolerance() -> f64 {
    get_precision_config().property_tolerance
}

/// Get tolerance for conjugate gradient solver convergence
#[inline]
pub fn cg_tolerance() -> f64 {
    get_precision_config().cg_tolerance
}

/// Get minimal regularization parameter for numerical stability
#[inline]
pub fn minimal_regularization() -> f64 {
    get_precision_config().minimal_regularization
}

/// Get aggressive regularization factor for extremely ill-conditioned matrices
#[inline]
pub fn aggressive_regularization_factor() -> f64 {
    get_precision_config().aggressive_regularization_factor
}

/// Get moderate regularization factor for ill-conditioned matrices
#[inline]
pub fn moderate_regularization_factor() -> f64 {
    get_precision_config().moderate_regularization_factor
}

/// Get minimum regularization parameter
#[inline]
pub fn minimum_regularization() -> f64 {
    get_precision_config().minimum_regularization
}

/// Get tolerance for iterative refinement convergence
#[inline]
pub fn iterative_refinement_tolerance() -> f64 {
    get_precision_config().iterative_refinement_tolerance
}

/// Get machine epsilon level tolerance for critical convergence checks
#[inline]
pub fn critical_convergence_tolerance() -> f64 {
    get_precision_config().critical_convergence_tolerance
}

/// Get tolerance for SVD truncation in regularized solvers
#[inline]
pub fn svd_truncation_tolerance() -> f64 {
    get_precision_config().svd_truncation_tolerance
}

/// Get conservative tolerance for rank-deficient operations
#[inline]
pub fn rank_deficient_tolerance() -> f64 {
    get_precision_config().rank_deficient_tolerance
}

/// Get threshold for detecting extremely ill-conditioned matrices
#[inline]
pub fn extreme_condition_threshold() -> f64 {
    get_precision_config().extreme_condition_threshold
}

/// Get threshold for detecting moderately ill-conditioned matrices
#[inline]
pub fn moderate_condition_threshold() -> f64 {
    get_precision_config().moderate_condition_threshold
}

/// Get threshold for well-conditioned matrices
#[inline]
pub fn well_conditioned_threshold() -> f64 {
    get_precision_config().well_conditioned_threshold
}

//==============================================================================
// NumPy-Style Adaptive Algorithms
//==============================================================================

/// Get machine epsilon (NumPy-style)
#[inline]
pub fn machine_epsilon() -> f64 {
    get_precision_config().machine_eps
}

/// Compute NumPy-style adaptive rcond threshold
///
/// Following NumPy's strategy: rcond = machine_epsilon × max(m, n)
/// This provides dimension-aware numerical stability
#[inline]
pub fn numpy_rcond_threshold(matrix_rows: usize, matrix_cols: usize) -> f64 {
    let config = get_precision_config();
    config.machine_eps * (matrix_rows.max(matrix_cols) as f64)
}

/// Compute adaptive SVD truncation tolerance (NumPy-style)
///
/// Uses dimension-aware scaling for better numerical stability
/// tolerance = machine_epsilon × max(m, n) × safety_factor
#[inline]
pub fn adaptive_svd_tolerance(matrix_rows: usize, matrix_cols: usize) -> f64 {
    let config = get_precision_config();
    config.machine_eps * (matrix_rows.max(matrix_cols) as f64) * config.stability_safety_factor
}

/// Determine effective rank using NumPy-style threshold
///
/// A singular value is considered significant if:
/// sigma > max_sigma × numpy_rcond_threshold
pub fn numpy_effective_rank(singular_values: &[f64], matrix_shape: (usize, usize)) -> usize {
    if singular_values.is_empty() {
        return 0;
    }

    debug_assert!(
        singular_values.windows(2).all(|w| w[0] >= w[1]),
        "numpy_effective_rank: singular_values must be sorted descending"
    );

    let max_sigma = singular_values[0]; // Assuming sorted in descending order
    let threshold = numpy_rcond_threshold(matrix_shape.0, matrix_shape.1) * max_sigma;

    singular_values
        .iter()
        .take_while(|&&sigma| sigma > threshold)
        .count()
}

/// Check if matrix is near-singular using NumPy criteria
///
/// A matrix is considered near-singular if its condition number
/// approaches 1/machine_epsilon
pub fn is_near_singular_numpy_style(condition_number: f64) -> bool {
    let critical_threshold = 1.0 / machine_epsilon();
    condition_number > critical_threshold * 0.1 // 10% margin for safety
}

/// Compute condition-number-aware regularization parameter
///
/// Following NumPy's implicit regularization strategy
pub fn numpy_style_regularization_param(
    condition_number: f64,
    matrix_shape: (usize, usize),
) -> f64 {
    let base_rcond = numpy_rcond_threshold(matrix_shape.0, matrix_shape.1);

    if condition_number > 1e12 {
        // Extremely ill-conditioned: strong regularization
        base_rcond * condition_number.sqrt()
    } else if condition_number > 1e6 {
        // Moderately ill-conditioned: moderate regularization
        base_rcond * (condition_number / 1e6).sqrt()
    } else {
        // Well-conditioned: minimal regularization
        base_rcond
    }
}

/// Check if two values are approximately equal for decomposition operations
#[inline]
pub fn decomposition_eq(a: f64, b: f64) -> bool {
    (a - b).abs() < decomposition_tolerance()
}

/// Check if a value is zero for decomposition operations
#[inline]
pub fn is_decomposition_zero(value: f64) -> bool {
    value.abs() < decomposition_tolerance()
}

/// Check if two values are approximately equal for iterative operations
#[inline]
pub fn iterative_eq(a: f64, b: f64) -> bool {
    (a - b).abs() < iterative_tolerance()
}

/// Check if a value is zero for iterative operations
#[inline]
pub fn is_iterative_zero(value: f64) -> bool {
    value.abs() < iterative_tolerance()
}

/// Check if a value is zero for rank determination
#[inline]
pub fn is_rank_zero(value: f64) -> bool {
    value.abs() < rank_tolerance()
}

/// Check if a value is zero for orthogonality checking
#[inline]
pub fn is_orthogonal_zero(value: f64) -> bool {
    value.abs() < orthogonality_tolerance()
}

/// Check if a value is zero for sparse matrix operations
#[inline]
pub fn is_sparse_zero(value: f64) -> bool {
    value.abs() < sparse_tolerance()
}

/// Check if two values are approximately equal for property verification
#[inline]
pub fn property_eq(a: f64, b: f64) -> bool {
    (a - b).abs() < property_tolerance()
}

/// Check if a value is zero for property verification
#[inline]
pub fn is_property_zero(value: f64) -> bool {
    value.abs() < property_tolerance()
}

/// Relative tolerance comparison for better scaling with magnitude
///
/// Returns true if |a - b| <= max(rtol * max(|a|, |b|), atol)
#[inline]
pub fn relative_eq(a: f64, b: f64, rtol: f64, atol: f64) -> bool {
    let diff = (a - b).abs();
    let scale = rtol * a.abs().max(b.abs());
    diff <= scale.max(atol)
}

/// Relative tolerance comparison using general tolerance settings
#[inline]
pub fn relative_approx_eq(a: f64, b: f64) -> bool {
    let config = get_precision_config();
    relative_eq(a, b, config.general_tolerance, config.machine_epsilon)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_basic_comparisons() {
        assert!(approx_eq(1.0, 1.0 + 1e-13));
        assert!(!approx_eq(1.0, 1.0 + 1e-11));

        assert!(is_zero(1e-13));
        assert!(!is_zero(1e-11));

        assert!(is_machine_zero(1e-16));
        assert!(!is_machine_zero(1e-14));
    }

    #[test]
    fn test_specialized_tolerances() {
        assert!(is_decomposition_zero(1e-15));
        assert!(!is_decomposition_zero(1e-13));

        assert!(is_iterative_zero(1e-11));
        assert!(!is_iterative_zero(1e-9));

        assert!(is_rank_zero(1e-11));
        assert!(!is_rank_zero(1e-9));
    }

    #[test]
    fn test_relative_comparisons() {
        // Large numbers should use relative tolerance
        assert!(relative_approx_eq(1e6, 1e6 + 1e-18));
        assert!(!relative_approx_eq(1e6, 1e6 + 1e-3));

        // Small numbers should use absolute tolerance (machine epsilon level)
        assert!(relative_approx_eq(1e-16, 2e-16));
    }

    #[test]
    fn test_custom_config() {
        // Test custom tolerance directly since OnceLock only allows one set
        let diff_small = (1.0f64 - (1.0f64 + 5e-13)).abs();
        let diff_large = (1.0f64 - (1.0f64 + 2e-11)).abs();

        let config = PrecisionConfig::default();
        assert!(diff_small < config.general_tolerance);
        assert!(diff_large > config.general_tolerance);
    }
}
