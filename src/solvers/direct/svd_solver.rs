//! SVD-based direct solver for general linear systems

use crate::backends::cpu_single::decomposition_ops::DecompositionOpsImpl;
use crate::solvers::common;
use crate::solvers::interfaces::{
    ComplexityEstimate, ComplexityType, ConvergenceStatus, DirectSolverType, LinearSystemSolver,
    MatrixAnalysis, MatrixStructure, PerformanceMetrics, SolutionDiagnostics, SolverError,
    SolverInfo, SolverResult, SolverType, StabilityRating, StabilityWarning,
};
use crate::utils::numerical_precision::*;
use crate::DecompositionOps;
use crate::Matrix;
use crate::Scalar;
use crate::Vector;

use std::marker::PhantomData;
use std::time::Duration;

/// SVD-based direct solver
/// Handles general linear systems including rank-deficient and ill-conditioned matrices
pub struct SVDDirectSolver<T: Scalar = f64> {
    /// Tolerance for singular value truncation
    svd_tolerance: Option<f64>,
    /// Whether to use adaptive tolerance based on matrix dimensions
    adaptive_tolerance: bool,
    _phantom: PhantomData<T>,
    /// Backend for SVD decomposition
    backend: DecompositionOpsImpl,
}

impl<T: Scalar> SVDDirectSolver<T> {
    pub fn new() -> Self {
        Self {
            svd_tolerance: None,
            adaptive_tolerance: true,
            _phantom: PhantomData,
            backend: DecompositionOpsImpl,
        }
    }

    pub fn with_tolerance(mut self, tolerance: f64) -> Self {
        self.svd_tolerance = Some(tolerance);
        self.adaptive_tolerance = false;
        self
    }

    pub fn with_adaptive_tolerance(mut self, adaptive: bool) -> Self {
        self.adaptive_tolerance = adaptive;
        self
    }

    // Adaptive SVD tolerance based on NumPy-style approach
    fn get_svd_tolerance(&self, matrix: &Matrix) -> f64 {
        if let Some(tolerance) = self.svd_tolerance {
            return tolerance;
        }

        if self.adaptive_tolerance {
            // NumPy-style: machine_epsilon * max(m, n)
            let max_dim = matrix.rows.max(matrix.cols) as f64;
            machine_epsilon() * max_dim
        } else {
            rank_tolerance()
        }
    }

    // Estimate effective rank from singular values (SVD-specific, not in common)
    fn estimate_effective_rank(&self, sigma: &Matrix, tolerance: f64) -> usize {
        (0..sigma.rows)
            .filter(|&i| sigma.get(i, i) > tolerance)
            .count()
    }
}

impl<T: Scalar> Default for SVDDirectSolver<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Scalar + Send + Sync> LinearSystemSolver<T> for SVDDirectSolver<T> {
    fn solve(&self, a: &Matrix<T>, b: &Vector<T>) -> Result<SolverResult<T>, SolverError> {
        // Convert inputs to f64 for internal computation
        let a_f64 = Matrix::<f64> {
            rows: a.rows,
            cols: a.cols,
            data: a.data.iter().map(|&x| x.to_f64()).collect(),
        };
        let b_f64 = Vector::<f64> {
            len: b.len,
            data: b.data.iter().map(|&x| x.to_f64()).collect(),
        };
        let a = &a_f64;
        let b = &b_f64;

        let start_time = std::time::Instant::now();

        // Input validation
        if a.rows != b.len() {
            return Err(SolverError::DimensionMismatch {
                expected: a.rows,
                got: b.len(),
            });
        }

        if a.rows == 0 || a.cols == 0 {
            return Ok(SolverResult {
                solution: Vector::new(a.cols),
                solver_type: SolverType::Direct(DirectSolverType::SVD),
                diagnostics: SolutionDiagnostics::default(),
                performance_metrics: PerformanceMetrics {
                    total_time: start_time.elapsed(),
                    analysis_time: Duration::from_nanos(0),
                    decomposition_time: None,
                    solve_time: start_time.elapsed(),
                    peak_memory_usage: 0,
                    flops_estimate: 0,
                },
            });
        }

        let tolerance = self.get_svd_tolerance(a);

        // Perform SVD decomposition via backend (one-sided Jacobi)
        // Returns (U: m×r, Sigma: r×r diagonal, V: n×r)
        let (u, sigma, v) = self.backend.svd(a);
        let rank = sigma.rows;

        // Solve x = V * Sigma^+ * U^T * b  (pseudoinverse without forming A^+)
        let mut ut_b = vec![0.0; rank];
        for i in 0..rank {
            for j in 0..u.rows {
                ut_b[i] += u.get(j, i) * b.get(j);
            }
        }
        let mut sigma_inv_ut_b = vec![0.0; rank];
        for i in 0..rank {
            let sv = sigma.get(i, i);
            if sv > tolerance {
                sigma_inv_ut_b[i] = ut_b[i] / sv;
            }
        }
        let mut x = vec![0.0; a.cols];
        for i in 0..v.rows {
            for k in 0..rank {
                x[i] += v.get(i, k) * sigma_inv_ut_b[k];
            }
        }
        let solution = Vector::from_iter(x);

        // Calculate residual and its norm
        let residual = common::compute_residual(a, &solution, b);
        let residual_norm = common::vector_l2_norm(&residual);

        // Estimate condition number from singular values (sigma is diagonal, sorted desc)
        let condition_estimate = if rank > 0 {
            let max_sv = sigma.get(0, 0);
            let min_sv = sigma.get(rank - 1, rank - 1);
            if min_sv > tolerance {
                max_sv / min_sv
            } else {
                f64::INFINITY
            }
        } else {
            f64::INFINITY
        };

        // Effective rank: count singular values above tolerance (sigma is diagonal)
        let effective_rank = self.estimate_effective_rank(&sigma, tolerance);

        // Determine convergence status
        let convergence_status = if residual_norm < tolerance * 100.0 {
            ConvergenceStatus::Converged
        } else if residual_norm < tolerance * 10000.0 {
            ConvergenceStatus::SlowConvergence
        } else {
            ConvergenceStatus::Failed
        };

        // Compute performance metrics
        let m = a.rows as u64;
        let n = a.cols as u64;
        let min_dim = m.min(n);
        let flops_estimate = 4 * m * n * min_dim + 8 * min_dim * min_dim * min_dim; // Approximate SVD cost

        let solve_time = start_time.elapsed();

        Ok(SolverResult {
            solution: Vector::from_vec(solution.data.iter().map(|&x| T::from_f64(x)).collect()),
            solver_type: SolverType::Direct(DirectSolverType::SVD),
            diagnostics: SolutionDiagnostics {
                residual_norm,
                relative_error_estimate: None,
                condition_number_used: Some(condition_estimate),
                effective_rank: Some(effective_rank),
                regularization_applied: false,
                regularization_parameter: None,
                iterations: Some(1),
                convergence_status,
                stability_warnings: {
                    let mut warnings = Vec::new();
                    if condition_estimate > 1e12 {
                        warnings.push(StabilityWarning::LargeConditionNumber(condition_estimate));
                    }
                    if effective_rank < a.rows.min(a.cols) {
                        warnings.push(StabilityWarning::NearSingular);
                    }
                    warnings
                },
                iterations_performed: Some(1),
                condition_number_estimate: Some(condition_estimate),
                pivot_growth_factor: None,
                backward_error: Some(
                    residual_norm / (common::vector_l2_norm(b) + machine_epsilon()),
                ),
                forward_error_estimate: None,
                relative_error: None,
            },
            performance_metrics: PerformanceMetrics {
                total_time: start_time.elapsed(),
                analysis_time: Duration::from_nanos(0),
                decomposition_time: Some(solve_time),
                solve_time,
                peak_memory_usage: (m * n * 8 + min_dim * 8) as usize,
                flops_estimate,
            },
        })
    }

    fn can_solve(&self, matrix_analysis: &MatrixAnalysis) -> bool {
        // SVD can handle any matrix (including rank-deficient and rectangular)
        matrix_analysis.structural_properties.matrix_type == MatrixStructure::Dense
    }

    fn solver_type(&self) -> SolverType {
        SolverType::Direct(DirectSolverType::SVD)
    }

    fn expected_complexity(&self, matrix_analysis: &MatrixAnalysis) -> f64 {
        let m = matrix_analysis.basic_properties.rows as f64;
        let n = matrix_analysis.basic_properties.cols as f64;
        let min_dim = m.min(n);
        let max_dim = m.max(n);
        4.0 * min_dim * min_dim * max_dim // O(min(m,n)^2 * max(m,n)) for SVD
    }

    fn info(&self) -> SolverInfo {
        SolverInfo {
            name: "SVD Direct Solver".to_string(),
            description:
                "Singular Value Decomposition solver for general and rank-deficient systems"
                    .to_string(),
            is_iterative: false,
            supports_symmetric: true,
            supports_positive_definite: true,
            applicable_matrix_types: vec![
                MatrixStructure::Dense,
                MatrixStructure::RankDeficient { estimated_rank: 1 },
            ],
            supports_inplace: false,
            memory_complexity: ComplexityType::Cubic(1),
            time_complexity: ComplexityType::Cubic(1),
            supports_general: true,
            numerical_stability: StabilityRating::Excellent,
        }
    }

    fn complexity_estimate(&self, matrix_size: (usize, usize)) -> ComplexityEstimate {
        let (m, n) = matrix_size;
        let min_dim = m.min(n) as f64;
        let max_dim = m.max(n) as f64;
        let ops = 4.0 * min_dim * min_dim * max_dim;
        ComplexityEstimate {
            time_complexity: format!("O(min(m,n)²×max(m,n)) ≈ {:.2e} operations", ops),
            space_complexity: format!("O(mn) ≈ {:.2e} elements", (m * n) as f64),
            scalability_rating: if min_dim < 500.0 {
                4
            } else if min_dim < 1000.0 {
                3
            } else {
                2
            },
            parallel_efficiency: 0.5,
        }
    }

    fn is_applicable(&self, _matrix_analysis: &MatrixAnalysis) -> bool {
        // SVD is applicable to any matrix, especially useful for rank-deficient systems
        true
    }

    fn memory_requirement(&self, matrix_size: (usize, usize)) -> usize {
        let (m, n) = matrix_size;
        let base_memory = m * n * 8; // Matrix storage
        let svd_memory = (m * m + n * n + m.min(n)) * 8; // U, V^T, and sigma
        base_memory + svd_memory
    }
}
