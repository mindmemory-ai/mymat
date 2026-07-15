//! Cholesky decomposition-based direct solver for symmetric positive definite systems

use crate::backends::cpu_single::decomposition_ops::DecompositionOpsImpl;
use crate::solvers::common::{
    backward_substitution_cholesky, compute_residual, condition_estimate_from_u,
    forward_substitution_cholesky, matrix_frobenius_norm, vector_l2_norm,
};
use crate::solvers::interfaces::{
    ComplexityEstimate, ComplexityType, ConvergenceStatus, DirectSolverType, LinearSystemSolver,
    MatrixAnalysis, MatrixStructure, PerformanceMetrics, SolutionDiagnostics, SolverError,
    SolverInfo, SolverResult, SolverType, StabilityRating, StabilityWarning,
};
use crate::utils::numerical_precision::{general_tolerance, positive_def_tolerance};
use crate::DecompositionOps;
use crate::Matrix;
use crate::Scalar;
use crate::Vector;

use std::marker::PhantomData;
use std::time::{Duration, Instant};

/// Cholesky decomposition direct solver
/// Specialized for symmetric positive definite matrices
pub struct CholeskyDirectSolver<T: Scalar = f64> {
    /// Custom numerical tolerance
    tolerance: Option<f64>,
    _phantom: PhantomData<T>,
    backend: DecompositionOpsImpl,
}

impl<T: Scalar> CholeskyDirectSolver<T> {
    pub fn new() -> Self {
        Self {
            tolerance: None,
            _phantom: PhantomData,
            backend: DecompositionOpsImpl,
        }
    }

    pub fn with_tolerance(mut self, tolerance: f64) -> Self {
        self.tolerance = Some(tolerance);
        self
    }

    // Check if matrix is symmetric
    fn is_symmetric(&self, a: &Matrix, tolerance: f64) -> bool {
        if a.rows != a.cols {
            return false;
        }

        for i in 0..a.rows {
            for j in 0..a.cols {
                if (a.get(i, j) - a.get(j, i)).abs() > tolerance {
                    return false;
                }
            }
        }
        true
    }
}

impl<T: Scalar> Default for CholeskyDirectSolver<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Scalar + Send + Sync> LinearSystemSolver<T> for CholeskyDirectSolver<T> {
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

        let start_time = Instant::now();

        // Input validation
        if a.rows != b.len() {
            return Err(SolverError::DimensionMismatch {
                expected: a.rows,
                got: b.len(),
            });
        }

        if a.rows != a.cols {
            return Err(SolverError::MatrixNotSquare {
                rows: a.rows,
                cols: a.cols,
            });
        }

        if a.rows == 0 {
            return Ok(SolverResult {
                solution: Vector::new(0),
                solver_type: SolverType::Direct(DirectSolverType::Cholesky),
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

        let tolerance = self.tolerance.unwrap_or_else(positive_def_tolerance);

        // Check if matrix is symmetric
        if !self.is_symmetric(a, tolerance) {
            return Err(SolverError::NotApplicable);
        }

        // Perform Cholesky decomposition via backend
        let l = match self.backend.cholesky(a) {
            Ok(l) => l,
            Err(e) => return Err(SolverError::from(e)),
        };

        // Solve Ly = b using forward substitution
        let y = forward_substitution_cholesky(&l, b)?;

        // Compute L^T for backward substitution
        let n = l.rows;
        let mut lt = Matrix::new(n, n);
        for i in 0..n {
            for j in 0..n {
                lt.set(i, j, l.get(j, i));
            }
        }

        // Solve L^T x = y using backward substitution
        let solution = backward_substitution_cholesky(&lt, &y)?;

        // Calculate residual and its norm
        let residual = compute_residual(a, &solution, b);
        let residual_norm = vector_l2_norm(&residual);

        // Estimate condition number
        let cond_l = condition_estimate_from_u(&l);
        let condition_estimate = cond_l * cond_l;

        // Determine convergence status
        let convergence_status = if residual_norm < tolerance {
            ConvergenceStatus::Converged
        } else if residual_norm < tolerance * 1000.0 {
            ConvergenceStatus::SlowConvergence
        } else {
            ConvergenceStatus::Failed
        };

        // Compute performance metrics
        let n = a.rows as u64;
        let flops_estimate = n * n * n / 3; // Cholesky decomposition cost: ~n^3/3

        // Calculate backward error before moving solution
        let solution_norm = vector_l2_norm(&solution);
        let backward_error =
            residual_norm / (matrix_frobenius_norm(a) * solution_norm + general_tolerance());

        let solve_time = start_time.elapsed();

        Ok(SolverResult {
            solution: Vector::from_vec(solution.data.iter().map(|&x| T::from_f64(x)).collect()),
            solver_type: SolverType::Direct(DirectSolverType::Cholesky),
            diagnostics: SolutionDiagnostics {
                residual_norm,
                relative_error_estimate: None,
                condition_number_used: Some(condition_estimate),
                effective_rank: Some(a.rows),
                regularization_applied: false,
                regularization_parameter: None,
                iterations: Some(1),
                convergence_status,
                stability_warnings: {
                    let mut warnings = Vec::new();
                    if condition_estimate > 1e12 {
                        warnings.push(StabilityWarning::LargeConditionNumber(condition_estimate));
                    }
                    warnings
                },
                iterations_performed: Some(1),
                condition_number_estimate: Some(condition_estimate),
                pivot_growth_factor: None,
                backward_error: Some(backward_error),
                forward_error_estimate: None,
                relative_error: None,
            },
            performance_metrics: PerformanceMetrics {
                total_time: start_time.elapsed(),
                analysis_time: Duration::from_nanos(0),
                decomposition_time: Some(solve_time),
                solve_time,
                peak_memory_usage: (n * n * 8) as usize, // Memory for L matrix
                flops_estimate,
            },
        })
    }

    fn can_solve(&self, matrix_analysis: &MatrixAnalysis) -> bool {
        // Cholesky requires symmetric positive definite matrices
        let props = &matrix_analysis.basic_properties;
        let struct_props = &matrix_analysis.structural_properties;
        let num_props = &matrix_analysis.numerical_properties;

        props.rows == props.cols &&
        struct_props.is_symmetric &&
        struct_props.matrix_type == MatrixStructure::Dense &&
        num_props.condition_number < 1e14
        // Additional check for positive definiteness would be ideal
        // For now, assume caller has checked positive definiteness
    }

    fn solver_type(&self) -> SolverType {
        SolverType::Direct(DirectSolverType::Cholesky)
    }

    fn expected_complexity(&self, matrix_analysis: &MatrixAnalysis) -> f64 {
        let n = matrix_analysis.basic_properties.rows as f64;
        (1.0 / 3.0) * n * n * n // O(n^3/3) for Cholesky decomposition
    }

    fn info(&self) -> SolverInfo {
        SolverInfo {
            name: "Cholesky Direct Solver".to_string(),
            description: "Cholesky decomposition solver for symmetric positive definite matrices"
                .to_string(),
            is_iterative: false,
            supports_symmetric: true,
            supports_positive_definite: true,
            supports_general: false,
            numerical_stability: StabilityRating::Excellent,
            applicable_matrix_types: vec![
                MatrixStructure::Symmetric,
                MatrixStructure::PositiveDefinite,
            ],
            supports_inplace: false,
            memory_complexity: ComplexityType::Cubic(1),
            time_complexity: ComplexityType::Cubic(1),
        }
    }

    fn complexity_estimate(&self, matrix_size: (usize, usize)) -> ComplexityEstimate {
        let n = matrix_size.0 as f64;
        let ops = (1.0 / 3.0) * n * n * n;
        ComplexityEstimate {
            time_complexity: format!("O(n³/3) ≈ {:.2e} operations", ops),
            space_complexity: format!("O(n²) ≈ {:.2e} elements", n * n),
            scalability_rating: if n < 1500.0 {
                5
            } else if n < 5000.0 {
                4
            } else {
                3
            },
            parallel_efficiency: 0.8,
        }
    }

    fn is_applicable(&self, matrix_analysis: &MatrixAnalysis) -> bool {
        // Cholesky requires square, symmetric, positive definite matrices
        matrix_analysis.basic_properties.is_square
            && matrix_analysis.structural_properties.is_symmetric
            && matrix_analysis.structural_properties.is_positive_definite
            && matrix_analysis.numerical_properties.condition_number < 1e12
    }

    fn memory_requirement(&self, matrix_size: (usize, usize)) -> usize {
        let n = matrix_size.0;
        let base_memory = n * n * 8; // Matrix storage
        let chol_memory = n * n * 8 / 2; // Lower triangular storage
        base_memory + chol_memory
    }
}
