//! LU decomposition-based direct solver

use crate::backends::cpu_single::decomposition_ops::DecompositionOpsImpl;
use crate::solvers::common::*;
use crate::solvers::interfaces::{
    ComplexityEstimate, ComplexityType, ConvergenceStatus, DirectSolverType, LinearSystemSolver,
    MatrixAnalysis, MatrixStructure, PerformanceMetrics, SolutionDiagnostics, SolverError,
    SolverInfo, SolverResult, SolverType, StabilityRating, StabilityWarning,
};
use crate::utils::numerical_precision::{decomposition_tolerance, general_tolerance};
use crate::DecompositionOps;
use crate::MatError;
use crate::Matrix;
use crate::Scalar;
use crate::Vector;

use std::marker::PhantomData;
use std::time::Duration;

/// LU decomposition direct solver
pub struct LUDirectSolver<T: Scalar = f64> {
    /// Enable partial pivoting for numerical stability
    use_pivoting: bool,
    /// Custom numerical tolerance
    tolerance: Option<f64>,
    _phantom: PhantomData<T>,
    backend: DecompositionOpsImpl,
}

impl<T: Scalar> LUDirectSolver<T> {
    pub fn new() -> Self {
        Self {
            use_pivoting: true,
            tolerance: None,
            _phantom: PhantomData,
            backend: DecompositionOpsImpl,
        }
    }

    pub fn with_pivoting(mut self, use_pivoting: bool) -> Self {
        self.use_pivoting = use_pivoting;
        self
    }

    pub fn with_tolerance(mut self, tolerance: f64) -> Self {
        self.tolerance = Some(tolerance);
        self
    }
}

impl<T: Scalar> Default for LUDirectSolver<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Scalar + Send + Sync> LinearSystemSolver<T> for LUDirectSolver<T> {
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

        if a.rows != a.cols {
            return Err(SolverError::MatrixNotSquare {
                rows: a.rows,
                cols: a.cols,
            });
        }

        // Check for empty system
        if a.rows == 0 {
            return Ok(SolverResult {
                solution: Vector::new(0),
                solver_type: SolverType::Direct(DirectSolverType::LU),
                diagnostics: SolutionDiagnostics {
                    residual_norm: 0.0,
                    relative_error_estimate: Some(0.0),
                    condition_number_used: Some(1.0),
                    effective_rank: None,
                    regularization_applied: false,
                    regularization_parameter: None,
                    iterations: Some(0),
                    convergence_status: ConvergenceStatus::Converged,
                    stability_warnings: Vec::new(),
                    iterations_performed: Some(0),
                    condition_number_estimate: Some(1.0),
                    pivot_growth_factor: None,
                    backward_error: Some(0.0),
                    forward_error_estimate: None,
                    relative_error: Some(0.0),
                },
                performance_metrics: PerformanceMetrics {
                    total_time: start_time.elapsed(),
                    analysis_time: Duration::from_millis(0),
                    decomposition_time: None,
                    solve_time: start_time.elapsed(),
                    peak_memory_usage: 0,
                    flops_estimate: 0,
                },
            });
        }

        let tolerance = self.tolerance.unwrap_or_else(decomposition_tolerance);

        // Perform LU decomposition via backend (always uses partial pivoting)
        let (l, u, _swap_count, perm) = match self.backend.lu_decompose(a) {
            Ok((l, u, swaps, perm)) => (l, u, swaps, perm),
            Err(e) => {
                return Err(match e {
                    MatError::SingularMatrix { .. } => SolverError::SingularMatrix,
                    other => SolverError::from(other),
                });
            }
        };

        // Use permutation from LU decomposition directly (no re-derivation needed)
        let n = a.rows;

        // Apply permutation to b: position i gets original row perm[i]
        let mut pb_data = vec![0.0_f64; n];
        for i in 0..n {
            pb_data[i] = b.data[perm[i]];
        }
        let pb = Vector::from_vec(pb_data);

        // Solve Ly = Pb using forward substitution
        let y = forward_substitution_lu(&l, &pb)?;

        // Solve Ux = y using backward substitution
        let solution = backward_substitution_lu(&u, &y)?;

        // Estimate condition number from U diagonals
        let condition_estimate = condition_estimate_from_u(&u);

        // Calculate residual
        let residual = compute_residual(a, &solution, b);
        let residual_norm = vector_l2_norm(&residual);

        // Determine convergence status
        let convergence_status = if residual_norm < tolerance {
            ConvergenceStatus::Converged
        } else if residual_norm < tolerance * 1000.0 {
            ConvergenceStatus::SlowConvergence
        } else {
            ConvergenceStatus::Failed
        };

        // Estimate computational cost
        let n = a.rows as u64;
        let flops_estimate = (2 * n * n * n) / 3; // Standard LU decomposition cost

        // Calculate backward error before moving solution
        let solution_norm = vector_l2_norm(&solution);
        let backward_error = residual_norm / (matrix_frobenius_norm(a) * solution_norm + general_tolerance());

        let solve_time = start_time.elapsed();
        let b_norm = vector_l2_norm(b);
        let relative_error = if b_norm > 0.0 { Some(residual_norm / b_norm) } else { None };

        Ok(SolverResult {
            solution: Vector::from_vec(solution.data.iter().map(|&x| T::from_f64(x)).collect()),
            solver_type: SolverType::Direct(DirectSolverType::LU),
            diagnostics: SolutionDiagnostics {
                residual_norm,
                relative_error_estimate: relative_error,
                condition_number_used: Some(condition_estimate),
                effective_rank: Some(a.rows),
                regularization_applied: false,
                regularization_parameter: None,
                iterations: Some(1),
                convergence_status,
                stability_warnings: if condition_estimate > 1e12 {
                    vec![StabilityWarning::LargeConditionNumber(condition_estimate)]
                } else {
                    Vec::new()
                },
                iterations_performed: Some(1),
                condition_number_estimate: Some(condition_estimate),
                pivot_growth_factor: None,
                backward_error: Some(backward_error),
                forward_error_estimate: None,
                relative_error,
            },
            performance_metrics: PerformanceMetrics {
                total_time: solve_time,
                analysis_time: Duration::from_millis(0),
                decomposition_time: Some(solve_time),
                solve_time,
                peak_memory_usage: (n * n * 8 * 2) as usize,
                flops_estimate,
            },
        })
    }

    fn can_solve(&self, matrix_analysis: &MatrixAnalysis) -> bool {
        // LU solver works for square, non-singular matrices
        matrix_analysis.structural_properties.matrix_type == MatrixStructure::Dense
            && matrix_analysis.basic_properties.rows == matrix_analysis.basic_properties.cols
            && matrix_analysis.numerical_properties.condition_number < 1e14
            && matrix_analysis.numerical_properties.rank == matrix_analysis.basic_properties.rows
    }

    fn solver_type(&self) -> SolverType {
        SolverType::Direct(DirectSolverType::LU)
    }

    fn expected_complexity(&self, matrix_analysis: &MatrixAnalysis) -> f64 {
        let n = matrix_analysis.basic_properties.rows as f64;
        (2.0 / 3.0) * n * n * n // O(n^3) for LU decomposition
    }

    fn info(&self) -> SolverInfo {
        SolverInfo {
            name: "LU Direct Solver".to_string(),
            description: "LU decomposition-based direct solver with optional pivoting".to_string(),
            applicable_matrix_types: vec![MatrixStructure::Dense, MatrixStructure::Symmetric],
            is_iterative: false,
            supports_inplace: false,
            memory_complexity: ComplexityType::Quadratic(0),
            time_complexity: ComplexityType::Cubic(0),
            numerical_stability: StabilityRating::Good,
            supports_symmetric: true,
            supports_positive_definite: true,
            supports_general: true,
        }
    }

    fn complexity_estimate(&self, matrix_size: (usize, usize)) -> ComplexityEstimate {
        let n = matrix_size.0 as f64;
        ComplexityEstimate {
            time_complexity: format!("O(n³) ≈ {:.2e} operations", (2.0 / 3.0) * n * n * n),
            space_complexity: format!("O(n²) ≈ {:.2e} elements", n * n),
            scalability_rating: if n < 1000.0 {
                5
            } else if n < 5000.0 {
                4
            } else {
                3
            },
            parallel_efficiency: if self.use_pivoting { 0.6 } else { 0.8 },
        }
    }

    fn is_applicable(&self, matrix_analysis: &MatrixAnalysis) -> bool {
        // LU is applicable to square, non-singular matrices
        matrix_analysis.basic_properties.rows == matrix_analysis.basic_properties.cols
            && matrix_analysis.numerical_properties.condition_number < 1e12
            && matrix_analysis.numerical_properties.rank == matrix_analysis.basic_properties.rows
    }

    fn memory_requirement(&self, matrix_size: (usize, usize)) -> usize {
        let n = matrix_size.0;
        let base_memory = n * n * 8; // Matrix storage in bytes
        let pivoting_overhead = if self.use_pivoting { 0.1 } else { 0.0 };
        base_memory + ((n * n * 8) as f64 * (1.0 + pivoting_overhead)) as usize
    }
}
