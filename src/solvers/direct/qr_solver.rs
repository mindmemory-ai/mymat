//! QR decomposition-based direct solver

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

/// QR decomposition direct solver
/// Suitable for overdetermined systems and general linear systems
pub struct QRDirectSolver<T: Scalar = f64> {
    /// Use column pivoting for rank-deficient matrices
    use_pivoting: bool,
    /// Custom numerical tolerance
    tolerance: Option<f64>,
    _phantom: PhantomData<T>,
    /// Backend for QR decomposition
    backend: DecompositionOpsImpl,
}

impl<T: Scalar> QRDirectSolver<T> {
    pub fn new() -> Self {
        Self {
            use_pivoting: false,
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

    // Check if system is underdetermined, square, or overdetermined
    fn classify_system(&self, a: &Matrix) -> SystemType {
        if a.rows < a.cols {
            SystemType::Underdetermined
        } else if a.rows == a.cols {
            SystemType::Square
        } else {
            SystemType::Overdetermined
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum SystemType {
    Underdetermined,
    Square,
    Overdetermined,
}

impl<T: Scalar> Default for QRDirectSolver<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Scalar + Send + Sync> LinearSystemSolver<T> for QRDirectSolver<T> {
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
                solver_type: SolverType::Direct(DirectSolverType::QR),
                diagnostics: SolutionDiagnostics::default(),
                performance_metrics: PerformanceMetrics {
                    total_time: start_time.elapsed(),
                    analysis_time: Duration::from_secs(0),
                    decomposition_time: Some(Duration::from_secs(0)),
                    solve_time: Duration::from_secs(0),
                    peak_memory_usage: 0,
                    flops_estimate: 0,
                },
            });
        }

        let tolerance = self.tolerance.unwrap_or_else(decomposition_tolerance);
        let system_type = self.classify_system(a);

        // Solve the system based on its type, returning (solution, r_matrix_for_cond_estimate)
        let (solution, r_for_cond) = match system_type {
            SystemType::Square | SystemType::Overdetermined => {
                // Perform QR decomposition via backend
                let (q, r) = self.backend.qr_decompose(a);

                // Calculate Q^T * b
                let mut qtb = vec![0.0; q.cols];
                for i in 0..q.cols {
                    for j in 0..q.rows {
                        qtb[i] += q.get(j, i) * b.get(j);
                    }
                }

                // For square or overdetermined systems, solve Rx = Q^T*b
                let n = a.cols;
                let qtb_truncated = Vector::from_iter(qtb[0..n].to_vec());
                let x = common::backward_substitution_lu(&r, &qtb_truncated)?;
                (x, r)
            }
            SystemType::Underdetermined => {
                // For underdetermined systems (m < n), compute minimum-norm solution.
                // Decompose A^T = Q * R, then x = Q * R^{-T} * b
                let m = a.rows;
                let n = a.cols;
                let at = Matrix {
                    rows: n,
                    cols: m,
                    data: {
                        let mut d = Vec::with_capacity(m * n);
                        for i in 0..n {
                            for j in 0..m {
                                d.push(a.get(j, i));
                            }
                        }
                        d
                    },
                };
                let (q_at, r_at) = self.backend.qr_decompose(&at);

                // Solve R^T * y = b (forward substitution since R^T is lower triangular)
                let mut y = vec![0.0; m];
                for i in 0..m {
                    let mut sum = 0.0;
                    for j in 0..i {
                        sum += r_at.get(j, i) * y[j]; // R[j,i] = R^T[i,j]
                    }
                    if r_at.get(i, i).abs() > tolerance {
                        y[i] = (b.get(i) - sum) / r_at.get(i, i);
                    } else {
                        y[i] = 0.0;
                    }
                }

                // x = Q * y
                let mut x = vec![0.0; n];
                for i in 0..n {
                    for j in 0..m {
                        x[i] += q_at.get(i, j) * y[j];
                    }
                }
                (Vector::from_vec(x), r_at)
            }
        };

        // Calculate residual and its norm
        let residual = common::compute_residual(a, &solution, b);
        let residual_norm = common::vector_l2_norm(&residual);

        // Estimate condition number
        let condition_estimate = common::condition_estimate_from_u(&r_for_cond);

        // Determine convergence status
        let convergence_status = if residual_norm < tolerance {
            ConvergenceStatus::Converged
        } else if residual_norm < tolerance * 1000.0 {
            ConvergenceStatus::SlowConvergence
        } else {
            ConvergenceStatus::Failed
        };

        // Compute performance metrics
        let m = a.rows as u64;
        let n = a.cols as u64;
        let flops_estimate = 2 * n * n * m.saturating_sub(n / 3); // Approximate QR decomposition cost

        let solve_time = start_time.elapsed();

        Ok(SolverResult {
            solution: Vector::from_vec(solution.data.iter().map(|&x| T::from_f64(x)).collect()),
            solver_type: SolverType::Direct(DirectSolverType::QR),
            diagnostics: SolutionDiagnostics {
                iterations_performed: Some(1),
                condition_number_estimate: Some(condition_estimate),
                convergence_status,
                stability_warnings: if condition_estimate > 1e12 {
                    vec![StabilityWarning::IllConditioned]
                } else {
                    Vec::new()
                },
                pivot_growth_factor: None,
                backward_error: {
                    let b_norm = common::vector_l2_norm(b);
                    if b_norm > 0.0 { Some(residual_norm / b_norm) } else { Some(0.0) }
                },
                forward_error_estimate: None,
                relative_error: None,
                residual_norm,
                relative_error_estimate: None,
                condition_number_used: Some(condition_estimate),
                effective_rank: None,
                regularization_applied: false,
                regularization_parameter: None,
                iterations: Some(1),
            },
            performance_metrics: PerformanceMetrics {
                total_time: solve_time,
                analysis_time: Duration::from_secs(0),
                decomposition_time: Some(solve_time),
                solve_time: Duration::from_secs(0),
                peak_memory_usage: (m * n * 8) as usize,
                flops_estimate,
            },
        })
    }

    fn can_solve(&self, matrix_analysis: &MatrixAnalysis) -> bool {
        // QR can handle square and overdetermined systems
        let props = &matrix_analysis.basic_properties;
        let num_props = &matrix_analysis.numerical_properties;

        (props.rows >= props.cols)
            && (num_props.condition_number < 1e14)
            && (matrix_analysis.structural_properties.matrix_type == MatrixStructure::Dense)
    }

    fn solver_type(&self) -> SolverType {
        SolverType::Direct(DirectSolverType::QR)
    }

    fn expected_complexity(&self, matrix_analysis: &MatrixAnalysis) -> f64 {
        let m = matrix_analysis.basic_properties.rows as f64;
        let n = matrix_analysis.basic_properties.cols as f64;
        2.0 * m * n * n // O(mn^2) for QR decomposition
    }

    fn info(&self) -> SolverInfo {
        SolverInfo {
            name: "QR Direct Solver".to_string(),
            description: "QR decomposition-based direct solver for overdetermined systems"
                .to_string(),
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
        let (m, n) = matrix_size;
        let ops = 2.0 * (m as f64) * (n as f64) * (n as f64);
        ComplexityEstimate {
            time_complexity: format!("O(mn²) ≈ {:.2e} operations", ops),
            space_complexity: format!("O(mn) ≈ {:.2e} elements", (m * n) as f64),
            scalability_rating: if m < 1000 && n < 1000 {
                5
            } else if m < 5000 && n < 5000 {
                4
            } else {
                3
            },
            parallel_efficiency: 0.7,
        }
    }

    fn is_applicable(&self, matrix_analysis: &MatrixAnalysis) -> bool {
        // QR is applicable to any m×n matrix with m >= n
        let m = matrix_analysis.basic_properties.rows;
        let n = matrix_analysis.basic_properties.cols;
        m >= n && matrix_analysis.numerical_properties.condition_number < 1e14
    }

    fn memory_requirement(&self, matrix_size: (usize, usize)) -> usize {
        let (m, n) = matrix_size;
        let base_memory = m * n * 8; // Matrix storage
        let qr_memory = m * n * 8 + n * n * 8; // Q and R matrices
        base_memory + qr_memory
    }
}
