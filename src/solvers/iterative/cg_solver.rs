//! Conjugate Gradient iterative solver for symmetric positive definite systems

use crate::solvers::interfaces::{
    ComplexityEstimate, ComplexityType, ConvergenceStatus, IterativeSolverType, LinearSystemSolver,
    MatrixAnalysis, MatrixStructure, PerformanceMetrics, SolutionDiagnostics, SolverError,
    SolverInfo, SolverResult, SolverType, StabilityRating, StabilityWarning,
};
use crate::solvers::Preconditioner;
use crate::utils::numerical_precision::{iterative_tolerance, machine_epsilon};
use crate::Matrix;
use crate::Scalar;
use crate::Vector;

use crate::backends::cpu_single::basic_ops::BasicOpsImpl;
use crate::BasicOps;
use crate::NormType;

use std::marker::PhantomData;
use std::time::Duration;

/// Conjugate Gradient iterative solver
/// Specialized for symmetric positive definite systems
pub struct ConjugateGradientSolver<T: Scalar = f64> {
    /// Maximum number of iterations
    max_iterations: usize,
    /// Convergence tolerance
    tolerance: f64,
    /// Initial guess strategy
    initial_guess: InitialGuessStrategy,
    /// Optional preconditioner
    preconditioner: Option<Box<dyn Preconditioner<T>>>,
    _phantom: PhantomData<T>,
    backend: BasicOpsImpl,
}

#[derive(Debug, Clone)]
pub enum InitialGuessStrategy {
    Zero,
    Random,
    Custom(Vector),
}

impl<T: Scalar> ConjugateGradientSolver<T> {
    pub fn new() -> Self {
        Self {
            max_iterations: 1000,
            tolerance: iterative_tolerance(),
            initial_guess: InitialGuessStrategy::Zero,
            preconditioner: None,
            _phantom: PhantomData,
            backend: BasicOpsImpl,
        }
    }

    pub fn with_max_iterations(mut self, max_iter: usize) -> Self {
        self.max_iterations = max_iter;
        self
    }

    pub fn with_tolerance(mut self, tol: f64) -> Self {
        self.tolerance = tol;
        self
    }

    pub fn with_initial_guess(mut self, strategy: InitialGuessStrategy) -> Self {
        self.initial_guess = strategy;
        self
    }

    pub fn with_preconditioner(mut self, preconditioner: Box<dyn Preconditioner<T>>) -> Self {
        self.preconditioner = Some(preconditioner);
        self
    }

    // Generate initial guess based on strategy
    fn generate_initial_guess(&self, n: usize) -> Vector<T> {
        match &self.initial_guess {
            InitialGuessStrategy::Zero => Vector::from_iter((0..n).map(|_| T::zero())),
            InitialGuessStrategy::Random => {
                // Simple pseudo-random initialization
                let mut x = vec![T::zero(); n];
                for i in 0..n {
                    x[i] = T::from_f64(((i + 1) as f64 * 0.1).sin() * 0.1);
                }
                Vector::from_iter(x)
            }
            InitialGuessStrategy::Custom(guess) => {
                if guess.len() == n {
                    // Convert from f64 Vector to T Vector
                    Vector::from_iter(guess.data.iter().map(|&v| T::from_f64(v)))
                } else {
                    Vector::from_iter((0..n).map(|_| T::zero())) // Fallback to zero if dimension mismatch
                }
            }
        }
    }

    // Check if matrix is symmetric (approximately)
    fn is_approximately_symmetric(&self, a: &Matrix<T>, tolerance: f64) -> bool {
        if a.rows != a.cols {
            return false;
        }

        for i in 0..a.rows {
            for j in 0..a.cols {
                if (a.get(i, j) - a.get(j, i)).abs().to_f64() > tolerance {
                    return false;
                }
            }
        }
        true
    }

    // Estimate condition number during iteration (Lanczos-based approach)
    fn estimate_condition_number(&self, eigenvalue_estimates: &[f64]) -> f64 {
        if eigenvalue_estimates.is_empty() {
            return 1.0;
        }

        let max_eigenval = eigenvalue_estimates
            .iter()
            .fold(0.0f64, |a, &b| f64::max(a, b));
        let min_eigenval = eigenvalue_estimates
            .iter()
            .fold(f64::INFINITY, |a, &b| f64::min(a, b));

        if min_eigenval > 0.0 {
            max_eigenval / min_eigenval
        } else {
            f64::INFINITY
        }
    }
}

impl<T: Scalar> Default for ConjugateGradientSolver<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Scalar + Send + Sync> LinearSystemSolver<T> for ConjugateGradientSolver<T> {
    fn solve(&self, a: &Matrix<T>, b: &Vector<T>) -> Result<SolverResult<T>, SolverError> {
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

        if a.rows == 0 {
            return Ok(SolverResult {
                solution: Vector::new(0),
                solver_type: SolverType::Iterative(IterativeSolverType::CG),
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

        // Check if matrix is approximately symmetric
        if !self.is_approximately_symmetric(a, self.tolerance * 100.0) {
            return Err(SolverError::NotApplicable);
        }

        let n = a.rows;

        // Initialize solution vector
        let mut x = self.generate_initial_guess(n);

        // Compute initial residual: r = b - A * x
        let ax = self.backend.mat_vec_mul(a, &x);
        let mut r = self.backend.vec_subtract(b, &ax);
        let mut r_norm = self.backend.vec_norm(&r, NormType::L2);

        // Check if initial guess is already good enough
        if r_norm.to_f64() < self.tolerance {
            return Ok(SolverResult {
                solution: x.clone(),
                solver_type: SolverType::Iterative(IterativeSolverType::CG),
                diagnostics: SolutionDiagnostics {
                    residual_norm: r_norm.to_f64(),
                    relative_error_estimate: None,
                    condition_number_used: Some(1.0),
                    effective_rank: Some(a.rows),
                    regularization_applied: false,
                    regularization_parameter: None,
                    iterations: Some(0),
                    convergence_status: ConvergenceStatus::Converged,
                    stability_warnings: Vec::new(),
                    iterations_performed: Some(0),
                    condition_number_estimate: Some(1.0),
                    pivot_growth_factor: None,
                    backward_error: Some(r_norm.to_f64() / (r_norm.to_f64() + machine_epsilon())),
                    forward_error_estimate: None,
                    relative_error: None,
                },
                performance_metrics: PerformanceMetrics {
                    total_time: start_time.elapsed(),
                    analysis_time: Duration::from_nanos(0),
                    decomposition_time: None,
                    solve_time: start_time.elapsed(),
                    peak_memory_usage: n * 8 * 4, // Approximate memory for vectors
                    flops_estimate: 0,
                },
            });
        }

        // Apply preconditioner to get initial search direction
        let mut z = if let Some(ref prec) = self.preconditioner {
            prec.apply(&r)
        } else {
            r.clone()
        };
        // Initialize search direction: p = z
        let mut p = z.clone();
        let mut rsold = self.backend.dot(&r, &z);

        let initial_residual_norm = r_norm;
        let mut eigenvalue_estimates = Vec::new();
        let mut iterations = 0;
        let mut convergence_status = ConvergenceStatus::Failed;

        // Main CG iteration loop
        for iteration in 0..self.max_iterations {
            iterations = iteration + 1;

            // Compute A * p
            let ap = self.backend.mat_vec_mul(a, &p);
            let pap = self.backend.dot(&p, &ap);

            // Check for non-positive definiteness
            if pap <= T::zero() {
                return Err(SolverError::NumericalInstability {
                    reason: "Matrix is not positive definite".to_string(),
                });
            }

            // Compute step size: alpha = r^T * r / (p^T * A * p)
            let alpha = rsold / pap;

            // Update solution: x = x + alpha * p
            x = {
                let tmp = self.backend.vec_scalar_mul(&p, alpha);
                self.backend.vec_add(&x, &tmp)
            };

            // Update residual: r = r - alpha * A * p
            r = {
                let tmp = self.backend.vec_scalar_mul(&ap, -alpha);
                self.backend.vec_add(&r, &tmp)
            };
            r_norm = self.backend.vec_norm(&r, NormType::L2);

            // Check for convergence
            let relative_residual = r_norm.to_f64() / initial_residual_norm.to_f64();
            if r_norm.to_f64() < self.tolerance || relative_residual < self.tolerance {
                convergence_status = ConvergenceStatus::Converged;
                break;
            }

            // Check for slow convergence
            if iteration > 10 && relative_residual > 0.9 {
                convergence_status = ConvergenceStatus::SlowConvergence;
            }

            // Check for stagnation or divergence
            if r_norm.to_f64() > initial_residual_norm.to_f64() * 10.0 {
                convergence_status = ConvergenceStatus::Failed;
                break;
            }

            // Apply preconditioner: z = M^{-1} * r
            z = if let Some(ref prec) = self.preconditioner {
                prec.apply(&r)
            } else {
                r.clone()
            };

            // Compute new search direction coefficient
            let rsnew = self.backend.dot(&r, &z);
            if rsold.abs() < T::from_f64(machine_epsilon()) {
                convergence_status = ConvergenceStatus::Converged;
                break; // rsold ≈ 0 means preconditioned residual vanished
            }
            let beta = rsnew / rsold;

            // Estimate eigenvalue for condition number estimation
            if iteration > 0 {
                let eigenval_estimate = pap.to_f64() / self.backend.dot(&p, &p).to_f64();
                eigenvalue_estimates.push(eigenval_estimate);
            }

            // Update search direction: p = z + beta * p
            p = {
                let tmp = self.backend.vec_scalar_mul(&p, beta);
                self.backend.vec_add(&z, &tmp)
            };
            rsold = rsnew;

            // Early termination for very small residuals
            if rsold.to_f64() < machine_epsilon() {
                convergence_status = ConvergenceStatus::Converged;
                break;
            }
        }

        // Estimate condition number
        let condition_estimate = self.estimate_condition_number(&eigenvalue_estimates);

        // Compute performance metrics
        let flops_estimate = (iterations as u64) * (2 * n as u64 * n as u64 + 6 * n as u64);
        let solve_time = start_time.elapsed();

        // Generate stability warnings
        let mut warnings = Vec::new();
        if condition_estimate > 1e12 {
            warnings.push(StabilityWarning::LargeConditionNumber(condition_estimate));
        }
        if iterations >= self.max_iterations {
            warnings.push(StabilityWarning::IterativeStagnation);
        }

        Ok(SolverResult {
            solution: x.clone(),
            solver_type: SolverType::Iterative(IterativeSolverType::CG),
            diagnostics: SolutionDiagnostics {
                residual_norm: r_norm.to_f64(),
                relative_error_estimate: None,
                condition_number_used: Some(condition_estimate),
                effective_rank: Some(a.rows),
                regularization_applied: false,
                regularization_parameter: None,
                iterations: Some(iterations),
                convergence_status,
                stability_warnings: warnings,
                iterations_performed: Some(iterations),
                condition_number_estimate: Some(condition_estimate),
                pivot_growth_factor: None,
                backward_error: Some(
                    r_norm.to_f64()
                        / (self.backend.vec_norm(b, NormType::L2).to_f64() + machine_epsilon()),
                ),
                forward_error_estimate: None,
                relative_error: None,
            },
            performance_metrics: PerformanceMetrics {
                total_time: start_time.elapsed(),
                analysis_time: Duration::from_nanos(0),
                decomposition_time: None,
                solve_time,
                peak_memory_usage: n * 8 * 4, // x, r, p, ap vectors
                flops_estimate,
            },
        })
    }

    fn can_solve(&self, matrix_analysis: &MatrixAnalysis) -> bool {
        // CG requires symmetric positive definite matrices
        let props = &matrix_analysis.basic_properties;
        let struct_props = &matrix_analysis.structural_properties;
        let num_props = &matrix_analysis.numerical_properties;

        props.rows == props.cols &&
        struct_props.is_symmetric &&
        struct_props.matrix_type == MatrixStructure::Dense &&
        num_props.condition_number < 1e12 // Avoid extremely ill-conditioned systems
        // Ideally would check positive definiteness here
    }

    fn solver_type(&self) -> SolverType {
        SolverType::Iterative(IterativeSolverType::CG)
    }

    fn expected_complexity(&self, matrix_analysis: &MatrixAnalysis) -> f64 {
        let n = matrix_analysis.basic_properties.rows as f64;
        let cond = matrix_analysis.numerical_properties.condition_number;
        let sqrt_cond = cond.sqrt();
        n * sqrt_cond // O(n * sqrt(kappa)) iterations, each O(n) work
    }

    fn info(&self) -> SolverInfo {
        SolverInfo {
            name: "Conjugate Gradient Solver".to_string(),
            description: "Iterative solver for symmetric positive definite systems".to_string(),
            applicable_matrix_types: vec![MatrixStructure::Symmetric],
            is_iterative: true,
            supports_inplace: false,
            memory_complexity: ComplexityType::Linear(0),
            time_complexity: ComplexityType::Quadratic(0),
            supports_symmetric: true,
            supports_positive_definite: true,
            supports_general: false,
            numerical_stability: StabilityRating::Good,
        }
    }

    fn complexity_estimate(&self, matrix_size: (usize, usize)) -> ComplexityEstimate {
        let n = matrix_size.0 as f64;
        let sqrt_cond = 100.0; // Assume moderate condition number
        let ops = n * n * sqrt_cond; // iterations x matrix-vector products
        ComplexityEstimate {
            time_complexity: format!("O(n^2 sqrt(kappa)) ~ {:.2e} operations", ops),
            space_complexity: format!("O(n) ~ {:.2e} elements", n),
            scalability_rating: if sqrt_cond < 100.0 {
                5
            } else if sqrt_cond < 1000.0 {
                4
            } else {
                2
            },
            parallel_efficiency: 0.8,
        }
    }

    fn is_applicable(&self, matrix_analysis: &MatrixAnalysis) -> bool {
        // CG requires square, symmetric, positive definite matrices
        matrix_analysis.basic_properties.rows == matrix_analysis.basic_properties.cols
            && matrix_analysis.structural_properties.is_symmetric
            && matrix_analysis.structural_properties.is_positive_definite
            && matrix_analysis.numerical_properties.condition_number < 1e8 // Well-conditioned
    }

    fn memory_requirement(&self, matrix_size: (usize, usize)) -> usize {
        let n = matrix_size.0;
        let base_memory = n * n * 8; // Matrix storage
        let cg_memory = n * 8 * 4; // x, r, p, Ap vectors
        base_memory + cg_memory
    }
}

