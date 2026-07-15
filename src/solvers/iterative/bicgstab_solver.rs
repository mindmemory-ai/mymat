//! BiCGStab iterative solver for general non-symmetric systems

use crate::solvers::interfaces::{
    ComplexityEstimate, ComplexityType, ConvergenceStatus, IterativeSolverType, LinearSystemSolver,
    MatrixAnalysis, MatrixStructure, PerformanceMetrics, SolutionDiagnostics, SolverError,
    SolverInfo, SolverResult, SolverType, StabilityRating, StabilityWarning,
};
use crate::solvers::Preconditioner;
use crate::utils::numerical_precision::*;
use crate::Matrix;
use crate::Scalar;
use crate::Vector;

use crate::backends::cpu_single::basic_ops::BasicOpsImpl;
use crate::BasicOps;
use crate::NormType;

use std::marker::PhantomData;
use std::time::Duration;

/// BiCGStab (Bi-Conjugate Gradient Stabilized) iterative solver
/// More stable than BiCG for non-symmetric systems
pub struct BiCGStabSolver<T: Scalar = f64> {
    /// Maximum number of iterations
    max_iterations: usize,
    /// Convergence tolerance
    tolerance: f64,
    /// Initial guess strategy
    initial_guess: BiCGStabInitialGuessStrategy,
    /// Optional preconditioner
    preconditioner: Option<Box<dyn Preconditioner<T>>>,
    _phantom: PhantomData<T>,
    backend: BasicOpsImpl,
}

#[derive(Debug, Clone)]
pub enum BiCGStabInitialGuessStrategy {
    Zero,
    Random,
    Custom(Vector),
}

impl<T: Scalar> BiCGStabSolver<T> {
    pub fn new() -> Self {
        Self {
            max_iterations: 1000,
            tolerance: iterative_tolerance(),
            initial_guess: BiCGStabInitialGuessStrategy::Zero,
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

    pub fn with_initial_guess(mut self, strategy: BiCGStabInitialGuessStrategy) -> Self {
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
            BiCGStabInitialGuessStrategy::Zero => Vector::from_iter(vec![T::zero(); n]),
            BiCGStabInitialGuessStrategy::Random => {
                let mut x = vec![T::zero(); n];
                for i in 0..n {
                    x[i] = T::from_f64(((i + 1) as f64 * 0.1).sin() * 0.1);
                }
                Vector::from_iter(x)
            }
            BiCGStabInitialGuessStrategy::Custom(guess) => {
                if guess.len() == n {
                    Vector::from_iter(guess.data.iter().map(|&v| T::from_f64(v)))
                } else {
                    Vector::from_iter(vec![T::zero(); n])
                }
            }
        }
    }
}

impl<T: Scalar> Default for BiCGStabSolver<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Scalar + Send + Sync> LinearSystemSolver<T> for BiCGStabSolver<T> {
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
                solver_type: SolverType::Iterative(IterativeSolverType::BiCGSTAB),
                diagnostics: SolutionDiagnostics {
                    residual_norm: 0.0,
                    relative_error_estimate: Some(0.0),
                    condition_number_used: Some(1.0),
                    effective_rank: Some(0),
                    regularization_applied: false,
                    regularization_parameter: None,
                    iterations: Some(0),
                    convergence_status: ConvergenceStatus::Converged,
                    stability_warnings: Vec::new(),
                    iterations_performed: Some(0),
                    condition_number_estimate: Some(1.0),
                    pivot_growth_factor: None,
                    backward_error: None,
                    forward_error_estimate: None,
                    relative_error: None,
                },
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

        let n = a.rows;

        // Initialize solution
        let mut x = self.generate_initial_guess(n);

        // Compute initial residual: r = M^{-1} * (b - A * x) (with optional preconditioning)
        let ax = self.backend.mat_vec_mul(a, &x);
        let r_true = self.backend.vec_subtract(b, &ax);
        let mut r = if let Some(ref prec) = self.preconditioner {
            prec.apply(&r_true)
        } else {
            r_true
        };
        let r_norm = self.backend.vec_norm(&r, NormType::L2);

        // Check if initial guess is already good enough
        if r_norm.to_f64() < self.tolerance {
            return Ok(SolverResult {
                solution: x.clone(),
                solver_type: SolverType::Iterative(IterativeSolverType::BiCGSTAB),
                diagnostics: SolutionDiagnostics {
                    residual_norm: r_norm.to_f64(),
                    relative_error_estimate: None,
                    condition_number_used: Some(1.0),
                    effective_rank: Some(n),
                    regularization_applied: false,
                    regularization_parameter: None,
                    iterations: Some(0),
                    convergence_status: ConvergenceStatus::Converged,
                    stability_warnings: Vec::new(),
                    iterations_performed: Some(0),
                    condition_number_estimate: Some(1.0),
                    pivot_growth_factor: None,
                    backward_error: None,
                    forward_error_estimate: None,
                    relative_error: None,
                },
                performance_metrics: PerformanceMetrics {
                    total_time: start_time.elapsed(),
                    analysis_time: Duration::from_nanos(0),
                    decomposition_time: None,
                    solve_time: start_time.elapsed(),
                    peak_memory_usage: n * 8 * 6, // Approximate memory for working vectors
                    flops_estimate: 0,
                },
            });
        }

        let initial_residual_norm = r_norm;

        // Initialize BiCGStab variables
        let r_hat = r.clone(); // Shadow residual (arbitrary choice, often r_hat = r_0)
        let mut rho = self.backend.dot(&r_hat, &r);
        let mut alpha = T::one();
        let mut omega = T::one();
        let mut v = Vector::from_iter(vec![T::zero(); n]);
        let mut p = Vector::from_iter(vec![T::zero(); n]);

        let mut iterations = 0;
        let mut convergence_status = ConvergenceStatus::Failed;
        let mut current_residual_norm = r_norm;

        let eps = T::from_f64(machine_epsilon());

        // Main BiCGStab iteration loop
        for iteration in 0..self.max_iterations {
            iterations = iteration + 1;

            let rho_prev = rho;
            rho = self.backend.dot(&r_hat, &r);

            // Check for breakdown
            if rho.abs() < eps {
                convergence_status = ConvergenceStatus::Failed;
                break;
            }

            if rho_prev.abs() < eps || omega.abs() < eps {
                convergence_status = ConvergenceStatus::Failed;
                break; // Avoid division by near-zero rho_prev or omega
            }
            let beta = (rho / rho_prev) * (alpha / omega);

            // Update p: p = r + beta * (p - omega * v)
            let p_temp = {
                let tmp = self.backend.vec_scalar_mul(&v, -omega);
                self.backend.vec_add(&p, &tmp)
            };
            p = {
                let tmp = self.backend.vec_scalar_mul(&p_temp, beta);
                self.backend.vec_add(&r, &tmp)
            };

            // Compute v = M^{-1} * A * p (with optional preconditioning)
            let ap = self.backend.mat_vec_mul(a, &p);
            v = if let Some(ref prec) = self.preconditioner {
                prec.apply(&ap)
            } else {
                ap
            };

            let r_hat_v = self.backend.dot(&r_hat, &v);

            // Check for breakdown
            if r_hat_v.abs() < eps {
                convergence_status = ConvergenceStatus::Failed;
                break;
            }

            alpha = rho / r_hat_v;

            // Compute s = r - alpha * v
            let s = {
                let tmp = self.backend.vec_scalar_mul(&v, -alpha);
                self.backend.vec_add(&r, &tmp)
            };
            let s_norm = self.backend.vec_norm(&s, NormType::L2);

            // Check for convergence at intermediate step
            if s_norm.to_f64() < self.tolerance {
                x = {
                    let tmp = self.backend.vec_scalar_mul(&p, alpha);
                    self.backend.vec_add(&x, &tmp)
                };
                current_residual_norm = s_norm;
                convergence_status = ConvergenceStatus::Converged;
                break;
            }

            // Compute t = M^{-1} * A * s (with optional preconditioning)
            let ts = self.backend.mat_vec_mul(a, &s);
            let t = if let Some(ref prec) = self.preconditioner {
                prec.apply(&ts)
            } else {
                ts
            };

            let t_dot_t = self.backend.dot(&t, &t);

            // Check for breakdown
            if t_dot_t < eps {
                omega = T::zero();
            } else {
                omega = self.backend.dot(&t, &s) / t_dot_t;
            }

            // Update solution: x = x + alpha * p + omega * s
            x = {
                let tmp = self.backend.vec_scalar_mul(&p, alpha);
                self.backend.vec_add(&x, &tmp)
            };
            x = {
                let tmp = self.backend.vec_scalar_mul(&s, omega);
                self.backend.vec_add(&x, &tmp)
            };

            // Update residual: r = s - omega * t
            r = {
                let tmp = self.backend.vec_scalar_mul(&t, -omega);
                self.backend.vec_add(&s, &tmp)
            };
            current_residual_norm = self.backend.vec_norm(&r, NormType::L2);

            // Check for convergence
            let relative_residual = current_residual_norm.to_f64() / initial_residual_norm.to_f64();
            if current_residual_norm.to_f64() < self.tolerance || relative_residual < self.tolerance
            {
                convergence_status = ConvergenceStatus::Converged;
                break;
            }

            // Check for slow convergence
            if iteration > 10 && relative_residual > 0.9 {
                convergence_status = ConvergenceStatus::SlowConvergence;
            }

            // Check for stagnation or divergence
            if current_residual_norm.to_f64() > initial_residual_norm.to_f64() * 10.0 {
                convergence_status = ConvergenceStatus::Failed;
                break;
            }

            // Check for breakdown
            if omega.abs() < eps {
                convergence_status = ConvergenceStatus::Failed;
                break;
            }
        }

        // Estimate condition number (rough approximation based on convergence)
        let condition_estimate =
            if current_residual_norm > T::zero() && initial_residual_norm > T::zero() {
                let convergence_factor =
                    current_residual_norm.to_f64() / initial_residual_norm.to_f64();
                if convergence_factor < 1.0 {
                    (1.0 / convergence_factor)
                        .powf(1.0 / iterations as f64)
                        .max(machine_epsilon())
                } else {
                    f64::INFINITY
                }
            } else {
                1.0
            };

        // Compute performance metrics
        let flops_estimate = (iterations as u64) * (4 * n as u64 * n as u64 + 12 * n as u64); // Approximate flops per iteration
        let solve_time = start_time.elapsed();

        // Generate stability warnings
        let mut warnings = Vec::new();
        if condition_estimate > 1e12 {
            warnings.push(StabilityWarning::LargeConditionNumber(condition_estimate));
        }
        if iterations >= self.max_iterations {
            warnings.push(StabilityWarning::IterativeStagnation);
        }
        if rho.abs().to_f64() < machine_epsilon() || omega.abs().to_f64() < machine_epsilon() {
            warnings.push(StabilityWarning::LossOfPrecision);
        }

        Ok(SolverResult {
            solution: x.clone(),
            solver_type: SolverType::Iterative(IterativeSolverType::BiCGSTAB),
            diagnostics: SolutionDiagnostics {
                residual_norm: current_residual_norm.to_f64(),
                relative_error_estimate: None,
                condition_number_used: Some(condition_estimate),
                effective_rank: Some(n),
                regularization_applied: false,
                regularization_parameter: None,
                iterations: Some(iterations),
                convergence_status,
                stability_warnings: warnings,
                iterations_performed: Some(iterations),
                condition_number_estimate: Some(condition_estimate),
                pivot_growth_factor: None,
                backward_error: Some(
                    current_residual_norm.to_f64()
                        / (self.backend.vec_norm(b, NormType::L2).to_f64() + machine_epsilon()),
                ),
                forward_error_estimate: None,
                relative_error: None,
            },
            performance_metrics: PerformanceMetrics {
                total_time: solve_time,
                analysis_time: Duration::from_nanos(0),
                decomposition_time: None,
                solve_time,
                peak_memory_usage: n * 8 * 6, // x, r, r_hat, p, v, s, t vectors
                flops_estimate,
            },
        })
    }

    fn can_solve(&self, matrix_analysis: &MatrixAnalysis) -> bool {
        // BiCGStab can handle general non-symmetric matrices
        let props = &matrix_analysis.basic_properties;
        let struct_props = &matrix_analysis.structural_properties;
        let num_props = &matrix_analysis.numerical_properties;

        props.rows == props.cols
            && struct_props.matrix_type == MatrixStructure::Dense
            && num_props.condition_number < 1e14 // Avoid extremely ill-conditioned systems
    }

    fn solver_type(&self) -> SolverType {
        SolverType::Iterative(IterativeSolverType::BiCGSTAB)
    }

    fn expected_complexity(&self, matrix_analysis: &MatrixAnalysis) -> f64 {
        let n = matrix_analysis.basic_properties.rows as f64;
        let cond = matrix_analysis.numerical_properties.condition_number;
        // BiCGStab has roughly O(n^2) per iteration, with convergence depending on condition number
        let estimated_iterations = cond.sqrt().min(100.0);
        n * n * estimated_iterations
    }

    fn info(&self) -> SolverInfo {
        SolverInfo {
            name: "BiCGStab Solver".to_string(),
            description: "Biconjugate Gradient Stabilized iterative solver for general systems"
                .to_string(),
            applicable_matrix_types: vec![MatrixStructure::Dense],
            is_iterative: true,
            supports_inplace: false,
            memory_complexity: ComplexityType::Linear(0),
            time_complexity: ComplexityType::Quadratic(0),
            supports_symmetric: true,
            supports_positive_definite: true,
            supports_general: true,
            numerical_stability: StabilityRating::Good,
        }
    }

    fn is_applicable(&self, matrix_analysis: &MatrixAnalysis) -> bool {
        // BiCGStab is applicable to any square matrix
        matrix_analysis.basic_properties.rows == matrix_analysis.basic_properties.cols
            && matrix_analysis.numerical_properties.condition_number < 1e12 // Reasonable condition number
    }

    fn memory_requirement(&self, matrix_size: (usize, usize)) -> usize {
        let n = matrix_size.0;
        let base_memory = n * n * 8; // Matrix storage
        let bicgstab_memory = n * 8 * 7; // x, r, r0, v, p, s, t vectors
        base_memory + bicgstab_memory
    }

    fn complexity_estimate(&self, matrix_size: (usize, usize)) -> ComplexityEstimate {
        let n = matrix_size.0 as f64;
        let max_iter = self.max_iterations as f64;
        let ops = n * n * max_iter.min(100.0);
        ComplexityEstimate {
            time_complexity: format!("O(n^2 x iter) ~ {:.2e} operations", ops),
            space_complexity: format!("O(n) ~ {:.2e} elements", n),
            scalability_rating: if n < 1000.0 {
                4
            } else if n < 5000.0 {
                3
            } else {
                2
            },
            parallel_efficiency: 0.6,
        }
    }
}

