//! GMRES iterative solver for general non-symmetric systems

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

/// GMRES (Generalized Minimal Residual) iterative solver
/// Suitable for general non-symmetric linear systems
pub struct GMRESSolver<T: Scalar = f64> {
    /// Maximum number of iterations
    max_iterations: usize,
    /// Convergence tolerance
    tolerance: f64,
    /// Restart parameter (m in GMRES(m))
    restart: usize,
    /// Initial guess strategy
    initial_guess: GMRESInitialGuessStrategy,
    /// Optional preconditioner
    preconditioner: Option<Box<dyn Preconditioner<T>>>,
    _phantom: PhantomData<T>,
    backend: BasicOpsImpl,
}

#[derive(Debug, Clone)]
pub enum GMRESInitialGuessStrategy {
    Zero,
    Random,
    Custom(Vector),
}

impl<T: Scalar> GMRESSolver<T> {
    pub fn new() -> Self {
        Self {
            max_iterations: 1000,
            tolerance: iterative_tolerance(),
            restart: 30, // GMRES(30) is common default
            initial_guess: GMRESInitialGuessStrategy::Zero,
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

    pub fn with_restart(mut self, restart: usize) -> Self {
        self.restart = restart.max(1); // Ensure at least 1
        self
    }

    pub fn with_initial_guess(mut self, strategy: GMRESInitialGuessStrategy) -> Self {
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
            GMRESInitialGuessStrategy::Zero => Vector::from_iter(vec![T::zero(); n]),
            GMRESInitialGuessStrategy::Random => {
                let mut x = vec![T::zero(); n];
                for i in 0..n {
                    x[i] = T::from_f64(((i + 1) as f64 * 0.1).sin() * 0.1);
                }
                Vector::from_iter(x)
            }
            GMRESInitialGuessStrategy::Custom(guess) => {
                if guess.len() == n {
                    Vector::from_iter(guess.data.iter().map(|&v| T::from_f64(v)))
                } else {
                    Vector::from_iter(vec![T::zero(); n])
                }
            }
        }
    }

    // Arnoldi iteration to build Krylov subspace
    fn arnoldi_iteration(
        &self,
        a: &Matrix<T>,
        v1: &Vector<T>,
        m: usize,
    ) -> (Vec<Vector<T>>, Matrix<T>) {
        let n = a.rows;
        let mut v: Vec<Vector<T>> = Vec::with_capacity(m + 1);
        let mut h = Matrix::<T>::new(m + 1, m);

        // Initialize with normalized starting vector
        let v1_norm = self.backend.vec_norm(v1, NormType::L2);
        let eps = T::epsilon();
        let v1_normalized = if v1_norm > eps {
            Vector::from_iter(v1.iter().map(|x| *x / v1_norm).collect::<Vec<T>>())
        } else {
            Vector::from_iter(vec![T::one() / T::from_f64((n as f64).sqrt()); n])
        };
        v.push(v1_normalized);

        for j in 0..m {
            // w = M^{-1} * A * v[j] (with optional preconditioning)
            let av = self.backend.mat_vec_mul(a, &v[j]);
            let w = if let Some(ref prec) = self.preconditioner {
                prec.apply(&av)
            } else {
                av
            };

            // Modified Gram-Schmidt orthogonalization
            let mut w_orth = w;
            for i in 0..=j {
                let h_ij = self.backend.dot(&v[i], &w_orth);
                h.set(i, j, h_ij);
                w_orth = {
                    let tmp = self.backend.vec_scalar_mul(&v[i], -h_ij);
                    self.backend.vec_add(&w_orth, &tmp)
                };
            }

            // Compute next Hessenberg entry
            let w_norm = self.backend.vec_norm(&w_orth, NormType::L2);
            h.set(j + 1, j, w_norm);

            // Check for breakdown
            if w_norm.to_f64() < machine_epsilon() {
                break;
            }

            // Normalize and add to Krylov basis
            let w_normalized =
                Vector::from_iter(w_orth.iter().map(|x| *x / w_norm).collect::<Vec<T>>());
            v.push(w_normalized);
        }

        (v, h)
    }

    // Solve least squares problem: min ||H*y - beta*e1||
    fn solve_least_squares(&self, h: &Matrix<T>, beta: T, m: usize) -> Vector<T> {
        let mut h_copy = Matrix::<T>::new(m + 1, m);
        let mut rhs = vec![T::zero(); m + 1];
        rhs[0] = beta;

        // Copy relevant part of H
        for i in 0..=m {
            for j in 0..m {
                if i < h.rows && j < h.cols {
                    h_copy.set(i, j, h.get(i, j));
                }
            }
        }

        // Apply Givens rotations to transform to upper triangular
        let mut y = vec![T::zero(); m];
        let tol = T::from_f64(machine_epsilon());
        for i in 0..m {
            if i + 1 < rhs.len() && h_copy.get(i + 1, i).abs() > tol {
                let a = h_copy.get(i, i);
                let b = h_copy.get(i + 1, i);
                let r = (a.conj() * a + b.conj() * b).sqrt();

                if r.abs() > tol {
                    let c = a / r;
                    let s = b / r;

                    // Apply rotation to H (complex Givens: first row uses conj)
                    for j in i..m {
                        let h1 = h_copy.get(i, j);
                        let h2 = h_copy.get(i + 1, j);
                        h_copy.set(i, j, c.conj() * h1 + s.conj() * h2);
                        h_copy.set(i + 1, j, -s * h1 + c * h2);
                    }

                    // Apply rotation to RHS
                    let r1 = rhs[i];
                    let r2 = rhs[i + 1];
                    rhs[i] = c.conj() * r1 + s.conj() * r2;
                    rhs[i + 1] = -s * r1 + c * r2;
                }
            }
        }

        // Back substitution
        for i in (0..m).rev() {
            if h_copy.get(i, i).abs() > tol {
                let mut sum = rhs[i];
                for j in (i + 1)..m {
                    sum -= h_copy.get(i, j) * y[j];
                }
                y[i] = sum / h_copy.get(i, i);
            }
        }

        Vector::from_iter(y)
    }
}

impl<T: Scalar> Default for GMRESSolver<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Scalar + Send + Sync> LinearSystemSolver<T> for GMRESSolver<T> {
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
                solver_type: SolverType::Iterative(IterativeSolverType::GMRES),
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
                    solve_time: Duration::from_nanos(0),
                    peak_memory_usage: 0,
                    flops_estimate: 0,
                },
            });
        }

        let n = a.rows;
        let m = self.restart.min(n); // Restart can't exceed matrix size

        // Initialize solution
        let mut x = self.generate_initial_guess(n);

        // Compute initial residual (with optional preconditioning)
        let ax = self.backend.mat_vec_mul(a, &x);
        let r_true = self.backend.vec_subtract(b, &ax);
        let mut r = if let Some(ref prec) = self.preconditioner {
            prec.apply(&r_true)
        } else {
            r_true
        };
        let mut r_norm = self.backend.vec_norm(&r, NormType::L2);

        let initial_residual_norm = r_norm;
        let mut total_iterations = 0;
        let mut convergence_status = ConvergenceStatus::Failed;

        // Check if initial guess is already good enough
        if r_norm.to_f64() < self.tolerance {
            return Ok(SolverResult {
                solution: x.clone(),
                solver_type: SolverType::Iterative(IterativeSolverType::GMRES),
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
                    peak_memory_usage: n * 8 * m, // Approximate memory for Krylov subspace
                    flops_estimate: 0,
                },
            });
        }

        // Main GMRES restart loop
        let max_restarts = self.max_iterations.div_ceil(m); // Ceiling division

        for restart_cycle in 0..max_restarts {
            // Arnoldi iteration to build Krylov subspace
            let (v, h) = self.arnoldi_iteration(a, &r, m);
            let actual_m = v.len() - 1; // Actual dimension of Krylov subspace

            // Solve least squares problem
            let y = self.solve_least_squares(&h, r_norm, actual_m);

            // Update solution: x = x + V * y
            for i in 0..actual_m {
                let yi = y.get(i);
                x = {
                    let tmp = self.backend.vec_scalar_mul(&v[i], yi);
                    self.backend.vec_add(&x, &tmp)
                };
            }

            // Compute new residual (with optional preconditioning)
            let ax_new = self.backend.mat_vec_mul(a, &x);
            let r_true_new = self.backend.vec_subtract(b, &ax_new);
            r = if let Some(ref prec) = self.preconditioner {
                prec.apply(&r_true_new)
            } else {
                r_true_new
            };
            r_norm = self.backend.vec_norm(&r, NormType::L2);

            total_iterations += actual_m;

            // Check convergence
            let relative_residual = r_norm.to_f64() / initial_residual_norm.to_f64();
            if r_norm.to_f64() < self.tolerance || relative_residual < self.tolerance {
                convergence_status = ConvergenceStatus::Converged;
                break;
            }

            // Check for slow convergence
            if restart_cycle > 2 && relative_residual > 0.9 {
                convergence_status = ConvergenceStatus::SlowConvergence;
            }

            // Check for stagnation or divergence
            if r_norm.to_f64() > initial_residual_norm.to_f64() * 10.0 {
                convergence_status = ConvergenceStatus::Failed;
                break;
            }

            // Early breakdown check
            if actual_m < m {
                break;
            }
        }

        // Estimate condition number (rough approximation)
        let condition_estimate = if r_norm > T::zero() && initial_residual_norm > T::zero() {
            let ratio = initial_residual_norm.to_f64() / r_norm.to_f64();
            ratio.log10().max(1.0)
        } else {
            1.0
        };

        // Compute performance metrics
        let flops_estimate = (total_iterations as u64) * (2 * n as u64 * n as u64 + 4 * n as u64);
        let solve_time = start_time.elapsed();

        // Generate stability warnings
        let mut warnings = Vec::new();
        if total_iterations >= self.max_iterations {
            warnings.push(StabilityWarning::IterativeStagnation);
        }
        if r_norm > initial_residual_norm {
            warnings.push(StabilityWarning::LossOfPrecision);
        }

        Ok(SolverResult {
            solution: x.clone(),
            solver_type: SolverType::Iterative(IterativeSolverType::GMRES),
            diagnostics: SolutionDiagnostics {
                residual_norm: r_norm.to_f64(),
                relative_error_estimate: None,
                condition_number_used: Some(condition_estimate),
                effective_rank: Some(n),
                regularization_applied: false,
                regularization_parameter: None,
                iterations: Some(total_iterations),
                convergence_status,
                stability_warnings: warnings,
                iterations_performed: Some(total_iterations),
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
                total_time: solve_time,
                analysis_time: Duration::from_nanos(0),
                decomposition_time: None,
                solve_time,
                peak_memory_usage: n * 8 * (m + 2), // Krylov subspace + working vectors
                flops_estimate,
            },
        })
    }

    fn can_solve(&self, matrix_analysis: &MatrixAnalysis) -> bool {
        // GMRES can handle general non-symmetric matrices
        let props = &matrix_analysis.basic_properties;
        let struct_props = &matrix_analysis.structural_properties;
        let num_props = &matrix_analysis.numerical_properties;

        props.rows == props.cols
            && struct_props.matrix_type == MatrixStructure::Dense
            && num_props.condition_number < 1e14 // Avoid extremely ill-conditioned systems
    }

    fn solver_type(&self) -> SolverType {
        SolverType::Iterative(IterativeSolverType::GMRES)
    }

    fn expected_complexity(&self, matrix_analysis: &MatrixAnalysis) -> f64 {
        let n = matrix_analysis.basic_properties.rows as f64;
        let restart = self.restart as f64;
        let max_iter = self.max_iterations as f64;
        // O(n^2 * restart * iterations)
        n * n * restart * max_iter.min(100.0) // Cap estimated iterations
    }

    fn info(&self) -> SolverInfo {
        SolverInfo {
            name: "GMRES Solver".to_string(),
            description: "Generalized Minimal Residual iterative solver for general systems"
                .to_string(),
            applicable_matrix_types: vec![MatrixStructure::Dense],
            is_iterative: true,
            supports_inplace: false,
            memory_complexity: ComplexityType::Quadratic(0),
            time_complexity: ComplexityType::Cubic(0),
            supports_symmetric: true,
            supports_positive_definite: true,
            supports_general: true,
            numerical_stability: StabilityRating::Good,
        }
    }

    fn complexity_estimate(&self, matrix_size: (usize, usize)) -> ComplexityEstimate {
        let n = matrix_size.0 as f64;
        let restart = self.restart as f64;
        let max_iter = self.max_iterations as f64;
        let ops = n * n * restart * max_iter.min(100.0);
        ComplexityEstimate {
            time_complexity: format!("O(n^2 x restart x iter) ~ {:.2e} operations", ops),
            space_complexity: format!("O(n x restart) ~ {:.2e} elements", n * restart),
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

    fn is_applicable(&self, matrix_analysis: &MatrixAnalysis) -> bool {
        // GMRES is applicable to any square matrix
        matrix_analysis.basic_properties.rows == matrix_analysis.basic_properties.cols
            && matrix_analysis.numerical_properties.condition_number < 1e10
    }

    fn memory_requirement(&self, matrix_size: (usize, usize)) -> usize {
        let n = matrix_size.0;
        let restart = self.restart;
        let base_memory = n * n * 8; // Matrix storage
        let gmres_memory = n * restart * 8 + restart * restart * 8; // Krylov basis + Hessenberg
        base_memory + gmres_memory
    }
}

