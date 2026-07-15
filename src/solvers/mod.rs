//! MyMat Linear system solvers module for MyMat
//!
//! This module provides a comprehensive set of linear algebra solvers designed for
//! robustness, numerical stability, and performance across a wide range of matrix types
//! and conditions.

use crate::Matrix;
use crate::Scalar;
use crate::Vector;

pub mod analysis;
pub mod common;
pub mod direct;
pub mod interfaces;
pub mod iterative;
pub mod preconditioners;
pub mod regularization;
pub mod router;
#[cfg(test)]
pub mod tests;

// Re-export key interfaces for public API
pub use analysis::MatrixAnalyzer;
pub use interfaces::*;
pub use preconditioners::{
    IC0Preconditioner, ILU0Preconditioner, JacobiPreconditioner, Preconditioner, SORPreconditioner,
};
pub use regularization::RegularizationFramework;
pub use router::SolverRouter;

/// Main linear solver interface - provides unified access to all solver algorithms
/// This is the primary entry point for the MyMat solver system
pub struct LinearSolver<T: Scalar + Send + Sync = f64> {
    /// Intelligent solver router for automatic solver selection
    router: SolverRouter<T>,
    /// Matrix analyzer for determining optimal strategies
    analyzer: MatrixAnalyzer,
    /// Regularization framework for ill-conditioned systems
    regularizer: RegularizationFramework,
    /// User preferences and configuration
    preferences: SolverPreferences,
}

impl<T: Scalar + Send + Sync> LinearSolver<T> {
    /// Create a new LinearSolver with default settings
    pub fn new() -> Self {
        Self {
            router: SolverRouter::new(),
            analyzer: MatrixAnalyzer::new(),
            regularizer: RegularizationFramework::new(),
            preferences: SolverPreferences::default(),
        }
    }

    /// Create LinearSolver with custom preferences
    pub fn with_preferences(preferences: SolverPreferences) -> Self {
        Self {
            router: SolverRouter::new().with_preferences(preferences.clone()),
            analyzer: MatrixAnalyzer::new(),
            regularizer: RegularizationFramework::new(),
            preferences,
        }
    }

    /// Set default tolerance for all operations
    pub fn with_tolerance(mut self, tolerance: f64) -> Self {
        // f64-specific; use SolverOps<T> for generic
        self.preferences.tolerance = Some(tolerance);
        self.router = self.router.with_preferences(self.preferences.clone());
        self
    }

    /// Configure preference for numerical stability vs performance
    pub fn set_tolerance(&mut self, tolerance: f64) {
        self.preferences.tolerance = Some(tolerance);
        self.router = SolverRouter::new().with_preferences(self.preferences.clone());
    }

    /// Set accuracy preference
    pub fn prefer_accuracy(&mut self, prefer: bool) {
        self.preferences.require_high_accuracy = prefer;
    }

    /// Set maximum iterations
    pub fn set_max_iterations(&mut self, max_iter: usize) {
        self.preferences.max_iterations = Some(max_iter);
    }

    /// Solve linear system Ax = b using intelligent automatic solver selection.
    ///
    /// For `T = f64`: full support including analysis and regularization.
    /// For `T = Complex64`: analysis and regularization use lossy f64 conversion
    /// (magnitude only — phase information is lost). For best Complex64 results,
    /// use individual solver structs directly (e.g., `GMRESSolver::<Complex64>::new()`).
    pub fn solve(&self, a: &Matrix<T>, b: &Vector<T>) -> Result<SolverResult<T>, SolverError> {
        // Input validation
        if a.rows != b.len {
            return Err(SolverError::IncompatibleDimensions {
                message: format!("Matrix rows ({}) != vector length ({})", a.rows, b.len),
            });
        }

        if a.rows == 0 || a.cols == 0 {
            return Ok(SolverResult {
                solution: Vector::new(a.cols),
                diagnostics: SolutionDiagnostics {
                    residual_norm: 0.0,
                    relative_error_estimate: None,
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
                    backward_error: None,
                    forward_error_estimate: None,
                    relative_error: None,
                },
                performance_metrics: PerformanceMetrics {
                    total_time: std::time::Duration::from_secs(0),
                    analysis_time: std::time::Duration::from_secs(0),
                    decomposition_time: None,
                    solve_time: std::time::Duration::from_secs(0),
                    peak_memory_usage: 0,
                    flops_estimate: 0,
                },
                solver_type: SolverType::Direct(DirectSolverType::LU),
            });
        }

        // Analyze matrix to determine optimal solver strategy (convert to f64 for analysis)
        let a_f64 = Matrix::from_raw_parts(a.rows, a.cols, a.data.iter().map(|x| x.to_f64()).collect());
        let analysis = self.analyzer.analyze(&a_f64)?;

        // Check if regularization is needed for ill-conditioned systems
        if analysis.numerical_properties.condition_number > 1e12
            || analysis.numerical_properties.rank
                < analysis
                    .basic_properties
                    .rows
                    .min(analysis.basic_properties.cols)
        {
            // Regularization works in f64; convert input and result
            let b_f64 = Vector::from_vec(b.data.iter().map(|x| x.to_f64()).collect());
            let reg_result = self.regularizer.solve_regularized(
                &a_f64,
                &b_f64,
                analysis.numerical_properties.condition_number,
            )?;
            return Ok(SolverResult {
                solution: Vector::from_vec(reg_result.solution.data.iter().map(|&x| T::from_f64(x)).collect()),
                diagnostics: reg_result.diagnostics,
                performance_metrics: reg_result.performance_metrics,
                solver_type: reg_result.solver_type,
            });
        }

        // Route to appropriate solver using intelligent selection
        self.router.solve(a, b)
    }

    /// Get solver recommendation with detailed explanation
    pub fn recommend_solver(&self, a: &Matrix<T>) -> Result<SolverRecommendation, SolverError> {
        self.router.recommend_solver(a)
    }

    /// Get list of compatible solvers for the given matrix
    pub fn get_compatible_solvers(&self, a: &Matrix<T>) -> Result<Vec<SolverType>, SolverError> {
        self.router.get_compatible_solvers(a)
    }

    /// Analyze matrix properties for diagnostic purposes
    pub fn analyze_matrix(&self, a: &Matrix<T>) -> Result<MatrixAnalysis, SolverError> {
        let a_f64 = Matrix::from_raw_parts(a.rows, a.cols, a.data.iter().map(|x| x.to_f64()).collect());
        self.analyzer.analyze(&a_f64)
    }

    /// Solve using a specific solver type (bypasses automatic selection)
    pub fn solve_with_solver(
        &self,
        a: &Matrix<T>,
        b: &Vector<T>,
        solver_type: SolverType,
    ) -> Result<SolverResult<T>, SolverError> {
        use crate::solvers::direct::*;
        use crate::solvers::iterative::*;

        match solver_type {
            SolverType::Direct(DirectSolverType::LU) => {
                let solver = LUDirectSolver::<T>::new();
                solver.solve(a, b)
            }
            SolverType::Direct(DirectSolverType::QR) => {
                let solver = QRDirectSolver::<T>::new();
                solver.solve(a, b)
            }
            SolverType::Direct(DirectSolverType::SVD) => {
                let solver = SVDDirectSolver::<T>::new();
                solver.solve(a, b)
            }
            SolverType::Direct(DirectSolverType::Cholesky) => {
                let solver = CholeskyDirectSolver::<T>::new();
                solver.solve(a, b)
            }
            SolverType::Iterative(IterativeSolverType::CG) => {
                let solver = ConjugateGradientSolver::<T>::new();
                solver.solve(a, b)
            }
            SolverType::Iterative(IterativeSolverType::GMRES) => {
                let solver = GMRESSolver::<T>::new();
                solver.solve(a, b)
            }
            SolverType::Iterative(IterativeSolverType::BiCGSTAB) => {
                let solver = BiCGStabSolver::<T>::new();
                solver.solve(a, b)
            }
            _ => {
                // Fallback: convert to f64 for analysis/regularization
                let a_f64 = Matrix::from_raw_parts(a.rows, a.cols, a.data.iter().map(|x| x.to_f64()).collect());
                let b_f64 = Vector::from_vec(b.data.iter().map(|x| x.to_f64()).collect());
                let condition_number = self.analyzer.analyze(&a_f64)?.numerical_properties.condition_number;
                let reg_result = self.regularizer.solve_regularized(&a_f64, &b_f64, condition_number)?;
                Ok(SolverResult {
                    solution: Vector::from_vec(reg_result.solution.data.iter().map(|&x| T::from_f64(x)).collect()),
                    diagnostics: reg_result.diagnostics,
                    performance_metrics: reg_result.performance_metrics,
                    solver_type: reg_result.solver_type,
                })
            }
        }
    }

    /// Solve with regularization using specific method
    pub fn solve_regularized(
        &self,
        a: &Matrix<T>,
        b: &Vector<T>,
        method: regularization::RegularizationMethod,
    ) -> Result<SolverResult<T>, SolverError> {
        let a_f64 = Matrix::from_raw_parts(a.rows, a.cols, a.data.iter().map(|x| x.to_f64()).collect());
        let b_f64 = Vector::from_vec(b.data.iter().map(|x| x.to_f64()).collect());
        let regularizer = RegularizationFramework::new().with_method(method);
        let condition_number = self.analyzer.analyze(&a_f64)?.numerical_properties.condition_number;
        let reg_result = regularizer.solve_regularized(&a_f64, &b_f64, condition_number)?;
        Ok(SolverResult {
            solution: Vector::from_vec(reg_result.solution.data.iter().map(|&x| T::from_f64(x)).collect()),
            diagnostics: reg_result.diagnostics,
            performance_metrics: reg_result.performance_metrics,
            solver_type: reg_result.solver_type,
        })
    }
}

impl Default for LinearSolver {
    fn default() -> Self {
        Self::new()
    }
}

// Backward compatibility layer for legacy API
impl<T: Scalar + Send + Sync> LinearSolver<T> {
    /// Legacy solve method that returns the old result format
    pub fn solve_legacy(&self, a: &Matrix<T>, b: &Vector<T>) -> LegacySolverResult {
        match self.solve(a, b) {
            Ok(result) => LegacySolverResult {
                solution: Vector::from_vec(result.solution.data.iter().map(|x| x.to_f64()).collect()),
                convergence_info: LegacyConvergenceInfo {
                    converged: result.diagnostics.convergence_status
                        == ConvergenceStatus::Converged,
                    iterations: result.diagnostics.iterations.unwrap_or(0),
                    final_residual: result.diagnostics.residual_norm,
                    solver_used: format!("{:?}", result.solver_type),
                    error_message: None,
                },
                performance_info: PerformanceInfo {
                    solve_time_ms: result.performance_metrics.solve_time.as_millis() as f64,
                    memory_used_mb: result.performance_metrics.peak_memory_usage as f64
                        / (1024.0 * 1024.0),
                    condition_number_estimate: result.diagnostics.condition_number_used,
                },
            },
            Err(error) => LegacySolverResult {
                solution: Vector::from_vec(vec![0.0; a.cols]),
                convergence_info: LegacyConvergenceInfo {
                    converged: false,
                    iterations: 0,
                    final_residual: f64::INFINITY,
                    solver_used: "Error".to_string(),
                    error_message: Some(format!("{:?}", error)),
                },
                performance_info: PerformanceInfo {
                    solve_time_ms: 0.0,
                    memory_used_mb: 0.0,
                    condition_number_estimate: None,
                },
            },
        }
    }
}

// Legacy result structures for backward compatibility
#[derive(Debug, Clone)]
pub struct LegacySolverResult {
    pub solution: Vector,
    pub convergence_info: LegacyConvergenceInfo,
    pub performance_info: PerformanceInfo,
}

#[derive(Debug, Clone)]
pub struct LegacyConvergenceInfo {
    pub converged: bool,
    pub iterations: usize,
    pub final_residual: f64,
    pub solver_used: String,
    pub error_message: Option<String>,
}

#[derive(Debug, Clone)]
pub struct PerformanceInfo {
    pub solve_time_ms: f64,
    pub memory_used_mb: f64,
    pub condition_number_estimate: Option<f64>,
}

// SolverResult is re-exported from interfaces via `pub use interfaces::*`
