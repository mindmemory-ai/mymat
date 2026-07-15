//! Regularization techniques for ill-conditioned and rank-deficient systems

use crate::solvers::interfaces::*;
use crate::utils::numerical_precision::{
    decomposition_tolerance, general_tolerance, machine_epsilon,
};
use crate::DecompositionOps;
use crate::Matrix;
use crate::Vector;

use std::time::Duration;

/// Unified regularization framework for handling ill-conditioned systems
pub struct RegularizationFramework {
    /// Default regularization method
    default_method: RegularizationMethod,
    /// Parameter selection strategy
    parameter_strategy: ParameterSelectionStrategy,
}

/// Available regularization methods
#[derive(Debug, Clone, Copy)]
pub enum RegularizationMethod {
    /// Tikhonov (Ridge) regularization: (A^T*A + λI)x = A^T*b
    Tikhonov,
    /// Truncated SVD regularization
    TruncatedSVD,
    /// Diagonal shift regularization: (A + λI)x = b
    DiagonalShift,
    /// Adaptive Tikhonov with condition-number-based parameter selection
    AdaptiveTikhonov,
    /// Total variation regularization (for specific applications)
    TotalVariation,
}

/// Parameter selection strategies
#[derive(Debug, Clone, Copy)]
pub enum ParameterSelectionStrategy {
    /// Fixed parameter value
    Fixed(f64),
    /// L-curve method
    LCurve,
    /// Generalized cross-validation
    GCV,
    /// Discrepancy principle
    DiscrepancyPrinciple,
    /// Condition number based
    ConditionNumberBased,
}

impl RegularizationFramework {
    pub fn new() -> Self {
        Self {
            default_method: RegularizationMethod::AdaptiveTikhonov,
            parameter_strategy: ParameterSelectionStrategy::ConditionNumberBased,
        }
    }

    pub fn with_method(mut self, method: RegularizationMethod) -> Self {
        self.default_method = method;
        self
    }

    pub fn with_parameter_strategy(mut self, strategy: ParameterSelectionStrategy) -> Self {
        self.parameter_strategy = strategy;
        self
    }

    /// Apply regularization to solve Ax = b
    pub fn solve_regularized(
        &self,
        a: &Matrix,
        b: &Vector,
        condition_number: f64,
    ) -> Result<SolverResult, SolverError> {
        let start_time = std::time::Instant::now();

        // Select regularization parameter
        let lambda = self.select_regularization_parameter(a, b, condition_number)?;

        // Apply the chosen regularization method
        let solution = match self.default_method {
            RegularizationMethod::Tikhonov => self.tikhonov_regularization(a, b, lambda)?,
            RegularizationMethod::TruncatedSVD => {
                self.truncated_svd_regularization(a, b, lambda)?
            }
            RegularizationMethod::DiagonalShift => {
                self.diagonal_shift_regularization(a, b, lambda)?
            }
            RegularizationMethod::AdaptiveTikhonov => {
                self.adaptive_tikhonov_regularization(a, b, condition_number)?
            }
            RegularizationMethod::TotalVariation => {
                self.total_variation_regularization(a, b, lambda)?
            }
        };

        // Calculate residual
        let residual = self.calculate_residual(a, &solution, b);
        let residual_norm = self.vector_norm(&residual);

        let solve_time = start_time.elapsed();
        let _max_iterations = 1000; // Default maximum iterations

        Ok(SolverResult {
            solution,
            solver_type: SolverType::Specialized(SpecializedSolverType::IllConditioned),
            diagnostics: SolutionDiagnostics {
                residual_norm,
                relative_error_estimate: Some(
                    residual_norm / (self.vector_norm(b) + machine_epsilon()),
                ),
                condition_number_used: Some(condition_number),
                effective_rank: None,
                regularization_applied: true,
                regularization_parameter: Some(lambda),
                iterations: Some(0),
                convergence_status: ConvergenceStatus::Converged,
                stability_warnings: if condition_number > 1e12 {
                    vec![StabilityWarning::LargeConditionNumber(condition_number)]
                } else {
                    Vec::new()
                },
                iterations_performed: Some(0),
                condition_number_estimate: Some(condition_number),
                pivot_growth_factor: None,
                backward_error: Some(residual_norm / (self.vector_norm(b) + machine_epsilon())),
                forward_error_estimate: None,
                relative_error: Some(residual_norm / (self.vector_norm(b) + machine_epsilon())),
            },
            performance_metrics: PerformanceMetrics {
                total_time: solve_time,
                analysis_time: Duration::from_millis(0),
                decomposition_time: Some(solve_time),
                solve_time,
                peak_memory_usage: a.rows * a.cols * 8 * 2, // Approximate
                flops_estimate: (a.rows as u64) * (a.cols as u64) * (a.cols as u64),
            },
        })
    }

    /// Select optimal regularization parameter
    fn select_regularization_parameter(
        &self,
        a: &Matrix,
        b: &Vector,
        condition_number: f64,
    ) -> Result<f64, SolverError> {
        match self.parameter_strategy {
            ParameterSelectionStrategy::Fixed(lambda) => Ok(lambda),
            ParameterSelectionStrategy::ConditionNumberBased => {
                Ok(self.condition_number_based_parameter(a, condition_number))
            }
            ParameterSelectionStrategy::LCurve => self.l_curve_parameter_selection(a, b),
            ParameterSelectionStrategy::GCV => self.gcv_parameter_selection(a, b),
            ParameterSelectionStrategy::DiscrepancyPrinciple => {
                Ok(self.discrepancy_principle_parameter(a, b))
            }
        }
    }

    /// Condition number based parameter selection
    fn condition_number_based_parameter(&self, a: &Matrix, condition_number: f64) -> f64 {
        let matrix_norm = self.matrix_frobenius_norm(a);
        let machine_eps = machine_epsilon();

        // NumPy-style parameter selection
        let base_param = machine_eps * matrix_norm;

        if condition_number > 1e15 {
            base_param * 1000.0
        } else if condition_number > 1e12 {
            base_param * 100.0
        } else if condition_number > 1e9 {
            base_param * 10.0
        } else if condition_number > 1e6 {
            base_param * 1.0
        } else {
            base_param * 0.1
        }
    }

    /// Tikhonov regularization: solve (A^T*A + λI)x = A^T*b
    fn tikhonov_regularization(
        &self,
        a: &Matrix,
        b: &Vector,
        lambda: f64,
    ) -> Result<Vector, SolverError> {
        let sqrt_lambda = lambda.sqrt();
        let (m, n) = (a.rows, a.cols);

        // Augmented system: [A; √λ·I] x ≈ [b; 0]
        // Avoids forming A^T·A (which squares the condition number)
        let mut a_aug = Matrix::new(m + n, n);
        for i in 0..m {
            for j in 0..n {
                a_aug.set(i, j, a.get(i, j));
            }
        }
        for i in 0..n {
            a_aug.set(m + i, i, sqrt_lambda);
        }

        let mut b_aug = Vector::new(m + n);
        for i in 0..m {
            b_aug.set(i, b.get(i));
        }

        // QR-based least squares on augmented system
        // TODO(architecture): This directly imports CpuSingleBackend internals.
        // Should inject backend via trait object for multi-backend support.
        use crate::backends::cpu_single::solver_ops::SolverOpsImpl;
        use crate::SolverOps;
        let solver = SolverOpsImpl;
        let x = solver.least_squares(&a_aug, &b_aug).map_err(SolverError::from)?;
        Ok(x)
    }

    /// Truncated SVD regularization
    fn truncated_svd_regularization(
        &self,
        a: &Matrix,
        b: &Vector,
        tolerance: f64,
    ) -> Result<Vector, SolverError> {
        // Simple SVD-based approach (would use optimized SVD in practice)
        let (u, sigma, v) = self.simplified_svd(a)?;

        // Truncate small singular values
        let mut sigma_inv = vec![0.0; sigma.len];
        for i in 0..sigma.len {
            if sigma.data[i] > tolerance {
                sigma_inv[i] = 1.0 / sigma.data[i];
            }
        }

        // Compute solution: x = V * Σ^+ * U^T * b
        let utb = self.matrix_vector_multiply_transpose(&u, b);
        let mut sigma_utb = vec![0.0; sigma_inv.len()];
        for i in 0..sigma_inv.len() {
            sigma_utb[i] = sigma_inv[i] * utb.data[i];
        }

        let solution = self.matrix_vector_multiply(&v, &Vector::from_vec(sigma_utb));
        Ok(solution)
    }

    /// Diagonal shift regularization: solve (A + λI)x = b
    fn diagonal_shift_regularization(
        &self,
        a: &Matrix,
        b: &Vector,
        lambda: f64,
    ) -> Result<Vector, SolverError> {
        let mut shifted_matrix = a.clone();

        // Add diagonal shift
        for i in 0..shifted_matrix.rows.min(shifted_matrix.cols) {
            shifted_matrix.data[i * shifted_matrix.cols + i] += lambda;
        }

        // Solve using simple Gaussian elimination
        self.solve_regularized_system(&shifted_matrix, b)
    }

    /// Adaptive Tikhonov with automatic parameter selection
    fn adaptive_tikhonov_regularization(
        &self,
        a: &Matrix,
        b: &Vector,
        condition_number: f64,
    ) -> Result<Vector, SolverError> {
        let lambda = self.condition_number_based_parameter(a, condition_number);

        // Use multiple parameter values and select best one
        let lambda_candidates = vec![lambda * 0.1, lambda, lambda * 10.0];
        let mut best_solution = Vec::new();
        let mut best_score = f64::INFINITY;

        for &test_lambda in &lambda_candidates {
            if let Ok(candidate_solution) = self.tikhonov_regularization(a, b, test_lambda) {
                let residual = self.calculate_residual(a, &candidate_solution, b);
                let residual_norm = self.vector_norm(&residual);
                let solution_norm = self.vector_norm(&candidate_solution);

                // Simple scoring: balance residual and solution magnitude
                let score = residual_norm + test_lambda * solution_norm * solution_norm;

                if score < best_score {
                    best_score = score;
                    best_solution = candidate_solution.data;
                }
            }
        }

        if best_solution.is_empty() {
            return Err(SolverError::ConvergenceFailed { iterations: 1000 });
        }

        Ok(Vector::from_vec(best_solution))
    }

    /// Total variation regularization (simplified implementation)
    fn total_variation_regularization(
        &self,
        a: &Matrix,
        b: &Vector,
        lambda: f64,
    ) -> Result<Vector, SolverError> {
        // For simplicity, fall back to Tikhonov regularization
        // In practice, this would involve iterative algorithms like ADMM
        self.tikhonov_regularization(a, b, lambda)
    }

    /// L-curve parameter selection (curvature-based)
    fn l_curve_parameter_selection(&self, a: &Matrix, b: &Vector) -> Result<f64, SolverError> {
        let base_lambda = machine_epsilon() * self.matrix_frobenius_norm(a);
        let lambda_values = vec![
            base_lambda * 1e-3,
            base_lambda * 1e-2,
            base_lambda * 1e-1,
            base_lambda,
            base_lambda * 1e1,
            base_lambda * 1e2,
        ];

        // Collect (log_residual, log_solution) pairs
        let mut points: Vec<(f64, f64, f64)> = Vec::new(); // (lambda, xi, eta)
        let floor = 1e-300_f64; // avoid log10(0)
        for &lambda in &lambda_values {
            if let Ok(solution) = self.tikhonov_regularization(a, b, lambda) {
                let residual_norm = self.vector_norm(&self.calculate_residual(a, &solution, b)).max(floor);
                let solution_norm = self.vector_norm(&solution).max(floor);
                points.push((lambda, residual_norm.log10(), solution_norm.log10()));
            }
        }

        if points.is_empty() {
            // No lambda succeeded; use strongest regularization as last resort
            return Ok(*lambda_values.last().unwrap());
        }
        if points.len() < 3 {
            // Not enough points for curvature; use middle successful lambda
            return Ok(points[points.len() / 2].0);
        }

        // Find maximum curvature using 3-point finite differences
        let mut best_lambda = points[points.len() / 2].0;
        let mut best_curvature = 0.0_f64;

        for i in 1..points.len() - 1 {
            let xi_prev = points[i - 1].1;
            let xi_curr = points[i].1;
            let xi_next = points[i + 1].1;
            let eta_prev = points[i - 1].2;
            let eta_curr = points[i].2;
            let eta_next = points[i + 1].2;

            // First and second derivatives via finite differences
            let xi_d1 = (xi_next - xi_prev) / 2.0;
            let eta_d1 = (eta_next - eta_prev) / 2.0;
            let xi_d2 = xi_next - 2.0 * xi_curr + xi_prev;
            let eta_d2 = eta_next - 2.0 * eta_curr + eta_prev;

            // Curvature: κ = |ξ'η'' - ξ''η'| / (ξ'² + η'²)^(3/2)
            let numer = (xi_d1 * eta_d2 - xi_d2 * eta_d1).abs();
            let denom = (xi_d1 * xi_d1 + eta_d1 * eta_d1).powf(1.5);

            if denom > 1e-30 {
                let curvature = numer / denom;
                if curvature > best_curvature {
                    best_curvature = curvature;
                    best_lambda = points[i].0;
                }
            }
        }

        Ok(best_lambda)
    }

    /// Generalized Cross-Validation parameter selection (simplified)
    fn gcv_parameter_selection(&self, a: &Matrix, _b: &Vector) -> Result<f64, SolverError> {
        // Simplified GCV - in practice would compute trace of influence matrix
        let condition_number = self.estimate_condition_number(a);
        Ok(self.condition_number_based_parameter(a, condition_number))
    }

    /// Discrepancy principle parameter selection
    fn discrepancy_principle_parameter(&self, a: &Matrix, b: &Vector) -> f64 {
        let noise_level = self.estimate_noise_level(b);
        let matrix_norm = self.matrix_frobenius_norm(a);
        noise_level * noise_level / matrix_norm
    }

    /// Helper functions
    #[allow(dead_code)]
    fn compute_ata(&self, a: &Matrix) -> Matrix {
        let n = a.cols;
        let mut ata = Matrix::new(n, n);

        for i in 0..n {
            for j in 0..n {
                let mut sum = 0.0;
                for k in 0..a.rows {
                    sum += a.data[k * a.cols + i] * a.data[k * a.cols + j];
                }
                ata.data[i * ata.cols + j] = sum;
            }
        }

        ata
    }

    #[allow(dead_code)]
fn compute_atb(&self, a: &Matrix, b: &Vector) -> Vector {
        let mut atb = vec![0.0; a.cols];

        for i in 0..a.cols {
            for j in 0..a.rows {
                atb[i] += a.data[j * a.cols + i] * b.data[j];
            }
        }

        Vector::from_vec(atb)
    }

    fn solve_regularized_system(
        &self,
        matrix: &Matrix,
        rhs: &Vector,
    ) -> Result<Vector, SolverError> {
        // Simple Gaussian elimination with partial pivoting
        let mut aug_matrix = matrix.clone();
        let mut solution = rhs.clone();
        let n = matrix.rows;

        // Forward elimination
        for i in 0..n {
            // Find pivot
            let mut max_row = i;
            for k in (i + 1)..n {
                if aug_matrix.data[k * n + i].abs() > aug_matrix.data[max_row * n + i].abs() {
                    max_row = k;
                }
            }

            // Swap rows
            if max_row != i {
                for j in 0..n {
                    aug_matrix.data.swap(i * n + j, max_row * n + j);
                }
                solution.data.swap(i, max_row);
            }

            // Check for zero pivot
            if aug_matrix.data[i * n + i].abs() < decomposition_tolerance() {
                return Err(SolverError::SingularMatrix);
            }

            // Eliminate column
            for k in (i + 1)..n {
                let factor = aug_matrix.data[k * n + i] / aug_matrix.data[i * n + i];
                for j in i..n {
                    aug_matrix.data[k * n + j] -= factor * aug_matrix.data[i * n + j];
                }
                solution.data[k] -= factor * solution.data[i];
            }
        }

        // Back substitution
        for i in (0..n).rev() {
            for j in (i + 1)..n {
                solution.data[i] -= aug_matrix.data[i * n + j] * solution.data[j];
            }
            solution.data[i] /= aug_matrix.data[i * n + i];
        }

        Ok(solution)
    }

    fn simplified_svd(&self, a: &Matrix) -> Result<(Matrix, Vector, Matrix), SolverError> {
        use crate::backends::cpu_single::decomposition_ops::DecompositionOpsImpl;

        let (u, sigma_mat, v) = DecompositionOpsImpl.svd(a);

        // Validate SVD result (svd() returns a tuple, not Result — check for NaN/Inf)
        let min_dim = sigma_mat.rows.min(sigma_mat.cols);
        for i in 0..min_dim {
            if !sigma_mat.get(i, i).is_finite() {
                return Err(SolverError::NumericalInstability {
                    reason: "SVD produced non-finite singular values".into(),
                });
            }
        }

        // Extract diagonal from sigma matrix into a vector
        let mut sigma_vec = Vector::new(min_dim);
        for i in 0..min_dim {
            sigma_vec.data[i] = sigma_mat.get(i, i);
        }

        Ok((u, sigma_vec, v))
    }

    fn matrix_vector_multiply(&self, matrix: &Matrix, vector: &Vector) -> Vector {
        let mut result = vec![0.0; matrix.rows];
        for i in 0..matrix.rows {
            for j in 0..matrix.cols.min(vector.data.len()) {
                result[i] += matrix.data[i * matrix.cols + j] * vector.data[j];
            }
        }
        Vector::from_vec(result)
    }

    fn matrix_vector_multiply_transpose(&self, matrix: &Matrix, vector: &Vector) -> Vector {
        let mut result = vec![0.0; matrix.cols];
        for i in 0..matrix.cols {
            for j in 0..matrix.rows {
                result[i] += matrix.data[j * matrix.cols + i] * vector.data[j];
            }
        }
        Vector::from_vec(result)
    }

    fn calculate_residual(&self, a: &Matrix, x: &Vector, b: &Vector) -> Vector {
        let ax = self.matrix_vector_multiply(a, x);
        let mut residual = vec![0.0; b.len];
        for i in 0..b.len {
            residual[i] = b.data[i] - ax.data[i];
        }
        Vector::from_vec(residual)
    }

    fn vector_norm(&self, v: &Vector) -> f64 {
        v.data.iter().map(|x| x * x).sum::<f64>().sqrt()
    }

    fn matrix_frobenius_norm(&self, m: &Matrix) -> f64 {
        let mut sum: f64 = 0.0;
        for i in 0..m.rows {
            for j in 0..m.cols {
                let val = m.data[i * m.cols + j];
                sum += val * val;
            }
        }
        sum.sqrt()
    }

    fn estimate_condition_number(&self, a: &Matrix) -> f64 {
        // Simple estimation based on diagonal elements
        let mut max_diag: f64 = 0.0;
        let mut min_diag = f64::INFINITY;

        for i in 0..a.rows.min(a.cols) {
            let val = a.data[i * a.cols + i].abs();
            if val > general_tolerance() {
                max_diag = max_diag.max(val);
                min_diag = min_diag.min(val);
            }
        }

        if min_diag > 0.0 && min_diag.is_finite() {
            max_diag / min_diag
        } else {
            f64::INFINITY
        }
    }

    fn estimate_noise_level(&self, b: &Vector) -> f64 {
        // Simple noise estimation - in practice would be more sophisticated
        let b_norm = self.vector_norm(b);
        b_norm * machine_epsilon() * (b.len as f64).sqrt()
    }
}

impl Default for RegularizationFramework {
    fn default() -> Self {
        Self::new()
    }
}
