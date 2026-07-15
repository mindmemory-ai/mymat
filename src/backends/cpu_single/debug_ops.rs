use crate::{
    backends::cpu_single::{matrix_props::MatrixPropsImpl, solver_ops::SolverOpsImpl},
    utils::numerical_precision::*,
    DebugOps, Matrix, MatrixProps, Scalar, Vector,
};
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct DebugOpsImpl;

impl<T: Scalar> DebugOps<T> for DebugOpsImpl {
    fn residual_error(&self, a: &Matrix<T>, x: &Vector<T>, b: &Vector<T>) -> T {
        let solver = SolverOpsImpl;
        let ax = solver.mat_vec_mul(a, x);

        let mut error = T::zero();
        for i in 0..b.len {
            let diff = ax.get(i) - b.get(i);
            error += diff.conj() * diff;
        }

        error.sqrt()
    }

    fn backward_error(&self, a: &Matrix<T>, x: &Vector<T>, b: &Vector<T>) -> T {
        let residual = self.residual_error(a, x, b);
        let props = MatrixPropsImpl;
        let a_norm = props.frobenius_norm(a);
        let x_norm = self.vec_norm(x);
        let b_norm = self.vec_norm(b);

        residual / (a_norm * x_norm + b_norm)
    }

    fn condition_warning(&self, a: &Matrix<T>, threshold: T) -> Option<String> {
        let props = MatrixPropsImpl;
        let cond_num = props.condition_number(a);

        if cond_num > threshold {
            Some(format!(
                "Warning: Matrix is ill-conditioned with condition number {:.2e}. \
                Results may be inaccurate. Consider using regularization or iterative refinement.",
                cond_num.to_f64()
            ))
        } else {
            None
        }
    }

    fn convergence_history(&self, residuals: &[T]) -> ConvergenceInfo {
        if residuals.is_empty() {
            return ConvergenceInfo {
                converged: false,
                iterations: 0,
                final_residual: 0.0,
                convergence_rate: 0.0,
            };
        }

        let iterations = residuals.len();
        let final_residual = residuals[iterations - 1].to_f64();
        let converged = is_iterative_zero(final_residual);

        let convergence_rate = if iterations >= 2 {
            let initial_residual = residuals[0].to_f64();
            if initial_residual > 0.0 {
                (final_residual / initial_residual).powf(1.0 / (iterations - 1) as f64)
            } else {
                0.0
            }
        } else {
            0.0
        };

        ConvergenceInfo {
            converged,
            iterations,
            final_residual,
            convergence_rate,
        }
    }

    fn runtime_stats(&self) -> RuntimeStats {
        RuntimeStats {
            peak_memory_mb: 0.0,
            total_flops: 0,
            cache_hits: 0,
            cache_misses: 0,
        }
    }

    fn verify_decomposition(
        &self,
        original: &Matrix<T>,
        factors: &[&Matrix<T>],
        decomp_type: DecompositionType,
    ) -> T {
        match decomp_type {
            DecompositionType::LU => {
                if factors.len() != 2 {
                    return T::from_f64(f64::INFINITY);
                }
                let l = factors[0];
                let u = factors[1];
                let reconstructed = self.mat_mul(l, u);
                self.matrix_diff_norm(original, &reconstructed)
            }
            DecompositionType::QR => {
                if factors.len() != 2 {
                    return T::from_f64(f64::INFINITY);
                }
                let q = factors[0];
                let r = factors[1];
                let reconstructed = self.mat_mul(q, r);
                self.matrix_diff_norm(original, &reconstructed)
            }
            DecompositionType::Cholesky => {
                if factors.len() != 1 {
                    return T::from_f64(f64::INFINITY);
                }
                let l = factors[0];
                let lt = self.transpose(l);
                let reconstructed = self.mat_mul(l, &lt);
                self.matrix_diff_norm(original, &reconstructed)
            }
            DecompositionType::SVD => {
                if factors.len() != 3 {
                    return T::from_f64(f64::INFINITY);
                }
                let u = factors[0];
                let sigma = factors[1];
                let v = factors[2];

                let vt = self.transpose(v);
                let temp = self.mat_mul(sigma, &vt);
                let reconstructed = self.mat_mul(u, &temp);
                self.matrix_diff_norm(original, &reconstructed)
            }
            DecompositionType::Eigen => {
                if factors.len() != 2 {
                    return T::from_f64(f64::INFINITY);
                }
                let v = factors[0];
                let lambda = factors[1];

                let solver = SolverOpsImpl;
                let v_inv = solver.pseudoinverse(v);

                let temp = self.mat_mul(lambda, &v_inv);
                let reconstructed = self.mat_mul(v, &temp);
                self.matrix_diff_norm(original, &reconstructed)
            }
        }
    }

    fn benchmark_operation<F>(&self, operation: F, name: &str) -> BenchmarkResult
    where
        F: FnOnce(),
    {
        let start_time = Instant::now();
        operation();
        let duration = start_time.elapsed();

        BenchmarkResult {
            operation_name: name.to_string(),
            execution_time_ms: duration.as_millis() as f64,
            memory_used_mb: 0.0,
            flop_count: 0,
            flops_per_second: 0.0,
        }
    }

    fn matrix_profile(&self, a: &Matrix<T>) -> MatrixProfile {
        let props = MatrixPropsImpl;

        MatrixProfile {
            shape: (a.rows, a.cols),
            condition_number: props.condition_number(a).to_f64(),
            rank: props.rank(a),
            determinant: if a.rows == a.cols {
                Some(props.determinant(a).to_f64())
            } else {
                None
            },
            trace: if a.rows == a.cols {
                Some(props.trace(a).to_f64())
            } else {
                None
            },
            frobenius_norm: props.frobenius_norm(a).to_f64(),
            spectral_norm: props.spectral_norm(a).to_f64(),
            max_norm: props.max_norm(a).to_f64(),
            is_symmetric: a.rows == a.cols && props.is_symmetric(a),
            is_positive_definite: a.rows == a.cols && props.is_positive_definite(a),
            is_orthogonal: a.rows == a.cols && props.is_orthogonal(a),
            is_diagonal: props.is_diagonal(a),
            is_sparse: props.is_sparse(a, T::from_f64(0.9)),
            sparsity_ratio: self.compute_sparsity_ratio(a),
        }
    }

    fn error_analysis(&self, computed: &Vector<T>, exact: &Vector<T>) -> ErrorAnalysis {
        assert_eq!(computed.len, exact.len, "Vectors must have same length");

        let n = computed.len;
        let mut absolute_errors = Vec::new();
        let mut relative_errors = Vec::new();

        let mut max_abs_error = 0.0f64;
        let mut max_rel_error = 0.0f64;
        let mut sum_abs_error = 0.0;
        let mut sum_rel_error = 0.0;

        for i in 0..n {
            let abs_error = (computed.get(i) - exact.get(i)).abs().to_f64();
            let rel_error = if !is_decomposition_zero(exact.get(i).to_f64()) {
                abs_error / exact.get(i).abs().to_f64()
            } else {
                abs_error
            };

            absolute_errors.push(abs_error);
            relative_errors.push(rel_error);

            max_abs_error = max_abs_error.max(abs_error);
            max_rel_error = max_rel_error.max(rel_error);
            sum_abs_error += abs_error;
            sum_rel_error += rel_error;
        }

        let mean_abs_error = sum_abs_error / n as f64;
        let mean_rel_error = sum_rel_error / n as f64;

        let rms_abs_error = (absolute_errors.iter().map(|e| e * e).sum::<f64>() / n as f64).sqrt();
        let rms_rel_error = (relative_errors.iter().map(|e| e * e).sum::<f64>() / n as f64).sqrt();

        ErrorAnalysis {
            max_absolute_error: max_abs_error,
            max_relative_error: max_rel_error,
            mean_absolute_error: mean_abs_error,
            mean_relative_error: mean_rel_error,
            rms_absolute_error: rms_abs_error,
            rms_relative_error: rms_rel_error,
            infinity_norm_error: max_abs_error,
            two_norm_error: rms_abs_error * (n as f64).sqrt(),
        }
    }

    fn stability_check(&self, a: &Matrix<T>, perturbation_size: T) -> StabilityReport {
        let props = MatrixPropsImpl;
        let original_cond = props.condition_number(a).to_f64();

        let mut perturbed = a.clone();
        for i in 0..a.rows {
            for j in 0..a.cols {
                let perturbation =
                    T::from_f64(perturbation_size.to_f64() * (rand::random::<f64>() - 0.5));
                perturbed.set(i, j, a.get(i, j) + perturbation);
            }
        }

        let perturbed_cond = props.condition_number(&perturbed).to_f64();
        let cond_ratio = perturbed_cond / original_cond;

        let is_stable = cond_ratio < 10.0;

        let recommendation = if is_stable {
            "Matrix appears numerically stable for this perturbation level.".to_string()
        } else {
            format!(
                "Matrix may be numerically unstable. Condition number increased by factor of {:.2}. \
                Consider using higher precision or regularization.",
                cond_ratio
            )
        };

        StabilityReport {
            is_stable,
            original_condition: original_cond,
            perturbed_condition: perturbed_cond,
            condition_ratio: cond_ratio,
            perturbation_level: perturbation_size.to_f64(),
            recommendation,
        }
    }
}

// Helper methods for DebugOpsImpl
impl DebugOpsImpl {
    fn vec_norm<T: Scalar>(&self, v: &Vector<T>) -> T {
        let sum: T = v.data.iter().map(|x| (*x).conj() * *x).sum();
        sum.sqrt()
    }

    fn mat_mul<T: Scalar>(&self, a: &Matrix<T>, b: &Matrix<T>) -> Matrix<T> {
        assert_eq!(a.cols, b.rows);
        let mut result = Matrix::new(a.rows, b.cols);
        for i in 0..a.rows {
            for j in 0..b.cols {
                let mut sum = T::zero();
                for k in 0..a.cols {
                    sum += a.get(i, k) * b.get(k, j);
                }
                result.set(i, j, sum);
            }
        }
        result
    }

    fn transpose<T: Scalar>(&self, a: &Matrix<T>) -> Matrix<T> {
        let mut result = Matrix::new(a.cols, a.rows);
        for i in 0..a.rows {
            for j in 0..a.cols {
                result.set(j, i, a.get(i, j));
            }
        }
        result
    }

    fn matrix_diff_norm<T: Scalar>(&self, a: &Matrix<T>, b: &Matrix<T>) -> T {
        assert_eq!(a.rows, b.rows);
        assert_eq!(a.cols, b.cols);

        let mut sum = T::zero();
        for i in 0..a.rows {
            for j in 0..a.cols {
                let diff = a.get(i, j) - b.get(i, j);
                sum += diff.conj() * diff;
            }
        }

        sum.sqrt()
    }

    fn compute_sparsity_ratio<T: Scalar>(&self, a: &Matrix<T>) -> f64 {
        let total_elements = a.rows * a.cols;
        let mut zero_count = 0;

        let tolerance = decomposition_tolerance();
        for i in 0..a.rows {
            for j in 0..a.cols {
                if a.get(i, j).abs().to_f64() < tolerance {
                    zero_count += 1;
                }
            }
        }

        zero_count as f64 / total_elements as f64
    }
}

// Supporting data structures for debug operations
#[derive(Debug, Clone)]
pub struct ConvergenceInfo {
    pub converged: bool,
    pub iterations: usize,
    pub final_residual: f64,
    pub convergence_rate: f64,
}

#[derive(Debug, Clone)]
pub struct RuntimeStats {
    pub peak_memory_mb: f64,
    pub total_flops: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
}

#[derive(Debug, Clone)]
pub enum DecompositionType {
    LU,
    QR,
    Cholesky,
    SVD,
    Eigen,
}

#[derive(Debug, Clone)]
pub struct BenchmarkResult {
    pub operation_name: String,
    pub execution_time_ms: f64,
    pub memory_used_mb: f64,
    pub flop_count: u64,
    pub flops_per_second: f64,
}

#[derive(Debug, Clone)]
pub struct MatrixProfile {
    pub shape: (usize, usize),
    pub condition_number: f64,
    pub rank: usize,
    pub determinant: Option<f64>,
    pub trace: Option<f64>,
    pub frobenius_norm: f64,
    pub spectral_norm: f64,
    pub max_norm: f64,
    pub is_symmetric: bool,
    pub is_positive_definite: bool,
    pub is_orthogonal: bool,
    pub is_diagonal: bool,
    pub is_sparse: bool,
    pub sparsity_ratio: f64,
}

#[derive(Debug, Clone)]
pub struct ErrorAnalysis {
    pub max_absolute_error: f64,
    pub max_relative_error: f64,
    pub mean_absolute_error: f64,
    pub mean_relative_error: f64,
    pub rms_absolute_error: f64,
    pub rms_relative_error: f64,
    pub infinity_norm_error: f64,
    pub two_norm_error: f64,
}

#[derive(Debug, Clone)]
pub struct StabilityReport {
    pub is_stable: bool,
    pub original_condition: f64,
    pub perturbed_condition: f64,
    pub condition_ratio: f64,
    pub perturbation_level: f64,
    pub recommendation: String,
}
