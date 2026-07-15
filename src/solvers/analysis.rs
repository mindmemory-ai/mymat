//! Matrix analysis module for intelligent solver selection

use crate::Matrix;

use crate::solvers::interfaces::{
    self, AnalysisError, BasicMatrixProperties, MatrixAnalysis, MatrixStructure,
    NumericalProperties, SolverError, StabilityLevel, StructuralProperties,
};
use crate::utils::numerical_precision::{
    general_tolerance, machine_epsilon, rank_tolerance, sparse_tolerance,
};

/// Matrix analyzer for determining optimal solver strategies
pub struct MatrixAnalyzer {
    /// Cache analysis results to avoid recomputation
    cache_enabled: bool,
}

impl MatrixAnalyzer {
    pub fn new() -> Self {
        Self {
            cache_enabled: true,
        }
    }

    pub fn with_cache(mut self, enable_cache: bool) -> Self {
        self.cache_enabled = enable_cache;
        self
    }

    /// Analyze matrix to determine optimal solver strategy
    pub fn analyze(&self, matrix: &Matrix) -> Result<MatrixAnalysis, SolverError> {
        let basic_props = self.analyze_basic_properties(matrix);
        let structural_props = self.analyze_structural_properties(matrix)?;
        let numerical_props = self.analyze_numerical_properties(matrix)?;

        Ok(MatrixAnalysis {
            basic_properties: basic_props,
            structural_properties: structural_props,
            numerical_properties: numerical_props,
            analysis_timestamp: std::time::SystemTime::now(),
        })
    }

    /// Analyze basic matrix properties (dimensions, sparsity, etc.)
    fn analyze_basic_properties(&self, matrix: &Matrix) -> BasicMatrixProperties {
        let rows = matrix.rows;
        let cols = matrix.cols;
        let total_elements = rows * cols;

        // Count non-zero elements
        let mut nonzero_count = 0;
        let mut max_abs_element: f64 = 0.0;
        let mut min_abs_nonzero = f64::INFINITY;

        for i in 0..rows {
            for j in 0..cols {
                let val = matrix.get(i, j).abs();
                if val > sparse_tolerance() {
                    nonzero_count += 1;
                    max_abs_element = max_abs_element.max(val);
                    min_abs_nonzero = min_abs_nonzero.min(val);
                }
            }
        }

        let sparsity_ratio = if total_elements > 0 {
            1.0 - (nonzero_count as f64 / total_elements as f64)
        } else {
            0.0
        };

        // Element magnitude spread
        let element_magnitude_spread = if min_abs_nonzero.is_finite() && min_abs_nonzero > 0.0 {
            max_abs_element / min_abs_nonzero
        } else {
            1.0
        };

        BasicMatrixProperties {
            rows,
            cols,
            is_square: rows == cols,
            nnz: nonzero_count,
            sparsity_ratio,
            nonzero_elements: nonzero_count,
            max_element_magnitude: max_abs_element,
            element_magnitude_spread,
        }
    }

    /// Analyze structural properties (symmetry, definiteness, etc.)
    fn analyze_structural_properties(
        &self,
        matrix: &Matrix,
    ) -> Result<StructuralProperties, SolverError> {
        let is_square = matrix.rows == matrix.cols;
        let is_symmetric = if is_square {
            self.check_symmetry(matrix)
        } else {
            false
        };

        let matrix_type = self.classify_matrix_type(matrix);
        let _has_diagonal_dominance = if is_square {
            self.check_diagonal_dominance(matrix)
        } else {
            false
        };

        // Band structure analysis
        let (lower_bandwidth, upper_bandwidth) = self.analyze_bandwidth(matrix);

        // Calculate sparsity ratio
        let total_elements = matrix.rows * matrix.cols;
        let mut nonzero_count = 0;
        for i in 0..matrix.rows {
            for j in 0..matrix.cols {
                if matrix.get(i, j).abs() > general_tolerance() {
                    nonzero_count += 1;
                }
            }
        }
        let sparsity_ratio = 1.0 - (nonzero_count as f64 / total_elements as f64);

        // Check positive definiteness for symmetric matrices via Cholesky attempt
        let is_positive_definite = if is_symmetric {
            self.check_positive_definiteness(matrix)
        } else {
            false
        };

        Ok(StructuralProperties {
            matrix_type,
            is_symmetric,
            is_positive_definite,
            is_diagonal: self.is_diagonal(matrix),
            is_triangular: self.is_upper_triangular(matrix) || self.is_lower_triangular(matrix),
            sparsity_ratio,
            bandwidth: if lower_bandwidth.max(upper_bandwidth) < matrix.rows {
                Some(lower_bandwidth.max(upper_bandwidth))
            } else {
                None
            },
        })
    }

    /// Analyze numerical properties (condition number, rank, etc.)
    fn analyze_numerical_properties(
        &self,
        matrix: &Matrix,
    ) -> Result<NumericalProperties, SolverError> {
        let condition_number = self.estimate_condition_number(matrix)?;
        let rank = self.estimate_rank(matrix)?;
        let determinant = if matrix.rows == matrix.cols && matrix.rows <= 10 {
            Some(self.compute_determinant(matrix))
        } else {
            None // Too expensive for large matrices
        };

        // Spectral properties (for small matrices)
        let (min_eigenvalue_estimate, max_eigenvalue_estimate) =
            if matrix.rows == matrix.cols && matrix.rows <= 20 {
                self.estimate_eigenvalue_bounds(matrix)
            } else {
                (None, None)
            };

        // Compute matrix norms
        let norm_1 = self.compute_norm_1(matrix);
        let norm_2 = self.estimate_norm_2(matrix);
        let norm_inf = self.compute_norm_inf(matrix);
        let norm_fro = self.compute_norm_frobenius(matrix);
        let trace = self.compute_trace(matrix);

        Ok(NumericalProperties {
            condition_number,
            rank,
            determinant,
            trace,
            norm_1,
            norm_2,
            norm_inf,
            norm_fro,
            min_eigenvalue_estimate,
            max_eigenvalue_estimate,
        })
    }

    /// Check if matrix is symmetric within tolerance
    fn check_symmetry(&self, matrix: &Matrix) -> bool {
        if matrix.rows != matrix.cols {
            return false;
        }

        let tolerance = general_tolerance();
        for i in 0..matrix.rows {
            for j in 0..matrix.cols {
                if (matrix.get(i, j) - matrix.get(j, i)).abs() > tolerance {
                    return false;
                }
            }
        }
        true
    }

    /// Check if matrix is positive definite via Cholesky decomposition attempt
    fn check_positive_definiteness(&self, matrix: &Matrix) -> bool {
        use crate::backends::cpu_single::decomposition_ops::DecompositionOpsImpl;
        use crate::DecompositionOps;
        DecompositionOpsImpl.cholesky(matrix).is_ok()
    }

    /// Classify matrix structural type
    fn classify_matrix_type(&self, matrix: &Matrix) -> MatrixStructure {
        let sparsity_threshold = 0.7;
        let basic_props = self.analyze_basic_properties(matrix);

        if basic_props.sparsity_ratio > sparsity_threshold {
            MatrixStructure::Sparse {
                sparsity: basic_props.sparsity_ratio,
            }
        } else if matrix.rows == matrix.cols {
            // Check for special square matrix types
            if self.is_lower_triangular(matrix) {
                MatrixStructure::LowerTriangular
            } else if self.is_upper_triangular(matrix) {
                MatrixStructure::UpperTriangular
            } else if self.is_diagonal(matrix) {
                MatrixStructure::Diagonal
            } else {
                MatrixStructure::Dense
            }
        } else {
            MatrixStructure::Dense
        }
    }

    /// Check diagonal dominance
    fn check_diagonal_dominance(&self, matrix: &Matrix) -> bool {
        if matrix.rows != matrix.cols {
            return false;
        }

        for i in 0..matrix.rows {
            let diagonal_element = matrix.get(i, i).abs();
            let row_sum: f64 = (0..matrix.cols)
                .filter(|&j| j != i)
                .map(|j| matrix.get(i, j).abs())
                .sum();

            if diagonal_element <= row_sum {
                return false;
            }
        }
        true
    }

    /// Analyze matrix bandwidth
    fn analyze_bandwidth(&self, matrix: &Matrix) -> (usize, usize) {
        let mut lower_bandwidth = 0;
        let mut upper_bandwidth = 0;

        for i in 0..matrix.rows {
            for j in 0..matrix.cols {
                if matrix.get(i, j).abs() > sparse_tolerance() {
                    if j < i {
                        lower_bandwidth = lower_bandwidth.max(i - j);
                    } else if j > i {
                        upper_bandwidth = upper_bandwidth.max(j - i);
                    }
                }
            }
        }

        (lower_bandwidth, upper_bandwidth)
    }

    /// Estimate condition number using simple methods
    fn estimate_condition_number(&self, matrix: &Matrix) -> Result<f64, SolverError> {
        if matrix.rows == 0 || matrix.cols == 0 {
            return Ok(1.0);
        }

        // Use the backend's condition_number which uses exact SVD for n≤50
        use crate::backends::cpu_single::matrix_props::MatrixPropsImpl;
        use crate::MatrixProps;
        let cond = MatrixPropsImpl.condition_number(matrix);
        Ok(cond)
    }

    /// Condition number for small matrices using basic analysis
    #[allow(dead_code)]
    fn condition_number_small_matrix(&self, matrix: &Matrix) -> Result<f64, SolverError> {
        // Simple approach: look at diagonal dominance and element spread
        let basic_props = self.analyze_basic_properties(matrix);
        let spread = basic_props.element_magnitude_spread;

        // Find minimum and maximum diagonal elements
        let mut min_diag = f64::INFINITY;
        let mut max_diag: f64 = 0.0;

        for i in 0..matrix.rows {
            let diag_val = matrix.get(i, i).abs();
            if diag_val > general_tolerance() {
                min_diag = min_diag.min(diag_val);
                max_diag = max_diag.max(diag_val);
            }
        }

        let condition_estimate = if min_diag > 0.0 && min_diag.is_finite() {
            (max_diag / min_diag) * spread.powf(0.5)
        } else {
            f64::INFINITY
        };

        Ok(condition_estimate)
    }

    /// Simple condition number estimation for larger matrices
    #[allow(dead_code)]
    fn condition_number_estimation(&self, matrix: &Matrix) -> Result<f64, SolverError> {
        // Use Frobenius norm-based estimation
        let mut diag_sum: f64 = 0.0;
        let mut off_diag_sum: f64 = 0.0;

        for i in 0..matrix.rows {
            for j in 0..matrix.cols {
                let val = matrix.get(i, j).abs();
                if i == j {
                    diag_sum += val * val;
                } else {
                    off_diag_sum += val * val;
                }
            }
        }

        let condition_estimate = if diag_sum > general_tolerance() {
            (1.0 + off_diag_sum.sqrt() / diag_sum.sqrt()).max(1.0)
        } else {
            f64::INFINITY
        };

        Ok(condition_estimate)
    }

    /// Estimate matrix rank using QR-like approach
    fn estimate_rank(&self, matrix: &Matrix) -> Result<usize, SolverError> {
        let tolerance = rank_tolerance();
        let min_dim = matrix.rows.min(matrix.cols);

        if min_dim == 0 {
            return Ok(0);
        }

        // For small matrices, use more accurate rank estimation
        if min_dim <= 10 {
            return self.rank_small_matrix(matrix, tolerance);
        }

        // For larger matrices, use simpler estimation
        self.rank_estimation(matrix, tolerance)
    }

    /// Rank estimation for small matrices
    fn rank_small_matrix(&self, matrix: &Matrix, tolerance: f64) -> Result<usize, SolverError> {
        // Simple row reduction approach
        let mut working_matrix = matrix.clone();
        let mut rank = 0;
        let min_dim = matrix.rows.min(matrix.cols);

        for i in 0..min_dim {
            // Find pivot
            let mut max_val = 0.0;
            let mut pivot_row = i;

            for k in i..working_matrix.rows {
                if working_matrix.get(k, i).abs() > max_val {
                    max_val = working_matrix.get(k, i).abs();
                    pivot_row = k;
                }
            }

            if max_val < tolerance {
                continue; // Skip this column
            }

            rank += 1;

            // Swap rows if needed
            if pivot_row != i {
                for j in 0..working_matrix.cols {
                    let temp = working_matrix.get(i, j);
                    working_matrix.set(i, j, working_matrix.get(pivot_row, j));
                    working_matrix.set(pivot_row, j, temp);
                }
            }

            // Eliminate below pivot
            for k in (i + 1)..working_matrix.rows {
                if working_matrix.get(i, i).abs() > tolerance {
                    let factor = working_matrix.get(k, i) / working_matrix.get(i, i);
                    for j in i..working_matrix.cols {
                        let new_val = working_matrix.get(k, j) - factor * working_matrix.get(i, j);
                        working_matrix.set(k, j, new_val);
                    }
                }
            }
        }

        Ok(rank)
    }

    /// Simple rank estimation for larger matrices
    fn rank_estimation(&self, matrix: &Matrix, tolerance: f64) -> Result<usize, SolverError> {
        // Count effectively non-zero rows/columns
        let mut nonzero_rows = 0;
        let mut nonzero_cols = 0;

        for i in 0..matrix.rows {
            let mut row_norm: f64 = 0.0;
            for j in 0..matrix.cols {
                let val = matrix.get(i, j);
                row_norm += val * val;
            }
            if row_norm.sqrt() > tolerance {
                nonzero_rows += 1;
            }
        }

        for j in 0..matrix.cols {
            let mut col_norm: f64 = 0.0;
            for i in 0..matrix.rows {
                let val = matrix.get(i, j);
                col_norm += val * val;
            }
            if col_norm.sqrt() > tolerance {
                nonzero_cols += 1;
            }
        }

        Ok(nonzero_rows.min(nonzero_cols))
    }

    /// Compute determinant for small matrices
    fn compute_determinant(&self, matrix: &Matrix) -> f64 {
        if matrix.rows != matrix.cols {
            return 0.0;
        }

        match matrix.rows {
            0 => 1.0,
            1 => matrix.get(0, 0),
            2 => matrix.get(0, 0) * matrix.get(1, 1) - matrix.get(0, 1) * matrix.get(1, 0),
            3 => {
                matrix.get(0, 0)
                    * (matrix.get(1, 1) * matrix.get(2, 2) - matrix.get(1, 2) * matrix.get(2, 1))
                    - matrix.get(0, 1)
                        * (matrix.get(1, 0) * matrix.get(2, 2)
                            - matrix.get(1, 2) * matrix.get(2, 0))
                    + matrix.get(0, 2)
                        * (matrix.get(1, 0) * matrix.get(2, 1)
                            - matrix.get(1, 1) * matrix.get(2, 0))
            }
            _ => {
                // For larger matrices, use LU-based determinant (simplified)
                self.determinant_lu_based(matrix)
            }
        }
    }

    /// LU-based determinant computation
    fn determinant_lu_based(&self, matrix: &Matrix) -> f64 {
        use crate::backends::cpu_single::decomposition_ops::DecompositionOpsImpl;
        use crate::DecompositionOps;
        let backend = DecompositionOpsImpl;
        match backend.lu_decompose(matrix) {
            Ok((_l, u, swap_count, _perm)) => {
                let mut det = 1.0;
                for i in 0..matrix.rows {
                    det *= u.get(i, i);
                    if det.abs() < machine_epsilon() {
                        return 0.0;
                    }
                }
                if swap_count % 2 == 1 {
                    det = -det;
                }
                det
            }
            Err(_) => 0.0, // Singular
        }
    }

    /// Estimate eigenvalue bounds using Gershgorin circles
    fn estimate_eigenvalue_bounds(&self, matrix: &Matrix) -> (Option<f64>, Option<f64>) {
        if matrix.rows != matrix.cols {
            return (None, None);
        }

        let mut min_estimate = f64::INFINITY;
        let mut max_estimate = f64::NEG_INFINITY;

        for i in 0..matrix.rows {
            let center = matrix.get(i, i);
            let mut radius = 0.0;

            for j in 0..matrix.cols {
                if i != j {
                    radius += matrix.get(i, j).abs();
                }
            }

            let min_bound = center - radius;
            let max_bound = center + radius;

            min_estimate = min_estimate.min(min_bound);
            max_estimate = max_estimate.max(max_bound);
        }

        if min_estimate.is_finite() && max_estimate.is_finite() {
            (Some(min_estimate), Some(max_estimate))
        } else {
            (None, None)
        }
    }

    /// Compute matrix norms
    fn compute_norm_1(&self, matrix: &Matrix) -> f64 {
        let mut max_col_sum: f64 = 0.0;
        for j in 0..matrix.cols {
            let mut col_sum = 0.0;
            for i in 0..matrix.rows {
                col_sum += matrix.get(i, j).abs();
            }
            max_col_sum = max_col_sum.max(col_sum);
        }
        max_col_sum
    }

    fn compute_norm_inf(&self, matrix: &Matrix) -> f64 {
        let mut max_row_sum: f64 = 0.0;
        for i in 0..matrix.rows {
            let mut row_sum = 0.0;
            for j in 0..matrix.cols {
                row_sum += matrix.get(i, j).abs();
            }
            max_row_sum = max_row_sum.max(row_sum);
        }
        max_row_sum
    }

    fn compute_norm_frobenius(&self, matrix: &Matrix) -> f64 {
        let mut sum_squares = 0.0;
        for i in 0..matrix.rows {
            for j in 0..matrix.cols {
                let val = matrix.get(i, j);
                sum_squares += val * val;
            }
        }
        sum_squares.sqrt()
    }

    fn estimate_norm_2(&self, matrix: &Matrix) -> f64 {
        // Simple estimate using Frobenius norm as upper bound
        self.compute_norm_frobenius(matrix)
    }

    fn compute_trace(&self, matrix: &Matrix) -> f64 {
        if matrix.rows != matrix.cols {
            return 0.0;
        }

        let mut trace = 0.0;
        for i in 0..matrix.rows {
            trace += matrix.get(i, i);
        }
        trace
    }

    /// Check if matrix is lower triangular
    fn is_lower_triangular(&self, matrix: &Matrix) -> bool {
        if matrix.rows != matrix.cols {
            return false;
        }

        let tolerance = general_tolerance();
        for i in 0..matrix.rows {
            for j in (i + 1)..matrix.cols {
                if matrix.get(i, j).abs() > tolerance {
                    return false;
                }
            }
        }
        true
    }

    /// Check if matrix is upper triangular
    fn is_upper_triangular(&self, matrix: &Matrix) -> bool {
        if matrix.rows != matrix.cols {
            return false;
        }

        let tolerance = general_tolerance();
        for i in 1..matrix.rows {
            for j in 0..i {
                if matrix.get(i, j).abs() > tolerance {
                    return false;
                }
            }
        }
        true
    }

    /// Check if matrix is diagonal
    fn is_diagonal(&self, matrix: &Matrix) -> bool {
        if matrix.rows != matrix.cols {
            return false;
        }

        let tolerance = general_tolerance();
        for i in 0..matrix.rows {
            for j in 0..matrix.cols {
                if i != j && matrix.get(i, j).abs() > tolerance {
                    return false;
                }
            }
        }
        true
    }
}

impl Default for MatrixAnalyzer {
    fn default() -> Self {
        Self::new()
    }
}

impl interfaces::MatrixAnalyzer for MatrixAnalyzer {
    fn condition_number_estimate(&self, a: &Matrix) -> Result<f64, AnalysisError> {
        // Delegate to the existing inherent analyze, which computes condition_number
        let analysis = self
            .analyze(a)
            .map_err(|e| AnalysisError::NumericalFailure {
                reason: e.to_string(),
            })?;
        Ok(analysis.numerical_properties.condition_number)
    }

    fn detect_structure(&self, a: &Matrix) -> Result<MatrixStructure, AnalysisError> {
        let analysis = self
            .analyze(a)
            .map_err(|_| AnalysisError::NumericalFailure {
                reason: "analysis failed".into(),
            })?;
        Ok(analysis.structural_properties.matrix_type.clone())
    }

    fn stability_assessment(&self, a: &Matrix) -> StabilityLevel {
        let cond = self.condition_number_estimate(a).unwrap_or(f64::INFINITY);
        if cond < 1e3 {
            StabilityLevel::Excellent
        } else if cond < 1e6 {
            StabilityLevel::Good
        } else if cond < 1e9 {
            StabilityLevel::Moderate
        } else if cond < 1e12 {
            StabilityLevel::Poor
        } else if cond < 1e15 {
            StabilityLevel::Critical
        } else {
            StabilityLevel::Catastrophic
        }
    }

    fn analyze(&self, a: &Matrix) -> Result<MatrixAnalysis, AnalysisError> {
        // Call the inherent method (returns SolverError) and convert to AnalysisError
        self.analyze(a)
            .map_err(|e| AnalysisError::NumericalFailure {
                reason: e.to_string(),
            })
    }
}
