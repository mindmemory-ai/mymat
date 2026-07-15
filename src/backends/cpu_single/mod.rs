//! Single-threaded CPU backend implementation
//!
//! This module contains a complete implementation of all linear algebra traits
//! for single-threaded CPU execution. Each trait is implemented in its own
//! source file for better organization and maintainability.

use crate::{
    AdvancedMatrixFuncs, BasicOps, DataOps, DebugOps, DecompositionOps, MatResult, Matrix,
    MatrixProps, NormType, Scalar, SolverOps, SparseOps, Vector, VectorSpaceOps,
};

pub mod advanced_matrix_funcs;
pub mod basic_ops;
pub mod data_ops;
pub mod debug_ops;
pub mod decomposition_ops;
pub mod matrix_props;
pub mod solver_ops;
pub mod sparse_ops;
pub mod vector_space_ops;

pub use advanced_matrix_funcs::AdvancedMatrixFuncsImpl;
pub use basic_ops::BasicOpsImpl;
pub use data_ops::DataOpsImpl;
pub use debug_ops::{
    BenchmarkResult, ConvergenceInfo, DebugOpsImpl, DecompositionType, ErrorAnalysis,
    MatrixProfile, RuntimeStats, StabilityReport,
};
pub use decomposition_ops::DecompositionOpsImpl;
pub use matrix_props::MatrixPropsImpl;
pub use solver_ops::SolverOpsImpl;
pub use sparse_ops::{SparseMatrix, SparseOpsImpl};
pub use vector_space_ops::VectorSpaceOpsImpl;

/// Single-threaded CPU backend that implements all linear algebra operations
#[derive(Debug, Clone)]
pub struct CpuSingleBackend {
    data_ops: DataOpsImpl,
    basic_ops: BasicOpsImpl,
    decomposition_ops: DecompositionOpsImpl,
    solver_ops: SolverOpsImpl,
    matrix_props: MatrixPropsImpl,
    debug_ops: DebugOpsImpl,
    vector_space_ops: VectorSpaceOpsImpl,
    advanced_matrix_funcs: AdvancedMatrixFuncsImpl,
    sparse_ops: SparseOpsImpl,
}

impl CpuSingleBackend {
    pub fn new() -> Self {
        Self {
            data_ops: DataOpsImpl,
            basic_ops: BasicOpsImpl,
            decomposition_ops: DecompositionOpsImpl,
            solver_ops: SolverOpsImpl,
            matrix_props: MatrixPropsImpl,
            debug_ops: DebugOpsImpl,
            vector_space_ops: VectorSpaceOpsImpl,
            advanced_matrix_funcs: AdvancedMatrixFuncsImpl,
            sparse_ops: SparseOpsImpl,
        }
    }
}

impl Default for CpuSingleBackend {
    fn default() -> Self {
        Self::new()
    }
}

// Delegate trait implementations to the respective modules
impl<T: Scalar> DataOps<T> for CpuSingleBackend {
    fn matrix(&self, rows: usize, cols: usize, data: Vec<T>) -> Matrix<T> {
        self.data_ops.matrix(rows, cols, data)
    }

    fn vector(&self, data: Vec<T>) -> Vector<T> {
        self.data_ops.vector(data)
    }

    fn zeros(&self, rows: usize, cols: usize) -> Matrix<T> {
        self.data_ops.zeros(rows, cols)
    }

    fn ones(&self, rows: usize, cols: usize) -> Matrix<T> {
        self.data_ops.ones(rows, cols)
    }

    fn identity(&self, n: usize) -> Matrix<T> {
        self.data_ops.identity(n)
    }

    fn diagonal(&self, diag: &Vector<T>) -> Matrix<T> {
        self.data_ops.diagonal(diag)
    }

    fn random(&self, rows: usize, cols: usize) -> Matrix<T> {
        self.data_ops.random(rows, cols)
    }

    fn linspace(&self, start: T, end: T, n: usize) -> Vector<T> {
        self.data_ops.linspace(start, end, n)
    }

    fn slice(
        &self,
        a: &Matrix<T>,
        row_range: (usize, usize),
        col_range: (usize, usize),
    ) -> Matrix<T> {
        self.data_ops.slice(a, row_range, col_range)
    }

    fn reshape(&self, a: &Matrix<T>, new_rows: usize, new_cols: usize) -> Matrix<T> {
        self.data_ops.reshape(a, new_rows, new_cols)
    }

    fn concatenate(&self, matrices: &[&Matrix<T>], axis: usize) -> Matrix<T> {
        self.data_ops.concatenate(matrices, axis)
    }

    fn toeplitz(&self, col: &Vector<T>, row: Option<&Vector<T>>) -> Matrix<T> {
        self.data_ops.toeplitz(col, row)
    }

    fn hankel(&self, col: &Vector<T>, row: Option<&Vector<T>>) -> Matrix<T> {
        self.data_ops.hankel(col, row)
    }

    fn circulant(&self, c: &Vector<T>) -> Matrix<T> {
        self.data_ops.circulant(c)
    }

    fn vandermonde(&self, x: &Vector<T>, n: usize) -> Matrix<T> {
        self.data_ops.vandermonde(x, n)
    }

    fn hilbert(&self, n: usize) -> Matrix<T> {
        self.data_ops.hilbert(n)
    }

    fn pascal(&self, n: usize) -> Matrix<T> {
        self.data_ops.pascal(n)
    }

    fn from_2d_array(&self, data: &[Vec<T>]) -> Matrix<T> {
        self.data_ops.from_2d_array(data)
    }
}

impl<T: Scalar> BasicOps<T> for CpuSingleBackend {
    fn add(&self, a: &Matrix<T>, b: &Matrix<T>) -> Matrix<T> {
        self.basic_ops.add(a, b)
    }

    fn subtract(&self, a: &Matrix<T>, b: &Matrix<T>) -> Matrix<T> {
        self.basic_ops.subtract(a, b)
    }

    fn multiply(&self, a: &Matrix<T>, b: &Matrix<T>) -> Matrix<T> {
        self.basic_ops.multiply(a, b)
    }

    fn scalar_multiply(&self, a: &Matrix<T>, scalar: T) -> Matrix<T> {
        self.basic_ops.scalar_multiply(a, scalar)
    }

    fn transpose(&self, a: &Matrix<T>) -> Matrix<T> {
        self.basic_ops.transpose(a)
    }

    fn inverse(&self, a: &Matrix<T>) -> MatResult<Matrix<T>> {
        self.basic_ops.inverse(a)
    }

    fn mat_vec_mul(&self, a: &Matrix<T>, b: &Vector<T>) -> Vector<T> {
        self.basic_ops.mat_vec_mul(a, b)
    }

    fn vec_add(&self, a: &Vector<T>, b: &Vector<T>) -> Vector<T> {
        self.basic_ops.vec_add(a, b)
    }

    fn vec_subtract(&self, a: &Vector<T>, b: &Vector<T>) -> Vector<T> {
        self.basic_ops.vec_subtract(a, b)
    }

    fn vec_scalar_mul(&self, a: &Vector<T>, scalar: T) -> Vector<T> {
        self.basic_ops.vec_scalar_mul(a, scalar)
    }

    fn dot(&self, a: &Vector<T>, b: &Vector<T>) -> T {
        self.basic_ops.dot(a, b)
    }

    fn cross(&self, a: &Vector<T>, b: &Vector<T>) -> Vector<T> {
        self.basic_ops.cross(a, b)
    }

    fn norm(&self, a: &Matrix<T>, norm_type: NormType) -> T {
        self.basic_ops.norm(a, norm_type)
    }

    fn vec_norm(&self, a: &Vector<T>, norm_type: NormType) -> T {
        self.basic_ops.vec_norm(a, norm_type)
    }

    fn normalize(&self, a: &Vector<T>) -> Vector<T> {
        self.basic_ops.normalize(a)
    }

    fn kronecker_product(&self, a: &Matrix<T>, b: &Matrix<T>) -> Matrix<T> {
        self.basic_ops.kronecker_product(a, b)
    }

    fn hadamard_product(&self, a: &Matrix<T>, b: &Matrix<T>) -> Matrix<T> {
        self.basic_ops.hadamard_product(a, b)
    }

    fn conjugate_transpose(&self, a: &Matrix<T>) -> Matrix<T> {
        self.basic_ops.conjugate_transpose(a)
    }
}

impl<T: Scalar> DecompositionOps<T> for CpuSingleBackend {
    fn lu_decompose(&self, a: &Matrix<T>) -> MatResult<(Matrix<T>, Matrix<T>, usize, Vec<usize>)> {
        self.decomposition_ops.lu_decompose(a)
    }

    fn cholesky(&self, a: &Matrix<T>) -> MatResult<Matrix<T>> {
        self.decomposition_ops.cholesky(a)
    }

    fn qr_decompose(&self, a: &Matrix<T>) -> (Matrix<T>, Matrix<T>) {
        self.decomposition_ops.qr_decompose(a)
    }

    fn svd(&self, a: &Matrix<T>) -> (Matrix<T>, Matrix<T>, Matrix<T>) {
        self.decomposition_ops.svd(a)
    }

    fn eigen(&self, a: &Matrix<T>) -> MatResult<(Vector<T>, Matrix<T>)> {
        self.decomposition_ops.eigen(a)
    }

    fn schur(&self, a: &Matrix<T>) -> MatResult<(Matrix<T>, Matrix<T>)> {
        self.decomposition_ops.schur(a)
    }

    fn polar(&self, a: &Matrix<T>) -> (Matrix<T>, Matrix<T>) {
        self.decomposition_ops.polar(a)
    }

    fn hessenberg(&self, a: &Matrix<T>) -> MatResult<(Matrix<T>, Matrix<T>)> {
        self.decomposition_ops.hessenberg(a)
    }

    fn rrqr(&self, a: &Matrix<T>) -> (Matrix<T>, Matrix<T>, Vec<usize>) {
        self.decomposition_ops.rrqr(a)
    }

    fn gsvd(
        &self,
        a: &Matrix<T>,
        b: &Matrix<T>,
    ) -> MatResult<(Matrix<T>, Matrix<T>, Matrix<T>, Vector<T>, Vector<T>)> {
        self.decomposition_ops.gsvd(a, b)
    }

    fn gevd(&self, a: &Matrix<T>, b: &Matrix<T>) -> MatResult<(Vector<T>, Matrix<T>)> {
        self.decomposition_ops.gevd(a, b)
    }
}

impl<T: Scalar> SolverOps<T> for CpuSingleBackend {
    fn solve(&self, a: &Matrix<T>, b: &Vector<T>) -> MatResult<Vector<T>> {
        self.solver_ops.solve(a, b)
    }

    fn solve_spd(&self, a: &Matrix<T>, b: &Vector<T>) -> MatResult<Vector<T>> {
        self.solver_ops.solve_spd(a, b)
    }

    fn solve_sparse(&self, a: &Matrix<T>, b: &Vector<T>) -> MatResult<Vector<T>> {
        self.solver_ops.solve_sparse(a, b)
    }

    fn least_squares(&self, a: &Matrix<T>, b: &Vector<T>) -> MatResult<Vector<T>> {
        self.solver_ops.least_squares(a, b)
    }

    fn min_norm_solution(&self, a: &Matrix<T>, b: &Vector<T>) -> MatResult<Vector<T>> {
        self.solver_ops.min_norm_solution(a, b)
    }

    fn constrained_solve(
        &self,
        a: &Matrix<T>,
        b: &Vector<T>,
        constraints: &Matrix<T>,
    ) -> MatResult<Vector<T>> {
        self.solver_ops.constrained_solve(a, b, constraints)
    }

    fn lu_solve(&self, a: &Matrix<T>, b: &Vector<T>) -> MatResult<Vector<T>> {
        self.solver_ops.lu_solve(a, b)
    }

    fn lu_solve_matrix(&self, a: &Matrix<T>, b: &Matrix<T>) -> MatResult<Matrix<T>> {
        self.solver_ops.lu_solve_matrix(a, b)
    }

    fn weighted_least_squares(
        &self,
        a: &Matrix<T>,
        b: &Vector<T>,
        weights: &Vector<T>,
    ) -> MatResult<Vector<T>> {
        self.solver_ops.weighted_least_squares(a, b, weights)
    }
}

impl<T: Scalar> MatrixProps<T> for CpuSingleBackend {
    fn determinant(&self, a: &Matrix<T>) -> T {
        self.matrix_props.determinant(a)
    }

    fn trace(&self, a: &Matrix<T>) -> T {
        self.matrix_props.trace(a)
    }

    fn rank(&self, a: &Matrix<T>) -> usize {
        self.matrix_props.rank(a)
    }

    fn condition_number(&self, a: &Matrix<T>) -> T {
        self.matrix_props.condition_number(a)
    }

    fn is_symmetric(&self, a: &Matrix<T>) -> bool {
        self.matrix_props.is_symmetric(a)
    }

    fn is_positive_definite(&self, a: &Matrix<T>) -> bool {
        self.matrix_props.is_positive_definite(a)
    }

    fn is_orthogonal(&self, a: &Matrix<T>) -> bool {
        self.matrix_props.is_orthogonal(a)
    }

    fn is_unitary(&self, a: &Matrix<T>) -> bool {
        self.matrix_props.is_unitary(a)
    }

    fn is_hermitian(&self, a: &Matrix<T>) -> bool {
        self.matrix_props.is_hermitian(a)
    }

    fn is_normal(&self, a: &Matrix<T>) -> bool {
        self.matrix_props.is_normal(a)
    }

    fn is_diagonal(&self, a: &Matrix<T>) -> bool {
        self.matrix_props.is_diagonal(a)
    }

    fn is_triangular(&self, a: &Matrix<T>, upper: bool) -> bool {
        self.matrix_props.is_triangular(a, upper)
    }

    fn is_sparse(&self, a: &Matrix<T>, threshold: T) -> bool {
        self.matrix_props.is_sparse(a, threshold)
    }

    fn is_band(&self, a: &Matrix<T>, lower_bandwidth: usize, upper_bandwidth: usize) -> bool {
        self.matrix_props
            .is_band(a, lower_bandwidth, upper_bandwidth)
    }

    fn is_toeplitz(&self, a: &Matrix<T>) -> bool {
        self.matrix_props.is_toeplitz(a)
    }

    fn is_hankel(&self, a: &Matrix<T>) -> bool {
        self.matrix_props.is_hankel(a)
    }

    fn is_circulant(&self, a: &Matrix<T>) -> bool {
        self.matrix_props.is_circulant(a)
    }

    fn frobenius_norm(&self, a: &Matrix<T>) -> T {
        self.matrix_props.frobenius_norm(a)
    }

    fn spectral_norm(&self, a: &Matrix<T>) -> T {
        self.matrix_props.spectral_norm(a)
    }

    fn nuclear_norm(&self, a: &Matrix<T>) -> T {
        self.matrix_props.nuclear_norm(a)
    }

    fn max_norm(&self, a: &Matrix<T>) -> T {
        self.matrix_props.max_norm(a)
    }

    fn spectral_radius(&self, a: &Matrix<T>) -> MatResult<T> {
        self.matrix_props.spectral_radius(a)
    }
}

impl<T: Scalar> DebugOps<T> for CpuSingleBackend {
    fn residual_error(&self, a: &Matrix<T>, x: &Vector<T>, b: &Vector<T>) -> T {
        self.debug_ops.residual_error(a, x, b)
    }

    fn backward_error(&self, a: &Matrix<T>, x: &Vector<T>, b: &Vector<T>) -> T {
        self.debug_ops.backward_error(a, x, b)
    }

    fn condition_warning(&self, a: &Matrix<T>, threshold: T) -> Option<String> {
        self.debug_ops.condition_warning(a, threshold)
    }

    fn convergence_history(&self, residuals: &[T]) -> ConvergenceInfo {
        self.debug_ops.convergence_history(residuals)
    }

    fn runtime_stats(&self) -> RuntimeStats {
        <DebugOpsImpl as DebugOps<T>>::runtime_stats(&self.debug_ops)
    }

    fn verify_decomposition(
        &self,
        original: &Matrix<T>,
        factors: &[&Matrix<T>],
        decomp_type: DecompositionType,
    ) -> T {
        self.debug_ops
            .verify_decomposition(original, factors, decomp_type)
    }

    fn benchmark_operation<F>(&self, operation: F, name: &str) -> BenchmarkResult
    where
        F: FnOnce(),
    {
        <DebugOpsImpl as DebugOps<T>>::benchmark_operation(&self.debug_ops, operation, name)
    }

    fn matrix_profile(&self, a: &Matrix<T>) -> MatrixProfile {
        self.debug_ops.matrix_profile(a)
    }

    fn error_analysis(&self, computed: &Vector<T>, exact: &Vector<T>) -> ErrorAnalysis {
        self.debug_ops.error_analysis(computed, exact)
    }

    fn stability_check(&self, a: &Matrix<T>, perturbation_size: T) -> StabilityReport {
        self.debug_ops.stability_check(a, perturbation_size)
    }
}

impl<T: Scalar> VectorSpaceOps<T> for CpuSingleBackend {
    fn gram_schmidt(&self, a: &Matrix<T>) -> Matrix<T> {
        self.vector_space_ops.gram_schmidt(a)
    }

    fn projection(&self, a: &Matrix<T>, b: &Vector<T>) -> Vector<T> {
        self.vector_space_ops.projection(a, b)
    }

    fn change_basis(&self, a: &Matrix<T>, basis: &Matrix<T>) -> MatResult<Matrix<T>> {
        self.vector_space_ops.change_basis(a, basis)
    }

    fn orthogonal_complement(&self, a: &Matrix<T>) -> Matrix<T> {
        self.vector_space_ops.orthogonal_complement(a)
    }

    fn pca(&self, a: &Matrix<T>, k: usize) -> MatResult<(Matrix<T>, Vector<T>)> {
        self.vector_space_ops.pca(a, k)
    }

    fn ica(&self, a: &Matrix<T>, k: usize) -> MatResult<Matrix<T>> {
        self.vector_space_ops.ica(a, k)
    }
}

impl<T: Scalar> AdvancedMatrixFuncs<T> for CpuSingleBackend {
    fn matrix_exp(&self, a: &Matrix<T>) -> MatResult<Matrix<T>> {
        self.advanced_matrix_funcs.matrix_exp(a)
    }

    fn matrix_log(&self, a: &Matrix<T>) -> MatResult<Matrix<T>> {
        self.advanced_matrix_funcs.matrix_log(a)
    }

    fn matrix_sqrt(&self, a: &Matrix<T>) -> MatResult<Matrix<T>> {
        self.advanced_matrix_funcs.matrix_sqrt(a)
    }

    fn matrix_inv_sqrt(&self, a: &Matrix<T>) -> MatResult<Matrix<T>> {
        self.advanced_matrix_funcs.matrix_inv_sqrt(a)
    }

    fn matrix_sin(&self, a: &Matrix<T>) -> Matrix<T> {
        self.advanced_matrix_funcs.matrix_sin(a)
    }

    fn matrix_cos(&self, a: &Matrix<T>) -> Matrix<T> {
        self.advanced_matrix_funcs.matrix_cos(a)
    }

    fn matrix_sign(&self, a: &Matrix<T>) -> MatResult<Matrix<T>> {
        self.advanced_matrix_funcs.matrix_sign(a)
    }

    fn matrix_sign_det(&self, a: &Matrix<T>) -> MatResult<(Matrix<T>, T)> {
        self.advanced_matrix_funcs.matrix_sign_det(a)
    }

    fn matrix_sector(&self, a: &Matrix<T>, theta: T) -> MatResult<Matrix<T>> {
        self.advanced_matrix_funcs.matrix_sector(a, theta)
    }

    fn matrix_pth_root(&self, a: &Matrix<T>, p: usize) -> MatResult<Matrix<T>> {
        self.advanced_matrix_funcs.matrix_pth_root(a, p)
    }

    fn matrix_power(&self, a: &Matrix<T>, p: u32) -> MatResult<Matrix<T>> {
        self.advanced_matrix_funcs.matrix_power(a, p)
    }

    fn solve_lyapunov(&self, a: &Matrix<T>, c: &Matrix<T>) -> MatResult<Matrix<T>> {
        self.advanced_matrix_funcs.solve_lyapunov(a, c)
    }

    fn solve_discrete_lyapunov(&self, a: &Matrix<T>, c: &Matrix<T>) -> MatResult<Matrix<T>> {
        self.advanced_matrix_funcs.solve_discrete_lyapunov(a, c)
    }

    fn solve_sylvester(&self, a: &Matrix<T>, b: &Matrix<T>, c: &Matrix<T>) -> MatResult<Matrix<T>> {
        self.advanced_matrix_funcs.solve_sylvester(a, b, c)
    }
}

impl<T: Scalar> SparseOps<T> for CpuSingleBackend {
    fn sparse_mat_mul(&self, a: &SparseMatrix, b: &SparseMatrix) -> Matrix<T> {
        self.sparse_ops.sparse_mat_mul(a, b)
    }

    fn sparse_solve(&self, a: &SparseMatrix, b: &Vector<T>) -> Vector<T> {
        self.sparse_ops.sparse_solve(a, b)
    }

    fn sparse_lu(&self, a: &SparseMatrix) -> MatResult<(SparseMatrix, SparseMatrix)> {
        <SparseOpsImpl as SparseOps<T>>::sparse_lu(&self.sparse_ops, a)
    }

    fn sparse_qr(&self, a: &SparseMatrix) -> (Matrix<T>, Matrix<T>) {
        self.sparse_ops.sparse_qr(a)
    }
}

// Re-export types for external use
// (Types already exported above)
