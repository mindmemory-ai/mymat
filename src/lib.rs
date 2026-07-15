//! MyMat - A modular linear algebra library in Rust
//!
//! This library provides a comprehensive set of linear algebra operations
//! through a trait-based modular design, supporting multiple backend implementations.

#![allow(clippy::needless_range_loop)]
#![allow(clippy::type_complexity)]
#![allow(clippy::too_many_arguments)]

use std::fmt;

// Scalar trait
pub mod scalar;
pub use scalar::Complex64;
pub use scalar::Scalar;

// Utility modules
pub mod utils;

// Error types
pub mod error;
pub use error::{MatError, MatResult};

// File I/O
pub mod io;

// Static (stack-allocated) types
pub mod smatrix;
pub mod svector;
pub use smatrix::{
    smat_mul, smat_vec_mul, SMatrix, SMatrix16x16, SMatrix1x1, SMatrix2x2, SMatrix3x3, SMatrix4x4,
    SMatrix8x8, SVector1, SVector16, SVector2, SVector32, SVector4, SVector64, SVector8,
};
pub use svector::SVector;

// Data structures
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(bound = "T: serde::Serialize + serde::de::DeserializeOwned")]
pub struct Matrix<T: Scalar = f64> {
    pub rows: usize,
    pub cols: usize,
    pub(crate) data: Vec<T>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(bound = "T: serde::Serialize + serde::de::DeserializeOwned")]
pub struct Vector<T: Scalar = f64> {
    pub len: usize,
    pub(crate) data: Vec<T>,
}

pub type ComplexMatrix = Matrix<Complex64>;
pub type ComplexVector = Vector<Complex64>;

// Enums for different types
#[derive(Debug, Clone, Copy)]
pub enum NormType {
    Frobenius,
    L1,
    L2,
    Infinity,
    LInf, // Alias for Infinity
}

#[derive(Debug, Clone, Copy)]
pub enum PrecisionType {
    Single,
    Double,
    Extended,
}

// Matrix implementation
impl<T: Scalar> Matrix<T> {
    pub fn new(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![T::zero(); rows * cols],
        }
    }

    pub fn get(&self, row: usize, col: usize) -> T {
        assert!(row < self.rows && col < self.cols);
        self.data[row * self.cols + col]
    }

    pub fn set(&mut self, row: usize, col: usize, value: T) {
        assert!(row < self.rows && col < self.cols);
        self.data[row * self.cols + col] = value;
    }

    /// Return a zero-copy view of this matrix.
    pub fn view(&self) -> MatrixView<'_, T> {
        MatrixView {
            rows: self.rows,
            cols: self.cols,
            data: &self.data,
        }
    }

    /// Return a slice of the underlying data (row-major order).
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    /// Return a mutable slice of the underlying data (row-major order).
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }

    /// Return a raw pointer to the underlying data.
    pub fn as_ptr(&self) -> *const T {
        self.data.as_ptr()
    }

    /// Return a mutable raw pointer to the underlying data.
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.data.as_mut_ptr()
    }

    /// Return the total number of elements (rows * cols).
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Return true if the matrix has zero elements.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Create a Matrix from raw parts (rows, cols, data).
    /// # Panics
    /// Panics if `data.len() != rows * cols`.
    pub fn from_raw_parts(rows: usize, cols: usize, data: Vec<T>) -> Self {
        assert_eq!(
            data.len(),
            rows * cols,
            "Matrix::from_raw_parts: data length {} != {}x{}",
            data.len(),
            rows,
            cols
        );
        Self { rows, cols, data }
    }

    /// Apply function to every element, returning a new matrix.
    pub fn mapv<F: Fn(T) -> T>(&self, f: F) -> Matrix<T> {
        let data = self.data.iter().map(|&x| f(x)).collect();
        Matrix::from_raw_parts(self.rows, self.cols, data)
    }

    /// Fill all elements with the given value.
    pub fn fill_with(&mut self, value: T) {
        self.data.fill(value);
    }

    /// Element-wise complex conjugate. For real types, returns a copy.
    pub fn conj(&self) -> Matrix<T> {
        self.mapv(|x| x.conj())
    }
}

// Vector implementation
impl<T: Scalar> Vector<T> {
    pub fn new(len: usize) -> Self {
        Self {
            len,
            data: vec![T::zero(); len],
        }
    }

    pub fn from_vec(data: Vec<T>) -> Self {
        Self {
            len: data.len(),
            data,
        }
    }

    pub fn get(&self, index: usize) -> T {
        assert!(index < self.len);
        self.data[index]
    }

    pub fn set(&mut self, index: usize, value: T) {
        assert!(index < self.len);
        self.data[index] = value;
    }

    /// Get length of vector
    pub fn len(&self) -> usize {
        self.len
    }

    /// Check if vector is empty
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Get iterator over vector elements
    pub fn iter(&self) -> std::slice::Iter<'_, T> {
        self.data.iter()
    }

    /// Get mutable iterator over vector elements
    pub fn iter_mut(&mut self) -> std::slice::IterMut<'_, T> {
        self.data.iter_mut()
    }

    /// Return a slice of the underlying data.
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    /// Return a mutable slice of the underlying data.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }

    /// Return a raw pointer to the underlying data.
    pub fn as_ptr(&self) -> *const T {
        self.data.as_ptr()
    }

    /// Return a mutable raw pointer to the underlying data.
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.data.as_mut_ptr()
    }

    /// Create a Vector from raw parts (len, data).
    /// # Panics
    /// Panics if `data.len() != len`.
    pub fn from_raw_parts(len: usize, data: Vec<T>) -> Self {
        assert_eq!(
            data.len(),
            len,
            "Vector::from_raw_parts: data length {} != len {}",
            data.len(),
            len
        );
        Self { len, data }
    }

    /// Apply function to every element, returning a new vector.
    pub fn mapv<F: Fn(T) -> T>(&self, f: F) -> Vector<T> {
        let data = self.data.iter().map(|&x| f(x)).collect();
        Vector::from_raw_parts(self.len, data)
    }

    /// Fill all elements with the given value.
    pub fn fill_with(&mut self, value: T) {
        self.data.fill(value);
    }

    /// Element-wise complex conjugate. For real types, returns a copy.
    pub fn conj(&self) -> Vector<T> {
        self.mapv(|x| x.conj())
    }
}

// Index implementations for Vector
use std::ops::{Index, IndexMut};

impl<T: Scalar> Index<usize> for Vector<T> {
    type Output = T;

    fn index(&self, index: usize) -> &Self::Output {
        &self.data[index]
    }
}

impl<T: Scalar> IndexMut<usize> for Vector<T> {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.data[index]
    }
}

// FromIterator implementation for Vector
impl<T: Scalar> std::iter::FromIterator<T> for Vector<T> {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        let data: Vec<T> = iter.into_iter().collect();
        Self {
            len: data.len(),
            data,
        }
    }
}

// Display implementations
impl<T: Scalar + fmt::Display> fmt::Display for Matrix<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for i in 0..self.rows {
            for j in 0..self.cols {
                write!(f, "{:8.3} ", self.get(i, j))?;
            }
            writeln!(f)?;
        }
        Ok(())
    }
}

impl<T: Scalar + fmt::Display> fmt::Display for Vector<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[")?;
        for i in 0..self.len {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{:.3}", self.get(i))?;
        }
        write!(f, "]")
    }
}

/// Immutable zero-copy view into row-major matrix data.
#[derive(Debug, Clone, Copy)]
pub struct MatrixView<'a, T: Scalar = f64> {
    pub rows: usize,
    pub cols: usize,
    pub(crate) data: &'a [T],
}

impl<'a, T: Scalar> MatrixView<'a, T> {
    pub fn new(rows: usize, cols: usize, data: &'a [T]) -> Self {
        assert_eq!(
            data.len(),
            rows * cols,
            "MatrixView: data length {} != {}x{}",
            data.len(),
            rows,
            cols
        );
        Self { rows, cols, data }
    }

    pub fn get(&self, row: usize, col: usize) -> T {
        assert!(
            row < self.rows && col < self.cols,
            "MatrixView::get: index ({},{}) out of bounds ({}x{})",
            row,
            col,
            self.rows,
            self.cols
        );
        self.data[row * self.cols + col]
    }

    /// Zero-copy row access — returns a slice of the row.
    pub fn row(&self, r: usize) -> &[T] {
        let start = r * self.cols;
        &self.data[start..start + self.cols]
    }

    /// Return the underlying data slice.
    pub fn as_slice(&self) -> &[T] {
        self.data
    }

    /// Convert to owned Matrix (copies data).
    pub fn to_owned(&self) -> Matrix<T> {
        Matrix {
            rows: self.rows,
            cols: self.cols,
            data: self.data.to_vec(),
        }
    }
}

// Backend modules
pub mod backends;

// Solver modules
pub mod solvers;

// Trait definitions

/// Data operations trait for matrix and vector creation and manipulation.
///
/// This trait provides methods for creating various types of matrices and vectors,
/// including special structured matrices commonly used in numerical linear algebra.
pub trait DataOps<T: Scalar> {
    /// Creates a matrix from given dimensions and data.
    fn matrix(&self, rows: usize, cols: usize, data: Vec<T>) -> Matrix<T>;

    /// Creates a vector from given data.
    fn vector(&self, data: Vec<T>) -> Vector<T>;

    /// Creates a zero matrix of specified dimensions.
    fn zeros(&self, rows: usize, cols: usize) -> Matrix<T>;

    /// Creates a matrix of ones with specified dimensions.
    fn ones(&self, rows: usize, cols: usize) -> Matrix<T>;

    /// Creates an identity matrix of specified size.
    fn identity(&self, n: usize) -> Matrix<T>;

    /// Creates a diagonal matrix from a vector.
    fn diagonal(&self, diag: &Vector<T>) -> Matrix<T>;

    /// Creates a matrix with random elements.
    fn random(&self, rows: usize, cols: usize) -> Matrix<T>;

    /// Creates a vector with linearly spaced elements.
    fn linspace(&self, start: T, end: T, n: usize) -> Vector<T>;

    /// Extracts a submatrix from the given matrix.
    fn slice(
        &self,
        a: &Matrix<T>,
        row_range: (usize, usize),
        col_range: (usize, usize),
    ) -> Matrix<T>;

    /// Reshapes a matrix to new dimensions (must preserve total elements).
    fn reshape(&self, a: &Matrix<T>, new_rows: usize, new_cols: usize) -> Matrix<T>;

    /// Concatenates matrices along specified axis.
    fn concatenate(&self, matrices: &[&Matrix<T>], axis: usize) -> Matrix<T>;

    /// Creates a Toeplitz matrix.
    fn toeplitz(&self, col: &Vector<T>, row: Option<&Vector<T>>) -> Matrix<T>;

    /// Creates a Hankel matrix.
    fn hankel(&self, col: &Vector<T>, row: Option<&Vector<T>>) -> Matrix<T>;

    /// Creates a circulant matrix.
    fn circulant(&self, c: &Vector<T>) -> Matrix<T>;

    /// Creates a Vandermonde matrix.
    fn vandermonde(&self, x: &Vector<T>, n: usize) -> Matrix<T>;

    /// Creates a Hilbert matrix.
    fn hilbert(&self, n: usize) -> Matrix<T>;

    /// Creates a Pascal matrix.
    fn pascal(&self, n: usize) -> Matrix<T>;

    /// Creates a matrix from a 2D array.
    #[allow(clippy::wrong_self_convention)]
    fn from_2d_array(&self, data: &[Vec<T>]) -> Matrix<T>;
}

/// Basic linear algebra operations trait.
pub trait BasicOps<T: Scalar> {
    fn add(&self, a: &Matrix<T>, b: &Matrix<T>) -> Matrix<T>;
    fn subtract(&self, a: &Matrix<T>, b: &Matrix<T>) -> Matrix<T>;
    fn multiply(&self, a: &Matrix<T>, b: &Matrix<T>) -> Matrix<T>;
    fn mat_mul(&self, a: &Matrix<T>, b: &Matrix<T>) -> Matrix<T> {
        self.multiply(a, b)
    }
    fn scalar_multiply(&self, a: &Matrix<T>, scalar: T) -> Matrix<T>;
    fn transpose(&self, a: &Matrix<T>) -> Matrix<T>;
    fn inverse(&self, a: &Matrix<T>) -> MatResult<Matrix<T>>;
    fn mat_vec_mul(&self, a: &Matrix<T>, b: &Vector<T>) -> Vector<T>;
    fn vec_add(&self, a: &Vector<T>, b: &Vector<T>) -> Vector<T>;
    fn vec_subtract(&self, a: &Vector<T>, b: &Vector<T>) -> Vector<T>;
    fn vec_scalar_mul(&self, a: &Vector<T>, scalar: T) -> Vector<T>;
    fn dot(&self, a: &Vector<T>, b: &Vector<T>) -> T;
    fn cross(&self, a: &Vector<T>, b: &Vector<T>) -> Vector<T>;
    fn norm(&self, a: &Matrix<T>, norm_type: NormType) -> T;
    fn vec_norm(&self, a: &Vector<T>, norm_type: NormType) -> T;
    fn normalize(&self, a: &Vector<T>) -> Vector<T>;

    /// Kronecker (tensor) product: (A ⊗ B)[i*B.rows+k, j*B.cols+l] = A[i,j] * B[k,l]
    fn kronecker_product(&self, a: &Matrix<T>, b: &Matrix<T>) -> Matrix<T>;

    /// Hadamard (element-wise) product: C[i,j] = A[i,j] * B[i,j]
    fn hadamard_product(&self, a: &Matrix<T>, b: &Matrix<T>) -> Matrix<T>;

    /// Conjugate transpose (adjoint / dagger): A†[i,j] = conj(A[j,i]).
    /// For real types, equivalent to transpose.
    fn conjugate_transpose(&self, a: &Matrix<T>) -> Matrix<T>;
}

/// Matrix decomposition operations trait.
pub trait DecompositionOps<T: Scalar> {
    fn lu_decompose(&self, a: &Matrix<T>) -> MatResult<(Matrix<T>, Matrix<T>, usize, Vec<usize>)>;
    fn cholesky(&self, a: &Matrix<T>) -> MatResult<Matrix<T>>;
    fn qr_decompose(&self, a: &Matrix<T>) -> (Matrix<T>, Matrix<T>);
    fn qr(&self, a: &Matrix<T>) -> (Matrix<T>, Matrix<T>) {
        self.qr_decompose(a)
    }
    fn svd(&self, a: &Matrix<T>) -> (Matrix<T>, Matrix<T>, Matrix<T>);
    fn eigen(&self, a: &Matrix<T>) -> MatResult<(Vector<T>, Matrix<T>)>;
    fn schur(&self, a: &Matrix<T>) -> MatResult<(Matrix<T>, Matrix<T>)>;
    fn polar(&self, a: &Matrix<T>) -> (Matrix<T>, Matrix<T>);
    fn hessenberg(&self, a: &Matrix<T>) -> MatResult<(Matrix<T>, Matrix<T>)>;
    fn rrqr(&self, a: &Matrix<T>) -> (Matrix<T>, Matrix<T>, Vec<usize>);
    fn gsvd(
        &self,
        a: &Matrix<T>,
        b: &Matrix<T>,
    ) -> MatResult<(Matrix<T>, Matrix<T>, Matrix<T>, Vector<T>, Vector<T>)>;
    /// Generalized eigenvalue decomposition: Ax = λBx.
    /// Requires B to be Hermitian positive definite (uses Cholesky reduction internally).
    fn gevd(&self, a: &Matrix<T>, b: &Matrix<T>) -> MatResult<(Vector<T>, Matrix<T>)>;
}

/// Linear system solver operations trait.
pub trait SolverOps<T: Scalar> {
    fn solve(&self, a: &Matrix<T>, b: &Vector<T>) -> MatResult<Vector<T>>;
    fn solve_spd(&self, a: &Matrix<T>, b: &Vector<T>) -> MatResult<Vector<T>>;
    fn solve_sparse(&self, a: &Matrix<T>, b: &Vector<T>) -> MatResult<Vector<T>>;
    fn least_squares(&self, a: &Matrix<T>, b: &Vector<T>) -> MatResult<Vector<T>>;
    fn min_norm_solution(&self, a: &Matrix<T>, b: &Vector<T>) -> MatResult<Vector<T>>;
    fn constrained_solve(&self, a: &Matrix<T>, b: &Vector<T>, constraints: &Matrix<T>)
        -> MatResult<Vector<T>>;
    fn lu_solve(&self, a: &Matrix<T>, b: &Vector<T>) -> MatResult<Vector<T>>;
    fn lu_solve_matrix(&self, a: &Matrix<T>, b: &Matrix<T>) -> MatResult<Matrix<T>>;
    /// Weighted least squares: min ||W*(A*x - b)||_2 where W = diag(weights).
    fn weighted_least_squares(
        &self,
        a: &Matrix<T>,
        b: &Vector<T>,
        weights: &Vector<T>,
    ) -> MatResult<Vector<T>>;
}

/// Matrix properties and characteristics analysis trait.
pub trait MatrixProps<T: Scalar> {
    fn determinant(&self, a: &Matrix<T>) -> T;
    fn trace(&self, a: &Matrix<T>) -> T;
    fn rank(&self, a: &Matrix<T>) -> usize;
    fn condition_number(&self, a: &Matrix<T>) -> T;
    fn is_symmetric(&self, a: &Matrix<T>) -> bool;
    fn is_positive_definite(&self, a: &Matrix<T>) -> bool;
    fn is_orthogonal(&self, a: &Matrix<T>) -> bool;
    fn is_unitary(&self, a: &Matrix<T>) -> bool;
    fn is_hermitian(&self, a: &Matrix<T>) -> bool;
    fn is_normal(&self, a: &Matrix<T>) -> bool;
    fn is_diagonal(&self, a: &Matrix<T>) -> bool;
    fn is_triangular(&self, a: &Matrix<T>, upper: bool) -> bool;
    fn is_sparse(&self, a: &Matrix<T>, threshold: T) -> bool;
    fn is_band(&self, a: &Matrix<T>, lower_bandwidth: usize, upper_bandwidth: usize) -> bool;
    fn is_toeplitz(&self, a: &Matrix<T>) -> bool;
    fn is_hankel(&self, a: &Matrix<T>) -> bool;
    fn is_circulant(&self, a: &Matrix<T>) -> bool;
    fn frobenius_norm(&self, a: &Matrix<T>) -> T;
    fn spectral_norm(&self, a: &Matrix<T>) -> T;
    fn nuclear_norm(&self, a: &Matrix<T>) -> T;
    fn max_norm(&self, a: &Matrix<T>) -> T;
    fn spectral_radius(&self, a: &Matrix<T>) -> MatResult<T>;
}

// Forward declarations for debug types
pub use backends::cpu_single::{
    BenchmarkResult, ConvergenceInfo, DecompositionType, ErrorAnalysis, MatrixProfile,
    RuntimeStats, StabilityReport,
};

/// Vector space operations trait.
pub trait VectorSpaceOps<T: Scalar> {
    fn gram_schmidt(&self, a: &Matrix<T>) -> Matrix<T>;
    fn projection(&self, a: &Matrix<T>, b: &Vector<T>) -> Vector<T>;
    fn change_basis(&self, a: &Matrix<T>, basis: &Matrix<T>) -> MatResult<Matrix<T>>;
    fn orthogonal_complement(&self, a: &Matrix<T>) -> Matrix<T>;
    fn pca(&self, a: &Matrix<T>, k: usize) -> MatResult<(Matrix<T>, Vector<T>)>;
    fn ica(&self, a: &Matrix<T>, k: usize) -> MatResult<Matrix<T>>;
}

/// Advanced matrix function operations trait.
pub trait AdvancedMatrixFuncs<T: Scalar> {
    fn matrix_exp(&self, a: &Matrix<T>) -> MatResult<Matrix<T>>;
    fn matrix_log(&self, a: &Matrix<T>) -> MatResult<Matrix<T>>;
    fn matrix_sqrt(&self, a: &Matrix<T>) -> MatResult<Matrix<T>>;
    fn matrix_inv_sqrt(&self, a: &Matrix<T>) -> MatResult<Matrix<T>>;
    fn matrix_sin(&self, a: &Matrix<T>) -> Matrix<T>;
    fn matrix_cos(&self, a: &Matrix<T>) -> Matrix<T>;
    fn matrix_sign(&self, a: &Matrix<T>) -> MatResult<Matrix<T>>;
    /// Matrix sign function with determinant. Returns (sign_matrix, det(sign(A))).
    /// det(sign(A)) = (-1)^(# of eigenvalues with negative real part), or 0 if any eigenvalue
    /// has zero real part.
    fn matrix_sign_det(&self, a: &Matrix<T>) -> MatResult<(Matrix<T>, T)>;
    /// Matrix sector function: projects eigenvalues onto {+1, -1, 0} based on whether
    /// their argument (angle from positive real axis) lies within the sector defined by
    /// `theta`. |arg(λ)| < θ → +1, |arg(λ)| > θ → -1, on boundary → 0.
    /// `matrix_sign(a)` is equivalent to `matrix_sector(a, π/2)`.
    fn matrix_sector(&self, a: &Matrix<T>, theta: T) -> MatResult<Matrix<T>>;
    fn matrix_pth_root(&self, a: &Matrix<T>, p: usize) -> MatResult<Matrix<T>>;
    fn matrix_power(&self, a: &Matrix<T>, p: u32) -> MatResult<Matrix<T>>;
    /// Solve continuous-time Lyapunov equation: A*X + X*A^T = C
    fn solve_lyapunov(&self, a: &Matrix<T>, c: &Matrix<T>) -> MatResult<Matrix<T>>;
    /// Solve discrete-time Lyapunov equation: A*X*A^T - X + C = 0
    fn solve_discrete_lyapunov(&self, a: &Matrix<T>, c: &Matrix<T>) -> MatResult<Matrix<T>>;
    fn solve_sylvester(&self, a: &Matrix<T>, b: &Matrix<T>, c: &Matrix<T>) -> MatResult<Matrix<T>>;
}

/// Sparse matrix operations trait.
pub trait SparseOps<T: Scalar> {
    fn sparse_mat_mul(&self, a: &SparseMatrix, b: &SparseMatrix) -> Matrix<T>;
    fn sparse_solve(&self, a: &SparseMatrix, b: &Vector<T>) -> Vector<T>;
    fn sparse_lu(&self, a: &SparseMatrix) -> MatResult<(SparseMatrix, SparseMatrix)>;
    fn sparse_qr(&self, a: &SparseMatrix) -> (Matrix<T>, Matrix<T>);
}

/// Debugging and performance analysis operations trait.
pub trait DebugOps<T: Scalar> {
    fn residual_error(&self, a: &Matrix<T>, x: &Vector<T>, b: &Vector<T>) -> T;
    fn backward_error(&self, a: &Matrix<T>, x: &Vector<T>, b: &Vector<T>) -> T;
    fn condition_warning(&self, a: &Matrix<T>, threshold: T) -> Option<String>;
    fn convergence_history(&self, residuals: &[T]) -> ConvergenceInfo;
    fn runtime_stats(&self) -> RuntimeStats;
    fn verify_decomposition(
        &self,
        original: &Matrix<T>,
        factors: &[&Matrix<T>],
        decomp_type: DecompositionType,
    ) -> T;
    fn benchmark_operation<F>(&self, operation: F, name: &str) -> BenchmarkResult
    where
        F: FnOnce();
    fn matrix_profile(&self, a: &Matrix<T>) -> MatrixProfile;
    fn error_analysis(&self, computed: &Vector<T>, exact: &Vector<T>) -> ErrorAnalysis;
    fn stability_check(&self, a: &Matrix<T>, perturbation_size: T) -> StabilityReport;
}

// Re-export main backends
pub use backends::cpu_multi::CpuMultiBackend;
pub use backends::cpu_single::CpuSingleBackend;

// Re-export backend modules for test access
pub use backends::{cpu_multi, cpu_single};

// Re-export SparseMatrix for public use
pub use backends::cpu_single::SparseMatrix;
