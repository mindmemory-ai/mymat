use crate::backends::cpu_single::CpuSingleBackend;
use crate::backends::cpu_single::SparseMatrix;
use crate::utils::numerical_precision::decomposition_tolerance;
use crate::*;
use rayon::prelude::*;
use std::time::Instant;

/// CPU multi-threaded backend implementation
pub struct CpuMultiBackend {
    #[allow(dead_code)]
    num_threads: usize,
    #[allow(dead_code)]
    precision: PrecisionType,
    #[allow(dead_code)]
    start_time: Option<Instant>,
    single_backend: CpuSingleBackend,
}

impl CpuMultiBackend {
    pub fn new(num_threads: usize) -> Self {
        let actual_threads = if num_threads == 0 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
        } else {
            num_threads
        };

        Self {
            num_threads: actual_threads,
            precision: PrecisionType::Double,
            start_time: None,
            single_backend: CpuSingleBackend::new(),
        }
    }

    #[allow(dead_code)]
    fn time_start(&mut self) {
        self.start_time = Some(Instant::now());
    }

    #[allow(dead_code)]
    fn time_elapsed(&self) -> f64 {
        self.start_time
            .map(|start| start.elapsed().as_secs_f64() * 1000.0)
            .unwrap_or(0.0)
    }

    /// Parallel matrix multiplication using rayon
    fn parallel_mat_mul(&self, a: &Matrix<f64>, b: &Matrix<f64>) -> Matrix<f64> {
        assert_eq!(
            a.cols, b.rows,
            "Matrix dimensions don't match for multiplication"
        );

        let m = a.rows;
        let k = a.cols;
        let n = b.cols;
        let mut result = Matrix::<f64>::new(m, n);
        result
            .data
            .par_chunks_mut(n)
            .enumerate()
            .for_each(|(row, out_row)| {
                for col in 0..n {
                    let mut sum = 0.0;
                    for t in 0..k {
                        sum += a.get(row, t) * b.get(t, col);
                    }
                    out_row[col] = sum;
                }
            });
        result
    }

    /// Parallel dot product using rayon
    fn parallel_dot(&self, a: &Vector<f64>, b: &Vector<f64>) -> f64 {
        a.data
            .par_iter()
            .zip(b.data.par_iter())
            .map(|(x, y)| x * y)
            .sum()
    }

    /// Parallel vector addition using rayon
    fn parallel_vec_add(&self, a: &Vector<f64>, b: &Vector<f64>) -> Vector<f64> {
        let data: Vec<f64> = a
            .data
            .par_iter()
            .zip(b.data.par_iter())
            .map(|(x, y)| x + y)
            .collect();
        Vector { len: a.len, data }
    }

    /// Parallel matrix transpose using rayon
    fn parallel_transpose(&self, a: &Matrix<f64>) -> Matrix<f64> {
        let mut result = Matrix::<f64>::new(a.cols, a.rows);
        result
            .data
            .par_chunks_mut(a.rows)
            .enumerate()
            .for_each(|(new_row, out_row)| {
                for col in 0..a.rows {
                    out_row[col] = a.get(col, new_row);
                }
            });
        result
    }

    /// Parallel LU decomposition using rayon (f64-specific)
    fn parallel_lu_decompose(
        &self,
        a: &Matrix<f64>,
    ) -> MatResult<(Matrix<f64>, Matrix<f64>, usize, Vec<usize>)> {
        let n = a.rows;
        if a.rows != a.cols {
            return Err(MatError::NotSquare {
                rows: a.rows,
                cols: a.cols,
            });
        }
        let mut l = Matrix::<f64>::new(n, n);
        let mut u = a.clone();
        let mut swap_count: usize = 0;
        let mut perm: Vec<usize> = (0..n).collect();

        for k in 0..n {
            let mut max_row = k;
            let mut max_val = u.get(k, k).abs();
            for i in (k + 1)..n {
                let abs_val = u.get(i, k).abs();
                if abs_val > max_val {
                    max_val = abs_val;
                    max_row = i;
                }
            }

            if max_row != k {
                for j in 0..n {
                    let temp = u.get(k, j);
                    u.set(k, j, u.get(max_row, j));
                    u.set(max_row, j, temp);
                }
                for j in 0..k {
                    let temp = l.get(k, j);
                    l.set(k, j, l.get(max_row, j));
                    l.set(max_row, j, temp);
                }
                perm.swap(k, max_row);
                swap_count += 1;
            }

            let pivot = u.get(k, k);
            if pivot.abs() < decomposition_tolerance() {
                return Err(MatError::SingularMatrix {
                    details: format!("zero pivot at column {}", k),
                });
            }
            l.set(k, k, 1.0);

            let rows: Vec<usize> = ((k + 1)..n).collect();
            let factors: Vec<f64> = rows
                .iter()
                .map(|&i| {
                    let factor = u.get(i, k) / pivot;
                    l.set(i, k, factor);
                    factor
                })
                .collect();

            // Parallel row update (safe pattern: read-only parallel collect + sequential write-back)
            let pivot_row: Vec<f64> = (k..n).map(|j| u.get(k, j)).collect();
            let updates: Vec<(usize, Vec<f64>)> = rows
                .par_iter()
                .zip(factors.par_iter())
                .map(|(&i, &factor)| {
                    let new_vals: Vec<f64> = (k..n)
                        .map(|j| u.get(i, j) - factor * pivot_row[j - k])
                        .collect();
                    (i, new_vals)
                })
                .collect();
            for (i, vals) in updates {
                for (idx, j) in (k..n).enumerate() {
                    u.set(i, j, vals[idx]);
                }
            }
        }

        Ok((l, u, swap_count, perm))
    }

    /// Parallel Cholesky decomposition using rayon (f64-specific)
    fn parallel_cholesky(&self, a: &Matrix<f64>) -> MatResult<Matrix<f64>> {
        let n = a.rows;
        if a.rows != a.cols {
            return Err(MatError::NotSquare {
                rows: a.rows,
                cols: a.cols,
            });
        }
        let mut l = Matrix::<f64>::new(n, n);

        for k in 0..n {
            // Compute diagonal (sequential)
            let mut sum = 0.0;
            for j in 0..k {
                sum += l.get(k, j) * l.get(k, j);
            }
            let diag_val = a.get(k, k) - sum;
            if diag_val <= -decomposition_tolerance() {
                return Err(MatError::NotPositiveDefinite {
                    details: format!("non-positive diagonal at index {}", k),
                });
            }
            let sqrt_val = diag_val.max(0.0).sqrt();
            if sqrt_val < decomposition_tolerance() {
                return Err(MatError::NotPositiveDefinite {
                    details: format!("near-zero diagonal at index {}", k),
                });
            }
            l.set(k, k, sqrt_val);

            // Parallel computation of column k below diagonal
            let rows: Vec<usize> = ((k + 1)..n).collect();
            let results: Vec<(usize, f64)> = rows
                .par_iter()
                .map(|&i| {
                    let mut s = 0.0;
                    for j in 0..k {
                        s += l.get(i, j) * l.get(k, j);
                    }
                    let val = (a.get(i, k) - s) / sqrt_val;
                    (i, val)
                })
                .collect();

            for (i, val) in results {
                l.set(i, k, val);
            }
        }

        Ok(l)
    }

    /// Parallel QR decomposition using rayon (f64-specific)
    fn parallel_qr_decompose(
        &self,
        a: &Matrix<f64>,
    ) -> crate::MatResult<(Matrix<f64>, Matrix<f64>)> {
        let m = a.rows;
        let n = a.cols;
        let mut q = a.clone();
        let mut r = Matrix::<f64>::new(n, n);

        for j in 0..n {
            // Column norm (sequential, O(m))
            let norm: f64 = (0..m).map(|i| q.get(i, j).powi(2)).sum::<f64>().sqrt();
            r.set(j, j, norm);
            if norm > decomposition_tolerance() {
                for i in 0..m {
                    q.set(i, j, q.get(i, j) / norm);
                }
            }

            // Parallel dot products for remaining columns
            if j + 1 < n {
                let remaining = n - (j + 1);
                let q_col_j: Vec<f64> = (0..m).map(|i| q.get(i, j)).collect();

                let dots: Vec<f64> = (0..remaining)
                    .into_par_iter()
                    .map(|t| {
                        let k = j + 1 + t;
                        let mut dot = 0.0;
                        for i in 0..m {
                            dot += q_col_j[i] * q.get(i, k);
                        }
                        dot
                    })
                    .collect();

                for t in 0..remaining {
                    let k = j + 1 + t;
                    let dot = dots[t];
                    r.set(j, k, dot);
                    for i in 0..m {
                        q.set(i, k, q.get(i, k) - dot * q_col_j[i]);
                    }
                }
            }
        }

        // Re-orthogonalization pass
        for j in 0..n {
            for k in 0..j {
                let mut correction = 0.0;
                for i in 0..m {
                    correction += q.get(i, k) * q.get(i, j);
                }
                for i in 0..m {
                    q.set(i, j, q.get(i, j) - correction * q.get(i, k));
                }
                r.set(k, j, r.get(k, j) + correction);
            }
            let re_norm: f64 = (0..m).map(|i| q.get(i, j).powi(2)).sum::<f64>().sqrt();
            if re_norm > 1e-15 {
                for i in 0..m {
                    q.set(i, j, q.get(i, j) / re_norm);
                }
                r.set(j, j, r.get(j, j) * re_norm);
            }
        }

        Ok((q, r))
    }
}

impl Default for CpuMultiBackend {
    fn default() -> Self {
        Self::new(0)
    }
}

// Implement the basic operations by delegating to single-threaded backend
impl<T: Scalar> BasicOps<T> for CpuMultiBackend {
    fn add(&self, a: &Matrix<T>, b: &Matrix<T>) -> Matrix<T> {
        self.single_backend.add(a, b)
    }

    fn transpose(&self, a: &Matrix<T>) -> Matrix<T> {
        if ::std::any::TypeId::of::<T>() == ::std::any::TypeId::of::<f64>() && a.rows >= 128 {
            // SAFETY: TypeId check confirms T == f64 at runtime.
            let a_f64: &Matrix<f64> = unsafe { &*(a as *const Matrix<T> as *const Matrix<f64>) };
            return unsafe {
                ::std::mem::transmute::<Matrix<f64>, Matrix<T>>(self.parallel_transpose(a_f64))
            };
        }
        self.single_backend.transpose(a)
    }

    fn mat_vec_mul(&self, a: &Matrix<T>, b: &Vector<T>) -> Vector<T> {
        self.single_backend.mat_vec_mul(a, b)
    }

    fn dot(&self, a: &Vector<T>, b: &Vector<T>) -> T {
        if ::std::any::TypeId::of::<T>() == ::std::any::TypeId::of::<f64>() && a.len >= 1024 {
            // SAFETY: TypeId check confirms T == f64 at runtime.
            let a_f64: &Vector<f64> = unsafe { &*(a as *const Vector<T> as *const Vector<f64>) };
            let b_f64: &Vector<f64> = unsafe { &*(b as *const Vector<T> as *const Vector<f64>) };
            let result_f64 = self.parallel_dot(a_f64, b_f64);
            return T::from_f64(result_f64);
        }
        self.single_backend.dot(a, b)
    }

    fn cross(&self, a: &Vector<T>, b: &Vector<T>) -> Vector<T> {
        self.single_backend.cross(a, b)
    }

    fn subtract(&self, a: &Matrix<T>, b: &Matrix<T>) -> Matrix<T> {
        self.single_backend.subtract(a, b)
    }

    fn multiply(&self, a: &Matrix<T>, b: &Matrix<T>) -> Matrix<T> {
        if ::std::any::TypeId::of::<T>() == ::std::any::TypeId::of::<f64>() && a.rows >= 128 {
            // SAFETY: TypeId check confirms T == f64 at runtime.
            let a_f64: &Matrix<f64> = unsafe { &*(a as *const Matrix<T> as *const Matrix<f64>) };
            let b_f64: &Matrix<f64> = unsafe { &*(b as *const Matrix<T> as *const Matrix<f64>) };
            return unsafe {
                ::std::mem::transmute::<Matrix<f64>, Matrix<T>>(self.parallel_mat_mul(a_f64, b_f64))
            };
        }
        self.single_backend.multiply(a, b)
    }

    fn scalar_multiply(&self, a: &Matrix<T>, scalar: T) -> Matrix<T> {
        self.single_backend.scalar_multiply(a, scalar)
    }

    fn inverse(&self, a: &Matrix<T>) -> MatResult<Matrix<T>> {
        self.single_backend.inverse(a)
    }

    fn vec_add(&self, a: &Vector<T>, b: &Vector<T>) -> Vector<T> {
        if ::std::any::TypeId::of::<T>() == ::std::any::TypeId::of::<f64>() && a.len >= 1024 {
            // SAFETY: TypeId check confirms T == f64 at runtime.
            let a_f64: &Vector<f64> = unsafe { &*(a as *const Vector<T> as *const Vector<f64>) };
            let b_f64: &Vector<f64> = unsafe { &*(b as *const Vector<T> as *const Vector<f64>) };
            return unsafe {
                ::std::mem::transmute::<Vector<f64>, Vector<T>>(self.parallel_vec_add(a_f64, b_f64))
            };
        }
        self.single_backend.vec_add(a, b)
    }

    fn vec_subtract(&self, a: &Vector<T>, b: &Vector<T>) -> Vector<T> {
        self.single_backend.vec_subtract(a, b)
    }

    fn vec_scalar_mul(&self, a: &Vector<T>, scalar: T) -> Vector<T> {
        self.single_backend.vec_scalar_mul(a, scalar)
    }

    fn norm(&self, a: &Matrix<T>, norm_type: NormType) -> T {
        self.single_backend.norm(a, norm_type)
    }

    fn vec_norm(&self, a: &Vector<T>, norm_type: NormType) -> T {
        self.single_backend.vec_norm(a, norm_type)
    }

    fn normalize(&self, a: &Vector<T>) -> Vector<T> {
        self.single_backend.normalize(a)
    }

    fn kronecker_product(&self, a: &Matrix<T>, b: &Matrix<T>) -> Matrix<T> {
        self.single_backend.kronecker_product(a, b)
    }

    fn hadamard_product(&self, a: &Matrix<T>, b: &Matrix<T>) -> Matrix<T> {
        self.single_backend.hadamard_product(a, b)
    }

    fn conjugate_transpose(&self, a: &Matrix<T>) -> Matrix<T> {
        self.single_backend.conjugate_transpose(a)
    }
}

// Implement DataOps by delegating to single-threaded backend
impl<T: Scalar> DataOps<T> for CpuMultiBackend {
    fn matrix(&self, rows: usize, cols: usize, data: Vec<T>) -> Matrix<T> {
        self.single_backend.matrix(rows, cols, data)
    }

    fn vector(&self, data: Vec<T>) -> Vector<T> {
        self.single_backend.vector(data)
    }

    fn zeros(&self, rows: usize, cols: usize) -> Matrix<T> {
        self.single_backend.zeros(rows, cols)
    }

    fn ones(&self, rows: usize, cols: usize) -> Matrix<T> {
        self.single_backend.ones(rows, cols)
    }

    fn identity(&self, n: usize) -> Matrix<T> {
        self.single_backend.identity(n)
    }

    fn diagonal(&self, diag: &Vector<T>) -> Matrix<T> {
        self.single_backend.diagonal(diag)
    }

    fn toeplitz(&self, col: &Vector<T>, row: Option<&Vector<T>>) -> Matrix<T> {
        self.single_backend.toeplitz(col, row)
    }

    fn hankel(&self, col: &Vector<T>, row: Option<&Vector<T>>) -> Matrix<T> {
        self.single_backend.hankel(col, row)
    }

    fn circulant(&self, first_row: &Vector<T>) -> Matrix<T> {
        self.single_backend.circulant(first_row)
    }

    fn hilbert(&self, n: usize) -> Matrix<T> {
        self.single_backend.hilbert(n)
    }

    fn vandermonde(&self, alpha: &Vector<T>, n: usize) -> Matrix<T> {
        self.single_backend.vandermonde(alpha, n)
    }

    fn random(&self, rows: usize, cols: usize) -> Matrix<T> {
        self.single_backend.random(rows, cols)
    }

    fn linspace(&self, start: T, end: T, n: usize) -> Vector<T> {
        self.single_backend.linspace(start, end, n)
    }

    fn slice(
        &self,
        a: &Matrix<T>,
        row_range: (usize, usize),
        col_range: (usize, usize),
    ) -> Matrix<T> {
        self.single_backend.slice(a, row_range, col_range)
    }

    fn reshape(&self, a: &Matrix<T>, new_rows: usize, new_cols: usize) -> Matrix<T> {
        self.single_backend.reshape(a, new_rows, new_cols)
    }

    fn concatenate(&self, matrices: &[&Matrix<T>], axis: usize) -> Matrix<T> {
        self.single_backend.concatenate(matrices, axis)
    }

    fn pascal(&self, n: usize) -> Matrix<T> {
        self.single_backend.pascal(n)
    }

    fn from_2d_array(&self, data: &[Vec<T>]) -> Matrix<T> {
        self.single_backend.from_2d_array(data)
    }
}

//
// SAFETY: Parallel f64 decomposition methods use TypeId dispatch to
// confirm T == f64 at runtime before unsafe pointer casts and transmute.
//
// Why this is sound:
// 1. TypeId::of::<T>() == TypeId::of::<f64>() guarantees T == f64 at runtime
// 2. Matrix<T> layout is identical for all T: (usize, usize, Vec<T>)
// 3. Vec<f64> and Vec<T: Scalar> have identical layout
//    (Scalar: Sized, so no fat pointers / vtable)
// 4. The transmute converts f64→"T" but T==f64, so identity in practice
// 5. If T != f64, the TypeId check fails and we fall to single_backend
//
// Implement DecompositionOps by delegating to single-threaded backend
impl<T: Scalar> DecompositionOps<T> for CpuMultiBackend {
    fn lu_decompose(&self, a: &Matrix<T>) -> MatResult<(Matrix<T>, Matrix<T>, usize, Vec<usize>)> {
        if ::std::any::TypeId::of::<T>() == ::std::any::TypeId::of::<f64>() && a.rows >= 128 {
            let a_f64: &Matrix<f64> = unsafe { &*(a as *const Matrix<T> as *const Matrix<f64>) };
            return unsafe {
                let (l, u, s, perm) = self.parallel_lu_decompose(a_f64)?;
                Ok((
                    ::std::mem::transmute::<Matrix<f64>, Matrix<T>>(l),
                    ::std::mem::transmute::<Matrix<f64>, Matrix<T>>(u),
                    s,
                    perm,
                ))
            };
        }
        self.single_backend.lu_decompose(a)
    }

    fn qr_decompose(&self, a: &Matrix<T>) -> (Matrix<T>, Matrix<T>) {
        if ::std::any::TypeId::of::<T>() == ::std::any::TypeId::of::<f64>()
            && (a.rows >= 128 || a.cols >= 128)
        {
            // SAFETY: TypeId check confirms T == f64 at runtime.
            let a_f64: &Matrix<f64> = unsafe { &*(a as *const Matrix<T> as *const Matrix<f64>) };
            if let Ok((q, r)) = self.parallel_qr_decompose(a_f64) {
                // SAFETY: T == f64; Matrix<f64> and Matrix<T> share identical layout.
                return unsafe {
                    (
                        ::std::mem::transmute::<Matrix<f64>, Matrix<T>>(q),
                        ::std::mem::transmute::<Matrix<f64>, Matrix<T>>(r),
                    )
                };
            }
        }
        self.single_backend.qr_decompose(a)
    }

    fn cholesky(&self, a: &Matrix<T>) -> MatResult<Matrix<T>> {
        if ::std::any::TypeId::of::<T>() == ::std::any::TypeId::of::<f64>() && a.rows >= 128 {
            // SAFETY: TypeId check confirms T == f64 at runtime.
            let a_f64: &Matrix<f64> = unsafe { &*(a as *const Matrix<T> as *const Matrix<f64>) };
            if let Ok(l) = self.parallel_cholesky(a_f64) {
                // SAFETY: T == f64; Matrix<f64> and Matrix<T> share identical layout.
                return unsafe { Ok(::std::mem::transmute::<Matrix<f64>, Matrix<T>>(l)) };
            }
        }
        self.single_backend.cholesky(a)
    }

    fn svd(&self, a: &Matrix<T>) -> (Matrix<T>, Matrix<T>, Matrix<T>) {
        self.single_backend.svd(a)
    }

    fn eigen(&self, a: &Matrix<T>) -> MatResult<(Vector<T>, Matrix<T>)> {
        self.single_backend.eigen(a)
    }

    fn schur(&self, a: &Matrix<T>) -> MatResult<(Matrix<T>, Matrix<T>)> {
        self.single_backend.schur(a)
    }

    fn polar(&self, a: &Matrix<T>) -> (Matrix<T>, Matrix<T>) {
        self.single_backend.polar(a)
    }

    fn hessenberg(&self, a: &Matrix<T>) -> MatResult<(Matrix<T>, Matrix<T>)> {
        self.single_backend.hessenberg(a)
    }

    fn rrqr(&self, a: &Matrix<T>) -> (Matrix<T>, Matrix<T>, Vec<usize>) {
        self.single_backend.rrqr(a)
    }

    fn gsvd(
        &self,
        a: &Matrix<T>,
        b: &Matrix<T>,
    ) -> MatResult<(Matrix<T>, Matrix<T>, Matrix<T>, Vector<T>, Vector<T>)> {
        self.single_backend.gsvd(a, b)
    }

    fn gevd(&self, a: &Matrix<T>, b: &Matrix<T>) -> MatResult<(Vector<T>, Matrix<T>)> {
        self.single_backend.gevd(a, b)
    }
}

// Implement SolverOps by delegating to single-threaded backend
impl<T: Scalar> SolverOps<T> for CpuMultiBackend {
    fn solve(&self, a: &Matrix<T>, b: &Vector<T>) -> MatResult<Vector<T>> {
        self.single_backend.solve(a, b)
    }

    fn solve_spd(&self, a: &Matrix<T>, b: &Vector<T>) -> MatResult<Vector<T>> {
        self.single_backend.solve_spd(a, b)
    }

    fn solve_sparse(&self, a: &Matrix<T>, b: &Vector<T>) -> MatResult<Vector<T>> {
        self.single_backend.solve_sparse(a, b)
    }

    fn least_squares(&self, a: &Matrix<T>, b: &Vector<T>) -> MatResult<Vector<T>> {
        self.single_backend.least_squares(a, b)
    }

    fn min_norm_solution(&self, a: &Matrix<T>, b: &Vector<T>) -> MatResult<Vector<T>> {
        self.single_backend.min_norm_solution(a, b)
    }

    fn constrained_solve(
        &self,
        a: &Matrix<T>,
        b: &Vector<T>,
        constraints: &Matrix<T>,
    ) -> MatResult<Vector<T>> {
        self.single_backend.constrained_solve(a, b, constraints)
    }

    fn lu_solve(&self, a: &Matrix<T>, b: &Vector<T>) -> MatResult<Vector<T>> {
        self.single_backend.lu_solve(a, b)
    }

    fn lu_solve_matrix(&self, a: &Matrix<T>, b: &Matrix<T>) -> MatResult<Matrix<T>> {
        self.single_backend.lu_solve_matrix(a, b)
    }

    fn weighted_least_squares(
        &self,
        a: &Matrix<T>,
        b: &Vector<T>,
        weights: &Vector<T>,
    ) -> MatResult<Vector<T>> {
        self.single_backend.weighted_least_squares(a, b, weights)
    }
}

// Implement MatrixProps by delegating to single-threaded backend
impl<T: Scalar> MatrixProps<T> for CpuMultiBackend {
    fn determinant(&self, a: &Matrix<T>) -> T {
        self.single_backend.determinant(a)
    }

    fn rank(&self, a: &Matrix<T>) -> usize {
        self.single_backend.rank(a)
    }

    fn trace(&self, a: &Matrix<T>) -> T {
        self.single_backend.trace(a)
    }

    fn condition_number(&self, a: &Matrix<T>) -> T {
        self.single_backend.condition_number(a)
    }

    fn is_symmetric(&self, a: &Matrix<T>) -> bool {
        self.single_backend.is_symmetric(a)
    }

    fn is_positive_definite(&self, a: &Matrix<T>) -> bool {
        self.single_backend.is_positive_definite(a)
    }

    fn is_orthogonal(&self, a: &Matrix<T>) -> bool {
        self.single_backend.is_orthogonal(a)
    }

    fn is_diagonal(&self, a: &Matrix<T>) -> bool {
        self.single_backend.is_diagonal(a)
    }

    fn is_triangular(&self, a: &Matrix<T>, upper: bool) -> bool {
        self.single_backend.is_triangular(a, upper)
    }

    fn is_sparse(&self, a: &Matrix<T>, threshold: T) -> bool {
        self.single_backend.is_sparse(a, threshold)
    }

    fn is_band(&self, a: &Matrix<T>, lower_bandwidth: usize, upper_bandwidth: usize) -> bool {
        self.single_backend
            .is_band(a, lower_bandwidth, upper_bandwidth)
    }

    fn is_toeplitz(&self, a: &Matrix<T>) -> bool {
        self.single_backend.is_toeplitz(a)
    }

    fn is_hankel(&self, a: &Matrix<T>) -> bool {
        self.single_backend.is_hankel(a)
    }

    fn is_circulant(&self, a: &Matrix<T>) -> bool {
        self.single_backend.is_circulant(a)
    }

    fn is_unitary(&self, a: &Matrix<T>) -> bool {
        self.single_backend.is_unitary(a)
    }

    fn is_hermitian(&self, a: &Matrix<T>) -> bool {
        self.single_backend.is_hermitian(a)
    }

    fn is_normal(&self, a: &Matrix<T>) -> bool {
        self.single_backend.is_normal(a)
    }

    fn frobenius_norm(&self, a: &Matrix<T>) -> T {
        self.single_backend.frobenius_norm(a)
    }

    fn spectral_norm(&self, a: &Matrix<T>) -> T {
        self.single_backend.spectral_norm(a)
    }

    fn nuclear_norm(&self, a: &Matrix<T>) -> T {
        self.single_backend.nuclear_norm(a)
    }

    fn max_norm(&self, a: &Matrix<T>) -> T {
        self.single_backend.max_norm(a)
    }

    fn spectral_radius(&self, a: &Matrix<T>) -> MatResult<T> {
        self.single_backend.spectral_radius(a)
    }
}

// Implement DebugOps by delegating to single-threaded backend
impl<T: Scalar> DebugOps<T> for CpuMultiBackend {
    fn residual_error(&self, a: &Matrix<T>, x: &Vector<T>, b: &Vector<T>) -> T {
        self.single_backend.residual_error(a, x, b)
    }

    fn backward_error(&self, a: &Matrix<T>, x: &Vector<T>, b: &Vector<T>) -> T {
        self.single_backend.backward_error(a, x, b)
    }

    fn condition_warning(&self, a: &Matrix<T>, threshold: T) -> Option<String> {
        self.single_backend.condition_warning(a, threshold)
    }

    fn convergence_history(&self, residuals: &[T]) -> crate::backends::cpu_single::ConvergenceInfo {
        self.single_backend.convergence_history(residuals)
    }

    fn runtime_stats(&self) -> crate::backends::cpu_single::RuntimeStats {
        <CpuSingleBackend as DebugOps<T>>::runtime_stats(&self.single_backend)
    }

    fn verify_decomposition(
        &self,
        original: &Matrix<T>,
        factors: &[&Matrix<T>],
        decomp_type: crate::backends::cpu_single::DecompositionType,
    ) -> T {
        self.single_backend
            .verify_decomposition(original, factors, decomp_type)
    }

    fn benchmark_operation<F>(
        &self,
        operation: F,
        name: &str,
    ) -> crate::backends::cpu_single::BenchmarkResult
    where
        F: FnOnce(),
    {
        <CpuSingleBackend as DebugOps<T>>::benchmark_operation(
            &self.single_backend,
            operation,
            name,
        )
    }

    fn matrix_profile(&self, a: &Matrix<T>) -> crate::backends::cpu_single::MatrixProfile {
        self.single_backend.matrix_profile(a)
    }

    fn error_analysis(
        &self,
        computed: &Vector<T>,
        exact: &Vector<T>,
    ) -> crate::backends::cpu_single::ErrorAnalysis {
        self.single_backend.error_analysis(computed, exact)
    }

    fn stability_check(
        &self,
        a: &Matrix<T>,
        perturbation_size: T,
    ) -> crate::backends::cpu_single::StabilityReport {
        self.single_backend.stability_check(a, perturbation_size)
    }
}

// Implement VectorSpaceOps by delegating to single-threaded backend
impl<T: Scalar> VectorSpaceOps<T> for CpuMultiBackend {
    fn gram_schmidt(&self, a: &Matrix<T>) -> Matrix<T> {
        self.single_backend.gram_schmidt(a)
    }

    fn projection(&self, basis: &Matrix<T>, b: &Vector<T>) -> Vector<T> {
        self.single_backend.projection(basis, b)
    }

    fn change_basis(&self, a: &Matrix<T>, basis: &Matrix<T>) -> MatResult<Matrix<T>> {
        self.single_backend.change_basis(a, basis)
    }

    fn orthogonal_complement(&self, basis: &Matrix<T>) -> Matrix<T> {
        self.single_backend.orthogonal_complement(basis)
    }

    fn pca(&self, data: &Matrix<T>, n_components: usize) -> MatResult<(Matrix<T>, Vector<T>)> {
        self.single_backend.pca(data, n_components)
    }

    fn ica(&self, data: &Matrix<T>, n_components: usize) -> MatResult<Matrix<T>> {
        self.single_backend.ica(data, n_components)
    }
}

// Implement AdvancedMatrixFuncs by delegating to single-threaded backend
impl<T: Scalar> AdvancedMatrixFuncs<T> for CpuMultiBackend {
    fn matrix_exp(&self, a: &Matrix<T>) -> MatResult<Matrix<T>> {
        self.single_backend.matrix_exp(a)
    }

    fn matrix_log(&self, a: &Matrix<T>) -> MatResult<Matrix<T>> {
        self.single_backend.matrix_log(a)
    }

    fn matrix_sqrt(&self, a: &Matrix<T>) -> MatResult<Matrix<T>> {
        self.single_backend.matrix_sqrt(a)
    }

    fn matrix_inv_sqrt(&self, a: &Matrix<T>) -> MatResult<Matrix<T>> {
        self.single_backend.matrix_inv_sqrt(a)
    }

    fn matrix_sin(&self, a: &Matrix<T>) -> Matrix<T> {
        self.single_backend.matrix_sin(a)
    }

    fn matrix_cos(&self, a: &Matrix<T>) -> Matrix<T> {
        self.single_backend.matrix_cos(a)
    }

    fn matrix_sign(&self, a: &Matrix<T>) -> MatResult<Matrix<T>> {
        self.single_backend.matrix_sign(a)
    }

    fn matrix_sign_det(&self, a: &Matrix<T>) -> MatResult<(Matrix<T>, T)> {
        self.single_backend.matrix_sign_det(a)
    }

    fn matrix_sector(&self, a: &Matrix<T>, theta: T) -> MatResult<Matrix<T>> {
        self.single_backend.matrix_sector(a, theta)
    }

    fn matrix_pth_root(&self, a: &Matrix<T>, p: usize) -> MatResult<Matrix<T>> {
        self.single_backend.matrix_pth_root(a, p)
    }

    fn matrix_power(&self, a: &Matrix<T>, p: u32) -> MatResult<Matrix<T>> {
        self.single_backend.matrix_power(a, p)
    }

    fn solve_lyapunov(&self, a: &Matrix<T>, c: &Matrix<T>) -> MatResult<Matrix<T>> {
        self.single_backend.solve_lyapunov(a, c)
    }

    fn solve_discrete_lyapunov(&self, a: &Matrix<T>, c: &Matrix<T>) -> MatResult<Matrix<T>> {
        self.single_backend.solve_discrete_lyapunov(a, c)
    }

    fn solve_sylvester(&self, a: &Matrix<T>, b: &Matrix<T>, c: &Matrix<T>) -> MatResult<Matrix<T>> {
        self.single_backend.solve_sylvester(a, b, c)
    }
}

// Implement SparseOps by delegating to single-threaded backend
impl<T: Scalar> SparseOps<T> for CpuMultiBackend {
    fn sparse_mat_mul(&self, a: &SparseMatrix, b: &SparseMatrix) -> Matrix<T> {
        self.single_backend.sparse_mat_mul(a, b)
    }

    fn sparse_solve(&self, a: &SparseMatrix, b: &Vector<T>) -> Vector<T> {
        self.single_backend.sparse_solve(a, b)
    }

    fn sparse_lu(&self, a: &SparseMatrix) -> MatResult<(SparseMatrix, SparseMatrix)> {
        <CpuSingleBackend as SparseOps<T>>::sparse_lu(&self.single_backend, a)
    }

    fn sparse_qr(&self, a: &SparseMatrix) -> (Matrix<T>, Matrix<T>) {
        self.single_backend.sparse_qr(a)
    }
}
