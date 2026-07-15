//! Stack-allocated static matrix with compile-time dimensions.
//!
//! `SMatrix<T, const R, const C>` stores data in a fixed-size `[T; R*C]` array
//! on the stack in row-major order. Ideal for small fixed-size matrices in
//! performance-critical loops (e.g., quantum gate operations).

use crate::{SVector, Scalar};
use std::fmt;

/// Static matrix with rows R and columns C known at compile time.
/// Data is stored row-major in a fixed-size array on the stack.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SMatrix<T: Scalar, const R: usize, const C: usize> {
    pub data: [[T; C]; R],
}

impl<T: Scalar, const R: usize, const C: usize> SMatrix<T, R, C> {
    /// Zero matrix.
    pub fn zeros() -> Self {
        SMatrix {
            data: [[T::zero(); C]; R],
        }
    }

    /// Identity matrix (square: R == C).
    pub fn identity() -> Self {
        let mut m = Self::zeros();
        for i in 0..R.min(C) {
            m.data[i][i] = T::one();
        }
        m
    }

    /// Create from a fixed-size 2D array.
    pub fn from_array(data: [[T; C]; R]) -> Self {
        SMatrix { data }
    }

    pub fn rows(&self) -> usize {
        R
    }
    pub fn cols(&self) -> usize {
        C
    }

    pub fn get(&self, row: usize, col: usize) -> T {
        self.data[row][col]
    }

    pub fn set(&mut self, row: usize, col: usize, value: T) {
        self.data[row][col] = value;
    }

    /// View as a flat slice (row-major). Safe: [[T; C]; R] is contiguous.
    pub fn as_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.data.as_ptr() as *const T, R * C) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.data.as_mut_ptr() as *mut T, R * C) }
    }

    // ── Element-wise operations ──

    /// Element-wise addition (same dimensions).
    pub fn add(&self, other: &Self) -> Self {
        let mut out = Self::zeros();
        for i in 0..R {
            for j in 0..C {
                out.data[i][j] = self.data[i][j] + other.data[i][j];
            }
        }
        out
    }

    /// Element-wise subtraction (same dimensions).
    pub fn sub(&self, other: &Self) -> Self {
        let mut out = Self::zeros();
        for i in 0..R {
            for j in 0..C {
                out.data[i][j] = self.data[i][j] - other.data[i][j];
            }
        }
        out
    }

    /// Scalar multiplication.
    pub fn scale(&self, scalar: T) -> Self {
        let mut out = Self::zeros();
        for i in 0..R {
            for j in 0..C {
                out.data[i][j] = self.data[i][j] * scalar;
            }
        }
        out
    }

    /// Transpose: SMatrix<T, R, C> → SMatrix<T, C, R>
    pub fn transpose(&self) -> SMatrix<T, C, R> {
        let mut out = SMatrix::<T, C, R>::zeros();
        for i in 0..R {
            for j in 0..C {
                out.set(j, i, self.get(i, j));
            }
        }
        out
    }
}

impl<T: Scalar + fmt::Display, const R: usize, const C: usize> fmt::Display for SMatrix<T, R, C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for i in 0..R {
            for j in 0..C {
                write!(f, "{:8.3} ", self.get(i, j))?;
            }
            writeln!(f)?;
        }
        Ok(())
    }
}

// ── Conversion: SMatrix → Matrix ──
impl<T: Scalar, const R: usize, const C: usize> From<SMatrix<T, R, C>> for crate::Matrix<T> {
    fn from(m: SMatrix<T, R, C>) -> crate::Matrix<T> {
        crate::Matrix::from_raw_parts(R, C, m.as_slice().to_vec())
    }
}

// ── Conversion: Matrix → SMatrix (fallible) ──
impl<T: Scalar, const R: usize, const C: usize> TryFrom<crate::Matrix<T>> for SMatrix<T, R, C> {
    type Error = crate::MatError;
    fn try_from(m: crate::Matrix<T>) -> crate::MatResult<Self> {
        if m.rows != R || m.cols != C {
            return Err(crate::MatError::DimensionMismatch {
                expected: format!("{}x{}", R, C),
                got: format!("{}x{}", m.rows, m.cols),
            });
        }
        let mut out = SMatrix::zeros();
        // Copy row by row
        let slice = m.as_slice();
        for i in 0..R {
            for j in 0..C {
                out.data[i][j] = slice[i * C + j];
            }
        }
        Ok(out)
    }
}

// ── Matrix multiply: SMatrix<T, R, K> × SMatrix<T, K, C> → SMatrix<T, R, C> ──

/// Static matrix multiply: C = A * B. Uses system-blas if available.
pub fn smat_mul<T: Scalar, const R: usize, const K: usize, const C: usize>(
    a: &SMatrix<T, R, K>,
    b: &SMatrix<T, K, C>,
) -> SMatrix<T, R, C> {
    #[cfg(feature = "system-blas")]
    {
        use std::any::TypeId;
        if TypeId::of::<T>() == TypeId::of::<f64>() {
            let a_ptr = a.as_slice().as_ptr() as *const f64;
            let b_ptr = b.as_slice().as_ptr() as *const f64;
            let mut result = SMatrix::<f64, R, C>::zeros();
            unsafe {
                crate::backends::cblas_ffi::cblas_dgemm(
                    crate::backends::cblas_ffi::CblasRowMajor,
                    crate::backends::cblas_ffi::CblasNoTrans,
                    crate::backends::cblas_ffi::CblasNoTrans,
                    R as i32,
                    C as i32,
                    K as i32,
                    1.0,
                    a_ptr,
                    K as i32,
                    b_ptr,
                    C as i32,
                    0.0,
                    result.as_mut_slice().as_mut_ptr() as *mut f64,
                    C as i32,
                );
            }
            return unsafe { std::mem::transmute::<SMatrix<f64, R, C>, SMatrix<T, R, C>>(result) };
        }
    }
    let mut out = SMatrix::<T, R, C>::zeros();
    for i in 0..R {
        for j in 0..C {
            let mut sum = T::zero();
            for k in 0..K {
                sum += a.get(i, k) * b.get(k, j);
            }
            out.set(i, j, sum);
        }
    }
    out
}

/// Static matrix-vector multiply: y = A * x.
pub fn smat_vec_mul<T: Scalar, const R: usize, const C: usize>(
    a: &SMatrix<T, R, C>,
    x: &SVector<T, C>,
) -> SVector<T, R> {
    let mut out = SVector::<T, R>::zeros();
    for i in 0..R {
        let mut sum = T::zero();
        for j in 0..C {
            sum += a.get(i, j) * x.get(j);
        }
        out.set(i, sum);
    }
    out
}

// ── Square matrix operations ──

impl<T: Scalar, const N: usize> SMatrix<T, N, N> {
    /// LU decomposition with partial pivoting. Returns (L, U, perm) where perm[i]
    /// is the original row index at position i after pivoting (PA = LU).
    pub fn lu_decompose(
        &self,
    ) -> crate::MatResult<(SMatrix<T, N, N>, SMatrix<T, N, N>, [usize; N])> {
        let n = N;
        let mut l = SMatrix::<T, N, N>::zeros();
        let mut u = *self;
        let mut perm = [0usize; N];
        for i in 0..n {
            perm[i] = i;
            l.set(i, i, T::one());
        }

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
                    let t = u.get(k, j);
                    u.set(k, j, u.get(max_row, j));
                    u.set(max_row, j, t);
                }
                for j in 0..k {
                    let t = l.get(k, j);
                    l.set(k, j, l.get(max_row, j));
                    l.set(max_row, j, t);
                }
                perm.swap(k, max_row);
            }
            let pivot = u.get(k, k);
            if pivot.abs()
                <= T::from_f64(crate::utils::numerical_precision::decomposition_tolerance())
            {
                return Err(crate::MatError::SingularMatrix {
                    details: format!("zero pivot at column {}", k),
                });
            }
            for i in (k + 1)..n {
                let factor = u.get(i, k) / pivot;
                l.set(i, k, factor);
                for j in k..n {
                    u.set(i, j, u.get(i, j) - factor * u.get(k, j));
                }
            }
        }
        Ok((l, u, perm))
    }

    /// Cholesky decomposition. Returns L where A = L * L^H. Fails if not SPD.
    pub fn cholesky(&self) -> crate::MatResult<SMatrix<T, N, N>> {
        let mut l = SMatrix::<T, N, N>::zeros();
        for j in 0..N {
            let mut sum = T::zero();
            for k in 0..j {
                sum += l.get(j, k).conj() * l.get(j, k);
            }
            let diag = self.get(j, j) - sum;
            if diag <= T::zero() {
                return Err(crate::MatError::NotPositiveDefinite {
                    details: format!("non-positive diagonal at {}: {:.2e}", j, diag.to_f64()),
                });
            }
            l.set(j, j, diag.sqrt());
            for i in (j + 1)..N {
                let mut s = T::zero();
                // Correct Hermitian form: sum L[i,k] * conj(L[j,k])
                for k in 0..j {
                    s += l.get(i, k) * l.get(j, k).conj();
                }
                l.set(i, j, (self.get(i, j) - s) / l.get(j, j));
            }
        }
        Ok(l)
    }

    /// Determinant via LU decomposition.
    pub fn det(&self) -> crate::MatResult<T> {
        let (_l, u, perm) = self.lu_decompose()?;
        let mut det = T::one();
        for i in 0..N {
            det *= u.get(i, i);
        }
        // Count parity of permutation via cycle decomposition
        let mut visited = [false; N];
        let mut swap_count = 0usize;
        for i in 0..N {
            if visited[i] {
                continue;
            }
            let mut cycle_len = 0;
            let mut j = i;
            while !visited[j] {
                visited[j] = true;
                j = perm[j];
                cycle_len += 1;
            }
            swap_count += cycle_len - 1;
        }
        if swap_count % 2 == 1 {
            det = -det;
        }
        Ok(det)
    }

    /// Matrix inverse via LU decomposition with permutation.
    pub fn inverse(&self) -> crate::MatResult<SMatrix<T, N, N>> {
        let n = N;
        let (l, u, perm) = self.lu_decompose()?;
        let mut inv = SMatrix::<T, N, N>::zeros();

        for j in 0..n {
            // Forward substitution: L * y = P * e_j
            // (P * e_j)[i] = 1 if perm[i] == j, else 0
            let mut y = [T::zero(); N];
            for i in 0..n {
                let mut s = T::zero();
                for k in 0..i {
                    s += l.get(i, k) * y[k];
                }
                let rhs = if perm[i] == j { T::one() } else { T::zero() };
                y[i] = (rhs - s) / l.get(i, i);
            }
            // Back substitution: U * x = y
            for i in (0..n).rev() {
                let mut s = T::zero();
                for k in (i + 1)..n {
                    s += u.get(i, k) * inv.get(k, j);
                }
                inv.set(i, j, (y[i] - s) / u.get(i, i));
            }
        }
        Ok(inv)
    }
}

// ── Type aliases for common sizes ──

pub type SMatrix1x1<T = f64> = SMatrix<T, 1, 1>;
pub type SMatrix2x2<T = f64> = SMatrix<T, 2, 2>;
pub type SMatrix3x3<T = f64> = SMatrix<T, 3, 3>;
pub type SMatrix4x4<T = f64> = SMatrix<T, 4, 4>;
pub type SMatrix8x8<T = f64> = SMatrix<T, 8, 8>;
pub type SMatrix16x16<T = f64> = SMatrix<T, 16, 16>;

pub type SVector1<T = f64> = SVector<T, 1>;
pub type SVector2<T = f64> = SVector<T, 2>;
pub type SVector4<T = f64> = SVector<T, 4>;
pub type SVector8<T = f64> = SVector<T, 8>;
pub type SVector16<T = f64> = SVector<T, 16>;
pub type SVector32<T = f64> = SVector<T, 32>;
pub type SVector64<T = f64> = SVector<T, 64>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_smatrix_mul_2x2() {
        let a = SMatrix::<f64, 2, 2>::from_array([[1.0, 2.0], [3.0, 4.0]]);
        let b = SMatrix::<f64, 2, 2>::from_array([[5.0, 6.0], [7.0, 8.0]]);
        let c = smat_mul(&a, &b);
        assert!((c.get(0, 0) - 19.0).abs() < 1e-10);
        assert!((c.get(0, 1) - 22.0).abs() < 1e-10);
        assert!((c.get(1, 0) - 43.0).abs() < 1e-10);
        assert!((c.get(1, 1) - 50.0).abs() < 1e-10);
    }

    #[test]
    fn test_smatrix_transpose() {
        let a = SMatrix::<f64, 2, 3>::from_array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);
        let at = a.transpose();
        assert_eq!(at.rows(), 3);
        assert_eq!(at.cols(), 2);
        assert!((at.get(0, 0) - 1.0).abs() < 1e-10);
        assert!((at.get(2, 1) - 6.0).abs() < 1e-10);
    }

    #[test]
    fn test_smatrix_lu() {
        let a =
            SMatrix::<f64, 3, 3>::from_array([[4.0, 3.0, 2.0], [3.0, 5.0, 1.0], [2.0, 1.0, 6.0]]);
        let (_l, _u, _perm) = a.lu_decompose().unwrap();
        for i in 0..3 {
            assert!((_l.get(i, i) - 1.0).abs() < 1e-10);
        }
    }

    #[test]
    fn test_smatrix_cholesky() {
        let a = SMatrix::<f64, 2, 2>::from_array([[4.0, 1.0], [1.0, 3.0]]);
        let l = a.cholesky().unwrap();
        let recon = smat_mul(&l, &l.transpose());
        for i in 0..2 {
            for j in 0..2 {
                assert!((recon.get(i, j) - a.get(i, j)).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn test_smatrix_inverse() {
        let a = SMatrix::<f64, 2, 2>::from_array([[4.0, 1.0], [1.0, 3.0]]);
        let inv = a.inverse().unwrap();
        let prod = smat_mul(&a, &inv);
        assert!((prod.get(0, 0) - 1.0).abs() < 1e-10);
        assert!(prod.get(0, 1).abs() < 1e-10);
        assert!(prod.get(1, 0).abs() < 1e-10);
        assert!((prod.get(1, 1) - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_smatrix_det() {
        let a =
            SMatrix::<f64, 3, 3>::from_array([[4.0, 3.0, 2.0], [3.0, 5.0, 1.0], [2.0, 1.0, 6.0]]);
        let det = a.det().unwrap();
        let (_l, u, _perm) = a.lu_decompose().unwrap();
        let prod: f64 = (0..3).map(|i| u.get(i, i)).product();
        assert!((det - prod).abs() < 1e-10);
    }

    #[test]
    fn test_smatrix_conversion_roundtrip() {
        let smat = SMatrix::<f64, 3, 2>::from_array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]);
        let mat: crate::Matrix<f64> = smat.into();
        let back: SMatrix<f64, 3, 2> = mat.try_into().unwrap();
        for i in 0..3 {
            for j in 0..2 {
                assert!((smat.get(i, j) - back.get(i, j)).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn test_smatrix_mul_with_lapack() {
        let a = SMatrix::<f64, 16, 16>::zeros();
        let b = SMatrix::<f64, 16, 16>::zeros();
        let _c = smat_mul(&a, &b);
        // Just verifies LAPACK path compiles and runs without panic
    }
}
