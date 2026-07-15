use crate::utils::numerical_precision::*;
use crate::*;

#[derive(Debug, Clone)]
pub struct BasicOpsImpl;

impl<T: Scalar> BasicOps<T> for BasicOpsImpl {
    fn add(&self, a: &Matrix<T>, b: &Matrix<T>) -> Matrix<T> {
        assert_eq!(a.rows, b.rows);
        assert_eq!(a.cols, b.cols);

        let mut result = Matrix::new(a.rows, a.cols);
        for i in 0..a.data.len() {
            result.data[i] = a.data[i] + b.data[i];
        }
        result
    }

    fn transpose(&self, a: &Matrix<T>) -> Matrix<T> {
        let mut result = Matrix::new(a.cols, a.rows);
        for i in 0..a.rows {
            for j in 0..a.cols {
                result.set(j, i, a.get(i, j));
            }
        }
        result
    }

    fn mat_vec_mul(&self, a: &Matrix<T>, b: &Vector<T>) -> Vector<T> {
        assert_eq!(a.cols, b.len, "Matrix-vector dimensions don't match");

        // ── system-blas: platform BLAS ──
        #[cfg(feature = "system-blas")]
        {
            use std::any::TypeId;
            // f64 via cblas_dgemv
            if TypeId::of::<T>() == TypeId::of::<f64>() {
                let a_f64: &Matrix<f64> =
                    unsafe { &*(a as *const Matrix<T> as *const Matrix<f64>) };
                let b_f64: &Vector<f64> =
                    unsafe { &*(b as *const Vector<T> as *const Vector<f64>) };
                let mut result = Vector::<f64>::new(a.rows);
                unsafe {
                    crate::backends::cblas_ffi::cblas_dgemv(
                        crate::backends::cblas_ffi::CblasRowMajor,
                        crate::backends::cblas_ffi::CblasNoTrans,
                        a.rows as i32,
                        a.cols as i32,
                        1.0,
                        a_f64.as_slice().as_ptr(),
                        a.cols as i32,
                        b_f64.as_slice().as_ptr(),
                        1,
                        0.0,
                        result.as_mut_slice().as_mut_ptr(),
                        1,
                    );
                }
                return unsafe { std::mem::transmute::<Vector<f64>, Vector<T>>(result) };
            }
            // f32 via cblas_sgemv
            if TypeId::of::<T>() == TypeId::of::<f32>() {
                let a_f32: &Matrix<f32> =
                    unsafe { &*(a as *const Matrix<T> as *const Matrix<f32>) };
                let b_f32: &Vector<f32> =
                    unsafe { &*(b as *const Vector<T> as *const Vector<f32>) };
                let mut result = Vector::<f32>::new(a.rows);
                unsafe {
                    crate::backends::cblas_ffi::cblas_sgemv(
                        crate::backends::cblas_ffi::CblasRowMajor,
                        crate::backends::cblas_ffi::CblasNoTrans,
                        a.rows as i32,
                        a.cols as i32,
                        1.0_f32,
                        a_f32.as_slice().as_ptr(),
                        a.cols as i32,
                        b_f32.as_slice().as_ptr(),
                        1,
                        0.0_f32,
                        result.as_mut_slice().as_mut_ptr(),
                        1,
                    );
                }
                return unsafe { std::mem::transmute::<Vector<f32>, Vector<T>>(result) };
            }
        }

        let mut result = Vector::new(a.rows);
        for i in 0..a.rows {
            let mut sum = T::zero();
            for j in 0..a.cols {
                sum += a.get(i, j) * b.get(j);
            }
            result.set(i, sum);
        }
        result
    }

    fn dot(&self, a: &Vector<T>, b: &Vector<T>) -> T {
        assert_eq!(a.len, b.len, "Vector lengths must match");

        let mut sum = T::zero();
        for i in 0..a.len {
            sum += a.get(i).conj() * b.get(i);
        }
        sum
    }

    fn cross(&self, a: &Vector<T>, b: &Vector<T>) -> Vector<T> {
        assert_eq!(a.len, 3, "Cross product requires 3D vectors");
        assert_eq!(b.len, 3, "Cross product requires 3D vectors");

        let mut result = Vector::new(3);
        result.set(0, a.get(1) * b.get(2) - a.get(2) * b.get(1));
        result.set(1, a.get(2) * b.get(0) - a.get(0) * b.get(2));
        result.set(2, a.get(0) * b.get(1) - a.get(1) * b.get(0));
        result
    }

    fn vec_norm(&self, a: &Vector<T>, norm_type: NormType) -> T {
        match norm_type {
            NormType::Frobenius | NormType::L2 => {
                let sum: T = a.data.iter().map(|x| (*x).conj() * *x).sum();
                sum.sqrt()
            }
            NormType::L1 => a.data.iter().map(|x| x.abs()).sum::<T>(),
            NormType::Infinity | NormType::LInf => a
                .data
                .iter()
                .map(|x| x.abs())
                .fold(T::zero(), |a, b| a.max(b)),
        }
    }

    fn subtract(&self, a: &Matrix<T>, b: &Matrix<T>) -> Matrix<T> {
        assert_eq!(a.rows, b.rows);
        assert_eq!(a.cols, b.cols);

        let mut result = Matrix::new(a.rows, a.cols);
        for i in 0..a.data.len() {
            result.data[i] = a.data[i] - b.data[i];
        }
        result
    }

    fn multiply(&self, a: &Matrix<T>, b: &Matrix<T>) -> Matrix<T> {
        assert_eq!(a.cols, b.rows);

        // ── system-blas: platform BLAS (Accelerate/OpenBLAS/MKL) ──
        #[cfg(feature = "system-blas")]
        {
            use std::any::TypeId;
            // f64 via cblas_dgemm
            if TypeId::of::<T>() == TypeId::of::<f64>() {
                let a_f64: &Matrix<f64> =
                    unsafe { &*(a as *const Matrix<T> as *const Matrix<f64>) };
                let b_f64: &Matrix<f64> =
                    unsafe { &*(b as *const Matrix<T> as *const Matrix<f64>) };
                let mut result = Matrix::<f64>::new(a.rows, b.cols);
                unsafe {
                    crate::backends::cblas_ffi::cblas_dgemm(
                        crate::backends::cblas_ffi::CblasRowMajor,
                        crate::backends::cblas_ffi::CblasNoTrans,
                        crate::backends::cblas_ffi::CblasNoTrans,
                        a.rows as i32,
                        b.cols as i32,
                        a.cols as i32,
                        1.0,
                        a_f64.as_slice().as_ptr(),
                        a.cols as i32,
                        b_f64.as_slice().as_ptr(),
                        b.cols as i32,
                        0.0,
                        result.as_mut_slice().as_mut_ptr(),
                        b.cols as i32,
                    );
                }
                // SAFETY: TypeId check guarantees T == f64
                return unsafe { std::mem::transmute::<Matrix<f64>, Matrix<T>>(result) };
            }
            // f32 via cblas_sgemm
            if TypeId::of::<T>() == TypeId::of::<f32>() {
                let a_f32: &Matrix<f32> =
                    unsafe { &*(a as *const Matrix<T> as *const Matrix<f32>) };
                let b_f32: &Matrix<f32> =
                    unsafe { &*(b as *const Matrix<T> as *const Matrix<f32>) };
                let mut result = Matrix::<f32>::new(a.rows, b.cols);
                unsafe {
                    crate::backends::cblas_ffi::cblas_sgemm(
                        crate::backends::cblas_ffi::CblasRowMajor,
                        crate::backends::cblas_ffi::CblasNoTrans,
                        crate::backends::cblas_ffi::CblasNoTrans,
                        a.rows as i32,
                        b.cols as i32,
                        a.cols as i32,
                        1.0_f32,
                        a_f32.as_slice().as_ptr(),
                        a.cols as i32,
                        b_f32.as_slice().as_ptr(),
                        b.cols as i32,
                        0.0_f32,
                        result.as_mut_slice().as_mut_ptr(),
                        b.cols as i32,
                    );
                }
                return unsafe { std::mem::transmute::<Matrix<f32>, Matrix<T>>(result) };
            }
        }

        // ── blas feature: pure Rust matrixmultiply crate ──
        #[cfg(feature = "blas")]
        {
            use std::any::TypeId;
            if TypeId::of::<T>() == TypeId::of::<f64>() {
                let a_f64: &Matrix<f64> =
                    unsafe { &*(a as *const Matrix<T> as *const Matrix<f64>) };
                let b_f64: &Matrix<f64> =
                    unsafe { &*(b as *const Matrix<T> as *const Matrix<f64>) };
                let mut result = Matrix::<f64>::new(a.rows, b.cols);
                unsafe {
                    matrixmultiply::dgemm(
                        a.rows,
                        a.cols,
                        b.cols, // m, k, n
                        1.0,
                        a_f64.data.as_ptr(),
                        a.cols as isize,
                        1,
                        b_f64.data.as_ptr(),
                        b.cols as isize,
                        1,
                        0.0,
                        result.data.as_mut_ptr(),
                        b.cols as isize,
                        1,
                    );
                }
                // SAFETY: TypeId check guarantees T == f64
                return unsafe { std::mem::transmute::<Matrix<f64>, Matrix<T>>(result) };
            }
        }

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

    fn scalar_multiply(&self, a: &Matrix<T>, scalar: T) -> Matrix<T> {
        let mut result = Matrix::new(a.rows, a.cols);
        for i in 0..a.data.len() {
            result.data[i] = a.data[i] * scalar;
        }
        result
    }

    fn inverse(&self, a: &Matrix<T>) -> MatResult<Matrix<T>> {
        if a.rows != a.cols {
            return Err(MatError::NotSquare {
                rows: a.rows,
                cols: a.cols,
            });
        }
        let n = a.rows;

        // ── system-blas: use LAPACK dgetrf + dgetri ──
        #[cfg(feature = "system-blas")]
        {
            use std::any::TypeId;
            if TypeId::of::<T>() == TypeId::of::<f64>() {
                let a_f64: &Matrix<f64> =
                    unsafe { &*(a as *const Matrix<T> as *const Matrix<f64>) };
                if let Ok(inv) = lapack_inverse_f64(a_f64, n) {
                    return unsafe { Ok(std::mem::transmute::<Matrix<f64>, Matrix<T>>(inv)) };
                }
            }
            if TypeId::of::<T>() == TypeId::of::<f32>() {
                let a_f32: &Matrix<f32> =
                    unsafe { &*(a as *const Matrix<T> as *const Matrix<f32>) };
                if let Ok(inv) = lapack_inverse_f32(a_f32, n) {
                    return unsafe { Ok(std::mem::transmute::<Matrix<f32>, Matrix<T>>(inv)) };
                }
            }
        }

        let mut augmented = Matrix::new(n, 2 * n);

        for i in 0..n {
            for j in 0..n {
                augmented.set(i, j, a.get(i, j));
                augmented.set(i, j + n, if i == j { T::one() } else { T::zero() });
            }
        }

        for i in 0..n {
            let mut max_row = i;
            for k in (i + 1)..n {
                if augmented.get(k, i).abs() > augmented.get(max_row, i).abs() {
                    max_row = k;
                }
            }

            if is_decomposition_zero(augmented.get(max_row, i).to_f64()) {
                return Err(MatError::SingularMatrix {
                    details: "zero pivot encountered during inversion".into(),
                });
            }

            if max_row != i {
                for j in 0..(2 * n) {
                    let temp = augmented.get(i, j);
                    augmented.set(i, j, augmented.get(max_row, j));
                    augmented.set(max_row, j, temp);
                }
            }

            let pivot = augmented.get(i, i);
            for j in 0..(2 * n) {
                augmented.set(i, j, augmented.get(i, j) / pivot);
            }

            for k in 0..n {
                if k != i {
                    let factor = augmented.get(k, i);
                    for j in 0..(2 * n) {
                        augmented.set(k, j, augmented.get(k, j) - factor * augmented.get(i, j));
                    }
                }
            }
        }

        let mut result = Matrix::new(n, n);
        for i in 0..n {
            for j in 0..n {
                result.set(i, j, augmented.get(i, j + n));
            }
        }

        Ok(result)
    }

    fn vec_add(&self, a: &Vector<T>, b: &Vector<T>) -> Vector<T> {
        assert_eq!(a.len, b.len);
        let mut result = Vector::new(a.len);
        for i in 0..a.len {
            result.set(i, a.get(i) + b.get(i));
        }
        result
    }

    fn vec_subtract(&self, a: &Vector<T>, b: &Vector<T>) -> Vector<T> {
        assert_eq!(a.len, b.len);
        let mut result = Vector::new(a.len);
        for i in 0..a.len {
            result.set(i, a.get(i) - b.get(i));
        }
        result
    }

    fn vec_scalar_mul(&self, a: &Vector<T>, scalar: T) -> Vector<T> {
        let mut result = Vector::new(a.len);
        for i in 0..a.len {
            result.set(i, a.get(i) * scalar);
        }
        result
    }

    fn norm(&self, a: &Matrix<T>, norm_type: NormType) -> T {
        match norm_type {
            NormType::Frobenius => {
                let mut sum = T::zero();
                for i in 0..a.data.len() {
                    sum += a.data[i].conj() * a.data[i];
                }
                sum.sqrt()
            }
            NormType::L1 => {
                let mut max_col_sum = T::zero();
                for j in 0..a.cols {
                    let mut col_sum = T::zero();
                    for i in 0..a.rows {
                        col_sum += a.get(i, j).abs();
                    }
                    max_col_sum = max_col_sum.max(col_sum);
                }
                max_col_sum
            }
            NormType::L2 => {
                // Spectral norm = largest singular value
                let decomp = super::decomposition_ops::DecompositionOpsImpl;
                let (_, sigma, _) = decomp.svd(a);
                let mut max_sv = T::zero();
                for i in 0..sigma.rows.min(sigma.cols) {
                    let sv = sigma.get(i, i).abs();
                    if sv > max_sv {
                        max_sv = sv;
                    }
                }
                max_sv
            }
            NormType::Infinity | NormType::LInf => {
                let mut max_val = T::zero();
                for i in 0..a.rows {
                    let mut row_sum = T::zero();
                    for j in 0..a.cols {
                        row_sum += a.get(i, j).abs();
                    }
                    max_val = max_val.max(row_sum);
                }
                max_val
            }
        }
    }

    fn normalize(&self, a: &Vector<T>) -> Vector<T> {
        let norm = self.vec_norm(a, NormType::Frobenius);
        if norm == T::zero() {
            return a.clone();
        }

        let mut result = Vector::new(a.len);
        for i in 0..a.len {
            result.set(i, a.get(i) / norm);
        }
        result
    }

    fn kronecker_product(&self, a: &Matrix<T>, b: &Matrix<T>) -> Matrix<T> {
        let rows = a.rows * b.rows;
        let cols = a.cols * b.cols;
        let mut result = Matrix::new(rows, cols);
        for i in 0..a.rows {
            for j in 0..a.cols {
                let aij = a.get(i, j);
                for k in 0..b.rows {
                    for l in 0..b.cols {
                        result.set(i * b.rows + k, j * b.cols + l, aij * b.get(k, l));
                    }
                }
            }
        }
        result
    }

    fn hadamard_product(&self, a: &Matrix<T>, b: &Matrix<T>) -> Matrix<T> {
        assert_eq!(a.rows, b.rows, "Hadamard product requires same dimensions");
        assert_eq!(a.cols, b.cols, "Hadamard product requires same dimensions");
        let mut result = Matrix::new(a.rows, a.cols);
        for i in 0..a.data.len() {
            result.data[i] = a.data[i] * b.data[i];
        }
        result
    }

    fn conjugate_transpose(&self, a: &Matrix<T>) -> Matrix<T> {
        let mut result = Matrix::new(a.cols, a.rows);
        for i in 0..a.rows {
            for j in 0..a.cols {
                result.set(j, i, a.get(i, j).conj());
            }
        }
        result
    }
}

// ── LAPACK inverse helpers (only compiled with system-blas feature) ──

#[cfg(feature = "system-blas")]
fn lapack_inverse_f64(a: &crate::Matrix<f64>, n: usize) -> crate::MatResult<crate::Matrix<f64>> {
    let mut a_col = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..n {
            a_col[i + j * n] = a.get(i, j);
        }
    }
    let n_i32 = n as i32;
    let mut ipiv = vec![0_i32; n];
    let mut info: i32 = 0;
    unsafe {
        crate::backends::lapack_ffi::dgetrf_(
            &n_i32,
            &n_i32,
            a_col.as_mut_ptr(),
            &n_i32,
            ipiv.as_mut_ptr(),
            &mut info,
        );
    }
    if info < 0 {
        return Err(crate::MatError::InvalidParameter {
            param: "LAPACK".to_string(),
            reason: format!("illegal argument at position {}", -info),
        });
    }
    if info > 0 {
        return Err(crate::MatError::SingularMatrix {
            details: "LAPACK dgetrf: singular".into(),
        });
    }
    // Workspace query for dgetri
    let mut work_query: f64 = 0.0;
    let lwork_query: i32 = -1;
    unsafe {
        crate::backends::lapack_ffi::dgetri_(
            &n_i32,
            a_col.as_mut_ptr(),
            &n_i32,
            ipiv.as_ptr(),
            &mut work_query,
            &lwork_query,
            &mut info,
        );
    }
    let lwork = work_query as i32;
    let mut work = vec![0.0_f64; lwork as usize];
    unsafe {
        crate::backends::lapack_ffi::dgetri_(
            &n_i32,
            a_col.as_mut_ptr(),
            &n_i32,
            ipiv.as_ptr(),
            work.as_mut_ptr(),
            &lwork,
            &mut info,
        );
    }
    if info < 0 {
        return Err(crate::MatError::InvalidParameter {
            param: "LAPACK".to_string(),
            reason: format!("illegal argument at position {}", -info),
        });
    }
    if info > 0 {
        return Err(crate::MatError::SingularMatrix {
            details: "LAPACK dgetri: singular".into(),
        });
    }
    let mut inv = crate::Matrix::<f64>::new(n, n);
    for i in 0..n {
        for j in 0..n {
            inv.set(i, j, a_col[i + j * n]);
        }
    }
    Ok(inv)
}

#[cfg(feature = "system-blas")]
fn lapack_inverse_f32(a: &crate::Matrix<f32>, n: usize) -> crate::MatResult<crate::Matrix<f32>> {
    let mut a_col = vec![0.0_f32; n * n];
    for i in 0..n {
        for j in 0..n {
            a_col[i + j * n] = a.get(i, j);
        }
    }
    let n_i32 = n as i32;
    let mut ipiv = vec![0_i32; n];
    let mut info: i32 = 0;
    unsafe {
        crate::backends::lapack_ffi::sgetrf_(
            &n_i32,
            &n_i32,
            a_col.as_mut_ptr(),
            &n_i32,
            ipiv.as_mut_ptr(),
            &mut info,
        );
    }
    if info < 0 {
        return Err(crate::MatError::InvalidParameter {
            param: "LAPACK".to_string(),
            reason: format!("illegal argument at position {}", -info),
        });
    }
    if info > 0 {
        return Err(crate::MatError::SingularMatrix {
            details: "LAPACK sgetrf: singular".into(),
        });
    }
    let mut work_query: f32 = 0.0;
    let lwork_query: i32 = -1;
    unsafe {
        crate::backends::lapack_ffi::sgetri_(
            &n_i32,
            a_col.as_mut_ptr(),
            &n_i32,
            ipiv.as_ptr(),
            &mut work_query,
            &lwork_query,
            &mut info,
        );
    }
    let lwork = work_query as i32;
    let mut work = vec![0.0_f32; lwork as usize];
    unsafe {
        crate::backends::lapack_ffi::sgetri_(
            &n_i32,
            a_col.as_mut_ptr(),
            &n_i32,
            ipiv.as_ptr(),
            work.as_mut_ptr(),
            &lwork,
            &mut info,
        );
    }
    if info < 0 {
        return Err(crate::MatError::InvalidParameter {
            param: "LAPACK".to_string(),
            reason: format!("illegal argument at position {}", -info),
        });
    }
    if info > 0 {
        return Err(crate::MatError::SingularMatrix {
            details: "LAPACK sgetri: singular".into(),
        });
    }
    let mut inv = crate::Matrix::<f32>::new(n, n);
    for i in 0..n {
        for j in 0..n {
            inv.set(i, j, a_col[i + j * n]);
        }
    }
    Ok(inv)
}
