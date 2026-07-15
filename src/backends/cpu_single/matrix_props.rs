use super::decomposition_ops::DecompositionOpsImpl;
use crate::utils::numerical_precision::*;
use crate::*;

#[derive(Debug, Clone)]
pub struct MatrixPropsImpl;

impl<T: Scalar> MatrixProps<T> for MatrixPropsImpl {
    fn determinant(&self, a: &Matrix<T>) -> T {
        assert_eq!(a.rows, a.cols, "Matrix must be square");

        if a.rows == 1 {
            return a.get(0, 0);
        }

        if a.rows == 2 {
            return a.get(0, 0) * a.get(1, 1) - a.get(0, 1) * a.get(1, 0);
        }

        let decomp = DecompositionOpsImpl;
        match decomp.lu_decompose(a) {
            Err(_) => {
                // Singular matrix — determinant is zero
                T::zero()
            }
            Ok((_l, u, swaps, _perm)) => {
                let mut det = T::one();
                for i in 0..u.rows {
                    det *= u.get(i, i);
                }
                if swaps % 2 == 1 {
                    det = -det;
                }
                det
            }
        }
    }

    fn trace(&self, a: &Matrix<T>) -> T {
        assert_eq!(a.rows, a.cols, "Matrix must be square");
        let mut sum = T::zero();
        for i in 0..a.rows {
            sum += a.get(i, i);
        }
        sum
    }

    fn rank(&self, a: &Matrix<T>) -> usize {
        let decomp = DecompositionOpsImpl;
        // Use RRQR (rank-revealing QR with column pivoting) for reliable rank determination
        let (_q, r, _perm) = decomp.rrqr(a);

        let min_dim = a.rows.min(a.cols);
        let mut rank = 0;

        let mut max_diag: T = T::zero();
        for i in 0..min_dim {
            max_diag = max_diag.max(r.get(i, i).abs());
        }

        let tolerance = (max_diag * T::from_f64(property_tolerance()))
            .max(T::from_f64(decomposition_tolerance()));

        for i in 0..min_dim {
            if r.get(i, i).abs() > tolerance {
                rank += 1;
            }
        }

        rank
    }

    fn condition_number(&self, a: &Matrix<T>) -> T {
        if a.rows <= 50 && a.cols <= 50 {
            return self.condition_number_exact(a);
        }
        self.condition_number_estimate(a)
    }

    fn is_symmetric(&self, a: &Matrix<T>) -> bool {
        assert_eq!(a.rows, a.cols, "Matrix must be square");

        let tolerance = T::from_f64(property_tolerance());
        for i in 0..a.rows {
            for j in 0..a.cols {
                if (a.get(i, j) - a.get(j, i)).abs() > tolerance {
                    return false;
                }
            }
        }
        true
    }

    fn is_positive_definite(&self, a: &Matrix<T>) -> bool {
        if a.rows != a.cols {
            return false;
        }

        if !self.is_hermitian(a) {
            return false;
        }

        // A Hermitian matrix is positive definite iff Cholesky decomposition succeeds
        let decomp = DecompositionOpsImpl;
        decomp.cholesky(a).is_ok()
    }

    fn is_orthogonal(&self, a: &Matrix<T>) -> bool {
        assert_eq!(a.rows, a.cols, "Matrix must be square");

        // Use A^H (conjugate transpose) for correct complex behavior
        let at = self.transpose(a);
        let mut ah = at.clone();
        for i in 0..ah.rows {
            for j in 0..ah.cols {
                ah.set(i, j, at.get(i, j).conj());
            }
        }
        let ata = self.mat_mul(&ah, a);

        let tolerance = T::from_f64(property_tolerance());

        for i in 0..a.rows {
            for j in 0..a.cols {
                let expected = if i == j { T::one() } else { T::zero() };
                if (ata.get(i, j) - expected).abs() > tolerance {
                    return false;
                }
            }
        }

        true
    }

    fn is_unitary(&self, a: &Matrix<T>) -> bool {
        // A^H * A should equal I (conjugate transpose)
        // For f64/f32, conj() is identity so transpose alone works
        let at = self.transpose(a);
        // Conjugate each element of A^T to get A^H
        let mut ah = Matrix::new(at.rows, at.cols);
        for i in 0..at.rows {
            for j in 0..at.cols {
                ah.set(i, j, at.get(i, j).conj());
            }
        }
        let product = self.mat_mul(&ah, a);
        let tol = T::from_f64(orthogonality_tolerance());
        for i in 0..product.rows {
            for j in 0..product.cols {
                let expected = if i == j { T::one() } else { T::zero() };
                let diff = product.get(i, j) - expected;
                let diff_abs = diff.abs();
                if diff_abs > tol {
                    return false;
                }
            }
        }
        true
    }

    fn is_hermitian(&self, a: &Matrix<T>) -> bool {
        if a.rows != a.cols {
            return false;
        }
        let tol = T::from_f64(property_tolerance());
        for i in 0..a.rows {
            for j in 0..a.cols {
                let diff = a.get(i, j) - a.get(j, i).conj();
                let diff_abs = diff.abs();
                if diff_abs > tol {
                    return false;
                }
            }
        }
        true
    }

    fn is_normal(&self, a: &Matrix<T>) -> bool {
        assert_eq!(a.rows, a.cols, "Matrix must be square");

        let at = self.transpose(a);
        let mut ah = Matrix::new(at.rows, at.cols);
        for i in 0..at.rows {
            for j in 0..at.cols {
                ah.set(i, j, at.get(i, j).conj());
            }
        }
        let aah = self.mat_mul(a, &ah);
        let aha = self.mat_mul(&ah, a);

        let tolerance = T::from_f64(property_tolerance());

        for i in 0..a.rows {
            for j in 0..a.cols {
                if (aah.get(i, j) - aha.get(i, j)).abs() > tolerance {
                    return false;
                }
            }
        }

        true
    }

    fn is_diagonal(&self, a: &Matrix<T>) -> bool {
        let tolerance = T::from_f64(property_tolerance());

        for i in 0..a.rows {
            for j in 0..a.cols {
                if i != j && a.get(i, j).abs() > tolerance {
                    return false;
                }
            }
        }

        true
    }

    fn is_triangular(&self, a: &Matrix<T>, upper: bool) -> bool {
        let tolerance = T::from_f64(property_tolerance());

        if upper {
            for i in 0..a.rows {
                for j in 0..a.cols {
                    if i > j && a.get(i, j).abs() > tolerance {
                        return false;
                    }
                }
            }
        } else {
            for i in 0..a.rows {
                for j in 0..a.cols {
                    if i < j && a.get(i, j).abs() > tolerance {
                        return false;
                    }
                }
            }
        }

        true
    }

    fn is_sparse(&self, a: &Matrix<T>, threshold: T) -> bool {
        let total_elements = a.rows * a.cols;
        let mut zero_count = 0;

        let tolerance = T::from_f64(decomposition_tolerance());

        for i in 0..a.rows {
            for j in 0..a.cols {
                if a.get(i, j).abs() < tolerance {
                    zero_count += 1;
                }
            }
        }

        let sparsity_ratio = T::from_f64(zero_count as f64) / T::from_f64(total_elements as f64);
        sparsity_ratio >= threshold
    }

    fn is_band(&self, a: &Matrix<T>, lower_bandwidth: usize, upper_bandwidth: usize) -> bool {
        let tolerance = T::from_f64(property_tolerance());

        for i in 0..a.rows {
            for j in 0..a.cols {
                let row_diff = i.saturating_sub(j);
                let col_diff = j.saturating_sub(i);

                if (row_diff > lower_bandwidth || col_diff > upper_bandwidth)
                    && a.get(i, j).abs() > tolerance {
                        return false;
                    }
            }
        }

        true
    }

    fn is_toeplitz(&self, a: &Matrix<T>) -> bool {
        let tolerance = T::from_f64(property_tolerance());

        for i in 1..a.rows {
            for j in 1..a.cols {
                if (a.get(i, j) - a.get(i - 1, j - 1)).abs() > tolerance {
                    return false;
                }
            }
        }

        true
    }

    fn is_hankel(&self, a: &Matrix<T>) -> bool {
        let tolerance = T::from_f64(property_tolerance());

        for i in 1..a.rows {
            for j in 0..(a.cols - 1) {
                if (a.get(i, j) - a.get(i - 1, j + 1)).abs() > tolerance {
                    return false;
                }
            }
        }

        true
    }

    fn is_circulant(&self, a: &Matrix<T>) -> bool {
        assert_eq!(a.rows, a.cols, "Matrix must be square for circulant check");
        let n = a.rows;
        let tolerance = T::from_f64(property_tolerance());

        for i in 1..n {
            for j in 0..n {
                let prev_j = if j > 0 { j - 1 } else { n - 1 };
                if (a.get(i, j) - a.get(i - 1, prev_j)).abs() > tolerance {
                    return false;
                }
            }
        }

        true
    }

    fn frobenius_norm(&self, a: &Matrix<T>) -> T {
        let mut sum = T::zero();
        for i in 0..a.rows {
            for j in 0..a.cols {
                let val = a.get(i, j);
                sum += val.conj() * val;
            }
        }
        sum.sqrt()
    }

    fn spectral_norm(&self, a: &Matrix<T>) -> T {
        let decomp = DecompositionOpsImpl;
        let (_u, sigma, _v) = decomp.svd(a);

        let mut max_sigma = T::zero();
        for i in 0..sigma.rows.min(sigma.cols) {
            max_sigma = max_sigma.max(sigma.get(i, i));
        }

        max_sigma
    }

    fn nuclear_norm(&self, a: &Matrix<T>) -> T {
        let decomp = DecompositionOpsImpl;
        let (_u, sigma, _v) = decomp.svd(a);

        let mut sum = T::zero();
        for i in 0..sigma.rows.min(sigma.cols) {
            sum += sigma.get(i, i);
        }

        sum
    }

    fn max_norm(&self, a: &Matrix<T>) -> T {
        let mut max_val = T::zero();
        for i in 0..a.rows {
            for j in 0..a.cols {
                max_val = max_val.max(a.get(i, j).abs());
            }
        }
        max_val
    }

    fn spectral_radius(&self, a: &Matrix<T>) -> MatResult<T> {
        assert_eq!(a.rows, a.cols, "Matrix must be square");

        let decomp = DecompositionOpsImpl;
        let (eigenvals, _eigenvecs) = decomp.eigen(a)?;

        let mut max_abs_eigenval = T::zero();
        for i in 0..eigenvals.len {
            max_abs_eigenval = max_abs_eigenval.max(eigenvals.get(i).abs());
        }

        Ok(max_abs_eigenval)
    }
}

// Helper methods for MatrixPropsImpl
impl MatrixPropsImpl {
    fn transpose<T: Scalar>(&self, a: &Matrix<T>) -> Matrix<T> {
        let mut result = Matrix::new(a.cols, a.rows);
        for i in 0..a.rows {
            for j in 0..a.cols {
                result.set(j, i, a.get(i, j));
            }
        }
        result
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

    fn mat_vec_mul<T: Scalar>(&self, a: &Matrix<T>, x: &Vector<T>) -> Vector<T> {
        assert_eq!(a.cols, x.len, "Matrix columns must match vector length");
        let mut result = Vector::new(a.rows);
        for i in 0..a.rows {
            let mut sum = T::zero();
            for j in 0..a.cols {
                sum += a.get(i, j) * x.get(j);
            }
            result.set(i, sum);
        }
        result
    }

    fn dot<T: Scalar>(&self, a: &Vector<T>, b: &Vector<T>) -> T {
        assert_eq!(a.len, b.len);
        let mut sum = T::zero();
        for i in 0..a.len {
            sum += a.get(i).conj() * b.get(i);
        }
        sum
    }

    fn vec_norm<T: Scalar>(&self, v: &Vector<T>, norm_type: NormType) -> T {
        match norm_type {
            NormType::L2 => {
                let mut sum = T::zero();
                for i in 0..v.len {
                    let val = v.get(i);
                    sum += val.conj() * val;
                }
                sum.sqrt()
            }
            NormType::L1 => {
                let mut sum = T::zero();
                for i in 0..v.len {
                    sum += v.get(i).abs();
                }
                sum
            }
            NormType::Frobenius => self.vec_norm(v, NormType::L2),
            NormType::Infinity | NormType::LInf => {
                let mut max_val = T::zero();
                for i in 0..v.len {
                    max_val = max_val.max(v.get(i).abs());
                }
                max_val
            }
        }
    }

    fn condition_number_exact<T: Scalar>(&self, a: &Matrix<T>) -> T {
        let decomp = DecompositionOpsImpl;
        let (_u, sigma, _v) = decomp.svd(a);

        let min_dim = a.rows.min(a.cols);

        // SVD truncates singular values <= rank_tolerance, so sigma is
        // effective_rank × effective_rank. If sigma is smaller than min_dim,
        // the matrix is rank-deficient → condition number is infinite.
        if sigma.rows < min_dim || sigma.cols < min_dim {
            return T::from_f64(f64::INFINITY);
        }

        let mut max_sigma = T::zero();
        let mut min_sigma = T::from_f64(f64::INFINITY);

        for i in 0..sigma.rows.min(sigma.cols) {
            let s = sigma.get(i, i);
            let s_abs = s.abs();
            max_sigma = max_sigma.max(s_abs);
            min_sigma = min_sigma.min(s_abs);
        }

        let rank_tol = T::from_f64(rank_tolerance());
        if min_sigma <= rank_tol * max_sigma || max_sigma <= T::zero() {
            T::from_f64(f64::INFINITY) // Singular
        } else {
            max_sigma / min_sigma
        }
    }

    fn condition_number_estimate<T: Scalar>(&self, a: &Matrix<T>) -> T {
        // Estimate ||A||_2 via power iteration on A^T*A
        let n = a.cols;
        let max_iters = 20;
        let tol = T::from_f64(1e-6);

        let mut x = Vector::new(n);
        for i in 0..n {
            x.set(i, T::from_f64(1.0 / ((i + 1) as f64).sqrt()));
        }

        let mut sigma_max = T::zero();
        let mut at = self.transpose(a); // hoisted: A does not change
        for i in 0..at.rows {
            for j in 0..at.cols {
                at.set(i, j, at.get(i, j).conj());
            }
        }
        for _iter in 0..max_iters {
            let ax = self.mat_vec_mul(a, &x);
            let z = self.mat_vec_mul(&at, &ax);
            let x_norm_sq = self.dot(&x, &x);
            if x_norm_sq <= T::zero() {
                break;
            }
            let rayleigh = self.dot(&x, &z) / x_norm_sq;
            let sigma_new = if rayleigh > T::zero() {
                rayleigh.sqrt()
            } else {
                T::zero()
            };
            if sigma_max > T::zero() && (sigma_new - sigma_max).abs() < tol * sigma_max {
                sigma_max = sigma_new;
                break;
            }
            sigma_max = sigma_new;
            let z_norm = self.vec_norm(&z, NormType::L2);
            if z_norm <= T::zero() {
                break;
            }
            for i in 0..n {
                x.set(i, z.get(i) / z_norm);
            }
        }

        if sigma_max <= T::zero() {
            return T::from_f64(f64::INFINITY);
        }

        // Estimate sigma_min for square matrices via U diagonal from LU.
        // ||A^{-1}||_2 >= 1/min(|U_ii|) gives a lower bound, which is
        // sufficient for solver routing decisions.
        let sigma_min = if a.rows == a.cols && a.rows > 0 {
            let decomp = DecompositionOpsImpl;
            match decomp.lu_decompose(a) {
                Ok((_l, u, _, _)) => {
                    let mut min_diag = T::from_f64(f64::INFINITY);
                    for i in 0..u.rows {
                        let d = u.get(i, i).abs();
                        if d > T::from_f64(1e-14) {
                            min_diag = min_diag.min(d);
                        }
                    }
                    // 1/max(|U_ii|) approximates sigma_min from below.
                    // Invert: sigma_min ≈ diagonal dominance lower bound.
                    // Use a rough scaling based on max element for better estimate.
                    let mut max_elem = T::zero();
                    for i in 0..a.rows {
                        for j in 0..a.cols {
                            let v = a.get(i, j).abs();
                            if v > max_elem {
                                max_elem = v;
                            }
                        }
                    }
                    if min_diag < T::from_f64(f64::INFINITY) && max_elem > T::zero() {
                        // Scale: sigma_min ≈ min(|U_ii|) normalised by matrix scale
                        let scale = max_elem / T::from_f64((n as f64).sqrt());
                        if scale > T::zero() {
                            min_diag * scale / max_elem
                        } else {
                            min_diag
                        }
                    } else {
                        T::zero()
                    }
                }
                Err(_) => T::zero(),
            }
        } else {
            // Rectangular: fall back to exact SVD
            return self.condition_number_exact(a);
        };

        if sigma_min <= T::zero() {
            T::from_f64(f64::INFINITY)
        } else {
            sigma_max / sigma_min
        }
    }
}
