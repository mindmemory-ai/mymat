use crate::{
    backends::cpu_single::{basic_ops::BasicOpsImpl, decomposition_ops::DecompositionOpsImpl},
    utils::numerical_precision::*,
    BasicOps, DecompositionOps, MatResult, Matrix, Scalar, Vector, VectorSpaceOps,
};

#[derive(Debug, Clone)]
pub struct VectorSpaceOpsImpl;

impl<T: Scalar> VectorSpaceOps<T> for VectorSpaceOpsImpl {
    fn gram_schmidt(&self, a: &Matrix<T>) -> Matrix<T> {
        let basic_ops = BasicOpsImpl;
        let n = a.rows;
        let m = a.cols;
        let mut q = Matrix::new(n, m);

        for j in 0..m {
            let mut v = Vector::new(n);
            for i in 0..n {
                v.set(i, a.get(i, j));
            }

            for k in 0..j {
                let mut q_k = Vector::new(n);
                for i in 0..n {
                    q_k.set(i, q.get(i, k));
                }

                let proj_coeff = basic_ops.dot(&v, &q_k);
                let proj = basic_ops.vec_scalar_mul(&q_k, proj_coeff);
                v = basic_ops.vec_subtract(&v, &proj);
            }

            let norm = basic_ops.vec_norm(&v, crate::NormType::L2);
            if !is_decomposition_zero(norm.to_f64()) {
                let normalized = basic_ops.vec_scalar_mul(&v, T::one() / norm);
                for i in 0..n {
                    q.set(i, j, normalized.get(i));
                }
            }
        }

        q
    }

    fn projection(&self, a: &Matrix<T>, b: &Vector<T>) -> Vector<T> {
        let basic_ops = BasicOpsImpl;
        let decomp_ops = DecompositionOpsImpl;

        let (q, _r) = decomp_ops.qr_decompose(a);

        let qt = basic_ops.conjugate_transpose(&q);
        let qtb = basic_ops.mat_vec_mul(&qt, b);
        basic_ops.mat_vec_mul(&q, &qtb)
    }

    fn change_basis(&self, a: &Matrix<T>, basis: &Matrix<T>) -> MatResult<Matrix<T>> {
        let basic_ops = BasicOpsImpl;

        let basis_inv = basic_ops.inverse(basis)?;
        let temp = basic_ops.multiply(a, basis);
        Ok(basic_ops.multiply(&basis_inv, &temp))
    }

    fn orthogonal_complement(&self, a: &Matrix<T>) -> Matrix<T> {
        let n = a.rows;
        let rank = a.cols.min(n);

        if rank >= n {
            return Matrix::new(n, 0);
        }

        let mut extended = Matrix::new(n, n);

        for j in 0..a.cols {
            for i in 0..n {
                extended.set(i, j, a.get(i, j));
            }
        }

        for j in a.cols..n {
            for i in 0..n {
                extended.set(i, j, if i == j { T::one() } else { T::zero() });
            }
        }

        let orthogonal = self.gram_schmidt(&extended);

        let complement_dim = n - rank;
        let mut complement = Matrix::new(n, complement_dim);

        for j in 0..complement_dim {
            for i in 0..n {
                complement.set(i, j, orthogonal.get(i, rank + j));
            }
        }

        complement
    }

    fn pca(&self, a: &Matrix<T>, k: usize) -> MatResult<(Matrix<T>, Vector<T>)> {
        let decomp_ops = DecompositionOpsImpl;

        let mean = self.compute_mean_vector(a);
        let centered = self.center_data(a, &mean);

        let cov = self.covariance_matrix(&centered);

        let (eigenvals, eigenvecs) = decomp_ops.eigen(&cov)?;

        let mut indices: Vec<usize> = (0..eigenvals.len).collect();
        indices.sort_by(|&i, &j| {
            let val_i = eigenvals.get(i);
            let val_j = eigenvals.get(j);
            if !val_i.is_finite() && !val_j.is_finite() {
                std::cmp::Ordering::Equal
            } else if !val_i.is_finite() {
                std::cmp::Ordering::Greater
            } else if !val_j.is_finite() {
                std::cmp::Ordering::Less
            } else {
                val_j
                    .partial_cmp(&val_i)
                    .unwrap_or(std::cmp::Ordering::Equal)
            }
        });

        let k = k.min(eigenvals.len);
        let mut components = Matrix::new(cov.cols, k);
        let mut explained_var = Vector::new(k);

        for i in 0..k {
            let idx = indices[i];
            explained_var.set(i, eigenvals.get(idx));
            for j in 0..cov.cols {
                components.set(j, i, eigenvecs.get(j, idx));
            }
        }

        Ok((components, explained_var))
    }

    fn ica(&self, a: &Matrix<T>, k: usize) -> MatResult<Matrix<T>> {
        let basic_ops = BasicOpsImpl;

        let mean = self.compute_mean_vector(a);
        let centered = self.center_data(a, &mean);
        let whitened = self.whiten_data(&centered)?;

        let mut w = Matrix::new(k, whitened.cols);

        let mut seed = 42u64;
        for i in 0..k {
            for j in 0..whitened.cols {
                seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
                let rand_val = (seed as f64 / u64::MAX as f64 - 0.5) * 2.0;
                w.set(i, j, T::from_f64(rand_val));
            }
        }

        for _iter in 0..50 {
            let mut w_new = Matrix::new(k, whitened.cols);

            for i in 0..k {
                let mut w_i = Vector::new(whitened.cols);
                for j in 0..whitened.cols {
                    w_i.set(j, w.get(i, j));
                }

                let whitened_t = basic_ops.conjugate_transpose(&whitened);

                if whitened_t.cols != w_i.len {
                    let mut w_i_corrected = Vector::new(whitened_t.cols);
                    for j in 0..whitened_t.cols.min(w_i.len) {
                        w_i_corrected.set(j, w_i.get(j));
                    }
                    w_i = w_i_corrected;
                }

                let y = basic_ops.mat_vec_mul(&whitened_t, &w_i);

                let g_y = self.tanh_derivative(&y);

                let mean_g = self.mean_scalar(&g_y);
                let mean_y = self.mean_scalar(&y);

                for j in 0..whitened.cols {
                    let new_val = if j < w_i.len {
                        mean_g - w_i.get(j) * mean_y
                    } else {
                        T::zero()
                    };
                    w_new.set(i, j, new_val);
                }

                w_new = self.simple_orthogonalize_matrix(&w_new, i);
            }

            let mut max_change = T::zero();
            for i in 0..k {
                for j in 0..whitened.cols {
                    let change = (w_new.get(i, j) - w.get(i, j)).abs();
                    if change > max_change {
                        max_change = change;
                    }
                }
            }

            w = w_new;

            if is_iterative_zero(max_change.to_f64()) {
                break;
            }
        }
        Ok(w)
    }
}

impl VectorSpaceOpsImpl {
    fn compute_mean_vector<T: Scalar>(&self, a: &Matrix<T>) -> Vector<T> {
        if a.rows == 0 {
            return Vector::new(a.cols);
        }
        let mut mean = Vector::new(a.cols);
        for j in 0..a.cols {
            let mut sum = T::zero();
            for i in 0..a.rows {
                sum += a.get(i, j);
            }
            mean.set(j, sum / T::from_f64(a.rows as f64));
        }
        mean
    }

    fn center_data<T: Scalar>(&self, a: &Matrix<T>, mean: &Vector<T>) -> Matrix<T> {
        let mut centered = Matrix::new(a.rows, a.cols);
        for i in 0..a.rows {
            for j in 0..a.cols {
                centered.set(i, j, a.get(i, j) - mean.get(j));
            }
        }
        centered
    }

    fn covariance_matrix<T: Scalar>(&self, a: &Matrix<T>) -> Matrix<T> {
        if a.rows <= 1 {
            return Matrix::new(a.cols, a.cols); // No covariance for single-row data
        }
        let basic_ops = BasicOpsImpl;
        let at = basic_ops.conjugate_transpose(a);
        let n = T::from_f64(a.rows as f64);
        let inv_n_minus_1 = T::one() / (n - T::one());

        let cov_unnorm = basic_ops.multiply(&at, a);
        basic_ops.scalar_multiply(&cov_unnorm, inv_n_minus_1)
    }

    fn whiten_data<T: Scalar>(&self, a: &Matrix<T>) -> MatResult<Matrix<T>> {
        let basic_ops = BasicOpsImpl;
        let cov = self.covariance_matrix(a);
        let decomp_ops = DecompositionOpsImpl;

        let (eigenvals, eigenvecs) = decomp_ops.eigen(&cov)?;

        let mut whitening = Matrix::new(a.cols, a.cols);
        for i in 0..a.cols {
            let sqrt_inv = T::one() / eigenvals.get(i).sqrt();
            for j in 0..a.cols {
                whitening.set(i, j, eigenvecs.get(j, i) * sqrt_inv);
            }
        }

        Ok(basic_ops.multiply(a, &whitening))
    }

    fn tanh_derivative<T: Scalar>(&self, y: &Vector<T>) -> Vector<T> {
        let mut result = Vector::new(y.len);
        for i in 0..y.len {
            let tanh_val = T::from_f64(y.get(i).to_f64().tanh());
            result.set(i, T::one() - tanh_val * tanh_val);
        }
        result
    }

    fn mean_scalar<T: Scalar>(&self, v: &Vector<T>) -> T {
        if v.len == 0 {
            return T::zero();
        }
        let mut sum = T::zero();
        for i in 0..v.len {
            sum += v.get(i);
        }
        sum / T::from_f64(v.len as f64)
    }

    fn simple_orthogonalize_matrix<T: Scalar>(&self, w: &Matrix<T>, row_idx: usize) -> Matrix<T> {
        let basic_ops = BasicOpsImpl;
        let mut result = w.clone();

        let mut current_row = Vector::new(w.cols);
        for j in 0..w.cols {
            current_row.set(j, w.get(row_idx, j));
        }

        for prev_row in 0..row_idx {
            let mut prev = Vector::new(w.cols);
            for j in 0..w.cols {
                prev.set(j, result.get(prev_row, j));
            }

            let dot_prod = basic_ops.dot(&current_row, &prev);
            let proj = basic_ops.vec_scalar_mul(&prev, dot_prod);
            current_row = basic_ops.vec_subtract(&current_row, &proj);
        }

        let norm = basic_ops.vec_norm(&current_row, crate::NormType::L2);
        if !is_property_zero(norm.to_f64()) {
            current_row = basic_ops.vec_scalar_mul(&current_row, T::one() / norm);
        }

        for j in 0..w.cols {
            result.set(row_idx, j, current_row.get(j));
        }

        result
    }

    #[allow(dead_code)]
    fn orthogonalize_row<T: Scalar>(&self, w: &Matrix<T>, row_idx: usize) -> Matrix<T> {
        self.simple_orthogonalize_matrix(w, row_idx)
    }
}
