use crate::backends::cpu_single::decomposition_ops::DecompositionOpsImpl;
use crate::backends::cpu_single::matrix_props::MatrixPropsImpl;
use crate::utils::numerical_precision::*;
use crate::*;

#[derive(Debug, Clone)]
pub struct SolverOpsImpl;

impl<T: Scalar> SolverOps<T> for SolverOpsImpl {
    fn solve(&self, a: &Matrix<T>, b: &Vector<T>) -> MatResult<Vector<T>> {
        let matrix_props = MatrixPropsImpl;

        if a.rows == a.cols {
            let rank = matrix_props.rank(a);
            let cond_num = matrix_props.condition_number(a);

            if rank < a.rows {
                return Ok(self.solve_rank_deficient(a, b));
            }

            if cond_num.is_finite() {
                let ill_conditioned_threshold = if a.rows <= 5 && a.cols <= 5 {
                    T::from_f64(1e6)
                } else if a.rows <= 16 && a.cols <= 16 {
                    T::from_f64(moderate_condition_threshold())
                } else {
                    T::from_f64(extreme_condition_threshold())
                };

                if cond_num > ill_conditioned_threshold {
                    return Ok(self.solve_ill_conditioned(a, b, cond_num));
                }
            } else {
                // Infinite condition number => singular, or scale artifact (tiny entries).
                // Only route to rank-deficient if actually rank-deficient; otherwise
                // the infinite cond_num is from absolute tolerance on tiny singular values.
                if rank < a.rows {
                    return Ok(self.solve_rank_deficient(a, b));
                }
                // Full rank despite infinite cond_num => scale artifact, use LU
            }

            if self.is_symmetric_spd(a)
                && cond_num < T::from_f64(moderate_condition_threshold()) {
                    return Ok(self.conjugate_gradient(a, b, T::from_f64(cg_tolerance()), 1000));
                }

            self.lu_solve(a, b)
        } else if a.rows < a.cols {
            Ok(self.enhanced_min_norm_solution(a, b))
        } else {
            Ok(self.enhanced_least_squares(a, b))
        }
    }

    fn solve_spd(&self, a: &Matrix<T>, b: &Vector<T>) -> MatResult<Vector<T>> {
        let decomp = DecompositionOpsImpl;
        let l = match decomp.cholesky(a) {
            Ok(l) => l,
            Err(_) => {
                // Matrix is not SPD — fall back to LU solve
                return self.lu_solve(a, b);
            }
        };

        let mut y = Vector::new(b.len);
        for i in 0..b.len {
            let mut sum = T::zero();
            for j in 0..i {
                sum += l.get(i, j) * y.get(j);
            }
            y.set(i, (b.get(i) - sum) / l.get(i, i));
        }

        let lt = self.conjugate_transpose(&l);
        let mut x = Vector::new(b.len);
        for i in (0..b.len).rev() {
            let mut sum = T::zero();
            for j in (i + 1)..b.len {
                sum += lt.get(i, j) * x.get(j);
            }
            x.set(i, (y.get(i) - sum) / lt.get(i, i));
        }

        Ok(x)
    }

    fn solve_sparse(&self, a: &Matrix<T>, b: &Vector<T>) -> MatResult<Vector<T>> {
        if self.is_symmetric_spd(a) {
            Ok(self.conjugate_gradient(a, b, T::from_f64(iterative_tolerance()), a.rows))
        } else {
            Ok(self.gmres(a, b, T::from_f64(iterative_tolerance()), a.rows))
        }
    }

    fn least_squares(&self, a: &Matrix<T>, b: &Vector<T>) -> MatResult<Vector<T>> {
        // ── system-blas: use LAPACK dgels ──
        #[cfg(feature = "system-blas")]
        {
            use std::any::TypeId;
            let m = a.rows;
            let n = a.cols;
            if TypeId::of::<T>() == TypeId::of::<f64>() {
                let a_f64: &Matrix<f64> =
                    unsafe { &*(a as *const Matrix<T> as *const Matrix<f64>) };
                let b_f64: &Vector<f64> =
                    unsafe { &*(b as *const Vector<T> as *const Vector<f64>) };
                if let Some(x) = lapack_least_squares_f64(a_f64, b_f64, m, n) {
                    return Ok(unsafe { std::mem::transmute::<Vector<f64>, Vector<T>>(x) });
                }
            }
            if TypeId::of::<T>() == TypeId::of::<f32>() {
                let a_f32: &Matrix<f32> =
                    unsafe { &*(a as *const Matrix<T> as *const Matrix<f32>) };
                let b_f32: &Vector<f32> =
                    unsafe { &*(b as *const Vector<T> as *const Vector<f32>) };
                if let Some(x) = lapack_least_squares_f32(a_f32, b_f32, m, n) {
                    return Ok(unsafe { std::mem::transmute::<Vector<f32>, Vector<T>>(x) });
                }
            }
        }

        let decomp = DecompositionOpsImpl;
        let (q, r) = decomp.qr_decompose(a);

        let qt = self.conjugate_transpose(&q);
        let qtb = self.mat_vec_mul(&qt, b);

        let mut x = Vector::new(r.cols);
        for i in (0..r.cols).rev() {
            let mut sum = T::zero();
            for j in (i + 1)..r.cols {
                sum += r.get(i, j) * x.get(j);
            }
            if !is_decomposition_zero(r.get(i, i).to_f64()) {
                x.set(i, (qtb.get(i) - sum) / r.get(i, i));
            }
        }

        Ok(x)
    }

    fn min_norm_solution(&self, a: &Matrix<T>, b: &Vector<T>) -> MatResult<Vector<T>> {
        let at = self.conjugate_transpose(a);
        let aat = self.mat_mul(a, &at);

        let y = self.lu_solve(&aat, b)?;

        Ok(self.mat_vec_mul(&at, &y))
    }

    fn constrained_solve(
        &self,
        a: &Matrix<T>,
        b: &Vector<T>,
        constraints: &Matrix<T>,
    ) -> MatResult<Vector<T>> {
        let n = a.cols;
        let p = constraints.rows;

        let at = self.conjugate_transpose(a);
        let ata = self.mat_mul(&at, a);
        let atb = self.mat_vec_mul(&at, b);
        let ct = self.conjugate_transpose(constraints);

        let mut kkt = Matrix::new(n + p, n + p);

        for i in 0..n {
            for j in 0..n {
                kkt.set(i, j, ata.get(i, j));
            }
        }

        for i in 0..n {
            for j in 0..p {
                kkt.set(i, n + j, ct.get(i, j));
            }
        }

        for i in 0..p {
            for j in 0..n {
                kkt.set(n + i, j, constraints.get(i, j));
            }
        }

        let mut rhs = Vector::new(n + p);
        for i in 0..n {
            rhs.set(i, atb.get(i));
        }

        let solution = self.solve(&kkt, &rhs)?;

        let mut x = Vector::new(n);
        for i in 0..n {
            x.set(i, solution.get(i));
        }

        Ok(x)
    }

    fn lu_solve(&self, a: &Matrix<T>, b: &Vector<T>) -> MatResult<Vector<T>> {
        let n = a.rows;
        assert_eq!(a.rows, a.cols, "Matrix must be square");
        assert_eq!(a.rows, b.len, "Dimension mismatch");

        // ── system-blas: use LAPACK dgetrf + dgetrs ──
        #[cfg(feature = "system-blas")]
        {
            use std::any::TypeId;
            if TypeId::of::<T>() == TypeId::of::<f64>() && n > 0 {
                let a_f64: &Matrix<f64> =
                    unsafe { &*(a as *const Matrix<T> as *const Matrix<f64>) };
                let b_f64: &Vector<f64> =
                    unsafe { &*(b as *const Vector<T> as *const Vector<f64>) };
                if let Some(x) = lapack_lu_solve_f64(a_f64, b_f64, n) {
                    return Ok(unsafe { std::mem::transmute::<Vector<f64>, Vector<T>>(x) });
                }
            }
            if TypeId::of::<T>() == TypeId::of::<f32>() && n > 0 {
                let a_f32: &Matrix<f32> =
                    unsafe { &*(a as *const Matrix<T> as *const Matrix<f32>) };
                let b_f32: &Vector<f32> =
                    unsafe { &*(b as *const Vector<T> as *const Vector<f32>) };
                if let Some(x) = lapack_lu_solve_f32(a_f32, b_f32, n) {
                    return Ok(unsafe { std::mem::transmute::<Vector<f32>, Vector<T>>(x) });
                }
            }
        }

        let mut aug_matrix = Matrix::new(n, n + 1);

        for i in 0..n {
            for j in 0..n {
                aug_matrix.set(i, j, a.get(i, j));
            }
            aug_matrix.set(i, n, b.get(i));
        }

        for k in 0..n {
            let mut max_row = k;
            for i in k + 1..n {
                if aug_matrix.get(i, k).abs() > aug_matrix.get(max_row, k).abs() {
                    max_row = i;
                }
            }

            if max_row != k {
                for j in 0..=n {
                    let temp = aug_matrix.get(k, j);
                    aug_matrix.set(k, j, aug_matrix.get(max_row, j));
                    aug_matrix.set(max_row, j, temp);
                }
            }

            if is_decomposition_zero(aug_matrix.get(k, k).to_f64()) {
                return Err(MatError::SingularMatrix { details: format!("zero pivot at column {} in lu_solve", k) });
            }
            for i in k + 1..n {
                let factor = aug_matrix.get(i, k) / aug_matrix.get(k, k);
                for j in k..=n {
                    aug_matrix.set(i, j, aug_matrix.get(i, j) - factor * aug_matrix.get(k, j));
                }
            }
        }

        let mut x = Vector::new(n);
        for i in (0..n).rev() {
            let mut sum = aug_matrix.get(i, n);
            for j in i + 1..n {
                sum -= aug_matrix.get(i, j) * x.get(j);
            }

            if is_decomposition_zero(aug_matrix.get(i, i).to_f64()) {
                x.set(i, T::zero());
            } else {
                x.set(i, sum / aug_matrix.get(i, i));
            }
        }

        Ok(x)
    }

    fn lu_solve_matrix(&self, a: &Matrix<T>, b: &Matrix<T>) -> MatResult<Matrix<T>> {
        let result_rows = a.cols;
        let result_cols = b.cols;
        let mut result_data = vec![T::zero(); result_rows * result_cols];

        for j in 0..b.cols {
            let b_col = Vector::from_vec((0..b.rows).map(|i| b.get(i, j)).collect());
            let x_col = self.lu_solve(a, &b_col)?;

            for i in 0..result_rows {
                result_data[i * result_cols + j] = x_col.get(i);
            }
        }

        Ok(Matrix {
            rows: result_rows,
            cols: result_cols,
            data: result_data,
        })
    }

    fn weighted_least_squares(
        &self,
        a: &Matrix<T>,
        b: &Vector<T>,
        weights: &Vector<T>,
    ) -> MatResult<Vector<T>> {
        if weights.len != a.rows {
            return Err(MatError::DimensionMismatch {
                expected: format!("weight length {}", a.rows),
                got: format!("weight length {}", weights.len),
            });
        }
        // Validate weights are positive
        for i in 0..weights.len {
            if weights.get(i).to_f64() <= 0.0 {
                return Err(MatError::InvalidParameter {
                    param: "weights".to_string(),
                    reason: format!("weight[{}] must be positive, got {:.2e}", i, weights.get(i).to_f64()),
                });
            }
        }
        // Transform: √W*A and √W*b (WLS minimizes Σ w_i·r_i², requiring √w scaling)
        let mut wa = Matrix::new(a.rows, a.cols);
        for i in 0..a.rows {
            let w = weights.get(i).sqrt();
            for j in 0..a.cols {
                wa.set(i, j, w * a.get(i, j));
            }
        }
        let mut wb = Vector::new(b.len);
        for i in 0..b.len {
            wb.set(i, weights.get(i).sqrt() * b.get(i));
        }
        // Solve ordinary least squares with transformed system
        self.least_squares(&wa, &wb)
    }
}

// Helper methods for SolverOpsImpl
impl SolverOpsImpl {
    /// Internal fallback: lu_solve with zero-vector on error (preserves old behavior for private callers)
    fn lu_solve_fallback<T: Scalar>(&self, a: &Matrix<T>, b: &Vector<T>) -> Vector<T> {
        self.lu_solve(a, b).unwrap_or_else(|_| Vector::new(b.len))
    }

    #[allow(dead_code)]
    fn transpose<T: Scalar>(&self, a: &Matrix<T>) -> Matrix<T> {
        let mut result = Matrix::new(a.cols, a.rows);
        for i in 0..a.rows {
            for j in 0..a.cols {
                result.set(j, i, a.get(i, j));
            }
        }
        result
    }

    fn conjugate_transpose<T: Scalar>(&self, a: &Matrix<T>) -> Matrix<T> {
        let mut result = Matrix::new(a.cols, a.rows);
        for i in 0..a.rows {
            for j in 0..a.cols {
                result.set(j, i, a.get(i, j).conj());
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

    pub fn mat_vec_mul<T: Scalar>(&self, a: &Matrix<T>, b: &Vector<T>) -> Vector<T> {
        assert_eq!(a.cols, b.len);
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

    fn dot<T: Scalar>(&self, a: &Vector<T>, b: &Vector<T>) -> T {
        assert_eq!(a.len, b.len);
        let mut sum = T::zero();
        for i in 0..a.len {
            sum += a.get(i).conj() * b.get(i);
        }
        sum
    }

    fn is_symmetric_spd<T: Scalar>(&self, a: &Matrix<T>) -> bool {
        if a.rows != a.cols {
            return false;
        }

        // Check Hermitian symmetry using relative tolerance
        let tolerance = T::from_f64(property_tolerance());
        for i in 0..a.rows {
            for j in 0..a.cols {
                let diff = (a.get(i, j) - a.get(j, i).conj()).abs();
                let scale = T::one() + a.get(i, j).abs().max(a.get(j, i).abs());
                if diff > tolerance * scale {
                    return false;
                }
            }
        }

        // Attempt Cholesky — only SPD matrices have a valid decomposition
        let decomp = DecompositionOpsImpl;
        decomp.cholesky(a).is_ok()
    }

    fn conjugate_gradient<T: Scalar>(
        &self,
        a: &Matrix<T>,
        b: &Vector<T>,
        tol: T,
        max_iter: usize,
    ) -> Vector<T> {
        let n = b.len;

        let mut x = Vector::new(n);
        let mut r = b.clone();
        let mut p = r.clone();
        let mut rsold = self.dot(&r, &r);
        let eps = T::from_f64(decomposition_tolerance());
        let b_norm = self.vec_norm(b);

        if rsold < eps {
            return x;
        }

        for _iter in 0..max_iter {
            if rsold.sqrt() < tol {
                break;
            }

            let ap = self.mat_vec_mul(a, &p);
            let pap = self.dot(&p, &ap);

            if pap.abs() < eps {
                break;
            }

            let alpha = rsold / pap;

            if !alpha.is_finite() {
                break;
            }

            for i in 0..n {
                x.set(i, x.get(i) + alpha * p.get(i));
            }

            for i in 0..n {
                r.set(i, r.get(i) - alpha * ap.get(i));
            }

            let rsnew = self.dot(&r, &r);

            let r_norm = rsnew.sqrt();
            if r_norm < tol || r_norm < tol * b_norm {
                break;
            }

            if rsold.abs() < eps {
                break;
            }

            let beta = rsnew / rsold;

            if !beta.is_finite() {
                break;
            }

            for i in 0..n {
                p.set(i, r.get(i) + beta * p.get(i));
            }

            rsold = rsnew;
        }

        x
    }

    pub fn gmres<T: Scalar>(
        &self,
        a: &Matrix<T>,
        b: &Vector<T>,
        tol: T,
        max_iter: usize,
    ) -> Vector<T> {
        let n = b.len;
        let mut x = Vector::new(n);

        let b_norm = self.vec_norm(b);
        if b_norm < tol {
            return x;
        }

        let restart = 30.min(n);

        for _restart_iter in 0..max_iter {
            let mut r = b.clone();
            let ax = self.mat_vec_mul(a, &x);
            for i in 0..n {
                r.set(i, r.get(i) - ax.get(i));
            }

            let r_norm = self.vec_norm(&r);
            if r_norm < tol * b_norm {
                break;
            }

            let mut v = vec![Vector::new(n); restart + 1];
            let mut h = Matrix::new(restart + 1, restart);

            for i in 0..n {
                v[0].set(i, r.get(i) / r_norm);
            }

            let beta = r_norm;

            for j in 0..restart {
                let mut av = self.mat_vec_mul(a, &v[j]);

                for i in 0..=j {
                    let hij = self.dot(&av, &v[i]);
                    h.set(i, j, hij);

                    for k in 0..n {
                        av.data[k] -= hij * v[i].get(k);
                    }
                }

                let h_norm = self.vec_norm(&av);
                h.set(j + 1, j, h_norm);

                if h_norm < tol {
                    break;
                }

                for i in 0..n {
                    v[j + 1].set(i, av.get(i) / h_norm);
                }
            }

            let mut num_steps = 0;
            for col in 0..restart {
                if col + 1 < h.rows
                    && (h.get(0, col).abs() > T::zero() || h.get(col + 1, col).abs() > T::zero())
                {
                    num_steps = col + 1;
                } else {
                    break;
                }
            }

            if num_steps == 0 {
                continue;
            }

            let hs_rows = num_steps + 1;
            let hs_cols = num_steps;

            let mut rhs = Vector::new(hs_rows);
            rhs.set(0, beta);

            let mut hh = h.clone();
            for col in 0..hs_cols {
                for row in (col + 1)..hs_rows {
                    let h_col = hh.get(col, col);
                    let h_row = hh.get(row, col);
                    if h_row.abs() > tol {
                        let rr = (h_col.conj() * h_col + h_row.conj() * h_row).sqrt();
                        if rr < tol {
                            continue;
                        }
                        let c = h_col / rr;
                        let s = h_row / rr;

                        for k in col..hs_cols {
                            let h1 = hh.get(col, k);
                            let h2 = hh.get(row, k);
                            hh.set(col, k, c.conj() * h1 + s.conj() * h2);
                            hh.set(row, k, h1 * (-s) + c * h2);
                        }

                        let r1 = rhs.get(col);
                        let r2 = rhs.get(row);
                        rhs.set(col, c.conj() * r1 + s.conj() * r2);
                        rhs.set(row, r1 * (-s) + c * r2);
                    }
                }
            }

            let mut y = vec![T::zero(); hs_cols];
            for i in (0..hs_cols).rev() {
                let mut sum = rhs.get(i);
                for k in (i + 1)..hs_cols {
                    sum -= hh.get(i, k) * y[k];
                }
                if hh.get(i, i).abs() > tol {
                    y[i] = sum / hh.get(i, i);
                }
            }

            for i in 0..b.len {
                let mut sum = T::zero();
                for k in 0..hs_cols {
                    sum += v[k].get(i) * y[k];
                }
                x.set(i, x.get(i) + sum);
            }
        }

        x
    }

    fn vec_norm<T: Scalar>(&self, v: &Vector<T>) -> T {
        let sum: T = v.data.iter().map(|x| (*x).conj() * *x).sum();
        sum.sqrt()
    }

    pub fn pseudoinverse<T: Scalar>(&self, a: &Matrix<T>) -> Matrix<T> {
        let decomp = DecompositionOpsImpl;
        let (u, sigma, v) = decomp.svd(a);

        let m = a.rows;
        let n = a.cols;
        let rank = sigma.rows;
        let tolerance = T::from_f64(rank_tolerance());

        let mut result = Matrix::new(n, m);
        for i in 0..n {
            for j in 0..m {
                let mut sum = T::zero();
                for k in 0..rank {
                    let s = sigma.get(k, k);
                    if s > tolerance {
                        sum += v.get(i, k) * (T::one() / s) * u.get(j, k).conj();
                    }
                }
                result.set(i, j, sum);
            }
        }

        result
    }

    #[allow(dead_code)]
    fn project_onto_column_space<T: Scalar>(&self, a: &Matrix<T>, b: &Vector<T>) -> Vector<T> {
        let decomp = DecompositionOpsImpl;
        let (q, r) = decomp.qr_decompose(a);

        let mut rank = 0;
        let tolerance = T::from_f64(rank_tolerance());
        for i in 0..r.rows.min(r.cols) {
            if r.get(i, i).abs() > tolerance {
                rank += 1;
            } else {
                break;
            }
        }

        let mut projected_b = Vector::new(b.len);
        for i in 0..b.len {
            let mut sum = T::zero();
            for j in 0..rank {
                if j < q.cols {
                    let qij = q.get(i, j);
                    let qtb_j: T = (0..q.rows).map(|k| q.get(k, j).conj() * b.get(k)).sum();
                    sum += qij * qtb_j;
                }
            }
            projected_b.set(i, sum);
        }

        projected_b
    }

    fn numpy_style_min_norm_solve<T: Scalar>(&self, a: &Matrix<T>, b: &Vector<T>) -> Vector<T> {
        let mut aat = Matrix::new(a.rows, a.rows);
        for i in 0..a.rows {
            for j in 0..a.rows {
                let mut sum = T::zero();
                for k in 0..a.cols {
                    sum += a.get(i, k) * a.get(j, k).conj();
                }
                aat.set(i, j, sum);
            }
        }

        let trace = self.matrix_trace(&aat);
        let reg_param = trace / T::from_f64(a.rows as f64) * T::from_f64(minimal_regularization());

        for i in 0..a.rows {
            aat.set(i, i, aat.get(i, i) + reg_param);
        }

        let y = self.lu_solve_fallback(&aat, b);

        let mut x = Vector::new(a.cols);
        for i in 0..a.cols {
            let mut sum = T::zero();
            for j in 0..a.rows {
                sum += a.get(j, i).conj() * y.get(j);
            }
            x.set(i, sum);
        }

        x
    }

    fn tikhonov_min_norm_solve<T: Scalar>(
        &self,
        a: &Matrix<T>,
        b: &Vector<T>,
        cond_num: T,
    ) -> Vector<T> {
        let mut aat = Matrix::new(a.rows, a.rows);
        for i in 0..a.rows {
            for j in 0..a.rows {
                let mut sum = T::zero();
                for k in 0..a.cols {
                    sum += a.get(i, k) * a.get(j, k).conj();
                }
                aat.set(i, j, sum);
            }
        }

        let trace = self.matrix_trace(&aat);
        let lambda = if cond_num > T::from_f64(extreme_condition_threshold()) {
            trace / T::from_f64(a.rows as f64) * T::from_f64(aggressive_regularization_factor())
        } else {
            trace / T::from_f64(a.rows as f64) * T::from_f64(moderate_regularization_factor())
        };

        for i in 0..a.rows {
            aat.set(i, i, aat.get(i, i) + lambda);
        }

        let y = self.lu_solve_fallback(&aat, b);

        let mut x = Vector::new(a.cols);
        for i in 0..a.cols {
            let mut sum = T::zero();
            for j in 0..a.rows {
                sum += a.get(j, i).conj() * y.get(j);
            }
            x.set(i, sum);
        }

        x
    }

    fn solve_rank_deficient<T: Scalar>(&self, a: &Matrix<T>, b: &Vector<T>) -> Vector<T> {
        let decomp = DecompositionOpsImpl;
        let (u, sigma, v) = decomp.svd(a);

        let tolerance = T::from_f64(rank_tolerance());
        let mut effective_rank = 0;

        for i in 0..sigma.rows.min(sigma.cols) {
            if sigma.get(i, i) > tolerance {
                effective_rank += 1;
            }
        }

        let mut result = Vector::new(a.cols);
        for j in 0..a.cols {
            let mut sum = T::zero();
            for i in 0..effective_rank {
                if i < sigma.rows.min(sigma.cols) && sigma.get(i, i) > tolerance {
                    let ut_b: T = (0..u.rows).map(|k| u.get(k, i).conj() * b.get(k)).sum();
                    let sigma_plus_ut_b = ut_b / sigma.get(i, i);
                    sum += v.get(j, i) * sigma_plus_ut_b;
                }
            }
            result.set(j, sum);
        }

        result
    }

    #[allow(dead_code)]
    fn solve_near_singular<T: Scalar>(
        &self,
        a: &Matrix<T>,
        b: &Vector<T>,
        cond_num: T,
    ) -> Vector<T> {
        let at = self.conjugate_transpose(a);
        let mut ata = self.mat_mul(&at, a);
        let atb = self.mat_vec_mul(&at, b);

        let regularization = if cond_num > T::from_f64(1e15) {
            T::from_f64(minimum_regularization())
        } else if cond_num > T::from_f64(1e12) {
            T::from_f64(iterative_tolerance())
        } else {
            T::from_f64(minimal_regularization())
        };

        for i in 0..ata.rows.min(ata.cols) {
            let current = ata.get(i, i);
            ata.set(i, i, current + regularization);
        }

        self.lu_solve_fallback(&ata, &atb)
    }

    fn solve_ill_conditioned<T: Scalar>(
        &self,
        a: &Matrix<T>,
        b: &Vector<T>,
        cond_num: T,
    ) -> Vector<T> {
        let matrix_shape = (a.rows, a.cols);
        let matrix_size = a.rows.max(a.cols);
        let cond_num_f64 = cond_num.to_f64();

        // Catastrophic conditioning: use emergency stabilization
        if cond_num_f64 > 1e15 || (cond_num_f64 > 1e12 && matrix_size <= 8) {
            return self.emergency_stabilization_solve(a, b, cond_num);
        }

        // Extreme conditioning or small very ill-conditioned matrices
        if cond_num_f64 > 1e14 || (cond_num_f64 > 1e10 && matrix_size <= 5) {
            return self.hybrid_extreme_regularization_solve(a, b, cond_num);
        }

        // Near-singular: use ultra-conservative SVD truncation
        if is_near_singular_numpy_style(cond_num_f64) {
            let tolerance = T::from_f64(adaptive_svd_tolerance(a.rows, a.cols) * 0.05);
            return self.numpy_style_svd_solve(a, b, tolerance);
        }

        // Size-based routing for moderately ill-conditioned matrices
        if matrix_size <= 5 {
            if cond_num_f64 > 1e6 {
                return self.dual_regularization_solve(a, b, cond_num);
            }
        } else if matrix_size >= 64 {
            return self.large_matrix_regularized_solve(a, b, cond_num);
        }

        // Adaptive Tikhonov/SVD/iterative refinement based on condition number
        let reg_param = T::from_f64(numpy_style_regularization_param(cond_num_f64, matrix_shape));

        if cond_num_f64 > 1e12 {
            self.tikhonov_regularized_solve(a, b, Some(reg_param * T::from_f64(100.0)))
        } else if cond_num_f64 > 1e8 {
            self.tikhonov_regularized_solve(a, b, Some(reg_param * T::from_f64(10.0)))
        } else if cond_num_f64 > 1e6 {
            self.numpy_style_svd_solve(a, b, reg_param)
        } else {
            self.iterative_refinement_solve(a, b)
        }
    }

    fn numpy_style_svd_solve<T: Scalar>(
        &self,
        a: &Matrix<T>,
        b: &Vector<T>,
        tolerance: T,
    ) -> Vector<T> {
        let decomp = DecompositionOpsImpl;
        let (u, s, vt) = decomp.svd(a);

        let mut singular_values: Vec<T> = Vec::new();
        for i in 0..s.rows.min(s.cols) {
            singular_values.push(s.get(i, i));
        }

        singular_values.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));

        let effective_rank = numpy_effective_rank(
            &singular_values
                .iter()
                .map(|x| x.to_f64())
                .collect::<Vec<_>>(),
            (a.rows, a.cols),
        );

        let mut result = Vector::new(a.cols);

        let rank_size = s.rows.min(s.cols);
        let mut utb = vec![T::zero(); rank_size];
        for i in 0..rank_size {
            let mut sum = T::zero();
            for j in 0..u.rows {
                sum += u.get(j, i).conj() * b.get(j);
            }
            utb[i] = sum;
        }

        for i in 0..effective_rank.min(rank_size) {
            let sigma = s.get(i, i);
            if sigma.abs() > tolerance {
                utb[i] = utb[i] / sigma;
            } else {
                utb[i] = T::zero();
            }
        }

        for i in effective_rank.min(rank_size)..rank_size {
            utb[i] = T::zero();
        }

        for i in 0..a.cols {
            let mut sum = T::zero();
            let max_j = rank_size.min(vt.rows).min(utb.len());
            for j in 0..max_j {
                if i < vt.cols && j < vt.rows {
                    sum += vt.get(i, j) * utb[j];
                }
            }
            result.set(i, sum);
        }

        result
    }

    fn iterative_refinement_solve<T: Scalar>(&self, a: &Matrix<T>, b: &Vector<T>) -> Vector<T> {
        let mut x = self.lu_solve_fallback(a, b);
        let mut prev_correction_norm = f64::INFINITY;
        for iter in 0..10 {
            let residual = self.compute_residual(a, b, &x);
            let correction = self.lu_solve_fallback(a, &residual);
            let correction_norm = self.vec_norm(&correction);
            let cn_f64 = correction_norm.to_f64();
            if cn_f64 >= prev_correction_norm && iter > 0 {
                break;
            }
            prev_correction_norm = cn_f64;
            for i in 0..x.len {
                x.set(i, x.get(i) + correction.get(i));
            }
            let solution_norm = self.vec_norm(&x);
            let relative_correction = if solution_norm > T::zero() {
                correction_norm / solution_norm
            } else {
                correction_norm
            };
            if relative_correction < T::from_f64(iterative_refinement_tolerance()) {
                break;
            }
        }
        x
    }

    fn enhanced_min_norm_solution<T: Scalar>(&self, a: &Matrix<T>, b: &Vector<T>) -> Vector<T> {
        let matrix_props = MatrixPropsImpl;
        let rank_a = matrix_props.rank(a);

        let mut aug_matrix = Matrix::new(a.rows, a.cols + 1);
        for i in 0..a.rows {
            for j in 0..a.cols {
                aug_matrix.set(i, j, a.get(i, j));
            }
            aug_matrix.set(i, a.cols, b.get(i));
        }

        let rank_aug = matrix_props.rank(&aug_matrix);

        if rank_a != rank_aug {
            return self.enhanced_least_squares(a, b);
        }

        let cond_num = matrix_props.condition_number(a);
        let matrix_size = a.rows.max(a.cols);
        let cond_num_f64 = cond_num.to_f64();

        if matrix_size >= 32
            || (matrix_size >= 16 && (cond_num_f64 > 1e3 || cond_num_f64.is_infinite()))
        {
            let alpha = self.select_tikhonov_parameter(a, b) * T::from_f64(1e6);
            return self.tikhonov_regularized_solve(a, b, Some(alpha));
        } else if matrix_size >= 16 {
            let alpha = self.select_tikhonov_parameter(a, b) * T::from_f64(1e4);
            return self.tikhonov_regularized_solve(a, b, Some(alpha));
        } else if matrix_size >= 8 && (cond_num_f64 > 1e2 || cond_num_f64.is_infinite()) {
            let alpha = self.select_tikhonov_parameter(a, b) * T::from_f64(1e2);
            return self.tikhonov_regularized_solve(a, b, Some(alpha));
        } else if cond_num_f64 > extreme_condition_threshold() {
            return self.numpy_style_min_norm_solve(a, b);
        } else if cond_num_f64 > moderate_condition_threshold() {
            return self.tikhonov_min_norm_solve(a, b, cond_num);
        }

        self.solve_rank_deficient(a, b)
    }

    fn enhanced_least_squares<T: Scalar>(&self, a: &Matrix<T>, b: &Vector<T>) -> Vector<T> {
        let cond_num = self.condition_number(a);
        let matrix_size = a.rows.max(a.cols);
        let cond_num_f64 = cond_num.to_f64();

        if matrix_size >= 32
            || (matrix_size >= 16 && (cond_num_f64 > 1e3 || cond_num_f64.is_infinite()))
        {
            let alpha = self.select_tikhonov_parameter(a, b) * T::from_f64(1e6);
            return self.tikhonov_regularized_solve(a, b, Some(alpha));
        } else if matrix_size >= 16 {
            let alpha = self.select_tikhonov_parameter(a, b) * T::from_f64(1e4);
            return self.tikhonov_regularized_solve(a, b, Some(alpha));
        } else if matrix_size >= 8 && (cond_num_f64 > 1e2 || cond_num_f64.is_infinite()) {
            let alpha = self.select_tikhonov_parameter(a, b) * T::from_f64(1e2);
            return self.tikhonov_regularized_solve(a, b, Some(alpha));
        } else if cond_num > T::from_f64(moderate_condition_threshold()) {
            return self.solve_ill_conditioned(a, b, cond_num);
        }

        self.svd_least_squares_adaptive(a, b, None)
    }

    fn hybrid_extreme_regularization_solve<T: Scalar>(
        &self,
        a: &Matrix<T>,
        b: &Vector<T>,
        cond_num: T,
    ) -> Vector<T> {
        let ultra_alpha = T::from_f64(
            numpy_style_regularization_param(cond_num.to_f64(), (a.rows, a.cols)) * 1e6,
        );
        let tikhonov_solution = self.tikhonov_regularized_solve(a, b, Some(ultra_alpha));

        let residual = self.compute_residual(a, b, &tikhonov_solution);
        let residual_norm = self.vec_norm(&residual);
        let b_norm = self.vec_norm(b);
        let relative_residual = if b_norm > T::zero() {
            residual_norm / b_norm
        } else {
            residual_norm
        };

        if relative_residual.to_f64() > 1e-1
            || !tikhonov_solution.data.iter().all(|x| x.is_finite())
        {
            let ultra_conservative_tol = T::from_f64(adaptive_svd_tolerance(a.rows, a.cols) * 0.01);
            return self.numpy_style_svd_solve(a, b, ultra_conservative_tol);
        }

        tikhonov_solution
    }

    fn dual_regularization_solve<T: Scalar>(
        &self,
        a: &Matrix<T>,
        b: &Vector<T>,
        cond_num: T,
    ) -> Vector<T> {
        let ridge_alpha = T::from_f64(
            numpy_style_regularization_param(cond_num.to_f64(), (a.rows, a.cols)) * 10.0,
        );
        let ridge_solution = self.tikhonov_regularized_solve(a, b, Some(ridge_alpha));

        let svd_tolerance = T::from_f64(adaptive_svd_tolerance(a.rows, a.cols) * 0.1);
        let svd_solution = self.numpy_style_svd_solve(a, b, svd_tolerance);

        let ridge_residual_norm = self.vec_norm(&self.compute_residual(a, b, &ridge_solution));
        let svd_residual_norm = self.vec_norm(&self.compute_residual(a, b, &svd_solution));

        if ridge_residual_norm <= svd_residual_norm {
            ridge_solution
        } else {
            svd_solution
        }
    }

    fn large_matrix_regularized_solve<T: Scalar>(
        &self,
        a: &Matrix<T>,
        b: &Vector<T>,
        cond_num: T,
    ) -> Vector<T> {
        let matrix_size = a.rows.max(a.cols);
        let size_factor = (matrix_size as f64).ln();

        let enhanced_alpha = T::from_f64(
            numpy_style_regularization_param(cond_num.to_f64(), (a.rows, a.cols))
                * size_factor
                * 100.0,
        );

        let solution = self.tikhonov_regularized_solve(a, b, Some(enhanced_alpha));

        let residual = self.compute_residual(a, b, &solution);
        if self.vec_norm(&residual)
            > T::from_f64(machine_epsilon() * self.vec_norm(b).to_f64() * 1e3)
        {
            return self.iterative_refinement_with_regularization(a, b, &solution, enhanced_alpha);
        }

        solution
    }

    fn iterative_refinement_with_regularization<T: Scalar>(
        &self,
        a: &Matrix<T>,
        b: &Vector<T>,
        initial_x: &Vector<T>,
        alpha: T,
    ) -> Vector<T> {
        let mut x = initial_x.clone();

        for _iter in 0..2 {
            let residual = self.compute_residual(a, b, &x);
            let correction =
                self.tikhonov_regularized_solve(a, &residual, Some(alpha * T::from_f64(0.1)));

            for i in 0..x.len {
                x.set(i, x.get(i) + correction.get(i));
            }

            let correction_norm = self.vec_norm(&correction);
            let solution_norm = self.vec_norm(&x);
            let relative_correction = if solution_norm > T::zero() {
                correction_norm / solution_norm
            } else {
                correction_norm
            };

            if relative_correction < T::from_f64(1e-2) {
                break;
            }
        }

        x
    }

    fn emergency_stabilization_solve<T: Scalar>(
        &self,
        a: &Matrix<T>,
        b: &Vector<T>,
        _cond_num: T,
    ) -> Vector<T> {
        let emergency_alpha = T::from_f64(machine_epsilon() * (a.rows as f64).sqrt() * 1e12);

        let emergency_solution = self.tikhonov_regularized_solve(a, b, Some(emergency_alpha));

        if !emergency_solution.data.iter().all(|x| x.is_finite()) {
            return self.minimum_norm_emergency_solve(a, b);
        }

        let residual = self.compute_residual(a, b, &emergency_solution);
        let residual_norm = self.vec_norm(&residual);
        let b_norm = self.vec_norm(b);
        let relative_residual = if b_norm > T::zero() {
            residual_norm / b_norm
        } else {
            residual_norm
        };

        if relative_residual.to_f64() > 10.0 || !relative_residual.is_finite() {
            return self.minimum_norm_emergency_solve(a, b);
        }

        emergency_solution
    }

    /// Last-resort minimum-norm solve: diagonal pseudoinverse approximation.
    /// x_j = (A^H b)_j / (A^H A)_{jj} — avoids returning zeros.
    fn minimum_norm_emergency_solve<T: Scalar>(&self, a: &Matrix<T>, b: &Vector<T>) -> Vector<T> {
        let mut x = Vector::new(a.cols);
        for j in 0..a.cols {
            let mut col_norm_sq = T::zero();
            let mut atb_j = T::zero();
            for i in 0..a.rows {
                col_norm_sq += a.get(i, j).conj() * a.get(i, j);
                atb_j += a.get(i, j).conj() * b.get(i);
            }
            if col_norm_sq.abs() > T::from_f64(1e-30) {
                x.set(j, atb_j / col_norm_sq);
            }
        }
        x
    }

    #[allow(dead_code)]
    fn specialized_underdetermined_solve<T: Scalar>(
        &self,
        a: &Matrix<T>,
        b: &Vector<T>,
        cond_num: T,
    ) -> Vector<T> {
        let cond_num_f64 = cond_num.to_f64();
        if cond_num_f64 > 1e12 {
            let ultra_tolerance = T::from_f64(adaptive_svd_tolerance(a.rows, a.cols) * 0.001);
            self.numpy_style_svd_solve(a, b, ultra_tolerance)
        } else if cond_num_f64 > 1e9 {
            let reg_alpha = T::from_f64(
                numpy_style_regularization_param(cond_num_f64, (a.rows, a.cols)) * 1000.0,
            );
            let reg_solution = self.tikhonov_regularized_solve(a, b, Some(reg_alpha));

            let conservative_tolerance = T::from_f64(adaptive_svd_tolerance(a.rows, a.cols) * 0.01);
            let svd_solution = self.numpy_style_svd_solve(a, b, conservative_tolerance);

            let reg_norm = self.vec_norm(&reg_solution);
            let svd_norm = self.vec_norm(&svd_solution);

            if reg_norm <= svd_norm && reg_solution.data.iter().all(|x| x.is_finite()) {
                reg_solution
            } else {
                svd_solution
            }
        } else {
            let moderate_tolerance = T::from_f64(adaptive_svd_tolerance(a.rows, a.cols) * 0.1);
            self.numpy_style_svd_solve(a, b, moderate_tolerance)
        }
    }

    #[allow(dead_code)]
    fn specialized_square_solve<T: Scalar>(
        &self,
        a: &Matrix<T>,
        b: &Vector<T>,
        cond_num: T,
    ) -> Vector<T> {
        let matrix_size = a.rows;
        let cond_num_f64 = cond_num.to_f64();

        if matrix_size <= 5 {
            if cond_num_f64 > 1e10 {
                return self.emergency_stabilization_solve(a, b, cond_num);
            } else {
                return self.dual_regularization_solve(a, b, cond_num);
            }
        }

        if matrix_size == 16 {
            let base_alpha = T::from_f64(numpy_style_regularization_param(
                cond_num_f64,
                (a.rows, a.cols),
            ));
            let moderate_solution =
                self.tikhonov_regularized_solve(a, b, Some(base_alpha * T::from_f64(10.0)));

            let residual_norm = self.vec_norm(&self.compute_residual(a, b, &moderate_solution));
            let b_norm = self.vec_norm(b);
            let relative_residual = if b_norm > T::zero() {
                residual_norm / b_norm
            } else {
                residual_norm
            };

            if relative_residual.to_f64() > 1e-2 {
                return self.tikhonov_regularized_solve(
                    a,
                    b,
                    Some(base_alpha * T::from_f64(100.0)),
                );
            }

            return moderate_solution;
        }

        if matrix_size >= 64 {
            let size_factor = (matrix_size as f64).ln();
            let enhanced_alpha = T::from_f64(
                numpy_style_regularization_param(cond_num_f64, (a.rows, a.cols))
                    * size_factor
                    * 50.0,
            );

            let solution = self.tikhonov_regularized_solve(a, b, Some(enhanced_alpha));

            if matrix_size <= 128 {
                let residual = self.compute_residual(a, b, &solution);
                let residual_norm = self.vec_norm(&residual);

                if residual_norm > T::from_f64(machine_epsilon() * self.vec_norm(b).to_f64() * 1e6)
                {
                    return self.iterative_refinement_with_regularization(
                        a,
                        b,
                        &solution,
                        enhanced_alpha * T::from_f64(0.1),
                    );
                }
            }

            return solution;
        }

        let default_alpha =
            T::from_f64(numpy_style_regularization_param(cond_num_f64, (a.rows, a.cols)) * 20.0);
        self.tikhonov_regularized_solve(a, b, Some(default_alpha))
    }

    fn svd_least_squares_adaptive<T: Scalar>(
        &self,
        a: &Matrix<T>,
        b: &Vector<T>,
        _rcond: Option<T>,
    ) -> Vector<T> {
        let decomp = DecompositionOpsImpl;
        let (u, sigma, v) = decomp.svd(a);

        let mut sigma_max = T::zero();
        for i in 0..sigma.rows.min(sigma.cols) {
            sigma_max = sigma_max.max(sigma.get(i, i));
        }

        let tolerance = T::from_f64(adaptive_svd_tolerance(a.rows, a.cols)) * sigma_max;

        let mut result = Vector::new(a.cols);
        for j in 0..a.cols {
            let mut sum = T::zero();
            for i in 0..sigma.rows.min(sigma.cols) {
                let sigma_val = sigma.get(i, i);
                if sigma_val > tolerance {
                    let mut ut_b = T::zero();
                    for k in 0..u.rows {
                        ut_b += u.get(k, i).conj() * b.get(k);
                    }

                    sum += v.get(j, i) * (ut_b / sigma_val);
                }
            }
            result.set(j, sum);
        }

        result
    }

    fn tikhonov_regularized_solve<T: Scalar>(
        &self,
        a: &Matrix<T>,
        b: &Vector<T>,
        alpha: Option<T>,
    ) -> Vector<T> {
        let alpha = match alpha {
            Some(a) => a,
            None => self.select_tikhonov_parameter(a, b),
        };
        let sqrt_alpha = alpha.sqrt();
        let (m, n) = (a.rows, a.cols);

        // Augmented system: [A; √α·I] x ≈ [b; 0]
        // Avoids forming A^H·A (which squares the condition number)
        let mut a_aug = Matrix::new(m + n, n);
        for i in 0..m {
            for j in 0..n {
                a_aug.set(i, j, a.get(i, j));
            }
        }
        for i in 0..n {
            a_aug.set(m + i, i, sqrt_alpha);
        }

        let mut b_aug = Vector::new(m + n);
        for i in 0..m {
            b_aug.set(i, b.get(i));
        }

        // QR-based least squares on augmented system
        // Note: returns zero vector on failure — callers should check solution quality
        self.least_squares(&a_aug, &b_aug).unwrap_or_else(|_| Vector::new(n))
    }

    fn select_tikhonov_parameter<T: Scalar>(&self, a: &Matrix<T>, _b: &Vector<T>) -> T {
        let decomp = DecompositionOpsImpl;
        let (_, sigma, _) = decomp.svd(a);

        let mut sigma_max = T::zero();
        let mut sigma_min = T::from_f64(f64::INFINITY);
        let tolerance = T::from_f64(decomposition_tolerance());

        for i in 0..sigma.rows.min(sigma.cols) {
            let sv = sigma.get(i, i);
            if sv > tolerance {
                sigma_max = sigma_max.max(sv);
                sigma_min = sigma_min.min(sv);
            }
        }

        if sigma_min.to_f64() == f64::INFINITY {
            sigma_min = sigma_max;
        }

        let alpha = (sigma_min * sigma_max).sqrt() * T::from_f64(1e-6);
        alpha.max(T::from_f64(minimum_regularization()))
    }

    fn compute_residual<T: Scalar>(
        &self,
        a: &Matrix<T>,
        b: &Vector<T>,
        x: &Vector<T>,
    ) -> Vector<T> {
        let ax = self.mat_vec_mul(a, x);
        let mut residual = Vector::new(b.len);
        for i in 0..b.len {
            residual.set(i, b.get(i) - ax.get(i));
        }
        residual
    }

    fn condition_number<T: Scalar>(&self, a: &Matrix<T>) -> T {
        let decomp = DecompositionOpsImpl;
        let (_, sigma, _) = decomp.svd(a);

        let mut sigma_max = T::zero();
        let mut sigma_min = T::from_f64(f64::INFINITY);
        let tolerance = T::from_f64(decomposition_tolerance());

        for i in 0..sigma.rows.min(sigma.cols) {
            let sv = sigma.get(i, i);
            if sv > tolerance {
                sigma_max = sigma_max.max(sv);
                sigma_min = sigma_min.min(sv);
            }
        }

        if sigma_min.to_f64() == f64::INFINITY || sigma_min <= tolerance {
            T::from_f64(f64::INFINITY)
        } else {
            sigma_max / sigma_min
        }
    }

    fn matrix_trace<T: Scalar>(&self, a: &Matrix<T>) -> T {
        if a.rows != a.cols {
            return T::zero();
        }
        let mut trace = T::zero();
        for i in 0..a.rows {
            trace += a.get(i, i);
        }
        trace
    }
}

// ── LAPACK LU solve helpers (only compiled with system-blas feature) ──

#[cfg(feature = "system-blas")]
fn lapack_lu_solve_f64(
    a: &crate::Matrix<f64>,
    b: &crate::Vector<f64>,
    n: usize,
) -> Option<crate::Vector<f64>> {
    if n == 0 {
        return Some(crate::Vector::new(0));
    }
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
    if info != 0 {
        return None; // info < 0: illegal argument; info > 0: singular
    }
    let mut b_col = vec![0.0_f64; n];
    for i in 0..n {
        b_col[i] = b.get(i);
    }
    let nrhs: i32 = 1;
    let trans = b'N' as i8;
    unsafe {
        crate::backends::lapack_ffi::dgetrs_(
            &trans,
            &n_i32,
            &nrhs,
            a_col.as_ptr(),
            &n_i32,
            ipiv.as_ptr(),
            b_col.as_mut_ptr(),
            &n_i32,
            &mut info,
        );
    }
    if info != 0 {
        return None;
    }
    let mut x = crate::Vector::<f64>::new(n);
    for i in 0..n {
        x.set(i, b_col[i]);
    }
    Some(x)
}

#[cfg(feature = "system-blas")]
fn lapack_lu_solve_f32(
    a: &crate::Matrix<f32>,
    b: &crate::Vector<f32>,
    n: usize,
) -> Option<crate::Vector<f32>> {
    if n == 0 {
        return Some(crate::Vector::new(0));
    }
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
    if info != 0 {
        return None; // info < 0: illegal argument; info > 0: singular
    }
    let mut b_col = vec![0.0_f32; n];
    for i in 0..n {
        b_col[i] = b.get(i);
    }
    let nrhs: i32 = 1;
    let trans = b'N' as i8;
    unsafe {
        crate::backends::lapack_ffi::sgetrs_(
            &trans,
            &n_i32,
            &nrhs,
            a_col.as_ptr(),
            &n_i32,
            ipiv.as_ptr(),
            b_col.as_mut_ptr(),
            &n_i32,
            &mut info,
        );
    }
    if info != 0 {
        return None;
    }
    let mut x = crate::Vector::<f32>::new(n);
    for i in 0..n {
        x.set(i, b_col[i]);
    }
    Some(x)
}

// ── LAPACK least squares helpers ──

#[cfg(feature = "system-blas")]
fn lapack_least_squares_f64(
    a: &crate::Matrix<f64>,
    b: &crate::Vector<f64>,
    m: usize,
    n: usize,
) -> Option<crate::Vector<f64>> {
    let max_dim = m.max(n);
    // dgels overwrites A and B; B needs max(m,n) rows for workspace
    let mut a_col = vec![0.0_f64; m * n];
    for i in 0..m {
        for j in 0..n {
            a_col[i + j * m] = a.get(i, j);
        }
    }
    let mut b_work = vec![0.0_f64; max_dim];
    for i in 0..m {
        b_work[i] = b.get(i);
    }
    let m_i32 = m as i32;
    let n_i32 = n as i32;
    let nrhs: i32 = 1;
    let trans = b'N' as i8;
    let mut info: i32 = 0;
    let mut work_query: f64 = 0.0;
    let lwork_query: i32 = -1;
    unsafe {
        crate::backends::lapack_ffi::dgels_(
            &trans,
            &m_i32,
            &n_i32,
            &nrhs,
            a_col.as_mut_ptr(),
            &m_i32,
            b_work.as_mut_ptr(),
            &(max_dim as i32),
            &mut work_query,
            &lwork_query,
            &mut info,
        );
    }
    let lwork = work_query as i32;
    let mut work = vec![0.0_f64; lwork as usize];
    unsafe {
        crate::backends::lapack_ffi::dgels_(
            &trans,
            &m_i32,
            &n_i32,
            &nrhs,
            a_col.as_mut_ptr(),
            &m_i32,
            b_work.as_mut_ptr(),
            &(max_dim as i32),
            work.as_mut_ptr(),
            &lwork,
            &mut info,
        );
    }
    if info != 0 {
        return None;
    }
    let mut x = crate::Vector::<f64>::new(n);
    for i in 0..n {
        x.set(i, b_work[i]);
    }
    Some(x)
}

#[cfg(feature = "system-blas")]
fn lapack_least_squares_f32(
    a: &crate::Matrix<f32>,
    b: &crate::Vector<f32>,
    m: usize,
    n: usize,
) -> Option<crate::Vector<f32>> {
    let max_dim = m.max(n);
    let mut a_col = vec![0.0_f32; m * n];
    for i in 0..m {
        for j in 0..n {
            a_col[i + j * m] = a.get(i, j);
        }
    }
    let mut b_work = vec![0.0_f32; max_dim];
    for i in 0..m {
        b_work[i] = b.get(i);
    }
    let m_i32 = m as i32;
    let n_i32 = n as i32;
    let nrhs: i32 = 1;
    let trans = b'N' as i8;
    let mut info: i32 = 0;
    let mut work_query: f32 = 0.0;
    let lwork_query: i32 = -1;
    unsafe {
        crate::backends::lapack_ffi::sgels_(
            &trans,
            &m_i32,
            &n_i32,
            &nrhs,
            a_col.as_mut_ptr(),
            &m_i32,
            b_work.as_mut_ptr(),
            &(max_dim as i32),
            &mut work_query,
            &lwork_query,
            &mut info,
        );
    }
    let lwork = work_query as i32;
    let mut work = vec![0.0_f32; lwork as usize];
    unsafe {
        crate::backends::lapack_ffi::sgels_(
            &trans,
            &m_i32,
            &n_i32,
            &nrhs,
            a_col.as_mut_ptr(),
            &m_i32,
            b_work.as_mut_ptr(),
            &(max_dim as i32),
            work.as_mut_ptr(),
            &lwork,
            &mut info,
        );
    }
    if info != 0 {
        return None;
    }
    let mut x = crate::Vector::<f32>::new(n);
    for i in 0..n {
        x.set(i, b_work[i]);
    }
    Some(x)
}
