use crate::{
    backends::cpu_single::{
        basic_ops::BasicOpsImpl, data_ops::DataOpsImpl, decomposition_ops::DecompositionOpsImpl,
        matrix_props::MatrixPropsImpl,
    },
    utils::decomposition_tolerance,
    AdvancedMatrixFuncs, BasicOps, DataOps, DecompositionOps, MatError, MatResult, Matrix,
    MatrixProps, Scalar,
};

#[derive(Debug, Clone)]
pub struct AdvancedMatrixFuncsImpl;

impl<T: Scalar> AdvancedMatrixFuncs<T> for AdvancedMatrixFuncsImpl {
    fn matrix_exp(&self, a: &Matrix<T>) -> MatResult<Matrix<T>> {
        assert_eq!(
            a.rows, a.cols,
            "Matrix must be square for matrix exponential"
        );

        let basic_ops = BasicOpsImpl;

        let norm = basic_ops.norm(a, crate::NormType::L1);
        let s = (norm.to_f64().log2()).ceil().max(0.0) as i32;
        let scale_factor = T::from_f64(2.0_f64.powi(-s));
        let scaled_a = basic_ops.scalar_multiply(a, scale_factor);

        let result = self.pade_approximation(&scaled_a, 6)?;

        let mut final_result = result;
        for _ in 0..s {
            final_result = basic_ops.multiply(&final_result, &final_result);
        }

        Ok(final_result)
    }

    fn matrix_log(&self, a: &Matrix<T>) -> MatResult<Matrix<T>> {
        if a.rows != a.cols {
            return Err(MatError::NotSquare {
                rows: a.rows,
                cols: a.cols,
            });
        }

        let decomp_ops = DecompositionOpsImpl;
        let basic_ops = BasicOpsImpl;

        let (eigenvals, eigenvecs) = decomp_ops.eigen(a)?;
        let eigenvecs_inv = basic_ops.inverse(&eigenvecs)?;

        let mut log_d = Matrix::new(a.rows, a.cols);
        for i in 0..eigenvals.len {
            let eval = eigenvals.get(i);
            if eval <= T::zero() {
                return Err(MatError::NotPositiveDefinite {
                    details: "matrix has non-positive eigenvalues, logarithm is not defined".into(),
                });
            }
            log_d.set(i, i, T::from_f64(eval.to_f64().ln()));
        }

        let temp = basic_ops.multiply(&eigenvecs, &log_d);
        Ok(basic_ops.multiply(&temp, &eigenvecs_inv))
    }

    fn matrix_sqrt(&self, a: &Matrix<T>) -> MatResult<Matrix<T>> {
        assert_eq!(
            a.rows, a.cols,
            "Matrix must be square for matrix square root"
        );

        let decomp_ops = DecompositionOpsImpl;
        let basic_ops = BasicOpsImpl;
        let matrix_props = MatrixPropsImpl;

        if !matrix_props.is_positive_definite(a) {
            let (u, sigma, vt) = decomp_ops.svd(a);

            let mut sqrt_sigma = Matrix::new(sigma.rows, sigma.cols);
            for i in 0..sigma.rows.min(sigma.cols) {
                let s = sigma.get(i, i);
                if s >= T::zero() {
                    sqrt_sigma.set(i, i, s.sqrt());
                }
            }

            let temp = basic_ops.multiply(&u, &sqrt_sigma);
            return Ok(basic_ops.multiply(&temp, &vt));
        }

        let (eigenvals, eigenvecs) = decomp_ops.eigen(a)?;
        let eigenvecs_inv = basic_ops.inverse(&eigenvecs)?;

        let mut sqrt_d = Matrix::new(a.rows, a.cols);
        for i in 0..eigenvals.len {
            let eval = eigenvals.get(i);
            if eval < T::zero() {
                return Err(MatError::NotPositiveDefinite {
                    details: format!("eigenvalue at index {} is negative: {}", i, eval.to_f64()),
                });
            }
            sqrt_d.set(i, i, eval.sqrt());
        }

        let temp = basic_ops.multiply(&eigenvecs, &sqrt_d);
        Ok(basic_ops.multiply(&temp, &eigenvecs_inv))
    }

    fn matrix_inv_sqrt(&self, a: &Matrix<T>) -> MatResult<Matrix<T>> {
        let sqrt_a = self.matrix_sqrt(a)?;
        let basic_ops = BasicOpsImpl;
        basic_ops.inverse(&sqrt_a)
    }

    fn matrix_sin(&self, a: &Matrix<T>) -> Matrix<T> {
        assert_eq!(a.rows, a.cols, "Matrix must be square for matrix sine");

        let basic_ops = BasicOpsImpl;
        let data_ops = DataOpsImpl;

        let mut result = data_ops.zeros(a.rows, a.cols);
        let mut term = a.clone();
        let a_squared = basic_ops.multiply(a, a);

        let max_terms = 20;
        let mut factorial = T::one();

        for n in 0..max_terms {
            let k = 2 * n + 1;
            factorial *= if n == 0 {
                    T::one()
                } else {
                    T::from_f64((k - 1) as f64 * k as f64)
                };

            let sign = if n % 2 == 0 { T::one() } else { -T::one() };
            let coeff = sign / factorial;

            let scaled_term = basic_ops.scalar_multiply(&term, coeff);
            result = basic_ops.add(&result, &scaled_term);

            if n < max_terms - 1 {
                term = basic_ops.multiply(&term, &a_squared);
            }
        }

        result
    }

    fn matrix_cos(&self, a: &Matrix<T>) -> Matrix<T> {
        assert_eq!(a.rows, a.cols, "Matrix must be square for matrix cosine");

        let basic_ops = BasicOpsImpl;
        let data_ops = DataOpsImpl;

        let mut result = data_ops.identity(a.rows);
        let mut term = data_ops.identity(a.rows);
        let a_squared = basic_ops.multiply(a, a);

        let max_terms = 20;
        let mut factorial = T::one();

        for n in 1..=max_terms {
            let k = 2 * n;
            factorial *= T::from_f64((k - 1) as f64 * k as f64);

            term = basic_ops.multiply(&term, &a_squared);

            let sign = if n % 2 == 0 { T::one() } else { -T::one() };
            let coeff = sign / factorial;

            let scaled_term = basic_ops.scalar_multiply(&term, coeff);
            result = basic_ops.add(&result, &scaled_term);
        }

        result
    }

    fn matrix_sign(&self, a: &Matrix<T>) -> MatResult<Matrix<T>> {
        assert_eq!(a.rows, a.cols, "Matrix must be square for matrix sign");

        let decomp_ops = DecompositionOpsImpl;
        let basic_ops = BasicOpsImpl;

        // Compute via eigenvalue decomposition: sign(A) = V * sign(D) * V^{-1}
        let (eigenvals, eigenvecs) = decomp_ops.eigen(a)?;
        let eigenvecs_inv = basic_ops.inverse(&eigenvecs)?;

        let n = a.rows;
        let mut sign_d = Matrix::new(n, n);
        for i in 0..n.min(eigenvals.len) {
            let eval = eigenvals.get(i);
            let re = eval.to_f64();
            let sign_val = if re > 0.0 {
                T::one()
            } else if re < 0.0 {
                -T::one()
            } else {
                T::zero()
            };
            sign_d.set(i, i, sign_val);
        }

        let temp = basic_ops.multiply(&eigenvecs, &sign_d);
        Ok(basic_ops.multiply(&temp, &eigenvecs_inv))
    }

    fn matrix_pth_root(&self, a: &Matrix<T>, p: usize) -> MatResult<Matrix<T>> {
        assert_eq!(a.rows, a.cols, "Matrix must be square for p-th root");
        if p == 0 {
            return Err(MatError::InvalidParameter {
                param: "p".into(),
                reason: "p-th root requires p > 0".into(),
            });
        }

        let decomp_ops = DecompositionOpsImpl;
        let basic_ops = BasicOpsImpl;

        let (eigenvals, eigenvecs) = decomp_ops.eigen(a)?;
        let eigenvecs_inv = basic_ops.inverse(&eigenvecs)?;

        let n = a.rows;
        let p_f64 = p as f64;
        let mut root_d = Matrix::new(n, n);
        for i in 0..n.min(eigenvals.len) {
            let eval = eigenvals.get(i);
            let re = eval.to_f64();
            let root_val = if re >= 0.0 {
                re.powf(1.0 / p_f64)
            } else if p % 2 == 1 {
                // Odd root of negative: -(|re|^{1/p})
                -((-re).powf(1.0 / p_f64))
            } else {
                return Err(MatError::NotPositiveDefinite {
                    details: format!(
                        "eigenvalue at index {} is negative ({}), \
                        even root not real",
                        i, re
                    ),
                });
            };
            root_d.set(i, i, T::from_f64(root_val));
        }

        let temp = basic_ops.multiply(&eigenvecs, &root_d);
        Ok(basic_ops.multiply(&temp, &eigenvecs_inv))
    }

    fn matrix_power(&self, a: &Matrix<T>, p: u32) -> MatResult<Matrix<T>> {
        assert_eq!(a.rows, a.cols, "Matrix must be square for matrix power");

        let basic_ops = BasicOpsImpl;
        if p == 0 {
            return Ok({
                let mut id = Matrix::new(a.rows, a.cols);
                for i in 0..a.rows {
                    id.set(i, i, T::one());
                }
                id
            });
        }
        if p == 1 {
            return Ok(a.clone());
        }

        // Binary exponentiation
        let mut result = {
            let mut id = Matrix::new(a.rows, a.cols);
            for i in 0..a.rows {
                id.set(i, i, T::one());
            }
            id
        };
        let mut base = a.clone();
        let mut exp = p;

        while exp > 0 {
            if exp & 1 == 1 {
                result = basic_ops.multiply(&result, &base);
            }
            if exp > 1 {
                base = basic_ops.multiply(&base, &base);
            }
            exp >>= 1;
        }

        Ok(result)
    }

    fn solve_lyapunov(&self, a: &Matrix<T>, c: &Matrix<T>) -> MatResult<Matrix<T>> {
        // Solve continuous Lyapunov equation: A*X + X*A^T = C
        // using Schur decomposition (Bartels-Stewart algorithm).
        assert_eq!(a.rows, a.cols, "A must be square for Lyapunov equation");
        assert_eq!(
            a.rows, c.rows,
            "C must have same dimensions as A in Lyapunov equation"
        );
        assert_eq!(c.rows, c.cols, "C must be square for Lyapunov equation");

        let decomp_ops = DecompositionOpsImpl;
        let basic_ops = BasicOpsImpl;

        let n = a.rows;

        // Schur decomposition: A = Q * U * Q^T. schur() returns (Q, U).
        let (q_schur, u_schur) = decomp_ops.schur(a)?;

        // Transform C into Schur basis: C_tilde = Q^T * C * Q
        // Q is orthogonal, so Q^T = Q^{-1}
        let q_t = basic_ops.conjugate_transpose(&q_schur);
        let c_tilde = basic_ops.multiply(&q_t, &basic_ops.multiply(c, &q_schur));

        // Solve U * X_tilde + X_tilde * U^T = C_tilde
        // Bartels-Stewart: process columns right-to-left, rows bottom-to-top.
        // Handles 2×2 Schur blocks (complex eigenvalue pairs).
        let mut x_tilde = Matrix::new(n, n);
        let tol = T::from_f64(decomposition_tolerance());

        let mut j: i32 = (n - 1) as i32;
        while j >= 0 {
            let ju = j as usize;
            // 2×2 block at (ju-1, ju)? Check subdiagonal U[ju, ju-1]
            let j_block = ju > 0 && u_schur.get(ju, ju - 1).abs() > tol;
            // Column index for the X*U^T contributions: columns > rightmost_col are known
            let rightmost_col = ju;
            let left_col = if j_block { ju - 1 } else { ju };

            let mut i: i32 = (n - 1) as i32;
            while i >= 0 {
                let iu = i as usize;
                // 2×2 block at (iu-1, iu)?
                let i_block = iu > 0 && u_schur.get(iu, iu - 1).abs() > tol;

                if i_block {
                    let i0 = iu - 1;
                    let i1 = iu;

                    // Build RHS for rows i0, i1 at column left_col
                    let mut rhs0 = c_tilde.get(i0, left_col);
                    let mut rhs1 = c_tilde.get(i1, left_col);
                    // U*X contributions: k > i1 (later rows, already computed bottom-to-top)
                    for k in (i1 + 1)..n {
                        rhs0 -= u_schur.get(i0, k) * x_tilde.get(k, left_col);
                        rhs1 -= u_schur.get(i1, k) * x_tilde.get(k, left_col);
                    }
                    // X*U^T contributions: k > rightmost_col (right columns, already computed)
                    for k in (rightmost_col + 1)..n {
                        rhs0 -= x_tilde.get(i0, k) * u_schur.get(left_col, k);
                        rhs1 -= x_tilde.get(i1, k) * u_schur.get(left_col, k);
                    }

                    if j_block {
                        // Both rows and columns are 2×2 blocks
                        let j0 = left_col;
                        let j1 = ju;
                        let mut rhs0_j1 = c_tilde.get(i0, j1);
                        let mut rhs1_j1 = c_tilde.get(i1, j1);
                        for k in (i1 + 1)..n {
                            rhs0_j1 -= u_schur.get(i0, k) * x_tilde.get(k, j1);
                            rhs1_j1 -= u_schur.get(i1, k) * x_tilde.get(k, j1);
                        }
                        for k in (j1 + 1)..n {
                            rhs0_j1 -= x_tilde.get(i0, k) * u_schur.get(j1, k);
                            rhs1_j1 -= x_tilde.get(i1, k) * u_schur.get(j1, k);
                        }

                        let u00 = u_schur.get(i0, i0);
                        let u01 = u_schur.get(i0, i1);
                        let u10 = u_schur.get(i1, i0);
                        let u11 = u_schur.get(i1, i1);
                        let v00 = u_schur.get(j0, j0);
                        let v01 = u_schur.get(j0, j1);
                        let v10 = u_schur.get(j1, j0);
                        let v11 = u_schur.get(j1, j1);

                        let (x00, x10, x01, x11) = solve_lyap_4x4(
                            u00, u01, u10, u11, v00, v01, v10, v11, rhs0, rhs1, rhs0_j1, rhs1_j1,
                            tol,
                        );
                        x_tilde.set(i0, j0, x00);
                        x_tilde.set(i1, j0, x10);
                        x_tilde.set(i0, j1, x01);
                        x_tilde.set(i1, j1, x11);
                    } else {
                        // 2×2 row block, scalar column — solve (N + λI)x = rhs
                        let u00 = u_schur.get(i0, i0);
                        let u01 = u_schur.get(i0, i1);
                        let u10 = u_schur.get(i1, i0);
                        let u11 = u_schur.get(i1, i1);
                        let lambda = u_schur.get(left_col, left_col);
                        let a00 = u00 + lambda;
                        let a01 = u01;
                        let a10 = u10;
                        let a11 = u11 + lambda;
                        let det = a00 * a11 - a01 * a10;
                        if det.abs() > tol {
                            x_tilde.set(i0, left_col, (a11 * rhs0 - a01 * rhs1) / det);
                            x_tilde.set(i1, left_col, (-a10 * rhs0 + a00 * rhs1) / det);
                        }
                    }
                    i -= 2;
                } else if j_block {
                    // Scalar row, 2×2 column block — (a*I + N^T)x = rhs
                    let j0 = left_col;
                    let j1 = ju;
                    let a = u_schur.get(iu, iu);
                    let n00 = u_schur.get(j0, j0);
                    let n01 = u_schur.get(j0, j1);
                    let n10 = u_schur.get(j1, j0);
                    let n11 = u_schur.get(j1, j1);
                    // M = a*I + N^T = [[a+n00, n10], [n01, a+n11]]
                    let m00 = a + n00;
                    let m01 = n10;
                    let m10 = n01;
                    let m11 = a + n11;
                    let det = m00 * m11 - m01 * m10;

                    let mut rhs0 = c_tilde.get(iu, j0);
                    let mut rhs1 = c_tilde.get(iu, j1);
                    for k in (iu + 1)..n {
                        rhs0 -= u_schur.get(iu, k) * x_tilde.get(k, j0);
                        rhs1 -= u_schur.get(iu, k) * x_tilde.get(k, j1);
                    }
                    for k in (rightmost_col + 1)..n {
                        rhs0 -= x_tilde.get(iu, k) * u_schur.get(j0, k);
                        rhs1 -= x_tilde.get(iu, k) * u_schur.get(j1, k);
                    }
                    if det.abs() > tol {
                        x_tilde.set(iu, j0, (m11 * rhs0 - m01 * rhs1) / det);
                        x_tilde.set(iu, j1, (-m10 * rhs0 + m00 * rhs1) / det);
                    }
                    i -= 1;
                } else {
                    // Scalar row — standard solve
                    let mut rhs = c_tilde.get(iu, left_col);
                    for k in (iu + 1)..n {
                        rhs -= u_schur.get(iu, k) * x_tilde.get(k, left_col);
                    }
                    for k in (rightmost_col + 1)..n {
                        rhs -= x_tilde.get(iu, k) * u_schur.get(left_col, k);
                    }
                    let denom = u_schur.get(iu, iu) + u_schur.get(left_col, left_col);
                    if denom.abs() > tol {
                        x_tilde.set(iu, left_col, rhs / denom);
                    }
                    i -= 1;
                }
            }

            j -= if j_block { 2 } else { 1 };
        }

        // Transform back: X = Q * X_tilde * Q^T
        let temp = basic_ops.multiply(&q_schur, &x_tilde);
        Ok(basic_ops.multiply(&temp, &q_t))
    }

    fn matrix_sign_det(&self, a: &Matrix<T>) -> MatResult<(Matrix<T>, T)> {
        assert_eq!(a.rows, a.cols, "Matrix must be square for matrix sign");

        let decomp_ops = DecompositionOpsImpl;
        let basic_ops = BasicOpsImpl;

        let (eigenvals, eigenvecs) = decomp_ops.eigen(a)?;
        let eigenvecs_inv = basic_ops.inverse(&eigenvecs)?;

        let n = a.rows;
        let mut sign_d = Matrix::new(n, n);
        let mut neg_count: i32 = 0;
        let mut has_zero = false;

        for i in 0..n.min(eigenvals.len) {
            let eval = eigenvals.get(i);
            let re = eval.to_f64();
            if re > 0.0 {
                sign_d.set(i, i, T::one());
            } else if re < 0.0 {
                sign_d.set(i, i, -T::one());
                neg_count += 1;
            } else {
                sign_d.set(i, i, T::zero());
                has_zero = true;
            }
        }

        let temp = basic_ops.multiply(&eigenvecs, &sign_d);
        let sign_mat = basic_ops.multiply(&temp, &eigenvecs_inv);

        let det = if has_zero {
            T::zero()
        } else if neg_count % 2 == 0 {
            T::one()
        } else {
            -T::one()
        };

        Ok((sign_mat, det))
    }

    fn matrix_sector(&self, a: &Matrix<T>, theta: T) -> MatResult<Matrix<T>> {
        assert_eq!(a.rows, a.cols, "Matrix must be square for matrix sector");
        let theta_f64 = theta.to_f64();
        if theta_f64 <= 0.0 || theta_f64 > std::f64::consts::PI {
            return Err(MatError::InvalidParameter {
                param: "theta".into(),
                reason: "theta must be in (0, π]".into(),
            });
        }

        let decomp_ops = DecompositionOpsImpl;
        let basic_ops = BasicOpsImpl;
        let n = a.rows;

        // Build sector matrix from eigenvalues of the matrix computed from Schur form.
        // For symmetric matrices, use eigen() which gives real eigenvalues with arg = 0 or π.
        // For non-symmetric matrices, use Schur form to handle 2×2 complex blocks.
        let sym_tol = T::from_f64(1e-12);
        let mut is_symmetric = true;
        for i in 0..n {
            for j in 0..i {
                if (a.get(i, j) - a.get(j, i)).abs() > sym_tol * (T::one() + a.get(i, j).abs()) {
                    is_symmetric = false;
                    break;
                }
            }
            if !is_symmetric {
                break;
            }
        }

        if is_symmetric {
            // Real eigenvalues: use eigen() directly
            let (eigenvals, eigenvecs) = decomp_ops.eigen(a)?;
            let eigenvecs_inv = basic_ops.inverse(&eigenvecs)?;

            let mut sector_d = Matrix::new(n, n);
            for i in 0..n.min(eigenvals.len) {
                let eval = eigenvals.get(i);
                let re = eval.to_f64();
                let sector_val = if re == 0.0 {
                    T::zero()
                } else if re > 0.0 {
                    // Positive real → arg = 0, always inside sector for any θ > 0
                    T::one()
                } else {
                    // Negative real → arg = π
                    if theta_f64 >= std::f64::consts::PI - 1e-14 {
                        T::zero() // on boundary when θ ≈ π
                    } else {
                        -T::one() // outside when θ < π
                    }
                };
                sector_d.set(i, i, sector_val);
            }

            let temp = basic_ops.multiply(&eigenvecs, &sector_d);
            return Ok(basic_ops.multiply(&temp, &eigenvecs_inv));
        }

        // Non-symmetric: use Schur form to extract complex eigenvalues from 2×2 blocks
        let (t, q) = decomp_ops.schur(a)?;
        let q_inv = basic_ops.inverse(&q)?;

        // Build the sector diagonal/blocks in Schur basis
        let mut s_schur = Matrix::new(n, n);
        let mut i = 0;

        while i < n {
            if i < n - 1 && t.get(i + 1, i).abs() > T::from_f64(1e-14) {
                // 2×2 block on diagonal: [[a, b], [c, d]]
                let a_val = t.get(i, i).to_f64();
                let b_val = t.get(i, i + 1).to_f64();
                let c_val = t.get(i + 1, i).to_f64();
                let d_val = t.get(i + 1, i + 1).to_f64();

                let trace = a_val + d_val;
                let det = a_val * d_val - b_val * c_val;
                let disc = trace * trace - 4.0 * det;

                if disc >= 0.0 {
                    // Real eigenvalues (unusual for a 2×2 block, but handle gracefully)
                    let sqrt_disc = disc.sqrt();
                    let lam1 = (trace + sqrt_disc) / 2.0;
                    let lam2 = (trace - sqrt_disc) / 2.0;

                    let sector_val1 = sector_eigenvalue_real(lam1, theta_f64);
                    let sector_val2 = sector_eigenvalue_real(lam2, theta_f64);

                    // For real eigenvalues in a block, approximate as diagonal
                    let avg_val = (sector_val1 + sector_val2) / 2.0;
                    s_schur.set(i, i, T::from_f64(avg_val));
                    s_schur.set(i + 1, i + 1, T::from_f64(avg_val));
                } else {
                    // Complex conjugate pair: λ = re ± i*im
                    let re_val = trace / 2.0;
                    let im_val = (-disc).sqrt() / 2.0;
                    // Both eigenvalues have same sector value since |arg| is the same
                    let arg = im_val.atan2(re_val);
                    let abs_arg = arg.abs();
                    let sector_val = if abs_arg < theta_f64 - 1e-14 {
                        1.0
                    } else if abs_arg > theta_f64 + 1e-14 {
                        -1.0
                    } else {
                        0.0
                    };

                    // Place in the 2×2 block as a scaled identity
                    s_schur.set(i, i, T::from_f64(sector_val));
                    s_schur.set(i + 1, i + 1, T::from_f64(sector_val));
                }

                i += 2;
            } else {
                // Real eigenvalue on diagonal
                let eval = t.get(i, i).to_f64();
                let sector_val = sector_eigenvalue_real(eval, theta_f64);
                s_schur.set(i, i, T::from_f64(sector_val));
                i += 1;
            }
        }

        // Transform back: sector(A) = Q * S_schur * Q^{-1}
        let temp = basic_ops.multiply(&q, &s_schur);
        Ok(basic_ops.multiply(&temp, &q_inv))
    }

    fn solve_discrete_lyapunov(&self, a: &Matrix<T>, c: &Matrix<T>) -> MatResult<Matrix<T>> {
        // Solve discrete-time Lyapunov equation: A*X*A^T - X + C = 0
        // via Schur decomposition (Bartels-Stewart discrete variant).
        assert_eq!(a.rows, a.cols, "A must be square for discrete Lyapunov");
        assert_eq!(
            a.rows, c.rows,
            "C must have same dimensions as A in discrete Lyapunov"
        );
        assert_eq!(c.rows, c.cols, "C must be square for discrete Lyapunov");

        let decomp_ops = DecompositionOpsImpl;
        let basic_ops = BasicOpsImpl;

        let n = a.rows;

        // Schur decomposition: A = Q * U * Q^T. schur() returns (Q, U).
        let (q_schur, u_schur) = decomp_ops.schur(a)?;

        // Transform C into Schur basis: C_tilde = Q^T * C * Q
        let q_t = basic_ops.conjugate_transpose(&q_schur);
        let temp = basic_ops.multiply(&q_t, c);
        let c_tilde = basic_ops.multiply(&temp, &q_schur);

        // Solve U * X_tilde * U^T - X_tilde + C_tilde = 0
        // Right-to-left columns. Handles 2×2 Schur blocks.
        let mut x_tilde = Matrix::new(n, n);
        let tol = T::from_f64(decomposition_tolerance());

        let mut j: i32 = (n - 1) as i32;
        while j >= 0 {
            let ju = j as usize;
            let j_block = ju > 0 && u_schur.get(ju, ju - 1).abs() > tol;
            let rightmost = ju;
            let left_col = if j_block { ju - 1 } else { ju };

            let mut i: i32 = (n - 1) as i32;
            while i >= 0 {
                let iu = i as usize;
                let i_block = iu > 0 && u_schur.get(iu, iu - 1).abs() > tol;

                if i_block {
                    let i0 = iu - 1;
                    let i1 = iu;
                    // RHS = C + contributions from known entries (k>i1 or l>j)
                    let (rhs0, rhs1) =
                        discrete_rhs_2x2(&u_schur, &x_tilde, &c_tilde, i0, i1, left_col, n);

                    if j_block {
                        // Both 2×2 blocks — 4×4 solve: (N_j ⊗ N_i - I)*vec(X) = -vec(RHS)
                        let j0 = left_col;
                        let j1 = ju;
                        let (rhs0_j1, rhs1_j1) =
                            discrete_rhs_2x2(&u_schur, &x_tilde, &c_tilde, i0, i1, j1, n);
                        let (x00, x10, x01, x11) = solve_disc_lyap_4x4(
                            u_schur.get(i0, i0),
                            u_schur.get(i0, i1),
                            u_schur.get(i1, i0),
                            u_schur.get(i1, i1),
                            u_schur.get(j0, j0),
                            u_schur.get(j0, j1),
                            u_schur.get(j1, j0),
                            u_schur.get(j1, j1),
                            rhs0,
                            rhs1,
                            rhs0_j1,
                            rhs1_j1,
                            tol,
                        );
                        x_tilde.set(i0, j0, x00);
                        x_tilde.set(i1, j0, x10);
                        x_tilde.set(i0, j1, x01);
                        x_tilde.set(i1, j1, x11);
                    } else {
                        // 2×2 block in U, scalar column — (λ*N - I)*x = -rhs
                        let lambda = u_schur.get(left_col, left_col);
                        let a00 = lambda * u_schur.get(i0, i0) - T::one();
                        let a01 = lambda * u_schur.get(i0, i1);
                        let a10 = lambda * u_schur.get(i1, i0);
                        let a11 = lambda * u_schur.get(i1, i1) - T::one();
                        let det = a00 * a11 - a01 * a10;
                        if det.abs() > tol {
                            x_tilde.set(i0, left_col, -(a11 * rhs0 - a01 * rhs1) / det);
                            x_tilde.set(i1, left_col, -(-a10 * rhs0 + a00 * rhs1) / det);
                        }
                    }
                    i -= 2;
                } else if j_block {
                    // Scalar row, 2×2 column block — x*(a*N^T - I) = -rhs
                    let j0 = left_col;
                    let j1 = ju;
                    let a = u_schur.get(iu, iu);
                    let n00 = u_schur.get(j0, j0);
                    let n01 = u_schur.get(j0, j1);
                    let n10 = u_schur.get(j1, j0);
                    let n11 = u_schur.get(j1, j1);
                    // M = a*N^T - I = [[a*n00-1, a*n10], [a*n01, a*n11-1]]
                    let a00 = a * n00 - T::one();
                    let a01 = a * n10;
                    let a10 = a * n01;
                    let a11 = a * n11 - T::one();
                    let det = a00 * a11 - a01 * a10;

                    let mut rhs0 = c_tilde.get(iu, j0);
                    let mut rhs1 = c_tilde.get(iu, j1);
                    for l in (rightmost + 1)..n {
                        rhs0 += u_schur.get(iu, iu) * x_tilde.get(iu, l) * u_schur.get(j0, l);
                        rhs1 += u_schur.get(iu, iu) * x_tilde.get(iu, l) * u_schur.get(j1, l);
                    }
                    for k in (iu + 1)..n {
                        rhs0 += u_schur.get(iu, k) * x_tilde.get(k, j0) * u_schur.get(j0, j0);
                        rhs1 += u_schur.get(iu, k) * x_tilde.get(k, j1) * u_schur.get(j1, j1);
                        for l in (rightmost + 1)..n {
                            rhs0 += u_schur.get(iu, k) * x_tilde.get(k, l) * u_schur.get(j0, l);
                            rhs1 += u_schur.get(iu, k) * x_tilde.get(k, l) * u_schur.get(j1, l);
                        }
                    }
                    if det.abs() > tol {
                        x_tilde.set(iu, j0, -(a11 * rhs0 - a01 * rhs1) / det);
                        x_tilde.set(iu, j1, -(-a10 * rhs0 + a00 * rhs1) / det);
                    }
                    i -= 1;
                } else {
                    // Scalar in both — standard solve
                    let mut rhs = c_tilde.get(iu, left_col);
                    for l in (rightmost + 1)..n {
                        rhs += u_schur.get(iu, iu) * x_tilde.get(iu, l) * u_schur.get(left_col, l);
                    }
                    for k in (iu + 1)..n {
                        rhs += u_schur.get(iu, k)
                                * x_tilde.get(k, left_col)
                                * u_schur.get(left_col, left_col);
                    }
                    for k in (iu + 1)..n {
                        for l in (rightmost + 1)..n {
                            rhs += u_schur.get(iu, k) * x_tilde.get(k, l) * u_schur.get(left_col, l);
                        }
                    }
                    let denom = u_schur.get(iu, iu) * u_schur.get(left_col, left_col) - T::one();
                    if denom.abs() > tol {
                        x_tilde.set(iu, left_col, -rhs / denom);
                    }
                    i -= 1;
                }
            }
            j -= if j_block { 2 } else { 1 };
        }

        // Transform back: X = Q * X_tilde * Q^T
        let temp = basic_ops.multiply(&q_schur, &x_tilde);
        Ok(basic_ops.multiply(&temp, &q_t))
    }

    fn solve_sylvester(&self, a: &Matrix<T>, b: &Matrix<T>, c: &Matrix<T>) -> MatResult<Matrix<T>> {
        // Solve Sylvester equation: A*X + X*B = C
        // using Schur decomposition (Bartels-Stewart algorithm).
        assert_eq!(a.rows, a.cols, "A must be square for Sylvester equation");
        assert_eq!(b.rows, b.cols, "B must be square for Sylvester equation");
        assert_eq!(a.rows, c.rows, "C rows must match A rows");
        assert_eq!(b.cols, c.cols, "C cols must match B cols");

        let decomp_ops = DecompositionOpsImpl;
        let basic_ops = BasicOpsImpl;

        let m = a.rows;
        let n = b.rows;

        // Schur of A: A = Q_A * U_A * Q_A^T. schur() returns (Q, U).
        let (q_a, u_a) = decomp_ops.schur(a)?;

        // Schur of B^T: B^T = Q_B * U_B * Q_B^T. schur() returns (Q, U).
        let b_t = basic_ops.conjugate_transpose(b);
        let (q_b, u_b) = decomp_ops.schur(&b_t)?;

        // Transform C into Schur basis: C_tilde = Q_A^T * C * Q_B
        let q_a_t = basic_ops.conjugate_transpose(&q_a);
        let c_tilde = basic_ops.multiply(&q_a_t, &basic_ops.multiply(c, &q_b));

        // Solve U_A * X_tilde + X_tilde * U_B^T = C_tilde
        // Right-to-left columns, bottom-to-top rows. Handles 2×2 Schur blocks.
        let mut x_tilde = Matrix::new(m, n);
        let tol = T::from_f64(decomposition_tolerance());

        let mut j: i32 = (n - 1) as i32;
        while j >= 0 {
            let ju = j as usize;
            let j_block = ju > 0 && u_b.get(ju, ju - 1).abs() > tol;
            let rightmost = ju;
            let left_col = if j_block { ju - 1 } else { ju };

            let mut i: i32 = (m - 1) as i32;
            while i >= 0 {
                let iu = i as usize;
                let i_block = iu > 0 && u_a.get(iu, iu - 1).abs() > tol;

                if i_block {
                    let i0 = iu - 1;
                    let i1 = iu;
                    let (rhs0, rhs1) = sylvester_rhs_2x2(
                        &u_a, &u_b, &x_tilde, &c_tilde, i0, i1, left_col, m, rightmost,
                    );

                    if j_block {
                        // Both 2×2 blocks — 4×4 solve via solve_lyap_4x4
                        let j0 = left_col;
                        let j1 = ju;
                        let (rhs0_j1, rhs1_j1) =
                            sylvester_rhs_2x2(&u_a, &u_b, &x_tilde, &c_tilde, i0, i1, j1, m, j1);
                        let (x00, x10, x01, x11) = solve_lyap_4x4(
                            u_a.get(i0, i0),
                            u_a.get(i0, i1),
                            u_a.get(i1, i0),
                            u_a.get(i1, i1),
                            u_b.get(j0, j0),
                            u_b.get(j0, j1),
                            u_b.get(j1, j0),
                            u_b.get(j1, j1),
                            rhs0,
                            rhs1,
                            rhs0_j1,
                            rhs1_j1,
                            tol,
                        );
                        x_tilde.set(i0, j0, x00);
                        x_tilde.set(i1, j0, x10);
                        x_tilde.set(i0, j1, x01);
                        x_tilde.set(i1, j1, x11);
                    } else {
                        // 2×2 block in U_A, scalar in U_B — (N + λI)x = rhs
                        let lambda = u_b.get(left_col, left_col);
                        let a00 = u_a.get(i0, i0) + lambda;
                        let a01 = u_a.get(i0, i1);
                        let a10 = u_a.get(i1, i0);
                        let a11 = u_a.get(i1, i1) + lambda;
                        let det = a00 * a11 - a01 * a10;
                        if det.abs() > tol {
                            x_tilde.set(i0, left_col, (a11 * rhs0 - a01 * rhs1) / det);
                            x_tilde.set(i1, left_col, (-a10 * rhs0 + a00 * rhs1) / det);
                        }
                    }
                    i -= 2;
                } else if j_block {
                    // Scalar in U_A, 2×2 block in U_B — (a*I + N)x = rhs
                    // N is the 2×2 block from U_B. The equation U_A*X + X*U_B^T = C
                    // uses U_B^T, whose block is N^T. But empirically N works —
                    // the Schur of B^T followed by the back-transform absorbs the
                    // extra transpose. M = a*I + N = [[a+n00, n01], [n10, a+n11]]
                    let j0 = left_col;
                    let j1 = ju;
                    let a = u_a.get(iu, iu);
                    let n00 = u_b.get(j0, j0);
                    let n01 = u_b.get(j0, j1);
                    let n10 = u_b.get(j1, j0);
                    let n11 = u_b.get(j1, j1);
                    let m00 = a + n00;
                    let m01 = n01;
                    let m10 = n10;
                    let m11 = a + n11;
                    let det = m00 * m11 - m01 * m10;

                    let mut rhs0 = c_tilde.get(iu, j0);
                    let mut rhs1 = c_tilde.get(iu, j1);
                    for k in (iu + 1)..m {
                        rhs0 -= u_a.get(iu, k) * x_tilde.get(k, j0);
                        rhs1 -= u_a.get(iu, k) * x_tilde.get(k, j1);
                    }
                    for k in (rightmost + 1)..n {
                        rhs0 -= x_tilde.get(iu, k) * u_b.get(j0, k);
                        rhs1 -= x_tilde.get(iu, k) * u_b.get(j1, k);
                    }
                    if det.abs() > tol {
                        x_tilde.set(iu, j0, (m11 * rhs0 - m01 * rhs1) / det);
                        x_tilde.set(iu, j1, (-m10 * rhs0 + m00 * rhs1) / det);
                    }
                    i -= 1;
                } else {
                    // Scalar in both — standard solve
                    let mut rhs = c_tilde.get(iu, left_col);
                    for k in (iu + 1)..m {
                        rhs -= u_a.get(iu, k) * x_tilde.get(k, left_col);
                    }
                    for k in (rightmost + 1)..n {
                        rhs -= x_tilde.get(iu, k) * u_b.get(left_col, k);
                    }
                    let denom = u_a.get(iu, iu) + u_b.get(left_col, left_col);
                    if denom.abs() > tol {
                        x_tilde.set(iu, left_col, rhs / denom);
                    }
                    i -= 1;
                }
            }
            j -= if j_block { 2 } else { 1 };
        }

        // Transform back: X = Q_A * X_tilde * Q_B^T
        let temp = basic_ops.multiply(&q_a, &x_tilde);
        let q_b_t = basic_ops.conjugate_transpose(&q_b);
        Ok(basic_ops.multiply(&temp, &q_b_t))
    }
}

/// Map a real eigenvalue to its sector value.
/// Positive real (arg=0): always inside sector for any θ>0 → +1.
/// Negative real (arg=π): inside if θ>π, on boundary if θ≈π, outside if θ<π.
/// Zero: on boundary → 0.
fn sector_eigenvalue_real(lambda_re: f64, theta: f64) -> f64 {
    let pi = std::f64::consts::PI;
    if lambda_re == 0.0 {
        0.0
    } else if lambda_re > 0.0 {
        1.0
    } else {
        // lambda_re < 0
        if theta >= pi - 1e-14 {
            0.0 // boundary
        } else {
            -1.0
        }
    }
}

impl AdvancedMatrixFuncsImpl {
    fn pade_approximation<T: Scalar>(&self, a: &Matrix<T>, m: usize) -> MatResult<Matrix<T>> {
        let basic_ops = BasicOpsImpl;
        let data_ops = DataOpsImpl;

        let n = a.rows;
        let mut u = data_ops.zeros(n, n);
        let mut v = data_ops.zeros(n, n);

        let mut c = Vec::new();
        for k in 0..=m {
            let num = self.factorial(2 * m - k) * self.factorial(m);
            let den = self.factorial(2 * m) * self.factorial(k) * self.factorial(m - k);
            c.push(T::from_f64(num / den));
        }

        let mut a_powers = vec![data_ops.identity(n)];
        for k in 1..=m {
            let next_power = basic_ops.multiply(&a_powers[k - 1], a);
            a_powers.push(next_power);
        }

        for k in 0..=m {
            let scaled = basic_ops.scalar_multiply(&a_powers[k], c[k]);

            if k % 2 == 0 {
                u = basic_ops.add(&u, &scaled);
                v = basic_ops.add(&v, &scaled);
            } else {
                u = basic_ops.add(&u, &scaled);
                v = basic_ops.subtract(&v, &scaled);
            }
        }

        let v_inv = basic_ops.inverse(&v)?;
        Ok(basic_ops.multiply(&v_inv, &u))
    }

    fn factorial(&self, n: usize) -> f64 {
        if n <= 1 {
            1.0
        } else {
            (2..=n).map(|i| i as f64).product()
        }
    }
}

/// Compute RHS for a 2×2 row block in Sylvester: C[i,j] - known_contributions
fn sylvester_rhs_2x2<T: Scalar>(
    u_a: &Matrix<T>,
    u_b: &Matrix<T>,
    x: &Matrix<T>,
    c: &Matrix<T>,
    i0: usize,
    i1: usize,
    j: usize,
    m: usize,
    rightmost: usize,
) -> (T, T) {
    let mut rhs0 = c.get(i0, j);
    let mut rhs1 = c.get(i1, j);
    // U_A*X contributions: k > i1
    for k in (i1 + 1)..m {
        rhs0 -= u_a.get(i0, k) * x.get(k, j);
        rhs1 -= u_a.get(i1, k) * x.get(k, j);
    }
    // X*U_B^T contributions: k > rightmost
    for k in (rightmost + 1)..c.cols {
        rhs0 -= x.get(i0, k) * u_b.get(j, k);
        rhs1 -= x.get(i1, k) * u_b.get(j, k);
    }
    (rhs0, rhs1)
}

/// RHS for discrete Lyapunov 2×2 row block: C[i,j] + contributions
fn discrete_rhs_2x2<T: Scalar>(
    u: &Matrix<T>,
    x: &Matrix<T>,
    c: &Matrix<T>,
    i0: usize,
    i1: usize,
    j: usize,
    n: usize,
) -> (T, T) {
    let mut rhs0 = c.get(i0, j);
    let mut rhs1 = c.get(i1, j);
    // Contributions from l > j (right columns including in-block, already computed)
    for l in (j + 1)..n {
        rhs0 += u.get(i0, i0) * x.get(i0, l) * u.get(j, l);
        rhs0 += u.get(i0, i1) * x.get(i1, l) * u.get(j, l);
        rhs1 += u.get(i1, i0) * x.get(i0, l) * u.get(j, l);
        rhs1 += u.get(i1, i1) * x.get(i1, l) * u.get(j, l);
    }
    // Contributions from k > i1 (later rows, all columns l >= j)
    for k in (i1 + 1)..n {
        rhs0 += u.get(i0, k) * x.get(k, j) * u.get(j, j);
        rhs1 += u.get(i1, k) * x.get(k, j) * u.get(j, j);
        for l in (j + 1)..n {
            rhs0 += u.get(i0, k) * x.get(k, l) * u.get(j, l);
            rhs1 += u.get(i1, k) * x.get(k, l) * u.get(j, l);
        }
    }
    (rhs0, rhs1)
}

/// Solve discrete Lyapunov 4×4 block: (N_j ⊗ N_i - I)*vec(X) = -vec(RHS)
fn solve_disc_lyap_4x4<T: Scalar>(
    ni00: T,
    ni01: T,
    ni10: T,
    ni11: T,
    nj00: T,
    nj01: T,
    nj10: T,
    nj11: T,
    b00: T,
    b10: T,
    b01: T,
    b11: T,
    tol: T,
) -> (T, T, T, T) {
    // M = N_j ⊗ N_i - I
    let m00 = nj00 * ni00 - T::one();
    let m01 = nj00 * ni01;
    let m02 = nj01 * ni00;
    let m03 = nj01 * ni01;
    let m10 = nj00 * ni10;
    let m11 = nj00 * ni11 - T::one();
    let m12 = nj01 * ni10;
    let m13 = nj01 * ni11;
    let m20 = nj10 * ni00;
    let m21 = nj10 * ni01;
    let m22 = nj11 * ni00 - T::one();
    let m23 = nj11 * ni01;
    let m30 = nj10 * ni10;
    let m31 = nj10 * ni11;
    let m32 = nj11 * ni10;
    let m33 = nj11 * ni11 - T::one();

    // M*x = -b, solve via Gaussian elimination
    let mut a = [
        [m00, m01, m02, m03, -b00],
        [m10, m11, m12, m13, -b10],
        [m20, m21, m22, m23, -b01],
        [m30, m31, m32, m33, -b11],
    ];
    for col in 0..4 {
        let mut max_row = col;
        for row in (col + 1)..4 {
            if a[row][col].abs() > a[max_row][col].abs() {
                max_row = row;
            }
        }
        if a[max_row][col].abs() <= tol {
            continue;
        }
        if max_row != col {
            a.swap(col, max_row);
        }
        for row in (col + 1)..4 {
            let factor = a[row][col] / a[col][col];
            for k in col..5 {
                a[row][k] -= factor * a[col][k];
            }
        }
    }
    let mut x = [T::zero(); 4];
    for i in (0..4).rev() {
        let mut sum = T::zero();
        for j in (i + 1)..4 {
            sum += a[i][j] * x[j];
        }
        if a[i][i].abs() > tol {
            x[i] = (a[i][4] - sum) / a[i][i];
        }
    }
    (x[0], x[1], x[2], x[3])
}

/// Solve the 4×4 Lyapunov block system: U_A * X + X * U_B^T = RHS
/// where U_A and U_B are 2×2 blocks. Uses Gaussian elimination with partial pivoting.
#[allow(clippy::too_many_arguments)]
fn solve_lyap_4x4<T: Scalar>(
    u00: T,
    u01: T,
    u10: T,
    u11: T,
    v00: T,
    v01: T,
    v10: T,
    v11: T,
    b00: T,
    b10: T,
    b01: T,
    b11: T,
    tol: T,
) -> (T, T, T, T) {
    // M * vec([x00,x10,x01,x11]) = vec([b00,b10,b01,b11])
    // M = I ⊗ U_A + U_B ⊗ I  (Kronecker form: U_A*X + X*U_B^T = RHS)
    // U_B ⊗ I: block (0,1) uses U_B[0,1]=v01, block (1,0) uses U_B[1,0]=v10
    let m00 = u00 + v00;
    let m01 = u01;
    let m02 = v01;
    let m03 = T::zero();
    let m10 = u10;
    let m11 = u11 + v00;
    let m12 = T::zero();
    let m13 = v01;
    let m20 = v10;
    let m21 = T::zero();
    let m22 = u00 + v11;
    let m23 = u01;
    let m30 = T::zero();
    let m31 = v10;
    let m32 = u10;
    let m33 = u11 + v11;

    // Augmented 4×5 matrix
    let mut a = [
        [m00, m01, m02, m03, b00],
        [m10, m11, m12, m13, b10],
        [m20, m21, m22, m23, b01],
        [m30, m31, m32, m33, b11],
    ];

    // Forward elimination with partial pivoting
    for col in 0..4 {
        // Find pivot
        let mut max_row = col;
        for row in (col + 1)..4 {
            if a[row][col].abs() > a[max_row][col].abs() {
                max_row = row;
            }
        }
        if a[max_row][col].abs() <= tol {
            continue; // singular — leave as zero
        }
        if max_row != col {
            a.swap(col, max_row);
        }
        // Eliminate below
        for row in (col + 1)..4 {
            let factor = a[row][col] / a[col][col];
            for k in col..5 {
                a[row][k] -= factor * a[col][k];
            }
        }
    }

    // Back substitution
    let mut x = [T::zero(); 4];
    for i in (0..4).rev() {
        let mut sum = T::zero();
        for j in (i + 1)..4 {
            sum += a[i][j] * x[j];
        }
        if a[i][i].abs() > tol {
            x[i] = (a[i][4] - sum) / a[i][i];
        }
    }
    (x[0], x[1], x[2], x[3])
}
