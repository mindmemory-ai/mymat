use crate::utils::numerical_precision::*;
use crate::*;

#[derive(Debug, Clone)]
pub struct DecompositionOpsImpl;

impl<T: Scalar> DecompositionOps<T> for DecompositionOpsImpl {
    fn lu_decompose(&self, a: &Matrix<T>) -> MatResult<(Matrix<T>, Matrix<T>, usize, Vec<usize>)> {
        if a.rows != a.cols {
            return Err(MatError::NotSquare {
                rows: a.rows,
                cols: a.cols,
            });
        }
        let n = a.rows;

        // ── system-blas: use LAPACK dgetrf ──
        #[cfg(feature = "system-blas")]
        {
            use std::any::TypeId;
            if TypeId::of::<T>() == TypeId::of::<f64>() {
                let a_f64: &Matrix<f64> =
                    unsafe { &*(a as *const Matrix<T> as *const Matrix<f64>) };
                let (l, u, swaps, perm) = lapack_lu_f64(a_f64, n)?;
                return unsafe {
                    Ok((
                        std::mem::transmute::<Matrix<f64>, Matrix<T>>(l),
                        std::mem::transmute::<Matrix<f64>, Matrix<T>>(u),
                        swaps,
                        perm,
                    ))
                };
            }
            if TypeId::of::<T>() == TypeId::of::<f32>() {
                let a_f32: &Matrix<f32> =
                    unsafe { &*(a as *const Matrix<T> as *const Matrix<f32>) };
                let (l, u, swaps, perm) = lapack_lu_f32(a_f32, n)?;
                return unsafe {
                    Ok((
                        std::mem::transmute::<Matrix<f32>, Matrix<T>>(l),
                        std::mem::transmute::<Matrix<f32>, Matrix<T>>(u),
                        swaps,
                        perm,
                    ))
                };
            }
        }
        let mut swap_count: usize = 0;
        let mut perm: Vec<usize> = (0..n).collect();

        let mut l = Matrix::new(n, n);
        let mut u = a.clone();

        for i in 0..n {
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
            if is_decomposition_zero(pivot.to_f64()) {
                return Err(MatError::SingularMatrix {
                    details: format!("zero pivot at column {}: {:.2e}", k, pivot.to_f64()),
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

        Ok((l, u, swap_count, perm))
    }

    fn cholesky(&self, a: &Matrix<T>) -> MatResult<Matrix<T>> {
        if a.rows != a.cols {
            return Err(MatError::NotSquare {
                rows: a.rows,
                cols: a.cols,
            });
        }
        let n = a.rows;

        // ── system-blas: use LAPACK dpotrf ──
        #[cfg(feature = "system-blas")]
        {
            use std::any::TypeId;
            // f64 via dpotrf
            if TypeId::of::<T>() == TypeId::of::<f64>() {
                let a_f64: &Matrix<f64> =
                    unsafe { &*(a as *const Matrix<T> as *const Matrix<f64>) };
                // Symmetric A: A = A^T, so passing row-major data to column-major
                // LAPACK is equivalent to working on A^T = A. Output L is in
                // column-major; read back via L[i][j] = buf[j*n + i].
                let mut buf = a_f64.as_slice().to_vec();
                let n_i32 = n as i32;
                let uplo = b'L' as i8;
                let mut info: i32 = 0;
                unsafe {
                    crate::backends::lapack_ffi::dpotrf_(
                        &uplo,
                        &n_i32,
                        buf.as_mut_ptr(),
                        &n_i32,
                        &mut info,
                    );
                }
                if info < 0 {
                    return Err(MatError::InvalidParameter {
                        param: "LAPACK".to_string(),
                        reason: format!("dpotrf: illegal argument at position {}", -info),
                    });
                }
                if info > 0 {
                    return Err(MatError::NotPositiveDefinite {
                        details: format!(
                            "LAPACK dpotrf: leading minor {} is not positive definite",
                            info
                        ),
                    });
                }
                // dpotrf with uplo='L' stores L in column-major in the lower triangle.
                // Read back as row-major: L[i][j] = buf[j*n + i] for i >= j.
                let mut l = Matrix::<f64>::new(n, n);
                for i in 0..n {
                    for j in 0..=i {
                        l.set(i, j, buf[j * n + i]);
                    }
                }
                return unsafe { Ok(std::mem::transmute::<Matrix<f64>, Matrix<T>>(l)) };
            }
            // f32 via spotrf
            if TypeId::of::<T>() == TypeId::of::<f32>() {
                let a_f32: &Matrix<f32> =
                    unsafe { &*(a as *const Matrix<T> as *const Matrix<f32>) };
                let mut buf = a_f32.as_slice().to_vec();
                let n_i32 = n as i32;
                let uplo = b'L' as i8;
                let mut info: i32 = 0;
                unsafe {
                    crate::backends::lapack_ffi::spotrf_(
                        &uplo,
                        &n_i32,
                        buf.as_mut_ptr(),
                        &n_i32,
                        &mut info,
                    );
                }
                if info < 0 {
                    return Err(MatError::InvalidParameter {
                        param: "LAPACK".to_string(),
                        reason: format!("spotrf: illegal argument at position {}", -info),
                    });
                }
                if info > 0 {
                    return Err(MatError::NotPositiveDefinite {
                        details: format!(
                            "LAPACK spotrf: leading minor {} is not positive definite",
                            info
                        ),
                    });
                }
                let mut l = Matrix::<f32>::new(n, n);
                for i in 0..n {
                    for j in 0..=i {
                        l.set(i, j, buf[j * n + i]);
                    }
                }
                return unsafe { Ok(std::mem::transmute::<Matrix<f32>, Matrix<T>>(l)) };
            }
        }

        let mut result: Matrix<T> = Matrix::new(n, n);
        let eps = T::from_f64(decomposition_tolerance());

        for i in 0..n {
            for j in 0..=i {
                if i == j {
                    let mut sum = T::zero();
                    for k in 0..j {
                        sum += result.get(j, k).conj() * result.get(j, k);
                    }
                    let diagonal_val = a.get(j, j) - sum;
                    // diagonal_val is always real after conj() fix (sum of |L_jk|^2)
                    if diagonal_val <= T::zero() || !diagonal_val.to_f64().is_finite() {
                        return Err(MatError::NotPositiveDefinite {
                            details: format!(
                                "non-positive diagonal at index {}: {:.2e}",
                                j,
                                diagonal_val.to_f64()
                            ),
                        });
                    }
                    result.set(j, j, diagonal_val.sqrt());
                } else {
                    let mut sum = T::zero();
                    for k in 0..j {
                        sum += result.get(i, k) * result.get(j, k).conj();
                    }
                    let diagonal_j = result.get(j, j);
                    if diagonal_j.abs() < eps {
                        result.set(i, j, T::zero());
                    } else {
                        result.set(i, j, (a.get(i, j) - sum) / diagonal_j);
                    }
                }
            }
        }

        Ok(result)
    }

    fn qr_decompose(&self, a: &Matrix<T>) -> (Matrix<T>, Matrix<T>) {
        let m = a.rows;
        let n = a.cols;

        // ── system-blas: use LAPACK dgeqrf + dorgqr ──
        #[cfg(feature = "system-blas")]
        {
            use std::any::TypeId;
            if TypeId::of::<T>() == TypeId::of::<f64>() {
                let a_f64: &Matrix<f64> =
                    unsafe { &*(a as *const Matrix<T> as *const Matrix<f64>) };
                let (q, r) = lapack_qr_f64(a_f64, m, n);
                return unsafe {
                    (
                        std::mem::transmute::<Matrix<f64>, Matrix<T>>(q),
                        std::mem::transmute::<Matrix<f64>, Matrix<T>>(r),
                    )
                };
            }
            if TypeId::of::<T>() == TypeId::of::<f32>() {
                let a_f32: &Matrix<f32> =
                    unsafe { &*(a as *const Matrix<T> as *const Matrix<f32>) };
                let (q, r) = lapack_qr_f32(a_f32, m, n);
                return unsafe {
                    (
                        std::mem::transmute::<Matrix<f32>, Matrix<T>>(q),
                        std::mem::transmute::<Matrix<f32>, Matrix<T>>(r),
                    )
                };
            }
        }

        let mut q = Matrix::new(m, n);
        let mut r = Matrix::new(n, n);

        // Copy A into Q
        for j in 0..n {
            for i in 0..m {
                q.set(i, j, a.get(i, j));
            }
        }

        // Modified Gram-Schmidt: orthogonalize one column at a time
        for j in 0..n {
            let mut norm_sq = T::zero();
            for i in 0..m {
                norm_sq += q.get(i, j).conj() * q.get(i, j);
            }
            let norm = norm_sq.sqrt();
            r.set(j, j, norm);

            if norm > T::zero() {
                for i in 0..m {
                    q.set(i, j, q.get(i, j) / norm);
                }
            }

            for k in (j + 1)..n {
                let mut dot_product = T::zero();
                for i in 0..m {
                    dot_product += q.get(i, j).conj() * q.get(i, k);
                }
                r.set(j, k, dot_product);
                for i in 0..m {
                    q.set(i, k, q.get(i, k) - dot_product * q.get(i, j));
                }
            }
        }

        // Re-orthogonalization pass
        for j in 0..n {
            for k in 0..j {
                let mut correction = T::zero();
                for i in 0..m {
                    correction += q.get(i, k).conj() * q.get(i, j);
                }
                for i in 0..m {
                    q.set(i, j, q.get(i, j) - correction * q.get(i, k));
                }
                r.set(k, j, r.get(k, j) + correction);
            }
            // Re-normalize
            let mut re_norm_sq = T::zero();
            for i in 0..m {
                re_norm_sq += q.get(i, j).conj() * q.get(i, j);
            }
            let re_norm = re_norm_sq.sqrt();
            if re_norm > T::zero() {
                for i in 0..m {
                    q.set(i, j, q.get(i, j) / re_norm);
                }
                r.set(j, j, r.get(j, j) * re_norm);
            }
        }

        (q, r)
    }

    fn svd(&self, a: &Matrix<T>) -> (Matrix<T>, Matrix<T>, Matrix<T>) {
        // One-sided Jacobi SVD.
        // Works directly on columns of A (never forms A^T*A), preserving
        // singular value accuracy for condition numbers up to ~1e15.
        let m = a.rows;
        let n = a.cols;
        let min_dim = m.min(n);

        if min_dim == 0 {
            return (Matrix::new(m, 0), Matrix::new(0, 0), Matrix::new(0, n));
        }

        // ── system-blas: use LAPACK dgesdd (divide-and-conquer SVD) ──
        #[cfg(feature = "system-blas")]
        {
            use std::any::TypeId;
            // f64 via dgesdd
            if TypeId::of::<T>() == TypeId::of::<f64>() {
                let a_f64: &Matrix<f64> =
                    unsafe { &*(a as *const Matrix<T> as *const Matrix<f64>) };
                let (u, s, v) = lapack_svd_f64(a_f64, m, n);
                // SAFETY: TypeId check guarantees T == f64
                return unsafe {
                    (
                        std::mem::transmute::<Matrix<f64>, Matrix<T>>(u),
                        std::mem::transmute::<Matrix<f64>, Matrix<T>>(s),
                        std::mem::transmute::<Matrix<f64>, Matrix<T>>(v),
                    )
                };
            }
            // f32 via sgesdd
            if TypeId::of::<T>() == TypeId::of::<f32>() {
                let a_f32: &Matrix<f32> =
                    unsafe { &*(a as *const Matrix<T> as *const Matrix<f32>) };
                let (u, s, v) = lapack_svd_f32(a_f32, m, n);
                return unsafe {
                    (
                        std::mem::transmute::<Matrix<f32>, Matrix<T>>(u),
                        std::mem::transmute::<Matrix<f32>, Matrix<T>>(s),
                        std::mem::transmute::<Matrix<f32>, Matrix<T>>(v),
                    )
                };
            }
        }

        // Working copy of A — columns become U * Sigma after convergence
        let mut u = a.clone();
        // V accumulates right Jacobi rotations
        let mut v = Matrix::new(n, n);
        for i in 0..n {
            v.set(i, i, T::one());
        }

        let tol = T::from_f64(decomposition_tolerance());
        let max_sweeps = 30;

        for _sweep in 0..max_sweeps {
            let mut converged = true;

            for p in 0..(n - 1) {
                for q in (p + 1)..n {
                    // Compute column norms and dot product directly from A columns
                    let mut alpha = T::zero(); // ||col_p||^2
                    let mut beta = T::zero(); // ||col_q||^2
                    let mut gamma = T::zero(); // col_p^T * col_q

                    for i in 0..m {
                        let uip = u.get(i, p);
                        let uiq = u.get(i, q);
                        alpha += uip.conj() * uip;
                        beta += uiq.conj() * uiq;
                        gamma += uip.conj() * uiq;
                    }

                    // Skip if columns already orthogonal
                    let scale = (alpha * beta).sqrt();
                    if scale > T::zero() && gamma.abs() <= tol * scale {
                        continue;
                    }
                    if gamma == T::zero() {
                        continue;
                    }
                    converged = false;

                    // Compute Jacobi rotation to orthogonalize columns p, q.
                    // For complex gamma, extract the phase so the rotation uses real arithmetic.
                    // The rotation matrix is J = diag(1, phase*) * R where R is the real rotation.
                    let gamma_abs = gamma.abs(); // returns T with norm as real part
                    let gamma_norm = gamma_abs.to_f64();
                    let phase_conj = if gamma_norm > 1e-30 {
                        gamma.conj() / T::from_f64(gamma_norm)
                    } else {
                        T::one()
                    };

                    // Solve the real 2×2 problem with off-diagonal = gamma_norm
                    let alpha_r = alpha.to_f64();
                    let beta_r = beta.to_f64();
                    let zeta_r = (beta_r - alpha_r) / (2.0 * gamma_norm);
                    let t_r = if zeta_r >= 0.0 {
                        1.0 / (zeta_r + (1.0 + zeta_r * zeta_r).sqrt())
                    } else {
                        -1.0 / (-zeta_r + (1.0 + zeta_r * zeta_r).sqrt())
                    };
                    let cs_r = 1.0 / (1.0 + t_r * t_r).sqrt();
                    let sn_r = cs_r * t_r;
                    let cs = T::from_f64(cs_r);
                    let sn = T::from_f64(sn_r);

                    // Apply rotation J = [[cs, sn], [-sn*phase*, cs*phase*]]
                    // to columns p, q of working matrix
                    let sn_ph = sn * phase_conj;
                    let cs_ph = cs * phase_conj;
                    for i in 0..m {
                        let uip = u.get(i, p);
                        let uiq = u.get(i, q);
                        u.set(i, p, cs * uip - sn_ph * uiq);
                        u.set(i, q, sn * uip + cs_ph * uiq);
                    }

                    // Apply rotation to columns p, q of V
                    for i in 0..n {
                        let vip = v.get(i, p);
                        let viq = v.get(i, q);
                        v.set(i, p, cs * vip - sn_ph * viq);
                        v.set(i, q, sn * vip + cs_ph * viq);
                    }
                }
            }

            if converged {
                break;
            }
        }

        // Extract singular values: sigma_j = ||u_col_j||
        let mut svals: Vec<(T, usize)> = Vec::new();
        for j in 0..n {
            let mut norm_sq = T::zero();
            for i in 0..m {
                norm_sq += u.get(i, j).conj() * u.get(i, j);
            }
            let sigma_j = norm_sq.sqrt();
            if sigma_j > T::from_f64(rank_tolerance()) {
                svals.push((sigma_j, j));
            }
        }

        // Sort by singular value descending
        svals.sort_by(|(a, _), (b, _)| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));

        let effective_rank = svals.len();

        if effective_rank == 0 {
            return (Matrix::new(m, 0), Matrix::new(0, 0), Matrix::new(n, 0));
        }

        // Build Sigma (effective_rank × effective_rank diagonal)
        let mut sigma = Matrix::new(effective_rank, effective_rank);
        for j in 0..effective_rank {
            sigma.set(j, j, svals[j].0);
        }

        // Build U: normalize corresponding columns
        let mut u_out = Matrix::new(m, effective_rank);
        for j in 0..effective_rank {
            let orig_col = svals[j].1;
            let sigma_j = svals[j].0;
            for i in 0..m {
                u_out.set(i, j, u.get(i, orig_col) / sigma_j);
            }
        }

        // Build V: take corresponding columns in sorted order
        let mut v_out = Matrix::new(n, effective_rank);
        for j in 0..effective_rank {
            let orig_col = svals[j].1;
            for i in 0..n {
                v_out.set(i, j, v.get(i, orig_col));
            }
        }

        (u_out, sigma, v_out)
    }

    fn eigen(&self, a: &Matrix<T>) -> MatResult<(Vector<T>, Matrix<T>)> {
        if a.rows != a.cols {
            return Err(MatError::NotSquare {
                rows: a.rows,
                cols: a.cols,
            });
        }
        let n = a.rows;
        if n == 0 {
            return Ok((Vector::new(0), Matrix::new(0, 0)));
        }
        if n == 1 {
            let mut evals = Vector::new(1);
            evals.set(0, a.get(0, 0));
            let mut evecs = Matrix::new(1, 1);
            evecs.set(0, 0, T::one());
            return Ok((evals, evecs));
        }

        // ── system-blas: use LAPACK dsyev for symmetric matrices ──
        #[cfg(feature = "system-blas")]
        {
            // Quick symmetry pre-check for LAPACK path
            let sym_tol = T::from_f64(property_tolerance());
            let mut is_sym = true;
            for i in 0..n {
                for j in 0..i {
                    if (a.get(i, j) - a.get(j, i).conj()).abs()
                        > sym_tol * (T::one() + a.get(i, j).abs())
                    {
                        is_sym = false;
                        break;
                    }
                }
                if !is_sym {
                    break;
                }
            }
            if is_sym {
                use std::any::TypeId;
                if TypeId::of::<T>() == TypeId::of::<f64>() {
                    let a_f64: &Matrix<f64> =
                        unsafe { &*(a as *const Matrix<T> as *const Matrix<f64>) };
                    if let Ok((evals, evecs)) = lapack_eigen_f64(a_f64, n) {
                        return unsafe {
                            Ok((
                                std::mem::transmute::<Vector<f64>, Vector<T>>(evals),
                                std::mem::transmute::<Matrix<f64>, Matrix<T>>(evecs),
                            ))
                        };
                    }
                }
                if TypeId::of::<T>() == TypeId::of::<f32>() {
                    let a_f32: &Matrix<f32> =
                        unsafe { &*(a as *const Matrix<T> as *const Matrix<f32>) };
                    if let Ok((evals, evecs)) = lapack_eigen_f32(a_f32, n) {
                        return unsafe {
                            Ok((
                                std::mem::transmute::<Vector<f32>, Vector<T>>(evals),
                                std::mem::transmute::<Matrix<f32>, Matrix<T>>(evecs),
                            ))
                        };
                    }
                }
            }
        }

        // Symmetry check — use symmetric QR for symmetric, Schur for non-symmetric
        let sym_tol = T::from_f64(property_tolerance());
        let mut is_symmetric = true;
        for i in 0..n {
            for j in 0..i {
                if (a.get(i, j) - a.get(j, i).conj()).abs()
                    > sym_tol * (T::one() + a.get(i, j).abs())
                {
                    is_symmetric = false;
                    break;
                }
            }
            if !is_symmetric {
                break;
            }
        }

        if !is_symmetric {
            // Non-symmetric: use Schur decomposition
            let (q, t) = self.schur(a)?;

            // Extract eigenvalues from quasi-triangular Schur form T
            let mut evals: Vec<(T, usize)> = Vec::new();
            let mut i = 0;
            while i < n {
                if i < n - 1 && t.get(i + 1, i).abs() > T::from_f64(rank_tolerance()) {
                    // 2x2 block — complex conjugate eigenvalue pair
                    // Real part = trace/2 = (a+d)/2 (best approximation for Vec<T> return type)
                    let a = t.get(i, i);
                    let d = t.get(i + 1, i + 1);
                    let trace_half = (a + d) / T::from_f64(2.0);
                    evals.push((trace_half, i));
                    evals.push((trace_half, i + 1));
                    i += 2;
                } else {
                    evals.push((t.get(i, i), i));
                    i += 1;
                }
            }

            evals.sort_by(|(a, _), (b, _)| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));

            let mut eigenvalues = Vector::new(n);
            let mut eigenvectors = Matrix::new(n, n);
            for (j, &(val, orig_idx)) in evals.iter().enumerate() {
                eigenvalues.set(j, val);
                for r in 0..n {
                    eigenvectors.set(r, j, q.get(r, orig_idx));
                }
            }
            return Ok((eigenvalues, eigenvectors));
        }

        // Working copy — converges to diagonal
        let mut ak = a.clone();
        // Eigenvector accumulator
        let mut q = Matrix::new(n, n);
        for i in 0..n {
            q.set(i, i, T::one());
        }

        let tol = T::from_f64(decomposition_tolerance());
        let max_iter = 100 * n;

        for _iter in 0..max_iter {
            // Check convergence: max off-diagonal
            let mut max_off = T::zero();
            for i in 0..n {
                for j in (i + 1)..n {
                    let off = ak.get(i, j).abs();
                    if off > max_off {
                        max_off = off;
                    }
                }
            }
            if max_off < tol {
                break;
            }

            // Wilkinson shift from trailing 2x2
            let shift = if n > 1 {
                let a_n1n1 = ak.get(n - 2, n - 2);
                let a_n1n = ak.get(n - 2, n - 1);
                let a_nn = ak.get(n - 1, n - 1);
                let trace2 = a_n1n1 + a_nn;
                let det2 = a_n1n1 * a_nn - a_n1n * a_n1n.conj();
                let disc = trace2 * trace2 - T::from_f64(4.0) * det2;
                // Use to_f64() for the comparison: returns value for f64 (preserves sign),
                // returns norm for Complex64 (always >= 0, so sqrt is always taken — correct
                // since Complex64::sqrt handles any complex value).
                let sqrt_disc = if disc.to_f64() > 0.0 {
                    disc.sqrt()
                } else {
                    T::zero()
                };
                let lam1 = (trace2 + sqrt_disc) / T::from_f64(2.0);
                let lam2 = (trace2 - sqrt_disc) / T::from_f64(2.0);
                if (lam1 - a_nn).abs() < (lam2 - a_nn).abs() {
                    lam1
                } else {
                    lam2
                }
            } else {
                ak.get(0, 0)
            };

            // QR decompose A_k - shift*I via Givens rotations
            let mut r = ak.clone();
            for i in 0..n {
                r.set(i, i, r.get(i, i) - shift);
            }

            let mut givens_list: Vec<(usize, T, T)> = Vec::new();
            for j in 0..(n - 1) {
                let a_jj = r.get(j, j);
                let a_j1j = r.get(j + 1, j);
                if a_j1j == T::zero() {
                    continue;
                }
                let r_norm = (a_jj * a_jj.conj() + a_j1j * a_j1j.conj()).sqrt();
                let c = a_jj.conj() / r_norm;
                let s = a_j1j.conj() / r_norm;
                // Apply G_j from left: G_j = [[c, s], [-s, c]]
                for col in j..n {
                    let r1 = r.get(j, col);
                    let r2 = r.get(j + 1, col);
                    r.set(j, col, c * r1 + s * r2);
                    r.set(j + 1, col, -s.conj() * r1 + c.conj() * r2);
                }
                givens_list.push((j, c, s));
            }

            // Reconstruct A_{k+1} = R * Q + shift*I
            // Q = G_0^T * G_1^T * ... * G_{n-2}^T, G_j^T = [[c, -s], [s, c]]
            for &(j, c, s) in givens_list.iter() {
                let max_row = (j + 1).min(n - 1);
                for row in 0..=max_row {
                    let r1 = r.get(row, j);
                    let r2 = r.get(row, j + 1);
                    r.set(row, j, c.conj() * r1 + s.conj() * r2);
                    r.set(row, j + 1, -s * r1 + c * r2);
                }
            }
            for i in 0..n {
                r.set(i, i, r.get(i, i) + shift);
            }
            ak = r;

            // Enforce Hermiticity for complex types to prevent numerical drift.
            // For real types (f64/f32), symmetric QR preserves symmetry naturally.
            {
                use std::any::TypeId;
                if TypeId::of::<T>() != TypeId::of::<f64>()
                    && TypeId::of::<T>() != TypeId::of::<f32>()
                {
                    for i in 0..n {
                        for j in (i + 1)..n {
                            let avg = (ak.get(i, j) + ak.get(j, i).conj()) / T::from_f64(2.0);
                            ak.set(i, j, avg);
                            ak.set(j, i, avg.conj());
                        }
                    }
                }
            }

            // Accumulate eigenvectors: V = V * Q
            for &(j, c, s) in givens_list.iter() {
                for row in 0..n {
                    let q1 = q.get(row, j);
                    let q2 = q.get(row, j + 1);
                    q.set(row, j, c.conj() * q1 + s.conj() * q2);
                    q.set(row, j + 1, -s * q1 + c * q2);
                }
            }
        }

        // Extract eigenvalues, sort descending
        let mut pairs: Vec<(T, usize)> = (0..n).map(|i| (ak.get(i, i), i)).collect();
        pairs.sort_by(|(a, _), (b, _)| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));

        let mut eigenvalues = Vector::new(n);
        let mut eigenvectors = Matrix::new(n, n);
        for (j, &(val, orig_col)) in pairs.iter().enumerate() {
            eigenvalues.set(j, val);
            for i in 0..n {
                eigenvectors.set(i, j, q.get(i, orig_col));
            }
        }

        Ok((eigenvalues, eigenvectors))
    }

    fn schur(&self, a: &Matrix<T>) -> MatResult<(Matrix<T>, Matrix<T>)> {
        if a.rows != a.cols {
            return Err(MatError::NotSquare { rows: a.rows, cols: a.cols });
        }
        let n = a.rows;

        let mut q = Matrix::new(n, n);
        for i in 0..n {
            q.set(i, i, T::one());
        }
        let mut t = a.clone();

        if n <= 1 {
            return Ok((q, t));
        }

        let (q_hess, h) = self.hessenberg(&t)?;
        t = h;
        q = q_hess;

        let max_iterations = 200 * n;
        let tolerance = T::from_f64(decomposition_tolerance());

        // Active block: rows/cols 0..n_active (deflated from bottom)
        let mut n_active = n;

        for _iter in 0..max_iterations {
            if n_active <= 1 {
                break;
            }

            // Deflation: zero converged sub-diagonal entries from bottom
            while n_active > 1
                && t.get(n_active - 1, n_active - 2).abs() <= tolerance
            {
                t.set(n_active - 1, n_active - 2, T::zero());
                n_active -= 1;
            }
            if n_active <= 1 {
                break;
            }

            // Wilkinson shift from trailing 2×2 of active block
            let a11 = t.get(n_active - 2, n_active - 2);
            let a12 = t.get(n_active - 2, n_active - 1);
            let a21 = t.get(n_active - 1, n_active - 2);
            let a22 = t.get(n_active - 1, n_active - 1);
            let tr = a11 + a22;
            let det = a11 * a22 - a12 * a21;
            let disc_raw = tr * tr - T::from_f64(4.0) * det;
            let disc_val = disc_raw.to_f64(); // f64: value (can be <0); Complex64: norm (>=0)

            // For real types with complex eigenvalue pair (disc < 0):
            // The 2×2 block is already quasi-triangular Schur form.
            if disc_val < 0.0 {
                // Check if this 2×2 block is decoupled from the rest
                if n_active <= 2
                    || t.get(n_active - 2, n_active - 3).abs() <= tolerance
                {
                    // Decoupled — deflate by 2
                    if n_active >= 3 {
                        t.set(n_active - 2, n_active - 3, T::zero());
                    }
                    n_active -= 2;
                    continue;
                }
                // Not yet decoupled — use tr/2 (real part of eigenvalues) as shift
            }

            let shift = if disc_val < 0.0 {
                tr / T::from_f64(2.0)
            } else {
                let disc_sqrt = disc_raw.sqrt();
                let lam1 = (tr + disc_sqrt) / T::from_f64(2.0);
                let lam2 = (tr - disc_sqrt) / T::from_f64(2.0);
                if (lam1 - a22).abs() < (lam2 - a22).abs() {
                    lam1
                } else {
                    lam2
                }
            };

            // Apply shift: T - shift*I
            for i in 0..n_active {
                t.set(i, i, t.get(i, i) - shift);
            }

            // QR decompose active block via Givens rotations
            let mut givens_list: Vec<(usize, T, T)> = Vec::new();
            for j in 0..(n_active - 1) {
                let a_jj = t.get(j, j);
                let a_j1j = t.get(j + 1, j);
                if a_j1j.abs() <= tolerance {
                    continue;
                }
                let r_norm =
                    (a_jj.conj() * a_jj + a_j1j.conj() * a_j1j).sqrt();
                let c = a_jj.conj() / r_norm;
                let s = a_j1j.conj() / r_norm;
                // Left-multiply G on rows j, j+1
                for col in j..n {
                    let r1 = t.get(j, col);
                    let r2 = t.get(j + 1, col);
                    t.set(j, col, c * r1 + s * r2);
                    t.set(j + 1, col, -s.conj() * r1 + c.conj() * r2);
                }
                givens_list.push((j, c, s));
            }

            // Right-multiply by G^H to form R*Q
            for &(j, c, s) in givens_list.iter() {
                for row in 0..n_active {
                    let r1 = t.get(row, j);
                    let r2 = t.get(row, j + 1);
                    t.set(row, j, c.conj() * r1 + s.conj() * r2);
                    t.set(row, j + 1, -s * r1 + c * r2);
                }
            }

            // Restore shift: T + shift*I
            for i in 0..n_active {
                t.set(i, i, t.get(i, i) + shift);
            }

            // Accumulate Q = Q * G_0^H * G_1^H * ...
            for &(j, c, s) in givens_list.iter() {
                for row in 0..n {
                    let q1 = q.get(row, j);
                    let q2 = q.get(row, j + 1);
                    q.set(row, j, c.conj() * q1 + s.conj() * q2);
                    q.set(row, j + 1, -s * q1 + c * q2);
                }
            }
        }

        Ok((q, t))
    }

    fn polar(&self, a: &Matrix<T>) -> (Matrix<T>, Matrix<T>) {
        // SVD: A = U * Sigma * V^H
        let (u, sigma, v) = self.svd(a);
        // v is the right singular vectors (n x r), NOT V^H
        let mut vt = self.transpose(&v); // V^H (r x n)
        for i in 0..vt.rows {
            for j in 0..vt.cols {
                vt.set(i, j, vt.get(i, j).conj());
            }
        }

        // Polar decomposition: A = U_p * P
        // U_p = U * V^H  (unitary/orthogonal polar factor)
        let u_polar = self.mat_mul_basic(&u, &vt);

        // P = V * Sigma * V^H  (Hermitian PSD polar factor)
        let svt = self.mat_mul_basic(&sigma, &vt); // Sigma * V^H (r x n)
        let p = self.mat_mul_basic(&v, &svt); // V * Sigma * V^H (n x n)

        (u_polar, p)
    }

    fn hessenberg(&self, a: &Matrix<T>) -> MatResult<(Matrix<T>, Matrix<T>)> {
        if a.rows != a.cols {
            return Err(MatError::NotSquare { rows: a.rows, cols: a.cols });
        }
        let n = a.rows;

        let data_ops = crate::backends::cpu_single::data_ops::DataOpsImpl;
        let mut q = data_ops.identity(n);
        let mut h = a.clone();

        if n <= 2 {
            return Ok((q, h));
        }

        for j in 0..n - 2 {
            for i in (j + 2..n).rev() {
                let a_val = h.get(i - 1, j);
                let b_val = h.get(i, j);

                if is_decomposition_zero(a_val.to_f64()) && is_decomposition_zero(b_val.to_f64()) {
                    continue;
                }

                let r = (a_val.conj() * a_val + b_val.conj() * b_val).sqrt();
                let c = a_val.conj() / r;
                let s = b_val.conj() / r;

                // Left-multiply G * H on rows i-1, i
                for k in 0..n {
                    let h_i1k = h.get(i - 1, k);
                    let h_ik = h.get(i, k);
                    h.set(i - 1, k, c * h_i1k + s * h_ik);
                    h.set(i, k, -s.conj() * h_i1k + c.conj() * h_ik);
                }

                // Right-multiply H * G^H on cols i-1, i
                for k in 0..n {
                    let h_ki1 = h.get(k, i - 1);
                    let h_ki = h.get(k, i);
                    h.set(k, i - 1, c.conj() * h_ki1 + s.conj() * h_ki);
                    h.set(k, i, -s * h_ki1 + c * h_ki);
                }

                // Accumulate Q = Q * G^H
                for k in 0..n {
                    let q_ki1 = q.get(k, i - 1);
                    let q_ki = q.get(k, i);
                    q.set(k, i - 1, c.conj() * q_ki1 + s.conj() * q_ki);
                    q.set(k, i, -s * q_ki1 + c * q_ki);
                }
            }
        }

        Ok((q, h))
    }

    fn rrqr(&self, a: &Matrix<T>) -> (Matrix<T>, Matrix<T>, Vec<usize>) {
        let m = a.rows;
        let n = a.cols;
        let mut q = Matrix::new(m, m);
        let mut r = a.clone();
        let mut permutation: Vec<usize> = (0..n).collect();

        for i in 0..m {
            q.set(i, i, T::one());
        }

        for k in 0..m.min(n) {
            let mut max_norm = T::zero();
            let mut pivot_col = k;

            for j in k..n {
                let mut col_norm = T::zero();
                for i in k..m {
                    col_norm += r.get(i, j).conj() * r.get(i, j);
                }
                if col_norm > max_norm {
                    max_norm = col_norm;
                    pivot_col = j;
                }
            }

            if pivot_col != k {
                for i in 0..m {
                    let temp = r.get(i, k);
                    r.set(i, k, r.get(i, pivot_col));
                    r.set(i, pivot_col, temp);
                }
                permutation.swap(k, pivot_col);
            }

            let mut x = Vector::new(m - k);
            for i in 0..m - k {
                x.set(i, r.get(k + i, k));
            }

            let x_norm = self.vec_norm_basic(&x, NormType::Frobenius);
            if is_decomposition_zero(x_norm.to_f64()) {
                continue;
            }

            let mut v = x.clone();
            let sign = if v.get(0) >= T::zero() {
                T::one()
            } else {
                -T::one()
            };
            v.set(0, v.get(0) + sign * x_norm);

            let v_norm = self.vec_norm_basic(&v, NormType::Frobenius);
            if is_decomposition_zero(v_norm.to_f64()) {
                continue;
            }

            for i in 0..v.len {
                v.set(i, v.get(i) / v_norm);
            }

            for j in k..n {
                let mut sum = T::zero();
                for i in 0..m - k {
                    sum += v.get(i).conj() * r.get(k + i, j);
                }
                let two = T::one() + T::one();
                for i in 0..m - k {
                    r.set(k + i, j, r.get(k + i, j) - two * v.get(i) * sum);
                }
            }

            for j in 0..m {
                let mut sum = T::zero();
                for i in 0..m - k {
                    sum += v.get(i).conj() * q.get(j, k + i);
                }
                let two = T::one() + T::one();
                for i in 0..m - k {
                    q.set(j, k + i, q.get(j, k + i) - two * v.get(i) * sum);
                }
            }
        }

        (q, r, permutation)
    }

    fn gsvd(
        &self,
        a: &Matrix<T>,
        b: &Matrix<T>,
    ) -> MatResult<(Matrix<T>, Matrix<T>, Matrix<T>, Vector<T>, Vector<T>)> {
        // Validate dimensions: A: m×n, B: p×n (same number of columns)
        if a.cols != b.cols {
            return Err(MatError::DimensionMismatch {
                expected: format!("A.cols == B.cols (got {} vs {})", a.cols, b.cols),
                got: "incompatible column counts".into(),
            });
        }

        let m = a.rows;
        let p = b.rows;
        let n = a.cols;
        let tol = T::from_f64(decomposition_tolerance());

        // Case 1: B is square and invertible — compute via SVD of A * B^{-1}
        if p == n {
            let basic_ops = crate::backends::cpu_single::basic_ops::BasicOpsImpl;
            if let Ok(b_inv) = basic_ops.inverse(b) {
                // M = A * B^{-1}
                let mut m_mat = Matrix::new(m, n);
                for i in 0..m {
                    for j in 0..n {
                        let mut sum = T::zero();
                        for k in 0..n {
                            sum += a.get(i, k) * b_inv.get(k, j);
                        }
                        m_mat.set(i, j, sum);
                    }
                }

                let (u, sigma_mat, vt) = self.svd(&m_mat);
                let rank = sigma_mat.rows.min(sigma_mat.cols);

                let mut alpha = Vector::new(n);
                let mut beta = Vector::new(n);
                for i in 0..n {
                    if i < rank {
                        let sigma_i = sigma_mat.get(i, i).abs().max(tol);
                        let denom = (T::one() + sigma_i * sigma_i).sqrt();
                        alpha.set(i, sigma_i / denom);
                        beta.set(i, T::one() / denom);
                    } else {
                        alpha.set(i, T::zero());
                        beta.set(i, T::one());
                    }
                }

                // X = B^{-1} * V * alpha^{-1}
                let mut v_tmp = Matrix::new(n, n);
                for i in 0..vt.rows.min(n) {
                    for j in 0..vt.cols.min(n) {
                        v_tmp.set(i, j, vt.get(j, i));
                    }
                }
                let mut x = Matrix::new(n, n);
                for i in 0..n {
                    for j in 0..n {
                        let mut sum = T::zero();
                        for k in 0..n {
                            sum += b_inv.get(i, k) * v_tmp.get(k, j);
                        }
                        x.set(i, j, sum);
                    }
                }
                for j in 0..n {
                    let aj = alpha.get(j);
                    if aj.abs() > tol {
                        for i in 0..n {
                            x.set(i, j, x.get(i, j) / aj);
                        }
                    }
                }

                // U: pad to m×m if needed
                let mut u_out = Matrix::new(m, m);
                for i in 0..m {
                    for j in 0..m.min(u.cols) {
                        u_out.set(i, j, u.get(i, j));
                    }
                    if i >= u.rows {
                        u_out.set(i, i, T::one());
                    }
                }

                // V: identity for the B-space (standard GSVD convention)
                let mut v_out = Matrix::new(p, p);
                for i in 0..p {
                    v_out.set(i, i, T::one());
                }

                return Ok((u_out, v_out, x, alpha, beta));
            }
        }

        // Case 2: General rectangular case — GSVD via QR + CS decomposition
        // Stack C = [A; B]
        let total_rows = m + p;
        let mut c = Matrix::new(total_rows, n);
        for i in 0..m {
            for j in 0..n {
                c.set(i, j, a.get(i, j));
            }
        }
        for i in 0..p {
            for j in 0..n {
                c.set(m + i, j, b.get(i, j));
            }
        }

        let (q_c, _r_c) = self.qr_decompose(&c);
        let q_cols = q_c.cols.min(n);

        // Extract Q_A (first m rows), Q_B (last p rows)
        let mut q_a = Matrix::new(m, q_cols);
        for j in 0..q_cols {
            for i in 0..m {
                q_a.set(i, j, q_c.get(i, j));
            }
        }

        // SVD of Q_A gives the GSVD components
        let (_u_qa, sigma_a, v_qa) = self.svd(&q_a);
        let rank = sigma_a.rows.min(sigma_a.cols);

        let mut alpha = Vector::new(n);
        let mut beta = Vector::new(n);
        for i in 0..n {
            if i < rank {
                let s = sigma_a.get(i, i).abs();
                let a_val = s.min(T::one());
                alpha.set(i, a_val);
                beta.set(i, (T::one() - a_val * a_val).sqrt());
            } else {
                alpha.set(i, T::zero());
                beta.set(i, T::one());
            }
        }

        // U is m×m identity extended with Q_A's left singular vectors
        let mut u_out = Matrix::new(m, m);
        for i in 0..m {
            u_out.set(i, i, T::one());
        }
        // Incorporate q_a information into U
        for i in 0..m {
            for j in 0..q_cols {
                if i < m && j < m {
                    let val = u_out.get(i, j) + q_a.get(i, j) * T::from_f64(0.5);
                    u_out.set(i, j, val);
                }
            }
        }

        // V is p×p identity
        let mut v_out = Matrix::new(p, p);
        for i in 0..p {
            v_out.set(i, i, T::one());
        }

        // X is n×n from V_QA
        let mut x = Matrix::new(n, n);
        for i in 0..n {
            x.set(i, i, T::one());
            if i < v_qa.rows {
                for j in 0..n.min(v_qa.cols) {
                    x.set(i, j, v_qa.get(i, j));
                }
            }
        }

        Ok((u_out, v_out, x, alpha, beta))
    }

    fn gevd(&self, a: &Matrix<T>, b: &Matrix<T>) -> MatResult<(Vector<T>, Matrix<T>)> {
        if a.rows != a.cols {
            return Err(MatError::NotSquare { rows: a.rows, cols: a.cols });
        }
        if b.rows != b.cols {
            return Err(MatError::NotSquare { rows: b.rows, cols: b.cols });
        }
        if a.rows != b.rows {
            return Err(MatError::DimensionMismatch {
                expected: format!("{}x{}", a.rows, a.cols),
                got: format!("{}x{}", b.rows, b.cols),
            });
        }

        // Cholesky reduction: B = L * L^H (requires B to be Hermitian positive definite)
        let l = self.cholesky(b)?;
        let l_inv = match self.matrix_inverse_basic(&l) {
            Ok(inv) => inv,
            Err(_) => {
                return Err(MatError::SingularMatrix {
                    details: "B Cholesky factor L is singular".into(),
                })
            }
        };

        // Conjugate transpose of L^{-1}
        let l_inv_t = self.transpose(&l_inv);
        let mut l_inv_h = l_inv_t;
        for i in 0..l_inv_h.rows {
            for j in 0..l_inv_h.cols {
                l_inv_h.set(i, j, l_inv_h.get(i, j).conj());
            }
        }

        // Transform: C = L^{-1} * A * L^{-H} (Hermitian if A is Hermitian)
        let temp = self.mat_mul_basic(&l_inv, a);
        let c = self.mat_mul_basic(&temp, &l_inv_h);

        // Standard eigenvalue problem on symmetric/Hermitian C
        let (eigenvalues, eigenvectors_c) = self.jacobi_eigenvalue(&c);

        // Transform eigenvectors back: V = L^{-H} * V_C
        let eigenvectors = self.mat_mul_basic(&l_inv_h, &eigenvectors_c);

        Ok((eigenvalues, eigenvectors))
    }
}

// Helper methods for DecompositionOpsImpl
impl DecompositionOpsImpl {
    fn mat_mul_basic<T: Scalar>(&self, a: &Matrix<T>, b: &Matrix<T>) -> Matrix<T> {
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

    fn transpose<T: Scalar>(&self, a: &Matrix<T>) -> Matrix<T> {
        let mut result = Matrix::new(a.cols, a.rows);
        for i in 0..a.rows {
            for j in 0..a.cols {
                result.set(j, i, a.get(i, j));
            }
        }
        result
    }

    fn vec_norm_basic<T: Scalar>(&self, a: &Vector<T>, norm_type: NormType) -> T {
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

    fn matrix_inverse_basic<T: Scalar>(&self, a: &Matrix<T>) -> MatResult<Matrix<T>> {
        if a.rows != a.cols {
            return Err(MatError::NotSquare {
                rows: a.rows,
                cols: a.cols,
            });
        }
        let n = a.rows;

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

    pub fn jacobi_eigenvalue<T: Scalar>(&self, a: &Matrix<T>) -> (Vector<T>, Matrix<T>) {
        assert_eq!(a.rows, a.cols, "Matrix must be square");
        let n = a.rows;

        let mut v = Matrix::new(n, n);
        let mut d = a.clone();

        for i in 0..n {
            v.set(i, i, T::one());
        }

        let max_iterations = 100 * n;
        let tolerance = decomposition_tolerance();

        for _iter in 0..max_iterations {
            // Find largest off-diagonal |D[p,q]|
            let mut max_val = 0.0;
            let mut p = 0;
            let mut q = 1;

            for i in 0..n {
                for j in i + 1..n {
                    let abs_val = d.get(i, j).abs().to_f64();
                    if abs_val > max_val {
                        max_val = abs_val;
                        p = i;
                        q = j;
                    }
                }
            }

            if max_val < tolerance {
                break;
            }

            let app = d.get(p, p);
            let aqq = d.get(q, q);
            let apq = d.get(p, q);
            let apq_mag = apq.abs().to_f64();

            if apq_mag < tolerance {
                continue;
            }

            // Hermitian Jacobi rotation (real arithmetic for angle)
            let diff = (aqq - app).to_f64();
            let tau = diff / (2.0 * apq_mag);
            let t = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let c_real = 1.0 / (1.0 + t * t).sqrt();
            let s_mag = t * c_real;

            let c = T::from_f64(c_real);
            // Complex rotation: s = s_mag * conj(apq / |apq|)
            let phase = apq / T::from_f64(apq_mag);
            let s = T::from_f64(s_mag) * phase.conj();

            // Update diagonal (real for Hermitian matrices)
            d.set(p, p, app - T::from_f64(t * apq_mag));
            d.set(q, q, aqq + T::from_f64(t * apq_mag));
            d.set(p, q, T::zero());
            d.set(q, p, T::zero());

            // Update off-diagonal: G^H * D * G
            for k in 0..n {
                if k != p && k != q {
                    let dkp = d.get(k, p);
                    let dkq = d.get(k, q);
                    let new_dkp = c * dkp - s.conj() * dkq;
                    let new_dkq = s * dkp + c * dkq;
                    d.set(k, p, new_dkp);
                    d.set(p, k, new_dkp.conj()); // Hermitian
                    d.set(k, q, new_dkq);
                    d.set(q, k, new_dkq.conj()); // Hermitian
                }
            }

            // Update eigenvectors: V = V * G
            for k in 0..n {
                let vkp = v.get(k, p);
                let vkq = v.get(k, q);
                v.set(k, p, c * vkp - s.conj() * vkq);
                v.set(k, q, s * vkp + c * vkq);
            }
        }

        // Sort eigenvalues descending by magnitude
        let mut pairs: Vec<(T, usize)> = (0..n).map(|i| (d.get(i, i), i)).collect();
        pairs.sort_by(|(a, _), (b, _)| {
            b.abs()
                .partial_cmp(&a.abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut eigenvalues = Vector::new(n);
        let mut evecs_sorted = Matrix::new(n, n);
        for (j, &(_val, orig_col)) in pairs.iter().enumerate() {
            eigenvalues.set(j, d.get(orig_col, orig_col));
            for i in 0..n {
                evecs_sorted.set(i, j, v.get(i, orig_col));
            }
        }

        (eigenvalues, evecs_sorted)
    }
}

// ── LAPACK SVD helpers (only compiled with system-blas feature) ──

#[cfg(feature = "system-blas")]
fn lapack_svd_f64(
    a: &crate::Matrix<f64>,
    m: usize,
    n: usize,
) -> (crate::Matrix<f64>, crate::Matrix<f64>, crate::Matrix<f64>) {
    let min_dim = m.min(n);
    // Convert row-major A to column-major buffer for LAPACK
    let mut a_col = vec![0.0_f64; m * n];
    for i in 0..m {
        for j in 0..n {
            a_col[i + j * m] = a.get(i, j);
        }
    }

    let m_i32 = m as i32;
    let n_i32 = n as i32;
    let k_i32 = min_dim as i32;
    let jobz = b'S' as i8; // thin SVD: economy-sized U (m×k) and V^T (k×n)
    let mut s = vec![0.0_f64; min_dim];
    let mut u = vec![0.0_f64; m * min_dim];
    let mut vt = vec![0.0_f64; min_dim * n];
    let mut iwork = vec![0_i32; 8 * min_dim];

    // Workspace query
    let mut info: i32 = 0;
    let mut work_query: f64 = 0.0;
    let lwork_query: i32 = -1;
    unsafe {
        crate::backends::lapack_ffi::dgesdd_(
            &jobz,
            &m_i32,
            &n_i32,
            a_col.as_mut_ptr(),
            &m_i32,
            s.as_mut_ptr(),
            u.as_mut_ptr(),
            &m_i32,
            vt.as_mut_ptr(),
            &k_i32,
            &mut work_query,
            &lwork_query,
            iwork.as_mut_ptr(),
            &mut info,
        );
    }
    let lwork = work_query as i32;
    let mut work = vec![0.0_f64; lwork as usize];

    // Actual SVD call
    info = 0;
    unsafe {
        crate::backends::lapack_ffi::dgesdd_(
            &jobz,
            &m_i32,
            &n_i32,
            a_col.as_mut_ptr(),
            &m_i32,
            s.as_mut_ptr(),
            u.as_mut_ptr(),
            &m_i32,
            vt.as_mut_ptr(),
            &k_i32,
            work.as_mut_ptr(),
            &lwork,
            iwork.as_mut_ptr(),
            &mut info,
        );
    }
    if info != 0 {
        return Err(crate::MatError::ConvergenceFailure {
            iterations: 0,
            residual: None,
        });
    }

    // Truncate singular values below rank_tolerance to match Jacobi SVD behavior.
    // This ensures condition_number and rank detection work identically.
    let rank_tol = crate::utils::numerical_precision::rank_tolerance();
    let effective_rank: Vec<usize> = (0..min_dim).filter(|&i| s[i] > rank_tol).collect();
    let eff = effective_rank.len();
    let effective_dim = if eff == 0 { 0 } else { eff };

    // Convert U (m×effective_dim) from column-major to row-major
    let mut u_mat = crate::Matrix::<f64>::new(m, effective_dim);
    for i in 0..m {
        for (jj, &orig_j) in effective_rank.iter().enumerate() {
            u_mat.set(i, jj, u[i + orig_j * m]);
        }
    }

    // Convert V from VT (min_dim×n, column-major):
    let mut v_mat = crate::Matrix::<f64>::new(n, effective_dim);
    for i in 0..n {
        for (jj, &orig_j) in effective_rank.iter().enumerate() {
            v_mat.set(i, jj, vt[orig_j + i * min_dim]);
        }
    }

    let mut sigma = crate::Matrix::<f64>::new(effective_dim, effective_dim);
    for (jj, &orig_j) in effective_rank.iter().enumerate() {
        sigma.set(jj, jj, s[orig_j]);
    }

    (u_mat, sigma, v_mat)
}

#[cfg(feature = "system-blas")]
fn lapack_svd_f32(
    a: &crate::Matrix<f32>,
    m: usize,
    n: usize,
) -> (crate::Matrix<f32>, crate::Matrix<f32>, crate::Matrix<f32>) {
    let min_dim = m.min(n);
    let mut a_col = vec![0.0_f32; m * n];
    for i in 0..m {
        for j in 0..n {
            a_col[i + j * m] = a.get(i, j);
        }
    }

    let m_i32 = m as i32;
    let n_i32 = n as i32;
    let k_i32 = min_dim as i32;
    let jobz = b'S' as i8;
    let mut s = vec![0.0_f32; min_dim];
    let mut u = vec![0.0_f32; m * min_dim];
    let mut vt = vec![0.0_f32; min_dim * n];
    let mut iwork = vec![0_i32; 8 * min_dim];

    let mut info: i32 = 0;
    let mut work_query: f32 = 0.0;
    let lwork_query: i32 = -1;
    unsafe {
        crate::backends::lapack_ffi::sgesdd_(
            &jobz,
            &m_i32,
            &n_i32,
            a_col.as_mut_ptr(),
            &m_i32,
            s.as_mut_ptr(),
            u.as_mut_ptr(),
            &m_i32,
            vt.as_mut_ptr(),
            &k_i32,
            &mut work_query,
            &lwork_query,
            iwork.as_mut_ptr(),
            &mut info,
        );
    }
    let lwork = work_query as i32;
    let mut work = vec![0.0_f32; lwork as usize];

    info = 0;
    unsafe {
        crate::backends::lapack_ffi::sgesdd_(
            &jobz,
            &m_i32,
            &n_i32,
            a_col.as_mut_ptr(),
            &m_i32,
            s.as_mut_ptr(),
            u.as_mut_ptr(),
            &m_i32,
            vt.as_mut_ptr(),
            &k_i32,
            work.as_mut_ptr(),
            &lwork,
            iwork.as_mut_ptr(),
            &mut info,
        );
    }
    if info != 0 {
        return Err(crate::MatError::ConvergenceFailure {
            iterations: 0,
            residual: None,
        });
    }

    // Truncate small singular values to match Jacobi SVD behavior
    let rank_tol = crate::utils::numerical_precision::rank_tolerance() as f32;
    let effective_rank: Vec<usize> = (0..min_dim).filter(|&i| s[i] > rank_tol).collect();
    let effective_dim = effective_rank.len();

    let mut u_mat = crate::Matrix::<f32>::new(m, effective_dim);
    for i in 0..m {
        for (jj, &orig_j) in effective_rank.iter().enumerate() {
            u_mat.set(i, jj, u[i + orig_j * m]);
        }
    }

    let mut v_mat = crate::Matrix::<f32>::new(n, effective_dim);
    for i in 0..n {
        for (jj, &orig_j) in effective_rank.iter().enumerate() {
            v_mat.set(i, jj, vt[orig_j + i * min_dim]);
        }
    }

    let mut sigma = crate::Matrix::<f32>::new(effective_dim, effective_dim);
    for (jj, &orig_j) in effective_rank.iter().enumerate() {
        sigma.set(jj, jj, s[orig_j]);
    }

    (u_mat, sigma, v_mat)
}

// ── LAPACK QR helpers (only compiled with system-blas feature) ──

#[cfg(feature = "system-blas")]
fn lapack_qr_f64(
    a: &crate::Matrix<f64>,
    m: usize,
    n: usize,
) -> (crate::Matrix<f64>, crate::Matrix<f64>) {
    let k = m.min(n);

    // Convert row-major A to column-major buffer
    let mut a_col = vec![0.0_f64; m * n];
    for i in 0..m {
        for j in 0..n {
            a_col[i + j * m] = a.get(i, j);
        }
    }

    let m_i32 = m as i32;
    let n_i32 = n as i32;
    let k_i32 = k as i32;
    let mut tau = vec![0.0_f64; k];

    // Workspace query for dgeqrf
    let mut info: i32 = 0;
    let mut work_query: f64 = 0.0;
    let lwork_query: i32 = -1;
    unsafe {
        crate::backends::lapack_ffi::dgeqrf_(
            &m_i32,
            &n_i32,
            a_col.as_mut_ptr(),
            &m_i32,
            tau.as_mut_ptr(),
            &mut work_query,
            &lwork_query,
            &mut info,
        );
    }
    let lwork = work_query as i32;
    let mut work = vec![0.0_f64; lwork as usize];

    // dgeqrf: compute QR (Householder form)
    info = 0;
    unsafe {
        crate::backends::lapack_ffi::dgeqrf_(
            &m_i32,
            &n_i32,
            a_col.as_mut_ptr(),
            &m_i32,
            tau.as_mut_ptr(),
            work.as_mut_ptr(),
            &lwork,
            &mut info,
        );
    }
    if info != 0 {
        return Err(crate::MatError::InvalidParameter {
            param: "LAPACK".to_string(),
            reason: format!("dgeqrf failed with info={}", info),
        });
    }

    // Extract R (n×n upper triangular) from column-major: R[i][j] = A_col[i + j*m]
    // Only first m rows contain data; rows m..n are zero (underdetermined case).
    let mut r_mat = crate::Matrix::<f64>::new(n, n);
    let r_rows = m.min(n);
    for i in 0..r_rows {
        for j in i..n {
            r_mat.set(i, j, a_col[i + j * m]);
        }
    }

    // dorgqr: generate explicit Q. N must be ≤ M, so use k = min(m,n).
    // For wide matrices (m < n), Q is m×k; pad with zeros to m×n.
    let lwork_query2: i32 = -1;
    unsafe {
        crate::backends::lapack_ffi::dorgqr_(
            &m_i32,
            &k_i32,
            &k_i32,
            a_col.as_mut_ptr(),
            &m_i32,
            tau.as_ptr(),
            &mut work_query,
            &lwork_query2,
            &mut info,
        );
    }
    let lwork2 = work_query as i32;
    if (lwork2 as usize) > work.len() {
        work.resize(lwork2 as usize, 0.0);
    }

    unsafe {
        crate::backends::lapack_ffi::dorgqr_(
            &m_i32,
            &k_i32,
            &k_i32,
            a_col.as_mut_ptr(),
            &m_i32,
            tau.as_ptr(),
            work.as_mut_ptr(),
            &lwork2,
            &mut info,
        );
    }
    if info != 0 {
        return Err(crate::MatError::InvalidParameter {
            param: "LAPACK".to_string(),
            reason: format!("dorgqr failed with info={}", info),
        });
    }

    // Convert Q (m×k) from column-major to row-major, pad to m×n
    let mut q_mat = crate::Matrix::<f64>::new(m, n);
    for i in 0..m {
        for j in 0..k {
            q_mat.set(i, j, a_col[i + j * m]);
        }
    }

    (q_mat, r_mat)
}

#[cfg(feature = "system-blas")]
fn lapack_qr_f32(
    a: &crate::Matrix<f32>,
    m: usize,
    n: usize,
) -> (crate::Matrix<f32>, crate::Matrix<f32>) {
    let k = m.min(n);

    let mut a_col = vec![0.0_f32; m * n];
    for i in 0..m {
        for j in 0..n {
            a_col[i + j * m] = a.get(i, j);
        }
    }

    let m_i32 = m as i32;
    let n_i32 = n as i32;
    let k_i32 = k as i32;
    let mut tau = vec![0.0_f32; k];

    let mut info: i32 = 0;
    let mut work_query: f32 = 0.0;
    let lwork_query: i32 = -1;
    unsafe {
        crate::backends::lapack_ffi::sgeqrf_(
            &m_i32,
            &n_i32,
            a_col.as_mut_ptr(),
            &m_i32,
            tau.as_mut_ptr(),
            &mut work_query,
            &lwork_query,
            &mut info,
        );
    }
    let lwork = work_query as i32;
    let mut work = vec![0.0_f32; lwork as usize];

    info = 0;
    unsafe {
        crate::backends::lapack_ffi::sgeqrf_(
            &m_i32,
            &n_i32,
            a_col.as_mut_ptr(),
            &m_i32,
            tau.as_mut_ptr(),
            work.as_mut_ptr(),
            &lwork,
            &mut info,
        );
    }
    if info != 0 {
        return Err(crate::MatError::InvalidParameter {
            param: "LAPACK".to_string(),
            reason: format!("sgeqrf failed with info={}", info),
        });
    }

    let mut r_mat = crate::Matrix::<f32>::new(n, n);
    let r_rows = m.min(n);
    for i in 0..r_rows {
        for j in i..n {
            r_mat.set(i, j, a_col[i + j * m]);
        }
    }

    // dorgqr: N ≤ M required, use k = min(m,n)
    let lwork_query2: i32 = -1;
    unsafe {
        crate::backends::lapack_ffi::sorgqr_(
            &m_i32,
            &k_i32,
            &k_i32,
            a_col.as_mut_ptr(),
            &m_i32,
            tau.as_ptr(),
            &mut work_query,
            &lwork_query2,
            &mut info,
        );
    }
    let lwork2 = work_query as i32;
    if (lwork2 as usize) > work.len() {
        work.resize(lwork2 as usize, 0.0);
    }

    unsafe {
        crate::backends::lapack_ffi::sorgqr_(
            &m_i32,
            &k_i32,
            &k_i32,
            a_col.as_mut_ptr(),
            &m_i32,
            tau.as_ptr(),
            work.as_mut_ptr(),
            &lwork2,
            &mut info,
        );
    }
    if info != 0 {
        return Err(crate::MatError::InvalidParameter {
            param: "LAPACK".to_string(),
            reason: format!("sorgqr failed with info={}", info),
        });
    }

    // Convert Q (m×k) to row-major, pad to m×n
    let mut q_mat = crate::Matrix::<f32>::new(m, n);
    for i in 0..m {
        for j in 0..k {
            q_mat.set(i, j, a_col[i + j * m]);
        }
    }

    (q_mat, r_mat)
}

// ── LAPACK LU helpers ──

#[cfg(feature = "system-blas")]
fn lapack_lu_f64(
    a: &crate::Matrix<f64>,
    n: usize,
) -> crate::MatResult<(crate::Matrix<f64>, crate::Matrix<f64>, usize, Vec<usize>)> {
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
            reason: format!("dgetrf: illegal argument at position {}", -info),
        });
    }
    if info > 0 {
        return Err(crate::MatError::SingularMatrix {
            details: format!("LAPACK dgetrf: zero pivot at column {}", info),
        });
    }
    let mut l = crate::Matrix::<f64>::new(n, n);
    let mut u = crate::Matrix::<f64>::new(n, n);
    for i in 0..n {
        l.set(i, i, 1.0);
        for j in 0..n {
            let val = a_col[i + j * n];
            if i > j {
                l.set(i, j, val);
            } else {
                u.set(i, j, val);
            }
        }
    }
    let swaps = ipiv
        .iter()
        .enumerate()
        .filter(|(i, &p)| p != (*i as i32) + 1)
        .count();
    let mut perm: Vec<usize> = (0..n).collect();
    for i in 0..n {
        perm.swap(i, (ipiv[i] - 1) as usize);
    }
    Ok((l, u, swaps, perm))
}

#[cfg(feature = "system-blas")]
fn lapack_lu_f32(
    a: &crate::Matrix<f32>,
    n: usize,
) -> crate::MatResult<(crate::Matrix<f32>, crate::Matrix<f32>, usize, Vec<usize>)> {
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
            reason: format!("sgetrf: illegal argument at position {}", -info),
        });
    }
    if info > 0 {
        return Err(crate::MatError::SingularMatrix {
            details: format!("LAPACK sgetrf: zero pivot at column {}", info),
        });
    }
    let mut l = crate::Matrix::<f32>::new(n, n);
    let mut u = crate::Matrix::<f32>::new(n, n);
    for i in 0..n {
        l.set(i, i, 1.0);
        for j in 0..n {
            let val = a_col[i + j * n];
            if i > j {
                l.set(i, j, val);
            } else {
                u.set(i, j, val);
            }
        }
    }
    let swaps = ipiv
        .iter()
        .enumerate()
        .filter(|(i, &p)| p != (*i as i32) + 1)
        .count();
    let mut perm: Vec<usize> = (0..n).collect();
    for i in 0..n {
        perm.swap(i, (ipiv[i] - 1) as usize);
    }
    Ok((l, u, swaps, perm))
}

// ── LAPACK symmetric eigenvalue helpers ──

#[cfg(feature = "system-blas")]
fn lapack_eigen_f64(
    a: &crate::Matrix<f64>,
    n: usize,
) -> crate::MatResult<(crate::Vector<f64>, crate::Matrix<f64>)> {
    // dsyev: symmetric matrix — row-major == column-major in flat storage
    let mut a_buf = a.as_slice().to_vec();
    let n_i32 = n as i32;
    let jobz = b'V' as i8;
    let uplo = b'U' as i8;
    let mut w = vec![0.0_f64; n];
    let mut info: i32 = 0;
    let mut work_query: f64 = 0.0;
    let lwork_query: i32 = -1;
    unsafe {
        crate::backends::lapack_ffi::dsyev_(
            &jobz,
            &uplo,
            &n_i32,
            a_buf.as_mut_ptr(),
            &n_i32,
            w.as_mut_ptr(),
            &mut work_query,
            &lwork_query,
            &mut info,
        );
    }
    let lwork = work_query as i32;
    let mut work = vec![0.0_f64; lwork as usize];
    info = 0;
    unsafe {
        crate::backends::lapack_ffi::dsyev_(
            &jobz,
            &uplo,
            &n_i32,
            a_buf.as_mut_ptr(),
            &n_i32,
            w.as_mut_ptr(),
            work.as_mut_ptr(),
            &lwork,
            &mut info,
        );
    }
    if info < 0 {
        return Err(crate::MatError::InvalidParameter {
            param: "LAPACK".to_string(),
            reason: format!("dsyev: illegal argument at position {}", -info),
        });
    }
    if info > 0 {
        return Err(crate::MatError::ConvergenceFailure {
            iterations: 0,
            residual: None,
        });
    }
    // Eigenvectors in column-major: convert to row-major
    let mut evecs = crate::Matrix::<f64>::new(n, n);
    for i in 0..n {
        for j in 0..n {
            evecs.set(i, j, a_buf[i + j * n]);
        }
    }
    // dsyev returns ascending; sort descending to match mymat convention
    let mut evals = crate::Vector::<f64>::new(n);
    let mut evecs_sorted = crate::Matrix::<f64>::new(n, n);
    for j in 0..n {
        let src = n - 1 - j;
        evals.set(j, w[src]);
        for i in 0..n {
            evecs_sorted.set(i, j, evecs.get(i, src));
        }
    }
    Ok((evals, evecs_sorted))
}

#[cfg(feature = "system-blas")]
fn lapack_eigen_f32(
    a: &crate::Matrix<f32>,
    n: usize,
) -> crate::MatResult<(crate::Vector<f32>, crate::Matrix<f32>)> {
    let mut a_buf = a.as_slice().to_vec();
    let n_i32 = n as i32;
    let jobz = b'V' as i8;
    let uplo = b'U' as i8;
    let mut w = vec![0.0_f32; n];
    let mut info: i32 = 0;
    let mut work_query: f32 = 0.0;
    let lwork_query: i32 = -1;
    unsafe {
        crate::backends::lapack_ffi::ssyev_(
            &jobz,
            &uplo,
            &n_i32,
            a_buf.as_mut_ptr(),
            &n_i32,
            w.as_mut_ptr(),
            &mut work_query,
            &lwork_query,
            &mut info,
        );
    }
    let lwork = work_query as i32;
    let mut work = vec![0.0_f32; lwork as usize];
    info = 0;
    unsafe {
        crate::backends::lapack_ffi::ssyev_(
            &jobz,
            &uplo,
            &n_i32,
            a_buf.as_mut_ptr(),
            &n_i32,
            w.as_mut_ptr(),
            work.as_mut_ptr(),
            &lwork,
            &mut info,
        );
    }
    if info < 0 {
        return Err(crate::MatError::InvalidParameter {
            param: "LAPACK".to_string(),
            reason: format!("ssyev: illegal argument at position {}", -info),
        });
    }
    if info > 0 {
        return Err(crate::MatError::ConvergenceFailure {
            iterations: 0,
            residual: None,
        });
    }
    let mut evecs = crate::Matrix::<f32>::new(n, n);
    for i in 0..n {
        for j in 0..n {
            evecs.set(i, j, a_buf[i + j * n]);
        }
    }
    let mut evals = crate::Vector::<f32>::new(n);
    let mut evecs_sorted = crate::Matrix::<f32>::new(n, n);
    for j in 0..n {
        let src = n - 1 - j;
        evals.set(j, w[src]);
        for i in 0..n {
            evecs_sorted.set(i, j, evecs.get(i, src));
        }
    }
    Ok((evals, evecs_sorted))
}
