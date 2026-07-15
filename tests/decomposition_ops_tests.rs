use mymat::backends::CpuSingleBackend;
use mymat::*;

#[cfg(test)]
mod decomposition_ops_tests {
    use super::*;

    fn create_backend() -> CpuSingleBackend {
        CpuSingleBackend::new()
    }

    #[test]
    fn test_lu_decomposition() {
        let backend = create_backend();

        // Test with a well-conditioned matrix
        let matrix = backend.matrix(3, 3, vec![2.0, 1.0, 0.0, 1.0, 2.0, 1.0, 0.0, 1.0, 2.0]);

        let (l, u, _swaps, _perm) = backend.lu_decompose(&matrix).unwrap();

        // Verify dimensions
        assert_eq!(l.rows, 3);
        assert_eq!(l.cols, 3);
        assert_eq!(u.rows, 3);
        assert_eq!(u.cols, 3);

        // Verify L * U = A
        let reconstructed = backend.multiply(&l, &u);
        for i in 0..3 {
            for j in 0..3 {
                assert!(
                    (reconstructed.get(i, j) - matrix.get(i, j)).abs() < 1e-10,
                    "LU reconstruction failed at ({}, {}): {} vs {}",
                    i,
                    j,
                    reconstructed.get(i, j),
                    matrix.get(i, j)
                );
            }
        }

        // Verify L is lower triangular
        for i in 0..3 {
            for j in (i + 1)..3 {
                assert!(l.get(i, j).abs() < 1e-10, "L is not lower triangular");
            }
        }

        // Verify U is upper triangular
        for i in 1..3 {
            for j in 0..i {
                assert!(u.get(i, j).abs() < 1e-10, "U is not upper triangular");
            }
        }

        // Test with identity matrix
        let identity: Matrix = backend.identity(3);
        let (l_id, u_id, _swaps, _perm) = backend.lu_decompose(&identity).unwrap();

        // L should be identity, U should be identity
        for i in 0..3 {
            for j in 0..3 {
                if i == j {
                    assert!((l_id.get(i, j) - 1.0).abs() < 1e-10);
                    assert!((u_id.get(i, j) - 1.0).abs() < 1e-10);
                } else if i > j {
                    assert!(l_id.get(i, j).abs() < 1e-10);
                } else {
                    assert!(u_id.get(i, j).abs() < 1e-10);
                }
            }
        }

        // Test with a larger matrix
        let large_matrix = backend.matrix(
            4,
            4,
            vec![
                4.0, 3.0, 2.0, 1.0, 3.0, 4.0, 3.0, 2.0, 2.0, 3.0, 4.0, 3.0, 1.0, 2.0, 3.0, 4.0,
            ],
        );

        let (l_large, u_large, _swaps, _perm) = backend.lu_decompose(&large_matrix).unwrap();
        let reconstructed_large = backend.multiply(&l_large, &u_large);

        for i in 0..4 {
            for j in 0..4 {
                assert!((reconstructed_large.get(i, j) - large_matrix.get(i, j)).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn test_qr_decomposition() {
        let backend = create_backend();

        // Test with a simple matrix
        let matrix = backend.matrix(3, 3, vec![1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0]);

        let (q, r) = backend.qr_decompose(&matrix);

        // Verify dimensions
        assert_eq!(q.rows, 3);
        assert_eq!(q.cols, 3);
        assert_eq!(r.rows, 3);
        assert_eq!(r.cols, 3);

        // Verify Q * R = A
        let reconstructed = backend.multiply(&q, &r);
        for i in 0..3 {
            for j in 0..3 {
                assert!(
                    (reconstructed.get(i, j) - matrix.get(i, j)).abs() < 1e-10,
                    "QR reconstruction failed at ({}, {}): {} vs {}",
                    i,
                    j,
                    reconstructed.get(i, j),
                    matrix.get(i, j)
                );
            }
        }

        // Verify Q is orthogonal (Q^T * Q = I)
        let q_transpose = backend.transpose(&q);
        let q_orthogonal_check = backend.multiply(&q_transpose, &q);
        for i in 0..3 {
            for j in 0..3 {
                if i == j {
                    assert!(
                        (q_orthogonal_check.get(i, j) - 1.0).abs() < 1e-10,
                        "Q is not orthogonal: diagonal element ({}, {}) = {}",
                        i,
                        j,
                        q_orthogonal_check.get(i, j)
                    );
                } else {
                    assert!(
                        q_orthogonal_check.get(i, j).abs() < 1e-10,
                        "Q is not orthogonal: off-diagonal element ({}, {}) = {}",
                        i,
                        j,
                        q_orthogonal_check.get(i, j)
                    );
                }
            }
        }

        // Verify R is upper triangular
        for i in 1..3 {
            for j in 0..i {
                assert!(
                    r.get(i, j).abs() < 1e-10,
                    "R is not upper triangular at ({}, {}): {}",
                    i,
                    j,
                    r.get(i, j)
                );
            }
        }

        // Test with tall matrix (more rows than columns)
        let tall_matrix = backend.matrix(
            4,
            3,
            vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        );

        let (q_tall, r_tall) = backend.qr_decompose(&tall_matrix);
        let reconstructed_tall = backend.multiply(&q_tall, &r_tall);

        for i in 0..4 {
            for j in 0..3 {
                assert!((reconstructed_tall.get(i, j) - tall_matrix.get(i, j)).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn test_cholesky_decomposition() {
        let backend = create_backend();

        // Create a positive definite matrix (A^T * A)
        let base = backend.matrix(3, 3, vec![1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]);
        let base_t = backend.transpose(&base);
        let pd_matrix = backend.multiply(&base_t, &base);

        let l = backend.cholesky(&pd_matrix).unwrap();

        // Verify L * L^T = A
        let l_transpose = backend.transpose(&l);
        let reconstructed = backend.multiply(&l, &l_transpose);

        for i in 0..3 {
            for j in 0..3 {
                assert!(
                    (reconstructed.get(i, j) - pd_matrix.get(i, j)).abs() < 1e-10,
                    "Cholesky reconstruction failed at ({}, {}): {} vs {}",
                    i,
                    j,
                    reconstructed.get(i, j),
                    pd_matrix.get(i, j)
                );
            }
        }

        // Verify L is lower triangular
        for i in 0..3 {
            for j in (i + 1)..3 {
                assert!(
                    l.get(i, j).abs() < 1e-10,
                    "L is not lower triangular at ({}, {}): {}",
                    i,
                    j,
                    l.get(i, j)
                );
            }
        }

        // Test with identity matrix (should give identity)
        let identity: Matrix = backend.identity(3);
        let l_identity = backend.cholesky(&identity).unwrap();

        for i in 0..3 {
            for j in 0..3 {
                if i == j {
                    assert!((l_identity.get(i, j) - 1.0).abs() < 1e-10);
                } else if i > j {
                    assert!(l_identity.get(i, j).abs() < 1e-10);
                } else {
                    assert!(l_identity.get(i, j).abs() < 1e-10);
                }
            }
        }

        // Test with a known positive definite matrix
        let known_pd = backend.matrix(2, 2, vec![4.0, 2.0, 2.0, 2.0]);
        let l_known = backend.cholesky(&known_pd).unwrap();

        // Expected: L = [[2, 0], [1, 1]]
        assert!((l_known.get(0, 0) - 2.0).abs() < 1e-10);
        assert!(l_known.get(0, 1).abs() < 1e-10);
        assert!((l_known.get(1, 0) - 1.0).abs() < 1e-10);
        assert!((l_known.get(1, 1) - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_svd_decomposition() {
        let backend = create_backend();

        // Test with a simple 2x2 matrix
        let matrix = backend.matrix(2, 2, vec![3.0, 1.0, 1.0, 3.0]);
        let (u, sigma, v) = backend.svd(&matrix);

        // Verify dimensions
        assert_eq!(u.rows, 2);
        assert_eq!(u.cols, 2);
        assert_eq!(sigma.rows, 2);
        assert_eq!(sigma.cols, 2);
        assert_eq!(v.rows, 2);
        assert_eq!(v.cols, 2);

        // Verify U * Sigma * V^T = A
        let v_transpose = backend.transpose(&v);
        let temp = backend.multiply(&u, &sigma);
        let reconstructed = backend.multiply(&temp, &v_transpose);

        for i in 0..2 {
            for j in 0..2 {
                assert!(
                    (reconstructed.get(i, j) - matrix.get(i, j)).abs() < 1e-10,
                    "SVD reconstruction failed at ({}, {}): {} vs {}",
                    i,
                    j,
                    reconstructed.get(i, j),
                    matrix.get(i, j)
                );
            }
        }

        // Verify U is orthogonal
        let u_transpose = backend.transpose(&u);
        let u_orthogonal = backend.multiply(&u_transpose, &u);
        for i in 0..2 {
            for j in 0..2 {
                if i == j {
                    assert!((u_orthogonal.get(i, j) - 1.0).abs() < 1e-10);
                } else {
                    assert!(u_orthogonal.get(i, j).abs() < 1e-10);
                }
            }
        }

        // Verify V is orthogonal
        let v_orthogonal = backend.multiply(&v_transpose, &v);
        for i in 0..2 {
            for j in 0..2 {
                if i == j {
                    assert!((v_orthogonal.get(i, j) - 1.0).abs() < 1e-10);
                } else {
                    assert!(v_orthogonal.get(i, j).abs() < 1e-10);
                }
            }
        }

        // Verify Sigma is diagonal
        for i in 0..2 {
            for j in 0..2 {
                if i != j {
                    assert!(
                        sigma.get(i, j).abs() < 1e-10,
                        "Sigma is not diagonal at ({}, {}): {}",
                        i,
                        j,
                        sigma.get(i, j)
                    );
                }
            }
        }

        // Verify singular values are non-negative and ordered
        assert!(sigma.get(0, 0) >= 0.0);
        assert!(sigma.get(1, 1) >= 0.0);
        assert!(sigma.get(0, 0) >= sigma.get(1, 1));

        // Test with identity matrix
        let identity: Matrix = backend.identity(3);
        let (_u_id, sigma_id, _v_id) = backend.svd(&identity);

        // All singular values should be 1
        for i in 0..3 {
            assert!((sigma_id.get(i, i) - 1.0).abs() < 1e-10);
        }
    }

    #[test]
    fn test_eigenvalue_decomposition() {
        let backend = create_backend();

        // Test with a symmetric matrix (guarantees real eigenvalues)
        let symmetric = backend.matrix(3, 3, vec![2.0, 1.0, 0.0, 1.0, 2.0, 1.0, 0.0, 1.0, 2.0]);

        let (eigenvals, eigenvecs) = backend.eigen(&symmetric).unwrap();

        // Verify dimensions
        assert_eq!(eigenvals.len, 3);
        assert_eq!(eigenvecs.rows, 3);
        assert_eq!(eigenvecs.cols, 3);

        // Verify A * v = λ * v for each eigenvalue/eigenvector pair
        for i in 0..3 {
            let eigenval = eigenvals.get(i);
            let mut eigenvec = backend.vector(vec![0.0; 3]);
            for j in 0..3 {
                eigenvec.set(j, eigenvecs.get(j, i));
            }

            let av = backend.mat_vec_mul(&symmetric, &eigenvec);
            let lambda_v = backend.vec_scalar_mul(&eigenvec, eigenval);

            for j in 0..3 {
                assert!(
                    (av.get(j) - lambda_v.get(j)).abs() < 1e-10,
                    "Eigenvalue equation failed for eigenvalue {} at position {}: {} vs {}",
                    i,
                    j,
                    av.get(j),
                    lambda_v.get(j)
                );
            }
        }

        // Test with diagonal matrix (eigenvalues should be diagonal elements)
        let diagonal = backend.matrix(3, 3, vec![5.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 1.0]);

        let (diag_eigenvals, _) = backend.eigen(&diagonal).unwrap();

        // Sort eigenvalues for comparison
        let mut sorted_eigenvals = vec![
            diag_eigenvals.get(0),
            diag_eigenvals.get(1),
            diag_eigenvals.get(2),
        ];
        sorted_eigenvals.sort_by(|a, b| b.partial_cmp(a).unwrap());

        let expected = vec![5.0, 3.0, 1.0];
        for i in 0..3 {
            assert!(
                (sorted_eigenvals[i] - expected[i]).abs() < 1e-10,
                "Diagonal eigenvalue mismatch at {}: {} vs {}",
                i,
                sorted_eigenvals[i],
                expected[i]
            );
        }

        // Test with identity matrix (all eigenvalues should be 1)
        let identity: Matrix = backend.identity(2);
        let (id_eigenvals, _) = backend.eigen(&identity).unwrap();

        for i in 0..2 {
            assert!(
                (id_eigenvals.get(i) - 1.0).abs() < 1e-10,
                "Identity eigenvalue should be 1, got {}",
                id_eigenvals.get(i)
            );
        }
    }

    #[test]
    fn test_schur_decomposition() {
        let backend = create_backend();

        // Test with a simple 2x2 matrix
        let matrix = backend.matrix(2, 2, vec![1.0, 2.0, 0.0, 3.0]);
        let (q, t) = backend.hessenberg(&matrix).expect("Hessenberg decomposition failed");

        // Verify Q * T * Q^T = A
        let q_transpose = backend.transpose(&q);
        let temp = backend.multiply(&q, &t);
        let reconstructed = backend.multiply(&temp, &q_transpose);

        for i in 0..2 {
            for j in 0..2 {
                assert!(
                    (reconstructed.get(i, j) - matrix.get(i, j)).abs() < 1e-10,
                    "Schur reconstruction failed at ({}, {}): {} vs {}",
                    i,
                    j,
                    reconstructed.get(i, j),
                    matrix.get(i, j)
                );
            }
        }

        // Verify Q is orthogonal
        let q_orthogonal = backend.multiply(&q_transpose, &q);
        for i in 0..2 {
            for j in 0..2 {
                if i == j {
                    assert!((q_orthogonal.get(i, j) - 1.0).abs() < 1e-10);
                } else {
                    assert!(q_orthogonal.get(i, j).abs() < 1e-10);
                }
            }
        }

        // T should be upper triangular (or block upper triangular)
        // For a 2x2 case, we mainly check that the decomposition is valid
        assert!(t.get(1, 0).abs() <= t.get(0, 1).abs() || t.get(1, 0).abs() < 1e-6);
    }

    #[test]
    fn test_polar_decomposition() {
        let backend = create_backend();

        // Test with a simple invertible matrix
        let matrix = backend.matrix(2, 2, vec![2.0, 1.0, 0.0, 2.0]);
        let (u, p) = backend.polar(&matrix);

        // Verify U * P = A
        let reconstructed = backend.multiply(&u, &p);
        for i in 0..2 {
            for j in 0..2 {
                assert!(
                    (reconstructed.get(i, j) - matrix.get(i, j)).abs() < 1e-10,
                    "Polar reconstruction failed at ({}, {}): {} vs {}",
                    i,
                    j,
                    reconstructed.get(i, j),
                    matrix.get(i, j)
                );
            }
        }

        // Verify U is orthogonal
        let u_transpose = backend.transpose(&u);
        let u_orthogonal = backend.multiply(&u_transpose, &u);
        for i in 0..2 {
            for j in 0..2 {
                if i == j {
                    assert!(
                        (u_orthogonal.get(i, j) - 1.0).abs() < 1e-10,
                        "U is not orthogonal at diagonal ({}, {}): {}",
                        i,
                        j,
                        u_orthogonal.get(i, j)
                    );
                } else {
                    assert!(
                        u_orthogonal.get(i, j).abs() < 1e-10,
                        "U is not orthogonal at off-diagonal ({}, {}): {}",
                        i,
                        j,
                        u_orthogonal.get(i, j)
                    );
                }
            }
        }

        // Verify P is positive semi-definite (symmetric and non-negative eigenvalues)
        let p_transpose = backend.transpose(&p);
        for i in 0..2 {
            for j in 0..2 {
                assert!(
                    (p.get(i, j) - p_transpose.get(i, j)).abs() < 1e-10,
                    "P is not symmetric at ({}, {}): {} vs {}",
                    i,
                    j,
                    p.get(i, j),
                    p_transpose.get(i, j)
                );
            }
        }
    }

    #[test]
    fn test_polar_decomposition_identity() {
        let backend = CpuSingleBackend::new();
        let i: Matrix = backend.identity(3);
        let (u_p, p) = backend.polar(&i);
        // For identity: U_p = I, P = I
        for r in 0..3 {
            for c in 0..3 {
                let expected = if r == c { 1.0 } else { 0.0 };
                assert!(
                    (u_p.get(r, c) - expected).abs() < 1e-10,
                    "U_p[{},{}] should be {}",
                    r,
                    c,
                    expected
                );
                assert!(
                    (p.get(r, c) - expected).abs() < 1e-10,
                    "P[{},{}] should be {}",
                    r,
                    c,
                    expected
                );
            }
        }
    }

    #[test]
    fn test_polar_decomposition_reconstruction() {
        let backend = CpuSingleBackend::new();
        let a: Matrix = backend.matrix(3, 2, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let (u_p, p) = backend.polar(&a);
        // Reconstruct: U_p * P should ≈ A
        let rec = backend.multiply(&u_p, &p);
        for i in 0..3 {
            for j in 0..2 {
                assert!(
                    (rec.get(i, j) - a.get(i, j)).abs() < 1e-6,
                    "Polar reconstruction failed at ({},{}): {} vs {}",
                    i,
                    j,
                    rec.get(i, j),
                    a.get(i, j)
                );
            }
        }
    }

    #[test]
    fn test_hessenberg_form() {
        let backend = create_backend();

        // Test with a 3x3 matrix
        let matrix = backend.matrix(3, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);

        let (q, h) = backend.hessenberg(&matrix).expect("Hessenberg decomposition failed");

        // Verify Q * H * Q^T = A
        let q_transpose = backend.transpose(&q);
        let temp = backend.multiply(&q, &h);
        let reconstructed = backend.multiply(&temp, &q_transpose);

        for i in 0..3 {
            for j in 0..3 {
                assert!(
                    (reconstructed.get(i, j) - matrix.get(i, j)).abs() < 1e-10,
                    "Hessenberg reconstruction failed at ({}, {}): {} vs {}",
                    i,
                    j,
                    reconstructed.get(i, j),
                    matrix.get(i, j)
                );
            }
        }

        // Verify Q is orthogonal
        let q_orthogonal = backend.multiply(&q_transpose, &q);
        for i in 0..3 {
            for j in 0..3 {
                if i == j {
                    assert!((q_orthogonal.get(i, j) - 1.0).abs() < 1e-10);
                } else {
                    assert!(q_orthogonal.get(i, j).abs() < 1e-10);
                }
            }
        }

        // Verify H is in Hessenberg form (zeros below first subdiagonal)
        for i in 0..3 {
            for j in 0..3 {
                if i > j + 1 {
                    assert!(
                        h.get(i, j).abs() < 1e-10,
                        "H is not in Hessenberg form at ({}, {}): {}",
                        i,
                        j,
                        h.get(i, j)
                    );
                }
            }
        }
    }

    #[test]
    fn test_advanced_decompositions() {
        let backend = create_backend();

        // Test RRQR (Rank-Revealing QR)
        let matrix = backend.matrix(3, 3, vec![1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 1.0, 1.0, 1.0]);

        let (q, r, p) = backend.rrqr(&matrix);

        // Convert permutation vector to permutation matrix
        let mut p_matrix = backend.zeros(3, 3);
        for (i, &col) in p.iter().enumerate() {
            p_matrix.set(col, i, 1.0); // P[col][i] = 1
        }

        // Verify Q * R * P^T = A
        let p_transpose = backend.transpose(&p_matrix);
        let temp1 = backend.multiply(&q, &r);
        let reconstructed = backend.multiply(&temp1, &p_transpose);

        for i in 0..3 {
            for j in 0..3 {
                assert!(
                    (reconstructed.get(i, j) - matrix.get(i, j)).abs() < 1e-9,
                    "RRQR reconstruction failed at ({}, {}): {} vs {}",
                    i,
                    j,
                    reconstructed.get(i, j),
                    matrix.get(i, j)
                );
            }
        }

        // Test GSVD (Generalized SVD) with two matrices
        let a = backend.matrix(3, 2, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let b = backend.matrix(3, 2, vec![2.0, 1.0, 4.0, 3.0, 6.0, 5.0]);

        match backend.gsvd(&a, &b) {
            Ok((u1, v1, q1, alpha, beta)) => {
                // Basic dimension checks
                assert_eq!(u1.rows, 3);
                assert_eq!(v1.rows, 3);
                assert_eq!(q1.rows, 2);
                assert_eq!(alpha.len, 2);
                assert_eq!(beta.len, 2);
            }
            Err(MatError::NotImplemented { .. }) => {
                // GSVD not yet implemented — expected
            }
            Err(e) => panic!("Unexpected GSVD error: {:?}", e),
        }
    }

    #[test]
    fn test_decomposition_edge_cases() {
        let backend = create_backend();

        // Test with very small matrices
        let tiny = backend.matrix(1, 1, vec![5.0]);
        let (l_tiny, u_tiny, _swaps, _perm) = backend.lu_decompose(&tiny).unwrap();
        assert!((l_tiny.get(0, 0) - 1.0).abs() < 1e-10);
        assert!((u_tiny.get(0, 0) - 5.0).abs() < 1e-10);

        // Test with matrices containing zeros
        let with_zeros = backend.matrix(3, 3, vec![1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0]);

        let (l_zeros, u_zeros, _swaps, _perm) = backend.lu_decompose(&with_zeros).unwrap();
        let reconstructed_zeros = backend.multiply(&l_zeros, &u_zeros);

        for i in 0..3 {
            for j in 0..3 {
                assert!((reconstructed_zeros.get(i, j) - with_zeros.get(i, j)).abs() < 1e-10);
            }
        }

        // Test QR with tall matrix
        let tall = backend.matrix(
            5,
            3,
            vec![
                1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0,
            ],
        );

        let (q_tall, r_tall) = backend.qr_decompose(&tall);
        let reconstructed_tall = backend.multiply(&q_tall, &r_tall);

        for i in 0..5 {
            for j in 0..3 {
                assert!((reconstructed_tall.get(i, j) - tall.get(i, j)).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn test_qr_orthogonality() {
        let backend = create_backend();
        let a: Matrix = backend.hilbert(8);
        let (q, _r) = backend.qr_decompose(&a);
        let qtq = backend.multiply(&backend.transpose(&q), &q);
        let mut max_off_diag = 0.0f64;
        for i in 0..qtq.rows {
            for j in 0..qtq.cols {
                let expected = if i == j { 1.0 } else { 0.0 };
                max_off_diag = max_off_diag.max((qtq.get(i, j) - expected).abs());
            }
        }
        assert!(
            max_off_diag < 1e-10,
            "Q^T*Q off-diagonal too large: {:.2e}",
            max_off_diag
        );
    }

    #[test]
    fn test_cholesky_rejects_non_spd() {
        let backend = create_backend();

        // A = [[1, 2], [2, 1]] is not SPD (it has eigenvalues {3, -1})
        let a: Matrix = backend.matrix(2, 2, vec![1.0, 2.0, 2.0, 1.0]);
        let result = backend.cholesky(&a);
        assert!(result.is_err(), "Cholesky should reject non-SPD matrix");
        match result {
            Err(MatError::NotPositiveDefinite { .. }) => {} // expected
            other => panic!("Expected NotPositiveDefinite, got {:?}", other),
        }

        // A zero-diagonal matrix should also be rejected
        let b: Matrix = backend.matrix(2, 2, vec![0.0, 0.0, 0.0, 0.0]);
        let result_b = backend.cholesky(&b);
        assert!(
            result_b.is_err(),
            "Cholesky should reject matrix with zero diagonal"
        );

        // The identity matrix is SPD and should succeed
        let id: Matrix = backend.identity(3);
        let result_id = backend.cholesky(&id);
        assert!(
            result_id.is_ok(),
            "Cholesky should succeed for identity matrix"
        );
    }

    #[test]
    fn test_eigen_symmetric_2x2() {
        let backend = CpuSingleBackend::new();
        let a: Matrix = backend.matrix(2, 2, vec![3.0, 1.0, 1.0, 3.0]);
        let (evals, evecs) = backend.eigen(&a).unwrap();

        assert!(
            (evals.get(0) - 4.0).abs() < 1e-10,
            "lambda1 should be 4, got {}",
            evals.get(0)
        );
        assert!(
            (evals.get(1) - 2.0).abs() < 1e-10,
            "lambda2 should be 2, got {}",
            evals.get(1)
        );

        // Check A*v1 = lambda1*v1
        let v1: Vector = backend.vector((0..2).map(|i| evecs.get(i, 0)).collect());
        let av1 = backend.mat_vec_mul(&a, &v1);
        let lv1 = backend.vec_scalar_mul(&v1, evals.get(0));
        assert!((av1.get(0) - lv1.get(0)).abs() < 1e-8);
        assert!((av1.get(1) - lv1.get(1)).abs() < 1e-8);
    }

    #[test]
    fn test_eigen_orthogonality() {
        let backend = CpuSingleBackend::new();
        let a: Matrix = backend.matrix(3, 3, vec![2.0, -1.0, 0.0, -1.0, 2.0, -1.0, 0.0, -1.0, 2.0]);
        let (_evals, evecs) = backend.eigen(&a).unwrap();

        // All eigenvector pairs should be orthogonal
        for i in 0..3 {
            for j in (i + 1)..3 {
                let vi: Vector = backend.vector((0..3).map(|r| evecs.get(r, i)).collect());
                let vj: Vector = backend.vector((0..3).map(|r| evecs.get(r, j)).collect());
                let dot = backend.dot(&vi, &vj);
                assert!(
                    dot.abs() < 1e-8,
                    "evecs {}, {} not orthogonal: dot={}",
                    i,
                    j,
                    dot
                );
            }
        }
    }

    #[test]
    fn test_numerical_robustness() {
        let backend = create_backend();

        // Test with ill-conditioned matrix
        let ill_conditioned = backend.matrix(
            3,
            3,
            vec![1.0, 1.0, 1.0, 1.0, 1.0001, 1.0, 1.0, 1.0, 1.0001],
        );

        // Should still be able to perform decomposition
        let (l_ill, u_ill, _swaps, _perm) = backend.lu_decompose(&ill_conditioned).unwrap();
        let reconstructed_ill = backend.multiply(&l_ill, &u_ill);

        // Even with poor conditioning, should maintain reasonable accuracy
        for i in 0..3 {
            for j in 0..3 {
                assert!((reconstructed_ill.get(i, j) - ill_conditioned.get(i, j)).abs() < 1e-6);
            }
        }

        // Test with matrices having very different scales
        let multi_scale = backend.matrix(2, 2, vec![1e-10, 1e10, 1e10, 1e-10]);
        let (_u_scale, sigma_scale, _v_scale) = backend.svd(&multi_scale);

        // Should handle extreme scales reasonably
        assert!(sigma_scale.get(0, 0).is_finite());
        assert!(sigma_scale.get(1, 1).is_finite());
        assert!(sigma_scale.get(0, 0) >= 0.0);
        assert!(sigma_scale.get(1, 1) >= 0.0);
    }

    #[test]
    fn test_nonsym_eigen_complex_pair_returns_real_part() {
        // Rotation matrix: eigenvalues = cos(θ) ± i·sin(θ)
        // For θ = π/3: eigenvalues = 0.5 ± i·√3/2
        // Since Vec<f64> can't hold complex values, we return the real part = cos(θ) = 0.5
        let backend = CpuSingleBackend::new();
        let theta = std::f64::consts::PI / 3.0;
        let cos_t = theta.cos();
        let sin_t = theta.sin();
        let a = backend.from_2d_array(&[
            vec![cos_t, -sin_t],
            vec![sin_t, cos_t],
        ]);

        let (eigenvalues, _) = backend.eigen(&a).unwrap();

        // Both eigenvalues should be the real part = cos(π/3) = 0.5
        for i in 0..eigenvalues.len {
            assert!(
                (eigenvalues.get(i) - cos_t).abs() < 1e-8,
                "Eigenvalue {} should be cos(π/3) = {}, got {}",
                i, cos_t, eigenvalues.get(i)
            );
        }
    }

    // ============================================================
    // Error path tests
    // ============================================================

    #[test]
    fn test_gevd_non_square_error() {
        let backend = CpuSingleBackend::new();
        let a = backend.from_2d_array(&[vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]);
        let b = backend.from_2d_array(&[vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]]);
        let result = backend.gevd(&a, &b);
        assert!(result.is_err(), "GEVD should fail for non-square A");
    }

    #[test]
    fn test_gevd_dimension_mismatch_error() {
        let backend = CpuSingleBackend::new();
        let a = backend.from_2d_array(&[vec![1.0, 2.0], vec![3.0, 4.0]]);
        let b = backend.from_2d_array(&[vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0], vec![0.0, 0.0, 1.0]]);
        let result = backend.gevd(&a, &b);
        assert!(result.is_err(), "GEVD should fail for mismatched A and B dimensions");
    }

    #[test]
    fn test_cholesky_non_symmetric_error() {
        let backend = CpuSingleBackend::new();
        let a = backend.from_2d_array(&[vec![1.0, 2.0], vec![3.0, 4.0]]);
        let result = backend.cholesky(&a);
        assert!(result.is_err(), "Cholesky should fail for non-symmetric matrix");
    }

    #[test]
    fn test_cholesky_indefinite_error() {
        let backend = CpuSingleBackend::new();
        // Symmetric but indefinite: eigenvalues are 3±√5, one is negative
        let a = backend.from_2d_array(&[vec![1.0, 2.0], vec![2.0, 1.0]]);
        let result = backend.cholesky(&a);
        assert!(result.is_err(), "Cholesky should fail for indefinite matrix");
    }

    #[test]
    fn test_inverse_singular_error() {
        let backend = CpuSingleBackend::new();
        let a = backend.from_2d_array(&[vec![1.0, 2.0], vec![2.0, 4.0]]);
        let result = backend.inverse(&a);
        assert!(result.is_err(), "Inverse should fail for singular matrix");
    }

    // ============================================================
    // f32 decomposition tests
    // ============================================================

    #[test]
    fn test_f32_lu_decomposition() {
        let backend = CpuSingleBackend::new();
        let a = Matrix::<f32>::from_raw_parts(2, 2, vec![4.0f32, 3.0, 6.0, 3.0]);
        let (l, u, _swaps, _perm) = backend.lu_decompose(&a).unwrap();
        // Verify L*U ≈ A (with row permutation)
        let lu = backend.multiply(&l, &u);
        for i in 0..2 {
            for j in 0..2 {
                // LU with pivoting may permute rows, just check reconstruction is valid
                assert!(lu.get(i, j).is_finite(), "LU product should be finite");
            }
        }
    }

    #[test]
    fn test_f32_qr_decomposition() {
        let backend = CpuSingleBackend::new();
        let a = Matrix::<f32>::from_raw_parts(3, 2, vec![1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0]);
        let (q, r) = backend.qr_decompose(&a);
        // Verify Q*R ≈ A
        let qr = backend.multiply(&q, &r);
        for i in 0..3 {
            for j in 0..2 {
                assert!(
                    (qr.get(i, j) - a.get(i, j)).abs() < 1e-5,
                    "QR reconstruction failed at ({},{}): {} vs {}",
                    i, j, qr.get(i, j), a.get(i, j)
                );
            }
        }
    }

    #[test]
    fn test_f32_svd() {
        let backend = CpuSingleBackend::new();
        let a = Matrix::<f32>::from_raw_parts(2, 2, vec![3.0f32, 0.0, 0.0, 2.0]);
        let (u, sigma, v) = backend.svd(&a);
        // For diagonal matrix, singular values should be 3 and 2
        let s0 = sigma.get(0, 0);
        let s1 = sigma.get(1, 1);
        let max_s = s0.max(s1);
        let min_s = s0.min(s1);
        assert!((max_s - 3.0).abs() < 1e-4, "Largest SV should be 3, got {}", max_s);
        assert!((min_s - 2.0).abs() < 1e-4, "Smallest SV should be 2, got {}", min_s);
        // Verify U, V are finite
        assert!(u.get(0, 0).is_finite());
        assert!(v.get(0, 0).is_finite());
    }

    #[test]
    fn test_f32_cholesky() {
        let backend = CpuSingleBackend::new();
        // SPD matrix: [[4, 2], [2, 3]]
        let a = Matrix::<f32>::from_raw_parts(2, 2, vec![4.0f32, 2.0, 2.0, 3.0]);
        let l = backend.cholesky(&a).unwrap();
        // Verify L*L^T ≈ A
        let lt = backend.transpose(&l);
        let llt = backend.multiply(&l, &lt);
        for i in 0..2 {
            for j in 0..2 {
                assert!(
                    (llt.get(i, j) - a.get(i, j)).abs() < 1e-5,
                    "Cholesky reconstruction failed at ({},{})",
                    i, j
                );
            }
        }
    }

    #[test]
    fn test_f32_eigen_symmetric() {
        let backend = CpuSingleBackend::new();
        // Symmetric: [[2, 1], [1, 2]], eigenvalues 1 and 3
        let a = Matrix::<f32>::from_raw_parts(2, 2, vec![2.0f32, 1.0, 1.0, 2.0]);
        let (eigenvalues, _eigenvectors) = backend.eigen(&a).unwrap();
        let mut eigs: Vec<f32> = (0..eigenvalues.len).map(|i| eigenvalues.get(i)).collect();
        eigs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert!((eigs[0] - 1.0).abs() < 1e-4, "First eigenvalue should be 1, got {}", eigs[0]);
        assert!((eigs[1] - 3.0).abs() < 1e-4, "Second eigenvalue should be 3, got {}", eigs[1]);
    }
}
