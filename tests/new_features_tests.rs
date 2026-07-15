use mymat::backends::CpuMultiBackend;
use mymat::backends::CpuSingleBackend;
use mymat::*;

#[cfg(test)]
mod vector_space_tests {
    use super::*;

    fn create_single_backend() -> CpuSingleBackend {
        CpuSingleBackend::new()
    }

    #[allow(dead_code)]
    fn create_multi_backend() -> CpuMultiBackend {
        CpuMultiBackend::new(4)
    }

    #[test]
    fn test_gram_schmidt_orthogonalization() {
        let backend = create_single_backend();

        // Create a matrix with linearly independent columns
        let a = backend.matrix(
            3,
            2,
            vec![
                1.0, 2.0, // row 0
                0.0, 1.0, // row 1
                2.0, 0.0, // row 2
            ],
        );

        let q = backend.gram_schmidt(&a);

        // Check that columns are orthogonal
        let col1 = backend.vector(vec![q.get(0, 0), q.get(1, 0), q.get(2, 0)]);
        let col2 = backend.vector(vec![q.get(0, 1), q.get(1, 1), q.get(2, 1)]);

        let dot_product = backend.dot(&col1, &col2);
        assert!(dot_product.abs() < 1e-10, "Columns should be orthogonal");

        // Check that columns are normalized
        let norm1 = backend.vec_norm(&col1, NormType::L2);
        let norm2 = backend.vec_norm(&col2, NormType::L2);
        assert!((norm1 - 1.0).abs() < 1e-10, "Column 1 should be normalized");
        assert!((norm2 - 1.0).abs() < 1e-10, "Column 2 should be normalized");
    }

    #[test]
    fn test_vector_projection() {
        let backend = create_single_backend();

        // Create a basis
        let basis = backend.matrix(2, 2, vec![1.0, 0.0, 0.0, 1.0]);

        // Vector to project
        let v = backend.vector(vec![3.0, 4.0]);

        let projection = backend.projection(&basis, &v);

        // For identity basis, projection should be the same as original vector
        assert!((projection.get(0) - 3.0).abs() < 1e-10);
        assert!((projection.get(1) - 4.0).abs() < 1e-10);
    }

    #[test]
    fn test_change_basis() {
        let backend = create_single_backend();

        let a = backend.matrix(2, 2, vec![1.0, 2.0, 3.0, 4.0]);
        let basis = backend.matrix(2, 2, vec![1.0, 0.0, 0.0, 1.0]); // Identity basis

        let result = backend.change_basis(&a, &basis).unwrap();

        // With identity basis, result should be the same as original
        for i in 0..2 {
            for j in 0..2 {
                assert!((result.get(i, j) - a.get(i, j)).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn test_pca() {
        let backend = create_single_backend();

        // Create simple test data
        let data = backend.matrix(
            4,
            3,
            vec![
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
            ],
        );

        let (components, explained_variance) = backend.pca(&data, 2).unwrap();

        // Check dimensions
        assert_eq!(components.rows, 3);
        assert_eq!(components.cols, 2);
        assert_eq!(explained_variance.len, 2);

        // Check that explained variance is sorted in descending order
        assert!(explained_variance.get(0) >= explained_variance.get(1));
    }

    #[test]
    fn test_ica() {
        let backend = create_single_backend();

        // Create mixed signals - needs to be square for ICA
        let mixed_signals = backend.matrix(2, 2, vec![1.0, 2.0, 3.0, 4.0]);

        let sources = backend.ica(&mixed_signals, 2).unwrap();

        // Check dimensions
        assert_eq!(sources.rows, 2);
        assert_eq!(sources.cols, 2);
    }

    #[test]
    fn test_orthogonal_complement() {
        let backend = create_single_backend();

        // Create a simple basis vector
        let basis = backend.matrix(3, 1, vec![1.0, 0.0, 0.0]);

        let complement = backend.orthogonal_complement(&basis);

        // Orthogonal complement of a 1D subspace in R^3 should be 2D
        assert_eq!(complement.rows, 3);
        assert_eq!(complement.cols, 2);

        // Verify complement columns are orthogonal to the basis vector
        let basis_vec = backend.vector(vec![1.0, 0.0, 0.0]);
        for j in 0..complement.cols {
            let col = backend.vector((0..3).map(|i| complement.get(i, j)).collect());
            let dp = backend.dot(&basis_vec, &col);
            assert!(
                dp.abs() < 1e-10,
                "Complement column {j} not orthogonal to basis: dot = {dp}"
            );
        }
    }
}

#[cfg(test)]
mod advanced_matrix_functions_tests {
    use super::*;

    fn create_backend() -> CpuSingleBackend {
        CpuSingleBackend::new()
    }

    #[test]
    fn test_matrix_exponential() {
        let backend = create_backend();

        // Test with zero matrix
        let zero: Matrix = backend.zeros(2, 2);
        let exp_zero = backend.matrix_exp(&zero).unwrap();

        // exp(0) should be identity
        assert!((exp_zero.get(0, 0) - 1.0).abs() < 1e-10);
        assert!((exp_zero.get(1, 1) - 1.0).abs() < 1e-10);
        assert!(exp_zero.get(0, 1).abs() < 1e-10);
        assert!(exp_zero.get(1, 0).abs() < 1e-10);

        // Test with small diagonal matrix
        let diag = backend.matrix(2, 2, vec![0.1, 0.0, 0.0, 0.2]);
        let exp_diag = backend.matrix_exp(&diag).unwrap();

        // exp of diagonal should be diagonal with exp of elements
        assert!((exp_diag.get(0, 0) - (0.1_f64).exp()).abs() < 1e-10);
        assert!((exp_diag.get(1, 1) - (0.2_f64).exp()).abs() < 1e-10);
    }

    #[test]
    fn test_matrix_logarithm() {
        let backend = create_backend();

        // Test with identity matrix
        let identity: Matrix = backend.identity(2);
        let log_identity = backend.matrix_log(&identity).unwrap();

        // log(I) should be zero matrix
        assert!(log_identity.get(0, 0).abs() < 1e-10);
        assert!(log_identity.get(0, 1).abs() < 1e-10);
        assert!(log_identity.get(1, 0).abs() < 1e-10);
        assert!(log_identity.get(1, 1).abs() < 1e-10);
    }

    #[test]
    fn test_matrix_square_root() {
        let backend = create_backend();

        // Test with simple diagonal positive definite matrix
        let pos_def = backend.matrix(2, 2, vec![4.0, 0.0, 0.0, 9.0]);
        let sqrt_matrix = backend.matrix_sqrt(&pos_def).unwrap();

        // Check that sqrt(A) * sqrt(A) ≈ A
        let product = backend.multiply(&sqrt_matrix, &sqrt_matrix);

        for i in 0..2 {
            for j in 0..2 {
                assert!(
                    (product.get(i, j) - pos_def.get(i, j)).abs() < 1e-6,
                    "Square of matrix square root should equal original"
                );
            }
        }
    }

    #[test]
    fn test_matrix_trigonometric() {
        let backend = create_backend();

        let zero: Matrix = backend.zeros(2, 2);
        let sin_zero = backend.matrix_sin(&zero);
        let cos_zero = backend.matrix_cos(&zero);

        // sin(0) should be zero matrix
        for i in 0..2 {
            for j in 0..2 {
                assert!(sin_zero.get(i, j).abs() < 1e-10);
            }
        }

        // cos(0) should be identity matrix
        assert!((cos_zero.get(0, 0) - 1.0).abs() < 1e-10);
        assert!((cos_zero.get(1, 1) - 1.0).abs() < 1e-10);
        assert!(cos_zero.get(0, 1).abs() < 1e-10);
        assert!(cos_zero.get(1, 0).abs() < 1e-10);
    }

    #[test]
    fn test_matrix_inverse_square_root() {
        let backend = create_backend();

        // Test with identity matrix
        let identity: Matrix = backend.identity(2);
        let inv_sqrt = backend.matrix_inv_sqrt(&identity).unwrap();

        // inv_sqrt(I) should be I
        for i in 0..2 {
            for j in 0..2 {
                if i == j {
                    assert!((inv_sqrt.get(i, j) - 1.0).abs() < 1e-10);
                } else {
                    assert!(inv_sqrt.get(i, j).abs() < 1e-10);
                }
            }
        }
    }

    #[test]
    fn test_exp_log_consistency() {
        let backend = create_backend();

        // For positive definite matrix, exp(log(A)) should ≈ A
        let pos_def = backend.matrix(2, 2, vec![2.0, 0.0, 0.0, 3.0]);
        let log_matrix = backend.matrix_log(&pos_def).unwrap();
        let exp_log = backend.matrix_exp(&log_matrix).unwrap();

        for i in 0..2 {
            for j in 0..2 {
                assert!(
                    (exp_log.get(i, j) - pos_def.get(i, j)).abs() < 1e-8,
                    "exp(log(A)) should equal A"
                );
            }
        }
    }
}

#[cfg(test)]
mod sparse_operations_tests {
    use super::*;

    fn create_backend() -> CpuSingleBackend {
        CpuSingleBackend::new()
    }

    #[test]
    fn test_sparse_matrix_multiplication() {
        let backend = create_backend();

        // Create diagonal matrices (sparse)
        let a = backend.matrix(3, 3, vec![2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 4.0]);
        let b = backend.matrix(3, 3, vec![1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0]);

        let sparse_a = SparseMatrix::from_dense(&a, 1e-10);
        let sparse_b = SparseMatrix::from_dense(&b, 1e-10);

        let result: Matrix = backend.sparse_mat_mul(&sparse_a, &sparse_b);

        // Result should be diagonal with products
        assert!((result.get(0, 0) - 2.0).abs() < 1e-10);
        assert!((result.get(1, 1) - 6.0).abs() < 1e-10);
        assert!((result.get(2, 2) - 12.0).abs() < 1e-10);

        // Off-diagonal should be zero
        for i in 0..3 {
            for j in 0..3 {
                if i != j {
                    assert!(result.get(i, j).abs() < 1e-10);
                }
            }
        }
    }

    #[test]
    fn test_sparse_linear_solve() {
        let backend = create_backend();

        // Diagonal system (sparse)
        let a = backend.matrix(3, 3, vec![2.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 6.0]);
        let sparse_a = SparseMatrix::from_dense(&a, 1e-10);

        let b = backend.vector(vec![4.0, 8.0, 12.0]);
        let x = backend.sparse_solve(&sparse_a, &b);

        // Solution should be [2, 2, 2]
        assert!((x.get(0) - 2.0).abs() < 1e-10);
        assert!((x.get(1) - 2.0).abs() < 1e-10);
        assert!((x.get(2) - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_sparse_lu_decomposition() {
        let backend = create_backend();

        let a = backend.matrix(3, 3, vec![4.0, 0.0, 2.0, 0.0, 3.0, 0.0, 1.0, 0.0, 2.0]);
        let sparse_a = SparseMatrix::from_dense(&a, 1e-10);

        let (l, u) = <CpuSingleBackend as SparseOps<f64>>::sparse_lu(&backend, &sparse_a).unwrap();

        // Check dimensions
        assert_eq!(l.rows, 3);
        assert_eq!(l.cols, 3);
        assert_eq!(u.rows, 3);
        assert_eq!(u.cols, 3);

        // Check that L*U approximates A
        let dense_l: Matrix = l.to_dense();
        let dense_u: Matrix = u.to_dense();
        let product = backend.multiply(&dense_l, &dense_u);
        for i in 0..3 {
            for j in 0..3 {
                assert!(
                    (product.get(i, j) - a.get(i, j)).abs() < 1e-8,
                    "L*U should approximate A"
                );
            }
        }
    }

    #[test]
    fn test_sparse_qr_decomposition() {
        let backend = create_backend();

        let a = backend.matrix(3, 2, vec![1.0, 0.0, 0.0, 2.0, 2.0, 0.0]);
        let sparse_a = SparseMatrix::from_dense(&a, 1e-10);

        let (q, r): (Matrix, Matrix) = backend.sparse_qr(&sparse_a);

        // Check dimensions
        assert_eq!(q.rows, 3);
        assert_eq!(r.cols, 2);

        // Check that Q*R approximates A
        let product = backend.multiply(&q, &r);
        for i in 0..3 {
            for j in 0..2 {
                assert!(
                    (product.get(i, j) - a.get(i, j)).abs() < 1e-8,
                    "Q*R should approximate A"
                );
            }
        }
    }

    #[test]
    fn test_csc_basic() {
        use mymat::backends::cpu_single::sparse_ops::SparseMatrixCSC;
        let backend = CpuSingleBackend::new();
        let dense: Matrix = backend.matrix(3, 3, vec![2.0, 0.0, 0.0, 1.0, 3.0, 0.0, 0.0, 1.0, 4.0]);
        let csc = SparseMatrixCSC::from_dense(&dense, 1e-10);
        let x = backend.vector(vec![1.0, 2.0, 3.0]);
        let y = csc.mat_vec_mul(&x);
        assert!((y.get(0) - 2.0).abs() < 1e-10);
        assert!((y.get(1) - 7.0).abs() < 1e-10);
        assert!((y.get(2) - 14.0).abs() < 1e-10);
    }

    #[test]
    fn test_sparse_cholesky() {
        use mymat::backends::cpu_single::sparse_ops::{sparse_cholesky, SparseMatrixCSC};
        let backend = CpuSingleBackend::new();
        let dense: Matrix = backend.matrix(3, 3, vec![4.0, 1.0, 2.0, 1.0, 3.0, 1.0, 2.0, 1.0, 5.0]);
        let csc = SparseMatrixCSC::from_dense(&dense, 1e-10);
        let l = sparse_cholesky(&csc).unwrap();
        let l_dense = l.to_dense();
        let lt = backend.transpose(&l_dense);
        let prod = backend.multiply(&l_dense, &lt);
        for i in 0..3 {
            for j in 0..3 {
                assert!((prod.get(i, j) - dense.get(i, j)).abs() < 1e-8);
            }
        }
    }

    #[test]
    fn test_sparse_vs_dense_consistency() {
        let backend = create_backend();

        // Create a sparse matrix
        let dense_matrix = backend.matrix(3, 3, vec![5.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 7.0]);
        let sparse_matrix = SparseMatrix::from_dense(&dense_matrix, 1e-10);

        let b = backend.vector(vec![10.0, 6.0, 14.0]);

        // Solve using sparse and regular methods
        let x_sparse = backend.sparse_solve(&sparse_matrix, &b);
        let x_dense = backend.solve(&dense_matrix, &b).unwrap();

        // Solutions should be approximately equal
        for i in 0..3 {
            assert!(
                (x_sparse.get(i) - x_dense.get(i)).abs() < 1e-10,
                "Sparse and dense solutions should be consistent"
            );
        }
    }
}

#[cfg(test)]
mod multi_backend_tests {
    use super::*;

    #[test]
    fn test_single_vs_multi_consistency() {
        let single = CpuSingleBackend::new();
        let multi = CpuMultiBackend::new(2);

        // Test matrix operations
        let a = single.matrix(4, 4, (1..17).map(|x| x as f64).collect());
        let b = single.matrix(4, 4, (17..33).map(|x| x as f64).collect());

        let result_single = single.multiply(&a, &b);
        let result_multi = multi.multiply(&a, &b);

        // Results should be identical
        for i in 0..4 {
            for j in 0..4 {
                assert!(
                    (result_single.get(i, j) - result_multi.get(i, j)).abs() < 1e-12,
                    "Single and multi-threaded results should be identical"
                );
            }
        }
    }

    #[test]
    fn test_multi_threaded_new_features() {
        let backend = CpuMultiBackend::new(2);

        // Test that new features work with multi-threading
        let data = backend.matrix(3, 2, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let (components, _) = backend.pca(&data, 2).unwrap();

        assert_eq!(components.rows, 2);
        assert_eq!(components.cols, 2);

        // Test advanced matrix functions
        let small_matrix = backend.matrix(2, 2, vec![0.1, 0.0, 0.0, 0.1]);
        let matrix_exp = backend.matrix_exp(&small_matrix).unwrap();

        // Should produce expected exponential
        assert!((matrix_exp.get(0, 0) - (0.1_f64).exp()).abs() < 1e-10);
        assert!((matrix_exp.get(1, 1) - (0.1_f64).exp()).abs() < 1e-10);
    }

    #[test]
    fn test_multi_threaded_performance() {
        let backend = CpuMultiBackend::new(4);

        // Create larger matrices to benefit from parallelization
        let size = 50;
        let a = backend.matrix(
            size,
            size,
            (0..size * size).map(|x| (x as f64) * 0.01).collect(),
        );
        let b = backend.matrix(
            size,
            size,
            (0..size * size).map(|x| ((x + 1) as f64) * 0.01).collect(),
        );

        // This should run without errors and produce correct results
        let result = backend.multiply(&a, &b);
        assert_eq!(result.rows, size);
        assert_eq!(result.cols, size);

        // Test transpose performance
        let transposed = backend.transpose(&a);
        assert_eq!(transposed.rows, size);
        assert_eq!(transposed.cols, size);

        // Verify transpose correctness
        for i in 0..size.min(5) {
            for j in 0..size.min(5) {
                assert!((transposed.get(i, j) - a.get(j, i)).abs() < 1e-12);
            }
        }
    }
}

#[cfg(test)]
mod benchmark_tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn test_performance_comparison() {
        let single = CpuSingleBackend::new();
        let multi = CpuMultiBackend::new(4);

        let size = 30; // Smaller size for CI
        let a = single.matrix(
            size,
            size,
            (0..size * size).map(|x| (x as f64) * 0.01).collect(),
        );
        let b = single.matrix(
            size,
            size,
            (0..size * size).map(|x| ((x + 1) as f64) * 0.01).collect(),
        );

        // Single-threaded timing
        let start = Instant::now();
        let result_single = single.multiply(&a, &b);
        let duration_single = start.elapsed();

        // Multi-threaded timing
        let start = Instant::now();
        let result_multi = multi.multiply(&a, &b);
        let duration_multi = start.elapsed();

        // Results should be identical
        for i in 0..size.min(10) {
            for j in 0..size.min(10) {
                assert!((result_single.get(i, j) - result_multi.get(i, j)).abs() < 1e-12);
            }
        }

        // Print timing results (for manual inspection)
        println!("Single-threaded: {:?}", duration_single);
        println!("Multi-threaded: {:?}", duration_multi);

        // Both should complete successfully (timing varies too much for CI)
        assert!(duration_single.as_millis() < 5000); // Should complete within 5 seconds
        assert!(duration_multi.as_millis() < 5000);
    }

    #[test]
    fn test_memory_usage() {
        let backend = CpuSingleBackend::new();

        // Test that we can create and use reasonably large matrices
        let size = 100;
        let large_matrix: Matrix = backend.zeros(size, size);

        assert_eq!(large_matrix.rows, size);
        assert_eq!(large_matrix.cols, size);

        // Test operations on large matrix
        let identity: Matrix = backend.identity(size);
        let result = backend.add(&large_matrix, &identity);

        // Result should be identity matrix
        for i in 0..size.min(10) {
            for j in 0..size.min(10) {
                if i == j {
                    assert!((result.get(i, j) - 1.0).abs() < 1e-12);
                } else {
                    assert!(result.get(i, j).abs() < 1e-12);
                }
            }
        }
    }
}

// ── Tests for matrix_sign_det, matrix_sector, solve_discrete_lyapunov ──

#[cfg(test)]
mod advanced_funcs_extended_tests {
    use super::*;

    fn backend() -> CpuSingleBackend {
        CpuSingleBackend::new()
    }

    // ═══════════════════════════════════════════════════════════════════════
    // matrix_sign_det tests
    // ═══════════════════════════════════════════════════════════════════════

    #[test]
    fn test_sign_det_positive_definite() {
        let b = backend();
        // SPD matrix: all eigenvalues > 0 → sign matrix = I, det = 1
        let a = b.matrix(3, 3, vec![4.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 2.0]);
        let (sign_mat, det) = b.matrix_sign_det(&a).unwrap();

        // det(sign(A)) = 1 for all-positive eigenvalues
        assert!((det - 1.0).abs() < 1e-10, "det should be 1, got {}", det);

        // sign(A) should be approximately I
        for i in 0..3 {
            for j in 0..3 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (sign_mat.get(i, j) - expected).abs() < 1e-10,
                    "sign_mat[{},{}] = {}, expected {}",
                    i,
                    j,
                    sign_mat.get(i, j),
                    expected
                );
            }
        }
    }

    #[test]
    fn test_sign_det_all_negative() {
        let b = backend();
        // Negative definite: all eigenvalues < 0 → det = (-1)^n
        let a = b.matrix(
            3,
            3,
            vec![-4.0, -1.0, 0.0, -1.0, -3.0, -1.0, 0.0, -1.0, -2.0],
        );
        let (sign_mat, det) = b.matrix_sign_det(&a).unwrap();

        // 3 negative eigenvalues → det = (-1)^3 = -1
        assert!((det + 1.0).abs() < 1e-10, "det should be -1, got {}", det);

        // sign(A)^2 should be I
        let basic = mymat::backends::cpu_single::basic_ops::BasicOpsImpl;
        let s2 = basic.multiply(&sign_mat, &sign_mat);
        for i in 0..3 {
            for j in 0..3 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (s2.get(i, j) - expected).abs() < 1e-8,
                    "sign(A)^2[{},{}] = {}, expected {}",
                    i,
                    j,
                    s2.get(i, j),
                    expected
                );
            }
        }
    }

    #[test]
    fn test_sign_det_mixed_eigenvalues() {
        let b = backend();
        // Diagonal with mixed signs: 2 pos, 1 neg
        let a = b.matrix(3, 3, vec![3.0, 0.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0, 5.0]);
        let (sign_mat, det) = b.matrix_sign_det(&a).unwrap();

        // 1 negative eigenvalue → det = -1
        assert!((det + 1.0).abs() < 1e-10, "det should be -1, got {}", det);

        // sign matrix should be diag(1, -1, 1)
        assert!((sign_mat.get(0, 0) - 1.0).abs() < 1e-10);
        assert!((sign_mat.get(1, 1) + 1.0).abs() < 1e-10);
        assert!((sign_mat.get(2, 2) - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_sign_det_zero_eigenvalue() {
        let b = backend();
        // Singular matrix: one zero eigenvalue → det(sign) = 0
        let a = b.matrix(2, 2, vec![1.0, 1.0, 1.0, 1.0]);
        let (_sign_mat, det) = b.matrix_sign_det(&a).unwrap();
        assert!(det.abs() < 1e-10, "det should be 0, got {}", det);
    }

    #[test]
    fn test_sign_det_consistency_with_sign() {
        let b = backend();
        let a = b.matrix(3, 3, vec![2.0, -1.0, 0.0, -1.0, 2.0, -1.0, 0.0, -1.0, 1.0]);
        let (sign_det_mat, _det) = b.matrix_sign_det(&a).unwrap();
        let sign_mat = b.matrix_sign(&a).unwrap();

        // Both should return the same sign matrix
        for i in 0..3 {
            for j in 0..3 {
                assert!(
                    (sign_det_mat.get(i, j) - sign_mat.get(i, j)).abs() < 1e-10,
                    "Mismatch at ({},{})",
                    i,
                    j
                );
            }
        }
    }

    // ═══════════════════════════════════════════════════════════════════════
    // matrix_sector tests
    // ═══════════════════════════════════════════════════════════════════════

    #[test]
    fn test_sector_positive_definite() {
        let b = backend();
        // SPD: all eigenvalues have arg = 0 → always inside sector for any θ > 0
        let a = b.matrix(3, 3, vec![4.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 2.0]);

        let theta = std::f64::consts::PI / 4.0;
        let sector = b.matrix_sector(&a, theta).unwrap();

        // Should be approximately I
        for i in 0..3 {
            for j in 0..3 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (sector.get(i, j) - expected).abs() < 1e-8,
                    "sector[{},{}] = {}, expected {}",
                    i,
                    j,
                    sector.get(i, j),
                    expected
                );
            }
        }
    }

    #[test]
    fn test_sector_negative_definite_small_theta() {
        let b = backend();
        // Negative eigenvalues have arg = π
        // For θ < π: outside sector → -1
        let a = b.matrix(2, 2, vec![-3.0, 0.0, 0.0, -1.0]);

        let theta = std::f64::consts::PI / 4.0;
        let sector = b.matrix_sector(&a, theta).unwrap();

        // Should be approximately -I
        assert!((sector.get(0, 0) + 1.0).abs() < 1e-8);
        assert!((sector.get(1, 1) + 1.0).abs() < 1e-8);
    }

    #[test]
    fn test_sector_negative_definite_large_theta() {
        let b = backend();
        let a = b.matrix(2, 2, vec![-3.0, 0.0, 0.0, -1.0]);

        // For θ = π: negative eigenvalues are on boundary → 0
        let theta = std::f64::consts::PI;
        let sector = b.matrix_sector(&a, theta).unwrap();

        // Should be approximately zero matrix (boundary)
        assert!(sector.get(0, 0).abs() < 1e-8);
        assert!(sector.get(1, 1).abs() < 1e-8);
    }

    #[test]
    fn test_sector_equals_sign_at_pi_half() {
        let b = backend();
        // matrix_sector(A, π/2) should equal matrix_sign(A)
        let a = b.matrix(3, 3, vec![2.0, -1.0, 0.5, -1.0, -3.0, 0.2, 0.5, 0.2, 1.0]);

        let sector = b.matrix_sector(&a, std::f64::consts::PI / 2.0).unwrap();
        let sign = b.matrix_sign(&a).unwrap();

        for i in 0..3 {
            for j in 0..3 {
                let diff = (sector.get(i, j) - sign.get(i, j)).abs();
                assert!(
                    diff < 1e-8,
                    "sector[{},{}]={} != sign[{},{}]={}",
                    i,
                    j,
                    sector.get(i, j),
                    i,
                    j,
                    sign.get(i, j)
                );
            }
        }
    }

    #[test]
    fn test_sector_mixed_diagonal() {
        let b = backend();
        // Mixed: eigenvalues 5 (arg=0→inside), -2 (arg=π→outside), 1 (arg=0→inside)
        let a = b.matrix(3, 3, vec![5.0, 0.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0, 1.0]);

        let theta = std::f64::consts::PI / 3.0; // 60°, < π so negative → -1
        let sector = b.matrix_sector(&a, theta).unwrap();

        assert!((sector.get(0, 0) - 1.0).abs() < 1e-8); // +1 (inside)
        assert!((sector.get(1, 1) + 1.0).abs() < 1e-8); // -1 (outside)
        assert!((sector.get(2, 2) - 1.0).abs() < 1e-8); // +1 (inside)
    }

    #[test]
    fn test_sector_small_theta_narrow() {
        let b = backend();
        // Very narrow sector: θ = 0.01 rad — everything should map to -1 (outside)
        // But note: a positive eigenvalue close to 0 has arg=0 which is < 0.01 so it's inside
        // Real eigenvalues: arg = 0 or π
        let a = b.matrix(2, 2, vec![4.0, 0.0, 0.0, -2.0]);

        let theta = 0.01;
        let sector = b.matrix_sector(&a, theta).unwrap();

        // Positive eigenvalue (arg=0) → inside (0 < 0.01)
        assert!((sector.get(0, 0) - 1.0).abs() < 1e-8);
        // Negative eigenvalue (arg=π) → outside (π > 0.01)
        assert!((sector.get(1, 1) + 1.0).abs() < 1e-8);
    }

    #[test]
    fn test_sector_invalid_theta() {
        let b = backend();
        let a = b.identity(2);

        // θ ≤ 0 should error
        assert!(b.matrix_sector(&a, 0.0).is_err());
        assert!(b.matrix_sector(&a, -0.5).is_err());

        // θ > π should error
        assert!(b.matrix_sector(&a, std::f64::consts::PI + 0.1).is_err());
    }

    #[test]
    fn test_sector_non_symmetric() {
        let b = backend();
        // Non-symmetric matrix with real eigenvalues (upper triangular)
        let a = b.matrix(2, 2, vec![3.0, 1.0, 0.0, 4.0]);

        let theta = std::f64::consts::PI / 2.0;
        let sector = b.matrix_sector(&a, theta).unwrap();

        // Both eigenvalues (3, 4) are positive → both inside → sector = I
        for i in 0..2 {
            for j in 0..2 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((sector.get(i, j) - expected).abs() < 1e-8);
            }
        }
    }

    #[test]
    fn test_sector_non_symmetric_with_negative() {
        let b = backend();
        // Upper triangular with one negative eigenvalue
        let a = b.matrix(2, 2, vec![-1.0, 2.0, 0.0, 3.0]);

        let theta = std::f64::consts::PI / 4.0;
        let sector = b.matrix_sector(&a, theta).unwrap();

        // sector_mat^2 should be I (since eigenvalues are mapped to ±1)
        let basic = mymat::backends::cpu_single::basic_ops::BasicOpsImpl;
        let s2 = basic.multiply(&sector, &sector);
        for i in 0..2 {
            for j in 0..2 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (s2.get(i, j) - expected).abs() < 1e-8,
                    "sector^2[{},{}] = {}",
                    i,
                    j,
                    s2.get(i, j)
                );
            }
        }
    }

    #[test]
    fn test_sector_idempotent() {
        let b = backend();
        // sector(sector(A)) = sector(A) — eigenvalues are mapped to ±1,
        // and applying sector again gives the same values.
        // Use diagonal matrix for clean idempotence.
        let a = b.matrix(3, 3, vec![3.0, 0.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0, 1.5]);

        let s1 = b.matrix_sector(&a, std::f64::consts::PI / 3.0).unwrap();
        let s2 = b.matrix_sector(&s1, std::f64::consts::PI / 3.0).unwrap();

        for i in 0..3 {
            for j in 0..3 {
                assert!(
                    (s1.get(i, j) - s2.get(i, j)).abs() < 1e-8,
                    "sector not idempotent at ({},{})",
                    i,
                    j
                );
            }
        }
    }

    // ═══════════════════════════════════════════════════════════════════════
    // solve_discrete_lyapunov tests
    // ═══════════════════════════════════════════════════════════════════════

    #[test]
    fn test_discrete_lyapunov_stable_diagonal() {
        let b = backend();
        // A = diagonal with eigenvalues < 1 (stable)
        let a = b.matrix(2, 2, vec![0.5, 0.0, 0.0, 0.3]);
        let c = b.matrix(2, 2, vec![1.0, 0.5, 0.5, 1.0]);

        let x = b.solve_discrete_lyapunov(&a, &c).unwrap();

        // Verify: A*X*A^T - X + C ≈ 0
        let basic = mymat::backends::cpu_single::basic_ops::BasicOpsImpl;
        let a_t = basic.transpose(&a);
        let ax = basic.multiply(&a, &x);
        let axat = basic.multiply(&ax, &a_t);
        let residual = basic.subtract(&axat, &x);
        let residual = basic.add(&residual, &c);

        for i in 0..2 {
            for j in 0..2 {
                assert!(
                    residual.get(i, j).abs() < 1e-12,
                    "Residual too large at ({},{})",
                    i,
                    j
                );
            }
        }
    }

    #[test]
    fn test_discrete_lyapunov_scaled_identity() {
        let b = backend();
        // A = α*I with |α| < 1
        let alpha = 0.8;
        let a = b.matrix(2, 2, vec![alpha, 0.0, 0.0, alpha]);
        let c = b.matrix(2, 2, vec![2.0, 1.0, 1.0, 3.0]);

        let x = b.solve_discrete_lyapunov(&a, &c).unwrap();

        // With A = αI: X = C / (1 - α²)
        let basic = mymat::backends::cpu_single::basic_ops::BasicOpsImpl;
        let denom = 1.0 - alpha * alpha;
        for i in 0..2 {
            for j in 0..2 {
                let expected = c.get(i, j) / denom;
                assert!(
                    (x.get(i, j) - expected).abs() < 1e-10,
                    "x[{},{}]={}, expected {}",
                    i,
                    j,
                    x.get(i, j),
                    expected
                );
            }
        }

        // Verify residual
        let a_t = basic.transpose(&a);
        let ax = basic.multiply(&a, &x);
        let axat = basic.multiply(&ax, &a_t);
        let residual = basic.subtract(&axat, &x);
        let residual = basic.add(&residual, &c);
        for i in 0..2 {
            for j in 0..2 {
                assert!(residual.get(i, j).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn test_discrete_lyapunov_nearly_unstable() {
        let b = backend();
        // A with eigenvalues close to 1 (nearly unstable)
        let a = b.matrix(2, 2, vec![0.99, 0.0, 0.0, 0.95]);
        let c = b.matrix(2, 2, vec![1.0, 0.0, 0.0, 2.0]);

        let x = b.solve_discrete_lyapunov(&a, &c).unwrap();

        let basic = mymat::backends::cpu_single::basic_ops::BasicOpsImpl;
        let a_t = basic.transpose(&a);
        let ax = basic.multiply(&a, &x);
        let axat = basic.multiply(&ax, &a_t);
        let residual = basic.subtract(&axat, &x);
        let residual = basic.add(&residual, &c);

        for i in 0..2 {
            for j in 0..2 {
                assert!(
                    residual.get(i, j).abs() < 1e-8,
                    "Residual too large at ({},{})",
                    i,
                    j
                );
            }
        }
    }

    #[test]
    fn test_discrete_lyapunov_non_symmetric_a() {
        let b = backend();
        // Non-symmetric upper triangular A with real eigenvalues < 1
        // (avoids 2×2 Schur blocks, which require coupled back-substitution)
        let a = b.matrix(2, 2, vec![0.4, 0.3, 0.0, 0.5]);
        // C = I
        let c = b.identity(2);

        let x = b.solve_discrete_lyapunov(&a, &c).unwrap();

        let basic = mymat::backends::cpu_single::basic_ops::BasicOpsImpl;
        let a_t = basic.transpose(&a);
        let ax = basic.multiply(&a, &x);
        let axat = basic.multiply(&ax, &a_t);
        let residual = basic.subtract(&axat, &x);
        let residual = basic.add(&residual, &c);

        for i in 0..2 {
            for j in 0..2 {
                assert!(
                    residual.get(i, j).abs() < 2e-12,
                    "Residual {} at ({},{})",
                    residual.get(i, j),
                    i,
                    j
                );
            }
        }
    }

    #[test]
    fn test_discrete_lyapunov_larger_system() {
        let b = backend();
        // 4x4 stable system
        let a = b.matrix(
            4,
            4,
            vec![
                0.5, 0.1, 0.0, 0.0, 0.1, 0.4, 0.1, 0.0, 0.0, 0.1, 0.3, 0.1, 0.0, 0.0, 0.1, 0.2,
            ],
        );
        let c = b.identity(4);

        let x = b.solve_discrete_lyapunov(&a, &c).unwrap();

        let basic = mymat::backends::cpu_single::basic_ops::BasicOpsImpl;
        let a_t = basic.transpose(&a);
        let ax = basic.multiply(&a, &x);
        let axat = basic.multiply(&ax, &a_t);
        let residual = basic.subtract(&axat, &x);
        let residual = basic.add(&residual, &c);

        for i in 0..4 {
            for j in 0..4 {
                assert!(
                    residual.get(i, j).abs() < 1e-10,
                    "Residual {} at ({},{})",
                    residual.get(i, j),
                    i,
                    j
                );
            }
        }
    }

    #[test]
    fn test_discrete_lyapunov_solution_symmetry() {
        let b = backend();
        // If A and C are symmetric, X should be symmetric
        let a = b.matrix(3, 3, vec![0.6, 0.1, 0.0, 0.1, 0.5, 0.1, 0.0, 0.1, 0.4]);
        let c = b.matrix(3, 3, vec![2.0, 1.0, 0.0, 1.0, 2.0, 1.0, 0.0, 1.0, 2.0]);

        let x = b.solve_discrete_lyapunov(&a, &c).unwrap();

        // Check symmetry
        for i in 0..3 {
            for j in 0..i {
                assert!(
                    (x.get(i, j) - x.get(j, i)).abs() < 1e-12,
                    "X not symmetric at ({},{})",
                    i,
                    j
                );
            }
        }
    }

    #[test]
    fn test_discrete_vs_continuous_lyapunov() {
        let b = backend();
        // For small A (||A|| << 1), discrete and continuous should differ
        // Discrete: A*X*A^T - X + C = 0
        // Continuous approximation when A ≈ I + ε: (I+ε)*X*(I+ε)^T - X + C ≈ ε*X + X*ε^T + C
        let eps = 0.01;
        let a = b.matrix(2, 2, vec![1.0 + eps, 0.0, 0.0, 1.0 + eps]);
        let c = b.identity(2);

        let x_disc = b.solve_discrete_lyapunov(&a, &c).unwrap();
        let x_cont = b.solve_lyapunov(&a, &c).unwrap();

        // They should be different (discrete denominators use λ_i*λ_j - 1 vs λ_i + λ_j)
        let diff = (x_disc.get(0, 0) - x_cont.get(0, 0)).abs();
        assert!(
            diff > 1e-10,
            "Discrete and continuous should differ for near-identity A"
        );
    }

    #[test]
    fn test_discrete_lyapunov_singular_equation() {
        let b = backend();
        // A has eigenvalue λ with λ² = 1 → equation is singular (λ_i*λ_j - 1 = 0)
        // A = I → I*X*I - X + C = 0 → C = 0, no unique solution
        let a = b.identity(2);
        let c = b.matrix(2, 2, vec![1.0, 0.0, 0.0, 2.0]);

        // Should not panic, just return a result (possibly zero solution)
        let result = b.solve_discrete_lyapunov(&a, &c);
        // Should succeed without panic, but solution may be approximate
        assert!(result.is_ok());
    }

    #[test]
    fn test_lyapunov_complex_eigenvalues_2x2() {
        let b = backend();
        let basic = mymat::backends::cpu_single::basic_ops::BasicOpsImpl;
        // A with complex eigenvalues → entire Schur form is one 2×2 block
        let a: Matrix = b.matrix(2, 2, vec![0.4, 0.3, -0.1, 0.5]);
        let c: Matrix = b.identity(2);
        let x = b.solve_lyapunov(&a, &c).unwrap();
        let at = basic.transpose(&a);
        let ax = basic.multiply(&a, &x);
        let xat = basic.multiply(&x, &at);
        let residual = basic.subtract(&basic.add(&ax, &xat), &c);
        for i in 0..2 {
            for j in 0..2 {
                assert!(
                    residual.get(i, j).abs() < 1e-10,
                    "Residual[{},{}] = {}",
                    i,
                    j,
                    residual.get(i, j)
                );
            }
        }
    }

    #[test]
    fn test_lyapunov_non_symmetric_real_3x3() {
        let b = backend();
        let basic = mymat::backends::cpu_single::basic_ops::BasicOpsImpl;
        // Non-symmetric with real eigenvalues → Schur form has off-diagonals
        let a: Matrix = b.matrix(3, 3, vec![1.0, 2.0, 3.0, 0.0, 4.0, 5.0, 0.0, 0.0, 6.0]);
        let c: Matrix = b.identity(3);
        let x = b.solve_lyapunov(&a, &c).unwrap();
        let at = basic.transpose(&a);
        let ax = basic.multiply(&a, &x);
        let xat = basic.multiply(&x, &at);
        let residual = basic.subtract(&basic.add(&ax, &xat), &c);
        for i in 0..3 {
            for j in 0..3 {
                assert!(
                    residual.get(i, j).abs() < 1e-10,
                    "Residual[{},{}] = {}",
                    i,
                    j,
                    residual.get(i, j)
                );
            }
        }
    }

    #[test]
    fn test_discrete_lyapunov_complex_eigenvalues() {
        let b = backend();
        let basic = mymat::backends::cpu_single::basic_ops::BasicOpsImpl;
        let a: Matrix = b.matrix(2, 2, vec![0.3, 0.2, -0.1, 0.4]);
        let c: Matrix = b.identity(2);
        let x = b.solve_discrete_lyapunov(&a, &c).unwrap();
        let at = basic.transpose(&a);
        let ax = basic.multiply(&a, &x);
        let axat = basic.multiply(&ax, &at);
        let mut residual = basic.subtract(&axat, &x);
        residual = basic.add(&residual, &c);
        for i in 0..2 {
            for j in 0..2 {
                assert!(residual.get(i, j).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn test_sylvester_complex_a() {
        let b = backend();
        let basic = mymat::backends::cpu_single::basic_ops::BasicOpsImpl;
        let a: Matrix = b.matrix(2, 2, vec![0.4, 0.3, -0.1, 0.5]);
        let b_mat: Matrix = b.matrix(2, 2, vec![0.6, 0.0, 0.0, 0.7]);
        let c: Matrix = b.identity(2);
        let x = b.solve_sylvester(&a, &b_mat, &c).unwrap();
        let ax = basic.multiply(&a, &x);
        let xb = basic.multiply(&x, &b_mat);
        let residual = basic.subtract(&basic.add(&ax, &xb), &c);
        for i in 0..2 {
            for j in 0..2 {
                assert!(residual.get(i, j).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn test_sylvester_complex_b() {
        let b = backend();
        let basic = mymat::backends::cpu_single::basic_ops::BasicOpsImpl;
        let a: Matrix = b.matrix(2, 2, vec![0.6, 0.0, 0.0, 0.7]);
        let b_mat: Matrix = b.matrix(2, 2, vec![0.4, 0.3, -0.1, 0.5]);
        let c: Matrix = b.identity(2);
        let x = b.solve_sylvester(&a, &b_mat, &c).unwrap();
        let ax = basic.multiply(&a, &x);
        let xb = basic.multiply(&x, &b_mat);
        let residual = basic.subtract(&basic.add(&ax, &xb), &c);
        for i in 0..2 {
            for j in 0..2 {
                assert!(residual.get(i, j).abs() < 1e-10);
            }
        }
    }
}
