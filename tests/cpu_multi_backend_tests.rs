use mymat::backends::CpuMultiBackend;
use mymat::backends::CpuSingleBackend;
use mymat::*;

#[cfg(test)]
mod cpu_multi_backend_tests {
    use super::*;

    fn create_multi_backend() -> CpuMultiBackend {
        CpuMultiBackend::new(4) // Use 4 threads
    }

    fn create_single_backend() -> CpuSingleBackend {
        CpuSingleBackend::new()
    }

    #[test]
    fn test_multi_vs_single_basic_ops() {
        let multi_backend = create_multi_backend();
        let single_backend = create_single_backend();

        // Test matrix multiplication
        let a = multi_backend.matrix(100, 50, (0..5000).map(|x| x as f64 * 0.001).collect());
        let b = multi_backend.matrix(
            50,
            100,
            (0..5000).map(|x| (x + 1000) as f64 * 0.001).collect(),
        );

        let result_multi = multi_backend.multiply(&a, &b);
        let result_single = single_backend.multiply(&a, &b);

        // Results should be very similar
        for i in 0..100 {
            for j in 0..100 {
                let diff = (result_multi.get(i, j) - result_single.get(i, j)).abs();
                assert!(
                    diff < 1e-10,
                    "Matrix multiplication differs at ({}, {}): {} vs {}",
                    i,
                    j,
                    result_multi.get(i, j),
                    result_single.get(i, j)
                );
            }
        }

        // Test matrix addition
        let sum_multi = multi_backend.add(&a, &a);
        let sum_single = single_backend.add(&a, &a);

        for i in 0..100 {
            for j in 0..50 {
                let diff = (sum_multi.get(i, j) - sum_single.get(i, j)).abs();
                assert!(diff < 1e-15, "Matrix addition differs at ({}, {})", i, j);
            }
        }

        // Test transpose
        let trans_multi = multi_backend.transpose(&a);
        let trans_single = single_backend.transpose(&a);

        for i in 0..50 {
            for j in 0..100 {
                let diff = (trans_multi.get(i, j) - trans_single.get(i, j)).abs();
                assert!(diff < 1e-15, "Transpose differs at ({}, {})", i, j);
            }
        }
    }

    #[test]
    fn test_multi_vs_single_vector_ops() {
        let multi_backend = create_multi_backend();
        let single_backend = create_single_backend();

        let v1 = multi_backend.vector((0..1000).map(|x| x as f64 * 0.01).collect());
        let v2 = multi_backend.vector((0..1000).map(|x| (x + 500) as f64 * 0.01).collect());

        // Test vector addition
        let add_multi = multi_backend.vec_add(&v1, &v2);
        let add_single = single_backend.vec_add(&v1, &v2);

        for i in 0..1000 {
            let diff = (add_multi.get(i) - add_single.get(i)).abs();
            assert!(diff < 1e-15, "Vector addition differs at {}", i);
        }

        // Test dot product
        let dot_multi = multi_backend.dot(&v1, &v2);
        let dot_single = single_backend.dot(&v1, &v2);

        assert!(
            (dot_multi - dot_single).abs() < 1e-10,
            "Dot product differs: {} vs {}",
            dot_multi,
            dot_single
        );

        // Test vector norms
        let norm_multi = multi_backend.vec_norm(&v1, NormType::L2);
        let norm_single = single_backend.vec_norm(&v1, NormType::L2);

        assert!(
            (norm_multi - norm_single).abs() < 1e-10,
            "Vector norm differs: {} vs {}",
            norm_multi,
            norm_single
        );
    }

    #[test]
    fn test_multi_vs_single_matrix_vector() {
        let multi_backend = create_multi_backend();
        let single_backend = create_single_backend();

        let matrix =
            multi_backend.matrix(200, 150, (0..30000).map(|x| x as f64 * 0.0001).collect());
        let vector = multi_backend.vector((0..150).map(|x| x as f64 * 0.1).collect());

        let result_multi = multi_backend.mat_vec_mul(&matrix, &vector);
        let result_single = single_backend.mat_vec_mul(&matrix, &vector);

        for i in 0..200 {
            let diff = (result_multi.get(i) - result_single.get(i)).abs();
            assert!(
                diff < 1e-8,
                "Matrix-vector multiplication differs at {}: {} vs {}",
                i,
                result_multi.get(i),
                result_single.get(i)
            );
        }
    }

    #[test]
    fn test_delegation_to_single_backend() {
        let multi_backend = create_multi_backend();
        let single_backend = create_single_backend();

        // Test LU decomposition (should be delegated)
        let matrix = multi_backend.matrix(
            4,
            4,
            vec![
                4.0, 3.0, 2.0, 1.0, 3.0, 4.0, 3.0, 2.0, 2.0, 3.0, 4.0, 3.0, 1.0, 2.0, 3.0, 4.0,
            ],
        );

        let (l_multi, u_multi, _swaps1, _perm1) = multi_backend.lu_decompose(&matrix).unwrap();
        let (l_single, u_single, _swaps2, _perm2) = single_backend.lu_decompose(&matrix).unwrap();

        // Results should be identical (delegated to same implementation)
        for i in 0..4 {
            for j in 0..4 {
                assert!((l_multi.get(i, j) - l_single.get(i, j)).abs() < 1e-15);
                assert!((u_multi.get(i, j) - u_single.get(i, j)).abs() < 1e-15);
            }
        }

        // Test QR decomposition
        let (q_multi, r_multi) = multi_backend.qr_decompose(&matrix);
        let (q_single, r_single) = single_backend.qr_decompose(&matrix);

        for i in 0..4 {
            for j in 0..4 {
                assert!((q_multi.get(i, j) - q_single.get(i, j)).abs() < 1e-15);
                assert!((r_multi.get(i, j) - r_single.get(i, j)).abs() < 1e-15);
            }
        }

        // Test matrix inverse
        let inv_multi = multi_backend.inverse(&matrix).unwrap();
        let inv_single = single_backend.inverse(&matrix).unwrap();

        for i in 0..4 {
            for j in 0..4 {
                assert!((inv_multi.get(i, j) - inv_single.get(i, j)).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn test_data_creation_consistency() {
        let multi_backend = create_multi_backend();
        let single_backend = create_single_backend();

        // Test matrix creation
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let matrix_multi = multi_backend.matrix(2, 3, data.clone());
        let matrix_single = single_backend.matrix(2, 3, data);

        for i in 0..2 {
            for j in 0..3 {
                assert_eq!(matrix_multi.get(i, j), matrix_single.get(i, j));
            }
        }

        // Test identity matrix
        let identity_multi: Matrix = multi_backend.identity(5);
        let identity_single: Matrix = single_backend.identity(5);

        for i in 0..5 {
            for j in 0..5 {
                assert_eq!(identity_multi.get(i, j), identity_single.get(i, j));
            }
        }

        // Test zeros and ones
        let zeros_multi: Matrix = multi_backend.zeros(3, 4);
        let zeros_single: Matrix = single_backend.zeros(3, 4);
        let ones_multi: Matrix = multi_backend.ones(3, 4);
        let ones_single: Matrix = single_backend.ones(3, 4);

        for i in 0..3 {
            for j in 0..4 {
                assert_eq!(zeros_multi.get(i, j), zeros_single.get(i, j));
                assert_eq!(ones_multi.get(i, j), ones_single.get(i, j));
            }
        }
    }

    #[test]
    fn test_solver_consistency() {
        let multi_backend = create_multi_backend();
        let single_backend = create_single_backend();

        let a = multi_backend.matrix(3, 3, vec![3.0, 1.0, 2.0, 1.0, 4.0, 0.0, 2.0, 0.0, 3.0]);
        let b = multi_backend.vector(vec![7.0, 5.0, 8.0]);

        // Test general solve
        let x_multi = multi_backend.solve(&a, &b).unwrap();
        let x_single = single_backend.solve(&a, &b).unwrap();

        for i in 0..3 {
            assert!(
                (x_multi.get(i) - x_single.get(i)).abs() < 1e-12,
                "Solve differs at {}: {} vs {}",
                i,
                x_multi.get(i),
                x_single.get(i)
            );
        }

        // Test LU solve
        let x_lu_multi = multi_backend.lu_solve(&a, &b).unwrap();
        let x_lu_single = single_backend.lu_solve(&a, &b).unwrap();

        for i in 0..3 {
            assert!((x_lu_multi.get(i) - x_lu_single.get(i)).abs() < 1e-12);
        }

        // Verify solution accuracy
        let check_multi = multi_backend.mat_vec_mul(&a, &x_multi);
        for i in 0..3 {
            assert!((check_multi.get(i) - b.get(i)).abs() < 1e-10);
        }
    }

    #[test]
    fn test_matrix_properties_consistency() {
        let multi_backend = create_multi_backend();
        let single_backend = create_single_backend();

        let matrix = multi_backend.matrix(
            4,
            4,
            vec![
                2.0, 1.0, 0.0, 0.0, 1.0, 3.0, 1.0, 0.0, 0.0, 1.0, 4.0, 1.0, 0.0, 0.0, 1.0, 5.0,
            ],
        );

        // Test determinant
        let det_multi = multi_backend.determinant(&matrix);
        let det_single = single_backend.determinant(&matrix);
        assert!((det_multi - det_single).abs() < 1e-12);

        // Test rank
        let rank_multi = multi_backend.rank(&matrix);
        let rank_single = single_backend.rank(&matrix);
        assert_eq!(rank_multi, rank_single);

        // Test trace
        let trace_multi = multi_backend.trace(&matrix);
        let trace_single = single_backend.trace(&matrix);
        assert!((trace_multi - trace_single).abs() < 1e-15);

        // Test symmetry check
        let sym_multi = multi_backend.is_symmetric(&matrix);
        let sym_single = single_backend.is_symmetric(&matrix);
        assert_eq!(sym_multi, sym_single);

        // Test norms
        let frob_multi = multi_backend.norm(&matrix, NormType::Frobenius);
        let frob_single = single_backend.norm(&matrix, NormType::Frobenius);
        assert!((frob_multi - frob_single).abs() < 1e-12);
    }

    #[test]
    fn test_vector_space_operations_consistency() {
        let multi_backend = create_multi_backend();
        let single_backend = create_single_backend();

        let matrix = multi_backend.matrix(
            4,
            3,
            vec![1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        );

        // Test Gram-Schmidt
        let gs_multi = multi_backend.gram_schmidt(&matrix);
        let gs_single = single_backend.gram_schmidt(&matrix);

        for i in 0..4 {
            for j in 0..3 {
                assert!((gs_multi.get(i, j) - gs_single.get(i, j)).abs() < 1e-12);
            }
        }

        // Test projection
        let subspace = multi_backend.matrix(4, 1, vec![1.0, 1.0, 1.0, 1.0]);
        let v = multi_backend.vector(vec![1.0, 2.0, 3.0, 4.0]);

        let proj_multi = multi_backend.projection(&subspace, &v);
        let proj_single = single_backend.projection(&subspace, &v);

        for i in 0..4 {
            assert!((proj_multi.get(i) - proj_single.get(i)).abs() < 1e-12);
        }

        // Test PCA
        let data = multi_backend.matrix(
            5,
            3,
            vec![
                1.0, 2.0, 1.0, 2.0, 1.0, 3.0, 3.0, 4.0, 2.0, 1.0, 3.0, 4.0, 2.0, 2.0, 3.0,
            ],
        );

        let (comp_multi, var_multi) = multi_backend.pca(&data, 3).unwrap();
        let (comp_single, var_single) = single_backend.pca(&data, 3).unwrap();

        for i in 0..3 {
            for j in 0..3 {
                assert!((comp_multi.get(i, j) - comp_single.get(i, j)).abs() < 1e-10);
            }
            assert!((var_multi.get(i) - var_single.get(i)).abs() < 1e-10);
        }
    }

    #[test]
    fn test_parallelization_benefits() {
        let multi_backend = create_multi_backend();
        let single_backend = create_single_backend();

        // Create large matrices to see potential performance benefits
        let large_a: Matrix = multi_backend.ones(500, 400);
        let large_b: Matrix = multi_backend.ones(400, 300);

        // Both should produce the same result
        let result_multi = multi_backend.multiply(&large_a, &large_b);
        let result_single = single_backend.multiply(&large_a, &large_b);

        // Result should be matrices filled with 400.0
        assert_eq!(result_multi.rows, 500);
        assert_eq!(result_multi.cols, 300);

        for i in 0..std::cmp::min(10, result_multi.rows) {
            for j in 0..std::cmp::min(10, result_multi.cols) {
                assert!((result_multi.get(i, j) - 400.0).abs() < 1e-10);
                assert!((result_single.get(i, j) - 400.0).abs() < 1e-10);
                assert!((result_multi.get(i, j) - result_single.get(i, j)).abs() < 1e-12);
            }
        }

        // Test large vector operations
        let large_v1 = multi_backend.vector((0..10000).map(|x| x as f64).collect());
        let large_v2 = multi_backend.vector((0..10000).map(|x| (x + 1) as f64).collect());

        let dot_multi = multi_backend.dot(&large_v1, &large_v2);
        let dot_single = single_backend.dot(&large_v1, &large_v2);

        assert!((dot_multi - dot_single).abs() < 1e-6);

        // Expected dot product: sum(i * (i+1)) for i in 0..10000
        let expected: f64 = (0..10000).map(|i| (i * (i + 1)) as f64).sum();
        assert!((dot_multi - expected).abs() < 1e-6);
    }

    #[test]
    fn test_thread_safety() {
        let multi_backend = create_multi_backend();

        // Create some test data
        let matrix = multi_backend.matrix(100, 100, (0..10000).map(|x| x as f64 * 0.01).collect());
        let vector = multi_backend.vector((0..100).map(|x| x as f64).collect());

        // Perform multiple operations that should be thread-safe
        let transpose = multi_backend.transpose(&matrix);
        let mat_vec = multi_backend.mat_vec_mul(&matrix, &vector);
        let matrix_sum = multi_backend.add(&matrix, &matrix);
        let scalar_mult = multi_backend.scalar_multiply(&matrix, 2.0);

        // Verify results are consistent
        assert_eq!(transpose.rows, 100);
        assert_eq!(transpose.cols, 100);
        assert_eq!(mat_vec.len, 100);

        // Test that operations don't interfere with each other
        for i in 0..10 {
            for j in 0..10 {
                assert!((matrix_sum.get(i, j) - 2.0 * matrix.get(i, j)).abs() < 1e-12);
                assert!((scalar_mult.get(i, j) - 2.0 * matrix.get(i, j)).abs() < 1e-12);
                assert!((transpose.get(i, j) - matrix.get(j, i)).abs() < 1e-15);
            }
        }
    }

    #[test]
    fn test_edge_cases_consistency() {
        let multi_backend = create_multi_backend();
        let single_backend = create_single_backend();

        // Test with very small matrices
        let tiny = multi_backend.matrix(1, 1, vec![5.0]);

        let det_multi = multi_backend.determinant(&tiny);
        let det_single = single_backend.determinant(&tiny);
        assert_eq!(det_multi, det_single);

        let inv_multi = multi_backend.inverse(&tiny).unwrap();
        let inv_single = single_backend.inverse(&tiny).unwrap();
        assert!((inv_multi.get(0, 0) - inv_single.get(0, 0)).abs() < 1e-15);

        // Test with empty operations (edge dimensions)
        let tall: Matrix = multi_backend.zeros(1000, 1);
        let wide: Matrix = multi_backend.zeros(1, 1000);

        let tall_t = multi_backend.transpose(&tall);
        let wide_t = multi_backend.transpose(&wide);

        assert_eq!(tall_t.rows, 1);
        assert_eq!(tall_t.cols, 1000);
        assert_eq!(wide_t.rows, 1000);
        assert_eq!(wide_t.cols, 1);

        // Test with zeros and ones
        let zeros: Matrix = multi_backend.zeros(50, 50);
        let ones: Matrix = multi_backend.ones(50, 50);

        let zero_sum = multi_backend.add(&zeros, &ones);
        for i in 0..50 {
            for j in 0..50 {
                assert_eq!(zero_sum.get(i, j), 1.0);
            }
        }
    }

    #[test]
    fn test_parallel_lu_correctness() {
        let single = create_single_backend();
        let multi = create_multi_backend();

        // Use 200x200 random matrix — well above the 128-row threshold
        let a: Matrix = single.random(200, 200);
        let (_l1, u1, _s1, _p1) = single.lu_decompose(&a).unwrap();
        let (_l2, u2, _s2, _p2) = multi.lu_decompose(&a).unwrap();

        let mut max_diff: f64 = 0.0;
        for i in 0..200 {
            for j in 0..200 {
                max_diff = max_diff.max((u1.get(i, j) - u2.get(i, j)).abs());
            }
        }
        assert!(
            max_diff < 1e-8,
            "Parallel LU U differs from sequential: max_diff={:.2e}",
            max_diff
        );
    }

    #[test]
    fn test_parallel_cholesky_correctness() {
        let backend = CpuSingleBackend::new();
        let multi = CpuMultiBackend::new(4);
        // Create SPD matrix: A = R^T * R + I
        let r: Matrix = backend.random(200, 200);
        let rt = backend.transpose(&r);
        let mut spd = backend.multiply(&rt, &r);
        for i in 0..200 {
            spd.set(i, i, spd.get(i, i) + 1.0);
        }

        let l1 = backend.cholesky(&spd).unwrap();
        let l2 = multi.cholesky(&spd).unwrap();

        for i in 0..200 {
            for j in 0..=i {
                assert!(
                    (l1.get(i, j) - l2.get(i, j)).abs() < 1e-8,
                    "Parallel Cholesky differs at ({}, {}): {} vs {}",
                    i,
                    j,
                    l1.get(i, j),
                    l2.get(i, j)
                );
            }
        }
    }

    #[test]
    fn test_parallel_qr_correctness() {
        let backend = CpuSingleBackend::new();
        let multi = CpuMultiBackend::new(4);
        let a: Matrix = backend.random(200, 200);
        let (q1, r1) = backend.qr_decompose(&a);
        let (q2, r2) = multi.qr_decompose(&a);
        let rec1 = backend.multiply(&q1, &r1);
        let rec2 = backend.multiply(&q2, &r2);
        for i in 0..10 {
            for j in 0..10 {
                assert!(
                    (rec1.get(i, j) - rec2.get(i, j)).abs() < 1e-8,
                    "Parallel QR differs at ({}, {}): {} vs {}",
                    i,
                    j,
                    rec1.get(i, j),
                    rec2.get(i, j)
                );
            }
        }
    }
}
