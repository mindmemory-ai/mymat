use mymat::backends::CpuSingleBackend;
use mymat::*;

#[cfg(test)]
mod basic_ops_tests {
    use super::*;

    fn create_backend() -> CpuSingleBackend {
        CpuSingleBackend::new()
    }

    #[test]
    fn test_matrix_addition() {
        let backend = create_backend();

        // Normal case
        let a = backend.matrix(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let b = backend.matrix(2, 3, vec![6.0, 5.0, 4.0, 3.0, 2.0, 1.0]);
        let result = backend.add(&a, &b);

        assert_eq!(result.rows, 2);
        assert_eq!(result.cols, 3);
        for i in 0..2 {
            for j in 0..3 {
                assert_eq!(result.get(i, j), 7.0);
            }
        }

        // Addition with zeros
        let zeros: Matrix = backend.zeros(2, 3);
        let result_zeros = backend.add(&a, &zeros);
        for i in 0..2 {
            for j in 0..3 {
                assert_eq!(result_zeros.get(i, j), a.get(i, j));
            }
        }

        // Large matrix addition
        let large_a: Matrix = backend.ones(100, 100);
        let large_b: Matrix = backend.ones(100, 100);
        let large_result = backend.add(&large_a, &large_b);
        assert_eq!(large_result.get(50, 50), 2.0);

        // Negative numbers
        let neg_a = backend.matrix(2, 2, vec![-1.0, -2.0, -3.0, -4.0]);
        let neg_b = backend.matrix(2, 2, vec![1.0, 2.0, 3.0, 4.0]);
        let neg_result = backend.add(&neg_a, &neg_b);
        for i in 0..2 {
            for j in 0..2 {
                assert_eq!(neg_result.get(i, j), 0.0);
            }
        }
    }

    #[test]
    fn test_matrix_subtraction() {
        let backend = create_backend();

        // Normal case
        let a = backend.matrix(2, 3, vec![6.0, 5.0, 4.0, 3.0, 2.0, 1.0]);
        let b = backend.matrix(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let result = backend.subtract(&a, &b);

        let expected = vec![5.0, 3.0, 1.0, -1.0, -3.0, -5.0];
        let mut idx = 0;
        for i in 0..2 {
            for j in 0..3 {
                assert_eq!(result.get(i, j), expected[idx]);
                idx += 1;
            }
        }

        // Subtract from self (should be zero)
        let self_sub = backend.subtract(&a, &a);
        for i in 0..2 {
            for j in 0..3 {
                assert_eq!(self_sub.get(i, j), 0.0);
            }
        }

        // Subtract zeros
        let zeros: Matrix = backend.zeros(2, 3);
        let sub_zeros = backend.subtract(&a, &zeros);
        for i in 0..2 {
            for j in 0..3 {
                assert_eq!(sub_zeros.get(i, j), a.get(i, j));
            }
        }
    }

    #[test]
    fn test_matrix_multiplication() {
        let backend = create_backend();

        // Normal case
        let a = backend.matrix(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let b = backend.matrix(3, 2, vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
        let result = backend.multiply(&a, &b);

        assert_eq!(result.rows, 2);
        assert_eq!(result.cols, 2);
        assert_eq!(result.get(0, 0), 58.0); // 1*7 + 2*9 + 3*11
        assert_eq!(result.get(0, 1), 64.0); // 1*8 + 2*10 + 3*12
        assert_eq!(result.get(1, 0), 139.0); // 4*7 + 5*9 + 6*11
        assert_eq!(result.get(1, 1), 154.0); // 4*8 + 5*10 + 6*12

        // Identity multiplication
        let square = backend.matrix(3, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        let identity: Matrix = backend.identity(3);
        let id_result = backend.multiply(&square, &identity);
        for i in 0..3 {
            for j in 0..3 {
                assert!((id_result.get(i, j) - square.get(i, j)).abs() < 1e-10);
            }
        }

        // Multiplication with zeros
        let zeros: Matrix = backend.zeros(3, 3);
        let zero_result = backend.multiply(&square, &zeros);
        for i in 0..3 {
            for j in 0..3 {
                assert_eq!(zero_result.get(i, j), 0.0);
            }
        }

        // Large matrix multiplication
        let large_a: Matrix = backend.ones(50, 60);
        let large_b: Matrix = backend.ones(60, 70);
        let large_result = backend.multiply(&large_a, &large_b);
        assert_eq!(large_result.rows, 50);
        assert_eq!(large_result.cols, 70);
        assert_eq!(large_result.get(25, 35), 60.0); // sum of 60 ones

        // Single element matrices
        let single_a = backend.matrix(1, 1, vec![5.0]);
        let single_b = backend.matrix(1, 1, vec![3.0]);
        let single_result = backend.multiply(&single_a, &single_b);
        assert_eq!(single_result.get(0, 0), 15.0);
    }

    #[test]
    fn test_scalar_multiplication() {
        let backend = create_backend();

        // Normal case
        let matrix = backend.matrix(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let result = backend.scalar_multiply(&matrix, 3.0);

        let expected = vec![3.0, 6.0, 9.0, 12.0, 15.0, 18.0];
        let mut idx = 0;
        for i in 0..2 {
            for j in 0..3 {
                assert_eq!(result.get(i, j), expected[idx]);
                idx += 1;
            }
        }

        // Multiply by zero
        let zero_result = backend.scalar_multiply(&matrix, 0.0);
        for i in 0..2 {
            for j in 0..3 {
                assert_eq!(zero_result.get(i, j), 0.0);
            }
        }

        // Multiply by one
        let one_result = backend.scalar_multiply(&matrix, 1.0);
        for i in 0..2 {
            for j in 0..3 {
                assert_eq!(one_result.get(i, j), matrix.get(i, j));
            }
        }

        // Multiply by negative
        let neg_result = backend.scalar_multiply(&matrix, -2.0);
        assert_eq!(neg_result.get(0, 0), -2.0);
        assert_eq!(neg_result.get(1, 2), -12.0);

        // Large matrix
        let large_matrix: Matrix = backend.ones(100, 100);
        let large_result = backend.scalar_multiply(&large_matrix, 5.0);
        assert_eq!(large_result.get(50, 50), 5.0);
    }

    #[test]
    fn test_matrix_transpose() {
        let backend = create_backend();

        // Normal case
        let matrix = backend.matrix(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let result = backend.transpose(&matrix);

        assert_eq!(result.rows, 3);
        assert_eq!(result.cols, 2);
        assert_eq!(result.get(0, 0), 1.0);
        assert_eq!(result.get(0, 1), 4.0);
        assert_eq!(result.get(1, 0), 2.0);
        assert_eq!(result.get(1, 1), 5.0);
        assert_eq!(result.get(2, 0), 3.0);
        assert_eq!(result.get(2, 1), 6.0);

        // Square matrix transpose
        let square = backend.matrix(3, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        let square_t = backend.transpose(&square);
        assert_eq!(square_t.get(0, 2), 7.0);
        assert_eq!(square_t.get(2, 0), 3.0);

        // Double transpose should equal original
        let double_t = backend.transpose(&square_t);
        for i in 0..3 {
            for j in 0..3 {
                assert_eq!(double_t.get(i, j), square.get(i, j));
            }
        }

        // Single row/column matrices
        let row_matrix = backend.matrix(1, 5, vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        let col_matrix = backend.transpose(&row_matrix);
        assert_eq!(col_matrix.rows, 5);
        assert_eq!(col_matrix.cols, 1);
        for i in 0..5 {
            assert_eq!(col_matrix.get(i, 0), (i + 1) as f64);
        }

        // Large matrix transpose
        let large_matrix = backend.matrix(100, 200, (0..20000).map(|x| x as f64).collect());
        let large_t = backend.transpose(&large_matrix);
        assert_eq!(large_t.rows, 200);
        assert_eq!(large_t.cols, 100);
        assert_eq!(large_t.get(0, 0), 0.0);
        assert_eq!(large_t.get(199, 99), 19999.0);
    }

    #[test]
    fn test_matrix_inverse() {
        let backend = create_backend();

        // 2x2 invertible matrix
        let matrix = backend.matrix(2, 2, vec![4.0, 7.0, 2.0, 6.0]);
        let inverse = backend.inverse(&matrix).unwrap();

        // Check A * A^-1 = I
        let identity_check = backend.multiply(&matrix, &inverse);
        assert!((identity_check.get(0, 0) - 1.0).abs() < 1e-10);
        assert!((identity_check.get(1, 1) - 1.0).abs() < 1e-10);
        assert!(identity_check.get(0, 1).abs() < 1e-10);
        assert!(identity_check.get(1, 0).abs() < 1e-10);

        // Identity matrix inverse
        let identity: Matrix = backend.identity(3);
        let identity_inv = backend.inverse(&identity).unwrap();
        for i in 0..3 {
            for j in 0..3 {
                if i == j {
                    assert!((identity_inv.get(i, j) - 1.0).abs() < 1e-10);
                } else {
                    assert!(identity_inv.get(i, j).abs() < 1e-10);
                }
            }
        }

        // 3x3 invertible matrix
        let matrix3 = backend.matrix(3, 3, vec![2.0, 1.0, 0.0, 1.0, 2.0, 1.0, 0.0, 1.0, 2.0]);
        let inverse3 = backend.inverse(&matrix3).unwrap();
        let check3 = backend.multiply(&matrix3, &inverse3);

        // Verify it's approximately identity
        for i in 0..3 {
            for j in 0..3 {
                if i == j {
                    assert!((check3.get(i, j) - 1.0).abs() < 1e-10);
                } else {
                    assert!(check3.get(i, j).abs() < 1e-10);
                }
            }
        }
    }

    #[test]
    fn test_matrix_vector_multiplication() {
        let backend = create_backend();

        // Normal case
        let matrix = backend.matrix(3, 2, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let vector = backend.vector(vec![7.0, 8.0]);
        let result = backend.mat_vec_mul(&matrix, &vector);

        assert_eq!(result.len, 3);
        assert_eq!(result.get(0), 23.0); // 1*7 + 2*8
        assert_eq!(result.get(1), 53.0); // 3*7 + 4*8
        assert_eq!(result.get(2), 83.0); // 5*7 + 6*8

        // Identity matrix multiplication
        let identity: Matrix = backend.identity(4);
        let test_vec = backend.vector(vec![1.0, 2.0, 3.0, 4.0]);
        let id_result = backend.mat_vec_mul(&identity, &test_vec);
        for i in 0..4 {
            assert_eq!(id_result.get(i), test_vec.get(i));
        }

        // Zero matrix multiplication
        let zeros: Matrix = backend.zeros(3, 4);
        let zero_vec = backend.vector(vec![1.0, 2.0, 3.0, 4.0]);
        let zero_result = backend.mat_vec_mul(&zeros, &zero_vec);
        for i in 0..3 {
            assert_eq!(zero_result.get(i), 0.0);
        }

        // Large matrix-vector multiplication
        let large_matrix: Matrix = backend.ones(100, 50);
        let large_vector = backend.vector((1..51).map(|x| x as f64).collect());
        let large_result = backend.mat_vec_mul(&large_matrix, &large_vector);
        let expected_sum: f64 = (1..51).sum::<i32>() as f64; // Sum of 1 to 50
        for i in 0..100 {
            assert_eq!(large_result.get(i), expected_sum);
        }
    }

    #[test]
    fn test_vector_operations() {
        let backend = create_backend();

        // Vector addition
        let vec_a = backend.vector(vec![1.0, 2.0, 3.0, 4.0]);
        let vec_b = backend.vector(vec![5.0, 6.0, 7.0, 8.0]);
        let vec_sum = backend.vec_add(&vec_a, &vec_b);

        for i in 0..4 {
            assert_eq!(vec_sum.get(i), vec_a.get(i) + vec_b.get(i));
        }

        // Vector subtraction
        let vec_diff = backend.vec_subtract(&vec_b, &vec_a);
        for i in 0..4 {
            assert_eq!(vec_diff.get(i), 4.0);
        }

        // Vector scalar multiplication
        let vec_scaled = backend.vec_scalar_mul(&vec_a, 3.0);
        for i in 0..4 {
            assert_eq!(vec_scaled.get(i), vec_a.get(i) * 3.0);
        }

        // Large vector operations
        let large_a = backend.vector((0..1000).map(|x| x as f64).collect());
        let large_b = backend.vector((1000..2000).map(|x| x as f64).collect());
        let large_sum = backend.vec_add(&large_a, &large_b);
        assert_eq!(large_sum.get(0), 1000.0);
        assert_eq!(large_sum.get(999), 1999.0 + 999.0);
    }

    #[test]
    fn test_dot_product() {
        let backend = create_backend();

        // Normal case
        let vec_a = backend.vector(vec![1.0, 2.0, 3.0, 4.0]);
        let vec_b = backend.vector(vec![5.0, 6.0, 7.0, 8.0]);
        let dot_result = backend.dot(&vec_a, &vec_b);
        assert_eq!(dot_result, 70.0); // 1*5 + 2*6 + 3*7 + 4*8

        // Dot product with self
        let self_dot = backend.dot(&vec_a, &vec_a);
        assert_eq!(self_dot, 30.0); // 1² + 2² + 3² + 4²

        // Orthogonal vectors
        let ortho_a = backend.vector(vec![1.0, 0.0]);
        let ortho_b = backend.vector(vec![0.0, 1.0]);
        let ortho_dot = backend.dot(&ortho_a, &ortho_b);
        assert_eq!(ortho_dot, 0.0);

        // Zero vector
        let zero_vec = backend.vector(vec![0.0, 0.0, 0.0, 0.0]);
        let zero_dot = backend.dot(&vec_a, &zero_vec);
        assert_eq!(zero_dot, 0.0);

        // Large vectors
        let large_a = backend.vector((1..1001).map(|x| x as f64).collect());
        let large_b = backend.vector((1..1001).map(|x| (x * 2) as f64).collect());
        let large_dot = backend.dot(&large_a, &large_b);
        let expected: f64 = (1..1001).map(|x| (x * x * 2) as f64).sum();
        assert!((large_dot - expected).abs() < 1e-10);
    }

    #[test]
    fn test_cross_product() {
        let backend = create_backend();

        // Standard basis vectors
        let i = backend.vector(vec![1.0, 0.0, 0.0]);
        let j = backend.vector(vec![0.0, 1.0, 0.0]);
        let k = backend.vector(vec![0.0, 0.0, 1.0]);

        let i_cross_j = backend.cross(&i, &j);
        assert!((i_cross_j.get(0) - 0.0).abs() < 1e-10);
        assert!((i_cross_j.get(1) - 0.0).abs() < 1e-10);
        assert!((i_cross_j.get(2) - 1.0).abs() < 1e-10);

        let j_cross_k = backend.cross(&j, &k);
        assert!((j_cross_k.get(0) - 1.0).abs() < 1e-10);
        assert!((j_cross_k.get(1) - 0.0).abs() < 1e-10);
        assert!((j_cross_k.get(2) - 0.0).abs() < 1e-10);

        // Cross product is anti-commutative
        let j_cross_i = backend.cross(&j, &i);
        assert!((j_cross_i.get(2) + 1.0).abs() < 1e-10);

        // Cross product with self is zero
        let self_cross = backend.cross(&i, &i);
        for idx in 0..3 {
            assert!(self_cross.get(idx).abs() < 1e-10);
        }

        // General case
        let vec_a = backend.vector(vec![2.0, 3.0, 4.0]);
        let vec_b = backend.vector(vec![5.0, 6.0, 7.0]);
        let cross_result = backend.cross(&vec_a, &vec_b);

        // Cross product formula: (a2*b3 - a3*b2, a3*b1 - a1*b3, a1*b2 - a2*b1)
        assert!((cross_result.get(0) - (3.0 * 7.0 - 4.0 * 6.0)).abs() < 1e-10);
        assert!((cross_result.get(1) - (4.0 * 5.0 - 2.0 * 7.0)).abs() < 1e-10);
        assert!((cross_result.get(2) - (2.0 * 6.0 - 3.0 * 5.0)).abs() < 1e-10);
    }

    #[test]
    fn test_norms() {
        let backend = create_backend();

        // Vector norms
        let vec = backend.vector(vec![3.0, 4.0]);

        // L2 norm (Euclidean)
        let l2_norm = backend.vec_norm(&vec, NormType::L2);
        assert!((l2_norm - 5.0).abs() < 1e-10);

        // L1 norm (Manhattan)
        let l1_norm = backend.vec_norm(&vec, NormType::L1);
        assert!((l1_norm - 7.0).abs() < 1e-10);

        // L∞ norm (Maximum)
        let linf_norm = backend.vec_norm(&vec, NormType::LInf);
        assert!((linf_norm - 4.0).abs() < 1e-10);

        // Matrix norms
        let matrix = backend.matrix(2, 2, vec![1.0, 2.0, 3.0, 4.0]);

        // Frobenius norm
        let frob_norm = backend.norm(&matrix, NormType::Frobenius);
        let expected_frob = (1.0 + 4.0 + 9.0 + 16.0_f64).sqrt();
        assert!((frob_norm - expected_frob).abs() < 1e-10);

        // Unit vector
        let unit_vec = backend.vector(vec![1.0, 0.0, 0.0]);
        let unit_norm = backend.vec_norm(&unit_vec, NormType::L2);
        assert!((unit_norm - 1.0).abs() < 1e-10);

        // Zero vector
        let zero_vec = backend.vector(vec![0.0, 0.0, 0.0]);
        let zero_norm = backend.vec_norm(&zero_vec, NormType::L2);
        assert!(zero_norm.abs() < 1e-10);
    }

    #[test]
    fn test_normalize() {
        let backend = create_backend();

        // Normal case
        let vec = backend.vector(vec![3.0, 4.0]);
        let normalized = backend.normalize(&vec);

        let norm = backend.vec_norm(&normalized, NormType::L2);
        assert!((norm - 1.0).abs() < 1e-10);

        // Check direction is preserved
        assert!((normalized.get(0) - 0.6).abs() < 1e-10);
        assert!((normalized.get(1) - 0.8).abs() < 1e-10);

        // Unit vector normalization
        let unit_vec = backend.vector(vec![1.0, 0.0, 0.0]);
        let normalized_unit = backend.normalize(&unit_vec);
        for i in 0..3 {
            assert!((normalized_unit.get(i) - unit_vec.get(i)).abs() < 1e-10);
        }

        // Large vector normalization
        let large_vec = backend.vector((1..101).map(|x| x as f64).collect());
        let normalized_large = backend.normalize(&large_vec);
        let large_norm = backend.vec_norm(&normalized_large, NormType::L2);
        assert!((large_norm - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_extreme_cases() {
        let backend = create_backend();

        // Very large matrices
        let large_a: Matrix = backend.ones(500, 500);
        let large_b: Matrix = backend.ones(500, 500);
        let large_sum = backend.add(&large_a, &large_b);
        assert_eq!(large_sum.get(250, 250), 2.0);

        // Very small numbers
        let tiny_matrix = backend.matrix(2, 2, vec![1e-15, 2e-15, 3e-15, 4e-15]);
        let tiny_scaled = backend.scalar_multiply(&tiny_matrix, 1e15);
        assert!((tiny_scaled.get(0, 0) - 1.0).abs() < 1e-10);

        // Very large numbers
        let huge_matrix = backend.matrix(2, 2, vec![1e15, 2e15, 3e15, 4e15]);
        let huge_scaled = backend.scalar_multiply(&huge_matrix, 1e-15);
        assert!((huge_scaled.get(0, 0) - 1.0).abs() < 1e-10);

        // Mixed positive/negative
        let mixed = backend.matrix(
            3,
            3,
            vec![-5.0, 0.0, 5.0, -10.0, 0.0, 10.0, -15.0, 0.0, 15.0],
        );
        let mixed_t = backend.transpose(&mixed);
        assert_eq!(mixed_t.get(0, 2), -15.0);
        assert_eq!(mixed_t.get(2, 0), 5.0);
    }

    #[test]
    fn test_f32_basic_ops() {
        let backend = CpuSingleBackend::new();
        let a: Matrix<f32> = backend.matrix(2, 2, vec![1.0f32, 2.0f32, 3.0f32, 4.0f32]);
        let b: Matrix<f32> = backend.matrix(2, 2, vec![5.0f32, 6.0f32, 7.0f32, 8.0f32]);

        let c = backend.add(&a, &b);
        assert!((c.get(0, 0) - 6.0f32).abs() < 1e-6);
        assert!((c.get(1, 1) - 12.0f32).abs() < 1e-6);

        let d = backend.multiply(&a, &b);
        assert!((d.get(0, 0) - 19.0f32).abs() < 1e-5);
        assert!((d.get(1, 1) - 50.0f32).abs() < 1e-5);

        let v: Vector<f32> = backend.vector(vec![1.0f32, 2.0f32, 3.0f32]);
        let n = backend.vec_norm(&v, NormType::L2);
        assert!((n - 3.741657f32).abs() < 1e-5);
    }

    #[test]
    fn test_numerical_stability() {
        let backend = create_backend();

        // Test operations that might cause numerical issues

        // Nearly singular matrix (for inverse testing)
        let near_singular = backend.matrix(2, 2, vec![1.0, 1.0, 1.0, 1.0000001]);
        let inv_result = backend.inverse(&near_singular).unwrap();

        // Should still produce a reasonable inverse
        let check = backend.multiply(&near_singular, &inv_result);
        assert!((check.get(0, 0) - 1.0).abs() < 1e-6);
        assert!((check.get(1, 1) - 1.0).abs() < 1e-6);

        // Very long vectors for dot product
        let long_a = backend.vector((0..10000).map(|x| (x as f64) * 1e-8).collect());
        let long_b = backend.vector((0..10000).map(|x| (x as f64) * 1e-8).collect());
        let long_dot = backend.dot(&long_a, &long_b);

        // Should not overflow or underflow
        assert!(long_dot.is_finite());
        assert!(long_dot >= 0.0);
    }

    #[test]
    fn test_complex_basic_ops() {
        let backend = CpuSingleBackend::new();
        let a: Matrix<Complex64> = backend.matrix(
            2,
            2,
            vec![
                Complex64::new(1.0, 0.0),
                Complex64::new(0.0, 1.0),
                Complex64::new(0.0, 1.0),
                Complex64::new(1.0, 0.0),
            ],
        );
        let b: Matrix<Complex64> = backend.matrix(
            2,
            2,
            vec![
                Complex64::new(1.0, 0.0),
                Complex64::new(1.0, 0.0),
                Complex64::new(1.0, 0.0),
                Complex64::new(1.0, 0.0),
            ],
        );

        let c = backend.add(&a, &b);
        assert!((c.get(0, 0) - Complex64::new(2.0, 0.0)).norm() < 1e-10);

        // Multiply complex matrices
        let d = backend.multiply(&a, &b);
        // [[1, i], [i, 1]] * [[1, 1], [1, 1]] = [[1+i, 1+i], [1+i, 1+i]]
        let expected = Complex64::new(1.0, 1.0);
        assert!((d.get(0, 0) - expected).norm() < 1e-10);
    }

    #[test]
    fn test_kronecker_product_2x2() {
        let backend = CpuSingleBackend::new();
        let eye = backend.identity(2);
        let x = backend.from_2d_array(&[vec![0.0, 1.0], vec![1.0, 0.0]]);
        let result = backend.kronecker_product(&eye, &x);
        assert_eq!(result.rows, 4);
        assert_eq!(result.cols, 4);
        assert!((result.get(0, 0) - 0.0).abs() < 1e-10);
        assert!((result.get(0, 1) - 1.0).abs() < 1e-10);
        assert!((result.get(1, 0) - 1.0).abs() < 1e-10);
        assert!((result.get(1, 1) - 0.0).abs() < 1e-10);
        assert!((result.get(2, 2) - 0.0).abs() < 1e-10);
        assert!((result.get(2, 3) - 1.0).abs() < 1e-10);
        assert!((result.get(3, 2) - 1.0).abs() < 1e-10);
        assert!((result.get(3, 3) - 0.0).abs() < 1e-10);
        assert!((result.get(0, 2)).abs() < 1e-10);
        assert!((result.get(1, 3)).abs() < 1e-10);
    }

    #[test]
    fn test_kronecker_product_rectangular() {
        let backend = CpuSingleBackend::new();
        let a = backend.from_2d_array(&[vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]);
        let b = backend.from_2d_array(&[vec![7.0, 8.0], vec![9.0, 10.0]]);
        let result = backend.kronecker_product(&a, &b);
        assert_eq!(result.rows, 4);
        assert_eq!(result.cols, 6);
        assert!((result.get(0, 0) - 7.0).abs() < 1e-10);
        assert!((result.get(0, 1) - 8.0).abs() < 1e-10);
        assert!((result.get(1, 0) - 9.0).abs() < 1e-10);
        assert!((result.get(1, 1) - 10.0).abs() < 1e-10);
        assert!((result.get(0, 2) - 14.0).abs() < 1e-10);
    }

    #[test]
    fn test_kronecker_product_complex() {
        use mymat::Complex64;
        let backend = CpuSingleBackend::new();
        let a: Matrix<Complex64> = backend.matrix(
            2,
            2,
            vec![
                Complex64::new(1.0, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(1.0, 0.0),
            ],
        );
        let b: Matrix<Complex64> = backend.matrix(
            2,
            2,
            vec![
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, -1.0),
                Complex64::new(0.0, 1.0),
                Complex64::new(0.0, 0.0),
            ],
        );
        let result = backend.kronecker_product(&a, &b);
        assert_eq!(result.rows, 4);
        assert_eq!(result.cols, 4);
        assert!((result.get(0, 1) - Complex64::new(0.0, -1.0)).norm() < 1e-10);
        assert!((result.get(1, 0) - Complex64::new(0.0, 1.0)).norm() < 1e-10);
        assert!((result.get(2, 3) - Complex64::new(0.0, -1.0)).norm() < 1e-10);
        assert!((result.get(3, 2) - Complex64::new(0.0, 1.0)).norm() < 1e-10);
    }

    #[test]
    fn test_hadamard_product() {
        let backend = CpuSingleBackend::new();
        let a = backend.from_2d_array(&[vec![1.0, 2.0], vec![3.0, 4.0]]);
        let b = backend.from_2d_array(&[vec![5.0, 6.0], vec![7.0, 8.0]]);
        let result = backend.hadamard_product(&a, &b);
        assert_eq!(result.rows, 2);
        assert_eq!(result.cols, 2);
        assert!((result.get(0, 0) - 5.0).abs() < 1e-10);
        assert!((result.get(0, 1) - 12.0).abs() < 1e-10);
        assert!((result.get(1, 0) - 21.0).abs() < 1e-10);
        assert!((result.get(1, 1) - 32.0).abs() < 1e-10);
    }

    #[test]
    fn test_conjugate_transpose_real() {
        let backend = CpuSingleBackend::new();
        let a = backend.from_2d_array(&[vec![1.0, 2.0], vec![3.0, 4.0]]);
        let adj = backend.conjugate_transpose(&a);
        assert!((adj.get(0, 0) - 1.0).abs() < 1e-10);
        assert!((adj.get(0, 1) - 3.0).abs() < 1e-10);
        assert!((adj.get(1, 0) - 2.0).abs() < 1e-10);
        assert!((adj.get(1, 1) - 4.0).abs() < 1e-10);
    }

    #[test]
    fn test_conjugate_transpose_complex() {
        use mymat::Complex64;
        let backend = CpuSingleBackend::new();
        let a: Matrix<Complex64> = backend.matrix(
            2,
            2,
            vec![
                Complex64::new(1.0, 1.0),
                Complex64::new(2.0, -1.0),
                Complex64::new(3.0, 0.0),
                Complex64::new(4.0, 2.0),
            ],
        );
        let adj = backend.conjugate_transpose(&a);
        assert!((adj.get(0, 0) - Complex64::new(1.0, -1.0)).norm() < 1e-10);
        assert!((adj.get(0, 1) - Complex64::new(3.0, 0.0)).norm() < 1e-10);
        assert!((adj.get(1, 0) - Complex64::new(2.0, 1.0)).norm() < 1e-10);
        assert!((adj.get(1, 1) - Complex64::new(4.0, -2.0)).norm() < 1e-10);
    }

    #[test]
    fn test_conjugate_transpose_rectangular() {
        use mymat::Complex64;
        let backend = CpuSingleBackend::new();
        let a: Matrix<Complex64> = backend.matrix(
            2,
            3,
            vec![
                Complex64::new(1.0, 1.0),
                Complex64::new(2.0, 0.0),
                Complex64::new(0.0, 3.0),
                Complex64::new(4.0, 0.0),
                Complex64::new(0.0, -1.0),
                Complex64::new(5.0, 2.0),
            ],
        );
        let adj = backend.conjugate_transpose(&a);
        assert_eq!(adj.rows, 3);
        assert_eq!(adj.cols, 2);
        assert!((adj.get(0, 0) - Complex64::new(1.0, -1.0)).norm() < 1e-10);
        assert!((adj.get(2, 1) - Complex64::new(5.0, -2.0)).norm() < 1e-10);
    }

    #[test]
    fn test_matrix_mapv() {
        let mut m = Matrix::new(2, 3);
        m.set(0, 0, 1.0);
        m.set(0, 1, 2.0);
        m.set(0, 2, 3.0);
        m.set(1, 0, 4.0);
        m.set(1, 1, 5.0);
        m.set(1, 2, 6.0);
        let doubled = m.mapv(|x| x * 2.0);
        assert!((doubled.get(0, 0) - 2.0).abs() < 1e-10);
        assert!((doubled.get(1, 2) - 12.0).abs() < 1e-10);
        assert_eq!(doubled.rows, 2);
        assert_eq!(doubled.cols, 3);
    }

    #[test]
    fn test_matrix_fill_with() {
        let mut m = Matrix::<f64>::new(3, 3);
        m.fill_with(7.0);
        for i in 0..3 {
            for j in 0..3 {
                assert!((m.get(i, j) - 7.0).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn test_matrix_conj() {
        use mymat::Complex64;
        let mut m: Matrix<Complex64> = Matrix::new(2, 2);
        m.set(0, 0, Complex64::new(1.0, 2.0));
        m.set(0, 1, Complex64::new(3.0, -4.0));
        m.set(1, 0, Complex64::new(0.0, 1.0));
        m.set(1, 1, Complex64::new(5.0, 0.0));
        let mc = m.conj();
        assert!((mc.get(0, 0) - Complex64::new(1.0, -2.0)).norm() < 1e-10);
        assert!((mc.get(0, 1) - Complex64::new(3.0, 4.0)).norm() < 1e-10);
        assert!((mc.get(1, 0) - Complex64::new(0.0, -1.0)).norm() < 1e-10);
        assert!((mc.get(1, 1) - Complex64::new(5.0, 0.0)).norm() < 1e-10);
    }

    #[test]
    fn test_matrix_conj_real_is_identity() {
        let mut m = Matrix::<f64>::new(2, 2);
        m.set(0, 0, 1.0);
        m.set(0, 1, 2.0);
        m.set(1, 0, 3.0);
        m.set(1, 1, 4.0);
        let mc = m.conj();
        for i in 0..2 {
            for j in 0..2 {
                assert!((m.get(i, j) - mc.get(i, j)).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn test_vector_mapv() {
        let v = Vector::from_vec(vec![1.0, 4.0, 9.0]);
        let roots = v.mapv(|x| x.sqrt());
        assert!((roots.get(0) - 1.0).abs() < 1e-10);
        assert!((roots.get(1) - 2.0).abs() < 1e-10);
        assert!((roots.get(2) - 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_vector_fill_with() {
        let mut v = Vector::<f64>::new(5);
        v.fill_with(3.14);
        for i in 0..5 {
            assert!((v.get(i) - 3.14).abs() < 1e-10);
        }
    }

    #[test]
    #[should_panic(expected = "Hadamard product requires same dimensions")]
    fn test_hadamard_product_dimension_mismatch() {
        let backend = CpuSingleBackend::new();
        let a = backend.from_2d_array(&[vec![1.0, 2.0], vec![3.0, 4.0]]);
        let b = backend.from_2d_array(&[vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]);
        let _ = backend.hadamard_product(&a, &b);
    }

    #[test]
    fn test_matrix_spectral_norm_l2() {
        // Diagonal matrix diag(3, 1, 2): Frobenius = √14 ≈ 3.742, spectral = 3
        let backend = CpuSingleBackend::new();
        let mut a = Matrix::new(3, 3);
        a.set(0, 0, 3.0);
        a.set(1, 1, 1.0);
        a.set(2, 2, 2.0);

        let spectral = backend.norm(&a, NormType::L2);
        let frobenius = backend.norm(&a, NormType::Frobenius);

        // Spectral norm = max singular value = 3
        assert!(
            (spectral - 3.0).abs() < 1e-10,
            "L2 (spectral) norm should be 3.0, got {}",
            spectral
        );
        // Frobenius = sqrt(9 + 1 + 4) = sqrt(14) ≈ 3.742
        assert!(
            (frobenius - 14.0_f64.sqrt()).abs() < 1e-10,
            "Frobenius norm should be √14, got {}",
            frobenius
        );
        // They should NOT be equal for this matrix
        assert!(
            (spectral - frobenius).abs() > 0.1,
            "Spectral and Frobenius should differ"
        );
    }
}
