use mymat::backends::CpuSingleBackend;
use mymat::*;

#[cfg(test)]
mod data_ops_tests {
    use super::*;

    fn create_backend() -> CpuSingleBackend {
        CpuSingleBackend::new()
    }

    #[test]
    fn test_matrix_creation() {
        let backend = create_backend();

        // Normal case
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let matrix = backend.matrix(2, 3, data);
        assert_eq!(matrix.rows, 2);
        assert_eq!(matrix.cols, 3);
        assert_eq!(matrix.get(0, 0), 1.0);
        assert_eq!(matrix.get(1, 2), 6.0);

        // Edge case: 1x1 matrix
        let matrix_1x1 = backend.matrix(1, 1, vec![42.0]);
        assert_eq!(matrix_1x1.get(0, 0), 42.0);

        // Edge case: single row
        let row_matrix = backend.matrix(1, 5, vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(row_matrix.rows, 1);
        assert_eq!(row_matrix.cols, 5);

        // Edge case: single column
        let col_matrix = backend.matrix(5, 1, vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(col_matrix.rows, 5);
        assert_eq!(col_matrix.cols, 1);
    }

    #[test]
    fn test_vector_creation() {
        let backend = create_backend();

        // Normal case
        let data = vec![1.0, 2.0, 3.0, 4.0];
        let vector = backend.vector(data);
        assert_eq!(vector.len, 4);
        assert_eq!(vector.get(0), 1.0);
        assert_eq!(vector.get(3), 4.0);

        // Edge case: empty vector
        let empty_vector: Vector = backend.vector(vec![]);
        assert_eq!(empty_vector.len, 0);

        // Edge case: single element
        let single_vector = backend.vector(vec![99.0]);
        assert_eq!(single_vector.len, 1);
        assert_eq!(single_vector.get(0), 99.0);

        // Large vector
        let large_data: Vec<f64> = (0..10000).map(|i| i as f64).collect();
        let large_vector = backend.vector(large_data);
        assert_eq!(large_vector.len, 10000);
        assert_eq!(large_vector.get(9999), 9999.0);
    }

    #[test]
    fn test_zeros_matrix() {
        let backend = create_backend();

        // Normal case
        let zeros: Matrix = backend.zeros(3, 4);
        assert_eq!(zeros.rows, 3);
        assert_eq!(zeros.cols, 4);
        for i in 0..3 {
            for j in 0..4 {
                assert_eq!(zeros.get(i, j), 0.0);
            }
        }

        // Edge case: 1x1
        let zeros_1x1: Matrix = backend.zeros(1, 1);
        assert_eq!(zeros_1x1.get(0, 0), 0.0);

        // Large matrix
        let large_zeros: Matrix = backend.zeros(100, 100);
        assert_eq!(large_zeros.rows, 100);
        assert_eq!(large_zeros.cols, 100);
        assert_eq!(large_zeros.get(50, 50), 0.0);
    }

    #[test]
    fn test_ones_matrix() {
        let backend = create_backend();

        // Normal case
        let ones: Matrix = backend.ones(2, 3);
        assert_eq!(ones.rows, 2);
        assert_eq!(ones.cols, 3);
        for i in 0..2 {
            for j in 0..3 {
                assert_eq!(ones.get(i, j), 1.0);
            }
        }

        // Square matrix
        let square_ones: Matrix = backend.ones(5, 5);
        for i in 0..5 {
            for j in 0..5 {
                assert_eq!(square_ones.get(i, j), 1.0);
            }
        }
    }

    #[test]
    fn test_identity_matrix() {
        let backend = create_backend();

        // Normal case
        let identity: Matrix = backend.identity(4);
        assert_eq!(identity.rows, 4);
        assert_eq!(identity.cols, 4);

        for i in 0..4 {
            for j in 0..4 {
                if i == j {
                    assert_eq!(identity.get(i, j), 1.0);
                } else {
                    assert_eq!(identity.get(i, j), 0.0);
                }
            }
        }

        // Edge case: 1x1 identity
        let identity_1x1: Matrix = backend.identity(1);
        assert_eq!(identity_1x1.get(0, 0), 1.0);

        // Large identity
        let large_identity: Matrix = backend.identity(100);
        assert_eq!(large_identity.get(0, 0), 1.0);
        assert_eq!(large_identity.get(99, 99), 1.0);
        assert_eq!(large_identity.get(50, 49), 0.0);
    }

    #[test]
    fn test_diagonal_matrix() {
        let backend = create_backend();

        // Normal case
        let diag_data = vec![1.0, 2.0, 3.0, 4.0];
        let diag_vec = backend.vector(diag_data);
        let diagonal = backend.diagonal(&diag_vec);

        assert_eq!(diagonal.rows, 4);
        assert_eq!(diagonal.cols, 4);

        for i in 0..4 {
            for j in 0..4 {
                if i == j {
                    assert_eq!(diagonal.get(i, j), (i + 1) as f64);
                } else {
                    assert_eq!(diagonal.get(i, j), 0.0);
                }
            }
        }

        // Edge case: single element diagonal
        let single_diag = backend.vector(vec![5.0]);
        let single_diagonal = backend.diagonal(&single_diag);
        assert_eq!(single_diagonal.get(0, 0), 5.0);

        // Zero diagonal
        let zero_diag = backend.vector(vec![0.0, 0.0, 0.0]);
        let zero_diagonal = backend.diagonal(&zero_diag);
        for i in 0..3 {
            for j in 0..3 {
                assert_eq!(zero_diagonal.get(i, j), 0.0);
            }
        }
    }

    #[test]
    fn test_random_matrix() {
        let backend = create_backend();

        // Normal case
        let random: Matrix = backend.random(3, 4);
        assert_eq!(random.rows, 3);
        assert_eq!(random.cols, 4);

        // Check that values are in [0, 1) range
        for i in 0..3 {
            for j in 0..4 {
                let val = random.get(i, j);
                assert!(
                    val >= 0.0 && val < 1.0,
                    "Random value {} not in [0, 1)",
                    val
                );
            }
        }

        // Check that matrix is not all zeros (very unlikely)
        let mut sum = 0.0;
        for i in 0..3 {
            for j in 0..4 {
                sum += random.get(i, j);
            }
        }
        assert!(sum > 0.0, "Random matrix should not be all zeros");

        // Random matrix should contain varied values (not all identical)
        let first = random.get(0, 0);
        let mut distinct = 0;
        for i in 0..3 {
            for j in 0..4 {
                if (random.get(i, j) - first).abs() > 1e-10 {
                    distinct += 1;
                }
            }
        }
        assert!(distinct > 0, "Random matrix should have varied values");
    }

    #[test]
    fn test_linspace() {
        let backend = create_backend();

        // Normal case
        let linspace = backend.linspace(0.0, 10.0, 11);
        assert_eq!(linspace.len, 11);
        assert_eq!(linspace.get(0), 0.0);
        assert_eq!(linspace.get(10), 10.0);
        assert!((linspace.get(5) - 5.0).abs() < 1e-10);

        // Two points
        let two_points = backend.linspace(1.0, 3.0, 2);
        assert_eq!(two_points.get(0), 1.0);
        assert_eq!(two_points.get(1), 3.0);

        // Single point
        let single_point = backend.linspace(5.0, 5.0, 1);
        assert_eq!(single_point.get(0), 5.0);

        // Negative range
        let negative = backend.linspace(-5.0, 5.0, 11);
        assert_eq!(negative.get(0), -5.0);
        assert_eq!(negative.get(10), 5.0);
        assert!((negative.get(5) - 0.0).abs() < 1e-10);

        // Decreasing range
        let decreasing = backend.linspace(10.0, 0.0, 6);
        assert_eq!(decreasing.get(0), 10.0);
        assert_eq!(decreasing.get(5), 0.0);
    }

    #[test]
    fn test_slice() {
        let backend = create_backend();

        // Create test matrix
        let data: Vec<f64> = (1..25).map(|x| x as f64).collect();
        let matrix = backend.matrix(4, 6, data);

        // Normal slice
        let slice = backend.slice(&matrix, (1, 3), (2, 5));
        assert_eq!(slice.rows, 2);
        assert_eq!(slice.cols, 3);

        // Check values
        assert_eq!(slice.get(0, 0), matrix.get(1, 2));
        assert_eq!(slice.get(1, 2), matrix.get(2, 4));

        // Single row slice
        let row_slice = backend.slice(&matrix, (2, 3), (0, 6));
        assert_eq!(row_slice.rows, 1);
        assert_eq!(row_slice.cols, 6);

        // Single column slice
        let col_slice = backend.slice(&matrix, (0, 4), (3, 4));
        assert_eq!(col_slice.rows, 4);
        assert_eq!(col_slice.cols, 1);

        // Single element slice
        let element_slice = backend.slice(&matrix, (1, 2), (3, 4));
        assert_eq!(element_slice.rows, 1);
        assert_eq!(element_slice.cols, 1);
        assert_eq!(element_slice.get(0, 0), matrix.get(1, 3));
    }

    #[test]
    fn test_reshape() {
        let backend = create_backend();

        // Create test matrix
        let data: Vec<f64> = (1..13).map(|x| x as f64).collect();
        let matrix = backend.matrix(3, 4, data);

        // Reshape to different dimensions
        let reshaped = backend.reshape(&matrix, 2, 6);
        assert_eq!(reshaped.rows, 2);
        assert_eq!(reshaped.cols, 6);

        // Check that data is preserved in row-major order
        let mut original_data = Vec::new();
        for i in 0..3 {
            for j in 0..4 {
                original_data.push(matrix.get(i, j));
            }
        }

        let mut reshaped_data = Vec::new();
        for i in 0..2 {
            for j in 0..6 {
                reshaped_data.push(reshaped.get(i, j));
            }
        }

        assert_eq!(original_data, reshaped_data);

        // Reshape to vector (1 row)
        let vector_like = backend.reshape(&matrix, 1, 12);
        assert_eq!(vector_like.rows, 1);
        assert_eq!(vector_like.cols, 12);

        // Reshape to column vector
        let column_like = backend.reshape(&matrix, 12, 1);
        assert_eq!(column_like.rows, 12);
        assert_eq!(column_like.cols, 1);
    }

    #[test]
    fn test_concatenate() {
        let backend = create_backend();

        // Create test matrices
        let matrix1 = backend.matrix(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let matrix2 = backend.matrix(2, 3, vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);

        // Horizontal concatenation (axis = 1)
        let h_concat = backend.concatenate(&[&matrix1, &matrix2], 1);
        assert_eq!(h_concat.rows, 2);
        assert_eq!(h_concat.cols, 6);
        assert_eq!(h_concat.get(0, 0), 1.0);
        assert_eq!(h_concat.get(0, 3), 7.0);
        assert_eq!(h_concat.get(1, 5), 12.0);

        // Vertical concatenation (axis = 0)
        let v_concat = backend.concatenate(&[&matrix1, &matrix2], 0);
        assert_eq!(v_concat.rows, 4);
        assert_eq!(v_concat.cols, 3);
        assert_eq!(v_concat.get(0, 0), 1.0);
        assert_eq!(v_concat.get(2, 0), 7.0);
        assert_eq!(v_concat.get(3, 2), 12.0);

        // Concatenate multiple matrices
        let matrix3 = backend.matrix(2, 3, vec![13.0, 14.0, 15.0, 16.0, 17.0, 18.0]);
        let multi_concat = backend.concatenate(&[&matrix1, &matrix2, &matrix3], 1);
        assert_eq!(multi_concat.rows, 2);
        assert_eq!(multi_concat.cols, 9);
        assert_eq!(multi_concat.get(0, 6), 13.0);
    }

    #[test]
    fn test_special_matrices() {
        let backend = create_backend();

        // Test Toeplitz matrix
        let col = backend.vector(vec![1.0, 2.0, 3.0]);
        let row = backend.vector(vec![1.0, 4.0, 5.0]);
        let toeplitz = backend.toeplitz(&col, Some(&row));
        assert_eq!(toeplitz.rows, 3);
        assert_eq!(toeplitz.cols, 3);
        assert_eq!(toeplitz.get(0, 0), 1.0);
        assert_eq!(toeplitz.get(0, 1), 4.0);
        assert_eq!(toeplitz.get(1, 0), 2.0);

        // Test Hankel matrix
        let hankel = backend.hankel(&col, Some(&row));
        assert_eq!(hankel.rows, 3);
        assert_eq!(hankel.cols, 3);

        // Test Circulant matrix
        let c = backend.vector(vec![1.0, 2.0, 3.0]);
        let circulant = backend.circulant(&c);
        assert_eq!(circulant.rows, 3);
        assert_eq!(circulant.cols, 3);
        assert_eq!(circulant.get(0, 0), 1.0);
        assert_eq!(circulant.get(0, 1), 2.0);
        assert_eq!(circulant.get(1, 0), 3.0);

        // Test Vandermonde matrix
        let x = backend.vector(vec![1.0, 2.0, 3.0]);
        let vandermonde = backend.vandermonde(&x, 4);
        assert_eq!(vandermonde.rows, 3);
        assert_eq!(vandermonde.cols, 4);
        assert_eq!(vandermonde.get(0, 0), 1.0);
        assert_eq!(vandermonde.get(1, 2), 4.0); // 2^2
        assert_eq!(vandermonde.get(2, 3), 27.0); // 3^3

        // Test Hilbert matrix
        let hilbert: Matrix = backend.hilbert(3);
        assert_eq!(hilbert.rows, 3);
        assert_eq!(hilbert.cols, 3);
        assert!((hilbert.get(0, 0) - 1.0).abs() < 1e-10);
        assert!((hilbert.get(0, 1) - 0.5).abs() < 1e-10);
        assert!((hilbert.get(1, 1) - 1.0 / 3.0).abs() < 1e-10);

        // Test Pascal matrix
        let pascal: Matrix = backend.pascal(4);
        assert_eq!(pascal.rows, 4);
        assert_eq!(pascal.cols, 4);
        assert_eq!(pascal.get(0, 0), 1.0);
        assert_eq!(pascal.get(2, 1), 3.0); // C(3,2) = 3
        assert_eq!(pascal.get(3, 2), 10.0); // C(5,3) = 10
    }

    #[test]
    fn test_extreme_cases() {
        let backend = create_backend();

        // Very large matrices (testing memory allocation)
        let large_zeros: Matrix = backend.zeros(1000, 1000);
        assert_eq!(large_zeros.rows, 1000);
        assert_eq!(large_zeros.cols, 1000);

        // Very long linspace
        let long_linspace = backend.linspace(0.0, 1.0, 10000);
        assert_eq!(long_linspace.len, 10000);
        assert_eq!(long_linspace.get(0), 0.0);
        assert_eq!(long_linspace.get(9999), 1.0);

        // Large random matrix
        let large_random: Matrix = backend.random(500, 500);
        assert_eq!(large_random.rows, 500);
        assert_eq!(large_random.cols, 500);

        // Verify randomness is reasonable
        let mut sum = 0.0;
        for i in 0..10 {
            for j in 0..10 {
                sum += large_random.get(i, j);
            }
        }
        let avg = sum / 100.0;
        assert!(
            avg > 0.2 && avg < 0.8,
            "Average of random values should be around 0.5"
        );
    }

    #[test]
    fn test_matrix_serde_roundtrip() {
        let backend = create_backend();
        let original: Matrix =
            backend.matrix(3, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        let json = serde_json::to_string(&original).unwrap();
        let restored: Matrix = serde_json::from_str(&json).unwrap();
        assert_eq!(original.rows, restored.rows);
        assert_eq!(original.cols, restored.cols);
        for i in 0..3 {
            for j in 0..3 {
                assert_eq!(original.get(i, j), restored.get(i, j));
            }
        }
    }

    #[test]
    fn test_vector_serde_roundtrip() {
        let backend = create_backend();
        let original: Vector = backend.vector(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        let json = serde_json::to_string(&original).unwrap();
        let restored: Vector = serde_json::from_str(&json).unwrap();
        assert_eq!(original.len, restored.len);
        for i in 0..5 {
            assert_eq!(original.get(i), restored.get(i));
        }
    }

    #[test]
    fn test_edge_cases_and_errors() {
        let backend = create_backend();

        // Test edge cases that should work

        // Zero-size linspace (edge case)
        // Note: This might need special handling in implementation

        // Very small matrices
        let tiny_matrix = backend.matrix(1, 1, vec![42.0]);
        let tiny_zeros: Matrix = backend.zeros(1, 1);
        let tiny_ones: Matrix = backend.ones(1, 1);

        assert_eq!(tiny_matrix.get(0, 0), 42.0);
        assert_eq!(tiny_zeros.get(0, 0), 0.0);
        assert_eq!(tiny_ones.get(0, 0), 1.0);

        // Empty vector operations
        let empty_vec: Vector = backend.vector(vec![]);
        assert_eq!(empty_vec.len, 0);

        // Single element operations
        let single_vec = backend.vector(vec![1.0]);
        let single_diag = backend.diagonal(&single_vec);
        assert_eq!(single_diag.get(0, 0), 1.0);
    }

    #[test]
    fn test_matrix_view_basic() {
        let backend = create_backend();
        let m: Matrix = backend.matrix(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let v = m.view();
        assert_eq!(v.rows, 2);
        assert_eq!(v.cols, 3);
        assert!((v.get(0, 0) - 1.0).abs() < 1e-15);
        assert!((v.get(1, 2) - 6.0).abs() < 1e-15);
    }

    #[test]
    fn test_matrix_view_row() {
        let backend = create_backend();
        let m: Matrix = backend.matrix(3, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        let v = m.view();
        let row1 = v.row(1);
        assert_eq!(row1.len(), 3);
        assert!((row1[0] - 4.0).abs() < 1e-15);
        assert!((row1[1] - 5.0).abs() < 1e-15);
    }

    #[test]
    fn test_matrix_view_to_owned() {
        let backend = create_backend();
        let m: Matrix = backend.matrix(2, 2, vec![1.0, 2.0, 3.0, 4.0]);
        let v = m.view();
        let owned: Matrix = v.to_owned();
        assert_eq!(owned.rows, 2);
        for i in 0..2 {
            for j in 0..2 {
                assert!((owned.get(i, j) - m.get(i, j)).abs() < 1e-15);
            }
        }
    }
}
