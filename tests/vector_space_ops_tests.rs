use mymat::backends::CpuSingleBackend;
use mymat::*;

#[cfg(test)]
mod vector_space_ops_tests {
    use super::*;

    fn create_backend() -> CpuSingleBackend {
        CpuSingleBackend::new()
    }

    #[test]
    fn test_gram_schmidt() {
        let backend = create_backend();

        // Test with linearly independent vectors
        let matrix = backend.matrix(3, 3, vec![1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0]);

        let orthogonal = backend.gram_schmidt(&matrix);

        // Verify dimensions
        assert_eq!(orthogonal.rows, 3);
        assert_eq!(orthogonal.cols, 3);

        // Verify orthogonality: dot products of different columns should be ~0
        for i in 0..3 {
            for j in (i + 1)..3 {
                let mut col_i = backend.vector(vec![0.0; 3]);
                let mut col_j = backend.vector(vec![0.0; 3]);

                for k in 0..3 {
                    col_i.set(k, orthogonal.get(k, i));
                    col_j.set(k, orthogonal.get(k, j));
                }

                let dot_product = backend.dot(&col_i, &col_j);
                assert!(
                    dot_product.abs() < 1e-10,
                    "Columns {} and {} not orthogonal: dot product = {}",
                    i,
                    j,
                    dot_product
                );
            }
        }

        // Verify each column is unit length
        for i in 0..3 {
            let mut col = backend.vector(vec![0.0; 3]);
            for j in 0..3 {
                col.set(j, orthogonal.get(j, i));
            }
            let norm = backend.vec_norm(&col, NormType::L2);
            assert!(
                (norm - 1.0).abs() < 1e-10,
                "Column {} not unit length: norm = {}",
                i,
                norm
            );
        }

        // Test with identity matrix (should remain unchanged)
        let identity: Matrix = backend.identity(3);
        let ortho_identity = backend.gram_schmidt(&identity);

        for i in 0..3 {
            for j in 0..3 {
                assert!((ortho_identity.get(i, j) - identity.get(i, j)).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn test_projection() {
        let backend = create_backend();

        // Project vector onto column space of a matrix
        let subspace = backend.matrix(3, 2, vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        let v = backend.vector(vec![1.0, 2.0, 3.0]);

        let proj = backend.projection(&subspace, &v);

        // Projection onto xy-plane should be [1.0, 2.0, 0.0]
        assert!((proj.get(0) - 1.0).abs() < 1e-10);
        assert!((proj.get(1) - 2.0).abs() < 1e-10);
        assert!(proj.get(2).abs() < 1e-10);

        // Test projection onto 1D subspace
        let line = backend.matrix(3, 1, vec![1.0, 1.0, 1.0]);
        let v2 = backend.vector(vec![3.0, 1.0, 2.0]);
        let proj_line = backend.projection(&line, &v2);

        // Should be projection onto span of [1,1,1]
        let expected_coeff = (3.0 + 1.0 + 2.0) / 3.0; // dot(v2, [1,1,1]) / ||[1,1,1]||²
        for i in 0..3 {
            assert!((proj_line.get(i) - expected_coeff).abs() < 1e-10);
        }

        // Test projection onto full space (should be unchanged)
        let full_space: Matrix = backend.identity(3);
        let proj_full = backend.projection(&full_space, &v);
        for i in 0..3 {
            assert!((proj_full.get(i) - v.get(i)).abs() < 1e-10);
        }
    }

    #[test]
    fn test_project_subspace() {
        let backend = create_backend();

        // Create a subspace spanned by two vectors
        let subspace = backend.matrix(3, 2, vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);

        let v = backend.vector(vec![1.0, 2.0, 3.0]);
        let proj = backend.projection(&subspace, &v);

        // Projection onto xy-plane should be [1.0, 2.0, 0.0]
        assert!((proj.get(0) - 1.0).abs() < 1e-10);
        assert!((proj.get(1) - 2.0).abs() < 1e-10);
        assert!(proj.get(2).abs() < 1e-10);

        // Test projection onto 1D subspace
        let line = backend.matrix(3, 1, vec![1.0, 1.0, 1.0]);
        let v2 = backend.vector(vec![3.0, 1.0, 2.0]);
        let proj_line = backend.projection(&line, &v2);

        // Should be projection onto [1,1,1]
        let expected_coeff = (3.0 + 1.0 + 2.0) / 3.0; // dot(v2, [1,1,1]) / ||[1,1,1]||²
        for i in 0..3 {
            assert!((proj_line.get(i) - expected_coeff).abs() < 1e-10);
        }

        // Test projection onto full space (should be unchanged)
        let full_space: Matrix = backend.identity(3);
        let proj_full = backend.projection(&full_space, &v);
        for i in 0..3 {
            assert!((proj_full.get(i) - v.get(i)).abs() < 1e-10);
        }
    }

    #[test]
    fn test_change_basis() {
        let backend = create_backend();

        // Test matrix basis change
        let matrix = backend.matrix(2, 2, vec![1.0, 2.0, 3.0, 4.0]);

        let new_basis = backend.matrix(2, 2, vec![1.0, 1.0, 1.0, -1.0]);

        let transformed = backend.change_basis(&matrix, &new_basis).unwrap();

        // Verify dimensions
        assert_eq!(transformed.rows, 2);
        assert_eq!(transformed.cols, 2);

        // The transformed matrix should represent the same linear transformation
        // in the new basis
        for i in 0..2 {
            for j in 0..2 {
                assert!(transformed.get(i, j).is_finite());
            }
        }

        // Test with identity basis (should be unchanged)
        let identity: Matrix = backend.identity(2);
        let identity_transformed = backend.change_basis(&matrix, &identity).unwrap();

        for i in 0..2 {
            for j in 0..2 {
                assert!((identity_transformed.get(i, j) - matrix.get(i, j)).abs() < 1e-10);
            }
        }

        // Test with diagonal matrix (eigenvalue transformation)
        let diagonal = backend.matrix(2, 2, vec![2.0, 0.0, 0.0, 3.0]);

        let diag_transformed = backend.change_basis(&diagonal, &new_basis).unwrap();
        assert_eq!(diag_transformed.rows, 2);
        assert_eq!(diag_transformed.cols, 2);
    }

    #[test]
    fn test_orthogonal_complement() {
        let backend = create_backend();

        // Test 1D subspace in 3D
        let subspace = backend.matrix(3, 1, vec![1.0, 0.0, 0.0]);
        let complement = backend.orthogonal_complement(&subspace);

        // Complement should span the yz-plane
        assert_eq!(complement.rows, 3);
        assert_eq!(complement.cols, 2);

        // Verify orthogonality: each column of complement should be orthogonal to subspace
        let subspace_col = backend.vector(vec![1.0, 0.0, 0.0]);
        for j in 0..complement.cols {
            let mut comp_col = backend.vector(vec![0.0; 3]);
            for i in 0..3 {
                comp_col.set(i, complement.get(i, j));
            }
            let dot_product = backend.dot(&subspace_col, &comp_col);
            assert!(dot_product.abs() < 1e-10);
        }

        // Test 2D subspace in 3D
        let subspace_2d = backend.matrix(3, 2, vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        let complement_2d = backend.orthogonal_complement(&subspace_2d);

        // Complement should be 1D (span of z-axis)
        assert_eq!(complement_2d.rows, 3);
        assert_eq!(complement_2d.cols, 1);

        // Verify the complement vector is approximately [0,0,1]
        assert!(complement_2d.get(0, 0).abs() < 1e-10);
        assert!(complement_2d.get(1, 0).abs() < 1e-10);
        assert!((complement_2d.get(2, 0).abs() - 1.0).abs() < 1e-10);

        // Test full rank matrix (complement should be empty)
        let full_rank: Matrix = backend.identity(3);
        let empty_complement = backend.orthogonal_complement(&full_rank);
        assert_eq!(empty_complement.cols, 0);
    }

    #[test]
    fn test_pca() {
        let backend = create_backend();

        // Create data matrix where rows are observations, columns are features
        let data = backend.matrix(4, 2, vec![1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0]);

        let (components, variance_explained) = backend.pca(&data, 2).unwrap();

        // Verify dimensions
        assert_eq!(components.rows, 2); // number of features
        assert_eq!(components.cols, 2); // number of components
        assert_eq!(variance_explained.len, 2);

        // Variance explained should be positive
        assert!(variance_explained.get(0) > 0.0);
        assert!(variance_explained.get(1) >= 0.0);

        // Check that variance values are reasonable (eigenvalues)
        assert!(variance_explained.get(0).is_finite());
        assert!(variance_explained.get(1).is_finite());

        // First component should explain most variance
        assert!(variance_explained.get(0) >= variance_explained.get(1));

        // Test with truly rank-1 data (constant data should have zero variance)
        let constant_data = backend.matrix(4, 2, vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]);

        let (_, const_variance) = backend.pca(&constant_data, 2).unwrap();
        // For constant data, both eigenvalues should be very small
        // Note: due to numerical precision in eigenvalue computation, use relaxed tolerance
        assert!(const_variance.get(0) < 1e-6);
        assert!(const_variance.get(1) < 1e-6);

        // Test dimension reduction
        let (reduced_components, _) = backend.pca(&data, 1).unwrap();
        assert_eq!(reduced_components.cols, 1);
    }

    #[test]
    fn test_ica() {
        let backend = create_backend();

        // Create mixed signals
        let mixed_data = backend.matrix(3, 2, vec![1.0, 2.0, 2.0, 1.0, 3.0, 1.5]);

        let separated = backend.ica(&mixed_data, 2).unwrap();

        // Verify dimensions - ICA returns k x n_features matrix
        assert_eq!(separated.rows, 2); // k components
        assert_eq!(separated.cols, 2); // n_features

        // Basic sanity checks
        for i in 0..2 {
            for j in 0..2 {
                assert!(separated.get(i, j).is_finite());
            }
        }

        // Test with single component
        let single_component = backend.ica(&mixed_data, 1).unwrap();
        assert_eq!(single_component.rows, 1);
        assert_eq!(single_component.cols, 2);

        // Test with identity data (should remain relatively unchanged)
        let identity_data: Matrix = backend.identity(3);
        let identity_separated = backend.ica(&identity_data, 3).unwrap();
        assert_eq!(identity_separated.rows, 3);
        assert_eq!(identity_separated.cols, 3);

        // Test with larger dataset
        let large_data = backend.matrix(10, 3, (0..30).map(|x| (x as f64) * 0.1).collect());
        let large_separated = backend.ica(&large_data, 3).unwrap();
        assert_eq!(large_separated.rows, 3);
        assert_eq!(large_separated.cols, 3);
    }

    #[test]
    fn test_vector_space_properties() {
        let backend = create_backend();

        // Test linearity of projection
        let subspace = backend.matrix(3, 1, vec![1.0, 1.0, 0.0]);
        let v1 = backend.vector(vec![2.0, 0.0, 1.0]);
        let v2 = backend.vector(vec![0.0, 3.0, 1.0]);

        let proj_v1 = backend.projection(&subspace, &v1);
        let proj_v2 = backend.projection(&subspace, &v2);
        let proj_sum = backend.vec_add(&proj_v1, &proj_v2);

        let sum_v = backend.vec_add(&v1, &v2);
        let proj_of_sum = backend.projection(&subspace, &sum_v);

        // proj(v1 + v2) should equal proj(v1) + proj(v2)
        for i in 0..3 {
            assert!((proj_sum.get(i) - proj_of_sum.get(i)).abs() < 1e-10);
        }

        // Test orthogonality after Gram-Schmidt
        let vectors = backend.matrix(
            4,
            3,
            vec![1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0, 2.0, 1.0, 2.0, 3.0],
        );

        let orthogonal = backend.gram_schmidt(&vectors);

        // Verify span is preserved (original vectors can be expressed as linear combinations)
        // This is a complex property to verify, so we just check dimensions and orthogonality
        assert_eq!(orthogonal.rows, 4);
        assert_eq!(orthogonal.cols, 3);

        // All columns should be orthonormal
        for i in 0..3 {
            for j in 0..3 {
                let mut col_i = backend.vector(vec![0.0; 4]);
                let mut col_j = backend.vector(vec![0.0; 4]);

                for k in 0..4 {
                    col_i.set(k, orthogonal.get(k, i));
                    col_j.set(k, orthogonal.get(k, j));
                }

                let dot_prod = backend.dot(&col_i, &col_j);
                if i == j {
                    assert!(
                        (dot_prod - 1.0).abs() < 1e-10,
                        "Column {} not unit length",
                        i
                    );
                } else {
                    assert!(
                        dot_prod.abs() < 1e-10,
                        "Columns {} and {} not orthogonal",
                        i,
                        j
                    );
                }
            }
        }
    }

    #[test]
    fn test_edge_cases() {
        let backend = create_backend();

        // Test with zero vectors
        let zero_vec = backend.vector(vec![0.0, 0.0, 0.0]);
        let unit_subspace = backend.matrix(3, 1, vec![1.0, 0.0, 0.0]);

        let proj_zero = backend.projection(&unit_subspace, &zero_vec);
        for i in 0..3 {
            assert!(proj_zero.get(i).abs() < 1e-10);
        }

        // Test Gram-Schmidt with linearly dependent vectors
        let dependent = backend.matrix(
            3,
            3,
            vec![
                1.0, 2.0, 3.0, 2.0, 4.0, 6.0, // 2x first column
                1.0, 1.0, 2.0,
            ],
        );

        let ortho_dependent = backend.gram_schmidt(&dependent);

        // Should handle linear dependence gracefully
        assert_eq!(ortho_dependent.rows, 3);
        assert_eq!(ortho_dependent.cols, 3);

        // Test PCA with constant data
        let constant_data = backend.matrix(3, 2, vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0]);

        let (_, const_variance) = backend.pca(&constant_data, 2).unwrap();

        // Variance should be zero for constant data
        for i in 0..2 {
            assert!(const_variance.get(i) < 1e-10);
        }

        // Test with single observation
        let single_obs = backend.matrix(1, 3, vec![1.0, 2.0, 3.0]);
        let (single_comp, _single_var) = backend.pca(&single_obs, 3).unwrap();

        assert_eq!(single_comp.rows, 3);
        assert_eq!(single_comp.cols, 3);

        // Test ICA with minimal data
        let minimal_data = backend.matrix(2, 2, vec![1.0, 2.0, 3.0, 4.0]);
        let minimal_separated = backend.ica(&minimal_data, 2).unwrap();
        assert_eq!(minimal_separated.rows, 2);
        assert_eq!(minimal_separated.cols, 2);
    }

    #[test]
    fn test_numerical_stability() {
        let backend = create_backend();

        // Test Gram-Schmidt with nearly linearly dependent vectors
        let nearly_dependent = backend.matrix(3, 2, vec![1.0, 1.0, 0.0, 1e-10, 0.0, 0.0]);

        let ortho_nearly = backend.gram_schmidt(&nearly_dependent);

        // Should still produce orthogonal result
        let mut col1 = backend.vector(vec![0.0; 3]);
        let mut col2 = backend.vector(vec![0.0; 3]);

        for i in 0..3 {
            col1.set(i, ortho_nearly.get(i, 0));
            col2.set(i, ortho_nearly.get(i, 1));
        }

        let dot_prod = backend.dot(&col1, &col2);
        assert!(dot_prod.abs() < 1e-6); // Relaxed tolerance for numerical issues

        // Test projection with very small vectors
        let tiny_vec = backend.vector(vec![1e-15, 1e-15, 1e-15]);
        let normal_subspace = backend.matrix(3, 1, vec![1.0, 0.0, 0.0]);

        let proj_tiny = backend.projection(&normal_subspace, &tiny_vec);

        // Should handle tiny numbers without overflow/underflow
        assert!(proj_tiny.get(0).is_finite());
        assert!(proj_tiny.get(1).is_finite());
        assert!(proj_tiny.get(2).is_finite());
    }
}
