use mymat::backends::CpuSingleBackend;
use mymat::*;

#[cfg(test)]
mod matrix_props_tests {
    use super::*;

    fn create_backend() -> CpuSingleBackend {
        CpuSingleBackend::new()
    }

    #[test]
    fn test_determinant() {
        let backend = create_backend();

        // Test 2x2 determinant
        let matrix_2x2 = backend.matrix(2, 2, vec![3.0, 1.0, 2.0, 4.0]);
        let det_2x2 = backend.determinant(&matrix_2x2);
        assert!(
            (det_2x2 - 10.0).abs() < 1e-10,
            "2x2 determinant failed: {}",
            det_2x2
        );

        // Test identity matrix
        let identity: Matrix = backend.identity(4);
        let det_identity = backend.determinant(&identity);
        assert!(
            (det_identity - 1.0).abs() < 1e-10,
            "Identity determinant should be 1"
        );

        // Test diagonal matrix
        let diagonal = backend.matrix(3, 3, vec![2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 4.0]);
        let det_diagonal = backend.determinant(&diagonal);
        assert!(
            (det_diagonal - 24.0).abs() < 1e-10,
            "Diagonal determinant failed"
        );
    }

    #[test]
    fn test_rank() {
        let backend = create_backend();

        // Test full rank matrix
        let full_rank: Matrix = backend.identity(3);
        assert_eq!(backend.rank(&full_rank), 3);

        // Test rank-deficient matrix
        let rank_def = backend.matrix(3, 3, vec![1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 4.0, 8.0, 12.0]);
        assert_eq!(backend.rank(&rank_def), 1);

        // Test zero matrix
        let zeros: Matrix = backend.zeros(3, 3);
        assert_eq!(backend.rank(&zeros), 0);
    }

    #[test]
    fn test_trace() {
        let backend = create_backend();

        let matrix = backend.matrix(3, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        let trace_val = backend.trace(&matrix);
        assert!((trace_val - 15.0).abs() < 1e-10);

        let identity: Matrix = backend.identity(4);
        assert!((backend.trace(&identity) - 4.0).abs() < 1e-10);
    }

    #[test]
    fn test_is_symmetric() {
        let backend = create_backend();

        let symmetric = backend.matrix(3, 3, vec![1.0, 2.0, 3.0, 2.0, 4.0, 5.0, 3.0, 5.0, 6.0]);
        assert!(backend.is_symmetric(&symmetric));

        let non_symmetric = backend.matrix(3, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        assert!(!backend.is_symmetric(&non_symmetric));

        let identity: Matrix = backend.identity(4);
        assert!(backend.is_symmetric(&identity));
    }

    #[test]
    fn test_is_orthogonal() {
        let backend = create_backend();

        let identity: Matrix = backend.identity(3);
        assert!(backend.is_orthogonal(&identity));

        // Create orthogonal matrix via QR
        let base = backend.matrix(3, 3, vec![1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0]);
        let (q, _) = backend.qr(&base);
        assert!(backend.is_orthogonal(&q));

        let non_orthogonal = backend.matrix(2, 2, vec![1.0, 2.0, 3.0, 4.0]);
        assert!(!backend.is_orthogonal(&non_orthogonal));
    }

    #[test]
    fn test_is_positive_definite() {
        let backend = create_backend();

        let identity: Matrix = backend.identity(3);
        assert!(backend.is_positive_definite(&identity));

        // Create positive definite via A^T * A
        let base = backend.matrix(
            4,
            3,
            vec![1.0, 2.0, 1.0, 2.0, 1.0, 0.0, 0.0, 1.0, 2.0, 1.0, 0.0, 1.0],
        );
        let base_t = backend.transpose(&base);
        let pd_matrix = backend.multiply(&base_t, &base);
        assert!(backend.is_positive_definite(&pd_matrix));

        let known_pd = backend.matrix(2, 2, vec![2.0, 1.0, 1.0, 2.0]);
        assert!(backend.is_positive_definite(&known_pd));

        let indefinite = backend.matrix(2, 2, vec![1.0, 0.0, 0.0, -1.0]);
        assert!(!backend.is_positive_definite(&indefinite));
    }

    #[test]
    fn test_condition_number() {
        let backend = create_backend();

        let identity: Matrix = backend.identity(3);
        let cond_identity = backend.condition_number(&identity);
        assert!((cond_identity - 1.0).abs() < 1e-10);

        let diagonal = backend.matrix(3, 3, vec![10.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.1]);
        let cond_diagonal = backend.condition_number(&diagonal);
        assert!((cond_diagonal - 100.0).abs() < 1e-6);

        let well_conditioned = backend.matrix(2, 2, vec![2.0, 1.0, 1.0, 2.0]);
        let cond_well = backend.condition_number(&well_conditioned);
        assert!(cond_well < 10.0 && cond_well >= 1.0);
    }

    #[test]
    fn test_matrix_norms() {
        let backend = create_backend();

        let matrix = backend.matrix(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

        // Frobenius norm
        let frob_norm = backend.norm(&matrix, NormType::Frobenius);
        let expected_frob = (1.0 + 4.0 + 9.0 + 16.0 + 25.0 + 36.0_f64).sqrt();
        assert!((frob_norm - expected_frob).abs() < 1e-10);

        // L1 norm (max column sum)
        let l1_norm = backend.norm(&matrix, NormType::L1);
        assert!((l1_norm - 9.0).abs() < 1e-10);

        // L∞ norm (max row sum)
        let linf_norm = backend.norm(&matrix, NormType::LInf);
        assert!((linf_norm - 15.0).abs() < 1e-10);

        // Identity matrix norms
        let identity: Matrix = backend.identity(3);
        assert!((backend.norm(&identity, NormType::Frobenius) - 3_f64.sqrt()).abs() < 1e-10);
        assert!((backend.norm(&identity, NormType::L1) - 1.0).abs() < 1e-10);
        assert!((backend.norm(&identity, NormType::LInf) - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_edge_cases() {
        let backend = create_backend();

        // 1x1 matrices
        let single = backend.matrix(1, 1, vec![5.0]);
        assert!((backend.determinant(&single) - 5.0).abs() < 1e-10);
        assert_eq!(backend.rank(&single), 1);
        assert!((backend.trace(&single) - 5.0).abs() < 1e-10);
        assert!(backend.is_symmetric(&single));

        // Zero matrix
        let zeros: Matrix = backend.zeros(3, 3);
        assert!(backend.determinant(&zeros).abs() < 1e-10);
        assert_eq!(backend.rank(&zeros), 0);
        assert!(backend.trace(&zeros).abs() < 1e-10);
        assert!(backend.is_symmetric(&zeros));
        assert!(!backend.is_positive_definite(&zeros));

        // Very small/large numbers
        let epsilon = backend.matrix(2, 2, vec![1e-15, 0.0, 0.0, 1e-15]);
        assert!(backend.is_symmetric(&epsilon));
        assert!(backend.determinant(&epsilon) > 0.0);
    }

    #[test]
    fn test_symmetric_but_indefinite_not_spd() {
        let backend = create_backend();
        let a: Matrix = backend.matrix(2, 2, vec![1.0, 2.0, 2.0, 1.0]);
        // [[1,2],[2,1]] has eigenvalues 3,-1 — NOT SPD, even though diagonals > 0
        let b = backend.vector(vec![1.0, 1.0]);
        // solve() should not panic; it should fall through to LU (not CG/Cholesky)
        let x = backend.solve(&a, &b);
        let ax = backend.mat_vec_mul(&a, &x);
        let rel_res = (0..b.len)
            .map(|i| {
                let d = b.get(i) - ax.get(i);
                d * d
            })
            .sum::<f64>()
            .sqrt()
            / backend.vec_norm(&b, NormType::L2);
        assert!(
            rel_res < 1e-10,
            "Indefinite matrix solve failed: rel_res={:.2e}",
            rel_res
        );
    }

    #[test]
    fn test_property_consistency() {
        let backend = create_backend();

        // det(A) = det(A^T)
        let matrix = backend.matrix(3, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0]);
        let matrix_t = backend.transpose(&matrix);
        assert!((backend.determinant(&matrix) - backend.determinant(&matrix_t)).abs() < 1e-10);

        // tr(A) = tr(A^T)
        assert!((backend.trace(&matrix) - backend.trace(&matrix_t)).abs() < 1e-10);

        // Orthogonal matrix has |det| = 1
        let identity: Matrix = backend.identity(3);
        if backend.is_orthogonal(&identity) {
            assert!((backend.determinant(&identity).abs() - 1.0).abs() < 1e-10);
        }
    }

    #[test]
    fn test_condition_number_well_conditioned() {
        let backend = CpuSingleBackend::new();
        let a: Matrix = backend.matrix(3, 3, vec![4.0, 1.0, 2.0, 1.0, 3.0, 1.0, 2.0, 1.0, 5.0]);
        let cond = backend.condition_number(&a);
        assert!(cond.to_f64() > 1.0);
        assert!(cond.to_f64() < 20.0);
    }

    #[test]
    fn test_condition_number_singular() {
        let backend = CpuSingleBackend::new();
        let a: Matrix = backend.matrix(3, 3, vec![1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 1.0, 1.0, 1.0]);
        let cond = backend.condition_number(&a);
        assert!(
            !cond.to_f64().is_finite(),
            "Singular matrix should have infinite condition number"
        );
    }
}
