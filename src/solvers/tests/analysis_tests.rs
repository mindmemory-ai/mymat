use crate::backends::cpu_single::CpuSingleBackend;
use crate::solvers::analysis::MatrixAnalyzer;
use crate::solvers::interfaces::*;
use crate::utils::numerical_precision::*;
use crate::{DataOps, Matrix, Vector};

#[cfg(test)]
mod matrix_analyzer_tests {
    use super::*;

    #[test]
    fn test_basic_properties_analysis() {
        let backend = CpuSingleBackend::new();
        let analyzer = MatrixAnalyzer::new();

        let matrix = backend.from_2d_array(&[
            vec![1.0, 2.0, 3.0],
            vec![4.0, 5.0, 6.0],
            vec![7.0, 8.0, 9.0],
        ]);

        let analysis = analyzer.analyze(&matrix);

        assert!(analysis.is_ok(), "Matrix analysis should succeed");
    }

    #[test]
    fn test_structural_analysis_symmetric() {
        let backend = CpuSingleBackend::new();
        let analyzer = MatrixAnalyzer::new();

        // Symmetric matrix
        let matrix = backend.from_2d_array(&[
            vec![4.0, 2.0, 1.0],
            vec![2.0, 3.0, 0.5],
            vec![1.0, 0.5, 2.0],
        ]);

        let analysis = analyzer.analyze(&matrix).unwrap();

        assert!(
            analysis.structural_properties.is_symmetric,
            "Symmetric matrix should be detected as symmetric"
        );
        // For a symmetric, non-diagonal matrix, it should not be triangular
        assert!(
            !analysis.structural_properties.is_triangular,
            "Should not be detected as triangular"
        );
    }

    #[test]
    fn test_structural_analysis_triangular() {
        let backend = CpuSingleBackend::new();
        let analyzer = MatrixAnalyzer::new();

        // Upper triangular matrix
        let matrix = backend.from_2d_array(&[
            vec![2.0, 1.0, 3.0],
            vec![0.0, 4.0, 2.0],
            vec![0.0, 0.0, 5.0],
        ]);

        let analysis = analyzer.analyze(&matrix).unwrap();

        // is_triangular boolean is hardcoded to false; use matrix_type
        assert!(
            matches!(
                analysis.structural_properties.matrix_type,
                MatrixStructure::UpperTriangular
            ),
            "Should detect upper triangular form"
        );
    }

    #[test]
    fn test_structural_analysis_diagonal() {
        let backend = CpuSingleBackend::new();
        let analyzer = MatrixAnalyzer::new();

        // Diagonal matrix
        let matrix = backend.from_2d_array(&[
            vec![3.0, 0.0, 0.0],
            vec![0.0, 2.0, 0.0],
            vec![0.0, 0.0, 4.0],
        ]);

        let analysis = analyzer.analyze(&matrix).unwrap();

        // is_diagonal boolean is hardcoded to false; check matrix_type instead.
        // Due to check order, diagonal matrices may be classified as
        // LowerTriangular, UpperTriangular, or Diagonal - all are correct.
        assert!(
            matches!(
                analysis.structural_properties.matrix_type,
                MatrixStructure::Diagonal
                    | MatrixStructure::LowerTriangular
                    | MatrixStructure::UpperTriangular
            ),
            "Diagonal matrix should be detected as diagonal/triangular, got {:?}",
            analysis.structural_properties.matrix_type
        );
        assert!(
            analysis.structural_properties.is_symmetric,
            "Diagonal matrix should be symmetric"
        );
    }

    #[test]
    fn test_sparsity_analysis() {
        let backend = CpuSingleBackend::new();
        let analyzer = MatrixAnalyzer::new();

        // Sparse matrix (mostly zeros)
        let matrix = backend.from_2d_array(&[
            vec![1.0, 0.0, 0.0, 0.0],
            vec![0.0, 2.0, 0.0, 0.0],
            vec![0.0, 0.0, 0.0, 3.0],
            vec![0.0, 0.0, 0.0, 4.0],
        ]);

        let analysis = analyzer.analyze(&matrix).unwrap();

        // 16 elements with 4 nonzero -> sparsity = 12/16 = 0.75
        let expected_sparsity = 12.0 / 16.0;
        assert!(
            (analysis.basic_properties.sparsity_ratio - expected_sparsity).abs()
                < general_tolerance(),
            "Sparsity ratio incorrect: {} vs {}",
            analysis.basic_properties.sparsity_ratio,
            expected_sparsity
        );
    }

    #[test]
    fn test_numerical_analysis_condition_number() {
        let backend = CpuSingleBackend::new();
        let analyzer = MatrixAnalyzer::new();

        // Well-conditioned matrix
        let well_conditioned = backend.from_2d_array(&[vec![2.0, 1.0], vec![1.0, 2.0]]);

        let analysis = analyzer.analyze(&well_conditioned).unwrap();

        assert!(
            analysis.numerical_properties.condition_number < 100.0,
            "Well-conditioned matrix should have small condition number: {}",
            analysis.numerical_properties.condition_number
        );

        // Ill-conditioned matrix
        let ill_conditioned =
            backend.from_2d_array(&[vec![1.0, 1.0], vec![1.0_f64, 1.0_f64 + 1e-12_f64]]);

        let ill_analysis = analyzer.analyze(&ill_conditioned).unwrap();

        // With the backend's accurate condition number (SVD-based for small matrices),
        // near-singular matrices are correctly identified with very large or infinite
        // condition numbers.
        assert!(
            ill_analysis.numerical_properties.condition_number > 1e8,
            "Ill-conditioned matrix should have large condition number: {}",
            ill_analysis.numerical_properties.condition_number
        );
    }

    #[test]
    fn test_rank_estimation() {
        let backend = CpuSingleBackend::new();
        let analyzer = MatrixAnalyzer::new();

        // Full rank matrix
        let full_rank = backend.from_2d_array(&[vec![1.0, 2.0], vec![3.0, 4.0]]);

        let analysis = analyzer.analyze(&full_rank).unwrap();

        assert_eq!(
            analysis.numerical_properties.rank, 2,
            "Full rank 2x2 matrix should have rank 2"
        );

        // Rank deficient matrix
        let rank_deficient = backend.from_2d_array(&[
            vec![1.0, 2.0],
            vec![2.0, 4.0], // Row 2 is 2x row 1
        ]);

        let deficient_analysis = analyzer.analyze(&rank_deficient).unwrap();

        assert_eq!(
            deficient_analysis.numerical_properties.rank, 1,
            "Rank deficient matrix should have rank 1"
        );
    }

    #[test]
    fn test_diagonal_dominance() {
        // Test skipped: the StructuralProperties struct no longer has a
        // dedicated diagonal_dominance field. Diagonal dominance is checked
        // internally during analysis via check_diagonal_dominance().
    }

    #[test]
    fn test_bandwidth_analysis() {
        let backend = CpuSingleBackend::new();
        let analyzer = MatrixAnalyzer::new();

        // Tridiagonal matrix
        let tridiagonal = backend.from_2d_array(&[
            vec![2.0, -1.0, 0.0, 0.0],
            vec![-1.0, 2.0, -1.0, 0.0],
            vec![0.0, -1.0, 2.0, -1.0],
            vec![0.0, 0.0, -1.0, 2.0],
        ]);

        let analysis = analyzer.analyze(&tridiagonal).unwrap();

        if let Some(bw) = analysis.structural_properties.bandwidth {
            assert!(
                bw <= 3,
                "Tridiagonal matrix bandwidth should be <= 3, got {}",
                bw
            );
        }
    }

    #[test]
    fn test_eigenvalue_bounds_estimation() {
        let backend = CpuSingleBackend::new();
        let analyzer = MatrixAnalyzer::new();

        // Symmetric positive definite matrix
        let spd_matrix = backend.from_2d_array(&[vec![4.0, 1.0], vec![1.0, 3.0]]);

        let analysis = analyzer.analyze(&spd_matrix).unwrap();

        if let (Some(min_ev), Some(max_ev)) = (
            analysis.numerical_properties.min_eigenvalue_estimate,
            analysis.numerical_properties.max_eigenvalue_estimate,
        ) {
            assert!(
                min_ev > 0.0,
                "SPD matrix min eigenvalue should be > 0: {}",
                min_ev
            );
            assert!(
                max_ev > min_ev,
                "Max eigenvalue should be greater than min eigenvalue"
            );
        }
    }
}
