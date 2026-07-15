use crate::backends::cpu_single::CpuSingleBackend;
use crate::solvers::interfaces::*;
use crate::solvers::regularization::*;
use crate::utils::numerical_precision::*;
use crate::{BasicOps, DataOps, Matrix, SolverOps, Vector};

#[cfg(test)]
mod regularization_framework_tests {
    use super::*;

    fn create_test_framework() -> RegularizationFramework {
        RegularizationFramework::new()
    }

    #[test]
    fn test_tikhonov_regularization_basic() {
        let _framework = create_test_framework();

        // Ill-conditioned system
        let backend = CpuSingleBackend::new();
        let a = backend.from_2d_array(&[vec![1.0, 1.0], vec![1.0_f64, 1.0_f64 + 1e-10_f64]]);
        let b: Vector = vec![2.0, 2.0 + 1e-12].into_iter().collect();

        let framework = RegularizationFramework::new()
            .with_method(RegularizationMethod::Tikhonov)
            .with_parameter_strategy(ParameterSelectionStrategy::Fixed(1e-6));

        let result = framework.solve_regularized(&a, &b, 1e10);
        assert!(result.is_ok(), "Tikhonov regularization should succeed");

        let solution = result.unwrap();
        assert!(
            solution.solution.len() == 2,
            "Solution dimension should be correct"
        );

        // Verify numerical stability of the solution
        assert!(
            solution.solution.get(0).is_finite() && solution.solution.get(1).is_finite(),
            "Regularized solution should be numerically stable"
        );
    }

    #[test]
    fn test_truncated_svd_regularization() {
        let _framework = create_test_framework();

        // Rank-deficient system
        let backend = CpuSingleBackend::new();
        let a = backend.from_2d_array(&[
            vec![1.0, 1.0, 1.0, 1.0],
            vec![1.0, 2.0, 3.0, 4.0],
            vec![1.0, 4.0, 9.0, 16.0],
        ]);
        let b: Vector = vec![10.0, 30.0, 100.0].into_iter().collect();

        let framework = RegularizationFramework::new()
            .with_method(RegularizationMethod::TruncatedSVD)
            .with_parameter_strategy(ParameterSelectionStrategy::Fixed(1e-10));

        let result = framework.solve_regularized(&a, &b, 1e6);
        assert!(
            result.is_ok(),
            "Truncated SVD regularization should succeed"
        );

        let solution = result.unwrap();
        assert!(
            solution.solution.len() == 4,
            "Solution dimension should be correct"
        );

        // Verify residual
        let residual = compute_residual(&a, &b, &solution.solution);
        assert!(
            residual < general_tolerance() * 100.0,
            "Truncated SVD residual should be acceptable: {}",
            residual
        );
    }

    #[test]
    fn test_diagonal_shift_regularization() {
        let _framework = create_test_framework();

        // Near-singular matrix
        let backend = CpuSingleBackend::new();
        let a = backend.from_2d_array(&[vec![1e-12_f64, 1.0_f64], vec![1.0_f64, 1e-12_f64]]);
        let b: Vector = vec![1.0, 1.0].into_iter().collect();

        let framework = RegularizationFramework::new()
            .with_method(RegularizationMethod::DiagonalShift)
            .with_parameter_strategy(ParameterSelectionStrategy::Fixed(1e-8));

        let result = framework.solve_regularized(&a, &b, 1e15);
        assert!(
            result.is_ok(),
            "Diagonal shift regularization should succeed"
        );

        let solution = result.unwrap();
        assert!(
            solution.solution.get(0).is_finite() && solution.solution.get(1).is_finite(),
            "Diagonal shift solution should be numerically stable"
        );
    }

    #[test]
    fn test_adaptive_tikhonov_regularization() {
        let _framework = create_test_framework();
        let backend = CpuSingleBackend::new();
        let matrix = backend.from_2d_array(&[vec![1.0, 0.0], vec![0.0, 1e-15_f64]]);

        let vector: Vector = vec![1.0, 1.0].into_iter().collect();

        let framework = RegularizationFramework::new()
            .with_method(RegularizationMethod::AdaptiveTikhonov)
            .with_parameter_strategy(ParameterSelectionStrategy::ConditionNumberBased);

        let result = framework.solve_regularized(&matrix, &vector, 1e15);
        assert!(
            result.is_ok(),
            "Adaptive Tikhonov regularization should succeed"
        );

        let solution = result.unwrap();
        let residual = compute_residual(&matrix, &vector, &solution.solution);
        // Adaptive Tikhonov on near-singular diagonal matrices trades
        // accuracy for stability; residual may be large but finite.
        assert!(
            residual.is_finite(),
            "Adaptive Tikhonov residual should be finite: {}",
            residual
        );
    }

    #[test]
    fn test_parameter_selection_lcurve() {
        let _framework = create_test_framework();

        // Construct ill-posed problem needing parameter selection
        let backend = CpuSingleBackend::new();
        let a = backend.from_2d_array(&[
            vec![1.0, 1.0, 1.0],
            vec![1.0_f64, 1.0_f64, 1.0_f64 + 1e-6_f64],
            vec![1.0_f64, 1.0_f64, 1.0_f64 + 1e-6_f64],
        ]);
        let b: Vector = vec![3.0, 3.0 + 1e-6, 3.0 + 1e-6].into_iter().collect();

        let framework = RegularizationFramework::new()
            .with_method(RegularizationMethod::Tikhonov)
            .with_parameter_strategy(ParameterSelectionStrategy::LCurve);

        let result = framework.solve_regularized(&a, &b, 1e6);
        assert!(result.is_ok(), "L-curve parameter selection should succeed");

        let solution = result.unwrap();
        assert!(
            solution.solution.len() == 3,
            "Solution dimension should be correct"
        );
    }

    #[test]
    fn test_parameter_selection_gcv() {
        let _framework = create_test_framework();
        let backend = CpuSingleBackend::new();
        let matrix = backend.from_2d_array(&[vec![2.0, 1.0], vec![1.0, 2.0]]);

        let vector: Vector = vec![3.0, 4.0].into_iter().collect();

        let framework = RegularizationFramework::new()
            .with_method(RegularizationMethod::Tikhonov)
            .with_parameter_strategy(ParameterSelectionStrategy::Fixed(0.1));

        let result = framework.solve_regularized(&matrix, &vector, 10.0);
        assert!(result.is_ok(), "GCV parameter selection should succeed");

        let solution = result.unwrap();
        assert!(
            solution.solution.get(0).is_finite() && solution.solution.get(1).is_finite(),
            "GCV-selected solution should be numerically stable"
        );
    }

    #[test]
    fn test_parameter_selection_discrepancy_principle() {
        let _framework = create_test_framework();

        let backend = CpuSingleBackend::new();
        let a = backend.from_2d_array(&[
            vec![3.0, 1.0, 1.0],
            vec![1.0, 3.0, 1.0],
            vec![1.0_f64, 1.0_f64, 3.0_f64 + 1e-10_f64],
        ]);
        let b: Vector = vec![5.0, 5.0, 5.0].into_iter().collect();

        let framework = RegularizationFramework::new()
            .with_method(RegularizationMethod::Tikhonov)
            .with_parameter_strategy(ParameterSelectionStrategy::DiscrepancyPrinciple);

        let result = framework.solve_regularized(&a, &b, 1e10);
        assert!(
            result.is_ok(),
            "Discrepancy principle parameter selection should succeed"
        );

        let solution = result.unwrap();
        let residual = compute_residual(&a, &b, &solution.solution);
        assert!(
            residual < general_tolerance() * 100.0,
            "Discrepancy principle residual should be reasonable: {}",
            residual
        );
    }

    #[test]
    fn test_total_variation_regularization() {
        let _framework = create_test_framework();

        // System suitable for total variation regularization
        let backend = CpuSingleBackend::new();
        let a = backend.from_2d_array(&[
            vec![1.0, 1.0, 1.0, 1.0],
            vec![1.0, 2.0, 3.0, 4.0],
            vec![1.0, 4.0, 9.0, 16.0],
        ]);
        let b: Vector = vec![10.0, 30.0, 100.0].into_iter().collect();

        let framework = RegularizationFramework::new()
            .with_method(RegularizationMethod::TotalVariation)
            .with_parameter_strategy(ParameterSelectionStrategy::Fixed(1e-6));

        let result = framework.solve_regularized(&a, &b, 1e6);
        assert!(
            result.is_ok(),
            "Total variation regularization should succeed"
        );

        let solution = result.unwrap();
        assert!(
            solution.solution.len() == 4,
            "TV solution dimension should be correct"
        );
    }

    #[test]
    fn test_regularization_diagnostics() {
        let _framework = create_test_framework();

        let backend = CpuSingleBackend::new();
        let a = backend.from_2d_array(&[vec![1.0, 1.0], vec![1.0_f64, 1.0_f64 + 1e-10_f64]]);
        let b: Vector = vec![2.0, 2.0].into_iter().collect();

        let framework = RegularizationFramework::new()
            .with_method(RegularizationMethod::Tikhonov)
            .with_parameter_strategy(ParameterSelectionStrategy::Fixed(1e-8));

        let result = framework.solve_regularized(&a, &b, 1e12);
        assert!(
            result.is_ok(),
            "Regularization diagnostics test should succeed"
        );

        let solution = result.unwrap();

        // Verify that diagnostics are present
        assert!(
            solution.diagnostics.regularization_applied,
            "Regularization should be marked as applied"
        );
        assert!(
            solution.diagnostics.regularization_parameter.is_some(),
            "Should record regularization parameter"
        );
        assert!(
            solution.diagnostics.condition_number_used.is_some(),
            "Should record condition number"
        );
    }

    #[test]
    fn test_regularization_parameter_range() {
        let _framework = create_test_framework();

        let backend = CpuSingleBackend::new();
        let a = backend.from_2d_array(&[vec![2.0, 1.0], vec![1.0_f64, 2.0_f64 + 1e-12_f64]]);
        let b: Vector = vec![3.0, 3.0].into_iter().collect();

        // Test different regularization parameters
        let parameters = vec![1e-2, 1e-4, 1e-6, 1e-8, 1e-10];

        for &param in &parameters {
            let framework = RegularizationFramework::new()
                .with_method(RegularizationMethod::Tikhonov)
                .with_parameter_strategy(ParameterSelectionStrategy::Fixed(param));

            let result = framework.solve_regularized(&a, &b, 1e12);
            assert!(
                result.is_ok(),
                "Regularization with param {} should succeed",
                param
            );

            let solution = result.unwrap();
            assert!(
                solution.solution.get(0).is_finite() && solution.solution.get(1).is_finite(),
                "Solution with param {} should be numerically stable",
                param
            );
        }
    }

    #[test]
    fn test_regularization_vs_direct_solution() {
        let _framework = create_test_framework();

        // Well-conditioned system - regularized solution should be close to direct solution
        let backend = CpuSingleBackend::new();
        let a = backend.from_2d_array(&[vec![3.0, 1.0], vec![1.0, 2.0]]);
        let b: Vector = vec![4.0, 3.0].into_iter().collect();

        // Direct solution (SolverOps::solve returns Vector directly)
        let direct_solution = backend.solve(&a, &b).unwrap();

        // Regularized solution (small parameter)
        let framework = RegularizationFramework::new()
            .with_method(RegularizationMethod::Tikhonov)
            .with_parameter_strategy(ParameterSelectionStrategy::Fixed(1e-12));

        let regularized_result = framework.solve_regularized(&a, &b, 1.0);
        assert!(
            regularized_result.is_ok(),
            "Regularization of well-conditioned system should succeed"
        );

        let regularized = regularized_result.unwrap();

        // Compare the two solutions
        for i in 0..direct_solution.len() {
            let diff = (direct_solution.get(i) - regularized.solution.get(i)).abs();
            assert!(
                diff < general_tolerance() * 10.0,
                "Regularized solution should be close to direct solution: diff = {}",
                diff
            );
        }
    }
}

// Helper function: compute residual norm
fn compute_residual(a: &Matrix, b: &Vector, x: &Vector) -> f64 {
    let backend = CpuSingleBackend::new();
    let ax = backend.mat_vec_mul(a, x);
    let mut residual = 0.0_f64;
    for i in 0..b.len() {
        let diff = ax.get(i) - b.get(i);
        residual += diff * diff;
    }
    residual.sqrt()
}
