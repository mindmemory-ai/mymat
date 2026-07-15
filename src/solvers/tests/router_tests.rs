use crate::backends::cpu_single::CpuSingleBackend;
use crate::solvers::analysis::MatrixAnalyzer;
use crate::solvers::direct::*;
use crate::solvers::interfaces::*;
use crate::solvers::iterative::*;
use crate::solvers::router::*;
use crate::utils::numerical_precision::*;
use crate::{DataOps, Matrix, Vector};

#[cfg(test)]
mod solver_router_tests {
    use super::*;

    fn create_test_router() -> SolverRouter {
        // SolverRouter::new() creates solvers internally
        SolverRouter::new()
    }

    #[test]
    fn test_solver_router_initialization() {
        let backend = CpuSingleBackend::new();
        let router = create_test_router();

        // Verify router can analyze a matrix and find compatible solvers
        let matrix = backend.from_2d_array(&[
            vec![4.0, 2.0, 1.0],
            vec![2.0, 5.0, 0.5],
            vec![1.0, 0.5, 3.0],
        ]);

        let compatible = router.get_compatible_solvers(&matrix);
        assert!(
            compatible.is_ok(),
            "Should be able to find compatible solvers"
        );

        let solvers = compatible.unwrap();
        assert!(
            solvers.len() >= 4,
            "Should find at least 4 compatible solvers, got {}",
            solvers.len()
        );
    }

    #[test]
    fn test_automatic_solver_selection_spd() {
        let backend = CpuSingleBackend::new();
        let router = create_test_router();

        // Symmetric positive definite matrix
        let spd_matrix = backend.from_2d_array(&[
            vec![4.0, 2.0, 1.0],
            vec![2.0, 5.0, 0.5],
            vec![1.0, 0.5, 3.0],
        ]);
        let b: Vector = vec![7.0, 8.5, 5.5].into_iter().collect();

        let result = router.solve(&spd_matrix, &b);

        assert!(result.is_ok(), "Should be able to solve SPD matrix");
    }

    #[test]
    fn test_automatic_solver_selection_general() {
        let backend = CpuSingleBackend::new();
        let router = create_test_router();

        // General nonsymmetric matrix
        let general_matrix = backend.from_2d_array(&[
            vec![3.0, 2.0, -1.0],
            vec![1.0, -3.0, 2.0],
            vec![-1.0, 2.0, 4.0],
        ]);
        let b: Vector = vec![7.0, 8.5, 5.5].into_iter().collect();

        let result = router.solve(&general_matrix, &b);

        assert!(result.is_ok(), "Should be able to solve general matrix");
    }

    #[test]
    fn test_automatic_solver_selection_ill_conditioned() {
        let backend = CpuSingleBackend::new();
        let router = create_test_router();

        // Ill-conditioned matrix
        let ill_conditioned =
            backend.from_2d_array(&[vec![1.0, 1.0], vec![1.0_f64, 1.0_f64 + 1e-12_f64]]);
        let b: Vector = vec![2.0, 2.0 + 1e-12].into_iter().collect();

        let result = router.solve(&ill_conditioned, &b);

        assert!(
            result.is_ok(),
            "Should be able to solve ill-conditioned matrix"
        );
    }

    #[test]
    fn test_automatic_solver_selection_overdetermined() {
        let backend = CpuSingleBackend::new();
        let router = create_test_router();

        // Overdetermined system (m > n)
        let overdetermined =
            backend.from_2d_array(&[vec![1.0, 2.0], vec![3.0, 4.0], vec![5.0, 6.0]]);
        let b: Vector = vec![3.0, 7.0, 11.0].into_iter().collect();

        let result = router.solve(&overdetermined, &b);

        assert!(
            result.is_ok(),
            "Should be able to solve overdetermined system"
        );
    }

    #[test]
    fn test_automatic_solver_selection_underdetermined() {
        let backend = CpuSingleBackend::new();
        let router = create_test_router();

        // Underdetermined system (m < n)
        let underdetermined = backend.from_2d_array(&[vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]);
        let b: Vector = vec![14.0, 32.0].into_iter().collect();

        let result = router.solve(&underdetermined, &b);

        assert!(
            result.is_ok(),
            "Should be able to solve underdetermined system"
        );
    }

    #[test]
    fn test_user_preferences_stability_priority() {
        let backend = CpuSingleBackend::new();
        let router = create_test_router();

        let matrix = backend.from_2d_array(&[vec![2.0, 1.0], vec![1.0, 2.0]]);
        let b: Vector = vec![3.0, 3.0].into_iter().collect();

        let mut prefs = SolverPreferences::default();
        prefs.priority = Priority::Stability;

        let router = router.with_preferences(prefs);

        // Solve should succeed with stability priority
        let result = router.solve(&matrix, &b);
        assert!(result.is_ok(), "Should solve with stability priority");
    }

    #[test]
    fn test_user_preferences_speed_priority() {
        let backend = CpuSingleBackend::new();
        let router = create_test_router();

        let matrix = backend.from_2d_array(&[
            vec![4.0, 2.0, 1.0],
            vec![2.0, 5.0, 0.5],
            vec![1.0, 0.5, 3.0],
        ]);
        let b: Vector = vec![7.0, 8.5, 5.5].into_iter().collect();

        let mut prefs = SolverPreferences::default();
        prefs.priority = Priority::Speed;

        let router = router.with_preferences(prefs);

        // Solve should succeed with speed priority
        let result = router.solve(&matrix, &b);
        assert!(result.is_ok(), "Should solve with speed priority");
    }

    #[test]
    fn test_solver_compatibility_check() {
        let backend = CpuSingleBackend::new();
        let router = create_test_router();

        // Symmetric positive definite matrix
        let spd_matrix = backend.from_2d_array(&[vec![4.0, 1.0], vec![1.0, 3.0]]);

        let compatible = router.get_compatible_solvers(&spd_matrix);
        assert!(
            compatible.is_ok(),
            "Should get compatible solvers for SPD matrix"
        );

        let solvers = compatible.unwrap();
        // Should include Cholesky for SPD matrix
        assert!(
            solvers.contains(&SolverType::Direct(DirectSolverType::Cholesky)),
            "SPD matrix should be compatible with Cholesky"
        );

        // Nonsymmetric matrix
        let nonsymmetric = backend.from_2d_array(&[vec![1.0, 2.0], vec![3.0, 4.0]]);

        let non_compatible = router.get_compatible_solvers(&nonsymmetric);
        assert!(
            non_compatible.is_ok(),
            "Should get compatible solvers for nonsymmetric matrix"
        );
    }

    #[test]
    fn test_solver_recommendation() {
        let backend = CpuSingleBackend::new();
        let router = create_test_router();

        let matrix = backend.from_2d_array(&[
            vec![1.0, 2.0, 3.0],
            vec![4.0, 5.0, 6.0],
            vec![7.0, 8.0, 9.0],
        ]);

        // recommend_solver returns Result<SolverRecommendation, SolverError>
        let recommendation = router.recommend_solver(&matrix);

        assert!(
            recommendation.is_ok(),
            "Should provide solver recommendation"
        );
        let rec = recommendation.unwrap();

        assert!(
            rec.confidence > 0.0,
            "Should have recommendation confidence: {}",
            rec.confidence
        );
        assert!(!rec.explanation.is_empty(), "Should provide explanation");
        assert!(
            !rec.alternatives.is_empty(),
            "Should provide alternative solvers"
        );
    }

    #[test]
    fn test_custom_selection_strategy() {
        let backend = CpuSingleBackend::new();
        let mut router = SolverRouter::new();

        // Create custom selection strategy: always select SVD
        struct AlwaysSVDStrategy;
        impl SelectionStrategy for AlwaysSVDStrategy {
            fn select_solver(
                &self,
                _analysis: &MatrixAnalysis,
                _prefs: &SolverPreferences,
            ) -> Result<SolverChoice, SolverError> {
                Ok(SolverChoice::DirectSVD)
            }
        }

        let router = router.with_selection_strategy(Box::new(AlwaysSVDStrategy));

        let matrix = backend.from_2d_array(&[vec![1.0, 0.0], vec![0.0, 1.0]]);
        let b: Vector = vec![1.0, 1.0].into_iter().collect();

        let result = router.solve(&matrix, &b);

        assert!(result.is_ok(), "Custom strategy solve should succeed");
    }
}

#[cfg(test)]
mod default_selection_strategy_tests {
    use super::*;

    #[test]
    fn test_default_strategy_spd_detection() {
        let backend = CpuSingleBackend::new();
        let strategy = DefaultSelectionStrategy::new();
        let analyzer = MatrixAnalyzer::new();

        let spd_matrix = backend.from_2d_array(&[
            vec![4.0, 1.0, 1.0],
            vec![1.0, 3.0, 0.5],
            vec![1.0, 0.5, 2.0],
        ]);

        let analysis = analyzer.analyze(&spd_matrix).unwrap();
        let recommendation = strategy.select_solver(&analysis, &SolverPreferences::default());

        assert!(
            recommendation.is_ok(),
            "Should provide recommendation for SPD matrix"
        );
        let choice = recommendation.unwrap();

        // Default strategy should recommend Cholesky for SPD matrix
        assert!(
            matches!(choice, SolverChoice::DirectCholesky),
            "Default strategy should recommend Cholesky for SPD matrix, got {:?}",
            choice
        );
    }

    #[test]
    fn test_default_strategy_size_based_selection() {
        let backend = CpuSingleBackend::new();
        let strategy = DefaultSelectionStrategy::new();
        let analyzer = MatrixAnalyzer::new();

        // Small matrix
        let small_matrix = backend.from_2d_array(&[vec![2.0, 1.0], vec![1.0, 3.0]]);

        let small_analysis = analyzer.analyze(&small_matrix).unwrap();
        let small_rec = strategy.select_solver(&small_analysis, &SolverPreferences::default());

        assert!(
            small_rec.is_ok(),
            "Should provide recommendation for small matrix"
        );

        // For small matrices, should prefer direct methods
        let choice = small_rec.unwrap();
        assert!(
            matches!(choice.to_solver_type(), SolverType::Direct(_)),
            "Small matrix should recommend direct method, got {:?}",
            choice
        );
    }

    #[test]
    fn test_default_strategy_condition_based_selection() {
        let backend = CpuSingleBackend::new();
        let strategy = DefaultSelectionStrategy::new();
        let analyzer = MatrixAnalyzer::new();

        // Ill-conditioned matrix
        let ill_matrix =
            backend.from_2d_array(&[vec![1.0, 1.0], vec![1.0_f64, 1.0_f64 + 1e-15_f64]]);

        let ill_analysis = analyzer.analyze(&ill_matrix).unwrap();
        let ill_rec = strategy.select_solver(&ill_analysis, &SolverPreferences::default());

        assert!(
            ill_rec.is_ok(),
            "Should provide recommendation for ill-conditioned matrix"
        );
        let choice = ill_rec.unwrap();

        // Ill-conditioned matrices should prefer SVD
        assert!(
            matches!(choice, SolverChoice::DirectSVD),
            "Ill-conditioned matrix should recommend SVD, got {:?}",
            choice
        );
    }
}
