//! Intelligent solver router for optimal solver selection

use crate::solvers::analysis::MatrixAnalyzer;
use crate::solvers::direct::*;
use crate::solvers::interfaces::*;
use crate::solvers::iterative::*;
use crate::Matrix;
use crate::Scalar;
use crate::Vector;

/// Condition number threshold for considering a matrix severely ill-conditioned.
const SEVERE_ILL_CONDITIONED: f64 = 1e12;

/// Condition number threshold for considering a matrix moderately ill-conditioned.
const MODERATE_ILL_CONDITIONED: f64 = 1e10;

/// Condition number upper bound for LU solver applicability.
const LU_MAX_CONDITION: f64 = 1e14;

/// Default size threshold for switching from direct to iterative methods.
const ITERATIVE_SIZE_THRESHOLD: usize = 1000;

/// Intelligent solver router that selects optimal solvers based on matrix analysis
pub struct SolverRouter<T: Scalar = f64> {
    /// Matrix analyzer for determining matrix properties
    analyzer: MatrixAnalyzer,
    /// Available direct solvers
    direct_solvers: DirectSolverCollection<T>,
    /// Available iterative solvers
    iterative_solvers: IterativeSolverCollection<T>,
    /// User preferences for solver selection
    preferences: SolverPreferences,
    /// Solver selection strategy
    selection_strategy: Box<dyn SelectionStrategy>,
}

/// Collection of available direct solvers
struct DirectSolverCollection<T: Scalar = f64> {
    lu_solver: LUDirectSolver<T>,
    qr_solver: QRDirectSolver<T>,
    svd_solver: SVDDirectSolver<T>,
    cholesky_solver: CholeskyDirectSolver<T>,
}

/// Collection of available iterative solvers
struct IterativeSolverCollection<T: Scalar = f64> {
    cg_solver: ConjugateGradientSolver<T>,
    gmres_solver: GMRESSolver<T>,
    bicgstab_solver: BiCGStabSolver<T>,
}

impl<T: Scalar + Send + Sync> SolverRouter<T> {
    pub fn new() -> Self {
        Self {
            analyzer: MatrixAnalyzer::new(),
            direct_solvers: DirectSolverCollection::new(),
            iterative_solvers: IterativeSolverCollection::new(),
            preferences: SolverPreferences::default(),
            selection_strategy: Box::new(DefaultSelectionStrategy::new()),
        }
    }

    pub fn with_preferences(mut self, preferences: SolverPreferences) -> Self {
        self.preferences = preferences;
        self
    }

    pub fn with_selection_strategy(mut self, strategy: Box<dyn SelectionStrategy>) -> Self {
        self.selection_strategy = strategy;
        self
    }

    /// Convert Matrix<T> to Matrix<f64> for analysis
    fn to_f64_matrix(matrix: &Matrix<T>) -> Matrix {
        Matrix::from_raw_parts(matrix.rows, matrix.cols,
            matrix.data.iter().map(|x| x.to_f64()).collect())
    }

    /// Route to the most appropriate solver based on matrix analysis
    pub fn solve(&self, matrix: &Matrix<T>, rhs: &Vector<T>) -> Result<SolverResult<T>, SolverError> {
        // Analyze in f64 space
        let a_f64 = Self::to_f64_matrix(matrix);
        let analysis = self.analyzer.analyze(&a_f64)?;

        // Select the best solver
        let solver_choice = self
            .selection_strategy
            .select_solver(&analysis, &self.preferences)?;

        // Execute the chosen solver (typed)
        use crate::solvers::interfaces::SolverChoice as InterfacesChoice;
        match solver_choice {
            InterfacesChoice::DirectLU => self.direct_solvers.lu_solver.solve(matrix, rhs),
            InterfacesChoice::DirectQR => self.direct_solvers.qr_solver.solve(matrix, rhs),
            InterfacesChoice::DirectSVD => self.direct_solvers.svd_solver.solve(matrix, rhs),
            InterfacesChoice::DirectCholesky => {
                self.direct_solvers.cholesky_solver.solve(matrix, rhs)
            }
            InterfacesChoice::IterativeCG => self.iterative_solvers.cg_solver.solve(matrix, rhs),
            InterfacesChoice::IterativeGMRES => {
                self.iterative_solvers.gmres_solver.solve(matrix, rhs)
            }
            InterfacesChoice::IterativeBiCGStab => {
                self.iterative_solvers.bicgstab_solver.solve(matrix, rhs)
            }
        }
    }

    /// Get available solvers for a given matrix
    pub fn get_compatible_solvers(&self, matrix: &Matrix<T>) -> Result<Vec<SolverType>, SolverError> {
        let a_f64 = Self::to_f64_matrix(matrix);
        let analysis = self.analyzer.analyze(&a_f64)?;
        let mut compatible_solvers = Vec::new();

        // Check direct solvers
        if self.direct_solvers.lu_solver.can_solve(&analysis) {
            compatible_solvers.push(SolverType::Direct(DirectSolverType::LU));
        }
        if self.direct_solvers.qr_solver.can_solve(&analysis) {
            compatible_solvers.push(SolverType::Direct(DirectSolverType::QR));
        }
        if self.direct_solvers.svd_solver.can_solve(&analysis) {
            compatible_solvers.push(SolverType::Direct(DirectSolverType::SVD));
        }
        if self.direct_solvers.cholesky_solver.can_solve(&analysis) {
            compatible_solvers.push(SolverType::Direct(DirectSolverType::Cholesky));
        }

        // Check iterative solvers
        if self.iterative_solvers.cg_solver.can_solve(&analysis) {
            compatible_solvers.push(SolverType::Iterative(IterativeSolverType::CG));
        }
        if self.iterative_solvers.gmres_solver.can_solve(&analysis) {
            compatible_solvers.push(SolverType::Iterative(IterativeSolverType::GMRES));
        }
        if self.iterative_solvers.bicgstab_solver.can_solve(&analysis) {
            compatible_solvers.push(SolverType::Iterative(IterativeSolverType::BiCGSTAB));
        }

        Ok(compatible_solvers)
    }

    /// Recommend solver with explanation
    pub fn recommend_solver(&self, matrix: &Matrix<T>) -> Result<SolverRecommendation, SolverError> {
        let a_f64 = Self::to_f64_matrix(matrix);
        let analysis = self.analyzer.analyze(&a_f64)?;
        let interfaces_choice = self
            .selection_strategy
            .select_solver(&analysis, &self.preferences)?;
        let compatible_solvers = self.get_compatible_solvers(matrix)?;

        let explanation = self.generate_recommendation_explanation(&analysis, &interfaces_choice);

        Ok(SolverRecommendation {
            choice: interfaces_choice.clone(),
            confidence: self.calculate_confidence_score(&analysis, &interfaces_choice),
            explanation,
            performance_estimate: self.estimate_performance(&analysis, &interfaces_choice),
            alternatives: compatible_solvers
                .into_iter()
                .map(SolverChoice::from_solver_type)
                .collect(),
        })
    }

    fn generate_recommendation_explanation(
        &self,
        analysis: &MatrixAnalysis,
        choice: &SolverChoice,
    ) -> String {
        let mut explanation = String::new();

        // Matrix characteristics
        let props = &analysis.basic_properties;
        explanation.push_str(&format!("Matrix: {}x{}", props.rows, props.cols));

        if analysis.structural_properties.is_symmetric {
            explanation.push_str(", symmetric");
        }

        if analysis.numerical_properties.condition_number > SEVERE_ILL_CONDITIONED {
            explanation.push_str(", ill-conditioned");
        }

        // Solver rationale
        explanation.push_str(". ");
        match choice {
            SolverChoice::DirectLU => {
                explanation.push_str(
                    "LU decomposition chosen for general square matrix with good conditioning",
                );
            }
            SolverChoice::DirectQR => {
                explanation.push_str("QR decomposition chosen for overdetermined system or when numerical stability is prioritized");
            }
            SolverChoice::DirectSVD => {
                explanation
                    .push_str("SVD chosen for rank-deficient or severely ill-conditioned matrix");
            }
            SolverChoice::DirectCholesky => {
                explanation.push_str(
                    "Cholesky decomposition chosen for symmetric positive definite matrix",
                );
            }
            SolverChoice::IterativeCG => {
                explanation.push_str(
                    "Conjugate Gradient chosen for large symmetric positive definite system",
                );
            }
            SolverChoice::IterativeGMRES => {
                explanation.push_str("GMRES chosen for large general nonsymmetric system");
            }
            SolverChoice::IterativeBiCGStab => {
                explanation
                    .push_str("BiCGStab chosen for large nonsymmetric system requiring stability");
            }
        }

        explanation
    }

    fn calculate_confidence_score(&self, analysis: &MatrixAnalysis, choice: &SolverChoice) -> f64 {
        let mut score: f64 = 0.8; // Base confidence

        // Adjust based on matrix properties
        if analysis.numerical_properties.condition_number > SEVERE_ILL_CONDITIONED {
            score -= 0.2; // Lower confidence for ill-conditioned matrices
        }

        if analysis.basic_properties.sparsity_ratio > 0.8 {
            score -= 0.1; // Lower confidence for very sparse matrices (not optimized yet)
        }

        // Adjust based on solver appropriateness
        match choice {
            SolverChoice::DirectSVD => {
                if analysis.numerical_properties.rank
                    < analysis
                        .basic_properties
                        .rows
                        .min(analysis.basic_properties.cols)
                {
                    score += 0.1; // SVD is great for rank-deficient matrices
                }
            }
            SolverChoice::DirectCholesky
                if analysis.structural_properties.is_symmetric => {
                    score += 0.1; // Cholesky is optimal for SPD matrices
                }
            _ => {}
        }

        score.clamp(0.1, 1.0)
    }

    fn estimate_performance(
        &self,
        analysis: &MatrixAnalysis,
        choice: &SolverChoice,
    ) -> PerformanceEstimate {
        let _solver_type = choice.to_solver_type();

        let complexity = match choice {
            SolverChoice::DirectLU => {
                let n = analysis.basic_properties.rows as f64;
                (2.0 / 3.0) * n * n * n
            }
            SolverChoice::DirectQR => {
                let m = analysis.basic_properties.rows as f64;
                let n = analysis.basic_properties.cols as f64;
                2.0 * n * n * (m - n / 3.0)
            }
            SolverChoice::DirectSVD => {
                let m = analysis.basic_properties.rows as f64;
                let n = analysis.basic_properties.cols as f64;
                let min_dim = m.min(n);
                4.0 * m * n * min_dim + 8.0 * min_dim * min_dim * min_dim
            }
            SolverChoice::DirectCholesky => {
                let n = analysis.basic_properties.rows as f64;
                n * n * n / 3.0
            }
            SolverChoice::IterativeCG
            | SolverChoice::IterativeGMRES
            | SolverChoice::IterativeBiCGStab => {
                let n = analysis.basic_properties.rows as f64;
                let condition_number = analysis.numerical_properties.condition_number;
                let expected_iterations = condition_number.sqrt().min(n);
                expected_iterations * n * n * 2.0
            }
        };

        let memory_estimate = match choice {
            SolverChoice::DirectLU | SolverChoice::DirectCholesky => {
                let n = analysis.basic_properties.rows;
                n * n * 8 * 2 // L and U matrices
            }
            SolverChoice::DirectQR => {
                let m = analysis.basic_properties.rows;
                let n = analysis.basic_properties.cols;
                (m * n + m * m) * 8 // Q and R matrices
            }
            SolverChoice::DirectSVD => {
                let m = analysis.basic_properties.rows;
                let n = analysis.basic_properties.cols;
                let min_dim = m.min(n);
                (m * min_dim + n * min_dim + min_dim) * 8 // U, V, and sigma
            }
            SolverChoice::IterativeCG => {
                let n = analysis.basic_properties.rows;
                n * 8 * 4 // x, r, p, Ap vectors
            }
            SolverChoice::IterativeGMRES => {
                let n = analysis.basic_properties.rows;
                n * 8 * 32 // Krylov subspace (assuming restart=30)
            }
            SolverChoice::IterativeBiCGStab => {
                let n = analysis.basic_properties.rows;
                n * 8 * 6 // Working vectors
            }
        };

        PerformanceEstimate {
            time_estimate: std::time::Duration::from_millis(
                (complexity / 1e9 * 1000.0) as u64,
            ),
            memory_estimate,
            stability_rating: if analysis.numerical_properties.condition_number
                > SEVERE_ILL_CONDITIONED
            {
                StabilityRating::Poor
            } else if analysis.numerical_properties.condition_number > 1e8 {
                StabilityRating::Fair
            } else {
                StabilityRating::Good
            },
            complexity: ComplexityEstimate {
                time_complexity: format!("O(n^{})", if complexity > 1e9 { 3.0 } else { 2.0 }),
                space_complexity: "O(n^2)".to_string(),
                scalability_rating: if complexity > 1e9 { 2 } else { 4 },
                parallel_efficiency: 0.7,
            },
        }
    }
}

/// Default solver selection strategy
pub struct DefaultSelectionStrategy {
    /// Size threshold for choosing iterative vs direct methods
    iterative_threshold: usize,
}

impl Default for DefaultSelectionStrategy {
    fn default() -> Self {
        Self::new()
    }
}

impl DefaultSelectionStrategy {
    pub fn new() -> Self {
        Self {
            iterative_threshold: ITERATIVE_SIZE_THRESHOLD,
        }
    }
}

impl SelectionStrategy for DefaultSelectionStrategy {
    fn select_solver(
        &self,
        analysis: &MatrixAnalysis,
        preferences: &SolverPreferences,
    ) -> Result<SolverChoice, SolverError> {
        let props = &analysis.basic_properties;
        let _struct_props = &analysis.structural_properties;
        let num_props = &analysis.numerical_properties;

        // Check user preferences first
        if let Some(preferred_type) = preferences.preferred_solver_types.first() {
            if let Some(choice) = self.try_preferred_solver(preferred_type, analysis) {
                return Ok(choice);
            }
        }

        // Handle special cases first
        if num_props.rank < props.rows.min(props.cols) {
            return Ok(SolverChoice::DirectSVD); // Rank-deficient
        }
        // Check for extremely ill-conditioned matrices
        if num_props.condition_number > SEVERE_ILL_CONDITIONED {
            return Ok(SolverChoice::DirectSVD); // Severely ill-conditioned
        }

        // Size-based decision: large matrices -> iterative methods
        if props.rows >= self.iterative_threshold {
            let choice = self.select_iterative_solver(analysis, preferences)?;
            return Ok(choice);
        }

        // Small to medium matrices -> direct methods
        let choice = self.select_direct_solver(analysis, preferences)?;
        Ok(choice)
    }
}

impl DefaultSelectionStrategy {
    fn try_preferred_solver(
        &self,
        preferred: &SolverType,
        analysis: &MatrixAnalysis,
    ) -> Option<SolverChoice> {
        let choice = SolverChoice::from_solver_type(*preferred);

        // Check if preferred solver is compatible
        match choice {
            SolverChoice::DirectLU => {
                if analysis.basic_properties.rows == analysis.basic_properties.cols
                    && analysis.numerical_properties.condition_number < LU_MAX_CONDITION
                {
                    Some(choice)
                } else {
                    None
                }
            }
            SolverChoice::DirectCholesky => {
                if analysis.structural_properties.is_symmetric
                    && analysis.structural_properties.is_positive_definite
                    && analysis.basic_properties.rows == analysis.basic_properties.cols
                {
                    Some(choice)
                } else {
                    None
                }
            }
            _ => Some(choice), // Other solvers are more flexible
        }
    }

    fn select_direct_solver(
        &self,
        analysis: &MatrixAnalysis,
        _preferences: &SolverPreferences,
    ) -> Result<SolverChoice, SolverError> {
        let props = &analysis.basic_properties;
        let struct_props = &analysis.structural_properties;
        let num_props = &analysis.numerical_properties;

        // Cholesky for symmetric positive definite
        if struct_props.is_symmetric
            && struct_props.is_positive_definite
            && props.rows == props.cols
            && num_props.condition_number < SEVERE_ILL_CONDITIONED
        {
            return Ok(SolverChoice::DirectCholesky);
        }

        // SVD for underdetermined systems (minimum-norm solution)
        if props.rows < props.cols {
            return Ok(SolverChoice::DirectSVD);
        }

        // QR for overdetermined systems
        if props.rows > props.cols {
            return Ok(SolverChoice::DirectQR);
        }

        // SVD for ill-conditioned or rank-deficient
        if num_props.condition_number > MODERATE_ILL_CONDITIONED
            || num_props.rank < props.rows.min(props.cols)
        {
            return Ok(SolverChoice::DirectSVD);
        }

        // LU for general square systems
        if props.rows == props.cols {
            return Ok(SolverChoice::DirectLU);
        }

        // Default to QR for rectangular systems
        Ok(SolverChoice::DirectQR)
    }

    fn select_iterative_solver(
        &self,
        analysis: &MatrixAnalysis,
        _preferences: &SolverPreferences,
    ) -> Result<SolverChoice, SolverError> {
        let struct_props = &analysis.structural_properties;
        let num_props = &analysis.numerical_properties;

        // CG for symmetric positive definite
        if struct_props.is_symmetric
            && struct_props.is_positive_definite
            && num_props.condition_number < SEVERE_ILL_CONDITIONED
        {
            return Ok(SolverChoice::IterativeCG);
        }

        // BiCGStab for general nonsymmetric (more stable than GMRES for some cases)
        if num_props.condition_number < MODERATE_ILL_CONDITIONED {
            return Ok(SolverChoice::IterativeBiCGStab);
        }

        // GMRES for difficult cases
        Ok(SolverChoice::IterativeGMRES)
    }
}

impl<T: Scalar + Send + Sync> DirectSolverCollection<T> {
    fn new() -> Self {
        Self {
            lu_solver: LUDirectSolver::new(),
            qr_solver: QRDirectSolver::new(),
            svd_solver: SVDDirectSolver::new(),
            cholesky_solver: CholeskyDirectSolver::new(),
        }
    }
}

impl<T: Scalar + Send + Sync> IterativeSolverCollection<T> {
    fn new() -> Self {
        Self {
            cg_solver: ConjugateGradientSolver::new(),
            gmres_solver: GMRESSolver::new(),
            bicgstab_solver: BiCGStabSolver::new(),
        }
    }
}

impl Default for SolverRouter {
    fn default() -> Self {
        Self::new()
    }
}
