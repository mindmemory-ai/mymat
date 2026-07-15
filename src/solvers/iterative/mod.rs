//! Iterative linear system solvers
//!
//! This module contains implementations of iterative methods for solving linear systems,
//! including conjugate gradient, GMRES, and other Krylov subspace methods.

pub mod bicgstab_solver;
pub mod cg_solver;
pub mod gmres_solver;

// Re-export for convenience
pub use bicgstab_solver::BiCGStabSolver;
pub use cg_solver::ConjugateGradientSolver;
pub use gmres_solver::GMRESSolver;
