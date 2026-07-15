// MyMat求解器系统单元测试模块
//
// 本模块包含对重构后的模块化求解器系统的全面测试，
// 验证各个模块的正确性、数值稳定性和性能表现。

#[cfg(test)]
mod analysis_tests;
#[cfg(test)]
mod regularization_tests;
#[cfg(test)]
mod router_tests;

#[cfg(test)]
mod direct_solver_tests;

#[cfg(test)]
mod iterative_solver_tests;

#[cfg(test)]
mod integration_tests;

pub use crate::backends::cpu_single::{CpuSingleBackend, SolverOpsImpl};
pub use crate::utils::numerical_precision::*;
