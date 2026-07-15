use crate::backends::cpu_single::CpuSingleBackend;
use crate::solvers::direct::*;
use crate::solvers::interfaces::*;
use crate::utils::numerical_precision::*;
use crate::{DataOps, Matrix, Vector};

// Helper function to compute residual ||Ax - b||
fn compute_residual(backend: &CpuSingleBackend, a: &Matrix, b: &Vector, x: &Vector) -> f64 {
    use crate::BasicOps;
    let ax = backend.mat_vec_mul(a, x);
    let mut residual: f64 = 0.0;
    for i in 0..b.len() {
        let diff = ax.get(i) - b.get(i);
        residual += diff * diff;
    }
    residual.sqrt()
}

#[cfg(test)]
mod lu_solver_tests {
    use super::*;

    #[test]
    fn test_lu_solver_basic_system() {
        let backend = CpuSingleBackend::new();
        let solver = LUDirectSolver::new();

        // 创建测试系统 Ax = b, where x = [1, 2, 3]
        let a = backend.from_2d_array(&[
            vec![4.0, 1.0, 2.0],
            vec![1.0, 3.0, 1.0],
            vec![2.0, 1.0, 5.0],
        ]);
        let b = Vector::from_iter(vec![12.0, 10.0, 19.0]);

        let result = solver.solve(&a, &b);
        assert!(result.is_ok(), "LU求解应该成功");

        let solution: Vector<f64> = result.unwrap().solution;
        let expected = Vector::from_iter(vec![1.0, 2.0, 3.0]);

        // 验证解的精度
        for i in 0..solution.len() {
            assert!(
                (solution.get(i) - expected.get(i)).abs() < general_tolerance(),
                "解的第{}个元素精度不足: {} vs {}",
                i,
                solution.get(i),
                expected.get(i)
            );
        }
    }

    #[test]
    fn test_lu_solver_with_pivoting() {
        let backend = CpuSingleBackend::new();
        let solver = LUDirectSolver::new();

        // 创建需要主元选择的系统
        let a = backend.from_2d_array(&[vec![0.0001, 1.0], vec![1.0, 1.0]]);
        let b = Vector::from_iter(vec![1.0001, 2.0]);

        let result = solver.solve(&a, &b);
        assert!(result.is_ok(), "带主元的LU求解应该成功");

        let solution: SolverResult = result.unwrap();
        // 验证解的合理性 (不精确验证，只检查数值稳定性)
        assert!(
            solution.solution.get(0).is_finite() && solution.solution.get(1).is_finite(),
            "求解结果应该是有限数值"
        );
    }

    #[test]
    fn test_lu_solver_singular_matrix() {
        let backend = CpuSingleBackend::new();
        let solver = LUDirectSolver::new();

        // 创建奇异矩阵
        let a = backend.from_2d_array(&[vec![1.0, 2.0], vec![2.0, 4.0]]);
        let b = Vector::from_iter(vec![3.0, 6.0]);

        let result = solver.solve(&a, &b);
        match result {
            Err(SolverError::SingularMatrix) => {
                // 预期的错误类型
            }
            _ => panic!("奇异矩阵应该返回SingularMatrix错误"),
        }
    }
}

#[cfg(test)]
mod qr_solver_tests {
    use super::*;

    #[test]
    fn test_qr_solver_square_system() {
        let backend = CpuSingleBackend::new();
        let solver = QRDirectSolver::new();

        let a = backend.from_2d_array(&[
            vec![1.0, 2.0, 1.0],
            vec![2.0, 1.0, 3.0],
            vec![3.0, 4.0, 2.0],
        ]);
        let b = Vector::from_iter(vec![14.0, 32.0, 53.0]);

        let result = solver.solve(&a, &b);
        assert!(result.is_ok(), "QR求解应该成功");

        let solution: SolverResult = result.unwrap();
        assert!(solution.solution.len() == 3, "解的维度应该正确");

        // 验证残差
        let residual = compute_residual(&backend, &a, &b, &solution.solution);
        assert!(
            residual < general_tolerance() * 10.0,
            "残差应该小于容许值: {}",
            residual
        );
    }

    #[test]
    fn test_qr_solver_overdetermined_system() {
        let backend = CpuSingleBackend::new();
        let solver = QRDirectSolver::new();

        // 超定系统 (4x3)
        let a = backend.from_2d_array(&[
            vec![1.0, 2.0, 1.0],
            vec![2.0, 1.0, 3.0],
            vec![3.0, 4.0, 2.0],
            vec![1.0, 1.0, 1.0],
        ]);
        let b = Vector::from_iter(vec![14.0, 32.0, 50.0, 68.0]);

        let result = solver.solve(&a, &b);
        assert!(result.is_ok(), "超定系统QR求解应该成功");

        let solution: SolverResult = result.unwrap();
        assert!(solution.solution.len() == 3, "解的维度应该正确");
    }

    #[test]
    fn test_qr_solver_underdetermined_system() {
        let backend = CpuSingleBackend::new();
        let solver = QRDirectSolver::new();

        // 欠定系统 (2x3)
        let a = backend.from_2d_array(&[vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]);
        let b = Vector::from_iter(vec![14.0, 32.0]);

        let result = solver.solve(&a, &b);
        assert!(result.is_ok(), "欠定系统QR求解应该成功");

        let solution: SolverResult = result.unwrap();
        assert!(solution.solution.len() == 3, "解的维度应该正确");
    }
}

#[cfg(test)]
mod svd_solver_tests {
    use super::*;

    #[test]
    fn test_svd_solver_basic_system() {
        let backend = CpuSingleBackend::new();
        let solver = SVDDirectSolver::new();

        let a = backend.from_2d_array(&[vec![1.0, 2.0], vec![3.0, 4.0]]);
        let b = Vector::from_iter(vec![5.0, 4.0]);

        let result = solver.solve(&a, &b);
        assert!(result.is_ok(), "SVD求解应该成功");

        let solution: Vector<f64> = result.unwrap().solution;
        let expected = Vector::from_iter(vec![-6.0, 5.5]);

        for i in 0..solution.len() {
            assert!(
                (solution.get(i) - expected.get(i)).abs() < general_tolerance() * 10.0,
                "SVD解的精度不足: got {} expected {}",
                solution.get(i),
                expected.get(i)
            );
        }
    }

    #[test]
    fn test_svd_solver_rank_deficient() {
        let backend = CpuSingleBackend::new();
        let solver = SVDDirectSolver::new();

        // 奇异矩阵
        let a = backend.from_2d_array(&[vec![1.0, 2.0], vec![2.0, 4.0]]);
        let b = Vector::from_iter(vec![3.0, 6.0]);

        let result = solver.solve(&a, &b);
        assert!(result.is_ok(), "秩缺失系统SVD求解应该成功");

        let solution: SolverResult = result.unwrap();
        // 验证解满足系统（在数值容差内）
        // For rank-deficient systems, SVD computes minimum-norm solution
        let residual = compute_residual(&backend, &a, &b, &solution.solution);
        assert!(residual < 1e-8, "秩缺失系统的残差应该可接受: {}", residual);
    }

    #[test]
    fn test_svd_solver_ill_conditioned() {
        let backend = CpuSingleBackend::new();
        let solver = SVDDirectSolver::new();

        // 病态矩阵
        let a = backend.from_2d_array(&[vec![1.0, 1.0], vec![1.0, 1.0 + 1e-15]]);
        let b = Vector::from_iter(vec![2.0, 2.0 + 1e-12]);

        let result = solver.solve(&a, &b);
        assert!(result.is_ok(), "病态系统SVD求解应该成功");

        let solution: SolverResult = result.unwrap();
        assert!(
            solution.solution.get(0).is_finite() && solution.solution.get(1).is_finite(),
            "病态系统解应该是数值稳定的"
        );
    }
}

#[cfg(test)]
mod cholesky_solver_tests {
    use super::*;

    #[test]
    fn test_cholesky_solver_positive_definite() {
        let backend = CpuSingleBackend::new();
        let solver = CholeskyDirectSolver::new();

        // 对称正定矩阵
        let a = backend.from_2d_array(&[
            vec![4.0, 2.0, 1.0],
            vec![2.0, 3.0, 0.5],
            vec![1.0, 0.5, 2.0],
        ]);
        let b = Vector::from_iter(vec![11.0, 8.5, 6.0]);

        let result = solver.solve(&a, &b);
        assert!(result.is_ok(), "正定系统Cholesky求解应该成功");

        let solution: SolverResult = result.unwrap();
        let residual = compute_residual(&backend, &a, &b, &solution.solution);
        assert!(
            residual < general_tolerance() * 10.0,
            "Cholesky解的残差应该很小: {}",
            residual
        );
    }

    #[test]
    fn test_cholesky_solver_non_positive_definite() {
        let backend = CpuSingleBackend::new();
        let solver = CholeskyDirectSolver::new();

        // 非对称正定矩阵
        let a = backend.from_2d_array(&[vec![1.0, 2.0], vec![2.0, 1.0]]);
        let b = Vector::from_iter(vec![3.0, 4.0]);

        let result = solver.solve(&a, &b);
        match result {
            Err(SolverError::SingularMatrix) | Err(SolverError::NumericalInstability { .. }) => {
                // 预期的错误，或者回退到修正Cholesky
            }
            _ => panic!("非正定矩阵应该返回适当的错误或使用修正算法"),
        }
    }

    #[test]
    fn test_cholesky_solver_ill_conditioned_positive_definite() {
        let backend = CpuSingleBackend::new();
        let solver = CholeskyDirectSolver::new();

        // 病态对称正定矩阵
        let eps = 1e-15;
        let a = backend.from_2d_array(&[vec![1.0 + eps, 1.0], vec![1.0, 1.0 + eps]]);
        let b = Vector::from_iter(vec![1.0, eps]);

        let result = solver.solve(&a, &b);
        assert!(result.is_ok(), "病态正定系统Cholesky求解应该成功");

        let solution: SolverResult = result.unwrap();
        assert!(
            solution.solution.get(0).is_finite() && solution.solution.get(1).is_finite(),
            "病态正定系统解应该数值稳定"
        );
    }
}
