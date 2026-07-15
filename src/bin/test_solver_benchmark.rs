#!/usr/bin/env cargo run --bin test_solver_benchmark

//! 简化的MyMat Solvers测试程序
//! 用于验证solver benchmark comparison的基本功能

use mymat::solvers::direct::{
    CholeskyDirectSolver, LUDirectSolver, QRDirectSolver, SVDDirectSolver,
};
use mymat::solvers::interfaces::LinearSystemSolver;
use mymat::{Matrix, Vector};
use std::time::Instant;

fn main() {
    println!("🔬 MyMat Solvers基本功能测试");
    println!("{}", "=".repeat(50));

    // 测试矩阵
    let test_matrix = create_test_matrix();
    let test_vector = Vector::from_iter(vec![1.0, 2.0, 3.0]);

    println!("测试矩阵: 3x3");
    println!("测试向量: [1.0, 2.0, 3.0]");
    println!();

    // 测试LU求解器
    test_lu_solver(&test_matrix, &test_vector);

    // 测试QR求解器
    test_qr_solver(&test_matrix, &test_vector);

    // 测试SVD求解器
    test_svd_solver(&test_matrix, &test_vector);

    // 测试Cholesky求解器（正定矩阵）
    let pd_matrix = create_positive_definite_matrix();
    test_cholesky_solver(&pd_matrix, &test_vector);

    println!("\n✅ 所有测试完成！");
}

fn create_test_matrix() -> Matrix {
    let mut matrix = Matrix::new(3, 3);
    matrix.set(0, 0, 2.0);
    matrix.set(0, 1, 1.0);
    matrix.set(0, 2, 0.0);
    matrix.set(1, 0, 1.0);
    matrix.set(1, 1, 2.0);
    matrix.set(1, 2, 1.0);
    matrix.set(2, 0, 0.0);
    matrix.set(2, 1, 1.0);
    matrix.set(2, 2, 2.0);
    matrix
}

fn create_positive_definite_matrix() -> Matrix {
    let mut matrix = Matrix::new(3, 3);
    matrix.set(0, 0, 4.0);
    matrix.set(0, 1, 2.0);
    matrix.set(0, 2, 1.0);
    matrix.set(1, 0, 2.0);
    matrix.set(1, 1, 3.0);
    matrix.set(1, 2, 0.5);
    matrix.set(2, 0, 1.0);
    matrix.set(2, 1, 0.5);
    matrix.set(2, 2, 2.0);
    matrix
}

fn test_lu_solver(matrix: &Matrix, vector: &Vector) {
    print!("测试LU求解器... ");
    let start = Instant::now();
    let lu_solver = LUDirectSolver::new();

    match lu_solver.solve(matrix, vector) {
        Ok(result) => {
            let duration = start.elapsed();
            println!("✅ 成功 ({:.2}ms)", duration.as_millis());
            println!("  解向量长度: {}", result.solution.len());
            println!("  求解器类型: {}", result.solver_type);
        }
        Err(e) => {
            println!("❌ 失败: {:?}", e);
        }
    }
}

fn test_qr_solver(matrix: &Matrix, vector: &Vector) {
    print!("测试QR求解器... ");
    let start = Instant::now();
    let qr_solver = QRDirectSolver::new();

    match qr_solver.solve(matrix, vector) {
        Ok(result) => {
            let duration = start.elapsed();
            println!("✅ 成功 ({:.2}ms)", duration.as_millis());
            println!("  解向量长度: {}", result.solution.len());
            println!("  求解器类型: {}", result.solver_type);
        }
        Err(e) => {
            println!("❌ 失败: {:?}", e);
        }
    }
}

fn test_svd_solver(matrix: &Matrix, vector: &Vector) {
    print!("测试SVD求解器... ");
    let start = Instant::now();
    let svd_solver = SVDDirectSolver::new();

    match svd_solver.solve(matrix, vector) {
        Ok(result) => {
            let duration = start.elapsed();
            println!("✅ 成功 ({:.2}ms)", duration.as_millis());
            println!("  解向量长度: {}", result.solution.len());
            println!("  求解器类型: {}", result.solver_type);
        }
        Err(e) => {
            println!("❌ 失败: {:?}", e);
        }
    }
}

fn test_cholesky_solver(matrix: &Matrix, vector: &Vector) {
    print!("测试Cholesky求解器... ");
    let start = Instant::now();
    let cholesky_solver = CholeskyDirectSolver::new();

    match cholesky_solver.solve(matrix, vector) {
        Ok(result) => {
            let duration = start.elapsed();
            println!("✅ 成功 ({:.2}ms)", duration.as_millis());
            println!("  解向量长度: {}", result.solution.len());
            println!("  求解器类型: {}", result.solver_type);
        }
        Err(e) => {
            println!("❌ 失败: {:?}", e);
        }
    }
}
