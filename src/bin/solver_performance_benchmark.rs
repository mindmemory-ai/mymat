#!/usr/bin/env cargo run --bin solver_performance_benchmark
#![allow(clippy::needless_range_loop, clippy::type_complexity)]

//! MyMat新架构求解器性能基准测试
//!
//! 本程序对重构后的模块化求解器系统进行全面的性能评估，
//! 包括直接求解器、迭代求解器、智能路由和正则化框架的性能表现。
//!
//! 运行方式：
//! ```bash
//! cargo run --bin solver_performance_benchmark
//! ```

use mymat::backends::CpuSingleBackend;
use mymat::solvers::direct::*;
use mymat::solvers::iterative::*;
use mymat::solvers::regularization::*;
use mymat::solvers::*;
use mymat::{BasicOps, DataOps, Matrix, Vector};
use std::collections::HashMap;
use std::time::Instant;

#[derive(Debug, Clone)]
struct BenchmarkResult {
    solver_name: String,
    matrix_type: String,
    size: usize,
    #[allow(dead_code)]
    solve_time_ms: f64,
    #[allow(dead_code)]
    setup_time_ms: f64,
    total_time_ms: f64,
    residual: f64,
    success: bool,
    flops_estimate: u64,
    memory_mb: f64,
}

#[derive(Debug)]
struct BenchmarkSuite {
    results: Vec<BenchmarkResult>,
    backend: CpuSingleBackend,
}

impl BenchmarkSuite {
    fn new() -> Self {
        Self {
            results: Vec::new(),
            backend: CpuSingleBackend::new(),
        }
    }

    /// 直接求解器性能基准测试
    fn benchmark_direct_solvers(&mut self) {
        println!("🚀 直接求解器性能基准测试");
        println!("{}", "=".repeat(60));

        let test_sizes = vec![10, 20, 50, 100];
        let solver_configs: Vec<(&str, Box<dyn Fn() -> Box<dyn LinearSystemSolver<f64>>>)> = vec![
            (
                "LU",
                Box::new(|| Box::new(LUDirectSolver::new()) as Box<dyn LinearSystemSolver<f64>>),
            ),
            (
                "QR",
                Box::new(|| Box::new(QRDirectSolver::new()) as Box<dyn LinearSystemSolver<f64>>),
            ),
            (
                "SVD",
                Box::new(|| Box::new(SVDDirectSolver::new()) as Box<dyn LinearSystemSolver<f64>>),
            ),
            (
                "Cholesky",
                Box::new(|| {
                    Box::new(CholeskyDirectSolver::new()) as Box<dyn LinearSystemSolver<f64>>
                }),
            ),
        ];

        for size in test_sizes {
            println!("\n📏 测试矩阵大小: {}x{}", size, size);

            // 生成测试矩阵
            let (well_conditioned, b_wc) = self.generate_well_conditioned_system(size);
            let (spd_matrix, b_spd) = self.generate_spd_system(size);
            let (ill_conditioned, b_ill) = self.generate_ill_conditioned_system(size);

            let test_cases = vec![
                ("Well-conditioned", &well_conditioned, &b_wc),
                ("SPD", &spd_matrix, &b_spd),
                ("Ill-conditioned", &ill_conditioned, &b_ill),
            ];

            for (solver_name, solver_factory) in &solver_configs {
                for (matrix_type, matrix, b) in &test_cases {
                    // 跳过不兼容的组合
                    if *solver_name == "Cholesky" && *matrix_type != "SPD" {
                        continue;
                    }

                    let mut solver = solver_factory();
                    let result = self.benchmark_single_solver(
                        solver.as_mut(),
                        solver_name,
                        matrix_type,
                        matrix,
                        b,
                        size,
                    );
                    self.results.push(result);
                }
            }
        }
    }

    /// 迭代求解器性能基准测试
    fn benchmark_iterative_solvers(&mut self) {
        println!("\n🔄 迭代求解器性能基准测试");
        println!("{}", "=".repeat(60));

        let test_sizes = vec![50, 100, 200];
        let solver_configs: Vec<(&str, Box<dyn Fn() -> Box<dyn LinearSystemSolver<f64>>>)> = vec![
            (
                "CG",
                Box::new(|| {
                    Box::new(ConjugateGradientSolver::new()) as Box<dyn LinearSystemSolver<f64>>
                }),
            ),
            (
                "GMRES",
                Box::new(|| Box::new(GMRESSolver::new()) as Box<dyn LinearSystemSolver<f64>>),
            ),
            (
                "BiCGStab",
                Box::new(|| Box::new(BiCGStabSolver::new()) as Box<dyn LinearSystemSolver<f64>>),
            ),
        ];

        for size in test_sizes {
            println!("\n📏 测试矩阵大小: {}x{}", size, size);

            // 生成适合迭代求解的测试矩阵
            let (sparse_matrix, b_sparse) = self.generate_sparse_system(size);
            let (spd_matrix, b_spd) = self.generate_spd_system(size);
            let (general_matrix, b_general) = self.generate_general_system(size);

            let test_cases = vec![
                ("Sparse", &sparse_matrix, &b_sparse),
                ("SPD", &spd_matrix, &b_spd),
                ("General", &general_matrix, &b_general),
            ];

            for (solver_name, solver_factory) in &solver_configs {
                for (matrix_type, matrix, b) in &test_cases {
                    // 跳过不兼容的组合
                    if *solver_name == "CG" && *matrix_type != "SPD" {
                        continue;
                    }

                    let mut solver = solver_factory();
                    let result = self.benchmark_single_solver(
                        solver.as_mut(),
                        solver_name,
                        matrix_type,
                        matrix,
                        b,
                        size,
                    );
                    self.results.push(result);
                }
            }
        }
    }

    /// 智能路由性能基准测试
    fn benchmark_solver_router(&mut self) {
        println!("\n🧠 智能路由器性能基准测试");
        println!("{}", "=".repeat(60));

        // SolverRouter now automatically includes all solvers
        let router = SolverRouter::new();

        let test_sizes = vec![20, 50, 100];

        for size in test_sizes {
            println!("\n📏 智能路由测试 - 矩阵大小: {}x{}", size, size);

            // 生成各种类型的测试矩阵
            let test_matrices = vec![
                ("SPD", self.generate_spd_system(size)),
                ("General", self.generate_general_system(size)),
                (
                    "Ill-conditioned",
                    self.generate_ill_conditioned_system(size),
                ),
                ("Sparse", self.generate_sparse_system(size)),
            ];

            for (matrix_type, (matrix, b)) in test_matrices {
                let start_solve = Instant::now();

                // Use direct solve method as API has changed
                let solve_result = router.solve(&matrix, &b);
                let solve_time = start_solve.elapsed();

                let success = solve_result.is_ok();
                let residual = if success {
                    let solution = solve_result.unwrap();
                    self.compute_residual(&matrix, &b, &solution.solution)
                } else {
                    f64::INFINITY
                };

                let result = BenchmarkResult {
                    solver_name: "Router".to_string(),
                    matrix_type: matrix_type.to_string(),
                    size,
                    solve_time_ms: solve_time.as_secs_f64() * 1000.0,
                    setup_time_ms: 0.0,
                    total_time_ms: solve_time.as_secs_f64() * 1000.0,
                    residual,
                    success,
                    flops_estimate: 0,
                    memory_mb: 0.0,
                };
                self.results.push(result);

                if success {
                    println!(
                        "    ✅ 求解成功 - 残差: {:.2e}, 时间: {:.2}ms",
                        residual,
                        solve_time.as_secs_f64() * 1000.0
                    );
                } else {
                    println!("    ❌ 求解失败");
                }
            }
        }
    }

    /// 正则化框架性能基准测试
    fn benchmark_regularization_framework(&mut self) {
        println!("\n🔧 正则化框架性能基准测试");
        println!("{}", "=".repeat(60));

        let test_sizes = vec![20, 50, 100];
        let regularization_methods = vec![
            ("Tikhonov", RegularizationMethod::Tikhonov),
            ("TruncatedSVD", RegularizationMethod::TruncatedSVD),
            ("DiagonalShift", RegularizationMethod::DiagonalShift),
        ];

        for size in test_sizes {
            println!("\n📏 正则化测试 - 矩阵大小: {}x{}", size, size);

            // 生成病态和秩缺失系统
            let (ill_matrix, b_ill) = self.generate_ill_conditioned_system(size);
            let (rank_def_matrix, b_rank) = self.generate_rank_deficient_system(size);

            let test_cases = vec![
                ("Ill-conditioned", &ill_matrix, &b_ill),
                ("Rank-deficient", &rank_def_matrix, &b_rank),
            ];

            for (method_name, method) in &regularization_methods {
                for (matrix_type, matrix, b) in &test_cases {
                    let framework = RegularizationFramework::new();
                    let config = framework.with_method(*method);

                    let start_time = Instant::now();
                    let result = config.solve_regularized(matrix, b, 1e12);
                    let total_time = start_time.elapsed();

                    let success = result.is_ok();
                    let residual = if success {
                        let solution = result.unwrap().solution;
                        self.compute_residual(matrix, b, &solution)
                    } else {
                        f64::INFINITY
                    };

                    println!(
                        "    📊 {}正则化 + {}矩阵: {} (残差: {:.2e}, 时间: {:.2}ms)",
                        method_name,
                        matrix_type,
                        if success { "✅" } else { "❌" },
                        residual,
                        total_time.as_secs_f64() * 1000.0
                    );

                    let bench_result = BenchmarkResult {
                        solver_name: format!("Reg-{}", method_name),
                        matrix_type: matrix_type.to_string(),
                        size,
                        solve_time_ms: total_time.as_secs_f64() * 1000.0,
                        setup_time_ms: 0.0,
                        total_time_ms: total_time.as_secs_f64() * 1000.0,
                        residual,
                        success,
                        flops_estimate: (size * size * size) as u64, // 估计值
                        memory_mb: (size * size * 8) as f64 / (1024.0 * 1024.0),
                    };
                    self.results.push(bench_result);
                }
            }
        }
    }

    /// 执行单个求解器基准测试
    fn benchmark_single_solver(
        &self,
        solver: &mut dyn LinearSystemSolver<f64>,
        solver_name: &str,
        matrix_type: &str,
        matrix: &Matrix,
        b: &Vector,
        size: usize,
    ) -> BenchmarkResult {
        let start_time = Instant::now();
        let result = solver.solve(matrix, b);
        let total_time = start_time.elapsed();

        let success = result.is_ok();
        let residual = if success {
            let solution = result.unwrap().solution;
            self.compute_residual(matrix, b, &solution)
        } else {
            f64::INFINITY
        };

        let flops_estimate = match solver_name {
            "LU" | "Cholesky" => ((size * size * size) as f64 * 2.0 / 3.0) as u64,
            "QR" => ((size * size * size) as f64 * 4.0 / 3.0) as u64,
            "SVD" => ((size * size * size) as f64 * 8.0) as u64,
            _ => (size * size * 100) as u64, // 迭代求解器估计值
        };

        let memory_mb = (size * size * 8) as f64 / (1024.0 * 1024.0);

        let status = if success { "✅" } else { "❌" };
        println!(
            "  📊 {} + {}: {} (残差: {:.2e}, 时间: {:.3}ms)",
            solver_name,
            matrix_type,
            status,
            residual,
            total_time.as_secs_f64() * 1000.0
        );

        BenchmarkResult {
            solver_name: solver_name.to_string(),
            matrix_type: matrix_type.to_string(),
            size,
            solve_time_ms: total_time.as_secs_f64() * 1000.0,
            setup_time_ms: 0.0,
            total_time_ms: total_time.as_secs_f64() * 1000.0,
            residual,
            success,
            flops_estimate,
            memory_mb,
        }
    }

    /// 生成性能分析报告
    fn generate_performance_report(&self) {
        println!("\n📊 MyMat新架构性能分析报告");
        println!("{}", "=".repeat(80));

        let successful_results: Vec<_> = self.results.iter().filter(|r| r.success).collect();

        println!("\n🎯 整体成功率:");
        println!("  总测试数: {}", self.results.len());
        println!("  成功测试数: {}", successful_results.len());
        println!(
            "  成功率: {:.1}%",
            (successful_results.len() as f64 / self.results.len() as f64) * 100.0
        );

        // 按求解器类型分析
        println!("\n🔍 求解器性能分析:");
        let mut solver_stats: HashMap<String, Vec<&BenchmarkResult>> = HashMap::new();
        for result in &successful_results {
            solver_stats
                .entry(result.solver_name.clone())
                .or_default()
                .push(result);
        }

        for (solver_name, results) in solver_stats {
            if results.is_empty() {
                continue;
            }

            let avg_time: f64 =
                results.iter().map(|r| r.total_time_ms).sum::<f64>() / results.len() as f64;
            let avg_residual: f64 =
                results.iter().map(|r| r.residual.log10()).sum::<f64>() / results.len() as f64;
            let success_rate = results.len() as f64
                / self
                    .results
                    .iter()
                    .filter(|r| r.solver_name == solver_name)
                    .count() as f64
                * 100.0;

            println!(
                "  {}: 成功率{:.1}%, 平均时间{:.2}ms, 平均精度10^{:.1}",
                solver_name, success_rate, avg_time, avg_residual
            );
        }

        // 按矩阵类型分析
        println!("\n📈 矩阵类型性能分析:");
        let mut matrix_stats: HashMap<String, Vec<&BenchmarkResult>> = HashMap::new();
        for result in &successful_results {
            matrix_stats
                .entry(result.matrix_type.clone())
                .or_default()
                .push(result);
        }

        for (matrix_type, results) in matrix_stats {
            if results.is_empty() {
                continue;
            }

            let avg_time: f64 =
                results.iter().map(|r| r.total_time_ms).sum::<f64>() / results.len() as f64;
            let best_residual: f64 = results
                .iter()
                .map(|r| r.residual)
                .fold(f64::INFINITY, f64::min);

            println!(
                "  {}: 平均时间{:.2}ms, 最佳精度{:.2e}",
                matrix_type, avg_time, best_residual
            );
        }

        // 规模可扩展性分析
        println!("\n📏 规模可扩展性分析:");
        let mut size_stats: HashMap<usize, Vec<&BenchmarkResult>> = HashMap::new();
        for result in &successful_results {
            size_stats.entry(result.size).or_default().push(result);
        }

        let mut sizes: Vec<_> = size_stats.keys().cloned().collect();
        sizes.sort();

        for size in sizes {
            if let Some(results) = size_stats.get(&size) {
                let avg_time: f64 =
                    results.iter().map(|r| r.total_time_ms).sum::<f64>() / results.len() as f64;
                let total_flops: u64 = results.iter().map(|r| r.flops_estimate).sum();
                let avg_memory: f64 =
                    results.iter().map(|r| r.memory_mb).sum::<f64>() / results.len() as f64;

                println!(
                    "  {}x{}: 平均时间{:.2}ms, 估计FLOPS{:.0}M, 平均内存{:.2}MB",
                    size,
                    size,
                    avg_time,
                    total_flops as f64 / 1e6,
                    avg_memory
                );
            }
        }

        println!("\n🎉 新架构性能测试完成！");
    }

    // 测试矩阵生成方法
    fn generate_well_conditioned_system(&self, size: usize) -> (Matrix, Vector) {
        let mut matrix_data = vec![vec![0.0; size]; size];
        for i in 0..size {
            matrix_data[i][i] = (i + 2) as f64;
            if i > 0 {
                matrix_data[i][i - 1] = 0.5;
            }
            if i < size - 1 {
                matrix_data[i][i + 1] = 0.5;
            }
        }
        let matrix = self.backend.from_2d_array(&matrix_data);
        let b = self
            .backend
            .vector((0..size).map(|i| (i + 1) as f64).collect());
        (matrix, b)
    }

    fn generate_spd_system(&self, size: usize) -> (Matrix, Vector) {
        let mut matrix_data = vec![vec![0.0; size]; size];
        for i in 0..size {
            matrix_data[i][i] = (size + i + 1) as f64;
            for j in 0..i {
                let val = 1.0 / ((i + j + 2) as f64);
                matrix_data[i][j] = val;
                matrix_data[j][i] = val;
            }
        }
        let matrix = self.backend.from_2d_array(&matrix_data);
        let b = self.backend.vector((0..size).map(|_| 1.0).collect());
        (matrix, b)
    }

    fn generate_ill_conditioned_system(&self, size: usize) -> (Matrix, Vector) {
        let mut matrix_data = vec![vec![0.0; size]; size];
        for i in 0..size {
            matrix_data[i][i] = if i == 0 { 1.0 } else { 1e-8 };
            if i > 0 {
                matrix_data[i][i - 1] = 1.0;
            }
        }
        let matrix = self.backend.from_2d_array(&matrix_data);
        let b = self.backend.vector((0..size).map(|_| 1.0).collect());
        (matrix, b)
    }

    fn generate_sparse_system(&self, size: usize) -> (Matrix, Vector) {
        let mut matrix_data = vec![vec![0.0; size]; size];
        for i in 0..size {
            matrix_data[i][i] = 4.0;
            if i > 0 {
                matrix_data[i][i - 1] = -1.0;
            }
            if i < size - 1 {
                matrix_data[i][i + 1] = -1.0;
            }
        }
        let matrix = self.backend.from_2d_array(&matrix_data);
        let b = self.backend.vector((0..size).map(|_| 1.0).collect());
        (matrix, b)
    }

    fn generate_general_system(&self, size: usize) -> (Matrix, Vector) {
        let mut matrix_data = vec![vec![0.0; size]; size];
        for i in 0..size {
            for j in 0..size {
                matrix_data[i][j] = ((i * size + j + 1) as f64).sin() + (i + 1) as f64;
            }
        }
        let matrix = self.backend.from_2d_array(&matrix_data);
        let b = self
            .backend
            .vector((0..size).map(|i| (i + 1) as f64).collect());
        (matrix, b)
    }

    fn generate_rank_deficient_system(&self, size: usize) -> (Matrix, Vector) {
        let mut matrix_data = vec![vec![0.0; size]; size];
        for i in 0..size {
            for j in 0..size {
                matrix_data[i][j] = (i + 1) as f64 * (j + 1) as f64;
            }
        }
        let matrix = self.backend.from_2d_array(&matrix_data);
        let b = self.backend.vector(
            (0..size)
                .map(|i| (i + 1) as f64 * (size + 1) as f64)
                .collect(),
        );
        (matrix, b)
    }

    fn compute_residual(&self, a: &Matrix, b: &Vector, x: &Vector) -> f64 {
        let ax = self.backend.mat_vec_mul(a, x);
        let mut residual: f64 = 0.0;
        for i in 0..b.len {
            let diff = ax.get(i) - b.get(i);
            residual += diff * diff;
        }
        residual.sqrt()
    }
}

fn main() {
    println!("🚀 MyMat新架构求解器性能基准测试");
    println!("Version: 2.0.0 (模块化重构版本)");
    println!("{}", "=".repeat(80));

    let mut benchmark = BenchmarkSuite::new();

    let start_time = Instant::now();

    // 执行各种性能基准测试
    benchmark.benchmark_direct_solvers();
    benchmark.benchmark_iterative_solvers();
    benchmark.benchmark_solver_router();
    benchmark.benchmark_regularization_framework();

    let total_time = start_time.elapsed();

    // 生成综合性能报告
    benchmark.generate_performance_report();

    println!("\n⏱️ 总基准测试时间: {:.2}秒", total_time.as_secs_f64());
    println!("\n🎯 基准测试完成! 新架构性能数据已生成。");
}
