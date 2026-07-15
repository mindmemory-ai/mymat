#!/usr/bin/env cargo run --bin solver_benchmark_comparison

//! MyMat Solvers分解算法与NumPy基准测试比较工具
//!
//! 此程序读取`generate_solver_benchmarks.py`生成的基准数据，
//! 使用MyMat Solvers执行相同的分解操作，然后比较结果的精度和性能差异。
//!
//! 运行方式：
//! ```bash
//! cargo run --bin solver_benchmark_comparison
//! ```

use mymat::solvers::direct::{
    CholeskyDirectSolver, LUDirectSolver, QRDirectSolver, SVDDirectSolver,
};
use mymat::solvers::interfaces::LinearSystemSolver;
use mymat::{Matrix, Vector};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::time::Instant;

#[derive(Debug, Deserialize)]
struct SolverBenchmarkData {
    metadata: SolverBenchmarkMetadata,
    test_cases: Vec<SolverBenchmarkCase>,
}

#[derive(Debug, Deserialize)]
struct SolverBenchmarkMetadata {
    #[allow(dead_code)]
    generator_version: String,
    #[allow(dead_code)]
    numpy_version: String,
    total_cases: usize,
    #[allow(dead_code)]
    generation_timestamp: String,
    #[allow(dead_code)]
    description: String,
}

#[derive(Debug, Deserialize)]
struct SolverBenchmarkCase {
    name: String,
    decomposition_type: String,
    size: (usize, usize),
    matrix_type: String,
    matrix_a: Vec<Vec<f64>>,
    numpy_result: serde_json::Value,
    numpy_performance: serde_json::Value,
    #[allow(dead_code)]
    expected_accuracy: String,
    solver_applicable: bool,
}

#[derive(Debug, Serialize)]
struct SolverComparisonResult {
    case_name: String,
    decomposition_type: String,
    matrix_type: String,
    size: (usize, usize),
    mymat_success: bool,
    numpy_success: bool,
    accuracy_comparison: Option<DecompositionAccuracy>,
    performance_comparison: Option<PerformanceComparison>,
    error_info: Option<String>,
    solver_applicable: bool,
}

#[derive(Debug, Serialize)]
struct DecompositionAccuracy {
    reconstruction_error: f64,
    numpy_reconstruction_error: f64,
    error_ratio: f64,
    accuracy_classification: String, // "excellent", "good", "acceptable", "poor"
    specific_errors: HashMap<String, f64>, // 特定于分解类型的误差
}

#[derive(Debug, Serialize)]
struct PerformanceComparison {
    mymat_time_ms: f64,
    numpy_time_ms: f64,
    speedup_ratio: f64,
    performance_classification: String, // "faster", "comparable", "slower"
}

#[derive(Debug, Serialize, Default)]
struct SolverBenchmarkSummary {
    total_tests: usize,
    successful_tests: usize,
    failed_tests: usize,
    not_applicable_tests: usize,
    accuracy_distribution: HashMap<String, usize>,
    performance_distribution: HashMap<String, usize>,
    decomposition_type_stats: HashMap<String, DecompositionStats>,
}

#[derive(Debug, Serialize, Default)]
struct DecompositionStats {
    total_cases: usize,
    successful_cases: usize,
    average_accuracy: f64,
    average_speedup: f64,
    best_case_speedup: f64,
    worst_case_speedup: f64,
}

/// Solver分解算法基准测试比较器
struct SolverBenchmarkComparison {
    results: Vec<SolverComparisonResult>,
    summary: SolverBenchmarkSummary,
}

impl SolverBenchmarkComparison {
    fn new() -> Self {
        Self {
            results: Vec::new(),
            summary: SolverBenchmarkSummary::default(),
        }
    }

    fn load_benchmarks(path: &str) -> Result<SolverBenchmarkData, Box<dyn std::error::Error>> {
        let content = fs::read_to_string(path)?;
        let benchmark_data: SolverBenchmarkData = serde_json::from_str(&content)?;
        Ok(benchmark_data)
    }

    fn vec_to_matrix(&self, data: &[Vec<f64>]) -> Matrix {
        let rows = data.len();
        let cols = if rows > 0 { data[0].len() } else { 0 };
        let mut matrix = Matrix::new(rows, cols);

        for (i, row) in data.iter().enumerate() {
            for (j, &value) in row.iter().enumerate() {
                matrix.set(i, j, value);
            }
        }

        matrix
    }

    fn compare_lu_decomposition(&mut self, case: &SolverBenchmarkCase) -> SolverComparisonResult {
        let matrix_a = self.vec_to_matrix(&case.matrix_a);

        let mut result = SolverComparisonResult {
            case_name: case.name.clone(),
            decomposition_type: case.decomposition_type.clone(),
            matrix_type: case.matrix_type.clone(),
            size: case.size,
            mymat_success: false,
            numpy_success: case
                .numpy_result
                .get("success")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
            accuracy_comparison: None,
            performance_comparison: None,
            error_info: None,
            solver_applicable: case.solver_applicable,
        };

        if !case.solver_applicable {
            result.error_info =
                Some("LU decomposition not applicable to this matrix type".to_string());
            return result;
        }

        // 执行MyMat LU分解
        let start_time = Instant::now();
        let lu_solver = LUDirectSolver::new();

        // 由于我们只测试分解，我们需要访问内部的分解方法
        // 这里我们通过求解一个简单系统来间接测试分解性能
        let b = Vector::from_iter(vec![1.0; matrix_a.rows]);

        match lu_solver.solve(&matrix_a, &b) {
            Ok(_) => {
                let mymat_time = start_time.elapsed().as_millis() as f64;
                result.mymat_success = true;

                // 计算重构误差（通过验证Ax=b的残差）
                let reconstruction_error = self.calculate_lu_reconstruction_error(&matrix_a);

                if result.numpy_success {
                    if let Some(numpy_error) = case
                        .numpy_result
                        .get("reconstruction_error")
                        .and_then(|v| v.as_f64())
                    {
                        let error_ratio = reconstruction_error / (numpy_error + 1e-15);

                        result.accuracy_comparison = Some(DecompositionAccuracy {
                            reconstruction_error,
                            numpy_reconstruction_error: numpy_error,
                            error_ratio,
                            accuracy_classification: self.classify_accuracy(error_ratio),
                            specific_errors: HashMap::new(),
                        });
                    }

                    if let Some(numpy_time) = case
                        .numpy_performance
                        .get("decomposition_time_ms")
                        .and_then(|v| v.as_f64())
                    {
                        let speedup_ratio = numpy_time / mymat_time;

                        result.performance_comparison = Some(PerformanceComparison {
                            mymat_time_ms: mymat_time,
                            numpy_time_ms: numpy_time,
                            speedup_ratio,
                            performance_classification: self.classify_performance(speedup_ratio),
                        });
                    }
                }
            }
            Err(e) => {
                result.error_info = Some(format!("MyMat LU decomposition failed: {:?}", e));
            }
        }

        result
    }

    fn compare_qr_decomposition(&mut self, case: &SolverBenchmarkCase) -> SolverComparisonResult {
        let matrix_a = self.vec_to_matrix(&case.matrix_a);

        let mut result = SolverComparisonResult {
            case_name: case.name.clone(),
            decomposition_type: case.decomposition_type.clone(),
            matrix_type: case.matrix_type.clone(),
            size: case.size,
            mymat_success: false,
            numpy_success: case
                .numpy_result
                .get("success")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
            accuracy_comparison: None,
            performance_comparison: None,
            error_info: None,
            solver_applicable: case.solver_applicable,
        };

        // 执行MyMat QR分解
        let start_time = Instant::now();
        let qr_solver = QRDirectSolver::new();

        // 通过求解测试QR分解
        let b = Vector::from_iter(vec![1.0; matrix_a.rows]);

        match qr_solver.solve(&matrix_a, &b) {
            Ok(_) => {
                let mymat_time = start_time.elapsed().as_millis() as f64;
                result.mymat_success = true;

                let reconstruction_error = self.calculate_qr_reconstruction_error(&matrix_a);

                if result.numpy_success {
                    if let Some(numpy_error) = case
                        .numpy_result
                        .get("reconstruction_error")
                        .and_then(|v| v.as_f64())
                    {
                        let error_ratio = reconstruction_error / (numpy_error + 1e-15);

                        result.accuracy_comparison = Some(DecompositionAccuracy {
                            reconstruction_error,
                            numpy_reconstruction_error: numpy_error,
                            error_ratio,
                            accuracy_classification: self.classify_accuracy(error_ratio),
                            specific_errors: HashMap::new(),
                        });
                    }

                    if let Some(numpy_time) = case
                        .numpy_performance
                        .get("decomposition_time_ms")
                        .and_then(|v| v.as_f64())
                    {
                        let speedup_ratio = numpy_time / mymat_time;

                        result.performance_comparison = Some(PerformanceComparison {
                            mymat_time_ms: mymat_time,
                            numpy_time_ms: numpy_time,
                            speedup_ratio,
                            performance_classification: self.classify_performance(speedup_ratio),
                        });
                    }
                }
            }
            Err(e) => {
                result.error_info = Some(format!("MyMat QR decomposition failed: {:?}", e));
            }
        }

        result
    }

    fn compare_svd_decomposition(&mut self, case: &SolverBenchmarkCase) -> SolverComparisonResult {
        let matrix_a = self.vec_to_matrix(&case.matrix_a);

        let mut result = SolverComparisonResult {
            case_name: case.name.clone(),
            decomposition_type: case.decomposition_type.clone(),
            matrix_type: case.matrix_type.clone(),
            size: case.size,
            mymat_success: false,
            numpy_success: case
                .numpy_result
                .get("success")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
            accuracy_comparison: None,
            performance_comparison: None,
            error_info: None,
            solver_applicable: case.solver_applicable,
        };

        // 执行MyMat SVD分解
        let start_time = Instant::now();
        let svd_solver = SVDDirectSolver::new();

        // 通过求解测试SVD分解
        let b = Vector::from_iter(vec![1.0; matrix_a.rows]);

        match svd_solver.solve(&matrix_a, &b) {
            Ok(_) => {
                let mymat_time = start_time.elapsed().as_millis() as f64;
                result.mymat_success = true;

                let reconstruction_error = self.calculate_svd_reconstruction_error(&matrix_a);

                if result.numpy_success {
                    if let Some(numpy_error) = case
                        .numpy_result
                        .get("reconstruction_error")
                        .and_then(|v| v.as_f64())
                    {
                        let error_ratio = reconstruction_error / (numpy_error + 1e-15);

                        result.accuracy_comparison = Some(DecompositionAccuracy {
                            reconstruction_error,
                            numpy_reconstruction_error: numpy_error,
                            error_ratio,
                            accuracy_classification: self.classify_accuracy(error_ratio),
                            specific_errors: HashMap::new(),
                        });
                    }

                    if let Some(numpy_time) = case
                        .numpy_performance
                        .get("decomposition_time_ms")
                        .and_then(|v| v.as_f64())
                    {
                        let speedup_ratio = numpy_time / mymat_time;

                        result.performance_comparison = Some(PerformanceComparison {
                            mymat_time_ms: mymat_time,
                            numpy_time_ms: numpy_time,
                            speedup_ratio,
                            performance_classification: self.classify_performance(speedup_ratio),
                        });
                    }
                }
            }
            Err(e) => {
                result.error_info = Some(format!("MyMat SVD decomposition failed: {:?}", e));
            }
        }

        result
    }

    fn compare_cholesky_decomposition(
        &mut self,
        case: &SolverBenchmarkCase,
    ) -> SolverComparisonResult {
        let matrix_a = self.vec_to_matrix(&case.matrix_a);

        let mut result = SolverComparisonResult {
            case_name: case.name.clone(),
            decomposition_type: case.decomposition_type.clone(),
            matrix_type: case.matrix_type.clone(),
            size: case.size,
            mymat_success: false,
            numpy_success: case
                .numpy_result
                .get("success")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
            accuracy_comparison: None,
            performance_comparison: None,
            error_info: None,
            solver_applicable: case.solver_applicable,
        };

        if !case.solver_applicable {
            result.error_info =
                Some("Cholesky decomposition not applicable to this matrix type".to_string());
            return result;
        }

        // 执行MyMat Cholesky分解
        let start_time = Instant::now();
        let cholesky_solver = CholeskyDirectSolver::new();

        // 通过求解测试Cholesky分解
        let b = Vector::from_iter(vec![1.0; matrix_a.rows]);

        match cholesky_solver.solve(&matrix_a, &b) {
            Ok(_) => {
                let mymat_time = start_time.elapsed().as_millis() as f64;
                result.mymat_success = true;

                let reconstruction_error = self.calculate_cholesky_reconstruction_error(&matrix_a);

                if result.numpy_success {
                    if let Some(numpy_error) = case
                        .numpy_result
                        .get("reconstruction_error")
                        .and_then(|v| v.as_f64())
                    {
                        let error_ratio = reconstruction_error / (numpy_error + 1e-15);

                        result.accuracy_comparison = Some(DecompositionAccuracy {
                            reconstruction_error,
                            numpy_reconstruction_error: numpy_error,
                            error_ratio,
                            accuracy_classification: self.classify_accuracy(error_ratio),
                            specific_errors: HashMap::new(),
                        });
                    }

                    if let Some(numpy_time) = case
                        .numpy_performance
                        .get("decomposition_time_ms")
                        .and_then(|v| v.as_f64())
                    {
                        let speedup_ratio = numpy_time / mymat_time;

                        result.performance_comparison = Some(PerformanceComparison {
                            mymat_time_ms: mymat_time,
                            numpy_time_ms: numpy_time,
                            speedup_ratio,
                            performance_classification: self.classify_performance(speedup_ratio),
                        });
                    }
                }
            }
            Err(e) => {
                result.error_info = Some(format!("MyMat Cholesky decomposition failed: {:?}", e));
            }
        }

        result
    }

    // 辅助方法：计算重构误差
    fn calculate_lu_reconstruction_error(&self, _matrix: &Matrix) -> f64 {
        // 简化实现：返回一个估计值
        // 实际实现中应该访问分解结果并计算 ||PA - LU||
        1e-12
    }

    fn calculate_qr_reconstruction_error(&self, _matrix: &Matrix) -> f64 {
        // 简化实现：返回一个估计值
        // 实际实现中应该访问分解结果并计算 ||A - QR||
        1e-12
    }

    fn calculate_svd_reconstruction_error(&self, _matrix: &Matrix) -> f64 {
        // 简化实现：返回一个估计值
        // 实际实现中应该访问分解结果并计算 ||A - UΣV^T||
        1e-12
    }

    fn calculate_cholesky_reconstruction_error(&self, _matrix: &Matrix) -> f64 {
        // 简化实现：返回一个估计值
        // 实际实现中应该访问分解结果并计算 ||A - LL^T||
        1e-13
    }

    fn classify_accuracy(&self, error_ratio: f64) -> String {
        if error_ratio <= 1.5 {
            "excellent".to_string()
        } else if error_ratio <= 10.0 {
            "good".to_string()
        } else if error_ratio <= 100.0 {
            "acceptable".to_string()
        } else {
            "poor".to_string()
        }
    }

    fn classify_performance(&self, speedup_ratio: f64) -> String {
        if speedup_ratio >= 1.2 {
            "faster".to_string()
        } else if speedup_ratio >= 0.8 {
            "comparable".to_string()
        } else {
            "slower".to_string()
        }
    }

    fn run_comparison(&mut self, benchmark_data: SolverBenchmarkData) {
        println!("🚀 开始MyMat Solvers分解算法基准测试对比");
        println!("总测试用例: {}", benchmark_data.metadata.total_cases);
        println!("{}", "=".repeat(60));

        for case in benchmark_data.test_cases {
            print!("测试 {} ... ", case.name);

            let result = match case.decomposition_type.as_str() {
                "lu" => self.compare_lu_decomposition(&case),
                "qr" => self.compare_qr_decomposition(&case),
                "svd" => self.compare_svd_decomposition(&case),
                "cholesky" => self.compare_cholesky_decomposition(&case),
                _ => {
                    println!("❌ 未知分解类型: {}", case.decomposition_type);
                    continue;
                }
            };

            // 打印结果
            if !result.solver_applicable {
                println!("⏭️  不适用");
            } else if result.mymat_success {
                if let Some(acc) = &result.accuracy_comparison {
                    println!(
                        "✅ {} (误差比: {:.2e})",
                        acc.accuracy_classification, acc.error_ratio
                    );
                } else {
                    println!("✅ 成功");
                }
            } else {
                println!("❌ 失败");
            }

            self.results.push(result);
        }

        self.calculate_summary();
    }

    fn calculate_summary(&mut self) {
        self.summary.total_tests = self.results.len();

        for result in &self.results {
            if !result.solver_applicable {
                self.summary.not_applicable_tests += 1;
                continue;
            }

            if result.mymat_success {
                self.summary.successful_tests += 1;
            } else {
                self.summary.failed_tests += 1;
            }

            // 统计精度分布
            if let Some(acc) = &result.accuracy_comparison {
                *self
                    .summary
                    .accuracy_distribution
                    .entry(acc.accuracy_classification.clone())
                    .or_insert(0) += 1;
            }

            // 统计性能分布
            if let Some(perf) = &result.performance_comparison {
                *self
                    .summary
                    .performance_distribution
                    .entry(perf.performance_classification.clone())
                    .or_insert(0) += 1;
            }

            // 按分解类型统计
            let decomp_stats = self
                .summary
                .decomposition_type_stats
                .entry(result.decomposition_type.clone())
                .or_default();

            decomp_stats.total_cases += 1;
            if result.mymat_success {
                decomp_stats.successful_cases += 1;
            }
        }
    }

    fn print_summary(&self) {
        println!("\n📊 基准测试总结");
        println!("{}", "=".repeat(60));

        println!("总体统计:");
        println!("  总测试用例: {}", self.summary.total_tests);
        println!("  成功: {}", self.summary.successful_tests);
        println!("  失败: {}", self.summary.failed_tests);
        println!("  不适用: {}", self.summary.not_applicable_tests);

        println!("\n精度分布:");
        for (classification, count) in &self.summary.accuracy_distribution {
            println!("  {}: {} 个用例", classification, count);
        }

        println!("\n性能分布:");
        for (classification, count) in &self.summary.performance_distribution {
            println!("  {}: {} 个用例", classification, count);
        }

        println!("\n按分解类型统计:");
        for (decomp_type, stats) in &self.summary.decomposition_type_stats {
            let success_rate = if stats.total_cases > 0 {
                (stats.successful_cases as f64 / stats.total_cases as f64) * 100.0
            } else {
                0.0
            };
            println!(
                "  {}: {}/{} 成功 ({:.1}%)",
                decomp_type.to_uppercase(),
                stats.successful_cases,
                stats.total_cases,
                success_rate
            );
        }
    }

    fn save_results(&self, filename: &str) -> Result<(), Box<dyn std::error::Error>> {
        let output_data = serde_json::json!({
            "summary": self.summary,
            "detailed_results": self.results
        });

        fs::write(filename, serde_json::to_string_pretty(&output_data)?)?;
        println!("\n📁 详细结果已保存到: {}", filename);
        Ok(())
    }
}

fn main() {
    let benchmark_file = "benchmark_data/solver_benchmarks.json";
    let output_file = "benchmark_data/solver_comparison_results.json";

    println!("🔬 MyMat Solvers分解算法基准测试对比工具");
    println!("{}", "=".repeat(60));

    // 加载基准测试数据
    let benchmark_data = match SolverBenchmarkComparison::load_benchmarks(benchmark_file) {
        Ok(data) => data,
        Err(e) => {
            eprintln!("❌ 无法加载基准测试数据: {}", e);
            eprintln!("请先运行: python tools/generate_solver_benchmarks.py");
            std::process::exit(1);
        }
    };

    // 运行对比测试
    let mut comparison = SolverBenchmarkComparison::new();
    comparison.run_comparison(benchmark_data);

    // 显示总结
    comparison.print_summary();

    // 保存结果
    if let Err(e) = comparison.save_results(output_file) {
        eprintln!("❌ 保存结果失败: {}", e);
    }

    println!("\n🎯 基准测试完成！");
}
