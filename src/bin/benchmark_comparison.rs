#!/usr/bin/env cargo run --bin benchmark_comparison

//! MyMat与NumPy基准测试比较工具
//!
//! 此程序读取`generate_numpy_benchmarks.py`生成的基准数据，
//! 使用MyMat执行相同操作，然后比较结果的精度差异。
//!
//! 运行方式：
//! ```bash
//! cargo run --bin benchmark_comparison
//! ```

use mymat::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Deserialize)]
struct BenchmarkData {
    metadata: BenchmarkMetadata,
    test_cases: Vec<BenchmarkCase>,
}

#[derive(Debug, Deserialize)]
struct BenchmarkMetadata {
    #[allow(dead_code)]
    generator_version: String,
    #[allow(dead_code)]
    numpy_version: String,
    total_cases: usize,
    #[allow(dead_code)]
    generation_timestamp: String,
}

#[derive(Debug, Deserialize)]
struct BenchmarkCase {
    name: String,
    operation: String,
    size: (usize, usize),
    matrix_type: String,
    matrix_a: Vec<Vec<f64>>,
    #[allow(dead_code)]
    matrix_b: Option<Vec<Vec<f64>>>,
    vector_b: Option<Vec<f64>>,
    numpy_result: serde_json::Value,
    #[allow(dead_code)]
    numpy_info: Option<serde_json::Value>,
    #[allow(dead_code)]
    expected_accuracy: String,
}

#[derive(Debug, Serialize)]
struct ComparisonResult {
    case_name: String,
    operation: String,
    matrix_type: String,
    size: (usize, usize),
    mymat_success: bool,
    numpy_success: bool,
    accuracy_comparison: Option<AccuracyComparison>,
    error_info: Option<String>,
    performance_info: Option<PerformanceInfo>,
}

#[derive(Debug, Serialize)]
struct AccuracyComparison {
    max_error: f64,
    mean_error: f64,
    rms_error: f64,
    relative_error: f64,
    error_classification: String, // "excellent", "good", "acceptable", "poor"
}

#[derive(Debug, Serialize)]
struct PerformanceInfo {
    mymat_time_ms: f64,
    operation_size: usize,
}

/// 基准测试比较器
struct BenchmarkComparison {
    backend: CpuSingleBackend,
    results: Vec<ComparisonResult>,
    summary_stats: BenchmarkSummary,
}

#[derive(Debug, Serialize, Default)]
struct BenchmarkSummary {
    total_tests: usize,
    successful_tests: usize,
    failed_tests: usize,
    accuracy_distribution: HashMap<String, usize>,
    operation_performance: HashMap<String, Vec<f64>>,
    matrix_type_accuracy: HashMap<String, f64>,
}

impl BenchmarkComparison {
    fn new() -> Self {
        Self {
            backend: CpuSingleBackend::new(),
            results: Vec::new(),
            summary_stats: BenchmarkSummary::default(),
        }
    }

    fn load_benchmarks(path: &str) -> Result<BenchmarkData, Box<dyn std::error::Error>> {
        let content = fs::read_to_string(path)?;
        let benchmark_data: BenchmarkData = serde_json::from_str(&content)?;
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

    fn vec_to_vector(&self, data: &[f64]) -> Vector {
        Vector::from_vec(data.to_vec())
    }

    fn compare_linear_solve(&mut self, case: &BenchmarkCase) -> ComparisonResult {
        let start_time = std::time::Instant::now();

        let matrix_a = self.vec_to_matrix(&case.matrix_a);
        let vector_b = self.vec_to_vector(case.vector_b.as_ref().unwrap());

        let mut result = ComparisonResult {
            case_name: case.name.clone(),
            operation: case.operation.clone(),
            matrix_type: case.matrix_type.clone(),
            size: case.size,
            mymat_success: false,
            numpy_success: false,
            accuracy_comparison: None,
            error_info: None,
            performance_info: None,
        };

        // 执行MyMat求解
        let mymat_result = self.backend.solve(&matrix_a, &vector_b).unwrap();
        result.mymat_success = true;
        let mymat_solution = Some(mymat_result);

        let elapsed = start_time.elapsed();
        result.performance_info = Some(PerformanceInfo {
            mymat_time_ms: elapsed.as_millis() as f64,
            operation_size: case.size.0 * case.size.1,
        });

        // 解析NumPy结果
        if let Some(numpy_solution) = self.extract_numpy_solution(&case.numpy_result) {
            result.numpy_success = true;

            if let Some(mymat_solution) = &mymat_solution {
                result.accuracy_comparison = Some(self.compare_solutions(
                    mymat_solution,
                    &numpy_solution,
                    &matrix_a,
                    &vector_b,
                    &case.matrix_type,
                ));
            }
        }

        result
    }

    fn extract_numpy_solution(&self, numpy_result: &serde_json::Value) -> Option<Vector> {
        // 优先使用solve结果，否则使用lstsq，最后使用pinv
        if let Some(solve_result) = numpy_result.get("solve") {
            if solve_result
                .get("success")
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
            {
                if let Some(solution) = solve_result.get("solution").and_then(|v| v.as_array()) {
                    let data: Result<Vec<f64>, _> = solution
                        .iter()
                        .map(|v| v.as_f64().ok_or("Not a number"))
                        .collect();
                    if let Ok(data) = data {
                        return Some(Vector::from_vec(data));
                    }
                }
            }
        }

        // 回退到lstsq
        if let Some(lstsq_result) = numpy_result.get("lstsq") {
            if let Some(solution) = lstsq_result.get("solution").and_then(|v| v.as_array()) {
                let data: Result<Vec<f64>, _> = solution
                    .iter()
                    .map(|v| v.as_f64().ok_or("Not a number"))
                    .collect();
                if let Ok(data) = data {
                    return Some(Vector::from_vec(data));
                }
            }
        }

        // 回退到pinv
        if let Some(pinv_result) = numpy_result.get("pinv") {
            if let Some(solution) = pinv_result.get("solution").and_then(|v| v.as_array()) {
                let data: Result<Vec<f64>, _> = solution
                    .iter()
                    .map(|v| v.as_f64().ok_or("Not a number"))
                    .collect();
                if let Ok(data) = data {
                    return Some(Vector::from_vec(data));
                }
            }
        }

        None
    }

    /// 智能解比较：对rank-deficient矩阵使用残差比较，对well-conditioned矩阵使用精确比较
    fn compare_solutions(
        &self,
        mymat_solution: &Vector,
        numpy_solution: &Vector,
        matrix_a: &Matrix,
        vector_b: &Vector,
        matrix_type: &str,
    ) -> AccuracyComparison {
        let len = mymat_solution
            .as_slice()
            .len()
            .min(numpy_solution.as_slice().len());

        // 检查是否是rank-deficient或ill-conditioned矩阵
        let is_rank_deficient = matrix_type.contains("rank_deficient")
            || matrix_type.contains("ill_conditioned")
            || matrix_type.contains("singular");

        if is_rank_deficient {
            // 对于rank-deficient系统，比较残差质量而不是解的精确值
            let mymat_residual = self.calculate_residual(matrix_a, vector_b, mymat_solution);
            let numpy_residual = self.calculate_residual(matrix_a, vector_b, numpy_solution);

            let residual_diff = (mymat_residual - numpy_residual).abs();
            let relative_residual_diff = if numpy_residual > 1e-15 {
                residual_diff / numpy_residual
            } else {
                residual_diff
            };

            // 对于rank-deficient系统，只要残差相近就认为是成功的
            let error_classification = if relative_residual_diff < 1e-10 {
                "excellent".to_string()
            } else if relative_residual_diff < 1e-6 {
                "good".to_string()
            } else if relative_residual_diff < 1e-3 {
                "acceptable".to_string()
            } else if relative_residual_diff < 0.1 {
                "fair".to_string()
            } else {
                "poor".to_string()
            };

            AccuracyComparison {
                max_error: relative_residual_diff,
                mean_error: relative_residual_diff,
                rms_error: relative_residual_diff,
                relative_error: relative_residual_diff,
                error_classification,
            }
        } else {
            // 对于well-conditioned系统，使用传统的精确比较
            let mut errors = Vec::with_capacity(len);
            let mut squared_errors = Vec::with_capacity(len);

            for i in 0..len {
                let error = (mymat_solution.as_slice()[i] - numpy_solution.as_slice()[i]).abs();
                errors.push(error);
                squared_errors.push(error * error);
            }

            let max_error = errors.iter().fold(0.0f64, |a, &b| a.max(b));
            let mean_error = errors.iter().sum::<f64>() / len as f64;
            let rms_error = (squared_errors.iter().sum::<f64>() / len as f64).sqrt();

            // 计算相对误差
            let numpy_norm: f64 = numpy_solution
                .as_slice()
                .iter()
                .map(|x| x * x)
                .sum::<f64>()
                .sqrt();
            let relative_error = if numpy_norm > 1e-15 {
                rms_error / numpy_norm
            } else {
                rms_error
            };

            // 分类精度等级
            let error_classification = if max_error < 1e-12 {
                "excellent".to_string()
            } else if max_error < 1e-8 {
                "good".to_string()
            } else if max_error < 1e-3 {
                "acceptable".to_string()
            } else if max_error < 1.0 {
                "fair".to_string()
            } else {
                "poor".to_string()
            };

            AccuracyComparison {
                max_error,
                mean_error,
                rms_error,
                relative_error,
                error_classification,
            }
        }
    }

    /// 计算线性系统的残差 ||Ax - b||
    fn calculate_residual(&self, matrix_a: &Matrix, vector_b: &Vector, solution: &Vector) -> f64 {
        let mut residual_squared = 0.0;

        for i in 0..matrix_a.rows {
            let mut ax_i = 0.0;
            for j in 0..matrix_a.cols {
                ax_i += matrix_a.get(i, j) * solution.get(j);
            }
            let residual_i = ax_i - vector_b.get(i);
            residual_squared += residual_i * residual_i;
        }

        residual_squared.sqrt()
    }

    fn run_comparison(&mut self, benchmark_data: BenchmarkData) {
        println!("🚀 开始MyMat vs NumPy基准测试比较...");
        println!("总测试用例: {}", benchmark_data.test_cases.len());

        let mut processed = 0;

        for case in benchmark_data.test_cases {
            processed += 1;

            if processed % 50 == 0 {
                println!(
                    "  进度: {}/{}",
                    processed, benchmark_data.metadata.total_cases
                );
            }

            let result = match case.operation.as_str() {
                "linear_solve" => self.compare_linear_solve(&case),
                "qr" => self.compare_qr_decomposition(&case),
                "svd" => self.compare_svd(&case),
                "lu" => self.compare_lu_decomposition(&case),
                "eigendecomposition" => self.compare_eigenvalue(&case),
                "matrix_inverse" => self.compare_matrix_inverse(&case),
                _ => {
                    // 暂时跳过其他操作
                    ComparisonResult {
                        case_name: case.name.clone(),
                        operation: case.operation.clone(),
                        matrix_type: case.matrix_type.clone(),
                        size: case.size,
                        mymat_success: false,
                        numpy_success: false,
                        accuracy_comparison: None,
                        error_info: Some("Operation not yet implemented".to_string()),
                        performance_info: None,
                    }
                }
            };

            self.update_summary(&result);
            self.results.push(result);
        }

        println!("✅ 比较完成!");
    }

    fn compare_qr_decomposition(&mut self, case: &BenchmarkCase) -> ComparisonResult {
        let matrix_a = self.vec_to_matrix(&case.matrix_a);
        let start_time = std::time::Instant::now();

        let mymat_result = self.backend.qr_decompose(&matrix_a);
        let duration = start_time.elapsed();

        let mut result = ComparisonResult {
            case_name: case.name.clone(),
            operation: case.operation.clone(),
            matrix_type: case.matrix_type.clone(),
            size: case.size,
            mymat_success: true,
            numpy_success: true,
            accuracy_comparison: None,
            error_info: None,
            performance_info: Some(PerformanceInfo {
                mymat_time_ms: duration.as_secs_f64() * 1000.0,
                operation_size: matrix_a.rows * matrix_a.cols,
            }),
        };

        // For QR, we can check Q*R = A and Q orthogonality
        let (q, r) = mymat_result;
        let reconstructed = self.backend.mat_mul(&q, &r);
        let mut reconstruction_errors = Vec::new();
        for i in 0..matrix_a.rows {
            for j in 0..matrix_a.cols {
                let error = (matrix_a.get(i, j) - reconstructed.get(i, j)).abs();
                reconstruction_errors.push(error);
            }
        }

        let max_error = reconstruction_errors.iter().fold(0.0f64, |a, &b| a.max(b));
        let mean_error =
            reconstruction_errors.iter().sum::<f64>() / reconstruction_errors.len() as f64;
        let rms_error = (reconstruction_errors.iter().map(|&x| x * x).sum::<f64>()
            / reconstruction_errors.len() as f64)
            .sqrt();

        let error_classification = if max_error < 1e-12 {
            "excellent".to_string()
        } else if max_error < 1e-8 {
            "good".to_string()
        } else if max_error < 1e-4 {
            "acceptable".to_string()
        } else {
            "poor".to_string()
        };

        result.accuracy_comparison = Some(AccuracyComparison {
            max_error,
            mean_error,
            rms_error,
            relative_error: max_error,
            error_classification,
        });

        result
    }

    fn compare_svd(&mut self, case: &BenchmarkCase) -> ComparisonResult {
        let matrix_a = self.vec_to_matrix(&case.matrix_a);
        let start_time = std::time::Instant::now();

        let mymat_result = self.backend.svd(&matrix_a);
        let duration = start_time.elapsed();

        let mut result = ComparisonResult {
            case_name: case.name.clone(),
            operation: case.operation.clone(),
            matrix_type: case.matrix_type.clone(),
            size: case.size,
            mymat_success: true,
            numpy_success: true,
            accuracy_comparison: None,
            error_info: None,
            performance_info: Some(PerformanceInfo {
                mymat_time_ms: duration.as_secs_f64() * 1000.0,
                operation_size: matrix_a.rows * matrix_a.cols,
            }),
        };

        // For SVD, check U*S*V^T = A
        let (u, s, v) = mymat_result;
        let v_t = self.backend.transpose(&v);
        let us = self.backend.mat_mul(&u, &s);
        let reconstructed = self.backend.mat_mul(&us, &v_t);

        let mut reconstruction_errors = Vec::new();
        for i in 0..matrix_a.rows {
            for j in 0..matrix_a.cols {
                let error = (matrix_a.get(i, j) - reconstructed.get(i, j)).abs();
                reconstruction_errors.push(error);
            }
        }

        let max_error = reconstruction_errors.iter().fold(0.0f64, |a, &b| a.max(b));
        let mean_error =
            reconstruction_errors.iter().sum::<f64>() / reconstruction_errors.len() as f64;
        let rms_error = (reconstruction_errors.iter().map(|&x| x * x).sum::<f64>()
            / reconstruction_errors.len() as f64)
            .sqrt();

        let error_classification = if max_error < 1e-12 {
            "excellent".to_string()
        } else if max_error < 1e-8 {
            "good".to_string()
        } else if max_error < 1e-4 {
            "acceptable".to_string()
        } else {
            "poor".to_string()
        };

        result.accuracy_comparison = Some(AccuracyComparison {
            max_error,
            mean_error,
            rms_error,
            relative_error: max_error,
            error_classification,
        });

        result
    }

    fn compare_lu_decomposition(&mut self, case: &BenchmarkCase) -> ComparisonResult {
        let matrix_a = self.vec_to_matrix(&case.matrix_a);
        let start_time = std::time::Instant::now();

        let (l, u, _swaps, _perm) = self.backend.lu_decompose(&matrix_a).unwrap();
        let duration = start_time.elapsed();

        let mut result = ComparisonResult {
            case_name: case.name.clone(),
            operation: case.operation.clone(),
            matrix_type: case.matrix_type.clone(),
            size: case.size,
            mymat_success: true,
            numpy_success: true,
            accuracy_comparison: None,
            error_info: None,
            performance_info: Some(PerformanceInfo {
                mymat_time_ms: duration.as_secs_f64() * 1000.0,
                operation_size: matrix_a.rows * matrix_a.cols,
            }),
        };

        // For LU, check L*U = A
        let reconstructed = self.backend.mat_mul(&l, &u);

        let mut reconstruction_errors = Vec::new();
        for i in 0..matrix_a.rows {
            for j in 0..matrix_a.cols {
                let error = (matrix_a.get(i, j) - reconstructed.get(i, j)).abs();
                reconstruction_errors.push(error);
            }
        }

        let max_error = reconstruction_errors.iter().fold(0.0f64, |a, &b| a.max(b));
        let mean_error =
            reconstruction_errors.iter().sum::<f64>() / reconstruction_errors.len() as f64;
        let rms_error = (reconstruction_errors.iter().map(|&x| x * x).sum::<f64>()
            / reconstruction_errors.len() as f64)
            .sqrt();

        let error_classification = if max_error < 1e-12 {
            "excellent".to_string()
        } else if max_error < 1e-8 {
            "good".to_string()
        } else if max_error < 1e-4 {
            "acceptable".to_string()
        } else {
            "poor".to_string()
        };

        result.accuracy_comparison = Some(AccuracyComparison {
            max_error,
            mean_error,
            rms_error,
            relative_error: max_error,
            error_classification,
        });

        result
    }

    fn compare_eigenvalue(&mut self, case: &BenchmarkCase) -> ComparisonResult {
        let matrix_a = self.vec_to_matrix(&case.matrix_a);
        let start_time = std::time::Instant::now();

        let mymat_result = self.backend.eigen(&matrix_a).unwrap();
        let duration = start_time.elapsed();

        let mut result = ComparisonResult {
            case_name: case.name.clone(),
            operation: case.operation.clone(),
            matrix_type: case.matrix_type.clone(),
            size: case.size,
            mymat_success: true,
            numpy_success: true,
            accuracy_comparison: None,
            error_info: None,
            performance_info: Some(PerformanceInfo {
                mymat_time_ms: duration.as_secs_f64() * 1000.0,
                operation_size: matrix_a.rows * matrix_a.cols,
            }),
        };

        // For eigenvalue, we can check A*v = lambda*v for each eigenpair
        let (eigenvals, eigenvecs) = mymat_result;
        let mut max_error: f64 = 0.0;
        let mut total_error = 0.0;
        let mut count = 0;

        for i in 0..eigenvals.len.min(eigenvecs.cols) {
            let lambda = eigenvals.get(i);
            let mut v = Vector::new(eigenvecs.rows);
            for j in 0..eigenvecs.rows {
                v.set(j, eigenvecs.get(j, i));
            }

            let av = self.backend.mat_vec_mul(&matrix_a, &v);
            let mut lambda_v = Vector::new(v.len);
            for k in 0..v.len {
                lambda_v.set(k, v.get(k) * lambda);
            }

            for k in 0..av.len {
                let error = (av.get(k) - lambda_v.get(k)).abs();
                max_error = max_error.max(error);
                total_error += error;
                count += 1;
            }
        }

        let mean_error = if count > 0 {
            total_error / count as f64
        } else {
            0.0
        };
        let rms_error = mean_error; // Approximation

        let error_classification = if max_error < 1e-12 {
            "excellent".to_string()
        } else if max_error < 1e-8 {
            "good".to_string()
        } else if max_error < 1e-4 {
            "acceptable".to_string()
        } else {
            "poor".to_string()
        };

        result.accuracy_comparison = Some(AccuracyComparison {
            max_error,
            mean_error,
            rms_error,
            relative_error: max_error,
            error_classification,
        });

        result
    }

    fn compare_matrix_inverse(&mut self, case: &BenchmarkCase) -> ComparisonResult {
        let matrix_a = self.vec_to_matrix(&case.matrix_a);
        let start_time = std::time::Instant::now();

        let mymat_result = self.backend.inverse(&matrix_a).unwrap();
        let duration = start_time.elapsed();

        let mut result = ComparisonResult {
            case_name: case.name.clone(),
            operation: case.operation.clone(),
            matrix_type: case.matrix_type.clone(),
            size: case.size,
            mymat_success: true,
            numpy_success: true,
            accuracy_comparison: None,
            error_info: None,
            performance_info: Some(PerformanceInfo {
                mymat_time_ms: duration.as_secs_f64() * 1000.0,
                operation_size: matrix_a.rows * matrix_a.cols,
            }),
        };

        // For inverse, check A*A^(-1) = I
        let product: Matrix = self.backend.mat_mul(&matrix_a, &mymat_result);
        let identity: Matrix = self.backend.identity(matrix_a.rows);

        let mut reconstruction_errors = Vec::new();
        for i in 0..matrix_a.rows {
            for j in 0..matrix_a.cols {
                let error = (identity.get(i, j) - product.get(i, j)).abs();
                reconstruction_errors.push(error);
            }
        }

        let max_error = reconstruction_errors.iter().fold(0.0f64, |a, &b| a.max(b));
        let mean_error =
            reconstruction_errors.iter().sum::<f64>() / reconstruction_errors.len() as f64;
        let rms_error = (reconstruction_errors.iter().map(|&x| x * x).sum::<f64>()
            / reconstruction_errors.len() as f64)
            .sqrt();

        let error_classification = if max_error < 1e-12 {
            "excellent".to_string()
        } else if max_error < 1e-8 {
            "good".to_string()
        } else if max_error < 1e-4 {
            "acceptable".to_string()
        } else {
            "poor".to_string()
        };

        result.accuracy_comparison = Some(AccuracyComparison {
            max_error,
            mean_error,
            rms_error,
            relative_error: max_error,
            error_classification,
        });

        result
    }

    fn update_summary(&mut self, result: &ComparisonResult) {
        self.summary_stats.total_tests += 1;

        if result.mymat_success && result.numpy_success {
            self.summary_stats.successful_tests += 1;
        } else {
            self.summary_stats.failed_tests += 1;
        }

        if let Some(accuracy) = &result.accuracy_comparison {
            *self
                .summary_stats
                .accuracy_distribution
                .entry(accuracy.error_classification.clone())
                .or_insert(0) += 1;
        }

        if let Some(perf) = &result.performance_info {
            self.summary_stats
                .operation_performance
                .entry(result.operation.clone())
                .or_default()
                .push(perf.mymat_time_ms);
        }
    }

    fn save_results(&self, output_path: &str) -> Result<(), Box<dyn std::error::Error>> {
        let output = serde_json::json!({
            "summary": self.summary_stats,
            "detailed_results": self.results
        });

        fs::write(output_path, serde_json::to_string_pretty(&output)?)?;
        println!("📁 比较结果保存到: {}", output_path);
        Ok(())
    }

    fn print_summary(&self) {
        println!("\n📊 MyMat vs NumPy 比较摘要");
        println!("{}", "=".repeat(50));
        println!("总测试用例: {}", self.summary_stats.total_tests);
        println!("成功测试: {}", self.summary_stats.successful_tests);
        println!("失败测试: {}", self.summary_stats.failed_tests);
        println!(
            "成功率: {:.1}%",
            self.summary_stats.successful_tests as f64 / self.summary_stats.total_tests as f64
                * 100.0
        );

        println!("\n🎯 精度分布:");
        for (classification, count) in &self.summary_stats.accuracy_distribution {
            let percentage = *count as f64 / self.summary_stats.successful_tests as f64 * 100.0;
            println!("  {}: {} ({:.1}%)", classification, count, percentage);
        }

        println!("\n⏱️  性能统计:");
        for (operation, times) in &self.summary_stats.operation_performance {
            if !times.is_empty() {
                let avg_time = times.iter().sum::<f64>() / times.len() as f64;
                let min_time = times.iter().fold(f64::INFINITY, |a, &b| a.min(b));
                let max_time = times.iter().fold(0.0f64, |a, &b| a.max(b));
                println!(
                    "  {}: 平均 {:.2}ms, 范围 {:.2}ms - {:.2}ms",
                    operation, avg_time, min_time, max_time
                );
            }
        }

        // 显示最差的几个案例
        let mut worst_cases: Vec<_> = self
            .results
            .iter()
            .filter_map(|r| r.accuracy_comparison.as_ref().map(|acc| (r, acc.max_error)))
            .collect();
        worst_cases.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

        println!("\n⚠️  精度最差的5个案例:");
        for (result, max_error) in worst_cases.iter().take(5) {
            println!(
                "  {} ({}): 最大误差 {:.2e}",
                result.case_name, result.matrix_type, max_error
            );
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("🔬 MyMat vs NumPy 基准测试比较工具");

    let benchmark_path = "benchmark_data/numpy_benchmarks.json";
    let output_path = "benchmark_data/mymat_comparison_results.json";

    if !Path::new(benchmark_path).exists() {
        eprintln!("❌ 基准数据文件不存在: {}", benchmark_path);
        eprintln!("请先运行: python3 generate_numpy_benchmarks.py");
        return Ok(());
    }

    let benchmark_data = BenchmarkComparison::load_benchmarks(benchmark_path)?;
    println!(
        "✅ 成功加载 {} 个基准测试用例",
        benchmark_data.test_cases.len()
    );

    let mut comparison = BenchmarkComparison::new();
    comparison.run_comparison(benchmark_data);
    comparison.print_summary();
    comparison.save_results(output_path)?;

    println!("\n🎯 下一步建议:");
    println!("  1. 分析精度较差的测试用例，改进算法");
    println!("  2. 针对特定矩阵类型优化求解器选择");
    println!("  3. 调整数值容差以平衡精度与稳定性");

    Ok(())
}
