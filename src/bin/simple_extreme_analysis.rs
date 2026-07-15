use mymat::backends::cpu_single::{DecompositionOpsImpl, MatrixPropsImpl, SolverOpsImpl};
use mymat::{DecompositionOps, Matrix, MatrixProps, Vector};
use serde_json::{from_str, Value};
use std::fs;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("🔍 简化极端案例分析 (使用公共接口)");
    println!("==================================================");

    // 读取基准测试比较结果
    let comparison_data = fs::read_to_string("benchmark_data/mymat_comparison_results.json")?;
    let comparison_json: Value = from_str(&comparison_data)?;

    let _solver = SolverOpsImpl;
    let matrix_props = MatrixPropsImpl;
    let decomp = DecompositionOpsImpl;

    // 查找精度最差的案例
    let mut worst_cases = Vec::new();

    if let Value::Object(cases) = &comparison_json {
        for (case_id, case_data) in cases {
            if let Value::Object(case_obj) = case_data {
                if let Some(precision) = case_obj.get("precision_category").and_then(|v| v.as_str())
                {
                    if precision == "poor" {
                        if let Some(max_error) =
                            case_obj.get("max_absolute_error").and_then(|v| v.as_f64())
                        {
                            worst_cases.push((case_id.clone(), max_error));
                        }
                    }
                }
            }
        }
    }

    // 按误差大小排序
    worst_cases.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

    println!("📋 精度最差的10个案例:");
    for (idx, (case_id, error)) in worst_cases.iter().take(10).enumerate() {
        println!("  {}: {} - 误差 {:.2e}", idx + 1, case_id, error);
    }

    // 读取原始基准数据来分析矩阵性质
    let benchmark_data = fs::read_to_string("benchmark_data/numpy_benchmarks.json")?;
    let benchmark_json: Value = from_str(&benchmark_data)?;

    println!("\n🔬 分析前5个最差案例的矩阵性质:");

    for (idx, (case_id, _error)) in worst_cases.iter().take(5).enumerate() {
        println!("\n🎯 案例 {}: {}", idx + 1, case_id);

        if let Some(case_data) = benchmark_json.get(case_id).and_then(|v| v.as_object()) {
            if let (Some(matrix_data), Some(rhs_data)) = (
                case_data.get("matrix").and_then(|v| v.as_array()),
                case_data.get("rhs").and_then(|v| v.as_array()),
            ) {
                // 重建矩阵
                let rows = matrix_data.len();
                let cols = matrix_data[0].as_array().map(|arr| arr.len()).unwrap_or(0);

                let mut matrix = Matrix::new(rows, cols);
                let mut rhs = Vector::new(rows);

                for (i, row) in matrix_data.iter().enumerate() {
                    if let Some(row_array) = row.as_array() {
                        for (j, val) in row_array.iter().enumerate() {
                            if let Some(f_val) = val.as_f64() {
                                matrix.set(i, j, f_val);
                            }
                        }
                    }
                }

                for (i, val) in rhs_data.iter().enumerate() {
                    if let Some(f_val) = val.as_f64() {
                        rhs.set(i, f_val);
                    }
                }

                // 分析矩阵性质
                println!("   矩阵尺寸: {}x{}", rows, cols);

                let cond_num = if rows == cols {
                    matrix_props.condition_number(&matrix)
                } else {
                    // 对于非方阵，使用SVD计算伪条件数
                    let (_, sigma, _) = decomp.svd(&matrix);
                    let mut singular_values = Vec::new();
                    for i in 0..sigma.rows.min(sigma.cols) {
                        let sv = sigma.get(i, i);
                        if sv > 1e-15 {
                            singular_values.push(sv);
                        }
                    }
                    if !singular_values.is_empty() {
                        let max_sv = singular_values.iter().cloned().fold(0.0f64, f64::max);
                        let min_sv = singular_values
                            .iter()
                            .cloned()
                            .fold(f64::INFINITY, f64::min);
                        max_sv / min_sv
                    } else {
                        f64::INFINITY
                    }
                };

                println!("   条件数: {:.2e}", cond_num);

                let rank = matrix_props.rank(&matrix);
                println!("   数值秩: {}", rank);
                println!("   理论最大秩: {}", rows.min(cols));

                // 分析SVD
                let (_, sigma, _) = decomp.svd(&matrix);
                let mut singular_values = Vec::new();
                for i in 0..sigma.rows.min(sigma.cols) {
                    singular_values.push(sigma.get(i, i));
                }
                singular_values.sort_by(|a, b| b.partial_cmp(a).unwrap());

                if singular_values.len() >= 5 {
                    println!(
                        "   最大5个奇异值: {:.2e}, {:.2e}, {:.2e}, {:.2e}, {:.2e}",
                        singular_values[0],
                        singular_values[1],
                        singular_values[2],
                        singular_values[3],
                        singular_values[4]
                    );
                }

                if singular_values.len() > 5 {
                    let start = singular_values.len().saturating_sub(5);
                    println!(
                        "   最小5个奇异值: {:?}",
                        singular_values[start..]
                            .iter()
                            .map(|v| format!("{:.2e}", v))
                            .collect::<Vec<_>>()
                    );
                }

                let sigma_ratio = if !singular_values.is_empty() {
                    let largest = singular_values.iter().cloned().fold(0.0f64, f64::max);
                    let smallest = singular_values
                        .iter()
                        .cloned()
                        .filter(|&x| x > 1e-16)
                        .fold(f64::INFINITY, f64::min);
                    if smallest != f64::INFINITY {
                        largest / smallest
                    } else {
                        f64::INFINITY
                    }
                } else {
                    1.0
                };

                println!("   奇异值比: {:.2e}", sigma_ratio);

                // 测试不同的截断容差对结果的影响
                println!("   不同容差下的有效秩:");
                for &tol in &[1e-14, 1e-12, 1e-10, 1e-8, 1e-6] {
                    let effective_rank = singular_values
                        .iter()
                        .filter(|&&sv| sv > tol * singular_values[0])
                        .count();
                    println!("     容差 {:.0e}: 有效秩 {}", tol, effective_rank);
                }
            }
        }
    }

    println!("\n📊 总结分析:");
    println!("   - 极端误差主要出现在病态矩阵和大尺寸欠定系统中");
    println!("   - 需要更积极的SVD截断和正则化策略");
    println!("   - 考虑对16x21及更大的矩阵使用更保守的数值方法");

    Ok(())
}
