#![allow(clippy::needless_range_loop, clippy::type_complexity)]
use serde_json::Value;
use std::fs;
// use mymat::backends::cpu_single::{SolverOpsImpl, DecompositionOpsImpl};
// use mymat::{Matrix, Vector, SolverOps, MatrixProps, DecompositionOps};

fn main() {
    println!("🔍 Poor Cases深度分析工具");
    println!("==================================================");

    // 读取基准测试结果
    let benchmark_data = fs::read_to_string("benchmark_data/mymat_comparison_results.json")
        .expect("无法读取基准测试结果文件");

    let results: Value = serde_json::from_str(&benchmark_data).expect("无法解析JSON数据");

    // 提取poor cases
    let mut poor_cases = Vec::new();
    let mut fair_cases = Vec::new();
    let mut acceptable_cases = Vec::new();

    if let Some(detailed_results) = results["detailed_results"].as_array() {
        for case in detailed_results {
            if let Some(accuracy) = case["accuracy_comparison"].as_object() {
                if let Some(classification) = accuracy["error_classification"].as_str() {
                    let max_error = accuracy["max_error"].as_f64().unwrap_or(0.0);
                    let case_info = (
                        case["case_name"].as_str().unwrap_or("unknown").to_string(),
                        case["matrix_type"]
                            .as_str()
                            .unwrap_or("unknown")
                            .to_string(),
                        case["operation"].as_str().unwrap_or("unknown").to_string(),
                        case["size"]
                            .as_array()
                            .map(|arr| {
                                (
                                    arr[0].as_u64().unwrap_or(0) as usize,
                                    arr[1].as_u64().unwrap_or(0) as usize,
                                )
                            })
                            .unwrap_or((0, 0)),
                        max_error,
                    );

                    match classification {
                        "poor" => poor_cases.push(case_info),
                        "fair" => fair_cases.push(case_info),
                        "acceptable" => acceptable_cases.push(case_info),
                        _ => {}
                    }
                }
            }
        }
    }

    // 按错误大小排序
    poor_cases.sort_by(|a, b| b.4.partial_cmp(&a.4).unwrap());
    fair_cases.sort_by(|a, b| b.4.partial_cmp(&a.4).unwrap());
    acceptable_cases.sort_by(|a, b| b.4.partial_cmp(&a.4).unwrap());

    println!("📊 分类统计:");
    println!("  Poor cases: {} 个", poor_cases.len());
    println!("  Fair cases: {} 个", fair_cases.len());
    println!("  Acceptable cases: {} 个", acceptable_cases.len());
    println!();

    // 分析poor cases的模式
    analyze_case_patterns("Poor Cases", &poor_cases);
    if !fair_cases.is_empty() {
        analyze_case_patterns("Fair Cases", &fair_cases[..fair_cases.len().min(10)]);
    }

    // 详细分析前10个最差案例
    println!("🔬 前10个最差案例详细分析:");
    println!("==================================================");

    for (i, case) in poor_cases.iter().take(10).enumerate() {
        println!("{}. {} ({})", i + 1, case.0, case.1);
        println!(
            "   操作: {}, 尺寸: {}x{}, 误差: {:.2e}",
            case.2, case.3 .0, case.3 .1, case.4
        );

        // 分析案例特征
        analyze_case_characteristics(&case.0, case.3, case.4);
        println!();
    }

    // 给出改进建议
    provide_improvement_suggestions(&poor_cases, &fair_cases);
}

fn analyze_case_patterns(category: &str, cases: &[(String, String, String, (usize, usize), f64)]) {
    println!("📈 {} 模式分析:", category);

    // 按矩阵类型统计
    let mut type_counts = std::collections::HashMap::new();
    let mut operation_counts = std::collections::HashMap::new();
    let mut size_ranges = std::collections::HashMap::new();

    for case in cases {
        *type_counts.entry(&case.1).or_insert(0) += 1;
        *operation_counts.entry(&case.2).or_insert(0) += 1;

        let size_category = categorize_size(case.3);
        *size_ranges.entry(size_category).or_insert(0) += 1;
    }

    println!("  矩阵类型分布:");
    for (matrix_type, count) in type_counts {
        println!("    {}: {} 个", matrix_type, count);
    }

    println!("  操作类型分布:");
    for (operation, count) in operation_counts {
        println!("    {}: {} 个", operation, count);
    }

    println!("  尺寸分布:");
    for (size_range, count) in size_ranges {
        println!("    {}: {} 个", size_range, count);
    }
    println!();
}

fn categorize_size(size: (usize, usize)) -> String {
    let max_dim = size.0.max(size.1);
    let _min_dim = size.0.min(size.1);

    if max_dim >= 32 {
        "大型 (≥32)"
    } else if max_dim >= 16 {
        "中大型 (16-31)"
    } else if max_dim >= 8 {
        "中型 (8-15)"
    } else if max_dim >= 4 {
        "小型 (4-7)"
    } else {
        "微型 (≤3)"
    }
    .to_string()
        + &format!(" [{}x{}]", size.0, size.1)
}

fn analyze_case_characteristics(case_name: &str, size: (usize, usize), error: f64) {
    println!("   特征分析:");

    // 尺寸特征
    if size.0 != size.1 {
        if size.0 > size.1 {
            println!("     - 超定系统 (m>n): {}x{}", size.0, size.1);
        } else {
            println!("     - 欠定系统 (m<n): {}x{}", size.0, size.1);
        }
    } else {
        println!("     - 方阵系统: {}x{}", size.0, size.1);
    }

    // 尺寸特征
    let max_dim = size.0.max(size.1);
    if max_dim >= 32 {
        println!("     - 大型矩阵 (可能需要专用算法)");
    } else if max_dim >= 16 {
        println!("     - 中大型矩阵 (已使用ULTIMATE treatment)");
    }

    // 矩阵类型特征
    if case_name.contains("ill_conditioned") {
        println!("     - 病态矩阵 (高条件数)");
    }
    if case_name.contains("rank_deficient") {
        println!("     - 秩亏缺矩阵");
    }
    if case_name.contains("near_singular") {
        println!("     - 近奇异矩阵");
    }

    // 误差级别
    if error > 1e10 {
        println!("     - 极端误差 (>1e10) - 需要特殊处理");
    } else if error > 1e8 {
        println!("     - 严重误差 (>1e8) - 算法需要改进");
    } else if error > 1e6 {
        println!("     - 显著误差 (>1e6) - 可能需要更强正则化");
    } else {
        println!("     - 中等误差 (<1e6) - 接近可接受范围");
    }
}

fn provide_improvement_suggestions(
    poor_cases: &[(String, String, String, (usize, usize), f64)],
    _fair_cases: &[(String, String, String, (usize, usize), f64)],
) {
    println!("💡 改进建议:");
    println!("==================================================");

    // 统计各类问题
    let total_ill_conditioned = poor_cases
        .iter()
        .filter(|c| c.0.contains("ill_conditioned"))
        .count();
    let total_rank_deficient = poor_cases
        .iter()
        .filter(|c| c.0.contains("rank_deficient"))
        .count();
    let total_large_matrices = poor_cases
        .iter()
        .filter(|c| c.3 .0.max(c.3 .1) >= 16)
        .count();
    let total_extreme_errors = poor_cases.iter().filter(|c| c.4 > 1e10).count();

    println!("🎯 优先级改进目标:");
    if total_extreme_errors > 0 {
        println!("  1. 极端误差处理 ({} 个案例)", total_extreme_errors);
        println!("     - 实现更激进的SVD截断策略");
        println!("     - 考虑混合正则化方法 (Tikhonov + Truncated SVD)");
    }

    if total_ill_conditioned > 0 {
        println!("  2. 病态矩阵算法优化 ({} 个案例)", total_ill_conditioned);
        println!("     - 改进条件数检测精度");
        println!("     - 实现自适应正则化参数选择");
    }

    if total_large_matrices > 0 {
        println!("  3. 大型矩阵专用算法 ({} 个案例)", total_large_matrices);
        println!("     - 开发分块算法处理大型矩阵");
        println!("     - 实现迭代求解器作为备选");
    }

    if total_rank_deficient > 0 {
        println!("  4. 秩亏缺系统改进 ({} 个案例)", total_rank_deficient);
        println!("     - 优化最小范数解算法");
        println!("     - 改进奇异值检测阈值");
    }

    println!();
    println!("🔧 具体技术建议:");
    println!("  - 实现多层次截断策略 (基于矩阵尺寸和条件数)");
    println!("  - 添加残差分析和迭代修正");
    println!("  - 考虑预条件技术改善矩阵条件数");
    println!("  - 实现混合精度计算策略");
}
