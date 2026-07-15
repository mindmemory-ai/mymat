#![allow(clippy::needless_range_loop, clippy::type_complexity)]
use mymat::backends::cpu_single::{DecompositionOpsImpl, MatrixPropsImpl, SolverOpsImpl};
use mymat::utils::numerical_precision::*;
use mymat::{DecompositionOps, Matrix, MatrixProps, SolverOps, Vector};
use std::fs;

fn main() {
    println!("🔬 极端病态矩阵专项分析");
    println!("==================================================");

    // 读取基准测试数据
    let benchmark_data = match fs::read_to_string("benchmark_data/numpy_benchmarks.json") {
        Ok(content) => content,
        Err(e) => {
            println!("❌ 无法读取基准数据: {}", e);
            return;
        }
    };

    let json_data: serde_json::Value = match serde_json::from_str(&benchmark_data) {
        Ok(data) => data,
        Err(e) => {
            println!("❌ JSON解析错误: {}", e);
            return;
        }
    };

    let solver = SolverOpsImpl;
    let matrix_props = MatrixPropsImpl;
    let decomp = DecompositionOpsImpl;

    // 查找16x21 ill-conditioned案例（最差的）
    if let Some(test_cases) = json_data.as_array() {
        for case in test_cases {
            let operation = case["operation"].as_str().unwrap_or("");
            let matrix_type = case["matrix_type"].as_str().unwrap_or("");
            let size = case["size"].as_array().unwrap();

            if operation == "linear_solve"
                && matrix_type == "ill_conditioned"
                && size[0].as_u64() == Some(16)
                && size[1].as_u64() == Some(21)
            {
                println!("🎯 找到极端病态矩阵案例: 16x21");

                // 重建测试矩阵
                let matrix_data = case["matrix"].as_array().unwrap();
                let mut a = Matrix::new(16, 21);
                for i in 0..16 {
                    for j in 0..21 {
                        let idx = i * 21 + j;
                        a.set(i, j, matrix_data[idx].as_f64().unwrap());
                    }
                }

                let vector_data = case["vector"].as_array().unwrap();
                let mut b = Vector::new(16);
                for i in 0..16 {
                    b.set(i, vector_data[i].as_f64().unwrap());
                }

                println!("\n📊 矩阵属性分析:");
                let _det = matrix_props.determinant(&a); // 这可能会有问题，因为不是方阵
                let cond_num = matrix_props.condition_number(&a);
                let rank = matrix_props.rank(&a);

                println!("  维度: {}x{} (超定系统)", a.rows, a.cols);
                println!("  条件数: {:.6e}", cond_num);
                println!("  秩: {}", rank);
                // println!("  行列式: {:.6e} (注：非方阵，可能无效)", det);

                println!("\n🔍 SVD分析:");
                let (u, sigma, v) = decomp.svd(&a);
                println!(
                    "  U: {}x{}, Σ: {}x{}, V: {}x{}",
                    u.rows, u.cols, sigma.rows, sigma.cols, v.rows, v.cols
                );

                // 分析奇异值
                println!("  奇异值分布:");
                let min_dim = a.rows.min(a.cols);
                let mut singular_values = Vec::new();
                for i in 0..min_dim {
                    if i < sigma.rows && i < sigma.cols {
                        let sv = sigma.get(i, i);
                        singular_values.push(sv);
                        println!("    σ[{}] = {:.6e}", i, sv);
                    }
                }

                if !singular_values.is_empty() {
                    let max_sv = singular_values[0];
                    let min_sv = *singular_values
                        .iter()
                        .min_by(|a, b| a.partial_cmp(b).unwrap())
                        .unwrap();
                    let condition_from_sv = if min_sv > 0.0 {
                        max_sv / min_sv
                    } else {
                        f64::INFINITY
                    };
                    println!("  从奇异值计算的条件数: {:.6e}", condition_from_sv);

                    // 分析数值零奇异值
                    let mut effective_rank = 0;
                    for &sv in &singular_values {
                        if sv > svd_truncation_tolerance() {
                            effective_rank += 1;
                        }
                    }
                    println!(
                        "  有效秩 (tolerance={:.2e}): {}",
                        svd_truncation_tolerance(),
                        effective_rank
                    );
                }

                println!("\n🔍 求解器路由分析:");
                println!("  extreme_threshold: {:.2e}", extreme_condition_threshold());
                println!(
                    "  moderate_threshold: {:.2e}",
                    moderate_condition_threshold()
                );
                println!(
                    "  cond > extreme: {}",
                    cond_num > extreme_condition_threshold()
                );
                println!(
                    "  cond > moderate: {}",
                    cond_num > moderate_condition_threshold()
                );

                // 预测求解路径
                if cond_num > extreme_condition_threshold() {
                    println!("  => 预期路由: solve_ill_conditioned (SVD极端方法)");
                } else if cond_num > moderate_condition_threshold() {
                    println!("  => 预期路由: solve_ill_conditioned (SVD中等方法)");
                } else {
                    println!("  => 预期路由: enhanced_least_squares (超定系统)");
                }

                println!("\n🧪 多种求解方法对比:");

                // 方法1: 当前的solve
                println!("📊 方法1: 标准solve");
                let x1 = solver.solve(&a, &b).unwrap();
                print!("  解前5项: [");
                for i in 0..5.min(x1.len) {
                    print!("{:.6e}", x1.get(i));
                    if i < 4.min(x1.len - 1) {
                        print!(", ");
                    }
                }
                println!("]");

                // 计算残差
                let mut residual_norm1 = 0.0;
                for i in 0..16 {
                    let mut ax_i = 0.0;
                    for j in 0..21 {
                        ax_i += a.get(i, j) * x1.get(j);
                    }
                    residual_norm1 += (ax_i - b.get(i)).powi(2);
                }
                residual_norm1 = residual_norm1.sqrt();
                println!("  残差范数: {:.6e}", residual_norm1);

                // 方法2: 直接最小二乘
                println!("\n📊 方法2: 标准最小二乘");
                let x2 = solver.least_squares(&a, &b).unwrap();
                print!("  解前5项: [");
                for i in 0..5.min(x2.len) {
                    print!("{:.6e}", x2.get(i));
                    if i < 4.min(x2.len - 1) {
                        print!(", ");
                    }
                }
                println!("]");

                let mut residual_norm2 = 0.0;
                for i in 0..16 {
                    let mut ax_i = 0.0;
                    for j in 0..21 {
                        ax_i += a.get(i, j) * x2.get(j);
                    }
                    residual_norm2 += (ax_i - b.get(i)).powi(2);
                }
                residual_norm2 = residual_norm2.sqrt();
                println!("  残差范数: {:.6e}", residual_norm2);

                // 方法3: 伪逆方法
                println!("\n📊 方法3: 伪逆方法");
                let a_pinv = solver.pseudoinverse(&a);
                let mut x3 = Vector::new(21);
                for i in 0..21 {
                    let mut sum = 0.0;
                    for j in 0..16 {
                        sum += a_pinv.get(i, j) * b.get(j);
                    }
                    x3.set(i, sum);
                }
                print!("  解前5项: [");
                for i in 0..5.min(x3.len) {
                    print!("{:.6e}", x3.get(i));
                    if i < 4.min(x3.len - 1) {
                        print!(", ");
                    }
                }
                println!("]");

                let mut residual_norm3 = 0.0;
                for i in 0..16 {
                    let mut ax_i = 0.0;
                    for j in 0..21 {
                        ax_i += a.get(i, j) * x3.get(j);
                    }
                    residual_norm3 += (ax_i - b.get(i)).powi(2);
                }
                residual_norm3 = residual_norm3.sqrt();
                println!("  残差范数: {:.6e}", residual_norm3);

                // 与NumPy对比
                if let Some(numpy_solution) = case["numpy_lstsq_solution"].as_array() {
                    println!("\n📊 与NumPy lstsq对比:");
                    print!("  NumPy解前5项: [");
                    for i in 0..5.min(numpy_solution.len()) {
                        print!("{:.6e}", numpy_solution[i].as_f64().unwrap());
                        if i < 4.min(numpy_solution.len() - 1) {
                            print!(", ");
                        }
                    }
                    println!("]");

                    // 计算与三种方法的误差
                    println!("\n📊 误差对比 (前5项):");
                    for method_idx in 1..=3 {
                        let x_method = match method_idx {
                            1 => &x1,
                            2 => &x2,
                            3 => &x3,
                            _ => continue,
                        };

                        let mut max_error: f64 = 0.0;
                        print!("  方法{}误差: [", method_idx);
                        for i in 0..5.min(numpy_solution.len()).min(x_method.len) {
                            let error =
                                (x_method.get(i) - numpy_solution[i].as_f64().unwrap()).abs();
                            max_error = max_error.max(error);
                            print!("{:.6e}", error);
                            if i < 4.min(numpy_solution.len() - 1).min(x_method.len - 1) {
                                print!(", ");
                            }
                        }
                        println!("], 最大误差: {:.6e}", max_error);
                    }
                }

                // 只分析第一个找到的案例
                break;
            }
        }
    }
}
