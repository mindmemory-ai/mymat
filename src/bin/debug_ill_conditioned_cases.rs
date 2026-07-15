#![allow(clippy::needless_range_loop, clippy::type_complexity)]
use mymat::backends::cpu_single::{MatrixPropsImpl, SolverOpsImpl};
use mymat::{Matrix, MatrixProps, SolverOps, Vector};
use std::fs;

fn main() {
    println!("🔧 调试病态矩阵专项案例");
    println!("==================================================");

    // 读取基准测试数据，找到最差的几个ill-conditioned案例
    let benchmark_data = match fs::read_to_string("benchmark_data/numpy_benchmarks.json") {
        Ok(content) => content,
        Err(e) => {
            println!("❌ 无法读取基准数据: {}", e);
            return;
        }
    };

    // 解析JSON并找到最差的ill-conditioned案例
    let json_data: serde_json::Value = match serde_json::from_str(&benchmark_data) {
        Ok(data) => data,
        Err(e) => {
            println!("❌ JSON解析错误: {}", e);
            return;
        }
    };

    let solver = SolverOpsImpl;
    let matrix_props = MatrixPropsImpl;

    // 查找3x3 ill-conditioned案例（基准测试中最差的）
    if let Some(test_cases) = json_data.as_array() {
        for case in test_cases {
            let operation = case["operation"].as_str().unwrap_or("");
            let matrix_type = case["matrix_type"].as_str().unwrap_or("");
            let size = case["size"].as_array().unwrap();

            if operation == "linear_solve"
                && matrix_type == "ill_conditioned"
                && size[0].as_u64() == Some(3)
                && size[1].as_u64() == Some(3)
            {
                println!("🎯 找到3x3病态矩阵案例");

                // 重建测试矩阵
                let matrix_data = case["matrix"].as_array().unwrap();
                let mut a = Matrix::new(3, 3);
                for i in 0..3 {
                    for j in 0..3 {
                        let idx = i * 3 + j;
                        a.set(i, j, matrix_data[idx].as_f64().unwrap());
                    }
                }

                let vector_data = case["vector"].as_array().unwrap();
                let mut b = Vector::new(3);
                for i in 0..3 {
                    b.set(i, vector_data[i].as_f64().unwrap());
                }

                println!("📊 测试矩阵 A:");
                for i in 0..3 {
                    print!("  [");
                    for j in 0..3 {
                        print!("{:12.6e}", a.get(i, j));
                    }
                    println!("]");
                }

                println!(
                    "\n📊 向量 b: [{:.6e}, {:.6e}, {:.6e}]",
                    b.get(0),
                    b.get(1),
                    b.get(2)
                );

                // 分析矩阵属性
                let det = matrix_props.determinant(&a);
                let cond_num = matrix_props.condition_number(&a);
                let rank = matrix_props.rank(&a);

                println!("\n🔍 矩阵属性:");
                println!("  行列式: {:.6e}", det);
                println!("  条件数: {:.6e}", cond_num);
                println!("  秩: {}", rank);
                println!("  维度: {}x{}", a.rows, a.cols);

                // 检查求解器路由逻辑
                use mymat::utils::numerical_precision::*;

                println!("\n🔍 求解器路由检查:");
                println!(
                    "  decomposition_tolerance: {:.6e}",
                    decomposition_tolerance()
                );
                println!(
                    "  extreme_condition_threshold: {:.6e}",
                    extreme_condition_threshold()
                );
                println!(
                    "  moderate_condition_threshold: {:.6e}",
                    moderate_condition_threshold()
                );

                println!(
                    "  |det| < tolerance: {}",
                    det.abs() < decomposition_tolerance()
                );
                println!("  rank < rows: {}", rank < a.rows);
                println!(
                    "  cond > extreme_threshold: {}",
                    cond_num > extreme_condition_threshold()
                );
                println!(
                    "  cond > moderate_threshold: {}",
                    cond_num > moderate_condition_threshold()
                );

                // 预测求解路径
                if det.abs() < decomposition_tolerance() || rank < a.rows {
                    println!("  => 应该路由到: solve_rank_deficient");
                } else if cond_num > extreme_condition_threshold() {
                    println!("  => 应该路由到: solve_ill_conditioned (SVD极端方法)");
                } else if cond_num > moderate_condition_threshold() {
                    println!("  => 应该路由到: solve_ill_conditioned (SVD中等方法)");
                } else {
                    println!("  => 应该路由到: 常规求解器");
                }

                // 实际求解
                println!("\n🧪 MyMat求解:");
                let x_mymat = solver.solve(&a, &b).unwrap();
                println!(
                    "  解: [{:.6e}, {:.6e}, {:.6e}]",
                    x_mymat.get(0),
                    x_mymat.get(1),
                    x_mymat.get(2)
                );

                // 计算残差
                let mut residual_norm = 0.0;
                for i in 0..3 {
                    let mut ax_i = 0.0;
                    for j in 0..3 {
                        ax_i += a.get(i, j) * x_mymat.get(j);
                    }
                    residual_norm += (ax_i - b.get(i)).powi(2);
                }
                residual_norm = residual_norm.sqrt();
                println!("  残差范数: {:.6e}", residual_norm);

                // 与NumPy对比
                if let Some(numpy_solution) = case["numpy_solve_solution"].as_array() {
                    println!("\n📊 与NumPy对比:");
                    println!(
                        "  NumPy解: [{:.6e}, {:.6e}, {:.6e}]",
                        numpy_solution[0].as_f64().unwrap(),
                        numpy_solution[1].as_f64().unwrap(),
                        numpy_solution[2].as_f64().unwrap()
                    );

                    let mut max_error: f64 = 0.0;
                    for i in 0..3 {
                        let error = (x_mymat.get(i) - numpy_solution[i].as_f64().unwrap()).abs();
                        max_error = max_error.max(error);
                        println!("  误差[{}]: {:.6e}", i, error);
                    }
                    println!("  最大误差: {:.6e}", max_error);

                    if max_error > 1e-6 {
                        println!("⚠️  误差超出可接受范围！需要进一步分析");

                        // 尝试不同的求解方法
                        println!("\n🔬 尝试其他求解方法:");

                        // 方法1: 直接伪逆
                        let a_pinv = solver.pseudoinverse(&a);
                        let mut x_pinv = Vector::new(3);
                        for i in 0..3 {
                            let mut sum = 0.0;
                            for j in 0..3 {
                                sum += a_pinv.get(i, j) * b.get(j);
                            }
                            x_pinv.set(i, sum);
                        }
                        println!(
                            "  伪逆解: [{:.6e}, {:.6e}, {:.6e}]",
                            x_pinv.get(0),
                            x_pinv.get(1),
                            x_pinv.get(2)
                        );

                        // 方法2: 最小二乘
                        let x_ls = solver.least_squares(&a, &b).unwrap();
                        println!(
                            "  最小二乘解: [{:.6e}, {:.6e}, {:.6e}]",
                            x_ls.get(0),
                            x_ls.get(1),
                            x_ls.get(2)
                        );
                    } else {
                        println!("✅ 误差在可接受范围内");
                    }
                }

                // 只分析第一个找到的案例
                break;
            }
        }
    }
}
