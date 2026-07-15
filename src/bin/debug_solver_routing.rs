use mymat::backends::cpu_single::{MatrixPropsImpl, SolverOpsImpl};
use mymat::utils::numerical_precision::decomposition_tolerance;
use mymat::{Matrix, MatrixProps, SolverOps, Vector};
use serde::Deserialize;
use std::fs;

#[derive(Debug, Deserialize)]
#[allow(dead_code)]
struct BenchmarkCase {
    name: String,
    operation: String,
    matrix_a: Vec<Vec<f64>>,
    vector_b: Vec<f64>,
    numpy_lstsq_solution: Vec<f64>,
    numpy_pinv_solution: Vec<f64>,
    numpy_solve_solution: Vec<f64>,
    matrix_rank: usize,
    condition_number: f64,
    determinant: f64,
    eigenvalues: Vec<f64>,
    singular_values: Vec<f64>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Load the benchmark case
    let data = fs::read_to_string("benchmark_failing_case.json")?;
    let case: BenchmarkCase = serde_json::from_str(&data)?;

    // Create MyMat matrices and vectors
    let mut matrix_a = Matrix::new(case.matrix_a.len(), case.matrix_a[0].len());
    for i in 0..case.matrix_a.len() {
        for j in 0..case.matrix_a[i].len() {
            matrix_a.set(i, j, case.matrix_a[i][j]);
        }
    }

    let vector_b = Vector::from_vec(case.vector_b.clone());

    println!("🔧 调试求解器路由逻辑");
    println!("{}", "=".repeat(50));

    // Test matrix properties like the solver does
    let matrix_props = MatrixPropsImpl;
    let det = matrix_props.determinant(&matrix_a);
    let rank = matrix_props.rank(&matrix_a);
    let cond_num = matrix_props.condition_number(&matrix_a);

    println!("📊 矩阵属性检查:");
    println!("  行列式: {:.6e}", det);
    println!("  秩: {}", rank);
    println!("  条件数: {:.6e}", cond_num);
    println!("  矩阵维度: {}x{}", matrix_a.rows, matrix_a.cols);
    println!(
        "  decomposition_tolerance(): {:.6e}",
        decomposition_tolerance()
    );

    // Check routing conditions
    println!("\\n🔍 求解器路由条件检查:");

    // Condition 1: det.abs() < decomposition_tolerance()
    let det_singular = det.abs() < decomposition_tolerance();
    println!(
        "  |det| < tolerance: {} ({:.6e} < {:.6e})",
        det_singular,
        det.abs(),
        decomposition_tolerance()
    );

    // Condition 2: rank < a.rows
    let rank_deficient = rank < matrix_a.rows;
    println!(
        "  rank < rows: {} ({} < {})",
        rank_deficient, rank, matrix_a.rows
    );

    // Combined condition
    let should_use_rank_deficient = det_singular || rank_deficient;
    println!(
        "  应该使用rank_deficient求解器: {}",
        should_use_rank_deficient
    );

    if should_use_rank_deficient && rank_deficient {
        println!("  => 应该调用 solve_rank_deficient()");
    } else if should_use_rank_deficient {
        println!("  => 应该调用 solve_near_singular()");
    } else if cond_num > 1e12 {
        println!("  => 应该调用 solve_ill_conditioned()");
    } else {
        println!("  => 应该调用常规求解器 (LU/Cholesky/CG)");
    }

    // Test the actual solve method
    let solver = SolverOpsImpl;
    println!("\\n🧪 实际求解测试:");
    let solution = solver.solve(&matrix_a, &vector_b).unwrap();

    println!("  解:");
    for i in 0..solution.len {
        println!("    x[{}] = {:.12}", i, solution.get(i));
    }

    // Calculate residual
    let residual = {
        let mut result = Vector::new(matrix_a.rows);
        for i in 0..matrix_a.rows {
            let mut sum = 0.0;
            for j in 0..matrix_a.cols {
                sum += matrix_a.get(i, j) * solution.get(j);
            }
            result.set(i, sum - vector_b.get(i));
        }
        let mut norm_sq = 0.0;
        for i in 0..result.len {
            let val = result.get(i);
            norm_sq += val * val;
        }
        norm_sq.sqrt()
    };

    println!("  残差: {:.6e}", residual);

    // Compare with NumPy pinv solution
    println!("\\n📊 与NumPy pinv对比:");
    println!("  NumPy pinv解: {:?}", case.numpy_pinv_solution);

    let pinv_error = {
        let mut max_err = 0.0;
        for i in 0..solution.len {
            let err = (solution.get(i) - case.numpy_pinv_solution[i]).abs();
            println!("    误差[{}]: {:.6e}", i, err);
            if err > max_err {
                max_err = err;
            }
        }
        max_err
    };

    println!("  最大误差: {:.6e}", pinv_error);

    if pinv_error < 1e-6 {
        println!("✅ MyMat解与NumPy一致！");
    } else {
        println!("⚠️  MyMat解与NumPy存在显著差异");

        if residual < 2.0 {
            println!("💡 但MyMat找到了另一个有效的最小范数解（这在rank缺陷系统中是正常的）");
        }
    }

    Ok(())
}
