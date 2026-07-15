use std::fs;
// use serde::{Deserialize};
use mymat::backends::cpu_single::{DecompositionOpsImpl, MatrixPropsImpl, SolverOpsImpl};
use mymat::{DecompositionOps, Matrix, MatrixProps, SolverOps, Vector};

#[derive(Debug, serde::Deserialize)]
#[allow(dead_code)]
struct BenchmarkCase {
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

    println!("🔍 测试基准案例: rank_deficient_4x4");
    println!("{}", "=".repeat(60));

    // Display matrix properties from NumPy
    println!("📊 NumPy基准信息:");
    println!("  矩阵维度: {}x{}", matrix_a.rows, matrix_a.cols);
    println!("  矩阵秩: {}", case.matrix_rank);
    println!("  条件数: {:.2e}", case.condition_number);
    println!("  行列式: {:.2e}", case.determinant);
    println!("  奇异值: {:?}", case.singular_values);

    // Test MyMat's matrix property calculations
    let matrix_props = MatrixPropsImpl;
    let mymat_rank = matrix_props.rank(&matrix_a);
    let mymat_det = matrix_props.determinant(&matrix_a);
    let mymat_cond = matrix_props.condition_number(&matrix_a);

    println!("\n📊 MyMat矩阵属性:");
    println!("  计算的秩: {}", mymat_rank);
    println!("  计算的行列式: {:.2e}", mymat_det);
    println!("  计算的条件数: {:.2e}", mymat_cond);

    // Test MyMat's SVD
    let decomp = DecompositionOpsImpl;
    let (_u, sigma, _v) = decomp.svd(&matrix_a);
    let mut mymat_singular_values = Vec::new();
    for i in 0..sigma.rows.min(sigma.cols) {
        mymat_singular_values.push(sigma.get(i, i));
    }
    println!("  SVD奇异值: {:?}", mymat_singular_values);

    // Test MyMat's solver
    let solver = SolverOpsImpl;
    println!("\n🔧 MyMat求解测试:");

    // Test main solve method
    let mymat_solution = solver.solve(&matrix_a, &vector_b).unwrap();
    let mymat_residual = {
        let mut result = Vector::new(matrix_a.rows);
        // Calculate A * x - b
        for i in 0..matrix_a.rows {
            let mut sum = 0.0;
            for j in 0..matrix_a.cols {
                sum += matrix_a.get(i, j) * mymat_solution.get(j);
            }
            result.set(i, sum - vector_b.get(i));
        }
        // Calculate norm
        let mut norm_sq = 0.0;
        for i in 0..result.len {
            let val = result.get(i);
            norm_sq += val * val;
        }
        norm_sq.sqrt()
    };

    println!("  MyMat solve解:");
    for i in 0..mymat_solution.len {
        println!("    x[{}] = {:.12}", i, mymat_solution.get(i));
    }
    println!("  MyMat残差: {:.6e}", mymat_residual);

    // For rank-deficient case, use the regular solve method which should detect and handle it
    // Since solve_rank_deficient is private, we'll focus on the main solve method
    println!("\n  (注意: solve方法应该自动检测rank缺陷并使用合适的算法)");
    // Since we're using the main solve method, the solution above should handle rank-deficiency

    // Compare with NumPy results
    println!("\n📊 与NumPy对比:");
    println!("  NumPy lstsq解: {:?}", case.numpy_lstsq_solution);
    println!("  NumPy pinv解:  {:?}", case.numpy_pinv_solution);

    // Calculate errors
    let lstsq_error = {
        let mut max_err = 0.0;
        for i in 0..mymat_solution.len {
            let err = (mymat_solution.get(i) - case.numpy_lstsq_solution[i]).abs();
            if err > max_err {
                max_err = err;
            }
        }
        max_err
    };

    let pinv_error = {
        let mut max_err = 0.0;
        for i in 0..mymat_solution.len {
            let err = (mymat_solution.get(i) - case.numpy_pinv_solution[i]).abs();
            if err > max_err {
                max_err = err;
            }
        }
        max_err
    };

    println!("\n🎯 误差分析:");
    println!("  MyMat solve vs NumPy lstsq: {:.6e}", lstsq_error);
    println!("  MyMat rank_deficient vs NumPy pinv: {:.6e}", pinv_error);

    // Determine success criteria
    let success_threshold = 1e-6;
    let solve_success = mymat_residual < 2.0; // Allow reasonable residual for rank-deficient
    let pinv_success = pinv_error < success_threshold;

    println!("\n✅ 测试结果:");
    println!("  Solve方法残差: {:.6e}", mymat_residual);
    println!("  与NumPy pinv误差: {:.6e}", pinv_error);
    println!(
        "  Solve方法: {} (残差 < 2.0)",
        if solve_success { "通过" } else { "失败" }
    );
    println!(
        "  与NumPy一致性: {} (误差 < 1e-6)",
        if pinv_success { "通过" } else { "失败" }
    );

    if solve_success && pinv_success {
        println!("🎉 所有测试通过！");
    } else {
        println!("⚠️  部分测试需要改进");
    }

    Ok(())
}
