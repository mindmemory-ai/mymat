use mymat::*;
use serde::{Deserialize, Serialize};
use std::fs;

#[derive(Deserialize, Serialize, Debug)]
struct TestCase {
    #[serde(rename = "A")]
    a: Vec<Vec<f64>>,
    b: Vec<f64>,
    expected_solution: Vec<f64>,
    expected_residual: f64,
    rank: usize,
    condition_number: f64,
    singular_values: Vec<f64>,
}

fn main() {
    println!("🔍 MyMat 4x4 Rank-deficient矩阵测试");
    println!("========================================");

    // 读取测试数据
    let test_data =
        fs::read_to_string("rank_deficient_4x4_test.json").expect("无法读取测试数据文件");
    let test_case: TestCase = serde_json::from_str(&test_data).expect("无法解析JSON数据");

    // 构造MyMat矩阵和向量
    let rows = test_case.a.len();
    let cols = test_case.a[0].len();
    let mut matrix = Matrix::new(rows, cols);

    for i in 0..rows {
        for j in 0..cols {
            matrix.set(i, j, test_case.a[i][j]);
        }
    }

    let mut vector = Vector::new(test_case.b.len());
    for i in 0..test_case.b.len() {
        vector.set(i, test_case.b[i]);
    }

    println!("📋 测试案例信息:");
    println!("  矩阵: {}x{}", rows, cols);
    println!("  Rank: {}", test_case.rank);
    println!("  条件数: {:.2e}", test_case.condition_number);
    println!("  奇异值: {:?}", test_case.singular_values);
    println!();

    println!("矩阵 A:");
    for i in 0..rows {
        print!("  [");
        for j in 0..cols {
            print!("{:.1}", matrix.get(i, j));
            if j < cols - 1 {
                print!(", ");
            }
        }
        println!("]");
    }
    println!();

    println!(
        "向量 b: {:?}",
        (0..vector.len).map(|i| vector.get(i)).collect::<Vec<_>>()
    );
    println!();

    // 使用MyMat求解
    let backend = CpuSingleBackend::new();

    // 先测试SVD是否正确
    println!("🔬 MyMat SVD分解:");
    let (_u, sigma, _v) = backend.svd(&matrix);

    println!("奇异值:");
    for i in 0..sigma.rows.min(sigma.cols) {
        println!("  σ[{}] = {:.6e}", i, sigma.get(i, i));
    }

    // 与NumPy奇异值比较
    let mut mymat_sigmas: Vec<f64> = (0..sigma.rows.min(sigma.cols))
        .map(|i| sigma.get(i, i))
        .collect();
    mymat_sigmas.sort_by(|a, b| b.partial_cmp(a).unwrap());
    let mut numpy_sigmas = test_case.singular_values.clone();
    numpy_sigmas.sort_by(|a, b| b.partial_cmp(a).unwrap());

    println!("MyMat奇异值 (排序): {:?}", mymat_sigmas);
    println!("NumPy奇异值 (排序): {:?}", numpy_sigmas);

    let sigma_error = mymat_sigmas
        .iter()
        .zip(numpy_sigmas.iter())
        .map(|(m, n)| (m - n).abs())
        .fold(0.0, f64::max);
    println!("奇异值最大误差: {:.2e}", sigma_error);
    println!();

    // 测试通用solve方法
    println!("🧮 MyMat求解结果:");
    let result = backend.solve(&matrix, &vector).unwrap();
    println!(
        "解向量: {:?}",
        (0..result.len).map(|i| result.get(i)).collect::<Vec<_>>()
    );

    // 计算残差
    let mut residual = Vector::new(rows);
    for i in 0..rows {
        let mut ax_i = 0.0;
        for j in 0..cols {
            ax_i += matrix.get(i, j) * result.get(j);
        }
        residual.set(i, vector.get(i) - ax_i);
    }

    let residual_norm = (0..residual.len)
        .map(|i| residual.get(i).powi(2))
        .sum::<f64>()
        .sqrt();
    println!("残差范数: {:.2e}", residual_norm);

    // 与期望结果比较
    let mut error = 0.0;
    for i in 0..result.len {
        let diff = result.get(i) - test_case.expected_solution[i];
        error += diff * diff;
    }
    error = error.sqrt();

    println!("与NumPy结果的误差: {:.2e}", error);
    println!("期望的解: {:?}", test_case.expected_solution);
    println!("期望的残差: {:.2e}", test_case.expected_residual);

    // 分析结果
    if error < 1e-10 {
        println!("✅ 测试通过! MyMat结果与NumPy一致");
    } else if error < 1e-6 {
        println!("⚠️  测试部分通过，存在小误差");
    } else {
        println!("❌ 测试失败! MyMat结果与NumPy差异很大");

        println!("\n🔬 详细调试:");

        // 测试rank计算
        let rank = backend.rank(&matrix);
        println!("MyMat计算的rank: {}", rank);

        // 测试条件数
        let cond = backend.condition_number(&matrix);
        println!("MyMat计算的条件数: {:.2e}", cond);

        // 测试直接的pseudoinverse
        use mymat::backends::cpu_single::solver_ops::SolverOpsImpl;
        let solver = SolverOpsImpl;
        let pinv = solver.pseudoinverse(&matrix);
        let x_pinv = solver.mat_vec_mul(&pinv, &vector);

        println!(
            "直接伪逆求解: {:?}",
            (0..x_pinv.len).map(|i| x_pinv.get(i)).collect::<Vec<_>>()
        );
    }
}
