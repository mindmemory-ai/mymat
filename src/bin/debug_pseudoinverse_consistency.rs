use mymat::backends::cpu_single::{DecompositionOpsImpl, SolverOpsImpl};
use mymat::{DecompositionOps, Matrix, SolverOps, Vector};

fn main() {
    println!("🔧 调试伪逆算法一致性");
    println!("==================================================");

    // 创建一个简单的秩亏缺矩阵进行测试
    let mut a = Matrix::<f64>::new(4, 4);
    a.set(0, 0, 1.0);
    a.set(0, 1, 2.0);
    a.set(0, 2, 3.0);
    a.set(0, 3, 4.0);
    a.set(1, 0, 2.0);
    a.set(1, 1, 4.0);
    a.set(1, 2, 6.0);
    a.set(1, 3, 8.0);
    a.set(2, 0, 3.0);
    a.set(2, 1, 6.0);
    a.set(2, 2, 9.0);
    a.set(2, 3, 12.0);
    a.set(3, 0, 1.0);
    a.set(3, 1, 1.0);
    a.set(3, 2, 1.0);
    a.set(3, 3, 1.0);

    let mut b = Vector::<f64>::new(4);
    b.set(0, 1.0);
    b.set(1, 2.0);
    b.set(2, 3.0);
    b.set(3, 4.0);

    let solver = SolverOpsImpl;
    let decomp = DecompositionOpsImpl;

    println!("📊 测试矩阵 A:");
    for i in 0..4 {
        print!("  [");
        for j in 0..4 {
            print!("{:8.3}", a.get(i, j));
        }
        println!("]");
    }

    println!(
        "\n📊 向量 b: [{:.3}, {:.3}, {:.3}, {:.3}]",
        b.get(0),
        b.get(1),
        b.get(2),
        b.get(3)
    );

    // 方法1: 使用solve (will route to solve_rank_deficient internally)
    println!("\n🔍 方法1: solve (with rank-deficient routing)");
    let x1 = solver.solve(&a, &b).unwrap();
    println!(
        "  解 x1: [{:.6}, {:.6}, {:.6}, {:.6}]",
        x1.get(0),
        x1.get(1),
        x1.get(2),
        x1.get(3)
    );

    // 方法2: 使用pseudoinverse然后求解
    println!("\n🔍 方法2: pseudoinverse * b");
    let a_pinv = solver.pseudoinverse(&a);
    let mut x2 = Vector::<f64>::new(4);
    for i in 0..4 {
        let mut sum: f64 = 0.0;
        for j in 0..4 {
            sum += a_pinv.get(i, j) * b.get(j);
        }
        x2.set(i, sum);
    }
    println!(
        "  解 x2: [{:.6}, {:.6}, {:.6}, {:.6}]",
        x2.get(0),
        x2.get(1),
        x2.get(2),
        x2.get(3)
    );

    // 方法3: 直接SVD分解验证
    println!("\n🔍 方法3: 直接SVD验证");
    let (u, sigma, v) = decomp.svd(&a);

    println!("  SVD分解结果:");
    println!(
        "  U矩阵: {}x{}, V矩阵: {}x{}, Sigma: {}x{}",
        u.rows, u.cols, v.rows, v.cols, sigma.rows, sigma.cols
    );

    println!("  奇异值:");
    for i in 0..sigma.rows.min(sigma.cols) {
        println!("    σ[{}] = {:.6e}", i, sigma.get(i, i));
    }

    // 比较三种方法的差异
    println!("\n📊 方法差异比较:");
    for i in 0..4 {
        let diff_1_2 = (x1.get(i) - x2.get(i)).abs();
        println!(
            "  x[{}]: 方法1={:.6}, 方法2={:.6}, 差异={:.6e}",
            i,
            x1.get(i),
            x2.get(i),
            diff_1_2
        );
    }

    // 验证解的有效性（计算残差）
    println!("\n🧪 残差验证:");

    // 残差1: ||A*x1 - b||
    let mut ax1_minus_b: f64 = 0.0;
    for i in 0..4 {
        let mut ax1_i: f64 = 0.0;
        for j in 0..4 {
            ax1_i += a.get(i, j) * x1.get(j);
        }
        ax1_minus_b += (ax1_i - b.get(i)).powi(2);
    }
    ax1_minus_b = ax1_minus_b.sqrt();

    // 残差2: ||A*x2 - b||
    let mut ax2_minus_b: f64 = 0.0;
    for i in 0..4 {
        let mut ax2_i: f64 = 0.0;
        for j in 0..4 {
            ax2_i += a.get(i, j) * x2.get(j);
        }
        ax2_minus_b += (ax2_i - b.get(i)).powi(2);
    }
    ax2_minus_b = ax2_minus_b.sqrt();

    println!("  方法1残差: {:.6e}", ax1_minus_b);
    println!("  方法2残差: {:.6e}", ax2_minus_b);

    // 检查解的范数（最小范数特性）
    let x1_norm = (0..4).map(|i| x1.get(i).powi(2)).sum::<f64>().sqrt();
    let x2_norm = (0..4).map(|i| x2.get(i).powi(2)).sum::<f64>().sqrt();

    println!("\n📏 解的范数比较:");
    println!("  方法1范数: {:.6}", x1_norm);
    println!("  方法2范数: {:.6}", x2_norm);

    if (x1_norm - x2_norm).abs() > 1e-10 {
        println!("⚠️  范数差异显著，存在算法不一致！");
    } else {
        println!("✅ 范数一致，算法正常");
    }
}
