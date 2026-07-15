use mymat::*;

fn main() {
    println!("🔬 MyMat SVD逐步调试");
    println!("========================================");

    // 创建测试矩阵 [[1,2],[2,4]]
    let mut matrix = Matrix::new(2, 2);
    matrix.set(0, 0, 1.0);
    matrix.set(0, 1, 2.0);
    matrix.set(1, 0, 2.0);
    matrix.set(1, 1, 4.0);

    println!("原始矩阵 A:");
    println!("  [{:.1}, {:.1}]", matrix.get(0, 0), matrix.get(0, 1));
    println!("  [{:.1}, {:.1}]", matrix.get(1, 0), matrix.get(1, 1));
    println!();

    let backend = CpuSingleBackend::new();

    // 步骤1: 计算A^T
    let at = backend.transpose(&matrix);
    println!("A^T:");
    println!("  [{:.1}, {:.1}]", at.get(0, 0), at.get(0, 1));
    println!("  [{:.1}, {:.1}]", at.get(1, 0), at.get(1, 1));
    println!();

    // 步骤2: 计算A^T * A
    let ata = backend.mat_mul(&at, &matrix);
    println!("A^T * A:");
    println!("  [{:.1}, {:.1}]", ata.get(0, 0), ata.get(0, 1));
    println!("  [{:.1}, {:.1}]", ata.get(1, 0), ata.get(1, 1));
    println!();

    // 期望的A^T*A应该是 [[5,10],[10,20]]
    if (ata.get(0, 0) - 5.0).abs() < 1e-10
        && (ata.get(0, 1) - 10.0).abs() < 1e-10
        && (ata.get(1, 0) - 10.0).abs() < 1e-10
        && (ata.get(1, 1) - 20.0).abs() < 1e-10
    {
        println!("✅ A^T*A 计算正确");
    } else {
        println!("❌ A^T*A 计算错误");
        println!("  期望: [[5, 10], [10, 20]]");
        return;
    }
    println!();

    // 步骤3: 使用Jacobi方法计算A^T*A的特征值和特征向量
    use mymat::backends::cpu_single::decomposition_ops::DecompositionOpsImpl;
    let decomp = DecompositionOpsImpl;
    let (eigenvals, eigenvecs) = decomp.jacobi_eigenvalue(&ata);

    println!("A^T*A 的特征值:");
    for i in 0..eigenvals.len {
        println!("  λ[{}] = {:.6e}", i, eigenvals.get(i));
    }
    println!();

    println!("A^T*A 的特征向量:");
    for i in 0..eigenvecs.rows {
        for j in 0..eigenvecs.cols {
            print!("  {:.6}", eigenvecs.get(i, j));
        }
        println!();
    }
    println!();

    // 验证特征值是否正确 (应该是25和0)
    let mut eigenvals_vec: Vec<f64> = (0..eigenvals.len).map(|i| eigenvals.get(i)).collect();
    eigenvals_vec.sort_by(|a, b| b.partial_cmp(a).unwrap()); // 降序

    println!("排序后的特征值: {:?}", eigenvals_vec);

    if (eigenvals_vec[0] - 25.0).abs() < 1e-10 && eigenvals_vec[1].abs() < 1e-10 {
        println!("✅ 特征值计算正确");
    } else {
        println!("❌ 特征值计算错误");
        println!("  期望: [25.0, 0.0]");
        println!(
            "  实际: [{:.6e}, {:.6e}]",
            eigenvals_vec[0], eigenvals_vec[1]
        );
    }
    println!();

    // 步骤4: 完整的SVD分解
    println!("🔍 完整SVD分解:");
    let (u, sigma, v) = backend.svd(&matrix);

    println!("U 矩阵:");
    for i in 0..u.rows {
        for j in 0..u.cols {
            print!("  {:.6}", u.get(i, j));
        }
        println!();
    }
    println!();

    println!("奇异值:");
    for i in 0..sigma.rows.min(sigma.cols) {
        println!("  σ[{}] = {:.6e}", i, sigma.get(i, i));
    }
    println!();

    println!("V 矩阵:");
    for i in 0..v.rows {
        for j in 0..v.cols {
            print!("  {:.6}", v.get(i, j));
        }
        println!();
    }
    println!();

    // 验证奇异值 (应该是5.0和0.0)
    let sigma0 = sigma.get(0, 0);
    let sigma1 = sigma.get(1, 1);

    if (sigma0 - 5.0).abs() < 1e-10 && sigma1.abs() < 1e-10 {
        println!("✅ 奇异值正确");
    } else {
        println!("❌ 奇异值错误");
        println!("  期望: [5.0, 0.0]");
        println!("  实际: [{:.6e}, {:.6e}]", sigma0, sigma1);
    }

    // 验证重构: A = U * Σ * V^T
    println!("\n🔍 验证SVD重构:");
    let _vt = backend.transpose(&v);
    // 简化版本的重构验证
    let mut reconstructed = Matrix::new(2, 2);
    for i in 0..2 {
        for j in 0..2 {
            let mut sum = 0.0;
            for k in 0..2 {
                sum += u.get(i, k) * sigma.get(k, k) * v.get(j, k);
            }
            reconstructed.set(i, j, sum);
        }
    }

    println!("重构矩阵:");
    println!(
        "  [{:.6}, {:.6}]",
        reconstructed.get(0, 0),
        reconstructed.get(0, 1)
    );
    println!(
        "  [{:.6}, {:.6}]",
        reconstructed.get(1, 0),
        reconstructed.get(1, 1)
    );

    let reconstruction_error = (0..4)
        .map(|idx| {
            let i = idx / 2;
            let j = idx % 2;
            (matrix.get(i, j) - reconstructed.get(i, j)).powi(2)
        })
        .sum::<f64>()
        .sqrt();

    println!("重构误差: {:.6e}", reconstruction_error);
}
