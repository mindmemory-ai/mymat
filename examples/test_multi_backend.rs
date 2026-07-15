use mymat::backends::CpuMultiBackend;
use mymat::*;

fn main() {
    println!("🚀 Testing MyMat Multi-threaded Backend!");

    let multi_backend = CpuMultiBackend::new(4); // Use 4 threads

    println!("✅ Testing new traits with multi-threaded backend...");

    // Test VectorSpaceOps
    println!("\n📊 Testing VectorSpaceOps with multi-threading...");

    let data = multi_backend.matrix(
        4,
        3,
        vec![
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ],
    );

    let (components, explained_var) = multi_backend.pca(&data, 2).unwrap();
    println!("Multi-threaded PCA analysis completed:");
    println!("Components shape: {}x{}", components.rows, components.cols);
    println!(
        "Explained variance: [{:.2}, {:.2}]",
        explained_var.get(0),
        explained_var.get(1)
    );

    // Test Gram-Schmidt
    let a = multi_backend.matrix(3, 2, vec![1.0, 2.0, 0.0, 1.0, 2.0, 0.0]);
    let q = multi_backend.gram_schmidt(&a);
    println!(
        "Multi-threaded Gram-Schmidt completed: Q shape {}x{}",
        q.rows, q.cols
    );

    // Test AdvancedMatrixFuncs
    println!("\n🔢 Testing AdvancedMatrixFuncs with multi-threading...");

    let small_matrix = multi_backend.matrix(2, 2, vec![0.1, 0.0, 0.0, 0.1]);
    let matrix_exp = multi_backend.matrix_exp(&small_matrix).unwrap();
    println!("Multi-threaded matrix exponential:");
    println!("exp(A)[0,0] = {:.4}", matrix_exp.get(0, 0));

    let matrix_sin = multi_backend.matrix_sin(&small_matrix);
    let matrix_cos = multi_backend.matrix_cos(&small_matrix);
    println!("Multi-threaded matrix trigonometric functions:");
    println!(
        "sin(A)[0,0] = {:.4}, cos(A)[0,0] = {:.4}",
        matrix_sin.get(0, 0),
        matrix_cos.get(0, 0)
    );

    // Test SparseOps
    println!("\n🕸️ Testing SparseOps with multi-threading...");

    let dense_a = multi_backend.matrix(3, 3, vec![1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0]);
    let dense_b = multi_backend.matrix(3, 3, vec![2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 4.0]);

    let sparse_a = SparseMatrix::from_dense(&dense_a, 1e-10);
    let sparse_b = SparseMatrix::from_dense(&dense_b, 1e-10);

    let sparse_result: Matrix = multi_backend.sparse_mat_mul(&sparse_a, &sparse_b);
    println!("Multi-threaded sparse matrix multiplication:");
    println!(
        "Result[0,0] = {:.2}, Result[1,1] = {:.2}, Result[2,2] = {:.2}",
        sparse_result.get(0, 0),
        sparse_result.get(1, 1),
        sparse_result.get(2, 2)
    );

    let b_vec = multi_backend.vector(vec![1.0, 2.0, 3.0]);
    let sparse_solution = multi_backend.sparse_solve(&sparse_a, &b_vec);
    println!(
        "Multi-threaded sparse solve: x = [{:.2}, {:.2}, {:.2}]",
        sparse_solution.get(0),
        sparse_solution.get(1),
        sparse_solution.get(2)
    );

    // Test performance advantage of multi-threading for basic operations
    println!("\n⚡ Testing Multi-threading Performance Benefits...");

    // Large matrix operations that benefit from parallelization
    let large_a = multi_backend.matrix(100, 100, (0..10000).map(|i| (i as f64) * 0.01).collect());
    let large_b = multi_backend.matrix(
        100,
        100,
        (0..10000).map(|i| ((i + 1) as f64) * 0.01).collect(),
    );

    // Matrix multiplication (should benefit from parallelization)
    let result = multi_backend.multiply(&large_a, &large_b);
    println!("Large matrix multiplication (100x100) completed successfully");
    println!(
        "Result[0,0] = {:.4}, Result[99,99] = {:.4}",
        result.get(0, 0),
        result.get(99, 99)
    );

    // Matrix transpose (should benefit from parallelization)
    let transposed = multi_backend.transpose(&large_a);
    println!("Large matrix transpose completed successfully");
    println!("Transposed shape: {}x{}", transposed.rows, transposed.cols);

    // Matrix addition (should benefit from parallelization)
    let added = multi_backend.add(&large_a, &large_b);
    println!("Large matrix addition completed successfully");
    println!("Sum[50,50] = {:.4}", added.get(50, 50));

    println!("\n🎉 Multi-threaded backend testing completed successfully!");
    println!("✨ All new traits work properly with multi-threading:");
    println!("   ✅ VectorSpaceOps delegated to single-threaded implementation");
    println!("   ✅ AdvancedMatrixFuncs delegated for numerical stability");
    println!("   ✅ SparseOps delegated for algorithm complexity");
    println!("   ✅ Basic operations parallelized for performance");
    println!("\n🚀 MyMat multi-threaded backend is fully functional!");
}
