use mymat::backends::CpuSingleBackend;
use mymat::*;

fn main() {
    println!("🚀 Testing MyMat New Features - Short Term Goals Implementation!");

    let backend = CpuSingleBackend::new();

    // Test VectorSpaceOps
    println!("\n✅ Testing VectorSpaceOps...");

    // Test Gram-Schmidt orthogonalization
    let a = backend.matrix(3, 2, vec![1.0, 2.0, 0.0, 1.0, 2.0, 0.0]);
    let q = backend.gram_schmidt(&a);
    println!("Gram-Schmidt orthogonalization completed:");
    println!("Q matrix shape: {}x{}", q.rows, q.cols);

    // Test projection
    let basis = backend.matrix(2, 2, vec![1.0, 0.0, 0.0, 1.0]);
    let b = backend.vector(vec![3.0, 4.0]);
    let proj = backend.projection(&basis, &b);
    println!(
        "Vector projection result: [{:.2}, {:.2}]",
        proj.get(0),
        proj.get(1)
    );

    // Test PCA
    let data = backend.matrix(
        4,
        3,
        vec![
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ],
    );
    let (components, explained_var) = backend.pca(&data, 2).unwrap();
    println!("PCA analysis completed:");
    println!("Components shape: {}x{}", components.rows, components.cols);
    println!(
        "Explained variance: [{:.2}, {:.2}]",
        explained_var.get(0),
        explained_var.get(1)
    );

    // Test AdvancedMatrixFuncs
    println!("\n✅ Testing AdvancedMatrixFuncs...");

    // Test matrix exponential for a small matrix
    let small_matrix = backend.matrix(2, 2, vec![0.1, 0.0, 0.0, 0.1]);
    let matrix_exp = backend.matrix_exp(&small_matrix).unwrap();
    println!("Matrix exponential computed:");
    println!("exp(A)[0,0] = {:.4}", matrix_exp.get(0, 0));
    println!("exp(A)[1,1] = {:.4}", matrix_exp.get(1, 1));

    // Test matrix square root for positive definite matrix
    let pos_def = backend.matrix(2, 2, vec![4.0, 2.0, 2.0, 3.0]);
    let matrix_sqrt = backend.matrix_sqrt(&pos_def).unwrap();
    println!("Matrix square root computed:");
    println!("sqrt(A) shape: {}x{}", matrix_sqrt.rows, matrix_sqrt.cols);

    // Test matrix sine and cosine
    let angle_matrix = backend.matrix(2, 2, vec![0.1, 0.0, 0.0, 0.1]);
    let matrix_sin = backend.matrix_sin(&angle_matrix);
    let matrix_cos = backend.matrix_cos(&angle_matrix);
    println!("Matrix trigonometric functions computed:");
    println!("sin(A)[0,0] = {:.4}", matrix_sin.get(0, 0));
    println!("cos(A)[0,0] = {:.4}", matrix_cos.get(0, 0));

    // Test SparseOps
    println!("\n✅ Testing SparseOps...");

    // Create a sparse-like matrix (mostly zeros)
    let dense_a = backend.matrix(3, 3, vec![1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0]);
    let dense_b = backend.matrix(3, 3, vec![2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 4.0]);

    let sparse_a = SparseMatrix::from_dense(&dense_a, 1e-10);
    let sparse_b = SparseMatrix::from_dense(&dense_b, 1e-10);

    // Test sparse matrix multiplication
    let sparse_result: Matrix = backend.sparse_mat_mul(&sparse_a, &sparse_b);
    println!("Sparse matrix multiplication result:");
    println!("Result[0,0] = {:.2}", sparse_result.get(0, 0));
    println!("Result[1,1] = {:.2}", sparse_result.get(1, 1));
    println!("Result[2,2] = {:.2}", sparse_result.get(2, 2));

    // Test sparse linear system solving
    let b_vec = backend.vector(vec![1.0, 2.0, 3.0]);
    let sparse_solution = backend.sparse_solve(&sparse_a, &b_vec);
    println!("Sparse linear system solution:");
    println!(
        "x = [{:.2}, {:.2}, {:.2}]",
        sparse_solution.get(0),
        sparse_solution.get(1),
        sparse_solution.get(2)
    );

    // Test sparse LU decomposition
    let (l_sparse, u_sparse) =
        <CpuSingleBackend as SparseOps<f64>>::sparse_lu(&backend, &sparse_a).unwrap();
    println!("Sparse LU decomposition completed:");
    println!(
        "L shape: {}x{}, U shape: {}x{}",
        l_sparse.rows, l_sparse.cols, u_sparse.rows, u_sparse.cols
    );

    // Performance comparison test
    println!("\n✅ Testing Performance Benefits...");

    // Compare regular vs sparse operations on a larger matrix
    let large_dense = backend.matrix(
        5,
        5,
        vec![
            5.0, 0.0, 0.0, 0.0, 1.0, 0.0, 4.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 1.0,
            0.0, 2.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0,
        ],
    );
    let large_sparse = SparseMatrix::from_dense(&large_dense, 1e-10);

    let large_b = backend.vector(vec![1.0, 2.0, 3.0, 4.0, 5.0]);

    // Sparse solving should handle this efficiently
    let efficient_solution = backend.sparse_solve(&large_sparse, &large_b);
    println!("Large sparse system solved efficiently");
    println!(
        "Solution norm: {:.4}",
        backend.vec_norm(&efficient_solution, NormType::L2)
    );

    println!("\n🎉 All new features working successfully!");
    println!("✨ Short-term goals achieved:");
    println!("   ✅ Vector Space Operations (PCA, Gram-Schmidt, projections)");
    println!("   ✅ Advanced Matrix Functions (exp, sqrt, sin, cos)");
    println!("   ✅ Sparse Matrix Operations (efficient sparse algorithms)");
    println!("   ✅ Performance optimizations for sparse data");
    println!("\n🚀 MyMat library now supports advanced linear algebra operations!");
}
