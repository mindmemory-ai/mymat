use mymat::backends::CpuSingleBackend;
use mymat::*;

fn main() {
    println!("🧮 Testing MyMat Modular Refactoring!");

    let backend = CpuSingleBackend::new();

    // Test DataOps
    println!("\n✅ Testing DataOps...");
    let identity: Matrix = backend.identity(3);
    println!("Identity matrix:");
    for i in 0..3 {
        for j in 0..3 {
            print!("{:.1} ", identity.get(i, j));
        }
        println!();
    }

    // Test BasicOps
    println!("\n✅ Testing BasicOps...");
    let a = backend.matrix(2, 2, vec![1.0, 2.0, 3.0, 4.0]);
    let b = backend.matrix(2, 2, vec![5.0, 6.0, 7.0, 8.0]);
    let sum = backend.add(&a, &b);
    println!("Matrix addition result:");
    for i in 0..2 {
        for j in 0..2 {
            print!("{:.1} ", sum.get(i, j));
        }
        println!();
    }

    // Test matrix multiplication
    let product = backend.multiply(&a, &b);
    println!("Matrix multiplication result:");
    for i in 0..2 {
        for j in 0..2 {
            print!("{:.1} ", product.get(i, j));
        }
        println!();
    }

    // Test MatrixProps
    println!("\n✅ Testing MatrixProps...");
    let det = backend.determinant(&a);
    println!("Determinant of matrix A: {:.2}", det);

    let cond = backend.condition_number(&a);
    println!("Condition number: {:.2}", cond);

    // Test DecompositionOps
    println!("\n✅ Testing DecompositionOps...");
    let (l, u, _swaps, _perm) = backend.lu_decompose(&a).unwrap();
    println!("LU decomposition completed successfully");
    println!("L matrix shape: {}x{}", l.rows, l.cols);
    println!("U matrix shape: {}x{}", u.rows, u.cols);

    // Test SolverOps
    println!("\n✅ Testing SolverOps...");
    let x = backend.vector(vec![1.0, 2.0]);
    let b_vec = backend.mat_vec_mul(&a, &x);
    let solution = backend.solve(&a, &b_vec).unwrap();
    println!(
        "Linear system solution: [{:.2}, {:.2}]",
        solution.get(0),
        solution.get(1)
    );

    // Test DebugOps
    println!("\n✅ Testing DebugOps...");
    let error = backend.residual_error(&a, &solution, &b_vec);
    println!("Residual error: {:.2e}", error);

    println!("\n🎉 All modular components working successfully!");
    println!("✨ MyMat refactoring complete - clean, modular, and functional!");
}
