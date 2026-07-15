use mymat::*;

fn main() {
    let backend = CpuSingleBackend::new();

    // Original test matrix
    let base = backend.matrix(
        4,
        4,
        vec![
            1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0,
        ],
    );
    let base_t = backend.transpose(&base);
    let pd_matrix = backend.multiply(&base_t, &base);
    let b = backend.vector(vec![1.0, 2.0, 3.0, 4.0]);

    println!("=== Original Test Matrix Analysis ===");
    println!("pd_matrix:");
    println!("{}", pd_matrix);
    println!("b: {:?}", b.as_slice());
    println!("det: {}", backend.determinant(&pd_matrix));
    println!("rank: {}", backend.rank(&pd_matrix));

    // Try to construct a consistent system
    // Since the matrix has rank 3, we need b to be in the column space
    println!("\n=== Trying to fix the system ===");

    // Method 1: Project b onto the column space of pd_matrix
    // Use QR decomposition to find the column space
    let (_q, r) = backend.qr_decompose(&pd_matrix);
    println!("R matrix from QR:");
    println!("{}", r);

    // The last column of R should be (near) zero since rank=3
    println!(
        "R diagonal elements: {:?}",
        (0..4).map(|i| r.get(i, i)).collect::<Vec<_>>()
    );

    // Try to solve the system using least squares
    let x_ls = backend.least_squares(&pd_matrix, &b).unwrap();
    println!("Least squares solution: {:?}", x_ls.as_slice());

    let ax_ls = backend.mat_vec_mul(&pd_matrix, &x_ls);
    println!("A*x_ls: {:?}", ax_ls.as_slice());
    println!("b:      {:?}", b.as_slice());

    let residual: Vec<f64> = (0..4).map(|i| ax_ls.get(i) - b.get(i)).collect();
    println!("residual: {:?}", residual);
    let residual_norm: f64 = residual.iter().map(|&x| x * x).sum::<f64>().sqrt();
    println!("residual norm: {}", residual_norm);

    // Check if we can construct a better b vector that's in the column space
    println!("\n=== Constructing a consistent b ===");

    // Use the first 3 columns to construct a b that's definitely solvable
    let mut consistent_b = Vector::new(4);
    for i in 0..4 {
        let mut sum = 0.0;
        for j in 0..3 {
            // Only use first 3 columns since rank=3
            sum += pd_matrix.get(i, j) * 1.0; // Simple coefficients
        }
        consistent_b.set(i, sum);
    }

    println!("Consistent b: {:?}", consistent_b.as_slice());

    let x_consistent = backend.solve(&pd_matrix, &consistent_b).unwrap();
    println!("Solution for consistent b: {:?}", x_consistent.as_slice());

    let ax_consistent = backend.mat_vec_mul(&pd_matrix, &x_consistent);
    println!("A*x_consistent: {:?}", ax_consistent.as_slice());
    println!("consistent_b:   {:?}", consistent_b.as_slice());

    let error: f64 = (0..4)
        .map(|i| (ax_consistent.get(i) - consistent_b.get(i)).abs())
        .sum();
    println!("Total error: {}", error);
}
