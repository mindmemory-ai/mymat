use mymat::*;

fn main() {
    let backend = CpuSingleBackend::new();

    // Test Conjugate Gradient for positive definite systems
    let base = backend.matrix(
        4,
        4,
        vec![
            1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0,
        ],
    );
    let base_t = backend.transpose(&base);
    let pd_matrix = backend.multiply(&base_t, &base);

    println!("Base matrix:");
    println!("{}", base);
    println!("PD matrix (base_t * base):");
    println!("{}", pd_matrix);

    let b = backend.vector(vec![1.0, 2.0, 3.0, 4.0]);
    println!(
        "Vector b: {:?}",
        (0..4).map(|i| b.get(i)).collect::<Vec<_>>()
    );

    // Check if positive definite
    println!(
        "Is positive definite: {}",
        backend.is_positive_definite(&pd_matrix)
    );

    // Check determinant
    println!("Determinant: {}", backend.determinant(&pd_matrix));

    // Check rank
    println!("Rank: {}", backend.rank(&pd_matrix));

    // Test solve (should use CG for PD matrices)
    let x_solve = backend.solve(&pd_matrix, &b).unwrap();
    println!(
        "solve() result: {:?}",
        (0..4).map(|i| x_solve.get(i)).collect::<Vec<_>>()
    );

    // Test LU solve directly
    let x_lu = backend.lu_solve(&pd_matrix, &b).unwrap();
    println!(
        "LU solve result: {:?}",
        (0..4).map(|i| x_lu.get(i)).collect::<Vec<_>>()
    );

    // Verify both solutions
    println!("\n=== Verification ===");
    let ax_solve = backend.mat_vec_mul(&pd_matrix, &x_solve);
    let ax_lu = backend.mat_vec_mul(&pd_matrix, &x_lu);

    println!(
        "A*x_solve: {:?}",
        (0..4).map(|i| ax_solve.get(i)).collect::<Vec<_>>()
    );
    println!(
        "A*x_lu: {:?}",
        (0..4).map(|i| ax_lu.get(i)).collect::<Vec<_>>()
    );
    println!("b: {:?}", (0..4).map(|i| b.get(i)).collect::<Vec<_>>());

    println!("\nErrors for solve():");
    for i in 0..4 {
        let error = (ax_solve.get(i) - b.get(i)).abs();
        println!("Error[{}]: {}", i, error);
    }

    println!("\nErrors for LU:");
    for i in 0..4 {
        let error = (ax_lu.get(i) - b.get(i)).abs();
        println!("Error[{}]: {}", i, error);
    }
}
