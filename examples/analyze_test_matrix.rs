use mymat::*;

fn main() {
    let backend = CpuSingleBackend::new();

    // Test the exact same matrix from the failing test
    let base = backend.matrix(
        4,
        4,
        vec![
            1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0,
        ],
    );

    println!("Base matrix:");
    println!("{}", base);

    let base_t = backend.transpose(&base);
    let pd_matrix = backend.multiply(&base_t, &base);

    println!("\nBase^T * Base (should be positive semidefinite):");
    println!("{}", pd_matrix);

    // Check matrix properties
    println!("\n=== Matrix Analysis ===");
    println!("Determinant: {}", backend.determinant(&pd_matrix));
    println!("Rank: {}", backend.rank(&pd_matrix));
    println!(
        "Is positive definite: {}",
        backend.is_positive_definite(&pd_matrix)
    );
    println!("Is symmetric: {}", backend.is_symmetric(&pd_matrix));
    println!("Condition number: {}", backend.condition_number(&pd_matrix));

    // Check eigenvalues to see if matrix is truly positive semidefinite
    let (eigenvals, _eigenvecs) = backend.eigen(&pd_matrix).unwrap();
    println!("Eigenvalues: {:?}", eigenvals.as_slice());

    // Try SVD on original base matrix
    let (_u, s, _v) = backend.svd(&base);
    println!("\nSingular values of base matrix: {:?}", s.as_slice());

    // Test the RHS vector
    let b = backend.vector(vec![1.0, 2.0, 3.0, 4.0]);
    println!("\nRHS vector b: {:?}", b.as_slice());

    // Check if b is in the column space of pd_matrix
    // For a singular matrix, the system may not have a solution
    println!("\n=== Solvability Analysis ===");

    // Try different solving methods
    println!("Testing LU solve:");
    let lu_result = backend.lu_solve(&pd_matrix, &b).unwrap();
    println!("LU result: {:?}", lu_result.as_slice());

    // Verify LU solution
    let lu_check = backend.mat_vec_mul(&pd_matrix, &lu_result);
    println!("LU check (A*x): {:?}", lu_check.as_slice());
    println!("Original b:     {:?}", b.as_slice());
    let lu_error: f64 = (0..b.len).map(|i| (lu_check.get(i) - b.get(i)).abs()).sum();
    println!("LU error (L1 norm): {}", lu_error);

    println!("\nTesting direct solve:");
    let solve_result = backend.solve(&pd_matrix, &b).unwrap();
    println!("Solve result: {:?}", solve_result.as_slice());

    // Verify solve solution
    let solve_check = backend.mat_vec_mul(&pd_matrix, &solve_result);
    println!("Solve check (A*x): {:?}", solve_check.as_slice());
    let solve_error: f64 = (0..b.len)
        .map(|i| (solve_check.get(i) - b.get(i)).abs())
        .sum();
    println!("Solve error (L1 norm): {}", solve_error);
}
