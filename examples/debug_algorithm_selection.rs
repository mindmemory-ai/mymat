use mymat::*;

fn main() {
    let backend = CpuSingleBackend::new();

    // Test matrix from failing test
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

    println!("=== Algorithm Selection Debug ===");
    println!("pd_matrix:");
    println!("{}", pd_matrix);

    // Simulate the same checks as in solve()
    let det = backend.determinant(&pd_matrix);
    let rank = backend.rank(&pd_matrix);

    println!("det: {}", det);
    println!("rank: {}", rank);
    println!(
        "is singular: {}",
        det.abs() < 1e-14 || rank < pd_matrix.rows
    );

    if det.abs() < 1e-14 || rank < pd_matrix.rows {
        println!(
            "Checking if symmetric: {}",
            backend.is_symmetric(&pd_matrix)
        );

        if backend.is_symmetric(&pd_matrix) {
            println!("Matrix is symmetric, checking eigenvalues...");
            let (eigenvals, _eigenvecs) = backend.eigen(&pd_matrix).unwrap();
            println!("Eigenvalues: {:?}", eigenvals.as_slice());

            let mut is_psd = true;
            for i in 0..eigenvals.len {
                println!(
                    "eigenval[{}] = {}, >= -1e-14? {}",
                    i,
                    eigenvals.get(i),
                    eigenvals.get(i) >= -1e-14
                );
                if eigenvals.get(i) < -1e-14 {
                    is_psd = false;
                    break;
                }
            }

            println!("Is positive semidefinite: {}", is_psd);

            if is_psd {
                println!("Would try conjugate gradient...");

                // Just see what our solve function returns
                println!("Testing solve function:");
                let result = backend.solve(&pd_matrix, &b).unwrap();
                println!("Solve result: {:?}", result.as_slice());

                let ax_result = backend.mat_vec_mul(&pd_matrix, &result);
                println!("A*x_result: {:?}", ax_result.as_slice());
                println!("b:          {:?}", b.as_slice());

                let mut max_error = 0.0f64;
                for i in 0..b.len {
                    let error = (ax_result.get(i) - b.get(i)).abs();
                    max_error = max_error.max(error);
                    println!("error[{}] = {}", i, error);
                }
                println!("max_error: {}", max_error);
                println!("max_error < 1e-6? {}", max_error < 1e-6);
            }
        }
    }
}
