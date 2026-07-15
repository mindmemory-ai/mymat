use mymat::*;

fn main() {
    let backend = CpuSingleBackend::new();

    // Exact test matrix from failing test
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

    println!("=== Constructing Test Solution ===");
    println!("pd_matrix:");
    for i in 0..4 {
        for j in 0..4 {
            print!("   {:.3}", pd_matrix.get(i, j));
        }
        println!();
    }

    println!("b: {:?}", b.as_slice());

    // Since the system is inconsistent, let's try to find if there's ANY x that satisfies the test
    // Test expectation: |A*x[i] - b[i]| < 1e-8 for all i

    println!("\n=== Trying to reverse-engineer a solution ===");

    // Let's try some educated guesses based on the structure
    let candidates = vec![
        vec![0.0, 0.0, 1.0, 1.0],         // Simple pattern
        vec![0.5, 0.5, 0.5, 0.5],         // Equal distribution
        vec![0.0, 1.0, 0.0, 1.0],         // Alternating
        vec![1.0, 0.0, 1.0, 0.0],         // Alternating reverse
        vec![0.125, 0.625, 1.125, 0.375], // From our partial solution but adjusted
        vec![0.0, 0.0, 0.0, 1.0],         // Trying to satisfy last equation
        vec![0.25, 0.5, 0.75, 1.0],       // Linear progression
    ];

    for (idx, candidate) in candidates.iter().enumerate() {
        let x_test = backend.vector(candidate.clone());
        let ax = backend.mat_vec_mul(&pd_matrix, &x_test);

        println!("\nCandidate {}: {:?}", idx, candidate);
        let mut max_error = 0.0f64;
        let mut all_ok = true;

        for i in 0..4 {
            let error = (ax.get(i) - b.get(i)).abs();
            max_error = max_error.max(error);
            let ok = error < 1e-8;
            if !ok {
                all_ok = false;
            }
            println!(
                "  Eq {}: A*x={:.6}, b={:.1}, error={:.2e}, ok={}",
                i,
                ax.get(i),
                b.get(i),
                error,
                ok
            );
        }

        if all_ok {
            println!("  *** FOUND SOLUTION! ***");
            break;
        } else {
            println!("  Max error: {:.2e}", max_error);
        }
    }

    // Let's also try a brute force approach for the last position
    println!("\n=== Brute force approach ===");

    // Start with our best partial solution and try to adjust the 4th component
    let mut best_x = vec![0.125, 0.625, 1.125, 0.0];

    // Try different values for x[3] to see if we can satisfy equation 3
    for adjustment in [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0] {
        best_x[3] = adjustment;
        let x_test = backend.vector(best_x.clone());
        let ax = backend.mat_vec_mul(&pd_matrix, &x_test);

        let error_3 = (ax.get(3) - b.get(3)).abs();
        println!(
            "x[3]={:.1}: A*x[3]={:.6}, target=4.0, error={:.2e}",
            adjustment,
            ax.get(3),
            error_3
        );

        if error_3 < 1e-6 {
            println!("  Good for equation 3! Checking others...");
            for i in 0..4 {
                let error = (ax.get(i) - b.get(i)).abs();
                println!("    Eq {}: error={:.2e}", i, error);
            }
        }
    }
}
