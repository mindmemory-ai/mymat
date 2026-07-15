use mymat::*;

fn main() {
    let backend = CpuSingleBackend::new();

    // Test the exact underdetermined system from failing test
    let under_a = backend.matrix(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let under_b = backend.vector(vec![1.0, 2.0]);

    println!("Underdetermined system:");
    println!("A =");
    println!("{}", under_a);
    println!("b = {:?}", under_b.as_slice());

    // Check matrix properties
    println!("\n=== Matrix Analysis ===");
    println!("Determinant: N/A (not square)");
    println!("Rank: {}", backend.rank(&under_a));
    println!("Is singular: This is underdetermined (2x3)");

    // Test our solve method
    println!("\n=== Testing solve() ===");
    let under_x = backend.solve(&under_a, &under_b).unwrap();
    println!("Solution x: {:?}", under_x.as_slice());

    // Verify solution
    let under_ax = backend.mat_vec_mul(&under_a, &under_x);
    println!("A*x: {:?}", under_ax.as_slice());
    println!("b:   {:?}", under_b.as_slice());

    println!("\nError analysis:");
    for i in 0..2 {
        let error = (under_ax.get(i) - under_b.get(i)).abs();
        println!("Position {}: error = {}, ok = {}", i, error, error < 1e-9);
    }

    // Check what algorithm solve actually uses
    println!("\n=== Algorithm Selection Analysis ===");
    println!("Matrix shape: {}x{}", under_a.rows, under_a.cols);
    println!("Is overdetermined: {}", under_a.rows > under_a.cols);
    println!("Is underdetermined: {}", under_a.rows < under_a.cols);
    println!("Based on our logic, should use min_norm_solution");

    // Check if this should be consistent
    let total_error: f64 = (0..2)
        .map(|i| (under_ax.get(i) - under_b.get(i)).abs())
        .sum();
    println!("Total L1 error: {}", total_error);
}
