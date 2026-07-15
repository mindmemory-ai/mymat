use mymat::*;

fn main() {
    let backend = CpuSingleBackend::new();

    // Test overdetermined system
    println!("=== Overdetermined System ===");
    let over_a = backend.matrix(
        4,
        3,
        vec![1.0, 2.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 2.0, 1.0, 0.0],
    );
    let over_b = backend.vector(vec![2.0, 3.0, 5.0, 8.0]);

    let over_x = backend.solve(&over_a, &over_b).unwrap();
    println!(
        "Solution: {:?}",
        (0..3).map(|i| over_x.get(i)).collect::<Vec<_>>()
    );

    // Test underdetermined system
    println!("\n=== Underdetermined System ===");
    let under_a = backend.matrix(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let under_b = backend.vector(vec![1.0, 2.0]);

    println!("Matrix A (2x3):");
    println!("{}", under_a);
    println!(
        "Vector b: {:?}",
        (0..2).map(|i| under_b.get(i)).collect::<Vec<_>>()
    );

    let under_x = backend.solve(&under_a, &under_b).unwrap();
    println!(
        "Solution: {:?}",
        (0..3).map(|i| under_x.get(i)).collect::<Vec<_>>()
    );

    // Verify
    let under_ax = backend.mat_vec_mul(&under_a, &under_x);
    println!(
        "A*x: {:?}",
        (0..2).map(|i| under_ax.get(i)).collect::<Vec<_>>()
    );
    println!(
        "b: {:?}",
        (0..2).map(|i| under_b.get(i)).collect::<Vec<_>>()
    );

    for i in 0..2 {
        let error = (under_ax.get(i) - under_b.get(i)).abs();
        println!("Error[{}]: {}", i, error);
    }

    // Test square matrix
    println!("\n=== Square System ===");
    let square_a = backend.matrix(3, 3, vec![1.0, 2.0, 1.0, 2.0, 1.0, 0.0, 1.0, 0.0, 2.0]);
    let square_b = backend.vector(vec![1.0, 2.0, 3.0]);

    let square_x = backend.solve(&square_a, &square_b).unwrap();
    println!(
        "Solution: {:?}",
        (0..3).map(|i| square_x.get(i)).collect::<Vec<_>>()
    );

    let square_ax = backend.mat_vec_mul(&square_a, &square_x);
    for i in 0..3 {
        let error = (square_ax.get(i) - square_b.get(i)).abs();
        println!("Error[{}]: {}", i, error);
    }
}
