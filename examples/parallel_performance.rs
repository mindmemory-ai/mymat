use mymat::backends::CpuMultiBackend;
use mymat::backends::CpuSingleBackend;
use mymat::*;
use std::time::Instant;

fn main() {
    println!("MyMat - Single-threaded vs Multi-threaded Performance Comparison");
    println!("================================================================");

    // Create backends
    let single_backend = CpuSingleBackend::new();
    let multi_backend = CpuMultiBackend::new(4); // Use 4 threads

    // Test different matrix sizes
    let sizes = vec![100, 200, 500, 1000];

    for size in sizes {
        println!("\n--- Matrix Size: {}x{} ---", size, size);

        // Generate random matrices
        let a: Matrix = single_backend.random(size, size);
        let b: Matrix = single_backend.random(size, size);

        // Test matrix multiplication
        println!("Matrix Multiplication:");

        // Single-threaded
        let start = Instant::now();
        let _result_single = single_backend.mat_mul(&a, &b);
        let single_time = start.elapsed();
        println!("  Single-threaded: {:?}", single_time);

        // Multi-threaded
        let start = Instant::now();
        let _result_multi = multi_backend.mat_mul(&a, &b);
        let multi_time = start.elapsed();
        println!("  Multi-threaded:  {:?}", multi_time);

        if single_time > multi_time {
            let speedup = single_time.as_secs_f64() / multi_time.as_secs_f64();
            println!("  Speedup: {:.2}x", speedup);
        } else {
            println!("  Single-threaded was faster (overhead dominates for small matrices)");
        }

        // Test element-wise operations
        println!("Element-wise Addition:");

        // Single-threaded
        let start = Instant::now();
        let _result_single = single_backend.add(&a, &b);
        let single_time = start.elapsed();
        println!("  Single-threaded: {:?}", single_time);

        // Multi-threaded
        let start = Instant::now();
        let _result_multi = multi_backend.add(&a, &b);
        let multi_time = start.elapsed();
        println!("  Multi-threaded:  {:?}", multi_time);

        if single_time > multi_time {
            let speedup = single_time.as_secs_f64() / multi_time.as_secs_f64();
            println!("  Speedup: {:.2}x", speedup);
        } else {
            println!("  Single-threaded was faster");
        }

        // Test transpose
        println!("Matrix Transpose:");

        // Single-threaded
        let start = Instant::now();
        let _result_single = single_backend.transpose(&a);
        let single_time = start.elapsed();
        println!("  Single-threaded: {:?}", single_time);

        // Multi-threaded
        let start = Instant::now();
        let _result_multi = multi_backend.transpose(&a);
        let multi_time = start.elapsed();
        println!("  Multi-threaded:  {:?}", multi_time);

        if single_time > multi_time {
            let speedup = single_time.as_secs_f64() / multi_time.as_secs_f64();
            println!("  Speedup: {:.2}x", speedup);
        } else {
            println!("  Single-threaded was faster");
        }
    }

    println!("\n--- Vector Operations Performance ---");

    let vec_sizes = vec![10000, 100000, 1000000];

    for size in vec_sizes {
        println!("\nVector Size: {}", size);

        let v1 = single_backend.vector((0..size).map(|i| i as f64).collect::<Vec<_>>());
        let v2 = single_backend.vector((0..size).map(|i| (i * 2) as f64).collect::<Vec<_>>());

        println!("Vector Dot Product:");

        // Single-threaded
        let start = Instant::now();
        let _result_single = single_backend.dot(&v1, &v2);
        let single_time = start.elapsed();
        println!("  Single-threaded: {:?}", single_time);

        // Multi-threaded
        let start = Instant::now();
        let _result_multi = multi_backend.dot(&v1, &v2);
        let multi_time = start.elapsed();
        println!("  Multi-threaded:  {:?}", multi_time);

        if single_time > multi_time {
            let speedup = single_time.as_secs_f64() / multi_time.as_secs_f64();
            println!("  Speedup: {:.2}x", speedup);
        } else {
            println!("  Single-threaded was faster");
        }
    }

    println!("\n================================================================");
    println!("Performance comparison completed!");
    println!("Note: Multi-threading overhead may dominate for smaller matrices.");
    println!("Parallel benefits are more apparent with larger matrices/vectors.");
}
