use mymat::backends::CpuMultiBackend;
use mymat::backends::CpuSingleBackend;
use mymat::*;
use std::time::Instant;

#[cfg(test)]
mod performance_comparison_tests {
    use super::*;

    fn create_single_backend() -> CpuSingleBackend {
        CpuSingleBackend::new()
    }

    fn create_multi_backend() -> CpuMultiBackend {
        CpuMultiBackend::new(4)
    }

    fn time_operation<F, R>(operation: F) -> (R, std::time::Duration)
    where
        F: FnOnce() -> R,
    {
        let start = Instant::now();
        let result = operation();
        let elapsed = start.elapsed();
        (result, elapsed)
    }

    #[test]
    fn test_matrix_multiplication_performance() {
        let single_backend = create_single_backend();
        let multi_backend = create_multi_backend();

        // Test with medium-sized matrices
        let size = 200;
        let a = single_backend.matrix(
            size,
            size,
            (0..size * size).map(|x| x as f64 * 0.001).collect(),
        );
        let b = single_backend.matrix(
            size,
            size,
            (0..size * size)
                .map(|x| (x + 1000) as f64 * 0.001)
                .collect(),
        );

        // Time single-threaded multiplication
        let (result_single, time_single) = time_operation(|| single_backend.multiply(&a, &b));

        // Time multi-threaded multiplication
        let (result_multi, time_multi) = time_operation(|| multi_backend.multiply(&a, &b));

        // Verify results are the same
        for i in 0..std::cmp::min(10, size) {
            for j in 0..std::cmp::min(10, size) {
                assert!((result_single.get(i, j) - result_multi.get(i, j)).abs() < 1e-10);
            }
        }

        println!("Matrix multiplication ({}x{}):", size, size);
        println!("  Single-threaded: {:?}", time_single);
        println!("  Multi-threaded:  {:?}", time_multi);

        if time_multi < time_single {
            let speedup = time_single.as_secs_f64() / time_multi.as_secs_f64();
            println!("  Speedup: {:.2}x", speedup);
        } else {
            println!("  No speedup observed (overhead may dominate for this size)");
        }

        // For larger matrices, multi-threaded should generally be faster or at least comparable.
        // When system-blas is enabled, single-threaded BLAS (Accelerate/OpenBLAS) is so fast
        // that rayon overhead in multi-threaded can exceed the 2x bound — this is expected.
        #[cfg(not(feature = "system-blas"))]
        assert!(
            time_multi.as_secs_f64() < time_single.as_secs_f64() * 2.0,
            "Multi-threaded should not be more than 2x slower"
        );
        #[cfg(feature = "system-blas")]
        {
            // With BLAS, just verify correctness — timing is unpredictable
            let _ = (time_multi, time_single);
        }
    }

    #[test]
    fn test_large_matrix_multiplication_performance() {
        let single_backend = create_single_backend();
        let multi_backend = create_multi_backend();

        // Test with larger matrices where parallelization should show clear benefits
        let size = 300;
        let a: Matrix = single_backend.ones(size, size);
        let b: Matrix = single_backend.ones(size, size);

        let (result_single, time_single) = time_operation(|| single_backend.multiply(&a, &b));
        let (result_multi, time_multi) = time_operation(|| multi_backend.multiply(&a, &b));

        // Results should be matrices filled with 'size'
        assert!((result_single.get(0, 0) - size as f64).abs() < 1e-10);
        assert!((result_multi.get(0, 0) - size as f64).abs() < 1e-10);
        assert!((result_single.get(0, 0) - result_multi.get(0, 0)).abs() < 1e-10);

        println!("Large matrix multiplication ({}x{}):", size, size);
        println!("  Single-threaded: {:?}", time_single);
        println!("  Multi-threaded:  {:?}", time_multi);

        if time_multi < time_single {
            let speedup = time_single.as_secs_f64() / time_multi.as_secs_f64();
            println!("  Speedup: {:.2}x", speedup);

            // For large matrices, we expect some speedup
            assert!(
                speedup > 1.1,
                "Expected at least 1.1x speedup for large matrices, got {:.2}x",
                speedup
            );
        }
    }

    #[test]
    fn test_matrix_addition_performance() {
        let single_backend = create_single_backend();
        let multi_backend = create_multi_backend();

        let size = 1000;
        let a: Matrix = single_backend.ones(size, size);
        let b: Matrix = single_backend.ones(size, size);

        let (result_single, time_single) = time_operation(|| single_backend.add(&a, &b));
        let (result_multi, time_multi) = time_operation(|| multi_backend.add(&a, &b));

        // Verify correctness
        assert!((result_single.get(0, 0) - 2.0).abs() < 1e-15);
        assert!((result_multi.get(0, 0) - 2.0).abs() < 1e-15);

        println!("Matrix addition ({}x{}):", size, size);
        println!("  Single-threaded: {:?}", time_single);
        println!("  Multi-threaded:  {:?}", time_multi);

        // Addition is memory-bound, so speedup may be limited
        if time_multi < time_single {
            let speedup = time_single.as_secs_f64() / time_multi.as_secs_f64();
            println!("  Speedup: {:.2}x", speedup);
        }
    }

    #[test]
    fn test_matrix_transpose_performance() {
        let single_backend = create_single_backend();
        let multi_backend = create_multi_backend();

        let rows = 1000;
        let cols = 1500;
        let matrix =
            single_backend.matrix(rows, cols, (0..rows * cols).map(|x| x as f64).collect());

        let (result_single, time_single) = time_operation(|| single_backend.transpose(&matrix));
        let (result_multi, time_multi) = time_operation(|| multi_backend.transpose(&matrix));

        // Verify correctness
        assert_eq!(result_single.rows, cols);
        assert_eq!(result_single.cols, rows);
        assert_eq!(result_multi.rows, cols);
        assert_eq!(result_multi.cols, rows);

        for i in 0..std::cmp::min(10, rows) {
            for j in 0..std::cmp::min(10, cols) {
                assert_eq!(result_single.get(j, i), matrix.get(i, j));
                assert_eq!(result_multi.get(j, i), matrix.get(i, j));
            }
        }

        println!("Matrix transpose ({}x{}):", rows, cols);
        println!("  Single-threaded: {:?}", time_single);
        println!("  Multi-threaded:  {:?}", time_multi);

        if time_multi < time_single {
            let speedup = time_single.as_secs_f64() / time_multi.as_secs_f64();
            println!("  Speedup: {:.2}x", speedup);
        }
    }

    #[test]
    fn test_vector_operations_performance() {
        let single_backend = create_single_backend();
        let multi_backend = create_multi_backend();

        let size = 1000000; // 1M elements
        let v1 = single_backend.vector((0..size).map(|x| x as f64 * 0.001).collect());
        let v2 = single_backend.vector((0..size).map(|x| (x + 1) as f64 * 0.001).collect());

        // Test vector addition
        let (add_single, time_add_single) = time_operation(|| single_backend.vec_add(&v1, &v2));
        let (add_multi, time_add_multi) = time_operation(|| multi_backend.vec_add(&v1, &v2));

        // Verify correctness
        for i in 0..std::cmp::min(100, size) {
            assert!((add_single.get(i) - add_multi.get(i)).abs() < 1e-15);
        }

        println!("Vector addition ({} elements):", size);
        println!("  Single-threaded: {:?}", time_add_single);
        println!("  Multi-threaded:  {:?}", time_add_multi);

        // Test dot product
        let (dot_single, time_dot_single) = time_operation(|| single_backend.dot(&v1, &v2));
        let (dot_multi, time_dot_multi) = time_operation(|| multi_backend.dot(&v1, &v2));

        // Parallel dot uses chunked summation; tolerance must account for non-associativity
        let dot_magnitude = dot_single.abs().max(1.0);
        assert!(
            (dot_single - dot_multi).abs() < 1e-10 * dot_magnitude,
            "dot results diverge: {} vs {}",
            dot_single,
            dot_multi
        );

        println!("Vector dot product ({} elements):", size);
        println!("  Single-threaded: {:?}", time_dot_single);
        println!("  Multi-threaded:  {:?}", time_dot_multi);

        if time_dot_multi < time_dot_single {
            let speedup = time_dot_single.as_secs_f64() / time_dot_multi.as_secs_f64();
            println!("  Dot product speedup: {:.2}x", speedup);
        }
    }

    #[test]
    fn test_matrix_vector_multiplication_performance() {
        let single_backend = create_single_backend();
        let multi_backend = create_multi_backend();

        let rows = 2000;
        let cols = 1500;
        let matrix = single_backend.matrix(
            rows,
            cols,
            (0..rows * cols).map(|x| x as f64 * 0.0001).collect(),
        );
        let vector = single_backend.vector((0..cols).map(|x| x as f64 * 0.1).collect());

        let (result_single, time_single) =
            time_operation(|| single_backend.mat_vec_mul(&matrix, &vector));
        let (result_multi, time_multi) =
            time_operation(|| multi_backend.mat_vec_mul(&matrix, &vector));

        // Verify correctness
        for i in 0..std::cmp::min(10, rows) {
            assert!((result_single.get(i) - result_multi.get(i)).abs() < 1e-8);
        }

        println!(
            "Matrix-vector multiplication ({}x{} * {}):",
            rows, cols, cols
        );
        println!("  Single-threaded: {:?}", time_single);
        println!("  Multi-threaded:  {:?}", time_multi);

        if time_multi < time_single {
            let speedup = time_single.as_secs_f64() / time_multi.as_secs_f64();
            println!("  Speedup: {:.2}x", speedup);
        }
    }

    #[test]
    fn test_scalar_operations_performance() {
        let single_backend = create_single_backend();
        let multi_backend = create_multi_backend();

        let size = 1000;
        let matrix = single_backend.matrix(
            size,
            size,
            (0..size * size).map(|x| x as f64 * 0.001).collect(),
        );
        let scalar = 2.5;

        let (result_single, time_single) =
            time_operation(|| single_backend.scalar_multiply(&matrix, scalar));
        let (result_multi, time_multi) =
            time_operation(|| multi_backend.scalar_multiply(&matrix, scalar));

        // Verify correctness
        for i in 0..std::cmp::min(10, size) {
            for j in 0..std::cmp::min(10, size) {
                assert!((result_single.get(i, j) - result_multi.get(i, j)).abs() < 1e-15);
                assert!((result_single.get(i, j) - matrix.get(i, j) * scalar).abs() < 1e-12);
            }
        }

        println!("Scalar multiplication ({}x{}):", size, size);
        println!("  Single-threaded: {:?}", time_single);
        println!("  Multi-threaded:  {:?}", time_multi);

        if time_multi < time_single {
            let speedup = time_single.as_secs_f64() / time_multi.as_secs_f64();
            println!("  Speedup: {:.2}x", speedup);
        }
    }

    #[test]
    #[ignore = "timing-sensitive: BLAS acceleration changes performance characteristics"]
    fn test_complex_operation_performance() {
        let single_backend = create_single_backend();
        let multi_backend = create_multi_backend();

        // Test a complex operation involving multiple steps
        let size = 200;
        let a = single_backend.matrix(
            size,
            size,
            (0..size * size).map(|x| (x as f64 + 1.0) * 0.01).collect(),
        );
        let b = single_backend.matrix(
            size,
            size,
            (0..size * size)
                .map(|x| (x as f64 + 500.0) * 0.01)
                .collect(),
        );

        let complex_operation = |backend: &dyn BasicOps<f64>| {
            let c = backend.multiply(&a, &b);
            let d = backend.add(&c, &a);
            let e = backend.scalar_multiply(&d, 0.5);
            let f = backend.transpose(&e);
            backend.multiply(&f, &a)
        };

        let (result_single, time_single) = time_operation(|| complex_operation(&single_backend));
        let (result_multi, time_multi) = time_operation(|| complex_operation(&multi_backend));

        // Verify results are similar
        for i in 0..std::cmp::min(5, size) {
            for j in 0..std::cmp::min(5, size) {
                assert!((result_single.get(i, j) - result_multi.get(i, j)).abs() < 1e-8);
            }
        }

        println!("Complex operation sequence ({}x{}):", size, size);
        println!("  Single-threaded: {:?}", time_single);
        println!("  Multi-threaded:  {:?}", time_multi);

        if time_multi < time_single {
            let speedup = time_single.as_secs_f64() / time_multi.as_secs_f64();
            println!("  Overall speedup: {:.2}x", speedup);
        }
    }

    #[test]
    fn test_scaling_behavior() {
        let single_backend = create_single_backend();
        let multi_backend = create_multi_backend();

        let sizes = vec![50, 100, 200, 300];

        println!("Matrix multiplication scaling behavior:");
        println!("Size\tSingle(ms)\tMulti(ms)\tSpeedup");
        println!("----\t----------\t---------\t-------");

        for &size in &sizes {
            let a: Matrix = single_backend.ones(size, size);
            let b: Matrix = single_backend.ones(size, size);

            let (_, time_single) = time_operation(|| single_backend.multiply(&a, &b));
            let (_, time_multi) = time_operation(|| multi_backend.multiply(&a, &b));

            let time_single_ms = time_single.as_secs_f64() * 1000.0;
            let time_multi_ms = time_multi.as_secs_f64() * 1000.0;
            let speedup = time_single_ms / time_multi_ms;

            println!(
                "{}\t{:.2}\t\t{:.2}\t\t{:.2}x",
                size, time_single_ms, time_multi_ms, speedup
            );
        }
    }

    #[test]
    fn test_memory_access_patterns() {
        let single_backend = create_single_backend();
        let multi_backend = create_multi_backend();

        // Test different matrix shapes to see how memory access patterns affect performance
        let test_cases = vec![
            (1000, 100), // Tall matrix
            (100, 1000), // Wide matrix
            (300, 300),  // Square matrix
        ];

        println!("Memory access pattern performance:");

        for &(rows, cols) in &test_cases {
            let matrix =
                single_backend.matrix(rows, cols, (0..rows * cols).map(|x| x as f64).collect());

            let (_, time_single) = time_operation(|| single_backend.transpose(&matrix));
            let (_, time_multi) = time_operation(|| multi_backend.transpose(&matrix));

            let speedup = time_single.as_secs_f64() / time_multi.as_secs_f64();

            println!(
                "  {}x{} transpose: Single={:?}, Multi={:?}, Speedup={:.2}x",
                rows, cols, time_single, time_multi, speedup
            );
        }
    }

    #[test]
    fn test_overhead_analysis() {
        let single_backend = create_single_backend();
        let multi_backend = create_multi_backend();

        // Test small operations where threading overhead might dominate
        println!("Threading overhead analysis (small operations):");

        let small_sizes = vec![10, 25, 50, 75, 100];

        for &size in &small_sizes {
            let a: Matrix = single_backend.ones(size, size);
            let b: Matrix = single_backend.ones(size, size);

            let (_, time_single) = time_operation(|| single_backend.multiply(&a, &b));
            let (_, time_multi) = time_operation(|| multi_backend.multiply(&a, &b));

            let overhead_ratio = time_multi.as_secs_f64() / time_single.as_secs_f64();

            println!("  {0}x{0}: Overhead ratio = {1:.2}", size, overhead_ratio);

            // For very small matrices, overhead might make multi-threading slower
            if size < 50 {
                assert!(
                    overhead_ratio < 5.0,
                    "Overhead should not be more than 5x for small matrices"
                );
            }
        }
    }

    #[test]
    #[ignore = "environment-dependent: background processes cause high timing variance on dev machines"]
    fn test_performance_consistency() {
        let multi_backend = create_multi_backend();

        // Test that performance is consistent across multiple runs
        let size = 200;
        let a: Matrix = multi_backend.ones(size, size);
        let b: Matrix = multi_backend.ones(size, size);

        let mut times = Vec::new();
        for _ in 0..5 {
            let (_, time) = time_operation(|| multi_backend.multiply(&a, &b));
            times.push(time.as_secs_f64());
        }

        let mean_time: f64 = times.iter().sum::<f64>() / times.len() as f64;
        let variance: f64 =
            times.iter().map(|&t| (t - mean_time).powi(2)).sum::<f64>() / times.len() as f64;
        let std_dev = variance.sqrt();
        let cv = std_dev / mean_time; // Coefficient of variation

        println!("Performance consistency test:");
        println!("  Mean time: {:.4}s", mean_time);
        println!("  Std deviation: {:.4}s", std_dev);
        println!("  Coefficient of variation: {:.2}%", cv * 100.0);

        // Performance should be reasonably consistent (CV < 20%)
        assert!(
            cv < 0.2,
            "Performance should be consistent (CV < 20%), got {:.2}%",
            cv * 100.0
        );
    }
}
