use criterion::{black_box, criterion_group, criterion_main, Criterion};
use mymat::backends::CpuSingleBackend;
use mymat::*;

fn bench_solve(c: &mut Criterion) {
    let backend = CpuSingleBackend::new();
    let sizes = [50, 100, 200];
    for &n in &sizes {
        c.bench_function(&format!("solve_{n}x{n}"), |b| {
            let a: Matrix = backend.random(n, n);
            let rhs = backend.vector((0..n).map(|i| i as f64).collect());
            b.iter(|| black_box(backend.solve(&a, &rhs)))
        });
    }
}

fn bench_matmul(c: &mut Criterion) {
    let backend = CpuSingleBackend::new();
    let sizes = [50, 100, 200, 500];
    for &n in &sizes {
        c.bench_function(&format!("matmul_{n}x{n}"), |b| {
            let a: Matrix = backend.random(n, n);
            let bt: Matrix = backend.random(n, n);
            b.iter(|| black_box(backend.multiply(&a, &bt)))
        });
    }
}

fn bench_least_squares(c: &mut Criterion) {
    let backend = CpuSingleBackend::new();
    let sizes = [50, 100];
    for &n in &sizes {
        let m = n * 2;
        c.bench_function(&format!("least_squares_{m}x{n}"), |b| {
            let a: Matrix = backend.random(m, n);
            let rhs = backend.vector((0..m).map(|i| i as f64).collect());
            b.iter(|| black_box(backend.least_squares(&a, &rhs)))
        });
    }
}

fn bench_kronecker(c: &mut Criterion) {
    let backend = CpuSingleBackend::new();
    for n in [10, 20, 30] {
        c.bench_function(&format!("kronecker_{n}x{n}"), |b| {
            let a: Matrix = backend.random(n, n);
            let bt: Matrix = backend.random(n, n);
            b.iter(|| black_box(backend.kronecker_product(&a, &bt)))
        });
    }
}

criterion_group!(
    benches,
    bench_solve,
    bench_matmul,
    bench_least_squares,
    bench_kronecker
);
criterion_main!(benches);
