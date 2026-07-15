use criterion::{black_box, criterion_group, criterion_main, Criterion};
use mymat::backends::CpuSingleBackend;
use mymat::*;

fn bench_lu(c: &mut Criterion) {
    let backend = CpuSingleBackend::new();
    let sizes = [50, 100, 200];
    for &n in &sizes {
        c.bench_function(&format!("LU_decompose_{n}x{n}"), |b| {
            let a: Matrix = backend.random(n, n);
            b.iter(|| black_box(backend.lu_decompose(&a)))
        });
    }
}

fn bench_qr(c: &mut Criterion) {
    let backend = CpuSingleBackend::new();
    let sizes = [50, 100, 200];
    for &n in &sizes {
        c.bench_function(&format!("QR_decompose_{n}x{n}"), |b| {
            let a: Matrix = backend.random(n, n);
            b.iter(|| black_box(backend.qr_decompose(&a)))
        });
    }
}

fn bench_svd(c: &mut Criterion) {
    let backend = CpuSingleBackend::new();
    let sizes = [20, 50, 100];
    for &n in &sizes {
        c.bench_function(&format!("SVD_{n}x{n}"), |b| {
            let a: Matrix = backend.random(n, n);
            b.iter(|| black_box(backend.svd(&a)))
        });
    }
}

fn bench_eigen_symmetric(c: &mut Criterion) {
    let backend = CpuSingleBackend::new();
    let sizes = [20, 50, 100];
    for &n in &sizes {
        c.bench_function(&format!("eigen_sym_{n}x{n}"), |b| {
            let r: Matrix = backend.random(n, n);
            let rt = backend.transpose(&r);
            let a = backend.multiply(&rt, &r); // symmetric
            b.iter(|| black_box(backend.eigen(&a)))
        });
    }
}

fn bench_cholesky(c: &mut Criterion) {
    let backend = CpuSingleBackend::new();
    let sizes = [50, 100, 200];
    for &n in &sizes {
        c.bench_function(&format!("Cholesky_{n}x{n}"), |b| {
            let r: Matrix = backend.random(n, n);
            let rt = backend.transpose(&r);
            let mut a = backend.multiply(&rt, &r);
            for i in 0..n {
                a.set(i, i, a.get(i, i) + 1.0);
            }
            b.iter(|| black_box(backend.cholesky(&a)))
        });
    }
}

criterion_group!(
    benches,
    bench_lu,
    bench_qr,
    bench_svd,
    bench_eigen_symmetric,
    bench_cholesky
);
criterion_main!(benches);
