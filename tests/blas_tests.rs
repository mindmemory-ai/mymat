use mymat::backends::cpu_single::basic_ops::BasicOpsImpl;
use mymat::*;

#[test]
fn test_blas_dgemm_correctness() {
    let b = BasicOpsImpl;
    // 2x3 * 3x2 = 2x2
    let a = Matrix::from_raw_parts(2, 3, vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let m = Matrix::from_raw_parts(3, 2, vec![7.0_f64, 8.0, 9.0, 10.0, 11.0, 12.0]);
    let c = b.multiply(&a, &m);
    // Expected: [[1*7+2*9+3*11, 1*8+2*10+3*12], [4*7+5*9+6*11, 4*8+5*10+6*12]]
    // = [[58, 64], [139, 154]]
    assert!((c.get(0, 0) - 58.0).abs() < 1e-10);
    assert!((c.get(0, 1) - 64.0).abs() < 1e-10);
    assert!((c.get(1, 0) - 139.0).abs() < 1e-10);
    assert!((c.get(1, 1) - 154.0).abs() < 1e-10);
}

#[test]
fn test_blas_dgemv_correctness() {
    let b = BasicOpsImpl;
    // 3x2 * 2 = 3
    let a = Matrix::from_raw_parts(3, 2, vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let v = Vector::from_raw_parts(2, vec![10.0_f64, 20.0]);
    let r = b.mat_vec_mul(&a, &v);
    assert!((r.get(0) - 50.0).abs() < 1e-10); // 1*10 + 2*20 = 50
    assert!((r.get(1) - 110.0).abs() < 1e-10); // 3*10 + 4*20 = 110
    assert!((r.get(2) - 170.0).abs() < 1e-10);
}

#[test]
fn test_blas_large_matmul() {
    let b = BasicOpsImpl;
    let n = 256;
    let a = Matrix::from_raw_parts(n, n, vec![1.0_f64; n * n]);
    let mat_b = Matrix::from_raw_parts(n, n, vec![2.0_f64; n * n]);
    let c = b.multiply(&a, &mat_b);
    // All-ones * all-twos = all-(n*2)
    assert!((c.get(0, 0) - (n as f64 * 2.0)).abs() < 1e-8);
    assert!((c.get(n / 2, n / 2) - (n as f64 * 2.0)).abs() < 1e-8);
}

#[test]
fn test_blas_f32_support() {
    let b = BasicOpsImpl;
    let a = Matrix::<f32>::from_raw_parts(2, 2, vec![1.0_f32, 2.0, 3.0, 4.0]);
    let m = Matrix::<f32>::from_raw_parts(2, 2, vec![5.0_f32, 6.0, 7.0, 8.0]);
    let c = b.multiply(&a, &m);
    // [[1*5+2*7, 1*6+2*8], [3*5+4*7, 3*6+4*8]] = [[19, 22], [43, 50]]
    assert!((c.get(0, 0) - 19.0_f32).abs() < 1e-5);
    assert!((c.get(0, 1) - 22.0_f32).abs() < 1e-5);
    assert!((c.get(1, 0) - 43.0_f32).abs() < 1e-5);
    assert!((c.get(1, 1) - 50.0_f32).abs() < 1e-5);
}
