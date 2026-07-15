//! Comprehensive tests for LAPACK-accelerated linear algebra functions.
//! Run with: cargo test --features system-blas --test lapack_tests

use mymat::backends::cpu_single::basic_ops::BasicOpsImpl;
use mymat::backends::cpu_single::CpuSingleBackend;
use mymat::*;

fn backend() -> CpuSingleBackend {
    CpuSingleBackend::new()
}

// ── LU decomposition (dgetrf) ──

#[test]
fn test_lapack_lu_square_nonsingular() {
    let b = backend();
    let a: Matrix = b.matrix(3, 3, vec![4.0, 3.0, 2.0, 3.0, 5.0, 1.0, 2.0, 1.0, 6.0]);
    let (l, u, _swaps, _perm) = b.lu_decompose(&a).unwrap();
    for i in 0..3 {
        for j in 0..3 {
            if i == j {
                assert!((l.get(i, j) - 1.0).abs() < 1e-10);
            } else if i < j {
                assert!(l.get(i, j).abs() < 1e-10);
            }
        }
    }
    for i in 0..3 {
        for j in 0..i {
            assert!(u.get(i, j).abs() < 1e-10);
        }
    }
    let basic = BasicOpsImpl;
    let lu = basic.multiply(&l, &u);
    let det_a = b.determinant(&a);
    let det_lu = b.determinant(&lu);
    assert!((det_a - det_lu).abs() < 1e-8 * det_a.abs().max(1.0));
}

#[test]
fn test_lapack_lu_singular() {
    let b = backend();
    let a: Matrix = b.matrix(3, 3, vec![1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 3.0, 6.0, 9.0]);
    let result = b.lu_decompose(&a);
    if let Ok((l, u, _, _)) = result {
        assert_eq!(l.rows, 3);
        assert_eq!(u.rows, 3);
    }
}

#[test]
fn test_lapack_lu_identity() {
    let b = backend();
    let a: Matrix = b.identity(4);
    let (l, u, swaps, _perm) = b.lu_decompose(&a).unwrap();
    assert_eq!(swaps, 0);
    for i in 0..4 {
        assert!((l.get(i, i) - 1.0).abs() < 1e-10);
        assert!((u.get(i, i) - 1.0).abs() < 1e-10);
    }
}

// ── Eigenvalue (dsyev) ──

#[test]
fn test_lapack_eigen_symmetric_2x2() {
    let b = backend();
    let a: Matrix = b.matrix(2, 2, vec![4.0, 1.0, 1.0, 3.0]);
    let (evals, evecs) = b.eigen(&a).unwrap();
    let trace = a.get(0, 0) + a.get(1, 1);
    let eval_sum = evals.get(0) + evals.get(1);
    assert!((trace - eval_sum).abs() < 1e-10);
    let basic = BasicOpsImpl;
    let v0: Vector = b.vector(vec![evecs.get(0, 0), evecs.get(1, 0)]);
    let av = basic.mat_vec_mul(&a, &v0);
    let lv = basic.vec_scalar_mul(&v0, evals.get(0));
    for i in 0..2 {
        assert!((av.get(i) - lv.get(i)).abs() < 1e-8);
    }
}

#[test]
fn test_lapack_eigen_symmetric_4x4() {
    let b = backend();
    let a: Matrix = b.matrix(
        4,
        4,
        vec![
            1.0,
            0.5,
            1.0 / 3.0,
            0.25,
            0.5,
            1.0 / 3.0,
            0.25,
            0.2,
            1.0 / 3.0,
            0.25,
            0.2,
            1.0 / 6.0,
            0.25,
            0.2,
            1.0 / 6.0,
            1.0 / 7.0,
        ],
    );
    let (evals, evecs) = b.eigen(&a).unwrap();
    for i in 0..4 {
        assert!(evals.get(i) > 0.0);
    }
    for i in 0..4 {
        for j in 0..4 {
            let mut dot = 0.0_f64;
            for k in 0..4 {
                dot += evecs.get(k, i) * evecs.get(k, j);
            }
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!((dot - expected).abs() < 1e-8);
        }
    }
}

// ── Matrix inverse (dgetri) ──

#[test]
fn test_lapack_inverse_2x2() {
    let b = backend();
    let a: Matrix = b.matrix(2, 2, vec![4.0, 1.0, 1.0, 3.0]);
    let inv = b.inverse(&a).unwrap();
    let basic = BasicOpsImpl;
    let prod = basic.multiply(&a, &inv);
    for i in 0..2 {
        for j in 0..2 {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!((prod.get(i, j) - expected).abs() < 1e-10);
        }
    }
}

#[test]
fn test_lapack_inverse_4x4() {
    let b = backend();
    let a: Matrix = b.matrix(
        4,
        4,
        vec![
            5.0, 1.0, 0.0, 0.0, 1.0, 5.0, 1.0, 0.0, 0.0, 1.0, 5.0, 1.0, 0.0, 0.0, 1.0, 5.0,
        ],
    );
    let inv = b.inverse(&a).unwrap();
    let basic = BasicOpsImpl;
    let prod = basic.multiply(&a, &inv);
    for i in 0..4 {
        for j in 0..4 {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!((prod.get(i, j) - expected).abs() < 1e-8);
        }
    }
}

#[test]
fn test_lapack_inverse_singular() {
    let b = backend();
    let a: Matrix = b.matrix(2, 2, vec![1.0, 1.0, 1.0, 1.0]);
    assert!(b.inverse(&a).is_err());
}

// ── LU solve (dgetrs) ──

#[test]
fn test_lapack_lu_solve_basic() {
    let b = backend();
    let a: Matrix = b.matrix(3, 3, vec![4.0, 1.0, 2.0, 1.0, 5.0, 1.0, 2.0, 1.0, 6.0]);
    let rhs: Vector = b.vector(vec![10.0, 8.0, 12.0]);
    let x = b.lu_solve(&a, &rhs).unwrap();
    let basic = BasicOpsImpl;
    let ax = basic.mat_vec_mul(&a, &x);
    for i in 0..3 {
        assert!((ax.get(i) - rhs.get(i)).abs() < 1e-10);
    }
}

#[test]
fn test_lapack_lu_solve_diagonal() {
    let b = backend();
    let a: Matrix = b.matrix(3, 3, vec![2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 4.0]);
    let rhs: Vector = b.vector(vec![4.0, 9.0, 16.0]);
    let x = b.lu_solve(&a, &rhs).unwrap();
    assert!((x.get(0) - 2.0).abs() < 1e-10);
    assert!((x.get(1) - 3.0).abs() < 1e-10);
    assert!((x.get(2) - 4.0).abs() < 1e-10);
}

// ── Least squares (dgels) ──

#[test]
fn test_lapack_least_squares_overdetermined() {
    let b = backend();
    let a: Matrix = b.matrix(
        4,
        3,
        vec![1.0, 1.0, 1.0, 1.0, 2.0, 4.0, 1.0, 3.0, 9.0, 1.0, 4.0, 16.0],
    );
    let rhs: Vector = b.vector(vec![2.0, 3.0, 5.0, 8.0]);
    let x = b.least_squares(&a, &rhs).unwrap();
    let basic = BasicOpsImpl;
    let at = basic.transpose(&a);
    let ata = basic.multiply(&at, &a);
    let atb = basic.mat_vec_mul(&at, &rhs);
    let ata_x = basic.mat_vec_mul(&ata, &x);
    for i in 0..3 {
        assert!((ata_x.get(i) - atb.get(i)).abs() < 1e-8);
    }
}

#[test]
fn test_lapack_least_squares_square() {
    let b = backend();
    let a: Matrix = b.matrix(2, 2, vec![2.0, 1.0, 1.0, 3.0]);
    let rhs: Vector = b.vector(vec![5.0, 7.0]);
    let x = b.least_squares(&a, &rhs).unwrap();
    let basic = BasicOpsImpl;
    let ax = basic.mat_vec_mul(&a, &x);
    for i in 0..2 {
        assert!((ax.get(i) - rhs.get(i)).abs() < 1e-10);
    }
}

#[test]
fn test_lapack_least_squares_underdetermined() {
    let b = backend();
    let a: Matrix = b.matrix(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let rhs: Vector = b.vector(vec![14.0, 32.0]);
    let x = b.least_squares(&a, &rhs).unwrap();
    assert_eq!(x.len(), 3);
    let basic = BasicOpsImpl;
    let ax = basic.mat_vec_mul(&a, &x);
    for i in 0..2 {
        assert!((ax.get(i) - rhs.get(i)).abs() < 1e-8);
    }
}
