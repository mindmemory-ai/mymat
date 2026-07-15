//! Complex64 correctness tests — verifies conjugation in dot products, norms,
//! decompositions, solvers, and structural checks.

use approx::assert_relative_eq;
use mymat::{
    BasicOps, CpuSingleBackend, Complex64,
    DecompositionOps, Matrix, MatrixProps, NormType, SolverOps, Vector,
};

fn c(re: f64, im: f64) -> Complex64 {
    Complex64::new(re, im)
}

fn backend() -> CpuSingleBackend {
    CpuSingleBackend::new()
}

// ============================================================
// Task 1: dot product and norm
// ============================================================

#[test]
fn test_complex_dot_sesquilinear() {
    // <u, v> = sum(conj(u_i) * v_i) — sesquilinear, NOT bilinear
    let b = backend();
    let u = Vector::from_vec(vec![c(1.0, 2.0), c(3.0, -1.0)]);
    let v = Vector::from_vec(vec![c(0.0, 1.0), c(2.0, 0.0)]);

    let result = b.dot(&u, &v);

    // conj(1+2i)*(0+i) + conj(3-i)*(2+0i)
    // = (1-2i)*(i) + (3+i)*(2)
    // = (i - 2i²) + (6 + 2i)
    // = (2 + i) + (6 + 2i)
    // = 8 + 3i
    assert_relative_eq!(result.0.re, 8.0, epsilon = 1e-12);
    assert_relative_eq!(result.0.im, 3.0, epsilon = 1e-12);
}

#[test]
fn test_complex_dot_self_is_real_positive() {
    // <v, v> = sum(|v_i|^2) — must be real and non-negative
    let b = backend();
    let v = Vector::from_vec(vec![c(3.0, 4.0), c(1.0, -2.0)]);

    let result = b.dot(&v, &v);

    // |3+4i|^2 + |1-2i|^2 = 25 + 5 = 30
    assert_relative_eq!(result.0.re, 30.0, epsilon = 1e-12);
    assert_relative_eq!(result.0.im, 0.0, epsilon = 1e-12);
}

#[test]
fn test_complex_vec_norm_l2() {
    let b = backend();
    let v = Vector::from_vec(vec![c(3.0, 4.0), c(0.0, -2.0)]);

    let norm = b.vec_norm(&v, NormType::L2);

    // sqrt(|3+4i|^2 + |0-2i|^2) = sqrt(25 + 4) = sqrt(29)
    assert_relative_eq!(norm.0.re, 29.0_f64.sqrt(), epsilon = 1e-12);
    assert_relative_eq!(norm.0.im, 0.0, epsilon = 1e-12);
}

#[test]
fn test_complex_matrix_frobenius_norm() {
    let b = backend();
    // 2x2 complex matrix
    let mut m = Matrix::<Complex64>::new(2, 2);
    m.set(0, 0, c(1.0, 1.0)); // |.|^2 = 2
    m.set(0, 1, c(2.0, 0.0)); // |.|^2 = 4
    m.set(1, 0, c(0.0, 3.0)); // |.|^2 = 9
    m.set(1, 1, c(1.0, -1.0)); // |.|^2 = 2

    let norm = b.norm(&m, NormType::Frobenius);

    // sqrt(2 + 4 + 9 + 2) = sqrt(17)
    assert_relative_eq!(norm.0.re, 17.0_f64.sqrt(), epsilon = 1e-12);
    assert_relative_eq!(norm.0.im, 0.0, epsilon = 1e-12);
}

#[test]
fn test_svector_complex_dot_sesquilinear() {
    use mymat::SVector;
    let u = SVector::<Complex64, 2>::from_array([c(1.0, 2.0), c(3.0, -1.0)]);
    let v = SVector::<Complex64, 2>::from_array([c(0.0, 1.0), c(2.0, 0.0)]);

    let result = u.dot(&v);

    // Same as test_complex_dot_sesquilinear: 8 + 3i
    assert_relative_eq!(result.0.re, 8.0, epsilon = 1e-12);
    assert_relative_eq!(result.0.im, 3.0, epsilon = 1e-12);
}

// ============================================================
// Task 2: Cholesky and polar decomposition
// ============================================================

#[test]
fn test_complex_cholesky_hermitian_pd() {
    // A Hermitian positive-definite complex matrix
    // A = [[4, 2-i], [2+i, 3]]
    // A is Hermitian: A[0,1] = conj(A[1,0])
    let b = backend();
    let mut a = Matrix::<Complex64>::new(2, 2);
    a.set(0, 0, c(4.0, 0.0));
    a.set(0, 1, c(2.0, -1.0));
    a.set(1, 0, c(2.0, 1.0));
    a.set(1, 1, c(3.0, 0.0));

    let l = b.cholesky(&a).expect("Cholesky should succeed on Hermitian PD matrix");

    // Verify L * L^H = A
    let lh = b.conjugate_transpose(&l);
    let reconstructed = b.multiply(&l, &lh);

    for i in 0..2 {
        for j in 0..2 {
            assert_relative_eq!(reconstructed.get(i, j).0.re, a.get(i, j).0.re, epsilon = 1e-10);
            assert_relative_eq!(reconstructed.get(i, j).0.im, a.get(i, j).0.im, epsilon = 1e-10);
        }
    }

    // Verify L is lower triangular
    assert_relative_eq!(l.get(0, 1).0.re, 0.0, epsilon = 1e-12);
    assert_relative_eq!(l.get(0, 1).0.im, 0.0, epsilon = 1e-12);
}

#[test]
fn test_complex_cholesky_3x3_hermitian_pd() {
    // 3x3 Hermitian positive definite
    let b = backend();
    let mut a = Matrix::<Complex64>::new(3, 3);
    // Diagonal dominant to ensure PD
    a.set(0, 0, c(10.0, 0.0));
    a.set(0, 1, c(1.0, -2.0));
    a.set(0, 2, c(0.5, 1.0));
    a.set(1, 0, c(1.0, 2.0));   // conj of (1, -2)
    a.set(1, 1, c(8.0, 0.0));
    a.set(1, 2, c(2.0, -0.5));
    a.set(2, 0, c(0.5, -1.0));  // conj of (0.5, 1)
    a.set(2, 1, c(2.0, 0.5));   // conj of (2, -0.5)
    a.set(2, 2, c(6.0, 0.0));

    let l = b.cholesky(&a).expect("Cholesky should succeed");
    let lh = b.conjugate_transpose(&l);
    let reconstructed = b.multiply(&l, &lh);

    for i in 0..3 {
        for j in 0..3 {
            assert_relative_eq!(reconstructed.get(i, j).0.re, a.get(i, j).0.re, epsilon = 1e-10);
            assert_relative_eq!(reconstructed.get(i, j).0.im, a.get(i, j).0.im, epsilon = 1e-10);
        }
    }
}

#[test]
fn test_complex_polar_decomposition() {
    // A = U_p * P where U_p is unitary, P is Hermitian PSD
    let b = backend();
    let mut a = Matrix::<Complex64>::new(2, 2);
    a.set(0, 0, c(1.0, 1.0));
    a.set(0, 1, c(2.0, -1.0));
    a.set(1, 0, c(0.0, 3.0));
    a.set(1, 1, c(1.0, 0.0));

    let (u_p, p) = b.polar(&a);

    // Verify U_p is unitary: U_p^H * U_p = I
    let uh = b.conjugate_transpose(&u_p);
    let product = b.multiply(&uh, &u_p);
    for i in 0..2 {
        for j in 0..2 {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert_relative_eq!(product.get(i, j).0.re, expected, epsilon = 1e-10);
            assert_relative_eq!(product.get(i, j).0.im, 0.0, epsilon = 1e-10);
        }
    }

    // Verify P is Hermitian: P = P^H
    let ph = b.conjugate_transpose(&p);
    for i in 0..2 {
        for j in 0..2 {
            assert_relative_eq!(p.get(i, j).0.re, ph.get(i, j).0.re, epsilon = 1e-10);
            assert_relative_eq!(p.get(i, j).0.im, ph.get(i, j).0.im, epsilon = 1e-10);
        }
    }

    // Verify reconstruction: U_p * P = A
    let reconstructed = b.multiply(&u_p, &p);
    for i in 0..2 {
        for j in 0..2 {
            assert_relative_eq!(reconstructed.get(i, j).0.re, a.get(i, j).0.re, epsilon = 1e-10);
            assert_relative_eq!(reconstructed.get(i, j).0.im, a.get(i, j).0.im, epsilon = 1e-10);
        }
    }
}

// ============================================================
// Task 3: is_hermitian, is_unitary, condition_number
// ============================================================

#[test]
fn test_complex_is_hermitian_true() {
    let b = backend();
    let mut a = Matrix::<Complex64>::new(2, 2);
    a.set(0, 0, c(3.0, 0.0));
    a.set(0, 1, c(1.0, -2.0));
    a.set(1, 0, c(1.0, 2.0));  // conj of (1, -2)
    a.set(1, 1, c(5.0, 0.0));

    assert!(b.is_hermitian(&a), "Should detect Hermitian matrix");
}

#[test]
fn test_complex_is_hermitian_false() {
    let b = backend();
    let mut a = Matrix::<Complex64>::new(2, 2);
    a.set(0, 0, c(3.0, 0.0));
    a.set(0, 1, c(1.0, -2.0));
    a.set(1, 0, c(1.0, -2.0)); // NOT conj of (1, -2)
    a.set(1, 1, c(5.0, 0.0));

    assert!(!b.is_hermitian(&a), "Should reject non-Hermitian matrix");
}

#[test]
fn test_complex_is_unitary() {
    // DFT matrix (2x2) / sqrt(2) is unitary
    let b = backend();
    let s = 1.0 / 2.0_f64.sqrt();
    let mut u = Matrix::<Complex64>::new(2, 2);
    u.set(0, 0, c(s, 0.0));
    u.set(0, 1, c(s, 0.0));
    u.set(1, 0, c(s, 0.0));
    u.set(1, 1, c(-s, 0.0));

    assert!(b.is_unitary(&u), "2x2 Hadamard/sqrt(2) should be unitary");

    // Now a truly complex unitary: [[1/sqrt2, i/sqrt2], [i/sqrt2, 1/sqrt2]]
    let mut v = Matrix::<Complex64>::new(2, 2);
    v.set(0, 0, c(s, 0.0));
    v.set(0, 1, c(0.0, s));
    v.set(1, 0, c(0.0, s));
    v.set(1, 1, c(s, 0.0));

    assert!(b.is_unitary(&v), "Complex unitary matrix should be detected");
}

#[test]
fn test_complex_condition_number_hermitian() {
    // Hermitian matrix with complex off-diagonals
    // eigenvalues of [[3, 1-2i],[1+2i, 3]] are 3±√5, so cond = (3+√5)/(3-√5) ≈ 6.854
    let b = backend();
    let mut a = Matrix::<Complex64>::new(2, 2);
    a.set(0, 0, c(3.0, 0.0));
    a.set(0, 1, c(1.0, -2.0));
    a.set(1, 0, c(1.0, 2.0));
    a.set(1, 1, c(3.0, 0.0));

    let cond = b.condition_number(&a);
    let expected_cond = (3.0 + 5.0_f64.sqrt()) / (3.0 - 5.0_f64.sqrt());
    assert_relative_eq!(cond.0.re, expected_cond, epsilon = 0.5);
    assert!(cond.0.im.abs() < 0.5, "Condition number should be essentially real");
}

// ============================================================
// Task 4: solver_ops Complex64
// ============================================================

#[test]
fn test_complex_solve_spd() {
    // Solve A*x = b where A is Hermitian PD
    let b = backend();
    let mut a = Matrix::<Complex64>::new(2, 2);
    a.set(0, 0, c(4.0, 0.0));
    a.set(0, 1, c(1.0, -1.0));
    a.set(1, 0, c(1.0, 1.0));
    a.set(1, 1, c(3.0, 0.0));

    let x_true = Vector::from_vec(vec![c(1.0, 0.5), c(-1.0, 1.0)]);
    let rhs = b.mat_vec_mul(&a, &x_true);

    let x = b.solve_spd(&a, &rhs).unwrap();

    for i in 0..2 {
        assert_relative_eq!(x.get(i).0.re, x_true.get(i).0.re, epsilon = 1e-10);
        assert_relative_eq!(x.get(i).0.im, x_true.get(i).0.im, epsilon = 1e-10);
    }
}

#[test]
fn test_complex_least_squares() {
    // Overdetermined system: 3x2 complex
    let b = backend();
    let mut a = Matrix::<Complex64>::new(3, 2);
    a.set(0, 0, c(1.0, 0.0));
    a.set(0, 1, c(0.0, 1.0));
    a.set(1, 0, c(1.0, 1.0));
    a.set(1, 1, c(1.0, 0.0));
    a.set(2, 0, c(0.0, 0.0));
    a.set(2, 1, c(1.0, -1.0));

    // Construct b = A * x_true so system is consistent
    let x_true = Vector::from_vec(vec![c(1.0, 0.0), c(0.0, 1.0)]);
    let rhs = b.mat_vec_mul(&a, &x_true);

    let x = b.least_squares(&a, &rhs).unwrap();

    for i in 0..2 {
        assert_relative_eq!(x.get(i).0.re, x_true.get(i).0.re, epsilon = 1e-8);
        assert_relative_eq!(x.get(i).0.im, x_true.get(i).0.im, epsilon = 1e-8);
    }
}

#[test]
fn test_complex_min_norm_solution() {
    // Underdetermined system: 2x3 complex, compute minimum-norm solution
    let b = backend();
    let mut a = Matrix::<Complex64>::new(2, 3);
    a.set(0, 0, c(1.0, 0.0));
    a.set(0, 1, c(0.0, 1.0));
    a.set(0, 2, c(1.0, 1.0));
    a.set(1, 0, c(1.0, -1.0));
    a.set(1, 1, c(2.0, 0.0));
    a.set(1, 2, c(0.0, 0.0));

    let rhs = Vector::from_vec(vec![c(1.0, 0.0), c(0.0, 1.0)]);
    let x = b.min_norm_solution(&a, &rhs).unwrap();

    // Verify A*x = b (must satisfy the system)
    let ax = b.mat_vec_mul(&a, &x);
    for i in 0..2 {
        assert_relative_eq!(ax.get(i).0.re, rhs.get(i).0.re, epsilon = 1e-8);
        assert_relative_eq!(ax.get(i).0.im, rhs.get(i).0.im, epsilon = 1e-8);
    }
}

#[test]
fn test_complex_solve_general() {
    // General complex linear system
    let b = backend();
    let mut a = Matrix::<Complex64>::new(3, 3);
    a.set(0, 0, c(2.0, 1.0));
    a.set(0, 1, c(0.0, -1.0));
    a.set(0, 2, c(1.0, 0.0));
    a.set(1, 0, c(1.0, 0.0));
    a.set(1, 1, c(3.0, 2.0));
    a.set(1, 2, c(0.0, 1.0));
    a.set(2, 0, c(0.0, 1.0));
    a.set(2, 1, c(1.0, -1.0));
    a.set(2, 2, c(4.0, 0.0));

    let x_true = Vector::from_vec(vec![c(1.0, -1.0), c(2.0, 0.5), c(-1.0, 1.0)]);
    let rhs = b.mat_vec_mul(&a, &x_true);

    let x = b.solve(&a, &rhs).unwrap();

    for i in 0..3 {
        assert_relative_eq!(x.get(i).0.re, x_true.get(i).0.re, epsilon = 1e-8);
        assert_relative_eq!(x.get(i).0.im, x_true.get(i).0.im, epsilon = 1e-8);
    }
}

// ============================================================
// Task 5: SOR preconditioner
// ============================================================

#[test]
fn test_sor_preconditioner_complex_apply() {
    use mymat::solvers::preconditioners::SORPreconditioner;
    use mymat::solvers::preconditioners::Preconditioner;

    // SORPreconditioner stores f64 internally; test apply() with Complex64 vector.
    let mut a = Matrix::new(2, 2);
    a.set(0, 0, 4.0);
    a.set(0, 1, 1.0);
    a.set(1, 0, 1.0);
    a.set(1, 1, 3.0);

    let sor = SORPreconditioner::new(&a, 1.0); // omega = 1.0 (Gauss-Seidel)

    let r = Vector::from_vec(vec![c(1.0, 2.0), c(3.0, -1.0)]);
    let z = sor.apply(&r);

    // With omega=1.0: z[0] = r[0] / a[0,0] = (1+2i)/4 = 0.25 + 0.5i
    assert_relative_eq!(z.get(0).0.re, 0.25, epsilon = 1e-10);
    assert_relative_eq!(z.get(0).0.im, 0.5, epsilon = 1e-10);

    // z[1] = (r[1] - a[1,0]*z[0]) / a[1,1]
    // = ((3-i) - 1*(0.25+0.5i)) / 3
    // = (2.75 - 1.5i) / 3
    assert_relative_eq!(z.get(1).0.re, 2.75 / 3.0, epsilon = 1e-10);
    assert_relative_eq!(z.get(1).0.im, -0.5, epsilon = 1e-10);
}
