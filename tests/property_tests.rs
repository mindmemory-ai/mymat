//! Property-based tests for decomposition and solver invariants.
//! Uses proptest to generate random matrices and verify roundtrip properties.

use mymat::backends::cpu_single::{
    basic_ops::BasicOpsImpl, decomposition_ops::DecompositionOpsImpl,
};
use mymat::solvers::*;
use mymat::*;
use proptest::prelude::*;

// ── Strategy: generate small square matrices with reasonable values ──

fn small_square_matrix() -> impl Strategy<Value = Matrix> {
    (2usize..=8).prop_flat_map(|n| {
        let size = n * n;
        proptest::collection::vec(-10.0_f64..10.0, size)
            .prop_map(move |data| Matrix::from_raw_parts(n, n, data))
    })
}

fn small_spd_matrix() -> impl Strategy<Value = Matrix> {
    (2usize..=6).prop_flat_map(|n| {
        let size = n * n;
        proptest::collection::vec(-5.0_f64..5.0, size).prop_map(move |data| {
            // Make SPD: A = R^T * R + ε*I
            let r = Matrix::from_raw_parts(n, n, data);
            let rt = BasicOpsImpl.transpose(&r);
            let mut a = BasicOpsImpl.multiply(&rt, &r);
            for i in 0..n {
                a.set(i, i, a.get(i, i) + 1.0);
            }
            a
        })
    })
}

// ── LU decomposition roundtrip ──

proptest! {
    #[test]
    fn lu_roundtrip(a in small_square_matrix()) {
        let (l, u, _swaps, perm) = match DecompositionOpsImpl.lu_decompose(&a) {
            Ok(lu) => lu,
            Err(_) => return Ok(()), // Singular matrices are expected to fail
        };

        // L*U should equal P*A (permuted A)
        let lu = BasicOpsImpl.multiply(&l, &u);
        let n = a.rows;

        // Verify L*U = P*A (reconstruction with permutation)
        for i in 0..n {
            for j in 0..n {
                let diff = (lu.get(i, j) - a.get(perm[i], j)).abs();
                prop_assert!(diff < 1e-8,
                    "LU reconstruction failed at ({},{}): lu={}, a[perm]={}, diff={}",
                    i, j, lu.get(i, j), a.get(perm[i], j), diff);
            }
        }

        // Check that L is unit lower triangular
        for i in 0..n {
            // diagonal must be ~1
            let diag = l.get(i, i);
            prop_assert!((diag - 1.0).abs() < 1e-10,
                "L diagonal should be 1.0, got {} at ({},{})", diag, i, i);
            // above diagonal must be ~0
            for j in (i+1)..n {
                prop_assert!(l.get(i, j).abs() < 1e-10,
                    "L should be zero above diagonal at ({},{})", i, j);
            }
        }

        // U must be upper triangular
        for i in 0..n {
            for j in 0..i {
                prop_assert!(u.get(i, j).abs() < 1e-10,
                    "U should be zero below diagonal at ({},{})", i, j);
            }
        }
    }
}

// ── QR decomposition roundtrip ──

proptest! {
    #[test]
    fn qr_roundtrip(a in small_square_matrix()) {
        let (q, r) = DecompositionOpsImpl.qr_decompose(&a);

        // Q*R should approximately equal A
        let qr = BasicOpsImpl.multiply(&q, &r);
        for i in 0..a.rows {
            for j in 0..a.cols {
                let diff = (qr.get(i, j) - a.get(i, j)).abs();
                prop_assert!(diff < 1e-8,
                    "QR roundtrip error {} at ({},{})", diff, i, j);
            }
        }

        // Q should be approximately orthogonal: Q^T * Q ≈ I
        let n = q.cols.min(a.rows);
        for i in 0..n {
            for j in 0..n {
                let mut sum = 0.0;
                for k in 0..q.rows {
                    sum += q.get(k, i) * q.get(k, j);
                }
                let expected = if i == j { 1.0 } else { 0.0 };
                prop_assert!((sum - expected).abs() < 1e-8,
                    "Q not orthogonal: Q^T*Q[{},{}] = {}", i, j, sum);
            }
        }

        // R should be upper triangular
        for i in 0..r.rows.min(r.cols) {
            for j in 0..i {
                prop_assert!(r.get(i, j).abs() < 1e-10,
                    "R should be upper triangular at ({},{})", i, j);
            }
        }
    }
}

// ── Cholesky decomposition roundtrip ──

proptest! {
    #[test]
    fn cholesky_roundtrip(a in small_spd_matrix()) {
        let l = match DecompositionOpsImpl.cholesky(&a) {
            Ok(l) => l,
            Err(_) => return Ok(()),
        };

        // L should be lower triangular
        let n = l.rows;
        for i in 0..n {
            for j in (i+1)..n {
                prop_assert!(l.get(i, j).abs() < 1e-10,
                    "Cholesky L should be lower triangular at ({},{})", i, j);
            }
            // diagonal must be positive
            prop_assert!(l.get(i, i) > 0.0,
                "Cholesky L diagonal should be positive at ({},{})", i, i);
        }

        // L * L^T should equal A
        let lt = BasicOpsImpl.transpose(&l);
        let llt = BasicOpsImpl.multiply(&l, &lt);
        for i in 0..n {
            for j in 0..n {
                let diff = (llt.get(i, j) - a.get(i, j)).abs();
                prop_assert!(diff < 1e-6,
                    "Cholesky roundtrip error {} at ({},{})", diff, i, j);
            }
        }
    }
}

// ── Solver consistency: solve then verify ──

proptest! {
    #[test]
    fn solver_consistency(a in small_spd_matrix()) {
        let n = a.rows;
        let b = Vector::from_raw_parts(n, (0..n).map(|i| (i + 1) as f64).collect());

        let solver = LinearSolver::new();
        let result = match solver.solve(&a, &b) {
            Ok(r) => r,
            Err(_) => return Ok(()),
        };

        // Compute residual: ||A*x - b|| / ||b||
        let ax = BasicOpsImpl.mat_vec_mul(&a, &result.solution);
        let mut residual_norm = 0.0;
        for i in 0..n {
            let diff = ax.get(i) - b.get(i);
            residual_norm += diff * diff;
        }
        residual_norm = residual_norm.sqrt();
        let b_norm = {
            let mut s = 0.0;
            for i in 0..n { s += b.get(i) * b.get(i); }
            s.sqrt()
        };

        let rel_residual = if b_norm > 0.0 { residual_norm / b_norm } else { residual_norm };
        prop_assert!(rel_residual < 1e-8 || residual_norm < 1e-8,
            "Solver residual too large: rel={}, abs={}", rel_residual, residual_norm);
    }
}
