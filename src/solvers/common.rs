//! Shared solver subroutines — forward/backward substitution, residual computation, condition estimate.

use crate::solvers::interfaces::SolverError;
use crate::utils::numerical_precision::decomposition_tolerance;
use crate::{Matrix, Scalar, Vector};

/// Forward substitution: solve L*y = b where L is unit lower triangular (diag=1).
pub fn forward_substitution_lu(
    l: &Matrix<f64>,
    b: &Vector<f64>,
) -> Result<Vector<f64>, SolverError> {
    let n = l.rows;
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut sum = 0.0;
        for j in 0..i {
            sum += l.get(i, j) * y[j];
        }
        let diag = l.get(i, i);
        if diag.abs() < decomposition_tolerance() {
            return Err(SolverError::SingularMatrix);
        }
        y[i] = (b.get(i) - sum) / diag;
    }
    Ok(Vector::from_iter(y))
}

/// Backward substitution: solve U*x = y where U is upper triangular.
pub fn backward_substitution_lu(
    u: &Matrix<f64>,
    y: &Vector<f64>,
) -> Result<Vector<f64>, SolverError> {
    let n = u.rows;
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = 0.0;
        for j in (i + 1)..n {
            sum += u.get(i, j) * x[j];
        }
        let diag = u.get(i, i);
        if diag.abs() < decomposition_tolerance() {
            return Err(SolverError::SingularMatrix);
        }
        x[i] = (y.get(i) - sum) / diag;
    }
    Ok(Vector::from_iter(x))
}

/// Forward substitution for Cholesky: solve L*y = b where L is lower triangular (non-unit diag).
pub fn forward_substitution_cholesky(
    l: &Matrix<f64>,
    b: &Vector<f64>,
) -> Result<Vector<f64>, SolverError> {
    let n = l.rows;
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut sum = 0.0;
        for j in 0..i {
            sum += l.get(i, j) * y[j];
        }
        let diag = l.get(i, i);
        if diag.abs() < decomposition_tolerance() {
            return Err(SolverError::SingularMatrix);
        }
        y[i] = (b.get(i) - sum) / diag;
    }
    Ok(Vector::from_iter(y))
}

/// Backward substitution for Cholesky: solve L^T*x = y.
pub fn backward_substitution_cholesky(
    lt: &Matrix<f64>,
    y: &Vector<f64>,
) -> Result<Vector<f64>, SolverError> {
    backward_substitution_lu(lt, y) // Same as LU backward sub
}

/// Compute residual r = b - A*x.
pub fn compute_residual(a: &Matrix<f64>, x: &Vector<f64>, b: &Vector<f64>) -> Vector<f64> {
    let mut r = vec![0.0; a.rows];
    for i in 0..a.rows {
        let mut sum = 0.0;
        for j in 0..a.cols {
            sum += a.get(i, j) * x.get(j);
        }
        r[i] = b.get(i) - sum;
    }
    Vector::from_iter(r)
}

/// Condition number estimate from U diagonal.
pub fn condition_estimate_from_u(u: &Matrix<f64>) -> f64 {
    let mut min_diag = f64::INFINITY;
    let mut max_diag = 0.0;
    for i in 0..u.rows {
        let v = u.get(i, i).abs();
        max_diag = max_diag.max(v);
        min_diag = min_diag.min(v);
    }
    if min_diag > 0.0 {
        max_diag / min_diag
    } else {
        f64::INFINITY
    }
}

/// Vector 2-norm.
pub fn vector_l2_norm(v: &Vector<f64>) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Matrix Frobenius norm.
pub fn matrix_frobenius_norm(m: &Matrix<f64>) -> f64 {
    let mut sum = 0.0_f64;
    for i in 0..m.rows {
        for j in 0..m.cols {
            let val = m.get(i, j);
            sum += val * val;
        }
    }
    sum.sqrt()
}
