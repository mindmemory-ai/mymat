use crate::{Matrix, Scalar, Vector};

/// Preconditioner trait for iterative solvers.
pub trait Preconditioner<T: Scalar>: Send + Sync {
    fn apply(&self, r: &Vector<T>) -> Vector<T>;
}

/// Jacobi (diagonal) preconditioner: M = diag(A).
///
/// Note: Internal storage uses f64 for now. The `Preconditioner<T>` impl
/// converts via `T::from_f64()`, so for f32 or custom scalar types,
/// precision is limited to f64 accuracy.
pub struct JacobiPreconditioner {
    diag_inv: Vector,
}

impl JacobiPreconditioner {
    pub fn new(a: &Matrix) -> Self {
        // Panics if a is not square — preconditioners require square input
        assert_eq!(
            a.rows, a.cols,
            "JacobiPreconditioner requires a square matrix"
        );
        let n = a.rows;
        let mut diag_inv = Vector::new(n);
        for i in 0..n {
            let d = a.get(i, i);
            if d.abs() > 1e-15 {
                diag_inv.set(i, 1.0 / d);
            } else {
                diag_inv.set(i, 1.0);
            }
        }
        Self { diag_inv }
    }
}

impl<T: Scalar> Preconditioner<T> for JacobiPreconditioner {
    fn apply(&self, r: &Vector<T>) -> Vector<T> {
        if self.diag_inv.len != r.len {
            // Dimension mismatch — return r unchanged (identity preconditioner)
            return r.clone();
        }
        let mut z = Vector::new(r.len);
        for i in 0..r.len {
            z.set(i, r.get(i) * T::from_f64(self.diag_inv.get(i)));
        }
        z
    }
}

/// ILU(0) — incomplete LU with zero fill-in.
///
/// Note: Internal storage uses f64 for now. The `Preconditioner<T>` impl
/// converts via `T::from_f64()`, so for f32 or custom scalar types,
/// precision is limited to f64 accuracy.
pub struct ILU0Preconditioner {
    lower: Matrix,
    upper: Matrix,
    n: usize,
}

impl ILU0Preconditioner {
    pub fn new(a: &Matrix) -> Self {
        let n = a.rows.min(a.cols);
        let mut lower = Matrix::new(n, n);
        let mut upper = Matrix::new(n, n);

        for i in 0..n {
            lower.set(i, i, 1.0);
            for j in 0..n {
                upper.set(i, j, a.get(i, j));
            }
        }

        let tol = 1e-10;
        for k in 0..n {
            let pivot = upper.get(k, k);
            if pivot.abs() < tol {
                // Perturb near-zero pivot for numerical stability
                upper.set(k, k, tol);
                // Continue with elimination using perturbed pivot (don't skip column)
            }
            for i in (k + 1)..n {
                if upper.get(i, k).abs() < tol {
                    continue;
                }
                let factor = upper.get(i, k) / pivot;
                lower.set(i, k, factor);
                for j in k..n {
                    if upper.get(i, j).abs() < tol && upper.get(k, j).abs() < tol {
                        continue;
                    }
                    let val = upper.get(i, j) - factor * upper.get(k, j);
                    upper.set(i, j, val);
                }
            }
        }

        Self { lower, upper, n }
    }
}

/// IC(0) — Incomplete Cholesky with zero fill-in.
/// For SPD matrices: A ≈ L*L^T where L has the same sparsity pattern as lower(A).
///
/// Note: Internal storage uses f64 for now. The `Preconditioner<T>` impl
/// converts via `T::from_f64()`, so for f32 or custom scalar types,
/// precision is limited to f64 accuracy.
pub struct IC0Preconditioner {
    lower: Matrix,
    n: usize,
}

impl IC0Preconditioner {
    pub fn new(a: &Matrix) -> Self {
        let n = a.rows.min(a.cols);
        let mut lower = Matrix::new(n, n);
        let tol = 1e-10;

        for i in 0..n {
            // Diagonal: L[i,i] = sqrt(A[i,i] - sum(L[i,k]^2))
            let mut sum = 0.0;
            for k in 0..i {
                let lik = lower.get(i, k);
                sum += lik * lik;
            }
            let diag = a.get(i, i) - sum;
            if diag <= 0.0 {
                // Non-positive diagonal — use scale-aware fallback
                let scale = a.get(i, i).abs().max(1e-10);
                lower.set(i, i, scale.sqrt() * 1e-3);
            } else {
                lower.set(i, i, diag.sqrt());
            }

            // Off-diagonal: L[j,i] = (A[j,i] - sum(L[i,k]*L[j,k])) / L[i,i]
            for j in (i + 1)..n {
                if a.get(j, i).abs() < tol {
                    continue; // IC(0): skip fill positions
                }
                let mut s = 0.0;
                for k in 0..i {
                    s += lower.get(i, k) * lower.get(j, k);
                }
                let lij = (a.get(j, i) - s) / lower.get(i, i);
                lower.set(j, i, lij);
            }
        }

        Self { lower, n }
    }
}

impl<T: Scalar> Preconditioner<T> for IC0Preconditioner {
    /// Solve M*z = r where M = L*L^T
    fn apply(&self, r: &Vector<T>) -> Vector<T> {
        let n = self.n;
        // Forward substitution: L * y = r
        let mut y = Vector::new(n);
        for i in 0..n {
            let mut sum = r.get(i);
            for j in 0..i {
                sum -= T::from_f64(self.lower.get(i, j)) * y.get(j);
            }
            let diag = self.lower.get(i, i);
            if diag.abs() > 1e-15 {
                y.set(i, sum / T::from_f64(diag));
            } else {
                y.set(i, sum);
            }
        }
        // Backward substitution: L^T * z = y
        let mut z = Vector::new(n);
        for i in (0..n).rev() {
            let mut sum = y.get(i);
            for j in (i + 1)..n {
                sum -= T::from_f64(self.lower.get(j, i)) * z.get(j);
            }
            let diag = self.lower.get(i, i);
            if diag.abs() > 1e-15 {
                z.set(i, sum / T::from_f64(diag));
            } else {
                z.set(i, sum);
            }
        }
        z
    }
}

impl<T: Scalar> Preconditioner<T> for ILU0Preconditioner {
    /// Solve M*z = r via forward (L) then backward (U) substitution
    fn apply(&self, r: &Vector<T>) -> Vector<T> {
        let n = self.n;
        // Forward: L * y = r
        let mut y = Vector::new(n);
        for i in 0..n {
            let mut sum = r.get(i);
            for j in 0..i {
                sum -= T::from_f64(self.lower.get(i, j)) * y.get(j);
            }
            y.set(i, sum);
        }
        // Backward: U * z = y
        let mut z = Vector::new(n);
        for i in (0..n).rev() {
            let mut sum = y.get(i);
            for j in (i + 1)..n {
                sum -= T::from_f64(self.upper.get(i, j)) * z.get(j);
            }
            let diag = self.upper.get(i, i);
            if diag.abs() > 1e-15 {
                z.set(i, sum / T::from_f64(diag));
            } else {
                z.set(i, sum);
            }
        }
        z
    }
}

/// SOR (Successive Over-Relaxation) preconditioner.
///
/// Applies one forward SOR sweep to solve M * z = r, where
/// M = (D/ω + L) is the SOR splitting for A = D + L + U.
/// The relaxation parameter ω ∈ (0, 2); ω = 1 gives Gauss-Seidel.
pub struct SORPreconditioner {
    /// Lower triangular part including diagonal (stored row-wise)
    lower: Matrix,
    /// Relaxation parameter: 0 < ω < 2
    omega: f64,
}

impl SORPreconditioner {
    /// Create a new SOR preconditioner from matrix A.
    /// `omega` is the relaxation parameter: 0 < omega < 2.
    /// omega = 1 gives Gauss-Seidel; omega > 1 gives over-relaxation.
    pub fn new(a: &Matrix, omega: f64) -> Self {
        assert_eq!(a.rows, a.cols, "SOR requires a square matrix");
        assert!(
            omega > 0.0 && omega < 2.0,
            "SOR relaxation parameter must be in (0, 2), got {}",
            omega
        );

        let n = a.rows;
        let mut lower = Matrix::new(n, n);
        for i in 0..n {
            for j in 0..=i {
                lower.set(i, j, a.get(i, j));
            }
        }

        SORPreconditioner { lower, omega }
    }
}

impl<T: Scalar> Preconditioner<T> for SORPreconditioner {
    fn apply(&self, r: &Vector<T>) -> Vector<T> {
        let n = self.lower.rows;
        if r.len() != n {
            return r.clone();
        }

        let mut z = Vector::new(n);
        let omega_t = T::from_f64(self.omega);

        // Forward SOR sweep: solve (D/ω + L) * z = r
        for i in 0..n {
            let mut sum = r.get(i);

            // Subtract L * z (known z values for j < i)
            for j in 0..i {
                sum -= T::from_f64(self.lower.get(i, j)) * z.get(j);
            }

            let diag = self.lower.get(i, i);
            if diag.abs() > 1e-15 {
                // SOR update: z_i = (1-ω)*z_i + ω * (r_i - Σ_{j<i} a_{ij}*z_j) / a_{ii}
                // Since we start with z_i = 0, this simplifies to ω * rhs / a_{ii}
                let rhs = sum / T::from_f64(diag);
                z.set(i, omega_t * rhs);
            } else {
                // Skip near-zero diagonal entries
                z.set(i, T::zero());
            }
        }

        z
    }
}
