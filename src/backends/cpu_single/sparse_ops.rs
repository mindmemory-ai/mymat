use crate::utils::numerical_precision::*;
use crate::{
    backends::cpu_single::{basic_ops::BasicOpsImpl, decomposition_ops::DecompositionOpsImpl},
    BasicOps, DecompositionOps, MatResult, Matrix, Scalar, SparseOps, Vector,
};

/// Sparse matrix in CSR (Compressed Sparse Row) format
#[derive(Debug, Clone)]
pub struct SparseMatrix {
    pub rows: usize,
    pub cols: usize,
    pub values: Vec<f64>,
    pub col_indices: Vec<usize>,
    pub row_ptr: Vec<usize>,
}

impl SparseMatrix {
    /// Create sparse matrix from dense matrix
    pub fn from_dense<T: Scalar>(dense: &Matrix<T>, threshold: f64) -> Self {
        let mut values = Vec::new();
        let mut col_indices = Vec::new();
        let mut row_ptr = vec![0];

        for i in 0..dense.rows {
            for j in 0..dense.cols {
                let val = dense.get(i, j);
                if val.abs().to_f64() > threshold {
                    values.push(val.to_f64());
                    col_indices.push(j);
                }
            }
            row_ptr.push(values.len());
        }

        SparseMatrix {
            rows: dense.rows,
            cols: dense.cols,
            values,
            col_indices,
            row_ptr,
        }
    }

    /// Convert to dense matrix
    pub fn to_dense<T: Scalar>(&self) -> Matrix<T> {
        let mut dense = Matrix::new(self.rows, self.cols);

        for i in 0..self.rows {
            let start = self.row_ptr[i];
            let end = self.row_ptr[i + 1];

            for idx in start..end {
                let j = self.col_indices[idx];
                let val = self.values[idx];
                dense.set(i, j, T::from_f64(val));
            }
        }

        dense
    }

    /// Get sparsity (fraction of zero elements)
    pub fn sparsity(&self) -> f64 {
        let total_elements = self.rows * self.cols;
        let non_zero_elements = self.values.len();
        1.0 - (non_zero_elements as f64 / total_elements as f64)
    }
}

/// Compressed Sparse Column (CSC) format — column-oriented sparse storage.
#[derive(Debug, Clone)]
pub struct SparseMatrixCSC {
    pub rows: usize,
    pub cols: usize,
    pub values: Vec<f64>,
    pub row_indices: Vec<usize>,
    pub col_ptr: Vec<usize>,
}

impl SparseMatrixCSC {
    pub fn from_dense(a: &Matrix<f64>, tol: f64) -> Self {
        let mut values = Vec::new();
        let mut row_indices = Vec::new();
        let mut col_ptr = vec![0usize; a.cols + 1];
        for j in 0..a.cols {
            for i in 0..a.rows {
                let val = a.get(i, j);
                if val.abs() > tol {
                    values.push(val);
                    row_indices.push(i);
                }
            }
            col_ptr[j + 1] = values.len();
        }
        Self {
            rows: a.rows,
            cols: a.cols,
            values,
            row_indices,
            col_ptr,
        }
    }

    pub fn to_dense(&self) -> Matrix<f64> {
        let mut m = Matrix::<f64>::new(self.rows, self.cols);
        for j in 0..self.cols {
            for idx in self.col_ptr[j]..self.col_ptr[j + 1] {
                let i = self.row_indices[idx];
                m.set(i, j, self.values[idx]);
            }
        }
        m
    }

    /// CSR → CSC conversion (direct, O(nnz) memory)
    pub fn from_csr(csr: &SparseMatrix) -> Self {
        let rows = csr.rows;
        let cols = csr.cols;
        let nnz = csr.values.len();
        let mut values = vec![0.0; nnz];
        let mut row_indices = vec![0usize; nnz];
        let mut col_ptr = vec![0usize; cols + 1];

        // Count nonzeros per column
        for &col in &csr.col_indices {
            col_ptr[col + 1] += 1;
        }
        // Prefix sum to get column pointers
        for j in 1..=cols {
            col_ptr[j] += col_ptr[j - 1];
        }
        // Place entries
        let mut next_idx = col_ptr.clone();
        for row in 0..rows {
            for idx in csr.row_ptr[row]..csr.row_ptr[row + 1] {
                let col = csr.col_indices[idx];
                let pos = next_idx[col];
                values[pos] = csr.values[idx];
                row_indices[pos] = row;
                next_idx[col] += 1;
            }
        }

        Self {
            rows,
            cols,
            values,
            row_indices,
            col_ptr,
        }
    }

    /// CSC matrix-vector product: y = A * x
    pub fn mat_vec_mul(&self, x: &Vector<f64>) -> Vector<f64> {
        let mut y = Vector::<f64>::new(self.rows);
        for j in 0..self.cols {
            let xj = x.get(j);
            for idx in self.col_ptr[j]..self.col_ptr[j + 1] {
                let i = self.row_indices[idx];
                y.data[i] += self.values[idx] * xj;
            }
        }
        y
    }
}

/// Sparse Cholesky decomposition.
/// For now: dense fallback. A true sparse Cholesky would use the elimination tree.
pub fn sparse_cholesky(a: &SparseMatrixCSC) -> crate::MatResult<SparseMatrixCSC> {
    let dense = a.to_dense();
    // Use the existing Cholesky via DecompositionOpsImpl
    let decomp = DecompositionOpsImpl;
    let l_dense = decomp.cholesky(&dense)?;
    Ok(SparseMatrixCSC::from_dense(&l_dense, sparse_tolerance()))
}

#[derive(Debug, Clone)]
pub struct SparseOpsImpl;

impl<T: Scalar> SparseOps<T> for SparseOpsImpl {
    fn sparse_mat_mul(&self, a: &SparseMatrix, b: &SparseMatrix) -> Matrix<T> {
        let dense_a: Matrix<T> = a.to_dense();
        let dense_b: Matrix<T> = b.to_dense();
        let basic_ops = BasicOpsImpl;
        basic_ops.multiply(&dense_a, &dense_b)
    }

    fn sparse_solve(&self, a: &SparseMatrix, b: &Vector<T>) -> Vector<T> {
        let dense_a: Matrix<T> = a.to_dense();
        self.sparse_conjugate_gradient(&dense_a, b, 1000, T::from_f64(iterative_tolerance()))
    }

    fn sparse_lu(&self, a: &SparseMatrix) -> MatResult<(SparseMatrix, SparseMatrix)> {
        let dense: Matrix<f64> = a.to_dense();
        let decomp_ops = DecompositionOpsImpl;
        let (l, u, _swaps, _perm) = decomp_ops.lu_decompose(&dense)?;
        let sparse_l = SparseMatrix::from_dense(&l, sparse_tolerance());
        let sparse_u = SparseMatrix::from_dense(&u, sparse_tolerance());
        Ok((sparse_l, sparse_u))
    }

    fn sparse_qr(&self, a: &SparseMatrix) -> (Matrix<T>, Matrix<T>) {
        let dense: Matrix<T> = a.to_dense();
        let decomp_ops = DecompositionOpsImpl;
        decomp_ops.qr_decompose(&dense)
    }
}

impl SparseOpsImpl {
    /// CSR matrix-vector product y = A*x
    pub fn sparse_mat_vec_mul<T: Scalar>(&self, a: &SparseMatrix, x: &Vector<T>) -> Vector<T> {
        let mut y = Vector::new(a.rows);
        for row in 0..a.rows {
            let mut sum = T::zero();
            for idx in a.row_ptr[row]..a.row_ptr[row + 1] {
                sum += T::from_f64(a.values[idx]) * x.get(a.col_indices[idx]);
            }
            y.set(row, sum);
        }
        y
    }

    fn sparse_conjugate_gradient<T: Scalar>(
        &self,
        a: &Matrix<T>,
        b: &Vector<T>,
        max_iter: usize,
        tol: T,
    ) -> Vector<T> {
        let basic_ops = BasicOpsImpl;
        let mut x = Vector::new(a.cols);

        let ax = basic_ops.mat_vec_mul(a, &x);
        let mut r = basic_ops.vec_subtract(b, &ax);
        let mut p = r.clone();

        let mut rsold = basic_ops.dot(&r, &r);

        for _iter in 0..max_iter {
            if rsold.sqrt() < tol {
                break;
            }

            let ap = basic_ops.mat_vec_mul(a, &p);
            let alpha = rsold / basic_ops.dot(&p, &ap);

            let alpha_p = basic_ops.vec_scalar_mul(&p, alpha);
            x = basic_ops.vec_add(&x, &alpha_p);

            let alpha_ap = basic_ops.vec_scalar_mul(&ap, alpha);
            r = basic_ops.vec_subtract(&r, &alpha_ap);

            let rsnew = basic_ops.dot(&r, &r);

            if rsnew.sqrt() < tol {
                break;
            }

            let beta = rsnew / rsold;
            let beta_p = basic_ops.vec_scalar_mul(&p, beta);
            p = basic_ops.vec_add(&r, &beta_p);

            rsold = rsnew;
        }

        x
    }
}
