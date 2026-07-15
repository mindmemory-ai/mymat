use crate::*;

#[derive(Debug, Clone)]
pub struct DataOpsImpl;

impl<T: Scalar> DataOps<T> for DataOpsImpl {
    fn matrix(&self, rows: usize, cols: usize, data: Vec<T>) -> Matrix<T> {
        assert_eq!(
            data.len(),
            rows * cols,
            "Data length must match rows * cols"
        );
        Matrix { rows, cols, data }
    }

    fn vector(&self, data: Vec<T>) -> Vector<T> {
        Vector {
            len: data.len(),
            data,
        }
    }

    fn zeros(&self, rows: usize, cols: usize) -> Matrix<T> {
        Matrix::new(rows, cols)
    }

    fn ones(&self, rows: usize, cols: usize) -> Matrix<T> {
        let mut matrix = Matrix::new(rows, cols);
        for i in 0..matrix.data.len() {
            matrix.data[i] = T::one();
        }
        matrix
    }

    fn identity(&self, n: usize) -> Matrix<T> {
        let mut matrix = Matrix::new(n, n);
        for i in 0..n {
            matrix.set(i, i, T::one());
        }
        matrix
    }

    fn diagonal(&self, diag: &Vector<T>) -> Matrix<T> {
        let mut matrix = Matrix::new(diag.len, diag.len);
        for i in 0..diag.len {
            matrix.set(i, i, diag.get(i));
        }
        matrix
    }

    /// Generate a matrix with deterministic pseudo-random values.
    /// Uses a fixed seed (LCG) — same dimensions always produce the same matrix.
    /// For reproducibility in tests; not cryptographically random.
    fn random(&self, rows: usize, cols: usize) -> Matrix<T> {
        let mut matrix = Matrix::new(rows, cols);
        let mut seed = 12345_u64;
        for i in 0..matrix.data.len() {
            seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
            matrix.data[i] = T::from_f64((seed as f64) / (u64::MAX as f64));
        }
        matrix
    }

    fn linspace(&self, start: T, end: T, n: usize) -> Vector<T> {
        if n == 0 {
            return Vector::new(0);
        }
        if n == 1 {
            let mut v = Vector::new(1);
            v.set(0, start);
            return v;
        }
        let mut vector = Vector::new(n);
        let step = (end - start) / T::from_f64((n - 1) as f64);
        for i in 0..n {
            vector.set(i, start + T::from_f64(i as f64) * step);
        }
        vector
    }

    fn slice(
        &self,
        a: &Matrix<T>,
        row_range: (usize, usize),
        col_range: (usize, usize),
    ) -> Matrix<T> {
        let (row_start, row_end) = row_range;
        let (col_start, col_end) = col_range;

        assert!(row_end <= a.rows && col_end <= a.cols);
        assert!(row_start < row_end && col_start < col_end);

        let new_rows = row_end - row_start;
        let new_cols = col_end - col_start;
        let mut result = Matrix::new(new_rows, new_cols);

        for i in 0..new_rows {
            for j in 0..new_cols {
                result.set(i, j, a.get(row_start + i, col_start + j));
            }
        }
        result
    }

    fn reshape(&self, a: &Matrix<T>, new_rows: usize, new_cols: usize) -> Matrix<T> {
        assert_eq!(
            a.data.len(),
            new_rows * new_cols,
            "Total elements must remain the same"
        );
        Matrix {
            rows: new_rows,
            cols: new_cols,
            data: a.data.clone(),
        }
    }

    fn concatenate(&self, matrices: &[&Matrix<T>], axis: usize) -> Matrix<T> {
        if matrices.is_empty() {
            return Matrix::new(0, 0);
        }

        if axis == 0 {
            let cols = matrices[0].cols;
            let mut total_rows = 0;

            for mat in matrices {
                assert_eq!(
                    mat.cols, cols,
                    "All matrices must have same number of columns"
                );
                total_rows += mat.rows;
            }

            let mut result = Matrix::new(total_rows, cols);
            let mut current_row = 0;

            for mat in matrices {
                for i in 0..mat.rows {
                    for j in 0..mat.cols {
                        result.set(current_row + i, j, mat.get(i, j));
                    }
                }
                current_row += mat.rows;
            }
            result
        } else {
            let rows = matrices[0].rows;
            let mut total_cols = 0;

            for mat in matrices {
                assert_eq!(mat.rows, rows, "All matrices must have same number of rows");
                total_cols += mat.cols;
            }

            let mut result = Matrix::new(rows, total_cols);
            let mut current_col = 0;

            for mat in matrices {
                for i in 0..mat.rows {
                    for j in 0..mat.cols {
                        result.set(i, current_col + j, mat.get(i, j));
                    }
                }
                current_col += mat.cols;
            }
            result
        }
    }

    fn toeplitz(&self, col: &Vector<T>, row: Option<&Vector<T>>) -> Matrix<T> {
        let n = col.len;
        let m = if let Some(r) = row { r.len } else { n };
        let mut matrix = Matrix::new(n, m);

        for i in 0..n {
            for j in 0..m {
                if i <= j {
                    if let Some(r) = row {
                        matrix.set(i, j, r.get(j - i));
                    } else {
                        matrix.set(i, j, col.get(j - i));
                    }
                } else {
                    matrix.set(i, j, col.get(i - j));
                }
            }
        }
        matrix
    }

    fn hankel(&self, col: &Vector<T>, row: Option<&Vector<T>>) -> Matrix<T> {
        let n = col.len;
        let m = if let Some(r) = row { r.len } else { n };
        let mut matrix = Matrix::new(n, m);

        for i in 0..n {
            for j in 0..m {
                let idx = i + j;
                if idx < n {
                    matrix.set(i, j, col.get(idx));
                } else if let Some(r) = row {
                    let r_idx = idx - n + 1;
                    if r_idx < r.len {
                        matrix.set(i, j, r.get(r_idx));
                    }
                }
            }
        }
        matrix
    }

    fn circulant(&self, c: &Vector<T>) -> Matrix<T> {
        let n = c.len;
        let mut matrix = Matrix::new(n, n);

        for i in 0..n {
            for j in 0..n {
                let idx = (j as i32 - i as i32).rem_euclid(n as i32) as usize;
                matrix.set(i, j, c.get(idx));
            }
        }
        matrix
    }

    fn vandermonde(&self, x: &Vector<T>, n: usize) -> Matrix<T> {
        let m = x.len;
        let mut matrix = Matrix::new(m, n);

        for i in 0..m {
            let mut power = T::one();
            for j in 0..n {
                matrix.set(i, j, power);
                power *= x.get(i);
            }
        }
        matrix
    }

    fn hilbert(&self, n: usize) -> Matrix<T> {
        let mut matrix = Matrix::new(n, n);
        for i in 0..n {
            for j in 0..n {
                matrix.set(i, j, T::one() / T::from_f64((i + j + 1) as f64));
            }
        }
        matrix
    }

    fn pascal(&self, n: usize) -> Matrix<T> {
        let mut matrix = Matrix::new(n, n);

        for i in 0..n {
            matrix.set(0, i, T::one());
            matrix.set(i, 0, T::one());
        }

        for i in 1..n {
            for j in 1..n {
                matrix.set(i, j, matrix.get(i - 1, j) + matrix.get(i, j - 1));
            }
        }
        matrix
    }

    fn from_2d_array(&self, data: &[Vec<T>]) -> Matrix<T> {
        if data.is_empty() {
            return Matrix::new(0, 0);
        }

        let rows = data.len();
        let cols = data[0].len();
        let mut flat_data = Vec::new();

        for row in data {
            assert_eq!(row.len(), cols, "All rows must have same length");
            flat_data.extend_from_slice(row);
        }

        self.matrix(rows, cols, flat_data)
    }
}
