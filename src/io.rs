//! Matrix Market (.mtx) file format I/O.
//! Supports: coordinate (sparse) and array (dense) formats, real general/symmetric.

use crate::{MatError, MatResult, Matrix};
use std::fs::File;
use std::io::{BufRead, BufReader, Write};

/// Read a Matrix Market file (.mtx), returning a dense Matrix<f64>.
/// Supports coordinate format (%%MatrixMarket matrix coordinate real general)
/// and array format (%%MatrixMarket matrix array real general).
pub fn read_matrix_market(path: &str) -> MatResult<Matrix<f64>> {
    let file = File::open(path).map_err(|e| MatError::InvalidParameter {
        param: "path".into(),
        reason: format!("cannot open file: {}", e),
    })?;
    let reader = BufReader::new(file);
    let mut lines = reader.lines();

    // Parse header: %%MatrixMarket matrix <format> <type> <structure>
    let header = lines
        .next()
        .ok_or_else(|| MatError::InvalidParameter {
            param: "path".into(),
            reason: "empty file".into(),
        })??
        .trim()
        .to_lowercase();
    if !header.starts_with("%%matrixmarket") {
        return Err(MatError::InvalidParameter {
            param: "path".into(),
            reason: "not a Matrix Market file".into(),
        });
    }
    let parts: Vec<&str> = header.split_whitespace().collect();
    if parts.len() < 5 {
        return Err(MatError::InvalidParameter {
            param: "path".into(),
            reason: "invalid header".into(),
        });
    }
    let format_type = parts[2]; // "coordinate" or "array"
    let _data_type = parts[3]; // "real"
    let structure = parts[4]; // "general" or "symmetric"

    // Skip comment lines
    let mut content_lines = Vec::new();
    for line in lines {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('%') {
            continue;
        }
        content_lines.push(trimmed.to_string());
    }

    if content_lines.is_empty() {
        return Err(MatError::InvalidParameter {
            param: "path".into(),
            reason: "Matrix Market file contains no data lines".into(),
        });
    }

    // First content line: rows cols [nnz]
    let first: Vec<&str> = content_lines[0].split_whitespace().collect();
    let rows: usize = first[0].parse().map_err(|_| MatError::InvalidParameter {
        param: "rows".into(),
        reason: "not an integer".into(),
    })?;
    let cols: usize = first[1].parse().map_err(|_| MatError::InvalidParameter {
        param: "cols".into(),
        reason: "not an integer".into(),
    })?;

    let mut m = Matrix::<f64>::new(rows, cols);

    if format_type == "array" {
        // Array format: values in column-major order
        let values: Vec<f64> = content_lines[1..]
            .iter()
            .flat_map(|l| l.split_whitespace())
            .map(|s| {
                s.parse::<f64>().map_err(|_| MatError::InvalidParameter {
                    param: "value".into(),
                    reason: format!("not a float: {}", s),
                })
            })
            .collect::<MatResult<Vec<f64>>>()?;
        if values.len() != rows * cols {
            return Err(MatError::InvalidParameter {
                param: "values".into(),
                reason: format!(
                    "expected {} values for {}x{} matrix, got {}",
                    rows * cols,
                    rows,
                    cols,
                    values.len()
                ),
            });
        }
        for j in 0..cols {
            for i in 0..rows {
                if i + j * rows < values.len() {
                    m.set(i, j, values[i + j * rows]);
                }
            }
        }
    } else {
        // Coordinate format: each line is "row col value" (1-indexed)
        let nnz: usize = if let Some(s) = first.get(2) {
            s.parse().map_err(|_| MatError::InvalidParameter {
                param: "nnz".into(),
                reason: format!("not an integer: {}", s),
            })?
        } else {
            0
        };
        let nnz_actual = content_lines.len() - 1;
        if nnz_actual != nnz {
            return Err(MatError::InvalidParameter {
                param: "nnz".into(),
                reason: format!(
                    "header declares {} nonzeros but found {} data lines",
                    nnz, nnz_actual
                ),
            });
        }
        for line in &content_lines[1..] {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() >= 3 {
                let row: usize = parts[0].parse().map_err(|_| MatError::InvalidParameter {
                    param: "row".into(),
                    reason: format!("not an integer: {}", parts[0]),
                })?;
                let col: usize = parts[1].parse().map_err(|_| MatError::InvalidParameter {
                    param: "col".into(),
                    reason: format!("not an integer: {}", parts[1]),
                })?;
                let val: f64 = parts[2].parse().map_err(|_| MatError::InvalidParameter {
                    param: "value".into(),
                    reason: format!("not a float: {}", parts[2]),
                })?;
                if row > 0 && col > 0 && row <= rows && col <= cols {
                    m.set(row - 1, col - 1, val);
                    if structure == "symmetric" && row != col {
                        m.set(col - 1, row - 1, val);
                    }
                }
            }
        }
    }

    Ok(m)
}

/// Write a dense matrix to a Matrix Market file.
pub fn write_matrix_market(a: &Matrix<f64>, path: &str) -> MatResult<()> {
    let mut file = File::create(path).map_err(|e| MatError::InvalidParameter {
        param: "path".into(),
        reason: format!("cannot create: {}", e),
    })?;
    writeln!(file, "%%MatrixMarket matrix array real general")?;
    writeln!(file, "{} {}", a.rows, a.cols)?;
    for j in 0..a.cols {
        for i in 0..a.rows {
            writeln!(file, "{:.15e}", a.get(i, j))?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mm_roundtrip() {
        let mut m = Matrix::<f64>::new(3, 2);
        m.set(0, 0, 1.0);
        m.set(0, 1, 2.0);
        m.set(1, 0, 3.0);
        m.set(1, 1, 4.0);
        m.set(2, 0, 5.0);
        m.set(2, 1, 6.0);

        let tmp = "/tmp/test_mymat.mtx";
        write_matrix_market(&m, tmp).unwrap();
        let m2 = read_matrix_market(tmp).unwrap();

        for i in 0..3 {
            for j in 0..2 {
                assert!((m.get(i, j) - m2.get(i, j)).abs() < 1e-10);
            }
        }
    }
}
