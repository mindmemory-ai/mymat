# MyMat — Modular Linear Algebra Library for Rust

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Rust Edition](https://img.shields.io/badge/Rust-Edition%202021-orange.svg)]()

**Version**: 0.3.5  
**Author**: gA4ss  
**License**: MIT

MyMat is a high-performance, modular linear algebra library written in Rust. It provides comprehensive matrix operations, decompositions, linear system solvers, and numerical analysis — all generic over `T: Scalar` (supporting `f64`, `f32`, and `Complex64`).

---

## Features

- **Generic scalar system**: `Matrix<T: Scalar = f64>` / `Vector<T: Scalar = f64>` — works with `f64`, `f32`, `Complex64`
- **Multi-backend architecture**: Single-threaded CPU, multi-threaded CPU (rayon), unified via trait interfaces
- **System BLAS acceleration**: Optional `system-blas` feature — macOS Accelerate, Linux/Windows OpenBLAS, 10 LAPACK functions
- **Static matrices**: `SMatrix<T, R, C>` / `SVector<T, N>` — stack-allocated, const-generic types for quantum computing
- **Intelligent solver system**: `LinearSolver<T>` — automatic matrix analysis → solver selection → regularization, fully generic
- **Complete decompositions**: LU, Cholesky, QR, SVD, Eigen, Schur (Wilkinson shifts + deflation), Hessenberg, Polar, RRQR, GEVD
- **Advanced matrix functions**: matrix exp/log/sqrt/sin/cos, Lyapunov/Sylvester equation solvers
- **Full Complex64 support**: Kronecker product, conjugate transpose, Hermitian eigenvalues, complex SVD/Schur — quantum computing ready
- **Sparse matrices**: CSR and CSC formats, sparse Cholesky decomposition
- **Preconditioners**: Jacobi, ILU(0), IC(0), SOR
- **File I/O**: Matrix Market (.mtx) read/write
- **Serialization**: Matrix/Vector support serde Serialize/Deserialize
- **369 tests**, 0 failures

---

## Quick Start

### Installation

```toml
[dependencies]
mymat = "0.3.5"

# Optional: Enable LAPACK hardware acceleration
# mymat = { version = "0.3.5", features = ["system-blas"] }
```

### Solve a Linear System

```rust
use mymat::*;
use mymat::backends::CpuSingleBackend;

fn main() {
    let backend = CpuSingleBackend::new();

    let a = backend.from_2d_array(&[
        vec![4.0, 1.0, 2.0],
        vec![1.0, 3.0, 1.0],
        vec![2.0, 1.0, 5.0],
    ]);
    let b = Vector::from_vec(vec![12.0, 10.0, 19.0]);

    // Via intelligent solver (automatic selection)
    let solver = solvers::LinearSolver::new();
    let result = solver.solve(&a, &b).unwrap();
    println!("Solution: {:?}", result.solution.data);
    println!("Residual norm: {}", result.diagnostics.residual_norm);

    // Via backend trait (direct)
    let x = backend.solve(&a, &b).unwrap();
}
```

### Complex64 Solver

```rust
use mymat::*;
use mymat::solvers::iterative::GMRESSolver;

let solver = GMRESSolver::<Complex64>::new();
let a = /* Complex64 matrix */;
let b = /* Complex64 vector */;
let result = solver.solve(&a, &b).unwrap();
// result.solution is Vector<Complex64>
```

### Static Matrices (Quantum Computing)

```rust
use mymat::{SMatrix2x2, SVector, smat_vec_mul};

let sqrt2_inv = std::f64::consts::FRAC_1_SQRT_2;
let h = SMatrix2x2::from_array([
    [sqrt2_inv, sqrt2_inv],
    [sqrt2_inv, -sqrt2_inv],
]);

let state = SVector::<f64, 2>::from_array([1.0, 0.0]); // |0⟩
let result = smat_vec_mul(&h, &state);                  // H|0⟩ = |+⟩
```

### Matrix Decompositions

```rust
use mymat::*;

let backend = CpuSingleBackend::new();
let a = backend.from_2d_array(&[
    vec![4.0, 12.0, -16.0],
    vec![12.0, 37.0, -43.0],
    vec![-16.0, -43.0, 98.0],
]);

// LU decomposition (partial pivoting, returns permutation vector)
let (l, u, swaps, perm) = backend.lu_decompose(&a).unwrap();

// QR decomposition (Modified Gram-Schmidt + reorthogonalization)
let (q, r) = backend.qr_decompose(&a);

// SVD (one-sided Jacobi)
let (u, sigma, v) = backend.svd(&a);

// Cholesky (strict SPD check)
let l = backend.cholesky(&a).unwrap();

// Schur decomposition (Wilkinson-shifted QR + deflation, Complex64 supported)
let (q_schur, t_schur) = backend.schur(&a).unwrap();

// Eigenvalue decomposition (symmetric QR + Wilkinson shifts)
let (eigenvalues, eigenvectors) = backend.eigen(&a).unwrap();
```

---

## Architecture

### Dual API Design

MyMat provides two independent API surfaces:

**1. Trait-based Backend API** — 9 traits, fully generic `T: Scalar`

| Trait | Purpose |
|-------|---------|
| `DataOps<T>` | Matrix/vector construction (identity, Hilbert, Vandermonde, Toeplitz, etc.) |
| `BasicOps<T>` | Arithmetic, matmul, transpose, inverse, norms, dot/cross, Hadamard/Kronecker products, conjugate transpose |
| `DecompositionOps<T>` | LU, Cholesky, QR, SVD, Eigen, Schur, Hessenberg, Polar, RRQR, GEVD |
| `SolverOps<T>` | solve, solve_spd, least_squares, weighted_least_squares, lu_solve — all return `MatResult` |
| `MatrixProps<T>` | Determinant, trace, rank, condition number, structural checks |
| `VectorSpaceOps<T>` | Gram-Schmidt, projection, change of basis, PCA, ICA |
| `AdvancedMatrixFuncs<T>` | matrix_exp/log/sqrt/sin/cos, sign/sector, Lyapunov/Sylvester |
| `SparseOps<T>` | Sparse matmul/solve/LU/QR |
| `DebugOps<T>` | Residual/backward error, condition warnings, convergence analysis |

**2. High-level Solver System** — `LinearSolver<T>` / `SolverRouter<T>`, fully generic

```
LinearSolver<T>
├── MatrixAnalyzer        — matrix property analysis (f64 internally)
├── SolverRouter<T>       — intelligent solver selection
│   ├── DirectSolverCollection<T>   (LU, QR, SVD, Cholesky)
│   └── IterativeSolverCollection<T> (CG, GMRES, BiCGSTAB)
└── RegularizationFramework  — Tikhonov (QR-based), TSVD
```

### Data Structures

| Type | Description |
|------|-------------|
| `Matrix<T: Scalar = f64>` | Dynamic matrix, row-major, `Vec<T>` storage |
| `Vector<T: Scalar = f64>` | Dynamic vector, `Vec<T>` storage |
| `MatrixView<'a, T>` | Immutable zero-copy view, `row()` returns slice |
| `SMatrix<T, R, C>` | Compile-time sized matrix, `[[T; C]; R]` stack-allocated |
| `SVector<T, N>` | Compile-time sized vector, `[T; N]` stack-allocated |
| `SparseMatrix` | CSR format sparse matrix |
| `SparseMatrixCSC` | CSC format sparse matrix |
| `ComplexMatrix` / `ComplexVector` | Type aliases for `Matrix<Complex64>` / `Vector<Complex64>` |
| `SolverResult<T>` | Solution vector `Vector<T>` + diagnostics + performance metrics |

### Key Algorithms

| Algorithm | Method | Notes |
|-----------|--------|-------|
| LU | Partial pivoting | Returns permutation vector; `lu_solve` returns `Err` for singular |
| Cholesky | Strict SPD check | Returns `Err(NotPositiveDefinite)` |
| QR | Modified Gram-Schmidt + reorthogonalization | |
| SVD | One-sided Jacobi | Phase extraction for Complex64 |
| Eigen (symmetric) | QR + Wilkinson shifts | Cubic convergence |
| Eigen (non-symmetric) | Via Schur | Returns real parts for complex pairs |
| Schur | Wilkinson-shifted Givens QR + deflation | Returns `MatResult`, Complex64 supported |
| Hessenberg | Unitary Givens (G^H) | Returns `MatResult` |
| Jacobi eigenvalue | Hermitian Jacobi | Phase-based rotation for Complex64 |
| GEVD | Cholesky reduction (L⁻¹AL⁻ᴴ) | Requires B to be HPD |
| Tikhonov | Augmented QR `[A; √λI]` | No condition number squaring |
| GMRES | Arnoldi + complex Givens | Matrix<T> Hessenberg, unitary rotation |

---

## Building

```bash
cargo build                    # dev build
cargo build --release          # optimized build
cargo test                     # all tests (369 passed)
cargo bench                    # criterion benchmarks

# With LAPACK hardware acceleration
cargo build --features system-blas
cargo test --features system-blas
```

### Platform BLAS Support

| Platform | Library | Notes |
|----------|---------|-------|
| macOS | Accelerate | Built-in, always available |
| Linux | OpenBLAS | Install `libopenblas-dev` |
| Windows | OpenBLAS | Via vcpkg or pre-compiled |

---

## Dependencies

| Crate | Version | Purpose |
|-------|---------|---------|
| `num-complex` | 0.4 | Complex64 scalar type |
| `rand` | 0.8 | Random matrix generation |
| `serde` | 1.0 | Serialization (with derive) |
| `serde_json` | 1.0 | JSON I/O |
| `rayon` | 1.10 | Parallel decompositions |
| `approx` | 0.5 (dev) | Floating-point test assertions |
| `criterion` | 0.5 (dev) | Benchmarks |
| `proptest` | 1.5 (dev) | Property-based testing |

---

## Examples

```bash
cargo run --example basic_usage
cargo run --release --example parallel_performance
```

See `examples/` directory for complete examples including quantum gate simulation.

---

## License

MIT
