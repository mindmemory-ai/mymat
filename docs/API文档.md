# MyMat API 文档

**版本**: 0.3.3  
**最后更新**: 2026-06-18

本文档提供 MyMat 线性代数库的完整 API 参考。

---

## 目录

1. [核心数据结构](#核心数据结构)
2. [Scalar trait](#scalar-trait)
3. [错误处理](#错误处理)
4. [计算后端](#计算后端)
5. [Trait 接口](#trait-接口)
6. [求解器系统](#求解器系统)
7. [预条件器](#预条件器)
8. [静态矩阵](#静态矩阵)
9. [文件 I/O](#文件-io)
10. [数值精度控制](#数值精度控制)
11. [使用示例](#使用示例)

---

## 核心数据结构

### Matrix\<T\>

泛型矩阵，row-major 存储。

```rust
pub struct Matrix<T: Scalar = f64> {
    pub rows: usize,
    pub cols: usize,
    pub(crate) data: Vec<T>,   // 外部通过方法访问
}
```

**方法**:

| 方法 | 签名 | 说明 |
|------|------|------|
| `new` | `(rows, cols) -> Matrix<T>` | 创建零矩阵 |
| `from_raw_parts` | `(rows, cols, Vec<T>) -> Matrix<T>` | 从原始数据创建 |
| `get` | `(&self, row, col) -> T` | 获取元素 |
| `set` | `(&mut self, row, col, T)` | 设置元素 |
| `view` | `(&self) -> MatrixView<'_, T>` | 零拷贝不可变视图 |
| `as_slice` | `(&self) -> &[T]` | 底层数据切片 |
| `as_mut_slice` | `(&mut self) -> &mut [T]` | 可变切片 |
| `as_ptr` | `(&self) -> *const T` | 原始指针 |
| `as_mut_ptr` | `(&mut self) -> *mut T` | 可变原始指针 |
| `len` | `(&self) -> usize` | 元素总数 |
| `is_empty` | `(&self) -> bool` | 是否为空 |
| `mapv` | `(&self, Fn(T) -> T) -> Matrix<T>` | 逐元素函数映射 |
| `fill_with` | `(&mut self, T)` | 填充所有元素 |
| `conj` | `(&self) -> Matrix<T>` | 逐元素共轭（实类型返回副本） |

**trait 实现**: `Debug`, `Clone`, `Display`, `Serialize`, `Deserialize`

### Vector\<T\>

泛型向量。

```rust
pub struct Vector<T: Scalar = f64> {
    pub len: usize,
    pub(crate) data: Vec<T>,
}
```

**方法**:

| 方法 | 签名 | 说明 |
|------|------|------|
| `new` | `(len) -> Vector<T>` | 创建零向量 |
| `from_vec` | `(Vec<T>) -> Vector<T>` | 从 Vec 创建 |
| `from_raw_parts` | `(len, Vec<T>) -> Vector<T>` | 从原始数据创建 |
| `get` | `(&self, index) -> T` | 获取元素 |
| `set` | `(&mut self, index, T)` | 设置元素 |
| `iter` | `(&self) -> Iter<'_, T>` | 迭代器 |
| `iter_mut` | `(&mut self) -> IterMut<'_, T>` | 可变迭代器 |
| `as_slice` | `(&self) -> &[T]` | 底层数据切片 |
| `as_mut_slice` | `(&mut self) -> &mut [T]` | 可变切片 |
| `mapv` | `(&self, Fn(T) -> T) -> Vector<T>` | 逐元素函数映射 |
| `fill_with` | `(&mut self, T)` | 填充所有元素 |
| `conj` | `(&self) -> Vector<T>` | 逐元素共轭（实类型返回副本） |

**trait 实现**: `Debug`, `Clone`, `Display`, `Index<usize>`, `IndexMut<usize>`, `FromIterator<T>`, `Serialize`, `Deserialize`

### MatrixView\<'a, T\>

不可变零拷贝矩阵视图。

```rust
pub struct MatrixView<'a, T: Scalar = f64> {
    pub rows: usize,
    pub cols: usize,
    pub(crate) data: &'a [T],
}
```

**方法**: `new()`, `get()`, `row()` → `&[T]`, `as_slice()`, `to_owned()` → `Matrix<T>`

### 类型别名

```rust
pub type ComplexMatrix = Matrix<Complex64>;
pub type ComplexVector = Vector<Complex64>;
```

---

## Scalar trait

```rust
pub trait Scalar: Copy + Clone + PartialOrd + PartialEq + Debug + Send + Sync + ... {
    fn zero() -> Self;
    fn one() -> Self;
    fn from_f64(v: f64) -> Self;
    fn to_f64(&self) -> Option<f64>;
    fn abs(self) -> Self;
    fn sqrt(self) -> Self;
    fn conj(self) -> Self;
    fn is_finite(self) -> bool;
    fn epsilon() -> Self;
    fn max(self, other: Self) -> Self;
    fn min(self, other: Self) -> Self;
}
```

**实现**: `f64`, `f32`, `Complex64`

`Complex64` 是 `num_complex::Complex<f64>` 的 newtype wrapper，通过 norm 提供词典序 `PartialOrd`。

---

## 错误处理

```rust
pub enum MatError {
    SingularMatrix { details: String },
    NotSquare { rows: usize, cols: usize },
    DimensionMismatch { expected: String, got: String },
    NotPositiveDefinite { details: String },
    NotSymmetric { details: String },
    ConvergenceFailure { iterations: usize, residual: Option<f64> },
    NumericalBreakdown { location: String },
    InvalidParameter { param: String, reason: String },
    NotImplemented { feature: String },
}

pub type MatResult<T> = Result<T, MatError>;
```

`MatError` 实现 `Display`, `Error`, `From<std::io::Error>`, `From<SolverError>`。

---

## 计算后端

### CpuSingleBackend

单线程 CPU 后端，完整实现所有 9 个 trait。

```rust
let backend = CpuSingleBackend::new();
```

### CpuMultiBackend

多线程并行后端（rayon）。

```rust
let backend = CpuMultiBackend::new(0);   // 使用所有核心
let backend = CpuMultiBackend::new(4);   // 使用 4 个线程
```

并行化：matmul, dot, add, transpose, LU/QR/Cholesky（≥128 行时自动并行）。

---

## Trait 接口

### DataOps\<T\> — 数据构造

```rust
fn matrix(&self, rows: usize, cols: usize, data: Vec<T>) -> Matrix<T>;
fn vector(&self, data: Vec<T>) -> Vector<T>;
fn zeros(&self, rows: usize, cols: usize) -> Matrix<T>;
fn ones(&self, rows: usize, cols: usize) -> Matrix<T>;
fn identity(&self, n: usize) -> Matrix<T>;
fn diagonal(&self, diag: &Vector<T>) -> Matrix<T>;
fn random(&self, rows: usize, cols: usize) -> Matrix<T>;
fn linspace(&self, start: T, end: T, n: usize) -> Vector<T>;
fn slice(&self, a: &Matrix<T>, row_range: (usize, usize), col_range: (usize, usize)) -> Matrix<T>;
fn reshape(&self, a: &Matrix<T>, new_rows: usize, new_cols: usize) -> Matrix<T>;
fn concatenate(&self, matrices: &[&Matrix<T>], axis: usize) -> Matrix<T>;
fn from_2d_array(&self, data: &[Vec<T>]) -> Matrix<T>;

// 特殊矩阵
fn toeplitz(&self, col: &Vector<T>, row: Option<&Vector<T>>) -> Matrix<T>;
fn hankel(&self, col: &Vector<T>, row: Option<&Vector<T>>) -> Matrix<T>;
fn circulant(&self, c: &Vector<T>) -> Matrix<T>;
fn vandermonde(&self, x: &Vector<T>, n: usize) -> Matrix<T>;
fn hilbert(&self, n: usize) -> Matrix<T>;
fn pascal(&self, n: usize) -> Matrix<T>;
```

### BasicOps\<T\> — 基本运算

```rust
fn add(&self, a: &Matrix<T>, b: &Matrix<T>) -> Matrix<T>;
fn subtract(&self, a: &Matrix<T>, b: &Matrix<T>) -> Matrix<T>;
fn multiply(&self, a: &Matrix<T>, b: &Matrix<T>) -> Matrix<T>;     // matmul (+CBLAS)
fn mat_mul(&self, a: &Matrix<T>, b: &Matrix<T>) -> Matrix<T>;      // 别名
fn scalar_multiply(&self, a: &Matrix<T>, scalar: T) -> Matrix<T>;
fn transpose(&self, a: &Matrix<T>) -> Matrix<T>;
fn inverse(&self, a: &Matrix<T>) -> MatResult<Matrix<T>>;           // +LAPACK dgetri
fn mat_vec_mul(&self, a: &Matrix<T>, b: &Vector<T>) -> Vector<T>;   // +CBLAS dgemv
fn vec_add(&self, a: &Vector<T>, b: &Vector<T>) -> Vector<T>;
fn vec_subtract(&self, a: &Vector<T>, b: &Vector<T>) -> Vector<T>;
fn vec_scalar_mul(&self, a: &Vector<T>, scalar: T) -> Vector<T>;
fn dot(&self, a: &Vector<T>, b: &Vector<T>) -> T;
fn cross(&self, a: &Vector<T>, b: &Vector<T>) -> Vector<T>;
fn norm(&self, a: &Matrix<T>, norm_type: NormType) -> T;
fn vec_norm(&self, a: &Vector<T>, norm_type: NormType) -> T;
fn normalize(&self, a: &Vector<T>) -> Vector<T>;

// v0.3.3: Complex64 量子计算支持
fn kronecker_product(&self, a: &Matrix<T>, b: &Matrix<T>) -> Matrix<T>;  // A ⊗ B
fn hadamard_product(&self, a: &Matrix<T>, b: &Matrix<T>) -> Matrix<T>;   // A ⊙ B (逐元素)
fn conjugate_transpose(&self, a: &Matrix<T>) -> Matrix<T>;               // A† = conj(Aᵀ)
```

### DecompositionOps\<T\> — 矩阵分解

```rust
fn lu_decompose(&self, a: &Matrix<T>) -> MatResult<(Matrix<T>, Matrix<T>, usize)>;
    // 返回 (L, U, swap_count)，部分 pivoting，+LAPACK dgetrf
fn cholesky(&self, a: &Matrix<T>) -> MatResult<Matrix<T>>;
    // 严格 SPD 检查，+LAPACK dpotrf
fn qr_decompose(&self, a: &Matrix<T>) -> (Matrix<T>, Matrix<T>);
    // Modified GS + 重正交化，+LAPACK dgeqrf+dorgqr
fn qr(&self, a: &Matrix<T>) -> (Matrix<T>, Matrix<T>);  // 别名
fn svd(&self, a: &Matrix<T>) -> (Matrix<T>, Matrix<T>, Matrix<T>);
    // One-sided Jacobi，+LAPACK dgesdd（带 rank_tolerance 截断）
fn eigen(&self, a: &Matrix<T>) -> MatResult<(Vector<T>, Matrix<T>)>;
    // 对称: QR + Wilkinson shifts (+LAPACK dsyev)
    // 非对称: via Schur 分解
fn schur(&self, a: &Matrix<T>) -> (Matrix<T>, Matrix<T>);
    // Schur 分解 (Q, T)：Wilkinson 移位 Givens QR + 缩减
    // 复数矩阵: T 为上三角；实数矩阵: T 为准上三角（2×2 块表示复共轭特征值对）
fn polar(&self, a: &Matrix<T>) -> (Matrix<T>, Matrix<T>);    // 极分解 (U, P)
fn hessenberg(&self, a: &Matrix<T>) -> (Matrix<T>, Matrix<T>); // 上 Hessenberg (Q, H)
fn rrqr(&self, a: &Matrix<T>) -> (Matrix<T>, Matrix<T>, Vec<usize>); // rank-revealing QR
fn gsvd(...) -> MatResult<...>;  // 广义 SVD（stub，返回 NotImplemented）
fn gevd(...) -> MatResult<(Vector<T>, Matrix<T>)>; // 广义特征值
```

### SolverOps\<T\> — 求解

```rust
fn solve(&self, a: &Matrix<T>, b: &Vector<T>) -> Vector<T>;
fn solve_spd(&self, a: &Matrix<T>, b: &Vector<T>) -> Vector<T>;
fn solve_sparse(&self, a: &Matrix<T>, b: &Vector<T>) -> Vector<T>;
fn least_squares(&self, a: &Matrix<T>, b: &Vector<T>) -> Vector<T>;   // +LAPACK dgels
fn min_norm_solution(&self, a: &Matrix<T>, b: &Vector<T>) -> Vector<T>;
fn constrained_solve(&self, a: &Matrix<T>, b: &Vector<T>, constraints: &Matrix<T>) -> Vector<T>;
fn lu_solve(&self, a: &Matrix<T>, b: &Vector<T>) -> Vector<T>;        // +LAPACK dgetrs
fn lu_solve_matrix(&self, a: &Matrix<T>, b: &Matrix<T>) -> Matrix<T>;
fn weighted_least_squares(&self, a: &Matrix<T>, b: &Vector<T>, weights: &Vector<T>) -> MatResult<Vector<T>>;
```

### MatrixProps\<T\> — 矩阵性质

```rust
fn determinant(&self, a: &Matrix<T>) -> T;
fn trace(&self, a: &Matrix<T>) -> T;
fn rank(&self, a: &Matrix<T>) -> usize;
fn condition_number(&self, a: &Matrix<T>) -> T;

// 结构检查
fn is_symmetric(&self, a: &Matrix<T>) -> bool;
fn is_positive_definite(&self, a: &Matrix<T>) -> bool;
fn is_orthogonal(&self, a: &Matrix<T>) -> bool;
fn is_unitary(&self, a: &Matrix<T>) -> bool;
fn is_hermitian(&self, a: &Matrix<T>) -> bool;
fn is_normal(&self, a: &Matrix<T>) -> bool;
fn is_diagonal(&self, a: &Matrix<T>) -> bool;
fn is_triangular(&self, a: &Matrix<T>, upper: bool) -> bool;
fn is_sparse(&self, a: &Matrix<T>, threshold: T) -> bool;
fn is_band(&self, a: &Matrix<T>, lower_bandwidth: usize, upper_bandwidth: usize) -> bool;
fn is_toeplitz(&self, a: &Matrix<T>) -> bool;
fn is_hankel(&self, a: &Matrix<T>) -> bool;
fn is_circulant(&self, a: &Matrix<T>) -> bool;

// 范数
fn frobenius_norm(&self, a: &Matrix<T>) -> T;
fn spectral_norm(&self, a: &Matrix<T>) -> T;
fn nuclear_norm(&self, a: &Matrix<T>) -> T;
fn max_norm(&self, a: &Matrix<T>) -> T;
fn spectral_radius(&self, a: &Matrix<T>) -> MatResult<T>;
```

### VectorSpaceOps\<T\> — 向量空间

```rust
fn gram_schmidt(&self, a: &Matrix<T>) -> Matrix<T>;
fn projection(&self, a: &Matrix<T>, b: &Vector<T>) -> Vector<T>;
fn change_basis(&self, a: &Matrix<T>, basis: &Matrix<T>) -> MatResult<Matrix<T>>;
fn orthogonal_complement(&self, a: &Matrix<T>) -> Matrix<T>;
fn pca(&self, a: &Matrix<T>, k: usize) -> MatResult<(Matrix<T>, Vector<T>)>;
fn ica(&self, a: &Matrix<T>, k: usize) -> MatResult<Matrix<T>>;
```

### AdvancedMatrixFuncs\<T\> — 高级函数

```rust
fn matrix_exp(&self, a: &Matrix<T>) -> MatResult<Matrix<T>>;       // Padé 近似
fn matrix_log(&self, a: &Matrix<T>) -> MatResult<Matrix<T>>;
fn matrix_sqrt(&self, a: &Matrix<T>) -> MatResult<Matrix<T>>;      // Newton 迭代
fn matrix_inv_sqrt(&self, a: &Matrix<T>) -> MatResult<Matrix<T>>;
fn matrix_sin(&self, a: &Matrix<T>) -> Matrix<T>;
fn matrix_cos(&self, a: &Matrix<T>) -> Matrix<T>;
fn matrix_sign(&self, a: &Matrix<T>) -> MatResult<Matrix<T>>;
fn matrix_sign_det(&self, a: &Matrix<T>) -> MatResult<(Matrix<T>, T)>;
fn matrix_sector(&self, a: &Matrix<T>, theta: T) -> MatResult<Matrix<T>>;
fn matrix_pth_root(&self, a: &Matrix<T>, p: usize) -> MatResult<Matrix<T>>;
fn matrix_power(&self, a: &Matrix<T>, p: u32) -> MatResult<Matrix<T>>;

// 矩阵方程
fn solve_lyapunov(&self, a: &Matrix<T>, c: &Matrix<T>) -> MatResult<Matrix<T>>;
    // 连续 Lyapunov: A*X + X*A^T = C, Bartels-Stewart + 2×2 Schur 块
fn solve_discrete_lyapunov(&self, a: &Matrix<T>, c: &Matrix<T>) -> MatResult<Matrix<T>>;
    // 离散 Lyapunov: A*X*A^T - X + C = 0
fn solve_sylvester(&self, a: &Matrix<T>, b: &Matrix<T>, c: &Matrix<T>) -> MatResult<Matrix<T>>;
    // Sylvester: A*X + X*B = C, 四种块组合
```

### SparseOps\<T\> — 稀疏矩阵

```rust
fn sparse_mat_mul(&self, a: &SparseMatrix, b: &SparseMatrix) -> Matrix<T>;
fn sparse_solve(&self, a: &SparseMatrix, b: &Vector<T>) -> Vector<T>;
fn sparse_lu(&self, a: &SparseMatrix) -> MatResult<(SparseMatrix, SparseMatrix)>;
fn sparse_qr(&self, a: &SparseMatrix) -> (Matrix<T>, Matrix<T>);
```

### DebugOps\<T\> — 调试与分析

```rust
fn residual_error(&self, a: &Matrix<T>, x: &Vector<T>, b: &Vector<T>) -> T;
fn backward_error(&self, a: &Matrix<T>, x: &Vector<T>, b: &Vector<T>) -> T;
fn condition_warning(&self, a: &Matrix<T>, threshold: T) -> Option<String>;
fn convergence_history(&self, residuals: &[T]) -> ConvergenceInfo;
fn runtime_stats(&self) -> RuntimeStats;
fn verify_decomposition(&self, original: &Matrix<T>, factors: &[&Matrix<T>], decomp_type: DecompositionType) -> T;
fn benchmark_operation<F: FnOnce()>(&self, operation: F, name: &str) -> BenchmarkResult;
fn matrix_profile(&self, a: &Matrix<T>) -> MatrixProfile;
fn error_analysis(&self, computed: &Vector<T>, exact: &Vector<T>) -> ErrorAnalysis;
fn stability_check(&self, a: &Matrix<T>, perturbation_size: T) -> StabilityReport;
```

---

## 求解器系统

### LinearSolver — 智能求解器入口

```rust
use mymat::solvers::LinearSolver;

// 默认配置
let solver = LinearSolver::new();

// 自定义偏好
let solver = LinearSolver::new()
    .with_tolerance(1e-10)
    .set_max_iterations(1000);

// 自动求解
let result = solver.solve(&a, &b)?;

// 指定求解器
let result = solver.solve_with_solver(&a, &b, SolverChoice::Direct(DirectSolverType::LU))?;

// 正则化求解
let result = solver.solve_regularized(&a, &b, lambda)?;
```

### 直接法求解器

实现 `LinearSystemSolver<T>` trait，返回 `Result<SolverResult<T>, SolverError>`：

```rust
use mymat::solvers::direct::*;

let solver = LUDirectSolver::new().with_pivoting(true).with_tolerance(1e-12);
let solver = QRDirectSolver::new().with_pivoting(true);
let solver = SVDDirectSolver::new().with_adaptive_tolerance(true);
let solver = CholeskyDirectSolver::new().with_modified_cholesky(true);
```

### 迭代法求解器

```rust
use mymat::solvers::iterative::*;

let solver = ConjugateGradientSolver::new()
    .with_max_iterations(1000)
    .with_tolerance(1e-10)
    .with_initial_guess(InitialGuessStrategy::Zero);

let solver = GMRESSolver::new()
    .with_max_iterations(100)
    .with_restart(30)
    .with_tolerance(1e-10);

let solver = BiCGStabSolver::new()
    .with_max_iterations(1000)
    .with_tolerance(1e-10);
```

### SolverResult

```rust
pub struct SolverResult<T> {
    pub solution: Vector<T>,
    pub solver_type: SolverType,
    pub diagnostics: SolutionDiagnostics,
    pub performance_metrics: PerformanceMetrics,
}
```

---

## 预条件器

```rust
use mymat::solvers::preconditioners::*;

// Jacobi (对角缩放)
let precond = JacobiPreconditioner::new(&a);

// ILU(0) (不完全 LU, 零填充)
let precond = ILU0Preconditioner::new(&a);

// IC(0) (不完全 Cholesky, 零填充)
let precond = IC0Preconditioner::new(&a);

// 应用: r_precond = M^{-1} * r
let z = precond.apply(&r);
```

---

## 静态矩阵

### SMatrix\<T, R, C\>

栈分配矩阵，编译时固定大小。

```rust
use mymat::{SMatrix, SMatrix2x2, SMatrix4x4, smat_mul, smat_vec_mul};
use mymat::SVector;

// 创建
let a = SMatrix2x2::<f64>::from_array([[1.0, 2.0], [3.0, 4.0]]);
let b = SMatrix::<f64, 3, 2>::zeros();
let eye = SMatrix::<f64, 4, 4>::identity();

// 运算
let c = a.add(&other);
let d = a.sub(&other);
let e = a.scale(2.0);
let at = a.transpose();

// 矩阵乘法
let product = smat_mul(&a, &b);

// 矩阵-向量乘法
let v = SVector::<f64, 2>::from_array([1.0, 0.0]);
let result = smat_vec_mul(&a, &v);

// 方阵特有
let (l, u, perm) = a.lu_decompose().unwrap();
let l = a.cholesky().unwrap();
let det = a.det().unwrap();
let inv = a.inverse().unwrap();

// 转换
let dynamic: mymat::Matrix<f64> = a.into();
let back: SMatrix2x2<f64> = dynamic.try_into().unwrap();
```

**类型别名**: `SMatrix1x1` ~ `SMatrix16x16`, `SVector1` ~ `SVector64`

### SVector\<T, N\>

```rust
let v = SVector::<f64, 3>::from_array([1.0, 2.0, 3.0]);
let d = v.dot(&other);
let n = v.norm();
let normalized = v.normalize();
```

---

## 文件 I/O

### Matrix Market

```rust
use mymat::io::{read_matrix_market, write_matrix_market};

// 读取 .mtx 文件（支持 coordinate 和 array 格式，general 和 symmetric）
let m = read_matrix_market("matrix.mtx").unwrap();

// 写入 .mtx 文件（array 格式）
write_matrix_market(&m, "output.mtx").unwrap();
```

---

## 数值精度控制

```rust
use mymat::utils::numerical_precision::*;

// 获取容差
let tol = general_tolerance();          // 1e-12
let tol = decomposition_tolerance();    // 1e-14
let tol = iterative_tolerance();        // 1e-10
let tol = rank_tolerance();             // 1e-10
let tol = orthogonality_tolerance();    // 1e-10
let tol = positive_def_tolerance();     // 1e-12

// 数值比较
assert!(approx_eq(1.0, 1.0 + 1e-13));
assert!(relative_approx_eq(a, b, 1e-10));
assert!(is_zero(1e-16));

// 全局配置覆盖
set_precision_config(PrecisionConfig { ... });
```

---

## 使用示例

### 基本矩阵运算

```rust
use mymat::*;
use mymat::backends::CpuSingleBackend;

let backend = CpuSingleBackend::new();
let a = backend.from_2d_array(&[
    vec![1.0, 2.0],
    vec![3.0, 4.0],
]);
let b = backend.identity(2);

let c = backend.add(&a, &b);
let d = backend.multiply(&a, &b);
let a_t = backend.transpose(&a);
let det = backend.determinant(&a);
let inv = backend.inverse(&a).unwrap();
```

### 智能求解

```rust
use mymat::*;
use mymat::solvers::LinearSolver;

let backend = CpuSingleBackend::new();
let a = backend.from_2d_array(&[
    vec![4.0, 1.0, 2.0],
    vec![1.0, 3.0, 1.0],
    vec![2.0, 1.0, 5.0],
]);
let b = Vector::from_vec(vec![12.0, 10.0, 19.0]);

let solver = LinearSolver::new();
let result = solver.solve(&a, &b)?;
println!("解: {:?}", result.solution.data);
println!("残差: {}", result.diagnostics.residual_norm);
println!("求解器: {:?}", result.solver_type);
```

### 量子门模拟

```rust
use mymat::{SMatrix2x2, SVector, smat_vec_mul};

// Hadamard 门
let h = SMatrix2x2::from_array([
    [std::f64::consts::FRAC_1_SQRT_2, std::f64::consts::FRAC_1_SQRT_2],
    [std::f64::consts::FRAC_1_SQRT_2, -std::f64::consts::FRAC_1_SQRT_2],
]);
let state = SVector::<f64, 2>::from_array([1.0, 0.0]);
let result = smat_vec_mul(&h, &state);  // H|0⟩ = |+⟩
```

### 矩阵方程

```rust
use mymat::*;

let backend = CpuSingleBackend::new();
// 连续 Lyapunov: A*X + X*A^T = C
let x = backend.solve_lyapunov(&a, &c)?;

// 离散 Lyapunov: A*X*A^T - X + C = 0
let x = backend.solve_discrete_lyapunov(&a, &c)?;

// Sylvester: A*X + X*B = C
let x = backend.solve_sylvester(&a, &b, &c)?;
```

---

## 枚举类型

### NormType

```rust
pub enum NormType {
    L1, L2, LInf, Infinity, Frobenius,
}
```

### MatError

见[错误处理](#错误处理)。

### SolverType / SolverChoice

```rust
pub enum SolverType {
    Direct(DirectSolverType),
    Iterative(IterativeSolverType),
    Specialized(SpecializedSolverType),
}
```

### ConvergenceStatus

```rust
pub enum ConvergenceStatus {
    Converged, SlowConvergence, Stagnated, Failed, NotApplicable,
}
```

---

**API 版本**: 0.3.3  
**完整公开接口列表**: 见 `docs/公开API接口.md`
