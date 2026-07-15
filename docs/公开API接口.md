# MyMat Public API Reference

**版本**: 0.3.3  
**最后更新**: 2026-06-18

本文档列出 MyMat 线性代数库的所有公开接口。

---

## 目录

- [crate (根模块)](#crate)
- [crate::scalar](#crate-scalar)
- [crate::error](#crate-error)
- [crate::io](#crate-io)
- [crate::smatrix](#crate-smatrix)
- [crate::svector](#crate-svector)
- [crate::backends](#crate-backends)
- [crate::backends::cblas_ffi](#crate-backends-cblas_ffi)
- [crate::backends::lapack_ffi](#crate-backends-lapack_ffi)
- [crate::backends::cpu_single](#crate-backends-cpu_single)
- [crate::backends::cpu_multi](#crate-backends-cpu_multi)
- [crate::solvers](#crate-solvers)
- [crate::solvers::interfaces](#crate-solvers-interfaces)
- [crate::solvers::analysis](#crate-solvers-analysis)
- [crate::solvers::router](#crate-solvers-router)
- [crate::solvers::regularization](#crate-solvers-regularization)
- [crate::solvers::preconditioners](#crate-solvers-preconditioners)
- [crate::solvers::direct](#crate-solvers-direct)
- [crate::solvers::iterative](#crate-solvers-iterative)
- [crate::utils](#crate-utils)
- [crate::utils::numerical_precision](#crate-utils-numerical_precision)

---

## `crate`

### 结构体 (Structures)

- `Matrix<T: Scalar = f64>` — 动态矩阵，row-major，`Vec<T>` 存储
- `Vector<T: Scalar = f64>` — 动态向量，`Vec<T>` 存储
- `MatrixView<'a, T: Scalar = f64>` — 不可变零拷贝矩阵视图

### 类型别名 (Type Aliases)

- `ComplexMatrix` = `Matrix<Complex64>`
- `ComplexVector` = `Vector<Complex64>`

### 枚举 (Enumerations)

- `NormType` — `Frobenius`, `L1`, `L2`, `Infinity`, `LInf`
- `PrecisionType` — `Single`, `Double`, `Extended`

### Traits

- `DataOps<T>` — 矩阵/向量构造和操作
- `BasicOps<T>` — 基本数学运算、Kronecker/Hadamard 积、共轭转置
- `DecompositionOps<T>` — 矩阵分解
- `SolverOps<T>` — 线性系统求解
- `MatrixProps<T>` — 矩阵性质分析
- `VectorSpaceOps<T>` — 向量空间操作
- `AdvancedMatrixFuncs<T>` — 高级矩阵函数和方程求解
- `SparseOps<T>` — 稀疏矩阵操作
- `DebugOps<T>` — 调试和性能分析

### Matrix 方法

- `new(rows, cols) -> Matrix<T>`
- `from_raw_parts(rows, cols, Vec<T>) -> Matrix<T>`
- `get(&self, row, col) -> T`
- `set(&mut self, row, col, T)`
- `view(&self) -> MatrixView<'_, T>`
- `as_slice(&self) -> &[T]`
- `as_mut_slice(&mut self) -> &mut [T]`
- `as_ptr(&self) -> *const T`
- `as_mut_ptr(&mut self) -> *mut T`
- `len(&self) -> usize`
- `is_empty(&self) -> bool`
- `mapv<F: Fn(T) -> T>(&self, f) -> Matrix<T>` — 逐元素函数映射
- `fill_with(&mut self, T)` — 填充所有元素
- `conj(&self) -> Matrix<T>` — 逐元素共轭

### Vector 方法

- `new(len) -> Vector<T>`
- `from_vec(Vec<T>) -> Vector<T>`
- `from_raw_parts(len, Vec<T>) -> Vector<T>`
- `get(&self, index) -> T`
- `set(&mut self, index, T)`
- `len(&self) -> usize`
- `is_empty(&self) -> bool`
- `iter(&self) -> Iter<'_, T>`
- `iter_mut(&mut self) -> IterMut<'_, T>`
- `as_slice(&self) -> &[T]`
- `as_mut_slice(&mut self) -> &mut [T]`
- `as_ptr(&self) -> *const T`
- `as_mut_ptr(&mut self) -> *mut T`
- `mapv<F: Fn(T) -> T>(&self, f) -> Vector<T>` — 逐元素函数映射
- `fill_with(&mut self, T)` — 填充所有元素
- `conj(&self) -> Vector<T>` — 逐元素共轭

### MatrixView 方法

- `new(rows, cols, &[T]) -> MatrixView<'_, T>`
- `get(&self, row, col) -> T`
- `row(&self, r) -> &[T]`
- `as_slice(&self) -> &[T]`
- `to_owned(&self) -> Matrix<T>`

### Re-exports

- `Scalar` (from `scalar`)
- `Complex64` (from `scalar`)
- `MatError`, `MatResult` (from `error`)
- `CpuSingleBackend`, `CpuMultiBackend` (from `backends`)
- `SparseMatrix` (from `backends::cpu_single`)
- `BenchmarkResult`, `ConvergenceInfo`, `DecompositionType`, `ErrorAnalysis`, `MatrixProfile`, `RuntimeStats`, `StabilityReport` (from `backends::cpu_single::debug_ops`)
- `SMatrix`, `SMatrix1x1` ~ `SMatrix16x16`, `SVector1` ~ `SVector64`, `smat_mul`, `smat_vec_mul` (from `smatrix`)
- `SVector` (from `svector`)

---

## `crate::scalar`

### Traits

- `Scalar` — 标量类型抽象（`zero`, `one`, `from_f64`, `to_f64`, `abs`, `sqrt`, `conj`, `is_finite`, `epsilon`, `max`, `min`）

### 结构体

- `Complex64` — `num_complex::Complex<f64>` 的 newtype wrapper，实现 `PartialOrd`（基于 norm）

---

## `crate::error`

### 枚举

- `MatError` — 统一错误类型
  - `SingularMatrix { details }`
  - `NotSquare { rows, cols }`
  - `DimensionMismatch { expected, got }`
  - `NotPositiveDefinite { details }`
  - `NotSymmetric { details }`
  - `ConvergenceFailure { iterations, residual }`
  - `NumericalBreakdown { location }`
  - `InvalidParameter { param, reason }`
  - `NotImplemented { feature }`

### 类型别名

- `MatResult<T>` = `Result<T, MatError>`

---

## `crate::io`

### 函数

- `read_matrix_market(path: &str) -> MatResult<Matrix<f64>>` — 读取 Matrix Market 文件（coordinate/array，general/symmetric）
- `write_matrix_market(a: &Matrix<f64>, path: &str) -> MatResult<()>` — 写入 Matrix Market 文件

---

## `crate::smatrix`

### 结构体

- `SMatrix<T: Scalar, const R: usize, const C: usize>` — 栈分配静态矩阵

### SMatrix 方法（通用）

- `zeros() -> Self`
- `identity() -> Self`（方阵）
- `from_array([[T; C]; R]) -> Self`
- `rows() -> usize`
- `cols() -> usize`
- `get(row, col) -> T`
- `set(row, col, T)`
- `as_slice() -> &[T]`
- `as_mut_slice() -> &mut [T]`
- `add(&self, &Self) -> Self`
- `sub(&self, &Self) -> Self`
- `scale(&self, T) -> Self`
- `transpose(&self) -> SMatrix<T, C, R>`

### SMatrix 方法（方阵 R=C=N）

- `lu_decompose(&self) -> MatResult<(SMatrix<T,N,N>, SMatrix<T,N,N>, [usize; N])>`
- `cholesky(&self) -> MatResult<SMatrix<T,N,N>>`
- `det(&self) -> MatResult<T>`
- `inverse(&self) -> MatResult<SMatrix<T,N,N>>`

### 函数

- `smat_mul<T, R, K, C>(a: &SMatrix<T,R,K>, b: &SMatrix<T,K,C>) -> SMatrix<T,R,C>`
- `smat_vec_mul<T, R, C>(a: &SMatrix<T,R,C>, v: &SVector<T,C>) -> SVector<T,R>`

### 类型别名

- `SMatrix1x1<T=f64>` ~ `SMatrix16x16<T=f64>`
- `SVector1<T=f64>`, `SVector2`, `SVector4`, `SVector8`, `SVector16`, `SVector32`, `SVector64`

### Trait 实现

- `Into<Matrix<T>>` for `SMatrix<T, R, C>`
- `TryFrom<Matrix<T>>` for `SMatrix<T, R, C>`

---

## `crate::svector`

### 结构体

- `SVector<T: Scalar, const N: usize>` — 栈分配静态向量

### SVector 方法

- `zeros() -> Self`
- `from_array([T; N]) -> Self`
- `get(index) -> T`
- `set(index, T)`
- `dot(&self, &Self) -> T`
- `norm(&self) -> T`
- `normalize(&self) -> Self`

### Trait 实现

- `From<SVector<T, N>>` for `Vector<T>`
- `TryFrom<Vector<T>>` for `SVector<T, N>`

---

## `crate::backends`

### Re-exports

- `CpuSingleBackend` (from `cpu_single`)
- `CpuMultiBackend` (from `cpu_multi`)

### 子模块

- `cblas_ffi` — CBLAS FFI 声明
- `lapack_ffi` — LAPACK FFI 声明
- `cpu_single` — 单线程 CPU 后端
- `cpu_multi` — 多线程 CPU 后端

---

## `crate::backends::cblas_ffi`

### FFI 函数 (`#[cfg(feature = "system-blas")]`)

- `cblas_dgemm` — 双精度矩阵乘法
- `cblas_sgemm` — 单精度矩阵乘法
- `cblas_dgemv` — 双精度矩阵-向量乘法
- `cblas_sgemv` — 单精度矩阵-向量乘法

### 常量

- `CblasRowMajor`, `CblasColMajor`
- `CblasNoTrans`, `CblasTrans`, `CblasConjTrans`

---

## `crate::backends::lapack_ffi`

### FFI 函数 (`#[cfg(feature = "system-blas")]`)

- `dpotrf_` / `spotrf_` — Cholesky 分解
- `dgesdd_` / `sgesdd_` — SVD (divide-and-conquer)
- `dgeqrf_` / `sgeqrf_` — QR 分解
- `dorgqr_` / `sorgqr_` — QR 的 Q 矩阵生成
- `dgetrf_` / `sgetrf_` — LU 分解
- `dgetrs_` / `sgetrs_` — LU 求解
- `dsyev_` / `ssyev_` — 对称特征值
- `dgetri_` / `sgetri_` — 矩阵求逆
- `dgels_` / `sgels_` — 最小二乘

---

## `crate::backends::cpu_single`

### 结构体

- `CpuSingleBackend` — 单线程 CPU 后端，实现全部 9 个 trait

### 实现结构体 (delegation targets)

- `DataOpsImpl`
- `BasicOpsImpl`
- `DecompositionOpsImpl`
- `SolverOpsImpl`
- `MatrixPropsImpl`
- `DebugOpsImpl`
- `VectorSpaceOpsImpl`
- `AdvancedMatrixFuncsImpl`
- `SparseOpsImpl`

### Debug 类型

- `BenchmarkResult`
- `ConvergenceInfo`
- `ErrorAnalysis`
- `MatrixProfile`
- `RuntimeStats`
- `StabilityReport`
- `DecompositionType` (enum)

### 稀疏矩阵

- `SparseMatrix` — CSR 格式（`values`, `col_indices`, `row_ptr`）
  - `from_dense(&Matrix<f64>, threshold) -> SparseMatrix`
  - `to_dense(&self) -> Matrix<f64>`
  - `sparsity(&self) -> f64`
- `SparseMatrixCSC` — CSC 格式（`values`, `row_indices`, `col_ptr`）
  - `from_dense(&Matrix<f64>, threshold) -> SparseMatrixCSC`
  - `to_dense(&self, rows, cols) -> Matrix<f64>`

### 函数

- `sparse_cholesky(a: &SparseMatrixCSC) -> MatResult<SparseMatrixCSC>`

---

## `crate::backends::cpu_multi`

### 结构体

- `CpuMultiBackend` — 多线程 CPU 后端 (rayon)

### 函数

- `new(num_threads: usize) -> CpuMultiBackend` — 0 表示使用所有核心

---

## `crate::solvers`

### 结构体

- `LinearSolver` — 智能线性求解器入口
- `LegacySolverResult` — 旧版兼容结果
- `ConvergenceInfo` — 收敛信息
- `PerformanceInfo` — 性能信息

### LinearSolver 方法

- `new() -> LinearSolver`
- `with_preferences(|SolverPreferences|) -> LinearSolver`
- `with_tolerance(f64) -> LinearSolver`
- `set_max_iterations(usize) -> LinearSolver`
- `prefer_accuracy(bool) -> LinearSolver`
- `solve(&self, &Matrix, &Vector) -> Result<SolverResult, SolverError>`
- `solve_with_solver(&self, &Matrix, &Vector, SolverChoice) -> Result<SolverResult, SolverError>`
- `solve_regularized(&self, &Matrix, &Vector, f64) -> Result<SolverResult, SolverError>`
- `solve_legacy(&self, &Matrix, &Vector) -> LegacySolverResult`
- `analyze_matrix(&self, &Matrix) -> MatrixAnalysis`
- `recommend_solver(&self, &Matrix) -> SolverRecommendation`
- `get_compatible_solvers(&self, &Matrix) -> Vec<SolverChoice>`

### 类型别名

- `SolverResult` = `interfaces::SolverResult`

### Re-exports

- `MatrixAnalyzer` (from `analysis`)
- `SolverRouter` (from `router`)
- `RegularizationFramework` (from `regularization`)
- `interfaces::*`
- `JacobiPreconditioner`, `ILU0Preconditioner`, `IC0Preconditioner`, `SORPreconditioner`, `Preconditioner` (from `preconditioners`)

---

## `crate::solvers::interfaces`

### Traits

- `LinearSystemSolver<T>` — 线性系统求解器接口 (`solve`, `solver_info`)
- `MatrixAnalyzer` — 矩阵分析器接口 (`analyze`)
- `SelectionStrategy` — 求解器选择策略接口

### 结构体

- `SolverResult` — 求解结果（`solution`, `solver_type`, `diagnostics`, `performance_metrics`）
- `SolutionDiagnostics` — 诊断信息
- `PerformanceMetrics` — 性能指标
- `SolverInfo` — 求解器描述信息
- `SolverPreferences` — 用户偏好配置
- `SolverRecommendation` — 求解器推荐
- `MatrixAnalysis` — 矩阵分析结果
- `BasicMatrixProperties` — 基本矩阵性质
- `BasicMatrixInfo` — 基本矩阵信息
- `StructuralProperties` — 结构性质
- `NumericalProperties` — 数值性质
- `ConditionInfo` — 条件数信息
- `ComplexityEstimate` — 复杂度估计
- `MemoryRequirement` — 内存需求
- `PerformanceEstimate` — 性能估计

### 枚举

- `SolverType` — `Direct`, `Iterative`, `Specialized`
- `DirectSolverType` — `LU`, `QR`, `SVD`, `Cholesky`
- `IterativeSolverType` — `ConjugateGradient`, `GMRES`, `BiCGSTAB`
- `SpecializedSolverType` — 特殊求解器类型
- `ConvergenceStatus` — `Converged`, `SlowConvergence`, `Stagnated`, `Failed`, `NotApplicable`
- `SolverChoice` — 求解器选择
- `SolverError` — 求解器错误
- `AnalysisError` — 分析错误
- `NormType` — 范数类型
- `MatrixStructure` — 矩阵结构类型
- `IllConditioningSeverity` — 病态严重程度
- `StabilityLevel` — 稳定性级别
- `StabilityRating` — 稳定性评级
- `StabilityWarning` — 稳定性警告
- `ComplexityType` — 复杂度类型
- `Priority` — 优先级

---

## `crate::solvers::analysis`

### 结构体

- `MatrixAnalyzer`

### MatrixAnalyzer 方法

- `new() -> MatrixAnalyzer`
- `with_cache(bool) -> MatrixAnalyzer`
- `analyze(&self, &Matrix) -> MatrixAnalysis`

---

## `crate::solvers::router`

### 结构体

- `SolverRouter` — 智能求解器路由
- `DefaultSelectionStrategy` — 默认选择策略

### SolverRouter 方法

- `new() -> SolverRouter`
- `with_preferences(SolverPreferences) -> SolverRouter`
- `with_selection_strategy(Box<dyn SelectionStrategy>) -> SolverRouter`
- `solve(&self, &Matrix, &Vector) -> Result<SolverResult, SolverError>`
- `recommend_solver(&self, &MatrixAnalysis) -> SolverRecommendation`
- `get_compatible_solvers(&self, &MatrixAnalysis) -> Vec<SolverChoice>`

---

## `crate::solvers::regularization`

### 结构体

- `RegularizationFramework`

### 枚举

- `RegularizationMethod` — `Tikhonov`, `TruncatedSVD`
- `ParameterSelectionStrategy` — 参数选择策略

### RegularizationFramework 方法

- `new() -> RegularizationFramework`
- `with_method(RegularizationMethod) -> RegularizationFramework`
- `with_parameter_strategy(ParameterSelectionStrategy) -> RegularizationFramework`

---

## `crate::solvers::preconditioners`

### Traits

- `Preconditioner<T: Scalar>` — 预条件器接口（`apply(&self, &Vector<T>) -> Vector<T>`）

### 结构体

- `JacobiPreconditioner` — 对角缩放预条件器
- `ILU0Preconditioner` — 不完全 LU 预条件器（零填充）
- `IC0Preconditioner` — 不完全 Cholesky 预条件器（零填充）
- `SORPreconditioner` — SOR 预条件器

### 构造函数

- `JacobiPreconditioner::new(a: &Matrix) -> Self`
- `ILU0Preconditioner::new(a: &Matrix) -> Self`
- `IC0Preconditioner::new(a: &Matrix) -> Self`
- `SORPreconditioner::new(a: &Matrix, omega: f64) -> Self`

---

## `crate::solvers::direct`

### Re-exports

- `LUDirectSolver<T>` — LU 分解求解器
- `QRDirectSolver<T>` — QR 分解求解器
- `SVDDirectSolver<T>` — SVD 求解器
- `CholeskyDirectSolver<T>` — Cholesky 求解器

### LUDirectSolver 方法

- `new() -> Self`
- `with_pivoting(bool) -> Self`
- `with_tolerance(f64) -> Self`

### QRDirectSolver 方法

- `new() -> Self`
- `with_pivoting(bool) -> Self`
- `with_tolerance(f64) -> Self`

### SVDDirectSolver 方法

- `new() -> Self`
- `with_tolerance(f64) -> Self`
- `with_adaptive_tolerance(bool) -> Self`

### CholeskyDirectSolver 方法

- `new() -> Self`
- `with_modified_cholesky(bool) -> Self`
- `with_tolerance(f64) -> Self`

---

## `crate::solvers::iterative`

### Re-exports

- `ConjugateGradientSolver<T>` — 共轭梯度法
- `GMRESSolver<T>` — GMRES
- `BiCGStabSolver<T>` — BiCGSTAB

### ConjugateGradientSolver 方法

- `new() -> Self`
- `with_max_iterations(usize) -> Self`
- `with_tolerance(f64) -> Self`
- `with_initial_guess(InitialGuessStrategy) -> Self`

### GMRESSolver 方法

- `new() -> Self`
- `with_max_iterations(usize) -> Self`
- `with_tolerance(f64) -> Self`
- `with_restart(usize) -> Self`
- `with_initial_guess(InitialGuessStrategy) -> Self`

### BiCGStabSolver 方法

- `new() -> Self`
- `with_max_iterations(usize) -> Self`
- `with_tolerance(f64) -> Self`
- `with_initial_guess(InitialGuessStrategy) -> Self`

### 枚举

- `InitialGuessStrategy` — 初始猜测策略（每个求解器各自定义）

---

## `crate::utils`

### Re-exports

- `PrecisionConfig` (from `numerical_precision`)
- 所有容差函数和比较函数 (from `numerical_precision`)

---

## `crate::utils::numerical_precision`

### 结构体

- `PrecisionConfig` — 全局精度配置

### 容差函数

- `general_tolerance() -> f64` — 1e-12
- `machine_epsilon() -> f64` — 1e-15
- `decomposition_tolerance() -> f64` — 1e-14
- `iterative_tolerance() -> f64` — 1e-10
- `rank_tolerance() -> f64` — 1e-10
- `orthogonality_tolerance() -> f64` — 1e-10
- `positive_def_tolerance() -> f64` — 1e-12
- `sparse_tolerance() -> f64` — 1e-8
- `cg_tolerance() -> f64`
- `svd_truncation_tolerance() -> f64`
- `adaptive_svd_tolerance(cond: f64) -> f64`

### 比较函数

- `approx_eq(a: f64, b: f64) -> bool`
- `approx_eq_with_tol(a, b, tol) -> bool`
- `relative_approx_eq(a, b, rel_tol) -> bool`
- `relative_eq(a, b) -> bool`
- `decomposition_eq(a, b) -> bool`
- `iterative_eq(a, b) -> bool`
- `machine_eq(a, b) -> bool`
- `property_eq(a, b) -> bool`
- `is_zero(x) -> bool`
- `is_zero_with_tol(x, tol) -> bool`
- `is_machine_zero(x) -> bool`
- `is_decomposition_zero(x) -> bool`
- `is_iterative_zero(x) -> bool`
- `is_orthogonal_zero(x) -> bool`
- `is_property_zero(x) -> bool`
- `is_rank_zero(x) -> bool`
- `is_sparse_zero(x) -> bool`

### 配置函数

- `set_precision_config(PrecisionConfig)`
- `get_precision_config() -> &PrecisionConfig`

### 条件数相关

- `well_conditioned_threshold() -> f64`
- `moderate_condition_threshold() -> f64`
- `extreme_condition_threshold() -> f64`
- `is_near_singular_numpy_style(cond) -> bool`
- `numpy_rcond_threshold(n) -> f64`
- `numpy_effective_rank(sigma, threshold) -> usize`

### 正则化相关

- `minimal_regularization() -> f64`
- `minimum_regularization() -> f64`
- `moderate_regularization_factor() -> f64`
- `aggressive_regularization_factor() -> f64`
- `numpy_style_regularization_param(cond) -> f64`
- `rank_deficient_tolerance() -> f64`
- `critical_convergence_tolerance() -> f64`
- `iterative_refinement_tolerance() -> f64`
- `property_tolerance() -> f64`

---

## 统计

- **模块总数**: ~35
- **Traits**: 12 (`Scalar`, `DataOps`, `BasicOps`, `DecompositionOps`, `SolverOps`, `MatrixProps`, `VectorSpaceOps`, `AdvancedMatrixFuncs`, `SparseOps`, `DebugOps`, `LinearSystemSolver`, `Preconditioner`, `MatrixAnalyzer`, `SelectionStrategy`)
- **结构体**: ~65
- **枚举**: ~25
- **测试**: 339 passed, 0 failed, 2 ignored

---

*基于 mymat v0.3.3 代码库手动更新*
