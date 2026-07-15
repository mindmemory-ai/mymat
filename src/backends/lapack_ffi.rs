//! Raw FFI bindings to LAPACK (Linear Algebra PACKage).
//!
//! These declarations follow the Fortran calling convention (lowercase + trailing `_`),
//! compatible with:
//! - macOS Accelerate framework (includes full LAPACK)
//! - OpenBLAS (includes LAPACK)
//! - Intel MKL
//! - Reference LAPACK
//!
//! All symbols use Fortran linkage with pass-by-reference for all arguments.

#![allow(non_camel_case_types)]
#![allow(non_upper_case_globals)]

use std::ffi::c_char;

extern "C" {
    // ── Cholesky factorization ──
    // A = L * L^T  (uplo='L')  or  A = U^T * U  (uplo='U')

    /// Double-precision Cholesky: dpotrf(uplo, n, A, lda, info)
    pub fn dpotrf_(
        uplo: *const c_char,
        n: *const i32,
        a: *mut f64,
        lda: *const i32,
        info: *mut i32,
    );

    /// Single-precision Cholesky: spotrf(uplo, n, A, lda, info)
    pub fn spotrf_(
        uplo: *const c_char,
        n: *const i32,
        a: *mut f32,
        lda: *const i32,
        info: *mut i32,
    );

    // ── SVD (divide-and-conquer) ──

    /// Double-precision SVD: dgesdd(jobz, m, n, A, lda, S, U, ldu, VT, ldvt, work, lwork, iwork, info)
    pub fn dgesdd_(
        jobz: *const c_char,
        m: *const i32,
        n: *const i32,
        a: *mut f64,
        lda: *const i32,
        s: *mut f64,
        u: *mut f64,
        ldu: *const i32,
        vt: *mut f64,
        ldvt: *const i32,
        work: *mut f64,
        lwork: *const i32,
        iwork: *mut i32,
        info: *mut i32,
    );

    /// Single-precision SVD: sgesdd(jobz, m, n, A, lda, S, U, ldu, VT, ldvt, work, lwork, iwork, info)
    pub fn sgesdd_(
        jobz: *const c_char,
        m: *const i32,
        n: *const i32,
        a: *mut f32,
        lda: *const i32,
        s: *mut f32,
        u: *mut f32,
        ldu: *const i32,
        vt: *mut f32,
        ldvt: *const i32,
        work: *mut f32,
        lwork: *const i32,
        iwork: *mut i32,
        info: *mut i32,
    );

    // ── QR factorization ──

    /// Double-precision QR: dgeqrf(m, n, A, lda, tau, work, lwork, info)
    pub fn dgeqrf_(
        m: *const i32,
        n: *const i32,
        a: *mut f64,
        lda: *const i32,
        tau: *mut f64,
        work: *mut f64,
        lwork: *const i32,
        info: *mut i32,
    );

    /// Single-precision QR: sgeqrf(m, n, A, lda, tau, work, lwork, info)
    pub fn sgeqrf_(
        m: *const i32,
        n: *const i32,
        a: *mut f32,
        lda: *const i32,
        tau: *mut f32,
        work: *mut f32,
        lwork: *const i32,
        info: *mut i32,
    );

    /// Generate explicit Q from QR factorization (double): dorgqr(m, n, k, A, lda, tau, work, lwork, info)
    pub fn dorgqr_(
        m: *const i32,
        n: *const i32,
        k: *const i32,
        a: *mut f64,
        lda: *const i32,
        tau: *const f64,
        work: *mut f64,
        lwork: *const i32,
        info: *mut i32,
    );

    /// Generate explicit Q from QR factorization (single): sorgqr(m, n, k, A, lda, tau, work, lwork, info)
    pub fn sorgqr_(
        m: *const i32,
        n: *const i32,
        k: *const i32,
        a: *mut f32,
        lda: *const i32,
        tau: *const f32,
        work: *mut f32,
        lwork: *const i32,
        info: *mut i32,
    );

    // ── LU factorization ──

    /// Double-precision LU with partial pivoting: dgetrf(m, n, A, lda, ipiv, info)
    pub fn dgetrf_(
        m: *const i32,
        n: *const i32,
        a: *mut f64,
        lda: *const i32,
        ipiv: *mut i32,
        info: *mut i32,
    );

    /// Single-precision LU: sgetrf(m, n, A, lda, ipiv, info)
    pub fn sgetrf_(
        m: *const i32,
        n: *const i32,
        a: *mut f32,
        lda: *const i32,
        ipiv: *mut i32,
        info: *mut i32,
    );

    // ── Solve using LU factors ──

    /// Double-precision solve using LU: dgetrs(trans, n, nrhs, A, lda, ipiv, B, ldb, info)
    pub fn dgetrs_(
        trans: *const c_char,
        n: *const i32,
        nrhs: *const i32,
        a: *const f64,
        lda: *const i32,
        ipiv: *const i32,
        b: *mut f64,
        ldb: *const i32,
        info: *mut i32,
    );

    /// Single-precision solve using LU: sgetrs(trans, n, nrhs, A, lda, ipiv, B, ldb, info)
    pub fn sgetrs_(
        trans: *const c_char,
        n: *const i32,
        nrhs: *const i32,
        a: *const f32,
        lda: *const i32,
        ipiv: *const i32,
        b: *mut f32,
        ldb: *const i32,
        info: *mut i32,
    );

    // ── Symmetric eigenvalue decomposition ──

    /// Double-precision symmetric eigenvalue: dsyev(jobz, uplo, n, A, lda, w, work, lwork, info)
    pub fn dsyev_(
        jobz: *const c_char,
        uplo: *const c_char,
        n: *const i32,
        a: *mut f64,
        lda: *const i32,
        w: *mut f64,
        work: *mut f64,
        lwork: *const i32,
        info: *mut i32,
    );

    /// Single-precision symmetric eigenvalue: ssyev(jobz, uplo, n, A, lda, w, work, lwork, info)
    pub fn ssyev_(
        jobz: *const c_char,
        uplo: *const c_char,
        n: *const i32,
        a: *mut f32,
        lda: *const i32,
        w: *mut f32,
        work: *mut f32,
        lwork: *const i32,
        info: *mut i32,
    );

    // ── Matrix inverse from LU factors ──

    /// Double-precision inverse from LU: dgetri(n, A, lda, ipiv, work, lwork, info)
    pub fn dgetri_(
        n: *const i32,
        a: *mut f64,
        lda: *const i32,
        ipiv: *const i32,
        work: *mut f64,
        lwork: *const i32,
        info: *mut i32,
    );

    /// Single-precision inverse from LU: sgetri(n, A, lda, ipiv, work, lwork, info)
    pub fn sgetri_(
        n: *const i32,
        a: *mut f32,
        lda: *const i32,
        ipiv: *const i32,
        work: *mut f32,
        lwork: *const i32,
        info: *mut i32,
    );

    // ── Least squares via QR/LQ ──

    /// Double-precision least squares: dgels(trans, m, n, nrhs, A, lda, B, ldb, work, lwork, info)
    pub fn dgels_(
        trans: *const c_char,
        m: *const i32,
        n: *const i32,
        nrhs: *const i32,
        a: *mut f64,
        lda: *const i32,
        b: *mut f64,
        ldb: *const i32,
        work: *mut f64,
        lwork: *const i32,
        info: *mut i32,
    );

    /// Single-precision least squares: sgels(trans, m, n, nrhs, A, lda, B, ldb, work, lwork, info)
    pub fn sgels_(
        trans: *const c_char,
        m: *const i32,
        n: *const i32,
        nrhs: *const i32,
        a: *mut f32,
        lda: *const i32,
        b: *mut f32,
        ldb: *const i32,
        work: *mut f32,
        lwork: *const i32,
        info: *mut i32,
    );
}
