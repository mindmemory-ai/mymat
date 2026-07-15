//! Raw FFI bindings to the CBLAS (C Bindings to BLAS) API.
//!
//! These declarations are compatible with:
//! - macOS Accelerate framework
//! - OpenBLAS (Linux, Windows)
//! - Intel MKL
//! - Reference CBLAS
//!
//! All symbols follow the standard CBLAS convention. The actual linking
//! is handled by `build.rs` via platform-specific directives.

#![allow(non_camel_case_types)]
#![allow(non_upper_case_globals)]

use std::ffi::c_int;

// ── CBLAS enum constants ──

pub const CblasRowMajor: c_int = 101;
pub const CblasColMajor: c_int = 102;

pub const CblasNoTrans: c_int = 111;
pub const CblasTrans: c_int = 112;
pub const CblasConjTrans: c_int = 113;

pub const CblasUpper: c_int = 121;
pub const CblasLower: c_int = 122;

pub const CblasNonUnit: c_int = 131;
pub const CblasUnit: c_int = 132;

pub const CblasLeft: c_int = 141;
pub const CblasRight: c_int = 142;

// ── CBLAS function declarations ──

extern "C" {
    /// Double-precision matrix-matrix multiply: C := α·op(A)·op(B) + β·C
    pub fn cblas_dgemm(
        order: c_int,
        trans_a: c_int,
        trans_b: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: f64,
        a: *const f64,
        lda: c_int,
        b: *const f64,
        ldb: c_int,
        beta: f64,
        c: *mut f64,
        ldc: c_int,
    );

    /// Single-precision matrix-matrix multiply: C := α·op(A)·op(B) + β·C
    pub fn cblas_sgemm(
        order: c_int,
        trans_a: c_int,
        trans_b: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: f32,
        a: *const f32,
        lda: c_int,
        b: *const f32,
        ldb: c_int,
        beta: f32,
        c: *mut f32,
        ldc: c_int,
    );

    /// Double-precision matrix-vector multiply: y := α·op(A)·x + β·y
    pub fn cblas_dgemv(
        order: c_int,
        trans_a: c_int,
        m: c_int,
        n: c_int,
        alpha: f64,
        a: *const f64,
        lda: c_int,
        x: *const f64,
        incx: c_int,
        beta: f64,
        y: *mut f64,
        incy: c_int,
    );

    /// Single-precision matrix-vector multiply: y := α·op(A)·x + β·y
    pub fn cblas_sgemv(
        order: c_int,
        trans_a: c_int,
        m: c_int,
        n: c_int,
        alpha: f32,
        a: *const f32,
        lda: c_int,
        x: *const f32,
        incx: c_int,
        beta: f32,
        y: *mut f32,
        incy: c_int,
    );
}
