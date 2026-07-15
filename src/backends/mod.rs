//! Backend implementations for MyMat linear algebra library
//!
//! This module contains different backend implementations optimized for
//! various compute environments and performance characteristics.

pub mod cblas_ffi;
pub mod cpu_multi;
pub mod cpu_single;
pub mod lapack_ffi;

// Re-export backends for convenient access
pub use cpu_multi::CpuMultiBackend;
pub use cpu_single::CpuSingleBackend;
