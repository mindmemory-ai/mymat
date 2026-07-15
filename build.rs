//! Build script for mymat.
//!
//! Detects and configures platform-specific BLAS libraries:
//! - macOS: Accelerate framework (system built-in, always available)
//! - Linux: OpenBLAS (requires `libopenblas-dev` or equivalent)
//! - Windows: OpenBLAS (requires vcpkg or pre-built DLL)

fn main() {
    // Check for system-blas feature via env var (crate features not available via cfg! in build.rs)
    let feature_system_blas = std::env::var("CARGO_FEATURE_SYSTEM_BLAS").is_ok();
    if !feature_system_blas {
        return;
    }

    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();

    match target_os.as_str() {
        "macos" => {
            // Accelerate framework provides CBLAS/LAPACK, always present on macOS
            println!("cargo:rustc-link-lib=framework=Accelerate");
            println!("cargo:rustc-cfg=has_accelerate");
        }
        "linux" => {
            // OpenBLAS is the standard choice on Linux
            // Link dynamically — user must have libopenblas installed
            println!("cargo:rustc-link-lib=dylib=openblas");
            println!("cargo:rustc-cfg=has_openblas");
        }
        "windows" => {
            // On Windows, try OpenBLAS via vcpkg or pre-installed
            println!("cargo:rustc-link-lib=dylib=openblas");
            println!("cargo:rustc-cfg=has_openblas");
        }
        other => {
            println!(
                "cargo:warning=system-blas: unsupported target_os '{}'",
                other
            );
        }
    }
}
