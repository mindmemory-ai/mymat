/// Utility modules for MyMat linear algebra library
pub mod numerical_precision;

// Re-export commonly used precision functions for convenience
pub use numerical_precision::{
    approx_eq,
    decomposition_eq,
    // Tolerance getters
    decomposition_tolerance,
    get_precision_config,
    is_decomposition_zero,
    is_iterative_zero,
    is_machine_zero,
    is_orthogonal_zero,
    is_property_zero,
    is_rank_zero,
    is_sparse_zero,
    is_zero,
    iterative_eq,
    iterative_tolerance,
    machine_eq,
    orthogonality_tolerance,
    positive_def_tolerance,
    property_eq,
    property_tolerance,
    rank_tolerance,
    relative_approx_eq,
    relative_eq,
    set_precision_config,
    sparse_tolerance,
    PrecisionConfig,
};
