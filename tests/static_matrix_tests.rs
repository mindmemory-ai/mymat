//! Tests for static (stack-allocated) matrix and vector types.
//! Includes quantum gate simulation examples.

use mymat::smatrix::{smat_mul, smat_vec_mul, SMatrix, SMatrix2x2, SMatrix4x4};
use mymat::SVector;

#[test]
fn test_quantum_hadamard_gate() {
    // H = 1/√2 * [[1, 1], [1, -1]]
    let sqrt2_inv = 0.7071067811865475;
    let h = SMatrix2x2::<f64>::from_array([[sqrt2_inv, sqrt2_inv], [sqrt2_inv, -sqrt2_inv]]);
    // |0⟩ state
    let state0 = SVector::<f64, 2>::from_array([1.0, 0.0]);
    let result = smat_vec_mul(&h, &state0);
    // H|0⟩ = (|0⟩ + |1⟩)/√2
    assert!((result.get(0) - sqrt2_inv).abs() < 1e-10);
    assert!((result.get(1) - sqrt2_inv).abs() < 1e-10);

    // H|1⟩ = (|0⟩ - |1⟩)/√2
    let state1 = SVector::<f64, 2>::from_array([0.0, 1.0]);
    let result1 = smat_vec_mul(&h, &state1);
    assert!((result1.get(0) - sqrt2_inv).abs() < 1e-10);
    assert!((result1.get(1) + sqrt2_inv).abs() < 1e-10); // -1/√2
}

#[test]
fn test_quantum_pauli_gates() {
    // Pauli X: [[0, 1], [1, 0]]
    let x = SMatrix2x2::<f64>::from_array([[0.0, 1.0], [1.0, 0.0]]);
    let state0 = SVector::<f64, 2>::from_array([1.0, 0.0]);
    let result = smat_vec_mul(&x, &state0);
    assert!((result.get(0)).abs() < 1e-10);
    assert!((result.get(1) - 1.0).abs() < 1e-10);

    // Pauli Y: [[0, -i], [i, 0]] — use real representation
    // Pauli Z: [[1, 0], [0, -1]]
    let z = SMatrix2x2::<f64>::from_array([[1.0, 0.0], [0.0, -1.0]]);
    let state_plus = SVector::<f64, 2>::from_array([0.7071067811865475, 0.7071067811865475]);
    let result_z = smat_vec_mul(&z, &state_plus);
    // Z|+⟩ = |-⟩ = (|0⟩ - |1⟩)/√2
    assert!((result_z.get(0) - 0.7071067811865475).abs() < 1e-10);
    assert!((result_z.get(1) + 0.7071067811865475).abs() < 1e-10);
}

#[test]
fn test_quantum_cnot_gate() {
    // CNOT: flips target qubit if control is |1⟩
    let cnot = SMatrix4x4::<f64>::from_array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 0.0],
    ]);

    // |00⟩ → |00⟩
    let s00 = SVector::<f64, 4>::from_array([1.0, 0.0, 0.0, 0.0]);
    let r00 = smat_vec_mul(&cnot, &s00);
    assert!((r00.get(0) - 1.0).abs() < 1e-10);
    assert!(r00.get(1).abs() < 1e-10);

    // |10⟩ → |11⟩
    let s10 = SVector::<f64, 4>::from_array([0.0, 0.0, 1.0, 0.0]);
    let r10 = smat_vec_mul(&cnot, &s10);
    assert!(r10.get(2).abs() < 1e-10);
    assert!((r10.get(3) - 1.0).abs() < 1e-10);
}

#[test]
fn test_smatrix_conversion_roundtrip() {
    let smat = SMatrix::<f64, 3, 2>::from_array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]);
    let mat: mymat::Matrix<f64> = smat.into();
    assert_eq!(mat.rows, 3);
    assert_eq!(mat.cols, 2);
    let back: SMatrix<f64, 3, 2> = mat.try_into().unwrap();
    for i in 0..3 {
        for j in 0..2 {
            assert!((smat.get(i, j) - back.get(i, j)).abs() < 1e-10);
        }
    }
}

#[test]
fn test_smatrix_add_sub_scale() {
    let a = SMatrix2x2::<f64>::from_array([[1.0, 2.0], [3.0, 4.0]]);
    let b = SMatrix2x2::<f64>::from_array([[5.0, 6.0], [7.0, 8.0]]);
    let c = a.add(&b);
    assert!((c.get(0, 0) - 6.0).abs() < 1e-10);
    assert!((c.get(1, 1) - 12.0).abs() < 1e-10);

    let d = b.sub(&a);
    assert!((d.get(0, 0) - 4.0).abs() < 1e-10);

    let e = a.scale(2.0);
    assert!((e.get(0, 0) - 2.0).abs() < 1e-10);
    assert!((e.get(1, 1) - 8.0).abs() < 1e-10);
}

#[test]
fn test_svector_dot_norm() {
    let a = SVector::<f64, 3>::from_array([1.0, 2.0, 3.0]);
    let b = SVector::<f64, 3>::from_array([4.0, 5.0, 6.0]);
    assert!((a.dot(&b) - 32.0).abs() < 1e-10);
    let n = a.norm();
    assert!((n - (14.0_f64).sqrt()).abs() < 1e-10);
}

#[test]
fn test_smatrix_inverse_with_pivoting() {
    // Permutation matrix — requires pivoting
    let a = SMatrix::<f64, 2, 2>::from_array([[0.0, 1.0], [1.0, 0.0]]);
    let inv = a.inverse().unwrap();
    let prod = smat_mul(&a, &inv);
    for i in 0..2 {
        for j in 0..2 {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!((prod.get(i, j) - expected).abs() < 1e-10);
        }
    }
}

#[test]
fn test_smatrix_inverse_3x3_pivoting() {
    // Non-diag-dominant — forces pivoting
    let a = SMatrix::<f64, 3, 3>::from_array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]]);
    let inv = a.inverse().unwrap();
    let prod = smat_mul(&a, &inv);
    for i in 0..3 {
        for j in 0..3 {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!((prod.get(i, j) - expected).abs() < 1e-8);
        }
    }
}

#[test]
fn test_smatrix_det_known_value() {
    let a = SMatrix::<f64, 3, 3>::from_array([[4.0, 3.0, 2.0], [3.0, 5.0, 1.0], [2.0, 1.0, 6.0]]);
    let det = a.det().unwrap();
    assert!((det - 54.0).abs() < 1e-10, "det={}", det);
}
