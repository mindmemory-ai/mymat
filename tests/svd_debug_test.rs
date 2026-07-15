use mymat::backends::CpuSingleBackend;
use mymat::*;

#[test]
fn test_svd_debug() {
    let backend = CpuSingleBackend::new();

    // 2x2 symmetric: eigenvalues 4 and 2, so singular values = 4 and 2
    let matrix: Matrix = backend.matrix(2, 2, vec![3.0, 1.0, 1.0, 3.0]);
    let (u, sigma, v) = backend.svd(&matrix);
    let s0 = sigma.get(0, 0);
    let s1 = sigma.get(1, 1);
    assert!((s0.max(s1) - 4.0).abs() < 1e-10, "Max SV should be 4, got {}", s0.max(s1));
    assert!((s0.min(s1) - 2.0).abs() < 1e-10, "Min SV should be 2, got {}", s0.min(s1));

    // Identity SVD: all singular values = 1
    let identity: Matrix = backend.identity(3);
    let (_u_id, sigma_id, _v_id) = backend.svd(&identity);
    for i in 0..3 {
        assert!((sigma_id.get(i, i) - 1.0).abs() < 1e-10, "Identity SV should be 1");
    }

    // Rectangular 2x3: verify U*Σ*V^T = A
    let rect: Matrix = backend.matrix(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let (u_r, sigma_r, v_r) = backend.svd(&rect);
    let vt_r = backend.transpose(&v_r);
    let temp_r = backend.multiply(&u_r, &sigma_r);
    let rec_r = backend.multiply(&temp_r, &vt_r);
    for i in 0..rec_r.rows {
        for j in 0..rec_r.cols {
            let err = (rec_r.get(i, j) - rect.get(i, j)).abs();
            assert!(err < 1e-8, "SVD reconstruction error at ({},{}): {}", i, j, err);
        }
    }
    // U and V should be finite
    assert!(u.get(0, 0).is_finite());
    assert!(v.get(0, 0).is_finite());
}
