use approx::assert_relative_eq;
use nalgebra::{DMatrix, DVector};
use whittaker_eilers::{WhittakerError, WhittakerSmoother};

fn dense_diff(n: usize, order: usize, x: Option<&[f64]>) -> DMatrix<f64> {
    if order == 0 {
        return DMatrix::identity(n, n);
    }
    if order >= n {
        return DMatrix::zeros(0, n);
    }
    let mut cur = DMatrix::identity(n, n);
    for k in 1..=order {
        let rows = n - k;
        let mut next = DMatrix::zeros(rows, n);
        for r in 0..rows {
            let scale = match x {
                Some(xv) => 1.0 / (xv[r + k] - xv[r]),
                None => 1.0,
            };
            for c in 0..n {
                next[(r, c)] = (cur[(r + 1, c)] - cur[(r, c)]) * scale;
            }
        }
        cur = next;
    }
    cur
}

fn dense_whittaker_ref(
    lambda: f64,
    order: usize,
    y: &[f64],
    x: Option<&[f64]>,
    weights: Option<&[f64]>,
) -> (Vec<f64>, f64) {
    let n = y.len();
    let d = dense_diff(n, order, x);
    let mut a = d.transpose() * &d * lambda;
    let mut rhs = DVector::zeros(n);
    for i in 0..n {
        let wi = weights.map_or(1.0, |w| w[i]);
        a[(i, i)] += wi;
        rhs[i] = wi * y[i];
    }
    let lu = a.clone().lu();
    let z = lu.solve(&rhs).expect("dense reference solve");
    let inv = lu
        .solve(&DMatrix::identity(n, n))
        .expect("dense reference inverse");
    let mut sum_sq = 0.0;
    let mut sum_w = 0.0;
    for i in 0..n {
        let wi = weights.map_or(1.0, |w| w[i]);
        let h_ii = inv[(i, i)] * wi;
        let r = (y[i] - z[i]) / (1.0 - h_ii);
        sum_sq += r * r * wi;
        sum_w += wi;
    }
    let cve = (sum_sq / sum_w).sqrt();
    (z.iter().copied().collect(), cve)
}

#[test]
fn banded_matches_dense_across_orders_and_spacings() {
    let n = 18;
    let y: Vec<f64> = (0..n)
        .map(|i| (i as f64 * 0.37).sin() * 12.0 + (i as f64) * 0.5)
        .collect();
    let x: Vec<f64> = (0..n)
        .map(|i| (i as f64) * 1.1 + ((i % 3) as f64) * 0.13)
        .collect();
    let mut weights: Vec<f64> = (0..n)
        .map(|i| 0.25 + 0.75 * ((i % 5) as f64 / 4.0))
        .collect();
    weights[5] = 0.0;
    weights[11] = 0.0;

    for order in 0..=5 {
        for &use_x in &[false, true] {
            for &use_w in &[false, true] {
                let x_opt = if use_x { Some(&x) } else { None };
                let w_opt = if use_w { Some(&weights) } else { None };
                let lambda = 35.0;

                let smoother =
                    WhittakerSmoother::new(lambda, order, n, x_opt, w_opt).expect("new smoother");
                let smoothed = smoother.smooth(&y).expect("smooth");
                let cv = smoother
                    .smooth_and_cross_validate(&y)
                    .expect("cross validate");

                let (ref_z, ref_cve) = dense_whittaker_ref(
                    lambda,
                    order,
                    &y,
                    x_opt.map(|v| v.as_slice()),
                    w_opt.map(|v| v.as_slice()),
                );

                for i in 0..n {
                    assert_relative_eq!(smoothed[i], ref_z[i], epsilon = 1e-9, max_relative = 1e-9);
                    assert_relative_eq!(
                        cv.smoothed[i],
                        ref_z[i],
                        epsilon = 1e-9,
                        max_relative = 1e-9
                    );
                }
                if order > 0 {
                    assert_relative_eq!(
                        cv.cross_validation_error,
                        ref_cve,
                        epsilon = 1e-9,
                        max_relative = 1e-9
                    );
                } else if !use_w {
                    assert_relative_eq!(
                        cv.cross_validation_error,
                        ref_cve,
                        epsilon = 1e-9,
                        max_relative = 1e-9
                    );
                }
            }
        }
    }
}

#[test]
fn updates_match_fresh_smoother() {
    let n = 24;
    let y: Vec<f64> = (0..n).map(|i| ((i * 7 % 19) as f64) - 4.0).collect();
    let x: Vec<f64> = (0..n)
        .map(|i| (i as f64) * 0.8 + ((i % 4) as f64) * 0.05)
        .collect();
    let w1: Vec<f64> = (0..n).map(|i| if i % 6 == 0 { 0.0 } else { 1.0 }).collect();
    let w2: Vec<f64> = (0..n)
        .map(|i| {
            if i % 4 == 1 {
                0.0
            } else {
                0.4 + 0.1 * (i % 5) as f64
            }
        })
        .collect();

    let mut updated = WhittakerSmoother::new(10.0, 2, n, Some(&x), Some(&w1)).unwrap();
    updated.update_lambda(250.0).unwrap();
    updated.update_weights(&w2).unwrap();
    updated.update_order(3).unwrap();

    let fresh = WhittakerSmoother::new(250.0, 3, n, Some(&x), Some(&w2)).unwrap();

    let z_upd = updated.smooth(&y).unwrap();
    let z_fresh = fresh.smooth(&y).unwrap();
    for i in 0..n {
        assert_relative_eq!(z_upd[i], z_fresh[i], epsilon = 1e-12);
    }

    let cv_upd = updated.smooth_and_cross_validate(&y).unwrap();
    let cv_fresh = fresh.smooth_and_cross_validate(&y).unwrap();
    assert_relative_eq!(
        cv_upd.cross_validation_error,
        cv_fresh.cross_validation_error,
        epsilon = 1e-12
    );
}

#[test]
fn boundary_lengths_and_singular_pivots() {
    // n == order == 3 -> D^T D = 0, A = W = I
    let sm3 = WhittakerSmoother::new(2e4, 3, 3, None, None).unwrap();
    let y3 = vec![1.5, -2.5, 4.0];
    let z3 = sm3.smooth(&y3).unwrap();
    for i in 0..3 {
        assert_relative_eq!(z3[i], y3[i], epsilon = 1e-12);
    }

    // n == 1, order == 0 -> diagonal A = 1 + lambda
    let sm1 = WhittakerSmoother::new(3.0, 0, 1, None, None).unwrap();
    let z1 = sm1.smooth(&[8.0]).unwrap();
    assert_relative_eq!(z1[0], 2.0, epsilon = 1e-12);

    // n == 0, order == 0
    let sm0 = WhittakerSmoother::new(1.0, 0, 0, None, None).unwrap();
    assert!(sm0.smooth(&[]).unwrap().is_empty());

    // Exact zero pivot across orders 0..=4 when lambda = 0 and a weight is 0
    let zeros = vec![0.0; 8];
    for order in 0..=4 {
        let err = WhittakerSmoother::new(0.0, order, 8, None, Some(&zeros));
        assert!(matches!(err, Err(WhittakerError::SolverError(_))));
    }

    // Large coarsened cross-validation (n > 100) with both order 1, 2, 3, 4
    let n = 140;
    let y: Vec<f64> = (0..n).map(|i| (i as f64 * 0.11).cos() * 50.0).collect();
    let w: Vec<f64> = (0..n)
        .map(|i| if i % 10 == 3 { 0.0 } else { 1.0 })
        .collect();
    for order in 1..=4 {
        let sm = WhittakerSmoother::new(500.0, order, n, None, Some(&w)).unwrap();
        let res = sm.smooth_and_cross_validate(&y).unwrap();
        assert!(res.cross_validation_error.is_finite());
        assert!(res.cross_validation_error > 0.0);
    }
}
