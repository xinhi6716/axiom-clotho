use clotho_core::regression::{MeanRegressor, RegressionError};

#[test]
fn subnormal_normalization_cannot_erase_a_finite_cancellation_residual() {
    let x = vec![vec![0.0]; 3];
    for numerator in 1..257 {
        // The power of two is exact: even the smallest magnitude is not
        // erased by max-scale division, but the quotient is subnormal.
        let t = f64::from(numerator) * 2.0_f64.powi(-50);
        for residue in [t, -t] {
            let y = [f64::MAX, -f64::MAX, residue];
            for order in [[0, 1, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
                let targets = order.map(|i| y[i]);
                let fitted = MeanRegressor::fit(&x, &targets).unwrap();
                let expected = (residue / 3.0).to_bits();
                assert_eq!(fitted.mean().to_bits(), expected, "{targets:?}");
                assert_eq!(fitted.predict(&[vec![12.0]]).unwrap()[0].to_bits(), expected);
            }
        }
    }
}

#[test]
fn precise_cancellation_on_extended_training_roster_keeps_source_range_guard() {
    let n = 32_768;
    let x = vec![vec![0.0]; n];
    let mut y = vec![0.0; n];
    y[123] = f64::MAX;
    y[2048] = -f64::MAX;
    y[n - 1] = -2.0_f64.powi(-50);
    assert_eq!(
        MeanRegressor::fit(&x, &y).unwrap().mean().to_bits(),
        (y[n - 1] / n as f64).to_bits()
    );
    y[n - 1] = f64::from_bits(1);
    assert_eq!(MeanRegressor::fit(&x, &y).unwrap_err(), RegressionError::NumericFailure);
}

#[test]
fn opposite_subnormalized_targets_cancel_to_positive_zero() {
    let x = vec![vec![0.0]; 4];
    let t = 2.0_f64.powi(-50);
    assert_eq!(
        MeanRegressor::fit(&x, &[-f64::MAX, t, f64::MAX, -t]).unwrap().mean().to_bits(),
        0
    );
}

#[test]
fn representable_cancellation_mu_is_not_quantized_at_the_normalized_scale() {
    let x = vec![vec![0.0]; 3];
    let residue = 2.0_f64.powi(-49);
    let model = MeanRegressor::fit(&x, &[f64::MAX, -f64::MAX, residue]).unwrap();
    assert_eq!(model.mean(), residue / 3.0);
}
