use clotho_core::regression::{RegressionError, RidgeRegressor};

fn assert_replay(x: Vec<Vec<f64>>, y: Vec<f64>, alpha: f64, query: Vec<Vec<f64>>) {
    let fitted = RidgeRegressor::fit(&x, &y, alpha).unwrap();
    let expected = fitted.predict(&query).unwrap();
    let summary = fitted.inference_summary();
    let restored = RidgeRegressor::from_inference_summary(summary.clone()).unwrap();
    assert_eq!(summary, restored.inference_summary());
    let bits = |row: Vec<f64>| row.into_iter().map(f64::to_bits).collect::<Vec<_>>();
    assert_eq!(bits(expected), bits(restored.predict(&query).unwrap()));
    assert!(matches!(restored.predict(&[vec![]]), Err(RegressionError::Shape)));
}

#[test]
fn replays_fitted_prediction_bits_with_constant_feature_and_large_offset() {
    let a = (1_u64 << 52) as f64;
    assert_replay(
        vec![vec![a, -0.0], vec![a + 1.0, 0.0], vec![a + 2.0, -0.0], vec![a + 3.0, 0.0]],
        vec![a + 10.0, a + 12.0, a + 14.0, a + 16.0],
        0.75,
        vec![vec![a + 2.0, -0.0], vec![a + 4.0, 0.0], vec![a - 3.0, 1.0]],
    );
}

#[test]
fn replays_signed_finite_extremes_and_subnormal_targets() {
    let tiny = f64::from_bits(1);
    assert_replay(
        vec![vec![-f64::MAX], vec![0.0], vec![f64::MAX]],
        vec![-f64::MAX, 0.0, f64::MAX],
        1.0,
        vec![vec![-f64::MAX], vec![0.0], vec![f64::MAX]],
    );
    assert_replay(
        vec![vec![0.0], vec![1.0]],
        vec![tiny, tiny],
        1.0,
        vec![vec![-1.0], vec![0.0], vec![2.0]],
    );
}

#[test]
fn empty_mismatched_and_oversized_summaries_fail_before_prediction() {
    type E = RegressionError;
    let fit = RidgeRegressor::fit(&[vec![0.0], vec![1.0]], &[0.0, 1.0], 1.0).unwrap();
    let base = fit.inference_summary();
    let check = |summary| RidgeRegressor::from_inference_summary(summary).unwrap_err();
    let mut summary = base.clone();
    summary.coefficients.clear();
    assert_eq!(check(summary.clone()), E::Shape);
    summary.feature_scalers.clear();
    assert_eq!(check(summary), E::Shape);
    let mut summary = base.clone();
    summary.coefficients.resize(101, 0.0);
    summary.feature_scalers.resize(101, base.feature_scalers[0].clone());
    assert_eq!(check(summary.clone()), E::Capacity);
    summary.coefficients.resize(100, 0.0);
    summary.feature_scalers.truncate(100);
    assert!(RidgeRegressor::from_inference_summary(summary).is_ok());
}

#[test]
fn each_nonfinite_or_nonpositive_parameter_is_rejected() {
    type E = RegressionError;
    let fit = RidgeRegressor::fit(&[vec![0.0], vec![1.0]], &[0.0, 1.0], 1.0).unwrap();
    let base = fit.inference_summary();
    let check = |summary| RidgeRegressor::from_inference_summary(summary).unwrap_err();
    for v in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for field in 0..9 {
            let mut summary = base.clone();
            match field {
                0 => summary.intercept = v,
                1 => summary.coefficients[0] = v,
                2 => summary.feature_scalers[0].origin = v,
                3 => summary.feature_scalers[0].magnitude = v,
                4 => summary.feature_scalers[0].mean_delta = v,
                5 => summary.feature_scalers[0].deviation = v,
                6 => summary.target_scaler.origin = v,
                7 => summary.target_scaler.magnitude = v,
                _ => summary.target_scaler.deviation = v,
            }
            assert_eq!(check(summary), E::NonFinite);
        }
    }
    for v in [-1.0, -0.0, 0.0] {
        for field in 0..4 {
            let mut summary = base.clone();
            match field {
                0 => summary.feature_scalers[0].magnitude = v,
                1 => summary.feature_scalers[0].deviation = v,
                2 => summary.target_scaler.magnitude = v,
                _ => summary.target_scaler.deviation = v,
            }
            assert_eq!(check(summary), E::NumericFailure);
        }
    }
}

#[test]
fn restored_prediction_uses_original_checked_arithmetic() {
    let fit = RidgeRegressor::fit(
        &[vec![0.0], vec![f64::MAX]], &[1.0, 2.0], 1.0
    ).unwrap();
    let restored = RidgeRegressor::from_inference_summary(fit.inference_summary()).unwrap();
    let query = vec![vec![2.0], vec![f64::MIN_POSITIVE]];
    assert_eq!(fit.predict(&query).unwrap_err(), RegressionError::NumericFailure);
    assert_eq!(restored.predict(&query).unwrap_err(), RegressionError::NumericFailure);
}
