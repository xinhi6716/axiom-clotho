use clotho_core::evaluation::{regression_mse_skill, EvaluationError};

#[test]
fn hand_calculated_skill_retains_losses_and_ties() {
    let y = [1.0, 3.0];
    let baseline = [0.0, 1.0];
    assert!((regression_mse_skill(&y, &[1.0, 2.0], &baseline).unwrap().unwrap() - 0.8).abs() < 1e-14);
    assert_eq!(regression_mse_skill(&y, &baseline, &baseline), Ok(Some(0.0)));
    assert!((regression_mse_skill(&y, &[-1.0, -1.0], &baseline).unwrap().unwrap() + 3.0).abs() < 1e-14);
    assert_eq!(regression_mse_skill(&y, &y, &baseline), Ok(Some(1.0)));
}

#[test]
fn perfect_baseline_is_undefined_not_perfect_skill() {
    assert_eq!(regression_mse_skill(&[1.0], &[1.0], &[1.0]), Ok(None));
    assert_eq!(regression_mse_skill(&[1.0], &[2.0], &[1.0]), Ok(None));
    assert_eq!(regression_mse_skill(&[1.0], &[f64::NAN], &[1.0]), Err(EvaluationError::NonFinite));
}

#[test]
fn malformed_inputs_are_rejected() {
    assert_eq!(regression_mse_skill(&[], &[], &[]), Err(EvaluationError::Empty));
    assert_eq!(regression_mse_skill(&[0.0], &[], &[0.0]), Err(EvaluationError::Shape));
    assert_eq!(regression_mse_skill(&[0.0], &[0.0], &[]), Err(EvaluationError::Shape));
    assert_eq!(regression_mse_skill(&[0.0], &[0.0], &[f64::INFINITY]), Err(EvaluationError::NonFinite));
}

#[test]
fn scaled_errors_do_not_require_representable_raw_squares() {
    for scale in [1e200, 1e-200] {
        let score = regression_mse_skill(&[0.0, 0.0], &[scale, -scale], &[2.0*scale, -2.0*scale]).unwrap().unwrap();
        assert!((score - 0.75).abs() < 1e-14);
    }
    assert_eq!(regression_mse_skill(&[0.0], &[1e200], &[1e-200]), Err(EvaluationError::NumericOverflow));
}

#[test]
fn constant_targets_can_still_have_defined_baseline_skill() {
    assert_eq!(regression_mse_skill(&[7.0, 7.0], &[7.0, 7.0], &[6.0, 6.0]), Ok(Some(1.0)));
}


#[test]
fn subnormal_rmse_quantization_cannot_be_reported_as_a_skill_tie() {
    let tiny = f64::from_bits(1);
    // Exact MSE ratio is 1/2; rounded RMSE ratio would incorrectly give 1.
    assert_eq!(
        regression_mse_skill(&[0.0, 0.0], &[tiny, 0.0], &[tiny, tiny]),
        Err(EvaluationError::NumericOverflow),
    );
    // Reversing model/baseline should give -1, not a false tie either.
    assert_eq!(
        regression_mse_skill(&[0.0, 0.0], &[tiny, tiny], &[tiny, 0.0]),
        Err(EvaluationError::NumericOverflow),
    );
    for (model, baseline) in [(tiny, 1.0), (1.0, tiny), (tiny, tiny)] {
        assert_eq!(
            regression_mse_skill(&[0.0], &[model], &[baseline]),
            Err(EvaluationError::NumericOverflow),
        );
    }
    assert_eq!(regression_mse_skill(&[0.0], &[0.0], &[tiny]), Ok(Some(1.0)));
    assert_eq!(regression_mse_skill(&[0.0], &[tiny], &[0.0]), Ok(None));
    // Normal boundary and ordinary rescaling retain the old formula.
    assert_eq!(
        regression_mse_skill(&[0.0], &[f64::MIN_POSITIVE], &[f64::MIN_POSITIVE]),
        Ok(Some(0.0)),
    );
    let score = regression_mse_skill(&[0.0, 0.0], &[1.0, 0.0], &[1.0, 1.0])
        .unwrap().unwrap();
    assert!((score - 0.5).abs() < 1e-15);
}

#[test]
fn near_tied_normal_rmse_preserves_small_signed_skill_across_scales() {
    // For zeros observed and constant forecasts, both RMSEs are exactly the
    // represented forecast magnitudes. Expected scores are rounded from the
    // rational 1 - (model / baseline)^2, not from a rounded RMSE quotient.
    for exponent in [-1022_i32, -500, 0, 500, 1023] {
        let baseline = f64::from_bits(((exponent + 1023) as u64) << 52) * 1.875;
        for (steps, expected) in [
            (-5, 0x3cd5_5555_5555_5554),
            (-1, 0x3cb1_1111_1111_1111),
            (0, 0x0000_0000_0000_0000),
            (1, 0xbcb1_1111_1111_1111),
            (2, 0xbcc1_1111_1111_1112),
        ] {
            let model = f64::from_bits(baseline.to_bits().wrapping_add_signed(steps));
            for n in [1, 4] {
                let got = regression_mse_skill(&[0.0; 4][..n], &[model; 4][..n], &[baseline; 4][..n])
                    .unwrap()
                    .unwrap()
                    .to_bits();
                assert!(got.abs_diff(expected) <= 1, "{exponent} {steps} {n}: {got:#x} != {expected:#x}");
            }
        }
    }
}
