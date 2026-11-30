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
        Ok(Some(0.5)),
    );
    // Reversing model/baseline should give -1, not a false tie either.
    assert_eq!(
        regression_mse_skill(&[0.0, 0.0], &[tiny, tiny], &[tiny, 0.0]),
        Ok(Some(-1.0)),
    );
    for (model, baseline) in [(tiny, 1.0), (1.0, tiny)] {
        assert_eq!(
            regression_mse_skill(&[0.0], &[model], &[baseline]),
            Err(EvaluationError::NumericOverflow),
        );
    }
    assert_eq!(regression_mse_skill(&[0.0], &[tiny], &[tiny]), Ok(Some(0.0)));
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

#[test]
fn normal_rmse_tie_does_not_hide_uniform_squared_error_advantage() {
    use clotho_core::evaluation::regression_rmse;

    let a = 1.0_f64;
    let b = f64::from_bits(a.to_bits() + 1);
    let observed = [0.0; 2];
    let model = [a, a];
    let reference = [a, b];
    assert_eq!(regression_rmse(&observed, &model), Ok(a));
    assert_eq!(regression_rmse(&observed, &reference), Ok(a));

    let one = 1_u128 << 52;
    let base_sse = one * one + (one + 1) * (one + 1);
    let model_sse = 2 * one * one;
    let want = (base_sse - model_sse) as f64 / base_sse as f64;
    let result = regression_mse_skill(&observed, &model, &reference).unwrap().unwrap();
    assert!(result > 0.0 && (result / want - 1.0).abs() < 4e-15,
            "{result} instead of {want}");
}

#[test]
fn tied_normal_rmse_skill_agrees_with_integer_sse_under_uniform_order() {
    use clotho_core::evaluation::regression_rmse;

    let mut checked = 0;
    let mut state = 0x8b14_ae7f_db69_c037_u64;
    for exp_bits in [22, 123, 570, 777, 1023, 1243, 1720, 2019] {
        for len in [2, 3, 4, 5, 16, 33] {
            let observed = vec![0.0; len];
            for change in 0..len {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let significand = (1_u128 << 52) + ((state >> 17) & ((1_u64 << 46) - 1)) as u128;
                let step = 1 + (state as u128 & 1);
                let a = f64::from_bits(((exp_bits as u64) << 52) + (significand as u64 - (1 << 52)));
                let b = f64::from_bits(a.to_bits() + step as u64);
                let fixed = vec![a; len];
                let mut larger = fixed.clone();
                larger[change] = if change % 2 == 0 { b } else { -b };
                if regression_rmse(&observed, &fixed) != regression_rmse(&observed, &larger) {
                    continue;
                }
                checked += 1;
                let fixed_sse = len as u128 * significand * significand;
                let delta = (significand + step) * (significand + step) - significand * significand;
                let larger_sse = fixed_sse + delta;
                for (m, base, target) in [
                    (&fixed, &larger, delta as f64 / larger_sse as f64),
                    (&larger, &fixed, -(delta as f64 / fixed_sse as f64)),
                ] {
                    let got = regression_mse_skill(&observed, m, base).unwrap().unwrap();
                    assert!((got / target - 1.0).abs() < 4e-15, "{got} vs {target}");
                }
            }
        }
    }
    assert!(checked >= 400, "only {checked} RMSE collisions");
}


#[test]
fn exact_tiny_skill_keeps_one_lattice_square_amid_nearly_equal_arms() {
    // The model and baseline both retain the same rounded subnormal RMSE.
    // Their huge common residual cancels in SSE space, not RMSE space.
    let q = f64::from_bits((1 << 52) - 1);
    let u = f64::from_bits(1);
    let actual = [q, 0.0, 0.0, 0.0];
    let model = [0.0, u, 0.0, 0.0];
    let baseline = [0.0; 4];
    let expected_bits = f64::from_bits(0xb970_0000_0000_0002);
    assert_eq!(regression_mse_skill(&actual, &model, &baseline), Ok(Some(expected_bits)));
}

#[test]
fn tiny_signed_skills_match_small_exact_integer_squares() {
    for a in 1..=12_u64 {
        for b in 1..=12_u64 {
            for c in 0..=12_u64 {
                for d in 0..=12_u64 {
                    let model = [a, c].map(f64::from_bits);
                    let baseline = [b, d].map(f64::from_bits);
                    let m = (a * a + c * c) as i64;
                    let reference = (b * b + d * d) as i64;
                    let expected = (reference - m) as f64 / reference as f64;
                    let got = regression_mse_skill(&[0.0; 2], &model, &baseline).unwrap().unwrap();
                    assert_eq!(got.to_bits(), expected.to_bits(), "{a} {b} {c} {d}");
                }
            }
        }
    }
}


#[test]
fn subnormal_rmse_alone_does_not_establish_an_exact_tiny_residual_roster() {
    let normal = f64::MIN_POSITIVE;
    let huge_subnormal = f64::from_bits(normal.to_bits() - 1);
    let observed = [0.0; 4];
    let model = [normal, 0.0, 0.0, 0.0];
    let baseline = [huge_subnormal, 0.0, 0.0, 0.0];
    assert_eq!(
        regression_mse_skill(&observed, &model, &baseline),
        Err(EvaluationError::NumericOverflow),
    );
}
