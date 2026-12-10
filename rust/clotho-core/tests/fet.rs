use clotho_core::fet::*;
fn acquisition() -> Acquisition {
    Acquisition {
        lot: "L".into(),
        wafer: "W".into(),
        device: "D".into(),
        condition: "C".into(),
        replicate: "R".into(),
        branch: "B".into(),
    }
}
fn samples() -> Vec<Sample> {
    (0..4)
        .map(|i| Sample {
            source_row: i + 2,
            temperature_k: 300.0,
            drain_voltage_v: 1.0,
            body_voltage_v: 0.0,
            gate_voltage_v: i as f64,
            drain_current_a: 10f64.powi(i as i32 - 9),
        })
        .collect()
}
fn settings() -> Settings {
    Settings {
        criterion_a: 1e-8,
        positive_current: true,
        max_bracket_span_v: 1.0,
        window_min_v: 0.0,
        window_max_v: 3.0,
        assumptions_accepted: true,
    }
}
#[test]
fn exact_and_log_slope() {
    let f = extract_branch(&acquisition(), &samples(), settings()).unwrap();
    assert_eq!(f.criterion_gate_voltage_v, 1.0);
    assert_eq!(f.criterion_source_rows, vec![3]);
    assert!((f.log_slope_decades_per_v - 1.0).abs() < 1e-14);
    assert!((f.log_intercept + 9.0).abs() < 1e-14);
    assert!(f.log_rmse_decades < 1e-14);
}
#[test]
fn linear_current_not_log_interpolation() {
    let mut p = settings();
    p.criterion_a = 5.5e-9;
    let f = extract_branch(&acquisition(), &samples(), p).unwrap();
    assert!((f.criterion_gate_voltage_v - 0.5).abs() < 1e-14);
    assert_eq!(f.criterion_source_rows, vec![2, 3]);
}
#[test]
fn reverse_branch_same_features() {
    let mut s = samples();
    s.reverse();
    let f = extract_branch(&acquisition(), &s, settings()).unwrap();
    assert_eq!(f.criterion_gate_voltage_v, 1.0);
    assert!((f.log_slope_decades_per_v - 1.0).abs() < 1e-14);
    assert_eq!(f.all_source_rows, vec![5, 4, 3, 2]);
}
#[test]
fn negative_polarity_preserved() {
    let mut s = samples();
    for q in &mut s {
        q.drain_current_a *= -1.0;
    }
    let mut p = settings();
    p.positive_current = false;
    p.criterion_a *= -1.0;
    let f = extract_branch(&acquisition(), &s, p).unwrap();
    assert_eq!(f.criterion_gate_voltage_v, 1.0);
    assert!((f.log_slope_decades_per_v - 1.0).abs() < 1e-14);
}
#[test]
fn no_assumed_units_or_consent() {
    let mut p = settings();
    p.assumptions_accepted = false;
    assert_eq!(
        extract_branch(&acquisition(), &samples(), p).unwrap_err(),
        FetError::InvalidSettings
    );
    p = settings();
    p.criterion_a = -1.0;
    assert_eq!(
        extract_branch(&acquisition(), &samples(), p).unwrap_err(),
        FetError::InvalidSettings
    );
}
#[test]
fn fixed_conditions_required() {
    for field in 0..3 {
        let mut s = samples();
        match field {
            0 => s[1].temperature_k = 301.0,
            1 => s[1].drain_voltage_v = 2.0,
            _ => s[1].body_voltage_v = 1.0,
        };
        assert_eq!(
            extract_branch(&acquisition(), &s, settings()).unwrap_err(),
            FetError::InvalidConditions
        );
    }
}
#[test]
fn no_sorting_or_duplicate_voltage() {
    let mut s = samples();
    s.swap(1, 2);
    assert_eq!(
        extract_branch(&acquisition(), &s, settings()).unwrap_err(),
        FetError::InvalidGateOrder
    );
    s = samples();
    s[1].gate_voltage_v = 0.0;
    assert_eq!(
        extract_branch(&acquisition(), &s, settings()).unwrap_err(),
        FetError::InvalidGateOrder
    );
}
#[test]
fn plateau_criterion_rejected() {
    let mut s = samples();
    s[2].drain_current_a = s[1].drain_current_a;
    assert_eq!(
        extract_branch(&acquisition(), &s, settings()).unwrap_err(),
        FetError::NonUniqueCriterion
    );
}
#[test]
fn cannot_extrapolate() {
    let mut p = settings();
    p.criterion_a = 1.0;
    assert_eq!(
        extract_branch(&acquisition(), &samples(), p).unwrap_err(),
        FetError::CriterionNotBracketed
    );
}
#[test]
fn bracket_bound() {
    let mut p = settings();
    p.criterion_a = 5.5e-9;
    p.max_bracket_span_v = 0.5;
    assert_eq!(
        extract_branch(&acquisition(), &samples(), p).unwrap_err(),
        FetError::BracketTooWide
    );
}
#[test]
fn window_is_inclusive_and_requires_three() {
    let mut p = settings();
    p.window_min_v = 1.0;
    let f = extract_branch(&acquisition(), &samples(), p).unwrap();
    assert_eq!(f.log_selected_source_rows, vec![3, 4, 5]);
    p.window_min_v = 1.1;
    assert_eq!(
        extract_branch(&acquisition(), &samples(), p).unwrap_err(),
        FetError::InsufficientWindow
    );
}
#[test]
fn zero_current_not_repaired() {
    let mut s = samples();
    s[0].drain_current_a = 0.0;
    assert_eq!(
        extract_branch(&acquisition(), &s, settings()).unwrap_err(),
        FetError::InvalidCurrent
    );
    let mut p = settings();
    p.window_min_v = 1.0;
    assert!(extract_branch(&acquisition(), &s, p).is_ok());
}
#[test]
fn no_nan_or_infinite_input() {
    for value in [f64::NAN, f64::INFINITY, 1e151, 1e-151] {
        let mut s = samples();
        s[0].gate_voltage_v = value;
        assert_eq!(
            extract_branch(&acquisition(), &s, settings()).unwrap_err(),
            FetError::InvalidSample
        );
    }
}
#[test]
fn duplicate_rows_rejected() {
    let mut s = samples();
    s[1].source_row = s[0].source_row;
    assert_eq!(
        extract_branch(&acquisition(), &s, settings()).unwrap_err(),
        FetError::InvalidSample
    );
}
#[test]
fn duplicate_device_even_different_branch() {
    let a = acquisition();
    let mut b = a.clone();
    b.branch = "other".into();
    assert_eq!(
        extract_cohort(&[(a, samples()), (b, samples())], settings()).unwrap_err(),
        FetError::DuplicateDevice
    );
}
#[test]
fn rejects_entire_cohort() {
    let a = acquisition();
    let mut b = a.clone();
    b.device = "D2".into();
    let mut s = samples();
    for q in &mut s {
        q.source_row += 4;
    }
    s[0].drain_voltage_v = 2.0;
    assert_eq!(
        extract_cohort(&[(a, samples()), (b, s)], settings()).unwrap_err(),
        FetError::InvalidConditions
    );
}
#[test]
fn negative_gate_slope_retained() {
    let mut s = samples();
    for q in &mut s {
        q.gate_voltage_v *= -1.0;
    }
    let mut p = settings();
    p.window_min_v = -3.0;
    p.window_max_v = 0.0;
    let f = extract_branch(&acquisition(), &s, p).unwrap();
    assert!((f.log_slope_decades_per_v + 1.0).abs() < 1e-14);
}
#[test]
fn privacy_errors_do_not_echo_identity() {
    let mut a = acquisition();
    a.device = " secret ".into();
    let e = extract_branch(&a, &samples(), settings())
        .unwrap_err()
        .to_string();
    assert!(!e.contains("secret"));
}
#[test]
fn nonmonotonic_current_rejected_even_with_unique_criterion() {
    let mut s = samples();
    s[3].drain_current_a = 5e-8;
    assert_eq!(
        extract_branch(&acquisition(), &s, settings()).unwrap_err(),
        FetError::NonMonotonicCurrent
    );
}
#[test]
fn distinct_currents_that_log_collapses_are_rejected() {
    let mut s = samples();
    s[0].drain_current_a = 1e-100;
    s[1].drain_current_a = f64::from_bits(s[0].drain_current_a.to_bits() + 1);
    assert_ne!(s[0].drain_current_a, s[1].drain_current_a);
    assert_eq!(s[0].drain_current_a.log10(), s[1].drain_current_a.log10());
    let mut p = settings();
    p.criterion_a = s[2].drain_current_a;
    assert_eq!(
        extract_branch(&acquisition(), &s, p).unwrap_err(),
        FetError::NumericalRange
    );
}

#[test]
fn maximum_cohort_preserves_noncriterion_plateaus_and_provenance() {
    let branches: Vec<_> = (0..10)
        .map(|device| {
            let mut a = acquisition();
            a.device = format!("D{device}");
            let s: Vec<_> = (0..1000)
                .map(|i| Sample {
                    source_row: device * 1000 + i + 2,
                    temperature_k: 300.0,
                    drain_voltage_v: 1.0,
                    body_voltage_v: 0.0,
                    gate_voltage_v: i as f64,
                    drain_current_a: 10.0_f64.powf(-9.0 + (i / 2) as f64 / 100.0),
                })
                .collect();
            (a, s)
        })
        .collect();
    let mut p = settings();
    p.window_max_v = 999.0;
    p.criterion_a = (branches[0].1[499].drain_current_a + branches[0].1[500].drain_current_a) / 2.0;
    let features = extract_cohort(&branches, p).unwrap();
    assert_eq!(features.len(), 10);
    for (device, f) in features.iter().enumerate() {
        assert_eq!(f.acquisition, branches[device].0);
        assert_eq!(
            f.criterion_source_rows,
            [device * 1000 + 501, device * 1000 + 502]
        );
        assert_eq!(f.log_selected_source_rows, f.all_source_rows);
        assert_eq!(
            f.all_source_rows,
            (device * 1000 + 2..device * 1000 + 1002).collect::<Vec<_>>()
        );
        assert!(f.log_slope_decades_per_v > 0.0);
    }
}

#[test]
fn reversed_negative_sweep_rejects_distinct_currents_after_a_legal_plateau() {
    let mut s = samples();
    s[0].drain_current_a = 1e-100;
    s[1].drain_current_a = f64::from_bits(s[0].drain_current_a.to_bits() + 1);
    s[2].drain_current_a = s[1].drain_current_a;
    assert_eq!(s[0].drain_current_a.log10(), s[2].drain_current_a.log10());
    for sample in &mut s {
        sample.drain_current_a = -sample.drain_current_a;
    }
    s.reverse();
    let mut p = settings();
    p.positive_current = false;
    p.criterion_a = s[0].drain_current_a;
    assert_eq!(
        extract_branch(&acquisition(), &s, p).unwrap_err(),
        FetError::NumericalRange
    );
}

#[test]
fn near_left_current_criterion_is_stable_under_sweep_reversal() {
    let mut s = samples();
    s.truncate(3);
    for (q, current) in s.iter_mut().zip([1e-30, 1e-8, 1e-7]) {
        q.drain_current_a = current;
    }
    let mut p = settings();
    p.criterion_a = 2e-30;
    for sign in [1.0, -1.0] {
        p.positive_current = sign > 0.0;
        p.criterion_a = sign * 2e-30;
        let forward: Vec<_> = s.iter().map(|q| Sample {
            drain_current_a: sign * q.drain_current_a,
            ..*q
        }).collect();
        let mut reverse = forward.clone();
        reverse.reverse();
        let a = extract_branch(&acquisition(), &forward, p).unwrap();
        let b = extract_branch(&acquisition(), &reverse, p).unwrap();
        assert!((a.criterion_gate_voltage_v / 1e-22 - 1.0).abs() < 1e-14);
        assert_eq!(a.criterion_gate_voltage_v.to_bits(), b.criterion_gate_voltage_v.to_bits());
        assert_eq!(a.criterion_source_rows, vec![2, 3]);
        assert_eq!(b.criterion_source_rows, vec![3, 2]);
    }
}

#[test]
fn rejects_distinct_gate_coordinates_collapsed_by_window_normalization() {
    let mut s = samples();
    for (sample, voltage) in s.iter_mut().zip([-1.0, 1e-30, 2e-30, 1.0]) {
        sample.gate_voltage_v = voltage;
    }
    let mut p = settings();
    p.window_min_v = -1.0;
    p.window_max_v = 1.0;
    // The original gate coordinates differ, but offset from either extreme
    // loses their distinction; the two corresponding log currents differ.
    assert_ne!(s[1].gate_voltage_v, s[2].gate_voltage_v);
    for _ in 0..2 {
        assert_eq!(
            extract_branch(&acquisition(), &s, p).unwrap_err(),
            FetError::NumericalRange
        );
        s.reverse();
    }
}

#[test]
fn regression_acceptance_does_not_depend_on_acquisition_direction() {
    let mut p = settings();
    p.window_min_v = -1.0;
    p.window_max_v = 1.0;
    for gates in [[0.0, 1e-20, 1.0], [-1.0, -1e-20, 0.0]] {
        let mut s = samples();
        s.truncate(3);
        for (q, gate) in s.iter_mut().zip(gates) {
            q.gate_voltage_v = gate;
        }
        // An exact measured criterion isolates the regression.
        p.criterion_a = s[1].drain_current_a;
        let forward = extract_branch(&acquisition(), &s, p).unwrap();
        s.reverse();
        let reverse = extract_branch(&acquisition(), &s, p).unwrap();
        assert_eq!(forward.criterion_gate_voltage_v, gates[1]);
        assert_eq!(reverse.criterion_gate_voltage_v, gates[1]);
        assert_eq!(
            forward.log_slope_decades_per_v.to_bits(),
            reverse.log_slope_decades_per_v.to_bits()
        );
        assert!((forward.log_slope_decades_per_v - 1.5).abs() < 1e-14);
        assert_eq!(forward.log_intercept.to_bits(), reverse.log_intercept.to_bits());
        assert_eq!(
            forward.log_rmse_decades.to_bits(),
            reverse.log_rmse_decades.to_bits()
        );
        assert_eq!(forward.log_selected_source_rows, [2, 3, 4]);
        assert_eq!(reverse.log_selected_source_rows, [4, 3, 2]);
    }
}

#[test]
fn interior_current_crossing_cannot_round_outside_adjacent_gate_bracket() {
    let low = 0.01_f64;
    let high = f64::from_bits(low.to_bits() + 1);
    for polarity in [1., -1.] {
        for reverse in [false, true] {
            let mut s = samples();
            s.truncate(3);
            for ((sample, gate), current) in s.iter_mut().zip([low, high, 0.02]).zip([1., 26., 100.]) {
                sample.gate_voltage_v = gate;
                sample.drain_current_a = polarity * current;
            }
            if reverse {
                s.reverse();
            }
            let mut p = settings();
            p.positive_current = polarity > 0.;
            p.criterion_a = polarity * 2.;
            let feature = extract_branch(&acquisition(), &s, p).unwrap();
            assert_eq!(feature.criterion_gate_voltage_v.to_bits(), low.to_bits());
            assert_eq!(feature.bracket_span_v, high - low);
            assert_eq!(feature.criterion_source_rows, if reverse { vec![3, 2] } else { vec![2, 3] });
        }
    }
}

#[test]
fn criterion_bracket_uses_exact_represented_width_in_both_directions() {
    let mut p = settings();
    p.criterion_a = 5.5e-9;
    p.window_min_v = -1.0;
    let mut s = samples();
    for (left, expect_wide) in [
        (-2.0_f64.powi(-54), true),
        (0.0, false),
        (2.0_f64.powi(-54), false),
    ] {
        s[0].gate_voltage_v = left;
        for _ in 0..2 {
            let output = extract_branch(&acquisition(), &s, p);
            if expect_wide {
                assert_eq!(output.unwrap_err(), FetError::BracketTooWide);
            } else {
                let f = output.unwrap();
                assert_eq!(f.bracket_span_v, 1.0);
                assert!((f.criterion_gate_voltage_v - 0.5).abs() < 1e-14);
            }
            s.reverse();
        }
    }
}

#[test]
fn borrowed_fit_window_includes_endpoints_and_preserves_acquisition_provenance() {
    let mut sweep: Vec<_> = (0..16)
        .map(|i| Sample {
            source_row: i + 2,
            temperature_k: 300.0,
            drain_voltage_v: 1.0,
            body_voltage_v: 0.0,
            gate_voltage_v: i as f64 - 5.0,
            drain_current_a: 10_f64.powi(i as i32 - 12),
        })
        .collect();
    let mut p = settings();
    p.criterion_a = sweep[6].drain_current_a;
    p.window_min_v = -0.0;
    p.window_max_v = 2.0;
    let forward = extract_branch(&acquisition(), &sweep, p).unwrap();
    assert_eq!(forward.log_selected_source_rows, [7, 8, 9]);
    sweep.reverse();
    let reverse = extract_branch(&acquisition(), &sweep, p).unwrap();
    assert_eq!(reverse.log_selected_source_rows, [9, 8, 7]);
    assert_eq!(forward.log_slope_decades_per_v.to_bits(), reverse.log_slope_decades_per_v.to_bits());
    assert_eq!(forward.log_intercept.to_bits(), reverse.log_intercept.to_bits());
    assert_eq!(forward.log_rmse_decades.to_bits(), reverse.log_rmse_decades.to_bits());

    p.window_min_v = 50.0;
    p.window_max_v = 60.0;
    assert_eq!(extract_branch(&acquisition(), &sweep, p).unwrap_err(), FetError::InsufficientWindow);
}

#[test]
fn source_roster_uniqueness_keeps_provenance_and_row_error_priority() {
    let a = acquisition();
    let p = settings();
    let mut ordered = samples();
    for (q, source) in ordered.iter_mut().zip([2, 8, 20, 67]) {
        q.source_row = source;
    }
    let baseline = extract_branch(&a, &ordered, p).unwrap();
    assert_eq!(baseline.all_source_rows, [2, 8, 20, 67]);
    let mut shuffled_ids = ordered.clone();
    shuffled_ids[0].source_row = 29;
    let actual = extract_branch(&a, &shuffled_ids, p).unwrap();
    assert_eq!(actual.all_source_rows, [29, 8, 20, 67]);
    assert_eq!(actual.log_slope_decades_per_v.to_bits(), baseline.log_slope_decades_per_v.to_bits());
    shuffled_ids[3].source_row = 29;
    assert!(matches!(extract_branch(&a, &shuffled_ids, p), Err(FetError::InvalidSample)));
    shuffled_ids[1].temperature_k = 0.0;
    assert!(matches!(extract_branch(&a, &shuffled_ids, p), Err(FetError::InvalidConditions)));
}

#[test]
fn long_current_plateaus_keep_each_point_in_semilog_regression() {
    let mut p = settings();
    p.criterion_a = 1.0;
    p.window_max_v = 1.0;
    let rows: Vec<_> = (0..=64).map(|i| Sample {
        source_row: i as usize + 2,
        temperature_k: 300.0,
        drain_voltage_v: 1.0,
        body_voltage_v: 0.0,
        gate_voltage_v: i as f64 / 64.0,
        drain_current_a: 2.0_f64.powi(i.clamp(20, 44) - 32),
    }).collect();
    let logs: Vec<_> = rows.iter().map(|s| s.drain_current_a.log10()).collect();
    let mean = logs.iter().sum::<f64>() / 65.0;
    let xx = rows.iter().map(|s| (s.gate_voltage_v - 0.5).powi(2)).sum::<f64>();
    let slope = rows.iter().zip(logs).map(|(s, log)| {
        (s.gate_voltage_v - 0.5) * (log - mean)
    }).sum::<f64>() / xx;
    let actual = extract_branch(&acquisition(), &rows, p).unwrap();
    assert_eq!(actual.log_slope_decades_per_v.to_bits(), slope.to_bits());
    assert_eq!(actual.criterion_source_rows, [34]);
    assert_eq!(actual.log_selected_source_rows, (2..=66).collect::<Vec<_>>());
    let mut descending = rows.clone();
    descending.reverse();
    for row in &mut descending {
        row.drain_current_a = -row.drain_current_a;
    }
    p.positive_current = false;
    p.criterion_a = -1.0;
    let actual = extract_branch(&acquisition(), &descending, p).unwrap();
    assert_eq!(actual.log_slope_decades_per_v.to_bits(), slope.to_bits());
    assert_eq!(actual.log_selected_source_rows, (2..=66).rev().collect::<Vec<_>>());
}

#[test]
fn subnormal_current_fraction_keeps_gate_interpolation_precision() {
    let far = 1e150_f64;
    let lo = 1e-150_f64;
    let criterion = f64::from_bits(lo.to_bits() + 1);
    let offset = criterion - lo;
    assert!((offset / far).is_subnormal());
    for sign in [1.0, -1.0] {
        let mut input = samples();
        input.truncate(3);
        for (row, (gate, current)) in input.iter_mut().zip([(-far, lo), (0.0, lo), (far, far)]) {
            row.gate_voltage_v = gate;
            row.drain_current_a = sign * current;
        }
        let p = Settings {
            criterion_a: sign * criterion,
            positive_current: sign > 0.0,
            window_min_v: -far,
            window_max_v: far,
            max_bracket_span_v: far,
            assumptions_accepted: true,
        };
        let forward = extract_branch(&acquisition(), &input, p).unwrap();
        input.reverse();
        let reverse = extract_branch(&acquisition(), &input, p).unwrap();
        // The exact correction factor, far/(far-lo), differs from 1
        // by about 1e-300, so the exact gate rounds to this offset.
        assert_eq!(forward.criterion_gate_voltage_v.to_bits(), offset.to_bits());
        assert_eq!(forward.criterion_gate_voltage_v.to_bits(), reverse.criterion_gate_voltage_v.to_bits());
        assert_eq!(forward.criterion_source_rows, [3, 4]);
        assert_eq!(reverse.criterion_source_rows, [4, 3]);
    }
}

#[test]
fn near_zero_criterion_preserves_opposite_gate_product_residual() {
    let mut s = samples();
    s.truncate(3);
    for (q, (gate, current)) in s.iter_mut().zip([(-2.0, 1.0), (7.0, 6.0), (8.0, 7.0)]) {
        q.gate_voltage_v = gate;
        q.drain_current_a = current;
    }
    let mut p = settings();
    p.window_min_v = -2.0;
    p.window_max_v = 8.0;
    p.max_bracket_span_v = 9.0;
    let rounded = 19.0_f64 / 9.0;
    for criterion in [f64::from_bits(rounded.to_bits() - 1), rounded,
                      f64::from_bits(rounded.to_bits() + 1)] {
        // Fused evaluation independently computes the residual of 9*c - 19.
        let expected = 9.0_f64.mul_add(criterion, -19.0) / 5.0;
        assert_ne!(expected, 0.0);
        for sign in [1.0, -1.0] {
            p.positive_current = sign > 0.0;
            p.criterion_a = sign * criterion;
            let mut sweep: Vec<_> = s.iter().map(|q| Sample {
                drain_current_a: sign * q.drain_current_a,
                ..*q
            }).collect();
            for _ in 0..2 {
                let got = extract_branch(&acquisition(), &sweep, p).unwrap();
                assert_eq!(got.criterion_gate_voltage_v.to_bits(), expected.to_bits());
                sweep.reverse();
            }
        }
    }
}

#[test]
fn flat_log_current_window_does_not_invent_slope_or_residual() {
    for count in [7, 39] {
        for sign in [1.0, -1.0] {
            let flat = 3e-8_f64;
            let mut branch: Vec<_> = (0..=count)
                .map(|i| Sample {
                    source_row: i + 2,
                    temperature_k: 300.0,
                    drain_voltage_v: 1.0,
                    body_voltage_v: 0.0,
                    gate_voltage_v: (i * i) as f64,
                    drain_current_a: if i == 0 { sign * 1e-8 } else { sign * flat },
                })
                .collect();
            let mut cfg = settings();
            cfg.criterion_a = sign * 1e-8;
            cfg.positive_current = sign > 0.0;
            cfg.window_min_v = 1.0;
            cfg.window_max_v = (count * count) as f64;
            for sweep in 0..2 {
                let result = extract_branch(&acquisition(), &branch, cfg).unwrap();
                assert_eq!(result.criterion_source_rows, [2]);
                let expected_rows: Vec<_> = if sweep == 0 {
                    (3..=count + 2).collect()
                } else {
                    (3..=count + 2).rev().collect()
                };
                assert_eq!(result.log_selected_source_rows, expected_rows);
                assert_eq!(result.log_intercept.to_bits(), flat.log10().to_bits());
                assert_eq!(result.log_slope_decades_per_v, 0.0);
                assert_eq!(result.log_rmse_decades.to_bits(), 0.0_f64.to_bits());
                branch.reverse();
            }
        }
    }
}

#[test]
fn narrow_nonflat_log_window_does_not_round_away_fit_residual() {
    let initial = 1e-4_f64;
    let start_log = initial.log10();
    // Find the first current whose rounded log differs instead of assuming
    // an exact ulp spacing of the current-to-log mapping on every platform.
    let last = (1..=128)
        .map(|step| f64::from_bits(initial.to_bits() + step))
        .find(|current| current.log10() > start_log)
        .unwrap();
    let delta = last.log10() - start_log;
    let mut rows = samples();
    rows.truncate(3);
    for (row, current) in rows.iter_mut().zip([initial, initial, last]) {
        row.drain_current_a = current;
    }
    let mut policy = settings();
    policy.criterion_a = last;
    let forward = extract_branch(&acquisition(), &rows, policy).unwrap();
    assert_eq!(forward.criterion_source_rows, vec![4]);
    assert_eq!(forward.log_selected_source_rows, vec![2, 3, 4]);
    let expected_rmse = delta / 18.0_f64.sqrt();
    assert_eq!(forward.log_slope_decades_per_v, delta * 0.5);
    assert!(
        (forward.log_rmse_decades - expected_rmse).abs() <= expected_rmse * 8.0 * f64::EPSILON,
        "observed {}, expected {}",
        forward.log_rmse_decades,
        expected_rmse
    );
    rows.reverse();
    let reverse = extract_branch(&acquisition(), &rows, policy).unwrap();
    assert_eq!(forward.log_rmse_decades.to_bits(), reverse.log_rmse_decades.to_bits());

    for row in &mut rows {
        row.drain_current_a *= -1.0;
    }
    policy.criterion_a *= -1.0;
    policy.positive_current = false;
    let negative = extract_branch(&acquisition(), &rows, policy).unwrap();
    assert_eq!(forward.log_rmse_decades.to_bits(), negative.log_rmse_decades.to_bits());
}

#[test]
fn subnormal_distance_products_preserve_criterion_crossing() {
    let g = 2.0_f64.powi(-496);
    let ulp = 2.0_f64.powi(-548);
    for k in 1..=512 {
        let positive_gate = f64::from_bits(g.to_bits() + k);
        let mut rows = [
            (-2.0*g, g),
            (positive_gate, f64::from_bits(g.to_bits() + 3)),
            (1.0, 0.01),
            (2.0, 0.1),
            (3.0, 1.0),
        ].into_iter().enumerate().map(|(row, (gate_voltage_v, drain_current_a))| Sample {
            source_row: row+2, temperature_k: 300.0, drain_voltage_v: 1.0,
            body_voltage_v: 0.0, gate_voltage_v, drain_current_a,
        }).collect::<Vec<_>>();
        let mut s = settings();
        s.criterion_a = f64::from_bits(g.to_bits() + 2);
        s.window_min_v = 1.0;
        // In units of ulp, the exact rational voltage is
        // (2*(2^52+k)-2^53)/3 = 2*k/3. Rescaling is exact and normal.
        let expected = ((2*k) as f64 / 3.0) * ulp;
        for reverse in [false, true] {
            if reverse { rows.reverse(); }
            let found = extract_branch(&acquisition(), &rows, s).unwrap();
            assert_eq!(found.criterion_gate_voltage_v.to_bits(), expected.to_bits(), "k={k} reverse={reverse}: got {:e} expected {:e}", found.criterion_gate_voltage_v, expected);
            assert_eq!(found.criterion_source_rows, if reverse { vec![3,2] } else { vec![2,3] });
        }
    }
}
