use clotho_core::rram::*;
fn settings() -> Settings {
    Settings {
        max_bracket_span_v: 1.0,
        assumptions_accepted: true,
        by_condition: false,
    }
}
fn branch(state: State, cycle: &str, current: f64, row: usize) -> Branch {
    Branch {
        acquisition: Acquisition {
            batch: "B".into(),
            wafer: "W".into(),
            device: "D".into(),
            cycle: cycle.into(),
            replicate: cycle.into(),
            branch: format!("{state:?}"),
            state,
            condition: "C".into(),
            protocol: "P".into(),
        },
        conditions: Conditions {
            read_voltage_v: 1.0,
            temperature_k: 300.0,
            read_delay_s: 0.0,
        },
        samples: vec![Sample {
            source_row: row,
            voltage_v: 1.0,
            current_a: current,
        }],
    }
}
fn pair() -> Vec<Branch> {
    vec![
        branch(State::Hrs, "1", 0.01, 2),
        branch(State::Lrs, "1", 0.1, 3),
    ]
}
#[test]
fn signed_static_readpoints_and_reversed_interpolation() {
    let mut b = branch(State::Hrs, "1", 0.01, 2);
    b.samples = vec![
        Sample {
            source_row: 2,
            voltage_v: 1.5,
            current_a: 0.015,
        },
        Sample {
            source_row: 3,
            voltage_v: 0.5,
            current_a: 0.005,
        },
    ];
    let p = extract_branch(&b, settings()).unwrap();
    assert!((p.resistance_ohm - 100.0).abs() < 1e-12);
    assert_eq!(p.selected_source_rows, vec![2, 3]);
    assert_eq!(p.bracket_span_v, 1.0);
    b.conditions.read_voltage_v = -1.0;
    for s in &mut b.samples {
        s.voltage_v = -s.voltage_v;
        s.current_a = -s.current_a;
    }
    assert!((extract_branch(&b, settings()).unwrap().resistance_ohm - 100.0).abs() < 1e-12);
}
#[test]
fn readpoint_near_an_endpoint_is_accurate_in_both_sweep_directions() {
    let p = Settings {
        max_bracket_span_v: 2.0,
        ..settings()
    };
    for (lower_v, upper_v, expected_a) in [
        (-1.0, 0.1_f64, 1.271_617_073_437_677_7e-8),
        (-0.3, 1.0_f64, 8.550_177_112_501_204e-8),
    ] {
        // Read one representable voltage below the upper measured endpoint.
        // Current references use the exact binary64 inputs before rounding.
        let mut b = branch(State::Hrs, "1", 1e9, 2);
        b.conditions.read_voltage_v = f64::from_bits(upper_v.to_bits() - 1);
        b.samples[0].voltage_v = lower_v;
        b.samples.push(Sample {
            source_row: 3,
            voltage_v: upper_v,
            current_a: 1e-10,
        });

        let ascending = extract_branch(&b, p).unwrap();
        b.samples.reverse();
        let descending = extract_branch(&b, p).unwrap();
        assert!((ascending.current_a / expected_a - 1.0).abs() < 4.0 * f64::EPSILON);
        assert_eq!(ascending.current_a.to_bits(), descending.current_a.to_bits());
        assert_eq!(
            ascending.resistance_ohm.to_bits(),
            descending.resistance_ohm.to_bits()
        );
        assert_eq!(ascending.selected_source_rows, [2, 3]);
        assert_eq!(descending.selected_source_rows, [3, 2]);
        assert_eq!(ascending.all_source_rows, [2, 3]);
        assert_eq!(descending.all_source_rows, [3, 2]);
    }
}

#[test]
fn the_smaller_endpoint_weight_survives_a_wide_valid_bracket() {
    let mut b = branch(State::Hrs, "1", 1e-150, 2);
    b.conditions.read_voltage_v = 1e-150;
    b.samples[0].voltage_v = 0.0;
    b.samples.push(Sample {
        source_row: 3,
        voltage_v: 1e150,
        current_a: 1e150,
    });
    let p = Settings {
        max_bracket_span_v: 1e150,
        ..settings()
    };
    let a = extract_branch(&b, p).unwrap();
    b.samples.reverse();
    let d = extract_branch(&b, p).unwrap();
    assert!((a.current_a / 2e-150 - 1.0).abs() < 4.0 * f64::EPSILON);
    assert_eq!(a.current_a.to_bits(), d.current_a.to_bits());
    assert_eq!(
        (a.selected_source_rows, d.selected_source_rows),
        (vec![2, 3], vec![3, 2])
    );
}

#[test]
fn subnormal_weight_does_not_discard_precision_from_a_normal_read_current() {
    let edge = 1e-150_f64;
    let read = f64::from_bits(edge.to_bits() + 1);
    let expected = read - edge;
    let p = Settings {
        max_bracket_span_v: 1e150,
        ..settings()
    };
    for sign in [1.0, -1.0] {
        let mut b = branch(State::Hrs, "1", 0.0, 2);
        b.conditions.read_voltage_v = sign * read;
        b.samples[0].voltage_v = sign * edge;
        b.samples.push(Sample {
            source_row: 3,
            voltage_v: sign * 1e150,
            current_a: sign * 1e150,
        });
        for rows in [[2, 3], [3, 2]] {
            let point = extract_branch(&b, p).unwrap();
            // Exact represented-input interpolation rounds to read - edge.
            assert_eq!(point.current_a, sign * expected);
            assert_eq!(point.resistance_ohm, read / expected);
            assert_eq!(point.selected_source_rows, rows);
            b.samples.reverse();
        }
    }
}

#[test]
fn nonzero_rounding_residual_is_not_admitted_as_a_read_current() {
    for sign in [1.0, -1.0] {
        let mut b = branch(State::Hrs, "1", sign, 2);
        b.conditions.read_voltage_v = sign;
        b.samples[0].voltage_v = 0.0;
        b.samples.push(Sample {
            source_row: 3,
            voltage_v: sign * 3.0,
            current_a: sign * -2.0,
        });
        let p = Settings {
            max_bracket_span_v: 3.0,
            ..settings()
        };
        for _ in 0..2 {
            assert!(matches!(
                extract_branch(&b, p),
                Err(RramError::NumericalRange | RramError::InvalidCurrent)
            ));
            b.samples.reverse();
        }
        b.samples[1].current_a = sign * -1.75;
        assert!((extract_branch(&b, p).unwrap().current_a / sign - 1.0 / 12.0).abs() < 1e-15);
    }
}

#[test]
fn midpoint_that_interpolates_to_zero_current_remains_invalid() {
    let mut b = branch(State::Hrs, "1", -0.25, 2);
    b.samples[0].voltage_v = 0.5;
    b.samples.push(Sample {
        source_row: 3,
        voltage_v: 1.5,
        current_a: 0.25,
    });
    for _ in 0..2 {
        assert_eq!(
            extract_branch(&b, settings()).unwrap_err(),
            RramError::InvalidCurrent
        );
        b.samples.reverse();
    }
}

#[test]
fn medians_are_of_paired_ratios_not_ratio_of_medians() {
    let mut bs = pair();
    bs.extend([
        branch(State::Hrs, "2", 0.01, 4),
        branch(State::Lrs, "2", 0.001, 5),
    ]);
    let f = extract_cohort(&bs, settings()).unwrap().remove(0);
    assert_eq!(f.hrs_resistance_median_ohm, 100.0);
    assert_eq!(f.lrs_resistance_median_ohm, 505.0);
    assert_eq!(f.resistance_ratio_median, 5.05);
    assert_eq!(f.ratio_below_one_cycle_count, 1);
}
#[test]
fn rejects_incomplete_duplicate_states_and_reused_replicates() {
    let b = pair();
    assert_eq!(
        extract_cohort(&b[..1], settings()).unwrap_err(),
        RramError::MissingState
    );
    let mut bs = b.clone();
    let mut extra = branch(State::Hrs, "1", 0.01, 4);
    extra.acquisition.branch = "other".into();
    bs.push(extra);
    assert_eq!(
        extract_cohort(&bs, settings()).unwrap_err(),
        RramError::DuplicateState
    );
    let mut bs = b;
    let mut extra = branch(State::Hrs, "2", 0.01, 4);
    extra.acquisition.replicate = "1".into();
    bs.push(extra);
    assert_eq!(
        extract_cohort(&bs, settings()).unwrap_err(),
        RramError::ReplicateMismatch
    );
}
#[test]
fn fixed_global_identity_and_declared_conditions() {
    let mut bs = pair();
    bs[1].acquisition.wafer = "other".into();
    assert_eq!(
        extract_cohort(&bs, settings()).unwrap_err(),
        RramError::IdentityMismatch
    );
    let mut bs = pair();
    bs[1].conditions.temperature_k = 301.0;
    assert_eq!(
        extract_cohort(&bs, settings()).unwrap_err(),
        RramError::InvalidConditions
    );
    let mut bs = pair();
    bs[1].acquisition.replicate = "other".into();
    assert_eq!(
        extract_cohort(&bs, settings()).unwrap_err(),
        RramError::ReplicateMismatch
    );
}
#[test]
fn conditions_remain_separate_and_require_opt_in() {
    let mut bs = pair();
    let mut second = vec![
        branch(State::Hrs, "2", 0.02, 4),
        branch(State::Lrs, "2", 0.1, 5),
    ];
    for b in &mut second {
        b.acquisition.condition = "C2".into();
        b.conditions.temperature_k = 310.0;
    }
    bs.extend(second);
    assert_eq!(
        extract_cohort(&bs, settings()).unwrap_err(),
        RramError::IdentityMismatch
    );
    let mut p = settings();
    p.by_condition = true;
    let fs = extract_cohort(&bs, p).unwrap();
    assert_eq!(fs.len(), 2);
    assert_eq!(fs[0].resistance_ratio_median, 10.0);
    assert_eq!(fs[1].resistance_ratio_median, 5.0);
}
#[test]
fn rejects_nonmonotonic_duplicate_extrapolated_and_wide_branches() {
    let mut b = branch(State::Hrs, "1", 0.01, 2);
    b.samples.push(Sample {
        source_row: 3,
        voltage_v: 1.0,
        current_a: 0.02,
    });
    assert_eq!(
        extract_branch(&b, settings()).unwrap_err(),
        RramError::InvalidVoltageOrder
    );
    b.samples[1].voltage_v = 2.0;
    b.samples.push(Sample {
        source_row: 4,
        voltage_v: 0.5,
        current_a: 0.01,
    });
    assert_eq!(
        extract_branch(&b, settings()).unwrap_err(),
        RramError::InvalidVoltageOrder
    );
    b.samples.pop();
    b.conditions.read_voltage_v = 3.0;
    assert_eq!(
        extract_branch(&b, settings()).unwrap_err(),
        RramError::ReadVoltageNotBracketed
    );
    b.samples[0].voltage_v = 0.1;
    b.conditions.read_voltage_v = 1.0;
    assert_eq!(
        extract_branch(&b, settings()).unwrap_err(),
        RramError::BracketTooWide
    );
}
#[test]
fn rejects_invalid_current_numeric_range_source_rows_and_consent() {
    for i in [0.0, -0.01, f64::NAN, 1e-151] {
        let b = branch(State::Hrs, "1", i, 2);
        assert!(extract_branch(&b, settings()).is_err());
    }
    let mut bs = pair();
    bs[1].samples[0].source_row = 2;
    assert_eq!(
        extract_cohort(&bs, settings()).unwrap_err(),
        RramError::InvalidSample
    );
    let mut p = settings();
    p.assumptions_accepted = false;
    assert_eq!(
        extract_cohort(&pair(), p).unwrap_err(),
        RramError::InvalidSettings
    );
    let mut bs = pair();
    bs[0].conditions.read_voltage_v = 1e150;
    bs[1].conditions.read_voltage_v = 1e150;
    bs[0].samples[0].voltage_v = 1e150;
    bs[1].samples[0].voltage_v = 1e150;
    bs[0].samples[0].current_a = 1e-150;
    bs[1].samples[0].current_a = 1e150;
    assert!(extract_cohort(&bs, settings()).is_ok());
    // Change common read voltage, preserving declarations; ratios remain finite across the supported input range.
    bs[0].conditions.read_voltage_v = 1.0;
    bs[1].conditions.read_voltage_v = 1.0;
    bs[0].samples[0].voltage_v = 1.0;
    bs[1].samples[0].voltage_v = 1.0;
    assert!(extract_cohort(&bs, settings()).is_ok());
}
#[test]
fn rejects_unsafe_identifiers_and_empty_cohort() {
    let mut bs = pair();
    bs[0].acquisition.device = "=private".into();
    assert_eq!(
        extract_cohort(&bs, settings()).unwrap_err(),
        RramError::InvalidIdentity
    );
    assert_eq!(
        extract_cohort(&[], settings()).unwrap_err(),
        RramError::ResourceLimit
    );
}

#[test]
fn derived_resistance_overflow_is_rejected_after_interpolation() {
    let mut b = branch(State::Hrs, "1", 0.01, 2);
    b.conditions.read_voltage_v = 0.5e150;
    let tiny = 1e-150_f64;
    b.samples = vec![
        Sample {
            source_row: 2,
            voltage_v: 0.0,
            current_a: f64::from_bits(tiny.to_bits() + 1),
        },
        Sample {
            source_row: 3,
            voltage_v: 1e150,
            current_a: -tiny,
        },
    ];
    let mut p = settings();
    p.max_bracket_span_v = 1e150;
    assert_eq!(
        extract_branch(&b, p).unwrap_err(),
        RramError::NumericalRange
    );
}
#[test]
fn branch_permutation_preserves_paired_statistics_and_rows() {
    let a = pair();
    let mut b = a.clone();
    b.reverse();
    let x = extract_cohort(&a, settings()).unwrap();
    let y = extract_cohort(&b, settings()).unwrap();
    assert_eq!(x[0].resistance_ratio_median, y[0].resistance_ratio_median);
    assert_eq!(
        x[0].pairs[0].hrs.selected_source_rows,
        y[0].pairs[0].hrs.selected_source_rows
    );
    assert_eq!(
        x[0].pairs[0].lrs.selected_source_rows,
        y[0].pairs[0].lrs.selected_source_rows
    );
}
#[test]
fn extreme_finite_paired_resistance_ratio_remains_finite() {
    let mut b = pair();
    b[0].conditions.read_voltage_v = 1e150;
    b[1].conditions.read_voltage_v = 1e150;
    b[0].samples[0].voltage_v = 1e150;
    b[1].samples[0].voltage_v = 1e150;
    b[0].samples[0].current_a = 1e-150;
    b[1].samples[0].current_a = 1e150;
    assert!(extract_cohort(&b, settings()).is_ok());
    // One signed read voltage shared by a pair bounds its ratio at 1e300;
    // independently derived resistances may be large, but must remain finite.
    let f = extract_cohort(&b, settings()).unwrap();
    assert!(f[0].resistance_ratio_median.is_finite());
}

#[test]
fn paired_ratio_preserves_inversion_when_rounded_resistances_tie() {
    let low_current = 0.21_f64;
    let high_current = f64::from_bits(low_current.to_bits() + 1);
    for sign in [1.0, -1.0] {
        let mut rows = vec![
            branch(State::Hrs, "1", sign * high_current, 2),
            branch(State::Lrs, "1", sign * low_current, 3),
        ];
        for b in &mut rows {
            b.conditions.read_voltage_v = sign;
            b.samples[0].voltage_v = sign;
        }
        let result = extract_cohort(&rows, settings()).unwrap();
        let p = &result[0].pairs[0];
        assert_eq!(p.hrs.resistance_ohm, p.lrs.resistance_ohm);
        assert_eq!(p.resistance_ratio.to_bits(), 1.0_f64.to_bits() - 1);
        assert_eq!(result[0].ratio_below_one_cycle_count, 1);
    }
}

#[test]
fn constant_interpolation_cannot_manufacture_a_cycle_inversion() {
    let equal_current = 0.21_f64;
    for sign in [1.0, -1.0] {
        for reverse in [false, true] {
            let mut hrs = branch(State::Hrs, "1", sign * equal_current, 2);
            hrs.conditions.read_voltage_v = sign * 0.375;
            hrs.samples[0].voltage_v = 0.0;
            hrs.samples.push(Sample {
                source_row: 3,
                voltage_v: sign,
                current_a: sign * equal_current,
            });
            if reverse {
                hrs.samples.reverse();
            }
            let mut lrs = branch(State::Lrs, "1", sign * equal_current, 4);
            lrs.conditions.read_voltage_v = sign * 0.375;
            lrs.samples[0].voltage_v = lrs.conditions.read_voltage_v;
            let result = extract_cohort(&[hrs, lrs], settings()).unwrap();
            let pair = &result[0].pairs[0];
            assert_eq!(result[0].ratio_below_one_cycle_count, 0);
            assert_eq!(pair.resistance_ratio, 1.0);
            assert_eq!(pair.hrs.current_a.to_bits(), pair.lrs.current_a.to_bits());
            assert_eq!(
                pair.hrs.resistance_ohm.to_bits(),
                pair.lrs.resistance_ohm.to_bits()
            );
            assert_eq!(pair.hrs.bracket_span_v, 1.0);
            assert_eq!(pair.lrs.bracket_span_v, 0.0);
        }
    }
}

#[test]
fn readpoint_between_distinct_adjacent_currents_cannot_extrapolate() {
    let lower = f64::from_bits(0x3ff1_8072_e8f9_c859);
    let upper = f64::from_bits(0x3ff1_8072_e8f9_c85a);
    let offset = f64::from_bits(0x3f8d_071e_f258_3660);
    for polarity in [1.0, -1.0] {
        let mut b = branch(State::Hrs, "1", polarity * lower, 2);
        b.conditions.read_voltage_v = polarity * offset;
        b.samples[0].voltage_v = 0.0;
        b.samples.push(Sample {
            source_row: 3,
            voltage_v: polarity,
            current_a: polarity * upper,
        });
        // The exact weighted current lies closer to the endpoint at zero
        // voltage. Independent rounding of the products used to cross it.
        for ordering in [[2, 3], [3, 2]] {
            let point = extract_branch(&b, settings()).unwrap();
            assert_eq!(point.current_a.to_bits(), (polarity * lower).to_bits());
            assert_eq!(point.resistance_ohm.to_bits(), (offset / lower).to_bits());
            assert_eq!(point.selected_source_rows, ordering);
            assert_eq!(point.all_source_rows, ordering);
            b.samples.reverse();
        }
    }
}

#[test]
fn readpoint_lookup_preserves_literal_source_keys_and_error_precedence() {
    let mut b = branch(State::Hrs, "1", 0.01, 2);
    b.samples = [(17, 0.25), (2, 0.75), (usize::MAX, 1.25), (7, 1.75)]
        .into_iter()
        .map(|(source_row, voltage_v)| Sample {
            source_row,
            voltage_v,
            current_a: 0.01,
        })
        .collect();
    let between = extract_branch(&b, settings()).unwrap();
    assert_eq!(between.selected_source_rows, [2, usize::MAX]);
    assert_eq!(between.all_source_rows, [17, 2, usize::MAX, 7]);

    b.samples.reverse();
    let reversed = extract_branch(&b, settings()).unwrap();
    assert_eq!(reversed.selected_source_rows, [usize::MAX, 2]);
    assert_eq!(reversed.current_a.to_bits(), between.current_a.to_bits());

    for (v, selected) in [(0.25, 17), (1.25, usize::MAX), (1.75, 7)] {
        b.conditions.read_voltage_v = v;
        let exact = extract_branch(&b, settings()).unwrap();
        assert_eq!(exact.selected_source_rows, [selected]);
        assert_eq!(exact.bracket_span_v.to_bits(), 0);
    }
    b.conditions.read_voltage_v = 2.0;
    assert!(matches!(
        extract_branch(&b, settings()),
        Err(RramError::ReadVoltageNotBracketed)
    ));

    b.samples[1].voltage_v = b.samples[0].voltage_v;
    b.samples[3].source_row = b.samples[1].source_row;
    assert!(matches!(
        extract_branch(&b, settings()),
        Err(RramError::InvalidSample)
    ));
    b.samples[3].source_row = 17;
    assert!(matches!(
        extract_branch(&b, settings()),
        Err(RramError::InvalidVoltageOrder)
    ));
}

#[test]
fn paired_state_slots_keep_cycle_order_and_duplicate_priority() {
    let mut branches = vec![
        branch(State::Lrs, "02", 0.1, 2),
        branch(State::Hrs, "01", 0.01, 3),
        branch(State::Hrs, "02", 0.02, 4),
        branch(State::Lrs, "01", 0.2, 5),
    ];
    let features = extract_cohort(&branches, settings()).unwrap();
    let pairs = &features[0].pairs;
    assert_eq!(pairs[0].hrs.acquisition.cycle, "01");
    assert_eq!(pairs[0].lrs.selected_source_rows, [5]);
    assert_eq!(pairs[1].hrs.acquisition.cycle, "02");
    assert_eq!(pairs[1].lrs.selected_source_rows, [2]);

    let mut duplicate = branch(State::Lrs, "02", 0.1, 6);
    duplicate.acquisition.branch = "another LRS".into();
    branches.push(duplicate);
    branches.push(branch(State::Hrs, "03", f64::NAN, 7));
    assert!(matches!(
        extract_cohort(&branches, settings()),
        Err(RramError::DuplicateState)
    ));
    branches.truncate(3);
    assert!(matches!(
        extract_cohort(&branches, settings()),
        Err(RramError::MissingState)
    ));
}

#[test]
fn per_group_medians_remain_independent_across_changing_cycle_counts() {
    let mut branches = Vec::new();
    let mut source = 2;
    for (device, currents) in [
        ("a", vec![(0.125, 0.5), (0.25, 1.0), (0.5, 0.5)]),
        ("b", vec![(0.25, 0.5)]),
        ("c", vec![(0.125, 1.0), (0.25, 0.5)]),
    ] {
        for (i, (hrs, lrs)) in currents.into_iter().enumerate() {
            for (state, current) in [(State::Hrs, hrs), (State::Lrs, lrs)] {
                let mut b = branch(state, &i.to_string(), current, source);
                b.acquisition.device = device.into();
                branches.push(b);
                source += 1;
            }
        }
    }
    branches.reverse();
    let features = extract_cohort(&branches, settings()).unwrap();
    let actual: Vec<_> = features.iter().map(|f| (
        f.device.as_str(), f.pairs.len(), f.hrs_resistance_median_ohm,
        f.lrs_resistance_median_ohm, f.resistance_ratio_median,
    )).collect();
    assert_eq!(actual, [
        ("a", 3, 4.0, 2.0, 4.0),
        ("b", 1, 4.0, 2.0, 2.0),
        ("c", 2, 6.0, 1.5, 5.0),
    ]);
}

#[test]
fn cohort_keeps_literal_device_condition_order_with_reversed_cycle_acquisition_order() {
    let mut branches = Vec::new();
    for (i, (device, condition, cycle)) in [
        ("b", "aqueous", "01"), ("a", "β", "02"), ("a", "aqueous", "01"),
        ("a", "β", "03"),
    ].into_iter().enumerate() {
        for (side, current, offset) in [(State::Lrs, 0.5, 0), (State::Hrs, 0.25, 1)] {
            let mut b = branch(side, cycle, current, i * 2 + offset + 2);
            b.acquisition.device = device.into();
            b.acquisition.condition = condition.into();
            branches.push(b);
        }
    }
    let p = Settings { by_condition: true, ..settings() };
    let groups = extract_cohort(&branches, p).unwrap();
    let keys: Vec<_> = groups.iter().map(|g| (g.device.as_str(), g.condition.as_str(), g.pairs.len())).collect();
    assert_eq!(keys, [("a", "aqueous", 1), ("a", "β", 2), ("b", "aqueous", 1)]);
    assert_eq!(groups[1].pairs[0].hrs.acquisition.cycle, "02");
    assert_eq!(groups[1].pairs[1].hrs.acquisition.cycle, "03");
    branches[3].acquisition.condition = "mismatch".into();
    assert!(matches!(extract_cohort(&branches, p), Err(RramError::InvalidConditions)));
}

#[test]
fn cohort_source_index_promotion_keeps_cross_branch_duplicates_and_error_order() {
    let mut cohort = Vec::new();
    for i in 0..4 {
        let state = if i % 2 == 0 { State::Hrs } else { State::Lrs };
        let mut b = branch(state, &(i / 2).to_string(), 1.0 + i as f64, 2);
        b.samples = (0..256).map(|j| Sample {
            source_row: 2 + 256 * i + j,
            voltage_v: 0.5 + j as f64 / 255.0,
            current_a: 1.0 + i as f64,
        }).collect();
        cohort.push(b);
    }
    let valid = extract_cohort(&cohort, settings()).unwrap();
    assert_eq!(valid[0].pairs.len(), 2);
    cohort[3].samples[0].source_row = cohort[0].samples[1].source_row;
    assert!(matches!(extract_cohort(&cohort, settings()), Err(RramError::InvalidSample)));
    cohort[3].conditions.temperature_k = -1.0;
    assert!(matches!(extract_cohort(&cohort, settings()), Err(RramError::InvalidConditions)));
}

#[test]
fn opposite_currents_recover_finite_passive_readpoints_through_cancellation() {
    let up_one = f64::from_bits(1.0_f64.to_bits() + 1);
    let up_two = f64::from_bits(2.0_f64.to_bits() + 1);
    // The expected bits are rounded once from the rational of the represented
    // input tuples; test non-binary 1/3 weights as well as exact midpoints.
    let cases = [
        (0.0, 1.0, 2.0, up_one, -1.0, 0x3ca0_0000_0000_0000),
        (-1.0, 1.0, 3.0, up_one, -1.0, 0x3ca0_0000_0000_0000),
        (-1.0, 1.0, 2.0, up_two, -1.0, 0x3ca5_5555_5555_5555),
    ];
    let p = Settings { max_bracket_span_v: 4.0, ..settings() };
    for (lo, read, hi, low_current, high_current, bits) in cases {
        for sign in [1.0, -1.0] {
            let mut b = branch(State::Hrs, "1", sign * low_current, 2);
            b.conditions.read_voltage_v = sign * read;
            b.samples[0].voltage_v = sign * lo;
            b.samples.push(Sample {
                source_row: 3, voltage_v: sign * hi, current_a: sign * high_current,
            });
            let expected = f64::from_bits(bits);
            for rows in [[2, 3], [3, 2]] {
                let point = extract_branch(&b, p).unwrap();
                assert_eq!(point.current_a.to_bits(), (sign * expected).to_bits());
                assert_eq!(point.resistance_ohm, read / expected);
                assert_eq!(point.selected_source_rows, rows);
                b.samples.reverse();
            }
        }
    }
}

#[test]
fn exact_cancellation_sign_check_uses_original_voltage_offsets() {
    // Both rounded voltage offsets are 1e150, but the exact numerator is
    // -2e-150 and the current is about -1e-300. The read voltage is positive,
    // so this branch fails the passive sign criterion in both row orders.
    let mut b = branch(State::Hrs, "1", 1.0, 2);
    b.conditions.read_voltage_v = 1e-150;
    b.samples[0].voltage_v = -1e150;
    b.samples.push(Sample { source_row: 3, voltage_v: 1e150, current_a: -1.0 });
    let p = Settings { max_bracket_span_v: 1e150, ..settings() };
    // Preserve the independent exact span gate first.
    assert_eq!(extract_branch(&b, p).unwrap_err(), RramError::BracketTooWide);
    // Half-scale still loses the tiny offsets in both floating subtractions.
    b.samples[0].voltage_v = -0.5e150;
    b.samples[1].voltage_v = 0.5e150;
    for rows in [[2, 3], [3, 2]] {
        assert_eq!(extract_branch(&b, p).unwrap_err(), RramError::InvalidCurrent);
        for sample in &mut b.samples {
            sample.current_a = -sample.current_a;
        }
        let point = extract_branch(&b, p).unwrap();
        assert_eq!(point.current_a.to_bits(), 0x01b5_6e1f_c2f8_f359);
        assert_eq!(point.selected_source_rows, rows);
        for sample in &mut b.samples {
            sample.current_a = -sample.current_a;
        }
        b.samples.reverse();
    }
}
