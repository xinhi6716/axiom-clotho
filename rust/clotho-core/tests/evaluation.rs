use clotho_core::evaluation::{
    grouped_kfold, regression_metrics, EvaluationError, Fold, MAX_GROUPED_ROWS, MAX_GROUPED_SPLITS,
};
use std::collections::{BTreeMap, BTreeSet};

fn close(actual: f64, expected: f64) {
    let tolerance = expected.abs().max(1.0) * 1e-12;
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual:?} differs from {expected:?}"
    );
}

fn labels(values: &[&str]) -> Vec<String> {
    values.iter().map(|value| value.to_string()).collect()
}

fn assert_partition(groups: &[String], folds: &[Fold]) {
    let mut test_counts = vec![0; groups.len()];
    let mut train_counts = vec![0; groups.len()];
    for fold in folds {
        assert!(!fold.train_indices.is_empty());
        assert!(!fold.test_indices.is_empty());
        let train: BTreeSet<_> = fold.train_indices.iter().copied().collect();
        let test: BTreeSet<_> = fold.test_indices.iter().copied().collect();
        assert_eq!(train.len(), fold.train_indices.len());
        assert_eq!(test.len(), fold.test_indices.len());
        assert!(train.is_disjoint(&test));
        assert_eq!(
            train.union(&test).copied().collect::<Vec<_>>(),
            (0..groups.len()).collect::<Vec<_>>()
        );
        assert!(fold.train_indices.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(fold.test_indices.windows(2).all(|pair| pair[0] < pair[1]));
        let train_groups: BTreeSet<_> = train.iter().map(|&row| &groups[row]).collect();
        let test_groups: BTreeSet<_> = test.iter().map(|&row| &groups[row]).collect();
        assert!(train_groups.is_disjoint(&test_groups));
        for &row in &fold.test_indices {
            test_counts[row] += 1;
        }
        for &row in &fold.train_indices {
            train_counts[row] += 1;
        }
    }
    assert!(test_counts.iter().all(|&count| count == 1));
    assert!(train_counts.iter().all(|&count| count == folds.len() - 1));
}

#[test]
fn regression_metrics_match_hand_calculation() {
    let metrics = regression_metrics(&[3.0, -0.5, 2.0, 7.0], &[2.5, 0.0, 2.0, 8.0]).unwrap();
    close(metrics.mae, 0.5);
    close(metrics.rmse, 0.375_f64.sqrt());
    close(metrics.r2.unwrap(), 1.0 - 1.5 / 29.1875);
}

#[test]
fn perfect_predictions_and_negative_r2() {
    let perfect = regression_metrics(&[-2.0, 0.0, 2.0], &[-2.0, 0.0, 2.0]).unwrap();
    assert_eq!(perfect.mae, 0.0);
    assert_eq!(perfect.rmse, 0.0);
    assert_eq!(perfect.r2, Some(1.0));
    close(
        regression_metrics(&[0.0, 2.0], &[4.0, 4.0])
            .unwrap()
            .r2
            .unwrap(),
        -9.0,
    );
}

#[test]
fn constant_and_singleton_targets_have_no_r2() {
    for (truth, prediction) in [
        (vec![3.0, 3.0], vec![3.0, 3.0]),
        (vec![3.0, 3.0], vec![1.0, 5.0]),
        (vec![7.0], vec![6.0]),
        (vec![-0.0, 0.0], vec![1.0, 1.0]),
    ] {
        assert_eq!(regression_metrics(&truth, &prediction).unwrap().r2, None);
    }
}

#[test]
fn regression_rejects_empty_mismatched_and_nonfinite_inputs() {
    assert_eq!(regression_metrics(&[], &[]), Err(EvaluationError::Empty));
    assert_eq!(regression_metrics(&[], &[1.0]), Err(EvaluationError::Shape));
    assert_eq!(
        regression_metrics(&[1.0], &[1.0, 2.0]),
        Err(EvaluationError::Shape)
    );
    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            regression_metrics(&[invalid], &[1.0]),
            Err(EvaluationError::NonFinite)
        );
        assert_eq!(
            regression_metrics(&[1.0], &[invalid]),
            Err(EvaluationError::NonFinite)
        );
    }
}

#[test]
fn large_errors_do_not_overflow_from_squaring() {
    let metrics = regression_metrics(&[-f64::MAX, f64::MAX], &[0.0, 0.0]).unwrap();
    assert_eq!(metrics.mae, f64::MAX);
    assert_eq!(metrics.rmse, f64::MAX);
    close(metrics.r2.unwrap(), 0.0);
    let constant = regression_metrics(&[f64::MAX, f64::MAX], &[0.0, 0.0]).unwrap();
    assert_eq!(constant.rmse, f64::MAX);
    assert_eq!(constant.r2, None);
}

#[test]
fn an_overflowing_raw_residual_can_have_finite_aggregate_metrics() {
    let metrics = regression_metrics(
        &[-f64::MAX, f64::MAX, -f64::MAX, f64::MAX],
        &[f64::MAX, f64::MAX, -f64::MAX, f64::MAX],
    )
    .unwrap();
    assert_eq!(metrics.mae, f64::MAX * 0.5);
    assert_eq!(metrics.rmse, f64::MAX);
    close(metrics.r2.unwrap(), 0.0);
}

#[test]
fn small_variation_survives_a_large_offset() {
    let base = 1e16;
    let metrics = regression_metrics(&[base, base + 2.0], &[base, base]).unwrap();
    close(metrics.mae, 1.0);
    close(metrics.rmse, 2.0_f64.sqrt());
    close(metrics.r2.unwrap(), -1.0);
}

#[test]
fn tiny_values_do_not_disappear_from_squaring() {
    let metrics = regression_metrics(&[-1e-200, 1e-200], &[0.0, 0.0]).unwrap();
    assert_eq!(metrics.mae, 1e-200);
    assert_eq!(metrics.rmse, 1e-200);
    close(metrics.r2.unwrap(), 0.0);
    let tiny = f64::from_bits(1);
    let metrics = regression_metrics(&[-tiny, tiny], &[0.0, 0.0]).unwrap();
    assert_eq!(metrics.mae, tiny);
    assert_eq!(metrics.rmse, tiny);
    close(metrics.r2.unwrap(), 0.0);
}

#[test]
fn unrepresentable_results_and_normalization_fail_explicitly() {
    assert_eq!(
        regression_metrics(&[f64::MAX], &[-f64::MAX]),
        Err(EvaluationError::NumericOverflow)
    );
    assert_eq!(
        regression_metrics(&[0.0, 1e-200], &[1e200, 1e200]),
        Err(EvaluationError::NumericOverflow)
    );
    assert_eq!(
        regression_metrics(&[0.0, 0.0], &[f64::MAX, f64::from_bits(1)]),
        Err(EvaluationError::NumericOverflow)
    );
    assert_eq!(
        regression_metrics(&[0.0, 0.0], &[f64::from_bits(1), 0.0]),
        Err(EvaluationError::NumericOverflow)
    );
}

#[test]
fn ordinary_values_match_an_independent_direct_reference() {
    let mut state = 12345_u64;
    for count in 2..40 {
        let mut truth = Vec::new();
        let mut predictions = Vec::new();
        for _ in 0..count {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let value = ((state >> 32) % 100_000) as f64 / 100.0 - 500.0;
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let error = ((state >> 32) % 1_000) as f64 / 10.0 - 50.0;
            truth.push(value);
            predictions.push(value + error);
        }
        let mean = truth.iter().sum::<f64>() / count as f64;
        let absolute_error = truth
            .iter()
            .zip(&predictions)
            .map(|(a, b)| (a - b).abs())
            .sum::<f64>();
        let squared_error = truth
            .iter()
            .zip(&predictions)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>();
        let total_variation = truth
            .iter()
            .map(|value| (value - mean).powi(2))
            .sum::<f64>();
        let metrics = regression_metrics(&truth, &predictions).unwrap();
        close(metrics.mae, absolute_error / count as f64);
        close(metrics.rmse, (squared_error / count as f64).sqrt());
        close(metrics.r2.unwrap(), 1.0 - squared_error / total_variation);
    }
}

#[test]
fn uneven_groups_are_greedily_balanced_without_leakage() {
    let groups = labels(&[
        "a", "a", "a", "a", "a", "b", "b", "b", "b", "c", "c", "c", "d", "d", "e",
    ]);
    let folds = grouped_kfold(&groups, 3).unwrap();
    assert_partition(&groups, &folds);
    assert_eq!(
        folds
            .iter()
            .map(|fold| fold.test_indices.len())
            .collect::<Vec<_>>(),
        vec![5, 5, 5]
    );
    assert_eq!(folds[0].test_indices, vec![0, 1, 2, 3, 4]);
    assert_eq!(folds[1].test_indices, vec![5, 6, 7, 8, 14]);
    assert_eq!(folds[2].test_indices, vec![9, 10, 11, 12, 13]);
}

#[test]
fn equal_size_ties_use_labels_then_fold_indices() {
    let groups = labels(&["d", "b", "a", "c", "d", "a", "c", "b"]);
    let folds = grouped_kfold(&groups, 2).unwrap();
    assert_partition(&groups, &folds);
    assert_eq!(folds[0].test_indices, vec![2, 3, 5, 6]);
    assert_eq!(folds[1].test_indices, vec![0, 1, 4, 7]);
    for _ in 0..10 {
        assert_eq!(grouped_kfold(&groups, 2).unwrap(), folds);
    }
}

#[test]
fn group_assignment_is_stable_under_row_reordering() {
    fn assignments(groups: &[String], folds: &[Fold]) -> BTreeMap<String, usize> {
        folds
            .iter()
            .enumerate()
            .flat_map(|(fold, indices)| {
                indices
                    .test_indices
                    .iter()
                    .map(move |&row| (groups[row].clone(), fold))
            })
            .collect()
    }
    let groups = labels(&["z", "a", "z", "b", "a", "z", "c", "b", "d"]);
    let folds = grouped_kfold(&groups, 3).unwrap();
    let mut reversed = groups.clone();
    reversed.reverse();
    let reversed_folds = grouped_kfold(&reversed, 3).unwrap();
    assert_partition(&reversed, &reversed_folds);
    assert_eq!(
        assignments(&groups, &folds),
        assignments(&reversed, &reversed_folds)
    );
}

#[test]
fn one_fold_per_group_and_empty_labels_are_supported() {
    let groups = labels(&["", "A", "a", "", "A"]);
    let folds = grouped_kfold(&groups, 3).unwrap();
    assert_partition(&groups, &folds);
    for fold in folds {
        let group = &groups[fold.test_indices[0]];
        assert!(fold.test_indices.iter().all(|&row| &groups[row] == group));
    }
}

#[test]
fn dominant_group_remains_indivisible() {
    let mut groups = vec!["large".to_string(); 100];
    groups.extend(labels(&["b", "c", "d"]));
    let folds = grouped_kfold(&groups, 3).unwrap();
    assert_partition(&groups, &folds);
    assert_eq!(folds[0].test_indices.len(), 100);
    assert_eq!(folds[1].test_indices.len(), 2);
    assert_eq!(folds[2].test_indices.len(), 1);
}

#[test]
fn invalid_grouped_fold_requests_fail() {
    assert_eq!(grouped_kfold(&[], 2), Err(EvaluationError::Empty));
    let groups = labels(&["a", "a", "b"]);
    for splits in [0, 1] {
        assert_eq!(
            grouped_kfold(&groups, splits),
            Err(EvaluationError::InvalidSplits)
        );
    }
    for splits in [3, 4] {
        assert_eq!(
            grouped_kfold(&groups, splits),
            Err(EvaluationError::InsufficientGroups)
        );
    }
    assert_eq!(
        grouped_kfold(&labels(&["a"]), 2),
        Err(EvaluationError::InsufficientGroups)
    );
}

#[test]
fn grouped_folds_reject_excessive_materialized_output() {
    let too_many_rows = vec!["same".to_string(); MAX_GROUPED_ROWS + 1];
    assert_eq!(
        grouped_kfold(&too_many_rows, 2),
        Err(EvaluationError::Capacity)
    );
    let groups: Vec<_> = (0..=MAX_GROUPED_SPLITS)
        .map(|row| row.to_string())
        .collect();
    for splits in [MAX_GROUPED_SPLITS + 1, usize::MAX] {
        assert_eq!(
            grouped_kfold(&groups, splits),
            Err(EvaluationError::Capacity)
        );
    }
}

#[test]
fn grouped_folds_accept_inclusive_capacity_limits() {
    let groups: Vec<_> = (0..MAX_GROUPED_ROWS)
        .map(|row| (row % MAX_GROUPED_SPLITS).to_string())
        .collect();
    let folds = grouped_kfold(&groups, MAX_GROUPED_SPLITS).unwrap();
    assert_eq!(folds.len(), MAX_GROUPED_SPLITS);
    assert_eq!(
        folds
            .iter()
            .map(|fold| fold.train_indices.len() + fold.test_indices.len())
            .sum::<usize>(),
        MAX_GROUPED_ROWS * MAX_GROUPED_SPLITS
    );
    assert_partition(&groups, &folds);
}

#[test]
fn generated_group_shapes_preserve_all_partition_invariants() {
    for number_of_groups in 2..15 {
        let mut groups = Vec::new();
        for group in 0..number_of_groups {
            for _ in 0..(group * 7 + 3) % 11 + 1 {
                groups.push(format!("group-{group}"));
            }
        }
        for splits in 2..=number_of_groups {
            let folds = grouped_kfold(&groups, splits).unwrap();
            assert_partition(&groups, &folds);
            assert_eq!(grouped_kfold(&groups, splits).unwrap(), folds);
        }
    }
}

#[test]
fn rmse_only_is_not_invalidated_by_unrelated_r2_overflow() {
    use clotho_core::evaluation::regression_rmse;
    let y = [0.0, 1e-200];
    let p = [1.0, 1.0];
    assert_eq!(
        regression_metrics(&y, &p),
        Err(EvaluationError::NumericOverflow)
    );
    assert_eq!(regression_rmse(&y, &p).unwrap(), 1.0);
    assert_eq!(regression_rmse(&[], &[]), Err(EvaluationError::Empty));
    assert_eq!(regression_rmse(&[1.0], &[]), Err(EvaluationError::Shape));
    assert_eq!(
        regression_rmse(&[f64::NAN], &[0.0]),
        Err(EvaluationError::NonFinite)
    );
    assert_eq!(
        regression_rmse(&[f64::MAX], &[-f64::MAX]),
        Err(EvaluationError::NumericOverflow)
    );
}

#[test]
fn many_equal_load_ties_remain_lexical_with_shuffled_singleton_groups() {
    let groups: Vec<_> = (0..MAX_GROUPED_ROWS)
        .map(|i| format!("device-{:05}", (i * 331) % MAX_GROUPED_ROWS))
        .collect();
    let folds = grouped_kfold(&groups, MAX_GROUPED_SPLITS).unwrap();
    for (fold, result) in folds.iter().enumerate() {
        assert_eq!(
            result.test_indices.len(),
            MAX_GROUPED_ROWS / MAX_GROUPED_SPLITS
        );
        assert_eq!(
            result.train_indices.len(),
            MAX_GROUPED_ROWS - result.test_indices.len()
        );
        for &row in &result.test_indices {
            assert_eq!((row * 331) % MAX_GROUPED_ROWS % MAX_GROUPED_SPLITS, fold);
        }
        assert!(result.test_indices.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(result.train_indices.windows(2).all(|pair| pair[0] < pair[1]));
    }
}

#[test]
fn rms_only_streaming_preserves_overflow_rescue_and_tiny_error_refusal() {
    use clotho_core::evaluation::regression_rmse;
    let mut truth = [0.0; 16];
    let mut predictions = [0.0; 16];
    truth[0] = f64::MAX;
    predictions[0] = -f64::MAX;
    assert_eq!(
        regression_rmse(&truth, &predictions).unwrap().to_bits(),
        (f64::MAX * 0.5).to_bits()
    );

    // The rescued wide error incurs a common halving factor. A distinct
    // minimum subnormal elsewhere must not silently disappear under it.
    truth[15] = f64::from_bits(1);
    assert_eq!(
        regression_rmse(&truth, &predictions),
        Err(EvaluationError::NumericOverflow)
    );
    assert_eq!(
        regression_rmse(&[-0.0, 0.0], &[0.0, -0.0])
            .unwrap()
            .to_bits(),
        0
    );
}

#[test]
fn grouped_split_complements_preserve_input_order_at_run_boundaries() {
    let groups = ["b", "a", "c", "a", "b", "d", "a", "d", "e", "e", "e", "e"]
        .map(str::to_owned);
    let pair = grouped_kfold(&groups, 2).unwrap();
    assert_eq!(pair[0].train_indices, pair[1].test_indices);
    assert_eq!(pair[1].train_indices, pair[0].test_indices);
    assert_partition(&groups, &pair);
    let folds = grouped_kfold(&groups, 3).unwrap();
    assert_eq!(folds[0].test_indices, [8, 9, 10, 11]);
    assert_eq!(folds[0].train_indices, [0, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(folds[1].test_indices, [1, 2, 3, 6]);
    assert_eq!(folds[1].train_indices, [0, 4, 5, 7, 8, 9, 10, 11]);
    assert_eq!(folds[2].test_indices, [0, 4, 5, 7]);
    assert_eq!(folds[2].train_indices, [1, 2, 3, 6, 8, 9, 10, 11]);
}

#[test]
fn streaming_regression_keeps_shifted_target_halving_and_loss_detection() {
    // The target shift MAX - (-MAX) overflows directly; forecast errors
    // remain finite at their original scale.
    let maximum = f64::MAX;
    let target = [-maximum, maximum];
    let metrics = regression_metrics(&target, &[-maximum * 0.5, maximum * 0.5]).unwrap();
    assert_eq!(metrics.mae.to_bits(), (maximum * 0.5).to_bits());
    assert_eq!(metrics.rmse.to_bits(), (maximum * 0.5).to_bits());
    assert_eq!(metrics.r2, Some(0.75));

    // Common halving forced by one row may not silently erase the smallest
    // represented residual of a different row.
    assert_eq!(
        regression_metrics(&[maximum, 0.0], &[-maximum, f64::from_bits(1)]),
        Err(EvaluationError::NumericOverflow)
    );
}

#[test]
fn split_groups_merge_noncontiguous_runs_with_lexical_and_row_order_intact() {
    let block = ["b", "b", "", "", "A", "A", "b", "", "a", "a", "", "A"];
    let groups = labels(&block.repeat(12));
    let folds = grouped_kfold(&groups, 3).unwrap();
    assert_partition(&groups, &folds);
    // Loads are assigned for "", "A", "b", then "a"; the first lightest
    // fold among the tied loads of 36 is fold 1.
    for (fold, expected) in folds
        .iter()
        .zip([&[2, 3, 7, 10][..], &[4, 5, 8, 9, 11], &[0, 1, 6]])
    {
        let rows: Vec<_> = (0..12)
            .flat_map(|i| expected.iter().map(move |j| i * block.len() + j))
            .collect();
        assert_eq!(fold.test_indices, rows);
    }
}

#[test]
fn rmse_direct_subtraction_preserves_subnormals_and_rejects_range_loss() {
    use clotho_core::evaluation::regression_rmse;

    let tiny = f64::from_bits(1);
    let next = f64::from_bits(2);
    assert_eq!(
        regression_rmse(&[next, -tiny, -0.0], &[tiny, -next, 0.0])
            .unwrap()
            .to_bits(),
        1
    );
    assert_eq!(
        regression_rmse(&[1e308, tiny], &[0.0, 0.0]),
        Err(EvaluationError::NumericOverflow)
    );

    // The overflowed difference triggers half scaling for every pair.
    // It succeeds when the aggregate remains representable, but must not
    // erase a subnormal residual from another row.
    let max = f64::MAX;
    let mut target = [max, 0.0, 0.0, 0.0, 0.0];
    let predictions = [-max, 0.0, 0.0, 0.0, 0.0];
    let value = regression_rmse(&target, &predictions).unwrap();
    assert!(value.is_finite() && value > max * 0.8);
    target[4] = tiny;
    assert_eq!(
        regression_rmse(&target, &predictions),
        Err(EvaluationError::NumericOverflow)
    );
}

#[test]
fn equal_size_groups_use_lexical_round_robin_above_and_below_heap_cutoff() {
    // Unequivocal bytewise lexical order, including empty and Unicode keys.
    let names = ["", "A", "a", "aa", "b", "c", "d", "e", "f", "g", "é", "晶"];
    let groups: Vec<_> = (0..3 * names.len())
        .map(|i| names[(i * 5 + i / names.len()) % names.len()].to_owned())
        .collect();
    for splits in [2, 3, 8, 9, 12] {
        let folds = grouped_kfold(&groups, splits).unwrap();
        assert_partition(&groups, &folds);
        for (fold_index, fold) in folds.iter().enumerate() {
            let expected: Vec<_> = groups
                .iter()
                .enumerate()
                .filter_map(|(i, label)| {
                    let order = names.iter().position(|name| *name == label).unwrap();
                    (order % splits == fold_index).then_some(i)
                })
                .collect();
            assert_eq!(fold.test_indices, expected);
        }
    }
}

#[test]
fn unit_residual_scale_rmse_matches_full_metric_at_signed_zero_and_subnormal() {
    let y = [-0.0, 0.0, 0.0, 0.5, 0.125];
    let predictions = [0.0, 1.0, f64::from_bits(1), -0.5, 0.25];
    let expected = clotho_core::evaluation::regression_metrics(&y, &predictions).unwrap().rmse;
    let actual = clotho_core::evaluation::regression_rmse(&y, &predictions).unwrap();
    assert_eq!(actual.to_bits(), expected.to_bits());
    let reversed = clotho_core::evaluation::regression_rmse(&predictions, &y).unwrap();
    assert_eq!(reversed.to_bits(), expected.to_bits());
}

#[test]
fn r2_preserves_one_ulp_normalized_square_loss_when_physical_scales_match() {
    // SST = 4; residuals are 2, 2^-25, 0 and 0, hence
    // SSE = 4 + 2^-50 and true R² = -2^-52. A sqrt followed
    // by squaring rounds the normalized squared ratio to exactly one.
    let delta = 2.0_f64.powi(-25);
    for exponent in [-800, 0, 800] {
        let unit = 2.0_f64.powi(exponent);
        let truth = [-unit, -unit, unit, unit];
        let forecast = [unit, (-1.0 + delta) * unit, unit, unit];
        let score = regression_metrics(&truth, &forecast).unwrap();
        assert_eq!(score.r2, Some(-f64::EPSILON), "units 2^{exponent}");
        assert_eq!(score.rmse, unit);
        let tie = regression_metrics(&truth, &[unit, -unit, unit, unit]).unwrap();
        assert_eq!(tie.r2, Some(0.0), "units 2^{exponent}");
    }
}

#[test]
fn r2_preserves_small_gain_and_exact_zero_at_matching_scale() {
    let delta = 2.0_f64.powi(-25);
    let truth = [-1.0, -1.0, 1.0, 1.0, delta, -delta];
    let forecast = [1.0, -1.0, 1.0, 1.0, delta, -delta];
    // SST = 4 + 2δ² and SSE = 4, so the normalized surplus is
    // δ² / 2. Physical errors and target spread both have scale 2.
    let surplus = delta * delta / 2.0;
    assert_eq!(
        regression_metrics(&truth, &forecast).unwrap().r2,
        Some(surplus / (1.0 + surplus)),
    );
    let exact_tie_forecast = [1.0, -1.0, 1.0, 1.0, 0.0, 0.0];
    assert_eq!(
        regression_metrics(&truth, &exact_tie_forecast).unwrap().r2,
        Some(0.0),
    );
}

#[test]
fn subnormal_rmse_rounds_a_true_halfway_case_to_even() {
    use clotho_core::evaluation::regression_rmse;
    let y = [0.0; 4];
    let predicted = [2, 2, 12, 37].map(f64::from_bits);
    // 4 * sum(error^2) == n * (2 * 19 + 1)^2 at the
    // midpoint between lattice points 19 (odd) and 20 (even).
    assert_eq!(regression_rmse(&y, &predicted).unwrap().to_bits(), 20);
    assert_eq!(regression_metrics(&y, &predicted).unwrap().rmse.to_bits(), 20);
}

#[test]
fn subnormal_rmse_matches_independent_integer_square_root_oracle() {
    use clotho_core::evaluation::regression_rmse;

    fn integer_sqrt(value: u128) -> u128 {
        if value < 2 {
            return value;
        }
        // Newton iteration, starting above the root.
        let mut root = 1_u128 << ((128 - value.leading_zeros() + 1) / 2);
        loop {
            let next = (root + value / root) / 2;
            if next >= root {
                return root;
            }
            root = next;
        }
    }

    let upper = f64::MIN_POSITIVE.to_bits() - 1;
    let mut seed = 0x13a2_d85a_95e2_d1ac_u64;
    for case in 0..3_072 {
        let n = 2 + case % 17;
        let mask = if case % 2 == 0 { 63 } else { upper };
        let units: Vec<_> = (0..n).map(|row| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            if row == 0 { mask } else { seed & mask }
        }).collect();
        let sum: u128 = units.iter().map(|&unit| u128::from(unit).pow(2)).sum();
        let floor = integer_sqrt(sum / n as u128);
        let threshold = n as u128 * (4 * floor * (floor + 1) + 1);
        let expected = (floor + u128::from(
            4 * sum > threshold || (4 * sum == threshold && floor % 2 != 0)
        )) as u64;

        // Keep actual values equal, nonzero and comparable to the residual,
        // to exercise exact subtraction on both sides of the zero origin.
        let actual = vec![f64::from_bits(63); n];
        let predicted: Vec<f64> = units.iter().enumerate().map(|(j, &unit)| {
            if j % 2 == 0 { actual[0] - f64::from_bits(unit) } else { actual[0] + f64::from_bits(unit) }
        }).collect();
        assert_eq!(regression_rmse(&actual, &predicted).unwrap().to_bits(), expected, "case {case}");
        assert_eq!(regression_metrics(&actual, &predicted).unwrap().rmse.to_bits(), expected, "case {case}");
    }

    // Exact 2.5 rounds down to an even integer; a nonzero 0.5 still
    // is an output underflow rather than a reported perfect model.
    assert_eq!(regression_rmse(&[0.0; 4], &[2, 2, 4, 1].map(f64::from_bits)).unwrap().to_bits(), 2);
    assert_eq!(
        regression_rmse(&[0.0; 4], &[0, 0, 0, 1].map(f64::from_bits)),
        Err(EvaluationError::NumericOverflow)
    );
    let largest = f64::from_bits(upper);
    assert_eq!(regression_rmse(&[0.0; 3], &[largest; 3]).unwrap().to_bits(), upper);
}

#[test]
fn subnormal_r2_preserves_a_signed_near_tie_with_unchanged_physical_metrics() {
    let k = 1_u64 << 49;
    let truth = [0.0, f64::from_bits(2 * k)];
    let slightly_worse = [-f64::from_bits(k + 1), f64::from_bits(k + 1)];
    let tie = [-f64::from_bits(k), f64::from_bits(k)];
    let loss = regression_metrics(&truth, &slightly_worse).unwrap();
    let equal = regression_metrics(&truth, &tie).unwrap();
    // SST=2k², SSE=2k²+2 or 2k², all in lattice-square units.
    assert_eq!(loss.r2, Some(-2.0_f64.powi(-98)));
    assert_eq!(equal.r2, Some(0.0));
    assert_eq!(loss.mae.to_bits(), k);
    assert_eq!(loss.rmse.to_bits(), k);
    assert_eq!((loss.mae, loss.rmse), (equal.mae, equal.rmse));
    assert_eq!(regression_metrics(&[truth[1], truth[0]],
                                  &[slightly_worse[1], slightly_worse[0]]).unwrap(), loss);
}

#[test]
fn subnormal_r2_accepts_a_normal_absolute_origin_and_noninteger_target_mean() {
    let normal = f64::MIN_POSITIVE.to_bits();
    let at = |offset: i64| f64::from_bits((normal as i64 + offset) as u64);
    let truth = [at(-3), at(1), at(7)];
    let forecast = [at(-2), at(-1), at(9)];
    // Centered pairwise square total = 16 + 100 + 36 = 152.
    // n*SSE = 3*(1+4+4) = 27.
    assert_eq!(regression_metrics(&truth, &forecast).unwrap().r2, Some(125.0 / 152.0));
}
