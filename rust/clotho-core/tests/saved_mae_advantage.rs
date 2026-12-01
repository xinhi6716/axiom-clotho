use clotho_core::evaluation::{regression_metrics, EvaluationError};
use clotho_core::saved_comparison::{
    compare_saved_mae_advantage, CohortContract, SavedComparisonError, SavedRegressionSeries,
};
use std::cmp::Ordering;

const CONTRACT: CohortContract<'static> = CohortContract {
    cohort: "frozen-cells",
    target: "current",
    unit: "ampere",
    horizon: "end",
};

fn series<'a>(row_ids: &'a [&'a str], values: &'a [f64]) -> SavedRegressionSeries<'a> {
    SavedRegressionSeries { contract: CONTRACT, row_ids, values }
}

#[test]
fn resolves_tied_rounded_mae_with_exact_pairing() {
    let ids = ["a", "b"];
    let truth = [0.0, 0.0];
    let candidate = [1.0, 2.0];
    let baseline = [f64::from_bits(1.0_f64.to_bits() + 1), 2.0];
    assert_eq!(regression_metrics(&truth, &candidate).unwrap().mae,
               regression_metrics(&truth, &baseline).unwrap().mae);
    let result = compare_saved_mae_advantage(
        series(&ids, &truth), series(&ids, &candidate), series(&ids, &baseline)
    ).unwrap();
    assert_eq!(result.contract, CONTRACT);
    assert_eq!(result.n_rows, 2);
    assert_eq!(result.mae_advantage, f64::EPSILON / 2.0);
    assert_eq!(result.direction, Ordering::Greater);
}

#[test]
fn cancels_unrepresentable_row_errors_and_preserves_tiny_effect() {
    let ids = ["a", "b", "c"];
    let tiny = f64::from_bits(1);
    let max = f64::MAX;
    let truth = [max, -max, -0.0];
    let model = [max, max, 0.0];
    let baseline = [-max, -max, 2.0 * tiny];
    let run = |a, b| compare_saved_mae_advantage(
        series(&ids, &truth), series(&ids, a), series(&ids, b)
    ).unwrap();
    let positive = run(&model, &baseline);
    let negative = run(&baseline, &model);
    assert_eq!(positive.mae_advantage, tiny);
    assert_eq!(positive.direction, Ordering::Greater);
    assert_eq!(negative.mae_advantage, -tiny);
    assert_eq!(negative.direction, Ordering::Less);
}

#[test]
fn rounds_tiny_and_normal_halfway_cases_even_but_keeps_exact_sign() {
    let ids = ["a", "b"];
    let zeros = [0.0, 0.0];
    let tiny = f64::from_bits(1);
    for (predictions, expected) in [
        ([tiny, 0.0], 0.0),
        ([3.0 * tiny, 0.0], 2.0 * tiny),
        ([1.0, f64::from_bits(1.0_f64.to_bits() + 1)], 1.0),
        ([1.0, f64::from_bits(1.0_f64.to_bits() + 3)], f64::from_bits(1.0_f64.to_bits() + 2)),
        ([f64::from_bits(f64::MIN_POSITIVE.to_bits() - 1), f64::MIN_POSITIVE], f64::MIN_POSITIVE),
    ] {
        let result = compare_saved_mae_advantage(
            series(&ids, &zeros), series(&ids, &zeros), series(&ids, &predictions)
        ).unwrap();
        assert_eq!(result.mae_advantage.to_bits(), expected.to_bits());
        assert_eq!(result.direction, Ordering::Greater);
    }
    let tiny_first = [tiny, 0.0];
    let tiny_last = [0.0, tiny];
    let result = compare_saved_mae_advantage(
        series(&ids, &zeros), series(&ids, &tiny_first), series(&ids, &zeros)
    ).unwrap();
    assert_eq!(result.mae_advantage.to_bits(), 0);
    assert_eq!(result.direction, Ordering::Less);
    let exact_zero = compare_saved_mae_advantage(
        series(&ids, &zeros), series(&ids, &tiny_first), series(&ids, &tiny_last)
    ).unwrap();
    assert_eq!(exact_zero.mae_advantage.to_bits(), 0);
    assert_eq!(exact_zero.direction, Ordering::Equal);
}

#[test]
fn finite_mean_survives_overflowing_sum_but_out_of_range_mean_fails() {
    let max = f64::MAX;
    let ids = ["a", "b"];
    let truth = [max, max];
    let opposite_once = [-max, max];
    let okay = compare_saved_mae_advantage(
        series(&ids, &truth), series(&ids, &truth), series(&ids, &opposite_once)
    ).unwrap();
    assert_eq!(okay.mae_advantage, max);
    assert_eq!(compare_saved_mae_advantage(
        series(&ids, &truth), series(&ids, &truth), series(&ids, &[-max, -max])
    ), Err(SavedComparisonError::Numeric(EvaluationError::NumericOverflow)));
}

#[test]
fn strict_input_contract_is_checked_before_arithmetic() {
    let ids = ["a", "b"];
    let other_ids = ["b", "a"];
    let zeros = [0.0, 0.0];
    let default = series(&ids, &zeros);
    let changed = SavedRegressionSeries {
        contract: CohortContract { unit: "milliampere", ..CONTRACT },
        ..default
    };
    assert_eq!(compare_saved_mae_advantage(default, changed, default),
               Err(SavedComparisonError::ContractMismatch));
    assert_eq!(compare_saved_mae_advantage(default, series(&other_ids, &zeros), default),
               Err(SavedComparisonError::RowOrderMismatch));
    assert_eq!(compare_saved_mae_advantage(default, default, series(&ids, &[0.0, f64::NAN])),
               Err(SavedComparisonError::Numeric(EvaluationError::NonFinite)));
}

#[test]
fn maximum_supported_roster_handles_full_carry_without_panicking() {
    let n = clotho_core::saved_comparison::MAX_SAVED_ROWS;
    let keys: Vec<_> = (0..n).map(|k| format!("{k:05}")).collect();
    let ids: Vec<_> = keys.iter().map(String::as_str).collect();
    let truth = vec![f64::MAX; n];
    let opposite = vec![-f64::MAX; n];
    let result = compare_saved_mae_advantage(
        series(&ids, &truth), series(&ids, &opposite), series(&ids, &opposite),
    ).unwrap();
    assert_eq!(result.mae_advantage, 0.0);
    assert_eq!(result.direction, Ordering::Equal);
}
