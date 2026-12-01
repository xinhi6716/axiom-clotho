use clotho_core::saved_comparison::{
    compare_saved_grouped_mae_range, CohortContract, SavedComparisonError, SavedGroupMarginError,
    SavedGroupedMaeRange, SavedRegressionSeries,
};
use std::cmp::Ordering::{Equal, Greater, Less};

fn score<'a>(
    ids: &'a [&'a str], labels: &[&'a str], y: &'a [f64], m: &'a [f64], b: &'a [f64],
) -> Result<SavedGroupedMaeRange<'a>, SavedGroupMarginError> {
    let series = |values| SavedRegressionSeries {
        contract: CohortContract { cohort: "synthetic", target: "current", unit: "A", horizon: "4" },
        row_ids: ids,
        values,
    };
    compare_saved_grouped_mae_range(series(y), series(m), series(b), labels)
}

#[test]
fn compares_means_not_sums_and_keeps_first_exact_tie() {
    let ids = ["0", "1", "2", "3", "4", "5", "6"];
    let labels = ["a", "b", "a", "c", "a", "d", "d"];
    let r = score(&ids, &labels, &[0.0; 7], &[0.0; 7], &[2.0, 3.0, 2.0, 2.0, 2.0, 2.0, 4.0])
        .unwrap();
    assert_eq!((r.n_groups, r.n_rows), (4, 7));
    assert_eq!((r.worst.group, r.worst.n_rows, r.worst.tied_groups, r.worst.mae_advantage),
               ("a", 3, 2, Some(2.0)));
    assert_eq!((r.best.group, r.best.n_rows, r.best.tied_groups, r.best.mae_advantage),
               ("b", 1, 2, Some(3.0)));
}

#[test]
fn differentiates_rounding_ties_and_both_signs_at_zero() {
    let t = f64::from_bits(1);
    let model = [0.0, 0.0, 0.0, t, 0.0, 0.0];
    let baseline = [0.0, t, 0.0, 0.0, 0.0, 0.0];
    let r = score(
        &["0", "1", "2", "3", "4", "5"], &["zero", "pos", "pos", "neg", "neg", "neg"],
        &[0.0; 6], &model, &baseline,
    ).unwrap();
    assert_eq!((r.worst.group, r.worst.direction, r.worst.mae_advantage), ("neg", Less, Some(0.0)));
    assert_eq!((r.best.group, r.best.direction, r.best.mae_advantage), ("pos", Greater, Some(0.0)));
    assert_eq!((r.worst.tied_groups, r.best.tied_groups), (1, 1));
}

#[test]
fn overflow_does_not_erase_ordering() {
    let f = f64::MAX;
    let truth = [f; 3];
    let model = [-f, f, 0.0];
    let baseline = [f, -f, 0.0];
    let r = score(
        &["0", "1", "2"], &["a", "b", "c"], &truth, &model, &baseline,
    ).unwrap();
    assert_eq!((r.worst.group, r.worst.direction, r.worst.mae_advantage), ("a", Less, None));
    assert_eq!((r.best.group, r.best.direction, r.best.mae_advantage), ("b", Greater, None));
}

#[test]
fn same_exact_effect_keeps_first_group_for_both_extrema() {
    let r = score(
        &["0", "1", "2"], &["01", "1", "1"], &[0.0; 3], &[1.0, 0.0, 2.0], &[1.0; 3],
    ).unwrap();
    assert_eq!(r.best, r.worst);
    assert_eq!((r.best.group, r.best.tied_groups, r.best.direction), ("01", 2, Equal));
}

#[test]
fn validates_complete_declared_groups_and_finite_inputs() {
    let ids = ["0"];
    assert_eq!(score(&ids, &[], &[0.0], &[0.0], &[0.0]),
               Err(SavedGroupMarginError::GroupCountMismatch));
    assert_eq!(score(&ids, &["\n"], &[0.0], &[0.0], &[0.0]),
               Err(SavedGroupMarginError::InvalidGroupLabel));
    assert!(matches!(score(&ids, &["a"], &[f64::NAN], &[0.0], &[0.0]),
                     Err(SavedGroupMarginError::Comparison(SavedComparisonError::Numeric(_)))));
}
