use clotho_core::saved_comparison::{
    compare_saved_grouped_mae_margin, CohortContract, SavedComparisonError, SavedGroupMaeMargin,
    SavedGroupMarginError, SavedGroupedMaeMargin, SavedRegressionSeries,
};
use std::cmp::Ordering::{Equal, Greater, Less};

const CONTRACT: CohortContract<'static> = CohortContract {
    cohort: "frozen-cells", target: "current", unit: "ampere", horizon: "end",
};

fn series<'a>(row_ids: &'a [&'a str], values: &'a [f64]) -> SavedRegressionSeries<'a> {
    SavedRegressionSeries { contract: CONTRACT, row_ids, values }
}

fn score<'a>(
    ids: &'a [&'a str],
    labels: &[&'a str],
    y: &'a [f64],
    model: &'a [f64],
    baseline: &'a [f64],
    margin: f64,
) -> Result<SavedGroupedMaeMargin<'a>, SavedGroupMarginError> {
    compare_saved_grouped_mae_margin(
        series(ids, y), series(ids, model), series(ids, baseline), labels, margin,
    )
}

#[test]
fn first_seen_groups_have_one_vote_each_and_keep_interleaved_rows() {
    let labels = ["02", "02", "01", "02", "1", "02"];
    let ids = ["a", "b", "c", "d", "e", "f"];
    let result = score(
        &ids, &labels, &[0.0; 6], &[0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        &[5.0, 5.0, 1.0, 5.0, 0.0, 5.0], 1.0,
    ).unwrap();
    assert_eq!(result.contract, CONTRACT);
    assert_eq!(result.margin, 1.0);
    assert_eq!(result.n_rows, 6);
    assert_eq!((result.above_margin, result.equal_margin, result.below_margin), (1, 1, 1));
    assert_eq!(result.groups, [
        SavedGroupMaeMargin { group: "02", n_rows: 4, clearance: Greater },
        SavedGroupMaeMargin { group: "01", n_rows: 1, clearance: Equal },
        SavedGroupMaeMargin { group: "1", n_rows: 1, clearance: Less },
    ]);
}

#[test]
fn ambiguously_rounded_mean_is_not_a_threshold_tie() {
    let ids = ["a1", "a2", "b1", "b2", "c1", "c2"];
    let labels = ["a", "a", "b", "b", "c", "c"];
    let next = f64::from_bits(1.0_f64.to_bits() + 1);
    let prev = f64::from_bits(1.0_f64.to_bits() - 1);
    for x in [next, prev] {
        assert_eq!((x + 1.0) / 2.0, 1.0);
    }
    let baseline = [1.0, next, 1.0, prev, 1.0, 1.0];
    let result = score(&ids, &labels, &[0.0; 6], &[0.0; 6], &baseline, 1.0).unwrap();
    assert_eq!(result.groups.iter().map(|g| g.clearance).collect::<Vec<_>>(), [Greater, Less, Equal]);
}

#[test]
fn extreme_advantages_and_subnormal_margin_do_not_overflow_or_vanish() {
    let ids = ["a1", "a2", "b1", "b2"];
    let labels = ["a", "a", "b", "b"];
    let big = f64::MAX;
    let tiny = f64::from_bits(1);
    let truth = [big, big, big, 0.0];
    let baseline = [-big, -big, -big, tiny];
    let result = score(&ids, &labels, &truth, &truth, &baseline, big).unwrap();
    assert_eq!(result.groups.iter().map(|g| g.clearance).collect::<Vec<_>>(), [Greater, Greater]);
    let baseline = [tiny, 0.0, tiny, 2.0 * tiny];
    let result = score(&ids, &labels, &[0.0; 4], &[0.0; 4], &baseline, tiny).unwrap();
    assert_eq!(result.groups.iter().map(|g| g.clearance).collect::<Vec<_>>(), [Less, Greater]);
}

#[test]
fn fails_closed_on_missing_group_assignments_invalid_labels_or_margin() {
    use SavedGroupMarginError::*;
    let ids = ["a", "b"];
    let labels = ["a", "b"];
    let zero = [0.0, 0.0];
    let bad_row = [0.0, f64::NAN];
    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -f64::from_bits(1)] {
        assert_eq!(score(&ids, &labels, &zero, &zero, &zero, invalid), Err(InvalidMargin));
    }
    for invalid in ["", "  ", "\u{0085}"] {
        assert_eq!(score(&ids, &["valid", invalid], &zero, &zero, &zero, 0.0), Err(InvalidGroupLabel));
    }
    let too_long = "a".repeat(257);
    assert_eq!(score(&ids, &["valid", &too_long], &zero, &zero, &zero, 0.0), Err(InvalidGroupLabel));
    assert_eq!(score(&ids, &["missing"], &zero, &zero, &zero, 0.0), Err(GroupCountMismatch));
    assert_eq!(score(&ids, &["extra", "b", "c"], &zero, &zero, &zero, 0.0), Err(GroupCountMismatch));
    assert!(matches!(score(&ids, &labels, &zero, &bad_row, &zero, 0.0), Err(Comparison(_))));
    assert_eq!(score(&ids, &labels, &zero, &zero, &zero, -0.0).unwrap().margin.to_bits(), 0);
    let swapped = ["b", "a"];
    assert_eq!(compare_saved_grouped_mae_margin(
        series(&ids, &zero), series(&swapped, &zero), series(&ids, &zero), &labels, 0.0,
    ), Err(Comparison(SavedComparisonError::RowOrderMismatch)));
}

#[test]
fn at_capacity_exact_cancellation_and_margin_accumulation_agree() {
    let backing: Vec<_> = (0..20_000).map(|i| format!("{i:05}")).collect();
    let ids: Vec<_> = backing.iter().map(String::as_str).collect();
    let big = f64::MAX;
    let labels = vec!["one-group"; ids.len()];
    let y = vec![big; ids.len()];
    let model = vec![0.0; ids.len()];
    let mut baseline = vec![-big; ids.len()];
    let run = |b: &[f64]| score(&ids, &labels, &y, &model, b, big).unwrap().groups[0].clearance;
    assert_eq!(run(&baseline), Equal);
    baseline[0] = -0.0;
    assert_eq!(run(&baseline), Less);
}
