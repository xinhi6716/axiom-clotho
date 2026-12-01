use clotho_core::saved_comparison::{
    compare_saved_grouped_mae_median, CohortContract, SavedGroupMarginError,
    SavedGroupedMaeMedian, SavedRegressionSeries,
};
use std::cmp::Ordering::{Equal, Greater, Less};

fn score<'a>(
    labels: &[&'a str], y: &[f64], m: &[f64], b: &[f64],
) -> Result<(Option<f64>, std::cmp::Ordering, usize), SavedGroupMarginError> {
    let id_strings = (0..labels.len()).map(|i| i.to_string()).collect::<Vec<_>>();
    let ids = id_strings.iter().map(|s| s.as_str()).collect::<Vec<_>>();
    let series = |values| SavedRegressionSeries {
        contract: CohortContract { cohort: "synthetic", target: "current", unit: "A", horizon: "4" },
        row_ids: &ids,
        values,
    };
    let SavedGroupedMaeMedian { mae_advantage, direction, n_groups, .. } =
        compare_saved_grouped_mae_median(series(y), series(m), series(b), labels)?;
    Ok((mae_advantage, direction, n_groups))
}

#[test]
fn median_weights_literal_groups_equally() {
    assert_eq!(
        score(&["a","a","b","a","c"], &[0.; 5], &[0.; 5], &[1., 1., 9., 1., 5.]),
        Ok((Some(5.), Greater, 3)),
    );
}

#[test]
fn even_median_averages_unequal_exact_group_means() {
    assert_eq!(
        score(&["a","b","a","b","b","c","d"], &[0.; 7], &[0.,0.,0.,0.,0.,1.,0.],
              &[0.,2.,1.,2.,3.,0.,9.]),
        Ok((Some(17. / 12.), Greater, 4)),
    );
}

#[test]
fn central_group_overflows_cancel_or_keep_exact_sign() {
    let f = f64::MAX;
    assert_eq!(
        score(&["a","b"], &[f; 2], &[-f, f], &[f, -f]),
        Ok((Some(0.), Equal, 2)),
    );
    assert_eq!(
        score(&["a", "b"], &[f; 2], &[f, f], &[-f, -f]),
        Ok((None, Greater, 2)),
    );
    assert_eq!(score(&["a","b"], &[f; 2], &[-f, -f], &[f, f]), Ok((None, Less, 2)));
}

#[test]
fn no_rounding_before_midpoint_and_ties_to_even_are_exact() {
    let q = f64::from_bits(1);
    // Means q/2, 3q/2 each tie to even (0, 2q), while the midpoint is q.
    assert_eq!(score(&["a","a","b","b"], &[0.;4], &[0.;4], &[0.,q,q,2.*q]),
               Ok((Some(q), Greater, 2)));
    // Here means q/2 and q: rounding each then averaging would round to zero.
    assert_eq!(score(&["a","a","b"], &[0.;3], &[0.;3], &[0.,q,q]),
               Ok((Some(q), Greater, 2)));
    let r = score(&["a","b"], &[0.;2], &[0.,q], &[0.;2]).unwrap();
    assert_eq!((r.0.unwrap().to_bits(), r.1), (0, Less));
}

#[test]
fn widest_saved_roster_keeps_exact_cancellation() {
    let f = f64::MAX;
    let mut groups = vec!["a"; 20000];
    groups[10000..].fill("b");
    let mut model = vec![-f; 20000];
    model[10000..].fill(f);
    let mut baseline = vec![f; 20000];
    baseline[10000..].fill(-f);
    assert_eq!(score(&groups, &vec![f; 20000], &model, &baseline), Ok((Some(0.), Equal, 2)));
}
