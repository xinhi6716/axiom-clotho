use clotho_core::saved_comparison::{
    compare_saved_grouped_mae_median, compare_saved_grouped_mae_median_margin, CohortContract,
    SavedGroupMarginError, SavedGroupedMaeMedian, SavedGroupedMaeMedianMargin, SavedRegressionSeries,
};
use std::cmp::Ordering::{Equal, Greater, Less};

fn score<'a>(
    labels: &[&'a str],
    y: &[f64],
    m: &[f64],
    b: &[f64],
    margin: f64,
) -> Result<
    (SavedGroupedMaeMedian<'static>, SavedGroupedMaeMedianMargin<'static>),
    SavedGroupMarginError,
> {
    let id_strings = (0..y.len()).map(|i| i.to_string()).collect::<Vec<_>>();
    let ids = id_strings.iter().map(|s| s.as_str()).collect::<Vec<_>>();
    let contract = CohortContract {
        cohort: "synthetic",
        target: "current",
        unit: "A",
        horizon: "4",
    };
    let series = |values| SavedRegressionSeries {
        contract,
        row_ids: &ids,
        values,
    };
    let result =
        compare_saved_grouped_mae_median_margin(series(y), series(m), series(b), labels, margin)?;
    let ordinary = compare_saved_grouped_mae_median(series(y), series(m), series(b), labels)?;
    Ok((
        SavedGroupedMaeMedian { contract, ..ordinary },
        SavedGroupedMaeMedianMargin { contract, ..result },
    ))
}

#[test]
fn rounded_median_ties_cannot_hide_exact_margin_clearance() {
    let up = f64::from_bits(1.0f64.to_bits() + 1);
    let down = f64::from_bits(1.0f64.to_bits() - 1);
    for (other, excess, order) in [
        (up, 2.0f64.powi(-54), Greater),
        (1., 0., Equal),
        (down, -2.0f64.powi(-55), Less),
    ] {
        let (ordinary, result) =
            score(&["01", "1", "1"], &[0.; 3], &[0.; 3], &[1., 1., other], 1.).unwrap();
        assert_eq!(ordinary.mae_advantage, Some(1.));
        assert_eq!(result.n_groups, 2);
        assert_eq!(result.n_rows, 3);
        assert_eq!(result.clearance, order);
        assert_eq!(result.mae_excess, Some(excess));
    }
}

#[test]
fn subnormal_zero_and_overflow_preserve_clearance() {
    let q = f64::from_bits(1);
    let (_, tiny) = score(&["a", "b"], &[0.; 2], &[0.; 2], &[q, 2. * q], q).unwrap();
    assert_eq!(tiny.mae_excess.unwrap().to_bits(), 0);
    assert_eq!(tiny.clearance, Greater);

    let max = f64::MAX;
    let (ordinary, finite) = score(&["a"], &[max], &[max], &[-max], max).unwrap();
    assert_eq!(ordinary.mae_advantage, None);
    assert_eq!(finite.mae_excess, Some(max));
    assert_eq!(finite.clearance, Greater);
    let (_, overflow) = score(&["a"], &[max], &[-max], &[max], max).unwrap();
    assert_eq!(overflow.mae_excess, None);
    assert_eq!(overflow.clearance, Less);
}

#[test]
fn validates_margin_and_original_group_roster() {
    for margin in [-1., f64::NEG_INFINITY, f64::INFINITY, f64::NAN] {
        assert_eq!(
            score(&["a"], &[0.], &[0.], &[0.], margin),
            Err(SavedGroupMarginError::InvalidMargin)
        );
    }
    assert_eq!(
        score(&[], &[0.], &[0.], &[0.], 0.),
        Err(SavedGroupMarginError::GroupCountMismatch)
    );
    assert_eq!(
        score(&[""], &[0.], &[0.], &[0.], 0.),
        Err(SavedGroupMarginError::InvalidGroupLabel)
    );
    let (ordinary, result) = score(&["a"], &[0.], &[0.], &[0.], -0.).unwrap();
    assert_eq!(result.margin.to_bits(), 0);
    assert_eq!(result.mae_excess, ordinary.mae_advantage);
    assert_eq!(result.clearance, ordinary.direction);
}

#[test]
fn both_parities_match_an_integer_reference_with_unequal_group_sizes() {
    const NAMES: [&str; 4] = ["a", "b", "c", "d"];
    for n_groups in [3, 4] {
        for code in 0..5usize.pow(n_groups as u32) {
            let (mut labels, mut model, mut baseline, mut means_scaled) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for (g, &name) in NAMES.iter().take(n_groups).enumerate() {
                let effect = ((code / 5usize.pow(g as u32)) % 5) as i32 - 2;
                let rows = 1 << g;
                for row in 0..rows {
                    labels.push(name);
                    model.push(if row == 0 { (-effect).max(0) as f64 } else { 0. });
                    baseline.push(if row == 0 { effect.max(0) as f64 } else { 0. });
                }
                means_scaled.push(effect * (8 / rows));
            }
            means_scaled.sort_unstable();
            let median_scaled = if n_groups == 3 {
                2 * means_scaled[1]
            } else {
                means_scaled[1] + means_scaled[2]
            };
            for margin_scaled in [0, 1, 5] {
                let (_, result) = score(
                    &labels,
                    &vec![0.; labels.len()],
                    &model,
                    &baseline,
                    f64::from(margin_scaled) / 16.,
                )
                .unwrap();
                let excess_scaled = median_scaled - margin_scaled;
                assert_eq!(result.clearance, excess_scaled.cmp(&0));
                assert_eq!(result.mae_excess, Some(f64::from(excess_scaled) / 16.));
            }
        }
    }
}

#[test]
fn at_capacity_cancels_opposite_unrepresentable_means_before_reporting_excess() {
    let max = f64::MAX;
    let mut groups = vec!["left"; 20_000];
    groups[10_001..].fill("right");
    let mut model = vec![-max; 20_000];
    model[10_001..].fill(max);
    let mut baseline = vec![max; 20_000];
    baseline[10_001..].fill(-max);
    let (ordinary, result) = score(&groups, &vec![max; 20_000], &model, &baseline, max).unwrap();
    assert_eq!(ordinary.mae_advantage, Some(0.));
    assert_eq!(result.mae_excess, Some(-max));
    assert_eq!(result.clearance, Less);
}
