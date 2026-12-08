//! Paired evaluation of simultaneous branch-gap / power intervals.
//! Units are never combined across axes; devices, not repeated rows, receive equal weight.
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ReadScoreRow {
    pub physical_group: String,
    pub observed: Vec<f64>,
    pub paired: Option<ReadScoreBounds>,
    pub cartesian: Option<ReadScoreBounds>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ReadScoreBounds {
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct ReadArmScore {
    pub finite_rows: usize,
    pub hold_rows: usize,
    /// A group is finite only if every declared row is finite.
    pub finite_groups: usize,
    pub hold_groups: usize,
    pub joint_covered_groups: usize,
    /// Descriptive coverage among finite groups only; use the HOLD counts alongside it.
    pub joint_coverage_given_finite: Option<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ReadAxisScore {
    pub mean_width: f64,
    /// Fraction deciding an interval is strictly positive or strictly negative.
    pub sign_issue_rate: f64,
    /// Fraction of all evaluated rows for which a nonzero sign was issued and wrong;
    /// includes observed zero as wrong. This is not conditional on sign issuance.
    pub sign_error_rate: f64,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct CommonReadScore {
    pub groups: usize,
    pub rows: usize,
    pub paired_coverage_wins: usize,
    pub paired_coverage_losses: usize,
    pub paired_coverage_ties: usize,
    pub paired_joint_covered_groups: usize,
    pub cartesian_joint_covered_groups: usize,
    /// None when there are no common finite groups.
    pub paired_axes: Option<Vec<ReadAxisScore>>,
    pub cartesian_axes: Option<Vec<ReadAxisScore>>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ReadScore {
    pub rows: usize,
    pub physical_groups: usize,
    pub axes: usize,
    pub paired: ReadArmScore,
    pub cartesian: ReadArmScore,
    pub common: CommonReadScore,
}

fn valid_bounds(bounds: &ReadScoreBounds, n: usize) -> bool {
    bounds.lower.len() == n
        && bounds.upper.len() == n
        && bounds.lower.iter().zip(&bounds.upper).all(|(&l, &u)| {
            l.is_finite() && u.is_finite() && l <= u && (u - l).is_finite()
        })
}

fn covered(observed: &[f64], bounds: &ReadScoreBounds) -> bool {
    observed
        .iter()
        .zip(bounds.lower.iter().zip(&bounds.upper))
        .all(|(&y, (&l, &u))| l <= y && y <= u)
}

fn cover_or_hold<'a>(
    obs: &'a [&ReadScoreRow],
    get: impl Fn(&ReadScoreRow) -> Option<&ReadScoreBounds>,
    stats: &mut ReadArmScore,
) -> Option<bool> {
    let mut hold = false;
    let mut joint = true;
    for row in obs {
        if let Some(bounds) = get(row) {
            stats.finite_rows += 1;
            joint &= covered(&row.observed, bounds);
        } else {
            stats.hold_rows += 1;
            hold = true;
        }
    }
    if hold {
        stats.hold_groups += 1;
        None
    } else {
        stats.finite_groups += 1;
        stats.joint_covered_groups += usize::from(joint);
        Some(joint)
    }
}

/// Online arithmetic mean of nonnegative finite values.
/// Unlike a sum-first mean this does not overflow for large widths.
fn update_mean(mean: &mut f64, value: f64, n: usize) {
    *mean += (value - *mean) / n as f64;
}

fn add_common_axes(
    output: &mut Option<Vec<ReadAxisScore>>,
    obs: &[&ReadScoreRow],
    get: impl Fn(&ReadScoreRow) -> Option<&ReadScoreBounds>,
    groups: usize,
) {
    let axes = output.get_or_insert_with(|| {
        vec![
            ReadAxisScore {
                mean_width: 0.0,
                sign_issue_rate: 0.0,
                sign_error_rate: 0.0,
            };
            obs[0].observed.len()
        ]
    });
    for (axis, result) in axes.iter_mut().enumerate() {
        let mut width = 0.0;
        let mut issues = 0;
        let mut errors = 0;
        for (i, row) in obs.iter().enumerate() {
            let bounds = get(row).expect("common finite groups prechecked");
            let (l, u, y) = (bounds.lower[axis], bounds.upper[axis], row.observed[axis]);
            update_mean(&mut width, u - l, i + 1);
            if l > 0.0 || u < 0.0 {
                issues += 1;
                errors += usize::from((l > 0.0 && y <= 0.0) || (u < 0.0 && y >= 0.0));
            }
        }
        update_mean(&mut result.mean_width, width, groups);
        update_mean(
            &mut result.sign_issue_rate,
            issues as f64 / obs.len() as f64,
            groups,
        );
        update_mean(
            &mut result.sign_error_rate,
            errors as f64 / obs.len() as f64,
            groups,
        );
    }
}

/// Summarize both arms on the same exact roster. Width/sign summaries and
/// coverage wins/losses/ties use only groups fully finite in both arms. A HOLD
/// is counted and never contributes a coverage success.
pub fn score_read_rows(rows: &[ReadScoreRow]) -> Result<ReadScore, String> {
    let axes = rows.first().map_or(0, |r| r.observed.len());
    if axes == 0 {
        return Err("read scores require at least one row and axis".to_owned());
    }
    let mut groups: BTreeMap<&str, Vec<&ReadScoreRow>> = BTreeMap::new();
    for (i, row) in rows.iter().enumerate() {
        if row.physical_group.trim().is_empty()
            || row.observed.len() != axes
            || row.observed.iter().any(|y| !y.is_finite())
        {
            return Err(format!("invalid physical group or observation on row {}", i + 1));
        }
        for bounds in [&row.paired, &row.cartesian].into_iter().flatten() {
            if !valid_bounds(bounds, axes) {
                return Err(format!("invalid interval bounds on row {}", i + 1));
            }
        }
        groups.entry(&row.physical_group).or_default().push(row);
    }
    let mut score = ReadScore {
        rows: rows.len(),
        physical_groups: groups.len(),
        axes,
        paired: ReadArmScore::default(),
        cartesian: ReadArmScore::default(),
        common: CommonReadScore::default(),
    };
    for obs in groups.values() {
        let p = cover_or_hold(obs, |r| r.paired.as_ref(), &mut score.paired);
        let c = cover_or_hold(obs, |r| r.cartesian.as_ref(), &mut score.cartesian);
        if let (Some(p), Some(c)) = (p, c) {
            let common = &mut score.common;
            common.groups += 1;
            common.rows += obs.len();
            common.paired_joint_covered_groups += usize::from(p);
            common.cartesian_joint_covered_groups += usize::from(c);
            match (p, c) {
                (true, false) => common.paired_coverage_wins += 1,
                (false, true) => common.paired_coverage_losses += 1,
                _ => common.paired_coverage_ties += 1,
            }
            add_common_axes(&mut common.paired_axes, obs, |r| r.paired.as_ref(), common.groups);
            add_common_axes(&mut common.cartesian_axes, obs, |r| r.cartesian.as_ref(), common.groups);
        }
    }
    for arm in [&mut score.paired, &mut score.cartesian] {
        arm.joint_coverage_given_finite = (arm.finite_groups > 0)
            .then(|| arm.joint_covered_groups as f64 / arm.finite_groups as f64);
    }
    Ok(score)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bounds(x: [(f64, f64); 2]) -> Option<ReadScoreBounds> {
        Some(ReadScoreBounds {
            lower: x.iter().map(|v| v.0).collect(),
            upper: x.iter().map(|v| v.1).collect(),
        })
    }

    fn row(id: &str, paired: Option<ReadScoreBounds>, cartesian: Option<ReadScoreBounds>) -> ReadScoreRow {
        ReadScoreRow { physical_group: id.to_owned(), observed: vec![1.0, -2.0], paired, cartesian }
    }

    #[test]
    fn common_scores_weight_groups_not_repeats_and_keep_axes_separate() {
        let p1 = bounds([(1.0, 1.0), (-2.0, 0.0)]);
        let p2 = bounds([(-4.0, 4.0), (1.0, 2.0)]);
        let c1 = bounds([(-1.0, 0.0), (-2.0, -1.0)]);
        let c2 = bounds([(1.0, 1.0), (-9.0, -1.0)]);
        let score = score_read_rows(&[
            row("small", p1, c1),
            row("big", p2.clone(), c2.clone()),
            row("big", p2.clone(), c2.clone()),
            row("big", p2, c2),
        ]).unwrap();
        assert_eq!(score.common.groups, 2);
        assert_eq!(score.common.paired_coverage_wins, 1);
        assert_eq!(score.common.paired_coverage_losses, 1);
        let axes = score.common.paired_axes.unwrap();
        assert_eq!(axes[0].mean_width, 4.0);
        assert_eq!(axes[0].sign_issue_rate, 0.5);
        assert_eq!(axes[0].sign_error_rate, 0.0);
        assert_eq!(axes[1].mean_width, 1.5);
        assert_eq!(axes[1].sign_issue_rate, 0.5);
        assert_eq!(axes[1].sign_error_rate, 0.5);
    }

    #[test]
    fn a_partial_group_is_not_a_coverage_win_or_part_of_common_comparison() {
        let yes = bounds([(1.0, 1.0), (-2.0, -2.0)]);
        let score = score_read_rows(&[
            row("A", None, yes.clone()),
            row("A", yes.clone(), yes),
        ]).unwrap();
        assert_eq!(score.paired.finite_rows, 1);
        assert_eq!(score.paired.hold_rows, 1);
        assert_eq!(score.paired.finite_groups, 0);
        assert_eq!(score.paired.hold_groups, 1);
        assert_eq!(score.paired.joint_coverage_given_finite, None);
        assert_eq!(score.cartesian.joint_coverage_given_finite, Some(1.0));
        assert_eq!(score.common.groups, 0);
        assert!(score.common.paired_axes.is_none());
    }

    #[test]
    fn bad_width_dimensions_and_observation_are_rejected_not_reported_as_holds() {
        let huge = bounds([(-f64::MAX, f64::MAX), (0.0, 1.0)]);
        assert!(score_read_rows(&[row("g", huge, None)]).is_err());
        assert!(score_read_rows(&[row(" ", None, None)]).is_err());
        let mut bad = row("g", None, None);
        bad.observed[0] = f64::NAN;
        assert!(score_read_rows(&[bad]).is_err());
        assert!(score_read_rows(&[row("g", Some(ReadScoreBounds {lower: vec![0.0], upper: vec![1.0]}), None)]).is_err());
    }

    #[test]
    fn widths_can_be_large_without_overflowing_the_group_average() {
        let r = row("g", bounds([(0.0, f64::MAX), (0.0, 1.0)]), bounds([(0.0, 1.0), (0.0, 1.0)]));
        let score = score_read_rows(&[r.clone(), r]).unwrap();
        assert_eq!(score.common.paired_axes.unwrap()[0].mean_width, f64::MAX);
    }
}
