//! Split-conformal radius for a complete signed-curve group roster.
//!
//! A group's score is its largest slot score. A group with any unobserved
//! slot is retained at +infinity, so missingness cannot lower the radius by
//! silently changing the calibration population. The caller must freeze
//! rosters and ensure exchangeability; neither property is inferred here.
use std::collections::HashSet;

#[derive(Debug, Clone, PartialEq)]
pub struct GroupScore {
    pub group_id: String,
    pub scores: Vec<Option<f64>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TubeRadius {
    /// One-based rank, possibly one beyond the observed calibration groups.
    pub rank: usize,
    pub total_groups: usize,
    pub complete_groups: usize,
    /// None represents an infinite cutoff, not a zero-width tube.
    pub radius: Option<f64>,
}

pub fn calibrate_tube(
    groups: &[GroupScore],
    alpha_num: u64,
    alpha_den: u64,
) -> Result<TubeRadius, String> {
    if alpha_num == 0 || alpha_num >= alpha_den {
        return Err("alpha must satisfy 0 < numerator < denominator".into());
    }
    if groups.is_empty() {
        return Err("at least one calibration group is required".into());
    }
    let mut seen = HashSet::with_capacity(groups.len());
    let mut finite = Vec::with_capacity(groups.len());
    for group in groups {
        if group.group_id.trim().is_empty() || !seen.insert(group.group_id.as_str()) {
            return Err("calibration group IDs must be nonblank and unique".into());
        }
        if group.scores.is_empty() {
            return Err(format!("empty score roster for group {:?}", group.group_id));
        }
        let mut max_score: f64 = 0.0;
        let mut complete = true;
        for &slot in &group.scores {
            match slot {
                Some(x) if x.is_finite() && x >= 0.0 => max_score = max_score.max(x),
                Some(_) => {
                    return Err(format!("invalid score for group {:?}", group.group_id));
                }
                None => complete = false,
            }
        }
        if complete {
            finite.push(max_score);
        }
    }

    let total_groups = groups.len();
    let complete_groups = finite.len();
    let denominator = u128::from(alpha_den);
    let numerator = (total_groups as u128 + 1) * u128::from(alpha_den - alpha_num);
    let one_based = numerator / denominator + u128::from(numerator % denominator != 0);
    let rank = usize::try_from(one_based).map_err(|_| "calibration rank out of range")?;
    let radius = if rank > complete_groups {
        None
    } else {
        let (_, selected, _) = finite.select_nth_unstable_by(rank - 1, f64::total_cmp);
        Some(*selected)
    };
    Ok(TubeRadius {
        rank,
        total_groups,
        complete_groups,
        radius,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(id: impl ToString, scores: &[Option<f64>]) -> GroupScore {
        GroupScore {
            group_id: id.to_string(),
            scores: scores.to_vec(),
        }
    }

    #[test]
    fn rank_boundary_and_group_max_not_point_pooling() {
        let mut groups: Vec<_> = (0..9).map(|i| row(i, &[Some(i as f64)])).collect();
        groups[3].scores = vec![Some(0.0); 100];
        groups[3].scores.push(Some(42.0));
        let out = calibrate_tube(&groups, 1, 10).unwrap();
        assert_eq!(out, TubeRadius {
            rank: 9,
            total_groups: 9,
            complete_groups: 9,
            radius: Some(42.0),
        });
        let short = calibrate_tube(&groups[..8], 1, 10).unwrap();
        assert_eq!(short.rank, 9);
        assert_eq!(short.radius, None);
    }

    #[test]
    fn incomplete_groups_are_infinite_and_never_dropped() {
        let groups = [
            row("a", &[Some(0.0), Some(1.0)]),
            row("b", &[Some(9.0), None]),
            row("c", &[Some(2.0)]),
            row("d", &[None]),
        ];
        let finite = calibrate_tube(&groups, 3, 5).unwrap();
        assert_eq!(finite, TubeRadius {
            rank: 2,
            total_groups: 4,
            complete_groups: 2,
            radius: Some(2.0),
        });
        let held = calibrate_tube(&groups, 2, 5).unwrap();
        assert_eq!(held.rank, 3);
        assert_eq!(held.radius, None);
    }

    #[test]
    fn exact_rank_with_largest_denominator_and_ties() {
        let groups = [row("one", &[Some(0.25)]), row("two", &[Some(0.25)])];
        assert_eq!(calibrate_tube(&groups, 1, u64::MAX).unwrap().rank, 3);
        let out = calibrate_tube(&groups, u64::MAX - 1, u64::MAX).unwrap();
        assert_eq!(out.rank, 1);
        assert_eq!(out.radius, Some(0.25));
        // 3 * (1 - 1/3) equals 2 exactly.
        assert_eq!(calibrate_tube(&groups, 1, 3).unwrap().rank, 2);
        let below_a_third = u64::MAX / 3 - 1;
        assert_eq!(calibrate_tube(&groups, below_a_third, u64::MAX).unwrap().rank, 3);
    }

    #[test]
    fn invalid_rosters_and_scores_reject_even_for_infinite_cutoff() {
        assert!(calibrate_tube(&[], 1, 10).is_err());
        assert!(calibrate_tube(&[row("ok", &[Some(1.0)])], 0, 0).is_err());
        assert!(calibrate_tube(&[row("ok", &[Some(1.0)])], 1, 1).is_err());
        assert!(calibrate_tube(&[row(" ", &[Some(1.0)])], 1, 10).is_err());
        assert!(calibrate_tube(&[row("ok", &[])], 1, 10).is_err());
        assert!(calibrate_tube(&[row("a", &[None]), row("a", &[None])], 1, 10).is_err());
        for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1e-30] {
            assert!(calibrate_tube(&[row("a", &[None, Some(x)])], 1, 10).is_err());
        }
    }
}
