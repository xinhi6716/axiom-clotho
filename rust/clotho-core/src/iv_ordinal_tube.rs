//! Detached comparator for the first inclusive acquisition index. The no-hit
//! category is coded as `sample_count`, so ordinal distance treats it as one
//! step past the last index. This is a benchmark, not a voltage-distance or
//! physical-duration model. The caller freezes training and calibration splits.
use crate::iv_first_hit_set::HitSupport;
use crate::iv_tube_rank::{calibrate_tube, GroupScore, TubeRadius};

const MAX_SAMPLES: usize = 1024;
const MAX_ROWS: usize = 150_000;

pub struct OrdinalGroup {
    pub group_id: String,
    pub outcomes: Vec<Option<usize>>,
}

fn check_count(sample_count: usize) -> Result<(), String> {
    if (1..=MAX_SAMPLES).contains(&sample_count) {
        Ok(())
    } else {
        Err("Ordinal acquisition grid outside supported size".into())
    }
}

fn check_index(index: usize, sample_count: usize) -> Result<(), String> {
    (index <= sample_count)
        .then_some(())
        .ok_or_else(|| "Ordinal outcome lies outside the acquisition categories".into())
}

/// Lower median across enrolled training devices; do not pass calibration or
/// test outcomes here. The training cohort is assumed to have one row per device.
pub fn train_ordinal_center(outcomes: &[usize], sample_count: usize) -> Result<usize, String> {
    check_count(sample_count)?;
    if outcomes.is_empty() || outcomes.len() > MAX_ROWS {
        return Err("Ordinal training roster outside supported size".into());
    }
    for &i in outcomes {
        check_index(i, sample_count)?;
    }
    let mut ord = outcomes.to_vec();
    let mid = (ord.len() - 1) / 2;
    Ok(*ord.select_nth_unstable(mid).1)
}

/// Calibrate the maximum absolute ordinal error across each entire group.
/// Missing outcomes remain in their declared group as an infinite score.
pub fn calibrate_ordinal(
    groups: &[OrdinalGroup],
    sample_count: usize,
    center: usize,
    alpha: [u64; 2],
) -> Result<TubeRadius, String> {
    check_count(sample_count)?;
    check_index(center, sample_count)?;
    let mut total = 0usize;
    let mut scores = Vec::new();
    for g in groups {
        total = total
            .checked_add(g.outcomes.len())
            .ok_or("Ordinal calibration too large")?;
        if total > MAX_ROWS || g.outcomes.is_empty() {
            return Err("Ordinal calibration roster outside supported size".into());
        }
        let errors = g
            .outcomes
            .iter()
            .map(|v| {
                v.map(|i| check_index(i, sample_count).map(|_| i.abs_diff(center) as f64))
                    .transpose()
            })
            .collect::<Result<Vec<_>, _>>()?;
        scores.push(GroupScore {
            group_id: g.group_id.clone(),
            scores: errors,
        });
    }
    calibrate_tube(&scores, alpha[0], alpha[1])
}

/// Recover the exact set of acquisition categories consistent with a detached
/// radius. An unbounded radius returns all categories, never a singleton.
pub fn ordinal_support(
    sample_count: usize,
    center: usize,
    radius: Option<f64>,
) -> Result<HitSupport, String> {
    check_count(sample_count)?;
    check_index(center, sample_count)?;
    let r = match radius {
        Some(r) if r.is_finite() && r >= 0.0 && r <= sample_count as f64 && r.fract() == 0.0 => r as usize,
        Some(_) => return Err("Malformed ordinal calibration radius".into()),
        None => sample_count,
    };
    let start = center.saturating_sub(r);
    let end = (center + r).min(sample_count);
    Ok(HitSupport {
        acquired_indices: (start..(end + 1).min(sample_count)).collect(),
        no_hit: end == sample_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn train_median_includes_never_and_breaks_ties_downward() {
        assert_eq!(train_ordinal_center(&[3, 2, 0, 1], 3).unwrap(), 1);
        assert_eq!(train_ordinal_center(&[3, 1, 3], 3).unwrap(), 3);
        assert!(train_ordinal_center(&[0, 4], 3).is_err());
        assert!(train_ordinal_center(&[], 3).is_err());
    }

    #[test]
    fn never_singleton_and_no_radius_are_distinct() {
        let h = ordinal_support(3, 3, Some(0.0)).unwrap();
        assert!(h.acquired_indices.is_empty() && h.no_hit);
        let h = ordinal_support(3, 1, None).unwrap();
        assert_eq!(h.acquired_indices, [0, 1, 2]);
        assert!(h.no_hit);
        for r in [f64::NAN, f64::INFINITY, -1.0, 0.5, 4.0] {
            assert!(ordinal_support(3, 1, Some(r)).is_err());
        }
    }

    #[test]
    fn all_declared_groups_enter_rank_including_incomplete_group() {
        let mut rows = vec![
            OrdinalGroup { group_id: "a".into(), outcomes: vec![Some(1), Some(4)] },
            OrdinalGroup { group_id: "b".into(), outcomes: vec![Some(2)] },
            OrdinalGroup { group_id: "c".into(), outcomes: vec![None, Some(4)] },
        ];
        let fit = calibrate_ordinal(&rows, 4, 1, [1, 2]).unwrap();
        assert_eq!((fit.rank, fit.total_groups, fit.complete_groups, fit.radius), (2, 3, 2, Some(3.0)));
        assert!(calibrate_ordinal(&rows, 4, 1, [1, 4]).unwrap().radius.is_none());
        rows[2].outcomes.push(Some(5));
        assert!(calibrate_ordinal(&rows, 4, 1, [1, 2]).is_err());
    }

    #[test]
    fn support_matches_direct_integer_predicate() {
        for n in 1..32 {
            for c in 0..=n {
                for r in 0..=n {
                    let s = ordinal_support(n, c, Some(r as f64)).unwrap();
                    let expected: Vec<_> = (0..n).filter(|i| i.abs_diff(c) <= r).collect();
                    assert_eq!(s.acquired_indices, expected);
                    assert_eq!(s.no_hit, n - c <= r);
                }
            }
        }
    }
}
