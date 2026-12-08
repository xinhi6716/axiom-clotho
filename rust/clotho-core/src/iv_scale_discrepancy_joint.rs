//! Pair threshold outcomes that share at least one feasible positive gain.
//! Each event's exact interval is conditional on bounded discrepancy. These
//! intervals may overlap, so a partition merge is not sufficient.
use crate::{iv_shared_scale_first::FirstScaleCell, iv_shared_scale_ratio::ScaleRatio};

const MAX_CELLS: usize = 1025;

fn event_key(event: Option<usize>) -> (bool, usize) {
    (event.is_none(), event.unwrap_or(0))
}

fn valid(cells: &[FirstScaleCell]) -> bool {
    (1..=MAX_CELLS).contains(&cells.len())
        && cells.iter().all(|c| {
            c.lower < c.upper || (c.lower == c.upper && c.lower_closed && c.upper_closed)
        })
        && cells.windows(2).all(|p| event_key(p[0].event) < event_key(p[1].event))
}

fn contains(c: &FirstScaleCell, endpoint: ScaleRatio) -> bool {
    (endpoint > c.lower || (endpoint == c.lower && c.lower_closed))
        && (endpoint < c.upper || (endpoint == c.upper && c.upper_closed))
}

/// Join overlapping event intervals, keeping an ordered pair iff a single
/// exact factor satisfies both intervals. Inputs must be in ascending event
/// order, with no duplicate events and `None` last. Output follows the same
/// order lexicographically and may be empty if the domains do not intersect.
/// The work and support size are bounded by 1025 squared candidate pairs.
pub fn join_band_cells(
    left: &[FirstScaleCell],
    right: &[FirstScaleCell],
) -> Result<Vec<[Option<usize>; 2]>, String> {
    if !valid(left) || !valid(right) {
        return Err("Malformed scale band events or candidate budget exceeded".into());
    }
    let mut result = Vec::new();
    for a in left {
        for b in right {
            let lo = a.lower.max(b.lower);
            let hi = a.upper.min(b.upper);
            if lo < hi || (lo == hi && contains(a, lo) && contains(b, lo)) {
                result.push([a.event, b.event]);
            }
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cell(lo: f64, hi: f64, lc: bool, uc: bool, event: Option<usize>) -> FirstScaleCell {
        FirstScaleCell {
            lower: ScaleRatio::new(lo, 1.0).unwrap(),
            upper: ScaleRatio::new(hi, 1.0).unwrap(),
            lower_closed: lc,
            upper_closed: uc,
            event,
        }
    }

    #[test]
    fn overlaps_and_reverse_factor_order_preserve_event_order() {
        let a = [
            cell(3.0, 5.0, true, true, Some(0)),
            cell(1.0, 4.0, true, true, Some(2)),
            cell(1.0, 2.0, true, true, None),
        ];
        let b = [
            cell(2.0, 4.0, true, true, Some(1)),
            cell(1.0, 3.0, true, false, None),
        ];
        assert_eq!(
            join_band_cells(&a, &b).unwrap(),
            [[Some(0), Some(1)], [Some(2), Some(1)], [Some(2), None], [None, Some(1)], [None, None]]
        );
        assert_eq!(
            join_band_cells(&b, &a).unwrap(),
            [[Some(1), Some(0)], [Some(1), Some(2)], [Some(1), None], [None, Some(2)], [None, None]]
        );
    }

    #[test]
    fn touching_singletons_require_both_closed_endpoints() {
        let a = [cell(1.0, 2.0, true, true, Some(0))];
        let b = [cell(2.0, 3.0, false, true, None)];
        assert!(join_band_cells(&a, &b).unwrap().is_empty());
        let b = [cell(2.0, 2.0, true, true, None)];
        assert_eq!(join_band_cells(&a, &b).unwrap(), [[Some(0), None]]);
    }

    #[test]
    fn rejects_malformed_events_intervals_and_budgets() {
        let good = [cell(1.0, 2.0, true, true, Some(0))];
        let bad = [
            vec![],
            vec![cell(2.0, 1.0, true, true, Some(0))],
            vec![cell(2.0, 2.0, true, false, Some(0))],
            vec![good[0], good[0]],
            vec![cell(1.0, 2.0, true, true, None), good[0]],
            (0..1026).map(|j| cell(1.0, 2.0, true, true, Some(j))).collect(),
        ];
        for b in bad {
            assert!(join_band_cells(&good, &b).is_err());
        }
        let max = [cell(1.0, 2.0, true, true, Some(usize::MAX)), cell(1.0, 2.0, true, true, None)];
        assert_eq!(join_band_cells(&max, &good).unwrap().len(), 2);
    }
}
