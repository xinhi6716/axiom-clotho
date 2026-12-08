//! Compatibility of two acquired first-hit outcomes under one common factor.
//! This is conditional algebra on a complete sweep, not statistical coverage.
use crate::iv_shared_scale_first::FirstScaleCell;
use crate::iv_shared_scale_ratio::ScaleRatio;
use std::cmp::Ordering;

fn valid_partition(cells: &[FirstScaleCell]) -> bool {
    if cells.is_empty() || !cells[0].lower_closed || !cells[cells.len() - 1].upper_closed {
        return false;
    }
    let event_cmp = |a, b| match (a, b) {
        (None, None) => Ordering::Equal,
        (None, Some(_)) => Ordering::Greater,
        (Some(_), None) => Ordering::Less,
        (Some(a), Some(b)) => usize::cmp(&a, &b),
    };
    cells.iter().all(|c| {
        c.lower < c.upper || (c.lower == c.upper && c.lower_closed && c.upper_closed)
    }) && cells.windows(2).all(|p| {
        p[0].upper == p[1].lower
            && p[0].upper_closed != p[1].lower_closed
            && event_cmp(p[0].event, p[1].event) == Ordering::Greater
    })
}

fn contains(c: &FirstScaleCell, x: ScaleRatio) -> bool {
    (x > c.lower || (x == c.lower && c.lower_closed))
        && (x < c.upper || (x == c.upper && c.upper_closed))
}

/// Join two first-hit partitions over the same exact closed factor domain.
///
/// Returns feasible event pairs in increasing factor order. At a shared upper
/// endpoint, the sweep whose interval ends *open* advances first; the closed
/// interval may still meet the other sweep's next cell at that endpoint. Event
/// indices strictly decrease with increasing factor, so no compatible pair
/// can recur. Runtime and output size are linear in the number of cells.
pub fn join_scale_cells(
    left: &[FirstScaleCell],
    right: &[FirstScaleCell],
) -> Result<Vec<[Option<usize>; 2]>, String> {
    if !valid_partition(left) || !valid_partition(right) {
        return Err("Malformed acquired first-hit partition".into());
    }
    if left[0].lower != right[0].lower
        || left[left.len() - 1].upper != right[right.len() - 1].upper
    {
        return Err("First-hit partitions have different factor domains".into());
    }

    let mut aligned = Vec::new();
    let (mut i, mut j) = (0, 0);
    while let (Some(a), Some(b)) = (left.get(i), right.get(j)) {
        let lo = a.lower.max(b.lower);
        let hi = a.upper.min(b.upper);
        if lo < hi || (lo == hi && contains(a, lo) && contains(b, lo)) {
            aligned.push([a.event, b.event]);
        }
        match (a.upper, a.upper_closed).cmp(&(b.upper, b.upper_closed)) {
            Ordering::Less => i += 1,
            Ordering::Greater => j += 1,
            Ordering::Equal => {
                i += 1;
                j += 1;
            }
        }
    }
    Ok(aligned)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cell(lo: u32, hi: u32, lc: bool, uc: bool, event: Option<usize>) -> FirstScaleCell {
        FirstScaleCell {
            lower: ScaleRatio::new(lo.into(), 1.0).unwrap(),
            upper: ScaleRatio::new(hi.into(), 1.0).unwrap(),
            lower_closed: lc,
            upper_closed: uc,
            event,
        }
    }

    #[test]
    fn ties_at_identical_and_opposite_boundary_closures() {
        let a = [cell(1, 2, true, false, None), cell(2, 3, true, true, Some(0))];
        let b = [cell(1, 2, true, true, Some(3)), cell(2, 3, false, true, Some(2))];
        assert_eq!(join_scale_cells(&a, &a).unwrap(), [[None, None], [Some(0), Some(0)]]);
        assert_eq!(
            join_scale_cells(&a, &b).unwrap(),
            [[None, Some(3)], [Some(0), Some(3)], [Some(0), Some(2)]]
        );
        assert_eq!(
            join_scale_cells(&b, &a).unwrap(),
            [[Some(3), None], [Some(3), Some(0)], [Some(2), Some(0)]]
        );
    }

    #[test]
    fn singleton_and_max_index_are_not_lost() {
        let a = [cell(1, 2, true, false, None), cell(2, 2, true, true, Some(usize::MAX))];
        let b = [cell(1, 2, true, true, Some(0))];
        assert_eq!(join_scale_cells(&a, &b).unwrap(), [[None, Some(0)], [Some(usize::MAX), Some(0)]]);
        let singleton = [cell(2, 2, true, true, Some(1))];
        assert_eq!(join_scale_cells(&singleton, &singleton).unwrap(), [[Some(1), Some(1)]]);
    }

    #[test]
    fn rejects_holes_overlap_nonmonotone_and_different_domains() {
        let okay = [cell(1, 3, true, true, Some(1))];
        for bad in [
            [cell(1, 2, true, true, None), cell(2, 3, true, true, Some(0))],
            [cell(1, 2, true, false, None), cell(2, 3, false, true, Some(0))],
            [cell(1, 2, true, false, Some(0)), cell(2, 3, true, true, Some(1))],
            [cell(1, 2, true, false, Some(1)), cell(2, 3, true, true, Some(1))],
            [cell(1, 2, false, true, None), cell(2, 3, false, true, Some(1))],
        ] {
            assert!(join_scale_cells(&okay, &bad).is_err());
        }
        assert!(join_scale_cells(&okay, &[cell(1, 4, true, true, None)]).is_err());
        assert!(join_scale_cells(&okay, &[]).is_err());
    }

    #[test]
    fn rejects_individually_feasible_but_incompatible_cell_combination() {
        let a = [cell(1, 2, true, false, Some(1)), cell(2, 4, true, true, Some(0))];
        let b = [cell(1, 3, true, false, Some(1)), cell(3, 4, true, true, Some(0))];
        assert_eq!(
            join_scale_cells(&a, &b).unwrap(),
            [[Some(1), Some(1)], [Some(0), Some(1)], [Some(0), Some(0)]]
        );
    }
}
