//! Conservative subdivision of a finite, closed, one-dimensional domain.
//! The cells cover the *real interval*, not just its representable floats:
//! adjacent cells share exactly the same boundary. A surviving cell is not a
//! witness for even one feasible parameter value.

use std::collections::VecDeque;

/// A limit on subdivision, not on the resolution of binary64.
pub const MAX_PARTITION_DEPTH: u8 = 64;
/// Bound the number of returned cells (and thus the number of calls).
pub const MAX_PARTITION_LEAVES: usize = 65_536;

#[derive(Clone, Debug, PartialEq)]
pub enum CellTest<T> {
    /// The caller certifies exclusion on the entire *closed* cell.
    Excluded(T),
    /// Recheck smaller cells if a split is possible and permitted.
    Refine(T),
    /// The caller elects to leave this cell unexcluded without further splits.
    Retained(T),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PartitionStatus {
    Excluded,
    Retained,
    /// Further refinement was requested, but the maximum depth was reached.
    ResolutionLimit,
    /// A split would exceed the global leaf count.
    BudgetLimit,
    /// A singleton, or no binary64 value strictly between the endpoints.
    Adjacent,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PartitionCell<T> {
    pub bounds: [f64; 2],
    /// The root has depth zero.
    pub depth: u8,
    /// Evidence from the call on this cell, never inherited from a parent.
    pub evidence: T,
    pub status: PartitionStatus,
}

// Finite endpoints have already been validated. Do not use a half-open or
// rounded-away boundary to simulate disjoint children: that can discard an
// interval between two consecutive floats.
fn interior_pivot([lo, hi]: [f64; 2]) -> Option<f64> {
    if lo == hi {
        return None;
    }
    // A difference across signs can overflow; a sum on the same side can
    // overflow. Exact rounding-to-nearest of the average is not required.
    let mid = if lo < 0.0 && hi > 0.0 {
        (lo + hi) * 0.5
    } else {
        lo + (hi - lo) * 0.5
    };
    if lo < mid && mid < hi {
        return Some(if mid == 0.0 { 0.0 } else { mid });
    }
    // If the arithmetic lands on an endpoint, distinguish a rounding tie
    // from true adjacency. Both representations of zero are the same number.
    let bits = if lo == 0.0 {
        1
    } else if lo < 0.0 {
        lo.to_bits() - 1
    } else {
        lo.to_bits() + 1
    };
    let successor = f64::from_bits(bits);
    (successor < hi).then_some(if successor == 0.0 { 0.0 } else { successor })
}

/// Classify in breadth-first order, left before right; return all terminal
/// cells in increasing coordinate order. A successful run with L returned
/// cells evaluated exactly 2L-1 cells. Splits, not classifier decisions,
/// consume leaf budget. Even at a limit the cell itself is always tested.
/// On a refinement request, adjacency takes precedence over depth, then
/// budget. A classifier error aborts without returning a partial partition.
///
/// An exclusion is only as sound as the supplied whole-cell classifier. The
/// other statuses say why subdivision stopped, not that the cell is feasible.
pub fn partition_interval<T, F>(
    initial: [f64; 2],
    max_depth: u8,
    max_leaves: usize,
    mut classify: F,
) -> Result<Vec<PartitionCell<T>>, String>
where
    F: FnMut([f64; 2]) -> Result<CellTest<T>, String>,
{
    if !initial.iter().all(|v| v.is_finite()) || initial[0] > initial[1] {
        return Err("Initial interval must have finite ordered endpoints".into());
    }
    if max_depth > MAX_PARTITION_DEPTH || !(1..=MAX_PARTITION_LEAVES).contains(&max_leaves) {
        return Err(format!(
            "Partition requires depth <= {MAX_PARTITION_DEPTH} and 1..={MAX_PARTITION_LEAVES} leaves"
        ));
    }

    let mut queue = VecDeque::from([(initial, 0)]);
    let mut output = Vec::new();
    let mut leaf_count = 1;
    while let Some((bounds, depth)) = queue.pop_front() {
        let (status, evidence) = match classify(bounds)? {
            CellTest::Excluded(t) => (PartitionStatus::Excluded, t),
            CellTest::Retained(t) => (PartitionStatus::Retained, t),
            CellTest::Refine(t) => match interior_pivot(bounds) {
                None => (PartitionStatus::Adjacent, t),
                Some(_) if depth == max_depth => (PartitionStatus::ResolutionLimit, t),
                Some(_) if leaf_count == max_leaves => (PartitionStatus::BudgetLimit, t),
                Some(pivot) => {
                    leaf_count += 1;
                    queue.push_back(([bounds[0], pivot], depth + 1));
                    queue.push_back(([pivot, bounds[1]], depth + 1));
                    continue;
                }
            },
        };
        output.push(PartitionCell { bounds, depth, evidence, status });
    }
    output.sort_unstable_by(|a, b| a.bounds[0].total_cmp(&b.bounds[0]));
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::{CellTest::*, PartitionStatus as St, *};

    fn check_cover<T>(bounds: [f64; 2], cells: &[PartitionCell<T>]) {
        assert_eq!(cells.first().unwrap().bounds[0].to_bits(), bounds[0].to_bits());
        assert_eq!(cells.last().unwrap().bounds[1].to_bits(), bounds[1].to_bits());
        for c in cells {
            assert!(c.bounds.iter().all(|x| x.is_finite()));
            assert!(c.bounds[0] <= c.bounds[1]);
            if cells.len() > 1 {
                assert!(c.bounds[0] < c.bounds[1]);
            }
        }
        for p in cells.windows(2) {
            assert_eq!(p[0].bounds[1].to_bits(), p[1].bounds[0].to_bits());
        }
    }

    #[test]
    fn validate_even_if_classifier_would_accept() {
        let mut runs = 0;
        let mut classify = |_| { runs += 1; Ok(Retained(())) };
        for b in [[2.0, 1.0], [f64::NAN, 1.0], [0.0, f64::NAN],
                  [f64::NEG_INFINITY, 0.0], [0.0, f64::INFINITY]] {
            assert!(partition_interval(b, 1, 1, &mut classify).is_err());
        }
        for (d, n) in [(65, 1), (0, 0), (0, 65_537)] {
            assert!(partition_interval([0.0, 1.0], d, n, &mut classify).is_err());
        }
        assert_eq!(runs, 0);
    }

    #[test]
    fn callback_outcomes_override_limits_and_keep_this_cells_nonclone_evidence() {
        #[derive(Debug, PartialEq)]
        struct Token([f64; 2]);
        let out = partition_interval([-1.0, 1.0], 1, 2, |b| {
            Ok(if b == [-1.0, 1.0] { Refine(Token(b)) }
               else if b[0] < 0.0 { Retained(Token(b)) }
               else { Excluded(Token(b)) })
        }).unwrap();
        assert_eq!(out.iter().map(|c| c.status).collect::<Vec<_>>(),
                   [St::Retained, St::Excluded]);
        assert!(out.iter().all(|c| c.evidence == Token(c.bounds) && c.depth == 1));
        let mut calls = 0;
        let res = partition_interval([-1.0, 1.0], 8, 20, |b| {
            calls += 1;
            if b[0] == 0.0 { Err("bad evidence".into()) } else { Ok(Refine(())) }
        });
        assert_eq!(res, Err("bad evidence".into()));
        assert_eq!(calls, 3);
    }

    #[test]
    fn scheduling_is_breadth_first_and_return_order_is_spatial() {
        let mut seen = Vec::new();
        let cells = partition_interval([0.0, 8.0], 8, 5, |b| {
            seen.push(b);
            Ok(Refine(seen.len()))
        }).unwrap();
        assert_eq!(seen, [[0.,8.], [0.,4.], [4.,8.], [0.,2.], [2.,4.],
                          [4.,6.], [6.,8.], [0.,1.], [1.,2.]]);
        assert_eq!(cells.iter().map(|c| (c.depth, c.evidence)).collect::<Vec<_>>(),
                   [(3,8), (3,9), (2,5), (2,6), (2,7)]);
        assert!(cells.iter().all(|c| c.status == St::BudgetLimit));
        check_cover([0.0, 8.0], &cells);
    }

    #[test]
    fn singleton_depth_and_budget_are_distinct_stops() {
        for (b, d, n, why) in [
            ([-0.0, 0.0], 0, 1, St::Adjacent),
            ([0.0, -0.0], 0, 1, St::Adjacent),
            ([f64::MAX, f64::MAX], 64, 65_536, St::Adjacent),
            ([-1.0, 1.0], 0, 1, St::ResolutionLimit),
            ([-1.0, 1.0], 64, 1, St::BudgetLimit),
        ] {
            let cells = partition_interval(b, d, n, |v| Ok(Refine(v))).unwrap();
            assert_eq!(cells.len(), 1);
            assert_eq!(cells[0].status, why);
            assert_eq!(cells[0].evidence, b);
            check_cover(b, &cells);
        }
    }

    #[test]
    fn retain_interiors_between_adjacent_floats_and_split_across_zero() {
        let t = f64::from_bits(1);
        let prev_max = f64::from_bits(f64::MAX.to_bits() - 1);
        for b in [[-t, -0.0], [-0.0, t], [prev_max, f64::MAX], [-f64::MAX, -prev_max],
                  [1.0, f64::from_bits(1.0f64.to_bits() + 1)]] {
            let cells = partition_interval(b, 64, 65_536, |_| Ok(Refine(()))).unwrap();
            assert_eq!(cells.len(), 1);
            assert_eq!(cells[0].status, St::Adjacent);
            check_cover(b, &cells);
        }
        for b in [[-t, t], [-f64::MAX, f64::MAX],
                  [prev_max / 2.0, f64::MAX], [-f64::MAX, -prev_max / 2.0]] {
            let cells = partition_interval(b, 1, 2, |_| Ok(Refine(()))).unwrap();
            assert_eq!(cells.len(), 2);
            check_cover(b, &cells);
        }
    }

    #[test]
    fn complete_lattice_walks_near_zero_and_exponent_transitions() {
        // Independently build short runs by enumerating consecutive bit
        // patterns. Every representable cut must appear, without enumerating
        // floats in the implementation, including across the sign boundary.
        let tiny: Vec<_> = (1..=12).rev().map(|i| -f64::from_bits(i))
            .chain((0..=12).map(f64::from_bits)).collect();
        let mut neighborhoods = vec![tiny];
        for base in [f64::MIN_POSITIVE.to_bits(), 1.0_f64.to_bits(),
                     (2.0_f64).powi(500).to_bits(), f64::MAX.to_bits() - 12] {
            let p: Vec<_> = (base-12..=base+12).map(f64::from_bits).collect();
            neighborhoods.push(p.iter().rev().map(|v| -*v).collect());
            neighborhoods.push(p);
        }
        for points in neighborhoods {
            for i in 0..points.len() {
                for j in i..points.len() {
                    let b = [points[i], points[j]];
                    let mut calls = 0;
                    let cells = partition_interval(b, 64, 32, |_| {
                        calls += 1;
                        Ok(Refine(()))
                    }).unwrap();
                    check_cover(b, &cells);
                    assert_eq!(calls, 2 * cells.len() - 1);
                    assert!(cells.iter().all(|c| c.status == St::Adjacent));
                    assert_eq!(cells.len(), (j-i).max(1));
                    for (k, c) in cells.iter().enumerate() {
                        assert_eq!(c.bounds, [points[i+k], points[(i+k+1).min(j)]]);
                    }
                }
            }
        }
    }

    #[test]
    fn disconnected_survivors_and_a_root_exactly_on_a_shared_boundary() {
        let roots = [-0.71, 0.0, 0.625];
        let b = [-1.0, 1.0];
        let mut calls = 0;
        let cells = partition_interval(b, 6, 64, |[lo, hi]| {
            calls += 1;
            let n = roots.iter().filter(|&&r| lo <= r && r <= hi).count();
            Ok(if n == 0 { Excluded(n) } else { Refine(n) })
        }).unwrap();
        check_cover(b, &cells);
        assert_eq!(calls, cells.len() * 2 - 1);
        for r in roots {
            assert!(cells.iter().any(|c| c.bounds[0] <= r && r <= c.bounds[1]
                                         && c.status != St::Excluded));
            assert!(!cells.iter().any(|c| c.bounds[0] <= r && r <= c.bounds[1]
                                          && c.status == St::Excluded));
        }
        assert!(cells.iter().any(|c| c.status == St::Excluded &&
            -0.71 < c.bounds[0] && c.bounds[1] < 0.0));
        assert!(cells.iter().any(|c| c.status == St::Excluded &&
            0.0 < c.bounds[0] && c.bounds[1] < 0.625));
        let shared_zero = cells.iter().filter(|c| c.bounds.contains(&0.0)).count();
        assert_eq!(shared_zero, 2);
    }
}
