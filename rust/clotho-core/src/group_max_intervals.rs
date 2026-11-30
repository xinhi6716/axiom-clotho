//! Construct finite group-max prediction intervals on a declared query roster.
//! Group IDs are declarations, not authenticated physical identity. Coverage
//! requires the assumptions in [crate::group_max_calibration], including
//! consistent roster construction; the code cannot verify those assumptions.
//! Finite intervals conservatively contain every finite binary64 observation
//! accepted by the rounded residual-score threshold; they may be wider than
//! that set. Zero-centered intervals exactly match the rounded-score test.
use crate::group_max_calibration::{
    calibrate_group_max, valid_key, CalibrationRow, GroupMaxCutoff, GroupMaxError, RowKey,
    MAX_CALIBRATION_ROWS,
};
use std::collections::{BTreeSet, HashMap, HashSet};

#[derive(Clone, Copy, Debug)]
pub struct QueryCenter<'a> {
    pub key: RowKey<'a>,
    pub center: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QueryInterval<'a> {
    pub key: RowKey<'a>,
    pub lower: f64,
    pub upper: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub enum GroupMaxIntervals<'a> {
    Finite {
        groups: usize,
        rank: usize,
        radius: f64,
        intervals: Vec<QueryInterval<'a>>,
    },
    InsufficientFinite { groups: usize, rank: usize },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueryIntervalError {
    Calibration(GroupMaxError),
    QueryCapacity,
    EmptyQueryRoster,
    InvalidQueryKey,
    QueryRosterMismatch,
    GroupOverlap,
    NonfiniteCenter,
    NonfiniteBound,
}

fn step(x: f64, upward: bool) -> f64 {
    if x == 0.0 {
        let subnormal = f64::from_bits(1);
        return if upward { subnormal } else { -subnormal };
    }
    let bits = x.to_bits();
    f64::from_bits(if (x > 0.0) == upward { bits + 1 } else { bits - 1 })
}

// With |a| >= |b|, finite round-to-nearest s, and gradual underflow,
// FastTwoSum gives the exact rounding residual b - (s - a). All arithmetic
// here is binary64, with no fast-math or fused operation.
fn outward_sum(x: f64, y: f64, upward: bool) -> Result<f64, QueryIntervalError> {
    let (a, b) = if x.abs() >= y.abs() { (x, y) } else { (y, x) };
    let s = a + b;
    if !s.is_finite() {
        return Err(QueryIntervalError::NonfiniteBound);
    }
    let error = b - (s - a);
    let bound = if (upward && error > 0.0) || (!upward && error < 0.0) {
        step(s, upward)
    } else {
        s
    };
    if bound.is_finite() { Ok(bound) } else { Err(QueryIntervalError::NonfiniteBound) }
}

// Declared group IDs compare independently of within-group row order.
fn group_rosters_overlap(calibration: &[RowKey<'_>], query: &[RowKey<'_>]) -> bool {
    if calibration.len() >= 16 && query.len() >= 16
        && calibration.windows(2).all(|rows| rows[0].group <= rows[1].group)
        && query.windows(2).all(|rows| rows[0].group <= rows[1].group)
    {
        // Ordered rosters can be checked without materializing a group set.
        if calibration.last().unwrap().group < query[0].group
            || query.last().unwrap().group < calibration[0].group
        {
            return false;
        }
        let (mut c, mut q) = (0, 0);
        while c < calibration.len() && q < query.len() {
            match calibration[c].group.cmp(query[q].group) {
                std::cmp::Ordering::Less => c += 1,
                std::cmp::Ordering::Greater => q += 1,
                std::cmp::Ordering::Equal => return true,
            }
        }
        return false;
    }
    // A small sparse group vocabulary favors the ordered set. For larger
    // unordered rosters with visibly varied groups, index the shorter
    // roster using borrowed IDs and avoid a full roster sort.
    let (indexed, probed) = if calibration.len() <= query.len() {
        (calibration, query)
    } else {
        (query, calibration)
    };
    if indexed.len() >= 256 && has_varied_groups(indexed) {
        let mut groups = HashSet::with_capacity(128);
        groups.extend(indexed.iter().map(|row| row.group));
        return probed.iter().any(|row| groups.contains(row.group));
    }
    // A singleton vocabulary can be probed without allocating a set at all.
    // Otherwise index the smaller roster even when only the tree path is
    // warranted; asymmetric requests can differ by 20,000x in row count.
    if let [only] = indexed {
        return probed.iter().any(|row| row.group == only.group);
    }
    let groups: BTreeSet<_> = indexed.iter().map(|row| row.group).collect();
    probed.iter().any(|row| groups.contains(row.group))
}

fn has_varied_groups(roster: &[RowKey<'_>]) -> bool {
    let mut sample = [""; 8];
    let mut count = 0;
    for row in roster.iter().take(16) {
        if !sample[..count].contains(&row.group) {
            sample[count] = row.group;
            count += 1;
            if count == sample.len() {
                return true;
            }
        }
    }
    false
}

/// Validate an independently declared query roster and return bounds in that
/// roster's order. Query inputs have no observations. Calibration and query
/// group strings must be disjoint, even if their row components differ.
/// Other separations (such as model-training groups) remain caller obligations.
/// Check all query keys and centers even when the rank has no finite cutoff.
pub fn calibrate_group_max_intervals<'a>(
    calibration_roster: &[RowKey<'_>],
    calibration_rows: &[CalibrationRow<'_>],
    query_roster: &[RowKey<'a>],
    query_centers: &[QueryCenter<'_>],
    numerator: u64,
    denominator: u64,
) -> Result<GroupMaxIntervals<'a>, QueryIntervalError> {
    calibrate_intervals(
        calibration_roster, calibration_rows, query_roster, query_centers,
        numerator, denominator, false,
    )
}

/// Return the smallest closed interval containing every finite binary64
/// observation whose rounded residual passes the calibrated cutoff.
///
/// For each query center `c`, a finite observation `y` belongs to the returned
/// interval exactly when `(y - c).abs() <= radius` in binary64 arithmetic.
/// Unlike [`calibrate_group_max_intervals`], this entry point makes no claim about
/// real observations not representable in binary64, and does not add an outward
/// guard. It has the same calibration, input validation, and declared roster
/// checks. It does not change the coverage assumptions or authenticate groups.
pub fn calibrate_group_max_exact_intervals<'a>(
    calibration_roster: &[RowKey<'_>],
    calibration_rows: &[CalibrationRow<'_>],
    query_roster: &[RowKey<'a>],
    query_centers: &[QueryCenter<'_>],
    numerator: u64,
    denominator: u64,
) -> Result<GroupMaxIntervals<'a>, QueryIntervalError> {
    calibrate_intervals(
        calibration_roster, calibration_rows, query_roster, query_centers,
        numerator, denominator, true,
    )
}

fn calibrate_intervals<'a>(
    calibration_roster: &[RowKey<'_>],
    calibration_rows: &[CalibrationRow<'_>],
    query_roster: &[RowKey<'a>],
    query_centers: &[QueryCenter<'_>],
    numerator: u64,
    denominator: u64,
    exact_binary64: bool,
) -> Result<GroupMaxIntervals<'a>, QueryIntervalError> {
    if query_roster.len() > MAX_CALIBRATION_ROWS || query_centers.len() > MAX_CALIBRATION_ROWS {
        return Err(QueryIntervalError::QueryCapacity);
    }
    if query_roster.is_empty() {
        return Err(QueryIntervalError::EmptyQueryRoster);
    }
    if !query_roster.iter().copied().chain(query_centers.iter().map(|r| r.key)).all(valid_key) {
        return Err(QueryIntervalError::InvalidQueryKey);
    }
    if query_roster.len() != query_centers.len() {
        return Err(QueryIntervalError::QueryRosterMismatch);
    }
    // Aligned, strictly ordered keys already establish a one-to-one match.
    // Otherwise consume an exact-key index in roster order: removing each
    // match rejects duplicate expected keys as well as missing identities.
    let ascending = query_roster[0] <= query_roster[query_roster.len() - 1];
    let ordered = || query_roster.windows(2).all(|keys| {
        if ascending { keys[0] < keys[1] } else { keys[0] > keys[1] }
    });
    let mut reversed = false;
    let realigned = if query_roster.iter().copied().eq(query_centers.iter().map(|r| r.key)) && ordered() {
        None
    } else if query_roster[0] == query_centers[query_centers.len() - 1].key
        && query_roster[query_roster.len() - 1] == query_centers[0].key
        && query_roster.iter().copied().eq(query_centers.iter().rev().map(|r| r.key))
        && ordered()
    {
        // An exactly reversed center series binds without copying values.
        reversed = true;
        None
    } else {
        let mut supplied: HashMap<_, _> =
            query_centers.iter().map(|r| ((r.key.group, r.key.row), r.center)).collect();
        if supplied.len() != query_centers.len() {
            return Err(QueryIntervalError::QueryRosterMismatch);
        }
        Some(
            query_roster
                .iter()
                .map(|key| {
                    supplied.remove(&(key.group, key.row)).ok_or(QueryIntervalError::QueryRosterMismatch)
                })
                .collect::<Result<Vec<_>, _>>()?,
        )
    };
    if !query_centers.iter().all(|r| r.center.is_finite()) {
        return Err(QueryIntervalError::NonfiniteCenter);
    }
    let cutoff = calibrate_group_max(calibration_roster, calibration_rows, numerator, denominator)
        .map_err(QueryIntervalError::Calibration)?;
    if group_rosters_overlap(calibration_roster, query_roster) {
        return Err(QueryIntervalError::GroupOverlap);
    }
    match cutoff {
        GroupMaxCutoff::InsufficientFinite { groups, rank } => {
            Ok(GroupMaxIntervals::InsufficientFinite { groups, rank })
        }
        GroupMaxCutoff::Finite { groups, rank, radius } => {
            // A positive finite rounded score <= radius implies the exact
            // absolute residual is below the next greater binary64 number.
            // Use that conservative radius, and outward-round both endpoints.
            // For zero, distinct finite binary64 values differ by at least
            // the minimum subnormal, so their rounded subtraction is nonzero.
            let guard = if radius == 0.0 { radius } else { step(radius, true) };
            let intervals = match realigned {
                Some(values) => build_intervals(query_roster, values, radius, guard, exact_binary64),
                None if reversed => build_intervals(query_roster, query_centers.iter().rev().map(|r| r.center), radius, guard, exact_binary64),
                None => build_intervals(query_roster, query_centers.iter().map(|r| r.center), radius, guard, exact_binary64),
            }?;
            Ok(GroupMaxIntervals::Finite { groups, rank, radius, intervals })
        }
    }
}

// IEEE binary64 payloads become monotonically ordered integer keys under
// complementing negative bits and setting the sign bit on nonnegative ones.
// Signed zeros are adjacent and have identical cutoff membership.
const SIGN: u64 = 1 << 63;

fn ordered_bits(value: f64) -> u64 {
    let bits = value.to_bits();
    if bits & SIGN == 0 { bits | SIGN } else { !bits }
}

fn from_ordered_bits(key: u64) -> f64 {
    f64::from_bits(if key & SIGN == 0 { !key } else { key & !SIGN })
}

fn exact_bounds(center: f64, radius: f64) -> (f64, f64) {
    let c = ordered_bits(center);
    let accepted = |key| (from_ordered_bits(key) - center).abs() <= radius;
    // Rounded subtraction is monotone in its first operand, including the
    // overflow-to-infinity tails. There is one true run around center.
    let (mut lower, mut hi) = (ordered_bits(-f64::MAX), c);
    while lower < hi {
        let mid = lower + (hi - lower) / 2;
        if accepted(mid) { hi = mid; } else { lower = mid + 1; }
    }
    let (mut lo, mut upper) = (c, ordered_bits(f64::MAX));
    while lo < upper {
        let width = upper - lo;
        let mid = lo + width / 2 + width % 2;
        if accepted(mid) { lo = mid; } else { upper = mid - 1; }
    }
    (from_ordered_bits(lower), from_ordered_bits(upper))
}

fn build_intervals<'a>(
    roster: &[RowKey<'a>],
    centers: impl IntoIterator<Item = f64>,
    radius: f64,
    guard: f64,
    exact_binary64: bool,
) -> Result<Vec<QueryInterval<'a>>, QueryIntervalError> {
    roster.iter().copied().zip(centers).map(|(key, center)| {
        // Preserve even a signed-zero center for a point cutoff.
        let (lower, upper) = if radius == 0.0 {
            (center, center)
        } else if center == 0.0 {
            // Subtracting either signed zero cannot change |y|, so no
            // residual guard is needed, even at the maximum finite radius.
            (-radius, radius)
        } else if exact_binary64 {
            exact_bounds(center, radius)
        } else {
            (outward_sum(center, -guard, false)?, outward_sum(center, guard, true)?)
        };
        Ok(QueryInterval { key, lower, upper })
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: RowKey<'static> = RowKey { group: "train", row: "1" };
    const B: RowKey<'static> = RowKey { group: "held", row: "1" };
    const C: RowKey<'static> = RowKey { group: "held", row: "2" };
    const CAL: CalibrationRow<'static> = CalibrationRow {
        key: A, observed: f64::EPSILON / 4.0, prediction: 0.0,
    };

    #[test]
    fn reversed_center_binding_keeps_roster_order_and_signed_point_bounds() {
        let calibration = [CalibrationRow { key: A, observed: 0.0, prediction: 0.0 }];
        let roster = [B, C];
        let mut centers = [
            QueryCenter { key: C, center: 3.0 },
            QueryCenter { key: B, center: -0.0 },
        ];
        let interval = calibrate_group_max_intervals(&[A], &calibration, &roster, &centers, 1, 2).unwrap();
        let GroupMaxIntervals::Finite { intervals, .. } = interval else { panic!("expected finite"); };
        assert_eq!(intervals[0].key, B);
        assert_eq!(intervals[0].lower.to_bits(), (-0.0_f64).to_bits());
        assert_eq!(intervals[0].upper.to_bits(), (-0.0_f64).to_bits());
        assert_eq!(intervals[1].key, C);
        assert_eq!(intervals[1].lower, 3.0);
        assert_eq!(intervals[1].upper, 3.0);
        centers[1].key = C;
        centers[1].center = f64::NAN;
        assert_eq!(
            calibrate_group_max_intervals(&[A], &calibration, &roster, &centers, 1, 2),
            Err(QueryIntervalError::QueryRosterMismatch),
        );
    }

    #[test]
    fn ordered_overlap_ignores_row_ids_and_matches_unordered_fallback() {
        let even: Vec<_> = (0..16).map(|i| format!("g{:02}", 2 * i)).collect();
        let odd: Vec<_> = (0..16).map(|i| format!("g{:02}", 2 * i + 1)).collect();
        let calibration: Vec<_> = even.iter().map(|g| RowKey { group: g, row: "cal" }).collect();
        let mut query: Vec<_> = odd.iter().map(|g| RowKey { group: g, row: "query" }).collect();
        assert!(!group_rosters_overlap(&calibration, &query));
        query[15].group = &even[15];
        assert!(group_rosters_overlap(&calibration, &query));
        query.reverse();
        assert!(group_rosters_overlap(&calibration, &query));
        query[0].group = &odd[15];
        assert!(!group_rosters_overlap(&calibration, &query));
        let mut repeated = calibration.clone();
        repeated[0].group = &even[1];
        assert!(!group_rosters_overlap(&repeated, &query));
    }

    #[test]
    fn indexed_unordered_overlap_is_symmetric_with_shared_groups_only() {
        let calibration_names: Vec<_> = (0..520).rev().map(|i| format!("a:{i:04}")).collect();
        let query_names: Vec<_> = (0..270).rev().map(|i| format!("z:{i:04}")).collect();
        let calibration: Vec<_> = calibration_names.iter().map(|g| RowKey { group: g, row: "cal" }).collect();
        let mut query: Vec<_> = query_names.iter().map(|g| RowKey { group: g, row: "query" }).collect();
        assert!(has_varied_groups(&query));
        assert!(!group_rosters_overlap(&calibration, &query));
        assert!(!group_rosters_overlap(&query, &calibration));
        query[255].group = calibration[519].group;
        assert!(group_rosters_overlap(&calibration, &query));
        assert!(group_rosters_overlap(&query, &calibration));
    }

    #[test]
    fn matches_query_keys_and_emits_roster_order_with_outward_bounds() {
        let q = [QueryCenter { key: C, center: -1.0 }, QueryCenter { key: B, center: 1.0 }];
        let result = calibrate_group_max_intervals(&[A], &[CAL], &[B, C], &q, 1, 2).unwrap();
        let plus = f64::from_bits(1.0f64.to_bits() + 1);
        let minus = f64::from_bits(1.0f64.to_bits() - 1);
        assert_eq!(result, GroupMaxIntervals::Finite {
            groups: 1, rank: 1, radius: f64::EPSILON / 4.0,
            intervals: vec![
                QueryInterval { key: B, lower: minus, upper: plus },
                QueryInterval { key: C, lower: -plus, upper: -minus },
            ],
        });
        assert_eq!(outward_sum(1.0, 1.0, true), Ok(2.0));
        assert_eq!(outward_sum(0.0, f64::from_bits(1), true), Ok(f64::from_bits(1)));
    }

    #[test]
    fn exact_alignment_matches_shuffled_rows_and_rejects_duplicate_keys_before_values() {
        let cal = CalibrationRow { observed: 0.0, ..CAL };
        let b = QueryCenter { key: B, center: -0.0 };
        let c = QueryCenter { key: C, center: 2.0 };
        let x = calibrate_group_max_intervals(&[A], &[cal], &[B, C], &[b, c], 1, 2).unwrap();
        let y = calibrate_group_max_intervals(&[A], &[cal], &[B, C], &[c, b], 1, 2).unwrap();
        assert_eq!(x, y);
        if let GroupMaxIntervals::Finite { intervals, .. } = y {
            assert_eq!(intervals[0].lower.to_bits(), (-0.0_f64).to_bits());
            assert_eq!(intervals[1].lower.to_bits(), 2.0_f64.to_bits());
        } else {
            panic!("expected finite intervals");
        }
        let bad = QueryCenter { center: f64::NAN, ..b };
        assert_eq!(
            calibrate_group_max_intervals(&[A], &[cal], &[B, B], &[bad, c], 1, 2),
            Err(QueryIntervalError::QueryRosterMismatch)
        );
        assert_eq!(
            calibrate_group_max_intervals(&[A], &[cal], &[B, C], &[bad, b], 1, 2),
            Err(QueryIntervalError::QueryRosterMismatch)
        );
    }

    #[test]
    fn insufficient_still_validates_binding_and_group_overlap() {
        let q = QueryCenter { key: B, center: 1.0 };
        assert_eq!(calibrate_group_max_intervals(&[A], &[CAL], &[B], &[q], 19, 20),
            Ok(GroupMaxIntervals::InsufficientFinite { groups: 1, rank: 2 }));
        assert_eq!(calibrate_group_max_intervals(&[A], &[CAL], &[B, C], &[q,q], 19, 20),
            Err(QueryIntervalError::QueryRosterMismatch));
        let repeated_group = RowKey { group: A.group, row: "different" };
        let r = QueryCenter { key: repeated_group, center: 1.0 };
        assert_eq!(calibrate_group_max_intervals(&[A], &[CAL], &[repeated_group], &[r], 19, 20),
            Err(QueryIntervalError::GroupOverlap));
        let bad = QueryCenter { center: f64::NAN, ..q };
        assert_eq!(calibrate_group_max_intervals(&[A], &[CAL], &[B], &[bad], 19, 20),
            Err(QueryIntervalError::NonfiniteCenter));
    }

    #[test]
    fn finite_rounded_sum_can_have_no_finite_outward_bound() {
        let q = QueryCenter { key: B, center: f64::MAX };
        assert_eq!(calibrate_group_max_intervals(&[A], &[CAL], &[B], &[q], 1, 2),
            Err(QueryIntervalError::NonfiniteBound));
        let zero_cal = CalibrationRow { observed: 0.0, ..CAL };
        let z = QueryCenter { key: B, center: -0.0 };
        let result = calibrate_group_max_intervals(&[A], &[zero_cal], &[B], &[z], 1, 2).unwrap();
        match result {
            GroupMaxIntervals::Finite { intervals, .. } => {
                assert!(intervals[0].lower.is_sign_negative());
                assert!(intervals[0].upper.is_sign_negative());
            }
            other => panic!("unexpected result: {other:?}"),
        }
    }

    #[test]
    fn contains_rounded_tie_hidden_by_cancellation_and_refuses_max_guard() {
        let cal = CalibrationRow { observed: 1.0, ..CAL };
        let q = QueryCenter { key: B, center: -1.0 };
        let y = f64::EPSILON / 4.0;
        assert_eq!((y - q.center).abs(), 1.0);
        let result = calibrate_group_max_intervals(&[A], &[cal], &[B], &[q], 1, 2).unwrap();
        match result {
            GroupMaxIntervals::Finite { intervals, radius, .. } => {
                assert_eq!(radius, 1.0);
                assert!(intervals[0].lower <= y && y <= intervals[0].upper);
            }
            other => panic!("unexpected result: {other:?}"),
        }
        let max = CalibrationRow { observed: f64::MAX, ..CAL };
        assert_eq!(calibrate_group_max_intervals(&[A], &[max], &[B], &[q], 1, 2),
            Err(QueryIntervalError::NonfiniteBound));
        let smallest = f64::from_bits(1);
        assert_ne!((smallest - 0.0).abs(), 0.0);
        assert_ne!((f64::MIN_POSITIVE - f64::from_bits(f64::MIN_POSITIVE.to_bits()-1)).abs(), 0.0);
    }
}

#[cfg(test)]
mod overlap_tests {
    use super::*;

    #[test]
    fn asymmetric_overlap_matches_pairwise_oracle() {
        let names: Vec<_> = (0..520).map(|n| format!("group-{n:04}")).collect();
        for small_len in [0, 1, 2, 7, 15, 16, 31, 255, 256] {
            let small: Vec<_> = (0..small_len).rev().map(|i| RowKey {
                group: &names[i], row: "small",
            }).collect();
            let mut large: Vec<_> = (0..260).map(|i| RowKey {
                group: &names[260 + (113*i)%260], row: "large",
            }).collect();
            for shared in [false, true] {
                if shared && !small.is_empty() {
                    large[249].group = small[small.len()-1].group;
                }
                let expected = small.iter().any(|a| large.iter().any(|b| a.group == b.group));
                assert_eq!(group_rosters_overlap(&small, &large), expected);
                assert_eq!(group_rosters_overlap(&large, &small), expected);
            }
        }
    }
}
