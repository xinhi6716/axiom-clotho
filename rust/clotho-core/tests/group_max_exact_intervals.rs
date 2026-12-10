use clotho_core::group_max_calibration::{CalibrationRow, RowKey};
use clotho_core::group_max_intervals::{
    calibrate_group_max_exact_intervals, calibrate_group_max_intervals, GroupMaxIntervals,
    QueryCenter, QueryIntervalError,
};

const C: RowKey<'static> = RowKey { group: "cal", row: "c" };
const Q: RowKey<'static> = RowKey { group: "query", row: "q" };

// Independent neighbour oracle for finite endpoints, including signed zero
// and finite extremes (their outward neighbour is an infinity).
fn next_larger(x: f64) -> f64 {
    assert!(x.is_finite());
    if x == 0.0 { f64::from_bits(1) }
    else if x > 0.0 { f64::from_bits(x.to_bits() + 1) }
    else { f64::from_bits(x.to_bits() - 1) }
}

fn exact(radius: f64, center: f64) -> (f64, f64) {
    let calibration = CalibrationRow { key: C, observed: radius, prediction: 0.0 };
    let query = QueryCenter { key: Q, center };
    let result = calibrate_group_max_exact_intervals(&[C], &[calibration], &[Q], &[query], 1, 2);
    let GroupMaxIntervals::Finite { intervals, .. } = result.unwrap() else { panic!() };
    (intervals[0].lower, intervals[0].upper)
}

#[test]
fn midpoint_ties_guard_and_finite_maximum_are_distinguished() {
    let calibration = CalibrationRow { key: C, observed: 1.0, prediction: 0.0 };
    let query = QueryCenter { key: Q, center: 1.0 };
    let GroupMaxIntervals::Finite { intervals, .. } =
        calibrate_group_max_intervals(&[C], &[calibration], &[Q], &[query], 1, 2).unwrap()
        else { panic!() };
    let t = f64::from_bits((1023 - 53) << 52);
    let nearest = exact(1.0, 1.0);
    assert_eq!(nearest, (-t, 2.0));
    assert!((intervals[0].lower - 1.0).abs() > 1.0);
    assert!((-next_larger(-nearest.0) - 1.0).abs() > 1.0);
    assert_eq!(exact(f64::MAX, 1.0), (-f64::MAX, f64::MAX));
    assert_eq!(exact(0.0, -0.0).0.to_bits(), (-0.0_f64).to_bits());
    assert_eq!(exact(f64::from_bits(1), -0.0), (-f64::from_bits(1), f64::from_bits(1)));
}

#[test]
fn endpoints_and_neighbors_certify_many_distinct_binary64_cutoffs() {
    let mut seed = 17_u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        let value = f64::from_bits(seed);
        if value.is_finite() { value } else { 1.0 }
    };
    for _ in 0..4096 {
        let (center, radius) = (next(), next().abs());
        let (lower, upper) = exact(radius, center);
        assert!(lower.is_finite() && upper.is_finite() && lower <= center && center <= upper);
        let good = |y: f64| y.is_finite() && (y - center).abs() <= radius;
        assert!(good(lower) && good(upper));
        assert!(!good(-next_larger(-lower)) && !good(next_larger(upper)));
        let sample = next();
        assert_eq!(lower <= sample && sample <= upper, good(sample));
    }
}

#[test]
fn roster_validation_and_unavailable_cutoff_are_unchanged() {
    let calibration = CalibrationRow { key: C, observed: 1.0, prediction: 0.0 };
    let invalid = QueryCenter { key: Q, center: f64::NAN };
    assert_eq!(
        calibrate_group_max_exact_intervals(&[C], &[calibration], &[Q], &[invalid], 3, 4),
        Err(QueryIntervalError::NonfiniteCenter)
    );
    let overlap = QueryCenter { key: C, center: 1.0 };
    assert_eq!(
        calibrate_group_max_exact_intervals(&[C], &[calibration], &[C], &[overlap], 3, 4),
        Err(QueryIntervalError::GroupOverlap)
    );
    let valid = QueryCenter { key: Q, center: 1.0 };
    assert_eq!(
        calibrate_group_max_exact_intervals(&[C], &[calibration], &[Q], &[valid], 3, 4),
        Ok(GroupMaxIntervals::InsufficientFinite { groups: 1, rank: 2 })
    );
}
