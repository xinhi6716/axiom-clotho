use clotho_core::group_interval_diagnostics::{evaluate_group_intervals, GroupIntervalDiagnostic, IntervalObservation};
use clotho_core::group_max_calibration::{CalibrationRow, RowKey};
use clotho_core::group_max_intervals::{
    calibrate_group_max_intervals, GroupMaxIntervals, QueryCenter, QueryIntervalError,
};

const CAL: RowKey<'static> = RowKey { group: "calibration", row: "1" };
const QUERY: [RowKey<'static>; 3] = [
    RowKey { group: "query", row: "1" },
    RowKey { group: "query", row: "2" },
    RowKey { group: "query", row: "3" },
];

#[test]
fn zero_center_membership_equals_rounded_residual_at_adjacent_binary64_scores() {
    let mut seed = 8413069_u64;
    for bits in (1..=32)
        .chain((f64::MIN_POSITIVE.to_bits()-8)..=(f64::MIN_POSITIVE.to_bits()+8))
        .chain((1.0_f64.to_bits()-4)..=(1.0_f64.to_bits()+4))
        .chain((0..460).map(|_| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            1 + (seed >> 1) % (f64::MAX.to_bits() - 1)
        }))
    {
        let r = f64::from_bits(bits);
        let scores = [r, f64::from_bits(bits + 1), f64::from_bits(bits - 1)];
        for sign in [1.0, -1.0] {
            let center = 0.0 * sign;
            let calibration = [CalibrationRow { key: CAL, observed: r, prediction: 0.0 }];
            let queries = QUERY.map(|key| QueryCenter { key, center });
            let observations = std::array::from_fn::<_, 3, _>(|i| IntervalObservation {
                key: QUERY[i],
                value: scores[i] * sign,
            });
            let prediction = calibrate_group_max_intervals(
                &[CAL], &calibration, &QUERY, &queries, 1, 2,
            ).unwrap();
            let GroupMaxIntervals::Finite { ref intervals, .. } = prediction else {
                panic!("expected finite interval");
            };
            for (bound, row) in intervals.iter().zip(observations) {
                let by_residual = (row.value - center).abs() <= r;
                let by_score = bound.lower <= row.value && row.value <= bound.upper;
                assert_eq!(by_score, by_residual, "r={r:e}, y={:e}", row.value);
            }
            assert!(matches!(
                evaluate_group_intervals(&QUERY, &prediction, &observations).unwrap(),
                GroupIntervalDiagnostic::Scored { rows_covered: 2, groups_fully_covered: 0, .. }
            ));
        }
    }
}

#[test]
fn maximum_finite_radius_admits_signed_zero_centers_only() {
    let calibration = [CalibrationRow { key: CAL, observed: f64::MAX, prediction: 0.0 }];
    // Force reordered center binding rather than the aligned route.
    let roster = [QUERY[2], QUERY[1], QUERY[0]];
    let signed_zeros = [
        QueryCenter { key: QUERY[1], center: -0.0 },
        QueryCenter { key: QUERY[2], center: 0.0 },
        QueryCenter { key: QUERY[0], center: -0.0 },
    ];
    let result = calibrate_group_max_intervals(&[CAL], &calibration, &roster, &signed_zeros, 1, 2);
    let Ok(GroupMaxIntervals::Finite { intervals, radius, .. }) = result else {
        panic!("expected finite max-radius zero-centered bounds, got {result:?}");
    };
    assert_eq!(radius, f64::MAX);
    for (row, key) in intervals.iter().zip(roster) {
        assert_eq!(row.key, key);
        assert_eq!((row.lower, row.upper), (-f64::MAX, f64::MAX));
    }
    let mut mixed = signed_zeros;
    mixed[0].center = f64::from_bits(1);
    assert_eq!(
        calibrate_group_max_intervals(&[CAL], &calibration, &roster, &mixed, 1, 2),
        Err(QueryIntervalError::NonfiniteBound)
    );
}
