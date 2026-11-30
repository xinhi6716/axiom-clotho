use clotho_core::group_interval_comparison::{compare_interval_coverage, IntervalComparisonError};
use clotho_core::group_interval_diagnostics::{
    evaluate_group_intervals, GroupIntervalDiagnostic, IntervalDiagnosticError as Error,
    IntervalObservation,
};
use clotho_core::group_interval_strata::stratify_group_interval_coverage;
use clotho_core::group_max_calibration::{CalibrationRow, RowKey, MAX_CALIBRATION_ROWS};
use clotho_core::group_max_intervals::{
    calibrate_group_max_intervals, GroupMaxIntervals, QueryCenter, QueryInterval,
};

const Q: RowKey<'static> = RowKey { group: "query", row: "a" };
const OTHER: RowKey<'static> = RowKey { group: "query", row: "b" };
const ROSTER: [RowKey<'static>; 1] = [Q];
const OBS: [IntervalObservation<'static>; 1] = [IntervalObservation { key: Q, value: 0.0 }];

fn finite(
    groups: usize, rank: usize, radius: f64, key: RowKey<'static>,
) -> GroupMaxIntervals<'static> {
    GroupMaxIntervals::Finite {
        groups, rank, radius,
        intervals: vec![QueryInterval { key, lower: -1.0, upper: 1.0 }],
    }
}

#[test]
fn all_consumers_reject_impossible_group_max_metadata() {
    let valid = finite(2, 1, 1.0, Q);
    let invalid = [
        GroupMaxIntervals::InsufficientFinite { groups: 0, rank: 1 },
        GroupMaxIntervals::InsufficientFinite { groups: 1, rank: 1 },
        GroupMaxIntervals::InsufficientFinite { groups: 1, rank: 3 },
        GroupMaxIntervals::InsufficientFinite { groups: usize::MAX, rank: 0 },
        GroupMaxIntervals::InsufficientFinite {
            groups: MAX_CALIBRATION_ROWS + 1, rank: MAX_CALIBRATION_ROWS + 2,
        },
        finite(0, 0, 1.0, Q),
        finite(2, 0, 1.0, Q),
        finite(2, 3, 1.0, Q),
        finite(MAX_CALIBRATION_ROWS + 1, 1, 1.0, Q),
        finite(2, 1, f64::NAN, Q),
        finite(2, 1, f64::INFINITY, Q),
        finite(2, 1, -1.0, Q),
        finite(2, 1, f64::MAX, Q),
    ];
    for forged in &invalid {
        assert_eq!(
            evaluate_group_intervals(&ROSTER, forged, &OBS), Err(Error::InvalidBounds),
            "unexpected single-arm result for {forged:?}"
        );
        assert_eq!(
            stratify_group_interval_coverage(&ROSTER, forged, &OBS), Err(Error::InvalidBounds)
        );
        assert_eq!(
            compare_interval_coverage(&ROSTER, forged, &valid, &OBS),
            Err(IntervalComparisonError::Left(Error::InvalidBounds))
        );
        assert_eq!(
            compare_interval_coverage(&ROSTER, &valid, forged, &OBS),
            Err(IntervalComparisonError::Right(Error::InvalidBounds))
        );
    }
}

#[test]
fn malformed_rosters_and_observations_keep_priority() {
    let forged = finite(0, 0, f64::NAN, OTHER);
    let invalid_obs = [IntervalObservation { key: Q, value: f64::NAN }];
    assert_eq!(
        evaluate_group_intervals(&ROSTER, &forged, &invalid_obs), Err(Error::NonfiniteObservation)
    );
    assert_eq!(
        evaluate_group_intervals(&ROSTER, &forged, &OBS), Err(Error::RosterMismatch)
    );
    let valid_insufficient = GroupMaxIntervals::InsufficientFinite { groups: 1, rank: 2 };
    assert_eq!(
        compare_interval_coverage(&ROSTER, &valid_insufficient, &forged, &OBS),
        Err(IntervalComparisonError::Right(Error::RosterMismatch))
    );
}

#[test]
fn genuine_calibrator_outputs_score_or_report_without_zero_coverage() {
    let labels: Vec<_> = (0..MAX_CALIBRATION_ROWS).map(|i| format!("train-{i:05}")).collect();
    let expected: Vec<_> = labels.iter().map(|label| RowKey { group: label, row: "r" }).collect();
    let calibration: Vec<_> = expected.iter().map(|&key| CalibrationRow {
        key, observed: f64::from_bits(f64::MAX.to_bits() - 1), prediction: 0.0,
    }).collect();
    let centers = [QueryCenter { key: Q, center: 0.0 }];
    let fitted = |num, den| {
        calibrate_group_max_intervals(&expected, &calibration, &ROSTER, &centers, num, den).unwrap()
    };
    let accepted = fitted(MAX_CALIBRATION_ROWS as u64, MAX_CALIBRATION_ROWS as u64 + 1);
    assert!(matches!(accepted, GroupMaxIntervals::Finite { rank: MAX_CALIBRATION_ROWS, .. }));
    assert!(matches!(
        evaluate_group_intervals(&ROSTER, &accepted, &OBS),
        Ok(GroupIntervalDiagnostic::Scored { rows_covered: 1, .. })
    ));
    let insufficient = fitted(u64::MAX - 1, u64::MAX);
    let result = stratify_group_interval_coverage(&ROSTER, &insufficient, &OBS).unwrap();
    assert_eq!(result.strata, None);
    assert!(matches!(result.overall, GroupIntervalDiagnostic::InsufficientFinite {
        calibration_groups: MAX_CALIBRATION_ROWS, rank, rows: 1, groups: 1,
    } if rank == MAX_CALIBRATION_ROWS + 1));
    assert_eq!(
        compare_interval_coverage(&ROSTER, &accepted, &insufficient, &OBS),
        Err(IntervalComparisonError::InsufficientFinite { left: false, right: true })
    );
}
