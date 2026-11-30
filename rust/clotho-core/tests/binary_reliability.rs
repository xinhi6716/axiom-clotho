use clotho_core::classification_metrics::{
    binary_reliability, BinaryReliabilityError, ClassificationMetricsError,
};

#[test]
fn classifies_binary64_at_true_rational_boundaries() {
    let ordinary = 0.3_f64;
    let above = f64::from_bits(ordinary.to_bits() + 1);
    assert_eq!(ordinary * 10.0, 3.0); // Rounded multiplication is not a valid bin locator.
    let p = [-0.0, f64::from_bits(1), ordinary, above, 0.5, 1.0];
    let result = binary_reliability(&[1., 0., 0., 1., 1., 1.], &p, 10).unwrap();
    let expected = [2, 0, 1, 1, 0, 1, 0, 0, 0, 1];
    assert_eq!(result.bins.iter().map(|b| b.count).collect::<Vec<_>>(), expected);
    for (bin, n) in result.bins.iter().zip(expected) {
        assert_eq!(bin.mean_probability.is_none(), n == 0);
        assert_eq!(bin.observed_positive_rate.is_none(), n == 0);
        assert_eq!(bin.absolute_gap.is_none(), n == 0);
    }
    assert_eq!(result.bins[2].mean_probability, Some(ordinary));
    assert_eq!(result.bins[3].mean_probability, Some(above));
    let last = binary_reliability(&[1.], &[1.], 4096).unwrap();
    assert_eq!(last.bins[4095].count, 1);
    assert_eq!(last.maximum_calibration_error, 0.0);
}

#[test]
fn computes_row_weighted_and_maximum_gap_from_distinct_denominators() {
    let result = binary_reliability(&[0., 1., 1., 1.], &[0., 0.25, 0.25, 0.75], 2).unwrap();
    assert_eq!(result.bins[0].count, 3);
    assert_eq!(result.bins[0].positives, 2);
    assert_eq!(result.bins[0].mean_probability, Some(1. / 6.));
    assert_eq!(result.bins[0].observed_positive_rate, Some(2. / 3.));
    assert_eq!(result.bins[0].absolute_gap, Some(0.5));
    assert_eq!(result.bins[1].absolute_gap, Some(0.25));
    assert_eq!(result.expected_calibration_error, 0.4375);
    assert_eq!(result.maximum_calibration_error, 0.5);
}

#[test]
fn rejects_invalid_cohorts_without_dropping_rows() {
    use BinaryReliabilityError::{Cohort, InvalidBinCount};
    use ClassificationMetricsError::{Empty, InvalidLabel, InvalidProbability, Shape};
    for count in [0, 4097, usize::MAX] {
        assert_eq!(binary_reliability(&[0.], &[0.], count), Err(InvalidBinCount));
    }
    assert_eq!(binary_reliability(&[], &[], 1), Err(Cohort(Empty)));
    assert_eq!(binary_reliability(&[0.], &[], 1), Err(Cohort(Shape)));
    assert_eq!(binary_reliability(&[0., 2.], &[0., 1.], 1), Err(Cohort(InvalidLabel)));
    for p in [f64::NAN, f64::INFINITY, -0.01, 1.01] {
        assert_eq!(binary_reliability(&[0., 1.], &[0., p], 1), Err(Cohort(InvalidProbability)));
    }
}
