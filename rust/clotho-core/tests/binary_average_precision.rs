use clotho_core::classification_metrics::{binary_average_precision as ap, ClassificationMetricsError as E};

#[test]
fn equal_scores_are_threshold_blocks_not_rows_or_trapezoids() {
    let scores = [0.9, 0.9, 0.5, 0.5, -0.0, 0.0];
    let y = [1.0, 0.0, 0.0, 1.0, 1.0, 0.0];
    assert_eq!(ap(&y, &scores), Ok(Some(0.5)));
    let shuffled = [3, 1, 5, 0, 4, 2];
    assert_eq!(ap(&shuffled.map(|i| y[i]), &shuffled.map(|i| scores[i])), Ok(Some(0.5)));
    assert_eq!(ap(&[0.0, 1.0], &[f64::from_bits(1), -0.0]), Ok(Some(0.5)));
    assert_eq!(ap(&[0.0, 1.0], &[0.0, f64::from_bits(1)]), Ok(Some(1.0)));
}

#[test]
fn precision_weights_recall_increments_not_distinct_ranks() {
    let actual = ap(&[0.0, 1.0, 1.0, 1.0, 0.0], &[0.9, 0.8, 0.8, 0.4, 0.3]).unwrap().unwrap();
    let expected = 25.0 / 36.0; // ((2 * 2/3) + (1 * 3/4)) / 3
    assert!((actual - expected).abs() <= f64::EPSILON);
}

#[test]
fn validates_all_rows_even_if_a_class_is_absent() {
    assert_eq!(ap(&[], &[]), Err(E::Empty));
    assert_eq!(ap(&[1.0], &[]), Err(E::Shape));
    assert_eq!(ap(&[1.0, f64::NAN], &[f64::NAN, 1.0]), Err(E::InvalidLabel));
    assert_eq!(ap(&[1.0; 3], &[0.0, f64::INFINITY, 1.0]), Err(E::InvalidProbability));
    assert_eq!(ap(&[-0.0; 2], &[0.0, -0.01]), Err(E::InvalidProbability));
    assert_eq!(ap(&[-0.0; 2], &[0.0, 1.0]), Ok(None));
    assert_eq!(ap(&[1.0; 2], &[0.0, 1.0]), Ok(Some(1.0)));
}

#[test]
fn rare_positives_and_large_permutations_remain_bounded() {
    let n = 20_000;
    let mut y = vec![0.0; n];
    let mut scores = vec![0.5; n];
    y[n - 1] = 1.0;
    scores[n - 1] = 0.0;
    let expected = Some(1.0 / n as f64);
    assert_eq!(ap(&y, &scores), Ok(expected));
    y.reverse();
    scores.reverse();
    assert_eq!(ap(&y, &scores), Ok(expected));
}
