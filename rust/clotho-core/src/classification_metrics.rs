//! Dependency-free, unweighted metrics for binary labels and positive-class
//! probabilities. These summaries do not establish calibration, independence,
//! or scientific validity, and do not select a decision threshold.

use std::{cmp::Ordering, fmt};

/// Probabilities used for log loss are clipped to
/// `[LOG_LOSS_EPSILON, 1 - LOG_LOSS_EPSILON]`.
///
/// This fixed value, rather than a platform-dependent tolerance, makes losses
/// finite for probabilities exactly zero or one. Clipping affects only log
/// loss, not the decision threshold, Brier score, or ROC AUC.
pub const LOG_LOSS_EPSILON: f64 = 1e-15;

/// Invalid inputs to [`binary_metrics`] or [`binary_average_precision`].
/// Errors contain no individual values.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ClassificationMetricsError {
    /// No observations were supplied.
    Empty,
    /// Label and probability lengths differ.
    Shape,
    /// A label is not exactly zero or one, or is not finite.
    InvalidLabel,
    /// A probability is not finite or is outside the closed unit interval.
    InvalidProbability,
    /// The threshold is not finite or is outside the closed unit interval.
    InvalidThreshold,
    /// At least one probability error is nonzero, but its mean square rounded to zero.
    BrierUnderflow,
}

impl fmt::Display for ClassificationMetricsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Empty => "Classification inputs must not be empty.",
            Self::Shape => "Label and probability lengths must match.",
            Self::InvalidLabel => "Binary labels must be finite and exactly zero or one.",
            Self::InvalidProbability => "Probabilities must be finite and between zero and one.",
            Self::InvalidThreshold => {
                "The decision threshold must be finite and between zero and one."
            }
            Self::BrierUnderflow => {
                "Brier score underflowed to zero despite a nonzero probability error."
            }
        })
    }
}

impl std::error::Error for ClassificationMetricsError {}

/// Unweighted binary classification metrics, with one as the positive class.
///
/// Undefined ratios are represented by `None`, not an artificial zero or one.
/// The confusion counts sum to `n_positive + n_negative`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BinaryMetrics {
    /// Fraction of labels predicted correctly, `(tp + tn) / n`.
    pub accuracy: f64,
    /// Mean of sensitivity and specificity. `None` when either actual class
    /// is absent, including single-row inputs.
    pub balanced_accuracy: Option<f64>,
    /// `tp / (tp + fp)`. `None` when no row is predicted positive.
    pub precision: Option<f64>,
    /// `tp / (tp + fn_)`. `None` when no actual positive label is present.
    pub recall: Option<f64>,
    /// `2 * tp / (2 * tp + fp + fn_)`. `None` only when there are neither
    /// actual nor predicted positives. Zero when positive predictions or
    /// labels exist but none are correctly identified.
    pub f1: Option<f64>,
    /// Mean negative log likelihood, using natural logarithms and probabilities
    /// clipped with [`LOG_LOSS_EPSILON`]. Even perfect endpoint predictions
    /// therefore have a small positive log loss.
    pub log_loss: f64,
    /// Mean squared error of the original, unclipped probabilities.
    /// A returned zero requires all probabilities to equal their labels.
    pub brier: f64,
    /// Area under the receiver operating characteristic curve. Tied scores
    /// receive average ranks (equivalently, half credit for a tied pair).
    /// `None` when either actual class is absent. Uses original probabilities,
    /// independent of the decision threshold.
    pub roc_auc: Option<f64>,
    /// Number of actual positive labels.
    pub n_positive: usize,
    /// Number of actual negative labels.
    pub n_negative: usize,
    /// Number of actual positives predicted positive.
    pub tp: usize,
    /// Number of actual negatives predicted positive.
    pub fp: usize,
    /// Number of actual negatives predicted negative.
    pub tn: usize,
    /// Number of actual positives predicted negative. The trailing underscore
    /// avoids Rust's reserved `fn` keyword.
    pub fn_: usize,
}

/// Noninterpolated average precision for positive class one.
///
/// At each distinct score, admit the entire equal-score block before
/// computing precision. Sum each block's precision weighted by its recall
/// increment, using the original, unclipped scores. This is not trapezoidal
/// PR area, calibrated performance, or a decision-threshold recommendation.
/// Signed zeros tie, and permutations within ties cannot change the score.
/// Validated cohorts with no positives return `None`; all-positive cohorts
/// return `Some(1.0)`. No rows are removed. Uses O(n log n) time and O(n)
/// additional storage in the general case.
pub fn binary_average_precision(
    y_true: &[f64],
    probability: &[f64],
) -> Result<Option<f64>, ClassificationMetricsError> {
    if y_true.len() != probability.len() {
        return Err(ClassificationMetricsError::Shape);
    }
    if y_true.is_empty() {
        return Err(ClassificationMetricsError::Empty);
    }
    let mut positives = 0;
    for &label in y_true {
        if label != 0.0 && label != 1.0 {
            return Err(ClassificationMetricsError::InvalidLabel);
        }
        positives += usize::from(label == 1.0);
    }
    if probability.iter().any(|p| !(0.0..=1.0).contains(p)) {
        return Err(ClassificationMetricsError::InvalidProbability);
    }
    if positives == 0 {
        return Ok(None);
    }
    if positives == y_true.len() {
        return Ok(Some(1.0));
    }

    // For accepted finite nonnegative scores the positive binary64 bit
    // pattern orders scores numerically. Coalesce signed zero explicitly
    // before packing the below-sign-bit score with a one-bit label.
    let mut ranked: Vec<_> = probability.iter().zip(y_true).map(|(&score, &label)| {
        let key = if score == 0.0 { 0 } else { score.to_bits() };
        (key << 1) | u64::from(label == 1.0)
    }).collect();
    ranked.sort_unstable_by(|a, b| b.cmp(a));

    let (mut seen, mut hits) = (0, 0);
    let mut weighted = CompensatedSum::default();
    while seen < ranked.len() {
        let key = ranked[seen] >> 1;
        let mut delta = 0usize;
        while seen < ranked.len() && ranked[seen] >> 1 == key {
            delta += (ranked[seen] & 1) as usize;
            seen += 1;
        }
        hits += delta;
        if delta != 0 {
            weighted.add(delta as f64 * (hits as f64 / seen as f64));
        }
    }
    // The exact aggregate lies in [0, 1]. Bound any final floating-point
    // summation roundoff without altering supported precision increments.
    Ok(Some((weighted.total() / positives as f64).min(1.0)))
}

/// Rejected inputs to the fixed-bin probability reliability summary.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BinaryReliabilityError {
    /// The requested bin count is outside the supported range.
    InvalidBinCount,
    /// The label/probability cohort is invalid.
    Cohort(ClassificationMetricsError),
}

impl fmt::Display for BinaryReliabilityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidBinCount => f.write_str("Reliability requires between 1 and 4096 bins."),
            Self::Cohort(error) => fmt::Display::fmt(error, f),
        }
    }
}

impl std::error::Error for BinaryReliabilityError {}

/// One fixed probability bin. An empty bin has no empirical means or gap.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BinaryReliabilityBin {
    /// Number of rows in this bin.
    pub count: usize,
    /// Number of positive labels among those rows.
    pub positives: usize,
    /// Mean predicted probability without clipping.
    pub mean_probability: Option<f64>,
    /// Observed fraction of positive labels.
    pub observed_positive_rate: Option<f64>,
    /// Absolute difference between the empirical probability and label means.
    pub absolute_gap: Option<f64>,
}

/// A descriptive binary reliability summary over the caller's fixed bins.
#[derive(Clone, Debug, PartialEq)]
pub struct BinaryReliability {
    /// One entry per requested bin, in increasing probability order.
    pub bins: Vec<BinaryReliabilityBin>,
    /// Row-weighted absolute gap (equal-width binned ECE).
    pub expected_calibration_error: f64,
    /// Largest observed absolute gap, excluding empty bins.
    pub maximum_calibration_error: f64,
}

/// Compute equal-width binary probability reliability with exact bin membership.
///
/// Bin i means [i/bins, (i+1)/bins), except that the last bin includes
/// one. Evaluate these edges as exact rationals against the represented
/// binary64 probability, not a rounded multiply or rounded edge. For
/// example, the usual binary64 approximation to 0.3 is below exact 3/10.
/// Signed zeros share the first bin. All observations must have labels
/// exactly zero or one and finite probabilities in [0,1]; no rows are
/// removed. Means, gaps, and the final statistics are floating-point
/// approximations using compensated accumulation; empty bins have None.
///
/// The caller should choose the bin count before seeing outcomes. This
/// computes descriptive empirical gaps, not uncertainty, a calibration test,
/// a threshold, or a correction to the predictions. Counts and scores from
/// different bin definitions or cohorts need not be comparable. Time is
/// O(rows + bins) and additional storage O(bins).
pub fn binary_reliability(
    y_true: &[f64],
    probability: &[f64],
    bins: usize,
) -> Result<BinaryReliability, BinaryReliabilityError> {
    use BinaryReliabilityError::Cohort;
    if !(1..=4096).contains(&bins) {
        return Err(BinaryReliabilityError::InvalidBinCount);
    }
    if y_true.len() != probability.len() {
        return Err(Cohort(ClassificationMetricsError::Shape));
    }
    if y_true.is_empty() {
        return Err(Cohort(ClassificationMetricsError::Empty));
    }

    #[derive(Default)]
    struct Accumulator {
        count: usize,
        positives: usize,
        probabilities: CompensatedSum,
        residual: CompensatedSum,
    }

    let mut counts: Vec<_> = (0..bins).map(|_| Accumulator::default()).collect();
    for (&label, &score) in y_true.iter().zip(probability) {
        if label != 0.0 && label != 1.0 {
            return Err(Cohort(ClassificationMetricsError::InvalidLabel));
        }
        if !(0.0..=1.0).contains(&score) {
            return Err(Cohort(ClassificationMetricsError::InvalidProbability));
        }
        let item = &mut counts[exact_probability_bucket(score, bins)];
        item.count += 1;
        item.positives += usize::from(label == 1.0);
        item.probabilities.add(score);
        // Accumulate the two terms separately rather than round p-y on
        // every row or subtract two rounded reported means after the fact.
        item.residual.add(score);
        item.residual.add(-label);
    }

    let mut total_gap = CompensatedSum::default();
    let mut maximum_gap = 0.0_f64;
    let bins = counts.into_iter().map(|item| {
        if item.count == 0 {
            return BinaryReliabilityBin {
                count: 0, positives: 0, mean_probability: None,
                observed_positive_rate: None, absolute_gap: None,
            };
        }
        let n = item.count as f64;
        let abs_residual = item.residual.total().abs();
        total_gap.add(abs_residual);
        let gap = (abs_residual / n).min(1.0);
        maximum_gap = maximum_gap.max(gap);
        BinaryReliabilityBin {
            count: item.count,
            positives: item.positives,
            mean_probability: Some((item.probabilities.total() / n).clamp(0.0, 1.0)),
            observed_positive_rate: Some(item.positives as f64 / n),
            absolute_gap: Some(gap),
        }
    }).collect();

    Ok(BinaryReliability {
        bins,
        expected_calibration_error: (total_gap.total() / y_true.len() as f64).min(1.0),
        maximum_calibration_error: maximum_gap,
    })
}

/// The exact floor of the represented probability times the integer bin count.
fn exact_probability_bucket(score: f64, bins: usize) -> usize {
    let bits = score.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as u32;
    let fraction = bits & ((1 << 52) - 1);
    let (significand, shift) = if exponent == 0 {
        (fraction, 1074)
    } else {
        ((1 << 52) | fraction, 1075 - exponent)
    };
    let scaled = u128::from(significand) * bins as u128;
    let floor = scaled.checked_shr(shift).unwrap_or(0) as usize;
    floor.min(bins - 1)
}

/// Evaluate binary labels against probabilities of the positive class.
///
/// Inputs must be nonempty and equally sized. Labels must be exactly `0.0` or
/// `1.0`; signed zero is accepted as zero. Probabilities and the threshold must
/// be finite and in `[0, 1]`. A row is predicted positive when its original
/// probability is **greater than or equal to** `threshold`. Thus threshold
/// zero predicts every row positive, while threshold one predicts positive
/// only for probabilities exactly one.
///
/// Average-rank ROC AUC uses `O(n)` time and constant additional storage when
/// the probabilities are monotone, and otherwise `O(n log n)` time and `O(n)`
/// additional storage. Forecasts with only 0/1 scores also use linear time
/// and constant additional storage. Recognized two-score forecasts likewise
/// use linear reductions with constant additional storage, including for
/// fractional scores.
/// Metric sums use compensated addition. No inputs are
/// changed, and errors do not include raw row values or indices. A Brier score
/// that rounds to zero despite a nonzero error returns
/// [`ClassificationMetricsError::BrierUnderflow`]. Preliminary Brier results
/// at most twice the smallest normal are checked by summing exact squares.
/// The exact mean is rounded once when it falls in the minimum-subnormal
/// spacing range; other scores use compensated addition.
pub fn binary_metrics(
    y_true: &[f64],
    probability: &[f64],
    threshold: f64,
) -> Result<BinaryMetrics, ClassificationMetricsError> {
    if y_true.len() != probability.len() {
        return Err(ClassificationMetricsError::Shape);
    }
    if y_true.is_empty() {
        return Err(ClassificationMetricsError::Empty);
    }
    if !(0.0..=1.0).contains(&threshold) {
        return Err(ClassificationMetricsError::InvalidThreshold);
    }
    if y_true.iter().any(|&label| label != 0.0 && label != 1.0) {
        return Err(ClassificationMetricsError::InvalidLabel);
    }
    // An endpoint-only prefix is valid by construction; once a score is
    // not an endpoint, validate the remainder against the closed interval.
    let first_other = probability.iter().position(|&p| !((p == 0.0) | (p == 1.0)));
    let mut constant_fractional = false;
    if let Some(first) = first_other {
        // Intercept-only baselines commonly repeat one fractional score.
        // If the sample agrees, validate the repeated prefix by equality
        // and resume ordinary validation at the first different probability.
        let mut validate_from = first;
        if first == 0
            && probability.len() >= 32
            && (0.0..=1.0).contains(&probability[0])
            && probability[0] == probability[probability.len() - 1]
            && probability[0] == probability[probability.len() / 2]
        {
            validate_from = probability[1..]
                .iter()
                .position(|&p| p != probability[0])
                .map_or(probability.len(), |offset| offset + 1);
            constant_fractional = validate_from == probability.len();
        }
        if probability[validate_from..].iter().any(|p| !(0.0..=1.0).contains(p)) {
            return Err(ClassificationMetricsError::InvalidProbability);
        }
    }

    let mut tp = 0_usize;
    let mut actual_positive = 0_usize;
    let mut predicted_positive = 0_usize;
    let mut loss_sum = CompensatedSum::default();
    let mut brier_sum = CompensatedSum::default();
    let mut two_level_counts = None;

    if first_other.is_none() && y_true.len() >= 8 {
        let (high_positive, positives, high, loss, brier) = endpoint_sums(y_true, probability);
        two_level_counts = Some((high, high_positive));
        (actual_positive, loss_sum, brier_sum) = (positives, loss, brier);
        (tp, predicted_positive) = if threshold == 0.0 {
            (positives, y_true.len())
        } else {
            (high_positive, high)
        };
    } else if constant_fractional {
        (tp, actual_positive, predicted_positive, loss_sum, brier_sum) =
            constant_fractional_sums(y_true, probability[0], threshold);
    } else if let Some(two) = two_score_sums(y_true, probability, threshold) {
        (tp, actual_positive, predicted_positive, loss_sum, brier_sum) =
            (two.tp, two.actual, two.predicted, two.loss, two.brier);
        two_level_counts = Some((two.high_count, two.high_positive));
    } else {
        for (&label, &value) in y_true.iter().zip(probability) {
            let positive = label == 1.0;
            let classified_positive = value >= threshold;
            actual_positive += usize::from(positive);
            predicted_positive += usize::from(classified_positive);
            tp += usize::from(positive & classified_positive);
            let clipped = value.clamp(LOG_LOSS_EPSILON, 1.0 - LOG_LOSS_EPSILON);
            loss_sum.add(if positive {
                -clipped.ln()
            } else {
                -(-clipped).ln_1p()
            });
            let error = value - label;
            brier_sum.add(error * error);
        }
    }

    let n_positive = actual_positive;
    let n_negative = y_true.len() - n_positive;
    let fn_ = n_positive - tp;
    let fp = predicted_positive - tp;
    let tn = n_negative - fp;
    let count = y_true.len() as f64;
    let mut brier = brier_sum.total() / count;
    // Do not use the smallest normal itself as the preliminary cutoff:
    // rounded squares can place an exact boundary result just above it.
    if brier <= 2.0 * f64::MIN_POSITIVE && y_true.iter().zip(probability).any(|(y, p)| y != p) {
        brier = tiny_brier_exact(y_true, probability).unwrap_or(brier);
        if brier == 0.0 {
            return Err(ClassificationMetricsError::BrierUnderflow);
        }
    }
    let recall = ratio(tp as f64, n_positive as f64);
    let specificity = ratio(tn as f64, n_negative as f64);
    let balanced_accuracy = recall
        .zip(specificity)
        .map(|(sensitivity, specificity)| (sensitivity + specificity) * 0.5);
    // Convert before doubling or multiplying counts, avoiding usize overflow.
    let twice_tp = 2.0 * tp as f64;

    Ok(BinaryMetrics {
        accuracy: (tp + tn) as f64 / count,
        balanced_accuracy,
        precision: ratio(tp as f64, (tp + fp) as f64),
        recall,
        f1: ratio(twice_tp, twice_tp + fp as f64 + fn_ as f64),
        log_loss: loss_sum.total() / count,
        brier,
        roc_auc: if let Some((high, high_positive)) = two_level_counts {
            two_level_auc(n_positive, n_negative, high, high_positive)
        } else if constant_fractional {
            // With both classes, every pair contributes exactly half credit.
            (n_positive != 0 && n_negative != 0).then_some(0.5)
        } else {
            ranked_auc(y_true, probability, n_positive, n_negative, first_other.is_none())
        },
        n_positive,
        n_negative,
        tp,
        fp,
        tn,
        fn_,
    })
}

// Preserve row-wise compensated addition and the exact libm values; only
// hoist terms that depend on the fixed probability and binary label.
#[inline(never)]
fn constant_fractional_sums(
    labels: &[f64],
    probability: f64,
    threshold: f64,
) -> (usize, usize, usize, CompensatedSum, CompensatedSum) {
    let clipped = probability.clamp(LOG_LOSS_EPSILON, 1.0 - LOG_LOSS_EPSILON);
    let losses = [-(-clipped).ln_1p(), -clipped.ln()];
    let positive_error = probability - 1.0;
    let squares = [probability * probability, positive_error * positive_error];
    let mut loss = CompensatedSum::default();
    let mut brier = CompensatedSum::default();
    let mut actual = 0;
    for &label in labels {
        let positive = usize::from(label == 1.0);
        actual += positive;
        loss.add(losses[positive]);
        brier.add(squares[positive]);
    }
    let (tp, predicted) = if probability >= threshold { (actual, labels.len()) } else { (0, 0) };
    (tp, actual, predicted, loss, brier)
}

// Many thresholded/calibrated binary systems emit two confidence levels
// in arbitrary acquisition order. Hoist only the four per-score/label terms,
// preserving the original row-wise compensated addition and AUC tie weights.
struct TwoScoreSums {
    tp: usize,
    actual: usize,
    predicted: usize,
    loss: CompensatedSum,
    brier: CompensatedSum,
    high_count: usize,
    high_positive: usize,
}

#[inline(never)]
fn two_score_sums(labels: &[f64], probabilities: &[f64], threshold: f64) -> Option<TwoScoreSums> {
    if probabilities.len() < 256 {
        return None;
    }
    let first = probabilities[0];
    let second = probabilities[1..32].iter().copied().find(|&p| p != first)
        .unwrap_or(probabilities[probabilities.len() - 1]);
    if second == first {
        return None;
    }
    // Reject obvious continuous trajectories before doing a second scan.
    // Every score must still pass the full two-value membership check.
    if [probabilities.len() / 2, probabilities.len() - 1]
        .into_iter()
        .any(|i| probabilities[i] != first && probabilities[i] != second)
    {
        return None;
    }
    // Keep this separate from compensated addition: a rare third score, even
    // late in the acquisition, pays only a vectorizable membership pass.
    if probabilities.iter().fold(false, |other, &p| other | ((p != first) & (p != second))) {
        return None;
    }
    let (low, high) = if first < second { (first, second) } else { (second, first) };
    let losses = [low, high].map(|score| {
        let clipped = score.clamp(LOG_LOSS_EPSILON, 1.0 - LOG_LOSS_EPSILON);
        [-(-clipped).ln_1p(), -clipped.ln()]
    });
    let squares = [low, high].map(|score| {
        let positive_error = score - 1.0;
        [score * score, positive_error * positive_error]
    });
    let mut loss = CompensatedSum::default();
    let mut brier = CompensatedSum::default();
    let mut actual = 0;
    let mut high_count = 0;
    let mut high_positive = 0;
    for (&label, &score) in labels.iter().zip(probabilities) {
        let high_score = score == high;
        let positive = label == 1.0;
        actual += usize::from(positive);
        high_count += usize::from(high_score);
        high_positive += usize::from(high_score & positive);
        loss.add(losses[usize::from(high_score)][usize::from(positive)]);
        brier.add(squares[usize::from(high_score)][usize::from(positive)]);
    }
    let (tp, predicted) = if low >= threshold {
        (actual, labels.len())
    } else if high >= threshold {
        (high_positive, high_count)
    } else {
        (0, 0)
    };
    Some(TwoScoreSums { tp, actual, predicted, loss, brier, high_count, high_positive })
}

// Endpoints have only four distinct clipped losses. Evaluate the same
// expressions once, then still add each rounded term in input order.
#[inline(never)]
fn endpoint_sums(
    labels: &[f64],
    probabilities: &[f64],
) -> (usize, usize, usize, CompensatedSum, CompensatedSum) {
    // Use the runtime libm path, just like a clipped runtime probability:
    // compile-time transcendental folding need not use the target's libm.
    let low = std::hint::black_box(LOG_LOSS_EPSILON);
    let high = std::hint::black_box(1.0 - LOG_LOSS_EPSILON);
    let losses = [[-(-low).ln_1p(), -low.ln()], [-(-high).ln_1p(), -high.ln()]];
    let mut loss = CompensatedSum::default();
    let mut brier = CompensatedSum::default();
    let mut ones = 0;
    let mut actual = 0;
    let mut positive_ones = 0;

    for (&label, &value) in labels.iter().zip(probabilities) {
        let positive = label == 1.0;
        let one = value == 1.0;
        actual += usize::from(positive);
        ones += usize::from(one);
        positive_ones += usize::from(positive & one);
        loss.add(losses[usize::from(one)][usize::from(positive)]);
        brier.add(f64::from(u8::from(positive != one)));
    }
    (positive_ones, actual, ones, loss, brier)
}

// Integer units are 2^-2148, the square of the minimum subnormal. Even a
// sum of (usize::MAX) unit probability errors needs at most 2212 bits on a
// 64-bit target, so adding exact 106-bit squares cannot exhaust 35 limbs.
fn tiny_brier_exact(labels: &[f64], probabilities: &[f64]) -> Option<f64> {
    let mut sum = [0_u64; 35];
    for (&label, &p) in labels.iter().zip(probabilities) {
        // If a positive label has a nonzero error, its magnitude is at least
        // 2^-53 even before dividing by n, far outside this tiny-score path.
        if label == 1.0 && p != 1.0 {
            return None;
        }
        if label == 1.0 || p == 0.0 {
            continue;
        }
        let bits = p.to_bits();
        let exponent = (bits >> 52) as usize;
        let fraction = bits & ((1_u64 << 52) - 1);
        let mantissa = u128::from(if exponent == 0 { fraction } else { fraction | (1_u64 << 52) });
        let square = mantissa * mantissa;
        let shift = 2 * exponent.saturating_sub(1);
        add_shifted(&mut sum, square as u64, shift);
        add_shifted(&mut sum, (square >> 64) as u64, shift + 64);
    }

    // Divide by n * 2^1074 to convert to minimum-subnormal quanta. Split
    // above bit 1074 (16*64+50), leaving the low suffix for midpoint checks.
    if sum[18] >> 50 != 0 || sum[19..].iter().any(|&word| word != 0) {
        return None;
    }
    let high = u128::from(sum[16] >> 50)
        | (u128::from(sum[17]) << 14)
        | (u128::from(sum[18]) << 78);
    let n = labels.len() as u128;
    let quotient = high / n;
    let twice_remainder = 2 * (high % n);
    let suffix_top = sum[16] & ((1_u64 << 50) - 1);
    let lower_nonzero = || sum[..16].iter().any(|&word| word != 0);
    let midpoint = match twice_remainder.cmp(&n) {
        Ordering::Equal if suffix_top != 0 || lower_nonzero() => Ordering::Greater,
        Ordering::Less if twice_remainder + 1 == n => match suffix_top.cmp(&(1_u64 << 49)) {
            Ordering::Equal if lower_nonzero() => Ordering::Greater,
            other => other,
        },
        other => other,
    };
    let rounds_up =
        midpoint == Ordering::Greater || (midpoint == Ordering::Equal && quotient % 2 != 0);
    let rounded = quotient + u128::from(rounds_up);

    // The minimum-subnormal bit spacing persists through the first normal
    // binade. This defensive check keeps the specialized conversion scoped
    // to that spacing, including a carry into the next binade's first value.
    (rounded <= 1_u128 << 53).then(|| f64::from_bits(rounded as u64))
}

fn add_shifted(sum: &mut [u64; 35], word: u64, shift: usize) {
    let index = shift / 64;
    let intra = shift % 64;
    add_word(sum, word << intra, index);
    if intra != 0 {
        add_word(sum, word >> (64 - intra), index + 1);
    }
}

fn add_word(sum: &mut [u64; 35], mut word: u64, mut index: usize) {
    while word != 0 {
        let (value, carry) = sum[index].overflowing_add(word);
        sum[index] = value;
        word = u64::from(carry);
        index += 1;
    }
}

fn ratio(numerator: f64, denominator: f64) -> Option<f64> {
    if denominator == 0.0 {
        None
    } else {
        Some(numerator / denominator)
    }
}

fn ranked_auc(
    y_true: &[f64],
    probability: &[f64],
    n_positive: usize,
    n_negative: usize,
    endpoints_only: bool,
) -> Option<f64> {
    if n_positive == 0 || n_negative == 0 {
        return None;
    }
    // Hard 0/1 forecasts can mix arbitrarily in acquisition order.
    // Count their two ties instead of allocating and sorting a row per score.
    if endpoints_only {
        let mut high = 0;
        let mut high_positive = 0;
        for (&score, &label) in probability.iter().zip(y_true) {
            let one = score == 1.0;
            high += usize::from(one);
            high_positive += usize::from(one & (label == 1.0));
        }
        return two_level_auc(n_positive, n_negative, high, high_positive);
    }
    // A validated probability can have its sign bit set only for -0.0.
    // Shifting drops that sign (so both zeros tie), preserves all 63 score
    // bits in their numeric order, and leaves a low bit for the binary label.
    let encoded = probability
        .iter()
        .zip(y_true)
        .map(|(&score, &label)| (score.to_bits() << 1) | u64::from(label == 1.0));

    // Already ranked inputs need neither a copy nor a sort. Process both
    // directions in ascending score order so the sequence of floating-point
    // concordance increments matches the general sorting path.
    let descending = probability[0] > probability[probability.len() - 1];
    let concordance = if descending && probability.windows(2).all(|w| w[0] >= w[1]) {
        ordered_concordance(encoded.rev())
    } else if !descending && probability.windows(2).all(|w| w[0] <= w[1]) {
        ordered_concordance(encoded)
    } else if let Some(concordance) = few_score_concordance(probability.len(), encoded.clone()) {
        concordance
    } else {
        let mut ranked: Vec<u64> = encoded.collect();
        ranked.sort_unstable_by(|left, right| (left >> 1).cmp(&(right >> 1)));
        ordered_concordance(ranked.into_iter())
    };
    let pairs = n_positive as f64 * n_negative as f64;
    Some((concordance / pairs).clamp(0.0, 1.0))
}

// Quantized scores can come in any acquisition order. Keep the fast path
// bounded: on score nine, abandon it without consuming the rest of the rows.
fn few_score_concordance(n: usize, ranked: impl Iterator<Item = u64>) -> Option<f64> {
    const BINS: usize = 8;
    if n < 256 {
        return None;
    }
    let mut groups = [(0_u64, 0_usize, 0_usize); BINS];
    let mut used = 0;
    for row in ranked {
        let key = row >> 1;
        let i = match groups[..used].iter().position(|entry| entry.0 == key) {
            Some(i) => i,
            None if used < BINS => {
                let i = used;
                groups[i].0 = key;
                used += 1;
                i
            }
            None => return None,
        };
        let p = (row & 1) as usize;
        groups[i].1 += p;
        groups[i].2 += 1 - p;
    }
    groups[..used].sort_unstable_by_key(|entry| entry.0);
    let mut sum = CompensatedSum::default();
    let mut negatives_before = 0;
    for &(_, p, n) in &groups[..used] {
        add_tie_group(&mut sum, p, n, negatives_before);
        negatives_before += n;
    }
    Some(sum.total())
}

// The same raw two-score counts drive AUC for every decision threshold.
fn two_level_auc(
    n_positive: usize,
    n_negative: usize,
    high: usize,
    high_positive: usize,
) -> Option<f64> {
    if n_positive == 0 || n_negative == 0 {
        return None;
    }
    let high_negative = high - high_positive;
    let low_negative = n_negative - high_negative;
    let mut sum = CompensatedSum::default();
    add_tie_group(&mut sum, n_positive - high_positive, low_negative, 0);
    add_tie_group(&mut sum, high_positive, high_negative, low_negative);
    let pairs = n_positive as f64 * n_negative as f64;
    Some((sum.total() / pairs).clamp(0.0, 1.0))
}

fn add_tie_group(sum: &mut CompensatedSum, p: usize, n: usize, before: usize) {
    // Each positive wins against earlier negatives and receives half
    // credit for a same-score negative, or equivalently an average rank.
    sum.add(p as f64 * (before as f64 + 0.5 * n as f64));
}

fn ordered_concordance(mut ranked: impl Iterator<Item = u64>) -> f64 {
    let first = match ranked.next() {
        Some(row) => row,
        None => return 0.0,
    };
    let mut key = first >> 1;
    let mut positives = (first & 1) as usize;
    let mut negatives = 1 - positives;
    let mut negatives_before = 0_usize;
    let mut concordance = CompensatedSum::default();
    for row in ranked {
        let next_key = row >> 1;
        if next_key != key {
            add_tie_group(&mut concordance, positives, negatives, negatives_before);
            negatives_before += negatives;
            positives = 0;
            negatives = 0;
            key = next_key;
        }
        let positive = (row & 1) as usize;
        positives += positive;
        negatives += 1 - positive;
    }
    add_tie_group(&mut concordance, positives, negatives, negatives_before);
    concordance.total()
}

#[derive(Default)]
struct CompensatedSum {
    sum: f64,
    correction: f64,
}

impl CompensatedSum {
    fn add(&mut self, value: f64) {
        let next = self.sum + value;
        self.correction += if self.sum.abs() >= value.abs() {
            (self.sum - next) + value
        } else {
            (value - next) + self.sum
        };
        self.sum = next;
    }

    fn total(self) -> f64 {
        self.sum + self.correction
    }
}

#[cfg(test)]
mod quantized_auc_tests {
    use super::*;

    #[test]
    fn quantized_auc_bitwise_matches_sorted_fallback() {
        let scores = [-0.0_f64, 0.0, f64::from_bits(1), 0.05, 0.125, 0.25, 0.5, 0.875, 1.0];
        for size in [255, 256, 511, 4096, 20_000] {
            for seed in 1..12_u64 {
                let mut state = seed;
                let mut encoded = Vec::new();
                for _ in 0..size {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let score = scores[((state >> 26) % scores.len() as u64) as usize];
                    encoded.push((score.to_bits() << 1) | (state >> 57 & 1));
                }
                let got = few_score_concordance(size, encoded.iter().copied());
                if size < 256 {
                    assert!(got.is_none());
                } else {
                    encoded.sort_unstable_by_key(|row| row >> 1);
                    assert_eq!(got.unwrap().to_bits(), ordered_concordance(encoded.into_iter()).to_bits());
                }
            }
        }
    }

    #[test]
    fn ninth_score_abandons_bins_and_restarts_full_auc() {
        let scores: Vec<f64> = (0..512).map(|i| f64::from(i * 613 % 101) / 100.0).collect();
        let labels: Vec<f64> = (0..512).map(|i| f64::from(u8::from(i % 7 < 3))).collect();
        let mut rows: Vec<_> = scores.iter().zip(&labels)
            .map(|(&s, &y)| (s.to_bits() << 1) | u64::from(y == 1.0)).collect();
        assert!(few_score_concordance(rows.len(), rows.iter().copied()).is_none());
        rows.sort_unstable_by_key(|row| row >> 1);
        let p = labels.iter().filter(|&&y| y == 1.0).count();
        let n = labels.len() - p;
        let expected = ordered_concordance(rows.into_iter()) / (p * n) as f64;
        assert_eq!(ranked_auc(&labels, &scores, p, n, false).unwrap().to_bits(), expected.to_bits());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn endpoint_sums_preserve_runtime_loss_and_square_bits_in_input_order() {
        for n in [8, 9, 32, 4096] {
            for seed in 0..8 {
                let labels: Vec<_> = (0..n).map(|i| if (i ^ seed) % 7 < 3 { -0.0 } else { 1.0 }).collect();
                let probability: Vec<_> = (0..n).map(|i| if (i + seed) % 11 < 4 { -0.0 } else { 1.0 }).collect();
                for threshold in [-0.0, 0.5, 1.0] {
                    let result = binary_metrics(&labels, &probability, threshold).unwrap();
                    let mut loss = CompensatedSum::default();
                    let mut brier = CompensatedSum::default();
                    let mut confusion = [0; 4];
                    for (&label, &p) in labels.iter().zip(&probability) {
                        let clipped = std::hint::black_box(p).clamp(LOG_LOSS_EPSILON, 1.0 - LOG_LOSS_EPSILON);
                        loss.add(if label == 1.0 { -clipped.ln() } else { -(-clipped).ln_1p() });
                        let error = p - label;
                        brier.add(error * error);
                        confusion[2 * usize::from(label == 1.0) + usize::from(p >= threshold)] += 1;
                    }
                    assert_eq!([result.tn, result.fp, result.fn_, result.tp], confusion);
                    assert_eq!(result.log_loss.to_bits(), (loss.total() / n as f64).to_bits());
                    assert_eq!(result.brier.to_bits(), (brier.total() / n as f64).to_bits());
                }
            }
        }
    }

    #[test]
    fn endpoint_auc_uses_raw_counts_even_when_threshold_predicts_every_row_positive() {
        let labels: Vec<_> = (0..137).map(|i| if i % 11 < 4 { 1.0 } else { -0.0 }).collect();
        let scores: Vec<_> = (0..137).map(|i| if i % 5 < 2 { 1.0 } else { -0.0 }).collect();
        let mut twice_credit = 0;
        let mut pairs = 0;
        for (&label, &positive_score) in labels.iter().zip(&scores) {
            if label == 1.0 {
                for (&label, &negative_score) in labels.iter().zip(&scores) {
                    if label == 0.0 {
                        pairs += 1;
                        twice_credit += if positive_score == negative_score { 1 }
                            else if positive_score > negative_score { 2 } else { 0 };
                    }
                }
            }
        }
        let auc = twice_credit as f64 / (2.0 * pairs as f64);
        for threshold in [-0.0, f64::from_bits(1), 0.5, 1.0] {
            let result = binary_metrics(&labels, &scores, threshold).unwrap();
            assert_eq!(result.roc_auc.unwrap().to_bits(), auc.to_bits());
            if threshold == 0.0 {
                assert_eq!((result.tp, result.fp), (result.n_positive, result.n_negative));
                assert_eq!((result.tn, result.fn_), (0, 0));
            }
        }
    }

    #[test]
    fn constant_fractional_scores_keep_runtime_loss_and_tiny_brier_contract() {
        let labels: Vec<_> = (0..97).map(|i| if i % 3 == 0 { 1.0 } else { -0.0 }).collect();
        for p in [f64::from_bits(1), LOG_LOSS_EPSILON, 0.125, 0.5, f64::from_bits(1.0_f64.to_bits() - 1)] {
            let p = std::hint::black_box(p);
            let result = binary_metrics(&labels, &[p; 97], p).unwrap();
            let mut loss = CompensatedSum::default();
            let mut brier = CompensatedSum::default();
            for &label in &labels {
                let clipped = p.clamp(LOG_LOSS_EPSILON, 1.0 - LOG_LOSS_EPSILON);
                loss.add(if label == 1.0 { -clipped.ln() } else { -(-clipped).ln_1p() });
                let error = p - label;
                brier.add(error * error);
            }
            assert_eq!(result.roc_auc, Some(0.5));
            assert_eq!((result.tp, result.fp, result.fn_, result.tn), (33, 64, 0, 0));
            assert_eq!(result.log_loss.to_bits(), (loss.total() / 97.0).to_bits());
            assert_eq!(result.brier.to_bits(), (brier.total() / 97.0).to_bits());
        }
        assert_eq!(
            binary_metrics(&[0.0; 97], &[f64::from_bits(1); 97], 0.5),
            Err(ClassificationMetricsError::BrierUnderflow),
        );
        let mut almost = [0.5; 97];
        almost[95] = f64::NAN; // The constant probes cannot see this score.
        assert_eq!(
            binary_metrics(&labels, &almost, 0.5),
            Err(ClassificationMetricsError::InvalidProbability),
        );
    }

    #[test]
    fn two_score_optimization_preserves_scalar_terms_and_pair_credit() {
        let almost = f64::from_bits(0.5_f64.to_bits() + 1);
        for len in [255, 256, 257, 511] {
            for (low, high) in [(0.1, 0.9), (-0.0, 0.75), (0.5, almost), (0.25, 1.0)] {
                for order in 0..3 {
                    let label = |i: usize| f64::from(u8::from((i * 17 + (i % 19) * 11) % 43 < 19));
                    let probabilities: Vec<_> = (0..len).map(|i| match order {
                        0 if (i * 19 + (i % 11) * 13) % 62 < 23 => high,
                        1 if i < 4 => high,
                        2 if i % 3 == 1 => high,
                        _ if low == 0.0 && i % 2 == 0 => 0.0,
                        _ => low,
                    }).collect();
                    let y: Vec<_> = (0..len).map(label).collect();
                    let mut half_credits = 0;
                    let n_positive = y.iter().filter(|&&a| a == 1.0).count();
                    for (&yo, &po) in y.iter().zip(&probabilities) {
                        if yo == 1.0 {
                            for (&yn, &pn) in y.iter().zip(&probabilities) {
                                if yn == 0.0 {
                                    half_credits += if po > pn { 2 } else { usize::from(po == pn) };
                                }
                            }
                        }
                    }
                    let expected_auc = half_credits as f64 / (2 * n_positive * (len - n_positive)) as f64;
                    for threshold in [0.0, low, 0.5, high, 1.0] {
                        let mut loss = CompensatedSum::default();
                        let mut brier = CompensatedSum::default();
                        let mut counts = [0;4];
                        for (&a, &p) in y.iter().zip(&probabilities) {
                            let clipped = p.clamp(LOG_LOSS_EPSILON, 1.0 - LOG_LOSS_EPSILON);
                            loss.add(if a == 1.0 { -clipped.ln() } else { -(-clipped).ln_1p() });
                            let error = p - a;
                            brier.add(error * error);
                            counts[2 * usize::from(a == 1.0) + usize::from(p >= threshold)] += 1;
                        }
                        let got = binary_metrics(&y, &probabilities, threshold).unwrap();
                        assert_eq!([got.tn, got.fp, got.fn_, got.tp], counts);
                        assert_eq!(got.log_loss.to_bits(), (loss.total() / len as f64).to_bits());
                        assert_eq!(got.brier.to_bits(), (brier.total() / len as f64).to_bits());
                        assert_eq!(got.roc_auc.unwrap().to_bits(), expected_auc.to_bits());
                        assert_eq!(two_score_sums(&y, &probabilities, threshold).is_some(), len >= 256);
                    }
                }
            }
        }
    }

    #[test]
    fn late_third_or_malformed_score_does_not_become_a_two_score_tie() {
        let n = 256;
        let mut probabilities: Vec<_> = (0..n).map(|i| if i % 3 == 0 { 0.1 } else { 0.9 }).collect();
        let mut labels = vec![0.0; n];
        labels[n - 2] = 1.0;
        probabilities[n - 2] = f64::from_bits(0.9_f64.to_bits() + 1);
        assert!(two_score_sums(&labels, &probabilities, 0.9).is_none());
        assert_eq!(binary_metrics(&labels, &probabilities, 0.9).unwrap().roc_auc, Some(1.0));
        probabilities[n - 2] = f64::NAN;
        assert_eq!(binary_metrics(&labels, &probabilities, 0.9),
            Err(ClassificationMetricsError::InvalidProbability));

        let tiny: Vec<_> = (0..n).map(|i| if i % 3 == 0 { f64::from_bits(1) } else { 0.0 }).collect();
        assert!(two_score_sums(&[0.0; 256], &tiny, 0.5).is_some());
        assert_eq!(binary_metrics(&[0.0; 256], &tiny, 0.5),
            Err(ClassificationMetricsError::BrierUnderflow));
    }

    #[test]
    fn auc_preserves_ties_and_adjacent_scores_across_all_input_orders() {
        let just_above_half = f64::from_bits(0.5_f64.to_bits() + 1);
        let probabilities = [-0.0, 0.0, 0.5, 0.5, just_above_half, 1.0, 1.0];
        let labels = [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0];
        // 2 * concordance against three negatives for each positive:
        // 1 (zero), 3 (half), 4 (above half), and 5 (one).
        let expected = (13.0_f64 / 24.0).to_bits();
        for order in [[0, 1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1, 0], [2, 1, 6, 4, 5, 0, 3]] {
            let y = order.map(|i| labels[i]);
            let p = order.map(|i| probabilities[i]);
            assert_eq!(binary_metrics(&y, &p, 0.5).unwrap().roc_auc.unwrap().to_bits(), expected);
        }

        // Matching endpoints do not imply monotonicity.
        let y = [1.0, 0.0, 0.0, 1.0];
        assert_eq!(binary_metrics(&y, &[0.5, 0.0, 0.0, 0.5], 0.5).unwrap().roc_auc, Some(1.0));
        assert_eq!(binary_metrics(&y, &[0.5; 4], 0.5).unwrap().roc_auc, Some(0.5));
    }

    #[test]
    fn brier_tiny_mean_rounds_once_instead_of_rounding_squares_first() {
        let scale = 2.0_f64.powi(-537);
        let actual = binary_metrics(&[0.0, 0.0], &[1.125 * scale, 0.0], 0.5).unwrap();
        assert_eq!(actual.brier.to_bits(), 1); // Exact mean: 81/128 min-subnormal.

        assert_eq!(
            binary_metrics(&[0.0, 0.0, 1.0], &[0.75 * scale, 0.75 * scale, 1.0], 0.5),
            Err(ClassificationMetricsError::BrierUnderflow) // Exact mean: 3/8 min-subnormal.
        );
    }

    #[test]
    fn brier_tiny_mean_resolves_midpoints_with_even_parity() {
        let scale = 2.0_f64.powi(-537);
        let below = f64::from_bits(scale.to_bits() - 1);
        let above = f64::from_bits(scale.to_bits() + 1);
        for p in [below, scale] {
            assert_eq!(
                binary_metrics(&[0.0, 0.0], &[p, 0.0], 0.5),
                Err(ClassificationMetricsError::BrierUnderflow)
            );
        }
        assert_eq!(
            binary_metrics(&[0.0, 0.0], &[above, 0.0], 0.5)
                .unwrap()
                .brier
                .to_bits(),
            1
        );
        // An odd denominator puts the midpoint inside the low integer suffix.
        let half = 0.5 * scale;
        let prev_half = f64::from_bits(half.to_bits() - 1);
        let next_half = f64::from_bits(half.to_bits() + 1);
        for p in [prev_half, half] {
            assert_eq!(
                binary_metrics(&[0.0; 3], &[p, scale, half], 0.5),
                Err(ClassificationMetricsError::BrierUnderflow)
            );
        }
        let odd = binary_metrics(&[0.0; 3], &[next_half, scale, half], 0.5).unwrap();
        assert_eq!(odd.brier.to_bits(), 1);

        // Other ties round toward the even bit pattern, in either direction.
        for (probabilities, expected) in [
            ([1.5 * scale, half, half, half], 1),
            ([2.0 * scale, scale, scale, 0.0], 2), // 6 / 4 = 1.5
            ([3.0 * scale, scale, 0.0, 0.0], 2), // 10 / 4 = 2.5
        ] {
            let actual = binary_metrics(&[0.0; 4], &probabilities, 0.5).unwrap();
            assert_eq!(actual.brier.to_bits(), expected);
        }
    }

    #[test]
    fn brier_tiny_mean_preserves_the_subnormal_normal_boundary() {
        let root_min = 2.0_f64.powi(-511);
        for (p, expected) in [
            (
                f64::from_bits(root_min.to_bits() - 1),
                f64::MIN_POSITIVE.to_bits() - 1,
            ),
            (root_min, f64::MIN_POSITIVE.to_bits()),
            (
                f64::from_bits(root_min.to_bits() + 1),
                f64::MIN_POSITIVE.to_bits() + 2,
            ),
        ] {
            assert_eq!(binary_metrics(&[0.0], &[p], 0.5).unwrap().brier.to_bits(), expected);
        }
    }

    #[test]
    fn brier_boundary_rechecks_a_preliminary_normal_successor() {
        let probabilities = [
            f64::from_bits(0x200b_b67a_e858_4caa),
            f64::from_bits(0x1e63_ad69_f7f3_f385),
            f64::from_bits(0x1e63_ad69_f7f3_f385),
        ];
        // Independently rounding the squares yields minimum normal + 1 ulp,
        // but their exact mean rounds to minimum normal.
        let actual = binary_metrics(&[0.0; 3], &probabilities, 0.5).unwrap();
        assert_eq!(actual.brier.to_bits(), f64::MIN_POSITIVE.to_bits());
    }

    #[test]
    fn brier_zero_distinguishes_perfect_predictions_from_underflow() {
        for (labels, probabilities) in [
            (&[0.0][..], &[1e-200][..]),
            (&[0.0, 1.0, 0.0][..], &[2.3e-162, 1.0, 0.0][..]),
        ] {
            assert_eq!(
                binary_metrics(labels, probabilities, 0.5),
                Err(ClassificationMetricsError::BrierUnderflow)
            );
        }

        let perfect = binary_metrics(&[0.0, 1.0, 0.0], &[-0.0, 1.0, 0.0], 0.5).unwrap();
        assert_eq!(perfect.brier.to_bits(), 0);
        assert!(perfect.log_loss > 0.0); // Only log loss clips the endpoints.

        let tiny = binary_metrics(&[0.0], &[2.3e-162], 0.5).unwrap();
        assert_eq!(tiny.brier.to_bits(), 1);

        let mixed = binary_metrics(&[0.0, 1.0], &[1e-200, 0.5], 0.5).unwrap();
        assert_eq!(mixed.brier, 0.125);
    }
}
