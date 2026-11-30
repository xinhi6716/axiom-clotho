//! Dependency-free regression metrics and deterministic, group-disjoint folds.
//!
//! These utilities do not fit or transform data. Fit preprocessing and model
//! parameters using each fold's training rows only, and evaluate its held-out
//! rows. Group labels must describe the leakage boundary appropriate to the
//! study; splitting supplied labels cannot establish scientific independence.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::fmt;

/// Maximum input rows for materialized grouped folds.
pub const MAX_GROUPED_ROWS: usize = 20_000;

/// Maximum materialized folds. Together with [`MAX_GROUPED_ROWS`], this bounds
/// the returned training and test indices to 2,000,000 entries in total.
pub const MAX_GROUPED_SPLITS: usize = 100;

/// Invalid evaluation inputs or a result outside the supported numeric range.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EvaluationError {
    Empty,
    Shape,
    NonFinite,
    InvalidSplits,
    InsufficientGroups,
    Capacity,
    NumericOverflow,
}

impl fmt::Display for EvaluationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Empty => "Evaluation inputs must not be empty.",
            Self::Shape => "Observed and predicted target lengths must match.",
            Self::NonFinite => "Observed and predicted targets must be finite.",
            Self::InvalidSplits => "Grouped cross-validation requires at least two folds.",
            Self::InsufficientGroups => "Each fold requires at least one distinct group.",
            Self::Capacity => "Grouped folds support at most 20,000 rows and 100 folds.",
            Self::NumericOverflow => "Evaluation exceeds the supported floating-point range.",
        })
    }
}

impl std::error::Error for EvaluationError {}

/// Unweighted metrics over all supplied rows, in the target's original units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RegressionMetrics {
    /// Mean absolute error.
    pub mae: f64,
    /// Root mean squared error.
    pub rmse: f64,
    /// `1 - sum((observed - predicted)^2) / sum((observed - mean)^2)`.
    ///
    /// `None` for an exactly constant observed target, including a single row,
    /// even when predictions are perfect. No artificial zero/one substitution
    /// is made. Negative values for worse-than-mean predictions are retained.
    pub r2: Option<f64>,
}

/// Compute only RMSE using the same robust error scaling as full metrics.
///
/// Model selection must not reject a finite RMSE merely because an unrelated
/// R² is outside binary64 range on a near-constant target. Full reporting can
/// still request [`regression_metrics`] separately. If all nonzero residuals
/// are subnormal, round their exact integer-lattice RMSE once, ties to even.
pub fn regression_rmse(y_true: &[f64], y_pred: &[f64]) -> Result<f64, EvaluationError> {
    if y_true.len() != y_pred.len() {
        return Err(EvaluationError::Shape);
    }
    if y_true.is_empty() {
        return Err(EvaluationError::Empty);
    }
    if y_true.iter().chain(y_pred).any(|v| !v.is_finite()) {
        return Err(EvaluationError::NonFinite);
    }
    validated_rmse(y_true, y_pred)
}

fn validated_rmse(y_true: &[f64], y_pred: &[f64]) -> Result<f64, EvaluationError> {
    // The usual path discovers the maximum finite difference in one pass,
    // then reduces normalized errors without a row-sized scratch vector.
    let (scale, factor) = difference_scale(|| y_true.iter().copied().zip(y_pred.iter().copied()))?;
    rmse_with_scale(y_true, y_pred, scale, factor)
}

fn rmse_with_scale(
    y_true: &[f64],
    y_pred: &[f64],
    scale: f64,
    factor: f64,
) -> Result<f64, EvaluationError> {
    let pairs = || y_true.iter().copied().zip(y_pred.iter().copied());
    if scale == 0.0 {
        return Ok(0.0);
    }
    if factor == 1.0 && scale.is_subnormal() {
        return subnormal_residual_rmse(y_true, y_pred, scale.to_bits());
    }
    let mut squares = CompensatedSum::default();
    if factor == 1.0 && scale == 1.0 {
        // The scale pass proved these residuals finite. Division by an
        // exact unit leaves every binary64 value (including signed zero)
        // unchanged and cannot cause normalization underflow.
        for (a, b) in pairs() {
            let residual = a - b;
            squares.add(residual * residual);
        }
    } else if factor == 1.0 {
        // The scale pass proved each direct subtraction finite. Two distinct
        // finite binary64 values cannot subtract to zero with gradual
        // underflow: their exact difference is at least one subnormal unit.
        // Keep the separate division-underflow check.
        for (a, b) in pairs() {
            let normalized = normalize_error(a - b, scale)?;
            squares.add(normalized * normalized);
        }
    } else {
        for (a, b) in pairs() {
            let normalized = normalize_error(scaled_error(a, b, factor)?, scale)?;
            squares.add(normalized * normalized);
        }
    }
    restore_scale(
        (squares.total() / y_true.len() as f64).sqrt(),
        scale,
        factor,
    )
}

/// Evaluate two arms after their shared finite, nonempty roster is verified.
pub(crate) fn paired_validated_rmse(
    observed: &[f64],
    model: &[f64],
    baseline: &[f64],
) -> Result<(f64, f64), EvaluationError> {
    debug_assert!(!observed.is_empty());
    debug_assert_eq!(observed.len(), model.len());
    debug_assert_eq!(observed.len(), baseline.len());
    let triples = || observed.iter().zip(model).zip(baseline);
    let mut model_scale = 0.0_f64;
    let mut base_scale = 0.0_f64;
    for ((&actual, &predicted), &reference) in triples() {
        model_scale = model_scale.max((actual - predicted).abs());
        base_scale = base_scale.max((actual - reference).abs());
    }
    if !model_scale.is_normal() || !base_scale.is_normal() {
        let rmse = |arm: &[f64], scale: f64| {
            if scale.is_finite() {
                rmse_with_scale(observed, arm, scale, 1.0)
            } else {
                // Retain the existing half-scale rescue for raw overflow.
                validated_rmse(observed, arm)
            }
        };
        return Ok((rmse(model, model_scale)?, rmse(baseline, base_scale)?));
    }

    // Both arms retain their own error scales and their original row order.
    let mut model_squares = CompensatedSum::default();
    let mut base_squares = CompensatedSum::default();
    for ((&actual, &predicted), &reference) in triples() {
        let model_error = normalize_error(actual - predicted, model_scale)?;
        let base_error = normalize_error(actual - reference, base_scale)?;
        model_squares.add(model_error * model_error);
        base_squares.add(base_error * base_error);
    }
    let count = observed.len() as f64;
    Ok((
        restore_scale((model_squares.total() / count).sqrt(), model_scale, 1.0)?,
        restore_scale((base_squares.total() / count).sqrt(), base_scale, 1.0)?,
    ))
}

/// Relative squared-error improvement against explicit baseline predictions.
///
/// Computes `1 - MSE(model) / MSE(baseline)` on the same observations. Positive
/// scores favor the model, zero denotes equal error, and negative scores are
/// retained. This is not R² unless the baseline is the observed-target mean.
/// Supply prediction-time baselines (such as persistence) without fitting them
/// on held-out outcomes. This function cannot verify their provenance.
///
/// A perfect baseline makes the ratio undefined and returns `None`, including
/// when both forecasts are perfect. All three inputs must be equally sized,
/// nonempty and finite, even when the baseline is perfect. RMSE scaling avoids
/// overflowing raw squared errors; unrepresentable scores return an error.
/// When both arms have subnormal RMSEs and every direct residual is zero
/// or subnormal, round the dimensionless score from exact integer-lattice
/// squared sums. Other subnormal RMSE ratios remain unsupported.
/// Exact perfect-model and perfect-baseline cases retain their usual semantics.
/// If both normal RMSEs round equally, the function can recover a nonzero
/// score when all exactly represented residual magnitudes favor the same arm.
pub fn regression_mse_skill(
    y_true: &[f64],
    y_pred: &[f64],
    baseline: &[f64],
) -> Result<Option<f64>, EvaluationError> {
    if y_true.len() != baseline.len() || y_true.len() != y_pred.len() {
        return Err(EvaluationError::Shape);
    }
    if y_true.len() < 4 {
        // The scalar path avoids the paired setup for very short cohorts.
        let model_rmse = regression_rmse(y_true, y_pred)?;
        let baseline_rmse = regression_rmse(y_true, baseline)?;
        return paired_mse_skill_from_checked_rmse(y_true, y_pred, baseline, model_rmse, baseline_rmse);
    }
    if y_true.iter().chain(y_pred).any(|value| !value.is_finite()) {
        return Err(EvaluationError::NonFinite);
    }
    if baseline.iter().any(|value| !value.is_finite()) {
        // Preserve the earlier model-arm arithmetic error, if any.
        validated_rmse(y_true, y_pred)?;
        return Err(EvaluationError::NonFinite);
    }
    let (model_rmse, baseline_rmse) = paired_validated_rmse(y_true, y_pred, baseline)?;
    paired_mse_skill_from_checked_rmse(y_true, y_pred, baseline, model_rmse, baseline_rmse)
}

// Dispatch exact tiny-residual comparisons before taking any rounded RMSE
// ratio. The separate normal-RMSE tie fallback is deliberately conservative.
pub(crate) fn paired_mse_skill_from_checked_rmse(
    observed: &[f64],
    model: &[f64],
    baseline: &[f64],
    model_rmse: f64,
    baseline_rmse: f64,
) -> Result<Option<f64>, EvaluationError> {
    if model_rmse.is_subnormal() && baseline_rmse.is_subnormal() {
        if let Some(score) = subnormal_residual_mse_skill(observed, model, baseline) {
            return Ok(Some(score));
        }
    }
    let ordinary = mse_skill_from_checked_rmse(model_rmse, baseline_rmse)?;
    if model_rmse != baseline_rmse || !model_rmse.is_normal() || model == baseline {
        return Ok(ordinary);
    }
    Ok(tied_normal_rmse_skill(observed, model, baseline, model_rmse).or(ordinary))
}

fn tied_normal_rmse_skill(
    observed: &[f64],
    model: &[f64],
    baseline: &[f64],
    rmse: f64,
) -> Option<f64> {
    // Power-of-two scaling is exact while normal; using the RMSE
    // exponent keeps the typical residual order-unity.
    let unit = f64::from_bits(rmse.to_bits() & (0x7ff_u64 << 52));
    let normalize_exact_residual = |actual: f64, pred: f64| -> Option<f64> {
        let diff = actual - pred;
        if !diff.is_finite() {
            return None;
        }
        if diff == 0.0 {
            return Some(0.0);
        }
        // TwoDiff checks whether rounding the original subtraction could
        // have changed an error ordering. Nonfinite intermediates also fail.
        let pv = actual - diff;
        let av = diff + pv;
        if (actual - av) + (pv - pred) != 0.0 {
            return None;
        }
        let scaled = diff.abs() / unit;
        scaled.is_normal().then_some(scaled)
    };

    let mut gaps = CompensatedSum::default();
    let mut base_squares = CompensatedSum::default();
    let mut direction = 0_i8;
    for ((&actual, &pred), &reference) in observed.iter().zip(model).zip(baseline) {
        let m = normalize_exact_residual(actual, pred)?;
        let b = normalize_exact_residual(actual, reference)?;
        base_squares.add(b * b);
        if b == m {
            continue;
        }
        let sign = if b > m { 1 } else { -1 };
        if direction != 0 && direction != sign {
            return None;
        }
        direction = sign;
        // Factor before rounding squares or roots. For close residuals
        // the subtraction is exact by Sterbenz's lemma.
        let gap = (b - m).abs() * (b + m);
        if !gap.is_finite() || gap == 0.0 {
            return None;
        }
        gaps.add(gap);
    }
    if direction == 0 {
        return None;
    }
    let score = f64::from(direction) * (gaps.total() / base_squares.total());
    (score.is_finite() && score != 0.0).then_some(score)
}

// Both operands must come from successful regression_rmse reductions.
pub(crate) fn mse_skill_from_checked_rmse(
    model_rmse: f64,
    baseline_rmse: f64,
) -> Result<Option<f64>, EvaluationError> {
    debug_assert!(model_rmse.is_finite() && model_rmse >= 0.0);
    debug_assert!(baseline_rmse.is_finite() && baseline_rmse >= 0.0);
    if baseline_rmse == 0.0 {
        return Ok(None);
    }
    if model_rmse == 0.0 {
        return Ok(Some(1.0));
    }
    // Ratios of subnormal RMSEs can be materially wrong after quantization:
    // [min, 0] and [min, min] both round to RMSE=min although SSE differs 2x.
    if model_rmse.is_subnormal() || baseline_rmse.is_subnormal() {
        return Err(EvaluationError::NumericOverflow);
    }
    let ratio = model_rmse / baseline_rmse;
    let score = if (ratio - 1.0).abs() <= 1.0 / 1024.0 {
        // The represented RMSEs are within a factor of two, so their
        // difference is exact (including subnormal differences). Form that
        // difference before division; 1 - rounded_ratio² would otherwise
        // magnify quotient roundoff for nearly tied forecasts.
        ((baseline_rmse - model_rmse) / baseline_rmse) * (1.0 + ratio)
    } else {
        1.0 - ratio * ratio
    };
    if !score.is_finite() {
        return Err(EvaluationError::NumericOverflow);
    }
    Ok(Some(score))
}

/// Calculate finite, unweighted MAE, RMSE, and R² without squaring raw values.
///
/// Inputs must be nonempty, equally sized, and finite. Scaled, compensated sums
/// avoid overflow for large finite errors and use constant additional storage.
/// Targets are centered relative to an
/// observed value before scaling to preserve small variation on a large offset.
/// Unrepresentable outputs or loss of nonzero differences during normalization
/// return [`EvaluationError::NumericOverflow`] instead of misleading metrics.
/// If all nonzero residuals are subnormal, MAE and RMSE are rounded once
/// from their exact integer-lattice values, ties to even. When the nonzero
/// target range is also subnormal, R² is rounded once from the exact ratio
/// of centered target variation minus residual variation to target variation.
pub fn regression_metrics(
    y_true: &[f64],
    y_pred: &[f64],
) -> Result<RegressionMetrics, EvaluationError> {
    if y_true.len() != y_pred.len() {
        return Err(EvaluationError::Shape);
    }
    if y_true.is_empty() {
        return Err(EvaluationError::Empty);
    }
    if y_true.iter().chain(y_pred).any(|value| !value.is_finite()) {
        return Err(EvaluationError::NonFinite);
    }

    let pairs = || y_true.iter().copied().zip(y_pred.iter().copied());
    let (error_scale, error_factor) = difference_scale(pairs)?;
    if error_scale == 0.0 {
        let varied = y_true.iter().any(|&value| value != y_true[0]);
        return Ok(RegressionMetrics { mae: 0.0, rmse: 0.0, r2: varied.then_some(1.0) });
    }
    let count = y_true.len() as f64;
    let (abs_sum, square_sum) = if error_factor == 1.0 {
        residual_moments(pairs().map(|(a, b)| normalize_error(a - b, error_scale)))?
    } else {
        residual_moments(pairs().map(|(a, b)| normalize_error(scaled_error(a, b, error_factor)?, error_scale)))?
    };
    let mae = if error_scale.is_subnormal() {
        subnormal_residual_mae(y_true, y_pred)?
    } else {
        restore_scale(abs_sum / count, error_scale, error_factor)?
    };
    let rmse = if error_scale.is_subnormal() {
        subnormal_residual_rmse(y_true, y_pred, error_scale.to_bits())?
    } else {
        restore_scale((square_sum / count).sqrt(), error_scale, error_factor)?
    };

    let r2 = if y_true.iter().all(|value| *value == y_true[0]) {
        None
    } else {
        let origin = y_true[0];
        let target_pairs = || y_true.iter().copied().map(|value| (value, origin));
        let (target_scale, target_factor) = difference_scale(target_pairs)?;
        if target_scale == 0.0 {
            return Err(EvaluationError::NumericOverflow);
        }
        if error_scale.is_subnormal() {
            let (minimum, maximum) = y_true.iter().fold(
                (origin, origin), |(lo, hi), &y| (lo.min(y), hi.max(y)),
            );
            if maximum - minimum < f64::MIN_POSITIVE {
                return Ok(RegressionMetrics {
                    mae,
                    rmse,
                    r2: Some(subnormal_r2(y_true, y_pred, minimum)),
                });
            }
        }
        let target_square_sum = if target_factor == 1.0 {
            target_variation(|| y_true.iter().map(|&value| normalize_error(value - origin, target_scale)), count)?
        } else {
            target_variation(|| target_pairs().map(|(a, b)| normalize_error(scaled_error(a, b, target_factor)?, target_scale)), count)?
        };
        if target_square_sum <= 0.0 {
            return Err(EvaluationError::NumericOverflow);
        }
        let score = if error_scale == target_scale && error_factor == target_factor {
            // The same physical scale cancels. Taking a square root and
            // squaring again can round a one-ULP difference to an exact tie.
            // Subtract the represented sums first; near a tie this
            // subtraction is exact by Sterbenz's lemma.
            (target_square_sum - square_sum) / target_square_sum
        } else {
            // The factors are one or one half. Taking the square root before
            // applying physical scales avoids overflow in either raw sum of squares.
            let error_to_variation = (error_scale / target_scale)
                * (target_factor / error_factor)
                * (square_sum / target_square_sum).sqrt();
            1.0 - error_to_variation * error_to_variation
        };
        if !score.is_finite() {
            return Err(EvaluationError::NumericOverflow);
        }
        Some(score)
    };

    Ok(RegressionMetrics { mae, rmse, r2 })
}

// If the maximum direct residual is subnormal, every absolute residual is
// an exact integer number of the smallest subnormal units. Rounded scaling
// can move an exact halfway mean off its tie before reconstruction.
fn subnormal_residual_mae(y_true: &[f64], y_pred: &[f64]) -> Result<f64, EvaluationError> {
    let units = y_true
        .iter()
        .zip(y_pred)
        .map(|(&actual, &predicted)| u128::from((actual - predicted).abs().to_bits()))
        .sum::<u128>(); // At most 52 bits per row and at most 64 bits of rows.
    let count = y_true.len() as u128;
    let whole = units / count;
    let twice_remainder = 2 * (units % count);
    let rounded = whole + u128::from(
        twice_remainder > count || (twice_remainder == count && whole % 2 != 0),
    );
    if rounded == 0 {
        // The caller established that at least one residual is nonzero.
        return Err(EvaluationError::NumericOverflow);
    }
    Ok(f64::from_bits(rounded as u64))
}

// Store an unsigned 192-bit value in order of decreasing word significance.
type LatticeSquare = [u64; 3];

fn add_lattice_square(total: &mut LatticeSquare, term: u128) {
    let (lower, carry) = total[2].overflowing_add(term as u64);
    let (middle, high_from_term) = total[1].overflowing_add((term >> 64) as u64);
    let (middle, high_from_carry) = middle.overflowing_add(u64::from(carry));
    *total = [total[0] + u64::from(high_from_term || high_from_carry), middle, lower];
}

// Precondition: lhs >= rhs. Words are stored most significant first.
fn lattice_difference<const N: usize>(lhs: [u64; N], rhs: [u64; N]) -> [u64; N] {
    debug_assert!(lhs >= rhs);
    let mut out = [0; N];
    let mut borrow = false;
    for i in (0..N).rev() {
        let (word, a) = lhs[i].overflowing_sub(rhs[i]);
        let (word, b) = word.overflowing_sub(u64::from(borrow));
        out[i] = word;
        borrow = a || b;
    }
    debug_assert!(!borrow);
    out
}

fn lattice_double<const N: usize>(x: [u64; N]) -> [u64; N] {
    debug_assert_eq!(x[0] >> 63, 0);
    std::array::from_fn(|i| (x[i] << 1) | (x.get(i + 1).copied().unwrap_or(0) >> 63))
}

// The centered R² path uses at most 104 + 2 * 64 = 232 bits
// (52-bit coordinates squared, two factors of the row count).
// The MSE-skill path uses at most 104 + 64 bits. Both leave enough
// room for normalization and doubling and have a normal nonzero ratio.
fn lattice_ratio<const N: usize>(mut numerator: [u64; N], mut denominator: [u64; N]) -> f64 {
    debug_assert_ne!(denominator, [0; N]);
    if numerator == [0; N] {
        return 0.0;
    }
    let mut exponent = 0_i32;
    while numerator < denominator {
        numerator = lattice_double(numerator);
        exponent -= 1;
    }
    while numerator >= lattice_double(denominator) {
        denominator = lattice_double(denominator);
        exponent += 1;
    }
    let mut bits = 1_u64;
    let mut remainder = lattice_difference(numerator, denominator);
    for _ in 0..52 {
        remainder = lattice_double(remainder);
        bits <<= 1;
        if remainder >= denominator {
            remainder = lattice_difference(remainder, denominator);
            bits |= 1;
        }
    }
    let twice = lattice_double(remainder);
    if twice > denominator || (twice == denominator && bits & 1 != 0) {
        bits += 1;
    }
    // Exponent carry when rounding the significand to 2.0 is intentional.
    f64::from_bits((((exponent + 1023) as u64) << 52) + (bits - (1 << 52)))
}

fn subnormal_residual_mse_skill(observed: &[f64], model: &[f64], baseline: &[f64]) -> Option<f64> {
    let mut model_sum = [0; 3];
    let mut baseline_sum = [0; 3];
    for ((&actual, &predicted), &reference) in observed.iter().zip(model).zip(baseline) {
        for (forecast, sum) in [(predicted, &mut model_sum), (reference, &mut baseline_sum)] {
            let residual = (actual - forecast).abs();
            if residual >= f64::MIN_POSITIVE {
                // A subnormal RMSE alone does not prove subnormal residuals.
                return None;
            }
            let units = u128::from(residual.to_bits());
            add_lattice_square(sum, units * units);
        }
    }
    if baseline_sum >= model_sum {
        Some(lattice_ratio(lattice_difference(baseline_sum, model_sum), baseline_sum))
    } else {
        Some(-lattice_ratio(lattice_difference(model_sum, baseline_sum), baseline_sum))
    }
}

fn lattice_word_product(words: [u64; 4], factor: u64) -> [u64; 4] {
    let mut out = [0; 4];
    let mut carry = 0;
    for i in (0..4).rev() {
        let wide = u128::from(words[i]) * u128::from(factor) + carry;
        out[i] = wide as u64;
        carry = wide >> 64;
    }
    debug_assert_eq!(carry, 0);
    out
}

fn subnormal_r2(observed: &[f64], predicted: &[f64], minimum: f64) -> f64 {
    let mut sum = 0_u128;
    let mut target_squares = [0; 3];
    let mut residual_squares = [0; 3];
    for (&y, &forecast) in observed.iter().zip(predicted) {
        let z = u128::from((y - minimum).abs().to_bits());
        let r = u128::from((y - forecast).abs().to_bits());
        sum += z;
        add_lattice_square(&mut target_squares, z * z);
        add_lattice_square(&mut residual_squares, r * r);
    }
    let lo = sum as u64;
    let hi = (sum >> 64) as u64;
    let words = [0, 0, hi, lo];
    let a = lattice_word_product(words, lo);
    let b = lattice_word_product(words, hi);
    debug_assert_eq!(b[0], 0);
    let shifted_b = [b[1], b[2], b[3], 0];
    let mut square_sum = [0; 4];
    let mut carry = 0;
    for i in (0..4).rev() {
        let wide = u128::from(a[i]) + u128::from(shifted_b[i]) + carry;
        square_sum[i] = wide as u64;
        carry = wide >> 64;
    }
    debug_assert_eq!(carry, 0);
    let times_rows = |s: LatticeSquare| {
        lattice_word_product([0, s[0], s[1], s[2]], observed.len() as u64)
    };
    // n*SST = n*sum(z²) - sum(z)². In this regime every direct
    // difference is an exactly represented number of minimum subnormal units.
    let total = lattice_difference(times_rows(target_squares), square_sum);
    let error = times_rows(residual_squares);
    if total >= error {
        lattice_ratio(lattice_difference(total, error), total)
    } else {
        -lattice_ratio(lattice_difference(error, total), total)
    }
}

fn lattice_square_times_rows(term: u128, rows: u64) -> LatticeSquare {
    let rows = u128::from(rows);
    let low = u128::from(term as u64) * rows;
    let high = (term >> 64) * rows + (low >> 64);
    [(high >> 64) as u64, high as u64, low as u64]
}

// A subnormal direct difference of binary64 inputs is exact: the inputs
// lie on the same smallest-step integer lattice and its entire subnormal
// portion is representable. Accumulate 4 * sum(u^2) with 106 bits per term
// and at most 64 bits of row count, independently of acquisition order.
fn subnormal_residual_rmse(
    y_true: &[f64],
    y_pred: &[f64],
    max_units: u64,
) -> Result<f64, EvaluationError> {
    let mut four_squares = [0; 3];
    for (&actual, &predicted) in y_true.iter().zip(y_pred) {
        let units = u128::from((actual - predicted).abs().to_bits());
        add_lattice_square(&mut four_squares, (2 * units).pow(2));
    }

    // At each output boundary k + 1/2, compare the mean square
    // with the square of the boundary without taking any floating
    // point square root. The RMS cannot exceed max_units.
    let (mut lo, mut hi) = (0, max_units);
    while lo < hi {
        let k = lo + (hi - lo) / 2;
        let midpoint_square = (2 * u128::from(k) + 1).pow(2);
        let boundary = lattice_square_times_rows(midpoint_square, y_true.len() as u64);
        if four_squares > boundary || (four_squares == boundary && k % 2 != 0) {
            lo = k + 1;
        } else {
            hi = k;
        }
    }

    if lo == 0 {
        // As in the generic scale restoration, nonzero underflow is an error.
        return Err(EvaluationError::NumericOverflow);
    }
    Ok(f64::from_bits(lo))
}

// When a scale pass proves all raw differences are finite, recomputing
// them is sufficient; distinct finite values cannot subtract to zero under
// gradual underflow. Half-scale recovery and normalization remain checked.
fn residual_moments(
    normalized: impl Iterator<Item = Result<f64, EvaluationError>>,
) -> Result<(f64, f64), EvaluationError> {
    let mut abs_sum = CompensatedSum::default();
    let mut square_sum = CompensatedSum::default();
    for value in normalized {
        let value = value?;
        abs_sum.add(value.abs());
        square_sum.add(value * value);
    }
    Ok((abs_sum.total(), square_sum.total()))
}

fn target_variation<I: Iterator<Item = Result<f64, EvaluationError>>>(
    normalized: impl Fn() -> I,
    count: f64,
) -> Result<f64, EvaluationError> {
    let mut sum = CompensatedSum::default();
    for value in normalized() {
        sum.add(value?);
    }
    let mean = sum.total() / count;
    let mut squares = CompensatedSum::default();
    for value in normalized() {
        let deviation = value? - mean;
        squares.add(deviation * deviation);
    }
    Ok(squares.total())
}

// Halve only when necessary to handle MAX - (-MAX). On the usual direct
// path, retaining the original subtraction preserves nearby large differences.
fn difference_scale<I: Iterator<Item = (f64, f64)>>(
    pairs: impl Fn() -> I,
) -> Result<(f64, f64), EvaluationError> {
    let direct = pairs().map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    if direct.is_finite() {
        return Ok((direct, 1.0));
    }
    let mut scale = 0.0_f64;
    for (a, b) in pairs() {
        scale = scale.max(scaled_error(a, b, 0.5)?.abs());
    }
    Ok((scale, 0.5))
}

fn scaled_error(a: f64, b: f64, factor: f64) -> Result<f64, EvaluationError> {
    let direct = a - b;
    let difference = if direct.is_finite() {
        direct * factor
    } else {
        a * factor - b * factor
    };
    if !difference.is_finite() || (a != b && difference == 0.0) {
        return Err(EvaluationError::NumericOverflow);
    }
    Ok(difference)
}

fn normalize_error(value: f64, scale: f64) -> Result<f64, EvaluationError> {
    let normalized = value / scale;
    if value != 0.0 && normalized == 0.0 {
        return Err(EvaluationError::NumericOverflow);
    }
    Ok(normalized)
}

fn restore_scale(value: f64, scale: f64, factor: f64) -> Result<f64, EvaluationError> {
    let result = (value * scale) / factor;
    if !result.is_finite() || (value > 0.0 && scale > 0.0 && result == 0.0) {
        return Err(EvaluationError::NumericOverflow);
    }
    Ok(result)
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

/// Row indices for one group-disjoint cross-validation partition.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Fold {
    /// All rows outside this fold's held-out groups, in original row order.
    pub train_indices: Vec<usize>,
    /// All rows belonging to this fold's held-out groups, in original row order.
    pub test_indices: Vec<usize>,
}

/// Build deterministic, approximately row-balanced folds without group leakage.
///
/// Groups are assigned largest first to the currently least-loaded fold. Ties
/// use the lexical group label and then the lowest fold index. This greedy
/// heuristic does not promise equal sizes or an optimal partition; an indivisible
/// large group can dominate one fold. Labels are exact, case-sensitive strings;
/// an empty string is a valid label. Row reordering preserves group assignment.
///
/// Every row occurs in exactly one test fold and in all other training folds.
/// Requires nonempty input and `2 <= n_splits <= number_of_distinct_groups`.
/// At most [`MAX_GROUPED_ROWS`] rows and [`MAX_GROUPED_SPLITS`] folds are
/// accepted to bound the `rows * folds` index storage. This is a Rust grouping
/// protocol, not a reproduction of Python's random or encounter-order splits.
pub fn grouped_kfold(groups: &[String], n_splits: usize) -> Result<Vec<Fold>, EvaluationError> {
    grouped_kfold_labels(groups.iter().map(String::as_str), n_splits)
}

// The iterator's enumeration defines the local row index. Nested splits
// can traverse an outer training roster without cloning its group strings.
pub(crate) fn grouped_kfold_labels<'a>(
    mut groups: impl ExactSizeIterator<Item = &'a str> + Clone,
    n_splits: usize,
) -> Result<Vec<Fold>, EvaluationError> {
    let row_count = groups.len();
    if row_count == 0 {
        return Err(EvaluationError::Empty);
    }
    if n_splits < 2 {
        return Err(EvaluationError::InvalidSplits);
    }
    if row_count > MAX_GROUPED_ROWS || n_splits > MAX_GROUPED_SPLITS {
        return Err(EvaluationError::Capacity);
    }
    // Keep one flat row-to-group table rather than allocating a membership
    // vector for every group. Map iteration order never determines a fold.
    let mut group_ids = HashMap::with_capacity(row_count.min(16));
    // Both ordinals and eventual fold indices fit under the configured caps.
    const _: () = assert!(MAX_GROUPED_ROWS <= u16::MAX as usize);
    let mut assignment = Vec::with_capacity(row_count);
    // Recognize runs from a short prefix without a full second pass.
    // Uniformly interleaved labels still use ordinary row-wise hashing.
    let use_runs = if row_count >= 128 {
        let mut probe = groups.clone().take(64);
        let mut previous = probe.next();
        let mut repeats = 0;
        for label in probe {
            if previous == Some(label) {
                repeats += 1;
                if repeats == 4 {
                    break;
                }
            }
            previous = Some(label);
        }
        repeats == 4
    } else {
        false
    };
    if use_runs {
        let mut current_label = groups.next().ok_or(EvaluationError::Empty)?;
        let mut run_length = 1_u16;
        for label in groups {
            if label == current_label {
                run_length += 1;
            } else {
                add_group_run(&mut group_ids, &mut assignment, current_label, run_length);
                current_label = label;
                run_length = 1;
            }
        }
        add_group_run(&mut group_ids, &mut assignment, current_label, run_length);
    } else {
        for label in groups {
            let next_id = group_ids.len() as u16;
            let (id, count) = group_ids.entry(label).or_insert((next_id, 0_u16));
            *count += 1;
            assignment.push(*id);
        }
    }
    if n_splits > group_ids.len() {
        return Err(EvaluationError::InsufficientGroups);
    }
    let mut ordered: Vec<_> = group_ids
        .into_iter()
        .map(|(label, (id, count))| (label, count, id))
        .collect();
    ordered.sort_unstable_by(|(label_a, count_a, _), (label_b, count_b, _)| {
        count_b.cmp(count_a).then(label_a.cmp(label_b))
    });

    let mut loads = vec![0; n_splits];
    let mut group_folds = vec![0; ordered.len()];
    if n_splits > 8 && ordered[0].1 == ordered[ordered.len() - 1].1 {
        // All increments are equal, so the lowest-index lightest fold
        // cycles through 0..n_splits for each lexical group in order.
        let count = ordered[0].1 as usize;
        let mut fold = 0;
        for (_, _, id) in ordered {
            group_folds[id as usize] = fold as u16;
            loads[fold] += count;
            fold += 1;
            if fold == n_splits {
                fold = 0;
            }
        }
    } else if n_splits <= 8 {
        // A short direct scan avoids heap overhead on ordinary small folds.
        for (_, count, id) in ordered {
            let mut fold = 0;
            for candidate in 1..n_splits {
                if loads[candidate] < loads[fold] {
                    fold = candidate;
                }
            }
            loads[fold] += count as usize;
            group_folds[id as usize] = fold as u16;
        }
    } else {
        // The minimum pair picks the lightest fold and lowest index on ties.
        let mut available: BinaryHeap<_> = (0..n_splits).map(|fold| Reverse((0, fold))).collect();
        for (_, count, id) in ordered {
            let mut lightest = available.peek_mut().unwrap();
            let Reverse((load, fold)) = *lightest;
            *lightest = Reverse((load + count as usize, fold));
            group_folds[id as usize] = fold as u16;
        }
        for Reverse((load, fold)) in available {
            loads[fold] = load;
        }
    }
    let mut folds: Vec<_> = loads
        .into_iter()
        .map(|test_size| Fold {
            train_indices: Vec::with_capacity(row_count - test_size),
            test_indices: Vec::with_capacity(test_size),
        })
        .collect();
    // Each row contributes once to its test bucket in input order.
    for (row, id) in assignment.into_iter().enumerate() {
        let fold = group_folds[id as usize] as usize;
        folds[fold].test_indices.push(row);
    }
    // With exactly two folds, each training complement is the other test set.
    if let [left, right] = folds.as_mut_slice() {
        left.train_indices.extend_from_slice(&right.test_indices);
        right.train_indices.extend_from_slice(&left.test_indices);
        return Ok(folds);
    }
    // Sorted held indices split the training complement into contiguous runs.
    for fold in &mut folds {
        let mut start = 0;
        for &held in &fold.test_indices {
            fold.train_indices.extend(start..held);
            start = held + 1;
        }
        fold.train_indices.extend(start..row_count);
    }
    Ok(folds)
}

fn add_group_run<'a>(
    groups: &mut HashMap<&'a str, (u16, u16)>,
    assignment: &mut Vec<u16>,
    label: &'a str,
    run_length: u16,
) {
    let next_id = groups.len() as u16;
    let (id, count) = groups.entry(label).or_insert((next_id, 0));
    *count += run_length;
    if run_length == 1 {
        assignment.push(*id);
    } else {
        assignment.resize(assignment.len() + usize::from(run_length), *id);
    }
}

#[cfg(test)]
mod borrowed_fold_tests {
    use super::*;

    #[test]
    fn public_skill_preserves_independent_rmse_bits_and_failure_order() {
        let y = [-0.0, 3.0, -5.0, 4.0, 3.5];
        let model = [0.0, 1.0, -6.0, 4.8, 3.5];
        let reference = [1.0, 3.0, -2.0, 5.0, -4.0];
        for (m, b) in [(&model, &reference), (&model, &y), (&y, &reference), (&y, &y)] {
            let expected = mse_skill_from_checked_rmse(regression_rmse(&y, m).unwrap(), regression_rmse(&y, b).unwrap()).unwrap();
            assert_eq!(regression_mse_skill(&y, m, b).unwrap().map(f64::to_bits), expected.map(f64::to_bits));
        }
        let actual = [f64::MAX; 4];
        let overflowing = [-f64::MAX; 4];
        let invalid = [f64::NAN; 4];
        assert_eq!(regression_mse_skill(&actual, &overflowing, &invalid), Err(EvaluationError::NumericOverflow));
        assert_eq!(regression_mse_skill(&actual, &actual, &invalid), Err(EvaluationError::NonFinite));
    }

    #[test]
    fn full_regression_moments_preserve_perfect_and_extreme_cases() {
        let perfect = regression_metrics(&[-0.0, 0.0], &[0.0, -0.0]).unwrap();
        assert_eq!([perfect.mae, perfect.rmse].map(f64::to_bits), [0, 0]);
        assert_eq!(perfect.r2, None);
        let perfect_varied = regression_metrics(&[f64::MAX, -f64::MAX], &[f64::MAX, -f64::MAX]).unwrap();
        assert_eq!(perfect_varied.r2, Some(1.0));
        let overflow_rescued = regression_metrics(
            &[f64::MAX, -f64::MAX, f64::MAX, -f64::MAX],
            &[-f64::MAX, -f64::MAX, f64::MAX, -f64::MAX],
        ).unwrap();
        assert_eq!(overflow_rescued.mae.to_bits(), (f64::MAX * 0.5).to_bits());
        assert_eq!(overflow_rescued.rmse.to_bits(), f64::MAX.to_bits());
        assert_eq!(overflow_rescued.r2, Some(0.0));
        assert_eq!(
            regression_metrics(&[0.0, 0.0], &[f64::MAX, f64::from_bits(1)]),
            Err(EvaluationError::NumericOverflow)
        );
    }

    #[test]
    fn subnormal_mae_rounds_exact_lattice_once() {
        for (lo, hi, expected) in [(1, 28, 14), (1, 30, 16), (0, 3, 2)] {
            let report = regression_metrics(
                &[0.0, 0.0],
                &[f64::from_bits(lo), -f64::from_bits(hi)],
            ).unwrap();
            assert_eq!(report.mae.to_bits(), expected);
        }
        // An exact nonzero MAE rounding to zero still fails closed.
        assert_eq!(
            regression_metrics(&[0.0, 0.0], &[0.0, f64::from_bits(1)]),
            Err(EvaluationError::NumericOverflow)
        );
    }

    #[test]
    fn subnormal_mae_matches_independent_nearest_lattice_oracle() {
        let mut seed = 0x24a1_5c98_6720_3a9d_u64;
        let cap = f64::MIN_POSITIVE.to_bits() - 1;
        for i in 0..2_000 {
            let n = 2 + i % 13;
            let mask = if i % 2 == 0 { cap } else { 63 };
            let lattice: Vec<_> = (0..n).map(|j| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                // Keep each mean away from underflow so RMSE and MAE are both reportable.
                if j == 0 { mask } else { (seed >> 8) & mask }
            }).collect();
            let preds: Vec<_> = lattice.iter().enumerate().map(|(j, &u)| {
                if j % 2 == 0 { f64::from_bits(u) } else { -f64::from_bits(u) }
            }).collect();
            let total: i128 = lattice.iter().map(|&u| i128::from(u)).sum();
            // Binary-search the nearest lattice point by exact rational
            // distances; parity breaks a tie without relying on division.
            let loss = |x: u64| ((i128::from(x) * n as i128 - total).abs(), x % 2);
            let (mut lo, mut hi) = (0, mask);
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                if loss(mid) <= loss(mid + 1) { hi = mid; } else { lo = mid + 1; }
            }
            let output = regression_metrics(&vec![0.0; n], &preds).unwrap();
            assert_eq!(output.mae.to_bits(), lo, "case {i}, lattice {lattice:?}");
        }
    }

    #[test]
    fn paired_subnormal_rmse_uses_exact_rounding_for_either_arm() {
        let actual = [0.0; 4];
        let odd_midpoint = [2, 2, 12, 37].map(f64::from_bits);
        let even_midpoint = [2, 2, 4, 1].map(f64::from_bits);
        let rmse = paired_validated_rmse(&actual, &odd_midpoint, &even_midpoint).unwrap();
        assert_eq!([rmse.0, rmse.1].map(f64::to_bits), [20, 2]);
        assert_eq!(
            regression_mse_skill(&actual, &odd_midpoint, &even_midpoint),
            Ok(Some(-1496.0 / 25.0))
        );
    }

    #[test]
    fn lattice_square_accumulation_and_boundary_propagate_wide_carries() {
        let mut sum = [0, u64::MAX, u64::MAX];
        add_lattice_square(&mut sum, 1);
        assert_eq!(sum, [1, 0, 0]);
        let term = (1_u128 << 105) + 1;
        assert_eq!(
            lattice_square_times_rows(term, u64::MAX),
            [(1 << 41) - 1, u64::MAX - ((1_u64 << 41) - 1), u64::MAX]
        );
    }

    #[test]
    fn indexed_labels_preserve_local_row_positions_and_group_identity() {
        let labels = ["", "ignored", "A", "a", "", "ignored", "a", "A"].map(str::to_owned);
        let roster = [7, 0, 3, 2, 4, 6];
        let split = grouped_kfold_labels(roster.iter().map(|&i| labels[i].as_str()), 3).unwrap();
        assert_eq!(split[0].test_indices, [1, 4]); // Empty label, lexical first.
        assert_eq!(split[1].test_indices, [0, 3]); // Uppercase group.
        assert_eq!(split[2].test_indices, [2, 5]); // Lowercase group.
        assert_eq!(split[0].train_indices, [0, 2, 3, 5]);
    }
}
