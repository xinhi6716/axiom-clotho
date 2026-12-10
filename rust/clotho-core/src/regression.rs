//! Dependency-free mean and ridge baselines for finite numeric tables.
//!
//! Ridge minimizes `sum((y - intercept - Z * beta)^2) + alpha * sum(beta^2)`,
//! where `Z` uses training-only population-standard-deviation scaling. The
//! intercept is never penalized. Consequently alpha applies to standardized
//! coefficients, not coefficients in the caller's original feature units.
//! These estimators do not perform model selection or scientific validation.

use std::fmt;

const MAX_ROWS: usize = 20_000;
const MAX_FEATURES: usize = 100;
/// Training-only extension for narrow mean/ridge tables. Query limits stay 20k.
pub const MAX_TRAINING_ROWS: usize = 32_768;
const MAX_EXTENDED_CELLS: usize = 1_000_000;
const MAX_EXTENDED_RIDGE_WORK: usize = 10_000_000;
// Reject solves that may lose twelve or more decimal digits. This is the
// reciprocal infinity-norm condition of the equilibrated triangular factor,
// not an estimate of the condition of unscaled, original-unit features.
const MIN_RECIPROCAL_CONDITION: f64 = 1e-12;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RegressionError {
    Empty,
    Shape,
    NonFinite,
    InvalidAlpha,
    Capacity,
    IllConditioned,
    NumericFailure,
}

impl fmt::Display for RegressionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Empty => "Training and prediction tables must not be empty.",
            Self::Shape => "Feature widths and target lengths must match and be nonzero.",
            Self::NonFinite => "Features and targets must be finite.",
            Self::InvalidAlpha => "Ridge alpha must be finite and nonnegative.",
            Self::Capacity => "Query tables support 20,000 rows; training supports 32,768 rows with extended cell/work budgets above 20,000; at most 100 features.",
            Self::IllConditioned => "The regression system is rank deficient or ill-conditioned; use stronger regularization or remove redundant features.",
            Self::NumericFailure => "The data or result exceeds the supported floating-point range.",
        })
    }
}
impl std::error::Error for RegressionError {}

/// Predicts the training-target mean and validates prediction feature shape.
#[derive(Clone, Debug)]
pub struct MeanRegressor {
    width: usize,
    mean: f64,
}

impl MeanRegressor {
    /// Restore inference state without training rows or fitting.
    /// This summary is not a confidentiality guarantee.
    pub fn from_mean(width: usize, mean: f64) -> Result<Self, RegressionError> {
        if width == 0 {
            return Err(RegressionError::Shape);
        }
        if width > MAX_FEATURES {
            return Err(RegressionError::Capacity);
        }
        if !mean.is_finite() {
            return Err(RegressionError::NonFinite);
        }
        Ok(Self { width, mean })
    }

    pub fn fit(x: &[Vec<f64>], y: &[f64]) -> Result<Self, RegressionError> {
        let width = validate_training(x, y, false)?;
        let mean = validated_target_mean(y)?;
        Ok(Self { width, mean })
    }

    pub fn predict(&self, x: &[Vec<f64>]) -> Result<Vec<f64>, RegressionError> {
        validate_features(x, self.width)?;
        Ok(vec![self.mean; x.len()])
    }

    pub fn mean(&self) -> f64 {
        self.mean
    }
}

/// Numerical inference state for one ordered feature. Values preserve the
/// original transform order (subtract, scale, center, standardize).
#[derive(Clone, Debug, PartialEq)]
pub struct RidgeFeatureScalerSummary {
    pub origin: f64,
    pub magnitude: f64,
    pub mean_delta: f64,
    pub deviation: f64,
}

/// Numerical inverse transform for the normalized ridge target.
#[derive(Clone, Debug, PartialEq)]
pub struct RidgeTargetScalerSummary {
    pub origin: f64,
    pub magnitude: f64,
    pub deviation: f64,
}

/// Row-free fitted state in feature order, not a confidentiality guarantee.
/// Coefficients and intercept are in normalized target coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct RidgeInferenceSummary {
    pub feature_scalers: Vec<RidgeFeatureScalerSummary>,
    pub coefficients: Vec<f64>,
    pub intercept: f64,
    pub target_scaler: RidgeTargetScalerSummary,
}

/// Linear ridge regression with an unpenalized intercept.
///
/// Uses column-pivoted Householder QR on an augmented least-squares system,
/// rather than forming the normal equations. Column equilibration and an
/// explicit condition check precede back-substitution. Rank-deficient or
/// ill-conditioned unregularized fits return an error; they do not silently
/// receive a pseudoinverse or a different regularization parameter.
///
/// Prediction supports 1..=20,000 rows. Training supports up to 32,768
/// rows, with n*p <= 1,000,000 and n*p*p <= 10,000,000 above 20,000.
/// Both support 1..=100 features. Constant
/// features are supported with positive alpha. With alpha zero they make the
/// system rank deficient. Features must have identical order and units in fit
/// and predict. No missing-value imputation or uncertainty estimate is supplied.
#[derive(Clone, Debug)]
pub struct RidgeRegressor {
    scalers: Vec<FeatureScaler>,
    // Coefficients and intercept are in normalized target units, avoiding
    // overflow when targets have large magnitudes.
    coefficients: Vec<f64>,
    intercept: f64,
    targets: TargetScaler,
}

impl RidgeRegressor {
    /// Export fitted numerical state without retaining training rows or labels.
    pub fn inference_summary(&self) -> RidgeInferenceSummary {
        RidgeInferenceSummary {
            feature_scalers: self
                .scalers
                .iter()
                .map(|x| RidgeFeatureScalerSummary {
                    origin: x.origin,
                    magnitude: x.magnitude,
                    mean_delta: x.mean_delta,
                    deviation: x.deviation,
                })
                .collect(),
            coefficients: self.coefficients.clone(),
            intercept: self.intercept,
            target_scaler: RidgeTargetScalerSummary {
                origin: self.targets.origin,
                magnitude: self.targets.magnitude,
                deviation: self.targets.deviation,
            },
        }
    }

    /// Restore validated prediction state without rerunning the fit.
    /// This validates numeric domains, not how or on which data it was fitted.
    pub fn from_inference_summary(summary: RidgeInferenceSummary) -> Result<Self, RegressionError> {
        let width = summary.feature_scalers.len();
        if width == 0 || width != summary.coefficients.len() {
            return Err(RegressionError::Shape);
        }
        if width > MAX_FEATURES {
            return Err(RegressionError::Capacity);
        }
        let target = summary.target_scaler;
        if !summary.intercept.is_finite()
            || summary.coefficients.iter().any(|x| !x.is_finite())
            || [target.origin, target.magnitude, target.deviation]
                .iter()
                .any(|x| !x.is_finite())
            || summary.feature_scalers.iter().any(|x| {
                [x.origin, x.magnitude, x.mean_delta, x.deviation]
                    .iter()
                    .any(|v| !v.is_finite())
            })
        {
            return Err(RegressionError::NonFinite);
        }
        if target.magnitude <= 0.0
            || target.deviation <= 0.0
            || summary
                .feature_scalers
                .iter()
                .any(|x| x.magnitude <= 0.0 || x.deviation <= 0.0)
        {
            return Err(RegressionError::NumericFailure);
        }
        Ok(Self {
            scalers: summary
                .feature_scalers
                .into_iter()
                .map(|x| FeatureScaler {
                    origin: x.origin,
                    magnitude: x.magnitude,
                    mean_delta: x.mean_delta,
                    deviation: x.deviation,
                })
                .collect(),
            coefficients: summary.coefficients,
            intercept: summary.intercept,
            targets: TargetScaler {
                origin: target.origin,
                magnitude: target.magnitude,
                deviation: target.deviation,
            },
        })
    }

    pub fn fit(x: &[Vec<f64>], y: &[f64], alpha: f64) -> Result<Self, RegressionError> {
        Self::fit_internal(x, y, alpha, false)
    }

    // The usual numerical scaler centers differences on the first record.
    // For the paired-history artifact use aggregate origins instead, so the
    // five stored feature origins are not a copy of one owner's raw reports.
    pub(crate) fn fit_with_mean_origins(
        x: &[Vec<f64>], y: &[f64], alpha: f64,
    ) -> Result<Self, RegressionError> {
        Self::fit_internal(x, y, alpha, true)
    }

    fn fit_internal(
        x: &[Vec<f64>], y: &[f64], alpha: f64, mean_origins: bool,
    ) -> Result<Self, RegressionError> {
        let width = validate_training(x, y, true)?;
        if !alpha.is_finite() || alpha < 0.0 {
            return Err(RegressionError::InvalidAlpha);
        }
        let penalty = alpha.sqrt();
        let row_count = x.len() + if alpha > 0.0 { width } else { 0 };
        let column_count = width + 1;
        if row_count < column_count {
            return Err(RegressionError::IllConditioned);
        }
        // Column-major storage makes the QR updates contiguous. Only the
        // feature columns have regularization rows; the intercept has none.
        let mut columns = vec![vec![0.0; row_count]; column_count];
        columns[0][..x.len()].fill(1.0);
        let mut scalers = Vec::with_capacity(width);
        for j in 0..width {
            let column = &mut columns[j + 1];
            let scaler = if mean_origins {
                let values: Vec<_> = x.iter().map(|row| row[j]).collect();
                let (origin, _) = checked_target_location(&values, true)?;
                FeatureScaler::fit_at(x, j, &mut column[..x.len()], origin)?
            } else {
                FeatureScaler::fit_into(x, j, &mut column[..x.len()])?
            };
            if alpha > 0.0 {
                column[x.len() + j] = penalty;
            }
            scalers.push(scaler);
        }
        let targets = TargetScaler::fit(y)?;
        let mut target = vec![0.0; row_count];
        for (b, value) in target.iter_mut().zip(y) {
            *b = targets.transform(*value)?;
        }
        let solution = solve_qr(columns, target)?;
        Ok(Self {
            scalers,
            intercept: solution[0],
            coefficients: solution[1..].to_vec(),
            targets,
        })
    }

    pub fn predict(&self, x: &[Vec<f64>]) -> Result<Vec<f64>, RegressionError> {
        validate_features(x, self.scalers.len())?;
        x.iter()
            .map(|row| {
                let slopes = row
                    .iter()
                    .zip(&self.scalers)
                    .zip(&self.coefficients)
                    .map(|((&value, scaler), &coefficient)| {
                        checked_mul(scaler.transform(value)?, coefficient)
                    });
                let terms = std::iter::once(Ok(self.intercept)).chain(slopes);
                self.targets.inverse(compensated_checked_sum(terms)?)
            })
            .collect()
    }
}

/// Centers targets before solving, preserving slopes when labels share a large
/// offset. The two scales also accommodate finite labels whose difference would
/// exceed f64::MAX. The mean is computed separately with compensated summation.
#[derive(Clone, Debug)]
struct TargetScaler {
    origin: f64,
    magnitude: f64,
    deviation: f64,
}

impl TargetScaler {
    fn fit(y: &[f64]) -> Result<Self, RegressionError> {
        // The caller already validated the full feature and target tables.
        let (origin, magnitude) = checked_target_location(y, false)?;
        let magnitude = if magnitude == 0.0 { 1.0 } else { magnitude };
        let mut deviation = 0.0_f64;
        for value in y {
            deviation = deviation.max(scaled_difference(*value, origin, magnitude)?.abs());
        }
        let deviation = if deviation == 0.0 { 1.0 } else { deviation };
        Ok(Self {
            origin,
            magnitude,
            deviation,
        })
    }

    fn transform(&self, value: f64) -> Result<f64, RegressionError> {
        checked_div(
            scaled_difference(value, self.origin, self.magnitude)?,
            self.deviation,
        )
    }

    fn inverse(&self, value: f64) -> Result<f64, RegressionError> {
        let scale = self.magnitude * self.deviation;
        if scale.is_finite() && scale != 0.0 {
            let difference = value * scale;
            if difference.is_finite() {
                return finite(self.origin + checked_mul(value, scale)?);
            }
        }
        // The intermediate original-unit difference can overflow even when
        // adding the target origin would yield a finite result.
        let normalized = compensated_sum(
            [
                checked_div(self.origin, self.magnitude)?,
                checked_mul(value, self.deviation)?,
            ]
            .into_iter(),
        )?;
        checked_mul(normalized, self.magnitude)
    }
}

#[derive(Clone, Debug)]
struct FeatureScaler {
    origin: f64,
    magnitude: f64,
    mean_delta: f64,
    deviation: f64,
}

impl FeatureScaler {
    fn fit_into(
        x: &[Vec<f64>],
        column: usize,
        deltas: &mut [f64],
    ) -> Result<Self, RegressionError> {
        Self::fit_at(x, column, deltas, x[0][column])
    }

    fn fit_at(
        x: &[Vec<f64>],
        column: usize,
        deltas: &mut [f64],
        origin: f64,
    ) -> Result<Self, RegressionError> {
        // Wide encoded tables can contain many repeated constant columns.
        // Probe cheap positions first; exact equality over the whole column
        // proves there is no nonzero normalized delta to guard.
        if x.len() >= 32
            && x[1][column] == origin
            && x[x.len() / 2][column] == origin
            && x[x.len() - 1][column] == origin
        {
            let mut constant = true;
            for (delta, row) in deltas.iter_mut().zip(x) {
                if row[column] != origin {
                    constant = false;
                    break;
                }
                // Keep the sign of zero for mixed +0/-0 coordinates.
                *delta = row[column] - origin;
            }
            if constant {
                return Ok(Self {
                    origin,
                    magnitude: if origin == 0.0 { 1.0 } else { origin.abs() },
                    mean_delta: 0.0,
                    deviation: 1.0,
                });
            }
        }
        let magnitude = x
            .iter()
            .map(|row| row[column].abs())
            .fold(0.0_f64, f64::max);
        let magnitude = if magnitude == 0.0 { 1.0 } else { magnitude };
        // Subtract before dividing whenever possible. This preserves feature
        // differences when a large common offset is added to a column.
        // Stage each checked delta in the corresponding QR column, then
        // replace it in place. The same delta feeds both scale fitting
        // and the training transform.
        for (delta, row) in deltas.iter_mut().zip(x) {
            *delta = scaled_difference(row[column], origin, magnitude)?;
        }
        let mean_delta = checked_div(compensated_sum(deltas.iter().copied())?, x.len() as f64)?;
        let norm = deltas
            .iter()
            .fold(0.0_f64, |norm, delta| norm.hypot(delta - mean_delta));
        let deviation = if norm == 0.0 {
            1.0
        } else {
            checked_div(norm, (x.len() as f64).sqrt())?
        };
        let scaler = Self {
            origin,
            magnitude,
            mean_delta,
            deviation,
        };
        for delta in deltas {
            *delta = scaler.transform_delta(*delta)?;
        }
        Ok(scaler)
    }

    fn transform(&self, value: f64) -> Result<f64, RegressionError> {
        self.transform_delta(scaled_difference(value, self.origin, self.magnitude)?)
    }

    fn transform_delta(&self, delta: f64) -> Result<f64, RegressionError> {
        checked_div(delta - self.mean_delta, self.deviation)
    }
}

fn scaled_difference(value: f64, origin: f64, scale: f64) -> Result<f64, RegressionError> {
    // Reject destructive underflow independently of which training row supplied
    // the origin. Otherwise reordering extreme data could hide lost values.
    checked_div(value, scale)?;
    let difference = value - origin;
    if difference.is_finite() {
        checked_div(difference, scale)
    } else {
        // Opposite, very large finite inputs can overflow a subtraction even
        // though their normalized difference is representable.
        finite(checked_div(value, scale)? - checked_div(origin, scale)?)
    }
}

fn validate_training(x: &[Vec<f64>], y: &[f64], ridge: bool) -> Result<usize, RegressionError> {
    let width = x.first().ok_or(RegressionError::Empty)?.len();
    if x.len() > MAX_TRAINING_ROWS || width > MAX_FEATURES {
        return Err(RegressionError::Capacity);
    }
    if x.len() > MAX_ROWS {
        let cells = x.len().checked_mul(width).ok_or(RegressionError::Capacity)?;
        if cells > MAX_EXTENDED_CELLS
            || (ridge && cells.checked_mul(width).ok_or(RegressionError::Capacity)? > MAX_EXTENDED_RIDGE_WORK)
        {
            return Err(RegressionError::Capacity);
        }
    }
    validate_features_with_limit(x, width, MAX_TRAINING_ROWS)?;
    if x.len() != y.len() {
        return Err(RegressionError::Shape);
    }
    if y.iter().any(|value| !value.is_finite()) {
        return Err(RegressionError::NonFinite);
    }
    Ok(width)
}

fn validate_features(x: &[Vec<f64>], width: usize) -> Result<(), RegressionError> {
    validate_features_with_limit(x, width, MAX_ROWS)
}

fn validate_features_with_limit(x: &[Vec<f64>], width: usize, row_limit: usize) -> Result<(), RegressionError> {
    if x.is_empty() {
        return Err(RegressionError::Empty);
    }
    if width == 1 && x.len() <= row_limit {
        // One-column measurement batches can check shape and finiteness
        // together without rereading the row descriptors. Keep the full
        // shape check after an early nonfinite value to preserve precedence.
        let mut rows = x.iter();
        while let Some(row) = rows.next() {
            let [value] = row.as_slice() else {
                return Err(RegressionError::Shape);
            };
            if !value.is_finite() {
                return if rows.any(|later| later.len() != 1) {
                    Err(RegressionError::Shape)
                } else {
                    Err(RegressionError::NonFinite)
                };
            }
        }
        return Ok(());
    }
    if width == 0 || x.iter().any(|row| row.len() != width) {
        return Err(RegressionError::Shape);
    }
    if x.len() > row_limit || width > MAX_FEATURES {
        return Err(RegressionError::Capacity);
    }
    if x.iter().flatten().any(|value| !value.is_finite()) {
        return Err(RegressionError::NonFinite);
    }
    Ok(())
}

fn finite(value: f64) -> Result<f64, RegressionError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(RegressionError::NumericFailure)
    }
}

fn checked_div(a: f64, b: f64) -> Result<f64, RegressionError> {
    let value = finite(a / b)?;
    if a != 0.0 && value == 0.0 {
        Err(RegressionError::NumericFailure)
    } else {
        Ok(value)
    }
}

fn checked_mul(a: f64, b: f64) -> Result<f64, RegressionError> {
    let value = finite(a * b)?;
    if a != 0.0 && b != 0.0 && value == 0.0 {
        Err(RegressionError::NumericFailure)
    } else {
        Ok(value)
    }
}

// Shared with nested selection, which prevalidates the complete input and
// constructs nonempty disjoint folds before evaluating any candidates.
pub(crate) fn validated_target_mean(y: &[f64]) -> Result<f64, RegressionError> {
    debug_assert!(!y.is_empty());
    Ok(checked_target_location(y, true)?.0)
}

// Inputs were validated by the estimator. Sharing the scale with TargetScaler
// avoids reading the targets again merely to recover their magnitude.
fn checked_target_location(
    y: &[f64],
    exact_subnormal_mean: bool,
) -> Result<(f64, f64), RegressionError> {
    let first = y[0];
    let mut remaining = y;
    let mut magnitude = 0.0;
    // Nonzero constant targets normalize to exactly +/-1. The bounded
    // row count sums these terms exactly, and restoring the scale returns
    // the original value. If the sampled prefix breaks, reuse its scale.
    if y.len() >= 32 && first != 0.0 && y[y.len() / 2] == first && y[y.len() - 1] == first {
        if let Some(index) = y[1..].iter().position(|&value| value != first) {
            magnitude = first.abs();
            remaining = &y[index + 1..];
        } else {
            return Ok((first, first.abs()));
        }
    }
    let scale = remaining.iter().map(|value| value.abs()).fold(magnitude, f64::max);
    if scale == 0.0 {
        return Ok((0.0, 0.0));
    }
    let mut subnormal = false;
    let normalized = y.iter().map(|&value| {
        let normalized = checked_div(value, scale)?;
        subnormal |= exact_subnormal_mean && normalized.is_subnormal();
        Ok(normalized)
    });
    let sum = compensated_checked_sum(normalized)?;
    if subnormal {
        // A normalized nonzero subnormal is already on a coarse grid.
        // Dividing again by the row count can lose most or all of a
        // finite original-unit cancellation residual. Reuse exact
        // represented-target arithmetic before rounding in output units.
        let mean = crate::knn::exact_mean::checked_regression_mean(y, scale)
            .map_err(|_| RegressionError::NumericFailure)?;
        return Ok((mean, scale));
    }
    let average = checked_div(sum, y.len() as f64)?.clamp(-1.0, 1.0);
    Ok((checked_mul(average, scale)?, scale))
}

fn compensated_sum(values: impl Iterator<Item = f64>) -> Result<f64, RegressionError> {
    compensated_checked_sum(values.map(Ok))
}

fn compensated_checked_sum(
    values: impl Iterator<Item = Result<f64, RegressionError>>,
) -> Result<f64, RegressionError> {
    let mut sum = 0.0_f64;
    let mut correction = 0.0_f64;
    for value in values {
        let value = value?;
        let next = finite(sum + value)?;
        correction += if sum.abs() >= value.abs() {
            (sum - next) + value
        } else {
            (value - next) + sum
        };
        sum = next;
    }
    finite(sum + correction)
}

fn dot(a: &[f64], b: &[f64]) -> Result<f64, RegressionError> {
    compensated_checked_sum(a.iter().zip(b).map(|(&a, &b)| checked_mul(a, b)))
}

fn norm(values: &[f64]) -> f64 {
    // The running norm stays nonnegative. Zero coordinates leave it
    // unchanged exactly, and are common in one-hot and penalty columns.
    let mut norm = 0.0_f64;
    for &value in values {
        if value != 0.0 {
            norm = norm.hypot(value);
        }
    }
    norm
}

// Cache each trailing norm for this pivot only. max_by keeps the last
// equal norm just as the original comparator did.
fn pivot_with_norm(columns: &[Vec<f64>], k: usize) -> Option<(usize, f64)> {
    (k..columns.len())
        .map(|column| (column, norm(&columns[column][k..])))
        .max_by(|a, b| a.1.total_cmp(&b.1))
}

/// Returns coefficients in original column order and scale.
fn solve_qr(mut columns: Vec<Vec<f64>>, mut target: Vec<f64>) -> Result<Vec<f64>, RegressionError> {
    let count = columns.len();
    let mut permutation: Vec<usize> = (0..count).collect();
    let mut scales = Vec::with_capacity(count);
    for column in &mut columns {
        let scale = norm(column);
        if scale == 0.0 || !scale.is_finite() {
            return Err(RegressionError::IllConditioned);
        }
        for value in column {
            *value = checked_div(*value, scale)?;
        }
        scales.push(scale);
    }
    for k in 0..count {
        let (pivot, length) = pivot_with_norm(&columns, k)
            .ok_or(RegressionError::IllConditioned)?;
        columns.swap(k, pivot);
        permutation.swap(k, pivot);
        scales.swap(k, pivot);
        if length <= 64.0 * f64::EPSILON {
            return Err(RegressionError::IllConditioned);
        }
        let diagonal = -length.copysign(columns[k][k]);
        // The reflector is needed only until the remaining columns and
        // target are updated. Reuse the disjoint pivot tail until then.
        let (pivot_columns, trailing_columns) = columns.split_at_mut(k + 1);
        let reflector = &mut pivot_columns[k][k..];
        reflector[0] -= diagonal;
        let reflector_norm = norm(reflector);
        for value in reflector.iter_mut() {
            *value = checked_div(*value, reflector_norm)?;
        }
        for column in trailing_columns {
            let projection = 2.0 * dot(reflector, &column[k..])?;
            for (value, direction) in column[k..].iter_mut().zip(reflector.iter()) {
                *value = finite(*value - checked_mul(projection, *direction)?)?;
            }
        }
        let projection = 2.0 * dot(reflector, &target[k..])?;
        for (value, direction) in target[k..].iter_mut().zip(reflector.iter()) {
            *value = finite(*value - checked_mul(projection, *direction)?)?;
        }
        reflector[0] = diagonal;
        reflector[1..].fill(0.0);
    }
    check_condition(&columns)?;
    let mut solution = vec![0.0; count];
    for i in (0..count).rev() {
        let contribution = compensated_checked_sum(
            (i + 1..count).map(|j| checked_mul(columns[j][i], solution[j])),
        )?;
        solution[i] = checked_div(target[i] - contribution, columns[i][i])?;
    }
    let mut unpermuted = vec![0.0; count];
    for i in 0..count {
        unpermuted[permutation[i]] = checked_div(solution[i], scales[i])?;
    }
    Ok(unpermuted)
}

/// Computes the infinity-norm condition of R, using triangular solves for its
/// inverse. The dimension is capped at 101, so this O(p^3) check is bounded.
fn check_condition(columns: &[Vec<f64>]) -> Result<(), RegressionError> {
    let count = columns.len();
    let matrix_norm = (0..count)
        .map(|i| (i..count).map(|j| columns[j][i].abs()).sum::<f64>())
        .fold(0.0_f64, f64::max);
    let mut inverse_row_sums = vec![0.0_f64; count];
    // A solve for unit column j touches only rows 0..=j. Reuse the
    // workspace: descending substitution overwrites each entry before any
    // earlier row reads it, and never reads the suffix left by prior solves.
    let mut inverse_column = vec![0.0; count];
    for j in 0..count {
        let columns = &columns[..=j];
        let inverse_column = &mut inverse_column[..=j];
        for i in (0..=j).rev() {
            let contribution = compensated_sum(
                columns[i + 1..]
                    .iter()
                    .zip(&inverse_column[i + 1..])
                    .map(|(column, value)| column[i] * value),
            )?;
            let rhs = if i == j { 1.0 } else { 0.0 };
            inverse_column[i] = (rhs - contribution) / columns[i][i];
            if !inverse_column[i].is_finite() {
                return Err(RegressionError::IllConditioned);
            }
            inverse_row_sums[i] += inverse_column[i].abs();
        }
    }
    let inverse_norm = inverse_row_sums.into_iter().fold(0.0_f64, f64::max);
    let reciprocal_condition = (1.0 / matrix_norm) / inverse_norm;
    if !reciprocal_condition.is_finite() || reciprocal_condition <= MIN_RECIPROCAL_CONDITION {
        Err(RegressionError::IllConditioned)
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod pivot_tests {
    use super::*;

    #[test]
    fn constant_feature_scaling_preserves_signed_deltas_and_extreme_magnitudes() {
        for origin in [-0.0_f64, 0.0, f64::from_bits(1), f64::MAX, -f64::MAX] {
            let table: Vec<_> = (0..40).map(|row| {
                vec![if row % 2 != 0 && origin == 0.0 { -origin } else { origin }]
            }).collect();
            let mut short_deltas = [1.0; 8];
            let mut long_deltas = [1.0; 40];
            let short = FeatureScaler::fit_into(&table[..8], 0, &mut short_deltas).unwrap();
            let long = FeatureScaler::fit_into(&table, 0, &mut long_deltas).unwrap();
            assert_eq!(format!("{short:?}"), format!("{long:?}"));
            for (i, actual) in long_deltas.iter().enumerate() {
                assert_eq!(actual.to_bits(), short_deltas[i % 8].to_bits());
            }
        }
        let mut table = vec![vec![0.0]; 40];
        table[38][0] = 1.0; // Invisible to the initial probes.
        let mut deltas = [0.0; 40];
        let scaler = FeatureScaler::fit_into(&table, 0, &mut deltas).unwrap();
        assert_eq!(deltas[38].to_bits(), scaler.transform(1.0).unwrap().to_bits());
        assert_ne!(deltas[38], deltas[39]);
    }

    #[test]
    fn qr_norm_zero_skipping_preserves_hypot_recurrence_bits() {
        let tiny = f64::from_bits(1);
        let values = [0.0_f64, -0.0, tiny, -tiny, 1.0, -17.0, f64::MAX];
        for &a in &values {
            for &b in &values {
                let column = [-0.0, a, 0.0, b, -0.0];
                let ordinary = column.iter().fold(0.0_f64, |n, &value| n.hypot(value));
                assert_eq!(norm(&column).to_bits(), ordinary.to_bits());
            }
        }
        assert_eq!(norm(&[]).to_bits(), 0);
    }

    #[test]
    fn reflector_updates_do_not_overwrite_previous_pivot_rows() {
        let columns = vec![
            vec![1.0, 2.0, -1.0, 3.0, 4.0],
            vec![0.0, 2.0, 4.0, -1.0, 2.0],
            vec![2.0, 1.0, 0.0, -1.0, 3.0],
        ];
        let expected = [2.0, -3.0, 0.5];
        let target = (0..5)
            .map(|i| columns.iter().zip(expected).map(|(col, beta)| col[i] * beta).sum())
            .collect();
        let actual = solve_qr(columns, target).unwrap();
        for (actual, expected) in actual.into_iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn affine_prediction_preserves_intercept_order_and_checked_late_terms() {
        let scaler = FeatureScaler {
            origin: 0.0,
            magnitude: 1.0,
            mean_delta: 0.0,
            deviation: 1.0,
        };
        let mut fit = RidgeRegressor {
            scalers: vec![scaler; 2],
            intercept: f64::MAX,
            coefficients: vec![1.0, -f64::MAX],
            targets: TargetScaler {
                origin: 0.0,
                magnitude: 1.0,
                deviation: 1.0,
            },
        };
        assert_eq!(fit.predict(&[vec![1.0, 1.0]]), Ok(vec![1.0]));
        // Moving the intercept after both slopes can hide an intermediate overflow.
        fit.coefficients = vec![f64::MAX, -f64::MAX];
        assert_eq!(
            fit.predict(&[vec![1.0, 1.0]]),
            Err(RegressionError::NumericFailure)
        );
        fit.coefficients = vec![1.0, 0.5];
        fit.intercept = 0.0;
        assert_eq!(
            fit.predict(&[vec![2.0, 1.0], vec![1.0, f64::from_bits(1)]]),
            Err(RegressionError::NumericFailure)
        );
    }

    #[test]
    fn qr_dot_keeps_cancellation_and_rejects_product_or_sum_failures() {
        let max = f64::MAX;
        let tiny = f64::from_bits(1);
        assert_eq!(dot(&[max, 1.0, -max], &[1.0; 3]), Ok(1.0));
        assert_eq!(dot(&[tiny], &[1.0]).unwrap().to_bits(), 1);
        assert_eq!(dot(&[], &[]).unwrap().to_bits(), 0);
        assert_eq!(dot(&[tiny], &[0.5]), Err(RegressionError::NumericFailure));
        assert_eq!(dot(&[max], &[2.0]), Err(RegressionError::NumericFailure));
        assert_eq!(
            dot(&[max, max, -max], &[1.0; 3]),
            Err(RegressionError::NumericFailure)
        );
    }

    #[test]
    fn trailing_pivot_retains_last_equal_norm_and_ignores_the_prefix() {
        let columns = [
            vec![8.0, 100.0, 100.0],
            vec![500.0, 3.0, 4.0],
            vec![1.0, 4.0, 3.0],
            vec![0.0, 0.0, 4.0],
        ];
        assert_eq!(pivot_with_norm(&columns, 1), Some((2, 5.0)));
        assert_eq!(pivot_with_norm(&columns, 2), Some((3, 4.0)));
    }
    #[test]
    fn condition_workspace_preserves_triangular_boundary_and_numeric_failures() {
        let well_scaled = [vec![4.0], vec![1.0, 3.0], vec![-1.0, 0.75, 2.0]];
        assert_eq!(check_condition(&well_scaled), Ok(()));
        for (last, expected) in [
            (2e-12, Ok(())),
            (0.5e-12, Err(RegressionError::IllConditioned)),
            (0.0, Err(RegressionError::IllConditioned)),
            (f64::from_bits(1), Err(RegressionError::IllConditioned)),
        ] {
            // The leading off-diagonals make later substitutions reuse more
            // entries, while the last pivot spans the acceptance boundary.
            let diagonal = [vec![1.0], vec![0.25, 1.0], vec![-0.125, 0.5, last]];
            assert_eq!(check_condition(&diagonal), expected);
        }
        let nonfinite_contribution = [vec![1.0], vec![f64::MAX, 0.25]];
        assert_eq!(
            check_condition(&nonfinite_contribution),
            Err(RegressionError::NumericFailure)
        );
    }

}
