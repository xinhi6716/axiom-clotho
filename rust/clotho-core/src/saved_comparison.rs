//! Fit-free comparison of declared, ordered in-memory regression cohorts.
//!
//! Labels are caller declarations, not authenticated query bytes or physical
//! identity. This module does not load models, files, or fit any parameters.
use crate::evaluation::{paired_mse_skill_from_checked_rmse, paired_validated_rmse, EvaluationError};
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::fmt;

pub const MAX_SAVED_ROWS: usize = 20_000;
pub const MAX_DECLARATION_BYTES: usize = 256;

/// Literal semantics shared by observations, model, and baseline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CohortContract<'a> {
    pub cohort: &'a str,
    pub target: &'a str,
    pub unit: &'a str,
    pub horizon: &'a str,
}

/// Values with a complete, ordered roster of opaque row keys.
#[derive(Clone, Copy, Debug)]
pub struct SavedRegressionSeries<'a> {
    pub contract: CohortContract<'a>,
    pub row_ids: &'a [&'a str],
    pub values: &'a [f64],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SavedComparisonError {
    Capacity,
    Declaration,
    ContractMismatch,
    DuplicateRow,
    RowOrderMismatch,
    Numeric(EvaluationError),
}

impl fmt::Display for SavedComparisonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Capacity => f.write_str("Saved comparison exceeds the row limit."),
            Self::Declaration => f.write_str(
                "Declarations and row keys must be bounded, nonblank text without control characters.",
            ),
            Self::ContractMismatch => f.write_str(
                "Cohort, target, unit and horizon declarations must match exactly.",
            ),
            Self::DuplicateRow => f.write_str("Row keys must be unique within every series."),
            Self::RowOrderMismatch => f.write_str("Complete row rosters must match in the same order."),
            Self::Numeric(e) => e.fmt(f),
        }
    }
}
impl std::error::Error for SavedComparisonError {}
impl From<EvaluationError> for SavedComparisonError {
    fn from(e: EvaluationError) -> Self {
        Self::Numeric(e)
    }
}

/// Descriptive equal-row scores only, not an independence or causal inference.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SavedRegressionComparison<'a> {
    pub contract: CohortContract<'a>,
    pub n_rows: usize,
    pub model_rmse: f64,
    pub baseline_rmse: f64,
    /// Positive favors model; zero ties; negative favors baseline; a perfect
    /// baseline is undefined (`None`), even when both predictions are perfect.
    pub mse_skill: Option<f64>,
}

fn valid_text(s: &str) -> bool {
    !s.trim().is_empty() && s.len() <= MAX_DECLARATION_BYTES && !s.chars().any(char::is_control)
}

fn validate(
    series: SavedRegressionSeries<'_>,
    checked_roster: Option<&[&str]>,
) -> Result<bool, SavedComparisonError> {
    let n = series.values.len();
    if n > MAX_SAVED_ROWS || series.row_ids.len() > MAX_SAVED_ROWS {
        return Err(SavedComparisonError::Capacity);
    }
    if n != series.row_ids.len() {
        return Err(EvaluationError::Shape.into());
    }
    if n == 0 {
        return Err(EvaluationError::Empty.into());
    }
    let c = series.contract;
    if [c.cohort, c.target, c.unit, c.horizon]
        .iter()
        .any(|s| !valid_text(s))
    {
        return Err(SavedComparisonError::Declaration);
    }
    // Literal equality transfers the row-text and uniqueness checks from
    // the already validated observed roster. A mismatching roster is still
    // fully checked so its existing diagnostics take precedence.
    let same_roster = checked_roster == Some(series.row_ids);
    if !same_roster {
        let descending = series.row_ids[0] > series.row_ids[n - 1];
        if series.row_ids.windows(2).all(|pair| {
            if descending { pair[0] > pair[1] } else { pair[0] < pair[1] }
        }) {
            // Strict order proves uniqueness without allocating an index.
            if series.row_ids.iter().any(|id| !valid_text(id)) {
                return Err(SavedComparisonError::Declaration);
            }
        } else {
            let mut seen = HashSet::with_capacity(n);
            for id in series.row_ids {
                if !valid_text(id) {
                    return Err(SavedComparisonError::Declaration);
                }
                if !seen.insert(*id) {
                    return Err(SavedComparisonError::DuplicateRow);
                }
            }
        }
    }
    if series.values.iter().any(|v| !v.is_finite()) {
        return Err(EvaluationError::NonFinite.into());
    }
    Ok(same_roster)
}

/// Compare existing predictions, rejecting the entire input on any mismatch.
///
/// All three contracts and ordered row rosters must agree literally; no join,
/// sorting, trimming, unit conversion or dropped rows occurs. The caller must
/// independently establish completeness, meaning, prediction-time availability
/// and provenance. Swapped values with unchanged false IDs cannot be detected.
/// This in-memory API does not implement Python saved-file byte verification.
pub fn compare_saved_regression<'a>(
    observed: SavedRegressionSeries<'a>,
    model: SavedRegressionSeries<'a>,
    baseline: SavedRegressionSeries<'a>,
) -> Result<SavedRegressionComparison<'a>, SavedComparisonError> {
    validate_triplet(observed, model, baseline)?;
    let (model_rmse, baseline_rmse) =
        paired_validated_rmse(observed.values, model.values, baseline.values)?;
    let mse_skill = paired_mse_skill_from_checked_rmse(
        observed.values, model.values, baseline.values, model_rmse, baseline_rmse,
    )?;
    Ok(SavedRegressionComparison {
        contract: observed.contract,
        n_rows: observed.values.len(),
        model_rmse,
        baseline_rmse,
        mse_skill,
    })
}

fn validate_triplet(
    observed: SavedRegressionSeries<'_>,
    model: SavedRegressionSeries<'_>,
    baseline: SavedRegressionSeries<'_>,
) -> Result<(), SavedComparisonError> {
    validate(observed, None)?;
    let model_roster_matches = validate(model, Some(observed.row_ids))?;
    let baseline_roster_matches = validate(baseline, Some(observed.row_ids))?;
    if observed.contract != model.contract || observed.contract != baseline.contract {
        return Err(SavedComparisonError::ContractMismatch);
    }
    if !model_roster_matches || !baseline_roster_matches {
        return Err(SavedComparisonError::RowOrderMismatch);
    }
    Ok(())
}

/// Per-row exact ordering of absolute errors on the represented binary64
/// values, independent of aggregate error magnitude or RMSE.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SavedAbsoluteErrorOrder<'a> {
    pub contract: CohortContract<'a>,
    pub n_rows: usize,
    pub model_wins: usize,
    pub ties: usize,
    pub baseline_wins: usize,
}

// Compare the exact sum of two finite inputs with an exactly represented
// target. For a rounded equality, FastTwoSum recovers the sum's lost bits.
// Call with a sum that cannot overflow or when an overflow already decides.
fn compare_sum(a: f64, b: f64, target: f64) -> Ordering {
    let sum = a + b;
    let order = sum.partial_cmp(&target).unwrap();
    if order != Ordering::Equal {
        return order;
    }
    let (large, small) = if a.abs() >= b.abs() { (a, b) } else { (b, a) };
    let error = small - (sum - large);
    error.partial_cmp(&0.0).unwrap()
}

fn compare_distances(observed: f64, model: f64, baseline: f64) -> Ordering {
    if model == baseline {
        return Ordering::Equal;
    }
    let model_is_lower = model < baseline;
    let (lower, upper) = if model_is_lower { (model, baseline) } else { (baseline, model) };
    // Same side: order the two predictions without subtracting. At either
    // endpoint the nearer prediction has exactly zero error.
    let lower_error = if observed <= lower {
        Ordering::Less
    } else if observed >= upper {
        Ordering::Greater
    } else {
        // On opposite sides, the lower prediction wins iff
        // lower + upper (exact) > 2 × observed (exact).
        let twice = observed * 2.0;
        if twice.is_finite() {
            compare_sum(lower, upper, twice).reverse()
        } else if (lower + upper).is_infinite()
            && (lower + upper).is_sign_negative() == twice.is_sign_negative()
        {
            // An overflowing same-sign sum means both operands are
            // large enough that halving loses no bits.
            compare_sum(lower * 0.5, upper * 0.5, observed).reverse()
        } else if twice.is_sign_positive() {
            Ordering::Greater
        } else {
            Ordering::Less
        }
    };
    if model_is_lower { lower_error } else { lower_error.reverse() }
}

/// Compare every row of the same strict contract and ordered unique roster.
/// No tolerance, rounding of distances, joins, dropped rows, or RMSE is
/// needed to decide wins. Equal-row counts are descriptive, not evidence of
/// independence, effect magnitude, significance, or provenance.
pub fn compare_saved_absolute_error_order<'a>(
    observed: SavedRegressionSeries<'a>,
    model: SavedRegressionSeries<'a>,
    baseline: SavedRegressionSeries<'a>,
) -> Result<SavedAbsoluteErrorOrder<'a>, SavedComparisonError> {
    validate_triplet(observed, model, baseline)?;
    let mut result = SavedAbsoluteErrorOrder {
        contract: observed.contract,
        n_rows: observed.values.len(),
        model_wins: 0,
        ties: 0,
        baseline_wins: 0,
    };
    for ((&actual, &prediction), &reference) in
        observed.values.iter().zip(model.values).zip(baseline.values)
    {
        match compare_distances(actual, prediction, reference) {
            Ordering::Less => result.model_wins += 1,
            Ordering::Equal => result.ties += 1,
            Ordering::Greater => result.baseline_wins += 1,
        }
    }
    Ok(result)
}

/// Equal-row paired MAE improvement on a strict declared roster.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SavedMaeAdvantage<'a> {
    pub contract: CohortContract<'a>,
    pub n_rows: usize,
    /// Baseline MAE minus model MAE in original target units. Rounded
    /// once from the exact contrast of the represented binary64 values.
    pub mae_advantage: f64,
    /// Exact advantage compared with zero before rounding. `Greater`
    /// favors the model, and `Less` favors the baseline, even when a
    /// nonzero mean rounds to zero.
    pub direction: Ordering,
}

/// Compute mean paired absolute-error improvement on a complete declared cohort.
///
/// Uses every equal-weight row, with no refitting or subtraction of rounded
/// standalone MAEs. Even individual errors outside binary64 range are allowed
/// if the final rounded contrast is finite. Returns `NumericOverflow` if
/// rounding the contrast would produce infinity. This is descriptive effect
/// size on the declared roster, not an independence or provenance check,
/// confidence interval, weighting by physical device, or claim of significance.
pub fn compare_saved_mae_advantage<'a>(
    observed: SavedRegressionSeries<'a>,
    model: SavedRegressionSeries<'a>,
    baseline: SavedRegressionSeries<'a>,
) -> Result<SavedMaeAdvantage<'a>, SavedComparisonError> {
    validate_triplet(observed, model, baseline)?;
    let mut sum = crate::saved_mae_lattice::PairedAbsoluteErrorSum::default();
    for ((&actual, &prediction), &reference) in
        observed.values.iter().zip(model.values).zip(baseline.values)
    {
        sum.add(actual, prediction, reference);
    }
    let n_rows = observed.values.len();
    let (mae_advantage, direction) = sum.mean(n_rows).ok_or(EvaluationError::NumericOverflow)?;
    Ok(SavedMaeAdvantage { contract: observed.contract, n_rows, mae_advantage, direction })
}


/// Input errors shared by the grouped saved MAE comparisons.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SavedGroupMarginError {
    Comparison(SavedComparisonError),
    GroupCountMismatch,
    InvalidGroupLabel,
    InvalidMargin,
}

impl fmt::Display for SavedGroupMarginError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Comparison(error) => error.fmt(f),
            Self::GroupCountMismatch => f.write_str("One group label is required per saved row."),
            Self::InvalidGroupLabel => f.write_str(
                "Group labels must be bounded, nonblank text without control characters.",
            ),
            Self::InvalidMargin => f.write_str("The MAE advantage margin must be finite and nonnegative."),
        }
    }
}
impl std::error::Error for SavedGroupMarginError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Comparison(error) => Some(error),
            _ => None,
        }
    }
}
impl From<SavedComparisonError> for SavedGroupMarginError {
    fn from(error: SavedComparisonError) -> Self {
        Self::Comparison(error)
    }
}

/// Descriptive clearance decision for one caller-declared literal group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SavedGroupMaeMargin<'a> {
    pub group: &'a str,
    pub n_rows: usize,
    /// Group mean baseline absolute error minus model absolute error,
    /// compared exactly with the supplied margin before any rounding.
    pub clearance: Ordering,
}

/// Count group clearances, with one vote per distinct declared label.
#[derive(Clone, Debug, PartialEq)]
pub struct SavedGroupedMaeMargin<'a> {
    pub contract: CohortContract<'a>,
    pub n_rows: usize,
    pub margin: f64,
    pub above_margin: usize,
    pub equal_margin: usize,
    pub below_margin: usize,
    /// Groups appear in the order of their first row in the frozen roster.
    pub groups: Vec<SavedGroupMaeMargin<'a>>,
}

/// Test strict clearance of an absolute MAE advantage margin per declared group.
///
/// Rows are equal-weight within each group. Only `Greater` clears the margin;
/// ties and losses remain in the original group denominator. No fitting,
/// row joins, post-hoc threshold selection, comparisons of rounded means,
/// or evidence of physical identity, independence or significance.
pub fn compare_saved_grouped_mae_margin<'a>(
    observed: SavedRegressionSeries<'a>,
    model: SavedRegressionSeries<'a>,
    baseline: SavedRegressionSeries<'a>,
    group_labels: &[&'a str],
    margin: f64,
) -> Result<SavedGroupedMaeMargin<'a>, SavedGroupMarginError> {
    validate_triplet(observed, model, baseline)?;
    if !margin.is_finite() || margin < 0.0 {
        return Err(SavedGroupMarginError::InvalidMargin);
    }
    let sums = sum_grouped_mae(observed, model, baseline, group_labels, Some(margin))?;
    let mut result = SavedGroupedMaeMargin {
        contract: observed.contract,
        n_rows: observed.values.len(),
        margin: if margin == 0.0 { 0.0 } else { margin },
        above_margin: 0,
        equal_margin: 0,
        below_margin: 0,
        groups: Vec::with_capacity(sums.len()),
    };
    for (group, n_rows, sum) in sums {
        let clearance = sum.direction();
        match clearance {
            Ordering::Greater => result.above_margin += 1,
            Ordering::Equal => result.equal_margin += 1,
            Ordering::Less => result.below_margin += 1,
        }
        result.groups.push(SavedGroupMaeMargin { group, n_rows, clearance });
    }
    Ok(result)
}


type GroupMaeSum<'a> = (&'a str, usize, crate::saved_mae_lattice::PairedAbsoluteErrorSum);

fn sum_grouped_mae<'a>(
    observed: SavedRegressionSeries<'a>,
    model: SavedRegressionSeries<'a>,
    baseline: SavedRegressionSeries<'a>,
    group_labels: &[&'a str],
    margin: Option<f64>,
) -> Result<Vec<GroupMaeSum<'a>>, SavedGroupMarginError> {
    use crate::saved_mae_lattice::PairedAbsoluteErrorSum;
    if group_labels.len() != observed.values.len() {
        return Err(SavedGroupMarginError::GroupCountMismatch);
    }
    let mut indexes = HashMap::<&str, usize>::new();
    let mut sums: Vec<(&str, usize, PairedAbsoluteErrorSum)> = Vec::new();
    for (i, &label) in group_labels.iter().enumerate() {
        let index = if let Some(&index) = indexes.get(label) {
            index
        } else {
            if !valid_text(label) {
                return Err(SavedGroupMarginError::InvalidGroupLabel);
            }
            let index = sums.len();
            indexes.insert(label, index);
            sums.push((label, 0, PairedAbsoluteErrorSum::default()));
            index
        };
        let (_, count, sum) = &mut sums[index];
        *count += 1;
        sum.add(observed.values[i], model.values[i], baseline.values[i]);
        if let Some(margin) = margin {
            sum.subtract_margin(margin);
        }
    }
    Ok(sums)
}

/// A tied-extremum representative and its descriptive exact-order metadata.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SavedGroupMaeExtreme<'a> {
    /// First exact tie in the literal roster.
    pub group: &'a str,
    pub n_rows: usize,
    pub tied_groups: usize,
    /// Rounded once to binary64, absent if rounding would overflow.
    pub mae_advantage: Option<f64>,
    /// Exact representative advantage versus zero before rounding.
    pub direction: Ordering,
}

/// The smallest and largest exact within-group paired MAE advantage.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SavedGroupedMaeRange<'a> {
    pub contract: CohortContract<'a>,
    pub n_rows: usize,
    pub n_groups: usize,
    pub worst: SavedGroupMaeExtreme<'a>,
    pub best: SavedGroupMaeExtreme<'a>,
}

/// Descriptive worst and best group effects on a fixed complete roster.
///
/// Positive means baseline MAE minus model MAE is positive. Groups are
/// compared after division by their own row counts, before any rounding.
/// Reports first-seen group and exact tie counts, not a confidence interval,
/// ranking from rounded standalone MAEs, or physical identity verification.
pub fn compare_saved_grouped_mae_range<'a>(
    observed: SavedRegressionSeries<'a>,
    model: SavedRegressionSeries<'a>,
    baseline: SavedRegressionSeries<'a>,
    group_labels: &[&'a str],
) -> Result<SavedGroupedMaeRange<'a>, SavedGroupMarginError> {
    validate_triplet(observed, model, baseline)?;
    let sums = sum_grouped_mae(observed, model, baseline, group_labels, None)?;
    let (mut worst, mut best) = (0, 0);
    let (mut n_worst, mut n_best) = (1, 1);
    for i in 1..sums.len() {
        let (count, sum) = (sums[i].1, &sums[i].2);
        match sum.cmp_mean(count, &sums[worst].2, sums[worst].1) {
            Ordering::Less => (worst, n_worst) = (i, 1),
            Ordering::Equal => n_worst += 1,
            Ordering::Greater => (),
        }
        match sum.cmp_mean(count, &sums[best].2, sums[best].1) {
            Ordering::Greater => (best, n_best) = (i, 1),
            Ordering::Equal => n_best += 1,
            Ordering::Less => (),
        }
    }
    let summary = |index: usize, tied_groups| {
        let (group, n_rows, sum) = &sums[index];
        SavedGroupMaeExtreme {
            group,
            n_rows: *n_rows,
            tied_groups,
            direction: sum.direction(),
            mae_advantage: sum.clone().mean(*n_rows).map(|(value, _)| value),
        }
    };
    Ok(SavedGroupedMaeRange {
        contract: observed.contract,
        n_rows: observed.values.len(),
        n_groups: sums.len(),
        worst: summary(worst, n_worst),
        best: summary(best, n_best),
    })
}

/// The descriptive median of exact within-group paired MAE advantages.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SavedGroupedMaeMedian<'a> {
    pub contract: CohortContract<'a>,
    pub n_rows: usize,
    pub n_groups: usize,
    /// Exact median rounded once to binary64, absent on rounding overflow.
    pub mae_advantage: Option<f64>,
    /// Exact median advantage versus zero, before rounding.
    pub direction: Ordering,
}

/// Compare fixed saved predictions with equal weight per declared group.
///
/// Each group contributes its exact mean of baseline minus model absolute
/// errors. For even group counts take the arithmetic midpoint of the two
/// exact central means, without separately rounding them. This is a
/// descriptive statistic, not a confidence interval or unit identity check.
pub fn compare_saved_grouped_mae_median<'a>(
    observed: SavedRegressionSeries<'a>,
    model: SavedRegressionSeries<'a>,
    baseline: SavedRegressionSeries<'a>,
    group_labels: &[&'a str],
) -> Result<SavedGroupedMaeMedian<'a>, SavedGroupMarginError> {
    validate_triplet(observed, model, baseline)?;
    let sums = sum_grouped_mae(observed, model, baseline, group_labels, None)?;
    let (mae_advantage, direction) = median_grouped_mae(&sums);
    Ok(SavedGroupedMaeMedian {
        contract: observed.contract,
        n_rows: observed.values.len(),
        n_groups: sums.len(),
        mae_advantage,
        direction,
    })
}

/// The exact median within-group paired MAE advantage relative to a fixed margin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SavedGroupedMaeMedianMargin<'a> {
    pub contract: CohortContract<'a>,
    pub n_rows: usize,
    pub n_groups: usize,
    pub margin: f64,
    /// Median advantage minus the margin, rounded once; absent on overflow.
    pub mae_excess: Option<f64>,
    /// Exact median advantage versus the margin before rounding.
    pub clearance: Ordering,
}

/// Test practical improvement of the typical declared group on a fixed roster.
///
/// Subtract the same finite nonnegative margin from each row advantage in the
/// exact accumulator, so subtracting it commutes with group means and their
/// median. Only `Greater` strictly clears the margin. This is not a count of
/// qualifying groups, an inference procedure, or a basis for picking a margin
/// after looking at held outcomes.
pub fn compare_saved_grouped_mae_median_margin<'a>(
    observed: SavedRegressionSeries<'a>,
    model: SavedRegressionSeries<'a>,
    baseline: SavedRegressionSeries<'a>,
    group_labels: &[&'a str],
    margin: f64,
) -> Result<SavedGroupedMaeMedianMargin<'a>, SavedGroupMarginError> {
    validate_triplet(observed, model, baseline)?;
    if !margin.is_finite() || margin < 0.0 {
        return Err(SavedGroupMarginError::InvalidMargin);
    }
    let sums = sum_grouped_mae(observed, model, baseline, group_labels, Some(margin))?;
    let (mae_excess, clearance) = median_grouped_mae(&sums);
    Ok(SavedGroupedMaeMedianMargin {
        contract: observed.contract,
        n_rows: observed.values.len(),
        n_groups: sums.len(),
        margin: if margin == 0.0 { 0.0 } else { margin },
        mae_excess,
        clearance,
    })
}

fn median_grouped_mae(sums: &[GroupMaeSum<'_>]) -> (Option<f64>, Ordering) {
    let n_groups = sums.len();
    let mut indexes: Vec<_> = (0..n_groups).collect();
    let compare = |&a: &usize, &b: &usize| {
        sums[a].2.cmp_mean(sums[a].1, &sums[b].2, sums[b].1)
    };
    let (left, upper, _) = indexes.select_nth_unstable_by(n_groups / 2, compare);
    let upper = *upper;
    let (_, upper_rows, upper_sum) = &sums[upper];
    if n_groups % 2 == 0 {
        let lower = *left.iter().max_by(|a, b| compare(a, b)).expect("even nonempty group count");
        let (_, lower_rows, lower_sum) = &sums[lower];
        lower_sum.midpoint_mean(*lower_rows, upper_sum, *upper_rows)
    } else {
        (
            upper_sum.clone().mean(*upper_rows).map(|(value, _)| value),
            upper_sum.direction(),
        )
    }
}
