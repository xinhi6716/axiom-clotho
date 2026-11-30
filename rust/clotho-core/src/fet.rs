//! Bounded, explicitly SI/binary64 FET branch features. Not legacy exact-decimal
//! compatibility, physical threshold identification, or automatic window search.
use crate::interval_width::width_at_most;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Acquisition {
    pub lot: String,
    pub wafer: String,
    pub device: String,
    pub condition: String,
    pub replicate: String,
    pub branch: String,
}
#[derive(Clone, Copy, Debug)]
pub struct Sample {
    pub source_row: usize,
    pub temperature_k: f64,
    pub drain_voltage_v: f64,
    pub body_voltage_v: f64,
    pub gate_voltage_v: f64,
    pub drain_current_a: f64,
}
#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub criterion_a: f64,
    pub positive_current: bool,
    pub max_bracket_span_v: f64,
    pub window_min_v: f64,
    pub window_max_v: f64,
    pub assumptions_accepted: bool,
}
#[derive(Clone, Debug)]
pub struct Features {
    pub acquisition: Acquisition,
    pub criterion_gate_voltage_v: f64,
    pub criterion_source_rows: Vec<usize>,
    pub bracket_span_v: f64,
    pub log_slope_decades_per_v: f64,
    pub log_intercept: f64,
    pub log_rmse_decades: f64,
    pub log_selected_source_rows: Vec<usize>,
    pub all_source_rows: Vec<usize>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FetError {
    InvalidSettings,
    InvalidIdentity,
    InvalidSample,
    InvalidConditions,
    InvalidGateOrder,
    InvalidCurrent,
    NonUniqueCriterion,
    CriterionNotBracketed,
    NonMonotonicCurrent,
    BracketTooWide,
    InsufficientWindow,
    NumericalRange,
    DuplicateDevice,
    ResourceLimit,
}
impl fmt::Display for FetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "FET extraction rejected: {:?}", self)
    }
}
impl std::error::Error for FetError {}
fn bounded(x: f64) -> bool {
    x.is_finite() && (x == 0.0 || (1e-150..=1e150).contains(&x.abs()))
}
fn id(x: &str) -> bool {
    !x.is_empty() && x.trim() == x && x.chars().count() <= 128 && !x.chars().any(|c| c.is_control())
}

/// Extract every branch, rejecting duplicate physical devices and the entire
/// cohort if any branch fails. Preserves input order; never selects a best branch.
pub fn extract_cohort(
    branches: &[(Acquisition, Vec<Sample>)],
    settings: Settings,
) -> Result<Vec<Features>, FetError> {
    if branches.is_empty()
        || branches.len() > 1000
        || branches.iter().map(|(_, s)| s.len()).sum::<usize>() > 10000
    {
        return Err(FetError::ResourceLimit);
    }
    let mut devices = BTreeSet::new();
    // Many cohort exports concatenate branches in original acquisition-row
    // order. Strict order proves global uniqueness, but a shuffled export
    // is still legal: retain the per-branch duplicate checks in that case.
    let ordered_rows = cohort_rows_strictly_ordered(branches);
    let mut source_rows = BTreeSet::new();
    for (a, s) in branches {
        if !devices.insert((&a.lot, &a.wafer, &a.device)) {
            return Err(FetError::DuplicateDevice);
        }
        if !ordered_rows && s.iter().any(|p| !source_rows.insert(p.source_row)) {
            return Err(FetError::InvalidSample);
        }
    }
    branches
        .iter()
        .map(|(a, s)| extract_branch(a, s, settings))
        .collect()
}
fn cohort_rows_strictly_ordered(branches: &[(Acquisition, Vec<Sample>)]) -> bool {
    let mut rows = branches.iter().flat_map(|(_, samples)| samples.iter().map(|p| p.source_row));
    let (Some(first), Some(second)) = (rows.next(), rows.next()) else {
        return true;
    };
    if first == second {
        return false;
    }
    let ascending = first < second;
    let mut previous = second;
    rows.all(|row| {
        let continued = if ascending { previous < row } else { previous > row };
        previous = row;
        continued
    })
}

/// Values and parameters must already be SI binary64. Exact original decimals,
/// unit parsing, bundle provenance and train/endpoint joins are separate work.
pub fn extract_branch(a: &Acquisition, s: &[Sample], p: Settings) -> Result<Features, FetError> {
    let sign = if p.positive_current { 1.0 } else { -1.0 };
    if !p.assumptions_accepted
        || ![
            p.criterion_a,
            p.max_bracket_span_v,
            p.window_min_v,
            p.window_max_v,
        ]
        .iter()
        .all(|x| bounded(*x))
        || p.criterion_a * sign <= 0.0
        || p.max_bracket_span_v <= 0.0
        || p.window_min_v >= p.window_max_v
    {
        return Err(FetError::InvalidSettings);
    }
    if [
        &a.lot,
        &a.wafer,
        &a.device,
        &a.condition,
        &a.replicate,
        &a.branch,
    ]
    .iter()
    .any(|x| !id(x))
    {
        return Err(FetError::InvalidIdentity);
    }
    if s.len() < 3 || s.len() > 1000 {
        return Err(FetError::ResourceLimit);
    }
    // Acquisition rows are usually already in source order, even on a
    // descending voltage sweep. Strict source order proves uniqueness.
    // Retain per-sample duplicate checks (and their error order) otherwise.
    let first = &s[0];
    let last_source = s[s.len() - 1].source_row;
    let descending_rows = first.source_row > last_source;
    let ordered_rows = first.source_row != last_source
        && first.source_row >= 2
        && first.temperature_k > 0.0
        && first.drain_voltage_v != 0.0
        && first.drain_current_a * sign >= 0.0
        && [first.temperature_k, first.drain_voltage_v, first.body_voltage_v, first.gate_voltage_v, first.drain_current_a].into_iter().all(bounded)
        && s.windows(2).all(|w| {
        if descending_rows { w[0].source_row > w[1].source_row }
        else { w[0].source_row < w[1].source_row }
    });
    let mut rows = BTreeSet::new();
    for q in s {
        if q.source_row < 2
            || (!ordered_rows && !rows.insert(q.source_row))
            || ![
                q.temperature_k,
                q.drain_voltage_v,
                q.body_voltage_v,
                q.gate_voltage_v,
                q.drain_current_a,
            ]
            .iter()
            .all(|x| bounded(*x))
        {
            return Err(FetError::InvalidSample);
        }
        if q.temperature_k <= 0.0
            || q.drain_voltage_v == 0.0
            || q.temperature_k != s[0].temperature_k
            || q.drain_voltage_v != s[0].drain_voltage_v
            || q.body_voltage_v != s[0].body_voltage_v
        {
            return Err(FetError::InvalidConditions);
        }
        if q.drain_current_a * sign < 0.0 {
            return Err(FetError::InvalidCurrent);
        }
    }
    let ascending = s[0].gate_voltage_v < s[s.len() - 1].gate_voltage_v;
    if !s.windows(2).all(|w| {
        if ascending { w[0].gate_voltage_v < w[1].gate_voltage_v }
        else { w[0].gate_voltage_v > w[1].gate_voltage_v }
    }) {
        return Err(FetError::InvalidGateOrder);
    }
    let (measured, crossing) = validate_criterion(s, p.criterion_a)?;
    let (criterion, span, criterion_rows) = if let Some(sample) = measured {
        (sample.gate_voltage_v, 0.0, vec![sample.source_row])
    } else {
        let w = crossing.unwrap();
        let span = width_at_most(
            w[0].gate_voltage_v.min(w[1].gate_voltage_v),
            w[0].gate_voltage_v.max(w[1].gate_voltage_v),
            p.max_bracket_span_v,
        )
        .ok_or(FetError::BracketTooWide)?;
        // Form the small weight from the nearer current. Starting at the
        // far endpoint can round a strictly interior fraction to one.
        let d0 = (p.criterion_a - w[0].drain_current_a).abs();
        let d1 = (p.criterion_a - w[1].drain_current_a).abs();
        let (near, far, offset) =
            if d0 < d1 || (d0 == d1 && w[0].gate_voltage_v < w[1].gate_voltage_v) {
                (&w[0], &w[1], d0)
            } else {
                (&w[1], &w[0], d1)
            };
        let current_span = (far.drain_current_a - near.drain_current_a).abs();
        let t = offset / current_span;
        if !(0.0 < t && t < 1.0) {
            return Err(FetError::NumericalRange);
        }
        // A subnormal ratio loses significant bits that a large gate
        // value would otherwise retain. Here current_span is large, so
        // the ratio gate/current_span is normal for any nonzero gate.
        let far_term = if t.is_subnormal() {
            (far.gate_voltage_v / current_span) * offset
        } else {
            far.gate_voltage_v * t
        };
        let near_term = near.gate_voltage_v * (1.0 - t);
        let mut estimate = near_term + far_term;
        if near_term.is_sign_positive() != far_term.is_sign_positive()
            && estimate.abs() < 1e-5 * near_term.abs().max(far_term.abs())
        {
            // Near zero, forming normalized weights first can destroy the
            // entire signal. Accumulate unnormalized distance products with
            // their subtraction and multiplication residuals, then divide.
            let distance = |a: f64, b: f64| {
                let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
                let leading = hi - lo;
                let reconstructed_lo = hi - leading;
                let error = (hi - (leading + reconstructed_lo)) + (reconstructed_lo - lo);
                (leading, error)
            };
            let (dn, en) = distance(p.criterion_a, near.drain_current_a);
            let (df, ef) = distance(p.criterion_a, far.drain_current_a);
            let mut near_gate = near.gate_voltage_v;
            let mut far_gate = far.gate_voltage_v;
            let mut u = near_gate * df;
            let mut v = far_gate * dn;
            let mut scale = 1.0;
            if (!u.is_normal() || !v.is_normal())
                && u.abs().max(v.abs()) < 2.0 * f64::MIN_POSITIVE
            {
                // Bounded nonzero gates are at least 1e-150, and a nonzero
                // distance between the bounded currents is at least one
                // binary64 ulp at that floor. Scaling both gates by 2^128
                // makes these tiny products normal without overflow. This
                // preserves the FMA residuals before undoing the exact scale.
                scale = f64::from_bits((1023 + 128) << 52);
                near_gate *= scale;
                far_gate *= scale;
                u = near_gate * df;
                v = far_gate * dn;
            }
            if u.is_normal() && v.is_normal() {
                // Similar-magnitude opposite-sign terms subtract exactly.
                let product_error = near_gate.mul_add(df, -u) + far_gate.mul_add(dn, -v);
                let offset_error = near_gate * ef + far_gate * en;
                estimate = (((u + v) + (product_error + offset_error)) / current_span) / scale;
            }
        }
        let lo = near.gate_voltage_v.min(far.gate_voltage_v);
        let hi = near.gate_voltage_v.max(far.gate_voltage_v);
        // The current crossing is already strictly inside this measured
        // bracket. Roundoff in the weighted sum must not extrapolate.
        (estimate.clamp(lo, hi), span, vec![w[0].source_row, w[1].source_row])
    };
    // Strict gate order makes the closed window a single borrowed slice.
    let inside = |q: &Sample| q.gate_voltage_v >= p.window_min_v && q.gate_voltage_v <= p.window_max_v;
    let (start, end) = if inside(&s[0]) && inside(&s[s.len() - 1]) {
        (0, s.len())
    } else if s.len() <= 8 {
        let start = s.iter().position(inside).unwrap_or(s.len());
        let end = s.iter().rposition(inside).map_or(start, |i| i + 1);
        (start, end)
    } else if ascending {
        (
            s.partition_point(|q| q.gate_voltage_v < p.window_min_v),
            s.partition_point(|q| q.gate_voltage_v <= p.window_max_v),
        )
    } else {
        (
            s.partition_point(|q| q.gate_voltage_v > p.window_max_v),
            s.partition_point(|q| q.gate_voltage_v >= p.window_min_v),
        )
    };
    let selected = &s[start..end];
    if selected.len() < 3 {
        return Err(FetError::InsufficientWindow);
    }
    if selected.iter().any(|q| q.drain_current_a * sign <= 0.0) {
        return Err(FetError::InvalidCurrent);
    }
    let log_selected_source_rows = selected.iter().map(|q| q.source_row).collect();
    // Traverse gates in increasing order for arithmetic. Keep the original
    // source ordering in the provenance above.
    let last = selected.len() - 1;
    let sample = |i| &selected[if ascending { i } else { last - i }];
    let logs: Vec<_> = if selected.len() >= 32
        && [0, last / 2, last - 3].into_iter().any(|i| {
            let current = sample(i).drain_current_a;
            sample(i + 1).drain_current_a == current && sample(i + 3).drain_current_a == current
        })
    {
        // Exact repeated readouts are common on the acquisition floor or
        // compliance plateau. Reuse the same log, but retain a point and
        // identical arithmetic weight for each observation.
        let mut previous = None;
        (0..selected.len()).map(|i| {
            let current = sample(i).drain_current_a;
            if let Some((old, log)) = previous {
                if old == current {
                    return log;
                }
            }
            let log = (current * sign).log10();
            previous = Some((current, log));
            log
        }).collect()
    } else {
        (0..selected.len()).map(|i| (sample(i).drain_current_a * sign).log10()).collect()
    };
    validate_distinct_current_logs(&logs, |i| sample(i).drain_current_a)?;
    let n = selected.len() as f64;
    let lo = sample(0).gate_voltage_v;
    let hi = sample(last).gate_voltage_v;
    let scale = hi - lo;
    let normalize = |origin| {
        (0..selected.len())
            .map(|i| (sample(i).gate_voltage_v - origin) / scale)
            .collect::<Vec<_>>()
    };
    let has_collision = |xs: &[f64]| xs.windows(2).any(|w| w[0] == w[1]);
    let mut x0 = lo;
    let mut xs = normalize(x0);
    // A cluster close to the opposite endpoint can collapse when
    // subtracting the first origin. Try the other endpoint before
    // refusing to regress on indistinguishable normalized coordinates.
    if has_collision(&xs) {
        x0 = hi;
        xs = normalize(x0);
        if has_collision(&xs) {
            return Err(FetError::NumericalRange);
        }
    }
    let xm = xs.iter().sum::<f64>() / n;
    // Translate a narrow response window before fitting. Adding a tiny fit
    // correction to a large common offset can move a residual by a full log ulp.
    // At this relative width, subtraction from the common log is exact.
    // Retain the original arithmetic for broader windows.
    let narrow_width = logs[0].abs() / 1024.0;
    let log_origin = if logs.iter().all(|&y| (y - logs[0]).abs() <= narrow_width) {
        logs[0]
    } else {
        0.0
    };
    let responses = || logs.iter().map(|y| *y - log_origin);
    let ym = responses().sum::<f64>() / n;
    let xx = xs.iter().map(|x| (x - xm).powi(2)).sum::<f64>();
    let b = xs
        .iter()
        .zip(responses())
        .map(|(x, y)| (x - xm) * (y - ym))
        .sum::<f64>()
        / xx;
    let slope = b / scale;
    let centered_intercept = ym - slope * x0 - b * xm;
    let intercept = if log_origin == 0.0 {
        centered_intercept
    } else {
        log_origin + centered_intercept
    };
    let rmse = (xs
        .iter()
        .zip(responses())
        .map(|(x, y)| (y - (ym + b * (x - xm))).powi(2))
        .sum::<f64>()
        / n)
        .sqrt();
    if ![criterion, span, slope, intercept, rmse]
        .iter()
        .all(|x| x.is_finite())
        || (b != 0.0 && slope == 0.0)
    {
        return Err(FetError::NumericalRange);
    }
    Ok(Features {
        acquisition: a.clone(),
        criterion_gate_voltage_v: criterion,
        criterion_source_rows: criterion_rows,
        bracket_span_v: span,
        log_slope_decades_per_v: slope,
        log_intercept: intercept,
        log_rmse_decades: rmse,
        log_selected_source_rows,
        all_source_rows: s.iter().map(|q| q.source_row).collect(),
    })
}

// Called only after all samples and criterion have been validated as finite.
fn validate_criterion(
    s: &[Sample],
    criterion: f64,
) -> Result<(Option<&Sample>, Option<&[Sample]>), FetError> {
    // Large physical sweeps normally keep monotone current. Once verified,
    // binary search locates both exact and strictly interior crossings.
    // An unordered sweep retains the reference's error precedence.
    if s.len() >= 32 {
        let ascending = s[0].drain_current_a <= s[s.len() - 1].drain_current_a;
        let before = |a: f64, b: f64| if ascending { a < b } else { a > b };
        if s.windows(2).all(|w| !before(w[1].drain_current_a, w[0].drain_current_a)) {
            let index = s.partition_point(|row| before(row.drain_current_a, criterion));
            let Some(row) = s.get(index) else {
                return Err(FetError::CriterionNotBracketed);
            };
            if row.drain_current_a == criterion {
                if s.get(index + 1).is_some_and(|next| next.drain_current_a == criterion) {
                    return Err(FetError::NonUniqueCriterion);
                }
                return Ok((Some(row), None));
            }
            return match index {
                0 => Err(FetError::CriterionNotBracketed),
                _ => Ok((None, Some(&s[index - 1..=index]))),
            };
        }
    }
    let mut exact = s.iter().filter(|q| q.drain_current_a == criterion);
    let measured = exact.next();
    if exact.next().is_some() {
        return Err(FetError::NonUniqueCriterion);
    }
    let mut crossings = s.windows(2).filter(|w| {
        criterion > w[0].drain_current_a.min(w[1].drain_current_a)
            && criterion < w[0].drain_current_a.max(w[1].drain_current_a)
    });
    let crossing = crossings.next();
    match (measured, crossing) {
        (None, None) => return Err(FetError::CriterionNotBracketed),
        (Some(_), Some(_)) => return Err(FetError::NonUniqueCriterion),
        _ if crossings.next().is_some() => return Err(FetError::NonUniqueCriterion),
        _ => {}
    }
    if !(s
        .windows(2)
        .all(|w| w[1].drain_current_a >= w[0].drain_current_a)
        || s.windows(2)
            .all(|w| w[1].drain_current_a <= w[0].drain_current_a))
    {
        return Err(FetError::NonMonotonicCurrent);
    }
    Ok((measured, crossing))
}

fn validate_distinct_current_logs(logs: &[f64], current: impl Fn(usize) -> f64) -> Result<(), FetError> {
    // Check that the rounded logarithms themselves are ordered, rather
    // than relying on the platform's libm to preserve monotonicity. Equal
    // values in an ordered column are contiguous, including both zeros.
    let logs_ascending = logs[0] <= logs[logs.len() - 1];
    for (i, w) in logs.windows(2).enumerate() {
        if w[0] == w[1] && current(i) != current(i + 1) {
            return Err(FetError::NumericalRange);
        }
        let ordered = if logs_ascending { w[0] <= w[1] } else { w[0] >= w[1] };
        if !ordered {
            // Preserve validation when a math implementation supplies
            // unordered rounded values with nonadjacent collisions.
            let mut currents_by_log = BTreeMap::new();
            for (i, &log) in logs.iter().enumerate() {
                let key = if log == 0.0 { 0 } else { log.to_bits() };
                let amps = current(i);
                if *currents_by_log.entry(key).or_insert(amps) != amps {
                    return Err(FetError::NumericalRange);
                }
            }
            break;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn criterion_scan_preserves_brackets_and_error_order_on_small_sweeps() {
        let levels = [-2.0, -0.0, 0.0, 1.0, 2.0];
        for n in 3..=6 {
            let mut rows = cohort_example(&[[2, 3, 4]]).pop().unwrap().1;
            rows.resize(n, rows[0].clone());
            for mut code in 0..levels.len().pow(n as u32) {
                for (i, row) in rows.iter_mut().enumerate() {
                    row.source_row = i + 2;
                    row.drain_current_a = levels[code % levels.len()];
                    code /= levels.len();
                }
                for criterion in [-2.0, -1.0, 0.0, 0.5, 1.0, 2.0, 3.0] {
                    let exact: Vec<_> = rows.iter().filter(|r| r.drain_current_a == criterion).collect();
                    let brackets: Vec<_> = rows.windows(2).filter(|w| {
                        let a = w[0].drain_current_a;
                        let b = w[1].drain_current_a;
                        a.min(b) < criterion && criterion < a.max(b)
                    }).collect();
                    let expected = match exact.len() + brackets.len() {
                        0 => Err(FetError::CriterionNotBracketed),
                        1 if !rows.windows(2).all(|w| w[0].drain_current_a <= w[1].drain_current_a)
                          && !rows.windows(2).all(|w| w[0].drain_current_a >= w[1].drain_current_a) =>
                            Err(FetError::NonMonotonicCurrent),
                        1 => Ok((exact.first().map(|r| r.source_row),
                                 brackets.first().map(|w| [w[0].source_row, w[1].source_row]))),
                        _ => Err(FetError::NonUniqueCriterion),
                    };
                    let actual = validate_criterion(&rows, criterion).map(|(r, w)|
                        (r.map(|r| r.source_row), w.map(|w| [w[0].source_row, w[1].source_row])));
                    assert_eq!(actual, expected);
                }
            }
        }
    }

    #[test]
    fn large_monotone_search_matches_exhaustive_linear_reference() {
        for n in [31_usize, 32, 33, 64, 999, 1000] {
            let mut rows = cohort_example(&[[2, 3, 4]]).pop().unwrap().1;
            rows.resize(n, rows[0]);
            for plateau in [1, 2, 3, n] {
                for reverse in [false, true] {
                    for (i, row) in rows.iter_mut().enumerate() {
                        let source = if reverse { n - i - 1 } else { i };
                        row.source_row = i + 2;
                        let value = (source / plateau) as f64;
                        row.drain_current_a = if source % 2 == 0 && value == 0.0 { -0.0 } else { value };
                    }
                    for cutoff in -1..=2*(n / plateau) as i64 {
                        let criterion = cutoff as f64 * 0.5;
                        let exact: Vec<_> = rows.iter().filter(|r| r.drain_current_a == criterion).collect();
                        let brackets: Vec<_> = rows.windows(2).filter(|w| {
                            let a = w[0].drain_current_a;
                            let b = w[1].drain_current_a;
                            a.min(b) < criterion && criterion < a.max(b)
                        }).collect();
                        let expected = match exact.len() + brackets.len() {
                            0 => Err(FetError::CriterionNotBracketed),
                            1 => Ok((exact.first().map(|r| r.source_row),
                                     brackets.first().map(|w| [w[0].source_row, w[1].source_row]))),
                            _ => Err(FetError::NonUniqueCriterion),
                        };
                        let actual = validate_criterion(&rows, criterion).map(|(r, w)|
                            (r.map(|r| r.source_row), w.map(|w| [w[0].source_row, w[1].source_row])));
                        assert_eq!(actual, expected);
                    }
                }
            }
        }
    }

    fn cohort_example(rows: &[[usize; 3]]) -> Vec<(Acquisition, Vec<Sample>)> {
        rows.iter().enumerate().map(|(device, rows)| {
            let a = Acquisition {
                lot: "lot".into(), wafer: "wafer".into(), device: device.to_string(),
                condition: "condition".into(), replicate: "replicate".into(), branch: "up".into(),
            };
            let samples = rows.iter().enumerate().map(|(i, &source_row)| Sample {
                source_row, temperature_k: 300.0, drain_voltage_v: 1.0, body_voltage_v: 0.0,
                gate_voltage_v: i as f64, drain_current_a: [1.0, 2.0, 4.0][i],
            }).collect();
            (a, samples)
        }).collect()
    }

    #[test]
    fn cohort_unique_source_rows_keep_original_provenance_in_either_direction_or_shuffled() {
        let settings = Settings {
            criterion_a: 2.0, positive_current: true, max_bracket_span_v: 1.0,
            window_min_v: 0.0, window_max_v: 2.0, assumptions_accepted: true,
        };
        for (rows, ordered) in [
            ([[2, 3, 4], [5, 6, 7]], true),
            ([[7, 6, 5], [4, 3, 2]], true),
            ([[2, 7, 4], [5, 6, 3]], false),
        ] {
            let branches = cohort_example(&rows);
            assert_eq!(cohort_rows_strictly_ordered(&branches), ordered);
            let result = extract_cohort(&branches, settings).unwrap();
            for (i, features) in result.iter().enumerate() {
                assert_eq!(features.all_source_rows, rows[i]);
                assert_eq!(features.criterion_source_rows, [rows[i][1]]);
                assert_eq!(features.criterion_gate_voltage_v.to_bits(), 1.0_f64.to_bits());
            }
            assert_eq!(result[0].log_slope_decades_per_v.to_bits(), result[1].log_slope_decades_per_v.to_bits());
        }

        let duplicates = [[2, 3, 4], [4, 6, 7]];
        let mut branches = cohort_example(&duplicates);
        assert!(matches!(extract_cohort(&branches, settings), Err(FetError::InvalidSample)));
        branches[1].0.device = branches[0].0.device.clone();
        assert!(matches!(extract_cohort(&branches, settings), Err(FetError::DuplicateDevice)));
        let mut branches = cohort_example(&[[2, 3, 2], [5, 6, 7]]);
        branches[1].0.device = branches[0].0.device.clone();
        assert!(matches!(extract_cohort(&branches, settings), Err(FetError::InvalidSample)));
    }

    #[test]
    fn rounded_log_collisions_are_rejected_in_ordered_and_unordered_sequences() {
        let sample = |current| Sample {
            source_row: 2,
            temperature_k: 300.0,
            drain_voltage_v: 1.0,
            body_voltage_v: 0.0,
            gate_voltage_v: 1.0,
            drain_current_a: current,
        };
        let a = sample(1.0);
        let b = sample(f64::from_bits(1.0_f64.to_bits() + 1));
        let c = sample(2.0);
        assert_eq!(validate_distinct_current_logs(&[-0.0, 0.0, 1.0], |i| [&a, &a, &c][i].drain_current_a), Ok(()));
        assert_eq!(validate_distinct_current_logs(&[-0.0, 1.0, 0.0], |i| [&a, &c, &a][i].drain_current_a), Ok(()));
        for (selected, logs) in [
            ([&a, &b, &c], [-0.0, 0.0, 1.0]),
            ([&c, &a, &b], [1.0, 0.0, -0.0]),
            ([&a, &c, &b], [-0.0, 1.0, 0.0]),
        ] {
            assert_eq!(validate_distinct_current_logs(&logs, |i| selected[i].drain_current_a), Err(FetError::NumericalRange));
        }
    }
}
