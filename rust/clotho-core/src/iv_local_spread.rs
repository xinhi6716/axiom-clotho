//! Training-only per-knot residual scales for full-curve calibration.
//!
//! Every enrolled training group contributes the same total weight. Positive
//! and negative parts (including zeros on the opposite side) are averaged
//! separately when asymmetric, so both frequency and size affect the scale.
//! These scales are fitted normalization, not calibrated prediction widths.
use std::collections::BTreeMap;

#[derive(Debug)]
pub struct SpreadRow {
    pub group_id: String,
    /// Signed asinh residual, measured minus predicted, on the frozen grid.
    pub residuals: Vec<Option<f64>>,
}

/// Stable nonnegative mean with deterministic order and bounded intermediates.
fn mean(values: &mut [f64]) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    let m = values[values.len() - 1];
    if m == 0.0 {
        return 0.0;
    }
    // Compensated addition after normalizing ensures the sum cannot overflow.
    let (mut sum, mut correction) = (0.0, 0.0);
    for &v in values.iter() {
        let add = v / m - correction;
        let next = sum + add;
        correction = (next - sum) - add;
        sum = next;
    }
    m * (sum / values.len() as f64).clamp(0.0, 1.0)
}

/// Fit [negative-side, positive-side] scales from complete *training* rows.
///
/// No interpolation, calibration-label reuse, or missing-row deletion is
/// performed. The caller must isolate fitting from calibration and evaluation.
pub fn learn_spread(
    rows: &[SpreadRow],
    floor: f64,
    ceiling: f64,
    asymmetric: bool,
) -> Result<Vec<[f64; 2]>, String> {
    if !floor.is_finite() || !ceiling.is_finite() || floor <= 0.0 || ceiling < floor {
        return Err("require finite residual scale limits 0 < floor <= ceiling".into());
    }
    let n = rows.first().map_or(0, |r| r.residuals.len());
    if !(1..=4096).contains(&rows.len()) || !(1..=1024).contains(&n) || rows.len() * n > 150_000 {
        return Err("training residual roster outside size budget".into());
    }
    let mut by_group = BTreeMap::<&str, Vec<&[Option<f64>]>>::new();
    for row in rows {
        if row.group_id.trim() != row.group_id
            || row.group_id.is_empty()
            || row.group_id.len() > 128
            || row.group_id.chars().any(char::is_control)
            || row.residuals.len() != n
            || row.residuals.iter().any(|x| !x.is_some_and(f64::is_finite))
        {
            return Err("invalid group or incomplete/nonfinite training residual curve".into());
        }
        by_group.entry(&row.group_id).or_default().push(&row.residuals);
    }
    let mut lower = Vec::new();
    let mut upper = Vec::new();
    let mut group_lo = Vec::with_capacity(by_group.len());
    let mut group_hi = Vec::with_capacity(by_group.len());
    let mut out = Vec::with_capacity(n);
    for j in 0..n {
        group_lo.clear();
        group_hi.clear();
        for g in by_group.values() {
            lower.clear();
            upper.clear();
            for r in g {
                let z = r[j].expect("validated complete row");
                if asymmetric {
                    lower.push((-z).max(0.0));
                    upper.push(z.max(0.0));
                } else {
                    lower.push(z.abs());
                }
            }
            group_lo.push(mean(&mut lower));
            if asymmetric {
                group_hi.push(mean(&mut upper));
            }
        }
        let lo = mean(&mut group_lo).clamp(floor, ceiling);
        let hi = if asymmetric {
            mean(&mut group_hi).clamp(floor, ceiling)
        } else {
            lo
        };
        out.push([lo, hi]);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(g: &str, vals: &[f64]) -> SpreadRow {
        SpreadRow {
            group_id: g.into(),
            residuals: vals.iter().copied().map(Some).collect(),
        }
    }

    #[test]
    fn balanced_group_weights_not_balanced_row_weights() {
        let mut r = vec![
            row("a", &[-2.0, 4.0]),
            row("a", &[0.0, 0.0]),
            row("b", &[8.0, -2.0]),
        ];
        let symmetric = learn_spread(&r, 0.125, 10.0, false).unwrap();
        let asymmetric = learn_spread(&r, 0.125, 10.0, true).unwrap();
        assert_eq!(symmetric, vec![[4.5, 4.5], [2.0, 2.0]]);
        assert_eq!(asymmetric, vec![[0.5, 4.0], [1.0, 1.0]]);
        r.reverse();
        assert_eq!(learn_spread(&r, 0.125, 10.0, false).unwrap(), symmetric);
        assert_eq!(learn_spread(&r, 0.125, 10.0, true).unwrap(), asymmetric);
    }

    #[test]
    fn clips_after_averaging_and_enforces_floor_on_absent_side() {
        let r = vec![row("a", &[0.0, -80.0]), row("a", &[0.0, 2.0])];
        assert_eq!(learn_spread(&r, 0.25, 2.0, true).unwrap(), vec![[0.25, 0.25], [2.0, 1.0]]);
    }

    #[test]
    fn finite_at_max_and_handles_subnormal_floor() {
        let floor = f64::from_bits(1);
        let r = vec![row("a", &[f64::MAX, 0.0]), row("a", &[-f64::MAX, 0.0])];
        let x = learn_spread(&r, floor, f64::MAX, false).unwrap();
        assert_eq!(x, vec![[f64::MAX, f64::MAX], [floor, floor]]);
    }

    #[test]
    fn rejects_missing_values_and_malformed_limits() {
        assert!(learn_spread(&[SpreadRow { group_id: "g".into(), residuals: vec![None] }], 0.1, 10.0, false).is_err());
        assert!(learn_spread(&[row("g", &[f64::NAN])], 0.1, 10.0, false).is_err());
        for (lo, hi) in [(0.0, 1.0), (2.0, 1.0), (0.1, f64::INFINITY)] {
            assert!(learn_spread(&[row("g", &[0.0])], lo, hi, false).is_err());
        }
    }
}
