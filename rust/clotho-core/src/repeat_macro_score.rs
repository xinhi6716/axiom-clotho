//! Strict paired scoring across an explicitly declared repeat roster.
//!
//! Group and device IDs are exact external keys; this module cannot verify
//! physical identity or holdout provenance. A device has exactly one group.

use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct RepeatKey<'a> {
    pub group: &'a str,
    pub device: &'a str,
    pub ordinal: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RepeatMetric {
    pub raw_rps: f64,
    pub smoothed_nll: f64,
    pub raw_zero: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairedRepeatScore<'a> {
    pub key: RepeatKey<'a>,
    pub candidate: Option<RepeatMetric>,
    pub control: Option<RepeatMetric>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MacroWeighting {
    EqualDevice,
    EqualGroup,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MacroMetrics {
    pub raw_rps: f64,
    pub smoothed_nll: f64,
    pub raw_zero_rate: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RepeatMacroScore {
    pub weighting: MacroWeighting,
    pub groups: usize,
    pub devices: usize,
    pub repeats: usize,
    pub candidate_raw_zero_count: usize,
    pub control_raw_zero_count: usize,
    pub candidate: MacroMetrics,
    pub control: MacroMetrics,
    /// Candidate minus control, computed on matched repeats before weighting.
    pub delta: MacroMetrics,
}

// A convex update without subtracting finite numbers of opposite signs.
fn updated_mean(mean: f64, value: f64, n: usize) -> f64 {
    if mean.is_sign_negative() == value.is_sign_negative() {
        mean + (value - mean) / n as f64
    } else {
        let weight = 1.0 / n as f64;
        mean * (1.0 - weight) + value * weight
    }
}

#[derive(Default)]
struct Accumulator {
    count: usize,
    metrics: [f64; 9],
}
impl Accumulator {
    fn push(&mut self, row: &[f64; 9]) {
        self.count += 1;
        for (mean, value) in self.metrics.iter_mut().zip(row) {
            *mean = updated_mean(*mean, *value, self.count);
        }
    }
}

fn valid_metric(x: RepeatMetric) -> bool {
    x.raw_rps.is_finite()
        // Frozen PMFs accepted within 1e-12 of unit mass can produce a
        // raw score above 1 by at most about twice that tolerance.
        && (0.0..=1.0 + 3e-12).contains(&x.raw_rps)
        && x.smoothed_nll.is_finite()
        && x.smoothed_nll >= 0.0
}

fn summary(x: &[f64], i: usize) -> MacroMetrics {
    MacroMetrics {
        raw_rps: x[i],
        smoothed_nll: x[i + 1],
        raw_zero_rate: x[i + 2],
    }
}

/// Aggregate strictly aligned candidate/control rows over a nonempty roster.
/// Repeats contribute equally within device. Devices then contribute equally
/// globally, or equally within group before a final equal-group average.
/// The declared roster must match exactly; missing predictions are an error.
pub fn aggregate_paired(
    rows: &[PairedRepeatScore<'_>],
    expected: &[RepeatKey<'_>],
    weighting: MacroWeighting,
) -> Result<RepeatMacroScore, String> {
    if expected.is_empty() {
        return Err("repeat roster is empty".into());
    }
    let mut roster = BTreeSet::new();
    let mut genealogy = BTreeMap::new();
    for &key in expected {
        if key.group.trim().is_empty() || key.device.trim().is_empty() || key.ordinal == 0 {
            return Err("invalid repeat identity".into());
        }
        if let Some(previous) = genealogy.insert(key.device, key.group) {
            if previous != key.group {
                return Err("physical device appears in more than one group".into());
            }
        }
        if !roster.insert(key) {
            return Err("duplicate repeat in expected roster".into());
        }
    }
    let mut paired = BTreeMap::new();
    for &row in rows {
        if !roster.contains(&row.key) {
            return Err("unexpected repeat outside expected roster".into());
        }
        let (Some(candidate), Some(control)) = (row.candidate, row.control) else {
            return Err("missing candidate or control score".into());
        };
        if !valid_metric(candidate) || !valid_metric(control) {
            return Err("invalid point score".into());
        }
        if paired.insert(row.key, (candidate, control)).is_some() {
            return Err("duplicate scored repeat".into());
        }
    }
    if paired.len() != roster.len() {
        return Err("missing expected repeat".into());
    }
    let mut devices = BTreeMap::<(&str, &str), Accumulator>::new();
    let (mut candidate_raw_zero_count, mut control_raw_zero_count) = (0, 0);
    for (key, (c, b)) in paired {
        candidate_raw_zero_count += usize::from(c.raw_zero);
        control_raw_zero_count += usize::from(b.raw_zero);
        let cz = f64::from(u8::from(c.raw_zero));
        let bz = f64::from(u8::from(b.raw_zero));
        devices.entry((key.group, key.device)).or_default().push(&[
            c.raw_rps,
            c.smoothed_nll,
            cz,
            b.raw_rps,
            b.smoothed_nll,
            bz,
            c.raw_rps - b.raw_rps,
            c.smoothed_nll - b.smoothed_nll,
            cz - bz,
        ]);
    }
    let n_devices = devices.len();
    let mut groups = BTreeMap::<&str, Accumulator>::new();
    let mut result = Accumulator::default();
    for ((group, _), device) in devices {
        groups.entry(group).or_default().push(&device.metrics);
        if weighting == MacroWeighting::EqualDevice {
            result.push(&device.metrics);
        }
    }
    if weighting == MacroWeighting::EqualGroup {
        for group in groups.values() {
            result.push(&group.metrics);
        }
    }
    Ok(RepeatMacroScore {
        weighting,
        groups: groups.len(),
        devices: n_devices,
        repeats: expected.len(),
        candidate_raw_zero_count,
        control_raw_zero_count,
        candidate: summary(&result.metrics, 0),
        control: summary(&result.metrics, 3),
        delta: summary(&result.metrics, 6),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row<'a>(group: &'a str, device: &'a str, ordinal: usize, c: f64, b: f64) -> PairedRepeatScore<'a> {
        let metric = |x| {
            Some(RepeatMetric {
                raw_rps: x,
                smoothed_nll: 2.0 * x,
                raw_zero: x == 1.0,
            })
        };
        PairedRepeatScore {
            key: RepeatKey { group, device, ordinal },
            candidate: metric(c),
            control: metric(b),
        }
    }

    fn near(x: f64, y: f64) {
        assert!((x - y).abs() < 1e-14, "{x} != {y}");
    }

    #[test]
    fn macro_changes_the_conclusion_in_two_layers() {
        let rows = [
            row("A", "a1", 1, 1.0, 0.0),
            row("A", "a1", 2, 1.0, 0.0),
            row("A", "a1", 3, 1.0, 0.0),
            row("A", "a2", 1, 0.1, 0.9),
            row("B", "b1", 1, 0.1, 0.9),
        ];
        let roster: Vec<_> = rows.iter().map(|r| r.key).collect();
        let micro = (3.0 - 2.0 * 0.8) / 5.0;
        let device = aggregate_paired(&rows, &roster, MacroWeighting::EqualDevice).unwrap();
        let group = aggregate_paired(&rows, &roster, MacroWeighting::EqualGroup).unwrap();
        assert!(micro > 0.0);
        near(device.delta.raw_rps, -0.2);
        near(group.delta.raw_rps, -0.35);
        near(device.delta.smoothed_nll, -0.4);
        near(group.candidate.raw_zero_rate, 0.25);
        assert_eq!((group.groups, group.devices, group.repeats), (2, 3, 5));
        assert_eq!((group.candidate_raw_zero_count, group.control_raw_zero_count), (3, 0));
        let mut reversed = rows;
        reversed.reverse();
        assert_eq!(group, aggregate_paired(&reversed, &roster, MacroWeighting::EqualGroup).unwrap());
    }

    #[test]
    fn rejects_missing_duplicate_unknown_conflicting_or_invalid_evidence() {
        let rows = [row("A", "X", 1, 0.1, 0.9), row("B", "X ", 1, 0.4, 0.1)];
        let roster = [rows[0].key, rows[1].key];
        let score = |r: &[PairedRepeatScore<'_>], e: &[RepeatKey<'_>]| aggregate_paired(r, e, MacroWeighting::EqualGroup);
        assert!(score(&rows, &roster).is_ok());
        assert!(score(&rows, &[]).is_err());
        assert!(score(&rows, &[roster[0],roster[0]]).is_err());
        assert!(score(&rows[..1], &roster).is_err());
        assert!(score(&[rows[0],rows[0]], &roster).is_err());
        let mut bad = rows;
        bad[0].control = None;
        assert!(score(&bad, &roster).is_err());
        bad = rows;
        bad[0].candidate.as_mut().unwrap().smoothed_nll = f64::NAN;
        assert!(score(&bad, &roster).is_err());
        bad = rows;
        bad[0].candidate.as_mut().unwrap().raw_rps = 1.0 + 1e-12;
        assert!(score(&bad, &roster).is_ok());
        bad[0].candidate.as_mut().unwrap().raw_rps = 1.01;
        assert!(score(&bad, &roster).is_err());
        bad = rows;
        bad[0].key.ordinal = 2;
        assert!(score(&bad, &roster).is_err());
        bad = rows;
        bad[1].key.device = "X";
        assert!(score(&bad, &[bad[0].key,bad[1].key]).is_err());
    }

    #[test]
    fn paired_large_signed_deltas_stay_finite() {
        let mut rows = [row("A", "X", 1, 0.0, 0.0), row("A", "X", 2, 0.0, 0.0)];
        rows[0].control.as_mut().unwrap().smoothed_nll = f64::MAX;
        rows[1].candidate.as_mut().unwrap().smoothed_nll = f64::MAX;
        let r = aggregate_paired(&rows, &[rows[0].key,rows[1].key], MacroWeighting::EqualDevice).unwrap();
        assert_eq!(r.candidate.smoothed_nll, f64::MAX / 2.0);
        assert_eq!(r.control.smoothed_nll, f64::MAX / 2.0);
        assert_eq!(r.delta.smoothed_nll, 0.0);
    }
}
