//! Equal-device-within-group and equal-group point scoring for paired reads.
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

/// Each voltage contributes [signed gap µA, outward power µW, return power µW].
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ReadPointScoreRow {
    pub device_id: String,
    pub group_id: String,
    pub observed: Vec<f64>,
    pub predictions: BTreeMap<String, Vec<f64>>,
}

struct Metric {
    error: Vec<f64>,
    sign_error: Vec<f64>,
}

impl Metric {
    fn zeros(n: usize) -> Self {
        Self {
            error: vec![0.0; n],
            sign_error: vec![0.0; n / 3],
        }
    }
}

fn update_mean(mean: &mut f64, value: f64, n: usize) {
    // With finite, nonnegative inputs this avoids potentially overflowing sums.
    *mean += (value - *mean) / n as f64;
}

fn valid_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 128 && id.bytes().all(|b| {
        b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b':')
    })
}

fn sign(x: f64) -> i8 {
    i8::from(x > 0.0) - i8::from(x < 0.0)
}

/// Strict scorer: comparisons use one shared enrolled roster, with no silent
/// dropping of devices or arms. Only quantities in the same unit and axis are
/// compared. No statistical significance is implied by paired win counts.
pub(super) fn score_point_rows(rows: &[ReadPointScoreRow]) -> Result<Value, String> {
    let Some(first) = rows.first() else {
        return Err("read point scoring requires all enrolled devices".into());
    };
    let n = first.observed.len();
    let arms: Vec<_> = first.predictions.keys().map(String::as_str).collect();
    if !(3..=96).contains(&n) || n % 3 != 0 || !(2..=12).contains(&arms.len())
        || rows.len() > 20_000 || rows.len() * n * arms.len() > 2_000_000
        || arms.iter().any(|id| !valid_id(id))
    {
        return Err("invalid read point score size, axis count or arm name".into());
    }
    let mut unique = BTreeSet::new();
    let mut groups = BTreeMap::<&str, Vec<&ReadPointScoreRow>>::new();
    for row in rows {
        if !valid_id(&row.device_id) || !valid_id(&row.group_id)
            || !unique.insert(row.device_id.as_str()) {
            return Err("invalid group/device ID or repeated enrolled device".into());
        }
        if row.observed.len() != n || row.observed.iter().any(|x| !x.is_finite())
            || !row.predictions.keys().map(String::as_str).eq(arms.iter().copied())
            || row.predictions.values()
                .any(|v| v.len() != n || v.iter().any(|x| !x.is_finite()))
        {
            return Err("score rows must share finite axes and identical named arms".into());
        }
        groups.entry(&row.group_id).or_default().push(row);
    }
    let make_metrics = || (0..arms.len()).map(|_| Metric::zeros(n)).collect::<Vec<_>>();
    let mut overall = make_metrics();
    let mut wins = vec![vec![vec![0; n]; arms.len()]; arms.len()];
    let mut ties = wins.clone();
    for (g, devices) in groups.values_mut().enumerate() {
        // Canonical device order makes arithmetic independent of caller row order.
        devices.sort_unstable_by(|a, b| a.device_id.cmp(&b.device_id));
        let mut group = make_metrics();
        for (d, row) in devices.iter().enumerate() {
            for (a, &arm) in arms.iter().enumerate() {
                for (k, (&obs, &pred)) in row.observed.iter().zip(&row.predictions[arm]).enumerate() {
                    let error = (pred - obs).abs();
                    if !error.is_finite() { return Err("read point absolute error overflow".into()); }
                    update_mean(&mut group[a].error[k], error, d + 1);
                    if k % 3 == 0 {
                        update_mean(&mut group[a].sign_error[k / 3], f64::from(u8::from(sign(obs) != sign(pred))), d + 1);
                    }
                }
            }
        }
        for a in 0..arms.len() {
            for k in 0..n {
                update_mean(&mut overall[a].error[k], group[a].error[k], g + 1);
                if k % 3 == 0 {
                    update_mean(&mut overall[a].sign_error[k/3], group[a].sign_error[k/3], g + 1);
                }
                for b in 0..arms.len() {
                    wins[a][b][k] += usize::from(group[a].error[k] < group[b].error[k]);
                    ties[a][b][k] += usize::from(group[a].error[k] == group[b].error[k]);
                }
            }
        }
    }
    let arm_report: BTreeMap<_, _> = arms.iter().zip(&overall).map(|(&name, v)| {
        (name, json!({"mean_absolute_error": v.error,"gap_sign_error_rate": v.sign_error}))
    }).collect();
    let mut comparisons = Vec::new();
    for (a, &candidate) in arms.iter().enumerate() {
        for (b, &comparator) in arms.iter().enumerate() {
            if a == b { continue; }
            let mean_delta: Vec<_> = overall[a].error.iter().zip(&overall[b].error)
                .map(|(x,y)| x - y).collect();
            comparisons.push(json!({
                "candidate":candidate,"comparator":comparator,"wins":wins[a][b],
                "ties":ties[a][b],"losses":wins[b][a],"mean_error_delta":mean_delta
            }));
        }
    }
    Ok(json!({
        "physical_groups":groups.len(),"devices":rows.len(),"axes":n,
        "arms":arm_report,"pairwise":comparisons
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(id: &str, group: &str, observed: [f64; 3], a: [f64; 3], b: [f64; 3]) -> ReadPointScoreRow {
        ReadPointScoreRow {
            device_id: id.into(), group_id: group.into(), observed: observed.to_vec(),
            predictions: [("a".into(), a.to_vec()), ("b".into(), b.to_vec())].into(),
        }
    }

    #[test]
    fn equal_group_means_and_pairwise_outcomes_keep_unlike_axes_apart() {
        let first = || row("d0", "large", [0.0; 3], [2.0,3.0,0.0], [3.0,1.0,0.0]);
        let rows = [
            first(),
            row("d1", "large", [0.0; 3], [2.0,3.0,0.0], [3.0,1.0,0.0]),
            row("d2", "small", [0.0; 3], [-0.0,1.0,0.0], [0.0,3.0,0.0]),
        ];
        let r = score_point_rows(&rows).unwrap();
        assert_eq!(r["physical_groups"], 2);
        assert_eq!(r["arms"]["a"]["mean_absolute_error"], json!([1.0,2.0,0.0]));
        assert_eq!(r["arms"]["a"]["gap_sign_error_rate"], json!([0.5]));
        assert_eq!(r["pairwise"][0]["wins"], json!([1,1,0]));
        assert_eq!(r["pairwise"][0]["ties"], json!([1,0,2]));
        assert_eq!(r["pairwise"][0]["losses"], json!([0,1,0]));
        assert_eq!(r["pairwise"][0]["mean_error_delta"], json!([-0.5,0.0,0.0]));
    }

    #[test]
    fn wrong_zero_sign_and_arithmetic_overflow_are_checked() {
        let r = score_point_rows(&[row("d", "g", [1.0,0.0,0.0], [0.0;3], [-2.0,0.0,0.0])]).unwrap();
        assert_eq!(r["arms"]["a"]["gap_sign_error_rate"], json!([1.0]));
        assert_eq!(r["arms"]["b"]["gap_sign_error_rate"], json!([1.0]));
        assert!(score_point_rows(&[row("d","g",[-f64::MAX,0.0,0.0], [f64::MAX,0.0,0.0],[0.0;3])]).is_err());
        let r = score_point_rows(&[
            row("a","g",[f64::MAX;3],[0.0;3],[0.0;3]),
            row("b","g",[f64::MAX;3],[0.0;3],[0.0;3]),
        ]).unwrap();
        assert_eq!(r["arms"]["a"]["mean_absolute_error"], json!(vec![f64::MAX;3]));
    }

    #[test]
    fn roster_is_strict_and_reordering_is_irrelevant() {
        let make = |id| row(id, "g", [0.0;3], [1.0;3], [2.0;3]);
        assert!(score_point_rows(&[]).is_err());
        assert!(score_point_rows(&[make("d"),make("d")]).is_err());
        let mut bad = make("b");
        bad.predictions.remove("a");
        assert!(score_point_rows(&[make("a"),bad]).is_err());
        let mut bad = make("b");
        bad.observed[0] = f64::NAN;
        assert!(score_point_rows(&[make("a"),bad]).is_err());
        assert_eq!(score_point_rows(&[make("a"),make("b")]).unwrap(),
            score_point_rows(&[make("b"),make("a")]).unwrap());
    }
}
