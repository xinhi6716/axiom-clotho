//! Group-balanced, paired scoring on a declared common full-curve knot roster.
use clotho_core::iv_current_envelope::score_current;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeometryScoreRow {
    pub device_id: String,
    pub group_id: String,
    pub observed_a: Vec<f64>,
    pub predictions: BTreeMap<String, Vec<f64>>,
}

#[derive(Clone, Copy, Default, Serialize)]
struct Metrics {
    asinh_mae: f64,
    current_mae_a: f64,
    sign_error_rate: f64,
}

impl Metrics {
    fn update(&mut self, other: Self, n: usize) {
        let n = n as f64;
        self.asinh_mae += (other.asinh_mae - self.asinh_mae) / n;
        self.current_mae_a += (other.current_mae_a - self.current_mae_a) / n;
        self.sign_error_rate += (other.sign_error_rate - self.sign_error_rate) / n;
    }
}

fn sign(x: f64) -> i8 {
    i8::from(x > 0.0) - i8::from(x < 0.0)
}

fn valid_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 128 && id.bytes().all(|b| {
        b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b':')
    })
}

pub(super) fn score_geometry(rows: &[GeometryScoreRow], scale_a: f64) -> Result<Value, String> {
    if !scale_a.is_finite() || scale_a <= 0.0 {
        return Err("Geometry score scale must be finite and positive".into());
    }
    let first = rows.first().ok_or("No enrolled geometry-score device")?;
    let knots = first.observed_a.len();
    let names: Vec<_> = first.predictions.keys().collect();
    if knots == 0 || names.is_empty() || names.len() > 32 ||
        names.iter().any(|x| !valid_id(x)) {
        return Err("Empty or invalid geometry-score knot or arm roster".into());
    }
    let mut groups = BTreeMap::<&str, Vec<&GeometryScoreRow>>::new();
    let mut devices = BTreeSet::new();
    for r in rows {
        if !valid_id(&r.device_id) || !valid_id(&r.group_id) || !devices.insert(&r.device_id)
            || r.observed_a.len() != knots
            || r.observed_a.iter().any(|v| !v.is_finite())
            || !r.predictions.keys().eq(names.iter().copied())
            || r.predictions.values().any(|a| a.len() != knots || a.iter().any(|v| !v.is_finite())) {
            return Err("Geometry score requires common finite knots, exact arms, and unique devices".into());
        }
        groups.entry(&r.group_id).or_default().push(r);
    }

    let mut by_group = BTreeMap::new();
    let mut arms: BTreeMap<&str, Metrics> = names.iter().map(|n| (n.as_str(), Metrics::default())).collect();
    for (j, (group, mut devs)) in groups.into_iter().enumerate() {
        devs.sort_unstable_by(|a,b| a.device_id.cmp(&b.device_id));
        let mut summary = BTreeMap::new();
        for name in &names {
            let mut g = Metrics::default();
            for (k, row) in devs.iter().enumerate() {
                let mut d = Metrics::default();
                for (i, (&p, &y)) in row.predictions[*name].iter().zip(&row.observed_a).enumerate() {
                    let absolute = (p-y).abs();
                    if !absolute.is_finite() { return Err("Current-unit geometry error overflow".into()); }
                    d.update(Metrics {
                        asinh_mae: score_current(p, y, scale_a)?,
                        current_mae_a: absolute,
                        sign_error_rate: f64::from(sign(p) != sign(y)),
                    }, i+1);
                }
                g.update(d, k+1);
            }
            summary.insert(name.as_str(),g);
            arms.get_mut(name.as_str()).expect("predefined arm").update(g, j+1);
        }
        by_group.insert(group, summary);
    }

    let mut pairwise = Vec::new();
    for a in &names {
        for b in &names {
            if a == b { continue; }
            let mut wins = 0;
            let mut losses = 0;
            let mut ties = 0;
            for s in by_group.values() {
                let left = s[a.as_str()].asinh_mae;
                let right = s[b.as_str()].asinh_mae;
                if left < right { wins += 1; }
                else if left > right { losses += 1; }
                else { ties += 1; }
            }
            pairwise.push(json!({"candidate":a,"comparator":b,"wins":wins,"ties":ties,"losses":losses}));
        }
    }
    Ok(json!({"devices":rows.len(),"physical_groups":by_group.len(),"knots_per_device":knots,
              "scale_a":scale_a,"arms":arms,"by_group":by_group,"pairwise":pairwise}))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn row(id: &str, group: &str, p: f64, q: f64) -> GeometryScoreRow {
        GeometryScoreRow {device_id:id.into(),group_id:group.into(),observed_a:vec![0.0,0.0],
                          predictions:BTreeMap::from([("p".into(),vec![p,p]),("q".into(),vec![q,q])])}
    }

    #[test]
    fn macro_group_not_row_pooling_and_paired_outcomes() {
        let a = row("a","many",1.0,2.0);
        let b = row("b","many",3.0,2.0);
        let c = row("c","one",10.0,0.0);
        let r = score_geometry(&[a,b,c],1.0).unwrap();
        assert_eq!(r["arms"]["p"]["current_mae_a"],6.0);
        assert_eq!(r["arms"]["q"]["current_mae_a"],1.0);
        assert_eq!(r["arms"]["q"]["sign_error_rate"],0.5);
        assert_eq!(r["pairwise"][0],json!({"candidate":"p","comparator":"q","wins":1,"ties":0,"losses":1}));
        assert_eq!(r["by_group"]["many"]["p"]["current_mae_a"],2.0);
    }

    #[test]
    fn malformed_or_incomparable_observations_fail() {
        assert!(score_geometry(&[],1.0).is_err());
        assert!(score_geometry(&[row("a","g",1.0,1.0)],0.0).is_err());
        assert!(score_geometry(&[row("a","g",1.0,1.0),row("a","h",0.0,0.0)],1.0).is_err());
        let mut b=row("b","h",1.0,1.0);
        b.predictions.remove("q");
        assert!(score_geometry(&[row("a","g",1.0,1.0),b],1.0).is_err());
        let mut a=row("a","g",f64::MAX,0.0);
        a.observed_a[0]=-f64::MAX;
        assert!(score_geometry(&[a],1.0).is_err());
    }
}
