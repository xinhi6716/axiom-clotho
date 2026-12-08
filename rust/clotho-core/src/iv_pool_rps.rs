//! Build the ranked probability score objective for a three-member linear pool.
//! Callers must generate component forecasts without using these outcomes for
//! training, and keep all rows of each physical device in the declared group.

use std::collections::BTreeMap;

pub struct PoolRow {
    pub device_id: String,
    pub group_id: String,
    pub event_id: String,
    pub observed: usize,
    pub pmfs: [Vec<f64>; 3],
}

#[derive(Clone, Copy, Default)]
struct Sum(f64, f64);

impl Sum {
    fn add(&mut self, value: f64) {
        let next = self.0 + value;
        self.1 += if self.0.abs() >= value.abs() {
            (self.0 - next) + value
        } else {
            (value - next) + self.0
        };
        self.0 = next;
    }

    fn value(self) -> f64 {
        self.0 + self.1
    }
}

fn valid_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 256 && id == id.trim() && !id.chars().any(char::is_control)
}

/// Returns `(G,b)` for `wᵀ G w - 2 bᵀ w`, up to a constant.
/// Each group has equal weight; within it each device has equal weight;
/// within a device each enrolled event has equal weight. All ordered bin
/// boundaries have equal weight (omitting the final, identically-one CDF).
/// Shrink is a fixed penalty coefficient toward uniform weights.
pub fn pool_rps_system(
    rows: &[PoolRow],
    bins: usize,
    shrink: f64,
) -> Result<([[f64; 3]; 3], [f64; 3]), String> {
    if !(2..=512).contains(&bins)
        || !(1..=20_000).contains(&rows.len())
        || rows.len().saturating_mul(bins) > 1_000_000
        || !(0.0..=1.0).contains(&shrink)
    {
        return Err("Invalid RPS pool dimensions or shrink strength".into());
    }

    let mut owner = BTreeMap::new();
    let mut groups = BTreeMap::<&str, BTreeMap<&str, BTreeMap<&str, &PoolRow>>>::new();
    for row in rows {
        let (g, d, e) = (row.group_id.as_str(), row.device_id.as_str(), row.event_id.as_str());
        if ![g, d, e].into_iter().all(valid_id)
            || row.observed >= bins
            || owner.insert(d, g).is_some_and(|prev| prev != g)
        {
            return Err("Invalid event identity, mixed device group, or observation".into());
        }
        for p in &row.pmfs {
            if p.len() != bins {
                return Err("Pool forecasts do not share the declared ordered support".into());
            }
            let mut total = Sum::default();
            for &prob in p {
                if !(0.0..=1.0).contains(&prob) {
                    return Err("Invalid pool probability".into());
                }
                total.add(prob);
            }
            if (total.value() - 1.0).abs() > 1e-10 {
                return Err("Pool probabilities must sum to one".into());
            }
        }
        if groups.entry(g).or_default().entry(d).or_default().insert(e, row).is_some() {
            return Err("Repeated device-event identity".into());
        }
    }

    let mut g = [[Sum::default(); 3]; 3];
    let mut b = [Sum::default(); 3];
    for devices in groups.values() {
        for events in devices.values() {
            let weight = 1.0
                / (groups.len() as f64 * devices.len() as f64
                    * events.len() as f64 * (bins - 1) as f64);
            for row in events.values() {
                let mut c = [Sum::default(); 3];
                for k in 0..bins - 1 {
                    for i in 0..3 {
                        c[i].add(row.pmfs[i][k]);
                    }
                    let f = c.map(|s| s.value().min(1.0));
                    for i in 0..3 {
                        if row.observed <= k {
                            b[i].add(weight * f[i]);
                        }
                        for j in i..3 {
                            g[i][j].add(weight * f[i] * f[j]);
                        }
                    }
                }
            }
        }
    }
    let mut gram = [[0.0; 3]; 3];
    let mut linear = [0.0; 3];
    for i in 0..3 {
        b[i].add(shrink / 3.0);
        linear[i] = b[i].value();
        for j in i..3 {
            if i == j {
                g[i][j].add(shrink);
            }
            let y = g[i][j].value();
            gram[i][j] = y;
            gram[j][i] = y;
        }
    }
    Ok((gram, linear))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(g: &str, d: &str, e: &str, y: usize) -> PoolRow {
        PoolRow {
            group_id: g.into(),
            device_id: d.into(),
            event_id: e.into(),
            observed: y,
            pmfs: [vec![1., 0., 0.], vec![0., 1., 0.], vec![0., 0., 1.]],
        }
    }

    #[test]
    fn three_impulses_and_shrink() {
        let (g, b) = pool_rps_system(&[row("g", "d", "e", 1)], 3, 0.75).unwrap();
        assert_eq!(g, [[1.75, 0.5, 0.0], [0.5, 1.25, 0.0], [0.0, 0.0, 0.75]]);
        assert_eq!(b, [0.75, 0.75, 0.25]);
    }

    #[test]
    fn exact_macro_weights_under_unequal_counts() {
        let mut rows = vec![
            row("a", "a1", "e1", 0),
            row("b", "b1", "e1", 1),
            row("b", "b2", "e1", 2),
            row("b", "b2", "e2", 2),
        ];
        let (g, b) = pool_rps_system(&rows, 3, 0.0).unwrap();
        assert_eq!(g, [[1.0, 0.5, 0.0], [0.5, 0.5, 0.0], [0.0, 0.0, 0.0]]);
        assert_eq!(b, [0.625, 0.375, 0.0]);
        rows.reverse();
        assert_eq!((g, b), pool_rps_system(&rows, 3, 0.0).unwrap());
    }

    #[test]
    fn reject_mixed_group_duplicate_event_or_bad_pmf() {
        let mut rows = vec![row("a", "d", "e", 0), row("b", "d", "e2", 0)];
        assert!(pool_rps_system(&rows, 3, 0.0).is_err());
        rows[1].group_id = "a".into();
        rows[1].event_id = "e".into();
        assert!(pool_rps_system(&rows, 3, 0.0).is_err());
        rows[1].event_id = "e2".into();
        rows[1].pmfs[1][2] = f64::NAN;
        assert!(pool_rps_system(&rows, 3, 0.0).is_err());
        rows[1].pmfs[1][2] = 1e-8;
        assert!(pool_rps_system(&rows, 3, 0.0).is_err());
        rows[1].pmfs[1][2] = 0.0;
        assert!(pool_rps_system(&rows, 3, f64::NAN).is_err());
        assert!(pool_rps_system(&rows, 3, 0.0).is_ok());
    }
}
