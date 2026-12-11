//! Separately score each feasible mode, then minimize over the UNION.
use super::*;
use crate::iv_curve_plane::conditioned_mode::curve_distance::meter::{
    box_score_distance, SetScore,
};
use crate::iv_joint_forecast_calibration::decode_cf;
use std::collections::BTreeMap;
pub struct ModeScore {
    pub score: SetScore,
    pub original_weights_cf: Vec<(usize, Exact)>,
    pub lag_ticks_cf: Exact,
}
pub struct Score {
    pub modes: Vec<Option<ModeScore>>,
    pub best_mode: usize,
    pub distance_a_cf: Exact,
    pub compatible: bool,
}
fn value(x: &Exact) -> Result<Rat, &'static str> {
    let u = decode_cf(&x.1)?;
    Ok(if x.0 { Rat::from_i64(0).sub(&u) } else { u })
}
impl Fiber {
    /// The held trajectory is a point in amperes, not a measurement-error tube.
    /// Every nearest point reconstructs one clock and one complete source mixture.
    pub fn score_held(&self, held: &[Fraction]) -> Result<Score, &'static str> {
        if !(4..=64).contains(&held.len()) {
            return Err("unmatched complete signed knots");
        }
        let h = held.iter().copied().map(f).collect::<Result<Vec<_>, _>>()?;
        let (zero, one) = (Rat::from_i64(0), Rat::from_i64(1));
        let mut best: Option<(usize, Rat)> = None;
        let mut modes = Vec::new();
        for (i, m) in self.modes.iter().enumerate() {
            if m.generators.is_empty() {
                modes.push(None);
                continue;
            }
            if m.generators.iter().any(|g| g.currents.len() != h.len()) {
                return Err("held knot count does not match issue");
            }
            let curves = m
                .generators
                .iter()
                .map(|g| g.currents.clone())
                .collect::<Vec<_>>();
            // Existing exact primal/dual engine checks its L∞ distance against
            // the nearest mixture and, when positive, a separating normal.
            let (z, d) = box_score_distance(&curves, &h, &h)?;
            let mut orig: BTreeMap<usize, Rat> = BTreeMap::new();
            let mut lag = zero.clone();
            for (j, w) in &z.forecast_weights_cf {
                let w = value(w)?;
                let g = &m.generators[*j];
                let s = value(&g.second_weight_cf)?;
                let [a, b] = g.source_indices;
                for (k, t) in [(a, one.sub(&s).mul(&w)), (b, s.mul(&w))] {
                    let r = orig.entry(k).or_insert_with(|| zero.clone());
                    *r = r.add(&t);
                }
                lag = lag.add(&w.mul(&value(&g.lag_ticks_cf)?));
            }
            if orig.values().any(|r| r < &zero)
                || orig.values().fold(zero.clone(), |a, r| a.add(r)) != one
                || lag < value(&self.lag_band[0])?
                || lag > value(&self.lag_band[1])?
            {
                return Err("invalid attained original-clock witness");
            }
            let original_weights_cf = orig
                .into_iter()
                .filter(|(_, w)| w > &zero)
                .map(|(k, w)| (k, cf(&w)))
                .collect();
            if best.as_ref().map_or(true, |(_, x)| d < *x) {
                best = Some((i, d));
            }
            modes.push(Some(ModeScore {
                score: z,
                original_weights_cf,
                lag_ticks_cf: cf(&lag),
            }));
        }
        let (best_mode, d) = best.ok_or("no surviving clock mode")?;
        Ok(Score {
            modes,
            best_mode,
            distance_a_cf: cf(&d),
            compatible: d == zero,
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn point(lag: i64, c: i64) -> Source {
        Source {
            from_tick: [1, 1],
            to_tick: [1 + lag, 1],
            curve_a: vec![[c, 1]; 4],
        }
    }
    #[test]
    fn do_not_join_disconnected_coincident_time_modes() {
        let z = slice(&[vec![point(1, 0)], vec![point(1, 4)]], 4, [1, 1], [0, 1]).unwrap();
        let s = z.score_held(&[[2, 1]; 4]).unwrap();
        assert!(!s.compatible);
        assert_eq!(s.distance_a_cf, cf(&Rat::from_i64(2)));
        assert_eq!(s.best_mode, 0);
        assert!(s
            .modes
            .iter()
            .all(|v| v.as_ref().unwrap().score.separating_normal_cf.is_some()));
        let s = z.score_held(&[[4, 1]; 4]).unwrap();
        assert!(s.compatible);
        assert_eq!(s.best_mode, 1);
    }
    #[test]
    fn scored_clock_uses_same_original_weights_as_the_complete_curve() {
        let z = slice(&[vec![point(1, 0), point(3, 8)]], 4, [2, 1], [1, 2]).unwrap();
        let s = z.score_held(&[[5, 1]; 4]).unwrap();
        let m = s.modes[0].as_ref().unwrap();
        assert!(s.compatible);
        assert_eq!(
            m.original_weights_cf,
            vec![(0, cf(&f([3, 8]).unwrap())), (1, cf(&f([5, 8]).unwrap()))]
        );
        assert_eq!(m.lag_ticks_cf, cf(&f([9, 4]).unwrap()));
    }
}
