//! Joint held-pair and held-triple checks for a *frozen* fixed-trunk forecast.
//!
//! A box for the omitted pair times the projected triple support is generally
//! larger than the set of observations realizable by one passive forest.
//! Three singleton bands, two measured pair bands, and the calibrated trunk
//! are fixed before either held observation. A score intersects both new
//! bands with that same family. It does not choose a new trunk, update the
//! calibration bands, or imply that the fitted wiring is the real wiring.

use crate::iv_forest_rational::Rat;
use crate::iv_shared_lead_forest_fixed::{
    fixed_held_orientation, forecast_fixed_trunk, map_terminal, transform_orientation,
    ExactSupport, FixedForestForecast, ForestWitness,
};

/// An issued prediction. Calibration inputs and the held slot are immutable
/// for all subsequent scores. Pair/orientation order is AB, AC, BC.
#[derive(Clone, Debug)]
pub struct FixedForestJoint {
    singles_s: [[f64; 2]; 3],
    pairs_s: [Option<[f64; 2]>; 3],
    omitted: usize,
    trunk: Rat,
    forecast: FixedForestForecast,
}

/// All compatibility statements in this record concern its *same* orientation.
/// A pair-only and a triple-only hit need not share a witness.
#[derive(Clone, Debug, PartialEq)]
pub struct JointForestOrientation {
    pub calibration_compatible: bool,
    pub pair_compatible: bool,
    pub triple_compatible: bool,
    pub joint_witness: Option<ForestWitness>,
    /// Terminal omitted-pair conductance on the very same joint witness.
    /// Both bracket entries round one exact number outwards, not two choices.
    pub joint_pair_s: Option<[Option<f64>; 2]>,
}

/// Intersection of the measured closed rectangle with the frozen conditional
/// prediction. Joint feasibility requires a witness in at least one slot.
#[derive(Clone, Debug, PartialEq)]
pub struct JointForestScore {
    pub orientations: [JointForestOrientation; 3],
    /// True only if a zero-extra-segment forest can match both bands at once.
    pub star_joint_compatible: bool,
}

pub fn freeze_fixed_forest_joint(
    singles_s: [[f64; 2]; 3],
    pairs_s: [Option<[f64; 2]>; 3],
    trunk_ohm: f64,
) -> Result<FixedForestJoint, String> {
    if pairs_s.iter().filter(|p| p.is_none()).count() != 1 {
        return Err("joint forest forecast requires exactly one held pair".into());
    }
    let forecast = forecast_fixed_trunk(singles_s, pairs_s, trunk_ohm)?;
    let omitted = pairs_s.iter().position(Option::is_none).expect("unique held pair");
    Ok(FixedForestJoint {
        singles_s, pairs_s, omitted, trunk: Rat::from_f64(trunk_ohm), forecast,
    })
}

// Existential overlap with a closed observation; equality at an excluded
// endpoint alone does not suffice. Do not round the projected endpoints.
fn hits(down: &ExactSupport, r: &Rat, lo: &Rat, hi: &Rat) -> bool {
    let s = map_terminal(down, r, r);
    (*hi > s.lower || (*hi == s.lower && s.lower_attained))
        && s.upper.as_ref().map_or(true, |u| lo < u || (lo == u && s.upper_attained))
}

impl FixedForestJoint {
    pub fn omitted_pair_slot(&self) -> usize { self.omitted }
    pub fn forecast(&self) -> &FixedForestForecast { &self.forecast }

    /// Score two *held* closed bands; an incompatible calibration family is
    /// distinct from a held conflict (see calibration_compatible). Results
    /// are conditional on simultaneous hard limits and a qualified path.
    pub fn score(
        &self, held_pair_s: [f64; 2], held_triple_s: [f64; 2],
    ) -> Result<JointForestScore, String> {
        for [lo, hi] in [held_pair_s, held_triple_s] {
            if !lo.is_finite() || !hi.is_finite() || lo <= 0. || lo > hi {
                return Err("held pair and triple must be positive finite ordered bands".into());
            }
        }
        let mut filled = self.pairs_s;
        filled[self.omitted] = Some(held_pair_s);
        let r = &self.trunk;
        let (lo, hi) = (Rat::from_f64(held_triple_s[0]), Rat::from_f64(held_triple_s[1]));
        let range = |p, h, star| transform_orientation(&self.singles_s, p, h, r, r, star);
        let intersects = |s: &ExactSupport| hits(s, r, &lo, &hi);
        let orientations = std::array::from_fn(|h| {
            let calibration = self.forecast.orientations[h].is_some();
            let triple = calibration && range(&self.pairs_s, h, false).as_ref().map_or(false, intersects);
            let pair = calibration && range(&filled, h, false).is_some();
            let joint = if pair && triple {
                fixed_held_orientation(&self.singles_s, &filled, h, r, self.omitted, held_triple_s)
            } else { None };
            let (joint_witness, joint_pair_s) = match joint {
                Some((w, p)) => (Some(w), Some(p)),
                None => (None, None),
            };
            JointForestOrientation {
                calibration_compatible: calibration, pair_compatible: pair, triple_compatible: triple,
                joint_witness, joint_pair_s,
            }
        });
        // All stars are representable in any orientation when its extra
        // segment is zero; imposing the equality is not an orientation vote.
        let star_joint_compatible = self.forecast.star_compatible
            && range(&filled, 0, true).as_ref().map_or(false, intersects);
        Ok(JointForestScore { orientations, star_joint_compatible })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_shared_lead_tree::TREE_PAIR_ARMS;

    fn pt(x: f64) -> [f64; 2] { [x, x] }
    fn obs(x: f64) -> Option<[f64; 2]> { Some(pt(x)) }
    fn box_ratio(n: i64, d: i64) -> [f64; 2] {
        Rat::from_i64(n).div(&Rat::from_i64(d)).bracket().map(Option::unwrap)
    }
    fn possible(s: &JointForestScore) -> bool {
        s.orientations.iter().any(|o| o.joint_witness.is_some())
    }

    #[test]
    fn two_true_marginals_can_be_a_false_joint_without_mutating_issue() {
        let f = freeze_fixed_forest_joint([pt(1.); 3], [obs(2.), obs(2.), None], 0.).unwrap();
        let issued = f.forecast().clone();
        assert_eq!(f.omitted_pair_slot(), 2);
        let bad = f.score(pt(1.25), pt(2.75)).unwrap();
        let o = &bad.orientations[2];
        assert!(o.calibration_compatible && o.pair_compatible && o.triple_compatible);
        assert!(!possible(&bad) && !bad.star_joint_compatible);
        let good = f.score(pt(1.25), pt(2.25)).unwrap();
        let w = good.orientations[2].joint_witness.as_ref().unwrap();
        assert_eq!(w.singleton_downstream_s, [[Some(1.); 2]; 3]);
        assert_eq!(w.nested_downstream_s, [Some(1.25); 2]);
        assert_eq!(w.triple_terminal_s, [Some(2.25); 2]);
        assert_eq!(good.orientations[2].joint_pair_s, Some([Some(1.25); 2]));
        assert!(!good.star_joint_compatible);
        let star = f.score(pt(2.), pt(3.)).unwrap();
        assert!(star.star_joint_compatible && star.orientations.iter().all(|o| o.joint_witness.is_some()));
        assert_eq!(f.forecast(), &issued);
        assert_eq!(f.score(pt(1.25), pt(2.75)).unwrap(), bad);
    }

    #[test]
    fn strict_limit_and_one_point_contact_are_not_confused() {
        let f = freeze_fixed_forest_joint([pt(1.); 3], [obs(2.), obs(2.), None], 0.).unwrap();
        let strict = f.score(pt(1.), [2., 2.5]).unwrap();
        assert!(strict.orientations[2].triple_compatible);
        assert!(!strict.orientations[2].pair_compatible && !possible(&strict));
        let touch = f.score([1.25, 1.5], [2.5, 2.75]).unwrap();
        assert_eq!(touch.orientations[2].joint_pair_s, Some([Some(1.5); 2]));
        assert_eq!(touch.orientations[2].joint_witness.as_ref().unwrap().triple_terminal_s, [Some(2.5); 2]);
        let above = f64::from_bits(2.5_f64.to_bits() + 1);
        let miss = f.score([1.25, 1.5], [above, 2.75]).unwrap();
        assert!(miss.orientations[2].pair_compatible && miss.orientations[2].triple_compatible);
        assert!(!possible(&miss));
    }

    #[test]
    fn nonzero_trunk_projection_does_not_accept_a_display_neighbour() {
        // r=1/2 and singles=1 imply downstream singletons=2. The two
        // observed crosses equal 4/3, enclosed by adjacent input doubles.
        // Missing terminal pair 5/4 corresponds to downstream 10/3; all-on
        // same witness is exactly 16/11. Neither nearest double equals this.
        let c = box_ratio(4, 3);
        let f = freeze_fixed_forest_joint([pt(1.); 3], [Some(c), Some(c), None], 0.5).unwrap();
        let held = box_ratio(16, 11);
        assert_ne!(held[0], held[1]);
        let hit = f.score(pt(1.25), held).unwrap();
        assert_eq!(hit.orientations[2].joint_pair_s, Some([Some(1.25); 2]));
        assert_eq!(hit.orientations[2].joint_witness.as_ref().unwrap().triple_terminal_s, held.map(Some));
        for bound in held { assert!(!possible(&f.score(pt(1.25), pt(bound)).unwrap())); }
    }

    #[test]
    fn uncertain_singletons_and_different_cross_witnesses_stay_in_their_slots() {
        let f = freeze_fixed_forest_joint(
            [pt(1.), [1.5, 2.], [1.5, 2.]], [obs(2.5), obs(2.5), None], 0.,
        ).unwrap();
        let score = f.score(pt(3.5), pt(4.)).unwrap();
        assert!(!score.star_joint_compatible && score.orientations[2].joint_witness.is_none());
        for (h, xyz) in [(0, [1., 2., 1.5]), (1, [1., 1.5, 2.])] {
            let w = score.orientations[h].joint_witness.as_ref().unwrap();
            assert_eq!(w.singleton_downstream_s, xyz.map(|v| [Some(v); 2]));
            assert_eq!(w.nested_downstream_s, [Some(2.5); 2]);
            assert_eq!(score.orientations[h].joint_pair_s, Some([Some(3.5); 2]));
        }
    }

    #[test]
    fn exact_open_pair_curve_matches_independent_small_grid_for_all_missing_slots() {
        // With zero trunk and measured cross pairs at their maximal sums,
        // every non-star has the omitted pair nested. In terminal units the
        // complete joint set is p in (max(x,y),x+y] and z = p+c.
        for h in 0..3 {
            let [i, j] = TREE_PAIR_ARMS[h];
            let k = 3-i-j;
            for g in [[1., 1., 1.], [0.5, 1., 2.], [1.5, 2., 0.75]] {
                let mut pair = TREE_PAIR_ARMS.map(|[a, b]| obs(g[a]+g[b]));
                pair[h] = None;
                let f = freeze_fixed_forest_joint(g.map(pt), pair, 0.).unwrap();
                let floor: f64 = g[i].max(g[j]);
                let ceil = g[i]+g[j];
                let mid = (floor+ceil)/2.;
                for p in [floor, mid, ceil] {
                    for z in [g[k]+floor, g[k]+mid, g[k]+ceil] {
                        let r = f.score(pt(p), pt(z)).unwrap();
                        assert_eq!(possible(&r), p>floor && z==p+g[k]);
                        assert_eq!(r.star_joint_compatible, p==ceil && z==p+g[k]);
                    }
                }
            }
        }
    }

    #[test]
    fn pole_and_impossible_calibration_are_not_witnesses() {
        let f = freeze_fixed_forest_joint([[0.5, 1.]; 3], [Some([0.5, 1.]), None, Some([0.5, 1.])], 1.).unwrap();
        let q = f.score([0.5, 1.], pt(1.)).unwrap();
        assert!(q.orientations.iter().all(|o| o.calibration_compatible && o.pair_compatible && !o.triple_compatible));
        assert!(!possible(&q));
        let near = f.score([0.5, 1.], pt(0.875)).unwrap();
        assert!(possible(&near));
        let f = freeze_fixed_forest_joint([pt(1.); 3], [obs(0.5), obs(0.5), None], 0.).unwrap();
        let q = f.score([1., 3.], [1., 3.]).unwrap();
        assert!(q.orientations.iter().all(|o| !o.calibration_compatible && !o.triple_compatible && !o.pair_compatible));
        assert!(!q.star_joint_compatible && !possible(&q));
    }

    #[test]
    fn invalid_queries_and_held_bands_are_not_physical_rejections() {
        for p in [[None; 3], [None, obs(1.), None], [obs(1.); 3]] {
            assert!(freeze_fixed_forest_joint([pt(1.); 3], p, 0.).is_err());
        }
        let f = freeze_fixed_forest_joint([pt(1.); 3], [obs(2.), obs(2.), None], 0.).unwrap();
        for b in [[0., 1.], [1., f64::INFINITY], [f64::NAN, 2.], [2., 1.]] {
            assert!(f.score(b, pt(2.)).is_err() && f.score(pt(2.), b).is_err());
        }
    }
}
