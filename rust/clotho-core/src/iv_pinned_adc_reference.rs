//! One actual programmable comparator, with a single affine calibration
//! reference in the probe, threshold, and (optionally) target report.
//!
//! At fixed k the half-space for code 0/1 is x <=/>= c+(s-g)k-e_lo/hi.
//! Its reachable calibration interval has at most one new boundary. On that
//! interval the latent target extrema are a constant and a clipped affine
//! function. Adding u*k preserves piecewise affinity, so evaluate the two
//! calibration endpoints, the reach boundary, and the target clip kink.
//! All worlds used to bound a code are constructed in original coordinates.
use crate::iv_forecast_adc_threshold::{AdcExact, AdcRange};
use crate::iv_forest_rational::Rat;
use crate::iv_pinned_forecast_adc::plan_with_bridge;
use crate::iv_square_joint_exact_triplet::cf;
use std::cmp::Ordering;

pub const MAX_REFERENCE_MENU: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReferenceComparator {
    pub nominal: f64,
    pub sensitivity: f64,
}

/// One original world: [probe, latent target, signed probe error, calibration,
/// raw probe, physical comparator level, reported future target].
pub type ReferenceWorld = [AdcExact; 7];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReferenceSection {
    pub calibration_range_cf: AdcRange,
    pub reported_target_range_cf: AdcRange,
    /// Witness for the lower reported target, then for the upper.
    pub extrema_cf: [ReferenceWorld; 2],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReferenceCandidate {
    /// Lower code (Y <= cut), then upper (Y >= cut). Both permit ties;
    /// None denotes an unreachable symbol, not a missing report.
    pub shared_sections: [Option<ReferenceSection>; 2],
    pub shared_worst_width_cf: AdcExact,
    /// Same physical comparator and one returned bit, but a separate copy
    /// of the calibration interval for the probe, comparator and target.
    pub relaxed_target_ranges_cf: [Option<AdcRange>; 2],
    pub relaxed_worst_width_cf: AdcExact,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReferenceMenuPlan {
    pub status: &'static str,
    pub cold_reported_target_cf: Option<AdcRange>,
    pub candidates: Vec<ReferenceCandidate>,
    pub shared_choice: Option<usize>,
    pub relaxed_choice: Option<usize>,
    /// Both deadline widths are assessed under the declared shared model.
    pub shared_choice_deadline_width_cf: Option<AdcExact>,
    pub relaxed_choice_deadline_width_cf: Option<AdcExact>,
    pub strict_conditional_gain: Option<bool>,
    pub strict_deadline_gain: Option<bool>,
}

impl ReferenceMenuPlan {
    fn hold(status: &'static str) -> Self {
        Self {
            status,
            cold_reported_target_cf: None,
            candidates: vec![],
            shared_choice: None,
            relaxed_choice: None,
            shared_choice_deadline_width_cf: None,
            relaxed_choice_deadline_width_cf: None,
            strict_conditional_gain: None,
            strict_deadline_gain: None,
        }
    }
}

fn range(a: &Rat, b: &Rat) -> AdcRange {
    [cf(a), cf(b)]
}

struct Geometry<'a> {
    // Projected latent probe and target ranges, and Lipschitz gap.
    p: &'a Rat,
    q: &'a Rat,
    l: &'a Rat,
    r: &'a Rat,
    h: &'a Rat,
    error: [Rat; 2],
    calibration: [Rat; 2],
    g: Rat,
    u: Rat,
}
impl Geometry<'_> {
    /// Latent extrema at a given effective cut after the proper signed error.
    fn latent(&self, upper: bool, cut: &Rat) -> Option<[Rat; 2]> {
        if upper {
            if cut > self.q {
                return None;
            }
            Some([self.l.clone().max(cut.sub(self.h)), self.r.clone()])
        } else {
            if cut < self.p {
                return None;
            }
            Some([self.l.clone(), self.r.clone().min(cut.add(self.h))])
        }
    }
    fn section(&self, upper: bool, c: &Rat, s: &Rat) -> (Option<ReferenceSection>, Rat) {
        let e = &self.error[usize::from(upper)];
        let slope = s.sub(&self.g);
        let intercept = c.sub(e);
        let mut ks = self.calibration.to_vec();
        if slope.sign() != Ordering::Equal {
            let (reach, kink) = if upper {
                (self.q, self.l.add(self.h))
            } else {
                (self.p, self.r.sub(self.h))
            };
            for z in [reach, &kink] {
                let k = z.sub(&intercept).div(&slope);
                if self.calibration[0] <= k && k <= self.calibration[1] {
                    ks.push(k);
                }
            }
        }
        ks.sort_unstable();
        ks.dedup();

        struct World {
            target: Rat, // reported, not latent
            coords: [Rat; 7],
        }
        let mut low: Option<World> = None;
        let mut high: Option<World> = None;
        let mut k_first = None;
        let mut k_last = None;
        for k in ks {
            let cut = intercept.add(&slope.mul(&k));
            let Some([a,b]) = self.latent(upper, &cut) else { continue; };
            if k_first.is_none() {
                k_first = Some(k.clone());
            }
            k_last = Some(k.clone());
            let world = |t: Rat| {
                let mut x = self.p.clone().max(t.sub(self.h));
                if upper {
                    x = x.max(cut.clone());
                }
                let raw = x.add(e).add(&self.g.mul(&k));
                let physical_cut = c.add(&s.mul(&k));
                let shifted = t.add(&self.u.mul(&k));
                World {
                    target: shifted.clone(),
                    coords: [x, t, e.clone(), k.clone(), raw, physical_cut, shifted],
                }
            };
            let a = world(a);
            let b = world(b);
            if low.as_ref().map_or(true, |v| a.target < v.target) {
                low = Some(a);
            }
            if high.as_ref().map_or(true, |v| b.target > v.target) {
                high = Some(b);
            }
        }
        match (low, high, k_first, k_last) {
            (Some(a), Some(b), Some(lo), Some(hi)) => (
                Some(ReferenceSection {
                    calibration_range_cf: range(&lo, &hi),
                    reported_target_range_cf: range(&a.target, &b.target),
                    extrema_cf: [a.coords.map(|z| cf(&z)), b.coords.map(|z| cf(&z))],
                }),
                b.target.sub(&a.target),
            ),
            _ => (None, Rat::from_i64(0)),
        }
    }
    fn scaled_calibration(&self, s: &Rat) -> [Rat; 2] {
        let [a, b] = [self.calibration[0].mul(s), self.calibration[1].mul(s)];
        if a > b {
            [b, a]
        } else {
            [a, b]
        }
    }
    fn relaxed(&self, upper: bool, c: &Rat, s: &Rat) -> (Option<AdcRange>, Rat) {
        let [y_low, y_high] = self.scaled_calibration(&self.g);
        let [cut_low, cut_high] = self.scaled_calibration(s);
        let [t_low, t_high] = self.scaled_calibration(&self.u);
        let bound = if upper {
            c.add(&cut_low).sub(&y_high).sub(&self.error[1])
        } else {
            c.add(&cut_high).sub(&y_low).sub(&self.error[0])
        };
        let Some([a,b]) = self.latent(upper, &bound) else {
            return (None, Rat::from_i64(0));
        };
        let a = a.add(&t_low);
        let b = b.add(&t_high);
        (Some(range(&a, &b)), b.sub(&a))
    }
}

/// Select one comparator from a finite, independently qualified menu. The
/// first index breaks exact ties. This is a design, not a receipt, fit or
/// device measurement. If a bit can arrive after the deadline, the cold
/// reported-target range is still possible for either choice.
#[allow(clippy::too_many_arguments)]
pub fn plan_pinned_adc_reference(
    times: [f64; 4],
    pins: [f64; 2],
    rate: f64,
    error: [f64; 2],
    design_time: f64,
    issue_time: f64,
    qualified: bool,
    reference_menu_qualified: bool,
    guaranteed_timely: bool,
    calibration: [f64; 2],
    probe_sensitivity: f64,
    target_sensitivity: f64,
    menu: &[ReferenceComparator],
) -> Result<ReferenceMenuPlan, String> {
    if menu.len() > MAX_REFERENCE_MENU {
        return Err("Reference menu exceeds 128 exact one-bit settings".into());
    }
    let (base, bridge) = plan_with_bridge(
        times,
        pins,
        rate,
        error,
        1,
        design_time,
        issue_time,
        qualified && reference_menu_qualified,
        guaranteed_timely,
    )?;
    let Some((bridge, _)) = bridge else { return Ok(ReferenceMenuPlan::hold(base.status)); };
    if !calibration.iter().all(|k| k.is_finite())
        || calibration[0] > calibration[1]
        || !probe_sensitivity.is_finite()
        || !target_sensitivity.is_finite()
        || menu.iter().enumerate().any(|(j, m)| {
            !m.nominal.is_finite() || !m.sensitivity.is_finite() || menu[..j].contains(m)
        })
    {
        return Err("Need finite ordered calibration, exact sensitivities, and distinct finite comparator settings".into());
    }
    if menu.is_empty() {
        return Ok(ReferenceMenuPlan::hold("HOLD_NO_PROGRAMMABLE_COMPARATOR"));
    }
    let [p, q, l, r, h] = bridge.latent_geometry();
    let geo = Geometry {
        p,
        q,
        l,
        r,
        h,
        error: error.map(Rat::from_f64),
        calibration: calibration.map(Rat::from_f64),
        g: Rat::from_f64(probe_sensitivity),
        u: Rat::from_f64(target_sensitivity),
    };
    let [kl, kr] = geo.scaled_calibration(&geo.u);
    let cold_l = geo.l.add(&kl);
    let cold_r = geo.r.add(&kr);
    let cold = cold_r.sub(&cold_l);
    let mut candidates = Vec::with_capacity(menu.len());
    let mut widths = Vec::with_capacity(menu.len());
    for m in menu {
        let (c, s) = (Rat::from_f64(m.nominal), Rat::from_f64(m.sensitivity));
        let (a, aw) = geo.section(false, &c, &s);
        let (b, bw) = geo.section(true, &c, &s);
        let (a_relaxed, arw) = geo.relaxed(false, &c, &s);
        let (b_relaxed, brw) = geo.relaxed(true, &c, &s);
        let (w, v) = (aw.max(bw), arw.max(brw));
        debug_assert!(w <= v && v <= cold);
        candidates.push(ReferenceCandidate {
            shared_sections: [a, b],
            shared_worst_width_cf: cf(&w),
            relaxed_target_ranges_cf: [a_relaxed, b_relaxed],
            relaxed_worst_width_cf: cf(&v),
        });
        widths.push([w, v]);
    }
    let choose = |j: usize| {
        (0..widths.len())
            .min_by(|&x, &y| widths[x][j].cmp(&widths[y][j]).then(x.cmp(&y)))
            .unwrap()
    };
    let shared = choose(0);
    let relaxed = choose(1);
    let deadline = |j: usize| {
        Some(cf(if guaranteed_timely {
            &widths[j][0]
        } else {
            &cold
        }))
    };
    let gain = widths[shared][0] < widths[relaxed][0];
    Ok(ReferenceMenuPlan {
        status: "QUALIFIED_SHARED_COMPARATOR_PLAN",
        cold_reported_target_cf: Some(range(&cold_l, &cold_r)),
        candidates,
        shared_choice: Some(shared),
        relaxed_choice: Some(relaxed),
        shared_choice_deadline_width_cf: deadline(shared),
        relaxed_choice_deadline_width_cf: deadline(relaxed),
        strict_conditional_gain: Some(gain),
        strict_deadline_gain: Some(guaranteed_timely && gain),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn q(n: i64, d: i64) -> AdcExact {
        cf(&Rat::from_i64(n).div(&Rat::from_i64(d)))
    }
    fn plan(g: f64, u: f64, timely: bool, menu: &[(f64, f64)]) -> ReferenceMenuPlan {
        let m: Vec<_> = menu
            .iter()
            .map(|&(nominal, sensitivity)| ReferenceComparator {
                nominal,
                sensitivity,
            })
            .collect();
        plan_pinned_adc_reference(
            [0., 3., 4., 7.],
            [0., 0.],
            1.,
            [0., 0.],
            1.,
            3.5,
            true,
            true,
            timely,
            [-1., 1.],
            g,
            u,
            &m,
        )
        .unwrap()
    }
    #[test]
    fn matched_reference_vs_wired_opposite_polarity() {
        let p = plan(1., 0., true, &[(0., 1.), (0., -1.), (0., 0.)]);
        assert_eq!(p.candidates[0].shared_worst_width_cf, q(4, 1));
        assert_eq!(p.candidates[0].relaxed_worst_width_cf, q(6, 1));
        assert_eq!(p.candidates[1].shared_worst_width_cf, q(6, 1));
        assert_eq!(p.candidates[2].shared_worst_width_cf, q(5, 1));
        assert_eq!((p.shared_choice, p.relaxed_choice), (Some(0), Some(2)));
        assert_eq!(p.strict_conditional_gain, Some(true));
    }
    #[test]
    fn raw_target_plane_reverses_design_and_late_uses_shifted_cold_prior() {
        let menu = &[(0., -1.), (-0.5, 0.)];
        let p = plan(1., 2., true, menu);
        assert_eq!((p.shared_choice, p.relaxed_choice), (Some(0), Some(1)));
        assert_eq!(p.candidates[0].relaxed_worst_width_cf, q(10, 1));
        assert_eq!(p.candidates[1].relaxed_worst_width_cf, q(19, 2));
        assert_eq!(p.shared_choice_deadline_width_cf, Some(q(6, 1)));
        assert_eq!(p.relaxed_choice_deadline_width_cf, Some(q(15, 2)));
        let p = plan(1., 2., false, menu);
        assert_eq!(p.cold_reported_target_cf, Some([q(-5, 1), q(5, 1)]));
        assert_eq!(p.shared_choice_deadline_width_cf, Some(q(10, 1)));
        assert_eq!(p.relaxed_choice_deadline_width_cf, Some(q(10, 1)));
        assert_eq!(p.strict_conditional_gain, Some(true));
        assert_eq!(p.strict_deadline_gain, Some(false));
    }
    #[test]
    fn common_world_can_require_exact_nondyadic_clip_kink() {
        let p = plan(1., 1., true, &[(0., -2.)]);
        let lower = p.candidates[0].shared_sections[0].as_ref().unwrap();
        assert_eq!(lower.reported_target_range_cf, [q(-4, 1), q(7, 3)]);
        assert_eq!(
            lower.extrema_cf[1],
            [
                q(2, 1),
                q(3, 1),
                q(0, 1),
                q(-2, 3),
                q(4, 3),
                q(4, 3),
                q(7, 3)
            ]
        );
    }
    #[test]
    fn closed_symbol_tie_single_calibration_and_unreachable_tail() {
        let p = plan(0., 1., true, &[(4., 1.), (5., 1.)]);
        let upper = p.candidates[0].shared_sections[1].as_ref().unwrap();
        assert_eq!(upper.calibration_range_cf, [q(-1, 1), q(-1, 1)]);
        assert_eq!(upper.reported_target_range_cf, [q(1, 1), q(2, 1)]);
        assert!(p.candidates[1].shared_sections[1].is_none());
        assert_eq!(p.shared_choice, Some(0)); // same worst width, first physical index
    }
    #[test]
    fn ranked_if_zero_rate_only_the_true_shared_reference_can_be_learned_from_bit() {
        let p = plan_pinned_adc_reference(
            [0., 3., 4., 7.],
            [0., 0.],
            0.,
            [0., 0.],
            0.,
            3.5,
            true,
            true,
            true,
            [-1., 1.],
            1.,
            2.,
            &[ReferenceComparator {
                nominal: 0.,
                sensitivity: 0.,
            }],
        )
        .unwrap();
        assert_eq!(p.cold_reported_target_cf, Some([q(-2, 1), q(2, 1)]));
        assert_eq!(p.candidates[0].shared_worst_width_cf, q(2, 1));
        assert_eq!(p.candidates[0].relaxed_worst_width_cf, q(4, 1));
        assert_ne!(
            p.candidates[0].shared_sections[0],
            p.candidates[0].shared_sections[1]
        );
    }
    #[test]
    fn hold_or_refuse_ambiguous_physical_menu() {
        let f = |yes, menu: &[ReferenceComparator]| {
            plan_pinned_adc_reference(
                [0., 3., 4., 7.],
                [0., 0.],
                1.,
                [0., 0.],
                0.,
                3.5,
                true,
                yes,
                true,
                [-1., 1.],
                1.,
                0.,
                menu,
            )
        };
        let a = ReferenceComparator {
            nominal: 0.,
            sensitivity: 0.,
        };
        assert!(f(true, &[a, a]).is_err());
        assert_eq!(
            f(true, &[]).unwrap().status,
            "HOLD_NO_PROGRAMMABLE_COMPARATOR"
        );
        assert_eq!(f(false, &[a]).unwrap(), f(false, &[]).unwrap());
        assert!(f(false, &[a]).unwrap().cold_reported_target_cf.is_none());
    }
}
