//! Conditional latent-point forecast from two reported point values of one
//! undisturbed C² trace. The joint signed-error set is exactly a rectangle;
//! differential and error bounds must already be independently qualified.
//! No target reading, training data, device assumption or probabilistic model.
use crate::{
    iv_forest_rational::Rat, iv_short_clock_moments::Exact, iv_square_joint_exact_triplet::cf,
    iv_two_point_curvature::TwoPointClock, iv_two_point_rate_curvature::upper_displacement,
};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RateBoxForecast {
    pub status: &'static str,
    pub support_cf: Option<[Exact; 2]>,
    pub endpoints_attained: Option<[bool; 2]>,
    pub width_cf: Option<Exact>,
    /// Lower, then upper optimizing latent pairs [earlier,recent].
    /// The pairs are individually feasible pasts, not observed signals or
    /// certificates of extremal C² extensions when the endpoint is open.
    pub optimizing_prefixes_cf: Option<[[Exact; 2]; 2]>,
    pub rate_only_hull_cf: Option<[Exact; 2]>,
    pub curvature_only_hull_cf: Option<[Exact; 2]>,
    pub separate_intersection_hull_cf: Option<[Exact; 2]>,
    pub separate_intersection_width_cf: Option<Exact>,
    pub strict_hull_gain: Option<bool>,
    /// Intersect the two relaxed controls *given one common past* and then
    /// project, to guard against an artificial comparison to unmatched boxes.
    pub common_prefix_intersection_hull_cf: Option<[Exact; 2]>,
    pub common_prefix_intersection_width_cf: Option<Exact>,
    pub strict_common_prefix_gain: Option<bool>,
    /// True also when numerical boundaries agree but an endpoint is excluded.
    pub strict_common_prefix_set_gain: Option<bool>,
}

fn hold(status: &'static str) -> RateBoxForecast {
    RateBoxForecast {
        status,
        ..Default::default()
    }
}
fn encode(x: &[Rat; 2]) -> [Exact; 2] {
    [cf(&x[0]), cf(&x[1])]
}
fn signed_box(report: f64, e: [f64; 2]) -> [Rat; 2] {
    let y = Rat::from_f64(report);
    [y.sub(&Rat::from_f64(e[1])), y.sub(&Rat::from_f64(e[0]))]
}

/// Return the lower and upper maximizing faces [earlier,recent], after clipping
/// the rectangle by |recent-earlier| <= Lh. The fixed-prefix upper displacement
/// U(D) is nondecreasing in D. At fixed recent x this makes the least feasible
/// past optimal, and D_max(x)=min(Lh,x-a0) is itself nondecreasing in x.
/// Hence the largest feasible x strictly wins over all smaller x. Lower
/// extrema follow by reflection. Empty intersections really are impossible:
/// every pair in this clipped polygon admits the affine path of its secant.
fn faces(early: &[Rat; 2], recent: &[Rat; 2], past_cap: &Rat) -> Option<[[Rat; 2]; 2]> {
    let lo = recent[0].clone().max(early[0].sub(past_cap));
    let hi = recent[1].clone().min(early[1].add(past_cap));
    if lo > hi {
        return None;
    }
    Some([
        [early[1].clone().min(lo.add(past_cap)), lo],
        [early[0].clone().max(hi.sub(past_cap)), hi],
    ])
}

/// For a lower face use y - U(-D); the upper face uses y + U(D).
/// Positive h,tau, nonnegative L,M and finite binary64 input values are exact.
/// Requires the full joint error rectangle; shared offsets, correlated strips,
/// ADC apertures and physical unit conversion are not silently substituted.
pub fn forecast_two_point_rate_box(
    clock: &TwoPointClock,
    rate_cap: Option<f64>,
    curvature_cap: Option<f64>,
    readings: [Option<f64>; 2],
    signed_errors: [Option<[f64; 2]>; 2],
) -> Result<RateBoxForecast, String> {
    if let Some(reason) = clock.hold_reason()? {
        return Ok(hold(reason));
    }
    let (Some(l), Some(m)) = (rate_cap, curvature_cap) else {
        return Ok(hold("missing_hard_bounds"));
    };
    if !l.is_finite() || !m.is_finite() || l < 0. || m < 0. {
        return Err("Require finite nonnegative rate and curvature caps".into());
    }
    let [Some(e0), Some(e1)] = signed_errors else { return Ok(hold("missing_point_error")); };
    if [e0, e1]
        .iter()
        .any(|e| !e[0].is_finite() || !e[1].is_finite() || e[0] > e[1])
    {
        return Err(
            "Require two finite ordered signed-error intervals (report minus latent)".into(),
        );
    }
    let [Some(y0), Some(y1)] = readings else { return Ok(hold("missing_point_reading")); };
    if !y0.is_finite() || !y1.is_finite() {
        return Err("Visible point reports must be finite".into());
    }
    let r = Rat::from_f64;
    let [t0, t1] = clock.event_at_s.map(r);
    let h = t1.sub(&t0);
    let tau = r(clock.target_at_s).sub(&t1);
    let (l, m) = (r(l), r(m));
    let (early, recent) = (signed_box(y0, e0), signed_box(y1, e1));
    let Some([low, high]) = faces(&early, &recent, &l.mul(&h)) else {
        return Ok(hold("incompatible_point_boxes"));
    };
    let dl = low[0].sub(&low[1]); // reflected direction
    let du = high[1].sub(&high[0]);
    let (Some((lower, lc)), Some((upper, uc))) = (
        upper_displacement(&h,&tau,&dl,&l,&m),
        upper_displacement(&h,&tau,&du,&l,&m),
    ) else { return Ok(hold("nonrational_exact_endpoint")); };
    let support = [low[1].sub(&lower), high[1].add(&upper)];
    let width = support[1].sub(&support[0]);

    let speed = l.mul(&tau);
    let k = m.mul(&tau).mul(&h.add(&tau)).div(&Rat::from_i64(2));
    let s = tau.div(&h);
    let rate_only = [low[1].sub(&speed), high[1].add(&speed)];
    let curvature_only = [
        recent[0].add(&s.mul(&recent[0].sub(&early[1]))).sub(&k),
        recent[1].add(&s.mul(&recent[1].sub(&early[0]))).add(&k),
    ];
    let separate = [
        rate_only[0].clone().max(curvature_only[0].clone()),
        rate_only[1].clone().min(curvature_only[1].clone()),
    ];
    // Also compute the conditional control on the same two feasible faces.
    // Its min(L*tau,s*D+k) is nondecreasing by the same face argument.
    let matched = [
        low[1].sub(&speed.clone().min(s.mul(&dl).add(&k))),
        high[1].add(&speed.min(s.mul(&du).add(&k))),
    ];
    debug_assert_eq!(matched, separate);
    debug_assert!(matched[0] <= support[0] && support[1] <= matched[1]);
    let separate_width = separate[1].sub(&separate[0]);
    let matched_width = matched[1].sub(&matched[0]);
    Ok(RateBoxForecast {
        status: "issued",
        support_cf: Some(encode(&support)),
        endpoints_attained: Some([lc, uc]),
        width_cf: Some(cf(&width)),
        optimizing_prefixes_cf: Some([encode(&low), encode(&high)]),
        rate_only_hull_cf: Some(encode(&rate_only)),
        curvature_only_hull_cf: Some(encode(&curvature_only)),
        separate_intersection_hull_cf: Some(encode(&separate)),
        separate_intersection_width_cf: Some(cf(&separate_width)),
        strict_hull_gain: Some(width < separate_width),
        common_prefix_intersection_hull_cf: Some(encode(&matched)),
        common_prefix_intersection_width_cf: Some(cf(&matched_width)),
        strict_common_prefix_gain: Some(width < matched_width),
        strict_common_prefix_set_gain: Some(width < matched_width || !lc || !uc),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_two_point_rate_curvature::forecast_two_point_rate_curvature;

    fn clk(h: f64, tau: f64) -> TwoPointClock {
        TwoPointClock {
            event_at_s: [-h, 0.],
            available_at_s: [Some(-h), Some(0.)],
            issue_at_s: 0.,
            target_at_s: tau,
            bounds_available_at_s: Some(-4.),
            qualified_clock: true,
            ordered_ties: true,
            independent_bounds_qualified: true,
        }
    }
    fn q(n: i64, d: i64) -> Exact {
        cf(&Rat::from_i64(n).div(&Rat::from_i64(d)))
    }
    fn pair(l: (i64, i64), h: (i64, i64)) -> [Exact; 2] {
        [q(l.0, l.1), q(h.0, h.1)]
    }
    fn go(l: f64, m: f64, lo: [f64; 2], hi: [f64; 2]) -> RateBoxForecast {
        // Reports 0 at both events. Input here is an explicitly chosen pair of latent boxes.
        forecast_two_point_rate_box(
            &clk(1., 1.),
            Some(l),
            Some(m),
            [Some(0.); 2],
            [Some([-hi[0], -lo[0]]), Some([-hi[1], -lo[1]])],
        )
        .unwrap()
    }

    #[test]
    fn noisy_joint_path_is_tighter_than_both_matched_controls_not_exact_seed() {
        let r = go(1., 1., [-0.125; 2], [0.125; 2]);
        assert_eq!(r.status, "issued");
        assert_eq!(r.support_cf, Some(pair((-35, 32), (35, 32))));
        assert_eq!(r.endpoints_attained, Some([false; 2]));
        assert_eq!(r.width_cf, Some(q(35, 16)));
        assert_eq!(
            r.optimizing_prefixes_cf,
            Some([pair((1, 8), (-1, 8)), pair((-1, 8), (1, 8))])
        );
        assert_eq!(r.rate_only_hull_cf, Some(pair((-9, 8), (9, 8))));
        assert_eq!(r.curvature_only_hull_cf, Some(pair((-11, 8), (11, 8))));
        assert_eq!(r.separate_intersection_hull_cf, Some(pair((-9, 8), (9, 8))));
        assert_eq!(
            r.separate_intersection_hull_cf,
            r.common_prefix_intersection_hull_cf
        );
        assert_eq!(r.strict_common_prefix_gain, Some(true));
        assert_eq!(r.strict_common_prefix_set_gain, Some(true));
    }

    #[test]
    fn equal_width_open_control_and_one_ulp_of_real_slack() {
        let p = go(1., 1., [-0.25; 2], [0.25; 2]);
        assert_eq!(p.support_cf, Some(pair((-5, 4), (5, 4))));
        assert_eq!(p.support_cf, p.common_prefix_intersection_hull_cf);
        assert_eq!(p.strict_common_prefix_gain, Some(false));
        assert_eq!(p.strict_common_prefix_set_gain, Some(true));
        assert_eq!(p.endpoints_attained, Some([false; 2]));
        let above = f64::from_bits(0.25f64.to_bits() + 1);
        let plus = go(1., 1., [-above; 2], [above; 2]);
        assert_eq!(plus.endpoints_attained, Some([true; 2]));
        assert_eq!(plus.strict_common_prefix_set_gain, Some(false));
        let below = f64::from_bits(0.25f64.to_bits() - 1);
        let minus = go(1., 1., [-below; 2], [below; 2]);
        assert_eq!(minus.endpoints_attained, Some([false; 2]));
        assert_eq!(minus.strict_common_prefix_gain, Some(true));
    }

    #[test]
    fn signed_asymmetric_errors_clip_the_impossible_corner_not_the_real_recent_face() {
        // r=(0,1.5) gives latent early [0,1/2], recent [1/2,2].
        let p = forecast_two_point_rate_box(
            &clk(1., 1.),
            Some(1.),
            Some(1.),
            [Some(0.), Some(1.5)],
            [Some([-0.5, 0.]), Some([-0.5, 1.])],
        )
        .unwrap();
        assert_eq!(
            p.optimizing_prefixes_cf,
            Some([pair((1, 2), (1, 2)), pair((1, 2), (3, 2))])
        );
        assert_eq!(p.support_cf, Some(pair((-3, 8), (5, 2))));
        assert_eq!(p.endpoints_attained, Some([false, true]));
        assert_eq!(p.rate_only_hull_cf, Some(pair((-1, 2), (5, 2))));
        assert_eq!(p.curvature_only_hull_cf, Some(pair((-1, 2), (5, 1))));
        assert_eq!(
            p.common_prefix_intersection_hull_cf,
            Some(pair((-1, 2), (5, 2)))
        );
        let refl = go(1., 1., [-0.5, -2.], [0., -0.5]);
        assert_eq!(refl.support_cf, Some(pair((-5, 2), (3, 8))));
        assert_eq!(refl.endpoints_attained, Some([true, false]));
    }

    #[test]
    fn affine_constant_and_rectangle_contact_have_correct_topology() {
        let aff = go(1., 0., [0., 0.5], [0.5, 2.]);
        assert_eq!(aff.support_cf, Some(pair((1, 2), (5, 2))));
        assert_eq!(aff.endpoints_attained, Some([true; 2]));
        let c = go(0., 8., [-1., 0.], [1., 2.]);
        assert_eq!(c.support_cf, Some(pair((0, 1), (1, 1))));
        assert_eq!(c.endpoints_attained, Some([true; 2]));
        assert_eq!(c.strict_common_prefix_set_gain, Some(false));
        let contact = go(1., 1., [-1., 1.], [0., 2.]);
        assert_eq!(
            contact.optimizing_prefixes_cf,
            Some([pair((0, 1), (1, 1)), pair((0, 1), (1, 1))])
        );
        assert_eq!(contact.support_cf, Some(pair((3, 2), (2, 1))));
        assert_eq!(contact.endpoints_attained, Some([false, true]));
        let above = f64::from_bits(1.0f64.to_bits() + 1);
        assert_eq!(
            go(1., 1., [-1., above], [0., 2.]),
            hold("incompatible_point_boxes")
        );
    }

    #[test]
    fn degenerately_corrected_reports_match_the_fixed_point_solver_including_holds() {
        for h in [1., 3.] {
            for d in [-2.5, -2., -1., -0.5, 0., 0.5, 1., 2., 2.5] {
                for tau in [0.25, 1.] {
                    let clock = clk(h, tau);
                    let fixed = forecast_two_point_rate_curvature(
                        &clock,
                        Some(1.),
                        Some(1.),
                        [Some(1. - d), Some(1.)],
                    )
                    .unwrap();
                    let p = forecast_two_point_rate_box(
                        &clock,
                        Some(1.),
                        Some(1.),
                        [Some(1.25 - d), Some(0.75)],
                        [Some([0.25; 2]), Some([-0.25; 2])],
                    )
                    .unwrap();
                    assert_eq!(p.support_cf, fixed.support_cf);
                    assert_eq!(p.endpoints_attained, fixed.endpoints_attained);
                    assert_eq!(
                        p.separate_intersection_hull_cf,
                        fixed.separate_intersection_hull_cf
                    );
                    assert_eq!(
                        p.status,
                        if fixed.status == "incompatible_exact_points" {
                            "incompatible_point_boxes"
                        } else {
                            fixed.status
                        }
                    );
                }
            }
        }
        let r = forecast_two_point_rate_box(
            &clk(3., 0.5),
            Some(1.),
            Some(1.),
            [Some(2.), Some(0.)],
            [Some([0.; 2]); 2],
        )
        .unwrap();
        assert_eq!(r, hold("nonrational_exact_endpoint"));
        // Interior latent candidates can have irrational endpoints; do not
        // veto the rational extrema of the whole box because of that.
        let wide = go(1., 1., [-1., 0.], [1., 0.]);
        assert_eq!(wide.support_cf, Some(pair((-1, 1), (1, 1))));
        assert_eq!(wide.endpoints_attained, Some([true; 2]));
    }

    #[test]
    fn exact_report_minus_error_handles_unrepresentable_latent_and_qualifies_first() {
        let huge = f64::MAX;
        let expected = Rat::from_f64(huge).add(&Rat::from_f64(huge));
        let p = forecast_two_point_rate_box(
            &clk(1., 1.),
            Some(0.),
            Some(0.),
            [Some(huge); 2],
            [Some([-huge; 2]); 2],
        )
        .unwrap();
        assert_eq!(p.support_cf, Some([cf(&expected), cf(&expected)]));
        assert_eq!(p.endpoints_attained, Some([true; 2]));
        let mut clock = clk(1., 1.);
        clock.available_at_s[0] = None;
        let p = forecast_two_point_rate_box(
            &clock,
            Some(-1.),
            Some(f64::NAN),
            [Some(f64::NAN); 2],
            [Some([f64::INFINITY, -1.]); 2],
        )
        .unwrap();
        assert_eq!(p, hold("point_not_available_at_issue"));
        clock.available_at_s[0] = Some(-1.);
        assert!(forecast_two_point_rate_box(
            &clock,
            Some(1.),
            Some(1.),
            [Some(0.); 2],
            [Some([2., 1.]); 2]
        )
        .is_err());
        assert_eq!(
            forecast_two_point_rate_box(
                &clock,
                Some(1.),
                Some(1.),
                [Some(0.); 2],
                [Some([0.; 2]), None]
            )
            .unwrap(),
            hold("missing_point_error")
        );
    }
}
