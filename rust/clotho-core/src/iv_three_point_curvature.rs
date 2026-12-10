//! Sharp C² extrapolation from three exact, received point values of one
//! scalar trace. This module takes a hard bound on |z''|; it never estimates
//! that bound from the three readings. Time and all endpoint decisions are
//! exact after the documented binary64 input conversion.
use crate::{
    iv_forest_rational::Rat, iv_short_clock_moments::Exact, iv_square_joint_exact_triplet::cf,
    iv_three_point_curvature_algebraic::Surd, iv_two_point_curvature::TwoPointClock,
};

/// Three physical events on a common clock. Receipt is distinct from the
/// event; packet transport can reorder deliveries without altering event time.
#[derive(Clone, Copy, Debug)]
pub struct ThreePointClock {
    pub event_at_s: [f64; 3],
    pub available_at_s: [Option<f64>; 3],
    pub issue_at_s: f64,
    pub target_at_s: f64,
    pub bounds_available_at_s: Option<f64>,
    pub independent_bounds_qualified: bool,
    pub qualified_clock: bool,
    /// Verified event-before-receipt, receipt-before-issue and bounds-before-
    /// issue order whenever the corresponding physical timestamps tie.
    pub ordered_ties: bool,
}

impl ThreePointClock {
    fn pair(&self, i: usize, j: usize) -> TwoPointClock {
        TwoPointClock {
            event_at_s: [self.event_at_s[i], self.event_at_s[j]],
            available_at_s: [self.available_at_s[i], self.available_at_s[j]],
            issue_at_s: self.issue_at_s,
            target_at_s: self.target_at_s,
            bounds_available_at_s: self.bounds_available_at_s,
            independent_bounds_qualified: self.independent_bounds_qualified,
            qualified_clock: self.qualified_clock,
            ordered_ties: self.ordered_ties,
        }
    }

    /// Metadata-only. Validate both adjacent pairs even if one would HOLD.
    pub fn hold_reason(&self) -> Result<Option<&'static str>, String> {
        let first = self.pair(0, 1).hold_reason()?;
        let last = self.pair(1, 2).hold_reason()?;
        Ok(first.or(last))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ThreePointForecast {
    pub status: &'static str,
    /// Infimum and supremum. A false endpoint flag means equality is excluded.
    pub support_cf: Option<[Exact; 2]>,
    pub endpoints_attained: Option<[bool; 2]>,
    pub width_cf: Option<Exact>,
    /// Exact closed support if only the latest two exact observations are used.
    pub latest_pair_hull_cf: Option<[Exact; 2]>,
    /// Intersect all three independently computed closed two-point supports
    /// on exactly the same input and target (no single simultaneous witness).
    pub all_pairs_intersection_cf: Option<[Exact; 2]>,
    pub strict_width_gain_vs_all_pairs: Option<bool>,
    pub strict_set_gain_vs_all_pairs: Option<bool>,
    /// This is a membership decision, not a positive separation margin.
    pub zero_in_support: Option<bool>,
}

fn hold(status: &'static str) -> ThreePointForecast {
    ThreePointForecast {
        status,
        support_cf: None,
        endpoints_attained: None,
        width_cf: None,
        latest_pair_hull_cf: None,
        all_pairs_intersection_cf: None,
        strict_width_gain_vs_all_pairs: None,
        strict_set_gain_vs_all_pairs: None,
        zero_in_support: None,
    }
}

fn neg(n: &Rat) -> Rat {
    Rat::from_i64(0).sub(n)
}

fn half(n: Rat) -> Rat {
    n.div(&Rat::from_i64(2))
}

pub(crate) fn pack(pair: &[Rat; 2]) -> [Exact; 2] {
    [cf(&pair[0]), cf(&pair[1])]
}

pub(crate) fn pair_hull(h: &Rat, tau: &Rat, cap: &Rat, earlier: &Rat, recent: &Rat) -> [Rat; 2] {
    let center = recent.add(&tau.mul(&recent.sub(earlier)).div(h));
    let halfwidth = half(cap.mul(tau).mul(&h.add(tau)));
    [center.sub(&halfwidth), center.add(&halfwidth)]
}

/// Upper endpoint of the sharp three-exact-point support and whether a C²
/// path actually attains it. Open limits cannot be used as equality witnesses.
/// Exposed inside the crate so the signed-error extension can call it at its
/// *jointly feasible* latent triplet without first rounding the coordinates.
pub(crate) fn upper_exact_points(
    a: &Rat,
    b: &Rat,
    tau: &Rat,
    m: &Rat,
    x: &[Rat; 3],
) -> Result<(Rat, bool), &'static str> {
    let (value, attained) = upper_algebraic(a, b, tau, m, x)?;
    value
        .into_rational()
        .map(|v| (v, attained))
        .ok_or("nonrational_exact_endpoint")
}

pub(crate) fn upper_algebraic(
    a: &Rat,
    b: &Rat,
    tau: &Rat,
    m: &Rat,
    x: &[Rat; 3],
) -> Result<(Surd, bool), &'static str> {
    let zero = Rat::from_i64(0);
    if *a <= zero || *b <= zero || *tau <= zero || *m < zero {
        return Err("invalid_three_point_geometry");
    }
    let recent_slope = x[2].sub(&x[1]).div(b);
    let center = x[2].add(&tau.mul(&recent_slope));
    let s = recent_slope.sub(&x[1].sub(&x[0]).div(a));
    // A constant curvature 2s/(a+b), with an affine correction, proves
    // sufficiency of this feasibility check as well as necessity.
    let max_s = half(m.mul(&a.add(b)));
    if s < neg(&max_s) || s > max_s {
        return Err("incompatible_exact_points");
    }
    if *m == zero {
        return Ok((Surd::rational(center), true));
    }
    let c = s.div(m);
    let c_star = half(b.sub(a));
    let base = half(tau.mul(&b.add(tau)));
    if c >= c_star {
        // Equality forces -M to the left of the middle event and +M to its
        // right, so a continuous second derivative cannot attain the limit.
        return Ok((Surd::rational(center.add(&m.mul(&base))), c > c_star));
    }
    // Spend free negative curvature on the earliest interval. On the next
    // interval the objective cost / past-moment weight is strictly increasing,
    // giving a single switch at t1+b*u. At u=1 the jump moves to t2; it is
    // still interior to the prediction domain and still incompatible with C².
    let one = Rat::from_i64(1);
    let radicand = one.sub(&c_star.sub(&c).div(b));
    // (1-sqrt(r))² = 1+r-2sqrt(r).
    let scale = m.mul(tau).mul(b);
    let offset = center
        .add(&m.mul(&base))
        .sub(&scale.mul(&one.add(&radicand)));
    Ok((
        Surd::plus_scaled_root(offset, &scale.add(&scale), &radicand),
        false,
    ))
}

pub(crate) struct PreparedPoints {
    pub(crate) a: Rat,
    pub(crate) b: Rat,
    pub(crate) tau: Rat,
    pub(crate) m: Rat,
    pub(crate) x: [Rat; 3],
}

pub(crate) fn prepare_inputs(
    clock: &ThreePointClock,
    exact_points_qualified: bool,
    curvature_cap: Option<f64>,
    readings: [Option<f64>; 3],
) -> Result<Result<PreparedPoints, &'static str>, String> {
    if let Some(reason) = clock.hold_reason()? {
        return Ok(Err(reason));
    }
    if !exact_points_qualified {
        return Ok(Err("unqualified_exact_points"));
    }
    let Some(m) = curvature_cap else {
        return Ok(Err("missing_hard_bounds"));
    };
    if !m.is_finite() || m < 0.0 {
        return Err("Require a finite nonnegative hard curvature cap".into());
    }
    let [Some(y0), Some(y1), Some(y2)] = readings else {
        return Ok(Err("missing_point_reading"));
    };
    if [y0, y1, y2].iter().any(|v| !v.is_finite()) {
        return Err("All visible exact readings must be finite".into());
    }
    let rat = Rat::from_f64;
    let [t0, t1, t2] = clock.event_at_s.map(rat);
    Ok(Ok(PreparedPoints {
        a: t1.sub(&t0),
        b: t2.sub(&t1),
        tau: rat(clock.target_at_s).sub(&t2),
        m: rat(m),
        x: [y0, y1, y2].map(rat),
    }))
}

impl PreparedPoints {
    pub(crate) fn pair_controls(&self) -> ([Rat; 2], [Rat; 2]) {
        let Self { a, b, tau, m, x } = self;
        let latest = pair_hull(b, tau, m, &x[1], &x[2]);
        let oldest = pair_hull(a, &b.add(tau), m, &x[0], &x[1]);
        let outer = pair_hull(&a.add(b), tau, m, &x[0], &x[2]);
        let intersection = [
            latest[0]
                .clone()
                .max(oldest[0].clone())
                .max(outer[0].clone()),
            latest[1]
                .clone()
                .min(oldest[1].clone())
                .min(outer[1].clone()),
        ];
        // For compatible triples this independently evaluated intersection
        // equals the latest-pair interval. See the derivation in docs.
        debug_assert_eq!(intersection, latest);
        (latest, intersection)
    }
}

/// Issue a latent target-point forecast for a single unchanged path on
/// [first event,target]. Excludes apertures, inferred instantaneous readings,
/// raw target reports and fitted curvature caps. Numeric payloads that miss
/// a qualification/availability gate are neither evaluated nor returned.
pub fn forecast_three_point_curvature(
    clock: &ThreePointClock,
    exact_points_qualified: bool,
    curvature_cap: Option<f64>,
    readings: [Option<f64>; 3],
) -> Result<ThreePointForecast, String> {
    let p = match prepare_inputs(clock, exact_points_qualified, curvature_cap, readings)? {
        Ok(p) => p,
        Err(reason) => return Ok(hold(reason)),
    };
    let PreparedPoints { a, b, tau, m, x } = &p;
    let (hi, upper_attained) = match upper_exact_points(a, b, tau, m, x) {
        Ok(v) => v,
        Err(reason) => return Ok(hold(reason)),
    };
    let reflected = [&x[0], &x[1], &x[2]].map(neg);
    let (reflected_hi, lower_attained) = match upper_exact_points(a, b, tau, m, &reflected) {
        Ok(v) => v,
        Err(reason) => return Ok(hold(reason)),
    };
    let lo = neg(&reflected_hi);
    let (latest, intersection) = p.pair_controls();
    debug_assert!(intersection[0] <= lo && lo <= hi && hi <= intersection[1]);
    let tighter = intersection[0] < lo || hi < intersection[1];
    let z = Rat::from_i64(0);
    let has_zero =
        (lo < z || (lo == z && lower_attained)) && (hi > z || (hi == z && upper_attained));
    Ok(ThreePointForecast {
        status: "issued",
        support_cf: Some([cf(&lo), cf(&hi)]),
        endpoints_attained: Some([lower_attained, upper_attained]),
        width_cf: Some(cf(&hi.sub(&lo))),
        latest_pair_hull_cf: Some(pack(&latest)),
        all_pairs_intersection_cf: Some(pack(&intersection)),
        strict_width_gain_vs_all_pairs: Some(tighter),
        strict_set_gain_vs_all_pairs: Some(tighter || !lower_attained || !upper_attained),
        zero_in_support: Some(has_zero),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_two_point_curvature::forecast_two_point_curvature;

    fn q(n: i64, d: i64) -> Rat {
        Rat::from_i64(n).div(&Rat::from_i64(d))
    }
    fn clock() -> ThreePointClock {
        ThreePointClock {
            event_at_s: [-2., -1., 0.],
            available_at_s: [Some(-1.75), Some(-0.875), Some(0.125)],
            issue_at_s: 0.25,
            target_at_s: 1.,
            bounds_available_at_s: Some(-4.),
            independent_bounds_qualified: true,
            qualified_clock: true,
            ordered_ties: false,
        }
    }
    fn go(m: f64, y: [f64; 3]) -> ThreePointForecast {
        forecast_three_point_curvature(&clock(), true, Some(m), y.map(Some)).unwrap()
    }
    #[test]
    fn identical_endpoints_and_width_but_only_three_points_forbid_zero() {
        let v = go(1., [1.; 3]);
        let closed = [cf(&q(0, 1)), cf(&q(2, 1))];
        assert_eq!(v.status, "issued");
        assert_eq!(v.support_cf, Some(closed.clone()));
        assert_eq!(v.latest_pair_hull_cf, Some(closed.clone()));
        assert_eq!(v.all_pairs_intersection_cf, Some(closed));
        assert_eq!(v.width_cf, Some(cf(&q(2, 1))));
        assert_eq!(v.endpoints_attained, Some([false, false]));
        assert_eq!(v.zero_in_support, Some(false));
        assert_eq!(v.strict_width_gain_vs_all_pairs, Some(false));
        assert_eq!(v.strict_set_gain_vs_all_pairs, Some(true));
        let latest = forecast_two_point_curvature(
            &clock().pair(1, 2),
            Some(1.),
            [Some(1.); 2],
            [Some([0., 0.]); 2],
        )
        .unwrap();
        assert_eq!(latest.support_cf, v.latest_pair_hull_cf);
        assert!(latest.witnesses_cf.is_some()); // closed, unlike sharp triplet
    }
    #[test]
    fn rational_internal_switch_gives_real_width_gain_and_reflects() {
        let v = go(1., [-0.75, 0., 0.]);
        assert_eq!(v.support_cf, Some([cf(&q(-1, 1)), cf(&q(3, 4))]));
        assert_eq!(v.width_cf, Some(cf(&q(7, 4))));
        assert_eq!(v.endpoints_attained, Some([true, false]));
        assert_eq!(v.latest_pair_hull_cf, Some([cf(&q(-1, 1)), cf(&q(1, 1))]));
        assert_eq!(v.strict_width_gain_vs_all_pairs, Some(true));
        assert_eq!(v.zero_in_support, Some(true));
        let reflected = go(1., [0.75, 0., 0.]);
        assert_eq!(reflected.support_cf, Some([cf(&q(-3, 4)), cf(&q(1, 1))]));
        assert_eq!(reflected.endpoints_attained, Some([false, true]));
    }
    #[test]
    fn saturation_in_past_leaves_future_free_but_forbids_opposite_boundary() {
        let v = go(1., [-1., 0., 0.]);
        assert_eq!(v.support_cf, Some([cf(&q(-1, 1)), cf(&q(0, 1))]));
        assert_eq!(v.endpoints_attained, Some([true, false]));
        assert_eq!(v.zero_in_support, Some(false));
        let v = go(1., [1., 0., 0.]);
        assert_eq!(v.support_cf, Some([cf(&q(0, 1)), cf(&q(1, 1))]));
        assert_eq!(v.endpoints_attained, Some([false, true]));
        assert_eq!(
            go(1., [-1.0000000000000002, 0., 0.]).status,
            "incompatible_exact_points"
        );
    }
    #[test]
    fn no_cap_fitting_or_sqrt_rounding_or_partial_issue() {
        let hold = go(1., [-0.5, 0., 0.]);
        assert_eq!(hold, super::hold("nonrational_exact_endpoint"));
        assert_eq!(
            go(1., [0.5, 0., 0.]),
            super::hold("nonrational_exact_endpoint")
        );
        assert_eq!(
            go(0., [-0.5, 0., 0.]),
            super::hold("incompatible_exact_points")
        );
        let v = go(0., [-3., -1., 1.]);
        assert_eq!(v.support_cf, Some([cf(&q(3, 1)), cf(&q(3, 1))]));
        assert_eq!(v.endpoints_attained, Some([true, true]));
        assert_eq!(v.strict_set_gain_vs_all_pairs, Some(false));
        assert_eq!(go(0., [0.; 3]).zero_in_support, Some(true));
    }
    #[test]
    fn longer_earliest_span_can_leave_both_latest_pair_endpoints_attainable() {
        let mut c = clock();
        c.event_at_s[0] = -4.;
        let v = forecast_three_point_curvature(&c, true, Some(1.), [Some(1.); 3]).unwrap();
        assert_eq!(v.support_cf, v.all_pairs_intersection_cf);
        assert_eq!(v.endpoints_attained, Some([true, true]));
        assert_eq!(v.zero_in_support, Some(true));
        assert_eq!(v.strict_set_gain_vs_all_pairs, Some(false));
    }
    #[test]
    fn metadata_or_missing_points_never_degenerate_to_the_two_point_method() {
        let mut c = clock();
        c.available_at_s[0] = Some(0.5);
        assert_eq!(
            forecast_three_point_curvature(&c, true, Some(f64::NAN), [Some(f64::NAN); 3]).unwrap(),
            hold("point_not_available_at_issue")
        );
        let c = clock();
        assert_eq!(
            forecast_three_point_curvature(&c, false, Some(f64::NAN), [Some(f64::NAN); 3]).unwrap(),
            hold("unqualified_exact_points")
        );
        assert_eq!(
            forecast_three_point_curvature(&c, true, None, [Some(0.); 3]).unwrap(),
            hold("missing_hard_bounds")
        );
        assert_eq!(
            forecast_three_point_curvature(&c, true, Some(1.), [None, Some(0.), Some(0.)]).unwrap(),
            hold("missing_point_reading")
        );
        assert!(forecast_three_point_curvature(&c, true, Some(-1.), [Some(0.); 3]).is_err());
        assert!(
            forecast_three_point_curvature(&c, true, Some(1.), [Some(f64::INFINITY); 3]).is_err()
        );
    }
    #[test]
    fn degenerate_geometry_rejected_before_any_rational_division() {
        let z = q(0, 1);
        let o = q(1, 1);
        let x = [z.clone(), z.clone(), z.clone()];
        for (a, b, t, m) in [
            (&z, &o, &o, &o),
            (&o, &z, &o, &o),
            (&o, &o, &z, &o),
            (&o, &o, &o, &q(-1, 1)),
        ] {
            assert_eq!(
                upper_exact_points(a, b, t, m, &x),
                Err("invalid_three_point_geometry")
            );
        }
    }
    #[test]
    fn directly_integrated_bang_bang_limits_at_interior_and_join_switches() {
        // The relaxed C^(1,1) path z(t)=-M t²/2 + M(t-k)_+² is integrated
        // directly, not by the predictor's Peano-weight formula. Its jump in
        // curvature at k makes every such upper endpoint open for C².
        for av in 1..=3 {
            for bv in 1..=3 {
                for tv in 1..=3 {
                    for j in 0..=8 {
                        let (a, b, t, m) = (q(av, 1), q(bv, 1), q(tv, 1), q(3, 2));
                        let k = a.add(&b.mul(&q(j, 8)));
                        let z = |s: &Rat| {
                            let after = s.sub(&k).max(q(0, 1));
                            m.mul(&after.mul(&after)).sub(&half(m.mul(s).mul(s)))
                        };
                        let t2 = a.add(&b);
                        let xs = [z(&q(0, 1)), z(&a), z(&t2)];
                        assert_eq!(
                            upper_exact_points(&a, &b, &t, &m, &xs),
                            Ok((z(&t2.add(&t)), false))
                        );
                    }
                }
            }
        }
    }
    #[test]
    fn actual_continuous_curvature_witnesses_approach_both_open_ends() {
        // Replace the -1/+1 jump at -1 by a linear ramp of width 2e. The
        // integrated hinge cubics give actual C² paths with the EXACT SAME
        // three inputs, not merely nearby inputs or numerical quadrature.
        let one = q(1, 1);
        let two = q(2, 1);
        for k in 1..=20 {
            let e = q(1, 1 << k);
            let l = q(-1, 1).sub(&e);
            let r = q(-1, 1).add(&e);
            let cube = |x: Rat| {
                let p = x.max(q(0, 1));
                p.mul(&p).mul(&p)
            };
            let z = |t: &Rat| {
                let hinge = cube(t.sub(&l)).sub(&cube(t.sub(&r))).div(&q(6, 1).mul(&e));
                hinge.sub(&half(t.mul(t)))
            };
            let z0 = z(&q(0, 1));
            let slope = z0.sub(&z(&q(-1, 1)));
            let shifted = |t: &Rat| z(t).sub(&slope.mul(t)).sub(&z0).add(&one);
            for x in -2..=0 {
                assert_eq!(shifted(&q(x, 1)), one);
            }
            let hi = shifted(&one);
            let lo = two.sub(&hi); // reflect the entire trace around one
            assert_eq!(lo, e.mul(&e).div(&q(6, 1)));
            assert!(q(0, 1) < lo && hi < two);
        }
    }
    #[test]
    fn clock_and_extrapolation_differences_never_overflow_binary64() {
        let mut c = clock();
        c.event_at_s = [-f64::MAX, -(f64::MAX / 2.), 0.];
        c.available_at_s = c.event_at_s.map(Some);
        c.ordered_ties = true;
        c.target_at_s = f64::MAX;
        let v = forecast_three_point_curvature(&c, true, Some(0.), c.event_at_s.map(Some)).unwrap();
        let max = cf(&Rat::from_f64(f64::MAX));
        assert_eq!(v.support_cf, Some([max.clone(), max]));
    }
}
