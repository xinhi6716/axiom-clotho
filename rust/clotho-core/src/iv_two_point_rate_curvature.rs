//! Conditional future point support for one C² path with both hard bounds.
//! The two passed values are exact latent point observations of this path,
//! not boxcar reports, samples with omitted noise, or future outcomes.
use crate::{
    iv_forest_rational::Rat, iv_short_clock_moments::Exact, iv_square_joint_exact_triplet::cf,
    iv_two_point_curvature::TwoPointClock,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JointRateCurvatureForecast {
    pub status: &'static str,
    /// Infimum and supremum. Consult the corresponding attainment flags.
    pub support_cf: Option<[Exact; 2]>,
    pub endpoints_attained: Option<[bool; 2]>,
    pub width_cf: Option<Exact>,
    /// Velocities on the two optimizing limit paths, not assumed measurements
    /// or even attainable velocities for open endpoints.
    pub limiting_recent_velocity_cf: Option<[Exact; 2]>,
    pub rate_only_hull_cf: Option<[Exact; 2]>,
    pub curvature_only_hull_cf: Option<[Exact; 2]>,
    /// Strong matched control: intersect the two separate *closed* hulls.
    pub separate_intersection_hull_cf: Option<[Exact; 2]>,
    pub separate_intersection_width_cf: Option<Exact>,
    pub strict_hull_gain: Option<bool>,
}

fn hold(status: &'static str) -> JointRateCurvatureForecast {
    JointRateCurvatureForecast {
        status,
        support_cf: None,
        endpoints_attained: None,
        width_cf: None,
        limiting_recent_velocity_cf: None,
        rate_only_hull_cf: None,
        curvature_only_hull_cf: None,
        separate_intersection_hull_cf: None,
        separate_intersection_width_cf: None,
        strict_hull_gain: None,
    }
}

fn neg(x: &Rat) -> Rat {
    Rat::from_i64(0).sub(x)
}

fn half(x: Rat) -> Rat {
    x.div(&Rat::from_i64(2))
}

struct Extreme {
    future_displacement: Rat,
    limiting_velocity: Rat,
    attained: bool,
}

// At recent time zero, terminal velocity p forces v(-s) >= max(-L,p-Ms).
// Its integral on the past window is strictly increasing in p on [-L,L].
// The best future integral is also strictly increasing in p, as its envelope
// min(L,p+Ms) strictly increases near the recent sample. Thus choose the
// largest feasible p and then integrate that same path's future envelope.
// If p < L, the entire past envelope is forced at the extremum; if p = L and
// the past integral has slack, a smooth approach to p with zero acceleration
// is available. Equality of the past integral at p = L instead forces
// acceleration M up to the recent event, then zero on the future: not C².
fn upper(h: &Rat, tau: &Rat, delta: &Rat, rate: &Rat, curvature: &Rat) -> Option<Extreme> {
    let zero = Rat::from_i64(0);
    if *rate == zero || *curvature == zero {
        let p = delta.div(h);
        return Some(Extreme {
            future_displacement: p.mul(tau),
            limiting_velocity: p,
            attained: true,
        });
    }
    let past_span = curvature.mul(h);
    let both_rate = rate.add(rate);
    let rate_area = rate.mul(h);
    let twice_curvature = curvature.add(curvature);
    let min_area_at_rate = if both_rate >= past_span {
        rate_area.sub(&half(past_span.mul(h)))
    } else {
        both_rate
            .mul(&both_rate)
            .div(&twice_curvature)
            .sub(&rate_area)
    };
    let (p, past_compatible) = if *delta >= min_area_at_rate {
        (rate.clone(), *delta > min_area_at_rate)
    } else {
        let linear_p = delta.div(h).add(&half(past_span.clone()));
        if linear_p.add(rate) >= past_span {
            // No kink inside the past interval. Equality is a kink only in
            // a continuation outside the declared time domain.
            (linear_p, true)
        } else {
            let q = twice_curvature.mul(&delta.add(&rate_area));
            let p = q.sqrt_exact()?.sub(rate);
            // Either a lower-rate plateau meets a ramp inside the past, or
            // p=-L and the whole past is flat. An extremal future at p=-L
            // breaks C² at the join because it immediately accelerates.
            (p, false)
        }
    };
    let future_span = curvature.mul(tau);
    let distance_to_rate = rate.sub(&p);
    let (future_displacement, future_compatible) = if future_span <= distance_to_rate {
        // Matching the upper cap exactly at the target is attainable on the
        // closed prediction domain; it is not an interior kink.
        (p.mul(tau).add(&half(future_span.mul(tau))), true)
    } else {
        let triangle = distance_to_rate
            .mul(&distance_to_rate)
            .div(&twice_curvature);
        (rate.mul(tau).sub(&triangle), distance_to_rate == zero)
    };
    Some(Extreme {
        future_displacement,
        limiting_velocity: p,
        attained: past_compatible && future_compatible,
    })
}

/// Sharp upper displacement for an independently checked feasible latent
/// contrast (including the C² endpoint topology). Keep the irrational branch
/// explicit; callers projecting report boxes must not round the fixed prefix.
pub(crate) fn upper_displacement(
    h: &Rat,
    tau: &Rat,
    delta: &Rat,
    rate: &Rat,
    curvature: &Rat,
) -> Option<(Rat, bool)> {
    upper(h, tau, delta, rate, curvature).map(|x| (x.future_displacement, x.attained))
}

fn encode(x: &[Rat; 2]) -> [Exact; 2] {
    [cf(&x[0]), cf(&x[1])]
}

/// Exact binary64-input semantics, without floating-point subtraction of
/// clocks, epsilon comparisons, or rounded roots. The independently
/// qualified inputs must establish that these really are exact values of
/// the nominated trace. Bounds are on the entire earlier-to-target interval:
/// |z'| <= rate (unit/s), |z''| <= curvature (unit/s²). A non-rational
/// endpoint in this rational transport version returns an explicit HOLD,
/// never a decimal advertised as sharp or a partial issued interval.
pub fn forecast_two_point_rate_curvature(
    clock: &TwoPointClock,
    rate_cap: Option<f64>,
    curvature_cap: Option<f64>,
    readings: [Option<f64>; 2],
) -> Result<JointRateCurvatureForecast, String> {
    if let Some(reason) = clock.hold_reason()? {
        return Ok(hold(reason));
    }
    let (Some(l), Some(m)) = (rate_cap, curvature_cap) else {
        return Ok(hold("missing_hard_bounds"));
    };
    if !l.is_finite() || !m.is_finite() || l < 0. || m < 0. {
        return Err("Require finite nonnegative rate and curvature caps".into());
    }
    let [Some(y0), Some(y1)] = readings else {
        return Ok(hold("missing_point_reading"));
    };
    if !y0.is_finite() || !y1.is_finite() {
        return Err("Visible exact point readings must be finite".into());
    }
    let rat = Rat::from_f64;
    let [t0, t1] = clock.event_at_s.map(rat);
    let h = t1.sub(&t0);
    let tau = rat(clock.target_at_s).sub(&t1);
    let rate = rat(l);
    let curvature = rat(m);
    let latest = rat(y1);
    let delta = latest.sub(&rat(y0));
    let max_past = rate.mul(&h);
    if delta < neg(&max_past) || delta > max_past {
        return Ok(hold("incompatible_exact_points"));
    }
    let (Some(lo), Some(hi)) = (
        upper(&h, &tau, &neg(&delta), &rate, &curvature),
        upper(&h, &tau, &delta, &rate, &curvature),
    ) else {
        return Ok(hold("nonrational_exact_endpoint"));
    };
    let support = [
        latest.sub(&lo.future_displacement),
        latest.add(&hi.future_displacement),
    ];
    let width = support[1].sub(&support[0]);
    let rate_radius = rate.mul(&tau);
    let rate_only = [latest.sub(&rate_radius), latest.add(&rate_radius)];
    let extrapolate = latest.add(&delta.mul(&tau).div(&h));
    let curvature_radius = half(curvature.mul(&tau).mul(&h.add(&tau)));
    let curvature_only = [
        extrapolate.sub(&curvature_radius),
        extrapolate.add(&curvature_radius),
    ];
    let intersection = [
        rate_only[0].clone().max(curvature_only[0].clone()),
        rate_only[1].clone().min(curvature_only[1].clone()),
    ];
    let intersection_width = intersection[1].sub(&intersection[0]);
    debug_assert!(intersection[0] <= support[0] && support[1] <= intersection[1]);
    Ok(JointRateCurvatureForecast {
        status: "issued",
        support_cf: Some(encode(&support)),
        endpoints_attained: Some([lo.attained, hi.attained]),
        width_cf: Some(cf(&width)),
        limiting_recent_velocity_cf: Some(encode(&[
            neg(&lo.limiting_velocity),
            hi.limiting_velocity,
        ])),
        rate_only_hull_cf: Some(encode(&rate_only)),
        curvature_only_hull_cf: Some(encode(&curvature_only)),
        separate_intersection_hull_cf: Some(encode(&intersection)),
        separate_intersection_width_cf: Some(cf(&intersection_width)),
        strict_hull_gain: Some(width < intersection_width),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clock(h: f64, tau: f64) -> TwoPointClock {
        TwoPointClock {
            event_at_s: [-h, 0.],
            available_at_s: [Some(-h), Some(0.)],
            issue_at_s: 0.,
            target_at_s: tau,
            bounds_available_at_s: Some(-1.),
            qualified_clock: true,
            ordered_ties: true,
            independent_bounds_qualified: true,
        }
    }
    fn go(h: f64, tau: f64, l: f64, m: f64, delta: f64) -> JointRateCurvatureForecast {
        forecast_two_point_rate_curvature(
            &clock(h, tau),
            Some(l),
            Some(m),
            [Some(-delta), Some(0.)],
        )
        .unwrap()
    }
    fn q(n: i64, d: i64) -> Exact {
        cf(&Rat::from_i64(n).div(&Rat::from_i64(d)))
    }
    fn band(lo: (i64, i64), hi: (i64, i64)) -> Option<[Exact; 2]> {
        Some([q(lo.0, lo.1), q(hi.0, hi.1)])
    }
    #[test]
    fn individual_intersection_misses_same_path_coupling() {
        let p = go(1., 1., 1., 1., 0.);
        assert_eq!(p.support_cf, band((-7, 8), (7, 8)));
        assert_eq!(p.endpoints_attained, Some([false, false]));
        assert_eq!(p.limiting_recent_velocity_cf, band((-1, 2), (1, 2)));
        for ctrl in [
            p.rate_only_hull_cf,
            p.curvature_only_hull_cf,
            p.separate_intersection_hull_cf,
        ] {
            assert_eq!(ctrl, band((-1, 1), (1, 1)));
        }
        assert_eq!(p.width_cf, Some(q(7, 4)));
        assert_eq!(p.separate_intersection_width_cf, Some(q(2, 1)));
        assert_eq!(p.strict_hull_gain, Some(true));
    }
    #[test]
    fn boundary_contact_is_not_an_interior_jump() {
        let p = go(2., 2., 2., 1., -2.);
        assert_eq!(p.support_cf, band((-4, 1), (2, 1)));
        assert_eq!(p.endpoints_attained, Some([false, true]));
        assert_eq!(p.limiting_recent_velocity_cf, band((-2, 1), (0, 1)));
        assert_eq!(p.strict_hull_gain, Some(false));
        // In this symmetric fixture both ramps reach the target cap, exactly
        // at the target, and both extrema are genuine quadratics.
        let shorter = go(1., 0.5, 1., 1., 0.);
        assert_eq!(shorter.support_cf, band((-3, 8), (3, 8)));
        assert_eq!(shorter.endpoints_attained, Some([true; 2]));
    }
    #[test]
    fn latest_at_rate_attainment_depends_on_slack_not_on_the_float_neighborhood() {
        let equal = go(1., 0.25, 1., 1., 0.5);
        let just_above = f64::from_bits(0.5f64.to_bits() + 1);
        let just_below = f64::from_bits(0.5f64.to_bits() - 1);
        assert_eq!(equal.support_cf.as_ref().unwrap()[1], q(1, 4));
        assert_eq!(equal.endpoints_attained, Some([true, false]));
        // Crossing this exact threshold couples to the other endpoint:
        // the reflected past now clips earlier and needs a nonsquare root.
        assert_eq!(
            go(1., 0.25, 1., 1., just_above),
            hold("nonrational_exact_endpoint")
        );
        // A longer past allows the upper endpoint to go from open to
        // closed at one ulp of slack without losing the reflected endpoint.
        let slack = f64::from_bits((-1_f64).to_bits() - 1);
        assert_eq!(
            go(3., 0.25, 1., 1., -1.).endpoints_attained,
            Some([true, false])
        );
        assert_eq!(
            go(3., 0.25, 1., 1., slack).endpoints_attained,
            Some([true; 2])
        );
        assert_eq!(
            go(1., 0.25, 1., 1., just_below).endpoints_attained,
            Some([true, false])
        );
    }
    #[test]
    fn exact_quadratic_past_inverse_and_irrational_hold() {
        let p = go(3., 0.5, 1., 1., -2.5);
        assert_eq!(p.support_cf, band((-1, 2), (1, 8)));
        assert_eq!(p.endpoints_attained, Some([true, false]));
        assert_eq!(p.limiting_recent_velocity_cf, band((-1, 1), (0, 1)));
        let p = go(3., 0.5, 1., 1., -2.);
        assert_eq!(p, hold("nonrational_exact_endpoint"));
    }
    #[test]
    fn saturated_past_forces_flat_velocity_through_join() {
        let pos = go(1., 1., 1., 1., 1.);
        assert_eq!(pos.support_cf, band((1, 2), (1, 1)));
        assert_eq!(pos.endpoints_attained, Some([false, true]));
        let neg = go(1., 1., 1., 1., -1.);
        assert_eq!(neg.support_cf, band((-1, 1), (-1, 2)));
        assert_eq!(neg.endpoints_attained, Some([true, false]));
        assert_eq!(go(1., 1., 1., 1., -2.), hold("incompatible_exact_points"));
    }
    #[test]
    fn degenerate_bounds_leave_one_closed_affine_prediction() {
        for (l, m, delta, value) in [(1., 0., 1.5, (3, 4)), (0., 9., 0., (0, 1))] {
            let p = go(2., 1., l, m, delta);
            assert_eq!(p.support_cf, band(value, value));
            assert_eq!(p.endpoints_attained, Some([true; 2]));
            assert_eq!(p.width_cf, Some(q(0, 1)));
            assert_eq!(p.strict_hull_gain, Some(false));
        }
    }
    #[test]
    fn byte_payload_is_not_needed_for_hold_and_overflowing_span_is_exact() {
        let max = f64::MAX;
        let mut clk = clock(1., 1.);
        clk.event_at_s = [-max, max / 2.];
        clk.available_at_s = [Some(-max), Some(max / 2.)];
        clk.issue_at_s = max / 2.;
        clk.target_at_s = max;
        let p = forecast_two_point_rate_curvature(&clk, Some(1.), Some(0.), [Some(-max), Some(0.)])
            .unwrap();
        let expected = cf(&Rat::from_f64(max).div(&Rat::from_i64(3)));
        assert_eq!(p.support_cf, Some([expected.clone(), expected]));
        clk.ordered_ties = false;
        assert_eq!(
            forecast_two_point_rate_curvature(&clk, Some(f64::NAN), None, [None; 2]).unwrap(),
            hold("point_not_available_at_issue")
        );
    }
}
