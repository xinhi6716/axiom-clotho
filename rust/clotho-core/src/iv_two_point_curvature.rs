//! A prospective two-reading forecast under an independently qualified hard
//! curvature bound. The response z is C² on the entire interval from the
//! earlier physical event to the future target, with |z''| <= M. Both readings
//! are point values of the same undisturbed scalar trace on a common clock,
//! apart from signed errors e_i = reading_i - z(t_i). Their allowed joint set
//! is the declared Cartesian product (not an assumption of random noise).
//! Two readings do not identify or qualify M, the errors, or the clock.
//!
//! With h=t1-t0>0, tau=target-t1>0, and s=tau/h, the interpolation remainder
//! for extrapolation lies in ±M*tau*(h+tau)/2. Linear combination of the true
//! readings has weights [-s,1+s]; propagating asymmetric error intervals with
//! their signs is essential. Endpoints are attained: choose the corresponding
//! box corners and the quadratic through them with constant curvature -M or M.
//! Convex combinations attain everything between the endpoints.
//!
//! Bounds describe the latent point, not a future noisy instrument report.
//! They give no physical qualification, acquisition guarantee or extrapolation
//! across changes of mechanism, process, device, sweep branch or time base.

use crate::{
    iv_forest_rational::Rat, iv_short_clock_moments::Exact, iv_square_joint_exact_triplet::cf,
};

/// The two observations must be registered for this one trace, earlier first.
/// A missing availability means unknown, not instantaneous access.
#[derive(Clone, Copy, Debug)]
pub struct TwoPointClock {
    pub event_at_s: [f64; 2],
    pub available_at_s: [Option<f64>; 2],
    pub issue_at_s: f64,
    pub target_at_s: f64,
    /// Time all external model assumptions and both error boxes were available.
    pub bounds_available_at_s: Option<f64>,
    pub qualified_clock: bool,
    /// True only when physical event -> delivery -> issue order is established
    /// for ties at the supplied clock resolution (including bounds -> issue).
    pub ordered_ties: bool,
    /// Encompasses common trace and nonperturbing point reads, independent
    /// prequalified curvature bound and the joint hard-error set above.
    pub independent_bounds_qualified: bool,
}

impl TwoPointClock {
    /// Checks metadata only, before even parsing unavailable numerical payloads.
    pub fn hold_reason(&self) -> Result<Option<&'static str>, String> {
        if !self.issue_at_s.is_finite()
            || !self.target_at_s.is_finite()
            || !self.event_at_s.iter().all(|x| x.is_finite())
            || !self.available_at_s.iter().flatten().all(|x| x.is_finite())
            || self.bounds_available_at_s.map_or(false, |x| !x.is_finite())
        {
            return Err("All supplied clock coordinates must be finite".into());
        }
        if self.event_at_s[0] >= self.event_at_s[1] {
            return Err("Require two distinct event coordinates, earlier first".into());
        }
        if (0..2).any(|i| self.available_at_s[i].map_or(false, |t| t < self.event_at_s[i])) {
            return Err("Receipt cannot precede its own event".into());
        }
        let by = |a: f64, b: f64| a < b || (self.ordered_ties && a == b);
        let status = if !self.qualified_clock {
            Some("unqualified_clock")
        } else if self.issue_at_s >= self.target_at_s {
            Some("not_strictly_before_target")
        } else if !self.independent_bounds_qualified {
            Some("unqualified_bounds")
        } else if !self
            .bounds_available_at_s
            .map_or(false, |t| by(t, self.issue_at_s))
        {
            Some("bounds_not_available_at_issue")
        } else if !(0..2).all(|i| {
            self.available_at_s[i].map_or(false, |t| {
                by(self.event_at_s[i], t) && by(t, self.issue_at_s)
            })
        }) {
            Some("point_not_available_at_issue")
        } else {
            None
        };
        Ok(status)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TwoPointForecast {
    pub status: &'static str,
    pub support_cf: Option<[Exact; 2]>,
    pub width_cf: Option<Exact>,
    /// Extrapolation of the uncorrected reported readings; not generally the
    /// interval midpoint when errors are asymmetric.
    pub report_extrapolation_cf: Option<Exact>,
    pub curvature_halfwidth_cf: Option<Exact>,
    /// For each endpoint (lower first): true earlier level, true latest level,
    /// slope at the latest event, and constant second derivative. At x seconds
    /// relative to that event, z = latest + slope*x + curvature*x²/2.
    pub witnesses_cf: Option<[[Exact; 4]; 2]>,
}

fn hold(status: &'static str) -> TwoPointForecast {
    TwoPointForecast {
        status,
        support_cf: None,
        width_cf: None,
        report_extrapolation_cf: None,
        curvature_halfwidth_cf: None,
        witnesses_cf: None,
    }
}

fn curvature_radius(h: &Rat, tau: &Rat, cap: &Rat) -> Rat {
    cap.mul(tau).mul(&h.add(tau)).div(&Rat::from_i64(2))
}

/// Reusable exact design width: earlier/latest full signed-noise spans in
/// that order. Requires h,tau>0, cap>=0 and nonnegative spans. No readings,
/// target labels or fitted slopes enter this prospective design calculation.
pub(crate) fn width_exact(h: &Rat, tau: &Rat, cap: &Rat, error_spans: [&Rat; 2]) -> Rat {
    let s = tau.div(h);
    s.mul(error_spans[0])
        .add(&Rat::from_i64(1).add(&s).mul(error_spans[1]))
        .add(&cap.mul(tau).mul(&h.add(tau)))
}

/// Sharp support under the declared model. Inputs in the caller's single
/// signal unit (e.g. A or V), curvature in that unit/s². Missing bounds or
/// readings cause abstention; malformed visible numerical values are rejected.
pub fn forecast_two_point_curvature(
    clock: &TwoPointClock,
    curvature_cap: Option<f64>,
    readings: [Option<f64>; 2],
    signed_errors: [Option<[f64; 2]>; 2],
) -> Result<TwoPointForecast, String> {
    if let Some(reason) = clock.hold_reason()? {
        return Ok(hold(reason));
    }
    let (Some(m), [Some(e0), Some(e1)]) = (curvature_cap, signed_errors) else {
        return Ok(hold("missing_hard_bounds"));
    };
    if !m.is_finite()
        || m < 0.
        || [e0, e1]
            .iter()
            .any(|e| !e[0].is_finite() || !e[1].is_finite() || e[0] > e[1])
    {
        return Err(
            "Require a finite nonnegative curvature bound and two ordered signed-error boxes"
                .into(),
        );
    }
    let [Some(y0), Some(y1)] = readings else { return Ok(hold("missing_point_reading")); };
    if !y0.is_finite() || !y1.is_finite() {
        return Err("Visible point readings must be finite".into());
    }

    // Form differences in rationals, not floats (even two finite clock
    // coordinates can overflow when subtracted as binary64).
    let r = Rat::from_f64;
    let [t0, t1] = clock.event_at_s.map(r);
    let h = t1.sub(&t0);
    let tau = r(clock.target_at_s).sub(&t1);
    let s = tau.div(&h);
    let b = Rat::from_i64(1).add(&s);
    let cap = r(m);
    let radius = curvature_radius(&h, &tau, &cap);
    let [y0, y1] = [y0, y1].map(r);
    let e0 = e0.map(r);
    let e1 = e1.map(r);
    let negative = Rat::from_i64(0).sub(&cap);
    let witness = |z0: Rat, z1: Rat, k: &Rat| {
        let slope = z1.sub(&z0).div(&h).add(&k.mul(&h).div(&Rat::from_i64(2)));
        [cf(&z0), cf(&z1), cf(&slope), cf(k)]
    };
    let a0 = y0.sub(&e0[0]);
    let a1 = y1.sub(&e1[1]);
    let b0 = y0.sub(&e0[1]);
    let b1 = y1.sub(&e1[0]);
    let lo = b.mul(&a1).sub(&s.mul(&a0)).sub(&radius);
    let hi = b.mul(&b1).sub(&s.mul(&b0)).add(&radius);
    let width = width_exact(&h, &tau, &cap, [&e0[1].sub(&e0[0]), &e1[1].sub(&e1[0])]);
    Ok(TwoPointForecast {
        status: "issued",
        support_cf: Some([cf(&lo), cf(&hi)]),
        width_cf: Some(cf(&width)),
        report_extrapolation_cf: Some(cf(&b.mul(&y1).sub(&s.mul(&y0)))),
        curvature_halfwidth_cf: Some(cf(&radius)),
        witnesses_cf: Some([witness(a0, a1, &negative), witness(b0, b1, &cap)]),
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
            bounds_available_at_s: Some(-10.),
            qualified_clock: true,
            ordered_ties: true,
            independent_bounds_qualified: true,
        }
    }
    fn q(n: i64, d: i64) -> Rat {
        Rat::from_i64(n).div(&Rat::from_i64(d))
    }
    #[test]
    fn interior_span_is_better_than_either_extreme() {
        let es = [Some([-0.0625, 0.0625]); 2];
        for (h, width) in [(0.25, q(1, 2)), (0.5, q(7, 16)), (1., q(1, 2))] {
            let out =
                forecast_two_point_curvature(&clock(h, 0.25), Some(1.), [Some(1.); 2], es).unwrap();
            assert_eq!(out.width_cf, Some(cf(&width)));
            let half = width.div(&q(2, 1));
            assert_eq!(
                out.support_cf,
                Some([cf(&q(1, 1).sub(&half)), cf(&q(1, 1).add(&half))])
            );
        }
    }
    #[test]
    fn kinematic_witnesses_reach_both_unequal_signed_error_extrema() {
        // h=3,tau=2; r0=4,r1=-1, e0=[1,2], e1=[-2,3].
        // Lower uses z0=3 and z1=-4; upper uses z0=2 and z1=1.
        let p = forecast_two_point_curvature(
            &clock(3., 2.),
            Some(1.),
            [Some(4.), Some(-1.)],
            [Some([1., 2.]), Some([-2., 3.])],
        )
        .unwrap();
        assert_eq!(p.report_extrapolation_cf, Some(cf(&q(-13, 3))));
        assert_eq!(p.curvature_halfwidth_cf, Some(cf(&q(5, 1))));
        assert_eq!(p.support_cf, Some([cf(&q(-41, 3)), cf(&q(16, 3))]));
        assert_eq!(p.width_cf, Some(cf(&q(19, 1))));
        assert_eq!(
            p.witnesses_cf,
            Some([
                [cf(&q(3, 1)), cf(&q(-4, 1)), cf(&q(-23, 6)), cf(&q(-1, 1))],
                [cf(&q(2, 1)), cf(&q(1, 1)), cf(&q(7, 6)), cf(&q(1, 1))]
            ])
        );
    }
    #[test]
    fn affine_exact_and_common_known_offset_is_not_amplified() {
        let p = forecast_two_point_curvature(
            &clock(4., 1.),
            Some(0.),
            [Some(-1.), Some(7.)],
            [Some([2., 2.]); 2],
        )
        .unwrap();
        assert_eq!(p.support_cf, Some([cf(&q(7, 1)), cf(&q(7, 1))]));
        assert_eq!(p.report_extrapolation_cf, Some(cf(&q(9, 1))));
        assert_eq!(p.width_cf, Some(cf(&q(0, 1))));
    }
    #[test]
    fn late_payload_is_masked_and_no_prediction_after_target() {
        let mut c = clock(0.5, 0.25);
        c.available_at_s[1] = Some(0.125);
        let p =
            forecast_two_point_curvature(&c, Some(1.), [Some(1.); 2], [Some([0.; 2]); 2]).unwrap();
        let changed = forecast_two_point_curvature(
            &c,
            Some(-1.),
            [None, Some(f64::NAN)],
            [Some([9., 0.]); 2],
        )
        .unwrap();
        assert_eq!(p, changed);
        assert_eq!(p, hold("point_not_available_at_issue"));
        c.available_at_s[1] = None;
        assert_eq!(
            forecast_two_point_curvature(&c, None, [None; 2], [None; 2]).unwrap(),
            p
        );
        c.available_at_s[1] = Some(0.);
        c.ordered_ties = false;
        assert_eq!(
            c.hold_reason().unwrap(),
            Some("point_not_available_at_issue")
        );
        c.ordered_ties = true;
        c.issue_at_s = c.target_at_s;
        assert_eq!(c.hold_reason().unwrap(), Some("not_strictly_before_target"));
        c.issue_at_s = 0.;
        c.bounds_available_at_s = Some(1.);
        assert_eq!(
            c.hold_reason().unwrap(),
            Some("bounds_not_available_at_issue")
        );
        c.bounds_available_at_s = Some(-2.);
        c.independent_bounds_qualified = false;
        assert_eq!(c.hold_reason().unwrap(), Some("unqualified_bounds"));
        c.qualified_clock = false;
        assert_eq!(c.hold_reason().unwrap(), Some("unqualified_clock"));
    }
    #[test]
    fn invalid_visible_and_degenerate_inputs_are_not_point_estimates() {
        let mut c = clock(1., 1.);
        assert_eq!(
            forecast_two_point_curvature(&c, None, [Some(0.); 2], [Some([0.; 2]); 2]).unwrap(),
            hold("missing_hard_bounds")
        );
        assert_eq!(
            forecast_two_point_curvature(&c, Some(0.), [None; 2], [Some([0.; 2]); 2]).unwrap(),
            hold("missing_point_reading")
        );
        assert!(
            forecast_two_point_curvature(&c, Some(0.), [Some(0.); 2], [Some([2., -1.]); 2])
                .is_err()
        );
        assert!(
            forecast_two_point_curvature(&c, Some(-1.), [Some(0.); 2], [Some([0.; 2]); 2]).is_err()
        );
        c.available_at_s[1] = Some(-0.1);
        assert!(c.hold_reason().is_err());
        c.event_at_s[0] = 0.;
        assert!(c.hold_reason().is_err());
    }
    #[test]
    fn finite_inputs_whose_native_subtraction_overflows_still_have_exact_result() {
        let c = TwoPointClock {
            event_at_s: [-f64::MAX, f64::MAX / 2.],
            available_at_s: [Some(-f64::MAX), Some(f64::MAX / 2.)],
            issue_at_s: f64::MAX / 2.,
            target_at_s: f64::MAX,
            bounds_available_at_s: Some(-f64::MAX),
            independent_bounds_qualified: true,
            qualified_clock: true,
            ordered_ties: true,
        };
        let p =
            forecast_two_point_curvature(&c, Some(0.), [Some(0.), Some(3.)], [Some([0.; 2]); 2])
                .unwrap();
        assert_eq!(p.support_cf, Some([cf(&q(4, 1)), cf(&q(4, 1))]));
    }
}
