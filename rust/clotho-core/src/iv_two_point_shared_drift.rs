//! Forecast one genuinely future point from two received, noisy measurements.
//! Measurement error is reading minus latent signal: e(t_i) = o + d(t_i-r) + u_i.
//! One common (offset, drift) pair in a certified rectangle, an arbitrary algebraic
//! reference time r, and independent signed residual boxes; not two free offsets.
//! All hard bounds and clock semantics are external. No noise law is estimated.
//! The offset and drift box is certified at the named reference: simply
//! shifting that reference and reusing the box is a different uncertainty model.
//!
//! Given h=t1-t0 and tau=T-t1, the affine extrapolator has weights -a, b,
//! a=tau/h, b=1+a. Thus b*e1-a*e0 = o+d*(T-r)+b*u1-a*u0. The C² remainder
//! lies in ±M*tau*(h+tau)/2. Extremize these terms with their actual signs.
//! For either endpoint a single legal (o,d,u0,u1) reconstructs both readings;
//! the quadratic through their true levels with constant curvature ±M attains
//! the entire bound. The marginal-box control drops only shared dependence.
//! All statements concern one undisturbed registered trace and a *latent* point.
use crate::{
    iv_forest_rational::Rat, iv_short_clock_moments::Exact, iv_square_joint_exact_triplet::cf,
    iv_two_point_curvature::TwoPointClock,
};
type Band = [Rat; 2];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SharedDriftForecast {
    pub status: &'static str,
    pub support_cf: Option<[Exact; 2]>,
    pub width_cf: Option<Exact>,
    pub marginal_box_support_cf: Option<[Exact; 2]>,
    pub marginal_box_width_cf: Option<Exact>,
    pub strict_gain: Option<bool>,
    /// [o,d,u0,u1,z(t0),z(t1),z'(t1),z''] on the lower / upper sharp worlds.
    pub witnesses_cf: Option<[[Exact; 8]; 2]>,
}

pub struct SharedDriftBounds {
    /// Algebraic coordinate of the intercept, not a reading at this time.
    pub reference_at_s: f64,
    pub offset: [f64; 2],
    pub drift: [f64; 2],
    pub residual: [[f64; 2]; 2],
    pub curvature_cap: f64,
}
fn hold(status: &'static str) -> SharedDriftForecast {
    SharedDriftForecast {
        status,
        support_cf: None,
        width_cf: None,
        marginal_box_support_cf: None,
        marginal_box_width_cf: None,
        strict_gain: None,
        witnesses_cf: None,
    }
}
fn sum(x: &Band, y: &Band) -> Band {
    [x[0].add(&y[0]), x[1].add(&y[1])]
}
fn scale(k: &Rat, x: &Band) -> Band {
    if k < &Rat::from_i64(0) {
        [k.mul(&x[1]), k.mul(&x[0])]
    } else {
        [k.mul(&x[0]), k.mul(&x[1])]
    }
}
fn encode(x: &Band) -> [Exact; 2] {
    [cf(&x[0]), cf(&x[1])]
}
fn signed_box(x: [f64; 2]) -> Result<Band, String> {
    if !x.iter().all(|v| v.is_finite()) || x[0] > x[1] {
        return Err("Expected finite ordered signed error bounds".into());
    }
    Ok(x.map(Rat::from_f64))
}
/// Shared nuisance and the same-input independent marginal control. The time
/// gate precedes interpretation of any payload. A HOLD never contains values.
pub fn forecast_two_point_shared_drift(
    clock: &TwoPointClock,
    bounds: Option<&SharedDriftBounds>,
    readings: [Option<f64>; 2],
) -> Result<SharedDriftForecast, String> {
    if let Some(reason) = clock.hold_reason()? {
        return Ok(hold(reason));
    }
    let Some(q) = bounds else { return Ok(hold("missing_hard_bounds")); };
    if !q.reference_at_s.is_finite() || !q.curvature_cap.is_finite() || q.curvature_cap < 0. {
        return Err("Require a finite reference time and nonnegative finite curvature cap".into());
    }
    let o = signed_box(q.offset)?;
    let d = signed_box(q.drift)?;
    let u0 = signed_box(q.residual[0])?;
    let u1 = signed_box(q.residual[1])?;
    let [Some(y0), Some(y1)] = readings else { return Ok(hold("missing_point_reading")); };
    if !y0.is_finite() || !y1.is_finite() {
        return Err("Visible point readings must be finite".into());
    }
    let f = Rat::from_f64;
    let [t0, t1] = clock.event_at_s.map(f);
    let target = f(clock.target_at_s);
    let pivot = f(q.reference_at_s);
    let [x0, x1, xt] = [t0.sub(&pivot), t1.sub(&pivot), target.sub(&pivot)];
    let [h, tau] = [t1.sub(&t0), target.sub(&t1)];
    let a = tau.div(&h);
    let one = Rat::from_i64(1);
    let two = Rat::from_i64(2);
    let z = Rat::from_i64(0);
    let neg_a = z.sub(&a);
    let b = one.add(&a);
    let m = f(q.curvature_cap);
    let radius = m.mul(&tau).mul(&h.add(&tau)).div(&two);
    let [y0, y1] = [y0, y1].map(f);
    let center = b.mul(&y1).sub(&a.mul(&y0));
    let to_support = |noise: &Band| -> Band {
        [
            center.sub(&noise[1]).sub(&radius),
            center.sub(&noise[0]).add(&radius),
        ]
    };
    let shared = to_support(&sum(
        &sum(&o, &scale(&xt, &d)),
        &sum(&scale(&neg_a, &u0), &scale(&b, &u1)),
    ));
    // Strong matched control: each reading receives its EXACT projection of the
    // very same offset/drift/residual box. Only cross-reading dependence is lost.
    let e0 = sum(&sum(&o, &scale(&x0, &d)), &u0);
    let e1 = sum(&sum(&o, &scale(&x1, &d)), &u1);
    let separate = to_support(&sum(&scale(&neg_a, &e0), &scale(&b, &e1)));
    let witness = |lower: bool| {
        // The lower latent endpoint maximizes total extrapolated measurement error.
        let j = usize::from(lower);
        let oi = &o[j];
        let di = if xt == z {
            &d[0]
        } else if xt < z {
            &d[1 - j]
        } else {
            &d[j]
        };
        let ui = &u0[1 - j];
        let uj = &u1[j];
        let v0 = y0.sub(&oi.add(&di.mul(&x0)).add(ui));
        let v1 = y1.sub(&oi.add(&di.mul(&x1)).add(uj));
        let k = if lower { z.sub(&m) } else { m.clone() };
        let slope = v1.sub(&v0).div(&h).add(&k.mul(&h).div(&two));
        [
            cf(oi),
            cf(di),
            cf(ui),
            cf(uj),
            cf(&v0),
            cf(&v1),
            cf(&slope),
            cf(&k),
        ]
    };
    let width = shared[1].sub(&shared[0]);
    let outer = separate[1].sub(&separate[0]);
    Ok(SharedDriftForecast {
        status: "issued",
        support_cf: Some(encode(&shared)),
        width_cf: Some(cf(&width)),
        marginal_box_support_cf: Some(encode(&separate)),
        marginal_box_width_cf: Some(cf(&outer)),
        strict_gain: Some(width < outer),
        witnesses_cf: Some([witness(true), witness(false)]),
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    fn c(h: f64) -> TwoPointClock {
        TwoPointClock {
            event_at_s: [-h, 0.],
            available_at_s: [Some(-h), Some(0.)],
            issue_at_s: 0.125,
            target_at_s: 0.25,
            bounds_available_at_s: Some(-2.),
            qualified_clock: true,
            ordered_ties: true,
            independent_bounds_qualified: true,
        }
    }
    fn b() -> SharedDriftBounds {
        SharedDriftBounds {
            reference_at_s: 0.,
            offset: [-0.25, 0.25],
            drift: [0., 0.],
            residual: [[-0.0625, 0.0625]; 2],
            curvature_cap: 1.,
        }
    }
    fn ex(v: f64) -> Exact {
        cf(&Rat::from_f64(v))
    }
    #[test]
    fn shared_offset_can_reverse_the_two_read_span_choice() {
        for (h, w, g) in [(0.25, 1., 2.), (0.50, 15. / 16., 23. / 16.), (1., 1., 1.25)] {
            let q = forecast_two_point_shared_drift(&c(h), Some(&b()), [Some(1.); 2]).unwrap();
            assert_eq!(q.width_cf, Some(ex(w)));
            assert_eq!(q.marginal_box_width_cf, Some(ex(g)));
            assert_eq!(q.strict_gain, Some(true));
        }
    }
    #[test]
    fn common_drift_cancels_at_external_pivot_but_marginals_cannot() {
        let mut q = b();
        q.curvature_cap = 0.;
        q.reference_at_s = 0.25;
        q.offset = [0.; 2];
        q.drift = [-2., 2.];
        q.residual = [[0.; 2]; 2];
        let p = forecast_two_point_shared_drift(&c(0.5), Some(&q), [Some(1.); 2]).unwrap();
        assert_eq!(p.support_cf, Some([ex(1.), ex(1.)]));
        assert_eq!(p.marginal_box_width_cf, Some(ex(3.)));
        // A pivot merely specifies the algebraic intercept; it is not an observation.
        q.reference_at_s = 0.;
        let p = forecast_two_point_shared_drift(&c(0.5), Some(&q), [Some(1.); 2]).unwrap();
        assert_eq!(p.width_cf, Some(ex(1.)));
        assert_eq!(p.strict_gain, Some(false));
    }
    #[test]
    fn asymmetric_offset_has_correct_sign_and_constant_offsets_do_not_cancel() {
        let mut q = b();
        q.curvature_cap = 0.;
        q.offset = [1., 2.];
        q.drift = [0.; 2];
        q.residual = [[0.; 2]; 2];
        let p = forecast_two_point_shared_drift(&c(0.5), Some(&q), [Some(5.), Some(7.)]).unwrap();
        assert_eq!(p.support_cf, Some([ex(6.), ex(7.)]));
        assert_eq!(
            p.witnesses_cf.unwrap(),
            [
                [2., 0., 0., 0., 3., 5., 4., 0.].map(ex),
                [1., 0., 0., 0., 4., 6., 4., 0.].map(ex)
            ]
        );
    }
    #[test]
    fn clock_gate_precedes_payload_checks_and_missing_is_not_a_value() {
        let mut t = c(0.5);
        let mut q = b();
        q.offset = [1., -1.];
        t.available_at_s[1] = Some(0.2);
        let a = forecast_two_point_shared_drift(&t, Some(&q), [Some(f64::NAN); 2]).unwrap();
        assert_eq!(a.status, "point_not_available_at_issue");
        assert_eq!(a.support_cf, None);
        t.available_at_s[1] = Some(0.);
        assert!(forecast_two_point_shared_drift(&t, Some(&q), [Some(1.); 2]).is_err());
        assert_eq!(
            forecast_two_point_shared_drift(&t, Some(&b()), [None, None])
                .unwrap()
                .status,
            "missing_point_reading"
        );
    }
}
