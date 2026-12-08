//! Two-port, six-visit **A minus B** current contrast at one declared read point.
//!
//! On P1 use A–B–A; on P2 use B–A–B. For effective times `l < m < r`
//! on a port, interpolate its two flank readings to its center time with
//! weights `(r-m)/(r-l)` and `(m-l)/(r-l)`. Subtract the B reading from
//! the A reading (or the respective interpolated reading), then give each
//! **port**, not each visit, a weight of one half.
//!
//! A separate additive offset and affine-in-time drift on **each** port
//! cancel, even for unequal gaps or unequal port slopes. This requires a
//! stable arm effect over that port's triplet and valid effective read times.
//! Six points do not test either assumption: curvature, switching/settling,
//! timestamp error, or port-by-arm interactions can change the result. The
//! estimand is the mean of the two port-specific A−B contrasts; equality of
//! those contrasts, independent errors, a device mechanism, and a stochastic
//! precision improvement are not assumed or inferred. No hardware is touched.

use crate::iv_affine_coupon_projection::{outward_ratio, Z};

/// A is the active arm and B the reference; the digit is the port.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PortTripletVisit {
    A1,
    B1,
    A2,
    B2,
}

impl PortTripletVisit {
    fn port(self) -> usize {
        match self {
            Self::A1 | Self::B1 => 0,
            Self::A2 | Self::B2 => 1,
        }
    }
}

/// Default acquisition order. Interleaving is accepted only through the
/// registered form, with a separately supplied matching observed order.
pub const BLOCKED_TRIPLET_PLAN: [PortTripletVisit; 6] = {
    use PortTripletVisit::*;
    [A1, B1, A1, B2, A2, B2]
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PortTripletStatus {
    Projected,
    MissingReadings,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PortTripletObservation {
    pub status: PortTripletStatus,
    /// Sharp box image for the mean of the two contrasts, rounded outwards.
    /// Outer None means missing evidence. Inside the pair, a missing lower
    /// or upper endpoint means that side exceeds the finite binary64 range.
    pub contrast_a: Option<[Option<f64>; 2]>,
    /// Individual A−B contrasts [P1,P2], same conventions. A complete port
    /// still gets its own result when the other is incomplete.
    pub port_contrast_a: [Option<[Option<f64>; 2]>; 2],
    /// Zero-based original acquisition ordinals, including for interleaving.
    pub missing_ordinals: Vec<usize>,
}

// Every finite input is an exact integer times 2^-1074. Using time-lattice
// differences and current-lattice integers, lo/span and hi/span are the
// exact current bounds *in lattice units*. The denominator is positive.
struct ExactPortBox {
    lo: Z,
    hi: Z,
    span: Z,
}

impl ExactPortBox {
    fn outward(&self) -> [Option<f64>; 2] {
        [
            outward_ratio(&self.lo, &self.span, true),
            outward_ratio(&self.hi, &self.span, false),
        ]
    }
}

fn port_box(
    [i, j, k]: [usize; 3],
    first_port: bool,
    times: &[f64; 6],
    readings: &[Option<[f64; 2]>; 6],
) -> Option<ExactPortBox> {
    let left = readings[i]?.map(Z::lattice);
    let center = readings[j]?.map(Z::lattice);
    let right = readings[k]?.map(Z::lattice);
    let [t0, t1, t2] = [times[i], times[j], times[k]].map(Z::lattice);
    let wl = t2.sub(&t1); // Left flank coefficient, before division by span.
    let wr = t1.sub(&t0);
    let span = wl.add(&wr);
    let flanks = |side: usize| left[side].mul(&wl).add(&right[side].mul(&wr));
    let middle = |side: usize| center[side].mul(&span);
    let (lo, hi) = if first_port {
        (flanks(0).sub(&middle(1)), flanks(1).sub(&middle(0)))
    } else {
        (middle(0).sub(&flanks(1)), middle(1).sub(&flanks(0)))
    };
    Some(ExactPortBox { lo, hi, span })
}

fn mean_box(a: &ExactPortBox, b: &ExactPortBox) -> ExactPortBox {
    // Do not round the components before taking their mean: opposite port
    // contrasts can individually exceed f64::MAX yet cancel exactly.
    let span = a.span.mul(&b.span);
    let combine = |x: &Z, y: &Z| x.mul(&b.span).add(&y.mul(&a.span));
    ExactPortBox {
        lo: combine(&a.lo, &b.lo),
        hi: combine(&a.hi, &b.hi),
        span: span.add(&span),
    }
}

/// Positional convenience for exactly A/P1, B/P1, A/P1, B/P2, A/P2, B/P2.
/// Each time is actual/effective, not a nominal slot time; amperes are finite
/// closed boxes. Missing inputs are never estimated or set to zero. For
/// labeled input, prefer [`reduce_registered_port_triplets`].
pub fn reduce_port_triplets(
    times: [f64; 6],
    readings_a: [Option<[f64; 2]>; 6],
) -> Result<PortTripletObservation, String> {
    reduce_registered_port_triplets(BLOCKED_TRIPLET_PLAN, BLOCKED_TRIPLET_PLAN, times, readings_a)
}

/// Reduce a predeclared acquisition order and its observed labels. The
/// orders must match exactly and retain the indicated three visits on each
/// port. Input rows are never sorted, relabeled or matched by nearest time.
/// A caller must provide original acquisition labels, not infer them from
/// currents. The API checks agreement; it cannot prove when a plan was made.
pub fn reduce_registered_port_triplets(
    plan: [PortTripletVisit; 6],
    actual: [PortTripletVisit; 6],
    times: [f64; 6],
    readings_a: [Option<[f64; 2]>; 6],
) -> Result<PortTripletObservation, String> {
    use PortTripletVisit::*;
    if let Some(i) = plan.iter().zip(actual.iter()).position(|(p, a)| p != a) {
        return Err(format!("observed visit differs from registered order at ordinal {i}"));
    }
    let patterns = [[A1, B1, A1], [B2, A2, B2]];
    let mut per_port = [[0usize; 3]; 2];
    let mut counts = [0usize; 2];
    for (i, visit) in plan.iter().copied().enumerate() {
        let p = visit.port();
        let n = counts[p];
        if patterns[p].get(n) != Some(&visit) {
            return Err(format!("invalid registered port triplet at ordinal {i}"));
        }
        per_port[p][n] = i;
        counts[p] += 1;
    }
    // With six valid visits and at most three per port both are complete.
    debug_assert_eq!(counts, [3, 3]);

    if times.iter().any(|t| !t.is_finite()) || times.windows(2).any(|w| w[0] >= w[1]) {
        return Err("actual times must be finite and strictly increasing in acquisition order".into());
    }
    let mut missing_ordinals = Vec::new();
    for (i, val) in readings_a.iter().enumerate() {
        match val {
            None => missing_ordinals.push(i),
            Some([l, h]) if !l.is_finite() || !h.is_finite() || l > h => {
                return Err(format!("invalid current bounds at ordinal {i}"));
            }
            _ => {}
        }
    }
    let p1 = port_box(per_port[0], true, &times, &readings_a);
    let p2 = port_box(per_port[1], false, &times, &readings_a);
    let contrast_a = p1.as_ref().zip(p2.as_ref()).map(|(a, b)| mean_box(a, b).outward());
    Ok(PortTripletObservation {
        status: if missing_ordinals.is_empty() {
            PortTripletStatus::Projected
        } else {
            PortTripletStatus::MissingReadings
        },
        contrast_a,
        port_contrast_a: [
            p1.as_ref().map(ExactPortBox::outward),
            p2.as_ref().map(ExactPortBox::outward),
        ],
        missing_ordinals,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const IRREGULAR: [f64; 6] = [0., 1., 4., 10., 13., 14.];

    fn points(y: [f64; 6]) -> [Option<[f64; 2]>; 6] {
        y.map(|v| Some([v, v]))
    }

    fn band(lo: f64, hi: f64) -> Option<[Option<f64>; 2]> {
        Some([Some(lo), Some(hi)])
    }

    #[test]
    fn unequal_gaps_and_independent_unequal_slopes_cancel() {
        // P1 (A,B)=(7,1); P2 (A,B)=(2,4); neither closure assumes equal
        // timestamps, equal currents for a given arm, nor equal port slopes.
        for (s1, s2, b1, b2) in [(3., -2., 100., -50.), (-19., 17., -7., 501.), (0., 0., 0., 0.)] {
            let y = std::array::from_fn(|i| {
                let (s, b) = if i < 3 { (s1, b1) } else { (s2, b2) };
                [7., 1., 7., 4., 2., 4.][i] + b + s * IRREGULAR[i]
            });
            let obs = reduce_port_triplets(IRREGULAR, points(y)).unwrap();
            assert_eq!(obs.status, PortTripletStatus::Projected);
            assert_eq!(obs.port_contrast_a, [band(6., 6.), band(-2., -2.)]);
            assert_eq!(obs.contrast_a, band(2., 2.));
            assert!(obs.missing_ordinals.is_empty());
        }
    }

    #[test]
    fn deterministic_radius_and_asymmetric_boxes_have_sharp_endpoints() {
        // Lower and upper extreme choices can be realized simultaneously
        // since positive and negative coefficients select opposite ends.
        let y = [
            Some([1., 5.]), Some([2., 8.]), Some([13., 17.]),
            Some([-3., 9.]), Some([-2., 4.]), Some([1., 13.]),
        ];
        let obs = reduce_port_triplets(IRREGULAR, y).unwrap();
        // P1 weights +3/4,-1,+1/4 => [−4,6]; P2 −1/4,+1,−3/4 => [−14,4].
        assert_eq!(obs.port_contrast_a, [band(-4., 6.), band(-14., 4.)]);
        assert_eq!(obs.contrast_a, band(-9., 5.));
        // Each port contrast may take ±2η and their signs can align.
        assert_eq!(
            reduce_port_triplets(IRREGULAR, [Some([-3., 3.]); 6]).unwrap().contrast_a,
            band(-6., 6.)
        );
    }

    #[test]
    fn each_of_twenty_predeclared_interleavings_matches_and_unannounced_reordering_fails() {
        use PortTripletVisit::*;
        for mask in 0u8..64 {
            if mask.count_ones() != 3 { continue; }
            let (mut i1, mut i2) = (0, 0);
            let plan = std::array::from_fn(|i| {
                if mask & (1 << i) != 0 {
                    let v = [A1, B1, A1][i1];
                    i1 += 1;
                    v
                } else {
                    let v = [B2, A2, B2][i2];
                    i2 += 1;
                    v
                }
            });
            let y = std::array::from_fn(|i| match plan[i] {
                A1 => 14. + 3. * IRREGULAR[i],
                B1 => 10. + 3. * IRREGULAR[i],
                A2 => 3. - 7. * IRREGULAR[i],
                B2 => 5. - 7. * IRREGULAR[i],
            });
            let p = reduce_registered_port_triplets(plan, plan, IRREGULAR, points(y)).unwrap();
            assert_eq!(p.port_contrast_a, [band(4., 4.), band(-2., -2.)]);
            assert_eq!(p.contrast_a, band(1., 1.));
            if plan != BLOCKED_TRIPLET_PLAN {
                assert!(reduce_registered_port_triplets(BLOCKED_TRIPLET_PLAN, plan, IRREGULAR, points(y)).is_err());
            }
        }
        let bad = [A1, A1, B1, B2, A2, B2];
        assert!(reduce_registered_port_triplets(bad, bad, IRREGULAR, points([0.; 6])).is_err());
    }

    #[test]
    fn irregular_non_dyadic_fraction_gets_adjacent_floats_not_false_equality() {
        // P1=1/3, P2=0, C=1/6. Both nearest binary64s lie below the exact value.
        let times = [0., 1., 3., 4., 6., 9.];
        let p = reduce_port_triplets(times, points([0., 0., 1., 0., 0., 0.])).unwrap();
        let (a, b) = (1.0f64 / 3.0, 1.0f64 / 6.0);
        assert_eq!(p.port_contrast_a[0], band(a, f64::from_bits(a.to_bits() + 1)));
        assert_eq!(p.contrast_a, band(b, f64::from_bits(b.to_bits() + 1)));
        let p = reduce_port_triplets(times, points([0., 0., -1., 0., 0., 0.])).unwrap();
        assert_eq!(p.contrast_a, band(-f64::from_bits(b.to_bits() + 1), -b));
    }

    #[test]
    fn beyond_finite_components_can_cancel_before_output_rounding() {
        let m = f64::MAX;
        let times = [-m, -1., m / 2., 0.75 * m, 0.875 * m, m];
        // Even t2−t0 is outside the finite-f64 range. P1=2M; P2=−2M.
        let p = reduce_port_triplets(times, points([m, -m, m, m, -m, m])).unwrap();
        assert_eq!(p.port_contrast_a, [Some([Some(m), None]), Some([None, Some(-m)])]);
        assert_eq!(p.contrast_a, band(0., 0.));
        let p = reduce_port_triplets(times, points([m, -m, m, -m, m, -m])).unwrap();
        assert_eq!(p.contrast_a, Some([Some(m), None]));
    }

    #[test]
    fn subnormal_time_and_current_round_outward_at_zero() {
        let s = f64::from_bits(1);
        let times = [0., s, 2. * s, 4. * s, 5. * s, 6. * s];
        // P1=±s/2; mean=±s/4.
        for sign in [1., -1.] {
            let p = reduce_port_triplets(times, points([0., 0., sign * s, 0., 0., 0.])).unwrap();
            let expected = if sign > 0. { band(0., s) } else { band(-s, 0.) };
            assert_eq!(p.port_contrast_a[0], expected);
            assert_eq!(p.contrast_a, expected);
            let z = p.contrast_a.unwrap()[usize::from(sign < 0.)].unwrap();
            assert_eq!(z.to_bits(), 0); // consistently +0, including on the negative side
        }
    }

    #[test]
    fn each_missing_mask_preserves_only_complete_ports_and_original_ordinals() {
        use PortTripletVisit::*;
        let plan = [A1, B2, B1, A2, A1, B2];
        for mask in 0u8..64 {
            let y = std::array::from_fn(|i| if mask & (1 << i) == 0 { Some([0., 0.]) } else { None });
            let p = reduce_registered_port_triplets(plan, plan, IRREGULAR, y).unwrap();
            let missing: Vec<_> = (0..6).filter(|i| mask & (1 << i) != 0).collect();
            assert_eq!(p.missing_ordinals, missing);
            assert_eq!(p.status, if mask == 0 { PortTripletStatus::Projected } else { PortTripletStatus::MissingReadings });
            assert_eq!(p.contrast_a, (mask == 0).then_some([Some(0.); 2]));
            assert_eq!(p.port_contrast_a[0], (mask & 0b010101 == 0).then_some([Some(0.); 2]));
            assert_eq!(p.port_contrast_a[1], (mask & 0b101010 == 0).then_some([Some(0.); 2]));
        }
    }

    #[test]
    fn rejects_bad_times_and_bad_present_readings_even_if_another_is_missing() {
        let mut y = points([0.; 6]);
        y[0] = None;
        for wrong in [[f64::NAN, 0.], [0., f64::INFINITY], [2., -2.]] {
            y[5] = Some(wrong);
            assert!(reduce_port_triplets(IRREGULAR, y).is_err());
        }
        for wrong in [f64::INFINITY, f64::NAN, IRREGULAR[1], IRREGULAR[0] - 1.] {
            let mut t = IRREGULAR;
            t[2] = wrong;
            assert!(reduce_port_triplets(t, [None; 6]).is_err());
        }
    }

    #[test]
    fn curvature_or_a_mid_visit_state_change_is_indistinguishable_from_contrast() {
        // True arm difference 0. On P1 add t*(t−4), zero at the flank
        // times but −3 at the center. P2 is stable. Same observations fit a
        // time-invariant P1 contrast of +3, or a center-only disturbance.
        let y = points([0., -3., 0., 0., 0., 0.]);
        let p = reduce_port_triplets(IRREGULAR, y).unwrap();
        assert_eq!(p.port_contrast_a, [band(3., 3.), band(0., 0.)]);
        assert_eq!(p.contrast_a, band(1.5, 1.5));
        // Acquired times matter: holding samples fixed but substituting
        // nominal indices also converts a perfectly affine ramp into bias.
        let ramp = points([0., 1., 4., 0., 0., 0.]);
        assert_eq!(reduce_port_triplets(IRREGULAR, ramp).unwrap().contrast_a, band(0., 0.));
        assert_eq!(reduce_port_triplets([0., 1., 2., 3., 4., 5.], ramp).unwrap().contrast_a, band(0.5, 0.5));
    }
}
