//! Sharp three-exact-point C² prediction without dropping nonsquare roots.
//! Each endpoint needs only a rational offset and one sign of a positive
//! rational square root. The two endpoints need not belong to the same
//! quadratic number field. All decisions compare each endpoint to a rational
//! (a closed baseline, zero, or a binary64 held-band boundary) separately.
use crate::{
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
    iv_three_point_curvature::{pack, prepare_inputs, upper_algebraic, ThreePointClock},
};
use std::cmp::Ordering;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Surd {
    a: Rat,
    // Is the coefficient positive? Its magnitude is absorbed into the radicand.
    root: Option<(bool, Rat)>,
}

impl Surd {
    pub(crate) fn rational(a: Rat) -> Self {
        Self { a, root: None }
    }

    pub(crate) fn plus_scaled_root(a: Rat, scale: &Rat, radicand: &Rat) -> Self {
        debug_assert_eq!(scale.sign(), Ordering::Greater);
        debug_assert_ne!(radicand.sign(), Ordering::Less);
        if let Some(root) = radicand.sqrt_exact() {
            Self::rational(a.add(&scale.mul(&root)))
        } else {
            Self {
                a,
                root: Some((true, scale.mul(scale).mul(radicand))),
            }
        }
    }

    pub(crate) fn into_rational(self) -> Option<Rat> {
        self.root.is_none().then_some(self.a)
    }

    fn negated(self) -> Self {
        Self {
            a: Rat::from_i64(0).sub(&self.a),
            root: self.root.map(|(plus, r)| (!plus, r)),
        }
    }

    // Compare (a-q)+sign*sqrt(r) to zero. Since r>0, equality cannot
    // hold in same-sign cases. Square *only after* isolating equal signs.
    fn cmp_rational(&self, q: &Rat) -> Ordering {
        let delta = self.a.sub(q);
        match (&self.root, delta.sign()) {
            (None, s) => s,
            (Some((true, r)), Ordering::Less) => r.cmp(&delta.mul(&delta)),
            (Some((false, r)), Ordering::Greater) => delta.mul(&delta).cmp(r),
            (Some((true, _)), _) => Ordering::Greater,
            (Some((false, _)), _) => Ordering::Less,
        }
    }

    fn encode(&self) -> ExactSurd {
        let (sqrt_sign, radicand_cf) = match &self.root {
            None => (0, cf(&Rat::from_i64(0))),
            Some((positive, r)) => (if *positive { 1 } else { -1 }, cf(r)),
        };
        ExactSurd {
            a_cf: cf(&self.a),
            sqrt_sign,
            radicand_cf,
        }
    }
}

/// A + sign*sqrt(r), all rational components in canonical binary CF.
/// A rational value has sign 0 and radicand zero.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExactSurd {
    pub a_cf: Exact,
    pub sqrt_sign: i8,
    pub radicand_cf: Exact,
}

/// Exact width can involve two unrelated roots. The wire denotes
/// A + sum(sqrt(r)), with sorted positive radicands and multiplicity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExactRootSum {
    pub a_cf: Exact,
    pub plus_radicands_cf: Vec<Exact>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeldBandRelation {
    BelowSupport,
    AboveSupport,
    ContainedInSupport,
    OverlapsSupport,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AlgebraicThreePointForecast {
    pub status: &'static str,
    pub support: Option<[ExactSurd; 2]>,
    pub endpoints_attained: Option<[bool; 2]>,
    pub width: Option<ExactRootSum>,
    pub latest_pair_hull_cf: Option<[Exact; 2]>,
    pub all_pairs_intersection_cf: Option<[Exact; 2]>,
    pub strict_width_gain_vs_all_pairs: Option<bool>,
    pub strict_set_gain_vs_all_pairs: Option<bool>,
    pub zero_in_support: Option<bool>,
    // Scoring has no public constructor from fabricated endpoint fields.
    exact: Option<[(Surd, bool); 2]>,
}

impl AlgebraicThreePointForecast {
    /// Classify an independently qualified *closed* finite latent band.
    ///
    /// Disjoint includes exact equality to an excluded endpoint. Contained
    /// is stronger than overlap; overlap does not prove an unknown true
    /// value inside the held band lies within the forecast. None is HOLD.
    pub fn score_closed_latent_band(
        &self,
        held: [f64; 2],
    ) -> Result<Option<HeldBandRelation>, String> {
        if !held[0].is_finite() || !held[1].is_finite() || held[0] > held[1] {
            return Err("Require a finite ordered closed latent observation band".into());
        }
        let Some([(lo, lc), (hi, hc)]) = &self.exact else {
            return Ok(None);
        };
        let [first, last] = held.map(Rat::from_f64);
        let l = lo.cmp_rational(&last);
        let h = hi.cmp_rational(&first);
        use HeldBandRelation::*;
        let out = if l == Ordering::Greater || (l == Ordering::Equal && !lc) {
            BelowSupport
        } else if h == Ordering::Less || (h == Ordering::Equal && !hc) {
            AboveSupport
        } else if endpoint_allows(lo.cmp_rational(&first), *lc, Ordering::Less)
            && endpoint_allows(hi.cmp_rational(&last), *hc, Ordering::Greater)
        {
            ContainedInSupport
        } else {
            OverlapsSupport
        };
        Ok(Some(out))
    }
}

fn endpoint_allows(order: Ordering, closed: bool, inside: Ordering) -> bool {
    order == inside || (closed && order == Ordering::Equal)
}

fn hold(status: &'static str) -> AlgebraicThreePointForecast {
    AlgebraicThreePointForecast {
        status,
        support: None,
        endpoints_attained: None,
        width: None,
        latest_pair_hull_cf: None,
        all_pairs_intersection_cf: None,
        strict_width_gain_vs_all_pairs: None,
        strict_set_gain_vs_all_pairs: None,
        zero_in_support: None,
        exact: None,
    }
}

/// Same eligibility, latent target, curvature cap, and sharp C² envelope as
/// the rational-only issuer. This separate result transports all real roots
/// required by this model; it does not enclose them in binary64 intervals.
pub fn forecast_three_point_curvature_algebraic(
    clock: &ThreePointClock,
    exact_points_qualified: bool,
    curvature_cap: Option<f64>,
    readings: [Option<f64>; 3],
) -> Result<AlgebraicThreePointForecast, String> {
    let p = match prepare_inputs(clock, exact_points_qualified, curvature_cap, readings)? {
        Ok(p) => p,
        Err(reason) => return Ok(hold(reason)),
    };
    let (hi, hc) = match upper_algebraic(&p.a, &p.b, &p.tau, &p.m, &p.x) {
        Ok(v) => v,
        Err(reason) => return Ok(hold(reason)),
    };
    let [x0, x1, x2] = &p.x;
    let reflected = [x0, x1, x2].map(|x| Rat::from_i64(0).sub(x));
    let (lo, lc) = match upper_algebraic(&p.a, &p.b, &p.tau, &p.m, &reflected) {
        Ok((v, c)) => (v.negated(), c),
        Err(reason) => return Ok(hold(reason)),
    };
    let (latest, intersection) = p.pair_controls();
    let outside_lower = lo.cmp_rational(&intersection[0]);
    let outside_upper = hi.cmp_rational(&intersection[1]);
    debug_assert_ne!(outside_lower, Ordering::Less);
    debug_assert_ne!(outside_upper, Ordering::Greater);
    let tighter = outside_lower == Ordering::Greater || outside_upper == Ordering::Less;
    let zero = Rat::from_i64(0);
    let zero_in_support = endpoint_allows(lo.cmp_rational(&zero), lc, Ordering::Less)
        && endpoint_allows(hi.cmp_rational(&zero), hc, Ordering::Greater);

    // Any upper radical is positive, and reflection gives any lower radical
    // a negative coefficient. Width therefore needs no mixed-root arithmetic.
    let mut roots = Vec::with_capacity(2);
    if let Some((plus, r)) = &lo.root {
        debug_assert!(!plus);
        roots.push(r);
    }
    if let Some((plus, r)) = &hi.root {
        debug_assert!(*plus);
        roots.push(r);
    }
    roots.sort_unstable();
    let width = ExactRootSum {
        a_cf: cf(&hi.a.sub(&lo.a)),
        plus_radicands_cf: roots.into_iter().map(cf).collect(),
    };
    Ok(AlgebraicThreePointForecast {
        status: "issued",
        support: Some([lo.encode(), hi.encode()]),
        endpoints_attained: Some([lc, hc]),
        width: Some(width),
        latest_pair_hull_cf: Some(pack(&latest)),
        all_pairs_intersection_cf: Some(pack(&intersection)),
        strict_width_gain_vs_all_pairs: Some(tighter),
        strict_set_gain_vs_all_pairs: Some(tighter || !lc || !hc),
        zero_in_support: Some(zero_in_support),
        exact: Some([(lo, lc), (hi, hc)]),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_three_point_curvature::forecast_three_point_curvature;
    use HeldBandRelation::*;

    fn q(n: i64, d: i64) -> Rat {
        Rat::from_i64(n).div(&Rat::from_i64(d))
    }

    fn e(n: i64, d: i64, sign: i8, r: i64) -> ExactSurd {
        ExactSurd {
            a_cf: cf(&q(n, d)),
            sqrt_sign: sign,
            radicand_cf: cf(&q(r, 1)),
        }
    }

    fn ck(events: [f64; 3]) -> ThreePointClock {
        ThreePointClock {
            event_at_s: events,
            available_at_s: events.map(Some),
            issue_at_s: 0.25,
            target_at_s: 1.,
            bounds_available_at_s: Some(-5.),
            independent_bounds_qualified: true,
            qualified_clock: true,
            ordered_ties: true,
        }
    }

    #[test]
    fn sharp_irrational_endpoints_classify_adjacent_binary64_points_exactly() {
        let c = ck([-2., -1., 0.]);
        let p = forecast_three_point_curvature_algebraic(
            &c,
            true,
            Some(1.),
            [Some(-0.5), Some(0.), Some(0.)],
        )
        .unwrap();
        assert_eq!(p.status, "issued");
        assert_eq!(p.support, Some([e(-1, 1, 0, 0), e(-1, 2, 1, 2)])); // upper = sqrt(2)-1/2
        assert_eq!(p.endpoints_attained, Some([true, false]));
        assert_eq!(p.strict_width_gain_vs_all_pairs, Some(true));
        assert_eq!(
            p.width,
            Some(ExactRootSum {
                a_cf: cf(&q(1, 2)),
                plus_radicands_cf: vec![cf(&q(2, 1))]
            })
        );
        let left = f64::from_bits(0x3fed_413c_ccfe_7799);
        let right = f64::from_bits(0x3fed_413c_ccfe_779a);
        // Exact independent test: compare (x+1/2)^2 with 2.
        let a = Rat::from_f64(left).add(&q(1, 2));
        let b = Rat::from_f64(right).add(&q(1, 2));
        assert!(a.mul(&a) < q(2, 1) && b.mul(&b) > q(2, 1));
        for (band, relation) in [
            ([left, left], ContainedInSupport),
            ([right, right], AboveSupport),
            ([left, right], OverlapsSupport),
            ([-2., -1.], OverlapsSupport),
            ([-1., -1.], ContainedInSupport),
            ([-1., left], ContainedInSupport),
            ([-2., -1.001], BelowSupport),
        ] {
            assert_eq!(p.score_closed_latent_band(band).unwrap(), Some(relation));
        }
        let reflected = forecast_three_point_curvature_algebraic(
            &c,
            true,
            Some(1.),
            [Some(0.5), Some(0.), Some(0.)],
        )
        .unwrap();
        assert_eq!(reflected.support, Some([e(1, 2, -1, 2), e(1, 1, 0, 0)]));
        assert_eq!(
            reflected
                .score_closed_latent_band([-right, -right])
                .unwrap(),
            Some(BelowSupport)
        );
        assert_eq!(
            reflected.score_closed_latent_band([-left, -left]).unwrap(),
            Some(ContainedInSupport)
        );
        assert_eq!(
            forecast_three_point_curvature(&c, true, Some(1.), [Some(-0.5), Some(0.), Some(0.)])
                .unwrap()
                .status,
            "nonrational_exact_endpoint"
        );
    }

    #[test]
    fn two_unrelated_quadratic_fields_remain_exact_separately() {
        let c = ck([-3., -2., 0.]);
        let p = forecast_three_point_curvature_algebraic(
            &c,
            true,
            Some(1.),
            [Some(0.25), Some(0.), Some(0.)],
        )
        .unwrap();
        assert_eq!(p.support, Some([e(7, 4, -1, 10), e(-9, 4, 1, 14)]));
        assert_eq!(p.endpoints_attained, Some([false, false]));
        assert_eq!(
            p.width,
            Some(ExactRootSum {
                a_cf: cf(&q(-4, 1)),
                plus_radicands_cf: vec![cf(&q(10, 1)), cf(&q(14, 1))]
            })
        );
        assert_eq!(p.zero_in_support, Some(true));
        assert_eq!(p.latest_pair_hull_cf, Some([cf(&q(-3, 2)), cf(&q(3, 2))]));
        assert_eq!(
            p.score_closed_latent_band([-1.41, 1.49]).unwrap(),
            Some(ContainedInSupport)
        );
        assert_eq!(
            p.score_closed_latent_band([-1.42, -1.415]).unwrap(),
            Some(BelowSupport)
        );
        assert_eq!(
            p.score_closed_latent_band([1.493, 1.5]).unwrap(),
            Some(AboveSupport)
        );
    }

    #[test]
    fn rational_legacy_results_and_open_closed_flags_match_on_admissible_cases() {
        for (events, values, m) in [
            ([-2., -1., 0.], [1., 1., 1.], 1.),
            ([-2., -1., 0.], [-0.75, 0., 0.], 1.),
            ([-2., -1., 0.], [-1., 0., 0.], 1.),
            ([-2., -1., 0.], [1., 0., 0.], 1.),
            ([-4., -1., 0.], [1., 1., 1.], 1.),
            ([-4., -1., 0.], [-4., -1., 0.], 0.),
            ([-2., -1., 0.], [2., 0., 0.], 1.),
        ] {
            let c = ck(events);
            let a = forecast_three_point_curvature_algebraic(&c, true, Some(m), values.map(Some))
                .unwrap();
            let r = forecast_three_point_curvature(&c, true, Some(m), values.map(Some)).unwrap();
            assert_eq!(r.status, a.status);
            assert_eq!(
                r.support_cf,
                a.support.map(|xs| xs.map(|x| {
                    assert_eq!(x.sqrt_sign, 0);
                    assert_eq!(x.radicand_cf, cf(&q(0, 1)));
                    x.a_cf
                }))
            );
            assert_eq!(
                r.width_cf,
                a.width.map(|x| {
                    assert!(x.plus_radicands_cf.is_empty());
                    x.a_cf
                })
            );
            assert_eq!(r.endpoints_attained, a.endpoints_attained);
            assert_eq!(r.zero_in_support, a.zero_in_support);
            assert_eq!(r.all_pairs_intersection_cf, a.all_pairs_intersection_cf);
        }
        let c = ck([-2., -1., 0.]);
        let a =
            forecast_three_point_curvature_algebraic(&c, true, Some(1.), [Some(1.); 3]).unwrap();
        assert_eq!(
            a.score_closed_latent_band([0., 0.]).unwrap(),
            Some(BelowSupport)
        );
        assert_eq!(
            a.score_closed_latent_band([2., 2.]).unwrap(),
            Some(AboveSupport)
        );
        assert_eq!(
            a.score_closed_latent_band([0., 2.]).unwrap(),
            Some(OverlapsSupport)
        );
        assert_eq!(a.zero_in_support, Some(false));
        let a =
            forecast_three_point_curvature_algebraic(&c, true, Some(0.), [Some(1.); 3]).unwrap();
        assert_eq!(
            a.score_closed_latent_band([1., 1.]).unwrap(),
            Some(ContainedInSupport)
        );
    }

    #[test]
    fn rational_offset_can_far_exceed_the_root_without_cancelling_width() {
        let c = ck([-3., -2., 0.]);
        let m = f64::from_bits(1);
        let center = f64::from_bits(0x6000_0000_0000_0000);
        let next = f64::from_bits(center.to_bits() + 1);
        let p =
            forecast_three_point_curvature_algebraic(&c, true, Some(m), [Some(center); 3]).unwrap();
        assert_eq!(p.status, "issued");
        assert_eq!(p.endpoints_attained, Some([false, false]));
        assert_eq!(
            p.score_closed_latent_band([center, center]).unwrap(),
            Some(ContainedInSupport)
        );
        assert_eq!(
            p.score_closed_latent_band([next, next]).unwrap(),
            Some(AboveSupport)
        );
        assert_eq!(p.width.unwrap().plus_radicands_cf.len(), 2);
    }

    #[test]
    fn abstention_does_not_substitute_a_numeric_bound_or_accept_bad_scoring_bands() {
        let mut c = ck([-2., -1., 0.]);
        c.available_at_s[2] = None;
        let p =
            forecast_three_point_curvature_algebraic(&c, true, Some(f64::NAN), [Some(f64::NAN); 3])
                .unwrap();
        assert_eq!(p, hold("point_not_available_at_issue"));
        assert_eq!(p.score_closed_latent_band([0., 1.]).unwrap(), None);
        for bad in [[f64::NAN, 0.], [0., f64::INFINITY], [1., 0.]] {
            assert!(p.score_closed_latent_band(bad).is_err());
        }
    }
}
