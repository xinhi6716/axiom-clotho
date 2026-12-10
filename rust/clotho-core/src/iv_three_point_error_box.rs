//! Lift the three-point C² forecast to a hard Cartesian set of *signed*
//! report-minus-latent errors. The future quantity is a latent point on one
//! qualifying undisturbed trace, not a future raw report or a confidence band.
//!
//! For spans a,b,tau>0, let S = (x2-x1)/b - (x1-x0)/a and
//! P = x2 + tau*(x2-x1)/b. Feasible pasts satisfy |S| <= M*(a+b)/2.
//! For fixed true points the future upper limit is P plus a nondecreasing
//! function of S. Starting from (hi0,lo1,hi2) maximizes both P and S before
//! this strip is imposed. To reduce S by one unit, moving x0 down, x1 up,
//! or x2 down costs respectively 0, tau*a/(a+b), b+tau in P. Buying the
//! necessary reduction in this strictly increasing cost order minimizes the
//! loss of P. The resulting point maximizes P and S simultaneously over
//! the entire feasible box; an eight-corner-only check can miss this point.
//! For a lower limit reflect all three intervals and negate the upper result.
//!
//! Taking the fixed-triple attainment bit at the selected optimizer is also
//! sharp: if that upper limit is open, the optimal S is at or below the
//! fixed-triple continuity threshold. No other feasible past has larger S;
//! any that ties the same numerical upper bound therefore cannot attain it
//! either. The analogous lower statement follows by reflection. Convexity
//! of the feasible curves and boxes fills the interval between its limits.

use crate::{
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
    iv_three_point_curvature::{pair_hull, upper_exact_points, ThreePointClock},
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ThreePointErrorBoxForecast {
    pub status: &'static str,
    pub support_cf: Option<[Exact; 2]>,
    pub endpoints_attained: Option<[bool; 2]>,
    pub width_cf: Option<Exact>,
    /// Closed control using all three pairs, each with its own admissible trajectory.
    pub all_pairs_intersection_cf: Option<[Exact; 2]>,
    pub strict_width_gain_vs_all_pairs: Option<bool>,
    pub strict_set_gain_vs_all_pairs: Option<bool>,
    pub zero_in_support: Option<bool>,
    /// An attainable *past triple* for each extremal problem (lower, upper).
    /// These are not future trajectory witnesses for open limits.
    pub extremal_true_points_cf: Option<[[Exact; 3]; 2]>,
}

fn hold(status: &'static str) -> ThreePointErrorBoxForecast {
    ThreePointErrorBoxForecast {
        status,
        support_cf: None,
        endpoints_attained: None,
        width_cf: None,
        all_pairs_intersection_cf: None,
        strict_width_gain_vs_all_pairs: None,
        strict_set_gain_vs_all_pairs: None,
        zero_in_support: None,
        extremal_true_points_cf: None,
    }
}

fn neg(x: &Rat) -> Rat {
    Rat::from_i64(0).sub(x)
}

fn reflect(box_: &[[Rat; 2]; 3]) -> [[Rat; 2]; 3] {
    std::array::from_fn(|i| [neg(&box_[i][1]), neg(&box_[i][0])])
}

fn contrast(x: &[Rat; 3], a: &Rat, b: &Rat) -> Rat {
    x[2].sub(&x[1]).div(b).sub(&x[1].sub(&x[0]).div(a))
}

// a,b>0, H = M*(a+b)/2 >= 0, and all boxes closed and ordered.
fn upper_world(box_: &[[Rat; 2]; 3], a: &Rat, b: &Rat, h: &Rat) -> Option<[Rat; 3]> {
    let zero = Rat::from_i64(0);
    let one = Rat::from_i64(1);
    let wa = one.div(a);
    let wb = one.div(b);
    let weights = [wa.clone(), wa.add(&wb), wb];
    let mut x = [box_[0][1].clone(), box_[1][0].clone(), box_[2][1].clone()];
    let s = contrast(&x, a, b);
    if s < neg(h) {
        return None;
    }
    let mut need = s.sub(h);
    for i in 0..3 {
        if need <= zero {
            break;
        }
        let capacity = box_[i][1].sub(&box_[i][0]).mul(&weights[i]);
        let spent = std::cmp::min(need.clone(), capacity);
        let movement = spent.div(&weights[i]);
        x[i] = if i == 1 {
            x[i].add(&movement)
        } else {
            x[i].sub(&movement)
        };
        need = need.sub(&spent);
    }
    if need > zero {
        None
    } else {
        Some(x)
    }
}

// The two-point extrapolation has negative weight on the earlier point and
// positive weight on the later point. Each closed pair hull may use a
// different latent realization, so their intersection is an outer control.
fn pair_control(box_: &[[Rat; 2]; 3], t: &[Rat; 3], target: &Rat, m: &Rat) -> [Rat; 2] {
    let [mut out, second, third] = [(0, 1), (0, 2), (1, 2)].map(|(i, j)| {
        let h = t[j].sub(&t[i]);
        let tau = target.sub(&t[j]);
        let [lo, _] = pair_hull(&h, &tau, m, &box_[i][1], &box_[j][0]);
        let [_, hi] = pair_hull(&h, &tau, m, &box_[i][0], &box_[j][1]);
        [lo, hi]
    });
    for [lo, hi] in [second, third] {
        if lo > out[0] {
            out[0] = lo;
        }
        if hi < out[1] {
            out[1] = hi;
        }
    }
    out
}

/// Rational limits and feasible conditioning pasts before transport encoding.
/// Used by the Cartesian and shared-offset forecasts without binary64 round trips.
pub(crate) struct ErrorBoxProjection {
    pub(crate) bounds: [Rat; 2],
    pub(crate) attained: [bool; 2],
    pub(crate) worlds: [[Rat; 3]; 2],
}

/// Internal sharp rational solver. Inputs have already been qualified and
/// converted: a,b,tau>0, M>=0, and each point interval is closed and ordered.
pub(crate) fn project_error_box(
    box_: &[[Rat; 2]; 3],
    a: &Rat,
    b: &Rat,
    tau: &Rat,
    m: &Rat,
) -> Result<ErrorBoxProjection, &'static str> {
    let h = m.mul(&a.add(b)).div(&Rat::from_i64(2));
    let upper = upper_world(box_, a, b, &h).ok_or("incompatible_error_box")?;
    let reflected = upper_world(&reflect(box_), a, b, &h).ok_or("incompatible_error_box")?;
    let (hi, hi_attained) = upper_exact_points(a, b, tau, m, &upper)?;
    let (minus_lo, lo_attained) = upper_exact_points(a, b, tau, m, &reflected)?;
    Ok(ErrorBoxProjection {
        bounds: [neg(&minus_lo), hi],
        attained: [lo_attained, hi_attained],
        worlds: [reflected.map(|x| neg(&x)), upper],
    })
}

/// Both error endpoints and each reading are in the same signal unit. A
/// false Cartesian declaration (including shared but unresolved drift) is
/// not permission to replace a coupled set by a product. The hard cap is in
/// signal units/s². Only rationally representable pairs of limits are issued.
pub fn forecast_three_point_error_box(
    clock: &ThreePointClock,
    cartesian_errors_qualified: bool,
    curvature_cap: Option<f64>,
    readings: [Option<f64>; 3],
    signed_errors: [Option<[f64; 2]>; 3],
) -> Result<ThreePointErrorBoxForecast, String> {
    if let Some(reason) = clock.hold_reason()? {
        return Ok(hold(reason));
    }
    if !cartesian_errors_qualified {
        return Ok(hold("unqualified_cartesian_errors"));
    }
    let (Some(cap), [Some(e0), Some(e1), Some(e2)]) = (curvature_cap, signed_errors)
    else { return Ok(hold("missing_hard_bounds")); };
    let e = [e0, e1, e2];
    if !cap.is_finite()
        || cap < 0.
        || e.iter()
            .any(|p| !p[0].is_finite() || !p[1].is_finite() || p[0] > p[1])
    {
        return Err("Require finite nonnegative M and finite ordered signed-error boxes".into());
    }
    let [Some(y0), Some(y1), Some(y2)] = readings else { return Ok(hold("missing_point_reading")); };
    let y = [y0, y1, y2];
    if !y.iter().all(|p| p.is_finite()) {
        return Err("Visible readings must be finite".into());
    }
    let r = Rat::from_f64;
    // Exact conversion BEFORE subtracting: finite binary64 inputs can have
    // a difference which overflows or rounds if evaluated in binary64.
    let box_: [[Rat; 2]; 3] = std::array::from_fn(|i| {
        let yi = r(y[i]);
        [yi.sub(&r(e[i][1])), yi.sub(&r(e[i][0]))]
    });
    let [t0, t1, t2] = clock.event_at_s.map(r);
    let a = t1.sub(&t0);
    let b = t2.sub(&t1);
    let tau = r(clock.target_at_s).sub(&t2);
    let m = r(cap);
    let q = match project_error_box(&box_, &a, &b, &tau, &m) {
        Ok(q) => q,
        Err(reason) => return Ok(hold(reason)),
    };
    let [lo, hi] = q.bounds;
    let [lo_attained, hi_attained] = q.attained;
    let all = pair_control(&box_, &[t0, t1, t2], &r(clock.target_at_s), &m);
    debug_assert!(lo >= all[0] && hi <= all[1] && lo <= hi);
    let width = hi.sub(&lo);
    let gain = width < all[1].sub(&all[0]);
    let zero = Rat::from_i64(0);
    let zero_member =
        (lo < zero || (lo_attained && lo == zero)) && (hi > zero || (hi_attained && hi == zero));
    Ok(ThreePointErrorBoxForecast {
        status: "issued",
        support_cf: Some([cf(&lo), cf(&hi)]),
        endpoints_attained: Some([lo_attained, hi_attained]),
        width_cf: Some(cf(&width)),
        all_pairs_intersection_cf: Some(all.map(|v| cf(&v))),
        strict_width_gain_vs_all_pairs: Some(gain),
        strict_set_gain_vs_all_pairs: Some(gain || !lo_attained || !hi_attained),
        zero_in_support: Some(zero_member),
        extremal_true_points_cf: Some(q.worlds.map(|row| row.map(|v| cf(&v)))),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clock() -> ThreePointClock {
        ThreePointClock {
            event_at_s: [-2., -1., 0.],
            available_at_s: [Some(-2.), Some(-1.), Some(0.)],
            issue_at_s: 0.,
            target_at_s: 1.,
            bounds_available_at_s: Some(-3.),
            independent_bounds_qualified: true,
            qualified_clock: true,
            ordered_ties: true,
        }
    }
    fn q(n: i64, d: i64) -> Rat {
        Rat::from_i64(n).div(&Rat::from_i64(d))
    }
    fn eqs(n: i64) -> Exact {
        cf(&q(n, 1))
    }
    fn run(m: f64, y: [f64; 3], e: [[f64; 2]; 3]) -> ThreePointErrorBoxForecast {
        forecast_three_point_error_box(&clock(), true, Some(m), y.map(Some), e.map(Some)).unwrap()
    }
    #[test]
    fn affine_strip_intersection_can_have_no_original_corner_at_optimum() {
        // Every original cube vertex consistent with affine data is constant.
        // But the edge/plane intersections below attain twice that range.
        let out = run(0., [0.; 3], [[-1., 1.]; 3]);
        assert_eq!(out.status, "issued");
        assert_eq!(out.support_cf, Some([eqs(-2), eqs(2)]));
        assert_eq!(out.width_cf, Some(eqs(4)));
        assert_eq!(out.endpoints_attained, Some([true, true]));
        assert_eq!(
            out.extremal_true_points_cf,
            Some([[1, 0, -1].map(eqs), [-1, 0, 1].map(eqs)])
        );
    }
    #[test]
    fn equal_numerical_bounds_can_have_different_continuity_bits() {
        let left = run(1., [0.; 3], [[0., 0.75], [0., 0.], [0., 0.]]);
        let wider = run(1., [0.; 3], [[-0.25, 0.75], [0., 0.], [0., 0.]]);
        assert_eq!(left.support_cf, Some([eqs(-1), eqs(1)]));
        assert_eq!(left.support_cf, wider.support_cf);
        assert_eq!(left.endpoints_attained, Some([true, false]));
        assert_eq!(wider.endpoints_attained, Some([true, true]));
        let offset = run(1., [2., 1., 2.], [[1., 1.], [0., 0.], [1., 1.]]);
        assert_eq!(offset.support_cf, Some([eqs(0), eqs(2)]));
        assert_eq!(offset.endpoints_attained, Some([false, false]));
    }
    #[test]
    fn three_nonzero_width_signed_reports_beat_the_closed_all_pairs_control() {
        let out = run(
            1.,
            [0.; 3],
            [[13. / 16., 7. / 8.], [-1. / 16., 0.], [-1. / 16., 0.]],
        );
        assert_eq!(out.status, "issued");
        assert_eq!(out.support_cf, Some([cf(&q(-17, 16)), cf(&q(7, 8))]));
        assert_eq!(
            out.all_pairs_intersection_cf,
            Some([cf(&q(-17, 16)), cf(&q(9, 8))])
        );
        assert_eq!(out.width_cf, Some(cf(&q(31, 16))));
        assert_eq!(out.endpoints_attained, Some([true, false]));
        assert_eq!(
            out.extremal_true_points_cf,
            Some([
                [cf(&q(-7, 8)), cf(&q(1, 16)), eqs(0)],
                [cf(&q(-13, 16)), eqs(0), cf(&q(1, 16))]
            ])
        );
        assert_eq!(out.strict_width_gain_vs_all_pairs, Some(true));
        assert_eq!(out.zero_in_support, Some(true));
        let exact = run(1., [1.; 3], [[0., 0.]; 3]);
        assert_eq!(exact.strict_width_gain_vs_all_pairs, Some(false));
        assert_eq!(exact.strict_set_gain_vs_all_pairs, Some(true));
        assert_eq!(exact.zero_in_support, Some(false));
    }
    #[test]
    fn hold_or_reject_is_not_an_outer_box_with_fabricated_corners() {
        for (p, reason) in [
            (
                run(0., [2., 0., 0.], [[0., 0.]; 3]),
                "incompatible_error_box",
            ),
            (
                run(1., [-0.5, 0., 0.], [[0., 0.]; 3]),
                "nonrational_exact_endpoint",
            ),
            (
                forecast_three_point_error_box(
                    &clock(),
                    false,
                    Some(f64::NAN),
                    [None; 3],
                    [None; 3],
                )
                .unwrap(),
                "unqualified_cartesian_errors",
            ),
            (
                forecast_three_point_error_box(&clock(), true, None, [None; 3], [None; 3]).unwrap(),
                "missing_hard_bounds",
            ),
            (
                forecast_three_point_error_box(
                    &clock(),
                    true,
                    Some(1.),
                    [None; 3],
                    [Some([0., 0.]); 3],
                )
                .unwrap(),
                "missing_point_reading",
            ),
        ] {
            assert_eq!(p, hold(reason));
        }
        assert!(forecast_three_point_error_box(
            &clock(),
            true,
            Some(1.),
            [Some(0.); 3],
            [Some([1., 0.]); 3]
        )
        .is_err());
    }
    #[test]
    fn exact_span_formation_survives_binary64_overflow_and_underflow() {
        let mut c = clock();
        c.event_at_s = [-f64::MAX, 0., f64::MAX / 2.];
        c.available_at_s = c.event_at_s.map(Some);
        c.issue_at_s = c.event_at_s[2];
        c.target_at_s = f64::MAX;
        let o = forecast_three_point_error_box(
            &c,
            true,
            Some(0.),
            [Some(f64::MAX); 3],
            [Some([-f64::MAX, -f64::MAX]); 3],
        )
        .unwrap();
        let z = Rat::from_f64(f64::MAX);
        let v = cf(&z.add(&z));
        assert_eq!(o.support_cf, Some([v.clone(), v]));
        let t = f64::from_bits(1);
        c.event_at_s = [-t, 0., t];
        c.available_at_s = c.event_at_s.map(Some);
        c.issue_at_s = t;
        c.target_at_s = 2. * t;
        let o =
            forecast_three_point_error_box(&c, true, Some(0.), [Some(0.); 3], [Some([-t, t]); 3])
                .unwrap();
        assert_eq!(
            o.support_cf,
            Some([cf(&Rat::from_f64(-2. * t)), cf(&Rat::from_f64(2. * t))])
        );
    }

    // Independent geometric control: enumerate original cube corners, then
    // intersect all twelve coordinate edges with each of the two strip planes.
    // Linear objectives attain their maxima among these vertices (also for
    // lower-dimensional boxes). No cost ordering enters this enumeration.
    fn vertices(box_: &[[Rat; 2]; 3], a: &Rat, b: &Rat, h: &Rat) -> Vec<[Rat; 3]> {
        let mut out = Vec::new();
        let lower = neg(h);
        for mask in 0..8 {
            let x: [Rat; 3] = std::array::from_fn(|i| box_[i][(mask >> i) & 1].clone());
            let s = contrast(&x, a, b);
            if s >= lower && s <= *h {
                out.push(x.clone());
            }
            for i in 0..3 {
                if ((mask >> i) & 1) != 0 || box_[i][0] == box_[i][1] {
                    continue;
                }
                let mut other = x.clone();
                other[i] = box_[i][1].clone();
                let ds = contrast(&other, a, b).sub(&s);
                for cut in [&lower, h] {
                    let u = cut.sub(&s).div(&ds);
                    if u < q(0, 1) || u > q(1, 1) {
                        continue;
                    }
                    let mut p = x.clone();
                    p[i] = x[i].add(&other[i].sub(&x[i]).mul(&u));
                    out.push(p);
                }
            }
        }
        out
    }
    #[test]
    fn independent_clipped_vertices_agree_on_both_simultaneous_maxima() {
        let mut saw = [false; 2];
        for seed in 0_i64..90 {
            let a = q(1 + seed % 3, 2);
            let b = q(1 + (seed / 3) % 5, 4);
            let tau = q(1 + (seed / 5) % 3, 3);
            let cap = q(seed % 4, 2);
            let h = cap.mul(&a.add(&b)).div(&q(2, 1));
            let bx: [[Rat; 2]; 3] = std::array::from_fn(|i| {
                let k = i as i64;
                let off = (seed * (5 + 2 * k) + 3 * k) % 13 - 6;
                [q(off, 3), q(off + (seed * (1 + k) + k) % 5, 3)]
            });
            for box_ in [bx.clone(), reflect(&bx)] {
                let verts = vertices(&box_, &a, &b, &h);
                let best = upper_world(&box_, &a, &b, &h);
                assert_eq!(best.is_none(), verts.is_empty());
                saw[usize::from(best.is_some())] = true;
                if let Some(best) = best {
                    let p = |x: &[Rat; 3]| x[2].add(&tau.mul(&x[2].sub(&x[1])).div(&b));
                    assert_eq!(
                        Some(contrast(&best, &a, &b)),
                        verts.iter().map(|v| contrast(v, &a, &b)).max()
                    );
                    assert_eq!(Some(p(&best)), verts.iter().map(p).max());
                    assert!(best
                        .iter()
                        .enumerate()
                        .all(|(i, v)| v >= &box_[i][0] && v <= &box_[i][1]));
                }
            }
        }
        assert_eq!(saw, [true, true]);
    }
}
