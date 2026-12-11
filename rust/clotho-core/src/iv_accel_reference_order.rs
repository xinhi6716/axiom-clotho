//! Prospective minimax design over six signed three-reference orders and a
//! *finite, exhaustively declared joint* set of reachable acquisition clocks.
//! A hard bound on an a.e. second derivative is not a constant quadratic.
use crate::{
    iv_common_decay_contrast::{f, Fraction},
    iv_drift_center::{design_kernel, transfer_weights},
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};
use std::collections::BTreeSet;

const ORDERS: [&str; 6] = ["AAB", "ABA", "ABB", "BAA", "BAB", "BBA"];
pub const MAX_TIMINGS: usize = 64;
fn n(i: i64) -> Rat {
    Rat::from_i64(i)
}
fn abs(v: &Rat) -> Rat {
    if *v < n(0) {
        n(0).sub(v)
    } else {
        v.clone()
    }
}

#[derive(Debug)]
pub struct Witness {
    pub ticks: [i64; 4],
    pub weights_cf: [Exact; 3],
    pub noise_radius_cf: Exact,
    pub kernel_l1_cf: Exact,
    pub signed_kernel_integral_cf: Exact,
    pub drift_radius_cf: Exact,
    /// Errors in the three reports that attain the upper latent correction.
    pub upper_anchor_errors_cf: [Exact; 3],
    /// [left tick, right tick, acceleration] for the upper latent correction.
    pub upper_accelerations_cf: Vec<[Exact; 3]>,
}
#[derive(Debug)]
pub struct Order {
    pub code: &'static str,
    pub worst_radius_cf: Exact,
    pub worst_check_radius_cf: Exact,
    pub tied_worst_tuples: usize,
    pub worst: Witness,
    /// Different, *restricted* model; this may be smaller than the sharp radius.
    pub constant_curvature_only_worst_radius_cf: Exact,
    pub constant_curvature_only_worst_ticks: [i64; 4],
}
#[derive(Debug)]
pub struct Plan {
    pub minimizers: Vec<&'static str>,
    pub constant_curvature_only_minimizers: Vec<&'static str>,
    pub orders: Vec<Order>,
}
struct Score {
    l1: Rat,
    signed: Rat,
    noise: Rat,
    weights: [Rat; 3],
    segments: Vec<(Rat, Rat, i64)>,
    ticks: [i64; 4],
    radius: Rat,
}
/// `levels=[A,B,target]` are attained reference levels. `errors` are symmetric
/// independent hard radii by acquisition slot (not by A/B label). All orders use
/// the exact same finite support, fixed before taking any anchor measurement.
pub fn plan(
    levels: [Fraction; 3],
    reachable_ticks: &[[i64; 4]],
    errors: [Fraction; 3],
    check_error: Fraction,
    acceleration: Fraction,
) -> Result<Plan, &'static str> {
    let (a, b, c) = (f(levels[0])?, f(levels[1])?, f(levels[2])?);
    let e = [f(errors[0])?, f(errors[1])?, f(errors[2])?];
    let ce = f(check_error)?;
    let k = f(acceleration)?;
    if !(a < n(0) && b > n(0) && a < c && c < b) {
        return Err("require attained A<0<B and a strict interior target");
    }
    if e.iter().any(|v| *v < n(0)) || ce < n(0) || k < n(0) {
        return Err("error radii and acceleration bound must be nonnegative");
    }
    if reachable_ticks.is_empty() || reachable_ticks.len() > MAX_TIMINGS {
        return Err("require 1..64 attainable joint timestamp tuples");
    }
    let times: BTreeSet<_> = reachable_ticks.iter().copied().collect();
    if times.len() != reachable_ticks.len()
        || times.iter().any(|t| t.windows(2).any(|v| v[0] >= v[1]))
    {
        return Err("duplicate timing tuple or non-strict chronology");
    }
    let mut ranks = Vec::new();
    for code in ORDERS {
        let levels: [Rat; 4] = std::array::from_fn(|i| {
            if i == 3 {
                c.clone()
            } else if code.as_bytes()[i] == b'A' {
                a.clone()
            } else {
                b.clone()
            }
        });
        let mut worst: Option<Score> = None;
        let mut worst_count = 0;
        let mut restricted: Option<(Rat, [i64; 4])> = None;
        for &ticks in &times {
            let t = ticks.map(n);
            let w = transfer_weights(&levels, &t)
                .ok_or("internal: degenerate repeated-level design")?;
            let (l1, signed, segments) = design_kernel(&t, &w);
            let noise = (0..3).fold(n(0), |sum, i| sum.add(&abs(&w[i]).mul(&e[i])));
            let radius = noise.add(&k.mul(&l1));
            let shortcut = noise.add(&k.mul(&abs(&signed)));
            // Optimize the two terms on a *single* reachable tuple. BTreeSet makes
            // the chosen tied witness deterministic, independent of input order.
            if restricted.as_ref().map_or(true, |r| shortcut > r.0) {
                restricted = Some((shortcut, ticks));
            }
            match &worst {
                Some(old) if radius < old.radius => {}
                Some(old) if radius == old.radius => {
                    worst_count += 1;
                }
                _ => {
                    worst_count = 1;
                    worst = Some(Score {
                        l1,
                        signed,
                        noise,
                        weights: w,
                        segments,
                        ticks,
                        radius,
                    });
                }
            }
        }
        let z = worst.ok_or("empty timing support")?;
        let (shortcut, shortcut_t) = restricted.ok_or("empty timing support")?;
        let order = Order {
            code,
            worst_radius_cf: cf(&z.radius),
            worst_check_radius_cf: cf(&z.radius.add(&ce)),
            tied_worst_tuples: worst_count,
            constant_curvature_only_worst_radius_cf: cf(&shortcut),
            constant_curvature_only_worst_ticks: shortcut_t,
            worst: Witness {
                ticks: z.ticks,
                weights_cf: std::array::from_fn(|i| cf(&z.weights[i])),
                noise_radius_cf: cf(&z.noise),
                kernel_l1_cf: cf(&z.l1),
                signed_kernel_integral_cf: cf(&z.signed),
                drift_radius_cf: cf(&k.mul(&z.l1)),
                upper_accelerations_cf: z
                    .segments
                    .iter()
                    .map(|(l, r, s)| [cf(l), cf(r), cf(&k.mul(&n(*s)))])
                    .collect(),
                upper_anchor_errors_cf: std::array::from_fn(|i| {
                    cf(&if z.weights[i] > n(0) {
                        n(0).sub(&e[i])
                    } else if z.weights[i] < n(0) {
                        e[i].clone()
                    } else {
                        n(0)
                    })
                }),
            },
        };
        ranks.push((z.radius, shortcut, order));
    }
    let best = ranks.iter().map(|r| &r.0).min().unwrap();
    let restricted_best = ranks.iter().map(|r| &r.1).min().unwrap();
    let minimizers = ranks
        .iter()
        .filter(|r| r.0 == *best)
        .map(|r| r.2.code)
        .collect();
    let constant_curvature_only_minimizers = ranks
        .iter()
        .filter(|r| r.1 == *restricted_best)
        .map(|r| r.2.code)
        .collect();
    Ok(Plan {
        minimizers,
        constant_curvature_only_minimizers,
        orders: ranks.into_iter().map(|r| r.2).collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    const X: [Fraction; 3] = [[-1, 1], [1, 1], [0, 1]];
    const E: [Fraction; 3] = [[1, 1]; 3];
    const T: [i64; 4] = [0, 1, 2, 3];
    fn ex(a: i64, b: i64) -> Exact {
        cf(&f([a, b]).unwrap())
    }
    fn row<'a>(p: &'a Plan, s: &str) -> &'a Order {
        p.orders.iter().find(|r| r.code == s).unwrap()
    }
    fn run(t: &[[i64; 4]], k: Fraction) -> Plan {
        plan(X, t, E, [1, 1], k).unwrap()
    }
    #[test]
    fn exact_reversal_not_quadratic_optimization() {
        let z = run(&[T], [3, 1]);
        assert_eq!(z.minimizers, ["ABA", "BAB"]);
        assert_eq!(z.constant_curvature_only_minimizers, ["ABB", "BAA"]);
        let a = row(&z, "ABA");
        let b = row(&z, "BAA");
        assert_eq!(a.worst_radius_cf, ex(31, 4));
        assert_eq!(a.worst_check_radius_cf, ex(35, 4));
        assert_eq!(b.worst_radius_cf, ex(17, 2));
        assert_eq!(b.constant_curvature_only_worst_radius_cf, ex(13, 2));
        assert_eq!(b.worst.kernel_l1_cf, ex(7, 6));
        assert_eq!(b.worst.signed_kernel_integral_cf, ex(1, 2));
        assert_eq!(b.worst.weights_cf, [ex(1, 2), ex(-2, 1), ex(5, 2)]);
        assert_eq!(
            b.worst.upper_anchor_errors_cf,
            [ex(-1, 1), ex(1, 1), ex(-1, 1)]
        );
        assert_eq!(
            b.worst.upper_accelerations_cf[1],
            [ex(1, 1), ex(4, 3), ex(-3, 1)]
        );
        assert_eq!(
            b.worst.upper_accelerations_cf[2],
            [ex(4, 3), ex(2, 1), ex(3, 1)]
        );
    }
    #[test]
    fn retains_all_ties_at_distinct_crossings() {
        assert_eq!(
            run(&[T], [2, 1]).constant_curvature_only_minimizers,
            ["ABA", "ABB", "BAA", "BAB"]
        );
        assert_eq!(run(&[T], [30, 7]).minimizers, ["ABA", "ABB", "BAA", "BAB"]);
        assert_eq!(run(&[T], [400, 100]).minimizers, ["ABA", "BAB"]);
        assert_eq!(run(&[T], [6, 1]).minimizers, ["ABB", "BAA"]);
    }
    #[test]
    fn maximizes_noise_plus_drift_on_a_single_reachable_tuple() {
        let u = [0, 1, 3, 4];
        let a = run(&[u, T], [3, 1]);
        let b = run(&[T, u], [3, 1]);
        let abb = row(&a, "ABB");
        // Max-noise plus max-drift is 39/4, but those two extremes occur at different tuples.
        assert_eq!(abb.worst_radius_cf, ex(17, 2));
        assert_eq!(abb.worst.ticks, T);
        assert_eq!(row(&a, "ABA").worst_radius_cf, ex(59, 6));
        assert_eq!(row(&a, "ABA").worst.ticks, u);
        assert_eq!(a.minimizers, ["ABB", "BAA"]);
        assert_eq!(b.minimizers, a.minimizers);
        assert_eq!(row(&b, "ABB").worst.ticks, abb.worst.ticks);
        // With K=4 the sharp and restricted worst tuples themselves differ.
        let c = run(&[T, u], [4, 1]);
        let b = row(&c, "BAA");
        assert_eq!(b.worst_radius_cf, ex(59, 6));
        assert_eq!(b.worst.ticks, u);
        assert_eq!(b.constant_curvature_only_worst_radius_cf, ex(7, 1));
        assert_eq!(b.constant_curvature_only_worst_ticks, T);
    }
    #[test]
    fn translates_origin_scales_acceleration_and_breaks_witness_ties_lexically() {
        let p = run(&[[1, 2, 3, 4], T], [3, 1]);
        for r in p.orders {
            assert_eq!(r.worst.ticks, T);
            assert_eq!(r.tied_worst_tuples, 2);
        }
        let t = [i64::MIN, i64::MIN + 2, i64::MIN + 4, i64::MIN + 6];
        let z = run(&[t], [3, 4]);
        assert_eq!(row(&z, "BAA").worst_radius_cf, ex(17, 2));
        let zero = run(&[[i64::MIN, -1, 0, i64::MAX]], [0, 1]);
        assert!(zero
            .orders
            .iter()
            .all(|r| r.worst.drift_radius_cf == ex(0, 1)));
    }
    #[test]
    fn asymmetric_design_replays_the_full_forecast_without_observations() {
        let levels = [[-2, 1], [3, 1], [1, 3]];
        let t = [-2, 4, 7, 13];
        let e = [[4, 1], [1, 5], [6, 2]];
        let k = [5, 7];
        let p = plan(levels, &[t], e, [2, 3], k).unwrap();
        for o in p.orders {
            let x = std::array::from_fn(|i| {
                if i == 3 {
                    levels[2]
                } else {
                    levels[usize::from(o.code.as_bytes()[i] == b'B')]
                }
            });
            let band = std::array::from_fn(|i| {
                let h = if i == 3 { [2, 3] } else { e[i] };
                [[-h[0], h[1]], h]
            });
            let z = crate::iv_drift_center::forecast(x, t, [[0, 1]; 3], band, k)
                .unwrap()
                .unwrap();
            assert_eq!(z.latent[1], o.worst_radius_cf);
            assert_eq!(z.raw[1], o.worst_check_radius_cf);
            assert_eq!(z.witnesses[1].accelerations, o.worst.upper_accelerations_cf);
        }
    }
    #[test]
    fn rejects_nonqualified_geometry_and_support_even_before_scoring() {
        assert!(plan(X, &[], E, [0, 1], [0, 1]).is_err());
        assert!(plan(X, &[T, T], E, [0, 1], [0, 1]).is_err());
        assert!(plan(X, &[[0, 1, 1, 4]], E, [0, 1], [0, 1]).is_err());
        assert!(plan(X, &[T; 65], E, [0, 1], [0, 1]).is_err());
        assert!(plan([[0, 1], [2, 1], [1, 1]], &[T], E, [0, 1], [0, 1]).is_err());
        assert!(plan([[-1, 1], [1, 1], [1, 1]], &[T], E, [0, 1], [0, 1]).is_err());
        assert!(plan(X, &[T], E, [0, 1], [-1, 2]).is_err());
        assert!(plan(X, &[T], [[1, 1], [0, 0], [1, 1]], [0, 1], [0, 1]).is_err());
    }
}
