//! Protect one independently registered signed adjacent operating decision.
//! Use the same gain/offset across the two knots. The threshold is in absolute
//! current units (not |I|). Equality is a drop; non-drop is strictly below it.
use super::{band, cf, minimize, n, q, Band, Exact, Fraction, Knot, Rat, ResultSet};

#[derive(Debug)]
pub struct Report {
    pub status: &'static str,
    pub truth_decision: &'static str,
    pub truth_drop_cf: [Exact; 2],
    pub unrestricted_weight_cf: Exact,
    pub unrestricted_regret_cf: Exact,
    pub weight_support_cf: Option<[Exact; 2]>,
    pub weight_endpoint_included: Option<[bool; 2]>,
    pub infimum_weight_cf: Option<Exact>,
    pub infimum_regret_cf: Option<Exact>,
    /// None means that *no* guarded point prediction was issued.
    pub issued: Option<ResultSet>,
}

struct Interval {
    bounds: [Rat; 2],
    included: [bool; 2],
}

// Intersect the unit interval with an affine half-line. Keeping both
// coordinates and membership bits preserves strict cuts at 0 and 1.
fn supported(a: &Rat, b: &Rat, t: &Rat, drop: bool) -> Option<Interval> {
    let hit = |x: &Rat| (x >= t) == drop;
    let (ok0, ok1) = (hit(a), hit(b));
    match (ok0, ok1) {
        (false, false) => None,
        (true, true) => Some(Interval {
            bounds: [n(0), n(1)],
            included: [true, true],
        }),
        _ => {
            let cut = t.sub(a).div(&b.sub(a));
            Some(if ok0 {
                Interval {
                    bounds: [n(0), cut],
                    included: [true, drop],
                }
            } else {
                Interval {
                    bounds: [cut, n(1)],
                    included: [drop, true],
                }
            })
        }
    }
}

/// The caller verifies that `left` and `left + 1` are consecutive on one
/// frozen branch. Qualification and before-issue checks belong to the caller.
pub fn predict(
    gain: Band,
    zero: Band,
    knots: &[Knot],
    left: usize,
    threshold: Fraction,
) -> Result<Report, &'static str> {
    let t = q(threshold)?;
    let pair = knots
        .get(left..)
        .and_then(|s| s.get(..2))
        .ok_or("registered adjacent edge must exist")?;
    if t <= n(0) {
        return Err("drop threshold must be strictly positive");
    }
    let (a, b) = (pair[0], pair[1]);
    let dg = q(a.gain_loading)?.sub(&q(b.gain_loading)?);
    let dz = q(a.zero_loading)?.sub(&q(b.zero_loading)?);
    let da = q(a.anchor)?.sub(&q(b.anchor)?);
    let g = band(gain)?;
    let z = band(zero)?;
    let extrema = |upper: bool| {
        da.add(&dg.mul(&g[usize::from((dg > n(0)) == upper)]))
            .add(&dz.mul(&z[usize::from((dz > n(0)) == upper)]))
    };
    let (lo, hi) = (extrema(false), extrema(true));
    let (w, free) = minimize(gain, zero, knots, &[n(0), n(1)])?;
    let mut out = Report {
        status: "hold_ambiguous_drop",
        truth_decision: if lo >= t {
            "must_drop"
        } else if hi < t {
            "must_not_drop"
        } else {
            "ambiguous"
        },
        truth_drop_cf: [cf(&lo), cf(&hi)],
        unrestricted_weight_cf: free.weight_cf.clone(),
        unrestricted_regret_cf: free.regret_cf.clone(),
        weight_support_cf: None,
        weight_endpoint_included: None,
        infimum_weight_cf: None,
        infimum_regret_cf: None,
        issued: None,
    };
    if out.truth_decision == "ambiguous" {
        return Ok(out);
    }
    let base_drop = q(a.baseline)?.sub(&q(b.baseline)?);
    let alt_drop = q(a.candidate)?.sub(&q(b.candidate)?);
    let interval = match supported(&base_drop, &alt_drop, &t, lo >= t) {
        Some(i) => i,
        None => {
            out.status = "hold_no_feasible_weight";
            return Ok(out);
        }
    };
    let [x, y] = &interval.bounds;
    out.weight_support_cf = Some([cf(x), cf(y)]);
    out.weight_endpoint_included = Some(interval.included);
    let (best_w, best) = if *x <= w && w <= *y {
        (w, free)
    } else {
        minimize(gain, zero, knots, &interval.bounds)?
    };
    // When a cut is open its slope is nonzero: the two complete arms differ,
    // Q>0 and the objective is strictly convex. Thus this closure minimizer
    // cannot have an equally good, attained interior alternative.
    if (best_w == *x && !interval.included[0]) || (best_w == *y && !interval.included[1]) {
        out.status = "hold_unattained_infimum";
        out.infimum_weight_cf = Some(cf(&best_w));
        out.infimum_regret_cf = Some(best.regret_cf);
    } else {
        out.status = "issued";
        out.issued = Some(best);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ONE: Band = [[1, 1]; 2];
    const Z: Band = [[-1, 1], [1, 1]];
    fn row(b: i64, c: i64, a: i64, v: Fraction) -> Knot {
        Knot {
            baseline: [b, 1],
            candidate: [c, 1],
            anchor: [a, 1],
            gain_loading: [0, 1],
            zero_loading: v,
        }
    }
    fn fixture() -> [Knot; 6] {
        [
            row(0, 2, 1, [1, 1]),
            row(0, 0, 0, [1, 1]),
            row(0, 10, 0, [-1, 5]),
            row(0, 10, 0, [0, 1]),
            row(0, 0, 0, [0, 1]),
            row(0, 0, 0, [0, 1]),
        ]
    }
    fn exact(num: i64, den: i64) -> Exact {
        cf(&n(num).div(&n(den)))
    }

    #[test]
    fn coupled_equality_drop_prevents_continuous_optimum_false_negative() {
        let r = predict(ONE, Z, &fixture(), 0, [1, 1]).unwrap();
        assert_eq!((r.status, r.truth_decision), ("issued", "must_drop"));
        assert_eq!(r.truth_drop_cf, [exact(1, 1), exact(1, 1)]);
        assert_eq!(r.unrestricted_weight_cf, exact(1, 102));
        assert_eq!(r.unrestricted_regret_cf, exact(-1, 306));
        assert_eq!(r.weight_support_cf, Some([exact(1, 2), exact(1, 1)]));
        assert_eq!(r.weight_endpoint_included, Some([true, true]));
        let s = r.issued.unwrap();
        assert_eq!(s.weight_cf, exact(1, 2));
        assert_eq!(s.regret_cf, exact(49, 6));
        assert_eq!(
            [s.curve_cf[0].clone(), s.curve_cf[1].clone()],
            [exact(1, 1), exact(0, 1)]
        );
    }
    #[test]
    fn strict_cut_cannot_issue_boundary_as_non_drop() {
        let mut rows = fixture();
        rows[0].anchor = [0, 1];
        rows[2].anchor = [10, 1];
        rows[3].anchor = [10, 1];
        let r = predict(ONE, Z, &rows, 0, [1, 1]).unwrap();
        assert_eq!(
            (r.status, r.truth_decision),
            ("hold_unattained_infimum", "must_not_drop")
        );
        assert_eq!(r.weight_support_cf, Some([exact(0, 1), exact(1, 2)]));
        assert_eq!(r.weight_endpoint_included, Some([true, false]));
        assert_eq!(r.unrestricted_weight_cf, exact(50, 51));
        assert_eq!(r.infimum_weight_cf, Some(exact(1, 2)));
        assert!(r.issued.is_none());
        // Reverse the two named arms: same admissible curves, open *left* edge.
        for p in &mut rows {
            std::mem::swap(&mut p.baseline, &mut p.candidate);
        }
        let mirror = predict(ONE, Z, &rows, 0, [1, 1]).unwrap();
        assert_eq!(mirror.status, "hold_unattained_infimum");
        assert_eq!(mirror.weight_support_cf, Some([exact(1, 2), exact(1, 1)]));
        assert_eq!(mirror.weight_endpoint_included, Some([false, true]));
        assert_eq!(r.infimum_regret_cf, mirror.infimum_regret_cf);
    }
    #[test]
    fn an_attained_non_drop_is_not_held_just_because_cut_is_open() {
        let mut rows = fixture();
        rows[0].anchor = [0, 1];
        let r = predict(ONE, Z, &rows, 0, [1, 1]).unwrap();
        assert_eq!((r.status, r.truth_decision), ("issued", "must_not_drop"));
        assert_eq!(r.issued.unwrap().weight_cf, exact(0, 1));
    }
    #[test]
    fn true_upper_endpoint_at_threshold_is_possible_not_impossible() {
        let mut rows = fixture();
        rows[0].anchor = [0, 1];
        rows[1].zero_loading = [0, 1];
        let r = predict(ONE, Z, &rows, 0, [1, 1]).unwrap();
        assert_eq!(r.truth_drop_cf, [exact(-1, 1), exact(1, 1)]);
        assert_eq!(
            (r.status, r.truth_decision),
            ("hold_ambiguous_drop", "ambiguous")
        );
        assert!(r.issued.is_none() && r.weight_support_cf.is_none());
    }
    #[test]
    fn constant_arm_edge_uses_signed_units_and_rejects_impossible_action() {
        let mut rows = fixture();
        rows[0].baseline = [-3, 1];
        rows[0].candidate = [-3, 1];
        let bad = predict(ONE, Z, &rows, 0, [1, 1]).unwrap();
        assert_eq!(bad.status, "hold_no_feasible_weight");
        assert!(bad.issued.is_none() && bad.weight_support_cf.is_none());
        rows[0].anchor = [-2, 1];
        let ok = predict(ONE, Z, &rows, 0, [1, 1]).unwrap();
        assert_eq!(ok.weight_support_cf, Some([exact(0, 1), exact(1, 1)]));
        assert_eq!(ok.truth_decision, "must_not_drop");
        assert!(ok.issued.is_some());
        assert!(predict(ONE, Z, &rows, usize::MAX, [1, 1]).is_err());
        assert!(predict(ONE, Z, &rows, 0, [0, 1]).is_err());
    }
    #[test]
    fn every_unit_interval_endpoint_membership_matches_affine_rule() {
        for a in -2..=3 {
            for b in -2..=3 {
                for t in 1..=3 {
                    for hit in [false, true] {
                        let interval = supported(&n(a), &n(b), &n(t), hit);
                        for k in 0..=60 {
                            let w = n(k).div(&n(60));
                            let want = (a * (60 - k) + b * k >= 60 * t) == hit;
                            let found = interval.as_ref().map_or(false, |i| {
                                let [l, r] = &i.bounds;
                                (*l < w || (*l == w && i.included[0]))
                                    && (w < *r || (w == *r && i.included[1]))
                            });
                            assert_eq!(want, found, "a={a} b={b} t={t} hit={hit} k={k}");
                        }
                    }
                }
            }
        }
    }
}
