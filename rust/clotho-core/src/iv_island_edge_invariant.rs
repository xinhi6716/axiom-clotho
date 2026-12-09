//! A shared-read test separating edge current from a uniform rectangular mask bias.
//! This is an exact bounded-input diagnostic for a stipulated geometry and model.
//! It does not establish a mechanism, recover the sign of edge current, or check
//! layout, electrical connection, state, terminal plane, or gain consistency.
use crate::iv_affine_coupon_projection::{outward_ratio, Z};
use std::cmp::Ordering;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IslandEdgeStatus {
    /// Every attainable statistic is positive. An otherwise admissible model
    /// cannot have zero edge current; this does not prove that the model fits.
    PositiveExcludesZeroEdge,
    /// The statistic is negative everywhere; no real edge coefficient can fit.
    NegativeRejectsModel,
    /// The statistic can equal zero. This necessary equation cannot reject a
    /// zero edge coefficient; it is not a certificate of a whole model fit.
    ZeroCompatible,
    MissingReadings,
    /// No independent bound on the additional per-island current was supplied.
    UnboundedIslandLeak,
}

/// Exact recipe for X at an extremizer. For a stationary point, the half
/// contrast is mathematical (not a binary64 subtraction or multiplication).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IslandXChoice {
    XLower,
    XUpper,
    YLower,
    YUpper,
    YLowerPlusHalfContrast,
    YUpperPlusHalfContrast,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IslandYChoice {
    YLower,
    YUpper,
    SharedX,
}

/// Together with the input this identifies an attaining tuple even if X lies
/// strictly between adjacent floats. R = D-S-leak; its upper endpoint uses
/// (D high, S low, leak low), and its lower endpoint the opposite choices.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IslandEdgeWitness {
    pub x: IslandXChoice,
    pub y: IslandYChoice,
    pub z_upper: bool,
    pub contrast_upper: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct IslandEdgeProjection {
    pub status: IslandEdgeStatus,
    /// Directed binary64 enclosure of F = (Y-X)^2 - (X-Z)*(D-S-leak).
    /// None for an unresolved packet; a missing side indicates output overflow
    /// toward -infinity/+infinity. The status uses the exact extrema, so an
    /// outward-rounded zero is not necessarily attainable.
    pub invariant_16_a2: Option<[Option<f64>; 2]>,
    pub missing_ordinals: Vec<usize>,
    /// Attaining recipes for the exact minimum and maximum (before rounding).
    pub witnesses: Option<[IslandEdgeWitness; 2]>,
}

fn valid(b: [f64; 2]) -> bool {
    b[0].is_finite() && b[1].is_finite() && b[0] <= b[1]
}

fn twice(z: &Z) -> Z {
    z.add(z)
}

fn between(z: &Z, bounds: &[Z; 2]) -> bool {
    z.cmp(&bounds[0]) != Ordering::Less && z.cmp(&bounds[1]) != Ordering::Greater
}

#[derive(Default)]
struct Extrema {
    lo: Option<(Z, IslandEdgeWitness)>,
    hi: Option<(Z, IslandEdgeWitness)>,
}

impl Extrema {
    fn observe(&mut self, x2: &Z, y2: &Z, z2: &Z, r2: &Z, w: IslandEdgeWitness) {
        let dy = y2.sub(x2);
        let f = dy.mul(&dy).sub(&x2.sub(z2).mul(r2));
        if self.lo.as_ref().map_or(true, |(n, _)| f.cmp(n) == Ordering::Less) {
            self.lo = Some((f.clone(), w));
        }
        if self.hi.as_ref().map_or(true, |(n, _)| f.cmp(n) == Ordering::Greater) {
            self.hi = Some((f, w));
        }
    }
}

/// An independent necessary check on the four single-rectangle measurements.
/// True means zero lies in this residual, not a joint model or invariant fit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IslandSingleClosure {
    pub residual_a: [Option<f64>; 2],
    pub zero_possible: bool,
}

/// For any common affine area, perimeter, and single-island offset, S=3Y-2Z:
/// in (A,P,1) coordinates, (24,28,1)=3(16,20,1)-2(12,16,1).
/// This check needs only Y, Z, S; every present input is still validated.
/// Report the exact zero test independently of finite directed display bounds.
pub fn single_rectangle_closure(
    readings_a: [Option<[f64; 2]>; 5],
) -> Result<Option<IslandSingleClosure>, String> {
    for (i, b) in readings_a.iter().enumerate() {
        if b.is_some_and(|b| !valid(b)) {
            return Err(format!("invalid island reading bounds at ordinal {i}"));
        }
    }
    let (Some(y), Some(z), Some(s)) = (readings_a[1], readings_a[2], readings_a[4]) else {
        return Ok(None);
    };
    let endpoint = |high: usize| {
        let y = Z::lattice(y[1 - high]);
        let z = Z::lattice(z[high]);
        Z::lattice(s[high]).sub(&twice(&y).add(&y)).add(&twice(&z))
    };
    let (lo, hi) = (endpoint(0), endpoint(1));
    let zero = Z::default();
    let one = Z::lattice(f64::from_bits(1)); // Integer one, not one ampere.
    Ok(Some(IslandSingleClosure {
        residual_a: [outward_ratio(&lo, &one, true), outward_ratio(&hi, &one, false)],
        zero_possible: lo.cmp(&zero) != Ordering::Greater && hi.cmp(&zero) != Ordering::Less,
    }))
}

/// Inputs are independent, closed current bands in *one and the same* signed
/// current unit (amperes for the reported A²). The roles, in one fixed length
/// unit, are X=4×4, Y=2×8, Z=2×6, D=two separate parallel 3×4 islands, and
/// S=one 2×12. Read X is shared, not independently disturbed in its two uses.
/// `per_island_leak_a` bounds an additional geometry-independent current per
/// island in these readout units. Specify [0,0] only if its absence is an
/// explicit assumption or separately justified; None makes no claim.
///
/// For uniform side bias δ, use A'=A+Pδ+4Nδ² and P'=P+8Nδ on nonmerged
/// positive rectangles. In I=jA'+kP'+b+N*leak, let q=jδ+k and
/// r=4jδ²+8kδ. Then (X-Z)=4j, (Y-X)=4q, (D-S-leak)=r and F=16k².
/// A common additive read offset cancels. The assumed electrical-law, same
/// local state/voltage, leak bound and geometry are not inferred from F.
pub fn project_island_edge_invariant(
    readings_a: [Option<[f64; 2]>; 5],
    per_island_leak_a: Option<[f64; 2]>,
) -> Result<IslandEdgeProjection, String> {
    let mut missing = Vec::new();
    for (i, v) in readings_a.iter().enumerate() {
        match v {
            None => missing.push(i),
            Some(b) if !valid(*b) => return Err(format!("invalid island reading bounds at ordinal {i}")),
            _ => {}
        }
    }
    if per_island_leak_a.is_some_and(|b| !valid(b)) {
        return Err("invalid per-island leakage bounds".into());
    }
    let unresolved = |status, missing_ordinals| IslandEdgeProjection {
        status,
        invariant_16_a2: None,
        missing_ordinals,
        witnesses: None,
    };
    if !missing.is_empty() {
        return Ok(unresolved(IslandEdgeStatus::MissingReadings, missing));
    }
    let Some(leak) = per_island_leak_a else {
        return Ok(unresolved(IslandEdgeStatus::UnboundedIslandLeak, vec![]));
    };

    let [x, y, z, d, s] = readings_a.map(|v| v.expect("complete packet").map(Z::lattice));
    let l = leak.map(Z::lattice);
    let r = [d[0].sub(&s[1]).sub(&l[1]), d[1].sub(&s[0]).sub(&l[0])];
    // Doubled lattice coordinates represent half-lattice stationary points
    // exactly, including for subnormal readings and overflowing differences.
    let x2 = [twice(&x[0]), twice(&x[1])];
    let y2 = [twice(&y[0]), twice(&y[1])];
    let z2 = [twice(&z[0]), twice(&z[1])];
    let mut extrema = Extrema::default();
    for zi in 0..2 {
        if zi == 1 && z[0].cmp(&z[1]) == Ordering::Equal { continue; }
        for ri in 0..2 {
            if ri == 1 && r[0].cmp(&r[1]) == Ordering::Equal { continue; }
            // With fixed X,Y the polynomial is separately affine in Z,R,
            // hence both extrema have a witness at a vertex of Z × R.
            let r2 = twice(&r[ri]);
            let mut visit = |x: &Z, y: &Z, xc, yc| {
                extrema.observe(x, y, &z2[zi], &r2, IslandEdgeWitness {
                    x: xc, y: yc, z_upper: zi == 1, contrast_upper: ri == 1,
                })
            };
            for (i, xc) in [IslandXChoice::XLower, IslandXChoice::XUpper].iter().enumerate() {
                let xp = &x2[i];
                // Jointly convex in X,Y: all maximum candidates are corners.
                visit(xp, &y2[0], *xc, IslandYChoice::YLower);
                visit(xp, &y2[1], *xc, IslandYChoice::YUpper);
                // Fixed X attains its minimum at Y = clamp(X, [Ylo,Yhi]).
                if between(xp, &y2) { visit(xp, xp, *xc, IslandYChoice::SharedX); }
            }
            // After clamping, F is affine in the middle and quadratic on
            // either wing. Check breakpoints and each wing's stationary X.
            for i in 0..2 {
                let yp = &y2[i];
                let (y_bound, y_choice, wing_choice) = if i == 0 {
                    (IslandXChoice::YLower, IslandYChoice::YLower, IslandXChoice::YLowerPlusHalfContrast)
                } else {
                    (IslandXChoice::YUpper, IslandYChoice::YUpper, IslandXChoice::YUpperPlusHalfContrast)
                };
                if between(yp, &x2) { visit(yp, yp, y_bound, IslandYChoice::SharedX); }
                let station = yp.add(&r[ri]); // 2X = 2Y + R.
                let side = station.cmp(yp);
                if between(&station, &x2) &&
                    ((i == 0 && side != Ordering::Greater) ||
                     (i == 1 && side != Ordering::Less)) {
                    visit(&station, yp, wing_choice, y_choice);
                }
            }
        }
    }
    let (lo, lw) = extrema.lo.expect("nonempty Cartesian product");
    let (hi, hw) = extrema.hi.expect("nonempty Cartesian product");
    let zero = Z::default();
    let status = if lo.cmp(&zero) == Ordering::Greater {
        IslandEdgeStatus::PositiveExcludesZeroEdge
    } else if hi.cmp(&zero) == Ordering::Less {
        IslandEdgeStatus::NegativeRejectsModel
    } else {
        IslandEdgeStatus::ZeroCompatible
    };
    // F's exact integer numerator was evaluated on the doubled lattice:
    // 4*(2^1074)^2*F. outward_ratio works in units 2^-1074.
    let den = Z::lattice(4.0);
    Ok(IslandEdgeProjection {
        status,
        invariant_16_a2: Some([outward_ratio(&lo, &den, true), outward_ratio(&hi, &den, false)]),
        missing_ordinals: vec![],
        witnesses: Some([lw, hw]),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn points(v: [f64; 5]) -> [Option<[f64; 2]>; 5] { v.map(|x| Some([x; 2])) }

    fn run(v: [f64; 5], leak: [f64; 2]) -> IslandEdgeProjection {
        project_island_edge_invariant(points(v), Some(leak)).unwrap()
    }

    #[test]
    fn planted_edge_bias_and_leaky_alias_by_island_count() {
        let edge = [25., 27., 21., 39., 39.];
        let bias = [25., 27., 21., 40., 39.];
        let e = run(edge, [0.; 2]);
        assert_eq!((e.status, e.invariant_16_a2), (IslandEdgeStatus::PositiveExcludesZeroEdge, Some([Some(4.);2])));
        let l = run(bias, [0.; 2]);
        assert_eq!((l.status, l.invariant_16_a2), (IslandEdgeStatus::ZeroCompatible, Some([Some(0.);2])));
        // Same raw values as bias when the edge world has +1 per island
        // and reduces its geometry-independent offset by 1.
        assert_eq!(run(bias, [1.; 2]).invariant_16_a2, e.invariant_16_a2);
        let uncertain = run(bias, [0., 1.]);
        assert_eq!((uncertain.status, uncertain.invariant_16_a2), (IslandEdgeStatus::ZeroCompatible, Some([Some(0.),Some(4.)])));
        let impossible = run([25., 27., 21., 41., 39.], [0.; 2]);
        assert_eq!((impossible.status, impossible.invariant_16_a2), (IslandEdgeStatus::NegativeRejectsModel, Some([Some(-4.);2])));
    }

    #[test]
    fn sharing_x_recovers_strict_bounds_and_equality_at_an_interior_point() {
        // F=x²-x+1. Independent copies of x would give a spurious zero;
        // endpoints alone miss the true minimum of 3/4 at x=1/2.
        let mut v = points([0.,0.,1.,1.,0.]);
        v[0] = Some([0.,1.]);
        let exact = project_island_edge_invariant(v, Some([0.;2])).unwrap();
        assert_eq!(exact.invariant_16_a2, Some([Some(0.75), Some(1.)]));
        assert_eq!(exact.status, IslandEdgeStatus::PositiveExcludesZeroEdge);
        assert_eq!(exact.witnesses.unwrap()[0].x, IslandXChoice::YUpperPlusHalfContrast);
        v[2] = Some([0.25;2]); // F=(x-1/2)².
        let touching = project_island_edge_invariant(v, Some([0.;2])).unwrap();
        assert_eq!(touching.status, IslandEdgeStatus::ZeroCompatible);
        assert_eq!(touching.invariant_16_a2, Some([Some(0.), Some(0.25)]));
        v[2] = Some([f64::from_bits(0.25f64.to_bits()+1);2]);
        let away = project_island_edge_invariant(v, Some([0.;2])).unwrap();
        assert_eq!(away.status, IslandEdgeStatus::PositiveExcludesZeroEdge);
        assert_eq!(away.invariant_16_a2.unwrap()[0], Some(2f64.powi(-54)));
    }

    #[test]
    fn extreme_scales_keep_status_even_when_the_display_touches_zero_or_overflows() {
        let tiny = f64::from_bits(1);
        let m = f64::MAX;
        let pos = run([0., tiny, 0., 0., 0.], [0.;2]);
        assert_eq!((pos.status,pos.invariant_16_a2), (IslandEdgeStatus::PositiveExcludesZeroEdge, Some([Some(0.), Some(tiny)])));
        let neg = run([tiny, tiny, 0., tiny, 0.], [0.;2]);
        assert_eq!((neg.status,neg.invariant_16_a2), (IslandEdgeStatus::NegativeRejectsModel, Some([Some(-tiny), Some(0.)])));
        let z = run([0.,m,-m,m,0.], [0.;2]); // Exact cancellation despite m*m overflow.
        assert_eq!((z.status,z.invariant_16_a2), (IslandEdgeStatus::ZeroCompatible, Some([Some(0.);2])));
        let plus = run([-m,m,-m,0.,0.], [0.;2]);
        assert_eq!((plus.status,plus.invariant_16_a2), (IslandEdgeStatus::PositiveExcludesZeroEdge,Some([Some(m),None])));
        let minus = run([m,m,-m,m,-m], [0.;2]);
        assert_eq!((minus.status,minus.invariant_16_a2), (IslandEdgeStatus::NegativeRejectsModel,Some([None,Some(-m)])));
        let mut v = points([0.,0.,tiny,tiny,0.]);
        v[0] = Some([0.,tiny]); // Stationary X=tiny/2: no binary64 witness.
        let interior = project_island_edge_invariant(v,Some([0.;2])).unwrap();
        assert_eq!((interior.status,interior.invariant_16_a2), (IslandEdgeStatus::PositiveExcludesZeroEdge,Some([Some(0.),Some(tiny)])));
        assert_eq!(interior.witnesses.unwrap()[0].x,IslandXChoice::YUpperPlusHalfContrast);
    }

    #[test]
    fn absence_is_not_an_observed_zero_and_invalid_present_fields_are_rejected() {
        let mut v = points([1.,2.,3.,4.,5.]);
        let n = project_island_edge_invariant(v,None).unwrap();
        assert_eq!((n.status,n.invariant_16_a2,n.witnesses),(IslandEdgeStatus::UnboundedIslandLeak,None,None));
        v[1] = None;
        v[4] = None;
        let p = project_island_edge_invariant(v,None).unwrap();
        assert_eq!((p.status,p.missing_ordinals),(IslandEdgeStatus::MissingReadings,vec![1,4]));
        for bad in [[f64::NAN,1.],[0.,f64::INFINITY],[3.,2.]] {
            assert!(project_island_edge_invariant(v,Some(bad)).is_err());
            let mut broken = v;
            broken[2] = Some(bad);
            assert!(project_island_edge_invariant(broken,None).is_err());
        }
    }

    #[test]
    fn single_rectangle_closure_is_independent_exact_and_needs_only_three_roles() {
        let b=[None,Some([27.,27.]),Some([21.,21.]),None,Some([39.,39.])];
        let closed=single_rectangle_closure(b).unwrap().unwrap();
        assert!(closed.zero_possible);
        assert_eq!(closed.residual_a,[Some(0.);2]);
        let mut c=b;
        c[4]=Some([40.,42.]);
        let failed=single_rectangle_closure(c).unwrap().unwrap();
        assert_eq!((failed.zero_possible,failed.residual_a),(false,[Some(1.),Some(3.)]));
        c[1]=Some([27.,28.]);
        assert_eq!(single_rectangle_closure(c).unwrap().unwrap(),
            IslandSingleClosure{residual_a:[Some(-2.),Some(3.)],zero_possible:true});
        c[1]=None;
        assert!(single_rectangle_closure(c).unwrap().is_none());
        c[3]=Some([f64::NAN,1.]);
        assert!(single_rectangle_closure(c).is_err());
        let m=f64::MAX;
        let huge=single_rectangle_closure(points([0.,-m,m,0.,m])).unwrap().unwrap();
        assert_eq!(huge,IslandSingleClosure{residual_a:[Some(m),None],zero_possible:false});
        let cancelled=single_rectangle_closure(points([0.,m,m,0.,m])).unwrap().unwrap();
        assert_eq!(cancelled,IslandSingleClosure{residual_a:[Some(0.);2],zero_possible:true});
    }

    #[test]
    fn signed_plants_verify_law_and_common_gain_with_nuisances() {
        for j in [-2., 0., 3.] {
            for delta in [-0.25, 0., 0.5] {
                for k in [-1.5, 0., 0.25] {
                    for ell in [-2.5, 0., 1.5] {
                        for gain in [0.5, 1., 2.] {
                            let regions = [(16.,16.,1.),(16.,20.,1.),(12.,16.,1.),(24.,28.,2.),(24.,28.,1.)];
                            let input = regions.map(|(a,p,n)| {
                                gain * (j*(a+p*delta+4.*n*delta*delta) + k*(p+8.*n*delta) + n*ell - 7.) + 5.
                            });
                            let out = run(input,[gain*ell;2]);
                            let expected = 16.*gain*gain*k*k;
                            assert_eq!(out.invariant_16_a2,Some([Some(expected);2]));
                            assert_eq!(out.status,if k == 0. { IslandEdgeStatus::ZeroCompatible } else { IslandEdgeStatus::PositiveExcludesZeroEdge });
                        }
                    }
                }
            }
        }
    }

    // An independent half-step Cartesian oracle. For integer endpoint boxes
    // all stationary X,Y are half-integral and extrema admit integer Z,D,S,L.
    // This enumerates raw nuisance readings rather than optimizing combined R.
    #[test]
    fn exact_grid_extrema_and_attaining_recipes_on_256_boxes() {
        let mut state = 0xf814_9246_03f5_a6c3u64;
        let mut next = || {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (state >> 32) as i64
        };
        for _ in 0..256 {
            let b: [[i64;2];6] = std::array::from_fn(|_| { let lo=next()%13-6; [lo,lo+next()%4] });
            let v = std::array::from_fn(|i| Some(b[i].map(|x| x as f64)));
            let p = project_island_edge_invariant(v,Some(b[5].map(|x| x as f64))).unwrap();
            let mut lo = i64::MAX;
            let mut hi = i64::MIN;
            let f4=|x:i64,y:i64,z:i64,r:i64| (y-x)*(y-x)-2*(x-2*z)*r;
            for x in 2*b[0][0]..=2*b[0][1] {
                for y in 2*b[1][0]..=2*b[1][1] {
                    for z in b[2][0]..=b[2][1] {
                        for d in b[3][0]..=b[3][1] {
                            for s in b[4][0]..=b[4][1] {
                                for l in b[5][0]..=b[5][1] {
                                    let f = f4(x,y,z,d-s-l);
                                    lo=lo.min(f); hi=hi.max(f);
                                }
                            }
                        }
                    }
                }
            }
            assert_eq!(p.invariant_16_a2,Some([Some(lo as f64/4.),Some(hi as f64/4.)]),"{b:?}");
            for (w, target) in p.witnesses.unwrap().into_iter().zip([lo, hi]) {
                let zi=usize::from(w.z_upper);
                let ri=usize::from(w.contrast_upper);
                let r=b[3][ri]-b[4][1-ri]-b[5][1-ri];
                let x=match w.x {
                    IslandXChoice::XLower => 2*b[0][0],
                    IslandXChoice::XUpper => 2*b[0][1],
                    IslandXChoice::YLower => 2*b[1][0],
                    IslandXChoice::YUpper => 2*b[1][1],
                    IslandXChoice::YLowerPlusHalfContrast => 2*b[1][0]+r,
                    IslandXChoice::YUpperPlusHalfContrast => 2*b[1][1]+r,
                };
                let y=match w.y {
                    IslandYChoice::YLower => 2*b[1][0],
                    IslandYChoice::YUpper => 2*b[1][1],
                    IslandYChoice::SharedX => x,
                };
                assert!((2*b[0][0]..=2*b[0][1]).contains(&x) && (2*b[1][0]..=2*b[1][1]).contains(&y));
                assert_eq!(f4(x,y,b[2][zi],r),target);
            }
        }
    }
}
