//! Continuous held-current prediction under a common affine law of nominal
//! area, perimeter and island count. This estimates a geometry functional,
//! not a material mechanism or the coefficients of the law.
//!
//! The calibrated roles (area, perimeter, count) are X=(16,16,1), Y=(16,20,1),
//! Z=(12,16,1), D=(24,28,2), S=(24,28,1). The unobserved target is three
//! separate parallel 3×4 islands, (36,42,3), at the same operating point.
//! A common additive read offset is allowed. The roles, measured state,
//! sensing plane and validity of this affine family are caller conditions.
//! Unknown interactions appearing only at three islands are not bounded by
//! the five calibrators. No target current, data fitting or hardware is used.

use crate::iv_affine_coupon_projection::{outward_ratio, Z};
use std::cmp::Ordering::{Greater, Less};

type RawBand = [f64; 2];
type DisplayBand = [Option<f64>; 2];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IslandTripleStatus {
    /// At least one of X, Y, Z, D is absent.
    MissingRequiredReadings,
    /// The five raw bands do not admit S = 3Y − 2Z.
    InfeasibleClosure,
    /// Affine-family result only; no bound on target departure was supplied.
    ConditionalAffine,
    /// The supplied independent target departure box was added to the exact
    /// affine endpoints. Validity of that box is not inferred from these reads.
    BoundedDiscrepancy,
}

#[derive(Clone, Debug, PartialEq)]
pub struct IslandTripleForecast {
    pub status: IslandTripleStatus,
    /// Tight range over the jointly feasible calibration box under the affine
    /// family, rounded outward once. A missing side denotes display overflow,
    /// not an unbounded mathematical extremum. Outer None means no forecast.
    pub affine_a: Option<DisplayBand>,
    /// Affine range plus independently declared additive target discrepancy.
    /// Unknown discrepancy never silently becomes zero. This assumes the
    /// discrepancy bound is applicable to this query in readout units.
    pub target_a: Option<DisplayBand>,
    /// Baseline using the same X,Y,Z,D boxes without applying a measured S.
    /// An inconsistent packet is never downgraded to this baseline.
    pub unconditioned_affine_a: Option<DisplayBand>,
    /// Attaining dual multipliers for lower/upper, in SIXTHS, chosen from
    /// 0,1,3. In a tie the smallest is returned. See forecast function for
    /// reconstruction of a primal witness; rounded display bounds are not
    /// used to choose these multipliers.
    pub bound_dual_sixths: Option<[u8; 2]>,
    /// Whether a supplied S was tested against the other raw boxes. This can
    /// be true on a contradiction, but not on a missing-required-read hold.
    pub used_single_closure: bool,
    pub missing_required_ordinals: Vec<usize>,
}

fn hold(status: IslandTripleStatus, used_single_closure: bool, missing: Vec<usize>) -> IslandTripleForecast {
    IslandTripleForecast {
        status, affine_a: None, target_a: None, unconditioned_affine_a: None,
        bound_dual_sixths: None, used_single_closure, missing_required_ordinals: missing,
    }
}

fn valid([l, h]: RawBand) -> bool { l.is_finite() && h.is_finite() && l <= h }

/// Coefficients are tiny signed integers; no binary64 operations on readings.
fn multiple(x: &Z, k: i8) -> Z {
    let mut m = k.unsigned_abs();
    let mut b = x.clone();
    let mut s = Z::default();
    while m != 0 {
        if m & 1 != 0 { s = s.add(&b); }
        m >>= 1;
        if m != 0 { b = b.add(&b); }
    }
    if k < 0 { s.negated() } else { s }
}

fn linear_box(a: &[Option<[Z; 2]>; 5], w: [i8; 5]) -> [Z; 2] {
    std::array::from_fn(|side| {
        let mut v = Z::default();
        for (band, k) in a.iter().zip(w) {
            if k != 0 {
                let j = if k < 0 { 1-side } else { side };
                v = v.add(&multiple(&band.as_ref().expect("required nonzero coefficient")[j], k));
            }
        }
        v
    })
}

// Each entry gives 6 times the coefficients for H+t(S−3Y+2Z).
const FORMS: [(u8, [i8; 5]); 3] = [
    (0, [-3, 3, -6, 12, 0]),
    (1, [-3, 0, -4, 12, 1]),
    (3, [-3, -6, 0, 12, 3]),
];

fn display_sixths(v: &[Z; 2]) -> DisplayBand {
    // lattice(sixth positive subnormal) is the integer 6, not 6·2^1074.
    let den = Z::lattice(f64::from_bits(6));
    [outward_ratio(&v[0], &den, true), outward_ratio(&v[1], &den, false)]
}

/// Sharp range of H = 2D − Z + (Y−X)/2, constrained by S=3Y−2Z when S
/// is present. Box entries are signed ampere intervals in X,Y,Z,D,S order.
/// Only S is optional for a numerical result. A nonzero (or zero) target
/// discrepancy must be an independently justified term on top of H. With
/// None the affine conditional forecast remains visible but target_a is None.
///
/// Proof: add t(S−3Y+2Z) to H. The support-box upper bound is convex and
/// piecewise linear in the real multiplier t, with all coefficient sign
/// changes at t = 0, 1/6, 1/2; the lower bound is concave. For a feasible
/// closed bounded box, LP duality on this single equality makes the best
/// bound tight. The outer pieces cannot yield a better finite extremum than
/// their endpoints. At the optimizing t, choose the sign-extremal endpoints
/// of the nonzero coefficients. The one free role is S, Y or Z respectively:
/// recover it from the equality. This constructs an attaining tuple, also
/// when the optimum is tied or the closure intersects in only one point.
/// Without S, only t=0 is valid. The unconditioned baseline and any target
/// discrepancy are computed before final outward rounding.
pub fn forecast_island_triple(
    readings_a: [Option<RawBand>; 5],
    target_discrepancy_a: Option<RawBand>,
) -> Result<IslandTripleForecast, String> {
    for (i, band) in readings_a.iter().enumerate() {
        if band.is_some_and(|b| !valid(b)) {
            return Err(format!("invalid island triple current interval at ordinal {i}"));
        }
    }
    if target_discrepancy_a.is_some_and(|b| !valid(b)) {
        return Err("invalid independently bounded target discrepancy".into());
    }
    let missing: Vec<_> = (0..4).filter(|&i| readings_a[i].is_none()).collect();
    if !missing.is_empty() {
        return Ok(hold(IslandTripleStatus::MissingRequiredReadings, false, missing));
    }
    let used_s = readings_a[4].is_some();
    let a = readings_a.map(|band| band.map(|b| b.map(Z::lattice)));
    if used_s {
        let c = linear_box(&a, [0, -3, 2, 0, 1]);
        let zero = Z::default();
        if c[0].cmp(&zero) == Greater || c[1].cmp(&zero) == Less {
            return Ok(hold(IslandTripleStatus::InfeasibleClosure, true, vec![]));
        }
    }
    let raw = linear_box(&a, FORMS[0].1);
    let mut sharp = raw.clone();
    let mut ts = [0; 2];
    if used_s {
        for &(t, w) in &FORMS[1..] {
            let v = linear_box(&a, w);
            if v[0].cmp(&sharp[0]) == Greater { sharp[0] = v[0].clone(); ts[0] = t; }
            if v[1].cmp(&sharp[1]) == Less { sharp[1] = v[1].clone(); ts[1] = t; }
        }
    }
    debug_assert!(sharp[0].cmp(&sharp[1]) != Greater);
    let target = target_discrepancy_a.map(|b| {
        let u = std::array::from_fn(|i| sharp[i].add(&multiple(&Z::lattice(b[i]), 6)));
        display_sixths(&u)
    });
    Ok(IslandTripleForecast {
        status: if target.is_some() { IslandTripleStatus::BoundedDiscrepancy } else { IslandTripleStatus::ConditionalAffine },
        affine_a: Some(display_sixths(&sharp)), target_a: target,
        unconditioned_affine_a: Some(display_sixths(&raw)), bound_dual_sixths: Some(ts),
        used_single_closure: used_s, missing_required_ordinals: vec![],
    })
}

/// Optional comparison requiring an **extra** 3×4 single U in the same regime
/// as the two-island D. An affine law of count for identical islands gives
/// H=2D−U, with a common per-coupon offset canceling correctly. Independent
/// radius η on D and U propagates to 3η. These are not the original five
/// inputs. Neither an interaction at N=3 nor a new sensing path is tested.
pub fn predict_island_triple_unit_additive(
    double_a: RawBand,
    single_u_a: RawBand,
) -> Result<DisplayBand, String> {
    if !valid(double_a) || !valid(single_u_a) {
        return Err("invalid single/double additive unit comparator bounds".into());
    }
    let d = double_a.map(Z::lattice);
    let u = single_u_a.map(Z::lattice);
    let one = Z::lattice(f64::from_bits(1));
    Ok(std::array::from_fn(|i| {
        outward_ratio(&multiple(&d[i], 2).sub(&u[1-i]), &one, i == 0)
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn points(v: [f64; 5]) -> [Option<RawBand>; 5] { v.map(|x| Some([x,x])) }
    fn shown(l: f64, h: f64) -> Option<DisplayBand> { Some([Some(l), Some(h)]) }

    #[test]
    fn interior_worlds_are_forecast_not_selected_from_a_frozen_pair() {
        for d in [0., 0.125, 0.25, 0.375, 0.5] {
            let r = 4.*d*(1.-d);
            for g in [-2., 0.5, 1.] {
                let offset = 120.;
                let p = points([25.,27.,21.,39.+r,39.].map(|i| g*i+offset));
                let q = forecast_island_triple(p, None).unwrap();
                let h = (58.+2.*r)*g+offset;
                assert_eq!(q.status, IslandTripleStatus::ConditionalAffine);
                assert_eq!(q.affine_a, shown(h,h));
                assert_eq!(q.target_a, None);
                assert_eq!(forecast_island_triple(p, Some([0.;2])).unwrap().target_a, shown(h,h));
            }
        }
    }

    #[test]
    fn comparison_on_common_center_noise_is_sharp_and_an_extra_unit_is_different_information() {
        let a = [25.,27.,21.,39.75,39.].map(|v| Some([v-3.,v+3.]));
        let f = forecast_island_triple(a, Some([1.,1.5])).unwrap();
        assert_eq!(f.affine_a, shown(49.5,69.5)); // (10/3) × η
        assert_eq!(f.target_a, shown(50.5,71.));
        assert_eq!(f.unconditioned_affine_a, shown(47.5,71.5)); // 4 × η
        assert_eq!(f.bound_dual_sixths, Some([1,1]));
        assert_eq!(predict_island_triple_unit_additive([36.75,42.75],[17.,23.]).unwrap(),
                   [Some(50.5),Some(68.5)]); // 3 × η
        assert!(predict_island_triple_unit_additive([0.,1.],[2.,1.]).is_err());
    }

    #[test]
    fn inconsistent_closure_is_not_a_fallback_and_unknown_discrepancy_is_not_zero() {
        let mut a = points([25.,27.,21.,39.,39.]);
        a[4] = Some([f64::from_bits(39f64.to_bits()+1);2]);
        let f = forecast_island_triple(a, None).unwrap();
        assert_eq!(f.status, IslandTripleStatus::InfeasibleClosure);
        assert!(f.used_single_closure);
        assert_eq!((f.affine_a, f.target_a, f.unconditioned_affine_a, f.bound_dual_sixths),
                   (None,None,None,None));
        a[4] = None;
        let f = forecast_island_triple(a, None).unwrap();
        assert_eq!(f.affine_a, shown(58.,58.));
        assert_eq!(f.unconditioned_affine_a, f.affine_a);
        assert!(!f.used_single_closure);
        assert_eq!(f.target_a, None);
        // A term γ(N−1)(N−2) changes no training read but shifts H by 2γ.
        assert_eq!(forecast_island_triple(a, Some([-2.,6.])).unwrap().target_a, shown(56.,64.));
        a[0]=None; a[3]=None;
        let f=forecast_island_triple(a, Some([0.;2])).unwrap();
        assert_eq!(f.status, IslandTripleStatus::MissingRequiredReadings);
        assert_eq!(f.missing_required_ordinals, vec![0,3]);
        assert_eq!(f.affine_a,None);
        for bad in [[2.,1.],[f64::NAN,0.],[0.,f64::INFINITY]] {
            let mut c=a; c[4]=Some(bad);
            assert!(forecast_island_triple(c, None).is_err());
            assert!(forecast_island_triple(a, Some(bad)).is_err());
        }
    }

    #[test]
    fn sharp_sixth_and_cancellation_are_rounded_only_after_projection() {
        let mut a = points([0.,0.,0.,0.,1.]); a[1]=Some([0.,4.]); a[2]=Some([0.,1.]);
        // Y=(1+2Z)/3, H=1/6−2Z/3 on Z∈[0,1].
        let f = forecast_island_triple(a, Some([0.;2])).unwrap();
        assert_eq!(f.affine_a, shown(-0.5, f64::from_bits((1f64/6.).to_bits()+1)));
        assert_eq!(f.unconditioned_affine_a, shown(-1.,2.));
        assert_eq!(f.bound_dual_sixths, Some([1,1]));
        let tiny = f64::from_bits(1);
        let f = forecast_island_triple(points([tiny,0.,0.,0.,0.]),Some([tiny;2])).unwrap();
        assert_eq!(f.affine_a, shown(-tiny,0.));
        assert_eq!(f.target_a, shown(0.,tiny));
        let m = f64::MAX;
        for (d, want) in [(m, [Some(m),None]),(-m,[None,Some(-m)])] {
            let f = forecast_island_triple(points([0.,0.,0.,d,0.]),Some([-d;2])).unwrap();
            assert_eq!(f.affine_a,Some(want));
            assert_eq!(f.target_a,shown(d,d));
            assert_eq!(predict_island_triple_unit_additive([d;2],[0.;2]).unwrap(),want);
        }
        assert_eq!(forecast_island_triple(points([m;5]),None).unwrap().affine_a,shown(m,m));
    }

    // Independent primal oracle: enumerate Y,Z rectangle vertices and its
    // four edge intersections with each of Slo=3Y−2Z, Shi=3Y−2Z. Integer
    // fixtures allow all such vertices on the one-sixth grid. No dual forms.
    fn primal(a: [[i64;2];5]) -> Option<[i64;2]> {
        let [x,y,z,d,s] = a;
        let mut vertices = Vec::new();
        for yi in y { for zi in z { vertices.push((6*yi, 6*zi)); } }
        for si in s {
            for yi in y { vertices.push((6*yi, 3*(3*yi-si))); }
            for zi in z { vertices.push((2*(si+2*zi), 6*zi)); }
        }
        vertices.retain(|&(y6,z6)| {
            (6*y[0]..=6*y[1]).contains(&y6) && (6*z[0]..=6*z[1]).contains(&z6)
                && (6*s[0]..=6*s[1]).contains(&(3*y6-2*z6))
        });
        // Scores are in twelfths. Corners include the case of a singleton
        // intersection and an entire interval on a clipping line.
        Some([24*d[0]-6*x[1]+vertices.iter().map(|&(y,z)| y-2*z).min()?,
              24*d[1]-6*x[0]+vertices.iter().map(|&(y,z)| y-2*z).max()?])
    }

    fn attained(a: [[i64;2];5], side:usize, t:u8) -> i64 {
        let w = [-3, 3-3*i64::from(t),-6+2*i64::from(t),12,i64::from(t)];
        let mut q: [i64;5] = std::array::from_fn(|i| 6*a[i][if w[i]<0 {1-side} else {side}]);
        match t {
            0 => q[4]=3*q[1]-2*q[2],
            1 => q[1]=(q[4]+2*q[2])/3,
            3 => q[2]=(3*q[1]-q[4])/2,
            _ => panic!("not a dual breakpoint"),
        }
        assert_eq!(q[4],3*q[1]-2*q[2]);
        assert!(q.iter().zip(a).all(|(&v,[l,h])| (6*l..=6*h).contains(&v)));
        4*q[3] - 2*q[2] + q[1] - q[0] // 12H
    }

    // Exactly compare modest binary64 outputs to p/12 without rounding p/12.
    fn compare_twelfths(v:f64, p:i64)->std::cmp::Ordering {
        if v == 0. { return 0i64.cmp(&p); }
        let bits=v.abs().to_bits();
        let mant=i128::from((bits&((1u64<<52)-1))|(1u64<<52));
        let den_shift=1075i32-((bits>>52) as i32);
        let num=if v<0. {-12*mant} else {12*mant};
        assert!((0..110).contains(&den_shift));
        num.cmp(&(i128::from(p)<<den_shift))
    }

    #[test]
    fn dual_extrema_and_complementary_witnesses_match_independent_clipped_polygon() {
        let mut state=379u64;
        let mut integer=|m:u64| { state=state.wrapping_mul(6364136223846793005).wrapping_add(1); ((state>>21)%m) as i64 };
        let mut t_seen=[false;4];
        let mut reject=0;
        let mut admit=0;
        for run in 0..1024 {
            let mut a=[[0i64;2];5];
            for b in &mut a {
                let l=integer(23)-11;*b=[l,l+integer(10)];
            }
            if run%2==0 {
                let y=a[1][0]+integer((a[1][1]-a[1][0]+1) as u64);
                let z=a[2][0]+integer((a[2][1]-a[2][0]+1) as u64);
                let s=3*y-2*z;
                a[4]=[s-integer(4),s+integer(4)];
            }
            let f=forecast_island_triple(a.map(|r|Some(r.map(|v|v as f64))),Some([0.;2])).unwrap();
            match primal(a) {
                None=>{ reject+=1; assert_eq!(f.status,IslandTripleStatus::InfeasibleClosure); }
                Some(p)=>{
                    admit+=1; assert_eq!(f.status,IslandTripleStatus::BoundedDiscrepancy);
                    let values=f.affine_a.unwrap(); let t=f.bound_dual_sixths.unwrap();
                    for i in 0..2 {
                        t_seen[t[i] as usize]=true;
                        assert_eq!(attained(a,i,t[i]),p[i]);
                        let v=values[i].unwrap();
                        let cmp=compare_twelfths(v,p[i]);
                        if cmp!=std::cmp::Ordering::Equal {
                            assert_eq!(cmp,if i==0 { Less } else { Greater });
                            let up=i==0;
                            let bits=if up==(v>=0.) { v.to_bits()+1 } else { v.to_bits()-1 };
                            assert_eq!(compare_twelfths(f64::from_bits(bits),p[i]),
                                       if i==0 { Greater } else { Less });
                        }
                    }
                }
            }
        }
        assert!(admit>512 && reject>100);
        assert_eq!(t_seen,[true,true,false,true]);
    }
}
