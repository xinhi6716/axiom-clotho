//! Predict a held count-three **terminal** current from counts one and two.
//!
//! At one common, positive-directed, non-disturbing read, suppose each branch
//! has the same positive linear conductance, the shared lead has a finite
//! nonnegative resistance, and the additive background is common to all
//! counts. Then the raw current at count `n` is `I_n = b + A*n/(1+n*s)`,
//! with `A>0, s>=0` (for a resistor circuit, `A=V*g`, `s=R_shared*g`).
//! Supply signed currents oriented to this convention; never take abs or infer
//! orientation from the observations. Signed raw currents can be negative.
//! This conditional forecast neither validates the circuit nor infers an
//! intrinsic device voltage, an individual resistance, or a coverage rate.
use crate::iv_affine_coupon_projection::{outward_ratio, Z};
use std::cmp::Ordering;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SharedLeadCountStatus {
    MissingReadings,
    /// The two full input boxes do not guarantee a strictly positive increase.
    NotUniformlyIncreasing,
    /// Some values in the supplied boxes violate the finite passive model.
    /// This is not a declaration that every value is impossible.
    BackgroundNotUniformlyPassive,
    /// The common background was not measured; it was not set to zero.
    UnknownBackgroundEnvelope,
    /// Every combination of the supplied finite bounds admits the circuit.
    BoundedBackground,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SharedLeadCountForecast {
    pub status: SharedLeadCountStatus,
    /// Raw count-three current, in amperes. Sides round outward exactly once;
    /// inner None denotes overflow on that side, outer None means no forecast.
    pub triple_a: Option<[Option<f64>; 2]>,
    /// Baseline extending the *observed* one-to-two increment unchanged to
    /// count three, `2*I_2-I_1`. Not the circuit forecast for nonzero loading.
    pub additive_a: Option<[Option<f64>; 2]>,
    /// Attainment of the exact mathematical extrema of triple_a, before any
    /// outward rounding (not membership of the printed binary64 endpoints).
    pub attained: Option<[bool; 2]>,
}

fn no_forecast(status: SharedLeadCountStatus) -> SharedLeadCountForecast {
    SharedLeadCountForecast { status, triple_a: None, additive_a: None, attained: None }
}

// The integer represented by k * the minimum subnormal; does not scale the
// numerical current. The exact adapter accepts lattice numerator/denominator.
fn integer(k: u64) -> Z {
    Z::lattice(f64::from_bits(k))
}

fn twice(x: &Z) -> Z { x.add(x) }

// With x=U-b and d=D-U>0, passivity gives x>=d. Hence 3x-d>=2d>0.
// H = D + d*(x+d)/(3x-d) = b+3*(U-b)*(D-b)/(4*(U-b)-(D-b)).
fn bounded_side(u: &Z, d2: &Z, b: &Z, lower: bool) -> Option<f64> {
    let x = u.sub(b);
    let diff = d2.sub(u);
    let den = twice(&x).add(&x).sub(&diff);
    let num = d2.mul(&den).add(&diff.mul(&x.add(&diff)));
    outward_ratio(&num, &den, lower)
}

/// Forecast `I_3` without observing it. Inputs are optional *independent*
/// closed finite [lo,hi] ampere boxes on raw I_1, raw I_2 and common b.
/// Invalid present boxes always error, even when another reading is missing.
/// Missing background requests the unknown-background envelope. Missing raw
/// data or an input box not uniformly in the declared regime returns no band;
/// this routine does not cherry-pick a feasible subset of an ambiguous box.
///
/// For U=I_1, D=I_2, d=D-U>0 the increment ratio is
/// `(I_3-D)/d = (1+s)/(1+3s)`, sweeping (1/3,1] for finite s>=0. For any such
/// s, A=d(1+s)(1+2s)>0 and b=U-A/(1+s) recover the given U,D. Thus each
/// bound is sharp, not just endpoint substitution. With measured b the ratio
/// is `(x+d)/(3x-d)`, x=U-b, and a circuit exists iff x>=d. The ratio rises
/// with d, falls with x: H therefore rises with D and b and falls with U.
/// Opposite corners give the exact extrema on a uniformly qualified box.
/// The continuous image of the connected parameter box is the full interval.
pub fn forecast_shared_lead_count(
    single_a: Option<[f64; 2]>,
    double_a: Option<[f64; 2]>,
    background_a: Option<[f64; 2]>,
) -> Result<SharedLeadCountForecast, String> {
    use SharedLeadCountStatus::*;
    for (name, band) in [("single_a", single_a), ("double_a", double_a),
                         ("background_a", background_a)] {
        if let Some([lo, hi]) = band {
            if !lo.is_finite() || !hi.is_finite() || lo > hi {
                return Err(format!("{name} must be a finite ordered [lo,hi] ampere interval"));
            }
        }
    }
    let (Some(u), Some(d)) = (single_a, double_a) else {
        return Ok(no_forecast(MissingReadings));
    };
    if d[0] <= u[1] { return Ok(no_forecast(NotUniformlyIncreasing)); }
    let [u_lo, u_hi] = u.map(Z::lattice);
    let [d_lo, d_hi] = d.map(Z::lattice);
    let (status, triple_a, attained) = if let Some(b) = background_a {
        let [b_lo, b_hi] = b.map(Z::lattice);
        // b<=2U-D is equivalent to s>=0, including s=0 at equality.
        if b_hi.cmp(&twice(&u_lo).sub(&d_hi)) == Ordering::Greater {
            return Ok(no_forecast(BackgroundNotUniformlyPassive));
        }
        (BoundedBackground,
         [bounded_side(&u_hi, &d_lo, &b_lo, true), bounded_side(&u_lo, &d_hi, &b_hi, false)],
         [true, true])
    } else {
        let lower_num = twice(&twice(&d_lo)).sub(&u_hi);
        (UnknownBackgroundEnvelope,
         [outward_ratio(&lower_num, &integer(3), true),
          outward_ratio(&twice(&d_hi).sub(&u_lo), &integer(1), false)],
         [false, true])
    };
    let additive_a = [outward_ratio(&twice(&d_lo).sub(&u_hi), &integer(1), true),
                      outward_ratio(&twice(&d_hi).sub(&u_lo), &integer(1), false)];
    Ok(SharedLeadCountForecast {
        status, triple_a: Some(triple_a), additive_a: Some(additive_a),
        attained: Some(attained),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use SharedLeadCountStatus::*;

    fn point(x: f64) -> Option<[f64; 2]> { Some([x; 2]) }
    fn band(out: &SharedLeadCountForecast) -> [f64; 2] {
        out.triple_a.unwrap().map(Option::unwrap)
    }
    #[test]
    fn known_background_forward_worlds() {
        // Construct physical forward-model readings independently. Choose a
        // multiple of all three denominators so the observed outcomes and H
        // are exactly representable. Includes R=0 and negative observed I.
        for n in 1_i64..=4 {
            for m in 0_i64..=6 {
                let a = (n+m)*(n+2*m)*(n+3*m);
                for b in [-500_i64, 0, 17] {
                    let [u,d,h] = [1,2,3].map(|k| (b+a*k*n/(n+k*m)) as f64);
                    let p = forecast_shared_lead_count(point(u),point(d),point(b as f64)).unwrap();
                    assert_eq!(p.status, BoundedBackground);
                    assert_eq!(band(&p), [h,h]);
                    assert_eq!(p.attained, Some([true,true]));
                    assert_eq!(p.additive_a, Some([Some(2.*d-u);2]));
                    if m>0 { assert!(h<2.*d-u); } else { assert_eq!(h,2.*d-u); }
                }
            }
        }
    }

    #[test]
    fn uncertain_background_and_raw_aliases() {
        // Same observed U,D and distinct common offsets give different H.
        let f = |b| forecast_shared_lead_count(point(65.),point(85.),b).unwrap();
        assert_eq!(band(&f(point(5.))), [95.,95.]);
        assert_eq!(band(&f(point(25.))), [97.,97.]);
        assert_eq!(band(&f(Some([5.,25.]))), [95.,97.]);
        // Here the exact 1/3-slope lower limit is itself representable.
        let g = forecast_shared_lead_count(point(-9.),point(0.),None).unwrap();
        assert_eq!((g.status,band(&g),g.attained),(UnknownBackgroundEnvelope,[3.,9.],Some([false,true])));
        assert_eq!(g.additive_a,Some([Some(9.);2]));
        // s grows with an increasingly negative common offset.
        let almost = forecast_shared_lead_count(point(-9.),point(0.),point(-1e12)).unwrap();
        assert!(band(&almost)[0]>3. && band(&almost)[1]<3.000000001);
    }

    #[test]
    fn box_extrema_match_independent_rational_cube() {
        // Independent exact oracle using the original equations, enumerating
        // inclusive integer points (corners included), not endpoint formulas.
        let (u,d,b) = ([7_i64,10],[11_i64,13],[-9_i64,1]);
        let (mut mn,mut mx) = ((i64::MAX,1_i64),(i64::MIN/1000,1_i64));
        let mut first = true;
        for u in u[0]..=u[1] {
            for d in d[0]..=d[1] {
                for b in b[0]..=b[1] {
                    let den = 4*(u-b)-(d-b);
                    let nn = b*den+3*(u-b)*(d-b);
                    if first || nn*mn.1 < mn.0*den { mn=(nn,den); }
                    if first || nn*mx.1 > mx.0*den { mx=(nn,den); }
                    first = false;
                }
            }
        }
        let f = forecast_shared_lead_count(Some(u.map(|x|x as f64)),
            Some(d.map(|x|x as f64)),Some(b.map(|x|x as f64))).unwrap();
        let [lo,hi] = band(&f);
        // All candidate f64s near 10–20 have <=50 exact fractional bits.
        // Compare scaled dyadic outputs against hand-sized integer rationals.
        let cmp = |v:f64, r:(i64,i64)| {
            let scale = 1_i128<<50;
            let s = v * scale as f64; assert_eq!(s.fract(), 0.);
            (s as i128 * i128::from(r.1)).cmp(&(i128::from(r.0)*scale))
        };
        assert_ne!(cmp(lo,mn), Ordering::Greater);
        assert_eq!(cmp(f64::from_bits(lo.to_bits()+1),mn),Ordering::Greater);
        assert_ne!(cmp(hi,mx), Ordering::Less);
        assert_eq!(cmp(f64::from_bits(hi.to_bits()-1),mx),Ordering::Less);
        assert_eq!(f.attained,Some([true,true]));
        let h = forecast_shared_lead_count(Some([7.,10.]),Some([11.,13.]),None).unwrap();
        assert_eq!(h.additive_a,Some([Some(12.),Some(19.)]));
        assert_eq!(h.attained,Some([false,true]));
    }

    #[test]
    fn missing_malformed_and_partial_passivity_never_score() {
        let h = |u,d,b| forecast_shared_lead_count(u,d,b).unwrap();
        assert_eq!(h(None,point(1.),None),no_forecast(MissingReadings));
        assert_eq!(h(point(0.),None,point(0.)),no_forecast(MissingReadings));
        for pair in [(Some([0.,1.]),point(1.)),(point(0.),point(-1.)),
                     (Some([-2.,3.]),Some([1.,4.]))] {
            assert_eq!(h(pair.0,pair.1,None),no_forecast(NotUniformlyIncreasing));
        }
        for b in [Some([-6.,6.]),point(99.)] {
            assert_eq!(h(point(3.),point(5.),b),no_forecast(BackgroundNotUniformlyPassive));
        }
        assert_eq!(h(point(3.),point(5.),point(1.)).status,BoundedBackground);
        assert!(forecast_shared_lead_count(None,Some([0.,f64::INFINITY]),None).is_err());
        assert!(forecast_shared_lead_count(None,None,Some([f64::NAN,0.])).is_err());
        assert!(forecast_shared_lead_count(Some([1.,0.]),None,None).is_err());
    }

    #[test]
    fn binary64_boundary_is_exact_even_when_naive_steps_overflow() {
        let q=f64::from_bits(1);
        let p=forecast_shared_lead_count(point(0.),point(q),point(-q)).unwrap();
        assert_eq!(band(&p),[2.*q;2]); // s=0; native f64 products underflow
        let k=forecast_shared_lead_count(point(0.),point(q),None).unwrap();
        assert_eq!(band(&k),[q,2.*q]);
        assert_eq!(k.attained,Some([false,true])); // exact lower=4q/3, not q
        let m=f64::MAX;
        let p=forecast_shared_lead_count(point(-m),point(m),None).unwrap();
        assert_eq!(p.triple_a,Some([Some(m),None]));
        let a=2f64.powi(1023);
        // U=5a/4, D=3a/2, b=a so R=0, H=7a/4; intermediate 2U and
        // numerator products overflow native floating arithmetic.
        let z=forecast_shared_lead_count(point(1.25*a),point(1.5*a),point(a)).unwrap();
        assert_eq!(band(&z),[1.75*a;2]);
    }
}
