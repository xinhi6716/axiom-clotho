//! Fourth-square terminal-voltage forecast with a shared, nonlinear series
//! voltage g at the independently achieved currents. On one registered density
//! and branch, assume V(L) = Q(L) + g(I_L), where Q is quadratic in drawn
//! side. No cubic model for g, current inferred from nominal area, or voltage
//! of the held square is used. Three source sizes cannot validate Q.
//!
//! For exact side weights w, the unknown lead correction is
//! W = g(I*) - sum w_i g(I_i). Write D = I* - sum w_i I_i. If g' is absolutely
//! continuous and the independently established bound is m <= g'' <= M almost
//! everywhere, the Peano kernel K(t) = (I*-t)_+ - sum w_i (I_i-t)_+ yields
//! W = D g'(r) + integral (K(t) - D 1[t<r]) g''(t) dt. Integration starts at
//! the smallest of the four currents and, if relevant, the slope anchor r.
//! The sign areas of this piecewise affine kernel give the **sharp** closed
//! range (bang-bang curvatures on its sign cells attain both endpoints).
//! If D=0, no slope anchor is needed and arbitrary linear lead cancels. If
//! D!=0, a curvature cap alone cannot bound W: adding arbitrary affine slope
//! preserves that cap. Convexity of g does not, in general, fix W's sign.
//!
//! Currents and curvature must be calibrated on the same physical path and
//! in the same state/range. Endpoint sharpness is for this derivative class,
//! not a stronger analytic, global passivity, or strictly C² prior. Several
//! forecasts' marginal extrema need not be attainable by the *same* g.

use crate::iv_forest_rational::Rat;
use std::cmp::Ordering;

/// Outward-rounded exact finite endpoints; inner None means directional f64
/// overflow, not physically unbounded support.
pub type PeanoBand = [Option<f64>; 2];

#[derive(Clone, Copy, Debug)]
pub struct PeanoSlopeAnchor {
    /// Independently registered current of the differential lead calibration.
    pub current_a: f64,
    pub slope_v_per_a: [f64; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PeanoLeadStatus {
    Projected,
    Unqualified,
    OutOfCalibration,
    MissingSlope,
}

#[derive(Clone, Debug)]
struct Band(Rat, Rat);

impl Band {
    fn zero() -> Self { Self(Rat::from_i64(0), Rat::from_i64(0)) }

    fn parse(b: [f64; 2], name: &str) -> Result<Self, String> {
        if !b.iter().all(|x| x.is_finite()) || b[0] > b[1] {
            return Err(format!("{name} band must be finite, ordered and closed"));
        }
        Ok(Self(Rat::from_f64(b[0]), Rat::from_f64(b[1])))
    }

    fn add(&self, b: &Self) -> Self { Self(self.0.add(&b.0), self.1.add(&b.1)) }

    fn scale(&self, c: &Rat) -> Self {
        match c.sign() {
            Ordering::Less => Self(self.1.mul(c), self.0.mul(c)),
            _ => Self(self.0.mul(c), self.1.mul(c)),
        }
    }

    fn intersection(&self, b: &Self) -> Option<Self> {
        let lo = self.0.clone().max(b.0.clone());
        let hi = self.1.clone().min(b.1.clone());
        (lo <= hi).then_some(Self(lo, hi))
    }

    fn display(&self) -> PeanoBand { [self.0.bracket()[0], self.1.bracket()[1]] }
}

#[derive(Clone, Debug)]
pub struct PeanoLeadForecast {
    pub status: PeanoLeadStatus,
    /// Held terminal voltage after the lead correction.
    pub voltage_v: Option<PeanoBand>,
    /// Sharp signed bound on g(I*) - sum w_i g(I_i).
    pub correction_v: Option<PeanoBand>,
    /// Unadjusted weighted sum of source voltage intervals, *not a prediction*
    /// unless the lead correction is zero.
    pub unadjusted_voltage_v: Option<PeanoBand>,
    /// Signed, independently computed first-moment defect D in amperes.
    pub moment_a: Option<PeanoBand>,
    /// Positive integral, in A², for the effective (possibly anchored) kernel.
    pub positive_kernel_a2: Option<PeanoBand>,
    /// Nonpositive integral in A², not its absolute magnitude.
    pub negative_kernel_a2: Option<PeanoBand>,
    exact: Option<(Band, Band)>,
}

impl PeanoLeadForecast {
    fn hold(status: PeanoLeadStatus) -> Self {
        Self { status, voltage_v: None, correction_v: None, unadjusted_voltage_v: None,
            moment_a: None, positive_kernel_a2: None, negative_kernel_a2: None, exact: None }
    }

    /// Compare an independent fourth-size voltage against the exact frozen
    /// support, not a rounded display. None for an unissued (HOLD) forecast.
    pub fn score_held_voltage(&self, held: [f64; 2]) -> Result<Option<bool>, String> {
        self.score_joint(Some(held), None)
    }

    /// Compare an independently measured lead correction against its exact
    /// forecast. A correction is a separate observable, not a held voltage.
    pub fn score_correction(&self, correction: [f64; 2]) -> Result<Option<bool>, String> {
        self.score_joint(None, Some(correction))
    }

    /// Require one lead correction to explain both bands, if supplied. A
    /// correction that merely passes its own marginal cannot be used a
    /// second time at a different value to explain the held voltage.
    pub fn score_joint(&self, held: Option<[f64; 2]>, correction: Option<[f64; 2]>)
        -> Result<Option<bool>, String>
    {
        if held.is_none() && correction.is_none() {
            return Err("supply a held voltage or independent lead correction".into());
        }
        let held = held.map(|b| Band::parse(b, "held voltage")).transpose()?;
        let correction = correction.map(|b| Band::parse(b, "observed correction")).transpose()?;
        let Some((base, witness)) = &self.exact else { return Ok(None) };
        let bound = match correction {
            Some(c) => match witness.intersection(&c) {
                Some(x) => x,
                None => return Ok(Some(false)),
            },
            None => witness.clone(),
        };
        Ok(Some(held.map_or(true, |v| base.add(&bound).intersection(&v).is_some())))
    }
}

fn zero() -> Rat { Rat::from_i64(0) }

/// Add the positive and negative integrals on one linear segment by splitting
/// at the exact zero if needed. No sampled sign decision or tiny-area epsilon.
fn sign_areas(dx: &Rat, a: &Rat, b: &Rat, pos: &mut Rat, neg: &mut Rat) {
    let two = Rat::from_i64(2);
    if a.sign() != Ordering::Less && b.sign() != Ordering::Less {
        *pos = pos.add(&dx.mul(&a.add(b)).div(&two));
    } else if a.sign() != Ordering::Greater && b.sign() != Ordering::Greater {
        *neg = neg.add(&dx.mul(&a.add(b)).div(&two));
    } else {
        let (high, low) = if a > b { (a, b) } else { (b, a) };
        let factor = dx.div(&two.mul(&high.sub(low)));
        *pos = pos.add(&factor.mul(&high.mul(high)));
        *neg = neg.sub(&factor.mul(&low.mul(low)));
    }
}

/// Project a fourth drawn square at its known achieved current, using a
/// **separately calibrated** curvature band (V/A²) valid on the full supplied
/// current span (A). Source voltage bands are independent closed hard bounds;
/// the geometry quadratic is otherwise unconstrained. The independent slope
/// (V/A) may be at any certified achieved current, not necessarily an endpoint.
/// Without an anchor a nonzero exact D is a scientific HOLD, not zero by tolerance.
///
/// `qualified` attests the same actual density, stable branch/state, voltage
/// plane and transferable nonlinear lead across sizes. The four currents must
/// have one sign or all be zero (finite positive area). No source/held voltage
/// matching is used to choose the law, slope, curvature, or registration.
#[allow(clippy::too_many_arguments)]
pub fn forecast_square_peano_lead(
    train_sides: [f64; 3],
    held_side: f64,
    train_current_a: [f64; 3],
    held_current_a: f64,
    train_voltage_v: [[f64; 2]; 3],
    calibrated_current_a: [f64; 2],
    curvature_v_per_a2: [f64; 2],
    slope_anchor: Option<PeanoSlopeAnchor>,
    qualified: bool,
) -> Result<PeanoLeadForecast, String> {
    let all_sides = [train_sides[0], train_sides[1], train_sides[2], held_side];
    for (i, &s) in all_sides.iter().enumerate() {
        if !s.is_finite() || s <= 0.0 || all_sides[..i].contains(&s) {
            return Err("the four drawn sides must be distinct, positive and finite".into());
        }
    }
    let same_polarity = |x: f64| (x == 0.0 && held_current_a == 0.0) ||
        (x != 0.0 && held_current_a != 0.0 && x.is_sign_negative() == held_current_a.is_sign_negative());
    if !held_current_a.is_finite() || train_current_a.iter().any(|&x| !x.is_finite() || !same_polarity(x)) {
        return Err("the four achieved currents must be finite and have one sign or all zero".into());
    }
    let voltage = train_voltage_v.iter().map(|&b| Band::parse(b, "source voltage"))
        .collect::<Result<Vec<_>, _>>()?;
    let domain = Band::parse(calibrated_current_a, "calibrated current")?;
    let curvature = Band::parse(curvature_v_per_a2, "lead curvature")?;
    let anchor = match slope_anchor {
        None => None,
        Some(a) => {
            if !a.current_a.is_finite() { return Err("slope anchor current must be finite".into()); }
            Some((Rat::from_f64(a.current_a), Band::parse(a.slope_v_per_a, "lead slope")?))
        }
    };
    if !qualified { return Ok(PeanoLeadForecast::hold(PeanoLeadStatus::Unqualified)); }

    let l = train_sides.map(Rat::from_f64);
    let h = Rat::from_f64(held_side);
    let w: [Rat; 3] = std::array::from_fn(|i| {
        let (j,k) = ((i+1)%3, (i+2)%3);
        h.sub(&l[j]).mul(&h.sub(&l[k])).div(&l[i].sub(&l[j]).mul(&l[i].sub(&l[k])))
    });
    let x = train_current_a.map(Rat::from_f64);
    let star = Rat::from_f64(held_current_a);
    let mut d = star.clone();
    let mut base = Band::zero();
    for i in 0..3 {
        d = d.sub(&w[i].mul(&x[i]));
        base = base.add(&voltage[i].scale(&w[i]));
    }
    let mut result = PeanoLeadForecast::hold(PeanoLeadStatus::OutOfCalibration);
    result.moment_a = Some(d.bracket());
    result.unadjusted_voltage_v = Some(base.display());
    // A separate slope is mathematically irrelevant when D is exactly zero.
    let effective_anchor = if d.sign() == Ordering::Equal { None } else { anchor.as_ref() };
    let mut knots = x.to_vec();
    knots.push(star.clone());
    if let Some((r, _)) = effective_anchor { knots.push(r.clone()); }
    if knots.iter().any(|a| a < &domain.0 || a > &domain.1) {
        return Ok(result);
    }
    if d.sign() != Ordering::Equal && effective_anchor.is_none() {
        result.status = PeanoLeadStatus::MissingSlope;
        return Ok(result);
    }
    knots.sort();
    knots.dedup();
    let kernel = |t: &Rat| {
        let mut v = star.sub(t).max(zero());
        for i in 0..3 { v = v.sub(&w[i].mul(&x[i].sub(t).max(zero()))); }
        v
    };
    let mut pos = zero();
    let mut neg = zero();
    for ab in knots.windows(2) {
        // Pick the proper one-sided value at the anchor (the step in the
        // kernel has no effect at a single point, but matters per segment).
        let shift = if effective_anchor.map_or(false, |(r,_)| &ab[1] <= r) { d.clone() } else { zero() };
        let a = kernel(&ab[0]).sub(&shift);
        let b = kernel(&ab[1]).sub(&shift);
        sign_areas(&ab[1].sub(&ab[0]), &a, &b, &mut pos, &mut neg);
    }
    let affine = effective_anchor.map_or_else(Band::zero, |(_, p)| p.scale(&d));
    let correction = curvature.scale(&pos).add(&curvature.scale(&neg)).add(&affine);
    result.status = PeanoLeadStatus::Projected;
    result.positive_kernel_a2 = Some(pos.bracket());
    result.negative_kernel_a2 = Some(neg.bracket());
    result.voltage_v = Some(base.add(&correction).display());
    result.correction_v = Some(correction.display());
    result.exact = Some((base, correction));
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(c: [f64;2], h: f64, v: [[f64;2];3], a: Option<PeanoSlopeAnchor>)
        -> PeanoLeadForecast {
        forecast_square_peano_lead([1.,2.,3.],4.,[1.,4.,9.],h,v,[0.,24.],c,a,true).unwrap()
    }
    fn band(a:f64,b:f64)->Option<PeanoBand> { Some([Some(a),Some(b)]) }
    fn anchor(x:f64, s:[f64;2])->Option<PeanoSlopeAnchor> {
        Some(PeanoSlopeAnchor { current_a:x, slope_v_per_a:s })
    }

    #[test]
    fn shared_convex_lead_has_both_correction_signs() {
        // w=[1,-3,3], D=0, K crosses at 11/2. Not a pointwise triangle bound.
        let r=fixture([0.,1.],16.,[[0.;2];3],None);
        assert_eq!(r.status,PeanoLeadStatus::Projected);
        assert_eq!(r.moment_a,band(0.,0.));
        assert_eq!(r.positive_kernel_a2,band(36.75,36.75));
        assert_eq!(r.negative_kernel_a2,band(-6.75,-6.75));
        assert_eq!(r.correction_v,band(-6.75,36.75));
        assert_eq!(r.voltage_v,r.correction_v);
        let s=fixture([-1.,1.],16.,[[0.;2];3],None);
        assert_eq!(s.voltage_v,band(-43.5,43.5));
        // The conventional Taylor triangle around the held current gives ±402.
        assert_eq!((15_f64.powi(2)+3.*12_f64.powi(2)+3.*7_f64.powi(2))/2.,402.);
    }

    #[test]
    fn predicts_held_terminal_voltage_not_just_a_derivative_or_lead_bound() {
        // Q(L)=L²+3L+3 and g(I)=I²/2. Source V are the measured terminals.
        let r=fixture([1.;2],16.,[[7.5;2],[21.;2],[61.5;2]],None);
        assert_eq!(r.unadjusted_voltage_v,band(129.,129.));
        assert_eq!(r.correction_v,band(30.,30.));
        assert_eq!(r.voltage_v,band(159.,159.));
        assert_eq!(r.score_held_voltage([159.;2]).unwrap(),Some(true));
        assert_eq!(r.score_held_voltage([129.;2]).unwrap(),Some(false));
        // An irrelevant slope, even outside domain, cannot change a balanced result.
        let other=fixture([1.;2],16.,[[7.5;2],[21.;2],[61.5;2]],anchor(-99.,[7.;2]));
        assert_eq!(other.voltage_v,r.voltage_v);
    }

    #[test]
    fn off_moment_with_even_one_ulp_needs_an_independent_slope() {
        let h=f64::from_bits(16.0_f64.to_bits()+1);
        let r=fixture([0.;2],h,[[0.;2];3],None);
        assert_eq!(r.status,PeanoLeadStatus::MissingSlope);
        assert_eq!(r.voltage_v,None);
        assert_eq!(r.score_held_voltage([0.;2]).unwrap(),None);
        assert_eq!(r.moment_a,band(h-16.,h-16.));
        let r=fixture([0.;2],15.5,[[0.;2];3],anchor(7.,[-3.,7.]));
        assert_eq!(r.correction_v,band(-3.5,1.5));
        assert_eq!(r.score_correction([-3.5;2]).unwrap(),Some(true));
    }

    #[test]
    fn true_extremizing_leads_for_anchor_before_inside_and_after_current_hull() {
        // Independently constructed extremal continuous-slope leads by integrating
        // forward piecewise d²g/dI² in {-2,3}, with g'(r) in [-3,7]. The correct
        // sign cells change with the slope-anchor position. D=-1/2.
        let expected=[
            (0.,-1529./16.,1851./16.), (1.,-1505./16.,1835./16.),
            (5.5,-1397./16.,1763./16.), (9.,-181./2.,921./8.),
            (16.,-195./2.,1005./8.), (20.,-203./2.,1053./8.),
        ];
        for (r,lo,hi) in expected {
            let f=fixture([-2.,3.],15.5,[[0.;2];3],anchor(r,[-3.,7.]));
            assert_eq!(f.correction_v,band(lo,hi),"r={r}");
            assert_eq!(f.score_correction([lo;2]).unwrap(),Some(true));
            assert_eq!(f.score_correction([hi;2]).unwrap(),Some(true));
        }
    }

    #[test]
    fn registered_forward_checks_both_polarities_permutations_and_arbitrary_anchor() {
        let l=[1.,2.,4.]; let h=3.;
        let q=|s:f64| 2.-3.*s+s*s;
        for j in [-2.,-0.25,0.5,4.] {
            let g=|i:f64| 7.+3.*i-i*i/2.;
            let x=l.map(|s|j*(s+0.5)*(s+0.5));
            let v: [[f64;2];3] = std::array::from_fn(|i|[q(l[i])+g(x[i]);2]);
            for shift in [0.,0.125,-0.125] {
                let star=j*(h+0.5)*(h+0.5)+shift;
                for r in [-32.,0.,5.,32.] {
                    for order in [[0,1,2],[1,0,2],[2,0,1],[2,1,0]] {
                        let f=forecast_square_peano_lead(order.map(|i|l[i]),h,order.map(|i|x[i]),
                            star,order.map(|i|v[i]),[-128.,128.],[-1.;2],anchor(r,[3.-r;2]),true).unwrap();
                        assert_eq!(f.voltage_v,band(q(h)+g(star),q(h)+g(star)));
                    }
                }
            }
        }
    }

    #[test]
    fn repeated_currents_and_zero_density_need_no_unjustified_slope() {
        for x in [-3.,-0.,2.] {
            let f=forecast_square_peano_lead([1.,2.,3.],4.,[x;3],x,[[1.;2],[2.;2],[3.;2]],
                [x,x],[-1000.,1000.],None,true).unwrap();
            assert_eq!(f.correction_v,band(0.,0.));
            assert_eq!(f.voltage_v,band(4.,4.));
        }
    }

    #[test]
    fn weighted_raw_box_and_joint_observations_use_one_correction() {
        let f=fixture([0.,1.],16.,[[1.,2.],[5.,7.],[3.,4.]],None);
        // Raw w=(1,-3,3): base [-11,-1]. Full terminal [-17.75,35.75].
        assert_eq!(f.unadjusted_voltage_v,band(-11.,-1.));
        assert_eq!(f.voltage_v,band(-17.75,35.75));
        assert_eq!(f.score_held_voltage([35.75;2]).unwrap(),Some(true));
        assert_eq!(f.score_correction([-6.75;2]).unwrap(),Some(true));
        assert_eq!(f.score_joint(Some([35.75;2]),Some([-6.75;2])).unwrap(),Some(false));
        assert_eq!(f.score_joint(Some([35.75;2]),Some([36.75;2])).unwrap(),Some(true));
        assert!(f.score_joint(None,None).is_err());
    }

    #[test]
    fn exact_nondyadic_and_outer_neighbor_only_never_scores_as_exact() {
        // w for L=(1,2,4) at 3 are (-1/3,1,1/3). Equal currents remove the lead.
        let f=forecast_square_peano_lead([1.,2.,4.],3.,[1.;3],1.,[[0.;2],[0.;2],[1.;2]],
            [1.,1.],[-1.,1.],None,true).unwrap();
        let [lo,hi]=f.voltage_v.unwrap().map(Option::unwrap);
        assert_eq!(lo.to_bits()+1,hi.to_bits());
        assert_eq!(f.score_held_voltage([lo;2]).unwrap(),Some(false));
        assert_eq!(f.score_held_voltage([hi;2]).unwrap(),Some(false));
        assert_eq!(f.score_held_voltage([lo,hi]).unwrap(),Some(true));
    }

    #[test]
    fn bound_provenance_range_and_malformed_inputs_do_not_issue_a_prediction() {
        let v=[[0.;2];3];
        let call=|s,h,x,y,domain,k,a,b| forecast_square_peano_lead(s,h,x,y,v,domain,k,a,b);
        let (s,x)=([1.,2.,3.],[1.,4.,9.]);
        let f=call(s,4.,x,16.,[1.,15.],[-1.,1.],None,true).unwrap();
        assert_eq!(f.status,PeanoLeadStatus::OutOfCalibration);
        assert_eq!(f.correction_v,None);
        let f=call(s,4.,x,15.,[1.,16.],[-1.,1.],anchor(0.,[-3.,7.]),true).unwrap();
        assert_eq!(f.status,PeanoLeadStatus::OutOfCalibration);
        let f=call(s,4.,x,16.,[1.,16.],[-1.,1.],None,false).unwrap();
        assert_eq!(f.status,PeanoLeadStatus::Unqualified);
        assert!(call(s,3.,x,16.,[1.,16.],[-1.,1.],None,true).is_err());
        assert!(call(s,4.,x,-16.,[-16.,16.],[-1.,1.],None,true).is_err());
        assert!(call(s,4.,[1.,0.,4.],16.,[0.,16.],[-1.,1.],None,true).is_err());
        assert!(call(s,4.,x,16.,[16.,1.],[-1.,1.],None,false).is_err());
        assert!(call(s,4.,x,16.,[1.,16.],[1.,-1.],None,false).is_err());
        assert!(call(s,4.,x,16.,[1.,16.],[-1.,1.],anchor(f64::NAN,[1.;2]),true).is_err());
        assert!(f.score_held_voltage([f64::NAN,2.]).is_err());
    }
}
