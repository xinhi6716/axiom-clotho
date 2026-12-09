//! Predict the array-minus-single terminal voltage when equal local currents
//! cannot be assumed. All voltages refer to the same qualified sense plane.
//!
//! The independently certified branch model is I_j(v) = alpha_j F(v),
//! alpha_j > 0, relative to the *single-cell* reference law F. If the
//! achieved single and total array currents are i and m*i, the array's
//! reference-equivalent current is i/g, g = sum(alpha_j)/m. Thus
//!
//!   V_array - V_single = H(m*i) - H(i) + f(i/g) - f(i),  f = inverse(F).
//!
//! The local term is a signed inverse secant times i/g-i. For |g-1| <= eta
//! and an absolute inverse-slope bound S its magnitude is at most
//! S*|i|*eta/(1-eta). Using signed slope and gain intervals often tightens
//! one endpoint. This is conditional on a single-valued qualified branch
//! over the entire required current span. No global device monotonicity is
//! inferred. Equal geometry, equal current fractions, and one SHORT do not
//! certify the branch model, its *absolute* gain, or its inverse-slope span.
//! Relative branch fractions always sum to one, regardless of absolute gain.
//!
//! A non-excluded delayed observation is not evidence that the fixture or
//! branch law is true. The joint scorer shares the fixture but treats each
//! bounded local mismatch as free; it does not fit a common trajectory.

use crate::iv_forest_rational::Rat;
use crate::iv_square_lead_coupon::{clip_closed, LeadCouponBand, LeadCouponFit, LeadCouponStatus};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MeanGainBound {
    /// |g-1| <= eta, 0 <= eta < 1. Construct 1 +/- eta in *exact* arithmetic.
    Relative(f64),
    /// Independently determined closed absolute mean gain [g_min,g_max], g_min > 0.
    Interval([f64; 2]),
}

#[derive(Clone, Copy, Debug)]
pub struct SharingProbe {
    pub copies: u32,
    /// Achieved signed singleton current; achieved array total must be exactly m*i.
    pub single_current_a: f64,
    pub mean_gain: MeanGainBound,
    /// Bounds on all signed secants of the inverse branch between the
    /// required currents. For a Lipschitz magnitude only, supply [-S,S].
    pub inverse_slope_v_per_a: [f64; 2],
    pub inverse_domain_a: [f64; 2],
    /// Same sense plane, matched achieved total, state, and shared H; no
    /// unmodelled per-branch series drop or thermal interaction.
    pub common_plane_qualified: bool,
    /// The *reference* single-cell law scales by alpha_j > 0 in each
    /// parallel branch throughout this comparison; equal fractions do not suffice.
    pub scaled_law_qualified: bool,
    /// Absolute mean gain independently bounded, not estimated from this contrast.
    pub gain_qualified: bool,
    /// The inverse-slope and covered current domain are independently bounded.
    pub slope_qualified: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SharingStatus {
    Bounded,
    Unqualified,
    OutsideInverseDomain,
    FixtureIncompatible,
}
impl SharingStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bounded => "bounded_contrast",
            Self::Unqualified => "hold_unqualified",
            Self::OutsideInverseDomain => "hold_inverse_domain",
            Self::FixtureIncompatible => "incompatible_fixture_controls",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SharingSign { Negative, IncludesZero, Positive }
impl SharingSign {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Negative => "strictly_negative",
            Self::IncludesZero => "includes_zero",
            Self::Positive => "strictly_positive",
        }
    }
}

#[derive(Clone, Debug)]
pub struct SharingPrediction {
    pub status: SharingStatus,
    /// Separate terms, each with two directed binary64 neighbors per exact endpoint.
    /// A missing *inner* display neighbor denotes overflow, not unbounded physics.
    pub mismatch_v: Option<LeadCouponBand>,
    pub fixture_contrast_v: Option<LeadCouponBand>,
    pub terminal_contrast_v: Option<LeadCouponBand>,
    terminal: Option<[Rat; 2]>,
}

impl SharingPrediction {
    /// Strict sign, compared before rounding or underflow.
    pub fn sign(&self) -> Option<SharingSign> {
        self.terminal.as_ref().map(|[lo,hi]| {
            if lo > &zero() { SharingSign::Positive }
            else if hi < &zero() { SharingSign::Negative }
            else { SharingSign::IncludesZero }
        })
    }
    /// Some(false): the qualified hard interval and delayed observation are
    /// disjoint. Some(true) means overlap only. None is no qualified prediction.
    pub fn score(&self, observed_v: [f64; 2]) -> Result<Option<bool>, String> {
        if !ordered(observed_v) { return Err("finite ordered observed contrast required".into()); }
        let [l,u] = observed_v.map(Rat::from_f64);
        Ok(self.terminal.as_ref().map(|[a,b]| a <= &u && &l <= b))
    }
}

fn zero() -> Rat { Rat::from_i64(0) }
fn one() -> Rat { Rat::from_i64(1) }
fn ordered(v: [f64; 2]) -> bool { v[0].is_finite() && v[1].is_finite() && v[0] <= v[1] }
fn cube(x: &Rat) -> Rat { x.mul(x).mul(x) }
fn display([a,b]: &[Rat;2]) -> LeadCouponBand { LeadCouponBand { lower: a.bracket(), upper: b.bracket() } }
fn blank(status: SharingStatus) -> SharingPrediction {
    SharingPrediction { status, mismatch_v: None, fixture_contrast_v: None, terminal_contrast_v: None, terminal: None }
}

struct Terms {
    // Regression row of H(m*i)-H(i), *not* m H(i)-H(i).
    a: Rat,
    b: Rat,
    local: [Rat; 2],
}

fn terms(probe: &SharingProbe) -> Result<Result<Terms, SharingStatus>, String> {
    let p = probe;
    if p.copies < 2 || !p.single_current_a.is_finite()
        || !ordered(p.inverse_slope_v_per_a) || !ordered(p.inverse_domain_a) {
        return Err("need >=2 copies, finite signed current, ordered inverse-slope and domain bounds".into());
    }
    let gain = match p.mean_gain {
        MeanGainBound::Relative(eta) => {
            if !eta.is_finite() || !(0.0..1.0).contains(&eta) {
                return Err("relative mean-gain bound must satisfy 0 <= eta < 1".into());
            }
            let e = Rat::from_f64(eta);
            [one().sub(&e), one().add(&e)]
        },
        MeanGainBound::Interval(g) => {
            if !ordered(g) || g[0] <= 0. {
                return Err("absolute mean-gain interval must be finite, ordered and strictly positive".into());
            }
            g.map(Rat::from_f64)
        }
    };
    if !(p.common_plane_qualified && p.scaled_law_qualified && p.gain_qualified && p.slope_qualified) {
        return Ok(Err(SharingStatus::Unqualified));
    }
    let i = Rat::from_f64(p.single_current_a);
    let mut reference = [i.div(&gain[0]), i.div(&gain[1])];
    reference.sort();
    let [l,u] = p.inverse_domain_a.map(Rat::from_f64);
    if i < l || i > u || reference[0] < l || reference[1] > u {
        // Never prune a possible gain merely because a slope was not measured there.
        return Ok(Err(SharingStatus::OutsideInverseDomain));
    }
    let delta = [reference[0].sub(&i), reference[1].sub(&i)];
    let [s,t] = p.inverse_slope_v_per_a.map(Rat::from_f64);
    let mut corners = [s.mul(&delta[0]), t.mul(&delta[0]), s.mul(&delta[1]), t.mul(&delta[1])];
    corners.sort();
    let m = Rat::from_i64(i64::from(p.copies));
    Ok(Ok(Terms {
        a: m.sub(&one()).mul(&i),
        b: cube(&m).sub(&one()).mul(&cube(&i)),
        local: [corners[0].clone(), corners[3].clone()],
    }))
}

fn fixture_gate(f: &LeadCouponFit) -> Option<SharingStatus> {
    match f.status {
        LeadCouponStatus::Unqualified => Some(SharingStatus::Unqualified),
        LeadCouponStatus::Incompatible => Some(SharingStatus::FixtureIncompatible),
        LeadCouponStatus::Feasible => None,
    }
}

/// Predict a signed delayed contrast under a single shared cubic fixture.
/// Each linear fixture extreme is taken over the joint coupon polygon, not
/// independent r/k projection corners. No held observation is used in prediction.
pub fn predict_sharing_contrast(fixture: &LeadCouponFit, probe: &SharingProbe)
    -> Result<SharingPrediction,String> {
    let terms = terms(probe)?;
    if let Some(s) = fixture_gate(fixture) { return Ok(blank(s)); }
    let Terms {a,b,local} = match terms { Ok(t) => t, Err(s) => return Ok(blank(s)) };
    let values = fixture.exact_vertices().iter().map(|p| a.mul(&p[0]).add(&b.mul(&p[1])));
    let lo = values.clone().min().expect("feasible fixture has vertices");
    let hi = values.max().expect("feasible fixture has vertices");
    let terminal = [lo.add(&local[0]), hi.add(&local[1])];
    Ok(SharingPrediction {
        status: SharingStatus::Bounded,
        mismatch_v: Some(display(&local)),
        fixture_contrast_v: Some(display(&[lo, hi])),
        terminal_contrast_v: Some(display(&terminal)),
        terminal: Some(terminal),
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SharingJointStatus {
    NotExcluded, ExcludedBySharedLead, Unqualified, OutsideInverseDomain, FixtureIncompatible,
}
impl SharingJointStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NotExcluded => "not_excluded_by_sharing_bounds",
            Self::ExcludedBySharedLead => "excluded_by_shared_lead",
            Self::Unqualified => "hold_unqualified",
            Self::OutsideInverseDomain => "hold_inverse_domain",
            Self::FixtureIncompatible => "incompatible_fixture_controls",
        }
    }
}

/// Apply all contrasts to the *same* fixture. For observed [v,w] and local
/// term in [l,u], the lead must satisfy v-u <= a*r+b*k <= w-l. A nonempty
/// result is a necessary condition only; rows need not share a realizable
/// local curve or gain. Qualification is checked before testing intersections.
pub fn score_sharing_contrasts_joint(fixture: &LeadCouponFit, reads: &[(SharingProbe,[f64;2])])
    -> Result<SharingJointStatus,String> {
    use SharingJointStatus as J;
    if reads.is_empty() || reads.len() > 128 {
        return Err("one to 128 preregistered contrast observations required".into());
    }
    let mut strips = Vec::with_capacity(reads.len());
    let mut missing = false;
    let mut outside = false;
    for (p,v) in reads {
        if !ordered(*v) { return Err("finite ordered observed contrast required".into()); }
        match terms(p)? {
            Err(SharingStatus::OutsideInverseDomain) => outside = true,
            Err(_) => missing = true,
            Ok(t) => strips.push((t, v.map(Rat::from_f64))),
        }
    }
    if let Some(s) = fixture_gate(fixture) {
        return Ok(if s == SharingStatus::FixtureIncompatible { J::FixtureIncompatible } else { J::Unqualified });
    }
    if missing { return Ok(J::Unqualified); }
    if outside { return Ok(J::OutsideInverseDomain); }
    let mut poly = fixture.exact_vertices().to_vec();
    for (t,[l,u]) in strips {
        poly = clip_closed(&poly, &t.a,&t.b,&u.sub(&t.local[0]));
        poly = clip_closed(&poly, &zero().sub(&t.a),&zero().sub(&t.b),&t.local[1].sub(&l));
        if poly.is_empty() { return Ok(J::ExcludedBySharedLead); }
    }
    Ok(J::NotExcluded)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_square_lead_coupon::{fit_lead_coupon, LeadCoupon, LeadCouponKind};

    fn fit(r:[f64;2], k:[f64;2]) -> LeadCouponFit {
        fit_lead_coupon(r,k,&[],true).unwrap()
    }
    fn probe(i:f64, gain:MeanGainBound, slope:[f64;2]) -> SharingProbe {
        SharingProbe {copies:2, single_current_a:i, mean_gain:gain, inverse_slope_v_per_a:slope,
            inverse_domain_a:[-64.,64.], common_plane_qualified:true, scaled_law_qualified:true,
            gain_qualified:true, slope_qualified:true}
    }
    fn point(x:f64)->[Option<f64>;2] { [Some(x);2] }
    fn short(x:f64)->LeadCoupon {
        LeadCoupon {id:format!("short-{x}"),kind:LeadCouponKind::MetalShort,
            current_a:[1.;2],voltage_v:[x;2],qualified:true}
    }

    #[test]
    fn magnitude_bound_is_attained_at_low_gain_but_signed_slope_tightens_other_end() {
        let f=fit([0.;2],[0.;2]);
        for i in [-3.,3.] {
            let broad=probe(i,MeanGainBound::Relative(0.25),[-2.,2.]);
            let pred=predict_sharing_contrast(&f,&broad).unwrap();
            assert_eq!(pred.status,SharingStatus::Bounded);
            let mismatch=pred.mismatch_v.unwrap();
            assert_eq!((mismatch.lower,mismatch.upper),(point(-2.),point(2.)));
        }
        let signed=probe(3.,MeanGainBound::Relative(0.25),[2.;2]);
        // g=3/4 or 5/4; the local differences are +2 and -6/5.
        let p=predict_sharing_contrast(&f,&signed).unwrap();
        let b=p.mismatch_v.unwrap();
        assert_eq!(b.lower,[Some(-f64::from_bits(1.2f64.to_bits()+1)),Some(-1.2)]);
        assert_eq!(b.upper,point(2.));
        let n=predict_sharing_contrast(&f,&SharingProbe{single_current_a:-3.,..signed}).unwrap();
        let b=n.mismatch_v.unwrap();
        assert_eq!(b.lower,point(-2.));
        assert_eq!(b.upper,[Some(1.2),Some(f64::from_bits(1.2f64.to_bits()+1))]);
    }

    #[test]
    fn equal_observed_split_does_not_certify_absolute_gain_or_cancel_local_law() {
        let f=fit([0.;2],[0.;2]);
        // Each of two equal branches carries 1 A, just like the singleton,
        // but each has alpha=1/2: the array voltage is f(2), not f(1).
        let p=probe(1.,MeanGainBound::Interval([0.5;2]),[2.;2]);
        let pred=predict_sharing_contrast(&f,&p).unwrap();
        assert_eq!(pred.sign(),Some(SharingSign::Positive));
        assert_eq!(pred.score([2.;2]).unwrap(),Some(true));
        assert_eq!(pred.score([0.;2]).unwrap(),Some(false));
        for unqualified in [SharingProbe{gain_qualified:false,..p},SharingProbe{scaled_law_qualified:false,..p},
            SharingProbe{common_plane_qualified:false,..p},SharingProbe{slope_qualified:false,..p}] {
            let result=predict_sharing_contrast(&f,&unqualified).unwrap();
            assert_eq!(result.status,SharingStatus::Unqualified);
            assert!(result.score([2.;2]).unwrap().is_none());
        }
        // Opposite signed branch slope reverses this positive-current effect.
        let p=SharingProbe{inverse_slope_v_per_a:[-2.;2],..p};
        assert_eq!(predict_sharing_contrast(&f,&p).unwrap().sign(),Some(SharingSign::Negative));
    }

    #[test]
    fn lack_of_domain_is_hold_not_implicit_gain_selection_or_falsification() {
        let f=fit([0.;2],[0.;2]);
        let p=SharingProbe{inverse_domain_a:[1.,3.],..probe(2.,MeanGainBound::Relative(0.5),[1.;2])};
        assert_eq!(predict_sharing_contrast(&f,&p).unwrap().status,SharingStatus::OutsideInverseDomain);
        let p=SharingProbe{inverse_domain_a:[1.,4.],..p};
        assert_eq!(predict_sharing_contrast(&f,&p).unwrap().status,SharingStatus::Bounded);
        // Only i/g in domain but not the reference i itself.
        let bad=SharingProbe{inverse_domain_a:[1.,1.],..probe(2.,MeanGainBound::Interval([2.;2]),[1.;2])};
        assert_eq!(predict_sharing_contrast(&f,&bad).unwrap().status,SharingStatus::OutsideInverseDomain);
    }

    #[test]
    fn exact_tiny_eta_zero_current_subnormal_current_and_overflow_keep_signed_decisions() {
        let f=fit([0.;2],[0.;2]);
        let eta=2f64.powi(-60);
        // 1 +/- eta would both round to 1 in binary64. Exact support is
        // [-eta/(1+eta), eta/(1-eta)] for unit current and unit inverse slope.
        let p=probe(1.,MeanGainBound::Relative(eta),[1.;2]);
        let a=predict_sharing_contrast(&f,&p).unwrap();
        assert_eq!(a.score([eta;2]).unwrap(),Some(true));
        assert_eq!(a.score([-eta;2]).unwrap(),Some(false));
        let az=predict_sharing_contrast(&f,&SharingProbe{single_current_a:-0.0,..p}).unwrap();
        assert_eq!(az.terminal_contrast_v.unwrap(),LeadCouponBand{lower:point(0.),upper:point(0.)});
        let f=fit([0.5;2],[0.;2]);
        let i=f64::from_bits(1);
        let p=probe(i,MeanGainBound::Relative(0.),[1.;2]);
        let a=predict_sharing_contrast(&f,&p).unwrap();
        assert_eq!(a.sign(),Some(SharingSign::Positive));
        assert_eq!(a.score([0.;2]).unwrap(),Some(false));
        assert_eq!(a.terminal_contrast_v.unwrap().lower,[Some(0.),Some(i)]);
        let p=SharingProbe{inverse_domain_a:[0.,f64::MAX],..probe(f64::MAX,MeanGainBound::Relative(0.),[0.;2])};
        let a=predict_sharing_contrast(&fit([0.;2],[1.;2]),&p).unwrap();
        assert_eq!(a.sign(),Some(SharingSign::Positive));
        assert_eq!(a.score([f64::MAX;2]).unwrap(),Some(false));
        assert_eq!(a.terminal_contrast_v.unwrap().lower,[Some(f64::MAX),None]);
    }

    #[test]
    fn lead_vertices_not_marginal_rectangle_define_the_contrast() {
        let f=fit_lead_coupon([0.,2.],[0.,2.],&[short(2.)],true).unwrap();
        let p=probe(1.,MeanGainBound::Relative(0.),[-1.,1.]);
        let predicted=predict_sharing_contrast(&f,&p).unwrap();
        let b=predicted.fixture_contrast_v.unwrap();
        // r+k=2, so r+7*k is [2,14], not [0,16].
        assert_eq!((b.lower,b.upper),(point(2.),point(14.)));
    }

    #[test]
    fn marginals_can_pass_but_no_one_shared_lead_even_with_mismatch_slack() {
        let f=fit([0.,4.],[0.;2]);
        let p=probe(1.,MeanGainBound::Relative(0.5),[1.;2]);
        // Delta spans [-1/3,1]. Each row fits alone, but not together.
        let a=predict_sharing_contrast(&f,&p).unwrap();
        for v in [0.,4.] { assert_eq!(a.score([v;2]).unwrap(),Some(true)); }
        assert_eq!(score_sharing_contrasts_joint(&f,&[(p,[0.;2]),(p,[4.;2])]).unwrap(),
            SharingJointStatus::ExcludedBySharedLead);
        // Two rows touched at r=0, delta=1; closed membership at equality.
        assert_eq!(score_sharing_contrasts_joint(&f,&[(p,[1.;2]),(p,[1.;2])]).unwrap(),
            SharingJointStatus::NotExcluded);
        let u=SharingProbe{common_plane_qualified:false,..p};
        assert_eq!(score_sharing_contrasts_joint(&f,&[(p,[0.;2]),(p,[4.;2]),(u,[0.;2])]).unwrap(),
            SharingJointStatus::Unqualified);
        let u=SharingProbe{inverse_domain_a:[1.;2],..p};
        assert_eq!(score_sharing_contrasts_joint(&f,&[(p,[0.;2]),(p,[4.;2]),(u,[0.;2])]).unwrap(),
            SharingJointStatus::OutsideInverseDomain);
        let bad=fit_lead_coupon([0.,2.],[0.;2],&[short(0.),short(2.)],true).unwrap();
        assert_eq!(score_sharing_contrasts_joint(&bad,&[(p,[0.;2])]).unwrap(),SharingJointStatus::FixtureIncompatible);
    }

    #[test]
    fn independent_nonlinear_branch_replay_preserves_all_planted_contrasts() {
        // g and x are dyadic; achieved i=g*x, total=m*i. Differential
        // slopes of f(x)=a*x+b*x^3 lie in [a,a+3*b*4^2] on [-4,4].
        // Unequal alternating gains (g/2,3g/2) produce m*i at common v=f(x).
        // These are exact representable synthetic observations, not device data.
        let mut checked=0;
        let mut equal_law_errors=0;
        for m in [2_u32,4] {for x in [-2.,-0.5,0.,0.5,2.] {for g in [0.5,0.75,1.,1.25,1.5] {
        for (r,k) in [(0.,0.),(1.,0.25)] {for (a,b) in [(0.5,0.),(1.,0.125)] {
            let i=x*g; let array_i=f64::from(m)*i;
            let individual_sum=(g*x/2.+3.*g*x/2.)*f64::from(m/2);
            assert_eq!(individual_sum,array_i);
            let local=|j:f64|a*j+b*j*j*j;
            let lead=|j:f64|r*j+k*j*j*j;
            let observed=local(x)+lead(array_i)-local(i)-lead(i);
            let probe=SharingProbe {copies:m,inverse_domain_a:[-4.,4.],
                ..probe(i,MeanGainBound::Interval([g;2]),[a,a+48.*b])};
            let fixture=fit([r;2],[k;2]);
            let pred=predict_sharing_contrast(&fixture,&probe).unwrap();
            assert_eq!(pred.score([observed;2]).unwrap(),Some(true));
            if observed!=lead(array_i)-lead(i) {equal_law_errors+=1;}
            checked+=1;
        }}}}}
        assert_eq!(checked,200);
        assert_eq!(equal_law_errors,128);
    }

    #[test]
    fn malformed_inputs_are_not_negative_scientific_results() {
        let f=fit([0.;2],[0.;2]);
        let p=probe(1.,MeanGainBound::Relative(0.),[1.;2]);
        for gain in [MeanGainBound::Relative(-0.1),MeanGainBound::Relative(1.),MeanGainBound::Relative(f64::NAN),
            MeanGainBound::Interval([0.,2.]),MeanGainBound::Interval([2.,1.])] {
            assert!(predict_sharing_contrast(&f,&SharingProbe{mean_gain:gain,..p}).is_err());
        }
        assert!(predict_sharing_contrast(&f,&SharingProbe{copies:1,..p}).is_err());
        assert!(score_sharing_contrasts_joint(&f,&[]).is_err());
        assert!(score_sharing_contrasts_joint(&f,&[(p,[f64::NEG_INFINITY,1.])]).is_err());
        assert!(predict_sharing_contrast(&f,&p).unwrap().score([2.,1.]).is_err());
    }
}
