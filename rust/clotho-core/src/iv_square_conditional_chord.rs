//! Predict ONE as-yet unobserved raw terminal voltage at an independently
//! achieved current, conditional on two achieved endpoint readings and one
//! attained, exact interior reading of the same target branch.
//!
//! V(i)=X(i)+r i+k i³. The SAME fixture is used at every current. A same-size
//! single/matched-parallel calibration on the named training side gives a
//! closed convex (r,k) polygon. A target of another size is allowed ONLY if the
//! independently qualified fixture and sense plane transfer. Its endpoint and
//! prefix readings condition its own local X; these are not untouched whole-size
//! validation. No equality between local laws at different sizes is assumed.
//! Neither a second control size nor a metal SHORT may enter calibration.
//!
//! The family conditional on each feasible fixture consists of all C^{1,1}
//! functions X with c_lo <= X'' <= c_hi almost everywhere on the panel, given
//! its endpoint values. It must be independently admitted; fitting the three raw
//! voltages does not establish the premise. Piecewise quadratic extremizers
//! have continuous first derivatives but need not have continuous second
//! derivatives. A narrower constitutive law is not automatically this family.
//!
//! For a<b, sag z(i)=(raw endpoint chord - raw V(i))/((i-a)(b-i)/2)
//! cancels the shared linear r and leaves 2k(a+b+i) plus a triangular weighted
//! mean of X''. Normalize current x=(i-a)/(b-a); the curvature weight is
//! g_x(y)=2y/x for y<=x, and 2(1-y)/(1-x) otherwise. Given s<t, the ratio
//! g_t/g_s is nondecreasing (constant on both tails). Among all curvatures
//! giving the prefix mass p in [0,1], the minimum next mass is H(p)=F_t(F_s^-1(p)),
//! and the maximum is 1-H(1-p). They are attained by filling the left/right
//! tail first; convex mixtures give every intermediate value. Reflection handles
//! t<s. Conditioning clips the CONTINUOUS projection of the training polygon;
//! extrema over k can lie strictly between its vertices. This is a static
//! one-future-read support, not a voltage-command inverse or a joint sweep.

use crate::iv_forest_quadratic::{Quad, QuadField};
use crate::iv_forest_rational::Rat;
use crate::iv_square_lead_coupon::{fit_lead_coupon, LeadCouponKind, LeadCouponStatus};
use crate::iv_square_shared_chord::{ChordOrientation, SharedChordModel};
use std::cmp::Ordering::{Equal, Greater};

type Bracket = [Option<f64>; 2];
type Interval = [Rat; 2];

fn n(v: i64) -> Rat { Rat::from_i64(v) }
fn f(v: f64) -> Rat { Rat::from_f64(v) }
fn one_minus(v: &Rat) -> Rat { n(1).sub(v) }
fn neg(v: &Rat) -> Rat { n(0).sub(v) }
fn sq(v: &Rat) -> Rat { v.mul(v) }
fn valid(x: [f64; 2]) -> bool { x[0].is_finite() && x[1].is_finite() && x[0] <= x[1] }
fn rat(v: &Rat) -> Quad { QuadField::new(n(0)).expect("zero is nonnegative").rational(v.clone()) }

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ConditionalChordStatus { Predicted, PrefixIncompatible, Hold }
impl ConditionalChordStatus {
    pub fn as_str(self) -> &'static str {
        match self { Self::Predicted => "predicted", Self::PrefixIncompatible => "prefix_incompatible", Self::Hold => "hold" }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ConditionalChordRelation { Intersects, Disjoint, NoPrediction }
impl ConditionalChordRelation {
    pub fn as_str(self) -> &'static str {
        match self { Self::Intersects => "intersects", Self::Disjoint => "disjoint", Self::NoPrediction => "no_prediction" }
    }
}

#[derive(Clone, Debug)]
pub struct ConditionalChordForecast {
    pub status: ConditionalChordStatus,
    pub reason: &'static str,
    /// Each display is [closest binary64 <= exact, closest binary64 >= exact].
    /// Null within a pair means overflow on that side, never infinite support.
    pub lower_v: Option<Bracket>,
    pub upper_v: Option<Bracket>,
    /// Prefix-compatible calibrated k endpoints, each with both directed neighbors.
    pub conditioned_k_bounds: Option<[Bracket; 2]>,
    /// One attainable k for each extremal V (lower first, upper second).
    pub extremizing_k: Option<[Bracket; 2]>,
    exact_v: Option<[Quad; 2]>,
}

impl ConditionalChordForecast {
    fn empty(status: ConditionalChordStatus, reason: &'static str) -> Self {
        Self { status, reason, lower_v: None, upper_v: None, conditioned_k_bounds: None,
               extremizing_k: None, exact_v: None }
    }

    fn issued(values: [Quad; 2], k_range: Interval, attaining_k: Interval) -> Self {
        debug_assert!(values[0] <= values[1]);
        Self { status: ConditionalChordStatus::Predicted, reason: "sharp_same_fixture_same_curvature_next_raw_voltage",
               lower_v: Some(values[0].bracket()), upper_v: Some(values[1].bracket()),
               conditioned_k_bounds: Some(k_range.map(|k| k.bracket())),
               extremizing_k: Some(attaining_k.map(|k| k.bracket())), exact_v: Some(values) }
    }

    /// Delayed intersection of a closed raw-V observation with the original
    /// exact support. Never treats an outward rounded display as a witness.
    pub fn score_voltage(&self, observed_v: [f64; 2]) -> Result<ConditionalChordRelation, String> {
        if !valid(observed_v) { return Err("finite ordered observed raw voltage band required".into()); }
        let Some([lo, hi]) = &self.exact_v else { return Ok(ConditionalChordRelation::NoPrediction); };
        let [a,b] = observed_v.map(|v| rat(&f(v)));
        Ok(if b < *lo || a > *hi { ConditionalChordRelation::Disjoint } else { ConditionalChordRelation::Intersects })
    }
}

/// Intersect a calibrated closed k interval with c_lo <= target - coeff*k <= c_hi.
/// Retain point faces; in particular handle coeff=0 and a zero-width curvature.
fn clip_prefix(k: Interval, target: &Rat, coeff: &Rat, c: &Interval) -> Option<Interval> {
    if coeff.sign() == Equal {
        return (&c[0] <= target && target <= &c[1]).then_some(k);
    }
    let e = target.sub(&c[0]).div(coeff);
    let d = target.sub(&c[1]).div(coeff);
    let (x,y) = if d <= e { (d,e) } else { (e,d) };
    let [lo,hi] = k;
    let (lo,hi) = (lo.max(x),hi.min(y));
    (lo <= hi).then_some([lo,hi])
}

/// For 0<u<v<1, H=F_v o F_u^{-1}. Use exact branch inequalities and a
/// single real quadratic field for the middle branch. Never divides by p.
fn quantile_mass(p: &Rat, u: &Rat, v: &Rat) -> Result<Quad, String> {
    if p <= u { return Ok(rat(&p.mul(u).div(v))); }
    let w = one_minus(u).mul(&one_minus(p));
    let tail = one_minus(v);
    if w <= sq(&tail) {
        return Ok(rat(&one_minus(&w.div(&tail))));
    }
    // Y=1-sqrt((1-u)(1-p)) lies between u and v, H=Y²/v.
    Ok(QuadField::new(w.clone())?.element(n(1).add(&w).div(v), n(-2).div(v)))
}

/// The middle derivative H'(p) is the increasing likelihood ratio at the
/// threshold y. Solve H'=a_t/a_s; tails are linear, including flat extrema.
/// The two interval ends suffice for every affine side or stationary plateau.
fn stationary_candidates(
    out: &mut Vec<Rat>, k: &Interval, z_s: &Rat, a_s: &Rat, a_t: &Rat,
    c0: &Rat, width: &Rat, u: &Rat, v: &Rat,
) {
    if a_s.sign() == Equal { return; }
    let rho = a_t.div(a_s);
    if rho.sign() != Greater { return; }
    let rv = rho.mul(v);
    let y = rv.div(&one_minus(u).add(&rv));
    if &y < u || &y > v { return; }
    let p = one_minus(&sq(&one_minus(&y)).div(&one_minus(u)));
    for mass in [p.clone(),one_minus(&p)] {
        let x = z_s.sub(c0).sub(&width.mul(&mass)).div(a_s);
        if k[0] <= x && x <= k[1] { out.push(x); }
    }
}

/// Issue the next raw voltage before access to that voltage. Prefix order is
/// [independently achieved current A, raw terminal V]. Times, sense plane,
/// sharing, state, entire admitted target curve family, and the achieved target
/// current must be independently qualified; command-setpoint equality is not
/// qualification. The three input readings are exact binary64 points, not noisy
/// intervals. Both target orders, signed currents, and a repeat at a known
/// point are supported. No extrapolation is attempted.
pub fn predict_conditional_chord(
    model: &SharedChordModel, prefix_iv: [f64; 2], query_current_a: f64,
) -> Result<ConditionalChordForecast, String> {
    use ConditionalChordStatus::{Hold, PrefixIncompatible};
    let [[af,av],[bf,bv]] = model.anchors_iv;
    let [sf,sv] = prefix_iv;
    if !valid([af,bf]) || af == bf || !av.is_finite() || !bv.is_finite() ||
       !sf.is_finite() || !sv.is_finite() || !query_current_a.is_finite() ||
       !valid(model.local_curvature_v_per_a2) || !valid(model.fixture_aperture_a) ||
       !valid(model.r_prior_ohm) || model.r_prior_ohm[0] < 0. ||
       !valid(model.k_prior_v_per_a3) || model.k_prior_v_per_a3[0] < 0. ||
       !model.source_side.is_finite() || model.source_side <= 0. ||
       !model.training_side.is_finite() || model.training_side <= 0. {
        return Err("finite ordered bands, increasing endpoint currents, positive sides, and nonnegative fixture priors required".into());
    }
    let hold = |s| Ok(ConditionalChordForecast::empty(Hold,s));
    if !model.common_setup_qualified { return hold("raw_anchors_prefix_query_calibration_state_or_plane_unqualified"); }
    if !model.curvature_family_qualified { return hold("target_variable_curvature_family_not_independently_qualified"); }
    if !model.panel_exhaustive_for_query { return hold("current_panel_not_exhaustive_for_query"); }
    if sf <= af || sf >= bf { return hold("attained_prefix_not_strictly_inside_anchor_panel"); }
    if query_current_a < af || query_current_a > bf { return hold("achieved_query_outside_anchor_panel"); }
    if af < model.fixture_aperture_a[0] || bf > model.fixture_aperture_a[1] { return hold("raw_anchor_outside_fixture_aperture"); }
    if model.training_controls.is_empty() { return hold("no_same_size_fixture_training_controls"); }
    if model.training_controls.len() > 64 { return Err("at most 64 independently registered lead controls".into()); }
    let win = model.fixture_aperture_a.map(f);
    for row in &model.training_controls {
        match row.kind {
            LeadCouponKind::MetalShort => return hold("metal_short_reserved_for_validation"),
            LeadCouponKind::Parallel {copies,side} => {
                if !valid(row.current_a) || !valid(row.voltage_v) || copies < 2 || !side.is_finite() || side <= 0. {
                    return Err("invalid same-size matched control".into());
                }
                if side != model.training_side { return hold("second_size_reserved_for_validation"); }
                let m=n(i64::from(copies));
                let [lo,hi]=row.current_a.map(f);
                if lo<win[0] || hi>win[1] || lo.mul(&m)<win[0] || hi.mul(&m)>win[1] {
                    return hold("single_or_total_control_current_outside_fixture_aperture");
                }
            }
        }
    }
    let fit=fit_lead_coupon(model.r_prior_ohm,model.k_prior_v_per_a3,&model.training_controls,true)?;
    match fit.status {
        LeadCouponStatus::Unqualified => return hold("fixture_control_not_qualified"),
        LeadCouponStatus::Incompatible => return hold("training_controls_incompatible"),
        LeadCouponStatus::Feasible => (),
    }
    let vertices=fit.exact_vertices();
    let Some(first)=vertices.first() else { return Err("feasible training polygon has no attained vertex".into()); };
    let (klo,khi)=vertices.iter().fold((first[1].clone(),first[1].clone()),|(lo,hi),pt| {
        (lo.min(pt[1].clone()),hi.max(pt[1].clone()))
    });
    let [a,b,va,vb,s,vs,t]=[af,bf,av,bv,sf,sv,query_current_a].map(f);
    let length=b.sub(&a);
    let slope=vb.sub(&va).div(&length);
    let c=model.local_curvature_v_per_a2.map(f);
    // A conservative BEFORE-prefix uniform cert for either orientation:
    // x' differs from its secant by at most max|x''|*L/2. Never excludes an
    // individual fixture or silently truncates the C^{1,1} class by orientation.
    if model.orientation != ChordOrientation::CurrentParametrized {
        let d=sq(&a).add(&a.mul(&b)).add(&sq(&b));
        let m=c[0].clone().max(neg(&c[0])).max(c[1].clone()).max(neg(&c[1]));
        let pad=m.mul(&length).div(&n(2));
        for pt in vertices {
            let sec=slope.sub(&pt[0]).sub(&d.mul(&pt[1]));
            match model.orientation {
                ChordOrientation::PositiveLocalDerivative if sec <= pad => return hold("uniformly_positive_local_derivative_not_certified"),
                ChordOrientation::NegativeLocalDerivative if sec >= neg(&pad) => return hold("uniformly_negative_local_derivative_not_certified"),
                _ => (),
            }
        }
    }
    let chord=|i:&Rat|va.add(&slope.mul(&i.sub(&a)));
    let den=|i:&Rat|i.sub(&a).mul(&b.sub(i)).div(&n(2));
    let coeff=|i:&Rat|n(2).mul(&a.add(&b).add(i));
    let (as_,at)=(coeff(&s),coeff(&t));
    let zs=chord(&s).sub(&vs).div(&den(&s));
    let Some(k)=clip_prefix([klo,khi],&zs,&as_,&c) else {
        return Ok(ConditionalChordForecast::empty(PrefixIncompatible,"attained_prefix_incompatible_with_qualified_calibration_and_curvature"));
    };
    if t==a || t==b || t==s {
        let known=if t==s {vs} else {chord(&t)};
        return Ok(ConditionalChordForecast::issued([rat(&known),rat(&known)],k.clone(),[k[0].clone(),k[0].clone()]));
    }
    let dt=den(&t);
    let bt=chord(&t);
    let width=c[1].sub(&c[0]);
    let (mut u,mut v)=(s.sub(&a).div(&length),t.sub(&a).div(&length));
    if t<s { u=one_minus(&u); v=one_minus(&v); }
    let mut choices=vec![k[0].clone(),k[1].clone()];
    if width.sign()!=Equal {
        stationary_candidates(&mut choices,&k,&zs,&as_,&at,&c[0],&width,&u,&v);
    }
    choices.sort(); choices.dedup();
    let mut best:Option<[(Quad,Rat);2]>=None;
    for x in choices {
        let zbase=at.mul(&x).add(&c[0]);
        let base=rat(&bt.sub(&dt.mul(&zbase)));
        let (v_lo,v_hi)=if width.sign()==Equal {
            (base.clone(),base)
        } else {
            let p=zs.sub(&as_.mul(&x)).sub(&c[0]).div(&width);
            let l=quantile_mass(&p,&u,&v)?;
            let h=quantile_mass(&one_minus(&p),&u,&v)?;
            let spread=rat(&dt.mul(&width));
            // V=B-D*(c0+A_t*k+R*q), D>0: q_max yields min V.
            (base.sub(&spread.mul(&h.rational_like(n(1)).sub(&h))), base.sub(&spread.mul(&l)))
        };
        match &mut best {
            None=>best=Some([(v_lo,x.clone()),(v_hi,x)]),
            Some([low,high])=>{
                if v_lo<low.0 {*low=(v_lo,x.clone());}
                if v_hi>high.0 {*high=(v_hi,x);}
            }
        }
    }
    let Some([(vl,kl),(vh,kh)])=best else{return Err("no attained candidate in a nonempty calibrated interval".into());};
    Ok(ConditionalChordForecast::issued([vl,vh],k,[kl,kh]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_square_lead_coupon::LeadCoupon;
    use ConditionalChordRelation::{Disjoint, Intersects, NoPrediction};
    use ConditionalChordStatus::{Hold, Predicted, PrefixIncompatible};
    fn q(a:i64,b:i64)->Rat{n(a).div(&n(b))}
    fn coupon(copies:u32,side:f64,voltage_v:[f64;2])->LeadCoupon{
        LeadCoupon{id:"training-1xm".into(),kind:LeadCouponKind::Parallel{copies,side},
            current_a:[1.;2],voltage_v,qualified:true}
    }
    fn base()->SharedChordModel{
        SharedChordModel{anchors_iv:[[0.,0.],[2.,12.]],source_side:1.,training_side:1.,
            r_prior_ohm:[0.5;2],k_prior_v_per_a3:[0.,0.125],training_controls:vec![coupon(2,1.,[0.5,1.375])],
            fixture_aperture_a:[-4.,4.],local_curvature_v_per_a2:[0.,1.],
            orientation:ChordOrientation::PositiveLocalDerivative,common_setup_qualified:true,
            curvature_family_qualified:true,panel_exhaustive_for_query:true}
    }
    fn issue(m:&SharedChordModel,s:[f64;2],t:f64)->ConditionalChordForecast{
        predict_conditional_chord(m,s,t).unwrap()
    }
    fn primary(m:&SharedChordModel)->ConditionalChordForecast{issue(m,[0.5,21./8.],1.5)}
    fn as_dyadic(x:&Rat)->f64 {
        let [lo,hi]=x.bracket(); assert_eq!(lo,hi);lo.unwrap()
    }
    fn bounds(o:&ConditionalChordForecast)->&[Quad;2]{o.exact_v.as_ref().unwrap()}

    #[test]
    fn interior_fixture_strictly_beats_both_calibration_vertices_with_one_source(){
        let m=base();
        let out=primary(&m);
        assert_eq!(out.status,Predicted);
        assert_eq!(out.conditioned_k_bounds,Some([n(0).bracket(),q(1,8).bracket()]));
        assert_eq!(out.extremizing_k.unwrap()[1],q(5,108).bracket());
        assert_eq!(bounds(&out)[1],rat(&q(209,24)));
        // Construct the source in RAW coordinates, not from the quantile formula.
        // k=5/108, r=1/2, X=1939/432*i+(i²-(i-7/6)_+²)/2.
        let forward=|i:Rat|{
            let h=i.sub(&q(7,6)).max(n(0));
            q(1939,432).mul(&i).add(&sq(&i).sub(&sq(&h)).div(&n(2)))
                .add(&q(1,2).mul(&i)).add(&q(5,108).mul(&sq(&i)).mul(&i))
        };
        assert_eq!([n(0),q(1,2),q(3,2),n(2)].map(forward),[n(0),q(21,8),q(209,24),n(12)]);
        let vertex:Vec<_>=[0.,0.125].into_iter().map(|x|{let mut p=m.clone();p.k_prior_v_per_a3=[x;2];primary(&p)}).collect();
        let max=vertex.iter().map(|v|bounds(v)[1].clone()).max().unwrap();
        assert_eq!(max,rat(&q(69,8)));
        assert!(max<bounds(&out)[1]);
        assert_eq!(out.score_voltage([8.6875;2]).unwrap(),Intersects);
        assert!(vertex.iter().all(|v|v.score_voltage([8.6875;2]).unwrap()==Disjoint));
    }

    #[test]
    fn exact_delayed_score_distinguishes_directed_neighbors_and_interval_contacts(){
        let out=primary(&base());
        let hi=out.upper_v.unwrap();
        let (down,up)=(hi[0].unwrap(),hi[1].unwrap());
        assert_eq!(f64::from_bits(down.to_bits()+1),up);
        assert_eq!(out.score_voltage([down;2]).unwrap(),Intersects);
        assert_eq!(out.score_voltage([up;2]).unwrap(),Disjoint);
        assert_eq!(out.score_voltage([down,up]).unwrap(),Intersects);
        assert!(out.score_voltage([up,down]).is_err());
        assert!(out.score_voltage([f64::NAN,up]).is_err());
    }

    #[test]
    fn target_side_transfer_conditions_its_own_branch_and_a_known_rational_fixture(){
        // Only the first-size calibration is used: one 1x/4x control at actual
        // currents 1 and 4, r=2, delta=3*r+63*k. Hence k=5/6 is exact
        // although no binary64 represents it. None of D or a SHORT is input.
        let mut m=base();
        m.source_side=2.;
        m.anchors_iv=[[1.,7.],[2.,83./4.]];
        m.r_prior_ohm=[2.;2];m.k_prior_v_per_a3=[0.,2.];
        m.local_curvature_v_per_a2=[0.,6.];
        let (s,t,read)=([1.25,605./64.],1.75,1027./64.);
        m.training_controls=vec![coupon(4,1.,[58.5;2])];
        let f56=issue(&m,s,t);
        assert_eq!(f56.status,Predicted);
        assert_eq!(f56.conditioned_k_bounds.unwrap(),[q(5,6).bracket();2]);
        assert_eq!(f56.score_voltage([read;2]).unwrap(),Disjoint);
        let lo=f56.lower_v.unwrap();let hi=f56.upper_v.unwrap();
        assert!(lo[0].unwrap()>16.0978 && lo[1].unwrap()<16.0979);
        assert!(hi[0].unwrap()>16.4305 && hi[1].unwrap()<16.4306);
        // Specifically verify that irrational lower endpoint's f64 exterior is
        // not accepted as a point even though its outward display contains it.
        assert_ne!(lo[0],lo[1]);
        assert_eq!(f56.score_voltage([lo[0].unwrap();2]).unwrap(),Disjoint);
        assert_eq!(f56.score_voltage([lo[1].unwrap();2]).unwrap(),Intersects);
        m.training_controls=vec![coupon(4,1.,[69.;2])]; // k=1, independently.
        let f1=issue(&m,s,t);
        assert_eq!(f1.lower_v,Some([Some(read);2]));
        assert_eq!(f1.score_voltage([read;2]).unwrap(),Intersects);
        m.training_controls[0].kind=LeadCouponKind::Parallel{copies:4,side:2.};
        assert_eq!(issue(&m,s,t).reason,"second_size_reserved_for_validation");
    }

    #[test]
    fn sign_reflection_and_reversed_query_order_mirror_both_extrema_exactly(){
        let out=primary(&base());
        let mut mirror=base();
        mirror.anchors_iv=[[-2.,-12.],[0.,0.]];
        mirror.local_curvature_v_per_a2=[-1.,0.];
        let rev=issue(&mirror,[-0.5,-21./8.],-1.5);
        assert_eq!(rev.status,Predicted);
        let zero=rat(&n(0));
        assert_eq!(bounds(&rev),&[zero.sub(&bounds(&out)[1]),zero.sub(&bounds(&out)[0])]);
        let [low,high]=out.extremizing_k.unwrap();
        assert_eq!(rev.extremizing_k.unwrap(),[high,low]);
        assert_eq!(rev.score_voltage([-8.6875;2]).unwrap(),Intersects);
    }

    #[test]
    fn zero_prefix_fixture_coefficient_leaves_its_full_projection(){
        let mut m=base();
        let raw=|i:f64|2.5*i+0.25*i*i+0.125*i*i*i;
        m.anchors_iv=[[-2.,raw(-2.)],[1.5,raw(1.5)]];
        m.orientation=ChordOrientation::CurrentParametrized;
        let s=[0.5,raw(0.5)];let t=-0.5;
        for c in [[0.,1.],[0.5;2]] {
            m.local_curvature_v_per_a2=c;
            let out=issue(&m,s,t);
            assert_eq!(out.status,Predicted);
            assert_eq!(out.conditioned_k_bounds.unwrap(),[n(0).bracket(),q(1,8).bracket()]);
            assert_eq!(out.extremizing_k,out.conditioned_k_bounds);
            assert_eq!(out.score_voltage([raw(t);2]).unwrap(),Intersects);
        }
        assert_eq!(issue(&m,[0.5,s[1]+0.125],t).status,PrefixIncompatible);
    }

    #[test]
    fn constant_family_identifies_one_fixture_and_repeats_known_points_only_after_prefix_check(){
        let raw=|i:f64|2.5*i+0.25*i*i+0.0625*i*i*i;
        let mut m=base(); m.anchors_iv=[[0.,0.],[2.,raw(2.)]];
        m.local_curvature_v_per_a2=[0.5;2];
        for t in [0.,0.5,1.,1.5,2.] {
            let o=issue(&m,[0.5,raw(0.5)],t);
            assert_eq!(o.status,Predicted);
            assert_eq!(o.conditioned_k_bounds,Some([q(1,16).bracket();2]));
            assert_eq!(o.lower_v,Some([Some(raw(t));2]));
            assert_eq!(o.upper_v,o.lower_v);
            let bad=issue(&m,[0.5,20.],t);
            assert_eq!(bad.status,PrefixIncompatible);
            assert_eq!(bad.score_voltage([raw(t);2]).unwrap(),NoPrediction);
        }
    }

    #[test]
    fn flags_reserved_training_aperture_and_bad_queries_do_not_issue(){
        let mut m=base();m.common_setup_qualified=false;assert_eq!(primary(&m).status,Hold);
        let mut m=base();m.curvature_family_qualified=false;assert_eq!(primary(&m).status,Hold);
        let mut m=base();m.panel_exhaustive_for_query=false;assert_eq!(primary(&m).status,Hold);
        let mut m=base();m.training_controls.clear();assert_eq!(primary(&m).status,Hold);
        let mut m=base();m.training_controls[0].kind=LeadCouponKind::MetalShort;assert_eq!(primary(&m).reason,"metal_short_reserved_for_validation");
        let mut m=base();m.training_controls[0].qualified=false;assert_eq!(primary(&m).status,Hold);
        let mut m=base();m.training_controls[0].voltage_v=[3.;2];assert_eq!(primary(&m).reason,"training_controls_incompatible");
        let mut m=base();m.training_controls[0].kind=LeadCouponKind::Parallel{copies:5,side:1.};
        assert_eq!(primary(&m).reason,"single_or_total_control_current_outside_fixture_aperture");
        let mut m=base();m.orientation=ChordOrientation::NegativeLocalDerivative;assert_eq!(primary(&m).status,Hold);
        let m=base();assert_eq!(issue(&m,[0.,0.],1.).status,Hold);assert_eq!(issue(&m,[2.,12.],1.).status,Hold);
        assert_eq!(issue(&m,[0.5,21./8.],2.01).status,Hold);
        assert!(predict_conditional_chord(&m,[0.5,f64::INFINITY],1.).is_err());
    }

    #[test]
    fn exact_closed_prefix_clipping_handles_signs_tangencies_and_constant_coefficients(){
        let initial=[q(1,2),q(3,2)];
        assert_eq!(clip_prefix(initial.clone(),&n(0),&n(-2),&[n(2),n(4)]),Some([n(1),q(3,2)]));
        assert_eq!(clip_prefix(initial.clone(),&n(0),&n(-2),&[n(3),n(4)]),Some([q(3,2),q(3,2)]));
        assert_eq!(clip_prefix(initial.clone(),&n(0),&n(0),&[n(0),n(4)]),Some(initial.clone()));
        assert_eq!(clip_prefix(initial.clone(),&n(5),&n(0),&[n(0),n(4)]),None);
        assert_eq!(clip_prefix(initial,&n(2),&n(2),&[n(0),n(0)]),Some([n(1),n(1)]));
    }

    #[test]
    fn independent_two_hinge_sources_are_covered_for_both_orders_and_signed_panels(){
        // Piecewise NOT globally quadratic. Build observations directly from
        // each source, not by sampling from the conditional interval itself.
        let mut m=base();m.r_prior_ohm=[0.5;2];m.local_curvature_v_per_a2=[-2.,2.];
        m.orientation=ChordOrientation::CurrentParametrized;
        let mut cases=0;
        for (a,b) in [(-2.,0.),(-1.,1.),(0.,2.)] {
            let len=b-a;
            for (j0,j1) in [(1.,-1.),(-2.,1.),(2.,-2.)] {
                for target_k in [0.,0.0625,0.125] {
                    let raw=|x:f64|{
                        let h1=(x-(a+len/4.)).max(0.);let h2=(x-(a+3.*len/4.)).max(0.);
                        3.+3.*x+(j0*h1*h1+j1*h2*h2)/2.+0.5*x+target_k*x*x*x
                    };
                    m.anchors_iv=[[a,raw(a)],[b,raw(b)]];
                    for (s,t) in [(a+len/4.,a+len/2.),(a+len/2.,a+3.*len/4.),
                                    (a+3.*len/4.,a+len/4.),(a+len/2.,a+len/4.)] {
                        let out=issue(&m,[s,raw(s)],t);
                        assert_eq!(out.status,Predicted);
                        assert_eq!(out.score_voltage([raw(t);2]).unwrap(),Intersects);
                        cases+=1;
                    }
                }
            }
        }
        assert_eq!(cases,108);
    }

    #[test]
    fn fixed_fixture_threshold_realizations_touch_rational_extrema_without_derived_prefix_inputs(){
        // Reconstruct independent local X from a single physical switch in X'',
        // read all raw voltages at dyadic positions. Left-filled and right-filled
        // sources must touch the correct exact conditional boundaries.
        let mut m=base(); m.k_prior_v_per_a3=[0.0625;2];
        m.orientation=ChordOrientation::CurrentParametrized;
        for cut in 0..=16 {
            let h=q(cut,8);
            for right in [true,false] {
                let raw=|i:&Rat|{
                    let iw=sq(&i.sub(&h).max(n(0)));
                    let quad=if right {iw} else {sq(i).sub(&iw)};
                    n(3).mul(i).add(&quad.div(&n(2))).add(&q(1,2).mul(i)).add(&q(1,16).mul(&sq(i)).mul(i))
                };
                m.anchors_iv=[[0.,as_dyadic(&raw(&n(0)))],[2.,as_dyadic(&raw(&n(2)))]];
                let target=q(3,2);
                let out=issue(&m,[0.5,as_dyadic(&raw(&q(1,2)))],1.5);
                // Left-filled yields minimum next normalized sag, hence max V.
                let bound=if right {&bounds(&out)[0]} else {&bounds(&out)[1]};
                assert_eq!(bound,&rat(&raw(&target)));
            }
        }
    }
}
