//! Absolute fourth-width voltage at a registered nonzero *terminal current*.
//!
//! Three independently paired training currents must themselves determine one
//! signed density J and common side shift d: I_i=J(L_i+d)^2 and T=J(L*+d)^2.
//! After subtracting the shared series voltage κ I³, voltage at that density
//! must be quadratic in drawn side L; no sign constraint on that quadratic is
//! assumed. Separate, qualified equally spaced voltage stencils calibrate
//! K_i=κ+q/(L_i+d)^6 (κ,q ≥ 0); their lower-order nuisances may be different.
//! These are observation contracts, not conclusions drawn from passing the fit.
//! A small-current stencil alone cannot establish the law at a distant current.
//!
//! Current, width and prior endpoints are exact binary64 observations; noisy
//! current metrology must *not* be passed as exact registration. Hard voltage
//! boxes need not be independent. Their images enclose the common-law answer,
//! including when an anchor and calibration reuse a raw sample. They are not a
//! sharp coupled error region in the presence of that reuse. No held V is read
//! at issuance and no numerical tolerance or rounded displayed value is a witness.

use crate::iv_forest_rational::Rat;
use std::cmp::Ordering;

pub type RegisteredBand = [Option<f64>; 2];
type Box2 = [Rat; 2];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegisteredCubicStatus {
    Forecast,
    Hold,
    Incompatible,
}

#[derive(Clone, Debug)]
pub struct RegisteredCubicForecast {
    pub status: RegisteredCubicStatus,
    pub reason: &'static str,
    /// Per-edge offset δ = d/2; None at zero density where it is unidentified.
    pub offset: Option<RegisteredBand>,
    pub density: Option<RegisteredBand>,
    /// Separate projections of the same feasible calibration region; do not
    /// mix their independent ends to manufacture a joint calibration.
    pub lead_cubic: Option<RegisteredBand>,
    pub intrinsic_cubic: Option<RegisteredBand>,
    /// Same-input quadratic at the registered currents before the κ correction.
    pub uncorrected_voltage: Option<RegisteredBand>,
    pub lead_correction: Option<RegisteredBand>,
    pub held_voltage: Option<RegisteredBand>,
    target_box: Option<Box2>,
}

impl RegisteredCubicForecast {
    fn empty(status: RegisteredCubicStatus, reason: &'static str) -> Self {
        Self { status, reason, offset: None, density: None, lead_cubic: None,
            intrinsic_cubic: None, uncorrected_voltage: None, lead_correction: None,
            held_voltage: None, target_box: None }
    }
    /// Exact three-way post-issuance comparison. True: the whole conditional
    /// prediction lies in the observed closed band. False: the enclosures
    /// are disjoint. Partial overlap, no forecast, or no usable fit: None.
    pub fn accepts_held_band(&self, observed: [f64; 2]) -> Result<Option<bool>, String> {
        let ob = as_box(observed, "observed voltage")?;
        Ok(self.target_box.as_ref().and_then(|b| {
            if b[0] > ob[1] || b[1] < ob[0] { Some(false) }
            else if ob[0] <= b[0] && b[1] <= ob[1] { Some(true) }
            else { None }
        }))
    }
}

fn as_box(b: [f64;2], what: &str) -> Result<Box2,String> {
    if !b[0].is_finite() || !b[1].is_finite() || b[0] > b[1] {
        return Err(format!("{what} must be a finite ordered closed band"));
    }
    Ok(b.map(Rat::from_f64))
}
fn zero() -> Rat { Rat::from_i64(0) }
fn one() -> Rat { Rat::from_i64(1) }
fn sq(x: &Rat) -> Rat { x.mul(x) }
fn cube(x: &Rat) -> Rat { x.mul(x).mul(x) }
fn show(b: &Box2) -> RegisteredBand { [b[0].bracket()[0], b[1].bracket()[1]] }
fn add(a: &Box2, b: &Box2) -> Box2 { [a[0].add(&b[0]),a[1].add(&b[1])] }
fn scale(x: &Rat, b: &Box2) -> Box2 {
    if x.sign() == Ordering::Less { [x.mul(&b[1]), x.mul(&b[0])] }
    else { [x.mul(&b[0]),x.mul(&b[1])] }
}

fn cut(bounds: &mut Box2, coef: Rat, rhs: Rat) -> bool {
    // Intersect with coef x ≤ rhs, retaining singleton touch exactly.
    match coef.sign() {
        Ordering::Equal => return rhs.sign() != Ordering::Less,
        Ordering::Greater => {
            let hi = rhs.div(&coef);
            if hi < bounds[1] { bounds[1] = hi; }
        }
        Ordering::Less => {
            let lo = rhs.div(&coef);
            if lo > bounds[0] { bounds[0] = lo; }
        }
    }
    bounds[0] <= bounds[1]
}

// lo_i ≤ κ + p_i q ≤ hi_i, κ,q≥0. With p_i>0, elimination compares
// every lower bound for the eliminated variable with every upper bound.
// Returning feasible marginal ranges does not assume a rectangular solution.
fn project(p: &[Rat;3], k: &[Box2;3]) -> Option<(Box2,Box2)> {
    let mut a = [zero(),k[0][1].clone()];
    let mut b = [zero(),k[0][1].div(&p[0])];
    for i in 0..3 {
        if !cut(&mut a,one(),k[i][1].clone()) || !cut(&mut b,p[i].clone(),k[i][1].clone()) {
            return None;
        }
        for j in 0..3 {
            if !cut(&mut a,p[i].sub(&p[j]),p[i].mul(&k[j][1]).sub(&p[j].mul(&k[i][0]))) ||
               !cut(&mut b,p[j].sub(&p[i]),k[j][1].sub(&k[i][0])) {
                return None;
            }
        }
    }
    Some((a,b))
}

/// All voltages are hard [lo,hi] intervals; exact observations use [v,v].
/// `qualified_current_range_a` is a prospectively validated *closed* range
/// for the common law on one branch/state, not an inferred stencil span.
/// Wider priors may include nonphysical offsets; only positive effective
/// sides are admitted. Finite-resolution or nominal-only current readings
/// must set `independently_registered=false` and return HOLD rather than be
/// interpreted as evidence against a device mechanism.
///
/// At T=0 zero anchors do not identify the offset or establish a common
/// zero-voltage law, so the predictor abstains. It does not silently
/// substitute the intersection of three measured zero-read voltages.
///
/// For nonzero T, the exact quadratic fitted to (L_i,I_i) must be J(L+d)^2.
/// The lead correction is κ[T³−Σw_i I_i³], where the signed Lagrange weights
/// evaluate at L*. Extracting κ from short or noisy stencils can give very
/// wide voltage bounds even when side registration is perfect.
#[allow(clippy::too_many_arguments)]
pub fn forecast_fourth_square_cubic_registered(
    train_sides: [f64;3], held_side: f64, achieved_current_a: [f64;3],
    target_current_a: f64, anchor_voltage_v: [[f64;2];3], current_knots_a: [f64;4],
    stencil_voltage_v: [[[f64;2];4];3], delta_band: [f64;2],
    qualified_current_range_a: [f64;2], independently_registered: bool,
    common_law_qualified: bool,
) -> Result<RegisteredCubicForecast,String> {
    use RegisteredCubicStatus::{Forecast,Hold,Incompatible};
    let empty=|status,reason| Ok(RegisteredCubicForecast::empty(status,reason));
    if !train_sides.iter().chain(std::iter::once(&held_side)).all(|x| x.is_finite() && *x>0.0) {
        return Err("positive finite drawn side lengths required".into());
    }
    for i in 0..3 {
        if train_sides[i]==held_side || train_sides[..i].contains(&train_sides[i]) {
            return Err("four distinct drawn squares required".into());
        }
    }
    if !achieved_current_a.iter().chain(std::iter::once(&target_current_a))
        .chain(current_knots_a.iter()).all(|x| x.is_finite()) {
        return Err("achieved and stencil current values must be finite".into());
    }
    let prior = as_box(delta_band,"per-edge offset prior")?;
    as_box(qualified_current_range_a,"qualified current range")?;
    for b in anchor_voltage_v.iter().chain(stencil_voltage_v.iter().flatten()) { as_box(*b,"voltage")?; }
    let anchors = anchor_voltage_v.map(|b| b.map(Rat::from_f64));
    let grid = current_knots_a.map(Rat::from_f64);
    let step = grid[1].sub(&grid[0]);
    if step.sign()==Ordering::Equal || grid[2].sub(&grid[1])!=step || grid[3].sub(&grid[2])!=step {
        return Err("four stencils need one common exact, nonzero current step".into());
    }
    if !independently_registered { return empty(Hold,"independent_achieved_current_registration_missing"); }
    if !common_law_qualified { return empty(Hold,"common_branch_and_transport_law_unqualified"); }
    let in_range=|x:&f64| qualified_current_range_a[0] <= *x && *x <= qualified_current_range_a[1];
    if !achieved_current_a.iter().chain(std::iter::once(&target_current_a)).all(in_range) ||
       (target_current_a!=0.0 && !current_knots_a.iter().all(in_range)) {
        return empty(Hold,"outside_qualified_current_range");
    }
    let sides = train_sides.map(Rat::from_f64);
    let held = Rat::from_f64(held_side);
    let two = Rat::from_i64(2);
    let dhigh = prior[1].mul(&two);
    if sides.iter().chain(std::iter::once(&held)).any(|l| l.add(&dhigh).sign()!=Ordering::Greater) {
        return empty(Incompatible,"offset_prior_has_no_positive_effective_geometry");
    }
    let currents = achieved_current_a.map(Rat::from_f64);
    let t = Rat::from_f64(target_current_a);
    if t.sign()==Ordering::Equal {
        if currents.iter().any(|v| v.sign()!=Ordering::Equal) { return empty(Incompatible,"zero_target_has_nonzero_registered_current"); }
        return empty(Hold,"zero_density_unidentified");
    }
    let s01 = currents[1].sub(&currents[0]).div(&sides[1].sub(&sides[0]));
    let s12 = currents[2].sub(&currents[1]).div(&sides[2].sub(&sides[1]));
    let a = s12.sub(&s01).div(&sides[2].sub(&sides[0]));
    if a.sign()!=t.sign() { return empty(Incompatible,"registered_currents_not_one_signed_square_density"); }
    let d=s01.div(&a).sub(&sides[0]).sub(&sides[1]).div(&two);
    let delta=d.div(&two);
    if delta<prior[0] || delta>prior[1] { return empty(Incompatible,"registered_offset_outside_prior"); }
    let u: [Rat;3] = std::array::from_fn(|i| sides[i].add(&d));
    let us = held.add(&d);
    if u.iter().chain(std::iter::once(&us)).any(|l| l.sign()!=Ordering::Greater) {
        return empty(Incompatible,"registered_effective_side_not_positive");
    }
    if (0..3).any(|i| a.mul(&sq(&u[i]))!=currents[i]) || a.mul(&sq(&us))!=t {
        return empty(Incompatible,"registered_currents_or_target_do_not_match");
    }
    let p:[Rat;3]=std::array::from_fn(|i| one().div(&sq(&cube(&u[i]))));
    let div=Rat::from_i64(6).mul(&cube(&step));
    let cf=[-1,3,-3,1].map(|v| Rat::from_i64(v).div(&div));
    let kb: [Box2;3] = std::array::from_fn(|i| {
        let mut sum=[zero(),zero()];
        for (coef,v) in cf.iter().zip(stencil_voltage_v[i]) {
            sum=add(&sum,&scale(coef,&v.map(Rat::from_f64)));
        }
        sum
    });
    let (k,q)=match project(&p,&kb) {
        Some(x)=>x, None=>return empty(Incompatible,"no_common_nonnegative_lead_and_intrinsic_cubic"),
    };
    let mut raw=[zero(),zero()];
    let mut c=cube(&t);
    for i in 0..3 {
        let j=(i+1)%3; let m=(i+2)%3;
        let w=held.sub(&sides[j]).mul(&held.sub(&sides[m]))
            .div(&sides[i].sub(&sides[j]).mul(&sides[i].sub(&sides[m])));
        raw=add(&raw,&scale(&w,&anchors[i]));
        c=c.sub(&w.mul(&cube(&currents[i])));
    }
    let correction=scale(&c,&k);
    let answer=add(&raw,&correction);
    let mut out=RegisteredCubicForecast::empty(Forecast,"registered_common_cubic_voltage_enclosure");
    out.offset=Some(delta.bracket()); out.density=Some(a.bracket());
    out.lead_cubic=Some(show(&k)); out.intrinsic_cubic=Some(show(&q));
    out.uncorrected_voltage=Some(show(&raw)); out.lead_correction=Some(show(&correction));
    out.held_voltage=Some(show(&answer)); out.target_box=Some(answer);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    const L: [f64;3]=[1.,3.,7.];
    const I: [f64;3]=[1.,4.,16.];
    const T: f64=9.;
    const G: [f64;3]=[1./64.,1./4096.,1./262144.];
    const V: [f64;3]=[19./32.,153./64.,4385./64.];
    const GRID: [f64;4]=[-2.,-1.,0.,1.];
    fn stencils(k:[f64;3],g:[f64;4]) -> [[[f64;2];4];3] {
        std::array::from_fn(|i| g.map(|x| {
            let n = (i+1) as f64;
            [n+2.*x-n*x*x+k[i]*x*x*x;2]
        }))
    }
    fn fx(kappa: f64,q: f64) -> [[[f64;2];4];3] {
        stencils(G.map(|p|kappa+q*p),GRID)
    }
    fn call(i:[f64;3],t:f64,v:[[f64;2];3],s:[[[f64;2];4];3]) -> RegisteredCubicForecast {
        forecast_fourth_square_cubic_registered(L,5.,i,t,v,GRID,s,[-0.125,0.875],[-32.,32.],true,true).unwrap()
    }
    fn point(x:f64)->Option<RegisteredBand>{Some([Some(x);2])}
    #[test]
    fn absolute_voltage_requires_lead_removal_and_achieved_current_registration() {
        let o=call(I,T,V.map(|v|[v;2]),fx(1./64.,1.));
        assert_eq!(o.status,RegisteredCubicStatus::Forecast);
        assert_eq!(o.offset,point(0.5)); assert_eq!(o.density,point(0.25));
        assert_eq!(o.lead_cubic,point(1./64.)); assert_eq!(o.intrinsic_cubic,point(1.));
        assert_eq!(o.uncorrected_voltage,point(801./32.));
        assert_eq!(o.lead_correction,point(-700./64.)); assert_eq!(o.held_voltage,point(451./32.));
        assert_eq!(o.accepts_held_band([451./32.;2]).unwrap(),Some(true));
        assert_eq!(o.accepts_held_band([801./32.;2]).unwrap(),Some(false));
    }
    #[test]
    fn flat_curvature_still_forecasts_due_to_separate_registration() {
        let a=call(I,T,V.map(|v|[v;2]),fx(1./64.,0.));
        assert_eq!(a.offset,point(0.5)); assert_eq!(a.intrinsic_cubic,point(0.));
        assert_eq!(a.held_voltage,point(451./32.));
        let b=call(I,T,V.map(|v|[v;2]),fx(0.,1.));
        assert_eq!(b.held_voltage,b.uncorrected_voltage);
        let c=call(I.map(|x| -2.*x),-2.*T,V.map(|v|[-v;2]),fx(1./64.,0.));
        assert_eq!(c.density,point(-0.5));
        assert_eq!(c.lead_correction,point(5600./64.));
    }
    #[test]
    fn no_fit_or_unqualified_is_not_a_held_label_score() {
        let vv=V.map(|v|[v;2]);
        let s=fx(1./64.,1.);
        for (i,t) in [([1.001,4.,16.],9.),(I,9.125),(I,-9.),([1.,1.,1.],9.),([4.,1.,1.],9.)] {
            let a=call(i,t,vv,s);
            assert_eq!(a.status,RegisteredCubicStatus::Incompatible);
            assert_eq!(a.accepts_held_band([0.,0.]).unwrap(),None);
        }
        let imp=stencils([1.,0.,0.],GRID);
        assert_eq!(call(I,T,vv,imp).reason,"no_common_nonnegative_lead_and_intrinsic_cubic");
        for (reg,law,range) in [(false,true,[-32.,32.]),(true,false,[-32.,32.]),
                                  (true,true,[-2.,9.]),(true,true,[0.,32.])] {
            let a=forecast_fourth_square_cubic_registered(L,5.,I,T,vv,GRID,s,[0.,1.],range,reg,law).unwrap();
            assert_eq!(a.status,RegisteredCubicStatus::Hold); assert_eq!(a.held_voltage,None);
        }
        let a=forecast_fourth_square_cubic_registered(L,5.,I,T,vv,GRID,s,[0.,0.],[-32.,32.],true,true).unwrap();
        assert_eq!(a.reason,"registered_offset_outside_prior");
    }
    #[test]
    fn zero_reads_do_not_identify_an_offset_or_common_zero_voltage_law() {
        for boxes in [[[-1.,3.],[1.,6.],[0.,2.]], [[-1.,0.],[1.,6.],[0.,2.]], [[0.;2];3]] {
            let o=call([0.;3],0.,boxes,fx(0.,0.));
            assert_eq!(o.status,RegisteredCubicStatus::Hold);
            assert_eq!(o.reason,"zero_density_unidentified");
            assert_eq!(o.offset,None); assert_eq!(o.held_voltage,None);
            assert_eq!(o.accepts_held_band([2.,3.]).unwrap(),None);
            assert!(o.accepts_held_band([3.,2.]).is_err());
        }
        assert_eq!(call([0.,1.,0.],0.,[[0.;2];3],fx(0.,0.)).reason,"zero_target_has_nonzero_registered_current");
    }
    #[test]
    fn hard_voltage_boxes_and_shared_slope_strips_not_three_free_kappas() {
        let mut s=fx(1./64.,1.);
        // Two exact distinct coefficients determine the same κ,q despite a
        // very noisy third; if a third interval excludes the plane, reject.
        for b in &mut s[2] { b[0]-=2.; b[1]+=2.; }
        let av=V.map(|x|[x-0.25,x+0.25]);
        let o=call(I,T,av,s);
        assert_eq!(o.lead_cubic,point(1./64.));
        // signed w = [-1/3,1,1/3] and |w| sum = 5/3.
        let center=Rat::from_i64(451).div(&Rat::from_i64(32));
        let w=Rat::from_i64(5).div(&Rat::from_i64(12));
        assert_eq!(o.held_voltage,Some([center.sub(&w).bracket()[0],center.add(&w).bracket()[1]]));
        for b in &mut s[2] { *b=[0.;2]; }
        assert_eq!(call(I,T,av,s).status,RegisteredCubicStatus::Incompatible);
        // Comparable numerical uncertainty on every stencil can prevent any
        // signed choice of the smaller lead and drastically widen held V.
        let z=fx(1./64.,1.).map(|row|row.map(|b|[b[0]-1./32.,b[1]+1./32.]));
        let u=call(I,T,V.map(|v|[v;2]),z);
        assert_eq!(u.lead_cubic.unwrap()[0],Some(0.));
        assert!(u.held_voltage.unwrap()[0].unwrap()<0.);
        assert_eq!(u.accepts_held_band([451./32.;2]).unwrap(),None);
    }
    #[test]
    fn descending_stencil_row_permutation_and_extrapolation_are_signed() {
        let gv=[1.,0.,-1.,-2.];
        let k=G.map(|p|1./64.+p);
        let cases=[[0,1,2],[0,2,1],[1,0,2],[1,2,0],[2,0,1],[2,1,0]];
        for ix in cases {
            let _v=V.map(|x|[x;2]); let _s=stencils(k,gv);
            let o=forecast_fourth_square_cubic_registered(ix.map(|i|L[i]),5.,ix.map(|i|I[i]),T,
                ix.map(|i|_v[i]),gv,ix.map(|i|_s[i]),[0.,1.],[-32.,32.],true,true).unwrap();
            assert_eq!(o.held_voltage,point(451./32.));
            let x=forecast_fourth_square_cubic_registered(ix.map(|i|L[i]),9.,ix.map(|i|I[i]),25.,
                ix.map(|i|_v[i]),gv,ix.map(|i|_s[i]),[0.,1.],[-32.,32.],true,true).unwrap();
            assert!(x.lead_correction.unwrap()[0].unwrap()>0.);
        }
    }
    #[test]
    fn sharp_projected_coefficients_agree_with_vertex_enumeration() {
        let r=Rat::from_i64;
        let p=[r(1),r(2),r(5)];
        for n in 0..64 {
            let ks: [Box2;3] = std::array::from_fn(|i| {
                let z = (7*n+13*i as i64)%17-4;
                [r(z),r(z+((n+5*i as i64)%8))]
            });
            let mut lines=vec![(r(1),r(0),r(0)),(r(0),r(1),r(0))];
            for i in 0..3 { for v in &ks[i] { lines.push((r(1),p[i].clone(),v.clone())); } }
            let mut hits=vec![];
            for i in 0..lines.len() { for j in 0..i {
                let (a,b,c)=&lines[i]; let (d,e,f)=&lines[j];
                let det=a.mul(e).sub(&b.mul(d)); if det==r(0) {continue}
                let x=c.mul(e).sub(&b.mul(f)).div(&det);
                let y=a.mul(f).sub(&c.mul(d)).div(&det);
                if x<r(0) || y<r(0) {continue}
                if (0..3).all(|j| { let z=x.add(&p[j].mul(&y)); ks[j][0]<=z && z<=ks[j][1] }) { hits.push([x,y]); }
            } }
            let actual=project(&p,&ks);
            if hits.is_empty() { assert!(actual.is_none()); }
            else {
                let coord=|j:usize|[hits.iter().map(|v|&v[j]).min().unwrap().clone(),
                                     hits.iter().map(|v|&v[j]).max().unwrap().clone()];
                assert_eq!(actual,Some((coord(0),coord(1))));
            }
        }
    }
    #[test]
    fn malformed_inputs_are_not_physical_rejections() {
        let run=|l,h,g,v|forecast_fourth_square_cubic_registered(l,h,I,T,V.map(|x|[x;2]),g,v,[0.,1.],[-32.,32.],true,true);
        assert!(run([1.,1.,7.],5.,GRID,fx(0.,0.)).is_err());
        assert!(run(L,3.,GRID,fx(0.,0.)).is_err());
        assert!(run(L,5.,[0.,1.,2.,4.],fx(0.,0.)).is_err());
        let mut bad=fx(0.,0.);bad[1][2]=[1.,0.]; assert!(run(L,5.,GRID,bad).is_err());
    }
}
