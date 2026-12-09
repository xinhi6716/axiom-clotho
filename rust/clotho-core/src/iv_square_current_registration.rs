//! Calibrate a common per-edge square offset from bounded *achieved* currents.
//!
//! One registered event means an independently qualified common signed density J
//! across its source squares: I_i=J(L_i+2δ)². J may differ between events.
//! Zero current, a commanded current per nominal area, and a declaration in a
//! file are not evidence of matching. Raw bounds are hard limits, not standard
//! errors. No independence of errors or physical incidence is estimated here.
//! Under interval-only constraints each event cuts a closed interval in δ. Keep
//! exact algebraic endpoints in the immutable fit; float neighbors only display it.

use crate::iv_forest_quadratic::{Quad, QuadField};
use crate::iv_forest_rational::Rat;
use std::cmp::Ordering::{Equal, Greater, Less};
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DensitySign { Any, Positive, Negative, Zero, Nonzero }

#[derive(Clone, Debug)]
pub struct CurrentEvent {
    pub id: String,
    pub sign: DensitySign,
    /// Signed achieved-current intervals in the registered side order.
    pub current_a: Vec<[f64; 2]>,
    pub independently_matched: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegistrationStatus { Unqualified, Incompatible, Unchanged, Bounded, Identified }

/// Closed attainable endpoints. Each is printed as a directed neighbor pair;
/// a two-float display of one irrational endpoint is NOT two possible offsets.
#[derive(Clone, Debug, PartialEq)]
pub struct RegistrationBand { pub lower: [Option<f64>; 2], pub upper: [Option<f64>; 2] }

#[derive(Clone, Debug)]
pub struct SquareRegistration {
    sides: Vec<Rat>,
    prior_min: Rat,
    status: RegistrationStatus,
    exact: Option<[Quad; 2]>,
}

/// One frozen straight segment of a registered inverse training branch;
/// endpoints bound its use, not a license to extrapolate. Reversed order is OK.
#[derive(Clone, Debug)]
pub struct AffineInverse { pub side: f64, pub current_a: [f64; 2], pub voltage_v: [f64; 2] }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VoltageStatus { Predicted, Hold, Incompatible }

#[derive(Clone, Debug, PartialEq)]
pub struct VoltageProjection { pub status: VoltageStatus, pub voltage_v: Option<RegistrationBand> }

fn n(x: i64) -> Rat { Rat::from_i64(x) }
fn q(x: Rat) -> Quad { QuadField::new(n(0)).expect("nonnegative rational field").rational(x) }
fn finite_band(b: [f64; 2]) -> bool { b.iter().all(|x| x.is_finite()) && b[0] <= b[1] }
fn display(b: &[Quad; 2]) -> RegistrationBand {
    RegistrationBand { lower: b[0].bracket(), upper: b[1].bracket() }
}
fn score(b: Option<[Quad; 2]>, obs: [f64; 2]) -> Result<Option<bool>, String> {
    if !finite_band(obs) { return Err("observed band must be finite and ordered".into()); }
    Ok(b.map(|t| t[0] <= q(Rat::from_f64(obs[1])) && t[1] >= q(Rat::from_f64(obs[0]))))
}

/// Select the magnitude orientation. Zero is a witness only if permitted by
/// EVERY raw interval and by the registered sign; crossing zero is not positive
/// evidence of any shift or of a strictly nonzero state.
enum Kind { All, Empty, Magnitude(bool) }
fn classify(e: &CurrentEvent) -> Kind {
    let bb=&e.current_a;
    let zero=bb.iter().all(|b| b[0]<=0. && b[1]>=0.);
    let pos=bb.iter().all(|b| b[1]>0.);
    let neg=bb.iter().all(|b| b[0]<0.);
    match e.sign {
        DensitySign::Zero => if zero { Kind::All } else { Kind::Empty },
        DensitySign::Any if zero => Kind::All,
        DensitySign::Nonzero if zero => if pos || neg { Kind::All } else { Kind::Empty },
        DensitySign::Positive => if pos { Kind::Magnitude(true) } else { Kind::Empty },
        DensitySign::Negative => if neg { Kind::Magnitude(false) } else { Kind::Empty },
        _ => if pos { Kind::Magnitude(true) } else if neg { Kind::Magnitude(false) } else { Kind::Empty },
    }
}

/// With a_i=max(0,l_i), b_j=u_j>0 the scalar-J feasibility condition is a_i
/// (L_j+2δ)^2 <= b_j (L_i+2δ)^2 for all ordered pairs. Effective widths
/// are positive so square-rooting yields an affine half-line. Rationalizing
/// its boundary needs only one radical sqrt(a_i*b_j). No floating tolerances.
fn constrain(sides: &[Rat], bb: &[[f64;2]], positive: bool, d: &mut [Quad;2]) -> Result<bool,String> {
    let bounds: Vec<_>=bb.iter().map(|b| {
        let (a,c)=if positive {(b[0],b[1])} else {(-b[1],-b[0])};
        (Rat::from_f64(a.max(0.)),Rat::from_f64(c))
    }).collect();
    for (i,(a,_)) in bounds.iter().enumerate() {
        if a.sign()==Equal { continue; }
        for (j,(_,b)) in bounds.iter().enumerate() {
            if i==j { continue; }
            let order=a.cmp(b);
            if order==Equal {
                if sides[j]>sides[i] { return Ok(false); }
                continue;
            }
            let den=a.sub(b).mul(&n(2));
            let fixed=b.mul(&sides[i]).sub(&a.mul(&sides[j])).div(&den);
            let coeff=sides[i].sub(&sides[j]).div(&den);
            let root=QuadField::new(a.mul(b))?.element(fixed,coeff);
            if order==Less && root>d[0] { d[0]=root; }
            else if order==Greater && root<d[1] { d[1]=root; }
            if d[1]<d[0] { return Ok(false); }
        }
    }
    Ok(true)
}

/// Empty event roster issues the supplied prior unchanged. Malformed inputs
/// error. Any unqualified event gives a distinct HOLD, never a contradiction,
/// and is not silently dropped from the registered experiment.
pub fn register_square_currents(sides: &[f64], delta: [f64;2], events: &[CurrentEvent])
    -> Result<SquareRegistration,String> {
    if !(2..=16).contains(&sides.len()) || events.len()>256 {
        return Err("register 2..=16 source sides and at most 256 events".into());
    }
    if !finite_band(delta) || !sides.iter().all(|s| s.is_finite() && *s>0.) {
        return Err("finite ordered offset prior and positive finite sides required".into());
    }
    let ls: Vec<_>=sides.iter().copied().map(Rat::from_f64).collect();
    let prior_min=Rat::from_f64(delta[0]);
    for (i,l) in ls.iter().enumerate() {
        if ls[..i].contains(l) || l.add(&prior_min.mul(&n(2))).sign()!=Greater {
            return Err("source sides must be distinct and positive after shift throughout prior".into());
        }
    }
    let mut ids=BTreeSet::new();
    for e in events {
        if e.id.trim().is_empty() || e.id.len()>256 || !ids.insert(e.id.as_str()) {
            return Err("each current event needs a unique nonempty ID (at most 256 bytes)".into());
        }
        if e.current_a.len()!=ls.len() || !e.current_a.iter().all(|b| finite_band(*b)) {
            return Err("one finite ordered signed current band per registered side required".into());
        }
    }
    let prior=[q(prior_min.clone()),q(Rat::from_f64(delta[1]))];
    let mut out=SquareRegistration{sides:ls,prior_min,status:RegistrationStatus::Unqualified,exact:None};
    if events.iter().any(|e| !e.independently_matched) { return Ok(out); }
    let mut bounds=prior.clone();
    for e in events {
        let possible=match classify(e) {
            Kind::All=>true, Kind::Empty=>false,
            Kind::Magnitude(pos)=>constrain(&out.sides,&e.current_a,pos,&mut bounds)?,
        };
        if !possible { out.status=RegistrationStatus::Incompatible; return Ok(out); }
    }
    out.status=if bounds==prior {RegistrationStatus::Unchanged}
        else if bounds[0]==bounds[1] {RegistrationStatus::Identified}
        else {RegistrationStatus::Bounded};
    out.exact=Some(bounds);
    Ok(out)
}

impl SquareRegistration {
    pub fn status(&self) -> RegistrationStatus { self.status }
    pub fn delta(&self) -> Option<RegistrationBand> { self.exact.as_ref().map(display) }
    /// Compare the exact dyadic point, never the displayed outward bracket.
    pub fn contains_offset(&self, d: f64) -> Result<Option<bool>,String> {
        if !d.is_finite() { return Err("offset check must be finite".into()); }
        let v=q(Rat::from_f64(d));
        Ok(self.exact.as_ref().map(|b| b[0]<=v && v<=b[1]))
    }
    fn target(&self, held_side:f64, actual_current_a:f64)->Result<(Rat,Rat),String> {
        if !held_side.is_finite() || held_side<=0. || !actual_current_a.is_finite() {
            return Err("positive finite held side and finite achieved current required".into());
        }
        let side=Rat::from_f64(held_side);
        if self.sides.contains(&side) || side.add(&self.prior_min.mul(&n(2))).sign()!=Greater {
            return Err("held side must be distinct with positive effective width throughout prior".into());
        }
        Ok((side,Rat::from_f64(actual_current_a)))
    }
    /// z=1/(held_side+2δ), ordered small-to-large. Each individual endpoint
    /// stays in its own field, even when the two come from independent radicals.
    fn z_bounds(&self, side:&Rat)->Option<[Quad;2]> {
        self.exact.as_ref().map(|d| {
            let inv=|v:&Quad| q(n(1)).div(&v.mul(&q(n(2))).add(&q(side.clone())));
            [inv(&d[1]),inv(&d[0])]
        })
    }
    fn raw_density(&self,side:f64,i:f64)->Result<Option<[Quad;2]>,String> {
        let (s,t)=self.target(side,i)?;
        Ok(self.z_bounds(&s).map(|z| {
            let a=z[0].mul(&z[0]).mul(&q(t.clone()));
            let b=z[1].mul(&z[1]).mul(&q(t));
            if a<=b {[a,b]} else {[b,a]}
        }))
    }
    /// Sharp achievable held density I*/(L*+2δ)^2, under the existing shift
    /// certificate. Current must be an actual registered signed current.
    pub fn predict_density(&self,held_side:f64,actual_current_a:f64)->Result<Option<RegistrationBand>,String> {
        Ok(self.raw_density(held_side,actual_current_a)?.as_ref().map(display))
    }
    pub fn score_density(&self,held_side:f64,actual_current_a:f64,observed_band:[f64;2])->Result<Option<bool>,String> {
        score(self.raw_density(held_side,actual_current_a)?,observed_band)
    }
    fn raw_voltage(&self,side:f64,i:f64,src:&[AffineInverse;3],qualified:bool)
        ->Result<(VoltageStatus,Option<[Quad;2]>),String> {
        let (star,current)=self.target(side,i)?;
        if self.sides.len()!=3 {return Err("fourth-side voltage needs exactly three registered source geometries".into());}
        for (j,s) in src.iter().enumerate() {
            if !s.side.is_finite() || Rat::from_f64(s.side)!=self.sides[j] ||
                !s.current_a.iter().chain(&s.voltage_v).all(|v|v.is_finite()) || s.current_a[0]==s.current_a[1] {
                return Err("source segments need registered sides in order and distinct finite endpoint currents and finite voltages".into());
            }
        }
        if !qualified || self.status==RegistrationStatus::Unqualified {return Ok((VoltageStatus::Hold,None));}
        let z=match self.z_bounds(&star) {Some(z)=>z,None=>return Ok((VoltageStatus::Incompatible,None))};
        let mut c=[n(0),n(0),n(0)]; let mut zeros=Vec::with_capacity(3);
        for (j,s) in src.iter().enumerate() {
            let [i0,i1]=s.current_a.map(Rat::from_f64);
            let [v0,v1]=s.voltage_v.map(Rat::from_f64);
            let m=v1.sub(&v0).div(&i1.sub(&i0)); let intercept=v0.sub(&m.mul(&i0));
            let d=self.sides[j].sub(&star);
            let (l,u)=if i0<i1 {(q(i0),q(i1))} else {(q(i1),q(i0))};
            for t in &z {
                let ratio=t.mul(&q(d.clone())).add(&q(n(1)));
                let addr=ratio.mul(&ratio).mul(&q(current.clone()));
                if addr<l || addr>u {return Ok((VoltageStatus::Hold,None));}
            }
            let mut w=n(1);
            for k in (0..3).filter(|k|*k!=j) {
                w=w.mul(&star.sub(&self.sides[k])).div(&self.sides[j].sub(&self.sides[k]));
            }
            let wm=w.mul(&m).mul(&current);
            c[0]=c[0].add(&w.mul(&intercept)).add(&wm);
            c[1]=c[1].add(&wm.mul(&d).mul(&n(2)));
            c[2]=c[2].add(&wm.mul(&d).mul(&d));
            zeros.push(intercept);
        }
        if current.sign()==Equal && zeros.windows(2).any(|p|p[0]!=p[1]) {
            return Ok((VoltageStatus::Incompatible,None));
        }
        let value=|x:&Quad| q(c[2].clone()).mul(x).add(&q(c[1].clone())).mul(x).add(&q(c[0].clone()));
        let mut vs=vec![value(&z[0]),value(&z[1])];
        if c[2].sign()!=Equal {
            let stationary=q(n(0).sub(&c[1]).div(&c[2].mul(&n(2))));
            if z[0]<stationary && stationary<z[1] {vs.push(value(&stationary));}
        }
        vs.sort();
        let hi=vs.pop().expect("two endpoints");
        Ok((VoltageStatus::Predicted,Some([vs.remove(0),hi])))
    }
    /// Under the qualified common-path law V(J,L)=H(J)+J[R0*(L+2δ)^2+
    /// Rsp*(L+2δ)], recover held V from quadratic interpolation in source
    /// side at true J. Each frozen straight source segment must cover EVERY
    /// mapped source address throughout the fitted δ interval. For unsupported
    /// segments return HOLD rather than a falsely narrow partial image.
    /// This is one-current marginal coverage, not a multiple-current witness.
    pub fn predict_fourth_voltage(&self,held_side:f64,actual_current_a:f64,sources:&[AffineInverse;3],
                                  common_linear_path:bool)->Result<VoltageProjection,String> {
        let (status,band)=self.raw_voltage(held_side,actual_current_a,sources,common_linear_path)?;
        Ok(VoltageProjection{status,voltage_v:band.as_ref().map(display)})
    }
    pub fn score_fourth_voltage(&self,held_side:f64,actual_current_a:f64,sources:&[AffineInverse;3],
                                 common_linear_path:bool,observed_band:[f64;2])->Result<Option<bool>,String> {
        score(self.raw_voltage(held_side,actual_current_a,sources,common_linear_path)?.1,observed_band)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn ev(id:&str, sign:DensitySign, bb:&[[f64;2]])->CurrentEvent {
        CurrentEvent{id:id.into(),sign,current_a:bb.to_vec(),independently_matched:true}
    }
    fn lower(id:&str)->CurrentEvent {ev(id,DensitySign::Any,&[[1.,2.],[-1.,2.]])}
    fn upper(id:&str)->CurrentEvent {ev(id,DensitySign::Positive,&[[-1.,1.],[2.,4.]])}
    fn two(events:&[CurrentEvent])->SquareRegistration {
        register_square_currents(&[1.,2.],[0.,2.],events).unwrap()
    }
    fn pt(x:f64)->RegistrationBand {RegistrationBand{lower:[Some(x);2],upper:[Some(x);2]}}
    fn line(side:f64,s:f64)->AffineInverse{
        AffineInverse{side,current_a:[-32.,32.],voltage_v:[-32.*s,32.*s]}
    }
    fn single(q:&Rat)->RegistrationBand{RegistrationBand{lower:q.bracket(),upper:q.bracket()}}
    #[test]
    fn irrational_singleton_is_real_while_neither_float_neighbor_fits() {
        let b=QuadField::new(n(2)).unwrap().element(n(0),n(1).div(&n(2))).bracket();
        let fit=two(&[lower("l"),upper("u")]);
        assert_eq!(fit.status(),RegistrationStatus::Identified);
        assert_eq!(fit.delta(),Some(RegistrationBand{lower:b,upper:b}));
        assert_ne!(b[0],b[1]);
        for x in b {assert_eq!(fit.contains_offset(x.unwrap()),Ok(Some(false)));}
        let y=fit.predict_density(3.,9.).unwrap().unwrap();
        assert_eq!(y.lower,y.upper); assert_ne!(y.lower[0],y.lower[1]);
        for x in y.lower {assert_eq!(fit.score_density(3.,9.,[x.unwrap();2]),Ok(Some(false)));}
        assert_eq!(fit.score_density(3.,9.,[y.lower[0].unwrap(),y.upper[1].unwrap()]),Ok(Some(true)));
        let neg=fit.predict_density(3.,-9.).unwrap().unwrap();
        assert_eq!(neg.upper[1],Some(-y.lower[0].unwrap()));
        assert_eq!(fit.predict_density(3.,0.).unwrap(),Some(pt(0.)));
    }
    #[test]
    fn differing_algebraic_endpoints_do_not_require_shared_number_field() {
        let a=ev("three",DensitySign::Positive,&[[1.,1.],[-4.,3.]]);
        let b=upper("two");
        let x=two(&[a.clone(),b.clone()]);
        assert_eq!(x.status(),RegistrationStatus::Bounded);
        let out=x.delta().unwrap();
        assert_eq!(out.lower,QuadField::new(n(3)).unwrap().element(n(-1).div(&n(4)),n(1).div(&n(4))).bracket());
        assert_eq!(out.upper,QuadField::new(n(2)).unwrap().element(n(0),n(1).div(&n(2))).bracket());
        assert_eq!(two(&[b,a]).delta(),Some(out));
        assert_eq!(x.contains_offset(0.5),Ok(Some(true)));
        assert_eq!(x.contains_offset(0.125),Ok(Some(false)));
    }
    #[test]
    fn polarity_zero_and_straddling_do_not_imply_an_observed_offset() {
        let zero=[[0.,1.],[-1.,0.]];
        for s in [DensitySign::Any,DensitySign::Zero] {
            assert_eq!(two(&[ev("e",s,&zero)]).status(),RegistrationStatus::Unchanged);
        }
        for s in [DensitySign::Positive,DensitySign::Negative,DensitySign::Nonzero] {
            assert_eq!(two(&[ev("e",s,&zero)]).status(),RegistrationStatus::Incompatible);
        }
        for bb in [[[0.,1.],[-1.,2.]],[[-2.,0.],[-1.,2.]]] {
            assert_eq!(two(&[ev("e",DensitySign::Nonzero,&bb)]).status(),RegistrationStatus::Unchanged);
        }
        assert_eq!(two(&[ev("e",DensitySign::Any,&[[1.,2.],[-2.,-1.]])]).delta(),None);
        assert_eq!(two(&[ev("m",DensitySign::Negative,&[[-2.,-1.],[-2.,1.]])]).delta(),two(&[lower("p")]).delta());
        assert_eq!(two(&[ev("e",DensitySign::Zero,&[[1.,2.],[-2.,1.]])]).status(),RegistrationStatus::Incompatible);
        assert_eq!(two(&[ev("e",DensitySign::Positive,&[[0.;2],[-1.,1.]])]).status(),RegistrationStatus::Incompatible);
        assert_eq!(two(&[ev("e",DensitySign::Any,&[[1.;2],[1.;2]])]).status(),RegistrationStatus::Incompatible);
    }
    #[test]
    fn distinct_signed_event_densities_and_negatively_shifted_sides() {
        let ls=[1.,2.,4.]; let d= -0.125;
        let bands=|j:f64|ls.map(|l|[j*(l+2.*d)*(l+2.*d);2]);
        let es=[ev("a",DensitySign::Positive,&bands(0.5)),ev("b",DensitySign::Negative,&bands(-7.))];
        let fit=register_square_currents(&ls,[-0.25,1.],&es).unwrap();
        assert_eq!(fit.delta(),Some(pt(d)));assert_eq!(fit.contains_offset(d),Ok(Some(true)));
        let conflict=ev("different shift",DensitySign::Any,&ls.map(|l|[l*l;2]));
        assert_eq!(register_square_currents(&ls,[-0.25,1.],&[es[0].clone(),conflict]).unwrap().status(),RegistrationStatus::Incompatible);
        assert_eq!(register_square_currents(&ls,[d,d],&es).unwrap().status(),RegistrationStatus::Unchanged);
        assert!(register_square_currents(&ls,[-0.5,1.],&es).is_err());
    }
    #[test]
    fn conditioning_changes_a_genuine_held_voltage_and_keeps_alias_falsifier() {
        let ls=[1.,2.,4.];
        let es=[ev("cal",DensitySign::Positive,&[[2.25;2],[6.25;2],[20.25;2]])];
        let no=register_square_currents(&ls,[0.,0.5],&[]).unwrap();
        let fit=register_square_currents(&ls,[0.,0.5],&es).unwrap();
        assert_eq!(fit.delta(),Some(pt(0.25)));
        let s=[line(1.,4.),line(2.,2.25),line(4.,1.5625)];
        let ans=n(12447).div(&n(784));
        let result=fit.predict_fourth_voltage(3.,9.,&s,true).unwrap();
        assert_eq!(result.status,VoltageStatus::Predicted);assert_eq!(result.voltage_v,Some(single(&ans)));
        assert_eq!(no.score_fourth_voltage(3.,9.,&s,true,[16.;2]),Ok(Some(true)));
        assert_eq!(fit.score_fourth_voltage(3.,9.,&s,true,[16.;2]),Ok(Some(false)));
        let bounds=ans.bracket();
        for b in bounds {assert_eq!(fit.score_fourth_voltage(3.,9.,&s,true,[b.unwrap();2]),Ok(Some(false)));}
        // Same achieved I and source V/I are also possible with δ=0 and
        // per-side J=(9/4,25/16,81/64), not independently matched common J.
        let mut un=es[0].clone();un.independently_matched=false;
        let hold=register_square_currents(&ls,[0.,0.5],&[un]).unwrap();
        assert_eq!(hold.status(),RegistrationStatus::Unqualified);
        assert_eq!(hold.score_density(3.,9.,[1.;2]),Ok(None));
        assert_eq!(hold.score_fourth_voltage(3.,9.,&s,true,[16.;2]),Ok(None));
    }
    #[test]
    fn stationary_voltage_extremum_descending_segments_and_zero_contract() {
        let m=register_square_currents(&[1.,2.,4.],[0.5,1.5],&[]).unwrap();
        let mut s=[line(1.,0.),line(2.,1.),line(4.,2.)];
        s[1].current_a.reverse();s[1].voltage_v.reverse();
        let bounds=m.predict_fourth_voltage(3.,1.,&s,true).unwrap().voltage_v.unwrap();
        let lower=n(8).div(&n(5)).bracket();let upper=n(77).div(&n(48)).bracket();
        assert_eq!(bounds,RegistrationBand{lower,upper});
        assert_eq!(m.score_fourth_voltage(3.,1.,&s,true,[lower[0].unwrap();2]),Ok(Some(false)));
        assert_eq!(m.score_fourth_voltage(3.,1.,&s,true,[lower[1].unwrap();2]),Ok(Some(true)));
        assert_eq!(m.score_fourth_voltage(3.,0.,&s,true,[0.;2]),Ok(Some(true)));
        s[1].voltage_v[0]+=2.; // introduces a conflicting supporting V(0)
        assert_eq!(m.predict_fourth_voltage(3.,0.,&s,true).unwrap().status,VoltageStatus::Incompatible);
        assert_eq!(m.score_fourth_voltage(3.,0.,&s,true,[0.;2]),Ok(None));
    }
    #[test]
    fn no_source_extrapolation_reordering_or_unqualified_curve_scoring() {
        let m=register_square_currents(&[1.,2.,4.],[0.,1.],&[]).unwrap();
        let mut s=[line(1.,1.),line(2.,2.),line(4.,3.)];
        assert_eq!(m.predict_fourth_voltage(3.,1.,&s,false).unwrap().status,VoltageStatus::Hold);
        s[0].current_a=[0.2,0.9];
        assert_eq!(m.predict_fourth_voltage(3.,1.,&s,true).unwrap().status,VoltageStatus::Hold);
        s.swap(0,1);assert!(m.predict_fourth_voltage(3.,1.,&s,true).is_err());
        assert!(m.predict_density(1.,0.).is_err()); assert!(m.predict_density(0.,0.).is_err());
        assert!(m.predict_density(3.,f64::INFINITY).is_err());
        assert!(m.score_density(3.,1.,[1.,0.]).is_err());
        let x=two(&[]);assert!(x.predict_fourth_voltage(3.,1.,&s,true).is_err());
        let tiny=register_square_currents(&[1.,2.],[-0.125,1.],&[]).unwrap();
        assert!(tiny.predict_density(0.25,1.).is_err());
    }
    #[test]
    fn invalid_and_unqualified_events_never_partially_register() {
        let mut bad=lower("broken");bad.independently_matched=false;
        assert_eq!(two(&[ev("bad",DensitySign::Any,&[[1.;2],[1.;2]]),bad.clone()]).status(),RegistrationStatus::Unqualified);
        bad.current_a[0]=[f64::NAN,2.];assert!(register_square_currents(&[1.,2.],[0.,2.],&[bad]).is_err());
        assert!(register_square_currents(&[1.,1.],[0.,2.],&[]).is_err());
        assert!(register_square_currents(&[1.,2.],[1.,0.],&[]).is_err());
        assert!(register_square_currents(&[1.,2.],[0.,2.],&[lower("x"),upper("x")]).is_err());
        assert!(register_square_currents(&[1.,2.],[0.,2.],&[lower(" ")]).is_err());
        assert!(register_square_currents(&[1.,2.,3.],[0.,2.],&[lower("x")]).is_err());
        assert!(two(&[]).contains_offset(f64::NAN).is_err());
    }
    #[test]
    fn direct_signed_j_interval_oracle_checks_halfline_solutions_on_integer_grid() {
        fn raw(bb:&[[i64;2];3],mode:DensitySign,k:i64)->bool {
            let a=[4+k,8+k,16+k]; // actual x = (4L+k)/4
            for i in 0..3 {for j in 0..3 {
                if bb[i][0]*a[j]*a[j]>bb[j][1]*a[i]*a[i] {return false;}
            }}
            let pos=bb.iter().all(|b|b[1]>0);let neg=bb.iter().all(|b|b[0]<0);
            match mode {DensitySign::Any=>true,DensitySign::Positive=>pos,DensitySign::Negative=>neg,
                DensitySign::Zero=>bb.iter().all(|b| b[0]<=0&&b[1]>=0),DensitySign::Nonzero=>pos||neg}
        }
        let modes=[DensitySign::Any,DensitySign::Positive,DensitySign::Negative,DensitySign::Zero,DensitySign::Nonzero];
        let mut seed=391u64;
        let mut sample=||{seed=seed.wrapping_mul(6364136223846793005).wrapping_add(1); ((seed>>32)%23) as i64-11};
        for k in 0..210 {
            let mut es=Vec::new();let mut record=Vec::new();
            for idx in 0..(1+k%3) {
                let mut bb=[[0;2];3]; for b in &mut bb {let a=sample();let h=sample();*b=[a.min(h),a.max(h)];}
                let sign=modes[(idx+k)%5];
                es.push(ev(&format!("e{idx}"),sign,&bb.map(|b|b.map(|v|v as f64))));record.push((bb,sign));
            }
            let got=register_square_currents(&[1.,2.,4.],[-0.125,1.],&es).unwrap();
            for h in -1..=8 {
                let ok=record.iter().all(|(bb,mode)|raw(bb,*mode,h));
                assert_eq!(got.contains_offset(h as f64/8.).unwrap().unwrap_or(false),ok);
            }
        }
    }
}
