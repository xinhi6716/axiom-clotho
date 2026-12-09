//! A held *curve* needs one common lithographic offset, not a different
//! favorable offset at every current. Issue frozen voltage profiles without
//! held labels; score later by exact set intersection in positive reciprocal
//! effective side `z`. The same intrinsic/branch/voltage-plane assumptions
//! as the parent apply, with no predicted material or population generality.
//!
//! If A_j is the subset supporting observation j and landing in its band,
//! and C_j is its training-coverage subset, `intersection(A_j)` contains all
//! explicit common witnesses. `intersection(A_j union (domain minus C_j))`
//! contains everything not yet contradicted; the difference is unresolved.
//! An unobserved source segment is unknown, not a free witness or a rejection.
//! Every threshold preimage is cut analytically; comparisons between different
//! real quadratic fields use exact ordering, never mixed-field arithmetic.

use super::{n, scalar, value, InverseSweep, Prepared};
use crate::iv_forest_quadratic::{Quad, QuadField};
use crate::iv_forest_rational::Rat;
use std::cmp::Ordering::{Equal, Greater, Less};
use std::collections::BTreeSet;

/// IDs identify predeclared point targets, not held voltage values. Order and
/// the exact signed binary64 current bits are checked again at scoring time.
#[derive(Clone, Debug, PartialEq)]
pub struct RegisteredCurrent { pub id: String, pub current_a: f64 }
#[derive(Clone, Debug, PartialEq)]
pub struct HeldVoltageBand { pub id: String, pub current_a: f64, pub voltage_v: [f64;2] }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JointStatus { Witnessed, Excluded, Hold }

/// Every endpoint is one exact offset presented as a tight directed bracket.
/// Inclusion is about that exact value, not either displayed binary64 neighbor.
#[derive(Clone, Debug, PartialEq)]
pub struct OffsetRange {
    pub lower: [Option<f64>;2], pub upper: [Option<f64>;2],
    pub lower_included: bool, pub upper_included: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct JointScore {
    pub status: JointStatus,
    /// Every offset in these components fits every registered read, observed.
    pub witnessed_delta: Vec<OffsetRange>,
    /// Some reads are unsupported but no supported read rejects these offsets.
    pub unresolved_delta: Vec<OffsetRange>,
    /// Offsets unsupported at one or more reads, whether contradicted or not.
    pub missing_coverage_delta: Vec<OffsetRange>,
    /// Outward bounds for the TOTAL length of the preceding union in side
    /// units (not a probability). Missing isolated points have zero length.
    pub missing_coverage_width: [Option<f64>;2],
}

#[derive(Clone, Debug)]
struct Span { lo:Quad, hi:Quad, lc:bool, hc:bool }
impl Span {
    fn new(lo:Quad, hi:Quad, lc:bool, hc:bool)->Option<Self> {
        if lo<hi || (lo==hi && lc && hc) { Some(Self{lo,hi,lc,hc}) } else { None }
    }
    fn closed(lo:Quad, hi:Quad)->Self { Self{lo,hi,lc:true,hc:true} }
    fn point(v:Quad)->Self { Self::closed(v.clone(),v) }
}
fn normalize(mut v: Vec<Span>)->Vec<Span> {
    v.sort_by(|a,b| a.lo.cmp(&b.lo).then_with(|| b.lc.cmp(&a.lc)));
    let mut out: Vec<Span>=Vec::new();
    for s in v {
        if let Some(t)=out.last_mut() {
            if s.lo<t.hi || (s.lo==t.hi && (s.lc||t.hc)) {
                match s.hi.cmp(&t.hi) {
                    Greater=>{t.hi=s.hi; t.hc=s.hc;}, Equal=>t.hc|=s.hc, Less=>{},
                }
                continue;
            }
        }
        out.push(s);
    }
    out
}
fn intersect(a:&[Span], b:&[Span])->Vec<Span> {
    let (mut i,mut j)=(0,0); let mut out=Vec::new();
    while i<a.len() && j<b.len() {
        let (s,t)=(&a[i],&b[j]);
        let (lo,lc)=match s.lo.cmp(&t.lo) { Greater=>(&s.lo,s.lc), Less=>(&t.lo,t.lc), Equal=>(&s.lo,s.lc&&t.lc) };
        let end=s.hi.cmp(&t.hi);
        let (hi,hc)=match end { Less=>(&s.hi,s.hc), Greater=>(&t.hi,t.hc), Equal=>(&s.hi,s.hc&&t.hc) };
        if let Some(x)=Span::new(lo.clone(),hi.clone(),lc,hc) {out.push(x);}
        if end!=Greater {i+=1;} if end!=Less {j+=1;}
    }
    out
}
/// Input already normalized and contained in the closed domain.
fn complement(s:&[Span], domain:&Span)->Vec<Span> {
    let mut out=Vec::new(); let mut last=domain.lo.clone(); let mut lc=true;
    for x in s {
        if let Some(gap)=Span::new(last,x.lo.clone(),lc,!x.lc) {out.push(gap);}
        last=x.hi.clone(); lc=!x.hc;
    }
    if let Some(gap)=Span::new(last,domain.hi.clone(),lc,true) {out.push(gap);}
    out
}

#[derive(Clone,Debug)]
enum ProfilePiece {
    Point {z:Quad,v:Quad},
    Monotone {p:[Rat;3], z0:Quad,z1:Quad,v0:Quad,v1:Quad},
}
impl ProfilePiece {
    fn span(&self)->Span {
        match self {Self::Point{z,..}=>Span::point(z.clone()),Self::Monotone{z0,z1,..}=>Span::closed(z0.clone(),z1.clone())}
    }
    fn monotone(p:&[Rat;3],a:&Quad,b:&Quad)->Self {
        Self::Monotone{p:p.clone(),z0:a.clone(),z1:b.clone(),v0:value(p,a),v1:value(p,b)}
    }
    fn inverse(p:&[Rat;3], y:&Rat, a:&Quad,b:&Quad)->Result<Quad,String> {
        let c=p[0].sub(y);
        if p[2].sign()==Equal {
            if p[1].sign()==Equal {return Err("internal: cannot invert constant segment".into());}
            let z=scalar(n(0).sub(&c).div(&p[1]));
            return if a<=&z && &z<=b {Ok(z)} else {Err("internal: linear band boundary escaped stratum".into())};
        }
        let disc=p[1].mul(&p[1]).sub(&p[2].mul(&c).mul(&n(4)));
        let f=QuadField::new(disc)?;
        let inv=n(1).div(&p[2].mul(&n(2))); let shift=n(0).sub(&p[1]).mul(&inv);
        let root=f.element(shift.clone(),inv.clone());
        if a<=&root && &root<=b {return Ok(root);}
        let root=f.element(shift,n(0).sub(&inv));
        if a<=&root && &root<=b {Ok(root)} else {Err("internal: quadratic band boundary escaped stratum".into())}
    }
    fn inside(&self, lo:&Rat,hi:&Rat, qlo:&Quad,qhi:&Quad)->Result<Option<Span>,String> {
        match self {
            Self::Point{z,v}=>Ok((qlo<=v && v<=qhi).then(||Span::point(z.clone()))),
            Self::Monotone{p,z0,z1,v0,v1}=>{
                if v0==v1 {return Ok((qlo<=v0 && v0<=qhi).then(||Span::closed(z0.clone(),z1.clone())));}
                let (a,b)=if v0<v1 {
                    if qhi<v0 || v1<qlo {return Ok(None);}
                    (if v0<qlo { Self::inverse(p,lo,z0,z1)? } else {z0.clone()},
                     if v1>qhi { Self::inverse(p,hi,z0,z1)? } else {z1.clone()})
                } else {
                    if qhi<v1 || v0<qlo {return Ok(None);}
                    (if v0>qhi { Self::inverse(p,hi,z0,z1)? } else {z0.clone()},
                     if v1<qlo { Self::inverse(p,lo,z0,z1)? } else {z1.clone()})
                };
                Ok(Span::new(a,b,true,true))
            }
        }
    }
}

#[derive(Clone,Debug)]
struct Slot { target:RegisteredCurrent, pieces:Vec<ProfilePiece>, covered:Vec<Span> }

/// Immutable label-free issue. Held observations cannot alter source knots,
/// addresses, target ordering, offset band, or the fitted polynomial pieces.
#[derive(Clone,Debug)]
pub struct JointFixedCurrentIssue { side:f64, delta:[f64;2], domain:Span, slots:Vec<Slot> }

fn profile(arms:&[Prepared], i:&Rat, lo:&Rat, hi:&Rat, budget:usize)->Result<Vec<ProfilePiece>,String> {
    let mut pieces=Vec::new();
    if i.sign()==Equal {
        let z=scalar(n(0)); let mut v:Option<Quad>=None; let mut full=true;
        for arm in arms {
            if let Some(x)=arm.read(&z) {
                if v.as_ref().is_some_and(|q| q!=&x) {return Err("incompatible zero-current values on the common branch".into());}
                v=Some(x);
            } else {full=false;}
        }
        if full {
            let p=[v.as_ref().and_then(Quad::as_rational).ok_or("missing rational zero-current read")?.clone(),n(0),n(0)];
            pieces.push(ProfilePiece::monotone(&p,&scalar(lo.clone()),&scalar(hi.clone())));
        }
        return Ok(pieces);
    }
    let mut cuts=vec![scalar(lo.clone()),scalar(hi.clone())];
    for a in arms {a.knots_in(i,lo,hi,&mut cuts)?;}
    cuts.sort(); cuts.dedup();
    if cuts.len()>budget.saturating_add(1) {return Err("joint profile exceeds exact issue budget; no score issued".into());}
    for (k,z) in cuts.iter().enumerate() {
        let mut obs=Some(scalar(n(0))); let mut poly=Some([n(0),n(0),n(0)]);
        for a in arms {
            let addr=a.address(z,i);
            obs=obs.and_then(|v|a.read(&addr).map(|r|v.add(&r.mul(&scalar(a.w.clone())))));
            if k+1<cuts.len() {
                poly=poly.and_then(|mut p|{
                    let j=a.right_edge(&addr,a.d.sign()==i.sign())?; let m=a.slope(j);
                    let wm=a.w.mul(i).mul(&m); let wd=wm.mul(&a.d);
                    p[0]=p[0].add(&a.w.mul(&a.v[j].sub(&m.mul(&a.x[j])))).add(&wm);
                    p[1]=p[1].add(&wd.mul(&n(2))); p[2]=p[2].add(&wd.mul(&a.d)); Some(p)
                });
            }
        }
        if let Some(v)=obs {pieces.push(ProfilePiece::Point{z:z.clone(),v});}
        if let (Some(p),Some(next))=(poly,cuts.get(k+1)) {
            let stat=if p[2].sign()!=Equal {Some(scalar(n(0).sub(&p[1]).div(&p[2].mul(&n(2)))))} else {None};
            if let Some(t)=stat.filter(|t|z<t && t<next) {
                pieces.push(ProfilePiece::monotone(&p,z,&t)); pieces.push(ProfilePiece::monotone(&p,&t,next));
            } else {pieces.push(ProfilePiece::monotone(&p,z,next));}
        }
        if pieces.len()>budget {return Err("joint profile exceeds exact issue budget; no score issued".into());}
    }
    Ok(pieces)
}

/// Preissue the curve before observing held voltage. Invalid or oversized
/// registrations are errors: no observations are quietly dropped or sampled.
pub fn issue_fourth_square_curve(sweeps:&[InverseSweep;3], held_side:f64,
    targets:&[RegisteredCurrent], delta:[f64;2])->Result<JointFixedCurrentIssue,String> {
    // Only total profile size is capped, not the accepted evidence or a score.
    const MAX_TARGETS:usize=256; const MAX_PIECES:usize=65_536;
    if targets.is_empty() || targets.len()>MAX_TARGETS {return Err("register 1..=256 targets; none were issued".into());}
    if !delta.iter().all(|x| x.is_finite()) || delta[0]>delta[1] {return Err("expected finite ordered offset band".into());}
    let sides=[sweeps[0].side,sweeps[1].side,sweeps[2].side,held_side];
    if !sides.iter().all(|x|x.is_finite() && *x>0.) {return Err("four positive finite nominal sides required".into());}
    let l=sides.map(Rat::from_f64); let e0=Rat::from_f64(delta[0]).mul(&n(2)); let e1=Rat::from_f64(delta[1]).mul(&n(2));
    for j in 0..4 {if l[..j].contains(&l[j]) || l[j].add(&e0).sign()!=Greater {return Err("need distinct sides and positive effective widths throughout".into());}}
    let lo=n(1).div(&l[3].add(&e1)); let hi=n(1).div(&l[3].add(&e0));
    let mut ids=BTreeSet::new();
    for t in targets {if t.id.trim().is_empty() || !ids.insert(t.id.as_str()) || !t.current_a.is_finite() {return Err("targets need unique nonempty IDs and finite signed currents".into());}}
    let mut arms=Vec::new();
    for j in 0..3 {
        let mut w=n(1); for k in (0..3).filter(|k|*k!=j){w=w.mul(&l[3].sub(&l[k])).div(&l[j].sub(&l[k]));}
        arms.push(Prepared::from(&sweeps[j],l[j].sub(&l[3]),w)?);
    }
    let mut slots=Vec::new(); let mut remaining=MAX_PIECES;
    for t in targets {
        let pieces=profile(&arms,&Rat::from_f64(t.current_a),&lo,&hi,remaining)?;
        remaining=remaining.checked_sub(pieces.len()).ok_or("joint profile exceeds exact issue budget; no score issued")?;
        let covered=normalize(pieces.iter().map(ProfilePiece::span).collect());
        slots.push(Slot{target:t.clone(),pieces,covered});
    }
    Ok(JointFixedCurrentIssue{side:held_side,delta,domain:Span::closed(scalar(lo),scalar(hi)),slots})
}

/// Convert increasing z intervals to increasing delta intervals, swapping
/// endpoints AND inclusion flags. Reciprocals stay in each endpoint's field.
fn offset_parts(z:&[Span], side:&Rat)->Vec<Span> {
    let delta=|q:&Quad| scalar(n(1)).div(q).sub(&scalar(side.clone())).div(&scalar(n(2)));
    z.iter().rev().map(|p|Span{lo:delta(&p.hi), hi:delta(&p.lo), lc:p.hc,hc:p.lc}).collect()
}
fn presents(s:&[Span])->Vec<OffsetRange> {
    s.iter().map(|x|OffsetRange{lower:x.lo.bracket(),upper:x.hi.bracket(),lower_included:x.lc,upper_included:x.hc}).collect()
}
/// Endpoints come from a finite binary64 delta band, so finite outward
/// neighbors exist. Accumulate differences as rationals, never a float sum.
fn total_width(s:&[Span])->Result<[Option<f64>;2],String> {
    fn limits(x:&Quad)->Result<(Rat,Rat),String> {
        if let Some(q)=x.as_rational(){return Ok((q.clone(),q.clone()));}
        let [Some(a),Some(b)]=x.bracket() else {return Err("finite registered delta endpoint escaped binary64 range".into());};
        Ok((Rat::from_f64(a),Rat::from_f64(b)))
    }
    let mut lo=n(0); let mut hi=n(0);
    for x in s {
        if x.lo==x.hi {continue;}
        let (a,b)=limits(&x.lo)?; let (c,d)=limits(&x.hi)?;
        let lower=c.sub(&b); if lower.sign()==Greater {lo=lo.add(&lower);}
        hi=hi.add(&d.sub(&a));
    }
    Ok([lo.bracket()[0],hi.bracket()[1]])
}
impl JointFixedCurrentIssue {
    pub fn delta(&self)->[f64;2] {self.delta}
    pub fn held_side(&self)->f64 {self.side}
    pub fn targets(&self)->impl ExactSizeIterator<Item=&RegisteredCurrent> {self.slots.iter().map(|s|&s.target)}
    /// Joint compatibility, not fitting a replacement delta against held labels.
    pub fn score(&self,held:&[HeldVoltageBand])->Result<JointScore,String> {
        if held.len()!=self.slots.len() {return Err("expected one held record per preissued target, in order".into());}
        let mut fit=vec![self.domain.clone()]; let mut possible=fit.clone(); let mut coverage=fit.clone();
        for (s,h) in self.slots.iter().zip(held) {
            if s.target.id!=h.id || s.target.current_a.to_bits()!=h.current_a.to_bits() {
                return Err("held ID/order or signed current bits differ from the frozen issue".into());
            }
            let [lo,hi]=h.voltage_v;
            if !lo.is_finite() || !hi.is_finite() || lo>hi {return Err("held voltage bands must be finite and ordered".into());}
            let (lo,hi)=(Rat::from_f64(lo),Rat::from_f64(hi)); let (l,u)=(scalar(lo.clone()),scalar(hi.clone()));
            let mut inside=Vec::new();
            for p in &s.pieces {if let Some(x)=p.inside(&lo,&hi,&l,&u)? {inside.push(x);}}
            let accepted=normalize(inside);
            fit=intersect(&fit,&accepted); coverage=intersect(&coverage,&s.covered);
            let mut maybe=accepted; maybe.extend(complement(&s.covered,&self.domain));
            possible=intersect(&possible,&normalize(maybe));
        }
        let side=Rat::from_f64(self.side);
        let unresolved=intersect(&possible,&complement(&fit,&self.domain));
        let missing=offset_parts(&complement(&coverage,&self.domain),&side);
        let status=if !fit.is_empty() {JointStatus::Witnessed} else if possible.is_empty() {JointStatus::Excluded} else {JointStatus::Hold};
        Ok(JointScore{status,witnessed_delta:presents(&offset_parts(&fit,&side)),unresolved_delta:presents(&offset_parts(&unresolved,&side)),
            missing_coverage_delta:presents(&missing),missing_coverage_width:total_width(&missing)?})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::forecast_fourth_square_fixed_current;
    fn sw(l:f64,x:&[f64],v:&[f64],ok:&[bool])->InverseSweep {InverseSweep{side:l,current_a:x.to_vec(),voltage_v:v.to_vec(),interpolate:ok.to_vec()}}
    fn line(l:f64,m:f64)->InverseSweep {sw(l,&[-32.,32.],&[-32.*m,32.*m],&[true])}
    fn target(id:&str,i:f64)->RegisteredCurrent {RegisteredCurrent{id:id.into(),current_a:i}}
    fn band(id:&str,i:f64,l:f64,h:f64)->HeldVoltageBand{HeldVoltageBand{id:id.into(),current_a:i,voltage_v:[l,h]}}
    fn singleton(f:f64)->OffsetRange{OffsetRange{lower:[Some(f);2],upper:[Some(f);2],lower_included:true,upper_included:true}}
    fn issue(s:&[InverseSweep;3],xs:&[f64],d:[f64;2])->JointFixedCurrentIssue {
        let t:Vec<_>=xs.iter().enumerate().map(|(j,i)|target(&j.to_string(),*i)).collect(); issue_fourth_square_curve(s,3.,&t,d).unwrap()
    }
    fn observations(p:&JointFixedCurrentIssue,boxes:&[[f64;2]])->Vec<HeldVoltageBand> {
        p.targets().zip(boxes).map(|(t,b)|band(&t.id,t.current_a,b[0],b[1])).collect()
    }
    fn score(p:&JointFixedCurrentIssue,boxes:&[[f64;2]])->JointScore{p.score(&observations(p,boxes)).unwrap()}
    #[test]
    fn nine_and_sixteen_marginal_hits_have_no_common_delta_but_coherent_pair_has_one() {
        let s=[line(1.,1.),line(2.,2.),line(4.,1.)]; let d=[0.,0.5];
        for (i,v) in [(9.,13.),(16.,25.)] {
            assert_eq!(forecast_fourth_square_fixed_current(&s,3.,i,d).unwrap().accepts_held_band([v,v]),Ok(Some(true)));
        }
        let p=issue(&s,&[9.,16.],d); let result=score(&p,&[[13.,13.],[25.,25.]]);
        assert_eq!(result.status,JointStatus::Excluded);
        assert!(result.witnessed_delta.is_empty()&&result.unresolved_delta.is_empty()&&result.missing_coverage_delta.is_empty());
        let control=issue(&s,&[9.,18.],d); let result=score(&control,&[[13.,13.],[26.,26.]]);
        assert_eq!(result.status,JointStatus::Witnessed); assert_eq!(result.witnessed_delta,vec![singleton(0.)]);
        assert_eq!(result.missing_coverage_width,[Some(0.);2]);
        let control=issue(&s,&[16.,-16.],d);
        let result=score(&control,&[[25.,25.],[-25.,-25.]]); assert_eq!(result.witnessed_delta,vec![singleton(0.5)]);
    }
    #[test]
    fn true_irrational_delta_witness_not_a_rounded_endpoint() {
        let s=[line(1.,0.),line(2.,0.),line(4.,3.)]; let p=issue(&s,&[1.,2.],[0.5,2.5]);
        let r=score(&p,&[[1.5;2],[3.;2]]); let d=QuadField::new(n(3).div(&n(2))).unwrap().element(n(-1).div(&n(2)),n(1)).bracket();
        assert_ne!(d[0],d[1]); assert_eq!(r.status,JointStatus::Witnessed);
        assert_eq!(r.witnessed_delta,vec![OffsetRange{lower:d,upper:d,lower_included:true,upper_included:true}]);
        let gap=f64::from_bits(3.0f64.to_bits()+1);
        assert_eq!(score(&p,&[[1.5;2],[gap;2]]).status,JointStatus::Excluded);
    }
    #[test]
    fn both_quadratic_inverse_branches_are_preserved_and_joined() {
        let s=[line(1.,0.),line(2.,1.),line(4.,2.)]; let p=issue(&s,&[1.,2.],[0.5,2.5]);
        let r=score(&p,&[[1.6015625;2],[3.203125;2]]); assert_eq!(r.status,JointStatus::Witnessed);
        assert_eq!(r.witnessed_delta.len(),2);
        for w in &r.witnessed_delta {assert_eq!(w.lower,w.upper); assert!(w.lower_included && w.upper_included);}
        assert!(r.witnessed_delta[0].upper[1].unwrap()<r.witnessed_delta[1].lower[0].unwrap());
        assert_eq!(score(&p,&[[1.6015625;2],[3.205;2]]).status,JointStatus::Excluded);
    }
    #[test]
    fn unsupported_does_not_fill_a_gap_and_one_contradiction_can_exclude_even_with_missing_peer() {
        let s=[line(1.,0.),line(2.,0.),sw(4.,&[1.,2.],&[0.,0.],&[true])];
        let p=issue(&s,&[1.,2.],[0.5,2.5]);
        let wait=score(&p,&[[0.;2],[0.;2]]); assert_eq!(wait.status,JointStatus::Hold);
        let full=OffsetRange{lower:[Some(0.5);2],upper:[Some(2.5);2],lower_included:true,upper_included:true};
        assert_eq!(wait.missing_coverage_delta,vec![full.clone()]); assert_eq!(wait.unresolved_delta,vec![full]);
        assert_eq!(wait.missing_coverage_width,[Some(2.);2]);
        let reject=score(&p,&[[1.;2],[0.;2]]); assert_eq!(reject.status,JointStatus::Excluded);
        assert!(reject.unresolved_delta.is_empty()); assert_eq!(reject.missing_coverage_width,[Some(2.);2]);
    }
    #[test]
    fn singleton_coverage_opens_both_unresolved_neighbors_without_stitching() {
        let s=[line(1.,0.),line(2.,0.),sw(4.,&[1.5],&[3.],&[])];
        let p=issue(&s,&[1.,1.],[0.5,2.5]); let r=score(&p,&[[1.;2],[1.;2]]);
        assert_eq!(r.status,JointStatus::Witnessed); assert_eq!(r.witnessed_delta.len(),1);
        assert_eq!(r.unresolved_delta,r.missing_coverage_delta);
        assert_eq!(r.unresolved_delta.len(),2);
        assert!(r.unresolved_delta[0].lower_included); assert!(!r.unresolved_delta[0].upper_included);
        assert!(!r.unresolved_delta[1].lower_included); assert!(r.unresolved_delta[1].upper_included);
        assert_eq!(r.unresolved_delta[0].upper,r.witnessed_delta[0].lower);
        assert_eq!(r.unresolved_delta[1].lower,r.witnessed_delta[0].upper);
        assert!(r.missing_coverage_width[0].unwrap()<=2. && r.missing_coverage_width[1].unwrap()>=2.);
        assert_eq!(score(&p,&[[3.;2],[1.;2]]).status,JointStatus::Hold);
    }
    #[test]
    fn exact_zero_point_and_identity_binding_fail_closed() {
        let s=[line(1.,1.),line(2.,2.),line(4.,1.)]; let p=issue(&s,&[-0.0,0.0],[-0.25,-0.25]);
        let mut h=observations(&p,&[[0.;2],[0.;2]]);
        assert_eq!(p.score(&h).unwrap().witnessed_delta,vec![singleton(-0.25)]);
        h[0].current_a=0.; assert!(p.score(&h).is_err()); h[0].current_a=-0.;
        h.swap(0,1); assert!(p.score(&h).is_err()); h.swap(0,1); h[1].voltage_v=[3.,2.]; assert!(p.score(&h).is_err());
        assert!(p.score(&h[..1]).is_err());
        assert!(issue_fourth_square_curve(&s,3.,&[target("a",1.),target("a",2.)],[0.,1.]).is_err());
        assert!(issue_fourth_square_curve(&s,3.,&[],[0.,1.]).is_err());
        assert!(issue_fourth_square_curve(&s,3.,&vec![target("x",1.);257],[0.,1.]).is_err());
    }
    #[test]
    fn open_closed_interval_boolean_algebra_matches_every_five_atom_mask() {
        let pts:Vec<_>=(0..3).map(|v|scalar(n(v))).collect(); let domain=Span::closed(pts[0].clone(),pts[2].clone());
        let atoms:Vec<_>=(0..5).map(|j| if j%2==0 {Span::point(pts[j/2].clone())} else {
            Span::new(pts[j/2].clone(),pts[j/2+1].clone(),false,false).unwrap() }).collect();
        let probes:Vec<_>=(0..5).map(|v|scalar(n(v).div(&n(2)))).collect();
        let mk=|mask:u32| normalize(atoms.iter().enumerate().filter(|(j,_)| mask&(1<<j)!=0).map(|(_,s)|s.clone()).collect());
        let mask=|v:&[Span]| probes.iter().enumerate().fold(0,|out,(j,p)| {
            let covered=v.iter().any(|c| (p>&c.lo || (p==&c.lo && c.lc)) && (p<&c.hi || (p==&c.hi && c.hc)));
            out | ((covered as u32)<<j)
        });
        for i in 0..32 {let a=mk(i); assert_eq!(mask(&a),i); assert_eq!(mask(&complement(&a,&domain)),31^i);
            for j in 0..32 {let b=mk(j); assert_eq!(mask(&intersect(&a,&b)),i&j); let mut u=a.clone(); u.extend(b); assert_eq!(mask(&normalize(u)),i|j);}
        }
    }
}
