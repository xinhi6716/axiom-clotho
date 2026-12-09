//! Frozen voltage predictions for two *measured discrete* current-aperture laws.
//!
//! A single cell obeys one unrestricted-offset local law X(i), with X' absolutely
//! continuous and lo <= X'' <= hi almost everywhere. At m-fold multiplicity the
//! same current i flows in every cell at each instant. Both apertures see the same
//! series law H(I)=r I + k I^3 at total current. Reversing swaps laws A and B.
//! Times may have unequal integer tick weights; this is not a quadrature rule for
//! unknown analog waveforms. A nominal command, sample mean, untimed histogram,
//! or total current divided by m is not evidence of instantaneous equal sharing.
//!
//! With equal achieved means, E_B X-E_A X = integral X''(z) W(z) dz, with
//! W=E_B[(i-z)+]-E_A[(i-z)+]. The signed areas give *attained*, sharp extrema
//! for the stated C^(1,1) class (piecewise constant X'' suffices). All between
//! values and all additive offsets are attainable. Unequal means leave an unknown
//! affine slope; this API abstains. Scoring intersects the held raw voltages
//! without fitting them, using one r,k, one X and, where selected, the same
//! independently corrected metal SHORT model. No sampled waveform, new device,
//! transferability, noise coverage, intrinsic mechanism or current IQ is inferred.

use crate::iv_forest_rational::Rat;
use crate::iv_square_joint_exact_triplet::cf;
use crate::iv_square_lead_coupon::{clip_closed, fit_lead_coupon, LeadCoupon, LeadCouponKind, LeadCouponStatus};
use std::collections::{BTreeMap, BTreeSet};
use std::cmp::Ordering;

type Point = [Rat; 2];
/// Enclosing directed binary64 neighbors; None denotes display overflow only.
pub type ApertureBracket = [Option<f64>; 2];
/// Exact signed simple continued fraction, as in other native metrology modules.
pub type ApertureExact = (bool, Vec<String>);

#[derive(Clone, Copy, Debug)]
pub struct ApertureAtom {
    /// Achieved *per-cell* signed current in amperes.
    pub current_a: f64,
    /// Positive acquisition/integration ticks, not an uncertainty weight.
    pub ticks: u32,
}
#[derive(Clone, Debug)]
pub struct ApertureDesign {
    pub training_side: f64,
    pub held_side: f64,
    pub copies: u32,
    pub a: Vec<ApertureAtom>,
    pub b: Vec<ApertureAtom>,
    /// Independent, qualified closed domain for H at actual total current (A).
    pub fixture_current_window_a: [f64; 2],
    /// Independent bounds for X'' on the full interval spanned by A and B, V/A^2.
    pub curvature_v_per_a2: [f64; 2],
    /// Pre-registered raw blocks: forward, reverse and independent same-route SHORT.
    pub block_ids: [String; 3],
}
#[derive(Clone, Copy, Debug)]
pub struct ApertureQualification {
    pub measured_current_and_aperture_weights: bool,
    pub instantaneous_equal_sharing_and_swapped_laws: bool,
    pub shared_local_memoryless_cell_and_curvature: bool,
    pub common_fixture_sense_plane_and_window: bool,
    pub training_calibration_is_independent: bool,
    pub independent_corrected_short: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ApertureStatus {
    Issued,
    Unqualified,
    OutsideFixtureWindow,
    UnequalMeans,
    TrainingIncompatible,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ApertureInterval { ends: [Rat; 2] }
impl ApertureInterval {
    pub fn brackets(&self) -> [ApertureBracket; 2] { self.ends.clone().map(|x| x.bracket()) }
    pub fn exact(&self) -> [ApertureExact; 2] { self.ends.clone().map(|x| cf(&x)) }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ApertureBlock { Forward, Reverse, Short }
#[derive(Clone, Debug)]
pub struct ApertureRawPair {
    /// Must match the ID of this slot frozen in ApertureDesign.
    pub id: String,
    /// Raw singleton and array V (for SHORT, two corrected metal voltages).
    pub volts: [[f64; 2]; 2],
}
#[derive(Clone, Debug)]
pub struct ApertureJointWitness {
    /// r, k, E_A[X], E_B[X]-E_A[X]. Not four independently estimated quantities.
    values: [Rat; 4],
}
impl ApertureJointWitness {
    pub fn brackets(&self)->[ApertureBracket;4] { self.values.clone().map(|x|x.bracket()) }
    pub fn exact(&self)->[ApertureExact;4] { self.values.clone().map(|x|cf(&x)) }
}
#[derive(Clone, Debug)]
pub enum ApertureScore {
    Hold,
    NoCommonRealization,
    Feasible(ApertureJointWitness),
}
#[derive(Clone, Debug)]
struct Law { mass:BTreeMap<Rat,Rat>, m:[Rat;3] }
#[derive(Clone, Debug)]
struct Frozen {
    p:Vec<Point>,
    moments:[[Rat;3];2],
    areas:[Rat;2], // positive integral, negative (signed) integral
    g:[Rat;2],
    // coefficient vectors multiplying [r,k], not using r,k already evaluated
    h:[Point;4], // A1, Bm, B1, Am in acquisition order
}
#[derive(Clone, Debug)]
pub struct ApertureForecast { pub status:ApertureStatus, ids:[String;3], frozen:Option<Frozen> }

fn zero()->Rat { Rat::from_i64(0) }
fn div2(a:&Rat)->Rat { a.div(&Rat::from_i64(2)) }
fn valid_band(x:[f64;2])->bool { x[0].is_finite() && x[1].is_finite() && x[0]<=x[1] }
fn sub(a:&Point,b:&Point)->Point { [a[0].sub(&b[0]),a[1].sub(&b[1])] }
fn dot(a:&Point,b:&Point)->Rat { a[0].mul(&b[0]).add(&a[1].mul(&b[1])) }
fn neg(a:&Rat)->Rat { zero().sub(a) }
fn npoint(a:&Point)->Point { [neg(&a[0]),neg(&a[1])] }
fn law(atoms:&[ApertureAtom])->Result<Law,String> {
    if atoms.is_empty() || atoms.len()>128 { return Err("each measured aperture needs 1..128 current/tick atoms".into()); }
    let mut counts=BTreeMap::<Rat,i64>::new();
    let mut total=0i64;
    for x in atoms {
        if !x.current_a.is_finite() || x.ticks==0 { return Err("finite achieved currents and positive aperture ticks required".into()); }
        *counts.entry(Rat::from_f64(x.current_a)).or_default() += i64::from(x.ticks);
        total+=i64::from(x.ticks);
    }
    let mut m:[Rat;3]=std::array::from_fn(|_|zero());
    let total=Rat::from_i64(total);
    let mass=counts.into_iter().map(|(i,n)|{
        let w=Rat::from_i64(n).div(&total);
        let mut term=w.clone();
        for moment in &mut m { term=term.mul(&i); *moment=moment.add(&term); }
        (i,w)
    }).collect();
    Ok(Law{mass,m})
}
fn signed_kernel_areas(a:&Law,b:&Law)->[Rat;2] {
    // Equal total mass, equal means: W(leftmost)=0, right-hand derivative
    // increases by each signed atom as z advances. Never assume a whole span
    // has one sign from the sign of its trapezoidal area.
    let mut delta=b.mass.clone();
    for (x,w) in &a.mass { let q=delta.entry(x.clone()).or_insert_with(zero); *q=q.sub(w); }
    let mut area=[zero(),zero()]; let mut points=delta.into_iter();
    let (mut prev,mut slope)=points.next().expect("nonempty laws");
    let mut v=zero();
    for (x,jump) in points {
        let width=x.sub(&prev);
        let next=v.add(&width.mul(&slope));
        if v.sign()!=Ordering::Less && next.sign()!=Ordering::Less {
            area[0]=area[0].add(&div2(&width.mul(&v.add(&next))));
        } else if v.sign()!=Ordering::Greater && next.sign()!=Ordering::Greater {
            area[1]=area[1].add(&div2(&width.mul(&v.add(&next))));
        } else {
            let (p,n)=if v>next {(&v,&next)} else {(&next,&v)};
            let denom=p.sub(n).mul(&Rat::from_i64(2));
            area[0]=area[0].add(&width.mul(p).mul(p).div(&denom));
            area[1]=area[1].sub(&width.mul(n).mul(n).div(&denom));
        }
        prev=x; v=next; slope=slope.add(&jump);
    }
    debug_assert_eq!(v,zero()); debug_assert_eq!(slope,zero());
    area
}
fn coeff(d:&Law,m:&Rat)->Point { [m.mul(&d.m[0]),m.mul(m).mul(m).mul(&d.m[2])] }

/// Issue before *any* held voltage is read. Nonempty calibration rows must be
/// separately qualified, steady single-current controls from the training size;
/// neither a second-size row nor a held/metal standard is permitted here.
/// Empty controls retain explicitly independently qualified hard priors.
pub fn issue_aperture_forecast(d:&ApertureDesign,q:ApertureQualification,r_ohm:[f64;2],k_v_per_a3:[f64;2],controls:&[LeadCoupon])
    ->Result<ApertureForecast,String> {
    if !d.training_side.is_finite()||!d.held_side.is_finite()||d.held_side<=0.||d.training_side<=0.||
        d.training_side==d.held_side || d.copies<2 || !valid_band(d.fixture_current_window_a) || !valid_band(d.curvature_v_per_a2) {
        return Err("distinct positive training/held sizes, >=2 matched cells and closed finite current/curvature windows required".into());
    }
    let mut used=BTreeSet::new();
    for id in &d.block_ids {
        if id.trim().is_empty()||id.len()>128||!used.insert(id.as_str()) {return Err("distinct nonempty preregistered block IDs required".into());}
    }
    for c in controls {
        if !matches!(c.kind,LeadCouponKind::Parallel{side,..} if side==d.training_side)
            || used.contains(c.id.as_str()) || c.current_a[0]!=c.current_a[1] {
            return Err("only disjoint, steady achieved-point parallel controls at the training size may be fitted".into());
        }
    }
    let a=law(&d.a)?; let b=law(&d.b)?;
    let qualified=q.measured_current_and_aperture_weights && q.instantaneous_equal_sharing_and_swapped_laws &&
        q.shared_local_memoryless_cell_and_curvature && q.common_fixture_sense_plane_and_window &&
        q.training_calibration_is_independent && q.independent_corrected_short;
    let bound=d.fixture_current_window_a.map(Rat::from_f64);
    let one=Rat::from_i64(1); let m=Rat::from_i64(i64::from(d.copies));
    let in_window=|x:&Rat,n:&Rat| { let i=x.mul(n); bound[0]<=i && i<=bound[1] };
    let in_range=a.mass.keys().chain(b.mass.keys()).all(|x|in_window(x,&one)&&in_window(x,&m)) &&
        controls.iter().all(|c| match c.kind {
            LeadCouponKind::Parallel{copies,..} if c.current_a[0].is_finite()=>{let i=Rat::from_f64(c.current_a[0]);in_window(&i,&one)&&in_window(&i,&Rat::from_i64(i64::from(copies)))}, _=>false });
    let fit=fit_lead_coupon(r_ohm,k_v_per_a3,controls,qualified&&in_range)?;
    let mut out=ApertureForecast{status:ApertureStatus::Unqualified,ids:d.block_ids.clone(),frozen:None};
    if !qualified || controls.iter().any(|c|!c.qualified) { return Ok(out); }
    if !in_range {out.status=ApertureStatus::OutsideFixtureWindow;return Ok(out);}
    if fit.status!=LeadCouponStatus::Feasible {out.status=ApertureStatus::TrainingIncompatible;return Ok(out);}
    if a.m[0]!=b.m[0] {out.status=ApertureStatus::UnequalMeans;return Ok(out);}
    let areas=signed_kernel_areas(&a,&b);
    let c=d.curvature_v_per_a2.map(Rat::from_f64);
    let g=[c[0].mul(&areas[0]).add(&c[1].mul(&areas[1])),c[1].mul(&areas[0]).add(&c[0].mul(&areas[1]))];
    let h=[coeff(&a,&one),coeff(&b,&m),coeff(&b,&one),coeff(&a,&m)];
    out.frozen=Some(Frozen{p:fit.exact_vertices().to_vec(),moments:[a.m,b.m],areas,g,h});
    out.status=ApertureStatus::Issued;Ok(out)
}
impl ApertureForecast {
    /// Report each law's first, second and third raw moments, preserving odd signs.
    pub fn moments(&self)->Option<[[ApertureExact;3];2]> { let f=self.frozen.as_ref()?;Some(f.moments.clone().map(|m|m.map(|x|cf(&x)))) }
    /// [integral positive W, integral negative (signed) W].
    pub fn signed_areas(&self)->Option<[ApertureExact;2]> { Some(self.frozen.as_ref()?.areas.clone().map(|x|cf(&x))) }
    pub fn intrinsic_gap(&self)->Option<ApertureInterval> { Some(ApertureInterval{ends:self.frozen.as_ref()?.g.clone()}) }
    /// Marginal voltage contrast, *not* evidence of shared feasibility.
    pub fn contrast(&self,block:ApertureBlock)->Option<ApertureInterval> {
        let f=self.frozen.as_ref()?;
        let h=if block==ApertureBlock::Reverse {sub(&f.h[3],&f.h[2])}else{sub(&f.h[1],&f.h[0])};
        let lo=f.p.iter().map(|v|dot(&h,v)).min()?; let hi=f.p.iter().map(|v|dot(&h,v)).max()?;
        let ends=match block { ApertureBlock::Forward=>[lo.add(&f.g[0]),hi.add(&f.g[1])],
            ApertureBlock::Reverse=>[lo.sub(&f.g[1]),hi.sub(&f.g[0])],ApertureBlock::Short=>[lo,hi] };
        Some(ApertureInterval{ends})
    }
    /// Sharp *conditional* array-V forecast after revealing just the registered
    /// singleton-V band. For a device the free offset decouples that one
    /// observation from the contrast; for a SHORT we first restrict r,k to
    /// the singleton band. None denotes HOLD or an inconsistent SHORT prefix,
    /// not a bound on an unmeasured array current.
    pub fn array_given_singleton(&self,block:ApertureBlock,singleton_v:[f64;2])->Result<Option<ApertureInterval>,String>{
        if !valid_band(singleton_v){return Err("finite ordered singleton voltage band required".into());}
        let Some(f)=self.frozen.as_ref() else{return Ok(None)};
        let b=singleton_v.map(Rat::from_f64);
        if block==ApertureBlock::Short {
            let h=&f.h[0];let n=npoint(h);
            let mut p=clip_closed(&f.p,&h[0],&h[1],&b[1]);
            p=clip_closed(&p,&n[0],&n[1],&neg(&b[0]));
            if p.is_empty(){return Ok(None);}
            let y=&f.h[1];
            return Ok(Some(ApertureInterval{ends:[p.iter().map(|v|dot(y,v)).min().unwrap(),p.iter().map(|v|dot(y,v)).max().unwrap()]}));
        }
        let c=self.contrast(block).expect("issued forecast");
        Ok(Some(ApertureInterval{ends:[b[0].add(&c.ends[0]),b[1].add(&c.ends[1])]}))
    }
    /// Score 1..3 pre-registered blocks (forward/reverse/SHORT); each pair has
    /// two *raw* closed bands. A Feasible witness belongs to the intersection,
    /// not a refit or validation of the cell/fixture assumptions.
    pub fn score(&self,forward:Option<&ApertureRawPair>,reverse:Option<&ApertureRawPair>,short:Option<&ApertureRawPair>)->Result<ApertureScore,String>{
        let raw=[forward,reverse,short];
        if raw.iter().all(|x|x.is_none()) {return Err("at least one registered block required".into());}
        for (j,x) in raw.iter().enumerate() {
            if let Some(x)=x { if self.ids[j]!=x.id || x.volts.iter().any(|b|!valid_band(*b)) {return Err("registered slot ID and closed finite raw voltage bands required".into());} }
        }
        let Some(f)=self.frozen.as_ref() else{return Ok(ApertureScore::Hold)};
        let mut poly=f.p.clone();
        // Device rows become [L-h,U-h] for E_A X or E_B X. For each lower
        // in group i and upper in group j, require lower_i-upper_j <=
        // upper bound on U_i-U_j, with U_B-U_A in the shared [g_lo,g_hi].
        let mut rows:Vec<(usize,Point,[Rat;2])>=Vec::new();
        if let Some(x)=forward {rows.push((0,f.h[0].clone(),x.volts[0].map(Rat::from_f64)));rows.push((1,f.h[1].clone(),x.volts[1].map(Rat::from_f64)));}
        if let Some(x)=reverse {rows.push((1,f.h[2].clone(),x.volts[0].map(Rat::from_f64)));rows.push((0,f.h[3].clone(),x.volts[1].map(Rat::from_f64)));}
        for (i,h,b) in &rows {for (j,t,c) in &rows {
            let allowance=match (*i,*j){(1,0)=>f.g[1].clone(),(0,1)=>neg(&f.g[0]),_=>zero()};
            let n=sub(t,h);
            poly=clip_closed(&poly,&n[0],&n[1],&allowance.add(&c[1]).sub(&b[0]));
        }}
        if let Some(x)=short {
            for (h,b) in f.h.iter().take(2).zip(x.volts) {
                let v=b.map(Rat::from_f64); let n=npoint(h); poly=clip_closed(&poly,&h[0],&h[1],&v[1]);
                poly=clip_closed(&poly,&n[0],&n[1],&neg(&v[0]));
            }
        }
        let Some(p)=poly.first() else{return Ok(ApertureScore::NoCommonRealization)};
        let mut u:[Option<[Rat;2]>;2]=[None,None];
        for (i,h,b) in rows {
            let v=dot(&h,p);let lo=b[0].sub(&v);let hi=b[1].sub(&v);
            u[i]=Some(match u[i].take(){None=>[lo,hi],Some([l,r])=>[l.max(lo),r.min(hi)]});
        }
        let (u0,g)=match u {
            [Some(a),Some(b)]=>{let g=f.g[0].clone().max(b[0].sub(&a[1]));let v=a[0].clone().max(b[0].sub(&g));(v,g)},
            [None,None]=>(zero(),f.g[0].clone()),_=>unreachable!("each device block supplies one row per law")
        };
        Ok(ApertureScore::Feasible(ApertureJointWitness{values:[p[0].clone(),p[1].clone(),u0,g]}))
    }
}

#[cfg(test)]
mod tests{
    use super::*;
    fn rr(i:i64,n:i64)->Rat{Rat::from_i64(i).div(&Rat::from_i64(n))}
    fn atoms(data:&[(f64,u32)])->Vec<ApertureAtom>{data.iter().map(|&(i,t)|ApertureAtom{current_a:i,ticks:t}).collect()}
    fn des()->ApertureDesign{ApertureDesign{training_side:25.,held_side:50.,copies:2,a:atoms(&[(2.,1),(4.,1)]),
        b:atoms(&[(1.,1),(3.,6),(5.,1)]),fixture_current_window_a:[0.,10.],curvature_v_per_a2:[0.,1.],
        block_ids:["f","r","s"].map(str::to_string)}}
    fn qual()->ApertureQualification{ApertureQualification{measured_current_and_aperture_weights:true,
        instantaneous_equal_sharing_and_swapped_laws:true,shared_local_memoryless_cell_and_curvature:true,
        common_fixture_sense_plane_and_window:true,training_calibration_is_independent:true,independent_corrected_short:true}}
    fn prior(d:&ApertureDesign)->ApertureForecast{issue_aperture_forecast(d,qual(),[6.,8.],[0.0625,0.125],&[]).unwrap()}
    fn pair(id:&str,v:f64,w:f64,e:f64)->ApertureRawPair{ApertureRawPair{id:id.to_string(),volts:[[v-e,v+e],[w-e,w+e]]}}
    fn ok(s:ApertureScore)->bool{matches!(s,ApertureScore::Feasible(_))}
    #[test]
    fn three_moments_do_not_cancel_all_cell_laws_or_match_the_cubed_mean(){
        let f=prior(&des());let z=f.frozen.as_ref().unwrap();
        for m in &z.moments {assert_eq!(m,&[rr(3,1),rr(10,1),rr(36,1)]);}
        assert_eq!(z.areas,[rr(1,6),rr(-1,6)]);
        assert_eq!(z.g,[rr(-1,6),rr(1,6)]);
        assert_eq!(sub(&z.h[1],&z.h[0]),[rr(3,1),rr(252,1)]);
        assert_ne!(sub(&z.h[1],&z.h[0])[1],rr(189,1));
        // Maximum is attained by X''=1 where W>0 and 0 elsewhere;
        // W changes sign at 7/3 and 11/3, with W>0 on both outer pieces.
        // Primitive for a one-sided constant-curvature step at t: (i-t)_+^2/2.
        let xx=|i:&Rat| {
            let cut=|t:Rat|{let q=i.sub(&t).max(zero()); div2(&q.mul(&q))};
            cut(rr(1,1)).sub(&cut(rr(7,3))).add(&cut(rr(11,3)))
        };
        let e=|l:Law|l.mass.iter().fold(zero(),|s,(i,p)|s.add(&p.mul(&xx(i))));
        let d=des();assert_eq!(e(law(&d.b).unwrap()).sub(&e(law(&d.a).unwrap())),rr(1,6));
    }
    #[test]
    fn all_pairs_can_pass_while_one_physical_triplet_fails_at_a_sharp_tolerance(){
        let mut d=des();d.curvature_v_per_a2=[0.,7.];let fc=prior(&d);
        for (eps,all_ok) in [(0.,false),(7./32.-1./1024.,false),(7./32.,true),(0.25,true)]{
            let f=pair("f",140.,1463./8.,eps);let r=pair("r",140.,1463./8.,eps);let s=pair("s",24.,66.,eps);
            for mask in 1..8 {let obs=fc.score((mask&1!=0).then_some(&f),(mask&2!=0).then_some(&r),(mask&4!=0).then_some(&s)).unwrap();
                assert_eq!(ok(obs),mask!=7||all_ok,"mask={mask}; half-width={eps}");}
            if eps==7./32. {
                let ApertureScore::Feasible(v)=fc.score(Some(&f),Some(&r),Some(&s)).unwrap() else {panic!()};
                let [rp,k,u,g]=v.values; let z=fc.frozen.as_ref().unwrap(); let p=[rp,k];
                let hs=z.h.clone().map(|n|dot(&n,&p));let pred=[u.add(&hs[0]),u.add(&g).add(&hs[1]),u.add(&g).add(&hs[2]),u.add(&hs[3]),hs[0].clone(),hs[1].clone()];
                for (x,b) in pred.iter().zip([&f,&r,&s].into_iter().flat_map(|x|x.volts)){let [lo,hi]=b.map(Rat::from_f64);assert!(x>=&lo&&x<=&hi);}
                assert!(g>=z.g[0]&&g<=z.g[1]);
            }
        }
    }
    #[test]
    fn score_respects_raw_offsets_not_just_independent_contrasts(){
        let mut d=des(); d.b=d.a.clone();let f=issue_aperture_forecast(&d,qual(),[0.,0.],[0.,0.],&[]).unwrap();
        let a=pair("f",10.,10.,0.);let b=pair("r",20.,20.,0.);let s=pair("s",0.,0.,0.);
        assert!(ok(f.score(Some(&a),None,Some(&s)).unwrap()));assert!(ok(f.score(None,Some(&b),Some(&s)).unwrap()));
        assert!(!ok(f.score(Some(&a),Some(&b),None).unwrap()));
        assert_eq!(f.contrast(ApertureBlock::Forward).unwrap().ends,[zero(),zero()]);
        assert_eq!(f.intrinsic_gap().unwrap().ends,[zero(),zero()]);
    }
    #[test]
    fn signed_current_unequal_second_moments_negative_curvature_and_irregular_weights(){
        let mut d=des(); d.a=atoms(&[(-2.,5)]);
        d.b=atoms(&[(-1.,11),(-3.,10),(-3.,1)]); d.fixture_current_window_a=[-6.,0.];d.curvature_v_per_a2=[-2.,-1.];
        let f=issue_aperture_forecast(&d,qual(),[1.,1.],[1.,1.],&[]).unwrap();let z=f.frozen.as_ref().unwrap();
        assert_eq!(z.moments,[[rr(-2,1),rr(4,1),rr(-8,1)],[rr(-2,1),rr(5,1),rr(-14,1)]]);
        assert_eq!(z.areas,[rr(1,2),zero()]);assert_eq!(z.g,[rr(-1,1),rr(-1,2)]);
        assert_eq!(f.contrast(ApertureBlock::Forward).unwrap().ends,[rr(-107,1),rr(-213,2)]);
        let proj=f.array_given_singleton(ApertureBlock::Reverse,[100.,101.]).unwrap().unwrap();
        assert_eq!(proj.ends,[rr(97,2),rr(50,1)]);
        // Corrected SHORT is pure fixture. Given H(-2)=-10, H(mB)=-116.
        assert_eq!(f.array_given_singleton(ApertureBlock::Short,[-10.,-10.]).unwrap().unwrap().ends,[rr(-116,1),rr(-116,1)]);
        assert!(f.array_given_singleton(ApertureBlock::Short,[-9.,-9.]).unwrap().is_none());
    }
    #[test]
    fn training_only_freeze_can_be_degenerate_and_hold_unsupported_designs(){
        let mut d=des(); let mut c=LeadCoupon{id:"primary".into(),kind:LeadCouponKind::Parallel{copies:2,side:25.},
            current_a:[1.,1.],voltage_v:[1.,1.],qualified:true};
        let f=issue_aperture_forecast(&d,qual(),[0.,1.],[0.,1.],&[c.clone()]).unwrap();
        assert_eq!(f.frozen.as_ref().unwrap().p.len(),2); // exact segment r+7k=1
        let s=pair("s",3.,6.,0.);assert!(ok(f.score(None,None,Some(&s)).unwrap()));
        let before=f.contrast(ApertureBlock::Forward);let bad=pair("s",3.,7.,0.);assert!(!ok(f.score(None,None,Some(&bad)).unwrap()));assert_eq!(before,f.contrast(ApertureBlock::Forward));
        c.voltage_v=[9.,9.];assert_eq!(issue_aperture_forecast(&d,qual(),[0.,1.],[0.,1.],&[c.clone()]).unwrap().status,ApertureStatus::TrainingIncompatible);
        c.kind=LeadCouponKind::MetalShort;assert!(issue_aperture_forecast(&d,qual(),[0.,1.],[0.,1.],&[c.clone()]).is_err());
        c.kind=LeadCouponKind::Parallel{copies:2,side:50.};assert!(issue_aperture_forecast(&d,qual(),[0.,1.],[0.,1.],&[c.clone()]).is_err());
        c.kind=LeadCouponKind::Parallel{copies:2,side:25.};c.current_a=[0.,1.];assert!(issue_aperture_forecast(&d,qual(),[0.,1.],[0.,1.],&[c.clone()]).is_err());
        c.current_a=[1.,1.];c.id="s".into();assert!(issue_aperture_forecast(&d,qual(),[0.,1.],[0.,1.],&[c]).is_err());
        d.fixture_current_window_a=[0.,9.];assert_eq!(prior(&d).status,ApertureStatus::OutsideFixtureWindow);
        d.fixture_current_window_a=[0.,10.];d.a[0].current_a=f64::from_bits(2f64.to_bits()+1);
        let h=prior(&d);assert_eq!(h.status,ApertureStatus::UnequalMeans);assert!(matches!(h.score(None,None,Some(&s)).unwrap(),ApertureScore::Hold));
        let mut q=qual();q.instantaneous_equal_sharing_and_swapped_laws=false;
        assert_eq!(issue_aperture_forecast(&des(),q,[0.,1.],[0.,1.],&[]).unwrap().status,ApertureStatus::Unqualified);
    }
    #[test]
    fn closed_bands_and_id_contracts_reject_malformed_input(){
        let fc=prior(&des());let mut b=pair("s",0.,0.,0.);
        assert!(fc.score(None,None,None).is_err());assert!(fc.score(Some(&b),None,None).is_err());
        b.volts[0]=[1.,0.];assert!(fc.score(None,None,Some(&b)).is_err());
        let mut d=des();d.b[0].ticks=0;assert!(issue_aperture_forecast(&d,qual(),[0.,1.],[0.,1.],&[]).is_err());
        d=des();d.held_side=d.training_side;assert!(issue_aperture_forecast(&d,qual(),[0.,1.],[0.,1.],&[]).is_err());
        d=des();d.a[0].current_a=f64::NAN;assert!(issue_aperture_forecast(&d,qual(),[0.,1.],[0.,1.],&[]).is_err());
    }
}
