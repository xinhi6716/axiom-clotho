//! Identify a common cubic fixture from matched parallel-cell and on-plane SHORT controls.
//!
//! A matched single cell at signed current x and m otherwise identical, equally
//! sharing cells at total current m*x have the same cell voltage, conditional on
//! common active state, cell law, negligible thermal coupling and the declared
//! shared voltage plane. Array minus single then measures
//! (m-1)*r*x + (m^3-1)*k*x^3. A corrected on-plane metal SHORT measures
//! r*x+k*x^3. A nonempty intersection does not establish these prerequisites
//! or identify *which* physical mechanism invalidated an empty one.
//!
//! A voltage band and an achieved-current band form a **joint Cartesian**
//! hard set for each control. Current can vary independently across controls.
//! For nonnegative r,k the drop is continuous and nondecreasing in x, even
//! across zero. Intersecting only its endpoint inequalities therefore projects
//! each uncertain current exactly. Correlated calibration errors, cell mismatch,
//! off-plane SHORTs and current-dependent sharing cannot be certified this way.

use crate::iv_forest_rational::Rat;
use std::cmp::Ordering;
use std::collections::BTreeSet;

#[derive(Clone, Debug)]
pub enum LeadCouponKind {
    /// Same printed side, same cell branch and independently qualified sharing.
    Parallel { copies: u32, side: f64 },
    /// Same-batch, same-sense-plane lead drop; any known metal drop removed.
    MetalShort,
}

#[derive(Clone, Debug)]
pub struct LeadCoupon {
    pub id: String,
    pub kind: LeadCouponKind,
    /// Parallel: achieved current in *one* cell. SHORT: achieved total current.
    pub current_a: [f64; 2],
    /// Parallel: V_array(m*x) - V_single(x). SHORT: corrected terminal drop.
    pub voltage_v: [f64; 2],
    pub qualified: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeadCouponStatus { Unqualified, Incompatible, Feasible }

/// Directed binary64 neighbors of each exact lower and upper endpoint.
/// A null on one side denotes outward display overflow, not an infinite truth.
#[derive(Clone, Debug, PartialEq)]
pub struct LeadCouponBand {
    pub lower: [Option<f64>; 2],
    pub upper: [Option<f64>; 2],
}

type Point = [Rat; 2];

#[derive(Clone, Debug)]
pub struct LeadCouponFit {
    pub status: LeadCouponStatus,
    /// Inclusion-minimal (not necessarily minimum-cardinality) source IDs;
    /// the declared hard parameter priors are always part of the certificate.
    pub contradiction_ids: Vec<String>,
    verts: Vec<Point>,
}

fn z() -> Rat { Rat::from_i64(0) }
fn one() -> Rat { Rat::from_i64(1) }
fn valid(b: [f64; 2]) -> bool { b[0].is_finite() && b[1].is_finite() && b[0] <= b[1] }
fn cube(x: &Rat) -> Rat { x.mul(x).mul(x) }
fn lin(p: &Point, a: &Rat, b: &Rat) -> Rat { p[0].mul(a).add(&p[1].mul(b)) }
fn determinant(o:&Point,p:&Point,q:&Point)->Rat {
    p[0].sub(&o[0]).mul(&q[1].sub(&o[1])).sub(&p[1].sub(&o[1]).mul(&q[0].sub(&o[0])))
}
// Remove coincident and redundant collinear points after degenerate cuts.
// Polygon vertices are CCW, starting at the lexicographic minimum.
pub(crate) fn hull(mut pts: Vec<Point>)->Vec<Point>{
    pts.sort(); pts.dedup();
    if pts.len() < 3 { return pts; }
    fn extend(h:&mut Vec<Point>,x:&Point){
        while h.len()>1 && determinant(&h[h.len()-2],&h[h.len()-1],x).sign()!=Ordering::Greater {
            h.pop();
        }
        h.push(x.clone());
    }
    let mut a=Vec::new(); let mut b=Vec::new();
    for p in &pts { extend(&mut a,p); }
    for p in pts.iter().rev() { extend(&mut b,p); }
    a.pop(); b.pop(); a.extend(b); a
}

/// Intersect an exact convex polygon/segment/point with a closed half-plane.
/// The caller supplies the boundary in cyclic order (either orientation).
pub(crate) fn clip_closed(vertices:&[Point], a:&Rat,b:&Rat,c:&Rat)->Vec<Point>{
    if vertices.is_empty() { return Vec::new(); }
    let d:Vec<_>=vertices.iter().map(|p|lin(p,a,b).sub(c)).collect();
    if d.iter().all(|v|v.sign()!=Ordering::Greater){return vertices.to_vec();}
    if d.iter().all(|v|v.sign()==Ordering::Greater){return Vec::new();}
    let mut out=Vec::new();
    for i in 0..vertices.len(){
        let j=(i+1)%vertices.len();
        if d[i].sign()!=Ordering::Greater {out.push(vertices[i].clone());}
        if (d[i].sign()==Ordering::Less && d[j].sign()==Ordering::Greater) ||
            (d[j].sign()==Ordering::Less && d[i].sign()==Ordering::Greater) {
            let t=d[i].div(&d[i].sub(&d[j]));
            out.push(std::array::from_fn(|k|vertices[i][k].add(&t.mul(&vertices[j][k].sub(&vertices[i][k])))));
        }
    }
    hull(out)
}

#[derive(Clone)]
struct Strip {
    // a*r+b*k<=c for each bounding half-plane.
    lines:[[Rat;3];2],
}
fn strip(curr:[f64;2],volt:[f64;2],a:&Rat,b:&Rat)->Strip{
    let [l,u]=curr.map(Rat::from_f64); let [v,w]=volt.map(Rat::from_f64);
    Strip{lines:[[a.mul(&l),b.mul(&cube(&l)),w],
        [z().sub(&a.mul(&u)),z().sub(&b.mul(&cube(&u))),z().sub(&v)]]}
}
fn apply(vertices:Vec<Point>,s:&Strip)->Vec<Point>{
    let [[a,b,c],[f,g,h]]=&s.lines;
    clip_closed(&clip_closed(&vertices,a,b,c),f,g,h)
}
fn subset(prior:&[Point],strips:&[Strip],ids:&[usize])->Vec<Point>{
    let mut p=prior.to_vec();
    for &i in ids {p=apply(p,&strips[i]);if p.is_empty(){break;}}
    p
}

/// Fit a closed convex polygon under bounded, nonnegative series/cubic priors.
/// Nonnegative here is a declared model restriction, not inferred passivity.
/// A zero-width prior is legal. No controls returns the unchanged prior.
/// Unqualified controls are not discarded, and do not produce contradictions.
pub fn fit_lead_coupon(r_ohm:[f64;2],k_v_per_a3:[f64;2],controls:&[LeadCoupon],qualified:bool)
    ->Result<LeadCouponFit,String>{
    if !valid(r_ohm)||!valid(k_v_per_a3)||r_ohm[0]<0.||k_v_per_a3[0]<0.{
        return Err("finite ordered nonnegative lead priors required".into());
    }
    if controls.len()>64 { return Err("at most 64 independently registered lead controls".into()); }
    let mut used=BTreeSet::new();
    for e in controls{
        if e.id.trim().is_empty()||e.id.len()>128||!used.insert(e.id.as_str())||
            !valid(e.current_a)||!valid(e.voltage_v) {
            return Err("unique nonempty control ID and finite ordered achieved-current/drop bands required".into());
        }
        if let LeadCouponKind::Parallel{copies,side}=e.kind{
            if copies<2||!side.is_finite()||side<=0.{return Err("parallel control needs >=2 cells and positive finite common printed side".into());}
        }
    }
    let mut out=LeadCouponFit{status:LeadCouponStatus::Unqualified,contradiction_ids:Vec::new(),verts:Vec::new()};
    if !qualified||controls.iter().any(|e|!e.qualified){return Ok(out);}
    let r=r_ohm.map(Rat::from_f64);let k=k_v_per_a3.map(Rat::from_f64);
    let prior=hull(vec![[r[0].clone(),k[0].clone()],[r[1].clone(),k[0].clone()],
        [r[1].clone(),k[1].clone()],[r[0].clone(),k[1].clone()]]);
    let mut verts=prior.clone(); let mut strips=Vec::new();
    for e in controls{
        let (a,b)=match e.kind {
            LeadCouponKind::Parallel{copies,..}=>{let m=Rat::from_i64(i64::from(copies));(m.sub(&one()),cube(&m).sub(&one()))}
            LeadCouponKind::MetalShort=>(one(),one()),
        };
        let s=strip(e.current_a,e.voltage_v,&a,&b);
        verts=apply(verts,&s);strips.push(s);
        if verts.is_empty(){
            let mut ids:Vec<_>=(0..strips.len()).collect();
            let mut j=0;
            while j<ids.len(){
                let mut trial=ids.clone();trial.remove(j);
                if subset(&prior,&strips,&trial).is_empty(){ids=trial;}else{j+=1;}
            }
            // Convex sets in dimension two: a minimal empty intersection
            // needs at most 3 controls, counting priors as fixed background.
            debug_assert!(ids.len()<=3);
            out.contradiction_ids=ids.iter().map(|i|controls[*i].id.clone()).collect();
            out.status=LeadCouponStatus::Incompatible;return Ok(out);
        }
    }
    out.status=LeadCouponStatus::Feasible;out.verts=verts;Ok(out)
}

impl LeadCouponFit{
    /// Attained polygon vertices, reported with independent outward displays
    /// for r and k; those little display rectangles are not feasible sets.
    pub fn vertices(&self)->Vec<[[Option<f64>;2];2]>{
        self.exact_vertices().iter().map(|p|[p[0].bracket(),p[1].bracket()]).collect()
    }
    pub(crate) fn exact_vertices(&self)->&[[Rat;2]]{&self.verts}
    /// Exact candidate point check; None means absent/invalidated model, not exclusion.
    pub fn contains(&self,r:f64,k:f64)->Result<Option<bool>,String>{
        if !r.is_finite()||!k.is_finite(){return Err("finite candidate lead coefficients required".into());}
        let p=[Rat::from_f64(r),Rat::from_f64(k)];
        Ok(match self.verts.len(){
            0=>None,1=>Some(self.verts[0]==p),2=>{
                let a=&self.verts[0];let b=&self.verts[1];
                Some(determinant(a,b,&p).sign()==Ordering::Equal&&a<=&p&&&p<=b)
            },n=>Some((0..n).all(|i|determinant(&self.verts[i],&self.verts[(i+1)%n],&p).sign()!=Ordering::Less))
        })
    }
    fn support(&self,current:[f64;2])->Result<Option<[Rat;2]>,String>{
        if !valid(current){return Err("finite ordered achieved-current query required".into());}
        if self.verts.is_empty(){return Ok(None);}
        let [l,u]=current.map(Rat::from_f64);let l3=cube(&l);let u3=cube(&u);
        let lo=self.verts.iter().map(|p|lin(p,&l,&l3)).min().expect("nonempty lead polygon");
        let hi=self.verts.iter().map(|p|lin(p,&u,&u3)).max().expect("nonempty lead polygon");
        Ok(Some([lo,hi]))
    }
    /// Sharp terminal lead-drop support for independent registered current on
    /// the same plane. The continuous image of polygon × interval is connected.
    pub fn drop_band(&self,current_a:[f64;2])->Result<Option<LeadCouponBand>,String>{
        Ok(self.support(current_a)?.map(|[l,u]|LeadCouponBand{lower:l.bracket(),upper:u.bracket()}))
    }
    /// Require the *same* (r,k) for every independently achieved read. Each
    /// row's current may range over its own hard interval; correlated read
    /// errors are not represented. Rejecting only independent marginal hits
    /// would not test this shared-path hypothesis.
    pub fn score_drops_joint(&self,reads:&[([f64;2],[f64;2])])->Result<Option<bool>,String>{
        if reads.is_empty()||reads.len()>128||reads.iter().any(|(i,v)|!valid(*i)||!valid(*v)){
            return Err("one to 128 finite ordered current/drop pairs required".into());
        }
        if self.verts.is_empty(){return Ok(None);}
        let mut p=self.verts.clone();
        for (i,v) in reads{
            p=apply(p,&strip(*i,*v,&one(),&one()));
            if p.is_empty(){return Ok(Some(false));}
        }
        Ok(Some(true))
    }

    pub fn score_drop(&self,current_a:[f64;2],voltage_v:[f64;2])->Result<Option<bool>,String>{
        if !valid(voltage_v){return Err("finite ordered observed lead-drop band required".into());}
        let [v,w]=voltage_v.map(Rat::from_f64);
        Ok(self.support(current_a)?.map(|[a,b]|a<=w&&v<=b))
    }
}

#[cfg(test)]
mod tests{
    use super::*;
    fn short(id:&str,x:[f64;2],v:[f64;2])->LeadCoupon{
        LeadCoupon{id:id.into(),kind:LeadCouponKind::MetalShort,current_a:x,voltage_v:v,qualified:true}
    }
    fn parallel(id:&str,m:u32,side:f64,x:[f64;2],v:[f64;2])->LeadCoupon{
        LeadCoupon{id:id.into(),kind:LeadCouponKind::Parallel{copies:m,side},current_a:x,voltage_v:v,qualified:true}
    }
    fn b(x:f64)->[Option<f64>;2]{[Some(x);2]}
    #[test]
    fn matched_arrays_cancel_an_arbitrary_common_per_cell_voltage(){
        let h=|i:f64|2.*i+0.25*i*i*i;
        let mut c=Vec::new();
        for (n,(side,x,m)) in [(2.0_f64,1.0_f64,2_u32),(4.,-2.,3),(8.,0.5,4)].iter().copied().enumerate(){
            // No shared per-side response is needed *between* these structures.
            let v=3. + side/2. + x*(side+1.) + x*x*x + side*x.abs();
            let vs=v+h(x);let vm=v+h(f64::from(m)*x);
            c.push(parallel(&format!("p{n}"),m,side,[x;2],[vm-vs;2]));
        }
        c.push(short("metal",[0.5;2],[h(0.5);2]));
        let f=fit_lead_coupon([0.,5.],[0.,2.],&c,true).unwrap();
        assert_eq!(f.status,LeadCouponStatus::Feasible);
        assert_eq!(f.vertices(),vec![[b(2.),b(0.25)]]);
        assert_eq!(f.contains(2.,0.25).unwrap(),Some(true));
        assert_eq!(f.contains(2.,0.).unwrap(),Some(false));
        let d=f.drop_band([-2.,1.]).unwrap().unwrap();
        assert_eq!(d.lower,b(-6.));assert_eq!(d.upper,b(2.25));
    }
    #[test]
    fn three_controls_may_be_jointly_impossible_while_all_pairs_overlap(){
        let c=[short("one",[1.;2],[2.;2]),short("two",[2.;2],[6.;2]),short("three",[3.;2],[12.;2])];
        let fit=|rows:&[LeadCoupon]|fit_lead_coupon([0.,4.],[0.,1.],rows,true).unwrap();
        assert_eq!(fit(&c).contradiction_ids,["one","two","three"]);
        for skip in 0..3{
            let rows:Vec<_>=c.iter().enumerate().filter(|(i,_)|*i!=skip).map(|(_,x)|x.clone()).collect();
            assert_eq!(fit(&rows).status,LeadCouponStatus::Feasible);
        }
        let f=fit(&[]);
        let delayed:Vec<_>=c.iter().map(|x|(x.current_a,x.voltage_v)).collect();
        assert!(delayed.iter().all(|(i,v)|f.score_drop(*i,*v).unwrap()==Some(true)));
        assert_eq!(f.score_drops_joint(&delayed).unwrap(),Some(false));
    }
    #[test]
    fn width_control_and_short_are_falsifiers_not_cause_labels(){
        let a=parallel("w2",2,2.,[1.;2],[5.,5.5]);
        let b=parallel("w8",2,8.,[1.;2],[6.,7.]);
        let f=fit_lead_coupon([0.,4.],[0.,2.],&[a.clone(),b.clone()],true).unwrap();
        assert_eq!(f.status,LeadCouponStatus::Incompatible);
        assert_eq!(f.contradiction_ids,["w2","w8"]);
        let mut b=b;b.qualified=false;
        let f=fit_lead_coupon([0.,4.],[0.,2.],&[a.clone(),b],true).unwrap();
        assert_eq!(f.status,LeadCouponStatus::Unqualified);
        assert!(f.contradiction_ids.is_empty());
        let identical=short("s",[1.;2],[0.;2]);
        let f=fit_lead_coupon([0.,4.],[0.,2.],&[a,identical],true).unwrap();
        assert_eq!(f.status,LeadCouponStatus::Incompatible);
        assert_eq!(f.contradiction_ids,["w2","s"]);
    }
    #[test]
    fn interval_current_projection_is_exact_across_zero_not_a_midpoint(){
        let c=[short("s",[-1.,2.],[1.,1.]),parallel("neg",3,4.,[-2.,-0.25],[-2.,-2.])];
        let f=fit_lead_coupon([0.,3.],[0.,2.],&c,true).unwrap();
        let h=|r:f64,k:f64,x:f64|r*x+k*x*x*x;
        for ir in 0..=24{for ik in 0..=16{
            let r=f64::from(ir)/8.;let k=f64::from(ik)/8.;
            let poly=|x:f64|h(r,k,3.*x)-h(r,k,x);
            let truth=h(r,k,-1.)<=1.&&h(r,k,2.)>=1.&&poly(-2.)<=-2.&&poly(-0.25)>=-2.;
            assert_eq!(f.contains(r,k).unwrap(),Some(truth));
        }}
        assert_eq!(f.contains(1.,0.).unwrap(),Some(true));
        assert_ne!(h(1.,0.,0.5),1.);
    }
    #[test]
    fn correct_exactly_thin_nonbinary_vertex_and_outward_subnormal(){
        let f=fit_lead_coupon([0.,1.],[0.,0.],&[short("third",[3.;2],[1.;2])],true).unwrap();
        let p=f.vertices();
        let lo=f64::from_bits(0x3fd5_5555_5555_5555);
        let hi=f64::from_bits(lo.to_bits()+1);
        assert_eq!(p,vec![[[Some(lo),Some(hi)],b(0.)]]);
        assert_eq!(f.contains(lo,0.).unwrap(),Some(false));
        assert_eq!(f.contains(hi,0.).unwrap(),Some(false));
        assert_eq!(f.score_drop([3.;2],[1.;2]).unwrap(),Some(true));
        let f=fit_lead_coupon([0.5;2],[0.;2],&[],true).unwrap();
        let tiny=f64::from_bits(1);
        let d=f.drop_band([tiny;2]).unwrap().unwrap();
        assert_eq!(d.lower,[Some(0.),Some(tiny)]);
        assert_eq!(d.upper,d.lower);
        assert_eq!(f.score_drop([tiny;2],[0.;2]).unwrap(),Some(false));
        assert_eq!(f.score_drop([tiny;2],[tiny;2]).unwrap(),Some(false));
        assert_eq!(f.score_drop([tiny;2],[0.,tiny]).unwrap(),Some(true));
    }
    #[test]
    fn zero_current_or_zero_width_prior_does_not_fabricate_a_fit(){
        let c=short("zero",[0.,0.],[0.,0.]);
        let f=fit_lead_coupon([2.,2.],[0.,1.],&[c.clone()],true).unwrap();
        assert_eq!(f.vertices(),vec![[b(2.),b(0.)],[b(2.),b(1.)]]);
        assert_eq!(f.contains(2.,0.5).unwrap(),Some(true));
        assert_eq!(f.contains(1.,0.5).unwrap(),Some(false));
        let mut a=c.clone();a.voltage_v=[0.25,0.5];
        let f=fit_lead_coupon([0.,2.],[0.,1.],&[a],true).unwrap();
        assert_eq!(f.contradiction_ids,["zero"]);assert!(f.vertices().is_empty());
        assert_eq!(f.drop_band([0.,1.]).unwrap(),None);
        let f=fit_lead_coupon([0.,1.],[0.,1.],&[c],false).unwrap();
        assert_eq!(f.status,LeadCouponStatus::Unqualified);
        assert!(f.score_drops_joint(&[]).is_err());
        assert_eq!(f.score_drops_joint(&[([1.,1.],[0.,1.])]).unwrap(),None);
    }
    #[test]
    fn invalid_or_duplicate_inputs_never_become_physical_contradictions(){
        let c=short("s",[0.;2],[0.;2]);
        for prior in [[-1.,1.],[2.,1.],[0.,f64::INFINITY]]{
            assert!(fit_lead_coupon(prior,[0.,1.],&[],true).is_err());
        }
        assert!(fit_lead_coupon([0.;2],[0.;2],&[c.clone(),c.clone()],true).is_err());
        let bad=parallel("bad",1,4.,[0.;2],[0.;2]);
        assert!(fit_lead_coupon([0.;2],[0.;2],&[bad],false).is_err());
        let mut bad=c.clone();bad.kind=LeadCouponKind::Parallel{copies:2,side:f64::NAN};
        assert!(fit_lead_coupon([0.;2],[0.;2],&[bad],true).is_err());
        let mut bad=c;bad.current_a=[0.,f64::NAN];
        assert!(fit_lead_coupon([0.;2],[0.;2],&[bad],true).is_err());
        let f=fit_lead_coupon([0.;2],[0.;2],&[],true).unwrap();
        assert!(f.contains(f64::NAN,0.).is_err());
        assert!(f.score_drop([0.;2],[2.,1.]).is_err());
        assert!(f.score_drops_joint(&[([2.,1.],[0.,1.])]).is_err());
    }
}
