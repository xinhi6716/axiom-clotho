//! Transport a four-read swapped-reference calibration to two *other* epochs.
//!
//! The two raw calibration offsets (a,b) form a closed octagon, not generally
//! the rectangle of their marginals, nor even the intersection of the two
//! marginal strips and one difference strip. In particular a+b may be known.
//! All four role values lie on one scalar Lipschitz trajectory on the same
//! independently qualified clock, with optional independently measured point
//! anchors. An equal timestamp denotes an equal offset, even across roles.
//!
//! For fixed target offsets (x,y), each calibration offset is constrained
//! to an interval by the two cross-epoch distances. Their product is a box.
//! This box must intersect the *same* raw calibration octagon. A separating
//! axis, if present, is normal to a side of the octagon or box: checking both
//! axes and both diagonals is sufficient, including for segments and points.
//! Expanding the box supports yields only linear inequalities in (x,y).
//! The resulting projection is exact; a delayed witness recovers both raw
//! offsets, all four original raw reads and one continuous attaining path.
//!
//! Common within-epoch offset, correct operators, raw independence and a
//! valid full-span drift rate are premises, not conclusions. A finite ADC
//! aperture is not a point at its reported start or mean time.

use crate::{
    iv_bridge_time_transfer::{issue_time_transfer, TimeAnchor},
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
    iv_square_lead_coupon::clip_closed,
    iv_swapped_reference::SwappedCalibration,
};
use std::collections::BTreeMap;

type Pair = [Rat;2];
const DIR: [[i64;2];4] = [[1,0],[0,1],[-1,1],[1,1]];
fn n(v:i64)->Rat { Rat::from_i64(v) }
fn f(v:f64)->Rat { Rat::from_f64(v) }
fn gauge(x:&Pair, d:[i64;2])->Rat {
    x[0].mul(&n(d[0])).add(&x[1].mul(&n(d[1])))
}
fn reach(t:&Rat,s:&Rat,rate:&Rat)->Rat {
    if t >= s { t.sub(s) } else { s.sub(t) }.mul(rate)
}
fn span(p:&[Pair],d:[i64;2])->Pair {
    let v=gauge(&p[0],d);
    p.iter().skip(1).fold([v.clone(),v],|[l,h],x|{
        let v=gauge(x,d); [l.min(v.clone()),h.max(v)]
    })
}
fn rect(x:&Pair,y:&Pair)->Vec<Pair> {
    if x[0]>x[1] || y[0]>y[1] {return vec![];}
    let mut p=vec![[x[0].clone(),y[0].clone()],[x[1].clone(),y[0].clone()],
        [x[1].clone(),y[1].clone()],[x[0].clone(),y[1].clone()]];
    p.dedup();
    if p.len()>1 && p.first()==p.last() {p.pop();}
    p
}
fn strip(p:&[Pair],d:[i64;2],b:&Pair)->Vec<Pair> {
    let p=clip_closed(p,&n(d[0]),&n(d[1]),&b[1]);
    clip_closed(&p,&n(-d[0]),&n(-d[1]),&n(0).sub(&b[0]))
}
fn widened(b:&Pair,r:&Rat)->Pair { [b[0].sub(r),b[1].add(r)] }
fn symmetric(r:&Rat)->Pair { [n(0).sub(r),r.clone()] }

#[derive(Clone,Debug)]
struct Frozen {
    raw:SwappedCalibration,
    source:Vec<Pair>,
    times:[Rat;4], // two raw calibration epochs, then the two target epochs
    radii:[[Rat;2];2],
    rate:Rat,
    anchors:Vec<TimeAnchor>,
    bounds:[Pair;4],
}

#[derive(Clone,Debug)]
pub struct JointRawTimeBridge {
    status:&'static str,
    polygon:Vec<Pair>,
    frozen:Option<Frozen>,
}

#[derive(Clone,Debug)]
pub struct JointRawTimeWitness { raw:Vec<Rat>, path:Vec<Pair> }

impl JointRawTimeWitness {
    /// Calibration u,v,x,d,s,h, original L0,H0,L1,H1 (not target offsets).
    pub fn raw_cf(&self)->Vec<Exact> {self.raw.iter().map(cf).collect()}
    /// Unique sorted [time,zero] knots. Linear interpolation attains the fit.
    pub fn path_cf(&self)->Vec<[Exact;2]> { self.path.iter().map(|p|[cf(&p[0]),cf(&p[1])]).collect() }
}
fn stop(status:&'static str)->JointRawTimeBridge {
    JointRawTimeBridge{status, polygon:vec![],frozen:None}
}

/// Calibrate once from the original four reads. Supply their two point
/// times, then the two point times at which a raw forecast needs offsets.
/// Extra independently qualified point anchors are optional (at most 64).
/// All input times may be out of order or coincident. Rate is nonnegative;
/// None is not zero. The outputs are conditional, closed feasible ranges.
pub fn issue_joint_raw_time_bridge(raw:&SwappedCalibration, calibration_times:[f64;2],
    target_times:[f64;2],anchors:&[TimeAnchor],rate_v_per_time:Option<f64>,qualified:bool)
    ->Result<JointRawTimeBridge,String> {
    // Validate every supplied field, including when an earlier missing
    // premise would hold issuance. With no extra anchors, the independently
    // qualified four-raw result already bounds the whole transport.
    let cal=issue_time_transfer(anchors,calibration_times,rate_v_per_time,qualified)?;
    let tar=issue_time_transfer(anchors,target_times,rate_v_per_time,qualified)?;
    if !qualified {return Ok(stop("unqualified_time_transfer"));}
    let Some(rate)=rate_v_per_time else {return Ok(stop("missing_drift_rate"));};
    if raw.status()!="calibrated" {return Ok(stop(raw.status()));}
    if !anchors.is_empty() && cal.status()!="issued" {return Ok(stop(cal.status()));}

    let rate=f(rate);
    let times=[f(calibration_times[0]),f(calibration_times[1]),f(target_times[0]),f(target_times[1])];
    let radii:[[Rat;2];2]=std::array::from_fn(|i|
        std::array::from_fn(|j|reach(&times[i],&times[2+j],&rate)));
    let mut source=strip(raw.bias_domain(),DIR[2],&symmetric(&reach(&times[0],&times[1],&rate)));
    if let Some(b)=cal.bounds_exact(){
        source=strip(&strip(&source,DIR[0],&b[0]),DIR[1],&b[1]);
    }
    if source.is_empty(){return Ok(stop("incompatible_raw_time_bridge"));}

    let sb=DIR.map(|d|span(&source,d));
    let mut polygon=rect(&widened(&sb[0],&radii[0][0]),&widened(&sb[0],&radii[0][1]));
    polygon=strip(&polygon,DIR[2],&symmetric(&reach(&times[2],&times[3],&rate)));
    if let Some(b)=tar.bounds_exact(){
        polygon=strip(&strip(&polygon,DIR[0],&b[0]),DIR[1],&b[1]);
    }
    // The candidate box for source calibration coordinate i has interval
    // intersection over j of target[j] +/- radii[i][j]. It is nonempty by
    // the target-to-target strip and the triangle inequality. For any
    // direction d, requiring box and octagon supports to overlap is
    // equivalent to the following inequalities for EVERY choice of j,k:
    // lo_source(d)-R <= d0*tgt[j]+d1*tgt[k] <= hi_source(d)+R
    // R = |d0|radii[0][j] + |d1|radii[1][k]. Each choice is a consequence
    // of a common source pair; taking all choices is sufficient by convex
    // separation. Thus e.g. d0=d1=1, j=k imposes a bound on 2*tgt[j].
    for (d,band) in DIR.into_iter().zip(&sb) {
        for j in 0..if d[0]==0{1}else{2} {
            for k in 0..if d[1]==0{1}else{2} {
                let mut dir=[0,0];dir[j]+=d[0];dir[k]+=d[1];
                let radius=n(d[0].abs()).mul(&radii[0][j]).add(&n(d[1].abs()).mul(&radii[1][k]));
                polygon=strip(&polygon,dir,&widened(band,&radius));
            }
        }
    }
    if polygon.is_empty(){return Ok(stop("incompatible_raw_time_bridge"));}
    let bounds=DIR.map(|d|span(&polygon,d));
    Ok(JointRawTimeBridge{status:"issued",polygon,frozen:Some(Frozen{
        raw:raw.clone(), source,times,radii,rate,anchors:anchors.to_vec(),bounds})})
}

impl JointRawTimeBridge {
    pub fn status(&self)->&'static str {self.status}
    /// Target pre/post vertices. No conversion to displayed binary64.
    pub fn vertices_cf(&self)->Vec<[Exact;2]> {
        self.polygon.iter().map(|p|[cf(&p[0]),cf(&p[1])]).collect()
    }
    /// Four jointly sufficient target strips: pre, post, post-pre, pre+post.
    /// Each listed bound is attained; do not discard the final signed sum.
    pub fn bands_cf(&self)->Option<[[Exact;2];4]> {
        self.bounds_exact().map(|b|std::array::from_fn(|i|[cf(&b[i][0]), cf(&b[i][1])]))
    }
    pub(crate) fn bounds_exact(&self)->Option<&[Pair;4]> {
        self.frozen.as_ref().map(|s|&s.bounds)
    }
    pub(crate) fn witness_exact(&self,pre:&Rat,post:&Rat)->Option<JointRawTimeWitness> {
        let s=self.frozen.as_ref()?;
        let selected=[pre.clone(),post.clone()];
        if DIR.into_iter().zip(&s.bounds).any(|(d,b)|{let x=gauge(&selected,d);x<b[0]||x>b[1]}) {
            return None;
        }
        let mut q=s.source.clone();
        for i in 0..2 {
            for (j,t) in selected.iter().enumerate(){
                q=strip(&q,DIR[i],&[t.sub(&s.radii[i][j]),t.add(&s.radii[i][j])]);
            }
        }
        let cal=q.first()?;
        let raw=s.raw.witness_exact_at(cal)?;
        // Construct the lower Lipschitz extension from all lower bounds,
        // AND the four singletons. Propagating along the sorted real line
        // suffices by additivity of distance. Feasibility of every upper
        // band follows from the pairwise restrictions imposed above.
        let mut points=BTreeMap::<Rat,Rat>::new();
        let mut add=|t:Rat,l:Rat| {
            points.entry(t).and_modify(|x|{if l>*x{*x=l.clone();}}).or_insert(l);
        };
        for a in &s.anchors {add(f(a.time),f(a.zero_v[0]));}
        for (i,x) in cal.iter().chain(&selected).enumerate(){add(s.times[i].clone(),x.clone());}
        let mut path:Vec<Pair>=points.into_iter().map(|(t,z)|[t,z]).collect();
        for i in 1..path.len(){
            let left=path[i-1][1].sub(&reach(&path[i-1][0],&path[i][0],&s.rate));
            if left>path[i][1]{path[i][1]=left;}
        }
        for i in (1..path.len()).rev(){
            let right=path[i][1].sub(&reach(&path[i][0],&path[i-1][0],&s.rate));
            if right>path[i-1][1]{path[i-1][1]=right;}
        }
        Some(JointRawTimeWitness{raw,path})
    }
    /// Recover an exact shared raw/time witness for a proposed binary64
    /// target pair. Vertices with non-binary coordinates can instead be
    /// examined with vertex_witnesses().
    pub fn witness_cf(&self,pre:f64,post:f64)->Result<Option<JointRawTimeWitness>,String> {
        if !pre.is_finite()||!post.is_finite(){return Err("finite target pair required".into());}
        Ok(self.witness_exact(&f(pre),&f(post)))
    }
    /// Original four-raw and single-trajectory witnesses for every exact
    /// projected vertex (including vertices not representable in binary64).
    pub fn vertex_witnesses(&self)->Vec<JointRawTimeWitness> {
        self.polygon.iter().map(|p|self.witness_exact(&p[0],&p[1])
            .expect("projected octagon vertex must have an attaining raw-time witness")).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_swapped_reference::{calibrate_swapped_reference,SwappedReference};
    fn sym(v:f64)->Option<[f64;2]>{Some([-v,v])}
    fn anti()->SwappedReference {
        SwappedReference{raw_v:[[0.;2];4],pre_shape_v:sym(1.),baseline_drift_v:sym(1.),
            shape_drift_v:sym(0.),pre_zero_v:sym(1.),post_zero_v:sym(1.),qualified:true}
    }
    fn verify(q:&SwappedReference,cal:[f64;2],tar:[f64;2],anchors:&[TimeAnchor],rate:f64,
        selected:&Pair,w:&JointRawTimeWitness){
        let in_band=|p:&Rat,b:[f64;2]| {assert!(f(b[0])<=*p && *p<=f(b[1]));};
        let a=&w.raw; assert_eq!(a.len(),10);
        assert_eq!(a[6],a[2]);
        assert_eq!(a[7],a[2].add(&a[3]).add(&a[0]));
        assert_eq!(a[8],a[2].add(&a[3]).add(&a[4]).add(&a[5]));
        assert_eq!(a[9],a[2].add(&a[4]).add(&a[1]));
        for (v,b) in a[6..].iter().zip(q.raw_v){in_band(v,b);}
        for (j,b) in [(0,q.pre_zero_v),(1,q.post_zero_v),(3,q.pre_shape_v),
                       (4,q.baseline_drift_v),(5,q.shape_drift_v)] {
            in_band(&a[j],b.unwrap());
        }
        let path=&w.path;
        assert!(path.windows(2).all(|e|e[0][0]<e[1][0]
            && e[0][1].sub(&e[1][1])<=reach(&e[0][0],&e[1][0],&f(rate))
            && e[1][1].sub(&e[0][1])<=reach(&e[0][0],&e[1][0],&f(rate))));
        let at=|t:f64|&path.iter().find(|p|p[0]==f(t)).unwrap()[1];
        for i in 0..2 {assert_eq!(at(cal[i]),&a[i]); assert_eq!(at(tar[i]),&selected[i]);}
        for e in anchors {in_band(at(e.time),e.zero_v);}
    }

    #[test]
    fn coincident_role_times_preserve_raw_sum_instead_of_only_three_bands() {
        let q=anti(); let raw=calibrate_swapped_reference(&q).unwrap();
        let cal=[0.,4.]; let tar=[4.,0.];
        let case=issue_joint_raw_time_bridge(&raw,cal,tar,&[],Some(1.),true).unwrap();
        assert_eq!(case.status(),"issued");
        assert_eq!(case.bounds_exact().unwrap(),&[[-1.,1.],[-1.,1.],[-2.,2.],[0.,0.]].map(|s|s.map(f)));
        let bad=[f(1.),f(1.)];
        for (d,b) in DIR.iter().zip(case.bounds_exact().unwrap()).take(3) {
            let v=gauge(&bad,*d); assert!(b[0]<=v&&v<=b[1]);
        }
        assert!(case.witness_cf(1.,1.).unwrap().is_none());
        let w=case.witness_cf(0.25,-0.25).unwrap().unwrap();
        verify(&q,cal,tar,&[],1.,&[f(0.25),f(-0.25)],&w);
        assert_eq!(&w.raw[0..2],&[f(-0.25),f(0.25)]);assert_eq!(w.path.len(),2);
    }

    #[test]
    fn displaced_times_require_every_cross_distance_and_one_source_pair(){
        let q=anti();let raw=calibrate_swapped_reference(&q).unwrap();
        let cal=[0.,4.];let tar=[1.,3.];
        let fit=issue_joint_raw_time_bridge(&raw,cal,tar,&[],Some(0.25),true).unwrap();
        let expected=[[-0.5,0.5],[-0.5,0.5],[-0.5,0.5],[-0.5,0.5]].map(|x|x.map(f));
        assert_eq!(fit.bounds_exact().unwrap(),&expected);
        assert!(fit.witness_cf(0.375,0.375).unwrap().is_none());
        for v in [[0.25,0.25],[-0.5,0.],[-0.25,-0.25],[0.,0.]] {
            verify(&q,cal,tar,&[],0.25,&v.map(f),&fit.witness_cf(v[0],v[1]).unwrap().unwrap());
        }
        for (p,w) in fit.polygon.iter().zip(fit.vertex_witnesses()){
            verify(&q,cal,tar,&[],0.25,p,&w);
        }
        let alt=[TimeAnchor{time:2.,zero_v:[0.75,0.75]}];
        assert_eq!(issue_joint_raw_time_bridge(&raw,cal,tar,&alt,Some(0.25),true)
            .unwrap().status(),"incompatible_raw_time_bridge");
    }

    #[test]
    fn duplicate_optional_anchors_and_rate_zero_require_a_common_raw_witness() {
        let q=anti();let raw=calibrate_swapped_reference(&q).unwrap();
        let tar=[2.,2.];let cal=[-2.,3.];
        let anchors=[TimeAnchor{time:0.,zero_v:[-1.,0.]},TimeAnchor{time:-0.,zero_v:[0.,1.]}];
        let fit=issue_joint_raw_time_bridge(&raw,cal,tar,&anchors,Some(0.),true).unwrap();
        assert_eq!(fit.polygon,vec![[n(0),n(0)]]);
        let w=fit.witness_cf(0.,-0.).unwrap().unwrap();
        assert_eq!(w.path.len(),4);verify(&q,cal,tar,&anchors,0.,&[n(0),n(0)],&w);
        let inconsistent=[anchors[0],TimeAnchor{time:0.,zero_v:[1.,1.]}];
        assert_eq!(issue_joint_raw_time_bridge(&raw,cal,tar,&inconsistent,Some(8.),true)
            .unwrap().status(),"incompatible_time_anchors");
    }

    #[test]
    fn exact_products_smaller_than_the_least_displayable_binary64_remain_feasible() {
        let mut q=anti();q.pre_zero_v=sym(0.);q.post_zero_v=sym(0.);
        let raw=calibrate_swapped_reference(&q).unwrap();
        let d=f64::from_bits(1); let cal=[0.,0.]; let tar=[d,2.*d];
        let fit=issue_joint_raw_time_bridge(&raw,cal,tar,&[],Some(d),true).unwrap();
        let r=f(d).mul(&f(d));
        assert_eq!(&fit.bounds_exact().unwrap()[0],&symmetric(&r));
        assert_ne!(r,n(0));assert!(r<f(d));
        let big=fit.witness_exact(&r,&r.add(&r)).unwrap();
        verify(&q,cal,tar,&[],d,&[r.clone(),r.add(&r)],&big);
        assert!(fit.witness_cf(d,d).unwrap().is_none());
    }

    #[test]
    fn malformed_fields_do_not_hide_behind_hold() {
        let q=anti();let raw=calibrate_swapped_reference(&q).unwrap();
        let bad=[TimeAnchor{time:0.,zero_v:[1.,0.]}];
        assert!(issue_joint_raw_time_bridge(&raw,[0.;2],[0.;2],&bad,None,false).is_err());
        assert!(issue_joint_raw_time_bridge(&raw,[0.;2],[0.,f64::NAN],&[],None,false).is_err());
        assert!(issue_joint_raw_time_bridge(&raw,[0.;2],[0.;2],&[],Some(-1.),false).is_err());
        let t=issue_joint_raw_time_bridge(&raw,[0.;2],[0.;2],&[],None,false).unwrap();
        assert_eq!(t.status(),"unqualified_time_transfer"); assert!(t.bands_cf().is_none());
        assert!(t.vertex_witnesses().is_empty()); assert!(t.witness_cf(f64::NAN,1.).is_err());
        assert_eq!(issue_joint_raw_time_bridge(&raw,[0.;2],[0.;2],&[],None,true)
            .unwrap().status(),"missing_drift_rate");
        let mut lost=q;lost.shape_drift_v=None;
        let missing=calibrate_swapped_reference(&lost).unwrap();
        assert_eq!(issue_joint_raw_time_bridge(&missing,[0.;2],[0.;2],&[],Some(1.),true)
            .unwrap().status(),"missing_independent_bounds");
    }

    #[test]
    fn small_lattice_replay_without_projection_matches_all_returned_pairs(){
        // All raw facets and conditional point bands here are on a quarter
        // grid. A nonempty two-variable octagon with such bounds has a
        // vertex on the eighth grid (2x2 unit-normal determinants <=2).
        // Thus enumerating every eighth-grid source pair is a complete oracle
        // for these worlds, not a generally sufficient numerical grid.
        for variant in 0..4 {
            let mut q=anti();
            if variant&1!=0 {
                q.raw_v=[[-0.25,0.25],[0.,0.25],[0.25,0.5],[-0.25,0.]];
                q.shape_drift_v=sym(0.25);
            }
            let raw=calibrate_swapped_reference(&q).unwrap();
            let mut donors=Vec::new();
            for i in -8..=8_i64 {for j in -8..=8_i64 {
                let uv=[n(i).div(&n(8)),n(j).div(&n(8))];
                if raw.witness_exact_at(&uv).is_some(){donors.push([i,j]);}
            }}
            let anchors=if variant&2!=0{vec![TimeAnchor{time:2.,zero_v:[0.,0.25]}]}else{vec![]};
            for (cal,target) in [([0,4],[1,3]),([2,2],[-1,3]),([4,-1],[1,1]),([1,4],[0,5])] {
                let cal_f=cal.map(|v|v as f64); let tar_f=target.map(|v|v as f64);
                let out=issue_joint_raw_time_bridge(&raw,cal_f,tar_f,&anchors,Some(0.25),true).unwrap();
                let times:[i64;4]=[cal[0],cal[1],target[0],target[1]];
                for i in -5..=5_i64 {for j in -5..=5_i64 {
                    let req=[2*i,2*j]; // signed offsets in eighths
                    let truth=donors.iter().any(|d|{
                        let v=[d[0],d[1],req[0],req[1]];
                        (0..4).all(|n|{
                            ((n+1)..4).all(|m|(v[n]-v[m]).abs()<=2*(times[n]-times[m]).abs())
                                && (anchors.is_empty() ||
                                    (v[n]>=-2*(times[n]-2).abs() && v[n]<=2+2*(times[n]-2).abs()))
                        })
                    });
                    let pair=[f(i as f64/4.),f(j as f64/4.)];
                    let hit=out.witness_exact(&pair[0],&pair[1]);
                    assert_eq!(hit.is_some(),truth,"world={variant} times={times:?}, target={req:?}");
                    if let Some(w)=hit{verify(&q,cal_f,tar_f,&anchors,0.25,&pair,&w);}
                }}
            }
        }
    }
}
