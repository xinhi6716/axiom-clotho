//! Design one *future* registered voltage-difference measurement for the
//! fourth contrast of five equally spaced printed widths. The candidate
//! contract has immutable endpoints and a total uncertainty-width cap, but
//! **no future center or response**. The existing finite hard measurement
//! edges, qualifications and their common state, signed density and voltage
//! plane must be established independently. This is neither a request to
//! operate equipment nor a stochastic prediction interval.
//!
//! Across two disconnected active components A and B, an edge s->t observes
//! d=V_t-V_s. Let S_B=sum of stencil weights in t's component. Then
//! C=U+S_B*d, where U is the sum of both component-centered stencils. Enforcing
//! V_t=V_s in an auxiliary projection simply aligns their otherwise free
//! gauges to evaluate U; it is *not* an observed zero. Any pair of attainable
//! component configurations and any d can coexist by translating one
//! component. Thus width(C) = width(U) + abs(S_B)*width(d). No center is
//! required to minimize the cap; full-cap attainment is conditional on the
//! measurement contract admitting the entire declared width. Already-connected
//! graphs require a different (cycle-aware) design, not this bridge formula.

use crate::iv_affine_coupon_projection::{outward_ratio, Z};
use crate::iv_square_relative_contrast::{
    project_relative_contrast, RelativeBand, RelativeBandScore, RelativeStatus, VoltageDifference,
};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

const WEIGHTS: [i32; 5] = [1, -4, 6, -4, 1];

#[derive(Clone, Debug, PartialEq)]
pub struct BridgeCandidate {
    pub id: String,
    pub from: usize,
    pub to: usize,
    /// Maximum TOTAL width (upper minus lower), not a radius.
    pub max_width_v: f64,
    /// Includes independent eligibility, orientation, same plane/state and
    /// a hard bound after accounting for any candidate-specific offset.
    pub qualified: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BridgeDesignStatus {
    Ready,
    AlreadyConnected,
    NeedMultipleBridges,
    Incompatible,
    Unqualified,
    NoEligibleBridge,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BridgeCandidateStatus { Eligible, Unqualified, NotConnecting }

#[derive(Clone, Debug)]
pub struct BridgeOption {
    pub id: String,
    pub from: usize,
    pub to: usize,
    pub max_width_v: f64,
    pub status: BridgeCandidateStatus,
    pub signed_to_weight: Option<i32>,
    /// Intercept of the future C(d) support; *not* the range without a
    /// measurement, and not an observation of zero bridge voltage.
    pub zero_bridge_contrast_v: Option<RelativeBand>,
    /// Directed neighbors of the exact scalar cap, not a sampled range.
    pub worst_width_v: Option<[Option<f64>; 2]>,
}

#[derive(Clone, Debug)]
pub struct BridgeDesign {
    pub status: BridgeDesignStatus,
    pub choices: Vec<BridgeOption>,
    /// All exact minimizers, lexicographic order of the predeclared IDs.
    pub optimal_ids: Vec<String>,
    /// One deterministic, immutable choice for delayed conditioning.
    pub selected_id: Option<String>,
    selected: Option<Selected>,
}

#[derive(Clone, Debug)]
struct Selected { id: String, range: [Z;2], signed_weight:i32, width:Z }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BridgeUpdateStatus { Conditioned, OutsideWidthCap, NotIssued }

#[derive(Clone, Debug)]
pub struct BridgeUpdate {
    pub status: BridgeUpdateStatus,
    pub contrast_v: Option<RelativeBand>,
    range: Option<[Z; 2]>,
}

fn int(v: i32) -> Z { Z::new(v < 0, vec![u64::from(v.unsigned_abs())]) }
fn display(v: &Z) -> [Option<f64>; 2] {
    let one=int(1);
    [outward_ratio(v,&one,true),outward_ratio(v,&one,false)]
}
fn display_range(v: &[Z;2]) -> RelativeBand {
    RelativeBand{lower:display(&v[0]),upper:display(&v[1])}
}
fn finite_band(q: [f64;2]) -> bool { q[0].is_finite() && q[1].is_finite() && q[0] <= q[1] }
fn empty(status: BridgeDesignStatus) -> BridgeDesign {
    BridgeDesign{status,choices:Vec::new(),optimal_ids:Vec::new(),selected_id:None,selected:None}
}

// The raw graph is already certified feasible. Intersect all observations of
// the same oriented difference without rounding; canonicalization leaves at
// most 15 non-self pairs plus one auxiliary gauge, even at the 256-edge limit.
fn compact(edges: &[VoltageDifference]) -> Vec<VoltageDifference> {
    let mut pairs:BTreeMap<(usize,usize),[f64;2]>=BTreeMap::new();
    for e in edges {
        if e.from==e.to {continue;}
        let (i,j,b)=if e.from<e.to{(e.from,e.to,e.voltage_v)}
            else{(e.to,e.from,[-e.voltage_v[1],-e.voltage_v[0]])};
        pairs.entry((i,j)).and_modify(|v|{
            v[0]=v[0].max(b[0]);v[1]=v[1].min(b[1]);
        }).or_insert(b);
    }
    pairs.into_iter().map(|((from,to),voltage_v)|VoltageDifference{from,to,voltage_v}).collect()
}

/// Rank useful links between exactly two components of physical printed sides.
/// A registered reference may be attached to either component; an unused
/// isolated reference is not a third active component. Existing contradictions
/// and candidate-specific unqualification never get patched with a bridge.
/// A self link is structurally accepted but can never join two components.
pub fn choose_preheld_bridge(
    sides: [f64;5], has_reference: bool, edges: &[VoltageDifference],
    candidates: &[BridgeCandidate], qualified: bool,
) -> Result<BridgeDesign,String> {
    let n=if has_reference {6}else{5};
    let mut ids=BTreeSet::new();
    if candidates.len()>256 || candidates.iter().any(|c|
        c.id.trim().is_empty() || c.id.len()>256 || c.id.chars().any(char::is_control)
        || !ids.insert(c.id.as_str()) || c.from>=n || c.to>=n
        || !c.max_width_v.is_finite() || c.max_width_v<0.
    ) {
        return Err("at most 256 unique named bridge candidates on registered nodes with finite nonnegative total widths required".into());
    }
    let initial=project_relative_contrast(sides,has_reference,edges,qualified)?;
    match initial.status() {
        RelativeStatus::Unqualified=>return Ok(empty(BridgeDesignStatus::Unqualified)),
        RelativeStatus::Incompatible=>return Ok(empty(BridgeDesignStatus::Incompatible)),
        RelativeStatus::Bounded=>return Ok(empty(BridgeDesignStatus::AlreadyConnected)),
        RelativeStatus::Unbounded=>{}
    }
    let mut group=[0,1,2,3,4,5];
    for e in edges {
        let a=group[e.from]; let b=group[e.to];
        if a!=b {for g in &mut group[..n] {if *g==b{*g=a;}}}
    }
    let active=group[..5].iter().copied().collect::<BTreeSet<_>>();
    if active.len()!=2 {return Ok(empty(BridgeDesignStatus::NeedMultipleBridges));}
    let mut compressed=compact(edges);
    // Symmetric gauge choice (d=0) is identical in both directions. A
    // candidate list with duplicate node pairs does not repeat the exact LP.
    let mut intercepts=BTreeMap::<(usize,usize),[Z;2]>::new();
    let mut best:Option<Z>=None;
    let mut design=empty(BridgeDesignStatus::NoEligibleBridge);
    for c in candidates {
        let a=group[c.from];let b=group[c.to];
        let eligible=a!=b && active.contains(&a) && active.contains(&b);
        let status=if !c.qualified {BridgeCandidateStatus::Unqualified}
            else if !eligible {BridgeCandidateStatus::NotConnecting}
            else{BridgeCandidateStatus::Eligible};
        let mut row=BridgeOption{id:c.id.clone(),from:c.from,to:c.to,max_width_v:c.max_width_v,
            status,signed_to_weight:None,zero_bridge_contrast_v:None,worst_width_v:None};
        if status==BridgeCandidateStatus::Eligible {
            let signed_weight=WEIGHTS.iter().zip(group.iter()).filter_map(|(&w,&g)|if g==b{Some(w)}else{None}).sum::<i32>();
            if signed_weight==0{return Err("internal: active proper component has zero stencil sum".into());}
            let key=(c.from.min(c.to),c.from.max(c.to));
            let range=match intercepts.get(&key) {
                Some(r)=>r.clone(),
                None=>{
                    compressed.push(VoltageDifference{from:c.from,to:c.to,voltage_v:[0.;2]});
                    let at_zero=project_relative_contrast(sides,has_reference,&compressed,true)?;
                    compressed.pop();
                    let r=at_zero.exact_range_lattice().cloned().ok_or("internal: a two-component alignment must yield a finite intercept")?;
                    intercepts.insert(key,r.clone());r
                }
            };
            let width=Z::lattice(c.max_width_v);
            let cap=range[1].sub(&range[0]).add(&width.mul(&int(signed_weight.abs())));
            row.signed_to_weight=Some(signed_weight);
            row.zero_bridge_contrast_v=Some(display_range(&range));
            row.worst_width_v=Some(display(&cap));
            let cmp=best.as_ref().map_or(Ordering::Less,|v|cap.cmp(v));
            if cmp==Ordering::Less {
                best=Some(cap);design.optimal_ids.clear();design.selected=None;
            }
            if cmp!=Ordering::Greater {
                design.optimal_ids.push(c.id.clone());
                if design.selected.as_ref().map_or(true,|s|c.id<s.id) {
                    design.selected=Some(Selected{id:c.id.clone(),range,signed_weight,width});
                }
            }
        }
        design.choices.push(row);
    }
    design.optimal_ids.sort();
    design.selected_id=design.selected.as_ref().map(|s|s.id.clone());
    if design.selected.is_some(){design.status=BridgeDesignStatus::Ready;}
    Ok(design)
}

impl BridgeDesign {
    /// Postdesign only: condition on the later signed band in the selected
    /// orientation. A tied or nonoptimal alternative cannot be selected
    /// after seeing its center. An over-width return falls outside this design.
    /// Metadata/identity of the actual measurement must be checked by caller.
    pub fn condition_selected(&self,id:&str,observed_difference_v:[f64;2])->Result<BridgeUpdate,String>{
        if !finite_band(observed_difference_v){return Err("finite ordered observed bridge band required".into());}
        let Some(s)=self.selected.as_ref() else{return Ok(BridgeUpdate{status:BridgeUpdateStatus::NotIssued,contrast_v:None,range:None});};
        if id!=s.id{return Err("measurement ID does not match the frozen premeasurement selection".into());}
        let [l,h]=observed_difference_v.map(Z::lattice);
        if h.sub(&l).cmp(&s.width)==Ordering::Greater{return Ok(BridgeUpdate{status:BridgeUpdateStatus::OutsideWidthCap,contrast_v:None,range:None});}
        let w=int(s.signed_weight);
        let (a,b)=if s.signed_weight>0 {(l.mul(&w),h.mul(&w))} else {(h.mul(&w),l.mul(&w))};
        let range=[s.range[0].add(&a),s.range[1].add(&b)];
        Ok(BridgeUpdate{status:BridgeUpdateStatus::Conditioned,contrast_v:Some(display_range(&range)),range:Some(range)})
    }
}

impl BridgeUpdate {
    /// Compare in exact lattice units, never using outward display endpoints.
    pub fn score_contrast_band(&self,observed:[f64;2])->Result<RelativeBandScore,String>{
        if !finite_band(observed){return Err("finite ordered observed contrast band required".into());}
        let Some([lo,hi])=&self.range else{return Ok(RelativeBandScore{intersects:None,observed_contained:None,graph_contained:None});};
        let [a,b]=observed.map(Z::lattice);
        Ok(RelativeBandScore{
            intersects:Some(a.cmp(hi)!=Ordering::Greater && b.cmp(lo)!=Ordering::Less),
            observed_contained:Some(a.cmp(lo)!=Ordering::Less && b.cmp(hi)!=Ordering::Greater),
            graph_contained:Some(lo.cmp(&a)!=Ordering::Less && hi.cmp(&b)!=Ordering::Greater),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const S:[f64;5]=[1.,2.,3.,4.,5.];
    fn e(from:usize,to:usize,l:f64,h:f64)->VoltageDifference {
        VoltageDifference{from,to,voltage_v:[l,h]}
    }
    fn c(id:&str,from:usize,to:usize,width:f64)->BridgeCandidate {
        BridgeCandidate{id:id.into(),from,to,max_width_v:width,qualified:true}
    }
    fn base()->Vec<VoltageDifference>{vec![e(0,1,-1.,1.),e(1,2,-1.,1.),e(3,4,-1.,1.)]}
    fn band(l:f64,h:f64)->RelativeBand{RelativeBand{lower:[Some(l);2],upper:[Some(h);2]}}

    #[test]
    fn placement_not_sensor_precision_controls_the_minimax_width(){
        let d=choose_preheld_bridge(S,false,&base(),&[c("precise",0,4,0.25),
            c("direct",2,3,1.),c("within",0,2,0.)],true).unwrap();
        assert_eq!(d.status,BridgeDesignStatus::Ready);
        assert_eq!(d.optimal_ids,["direct"]);
        assert_eq!(d.choices[0].zero_bridge_contrast_v,Some(band(-12.,12.)));
        assert_eq!(d.choices[0].worst_width_v,Some([Some(24.75);2]));
        assert_eq!(d.choices[1].signed_to_weight,Some(-3));
        assert_eq!(d.choices[1].zero_bridge_contrast_v,Some(band(-5.,5.)));
        assert_eq!(d.choices[1].worst_width_v,Some([Some(13.);2]));
        assert_eq!(d.choices[2].status,BridgeCandidateStatus::NotConnecting);
        for (obs,expected) in [([1.5,2.5],[-12.5,0.5]),([-3.5,-2.5],[2.5,15.5]),([4.,4.],[-17.,-7.])]{
            let u=d.condition_selected("direct",obs).unwrap();
            assert_eq!(u.status,BridgeUpdateStatus::Conditioned);
            assert_eq!(u.contrast_v,Some(band(expected[0],expected[1])));
            assert_eq!(u.score_contrast_band(expected).unwrap(),RelativeBandScore{
                intersects:Some(true),observed_contained:Some(true),graph_contained:Some(true)});
            assert_eq!(u.score_contrast_band([expected[0]-1.,expected[0]-0.5]).unwrap().intersects,Some(false));
        }
        assert!(d.condition_selected("precise",[0.;2]).is_err());
        assert!(d.condition_selected("direct",[2.,1.]).is_err());
    }

    #[test]
    fn exact_tie_is_frozen_before_center_and_orientation_is_respected(){
        let reverse=c("alpha",3,2,1.);let forward=c("zulu",2,3,1.);
        for cs in [[reverse.clone(),forward.clone()],[forward.clone(),reverse.clone()]]{
            let d=choose_preheld_bridge(S,true,&base(),&cs,true).unwrap();
            assert_eq!(d.optimal_ids,["alpha","zulu"]);
            assert_eq!(d.selected_id.as_deref(),Some("alpha"));
            let row=d.choices.iter().find(|v|v.id=="alpha").unwrap();
            assert_eq!(row.signed_to_weight,Some(3));
            assert!(d.condition_selected("zulu",[1.5,2.5]).is_err());
            let u=d.condition_selected("alpha",[-2.5,-1.5]).unwrap();
            assert_eq!(u.contrast_v,Some(band(-12.5,0.5)));
        }
    }

    #[test]
    fn reference_can_be_a_real_bridge_endpoint_but_not_an_unused_third_island(){
        let cs=[c("ref",5,3,1.)];let mut raw=base();
        let off=choose_preheld_bridge(S,true,&raw,&cs,true).unwrap();
        assert_eq!(off.status,BridgeDesignStatus::NoEligibleBridge);
        assert_eq!(off.choices[0].status,BridgeCandidateStatus::NotConnecting);
        assert_eq!(off.condition_selected("ref",[0.;2]).unwrap().status,BridgeUpdateStatus::NotIssued);
        raw.push(e(2,5,7.,7.));
        let on=choose_preheld_bridge(S,true,&raw,&cs,true).unwrap();
        let u=on.condition_selected("ref",[-5.5,-4.5]).unwrap();
        assert_eq!(u.contrast_v,Some(band(-12.5,0.5)));
        let mut actual=raw;actual.push(e(5,3,-5.5,-4.5));
        assert_eq!(u.contrast_v,project_relative_contrast(S,true,&actual,true).unwrap().contrast_v());
    }

    #[test]
    fn distinct_no_issue_states_bad_geometry_and_incompatible_preexisting_observations(){
        let mut connected=base();connected.push(e(2,3,-1.,1.));
        assert_eq!(choose_preheld_bridge(S,false,&connected,&[],true).unwrap().status,BridgeDesignStatus::AlreadyConnected);
        assert_eq!(choose_preheld_bridge(S,false,&[],&[],true).unwrap().status,BridgeDesignStatus::NeedMultipleBridges);
        let mut bad=base();bad.push(e(1,0,2.,3.));
        assert_eq!(choose_preheld_bridge(S,false,&bad,&[],true).unwrap().status,BridgeDesignStatus::Incompatible);
        assert_eq!(choose_preheld_bridge(S,false,&bad,&[],false).unwrap().status,BridgeDesignStatus::Unqualified);
        let mut unknown=c("offset",2,3,0.);unknown.qualified=false;
        let d=choose_preheld_bridge(S,false,&base(),&[unknown,c("same",2,2,0.)],true).unwrap();
        assert_eq!(d.status,BridgeDesignStatus::NoEligibleBridge);
        assert_eq!(d.choices[0].status,BridgeCandidateStatus::Unqualified);
        assert_eq!(d.choices[0].worst_width_v,None);
        assert_eq!(d.choices[1].status,BridgeCandidateStatus::NotConnecting);
        for x in [c("",2,3,1.),c("a\na",2,3,1.),c("a",2,3,f64::INFINITY),
            c("a",2,3,-1.), c("a",5,3,1.)]{
            assert!(choose_preheld_bridge(S,false,&base(),&[x],false).is_err());
        }
        assert!(choose_preheld_bridge(S,false,&base(),&[c("d",2,3,1.),c("d",2,3,2.)],true).is_err());
        assert!(choose_preheld_bridge([1.,2.,3.,4.,6.],true,&base(),&[],false).is_err());
        let mut lots=base();while lots.len()<256{lots.push(e(1,0,-1.,1.));}
        assert_eq!(choose_preheld_bridge(S,false,&lots,&[c("x",2,3,1.)],true).unwrap().status,BridgeDesignStatus::Ready);
        lots.push(e(1,0,-1.,1.));assert!(choose_preheld_bridge(S,false,&lots,&[],true).is_err());
    }

    #[test]
    fn compare_exact_cap_even_beyond_f64_and_reject_sub_ulp_overwidth(){
        let tiny=f64::from_bits(1);let top=f64::MAX;
        let g=[e(0,1,-top,top),e(1,2,-top,top),e(3,4,-top,top)];
        let d=choose_preheld_bridge(S,false,&g,&[c("a-wider",2,3,tiny),c("z-narrower",2,3,0.)],true).unwrap();
        assert_eq!(d.choices[0].worst_width_v,Some([Some(top),None]));
        assert_eq!(d.choices[0].worst_width_v,d.choices[1].worst_width_v);
        assert_eq!(d.optimal_ids,["z-narrower"]);
        let r=choose_preheld_bridge(S,false,&base(),&[c("x",2,3,1.)],true).unwrap();
        let q=r.condition_selected("x",[-tiny,1.]).unwrap();
        assert_eq!(q.status,BridgeUpdateStatus::OutsideWidthCap);
        assert_eq!(q.contrast_v,None);
        assert_eq!(q.score_contrast_band([-10.,10.]).unwrap().intersects,None);
        assert!(q.score_contrast_band([f64::NAN,2.]).is_err());
    }

    #[test]
    fn all_active_splits_and_redundant_constraints_agree_with_raw_integer_vertices(){
        // In each component, anchor both local gauges to zero. All other
        // nodes lie in [-1,1]; integer difference edges define an integral
        // polytope. The bounded exhaustive search below is independent of
        // shortest paths, optimal transportation, and centered-stencil code.
        let mut measured=0;
        for mask in (1usize..31).filter(|m|m&1==1){
            let group=(0..5).map(|i|(mask>>i)&1).collect::<Vec<_>>();
            let anchors=[(0..5).find(|&i|group[i]==0).unwrap(),0];
            let mut es=Vec::new();
            for i in 0..5{
                let a=anchors[group[i]];
                if i!=a {es.push(e(a,i,-1.,1.));}
                for j in 0..i {
                    if group[j]==group[i] && i!=a && j!=a {
                        es.push(e(i,j,if (i+j)%2==0{-1.}else{0.},1.));
                    }
                }
            }
            let mut local=Vec::<[i32;5]>::new();
            for state in 0..243 {
                let mut v=[0;5];let mut k=state;
                for x in &mut v{*x=k%3-1;k/=3;}
                if anchors.iter().any(|&a|v[a]!=0) {continue;}
                if es.iter().all(|edge|{
                    let x=f64::from(v[edge.to]-v[edge.from]);
                    edge.voltage_v[0]<=x && x<=edge.voltage_v[1]
                }){local.push(v);}
            }
            let mut cs=Vec::new();let mut caps=Vec::new();
            for i in 0..5{for j in i+1..5{
                if group[i]==group[j]{continue;}
                let width=((i*3+j+mask)%4) as i32;
                cs.push(c(&format!("{i}to{j}"),i,j,f64::from(width)));
                let mut lo=i32::MAX;let mut hi=i32::MIN;
                for v in &local{
                    for actual_diff in [-3,-3+width]{
                        let shift=actual_diff-(v[j]-v[i]);
                        let val=WEIGHTS.iter().enumerate().map(|(p,&w)|
                            w*(v[p]+if group[p]==group[j]{shift}else{0})).sum::<i32>();
                        lo=lo.min(val);hi=hi.max(val);
                    }
                }
                caps.push((hi-lo,lo,hi));
            }}
            let d=choose_preheld_bridge(S,false,&es,&cs,true).unwrap();
            let best=caps.iter().map(|c|c.0).min().unwrap();
            let best_index=caps.iter().position(|p|p.0==best).unwrap();
            assert_eq!(d.selected_id.as_deref(),Some(cs[best_index].id.as_str()));
            for (row,(width,_,_)) in d.choices.iter().zip(&caps) {
                assert_eq!(row.worst_width_v,Some([Some(f64::from(*width));2]));measured+=1;
            }
            let choice=&cs[best_index];
            let u=d.condition_selected(&choice.id,[-3.,-3.+choice.max_width_v]).unwrap();
            assert_eq!(u.contrast_v,Some(band(f64::from(caps[best_index].1),f64::from(caps[best_index].2))));
        }
        assert_eq!(measured,80);
    }
}
