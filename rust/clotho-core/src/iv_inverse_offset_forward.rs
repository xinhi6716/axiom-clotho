//! Conditional current bounds at registered external voltages from the
//! *outer* offset set. Keep disconnected interval components and legible
//! leaf provenance, including unbounded alternatives. No fixed-V interpolation.
use crate::{
    iv_effective_geometry::EffectiveGeometry,
    iv_interval_partition::PartitionStatus,
    iv_inverse_forward_envelope::{ForwardCurrentEnvelope,InverseAnchorBand},
    iv_inverse_offset_search::{search_inverse_offset,InverseOffsetConfig,InverseOffsetSearch},
    iv_inverse_series_audit::{closed,valid_geometry,InverseSeriesTrace},
    iv_inverse_series_project::{audit_and_project_inverse_series,InverseProjectionStatus},
    iv_rect_offset_domain::{rectangle_offset_domain,RectangleOffsetDomain},
};
use std::cmp::Ordering;

pub type CurrentBound=[Option<f64>;2];

#[derive(Clone,Copy,Debug)]
pub struct OffsetForwardAlternative{
    pub cell:usize,
    pub current_a:CurrentBound,
    pub anchors:usize,
}
#[derive(Clone,Debug)]
pub struct OffsetForwardResult{
    pub query_v:[f64;2],
    pub alternatives:Vec<OffsetForwardAlternative>,
    /// Union of closed outer brackets. Null sides represent infinite/unbounded
    /// wings. Neither the components nor their hull are identified sets.
    pub current_union_a:Vec<CurrentBound>,
    pub current_hull_a:Option<CurrentBound>,
}

fn lower_cmp(a:Option<f64>,b:Option<f64>)->Ordering{
    match (a,b){
        (None,None)=>Ordering::Equal,(None,Some(_))=>Ordering::Less,
        (Some(_),None)=>Ordering::Greater,(Some(x),Some(y))=>x.total_cmp(&y),
    }
}

fn outer_union(mut all:Vec<CurrentBound>)->Vec<CurrentBound>{
    all.sort_by(|a,b|lower_cmp(a[0],b[0]));
    let mut out:Vec<CurrentBound>=Vec::new();
    for next in all {
        if let Some(last)=out.last_mut() {
            let touches=match(last[1],next[0]) {(Some(x),Some(y))=>x>=y,_=>true};
            if touches {
                last[1]=match(last[1],next[1]){
                    (Some(x),Some(y))=>Some(x.max(y)),_=>None,
                };
                continue;
            }
        }
        out.push(next);
    }
    out
}

/// Train on labelled source traces only. Holdout contributes just geometry.
/// A surviving cell that lacks sufficient measured-domain evidence must
/// still be represented, even if it destroys the aggregate finite bound.
pub fn search_and_forward_inverse_offset(
    traces:&[InverseSeriesTrace],densities:&[f64],cfg:InverseOffsetConfig,
    held:EffectiveGeometry,query:&[[f64;2]],
)->Result<(InverseOffsetSearch,Vec<OffsetForwardResult>),String>{
    validate_forward_inputs(densities,cfg,held,query)?;
    let search=search_inverse_offset(traces,densities,cfg)?;
    let result=project_forward_inverse_offset(traces,densities,cfg,held,query,&search)?;
    Ok((search,result))
}

pub(crate) fn validate_forward_inputs(
    densities:&[f64],cfg:InverseOffsetConfig,held:EffectiveGeometry,query:&[[f64;2]],
)->Result<(),String>{
    let work=cfg.max_leaves.saturating_mul(densities.len()).saturating_mul(query.len());
    if !valid_geometry(held) || !(1..=128).contains(&query.len()) || query.iter().any(|x|!closed(*x)) || work>8_000_000 {
        return Err("Invalid held geometry, forward voltage roster, or forward budget".into());
    }
    Ok(())
}

// Only same-source callers may reuse this partition. Query identities are
// never involved in the search, and stable numeric cell IDs refer to it.
pub(crate) fn project_forward_inverse_offset(
    traces:&[InverseSeriesTrace],densities:&[f64],cfg:InverseOffsetConfig,
    held:EffectiveGeometry,query:&[[f64;2]],search:&InverseOffsetSearch,
)->Result<Vec<OffsetForwardResult>,String>{
    let mut result:Vec<OffsetForwardResult>=query.iter().map(|&v|OffsetForwardResult {
        query_v:v,alternatives:Vec::new(),current_union_a:Vec::new(),current_hull_a:None,
    }).collect();
    for (cell,c) in search.cells.iter().enumerate(){
        if c.status==PartitionStatus::Excluded {continue;}
        let mut anchors=Vec::new();
        if c.evidence.geometry==RectangleOffsetDomain::Certified
            && rectangle_offset_domain(held.area_um2,held.perimeter_um,c.bounds)?==RectangleOffsetDomain::Certified
        {
            let (_,p)=audit_and_project_inverse_series(traces,held,densities,c.bounds,cfg.rs_ohm)?;
            // An empty required anchor intersection is an assumption check,
            // not permission to drop the entire cell or fabricate support.
            if !p.iter().any(|x|matches!(x.status,
                InverseProjectionStatus::TrainingExcluded|InverseProjectionStatus::EmptyIntersection)){
                for x in p {
                    if let (Some(current_a),Some(voltage_v))=(x.current_a,x.voltage_v) {
                        anchors.push(InverseAnchorBand{current_a,voltage_v});
                    }
                }
            }
        }
        // Contradictory bracket evidence is kept unresolved here. Build once
        // for every voltage query against the same source anchors.
        let index=ForwardCurrentEnvelope::new(&anchors).ok();
        for r in &mut result{
            let current_a=index.as_ref().and_then(|e|e.bracket(r.query_v).ok()).unwrap_or([None,None]);
            r.alternatives.push(OffsetForwardAlternative{cell,current_a,anchors:anchors.len()});
        }
    }
    for p in &mut result{
        p.current_union_a=outer_union(p.alternatives.iter().map(|x|x.current_a).collect());
        p.current_hull_a=p.current_union_a.first().zip(p.current_union_a.last()).map(|(l,r)|[l[0],r[1]]);
    }
    Ok(result)
}

#[cfg(test)]
mod tests{
    use super::*;
    use crate::iv_monotone_inverse::MonotoneSample;
    fn b(l:f64,h:f64)->CurrentBound{[Some(l),Some(h)]}

    #[test]
    fn disconnected_outer_union_never_fills_the_gap_even_when_hull_does(){
        assert_eq!(outer_union(vec![b(4.,5.),b(1.,2.),b(0.,1.)]),vec![b(0.,2.),b(4.,5.)]);
        assert_eq!(outer_union(vec![b(1.,2.),[None,Some(0.)],b(4.,5.),[Some(4.),None]]),
            vec![[None,Some(0.)],b(1.,2.),[Some(4.),None]]);
        assert_eq!(outer_union(vec![b(1.,2.),[None,None]]),vec![[None,None]]);
    }

    fn t(id:&str,w:f64)->InverseSeriesTrace{
        let a=w*w;
        InverseSeriesTrace{id:id.into(),geometry:EffectiveGeometry{area_um2:[a,a],perimeter_um:[4.*w,4.*w]},
            samples:(-12..=12).map(|i|{
                let j=i as f64/4.;let v=j*(1.+a);let c=j*a;
                MonotoneSample{voltage_v:[v,v],current_a:[c,c]}
            }).collect()}
    }
    #[test]
    fn signed_known_forward_solution_contained_and_outside_stays_unbounded(){
        let traces=[t("a",2.),t("b",3.),t("c",4.)];
        let held=EffectiveGeometry{area_um2:[25.,25.],perimeter_um:[20.,20.]};
        let wave=[-2.,-1.,-0.5,0.5,1.,2.];
        let q=[[-13.,-13.],[13.,13.],[10_000.,10_000.]];
        let cf=InverseOffsetConfig{delta_um:[0.,0.],rs_ohm:[1.,1.],max_depth:3,max_leaves:8};
        let (s,r)=search_and_forward_inverse_offset(&traces,&wave,cf,held,&q).unwrap();
        assert!(!s.entirely_excluded);
        for (p,truth) in r.iter().zip([-12.5,12.5]) {
            let [Some(l),Some(h)]=p.current_hull_a.unwrap() else {panic!("missing wing")};
            assert!(l<=truth && truth<=h);
        }
        assert_eq!(r[2].current_hull_a.unwrap()[1],None);
    }
}
