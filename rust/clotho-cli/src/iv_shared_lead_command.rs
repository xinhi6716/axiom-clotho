//! Conditional same-path shared-lead inference, with separate pair validation.
use super::{create_file, numeric_json::reject_numeric_underflow, repeat_endpoint_command::read_json, required, Result};
use clotho_core::iv_shared_lead_heterogeneous::{forecast_heterogeneous_shared_lead, HeterogeneousLeadStatus};
use serde::{Deserialize,Serialize};
use serde_json::{json,Value};
use sha2::{Digest,Sha256};
use std::{collections::{HashMap,HashSet},fs::File,io::Read,path::Path};

type Band=[f64;2];
type DBand=[Option<f64>;2];
const QUERY:&str="clotho.iv-shared-lead-query.v1";
const ISSUED:&str="clotho.iv-shared-lead-issued.v1";
const OBSERVED:&str="clotho.iv-shared-lead-observed.v1";
const MAX_BYTES:u64=1024*1024;
const SCOPE:&str="At one declared nonzero signed terminal voltage, positive conductances have already been corrected for common background on the same path. Branch identity, matched state, stable locally linear responses and one common passive lead in every mask are attested by the caller. No instrument metrology or intrinsic lead estimate is independently verified. A second registered pair is reserved for separate validation; the triple is never an input.";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema:String, branch_ids:[String;3], voltage_v:f64, common_qualified_path:bool,
    singles_s:[Option<Band>;3], calibration_pair:[usize;2], pair_s:Option<Band>,
}

#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct Alternate { indices:[usize;2], band_s:Option<DBand> }

#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct Issue {
    schema:String, branch_ids:[String;3], voltage_v:f64, calibration_pair:[usize;2],
    status:String, resistance_ohm:Option<DBand>, triple_s:Option<DBand>, additive_s:Option<DBand>,
    alternate_pairs:[Alternate;2], missing_ordinals:Vec<usize>, scope:String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    schema:String,prediction_sha256:String,branch_ids:[String;3],voltage_v:f64,
    pair_indices:[usize;2],observed_s:Option<Band>,common_qualified_path:bool,
}

fn pair_ok([i,j]:[usize;2])->bool { i<j && j<3 }
fn pair(i:usize,j:usize)->[usize;2] { [i.min(j),i.max(j)] }
fn sorted_pair_tuple(p:[usize;2])->([usize;3],[[usize;2];2]) {
    let other=3-p[0]-p[1];
    ([p[0],p[1],other],[pair(p[0],other),pair(p[1],other)])
}

fn valid_ids(ids:&[String;3], v:f64)->bool {
    v.is_finite() && v!=0. && ids.iter().all(|s|!s.is_empty() && s.len()<=128 && s.trim()==s &&
        !s.chars().any(char::is_control)) && ids.iter().collect::<HashSet<_>>().len()==3
}

fn valid_directed(b:Option<DBand>)->bool {
    match b {
        None=>true,
        Some([lo,hi])=>lo.iter().chain(hi.iter()).all(|x|x.is_finite()) &&
            match (lo,hi){(Some(a),Some(b))=>a<=b,_=>true},
    }
}

fn issue(q:Query)->Result<Issue> {
    if q.schema!=QUERY || !valid_ids(&q.branch_ids,q.voltage_v) || !pair_ok(q.calibration_pair) {
        return Err("Invalid shared-lead query schema, identities, bias or pair roster".into());
    }
    let (order,other_pairs)=sorted_pair_tuple(q.calibration_pair);
    let pred=forecast_heterogeneous_shared_lead(order.map(|i|q.singles_s[i]),q.pair_s)?;
    let e=q.common_qualified_path;
    let status=if !e {"hold_path"} else {match pred.status {
        HeterogeneousLeadStatus::Projected=>"projected",
        HeterogeneousLeadStatus::MissingReadings=>"missing_readings",
        HeterogeneousLeadStatus::NonpositiveConductance=>"nonpositive_conductance",
        HeterogeneousLeadStatus::PairNotAboveSingles=>"pair_not_above_singles",
        HeterogeneousLeadStatus::PairAboveAdditive=>"pair_above_additive",
        HeterogeneousLeadStatus::ThirdBranchPole=>"third_branch_pole",
    }};
    let mut miss:Vec<_>=pred.missing_ordinals.into_iter().map(|i| if i<3 {order[i]} else {3}).collect();
    miss.sort_unstable();
    Ok(Issue {schema:ISSUED.into(),branch_ids:q.branch_ids,voltage_v:q.voltage_v,calibration_pair:q.calibration_pair,
        status:status.into(),resistance_ohm:if e {pred.resistance_ohm}else{None},
        triple_s:if e {pred.triple_s}else{None},additive_s:if e {pred.additive_s}else{None},
        alternate_pairs:[Alternate{indices:other_pairs[0],band_s:if e {pred.pair_ac_s}else{None}},
                         Alternate{indices:other_pairs[1],band_s:if e {pred.pair_bc_s}else{None}}],
        missing_ordinals:miss,scope:SCOPE.into()})
}

fn read_issue(path:&Path)->Result<(Issue,String)> {
    if !path.metadata()?.is_file(){return Err("Shared-lead issue must be a regular file".into());}
    let f=File::open(path)?;
    if !f.metadata()?.is_file(){return Err("Shared-lead issue must be a regular file".into());}
    let mut bytes=Vec::new();f.take(MAX_BYTES+1).read_to_end(&mut bytes)?;
    if bytes.len() as u64>MAX_BYTES{return Err("Shared-lead issue exceeds 1 MiB".into());}
    reject_numeric_underflow(&bytes)?;
    Ok((serde_json::from_slice(&bytes)?,format!("{:x}",Sha256::digest(&bytes))))
}

fn relation(p:Option<DBand>, o:Option<Band>)->&'static str {
    let Some([a,b])=o else {return "missing"};
    let Some([lo,hi])=p else {return "no_band"};
    if lo.is_some_and(|l|l>b)||hi.is_some_and(|h|h<a){return "disjoint";}
    match (lo,hi){
        (Some(l),Some(h))=>if l<=a&&b<=h {"contains"}else{"overlap"},
        _=>"unbounded",
    }
}

fn validate(i:Issue,digest:String,o:Observation)->Result<Value> {
    let legal_status=matches!(i.status.as_str(),"projected"|"missing_readings"|"nonpositive_conductance"|
        "pair_not_above_singles"|"pair_above_additive"|"third_branch_pole"|"hold_path");
    if i.schema!=ISSUED || o.schema!=OBSERVED || i.scope!=SCOPE || o.prediction_sha256!=digest || !legal_status
        || !valid_ids(&i.branch_ids,i.voltage_v) || i.branch_ids!=o.branch_ids || i.voltage_v!=o.voltage_v
        || !pair_ok(i.calibration_pair) || !pair_ok(o.pair_indices) || o.pair_indices==i.calibration_pair
        || [i.triple_s,i.resistance_ohm,i.additive_s,i.alternate_pairs[0].band_s,i.alternate_pairs[1].band_s].into_iter().any(|b|!valid_directed(b))
        || (i.status=="projected" && (i.triple_s.is_none() || i.resistance_ohm.is_none()))
        || o.observed_s.is_some_and(|[lo,hi]|!lo.is_finite()||!hi.is_finite()||lo>hi) {
        return Err("Shared-lead issued bytes, registered held pair or measured band mismatch".into());
    }
    if i.alternate_pairs.iter().map(|a|a.indices).collect::<Vec<_>>()!=sorted_pair_tuple(i.calibration_pair).1 {
        return Err("Shared-lead alternate-pair roster is not canonical".into());
    }
    let forecast=i.alternate_pairs.iter().find(|p|p.indices==o.pair_indices)
        .ok_or("Held shared-lead pair is not registered")?;
    let qualified=o.common_qualified_path && i.status=="projected";
    let band=if qualified {forecast.band_s}else{None};
    let r=relation(band,o.observed_s);
    let authority=match r {
        "disjoint"=>"withheld_pair_contradiction",
        "contains"|"overlap"=>"conditional_not_contradicted",
        _=>"hold_unvalidated",
    };
    Ok(json!({"schema":"clotho.iv-shared-lead-validated.v1","prediction_sha256":digest,
        "pair_indices":o.pair_indices,"relation":r,"target_authority":authority,"predicted_pair_s":band,
        "scope":"Outward interval comparison with a non-fit pair; no refit, no reuse as a target, and overlap does not certify the family. An applicable disjoint observation withholds the model's forecast authority. The digest binds bytes, not physical identity or time."}))
}

pub(super) fn run(opts:&HashMap<String,String>,scoring:bool)->Result<()> {
    if opts.keys().any(|k|k!="--input"&&k!="--out"&&(!scoring||k!="--prediction")){
        return Err("Unknown shared-lead option".into());
    }
    let path=Path::new(required(opts,"--input")?);
    let bytes=if scoring {
        let (i,d)=read_issue(Path::new(required(opts,"--prediction")?))?;
        serde_json::to_vec(&validate(i,d,read_json(path)?)?)?
    } else {serde_json::to_vec(&issue(read_json(path)?)?)?};
    create_file(Path::new(required(opts,"--out")?),&bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alternative_pair_names_survive_reordering_the_calibration() {
        let point=|v|Some([v,v]);
        let q=Query {schema:QUERY.into(),branch_ids:["a".into(),"b".into(),"c".into()],
            voltage_v:-0.125,common_qualified_path:true, singles_s:[point(1.0),point(2.0),point(4.0)],
            calibration_pair:[1,2],pair_s:point(6.0)};
        let i=issue(q).unwrap();
        assert_eq!(i.status,"projected");
        assert_eq!(i.triple_s,Some([Some(7.0);2]));
        assert_eq!(i.alternate_pairs[0].indices,[0,1]);
        assert_eq!(i.alternate_pairs[1].indices,[0,2]);
        assert_eq!(i.alternate_pairs[0].band_s,Some([Some(3.0);2]));
        let result=validate(i,"checked".into(),Observation {
            schema:OBSERVED.into(),prediction_sha256:"checked".into(),
            branch_ids:["a".into(),"b".into(),"c".into()],voltage_v:-0.125,
            pair_indices:[0,1],observed_s:point(3.0),common_qualified_path:true}).unwrap();
        assert_eq!(result["target_authority"],"conditional_not_contradicted");
    }

    #[test]
    fn relation_uses_safe_outer_endpoints_without_certifying_unbounded_bands() {
        assert_eq!(relation(Some([Some(1.0),None]),Some([0.25,0.5])),"disjoint");
        assert_eq!(relation(Some([Some(1.0),None]),Some([1.0,2.0])),"unbounded");
        assert_eq!(relation(Some([Some(1.0),Some(2.0)]),Some([1.0,2.0])),"contains");
        assert_eq!(relation(Some([Some(1.0),Some(2.0)]),Some([0.0,1.0])),"overlap");
    }
}
