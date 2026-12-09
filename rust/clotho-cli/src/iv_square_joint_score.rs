//! Exact held scores of immutable registered-geometry forecasts.
use super::{create_file,iv_square_joint_command::{Mode,Query},iv_shared_lead_tree_score::read_frozen,
    repeat_endpoint_command::read_json,required,Result};
use clotho_core::iv_fourth_square_fixed_current::joint::{HeldVoltageBand,JointStatus,OffsetRange};
use clotho_core::iv_fourth_square_paired_density::PairedDensityObservation;
use serde::Deserialize;
use serde_json::{json,Value};
use sha2::{Digest,Sha256};
use std::{collections::HashMap,path::Path};

#[derive(Deserialize)]
struct Replay {schema:String,query:Value}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Held {
    schema:String,prediction_sha256:String,case_id:String,held_side:f64,common_qualified_path:bool,
    readings:Option<Vec<Reading>>,voltage_v:Option<[f64;2]>,current_a:Option<f64>,actual_density:Option<f64>,paired:Option<PairedBand>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Reading {id:String,current_a:f64,voltage_v:[f64;2]}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PairedBand {
    first_v:Option<[f64;2]>,second_v:Option<[f64;2]>,gap_v:Option<[f64;2]>,
    first_power_w:Option<[f64;2]>,second_power_w:Option<[f64;2]>,gap_power_w:Option<[f64;2]>,
}

fn valid(b:[f64;2])->bool {b[0].is_finite()&&b[1].is_finite()&&b[0]<=b[1]}
fn matches(x:Option<f64>,y:f64)->bool {x.map(f64::to_bits)==Some(y.to_bits())}
fn score(bytes:&[u8],h:Held,m:Mode)->Result<Value>{
    let hash=format!("{:x}",Sha256::digest(bytes));
    let r:Replay=serde_json::from_slice(bytes)?;
    if r.schema!=m.schema("issued")||h.schema!=m.schema("observed")||h.prediction_sha256!=hash {
        return Err("Wrong registered-square schema or fingerprint".into());
    }
    let q=Query::decode(m,r.query)?;
    let (id,side)=q.identity();
    if h.case_id!=id || h.held_side.to_bits()!=side.to_bits(){return Err("Held case or side differs from registered issue".into());}
    if serde_json::to_vec(&q.issue()?)?!=bytes{return Err("Expected canonical original registered-square prediction".into());}
    let result=match &q {
        Query::Joint(j) if h.voltage_v.is_none()&&h.current_a.is_none()&&h.actual_density.is_none()&&h.paired.is_none()=>{
            let rows=h.readings.ok_or("The complete held roster is required")?;
            let issue=j.registered()?;
            if rows.len()!=issue.targets().len() {return Err("Held roster length differs".into());}
            let rows=rows.into_iter().map(|t|HeldVoltageBand{id:t.id,current_a:t.current_a,voltage_v:t.voltage_v}).collect::<Vec<_>>();
            for (r,t) in rows.iter().zip(issue.targets()){
                if r.id!=t.id||r.current_a.to_bits()!=t.current_a.to_bits()||!valid(r.voltage_v){return Err("Wrong held roster ID, signed current, order, or voltage band".into());}
            }
            if !h.common_qualified_path||!j.qualified(){json!({"relation":"hold_path","joint_shared_delta_certified":false})}
            else {
                let s=issue.score(&rows)?;
                let relation=match s.status{JointStatus::Witnessed=>"witnessed",JointStatus::Excluded=>"excluded",JointStatus::Hold=>"hold"};
                let co=s.status==JointStatus::Witnessed;
                let ranges=|x:Vec<OffsetRange>| x.into_iter().map(|r|json!({"lower":r.lower,"upper":r.upper,
                    "lower_included":r.lower_included,"upper_included":r.upper_included})).collect::<Vec<_>>();
                json!({"relation":relation,"joint_shared_delta_certified":co,"witnessed_delta":ranges(s.witnessed_delta),
                    "unresolved_delta":ranges(s.unresolved_delta),"missing_coverage_delta":ranges(s.missing_coverage_delta),
                    "missing_coverage_width":s.missing_coverage_width})
            }
        }
        Query::Registered(c) if h.readings.is_none()&&h.actual_density.is_none()&&h.paired.is_none()&&matches(h.current_a,c.target())=>{
            let b=h.voltage_v.filter(|b|valid(*b)).ok_or("Finite held voltage band required")?;
            let status=if h.common_qualified_path {c.forecast()?.accepts_held_band(b)?}else{None};
            json!({"relation":match status{Some(true)=>"forecast_contained_in_held_band",Some(false)=>"outside_support",None=>"hold_or_partial_overlap"},"voltage_v":b})
        }
        Query::Curvature(c) if h.readings.is_none()&&h.current_a.is_none()&&h.paired.is_none()&&matches(h.actual_density,c.density())=>{
            let b=h.voltage_v.filter(|b|valid(*b)).ok_or("Finite held voltage band required")?;
            let status=if h.common_qualified_path {c.forecast()?.score_held_band(b)?}else{None};
            json!({"relation":match status{Some(true)=>"intersects_support",Some(false)=>"outside_support",None=>"hold"},"voltage_v":b})
        }
        Query::Paired(p) if h.readings.is_none()&&h.voltage_v.is_none()&&matches(h.actual_density,p.density())
            && h.current_a.map(f64::to_bits)==p.target().map(f64::to_bits)=>{
            let b=h.paired.ok_or("Paired held bands are required")?;
            let bands=[b.first_v,b.second_v,b.gap_v,b.first_power_w,b.second_power_w,b.gap_power_w];
            if bands.iter().all(Option::is_none)||bands.into_iter().flatten().any(|b|!valid(b)){return Err("Nonempty finite ordered paired held bands required".into());}
            let o=PairedDensityObservation{first_v:b.first_v,second_v:b.second_v,gap_v:b.gap_v,
                first_power_w:b.first_power_w,second_power_w:b.second_power_w,gap_power_w:b.gap_power_w};
            let status=if h.common_qualified_path{p.forecast()?.score(&o)?}else{None};
            json!({"relation":match status{Some(true)=>"same_pair_witnessed",Some(false)=>"outside_joint_support",None=>"hold"},"scored_signed_density":p.density(),"scored_current_a":p.target()})
        }
        _=>return Err("Held fields do not match the issued current, density, or curve scope".into()),
    };
    Ok(json!({"schema":m.schema("scored"),"prediction_sha256":hash,"case_id":id,"held_side":side,"score":result,
        "scope":"Exact check against issued inputs with held values excluded from fitting. SHA256 binds bytes, not acquisition chronology or metrology qualification."}))
}
pub(super) fn run(opts:&HashMap<String,String>,m:Mode)->Result<()>{
    if opts.keys().any(|k|k!="--input"&&k!="--out"&&k!="--prediction"){return Err("Unknown registered square scoring option".into());}
    let bytes=read_frozen(Path::new(required(opts,"--prediction")?))?;
    let h=read_json(Path::new(required(opts,"--input")?))?;
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec(&score(&bytes,h,m)?)?)
}
