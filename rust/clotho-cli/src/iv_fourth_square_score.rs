//! Held measurements are separate, canonically bound, and never enter fit.
use super::{
    create_file,iv_fourth_square_command::{Mode,Query},iv_shared_lead_tree_score::read_frozen,
    repeat_endpoint_command::read_json,required,Result,
};
use serde::Deserialize;
use serde_json::{json,Value};
use sha2::{Digest,Sha256};
use std::{collections::{HashMap,HashSet},path::Path};

#[derive(Deserialize)]
struct Replay {schema:String,query:Value}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Held {
    schema:String,prediction_sha256:String,case_id:String,held_side:f64,common_qualified_path:bool,
    readings:Option<Vec<Knot>>,
    voltage_v:Option<[f64;2]>,
    /// Optional independently withheld source square; not a target-geometry score.
    source_slot:Option<usize>,
    source_query_v:Option<[Option<[f64;2]>;3]>,
    conductance_s:Option<[[f64;2];2]>,
    held_cubic:Option<[f64;2]>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Knot {current_a:f64,voltage_v:[f64;2]}

fn relation(s:Option<bool>)->&'static str {
    match s {Some(true)=>"intersects_support",Some(false)=>"outside_support",None=>"hold_unvalidated"}
}
fn valid(b:[f64;2])->bool {b[0].is_finite()&&b[1].is_finite()&&b[0]<=b[1]}

fn score(bytes:&[u8],h:Held,m:Mode)->Result<Value> {
    let hash=format!("{:x}",Sha256::digest(bytes));
    let replay:Replay=serde_json::from_slice(bytes)?;
    if h.schema!=m.schema("observed") || replay.schema!=m.schema("issued") || h.prediction_sha256!=hash {
        return Err("Wrong fourth-geometry schema or forecast fingerprint".into());
    }
    let q=Query::from_value(m,replay.query)?;
    let (id,side)=q.identity();
    if h.case_id!=id||h.held_side.to_bits()!=side.to_bits(){
        return Err("Held geometry identity differs from issued query".into());
    }
    if serde_json::to_vec(&q.issue()?)?!=bytes {
        return Err("Expected canonical originally issued fourth-geometry bytes".into());
    }
    let provenance=json!({"schema":m.schema("scored"),"prediction_sha256":hash,
        "case_id":id,"held_side":side,"scope":"Predictions use frozen inputs, not held labels. A digest binds bytes, not acquisition chronology or measured state."});
    let mut out=provenance;
    match m {
        Mode::Fixed if h.voltage_v.is_none()&&h.conductance_s.is_none()&&h.source_slot.is_none()&&h.source_query_v.is_none()&&h.held_cubic.is_none()=>{
            let rows=h.readings.unwrap_or_default();
            if rows.len()>96 {return Err("Too many held current knots".into());}
            let mut keys=HashSet::new();
            let mut scored=Vec::with_capacity(rows.len());
            let mut rejected=false;
            let mut untallied=false;
            for row in rows {
                if !keys.insert(row.current_a.to_bits())||!valid(row.voltage_v) {
                    return Err("Held current knots must be unique, with finite ordered voltage bands".into());
                }
                let s=q.held_fixed(row.current_a,row.voltage_v)?;
                let s=if h.common_qualified_path{s}else{None};
                if s==Some(false){rejected=true;}
                if s.is_none(){untallied=true;}
                scored.push(json!({"current_a":row.current_a,"voltage_v":row.voltage_v,"relation":relation(s)}));
            }
            out["readings"]=json!(scored);
            out["relation"]=json!(if rejected {"outside_support"} else if untallied||scored.is_empty() {"hold_unvalidated"} else {"marginal_intersections_only"});
            out["joint_shared_delta_certified"]=json!(false);
        }
        Mode::Sparse if h.readings.is_none()&&h.conductance_s.is_none()&&h.held_cubic.is_none()=>{
            if h.source_slot.is_some_and(|i|i>=3 || h.voltage_v.is_none()) {
                return Err("A separately held source square needs one valid slot and voltage band".into());
            }
            if h.source_query_v.is_some() && (h.source_slot.is_some() || h.voltage_v.is_some()) {
                return Err("A joint source check must not consume a separate held target".into());
            }
            let s=if let Some(src)=h.source_query_v {q.held_source_queries(src)?}
                else if let Some(b)=h.voltage_v {q.held_sparse(b,h.source_slot)?} else {None};
            out["relation"]=json!(relation(if h.common_qualified_path{s}else{None}));
            out["source_slot"]=json!(h.source_slot);
            out["observed_source_query_v"]=json!(h.source_query_v);
            out["observed_voltage_v"]=json!(h.voltage_v);
        }
        Mode::Cubic if h.readings.is_none()&&h.voltage_v.is_none()&&h.source_slot.is_none()&&h.source_query_v.is_none()&&h.conductance_s.is_none()=>{
            let s=if let Some(b)=h.held_cubic {q.held_cubic(b)?}else{None};
            out["relation"]=json!(relation(if h.common_qualified_path{s}else{None}));
            out["observed_held_cubic"]=json!(h.held_cubic);
        }
        Mode::State if h.readings.is_none()&&h.voltage_v.is_none()&&h.source_slot.is_none()&&h.source_query_v.is_none()&&h.held_cubic.is_none()=>{
            let s=if let Some(b)=h.conductance_s {q.held_state(b)?}else{None};
            out["relation"]=json!(relation(if h.common_qualified_path{s}else{None}));
            out["observed_conductance_s"]=json!(h.conductance_s);
        }
        _=>return Err("Wrong held target fields for this fourth square forecast".into()),
    }
    Ok(out)
}

pub(super) fn run(opts:&HashMap<String,String>,mode:Mode)->Result<()> {
    if opts.keys().any(|k|k!="--input"&&k!="--prediction"&&k!="--out") {
        return Err("Unknown fourth-geometry scoring option".into());
    }
    let bytes=read_frozen(Path::new(required(opts,"--prediction")?))?;
    let h=read_json(Path::new(required(opts,"--input")?))?;
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec(&score(&bytes,h,mode)?)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn scoring_checks_artifact_identity_and_never_claims_a_joint_trajectory() {
        let m=Mode::Fixed;
        let q=Query::from_value(m,json!({
            "schema":m.schema("query"),"case_id":"d","common_qualified_path":true,
            "held_side":3,"held_current_a":[1,2],"delta":[0,0],
            "sweeps":[{"side":1,"current_a":[0,16],"voltage_v":[0,16],"interpolate":[true]},
                {"side":2,"current_a":[0,16],"voltage_v":[0,16],"interpolate":[true]},
                {"side":4,"current_a":[0,16],"voltage_v":[0,16],"interpolate":[true]}]
        })).unwrap();
        let b=serde_json::to_vec(&q.issue().unwrap()).unwrap();
        let hash=format!("{:x}",Sha256::digest(&b));
        let mk=|current| Held {schema:m.schema("observed"),prediction_sha256:hash.clone(),case_id:"d".into(),
            held_side:3.,common_qualified_path:true,readings:Some(vec![Knot{current_a:current,voltage_v:[1.,1.]}]),
            voltage_v:None, source_slot:None, source_query_v:None, conductance_s:None, held_cubic:None};
        let v=score(&b,mk(1.),m).unwrap();
        assert_eq!(v["relation"],"marginal_intersections_only");
        assert_eq!(v["joint_shared_delta_certified"],false);
        assert_eq!(score(&b,mk(2.),m).unwrap()["relation"],"outside_support");
        assert!(score(&b,mk(3.),m).is_err());
    }
}
