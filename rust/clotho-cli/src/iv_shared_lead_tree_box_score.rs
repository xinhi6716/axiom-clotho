//! Held evaluation after a fixed-single, pair-box-only native forecast.
use super::{
    create_file, iv_shared_lead_tree_box_command::{issue, IssuedSupport, Query, ISSUED},
    iv_shared_lead_tree_command::valid_roster,
    iv_shared_lead_tree_score::{classify,read_frozen},
    repeat_endpoint_command::read_json, required, Result,
};
use serde::Deserialize;
use serde_json::{json,Value};
use sha2::{Digest,Sha256};
use std::{collections::HashMap,path::Path};

const OBSERVED:&str="clotho.iv-shared-lead-tree-box-observed.v1";
const SCORED:&str="clotho.iv-shared-lead-tree-box-scored.v1";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    schema:String,
    prediction_sha256:String,
    branch_ids:[String;3],
    voltage_v:f64,
    common_qualified_path:bool,
    triple_s:Option<[f64;2]>,
}

#[derive(Deserialize)]
struct Replay { schema:String, query:Query }

fn score(bytes:&[u8], o:Observation)->Result<Value> {
    let h=format!("{:x}",Sha256::digest(bytes));
    let r:Replay=serde_json::from_slice(bytes)?;
    if r.schema!=ISSUED || o.schema!=OBSERVED || o.prediction_sha256!=h
        || !valid_roster(&o.branch_ids,o.voltage_v) || r.query.branch_ids!=o.branch_ids
        || r.query.voltage_v.to_bits()!=o.voltage_v.to_bits()
        || o.triple_s.is_some_and(|[a,b]|!a.is_finite() || !b.is_finite() || a>b) {
        return Err("Frozen box forecast digest, held triple, or declared branch/bias mismatch".into());
    }
    let w=issue(r.query)?;
    if serde_json::to_vec(&w)?!=bytes { return Err("Frozen box forecast is not the canonical issued forecast".into()); }
    let b:IssuedSupport=serde_json::from_value(w)?;
    let relation=match (b.triple_lower_s,b.triple_upper_s,b.triple_lower_attained,b.triple_upper_attained,
        o.triple_s,o.common_qualified_path) {
        (Some(lo),Some(hi),Some(lc),Some(hc),Some(y),true)=>classify(lo,hi,lc,hc,y),
        _=>"hold_unvalidated",
    };
    let authority=match relation {
        "below_support"|"above_support"=>"withheld_triple_contradiction",
        "intersects_support"=>"conditional_not_contradicted",
        _=>"hold_unvalidated",
    };
    Ok(json!({"schema":SCORED,"prediction_sha256":h,"relation":relation,"target_authority":authority,
        "observed_triple_s":o.triple_s,
        "scope":"Compared only a held triple with the conditional projection under fixed singles and hard pair bounds. No label enters inference or calibration; intersection is not physical validation or a guarantee of simultaneous missing-pair support. Digest binds bytes, not time or physical provenance."}))
}

pub(super) fn run(opts:&HashMap<String,String>)->Result<()> {
    if opts.keys().any(|k|k!="--input"&&k!="--out"&&k!="--prediction") {
        return Err("Unknown shared-lead tree box scoring option".into());
    }
    let p=read_frozen(Path::new(required(opts,"--prediction")?))?;
    let o=read_json(Path::new(required(opts,"--input")?))?;
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec(&score(&p,o)?)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn held_lower_open_boundary_and_tampered_canonical_bytes() {
        let q:Query=serde_json::from_value(json!({
            "schema":"clotho.iv-shared-lead-tree-box-query.v1","mode":"two_pairs",
            "branch_ids":["A","B","C"],"voltage_v":0.125,"common_qualified_path":true,
            "singles_s":[1.,2.,1.],"pairs_s":[[2.5,3.],[2.,2.],null]
        })).unwrap();
        let mut f=issue(q).unwrap();
        let bytes=serde_json::to_vec(&f).unwrap();
        let o=|b:&[u8],x:f64| Observation{schema:OBSERVED.into(),prediction_sha256:format!("{:x}",Sha256::digest(b)),
            branch_ids:["A".into(),"B".into(),"C".into()],voltage_v:0.125,common_qualified_path:true,triple_s:Some([x,x])};
        assert_eq!(score(&bytes,o(&bytes,3.)).unwrap()["relation"],"below_support");
        assert_eq!(score(&bytes,o(&bytes,4.)).unwrap()["relation"],"intersects_support");
        f["triple_lower_attained"]=json!(true);
        let altered=serde_json::to_vec(&f).unwrap();
        assert!(score(&altered,o(&altered,3.)).is_err());
    }
}
