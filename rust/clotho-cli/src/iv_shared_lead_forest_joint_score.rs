//! Held pair and triple must share one circuit satisfying the fixed-trunk calibration packet.
use super::{
    create_file, iv_shared_lead_forest_command::{issue, Query, ISSUED},
    iv_shared_lead_tree_score::read_frozen, repeat_endpoint_command::read_json,
    required, Result,
};
use serde::Deserialize;
use serde_json::{json,Value};
use sha2::{Digest,Sha256};
use std::{collections::HashMap,path::Path};

const OBSERVED:&str="clotho.iv-shared-lead-forest-joint-observed.v1";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    schema: String,
    prediction_sha256: String,
    branch_ids: [String;3],
    voltage_v: f64,
    common_qualified_path: bool,
    pair_slot: usize,
    pair_s: Option<[f64;2]>,
    triple_s: Option<[f64;2]>,
}
#[derive(Deserialize)]
struct Frozen {
    schema: String,
    query: Query,
}

fn score(bytes: &[u8], o: Observation) -> Result<Value> {
    let hash = format!("{:x}",Sha256::digest(bytes));
    let r: Frozen = serde_json::from_slice(bytes)?;
    if r.schema != ISSUED || o.schema != OBSERVED || o.prediction_sha256 != hash
        || r.query.branch_ids != o.branch_ids || r.query.voltage_v.to_bits()!=o.voltage_v.to_bits()
        || r.query.omitted_pair()!=Some(o.pair_slot)
        || o.pair_s.iter().chain(o.triple_s.iter()).any(|[a,b]|
            !a.is_finite() || !b.is_finite() || *a<=0. || a>b)
    {
        return Err("Invalid digest, ordered branch and bias binding, omitted pair, or held readings".into());
    }
    if serde_json::to_vec(&issue(r.query.clone())?)? != bytes {
        return Err("Expected canonical fixed-trunk forecast bytes".into());
    }
    let mut out=json!({"schema":"clotho.iv-shared-lead-forest-joint-scored.v1",
        "prediction_sha256":hash,"pair_slot":o.pair_slot,"observed_pair_s":o.pair_s,
        "observed_triple_s":o.triple_s,"relation":"hold_unvalidated",
        "star_joint_compatible":null,"orientations":[null,null,null],
        "scope":"Independent held pair and triple share the same circuit witness or fail jointly. No refit or inferences about actual wiring, causal mechanism, or acquisition chronology."});
    if let (true,Some(p),Some(t),Some(f)) = (o.common_qualified_path,o.pair_s,o.triple_s,r.query.freeze_for_joint()?) {
        let s = f.score(p,t)?;
        let eligible = s.orientations.iter().any(|a| a.calibration_compatible);
        let joint = s.orientations.iter().any(|a| a.joint_witness.is_some());
        out["relation"] = json!(if joint {"joint_intersects_support"} else if eligible {"joint_outside_support"} else {"hold_incompatible_calibration"});
        out["star_joint_compatible"] = json!(s.star_joint_compatible);
        out["orientations"] = json!(s.orientations.map(|a| json!({
            "calibration_compatible":a.calibration_compatible,"pair_compatible":a.pair_compatible,
            "triple_compatible":a.triple_compatible,"joint_pair_s":a.joint_pair_s,"joint_witness":a.joint_witness.map(|w|json!({
                "singleton_downstream_s":w.singleton_downstream_s,
                "nested_downstream_s":w.nested_downstream_s,
                "triple_terminal_s":w.triple_terminal_s,
            })),
        })));
    }
    Ok(out)
}

pub(super) fn run(opts:&HashMap<String,String>)->Result<()> {
    if opts.keys().any(|x| x!="--input" && x!="--prediction" && x!="--out") {
        return Err("Unknown joint forest scoring option".into());
    }
    let b=read_frozen(Path::new(required(opts,"--prediction")?))?;
    let o=read_json(Path::new(required(opts,"--input")?))?;
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec(&score(&b,o)?)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn separate_marginal_hits_cannot_validate_one_circuit() {
        let q:Query=serde_json::from_value(json!({"schema":"clotho.iv-shared-lead-forest-query.v1",
            "branch_ids":["A","B","C"],"voltage_v":0.125,"common_qualified_path":true,
            "singles_s":[[1.,1.],[1.,1.],[1.,1.]],"pairs_s":[[2.,2.],[2.,2.],null],"trunk_ohm":0.
        })).unwrap();
        let b=serde_json::to_vec(&issue(q).unwrap()).unwrap();
        let y=|t|Observation{schema:OBSERVED.into(),prediction_sha256:format!("{:x}",Sha256::digest(&b)),
            branch_ids:["A".into(),"B".into(),"C".into()],voltage_v:0.125,common_qualified_path:true,
            pair_slot:2,pair_s:Some([1.25,1.25]),triple_s:Some([t,t])};
        let miss=score(&b,y(2.75)).unwrap();
        assert_eq!(miss["relation"],"joint_outside_support");
        assert_eq!(miss["orientations"][2]["pair_compatible"],true);
        assert_eq!(miss["orientations"][2]["triple_compatible"],true);
        assert_eq!(score(&b,y(2.25)).unwrap()["relation"],"joint_intersects_support");
    }
}
