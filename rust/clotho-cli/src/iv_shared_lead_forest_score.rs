//! Separate held-triple evaluation. Exact orientation unions and conservative
//! outer hulls have different evidential meanings.
use super::{
    create_file, iv_shared_lead_forest_command::{issue,Query,ISSUED},
    iv_shared_lead_tree_command::{valid_roster,Directed},
    iv_shared_lead_tree_score::{classify,read_frozen},
    repeat_endpoint_command::read_json, required, Result,
};
use serde::Deserialize;
use serde_json::{json,Value};
use sha2::{Digest,Sha256};
use std::{collections::HashMap,path::Path};

const OBSERVED:&str="clotho.iv-shared-lead-forest-observed.v1";
const SCORED:&str="clotho.iv-shared-lead-forest-scored.v1";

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
struct Replay {schema:String, query:Query}
#[derive(Deserialize)]
struct Shape {mode:String, orientations:[Option<Row>;3]}
#[derive(Deserialize)]
struct Row {
    lower_s:Option<Directed>,
    upper_s:Option<Directed>,
    lower_attained:Option<bool>,
    upper_attained:Option<bool>,
    outer_s:Directed,
}

fn relation(shape:Shape,y:[f64;2])->Result<(&'static str,&'static str,[bool;3])> {
    let mut mark=[false;3];
    let mut any=false;
    let fixed=shape.mode=="fixed";
    for (j,s) in shape.orientations.into_iter().enumerate() {
        let Some(s)=s else { continue };
        any=true;
        mark[j]=if fixed {
            match (s.lower_s,s.upper_s,s.lower_attained,s.upper_attained) {
                (Some(lo),Some(hi),Some(lc),Some(hc)) => classify(lo,hi,lc,hc,y)=="intersects_support",
                _=>return Err("Canonical fixed forecast is missing exact endpoint information".into()),
            }
        } else {
            let [lo,hi]=s.outer_s;
            !lo.is_some_and(|v|y[1]<v) && !hi.is_some_and(|v|y[0]>v)
        };
    }
    Ok(if !any { ("hold_unvalidated","hold_unvalidated",mark) }
        else if mark.contains(&true) {
            if fixed { ("intersects_support","conditional_not_contradicted",mark) }
            else { ("outer_overlap_unresolved","hold_unvalidated",mark) }
        } else if fixed { ("outside_support","withheld_triple_contradiction",mark) }
        else { ("certified_outer_exclusion","withheld_triple_contradiction",mark) })
}

fn score(bytes:&[u8],o:Observation)->Result<Value> {
    let hash=format!("{:x}",Sha256::digest(bytes));
    let replay:Replay=serde_json::from_slice(bytes)?;
    if replay.schema!=ISSUED || o.schema!=OBSERVED || o.prediction_sha256!=hash
        || !valid_roster(&o.branch_ids,o.voltage_v) || replay.query.branch_ids!=o.branch_ids
        || replay.query.voltage_v.to_bits()!=o.voltage_v.to_bits()
        || o.triple_s.is_some_and(|[a,b]|!a.is_finite() || !b.is_finite() || a>b) {
        return Err("Frozen forest forecast digest, held triple, or branch/bias mismatch".into());
    }
    let canonical=issue(replay.query)?;
    if serde_json::to_vec(&canonical)?!=bytes {
        return Err("Frozen forest forecast is not the canonical issued forecast".into());
    }
    let (status,authority,marked)=match (o.common_qualified_path,o.triple_s) {
        (true,Some(y))=>relation(serde_json::from_value(canonical)?,y)?,
        _=>("hold_unvalidated","hold_unvalidated",[false;3]),
    };
    Ok(json!({"schema":SCORED,"prediction_sha256":hash,"relation":status,"target_authority":authority,
        "overlapping_orientations":marked,"observed_triple_s":o.triple_s,
        "scope":"Fixed trunk tests the exact union without filling gaps; slab mode can certify exclusion, not held-target compatibility from outer overlap. Any sampled trunk witness in a slab forecast concerns calibration inputs only. Digest binds issued bytes, not measured lineage or time."}))
}

pub(super) fn run(opts:&HashMap<String,String>)->Result<()> {
    if opts.keys().any(|k|k!="--input" && k!="--prediction" && k!="--out") {
        return Err("Unknown shared-lead forest scoring option".into());
    }
    let p=read_frozen(Path::new(required(opts,"--prediction")?))?;
    let o=read_json(Path::new(required(opts,"--input")?))?;
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec(&score(&p,o)?)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_union_does_not_fill_a_gap_and_outer_overlap_does_not_certify() {
        let r=|a,b,lc|Row{lower_s:Some([Some(a);2]),upper_s:Some([Some(b);2]),
            lower_attained:Some(lc),upper_attained:Some(true),outer_s:[Some(a),Some(b)]};
        let shape=|mode:&str|Shape{mode:mode.into(),orientations:[Some(r(1.,2.,false)),Some(r(4.,5.,true)),None]};
        assert_eq!(relation(shape("fixed"),[3.,3.]).unwrap().0,"outside_support");
        assert_eq!(relation(shape("fixed"),[1.,1.]).unwrap().0,"outside_support");
        assert_eq!(relation(shape("fixed"),[4.,4.]).unwrap().0,"intersects_support");
        assert_eq!(relation(shape("slab"),[4.,4.]).unwrap().0,"outer_overlap_unresolved");
        assert_eq!(relation(shape("slab"),[3.,3.]).unwrap().0,"certified_outer_exclusion");
    }
}
