//! Compare prospective reference operators without candidate or target outcomes.
use super::{create_file, iv_shared_lead_tree_score::read_frozen,
    iv_square_transfer_command::valid_id, required, Result};
use clotho_core::iv_range_aperture_contrast::{
    ApertureTimeAtom, reference::design::{rank_reference_apertures, ReferenceCandidate},
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{collections::{BTreeSet,HashMap}, path::Path};

const QUERY:&str="clotho.iv-reference-aperture-design-query.v1";
#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct Request {
    schema:String,
    endpoint_times_s:[f64;2],
    same_endpoint_zero_v:f64,
    rate_v_per_s:Option<f64>,
    assumptions_qualified:bool,
    first:Operator,
    second:Operator,
    candidates:Vec<Candidate>,
}

#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct Atom {time_s:f64,weight:u32}

#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct Operator {id:String,atoms:Vec<Atom>}

#[derive(Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
struct Candidate {
    operator:Operator,
    independent_of_targets:bool,
    symmetric_read_error_v:Option<f64>,
}

impl Operator {
    fn to_core(&self)->Vec<ApertureTimeAtom> {
        self.atoms.iter().map(|a|ApertureTimeAtom{time_s:a.time_s,weight:a.weight}).collect()
    }
}

pub(super) fn run(opts:&HashMap<String,String>)->Result<()> {
    if opts.keys().any(|k| !matches!(k.as_str(),"--input"|"--out")) {
        return Err("Unknown finite reference design option".into());
    }
    let q:Request=serde_json::from_slice(&read_frozen(Path::new(required(opts,"--input")?))?)?;
    let mut seen=BTreeSet::new();
    let ids=[q.first.id.as_str(),q.second.id.as_str()].into_iter()
        .chain(q.candidates.iter().map(|c|c.operator.id.as_str()));
    if q.schema!=QUERY || q.candidates.is_empty() || q.candidates.len()>32
        || ids.into_iter().any(|id| !valid_id(id) || !seen.insert(id)) {
        return Err("Expected design schema, distinct operator IDs and 1..32 candidates".into());
    }
    let atoms:Vec<_>=q.candidates.iter().map(|c|c.operator.to_core()).collect();
    let bank:Vec<_>=q.candidates.iter().zip(&atoms).map(|(c,atoms)|ReferenceCandidate{
        id:&c.operator.id,atoms,symmetric_read_error_v:c.symmetric_read_error_v,
    }).collect();
    let qualified=q.assumptions_qualified && q.candidates.iter().all(|c|c.independent_of_targets);
    let plan=rank_reference_apertures(&q.first.to_core(),&q.second.to_core(),
        q.endpoint_times_s,q.same_endpoint_zero_v,q.rate_v_per_s,qualified,&bank)?;
    let candidates:Vec<_>=plan.candidates().iter().map(|c|json!({
        "id":c.id(),"worst_width_cf":c.worst_width_cf(),"contrast_at_worst_cf":c.bounds_at_worst_cf(),
        "attained_reference_at_worst_cf":c.attained_reference_cf(),"witness_paths_cf":c.witness_paths_cf(),
    })).collect();
    let out=json!({"schema":"clotho.iv-reference-aperture-designed.v1","query":q,
        "status":plan.status(),"winner_id":plan.winner_id(),"tied_best_ids":plan.tied_best_ids(),
        "unconditioned_width_cf":plan.unconditioned_width_cf(),"candidates":candidates,
        "scope":"Finite-operator design only: under equal pinned endpoints and symmetric hard errors, score worst-case remaining width across all possible reference reports. The worst section's central report is hypothetical and not an observed voltage. A plan does not show that the endpoint evidence or newly chosen reference was available before either target. Retrospective bracketing is not live evidence."});
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec(&out)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_short_seventh_joint_command::tests::Temp;
    use serde_json::Value;

    fn query()->Value {
        let op=|id:&str,times:&[f64]|json!({"id":id,"atoms":times.iter().map(|t|
            json!({"time_s":t,"weight":1})).collect::<Vec<_>>()});
        json!({"schema":QUERY,"endpoint_times_s":[0.,1.],"same_endpoint_zero_v":2.,
            "rate_v_per_s":1.,"assumptions_qualified":true,"first":op("first",&[0.5]),
            "second":op("second",&[0.,1.]),"candidates":[
              {"operator":op("B",&[0.5]),"independent_of_targets":true,"symmetric_read_error_v":0.},
              {"operator":op("A",&[0.25,0.75]),"independent_of_targets":true,"symmetric_read_error_v":0.}
            ]})
    }

    #[test]
    fn same_centroid_operators_can_have_distinct_minimax_widths() {
        let t=Temp::new();t.write("design",&query());
        run(&t.opts(&[("--input","design"),("--out","result")])).unwrap();
        let out=t.read("result");
        assert_eq!(out["status"],"issued");
        assert_eq!(out["winner_id"],"B");
        let c=out["candidates"].as_array().unwrap();
        assert_eq!(c.len(),2);assert_eq!(c[0]["id"],"A");assert_eq!(c[1]["id"],"B");
        assert_ne!(c[0]["worst_width_cf"],c[1]["worst_width_cf"]);
        assert_eq!(c[0]["witness_paths_cf"].as_array().unwrap().len(),2);
    }

    #[test]
    fn measured_candidate_values_and_target_aliases_cannot_leak() {
        let t=Temp::new();let mut q=query();
        q["candidates"][0]["mean_v"]=json!([2.,2.]);t.write("forecast",&q);
        let opts=t.opts(&[("--input","forecast"),("--out","result")]);
        assert!(run(&opts).is_err() && !t.0.join("result").exists());
        let mut q=query();q["candidates"][0]["operator"]["id"]=q["first"]["id"].clone();
        t.write("forecast",&q);
        assert!(run(&opts).is_err() && !t.0.join("result").exists());
        let mut q=query();q["candidates"][0]["symmetric_read_error_v"]=Value::Null;
        t.write("forecast",&q);run(&opts).unwrap();
        let out=t.read("result");
        assert_eq!(out["status"],"missing_reference_error");
        assert!(out["winner_id"].is_null() && out["candidates"].as_array().unwrap().is_empty());
    }
}
