//! Replay the frozen range bridge and assess both original held bands together.
use super::{
    create_file, iv_joint_lead_plan::Plane, iv_shared_lead_tree_score::read_frozen,
    iv_short_range_bridge_command::{present,HeldShort,HeldSize,Query,ISSUED,TIME_ISSUED,RAW_TIME_ISSUED}, required, Result,
};
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest,Sha256};
use std::{collections::HashMap,path::Path};

const OBSERVED:&str="clotho.iv-short-range-bridge-observed.v1";
const SCORED:&str="clotho.iv-short-range-bridge-scored.v1";
const TIME_OBSERVED:&str="clotho.iv-short-range-bridge-observed.v2";
const TIME_SCORED:&str="clotho.iv-short-range-bridge-scored.v2";
const RAW_TIME_OBSERVED:&str="clotho.iv-short-range-bridge-observed.v3";
const RAW_TIME_SCORED:&str="clotho.iv-short-range-bridge-scored.v3";

#[derive(Deserialize)]
struct Frozen{schema:String,query:Query}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Held {
    schema:String,
    case_id:String,
    plane:Plane,
    prediction_sha256:String,
    bridge_id:String,
    #[serde(default, deserialize_with="present")]
    epoch_times_s:Option<[f64;2]>,
    #[serde(default, deserialize_with="present")]
    reference_id:Option<String>,
    still_qualified:bool,
    held_size:HeldSize,
    held_short:HeldShort,
    single_terminal_v:[f64;2],
    array_terminal_v:[f64;2],
    short_voltage_v:[f64;2],
}

pub(super) fn run(opts:&HashMap<String,String>)->Result<()> {
    if opts.keys().any(|k| k!="--input" && k!="--out" && k!="--prediction") {
        return Err("Unknown SHORT range bridge score option".into());
    }
    let raw=read_frozen(Path::new(required(opts,"--prediction")?))?;
    let obs=read_frozen(Path::new(required(opts,"--input")?))?;
    create_file(Path::new(required(opts,"--out")?),&score_bytes(&raw,&obs)?)
}

pub(super) fn score_bytes(raw:&[u8],obs:&[u8])->Result<Vec<u8>> {
    let f:Frozen=serde_json::from_slice(raw)?;
    let h:Held=serde_json::from_slice(obs)?;
    let epochs=f.query.time_epochs();
    let timed=epochs.is_some();
    let raw_reference=f.query.raw_reference_id();
    let (issued_schema,observed_schema,scored_schema)=if raw_reference.is_some(){
        (RAW_TIME_ISSUED,RAW_TIME_OBSERVED,RAW_TIME_SCORED)
    }else if timed{(TIME_ISSUED,TIME_OBSERVED,TIME_SCORED)}
    else{(ISSUED,OBSERVED,SCORED)};
    if f.schema!=issued_schema || h.schema!=observed_schema
        || h.prediction_sha256!=format!("{:x}",Sha256::digest(raw)){
        return Err("Wrong SHORT range bridge schema or prediction SHA-256".into());
    }
    if f.query.case_id!=h.case_id || f.query.plane!=h.plane || f.query.bridge_id()!=h.bridge_id
        || !f.query.held_size.same_as(&h.held_size) || !f.query.held_short.same_as(&h.held_short){
        return Err("Wrong range bridge ID, measurement identity, or registered held operator and range".into());
    }
    if epochs.map(|t|t.map(f64::to_bits))!=h.epoch_times_s.map(|t|t.map(f64::to_bits)) {
        return Err("Observed epoch times must match the frozen time-bridge registration".into());
    }
    if raw_reference!=h.reference_id.as_deref() {
        return Err("Observed four-read reference must match the frozen independent reference ID".into());
    }
    let (canonical,p)=f.query.build()?;
    if canonical!=raw{return Err("Expected original frozen SHORT range bridge prediction bytes".into());}
    let s=p.score(h.short_voltage_v,h.single_terminal_v,h.array_terminal_v,h.still_qualified)?;
    let mut o=json!({"schema":scored_schema,"case_id":h.case_id,"prediction_sha256":h.prediction_sha256,
        "score":{"status":s.status(),"marginal_hits":s.marginal_hits(),"witness_cf":s.witness_cf(),
            "marginal_order":["seventh_raw_short","second_size_raw_contrast"],
            "witness_order":["pre_range_zero","post_range_zero","r","k",
                "training_single","training_array","held_single","held_array","seventh_short",
                "reference_1","reference_2","reference_3","reference_4","reference_5","reference_6",
                "offset","time_linear","time_squared","total_linear_current","time_current"]},
        "scope":"Scores the ORIGINAL delayed hard bands conditional on the independently fixed bridge limits. Both observations share one post-epoch offset and the same fitted fixture. This does not refit or identify a material versus an instrument fault."});
    if raw_reference.is_some() {
        let witness=s.raw_time_witness();
        o["raw_time_transport_result"]=json!({
            "raw_witness_cf":witness.map(|w|w.raw_cf()),"path_cf":witness.map(|w|w.path_cf()),
            "raw_order":["pre_calibration_zero","post_calibration_zero","pre_A","pre_B_minus_A",
                "A_drift","B_minus_A_drift","pre_low_A","pre_high_B","post_low_B","post_high_A"],
            "knot_order":["time_s","range_zero_v"]
        });
        o["scope"]=json!("Each compatible packet uses one exact assignment for all original I-V bands, four independent reference transformations, and one calibration-compatible Lipschitz time path across their registered epochs. Requalification is required. This is not refitting, actual path reconstruction, or failure attribution.");
    } else if timed {
        o["time_transport_result"]=json!({"witness_cf":s.time_witness_cf(),
            "knot_order":["time_s","range_zero_v"]});
        o["scope"]=json!("Scores the original delayed hard bands with one pair of registered epoch offsets, not two separate marginal fits. Each compatible result reconstructs those same exact offsets on a single anchor-compatible time path; lines between knots witness the declared hard slope bound. Requalification of common zero within each epoch is still required. This does not estimate a drift rate, prove anchor independence, or identify material versus instrument faults.");
    }
    Ok(serde_json::to_vec(&o)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_short_range_bridge_command::{self as issue,tests::query};
    use crate::iv_short_seventh_joint_command::tests::Temp;
    use serde_json::Value;
    use std::fs;

    fn start(t:&Temp)->Value{
        let q=query();t.write("query",&q);
        issue::run(&t.opts(&[("--input","query"),("--out","issued")])).unwrap();
        let h=format!("{:x}",Sha256::digest(fs::read(t.0.join("issued")).unwrap()));
        // Varying the common offset gives S=9/32−(307/365)η
        // and D=43/32+(168/365)η: the two highs are individually
        // attainable but require opposite values of the same offset.
        let high_s=9.0/32.0+307.0/8192.0;
        let high_d=43.0/32.0+21.0/1024.0;
        json!({"schema":OBSERVED,"case_id":q["case_id"],"plane":q["plane"],
            "prediction_sha256":h,"bridge_id":q["bridge"]["id"],"still_qualified":true,
            "held_size":q["held_size"],"held_short":q["held_short"],"single_terminal_v":[8.0,8.0],
            "array_terminal_v":[8.0+high_d,8.0+high_d],"short_voltage_v":[high_s,high_s]})
    }
    fn score(t:&Temp,h:&Value,n:&str)->Result<()> {
        t.write("held",h);
        run(&t.opts(&[("--prediction","issued"),("--input","held"),("--out",n)]))
    }
    #[test]
    fn raw_time_scores_one_live_witness_and_binds_reference_identity() {
        let t=Temp::new();let q=issue::tests::raw_time_query();
        t.write("query",&q);
        issue::run(&t.opts(&[("--input","query"),("--out","issued")])).unwrap();
        let h=format!("{:x}",Sha256::digest(fs::read(t.0.join("issued")).unwrap()));
        let mut observed=json!({"schema":RAW_TIME_OBSERVED,"case_id":q["case_id"],"plane":q["plane"],
            "prediction_sha256":h,"bridge_id":q["bridge"]["id"],"reference_id":"swapped-ref",
            "still_qualified":true,"epoch_times_s":[1.,3.],"held_size":q["held_size"],"held_short":q["held_short"],
            "single_terminal_v":[8.,8.],"array_terminal_v":[8.+43./32.,8.+43./32.],
            "short_voltage_v":[17./32.,17./32.]});
        score(&t,&observed,"good").unwrap();
        let hit=t.read("good");
        assert_eq!(hit["schema"],RAW_TIME_SCORED);
        assert_eq!(hit["score"]["status"],"compatible");
        let path=hit["raw_time_transport_result"]["path_cf"].as_array().unwrap();
        let raw=hit["raw_time_transport_result"]["raw_witness_cf"].as_array().unwrap();
        assert_eq!(raw.len(),10);
        assert_eq!(path.len(),4);
        assert_eq!(path[0][1],raw[0]);assert_eq!(path[3][1],raw[1]);
        assert_eq!(path[1][1],hit["score"]["witness_cf"][0]);
        assert_eq!(path[2][1],hit["score"]["witness_cf"][1]);
        observed["reference_id"]=json!("same-numbers-different-reference");
        assert!(score(&t,&observed,"identity-mismatch").is_err());
        assert!(!t.0.join("identity-mismatch").exists());
        observed["reference_id"]=json!("swapped-ref");
        observed["epoch_times_s"]=json!([1.,3.5]);
        assert!(score(&t,&observed,"timing-mismatch").is_err());
        assert!(!t.0.join("timing-mismatch").exists());
    }

    #[test]
    fn time_score_binds_epochs_and_returns_path_for_same_raw_witness() {
        let t=Temp::new();
        let q=issue::tests::time_query();t.write("query",&q);
        issue::run(&t.opts(&[("--input","query"),("--out","issued")])).unwrap();
        let h=format!("{:x}",Sha256::digest(fs::read(t.0.join("issued")).unwrap()));
        let mut observed=json!({"schema":TIME_OBSERVED,"case_id":q["case_id"],"plane":q["plane"],
            "prediction_sha256":h,"bridge_id":q["bridge"]["id"],"still_qualified":true,
            "epoch_times_s":[0.,1.],"held_size":q["held_size"],"held_short":q["held_short"],
            "single_terminal_v":[8.,8.],"array_terminal_v":[8.+43./32.,8.+43./32.],"short_voltage_v":[11./32.,11./32.]});
        score(&t,&observed,"good").unwrap();
        let hit=t.read("good");
        assert_eq!(hit["schema"],TIME_SCORED);
        assert_eq!(hit["score"]["status"],"compatible");
        let w=hit["time_transport_result"]["witness_cf"].as_array().unwrap();
        assert_eq!(w.len(),3);
        assert_eq!(w[1][1],hit["score"]["witness_cf"][1]);
        assert_ne!(w[1][1],w[0][1]);
        observed["epoch_times_s"]=json!([0.,1.5]);
        assert!(score(&t,&observed,"time-mismatch").is_err());
        assert!(!t.0.join("time-mismatch").exists());
        observed["epoch_times_s"]=json!([0.,1.]);
        observed["still_qualified"]=json!(false);
        score(&t,&observed,"requalification-hold").unwrap();
        let held=t.read("requalification-hold");
        assert_eq!(held["score"]["status"],"acquisition_unqualified");
        assert!(held["time_transport_result"]["witness_cf"].is_null());
    }

    #[test]
    fn separate_passes_do_not_allow_two_offsets_for_one_bridge() {
        let t=Temp::new();let mut h=start(&t);
        score(&t,&h,"miss").unwrap();
        let miss=t.read("miss");
        assert_eq!(miss["score"]["marginal_hits"],json!([true,true]));
        assert!(miss["score"]["witness_cf"].is_null());
        let low_s=9.0/32.0-307.0/8192.0;
        h["short_voltage_v"]=json!([low_s,low_s]);score(&t,&h,"hit").unwrap();
        assert_eq!(t.read("hit")["score"]["status"],"compatible");
        assert_eq!(t.read("hit")["score"]["witness_cf"].as_array().unwrap().len(),20);
    }
    #[test]
    fn held_range_and_bridge_cannot_be_reselected_after_issue() {
        let t=Temp::new();let h=start(&t);
        let mut other=h.clone();other["held_short"]["range"]=json!(0.0);
        assert!(score(&t,&other,"range").is_err());
        other=h.clone();other["bridge_id"]=json!("second-bridge");
        assert!(score(&t,&other,"bridge").is_err());
        let mut raw=fs::read(t.0.join("issued")).unwrap();
        raw.push(b'\n');fs::write(t.0.join("issued"),&raw).unwrap();
        let mut resign=h;resign["prediction_sha256"]=json!(format!("{:x}",Sha256::digest(raw)));
        assert!(score(&t,&resign,"resigned").is_err());
        assert!(!t.0.join("resigned").exists());
    }
}
