//! Independent four-read, two-epoch reference calibration. No held device
//! or training SHORT outcomes are valid inputs to this command.
use super::{
    create_file, iv_joint_lead_plan::Plane, iv_shared_lead_tree_score::read_frozen,
    iv_square_transfer_command::valid_id, required, Result,
};
use clotho_core::iv_swapped_reference::{calibrate_swapped_reference, SwappedCalibration, SwappedReference};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{collections::{BTreeSet, HashMap}, path::Path};

const QUERY: &str = "clotho.iv-swapped-reference-query.v1";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Read {
    id: String,
    /// Label of an actually matched reference operator, not mean stimulus.
    operator_id: String,
    raw_v: [f64; 2],
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct BridgePacket {
    pub(super) id: String,
    pub(super) pre_epoch_id: String,
    pub(super) post_epoch_id: String,
    #[serde(default)] qualified: bool,
    #[serde(default)] matched_operators_qualified: bool,
    #[serde(default)] independent_bounds_qualified: bool,
    #[serde(default)] independent_of_held_qualified: bool,
    pre_low: Read,
    pre_high: Read,
    post_low: Read,
    post_high: Read,
    pre_shape_v: Option<[f64; 2]>,
    baseline_drift_v: Option<[f64; 2]>,
    shape_drift_v: Option<[f64; 2]>,
    pre_zero_v: Option<[f64; 2]>,
    post_zero_v: Option<[f64; 2]>,
}

impl BridgePacket {
    pub(super) fn record_ids(&self) -> [&str; 4] {
        [&self.pre_low.id, &self.pre_high.id, &self.post_low.id, &self.post_high.id]
    }
    pub(super) fn calibrate(&self) -> Result<SwappedCalibration> {
        let reads = [&self.pre_low, &self.pre_high, &self.post_low, &self.post_high];
        let mut ids = BTreeSet::new();
        if !valid_id(&self.id) || !valid_id(&self.pre_epoch_id) || !valid_id(&self.post_epoch_id)
            || self.pre_epoch_id == self.post_epoch_id
            || self.record_ids().iter().any(|id| !valid_id(id) || *id == self.id || !ids.insert(*id))
            || reads.iter().any(|r| !valid_id(&r.operator_id)) {
            return Err("invalid bridge/epoch/operator ID or duplicate reference record".into());
        }
        // Do not replace acquired-operator matching by label equality alone.
        let swapped = self.pre_low.operator_id == self.post_high.operator_id
            && self.pre_high.operator_id == self.post_low.operator_id
            && self.pre_low.operator_id != self.pre_high.operator_id;
        let fit = calibrate_swapped_reference(&SwappedReference {
            qualified: self.qualified && self.matched_operators_qualified
                && self.independent_bounds_qualified && self.independent_of_held_qualified && swapped,
            raw_v: reads.map(|r| r.raw_v), pre_shape_v: self.pre_shape_v,
            baseline_drift_v: self.baseline_drift_v, shape_drift_v: self.shape_drift_v,
            pre_zero_v: self.pre_zero_v, post_zero_v: self.post_zero_v,
        })?;
        Ok(fit)
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    schema: String,
    case_id: String,
    plane: Plane,
    bridge: BridgePacket,
    /// Optional declared offset pairs, not measured device outcomes.
    #[serde(default)] candidate_pairs_v: Vec<[f64; 2]>,
}

pub(super) fn run(opts: &HashMap<String,String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("unknown swapped reference calibration option".into());
    }
    let bytes = read_frozen(Path::new(required(opts, "--input")?))?;
    let q: Request = serde_json::from_slice(&bytes)?;
    q.plane.check()?;
    if q.schema != QUERY || !valid_id(&q.case_id) || q.candidate_pairs_v.len() > 64 {
        return Err("expected swapped-reference query, valid case ID and at most 64 offset pairs".into());
    }
    let fit = q.bridge.calibrate()?;
    let mut probes = Vec::new();
    for &pair in &q.candidate_pairs_v { probes.push(fit.witness_at_cf(pair)?); }
    let out = json!({
        "schema":"clotho.iv-swapped-reference-calibration.v1", "case_id":q.case_id,
        "query":q, "result":{
            "status":fit.status(), "vertices_cf":fit.vertices_cf(),
            "post_minus_pre_cf":fit.post_minus_pre_cf(),
            "post_minus_pre_brackets_v":fit.post_minus_pre_brackets(),
            "endpoint_witnesses_cf":fit.endpoint_witnesses_cf(), "candidate_witnesses_cf":probes,
            "vertex_order":["pre_offset_v","post_offset_v"],
            "witness_order":["pre_offset_v","post_offset_v","pre_A_v","pre_B_minus_A_v",
                "A_drift_v","B_minus_A_drift_v","pre_low_A_v","pre_high_B_v","post_low_B_v","post_high_A_v"]
        },
        "exact_format":"Each CF is [negative, binary partial quotients of the absolute value]. The two directed float neighbors per jump endpoint are for display, not substitutes for exact joint support.",
        "scope":"Hard-bounded swapped calibration at its two acquired epochs only. The high-range offset is relative to the low-range/reference baseline. Match the full acquired A/B operators, route and independent reference bounds; labels and equal mean currents do not prove matching. This does not transport the bounds to a later time or certify a device."
    });
    create_file(Path::new(required(opts, "--out")?), &serde_json::to_vec(&out)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_short_seventh_joint_command::tests::Temp;
    use serde_json::Value;
    fn query() -> Value {
        let read=|id:&str,op:&str,v:f64|json!({"id":id,"operator_id":op,"raw_v":[v,v]});
        json!({"schema":QUERY,"case_id":"independent-reference","plane":{
            "cohort_id":"cal","plane_id":"sense","branch_id":"positive","state_id":"retained"},
            "bridge":{"id":"bridge","pre_epoch_id":"first","post_epoch_id":"second",
                "qualified":true,"matched_operators_qualified":true,
                "independent_bounds_qualified":true,"independent_of_held_qualified":true,
                "pre_low":read("l0","A",0.),"pre_high":read("h0","B",0.),
                "post_low":read("l1","B",0.),"post_high":read("h1","A",0.),
                "pre_shape_v":[-1,1],"baseline_drift_v":[-1,1],"shape_drift_v":[0,0],
                "pre_zero_v":[-1,1],"post_zero_v":[-1,1]},
            "candidate_pairs_v":[[1,-1],[1,1]]})
    }
    #[test]
    fn actual_file_wire_emits_one_joint_witness_per_compatible_pair_without_clobber() {
        let t=Temp::new();t.write("query",&query());
        let opts=t.opts(&[("--input","query"),("--out","cal")]);
        run(&opts).unwrap();
        let r=t.read("cal");
        assert_eq!(r["result"]["status"],"calibrated");
        assert_eq!(r["result"]["vertices_cf"].as_array().unwrap().len(),2);
        assert_eq!(r["result"]["post_minus_pre_brackets_v"],json!([[-2.0,-2.0],[2.0,2.0]]));
        assert_eq!(r["result"]["candidate_witnesses_cf"][0].as_array().unwrap().len(),10);
        assert!(r["result"]["candidate_witnesses_cf"][1].is_null());
        assert!(run(&opts).is_err());
        assert_eq!(t.read("cal"),r);
    }
    #[test]
    fn missing_or_unmatched_calibration_evidence_never_returns_a_numerical_set() {
        let t=Temp::new();
        for (i,key) in ["matched_operators_qualified","independent_of_held_qualified",
            "independent_bounds_qualified","qualified","baseline_drift_v","operator"].iter().enumerate(){
            let mut q=query();
            if *key=="operator"{q["bridge"]["post_high"]["operator_id"]=json!("different");}
            else {q["bridge"].as_object_mut().unwrap().remove(*key);}
            let dst=format!("out{i}"); t.write("input",&q);
            run(&t.opts(&[("--input","input"),("--out",&dst)])).unwrap();
            let r=t.read(&dst);
            assert_eq!(r["result"]["status"],if *key=="baseline_drift_v"{"missing_independent_bounds"}else{"unqualified"});
            assert!(r["result"]["post_minus_pre_cf"].is_null());
            assert_eq!(r["result"]["candidate_witnesses_cf"],json!([null,null]));
        }
    }
    #[test]
    fn duplicate_ids_malformed_bands_and_held_labels_fail_before_output() {
        let t=Temp::new();
        for i in 0..5 {
            let mut q=query();
            match i {
                0=>q["bridge"]["pre_high"]["id"]=json!("l0"),
                1=>q["bridge"]["post_epoch_id"]=json!("first"),
                2=>q["bridge"]["pre_low"]["raw_v"]=json!([1,0]),
                3=>q["bridge"]["pre_low"]["held_size_v"]=json!(0),
                _=>q["candidate_pairs_v"]=Value::Array(vec![json!([0,0]);65]),
            }
            t.write("bad",&q);
            assert!(run(&t.opts(&[("--input","bad"),("--out","badoutput")])).is_err());
            assert!(!t.0.join("badoutput").exists());
        }
    }
}
