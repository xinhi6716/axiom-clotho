//! Replay a frozen joint prediction, then assess two delayed raw standards.
use super::{
    create_file,
    iv_held_raw_joint_command::{band_json, Pair, Query, Short, ISSUED},
    iv_joint_lead_plan::Plane,
    iv_shared_lead_tree_score::read_frozen,
    required, Result,
};
use clotho_core::iv_square_held_standards_joint::{HeldStandardsObserved, JointStandardsRelation};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, path::Path};

const OBSERVED: &str = "clotho.iv-held-raw-joint-observed.v1";
const SCORED: &str = "clotho.iv-held-raw-joint-scored.v1";

#[derive(Deserialize)]
struct Frozen {
    schema: String,
    query: Query,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Held {
    schema: String,
    case_id: String,
    plane: Plane,
    prediction_sha256: String,
    observation: Observation,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    short: Short,
    corrected_short_v: [f64; 2],
    second: Pair,
}

pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out" && k != "--prediction") {
        return Err("Unknown held-raw-joint score option".into());
    }
    let raw = read_frozen(Path::new(required(opts, "--prediction")?))?;
    let held_bytes = read_frozen(Path::new(required(opts, "--input")?))?;
    let issue: Frozen = serde_json::from_slice(&raw)?;
    let held: Held = serde_json::from_slice(&held_bytes)?;
    if issue.schema != ISSUED || held.schema != OBSERVED
        || held.prediction_sha256 != format!("{:x}", Sha256::digest(&raw))
    {
        return Err("Wrong held-raw-joint schema or prediction fingerprint".into());
    }
    if issue.query.case_id != held.case_id || issue.query.plane != held.plane {
        return Err("Wrong held-raw-joint case or measurement identity".into());
    }
    let (canonical, p) = issue.query.build()?;
    if canonical != raw {
        return Err("Expected original held-raw-joint prediction bytes".into());
    }
    let obs = HeldStandardsObserved {
        short: held.observation.short.to_core(),
        corrected_short_v: held.observation.corrected_short_v,
        second: held.observation.second.to_core(),
    };
    let s = p.score_raw(&obs)?;
    let relation = match s.original.relation {
        JointStandardsRelation::JointlyCompatible => "jointly_compatible",
        JointStandardsRelation::MarginalsOnly => "marginals_only",
        JointStandardsRelation::ShortOutside => "short_outside",
        JointStandardsRelation::SecondOutside => "second_outside",
        JointStandardsRelation::BothOutside => "both_outside",
        JointStandardsRelation::NoPrediction => "no_prediction",
    };
    let joint_witness_cf = s.original.witness_cf();
    let repair = match s.repair {
        Some(r) => json!({
            "epsilon_cf": r.epsilon_cf(), "epsilon_v": r.epsilon_v(),
            "witness_cf": r.witness_cf(), "witness_v": r.witness_v(),
            "witness_order": ["r_ohm", "k_v_per_a3", "training_local_v", "second_local_v",
                "training_single_v", "training_array_v", "second_single_v", "second_array_v",
                "corrected_short_v"],
            "dual_cf": r.dual_cf(),
            "dual_order": ["training_lower", "training_upper", "second_lower", "second_upper",
                "short_lower", "short_upper", "r_nonnegative", "k_nonnegative", "extra_nonnegative"]
        }),
        None => Value::Null,
    };
    let out = json!({
        "schema": SCORED, "case_id": held.case_id, "prediction_sha256": held.prediction_sha256,
        "score": {
            "relation": relation,
            "second_if_short_v": band_json(s.original.second_if_short_v),
            "short_if_second_v": band_json(s.original.short_if_second_v),
            "joint_witness_cf": joint_witness_cf,
            "raw_repair": repair,
        },
        "scope": "Repair measures additional equal half-width on all five original raw bands, including training. It is a retrospective feasibility diagnostic, not a refit or amended forecast, and does not establish which prerequisite or measurement failed."
    });
    create_file(Path::new(required(opts, "--out")?), &serde_json::to_vec(&out)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_held_raw_joint_command::{self as command, tests::{query, Temp}};
    use std::fs;

    fn init(t: &Temp) -> Value {
        let q = query();
        t.write("query",&q);
        command::run(&t.opts(&[("--input","query"),("--out","issued")])).unwrap();
        let hash = format!("{:x}",Sha256::digest(fs::read(t.0.join("issued")).unwrap()));
        // Training C=4; two genuine worlds have respectively (S,D) =
        // (13/4,107/64) and (23/8,193/128). Swapping D and S fails jointly.
        json!({"schema":OBSERVED, "case_id":q["case_id"], "plane":q["plane"],
            "prediction_sha256":hash, "observation":{"short":q["design"]["short"],
            "corrected_short_v":[23.0/8.0,23.0/8.0],
            "second":{"registration":q["design"]["second"],"single_terminal_v":[8.0,8.0],
            "array_terminal_v":[8.0+107.0/64.0,8.0+107.0/64.0]}}})
    }

    fn score(t: &Temp, held: &Value, tag: &str) -> Result<()> {
        t.write("held",held);
        run(&t.opts(&[("--prediction","issued"),("--input","held"),("--out",tag)]))
    }

    #[test]
    fn scores_swapped_worlds_and_exact_repair_without_refitting() {
        let t = Temp::new();
        let mut h = init(&t);
        score(&t,&h,"miss").unwrap();
        let m = t.read("miss");
        assert_eq!(m["score"]["relation"],"marginals_only");
        assert_eq!(m["score"]["joint_witness_cf"], Value::Null);
        let rep = &m["score"]["raw_repair"];
        let e = &rep["epsilon_v"];
        assert_eq!(e[0].as_f64().unwrap().to_bits()+1,e[1].as_f64().unwrap().to_bits());
        assert!(e[0].as_f64().unwrap() <= 21.0/328.0 && 21.0/328.0 <= e[1].as_f64().unwrap());
        assert_eq!(rep["witness_cf"].as_array().unwrap().len(),9);
        assert_eq!(rep["dual_cf"].as_array().unwrap().len(),9);

        h["observation"]["corrected_short_v"] = json!([13.0/4.0,13.0/4.0]);
        score(&t,&h,"hit").unwrap();
        let m = t.read("hit");
        assert_eq!(m["score"]["relation"],"jointly_compatible");
        assert_eq!(m["score"]["raw_repair"]["epsilon_v"],json!([0.0,0.0]));
    }

    #[test]
    fn scorer_binds_original_bytes_case_state_and_frozen_currents() {
        let t = Temp::new();
        let h = init(&t);
        let mut moved = h.clone();
        moved["observation"]["second"]["registration"]["single_current_a"] = json!(0.75);
        assert!(score(&t,&moved,"wrong_current").is_err());
        assert!(!t.0.join("wrong_current").exists());
        let mut wrong_state = h.clone();
        wrong_state["plane"]["state_id"] = json!("another-state");
        assert!(score(&t,&wrong_state,"wrong_state").is_err());
        let mut unqualified = h.clone();
        unqualified["observation"]["short"]["qualified"] = json!(false);
        score(&t,&unqualified,"hold").unwrap();
        assert_eq!(t.read("hold")["score"]["relation"],"no_prediction");
        assert!(t.read("hold")["score"]["raw_repair"].is_null());
        let mut b = fs::read(t.0.join("issued")).unwrap();
        b.push(b'\n');
        fs::write(t.0.join("issued"),&b).unwrap();
        assert!(score(&t,&h,"wrong_fp").is_err());
        let mut resign = h.clone();
        resign["prediction_sha256"] = json!(format!("{:x}",Sha256::digest(&b)));
        assert!(score(&t,&resign,"resign").is_err());
        assert!(!t.0.join("resign").exists());
    }
}
