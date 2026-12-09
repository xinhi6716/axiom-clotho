//! Replay the original issued support, then score a delayed closed current observation.
use super::{
    create_file,
    iv_registered_terminal_command::{Query, ISSUED},
    iv_joint_lead_plan::Plane,
    iv_shared_lead_tree_score::read_frozen,
    iv_square_transfer_command::{band, same},
    repeat_endpoint_command::read_json,
    required, Result,
};
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{collections::HashMap, path::Path};

const OBSERVED: &str = "clotho.iv-registered-terminal-observed.v1";
const SCORED: &str = "clotho.iv-registered-terminal-scored.v1";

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
    qualified: bool,
    observation: Observation,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    terminal_v: f64,
    current_a: [f64; 2],
}

pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out" && k != "--prediction") {
        return Err("Unknown registered terminal score option".into());
    }
    let raw = read_frozen(Path::new(required(opts, "--prediction")?))?;
    let issue: Frozen = serde_json::from_slice(&raw)?;
    let held: Held = read_json(Path::new(required(opts, "--input")?))?;
    if issue.schema != ISSUED
        || held.schema != OBSERVED
        || held.prediction_sha256 != format!("{:x}", Sha256::digest(&raw))
    {
        return Err("Wrong registered terminal schema or fingerprint".into());
    }
    if issue.query.case_id != held.case_id
        || issue.query.plane != held.plane
        || !same(issue.query.terminal_v(), held.observation.terminal_v)
    {
        return Err("Wrong registered terminal case, measurement identity or frozen terminal voltage".into());
    }
    let (canonical, p) = issue.query.build()?;
    if serde_json::to_vec(&canonical)? != raw {
        return Err("Expected original registered terminal prediction bytes".into());
    }
    let observed_band = band(held.observation.current_a)?;
    let relation = if held.qualified {
        p.score_current(observed_band)?.as_str()
    } else {
        "no_prediction"
    };
    let out = json!({
        "schema": SCORED, "case_id": held.case_id,
        "prediction_sha256": held.prediction_sha256, "score": { "relation": relation },
        "scope": "Exact static support intersection for one frozen terminal setting, including gaps and algebraic endpoints. This does not certify acquisition time, physical provenance, a dynamic branch, or joint feasibility of several future settings."
    });
    create_file(Path::new(required(opts, "--out")?), &serde_json::to_vec(&out)?)
}
