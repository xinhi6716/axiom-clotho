//! Bind the original issued bytes to a delayed raw hard voltage band.
use super::{
    create_file,
    iv_conditional_chord_terminal_command::{Query, ISSUED},
    iv_joint_lead_plan::Plane,
    iv_shared_lead_tree_score::read_frozen,
    iv_square_transfer_command::{band, same},
    required, Result,
};
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{collections::HashMap, path::Path};

const OBSERVED: &str = "clotho.iv-conditional-chord-terminal-observed.v1";
const SCORED: &str = "clotho.iv-conditional-chord-terminal-scored.v1";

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
    current_a: f64,
    voltage_v: [f64; 2],
}

pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out" && k != "--prediction") {
        return Err("Unknown conditional-chord score option".into());
    }
    let raw = read_frozen(Path::new(required(opts, "--prediction")?))?;
    let observation_bytes = read_frozen(Path::new(required(opts, "--input")?))?;
    let issue: Frozen = serde_json::from_slice(&raw)?;
    let held: Held = serde_json::from_slice(&observation_bytes)?;
    if issue.schema != ISSUED
        || held.schema != OBSERVED
        || held.prediction_sha256 != format!("{:x}", Sha256::digest(&raw))
    {
        return Err("Wrong conditional-chord schema or prediction fingerprint".into());
    }
    if issue.query.case_id != held.case_id
        || issue.query.plane != held.plane
        || !same(issue.query.current_a(), held.observation.current_a)
    {
        return Err("Wrong conditional-chord case, measurement identity or frozen attained current".into());
    }
    let (canonical, p) = issue.query.build()?;
    if canonical != raw {
        return Err("Expected original conditional-chord prediction bytes".into());
    }
    let observed = band(held.observation.voltage_v)?;
    let relation = if held.qualified {
        p.score_voltage(observed)?.as_str()
    } else {
        "no_prediction"
    };
    let out = json!({
        "schema": SCORED, "case_id": held.case_id, "prediction_sha256": held.prediction_sha256,
        "score": {"relation": relation},
        "scope": "Exact intersection with the static support at one frozen attained current. This compares a delayed hard voltage band, not independent held standards, acquisition chronology or physical measurement provenance."
    });
    create_file(Path::new(required(opts, "--out")?), &serde_json::to_vec(&out)?)
}
