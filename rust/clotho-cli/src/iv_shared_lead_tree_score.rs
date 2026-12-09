//! Compare an independent triple reading with a frozen two-pair issue.
use super::{
    create_file,
    iv_shared_lead_tree_command::{issue, valid_roster, Directed, Query, ISSUED},
    numeric_json::reject_numeric_underflow,
    repeat_endpoint_command::read_json,
    required, Result,
};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, fs::File, io::Read, path::Path};

const OBSERVED: &str = "clotho.iv-shared-lead-tree-observed.v1";
const SCORED: &str = "clotho.iv-shared-lead-tree-scored.v1";
const MAX_BYTES: u64 = 1024 * 1024;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    schema: String,
    prediction_sha256: String,
    branch_ids: [String; 3],
    voltage_v: f64,
    common_qualified_path: bool,
    triple_s: Option<[f64; 2]>,
}

#[derive(Deserialize)]
struct Replay {
    schema: String,
    query: Query,
}

pub(super) fn read_frozen(path: &Path) -> Result<Vec<u8>> {
    if !path.metadata()?.is_file() {
        return Err("Frozen tree prediction must be a regular file".into());
    }
    let f = File::open(path)?;
    if !f.metadata()?.is_file() {
        return Err("Frozen tree prediction must be a regular file".into());
    }
    let mut bytes = Vec::new();
    f.take(MAX_BYTES + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_BYTES {
        return Err("Frozen tree prediction exceeds 1 MiB".into());
    }
    reject_numeric_underflow(&bytes)?;
    Ok(bytes)
}

// Adjacent directed endpoints distinguish exact representability from rounding.
// A finite binary64 x cannot be strictly between either directed pair's values.
pub(super) fn classify(lo: Directed, hi: Directed, lc: bool, hc: bool, o: [f64; 2]) -> &'static str {
    if lo[0].is_some_and(|v| o[1] < v || o[1] == v && (!lc || lo[1] != Some(v))) {
        "below_support"
    } else if hi[1].is_some_and(|v| o[0] > v || o[0] == v && (!hc || hi[0] != Some(v))) {
        "above_support"
    } else {
        "intersects_support"
    }
}

fn score(bytes: &[u8], o: Observation) -> Result<Value> {
    let h = format!("{:x}", Sha256::digest(bytes));
    let replay: Replay = serde_json::from_slice(bytes)?;
    if replay.schema != ISSUED || o.schema != OBSERVED || o.prediction_sha256 != h ||
        !valid_roster(&o.branch_ids, o.voltage_v) ||
        replay.query.branch_ids != o.branch_ids ||
        replay.query.voltage_v.to_bits() != o.voltage_v.to_bits() ||
        o.triple_s.is_some_and(|[a,b]| !a.is_finite() || !b.is_finite() || a > b) {
        return Err("Frozen prediction digest, held triple values, or registered branch/bias mismatch".into());
    }
    // Recompute from calibration-only points, never from the held triple.
    // Canonical bytes reject hand edits (including changed support/attainment).
    let i = issue(replay.query)?;
    if serde_json::to_vec(&i)? != bytes {
        return Err("Frozen prediction is not the canonical issued forecast".into());
    }
    let relation = match (i.triple_lower_s, i.triple_upper_s, i.triple_lower_attained,
        i.triple_upper_attained, o.triple_s, o.common_qualified_path)
    {
        (Some(lo), Some(hi), Some(lc), Some(hc), Some(y), true) => classify(lo, hi, lc, hc, y),
        _ => "hold_unvalidated",
    };
    let authority = match relation {
        "below_support" | "above_support" => "withheld_triple_contradiction",
        "intersects_support" => "conditional_not_contradicted",
        _ => "hold_unvalidated",
    };
    Ok(json!({"schema": SCORED, "prediction_sha256": h, "relation": relation,
        "target_authority": authority, "observed_triple_s": o.triple_s,
        "scope": "The held band is tested against exact admissible support on the declared path; a digest binds bytes, not measurement time, and intersection does not establish topology. No held target is used to fit or update the forecast."}))
}

pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--prediction" && k != "--out") {
        return Err("Unknown shared-lead tree scoring option".into());
    }
    let frozen = read_frozen(Path::new(required(opts, "--prediction")?))?;
    let o = read_json(Path::new(required(opts, "--input")?))?;
    create_file(Path::new(required(opts, "--out")?), &serde_json::to_vec(&score(&frozen, o)?)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn independently_bracket_exact_and_open_boundaries() {
        let point = |v| [Some(v); 2];
        assert_eq!(classify(point(2.), point(3.), false, true, [1., 2.]), "below_support");
        assert_eq!(classify(point(2.), point(3.), false, true, [2., 3.]), "intersects_support");
        assert_eq!(classify(point(2.), point(3.), false, true, [3., 3.]), "intersects_support");
        let next = f64::from_bits(3.0f64.to_bits() + 1);
        let irrational = [Some(3.0), Some(next)];
        assert_eq!(classify(irrational, irrational, true, true, [3., 3.]), "below_support");
        assert_eq!(classify(irrational, irrational, true, true, [next, next]), "above_support");
        assert_eq!(classify(irrational, irrational, true, true, [3., next]), "intersects_support");
        let too_large = [Some(f64::MAX), None];
        assert_eq!(classify(too_large, too_large, true, true, [1., f64::MAX]), "below_support");
    }
}
