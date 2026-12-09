//! Check an independently supplied held triple against an immutable five- or six-mask forecast.
use super::{
    create_file, iv_reciprocal_extended_command::{issue, Query, FIVE_ISSUED, SIX_ISSUED},
    iv_shared_lead_tree_score::read_frozen, repeat_endpoint_command::read_json,
    required, Result,
};
use serde::Deserialize;
use serde_json::{json,Value};
use sha2::{Digest,Sha256};
use std::{collections::HashMap,path::Path};

const FIVE_OBSERVED: &str = "clotho.iv-reciprocal-five-port-observed.v1";
const FIVE_SCORED: &str = "clotho.iv-reciprocal-five-port-scored.v1";

const SIX_OBSERVED: &str = "clotho.iv-reciprocal-algebraic-port-observed.v1";
const SIX_SCORED: &str = "clotho.iv-reciprocal-algebraic-port-scored.v1";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Observed {
    schema: String,
    prediction_sha256: String,
    branch_ids: [String; 3],
    voltage_v: f64,
    common_qualified_path: bool,
    triple_s: Option<[f64;2]>,
}

#[derive(Deserialize)]
struct Frozen {
    schema: String,
    query: Query,
}

fn score(bytes: &[u8], held: Observed, five: bool) -> Result<Value> {
    let (issued_schema, observed_schema, scored_schema) = if five {
        (FIVE_ISSUED,FIVE_OBSERVED,FIVE_SCORED)
    } else {
        (SIX_ISSUED,SIX_OBSERVED,SIX_SCORED)
    };
    let hash = format!("{:x}",Sha256::digest(bytes));
    let r: Frozen = serde_json::from_slice(bytes)?;
    if r.schema != issued_schema || held.schema != observed_schema
        || held.prediction_sha256 != hash || held.branch_ids != r.query.branch_ids
        || held.voltage_v.to_bits() != r.query.voltage_v.to_bits()
        || held.triple_s.is_some_and(|[a,b]| !a.is_finite() || !b.is_finite() || a<=0. || a>b)
    {
        return Err("Invalid digest, schema, held band, or ordered branch/bias binding".into());
    }
    if serde_json::to_vec(&issue(&r.query)?)? != bytes {
        return Err("Reciprocal forecast is not the canonical issued forecast".into());
    }
    let result = match (held.common_qualified_path, held.triple_s) {
        (true,Some(b)) if five => match r.query.five_forecast()? {
            Some(f) => f.intersects_triple(b)?, None => None,
        },
        (true,Some(b)) => match r.query.six_forecast()? {
            Some(f) => f.accepts_held_band(b)?, None => None,
        },
        _ => None,
    };
    let relation = match result {
        Some(true) => "intersects_support",
        Some(false) => "outside_support",
        None => "hold_unvalidated",
    };
    Ok(json!({"schema":scored_schema,"prediction_sha256":hash,"relation":relation,
        "observed_triple_s":held.triple_s,
        "scope":"Exact joint feasibility under the frozen passive model; no refit. The digest binds the artifact, not acquisition chronology or measurement calibration."}))
}

pub(super) fn run(opts: &HashMap<String,String>, five: bool) -> Result<()> {
    if opts.keys().any(|x| x != "--input" && x != "--prediction" && x != "--out") {
        return Err("Unknown reciprocal held scoring option".into());
    }
    let bytes = read_frozen(Path::new(required(opts,"--prediction")?))?;
    let held = read_json(Path::new(required(opts,"--input")?))?;
    create_file(Path::new(required(opts,"--out")?), &serde_json::to_vec(&score(&bytes,held,five)?)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_open_endpoint_does_not_intersect_and_modified_artifact_fails() {
        let q: Query = serde_json::from_value(json!({
            "schema":"clotho.iv-reciprocal-five-port-query.v1","branch_ids":["A","B","C"],
            "voltage_v":0.125,"common_qualified_path":true,"singles_s":[5,5,5],
            "pairs_s":[8,8,null]
        })).unwrap();
        let b = serde_json::to_vec(&issue(&q).unwrap()).unwrap();
        let y = |bytes: &[u8], x| Observed {schema:FIVE_OBSERVED.into(),
            prediction_sha256:format!("{:x}",Sha256::digest(bytes)),
            branch_ids:q.branch_ids.clone(), voltage_v:q.voltage_v, common_qualified_path:true,
            triple_s:Some([x,x])};
        assert_eq!(score(&b,y(&b,8.),true).unwrap()["relation"],"outside_support");
        assert_eq!(score(&b,y(&b,11.),true).unwrap()["relation"],"intersects_support");
        let changed: Vec<u8> = b.iter().copied().chain([b' ']).collect();
        assert!(score(&changed,y(&changed,11.),true).is_err());
    }

    #[test]
    fn exact_irrational_never_equals_either_distinct_machine_neighbor() {
        let q: Query = serde_json::from_value(json!({
            "schema":"clotho.iv-reciprocal-algebraic-port-query.v1","branch_ids":["A","B","C"],
            "voltage_v":0.125,"common_qualified_path":true,"singles_s":[1,1,2],
            "pairs_s":[1.75,2.5,2.5]
        })).unwrap();
        let b = serde_json::to_vec(&issue(&q).unwrap()).unwrap();
        let lo=f64::from_bits(0x4007468f09a34110);
        let hi=f64::from_bits(0x4007468f09a34111);
        let y = |band| Observed {schema:SIX_OBSERVED.into(),
            prediction_sha256:format!("{:x}",Sha256::digest(&b)),
            branch_ids:q.branch_ids.clone(), voltage_v:q.voltage_v,
            common_qualified_path:true, triple_s:Some(band)};
        for x in [lo,hi] {
            assert_eq!(score(&b,y([x,x]),false).unwrap()["relation"],"outside_support");
        }
        assert_eq!(score(&b,y([lo,hi]),false).unwrap()["relation"],"intersects_support");
        assert!(score(&b,y([lo,hi]),true).is_err());
    }
}
