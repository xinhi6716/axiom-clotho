//! Replay the original issued forecast for the two future operators, then
//! evaluate one delayed hard difference. No fitting and no interval clipping.
use super::{
    create_file,
    iv_curvature_aperture_command::WireWindow,
    iv_discrete_peano_command::sha,
    iv_discrete_peano_contrast_command::{raw, replay, BOUND, LEGACY},
    iv_three_point_curvature_command::canonical_query_bytes,
    required, Result,
};
use clotho_core::{
    iv_discrete_peano_contrast_score::{
        score_delayed_contrast, BandPacket, ContrastClock, ContrastVerdict, ErrorModel,
    },
    iv_discrete_peano_score::HardBand,
    iv_short_clock_moments::Exact,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};

const OBSERVED: &str = "clotho.iv-discrete-peano-contrast-observed.v1";
const SCORED: &str = "clotho.iv-discrete-peano-contrast-scored.v1";

#[derive(Deserialize)]
struct Schema {
    schema: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    schema: String,
    case_id: String,
    signal_unit: String,
    prediction_sha256: String,
    query_sha256: String,
    #[serde(default)]
    target_windows: [Option<WireWindow>; 2],
    #[serde(default)]
    received_at_s: [Option<f64>; 2],
    same_trace_qualified: bool,
    clock_qualified: bool,
    #[serde(default)]
    ordered_ties: bool,
    score_at_s: f64,
    evidence: Option<Evidence>,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind", deny_unknown_fields)]
enum Evidence {
    LatentHardPair {
        qualified: bool,
        bands: Option<Value>,
    },
    ReportedPairWithJointError {
        qualified: bool,
        bands: Option<Value>,
        #[serde(default)]
        error_difference_qualified: bool,
        error_available_at_s: Option<f64>,
        error_difference: Option<Value>,
    },
}
impl Evidence {
    fn declaration(&self) -> (bool, ErrorModel) {
        match *self {
            Self::LatentHardPair { qualified, .. } => (qualified, ErrorModel::LatentHardPair),
            Self::ReportedPairWithJointError {
                qualified,
                error_difference_qualified,
                error_available_at_s,
                ..
            } => (
                qualified,
                ErrorModel::ReportedPairWithJointError {
                    independent_difference_bound_qualified: error_difference_qualified,
                    error_available_at_s,
                },
            ),
        }
    }

    fn bands(self) -> std::result::Result<BandPacket, String> {
        let (bands, error) = match self {
            Self::LatentHardPair { bands, .. } => (bands, None),
            Self::ReportedPairWithJointError {
                bands,
                error_difference,
                ..
            } => (bands, error_difference),
        };
        let bands = match bands {
            None => None,
            Some(x) => {
                let [early, late] = serde_json::from_value::<[Option<Value>; 2]>(x)
                    .map_err(|_| "expected exactly two hard-band slots")?;
                early
                    .zip(late)
                    .map(|(e, l)| Ok::<_, String>([band(e)?, band(l)?]))
                    .transpose()?
            }
        };
        Ok(BandPacket {
            bands,
            error_difference: error.map(band).transpose()?,
        })
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum WireBand {
    Binary64([f64; 2]),
    Exact([Exact; 2]),
}
fn band(v: Value) -> std::result::Result<HardBand, String> {
    match serde_json::from_value(v)
        .map_err(|_| "expected two finite binary64 or two exact CF endpoints")?
    {
        WireBand::Binary64(x) => Ok(HardBand::Binary64(x)),
        WireBand::Exact(x) => Ok(HardBand::Exact(x)),
    }
}

fn score(query: &[u8], issued: &[u8], held: &[u8]) -> Result<Value> {
    let o: Observation = serde_json::from_slice(&canonical_query_bytes(held)?)?;
    let p_sha = sha(issued);
    if o.schema != OBSERVED || o.query_sha256 != sha(query) || o.prediction_sha256 != p_sha {
        return Err("wrong delayed contrast schema or mismatched raw file digest".into());
    }
    let s: Schema = serde_json::from_slice(issued)?;
    let bind = match s.schema.as_str() {
        BOUND => true,
        LEGACY => false,
        _ => return Err("expected finite Peano contrast issue schema".into()),
    };
    let r = replay(query, bind)?;
    if serde_json::to_vec(&r.document)? != issued {
        return Err(
            "contrast issue is not the canonical replay of the original query bytes".into(),
        );
    }
    if r.document["case_id"].as_str() != Some(&o.case_id)
        || r.document["signal_unit"].as_str() != Some(&o.signal_unit)
    {
        return Err("held contrast case or signal unit differs from the issued pair".into());
    }
    let mut out = json!({
        "schema": SCORED, "case_id": o.case_id, "signal_unit": o.signal_unit,
        "query_sha256": r.document["query_sha256"], "prediction_sha256": p_sha, "observation_sha256": null,
        "issue_status": r.forecast.status, "status": "hold", "reason": null,
        "relation": null, "independent_relation": null, "incremental_contradiction": null,
        "observed_difference_cf": null, "submitted_pair_cf": null, "evidence_kind": null,
        "reported_difference_cf": null, "error_difference_cf": null, "forecast_difference_cf": null,
        "forecast_endpoints_included": null, "independent_difference_cf": null,
        "independent_endpoints_included": null,
        "scope": "Delayed, same-target comparison of later minus earlier. Hard difference is a guaranteed outer band, not a joint distribution or proof that the two observed bands have a common fit. The comparator independently subtracts two model marginals. No enforced fit, clipping, inferred error cancellation, path acceptance, or coverage claim. A digest does not authenticate measurement origin or time."
    });
    if !bind {
        out["reason"] = json!("legacy_issue_without_query_commitment");
        return Ok(out);
    }
    if r.forecast.status != "issued" {
        out["reason"] = json!("source_was_not_issued");
        return Ok(out);
    }
    let ([early, late], registered_ties) = r.targets.ok_or("missing bound target pair")?;
    let issue_at_s = r.document["issue_at_s"]
        .as_f64()
        .ok_or("missing issue time")?;
    let actual = o.target_windows.map(|w| w.map(WireWindow::into_core));
    let clock = ContrastClock {
        received_at_s: o.received_at_s,
        score_at_s: o.score_at_s,
        same_trace_qualified: o.same_trace_qualified,
        clock_qualified: o.clock_qualified,
        ordered_ties: registered_ties && o.ordered_ties,
    };
    let declaration = o.evidence.as_ref().map(Evidence::declaration);
    let verdict = score_delayed_contrast(
        &r.forecast,
        issue_at_s,
        &[early, late],
        &actual,
        &clock,
        declaration,
        || {
            o.evidence
                .ok_or("missing evidence declaration".to_owned())?
                .bands()
        },
    )?;
    let x = match verdict {
        ContrastVerdict::Hold(why) => {
            out["reason"] = json!(why);
            return Ok(out);
        }
        ContrastVerdict::Scored(x) => x,
    };
    out["status"] = json!("scored");
    out["observation_sha256"] = json!(sha(held));
    out["relation"] = json!(x.relation);
    out["independent_relation"] = json!(x.independent_relation);
    out["incremental_contradiction"] = json!(x.incremental_contradiction);
    out["observed_difference_cf"] = json!(x.observed_difference_cf);
    out["evidence_kind"] = json!(x.evidence_kind);
    out["submitted_pair_cf"] = json!(x.submitted_pair_cf);
    out["reported_difference_cf"] = json!(x.reported_difference_cf);
    out["error_difference_cf"] = json!(x.error_difference_cf);
    out["forecast_difference_cf"] = json!(r.forecast.support_cf);
    out["forecast_endpoints_included"] = json!(r.forecast.endpoints_included);
    out["independent_difference_cf"] = json!(r.forecast.independent_difference_cf);
    out["independent_endpoints_included"] = json!(r.forecast.independent_endpoints_included);
    Ok(out)
}

pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts
        .keys()
        .any(|k| !matches!(k.as_str(), "--query" | "--input" | "--prediction" | "--out"))
    {
        return Err("unexpected discrete Peano contrast scoring option".into());
    }
    let read = |k| raw(Path::new(required(opts, k)?));
    let (q, p, o) = (read("--query")?, read("--prediction")?, read("--input")?);
    let bytes = serde_json::to_vec(&score(&q, &p, &o)?)?;
    create_file(Path::new(required(opts, "--out")?), &bytes)
}
