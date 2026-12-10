//! Freeze the exact algebraic forecast before evaluating a held latent band.
use super::{
    create_file,
    iv_three_point_curvature_command::{
        number, read_bounded_bytes, read_input, read_query_bytes, RawValue, ThreePointInput,
    },
    required, Result,
};
use clotho_core::iv_three_point_curvature_algebraic::{
    forecast_three_point_curvature_algebraic, AlgebraicThreePointForecast, ExactSurd,
    HeldBandRelation,
};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, path::Path};

const ISSUED: &str = "clotho.iv-three-point-curvature-algebraic-issued.v1";
const OBSERVED: &str = "clotho.iv-three-point-curvature-algebraic-observed.v1";
const SCORED: &str = "clotho.iv-three-point-curvature-algebraic-scored.v1";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    schema: String,
    case_id: String,
    signal_unit: String,
    target_at_s: RawValue,
    issued_sha256: String,
    qualified_held_latent_band: bool,
    available_at_s: Option<RawValue>,
    score_at_s: RawValue,
    ordered_ties: bool,
    latent_band: Option<RawValue>,
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// Hash only model-eligible inputs, and only on an issued forecast. The IEEE
/// bits make the binding exact; source JSON whitespace and key order do not
/// matter. In particular, do not even hash opaque HOLD reading/cap payloads.
fn source_binding(q: &ThreePointInput) -> Result<String> {
    let c = &q.clock;
    let bit = |v: Option<f64>| v.map(f64::to_bits);
    let bytes = serde_json::to_vec(&json!({
        "domain":"clotho.iv-three-point-curvature-algebraic-source.v1",
        "case_id":q.case_id, "signal_unit":q.signal_unit,
        "event_bits":c.event_at_s.map(f64::to_bits), "receipt_bits":c.available_at_s.map(bit),
        "issue_bits":c.issue_at_s.to_bits(), "target_bits":c.target_at_s.to_bits(),
        "bounds_available_bits":bit(c.bounds_available_at_s), "cap_bits":bit(q.curvature_cap),
        "independent_bounds_qualified":c.independent_bounds_qualified,
        "qualified_clock":c.qualified_clock, "ordered_ties":c.ordered_ties,
        "exact_points_qualified":q.exact_points_qualified, "reading_bits":q.readings.map(bit),
    }))?;
    Ok(digest(&bytes))
}

fn endpoint(s: ExactSurd) -> Value {
    json!({"a_cf":s.a_cf, "sqrt_sign":s.sqrt_sign, "radicand_cf":s.radicand_cf})
}

fn freeze(q: &ThreePointInput) -> Result<(AlgebraicThreePointForecast, Vec<u8>)> {
    let p = forecast_three_point_curvature_algebraic(
        &q.clock,
        q.exact_points_qualified,
        q.curvature_cap,
        q.readings,
    )?;
    let source_sha256 = if p.status == "issued" {
        Some(source_binding(q)?)
    } else {
        None
    };
    let value = json!({
        "schema":ISSUED, "case_id":q.case_id, "signal_unit":q.signal_unit,
        "issue_at_s":q.clock.issue_at_s, "target_at_s":q.clock.target_at_s,
        "status":p.status, "source_sha256":source_sha256,
        "support_a_sqrt_r":p.support.clone().map(|es| es.map(endpoint)),
        "endpoints_attained":p.endpoints_attained,
        "width_a_sqrt_rs":p.width.as_ref().map(|w| json!({"a_cf":w.a_cf,"plus_radicands_cf":w.plus_radicands_cf})),
        "latest_pair_hull_cf":p.latest_pair_hull_cf,
        "all_pairs_intersection_cf":p.all_pairs_intersection_cf,
        "strict_width_gain_vs_all_pairs":p.strict_width_gain_vs_all_pairs,
        "strict_set_gain_vs_all_pairs":p.strict_set_gain_vs_all_pairs,
        "zero_in_support":p.zero_in_support,
        "scope":"One qualified undisturbed C2 latent trace, exact received past points, independent curvature cap. Endpoint is a + sqrt_sign*sqrt(r), exact binary CF coefficients. No rounded decision, measurement validation or statistical coverage. The hash binds inputs, not a trusted clock."
    });
    Ok((p, serde_json::to_vec(&value)?))
}

fn compare(
    q: &ThreePointInput,
    p: &AlgebraicThreePointForecast,
    issued_sha256: String,
    o: Observation,
) -> Result<Value> {
    let target = number(&o.target_at_s)?;
    let score = number(&o.score_at_s)?;
    let avail = o.available_at_s.as_ref().map(number).transpose()?;
    if o.schema != OBSERVED
        || o.case_id != q.case_id
        || o.signal_unit != q.signal_unit
        || o.issued_sha256 != issued_sha256
        || target != q.clock.target_at_s
    {
        return Err("Held case, unit, target time or frozen issue digest does not match".into());
    }
    if avail.is_some_and(|t| t < target) {
        return Err("Held receipt cannot precede its target event".into());
    }
    let by = |left, right| left < right || (o.ordered_ties && left == right);
    let status = if p.status != "issued" {
        "no_issued_support"
    } else if !o.qualified_held_latent_band {
        "unqualified_held_latent_band"
    } else if !avail.is_some_and(|t| by(target, t) && by(t, score)) {
        "held_not_available_at_score"
    } else if o.latent_band.is_none() {
        "missing_held_latent_band"
    } else {
        "scored"
    };
    let relation = if status == "scored" {
        let band = o
            .latent_band
            .as_ref()
            .and_then(Value::as_array)
            .filter(|xs| xs.len() == 2)
            .ok_or("Require a two-endpoint closed latent band")?;
        let result = p.score_closed_latent_band([number(&band[0])?, number(&band[1])?])?;
        result.map(|r| match r {
            HeldBandRelation::BelowSupport => "below_support",
            HeldBandRelation::AboveSupport => "above_support",
            HeldBandRelation::ContainedInSupport => "contained_in_support",
            HeldBandRelation::OverlapsSupport => "overlaps_support",
        })
    } else {
        None
    };
    Ok(json!({
        "schema":SCORED, "case_id":q.case_id, "signal_unit":q.signal_unit,
        "target_at_s":q.clock.target_at_s, "score_at_s":score, "issued_sha256":issued_sha256,
        "status":status, "relation":relation,
        "scope":"The closed observed band is independently qualified as the same latent targeted point. An intersection is not full containment or evidence of predictive accuracy. The frozen forecast is replayed from its past query; the held band never changes it."
    }))
}

pub(super) fn run(cmd: &str, opts: &HashMap<String, String>) -> Result<()> {
    let scoring = cmd == "score-iv-three-point-curvature-algebraic";
    if opts.keys().any(|k| {
        !matches!(k.as_str(), "--input" | "--out")
            && !(scoring && matches!(k.as_str(), "--issued" | "--observed"))
    }) {
        return Err("Unexpected algebraic three-point forecast option".into());
    }
    let input = read_input(Path::new(required(opts, "--input")?))?;
    let (p, canonical) = freeze(&input)?;
    let out = if scoring {
        let frozen = read_bounded_bytes(Path::new(required(opts, "--issued")?))?;
        if frozen != canonical {
            return Err(
                "Frozen algebraic issue is not byte-identical to its past-only replay".into(),
            );
        }
        let o =
            serde_json::from_slice(&read_query_bytes(Path::new(required(opts, "--observed")?))?)?;
        serde_json::to_vec(&compare(&input, &p, digest(&frozen), o)?)?
    } else {
        canonical
    };
    create_file(Path::new(required(opts, "--out")?), &out)
}
