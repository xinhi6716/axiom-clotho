//! Prospective one-read design, with zero access to held labels or a live instrument.
use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::iv_calibrated_summary_region::{
    next_read::{plan, Candidate, Earlier, Outcome, Target, Witness, World},
    Band, Clock, Fraction,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PriorWire {
    id: String,
    voltage: Fraction,
    acquired_tick: i64,
    received_tick: i64,
    device: Band,
    reference: Band,
    latent: Band,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TargetWire {
    id: String,
    voltage: Fraction,
    weight: Fraction,
    reference: Band,
    latent: Band,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CandidateWire {
    id: String,
    voltage: Fraction,
    acquire_tick: i64,
    available_tick: i64,
    cost: u32,
    attainable: bool,
    reference: Band,
    latent: Band,
    error: Band,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ClockWire {
    registered_tick: i64,
    issue_tick: i64,
    target_tick: i64,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    case_id: String,
    independent_calibration_qualified: bool,
    joint_hard_boxes_qualified: bool,
    nondisturbing_route_qualified: bool,
    target_weights_preregistered: bool,
    clock: Option<ClockWire>,
    gain: Option<Band>,
    offset: Option<Band>,
    calibration: Option<Vec<PriorWire>>,
    target: Option<Vec<TargetWire>>,
    candidates: Option<Vec<CandidateWire>>,
}
fn world(v: World) -> Value {
    json!({"gain_cf":v.gain_cf,"offset_cf":v.offset_cf,"summary_cf":v.summary_cf,"knots_cf":v.knots_cf,
        "observation":v.observation.map(|a|json!({"true_cf":a.true_cf,"error_cf":a.error_cf,
        "reference_cf":a.reference_cf,"latent_cf":a.latent_cf}))})
}
fn cert(w: Witness) -> Value {
    json!({"width_cf":w.width_cf,"same_report_cf":w.same_report_cf,
           "low_world":world(w.low_world),"high_world":world(w.high_world)})
}
fn evaluate(q: Query) -> Result<Value> {
    if q.schema != "clotho.iv-minimax-next-read-query.v1" || !valid_id(&q.case_id) {
        return Err("invalid minimax read query".into());
    }
    let count = q.candidates.as_ref().map(Vec::len);
    let mut out = json!({"schema":"clotho.iv-minimax-next-read-result.v1","case_id":q.case_id,
        "registered_count":count,"status":null,"certificate":null});
    if !(q.independent_calibration_qualified
        && q.joint_hard_boxes_qualified
        && q.nondisturbing_route_qualified
        && q.target_weights_preregistered)
    {
        out["status"] = json!("hold_unqualified");
        return Ok(out);
    }
    let (Some(c),Some(g),Some(b),Some(rows),Some(target),Some(candidates))=(q.clock,q.gain,q.offset,q.calibration,q.target,q.candidates) else {
        out["status"]=json!("hold_missing_input");return Ok(out);
    };
    let rows: Vec<_> = rows
        .into_iter()
        .map(|r| Earlier {
            id: r.id,
            voltage: r.voltage,
            acquired_tick: r.acquired_tick,
            received_tick: r.received_tick,
            device: r.device,
            reference: r.reference,
            latent: r.latent,
        })
        .collect();
    let target: Vec<_> = target
        .into_iter()
        .map(|r| Target {
            id: r.id,
            voltage: r.voltage,
            weight: r.weight,
            reference: r.reference,
            latent: r.latent,
        })
        .collect();
    let candidates: Vec<_> = candidates
        .into_iter()
        .map(|r| Candidate {
            id: r.id,
            voltage: r.voltage,
            acquire_tick: r.acquire_tick,
            available_tick: r.available_tick,
            cost: r.cost,
            attainable: r.attainable,
            reference: r.reference,
            latent: r.latent,
            error: r.error,
        })
        .collect();
    match plan(
        Clock {
            registered_tick: c.registered_tick,
            issue_tick: c.issue_tick,
            target_tick: c.target_tick,
        },
        g,
        b,
        &rows,
        &target,
        &candidates,
    )? {
        Outcome::TimingHold => out["status"] = json!("hold_timing"),
        Outcome::Incompatible => out["status"] = json!("calibration_incompatible"),
        Outcome::Scored(a) => {
            out["status"] = if a.eligible_count > 0 {
                json!("planned")
            } else {
                json!("hold_no_eligible")
            };
            out["certificate"] = json!({"no_read":cert(a.no_read),"registered_count":candidates.len(),"eligible_count":a.eligible_count,
                "recommend_no_read":a.recommend_no_read,"best_ids":a.best_ids,"latest_ids":a.latest_ids,
                "candidates":a.candidates.into_iter().map(|x|json!({"id":x.id,"status":x.status,
                "worst_case":x.worst_case.map(cert)})).collect::<Vec<_>>()});
        }
    }
    Ok(out)
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts
        .keys()
        .any(|k| !matches!(k.as_str(), "--input" | "--out"))
    {
        return Err("unexpected minimax read option".into());
    }
    let q = serde_json::from_slice(&read_frozen(Path::new(required(opts, "--input")?))?)?;
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&evaluate(q)?)?,
    )
}
