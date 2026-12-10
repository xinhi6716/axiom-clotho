//! Rank preregistered sequential two-read schedules before either report arrives.
#[path = "iv_minimax_mixed_pair_command.rs"]
pub(crate) mod mixed;
use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::iv_calibrated_summary_region::{
    next_read::Earlier,
    pair_read::{plan, Cert, Outcome, Probe, Schedule, Target, World},
    Band, Clock, Fraction,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Prior {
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
    reference: Fraction,
    latent: Fraction,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ProbeWire {
    id: String,
    voltage: Fraction,
    reference: Fraction,
    latent: Fraction,
    acquire_tick: i64,
    available_tick: i64,
    cost: u32,
    attainable: bool,
    error: Band,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ScheduleWire {
    id: String,
    first: String,
    second: String,
    attainable: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Time {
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
    joint_independent_probe_errors_qualified: bool,
    nondisturbing_route_qualified: bool,
    target_preregistered: bool,
    clock: Option<Time>,
    gain: Option<Band>,
    offset: Option<Band>,
    calibration: Option<Vec<Prior>>,
    target: Option<Vec<TargetWire>>,
    probes: Option<Vec<ProbeWire>>,
    pairs: Option<Vec<ScheduleWire>>,
}
impl From<Prior> for Earlier {
    fn from(r: Prior) -> Self {
        Earlier {
            id: r.id,
            voltage: r.voltage,
            acquired_tick: r.acquired_tick,
            received_tick: r.received_tick,
            device: r.device,
            reference: r.reference,
            latent: r.latent,
        }
    }
}
impl From<TargetWire> for Target {
    fn from(r: TargetWire) -> Self {
        Target {
            id: r.id,
            voltage: r.voltage,
            weight: r.weight,
            reference: r.reference,
            latent: r.latent,
        }
    }
}
impl From<ScheduleWire> for Schedule {
    fn from(r: ScheduleWire) -> Self {
        Schedule {
            id: r.id,
            first: r.first,
            second: r.second,
            attainable: r.attainable,
        }
    }
}
fn world(w: World) -> Value {
    json!({"gain_cf":w.gain_cf,"offset_cf":w.offset_cf,"summary_cf":w.summary_cf,"knots_cf":w.knots_cf,"errors_cf":w.errors_cf})
}
fn certificate(c: Cert) -> Value {
    json!({"width_cf":c.width_cf,"same_report_cf":c.same_report_cf,"low_world":world(c.low_world),"high_world":world(c.high_world)})
}
fn eval(q: Query) -> Result<Value> {
    if q.schema != "clotho.iv-minimax-read-pair-query.v1" || !valid_id(&q.case_id) {
        return Err("invalid minimax pair query".into());
    }
    let mut z = json!({"schema":"clotho.iv-minimax-read-pair-result.v1","case_id":q.case_id,"registered_count":q.pairs.as_ref().map(Vec::len),"status":null,"certificate":null});
    if !(q.independent_calibration_qualified
        && q.joint_independent_probe_errors_qualified
        && q.nondisturbing_route_qualified
        && q.target_preregistered)
    {
        z["status"] = json!("hold_unqualified");
        return Ok(z);
    }
    let (Some(c),Some(g),Some(b),Some(r),Some(t),Some(p),Some(s))=(q.clock,q.gain,q.offset,q.calibration,q.target,q.probes,q.pairs) else {z["status"]=json!("hold_missing_input");return Ok(z)};
    let rows: Vec<_> = r.into_iter().map(Earlier::from).collect();
    let t: Vec<_> = t.into_iter().map(Target::from).collect();
    let p: Vec<_> = p
        .into_iter()
        .map(|r| Probe {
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
    let s: Vec<_> = s.into_iter().map(Schedule::from).collect();
    match plan(
        Clock {
            registered_tick: c.registered_tick,
            issue_tick: c.issue_tick,
            target_tick: c.target_tick,
        },
        g,
        b,
        &rows,
        &t,
        &p,
        &s,
    )? {
        Outcome::TimingHold => z["status"] = json!("hold_timing"),
        Outcome::Incompatible => z["status"] = json!("calibration_incompatible"),
        Outcome::Scored(r) => {
            z["status"] = json!(if r.eligible_count > 0 {
                "planned"
            } else {
                "hold_no_eligible"
            });
            z["certificate"] = json!({"registered_count":r.pairs.len(),"eligible_count":r.eligible_count,"no_read":certificate(r.no_read),
            "best_ids":r.best_ids,"latest_ids":r.latest_ids,"recommend_no_read":r.recommend_no_read,
            "pairs":r.pairs.into_iter().map(|v|json!({"id":v.id,"status":v.status,"worst_case":v.worst_case.map(certificate),"single_widths_cf":v.single_widths_cf})).collect::<Vec<_>>()});
        }
    }
    Ok(z)
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("unexpected minimax read pair option".into());
    }
    let q = serde_json::from_slice(&read_frozen(Path::new(required(opts, "--input")?))?)?;
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&eval(q)?)?,
    )
}
