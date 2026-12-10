//! Freeze a second-action policy before either registered report arrives.
mod receipts;
use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::iv_calibrated_summary_region::{
    adaptive_read::{plan, Outcome},
    next_read::Earlier,
    pair_read::{Cert, Probe, Target, World},
    Band, Clock, Fraction,
};
pub(super) use receipts::{apply, choose};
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
    first: Option<ProbeWire>,
    second: Option<Vec<ProbeWire>>,
}
fn world(w: World) -> Value {
    json!({"gain_cf":w.gain_cf,"offset_cf":w.offset_cf,"summary_cf":w.summary_cf,"knots_cf":w.knots_cf,"errors_cf":w.errors_cf})
}
fn certificate(c: Cert) -> Value {
    json!({"width_cf":c.width_cf,"same_report_cf":c.same_report_cf,"low_world":world(c.low_world),"high_world":world(c.high_world)})
}
enum Mode<'a> {
    Plan,
    Choose(Fraction),
    Apply(Fraction, &'a str, Fraction),
}
fn eval(q: Query, mode: Mode<'_>) -> Result<Value> {
    if q.schema != "clotho.iv-adaptive-second-read-query.v1" || !valid_id(&q.case_id) {
        return Err("invalid adaptive second-read query".into());
    }
    let mut z = json!({"schema":"clotho.iv-adaptive-second-read-result.v1","case_id":q.case_id,"registered_count":q.second.as_ref().map(Vec::len),"status":null,"certificate":null});
    if !(q.independent_calibration_qualified
        && q.joint_independent_probe_errors_qualified
        && q.nondisturbing_route_qualified
        && q.target_preregistered)
    {
        z["status"] = json!("hold_unqualified");
        return Ok(z);
    }
    let (Some(c),Some(g),Some(b),Some(r),Some(t),Some(f),Some(s))=(q.clock,q.gain,q.offset,q.calibration,q.target,q.first,q.second) else {z["status"]=json!("hold_missing_input");return Ok(z)};
    let rows: Vec<_> = r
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
    let t: Vec<_> = t
        .into_iter()
        .map(|r| Target {
            id: r.id,
            voltage: r.voltage,
            weight: r.weight,
            reference: r.reference,
            latent: r.latent,
        })
        .collect();
    let probe = |r: ProbeWire| Probe {
        id: r.id,
        voltage: r.voltage,
        acquire_tick: r.acquire_tick,
        available_tick: r.available_tick,
        cost: r.cost,
        attainable: r.attainable,
        reference: r.reference,
        latent: r.latent,
        error: r.error,
    };
    let f = probe(f);
    let s: Vec<_> = s.into_iter().map(probe).collect();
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
        &f,
        &s,
    )? {
        Outcome::Hold(status) => z["status"] = json!(status),
        Outcome::Scored(r) => {
            match mode {
                Mode::Choose(x) => {
                    return Ok(match r.choose(x)? {
                        Some((id, ids, width)) => {
                            json!({"status":"chosen","selected_id":id,"best_ids":ids,"minimax_width_cf":width})
                        }
                        None => json!({"status":"hold_first_outside_support"}),
                    })
                }
                Mode::Apply(x, id, y) => {
                    return Ok(match r.condition(x, id, y)? {
                        Some((lo, hi)) => {
                            json!({"status":"conditioned","target_band_cf":[lo.summary_cf,hi.summary_cf],"low_world":world(lo),"high_world":world(hi)})
                        }
                        None => json!({"status":"hold_reports_incompatible"}),
                    })
                }
                Mode::Plan => {}
            }
            z["status"] = json!("planned");
            z["certificate"] = json!({
                "adaptive_width_cf":r.adaptive_width_cf, "best_fixed_width_cf":r.best_fixed_width_cf,"best_fixed_ids":r.best_fixed_ids,"worst_first_cf":r.worst_first_cf,
                "fixed":r.fixed.into_iter().map(|v|json!({"id":v.id,"width_cf":v.width_cf,"envelope_cf":v.envelope_cf})).collect::<Vec<_>>(),
                "knots":r.knots.into_iter().map(|v|json!({"first_cf":v.first_cf,"width_cf":v.width_cf,"best_ids":v.best_ids})).collect::<Vec<_>>(),
                "open_cells":r.open_cells.into_iter().map(|v|json!({"first_lo_cf":v.first_lo_cf,"first_hi_cf":v.first_hi_cf,"best_ids":v.best_ids})).collect::<Vec<_>>(),
                "excluded":r.excluded.into_iter().map(|(id,status)|json!({"id":id,"status":status})).collect::<Vec<_>>(),
                "worst_witnesses":r.worst_witnesses.into_iter().map(|(id,c)|{let mut x=certificate(c);x["id"]=json!(id);x}).collect::<Vec<_>>()
            });
        }
    }
    Ok(z)
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("unexpected adaptive second-read option".into());
    }
    let raw = read_frozen(Path::new(required(opts, "--input")?))?;
    let q = serde_json::from_slice(&raw)?;
    let mut out = eval(q, Mode::Plan)?;
    out["plan_sha256"] = json!(receipts::digest(&raw));
    out["fallback"] = json!("hold_without_second_evidence");
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&out)?,
    )
}
