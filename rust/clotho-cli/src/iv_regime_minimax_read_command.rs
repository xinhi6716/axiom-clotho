//! Data-independent, finite-catalogue reveal selection; no observation/outcome input.
use super::{create_file, iv_shared_lead_tree_score::read_frozen, required, Result};
use clotho_core::iv_calibrated_summary_region::{
    regime_read::{plan, Candidate, Certificate, Mode, Outcome, ReadLaw, Target, World},
    Band, Fraction,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    catalogue_and_calibration_qualified: bool,
    joint_hard_bounds_qualified: bool,
    nonintervening_reveal_qualified: bool,
    clean_target_law_qualified: bool,
    clock: [i64; 3],
    modes: Vec<M>,
    target: T,
    candidates: Vec<A>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct M {
    id: String,
    vertices: Vec<[Fraction; 2]>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct T {
    id: String,
    voltage: Fraction,
    reference: Fraction,
    latent: Fraction,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct E {
    mode: String,
    bias: Fraction,
    error: Band,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct A {
    id: String,
    voltage: Fraction,
    reference: Fraction,
    latent: Fraction,
    cost: u32,
    attainable: bool,
    acquire_tick: i64,
    available_tick: i64,
    laws: Vec<E>,
}
fn world(w: World) -> Value {
    json!({"mode":w.mode,"gain_cf":w.gain_cf,"offset_cf":w.offset_cf,
           "error_cf":w.error_cf,"clean_target_cf":w.clean_target_cf})
}
fn cert(c: Certificate) -> Value {
    json!({"width_cf":c.width_cf,"report_cf":c.report_cf,"low":world(c.low),"high":world(c.high)})
}
fn evaluate(p: Query) -> Result<Value> {
    if p.schema != "clotho.iv-regime-minimax-read-query.v1" {
        return Err("unsupported regime minimax query".into());
    }
    let schema = "clotho.iv-regime-minimax-read-result.v1";
    let hold = |reason: &str| json!({"schema":schema,"status":reason,"plan":null});
    if !(p.catalogue_and_calibration_qualified
        && p.joint_hard_bounds_qualified
        && p.nonintervening_reveal_qualified
        && p.clean_target_law_qualified)
    {
        return Ok(hold("hold_unqualified"));
    }
    let modes = p
        .modes
        .into_iter()
        .map(|m| Mode {
            id: m.id,
            vertices: m.vertices,
        })
        .collect::<Vec<_>>();
    let t = p.target;
    let target = Target {
        id: t.id,
        voltage: t.voltage,
        reference: t.reference,
        latent: t.latent,
    };
    let menu = p
        .candidates
        .into_iter()
        .map(|a| Candidate {
            id: a.id,
            voltage: a.voltage,
            reference: a.reference,
            latent: a.latent,
            cost: a.cost,
            attainable: a.attainable,
            acquire_tick: a.acquire_tick,
            available_tick: a.available_tick,
            laws: a
                .laws
                .into_iter()
                .map(|e| ReadLaw {
                    mode: e.mode,
                    bias: e.bias,
                    error: e.error,
                })
                .collect(),
        })
        .collect::<Vec<_>>();
    match plan(p.clock, &modes, &target, &menu)? {
        Outcome::HoldTiming => Ok(hold("hold_timing")),
        Outcome::Done(z) => {
            let scores:Vec<_>=z.scores.into_iter().map(|a|json!({"id":a.id,"status":a.status,
                "unidentified":a.unidentified.map(cert),"same_mode_only":a.same_mode_only.map(cert)})).collect();
            Ok(
                json!({"schema":schema,"status":if z.best_ids.is_empty() {"hold_no_eligible"}else{"planned"},
                "plan":{"best_ids":z.best_ids,"same_mode_only_best_ids":z.same_mode_only_best_ids,
                "no_read_extent_cf":z.no_read_cf,"no_read_ties_best":z.no_read_ties_best,"candidates":scores}}),
            )
        }
    }
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("unexpected regime minimax option".into());
    }
    let q: Query = serde_json::from_slice(&read_frozen(Path::new(required(opts, "--input")?))?)?;
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&evaluate(q)?)?,
    )
}
