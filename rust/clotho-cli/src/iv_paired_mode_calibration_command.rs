//! Calibrate one simultaneous band on a complete, ordered sequence of modes per physical owner.
use super::{
    iv_complete_grid_ridge_command::{check_signed_grid, Knot},
    iv_owner_mode_calibration_command::{digest, file, safe_json, sha},
    iv_square_transfer_command::valid_id,
    required,
    ridge_inference::publish,
    Result,
};
use clotho_core::{
    iv_common_decay_contrast::Fraction, iv_owner_mode_band as core, iv_short_clock_moments::Exact,
};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    path::Path,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Plan {
    schema: String,
    pub(super) protocol_id: String,
    pub(super) fixture_id: String,
    pub(super) policy_id: String,
    pub(super) model_sha256: String,
    pub(super) modes: Vec<String>,
    pub(super) grid: Vec<Knot>,
    pub(super) scales_a: Vec<Fraction>,
    pub(super) repeat_ids: Vec<String>,
    pub(super) alpha: Fraction,
    pub(super) registered_tick: i64,
    pub(super) fit_frozen_tick: i64,
    pub(super) training_owners: Vec<String>,
    pub(super) calibration_owners: Vec<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Repeat {
    id: String,
    tick: i64,
    curve_a: Option<Vec<f64>>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Cell {
    pub(super) owner: String,
    pub(super) mode: String,
    pub(super) mode_ready_tick: i64,
    pub(super) issued_tick: i64,
    pub(super) sweep_start_tick: i64,
    pub(super) revealed_tick: i64,
    pub(super) predicted_a: Vec<f64>,
    repeats: Vec<Repeat>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OwnerSeal {
    owner: String,
    predictions_sha256: String,
    recorded_tick: i64,
    independent_pre_acquisition_publication_qualified: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Cal {
    schema: String,
    plan_sha256: String,
    independently_recorded_plan_tick: i64,
    independent_plan_record_qualified: bool,
    matched_actual_owners_modes_and_grid_qualified: bool,
    unchanged_paired_sequence_exchangeability_qualified: bool,
    pub(super) ready_tick: i64,
    prediction_seals: Vec<OwnerSeal>,
    pub(super) rows: Vec<Cell>,
}
fn tag(h: &mut Sha256, s: &str) {
    h.update((s.len() as u32).to_be_bytes());
    h.update(s.as_bytes());
}
/// Fingerprint of *all* pre-acquisition centers for a physical owner, in the
/// registered order. The receipt binds no later realized voltages, times or currents.
pub(super) fn owner_issue_hash(plan_hash: &str, owner: &str, ordered: &[&Cell]) -> String {
    let mut h = Sha256::new();
    h.update(b"clotho.iv-paired-mode-owner-predictions.v1\0");
    tag(&mut h, plan_hash);
    tag(&mut h, owner);
    for c in ordered {
        tag(&mut h, &c.mode);
        h.update(c.issued_tick.to_be_bytes());
        h.update((c.predicted_a.len() as u32).to_be_bytes());
        for v in &c.predicted_a {
            h.update(v.to_bits().to_be_bytes());
        }
    }
    format!("{:x}", h.finalize())
}
fn unique(v: &[String]) -> bool {
    v.iter().all(|s| valid_id(s)) && v.iter().collect::<BTreeSet<_>>().len() == v.len()
}
fn render(scores: &[Exact], alpha: Fraction, parts: usize) -> Result<Value> {
    let (k, r) = core::rank_share(scores, alpha, parts)?;
    Ok(
        json!({"calibration_owners":scores.len(),"order_rank":k,"radius_cf":r,
        "status":if r.is_some(){"finite"}else{"hold_missing_finite_rank"}}),
    )
}
pub(super) fn replay(plan_raw: &[u8], raw: &[u8]) -> Result<(Plan, Cal, Value)> {
    safe_json(plan_raw)?;
    safe_json(raw)?;
    let p: Plan = serde_json::from_slice(plan_raw)?;
    let c: Cal = serde_json::from_slice(raw)?;
    let plan_hash = digest(plan_raw);
    if p.schema != "clotho.iv-paired-mode-plan.v1"
        || c.schema != "clotho.iv-paired-mode-calibration.v1"
        || c.plan_sha256 != plan_hash
        || !sha(&p.model_sha256)
        || [&p.protocol_id, &p.fixture_id, &p.policy_id]
            .into_iter()
            .any(|s| !valid_id(s))
        || !(2..=64).contains(&p.modes.len())
        || !(1..=128).contains(&p.repeat_ids.len())
        || !(4..=512).contains(&p.grid.len())
        || p.scales_a.len() != p.grid.len()
        || p.scales_a.iter().any(|[a, b]| *a <= 0 || *b <= 0)
        || !(1..=2048).contains(&p.training_owners.len())
        || p.calibration_owners.len() > 2048
        || p.calibration_owners.len() * p.modes.len() > 4096
        || !unique(&p.modes)
        || !unique(&p.repeat_ids)
        || !unique(&p.training_owners)
        || !unique(&p.calibration_owners)
    {
        return Err("invalid paired plan bindings, identities, dimensions or scale".into());
    }
    check_signed_grid(&p.grid)?;
    core::rank(&[], p.alpha)?;
    let owners = p
        .calibration_owners
        .iter()
        .map(String::as_str)
        .collect::<BTreeSet<_>>();
    let modes = p.modes.iter().map(String::as_str).collect::<BTreeSet<_>>();
    let repeats = p
        .repeat_ids
        .iter()
        .map(String::as_str)
        .collect::<BTreeSet<_>>();
    if p.training_owners
        .iter()
        .any(|x| owners.contains(x.as_str()))
    {
        return Err("physical training and calibration owners overlap".into());
    }
    let mut cells = BTreeMap::new();
    for r in &c.rows {
        if !owners.contains(r.owner.as_str())
            || !modes.contains(r.mode.as_str())
            || cells
                .insert((r.owner.as_str(), r.mode.as_str()), r)
                .is_some()
        {
            return Err("unregistered or duplicate calibration owner/mode".into());
        }
        let mut ids = BTreeSet::new();
        if r.repeats
            .iter()
            .any(|x| !repeats.contains(x.id.as_str()) || !ids.insert(x.id.as_str()))
        {
            return Err("duplicate or substituted repeat id".into());
        }
        if r.predicted_a.len() != p.grid.len() || !r.predicted_a.iter().all(|y| y.is_finite()) {
            return Err("invalid historical complete center".into());
        }
        if r.repeats
            .iter()
            .filter_map(|x| x.curve_a.as_ref())
            .any(|v| v.iter().any(|y| !y.is_finite()) || v.len() > p.grid.len())
        {
            return Err("invalid held calibration curve width or nonfinite observation".into());
        }
    }
    let mut seals = BTreeMap::new();
    for s in &c.prediction_seals {
        if !owners.contains(s.owner.as_str())
            || !sha(&s.predictions_sha256)
            || seals.insert(s.owner.as_str(), s).is_some()
        {
            return Err("duplicate, malformed, or unregistered prior owner receipt".into());
        }
    }
    let qualified = p.fit_frozen_tick <= p.registered_tick
        && p.registered_tick <= c.independently_recorded_plan_tick
        && c.independently_recorded_plan_tick < c.ready_tick
        && c.independent_plan_record_qualified
        && c.matched_actual_owners_modes_and_grid_qualified
        && c.unchanged_paired_sequence_exchangeability_qualified;
    let mut summaries = Vec::new();
    let mut scores = Vec::new();
    let mut by_mode = vec![Vec::<Exact>::new(); p.modes.len()];
    let mut complete = 0usize;
    for id in &p.calibration_owners {
        let ordered = p
            .modes
            .iter()
            .filter_map(|m| cells.get(&(id.as_str(), m.as_str())).copied())
            .collect::<Vec<_>>();
        let missing = p
            .modes
            .iter()
            .filter(|m| !cells.contains_key(&(id.as_str(), m.as_str())))
            .collect::<Vec<_>>();
        let mut incomplete = Vec::new();
        let mut current = Vec::new();
        let mut times = true;
        let mut prev = None;
        for cell in &ordered {
            let first = cell.sweep_start_tick;
            times &= c.independently_recorded_plan_tick <= cell.mode_ready_tick
                && cell.mode_ready_tick < cell.issued_tick
                && prev.map_or(true, |last| last < first)
                && first < cell.revealed_tick
                && cell.revealed_tick <= c.ready_tick;
            let rep = cell
                .repeats
                .iter()
                .map(|r| (r.id.as_str(), r))
                .collect::<BTreeMap<_, _>>();
            let registered = p
                .repeat_ids
                .iter()
                .filter_map(|id| rep.get(id.as_str()).copied())
                .collect::<Vec<_>>();
            if registered.len() != p.repeat_ids.len()
                || registered
                    .iter()
                    .any(|r| r.curve_a.as_ref().map_or(true, |v| v.len() != p.grid.len()))
            {
                incomplete.push(cell.mode.as_str());
                continue;
            }
            let last = registered
                .last()
                .expect("nonempty registered repeat roster")
                .tick;
            times &= registered[0].tick == first
                && registered.windows(2).all(|w| w[0].tick < w[1].tick)
                && last < cell.revealed_tick;
            prev = Some(last);
        }
        let fully_observed = missing.is_empty() && incomplete.is_empty();
        complete += usize::from(fully_observed);
        let mut status = "complete_qualified";
        if !fully_observed {
            status = "hold_incomplete_registered_cells";
        } else if !qualified {
            status = "hold_unqualified_plan_owner_identity_or_exchangeability";
        } else if let Some(seal) = seals.get(id.as_str()) {
            if !times
                || !seal.independent_pre_acquisition_publication_qualified
                || seal.recorded_tick >= ordered[0].sweep_start_tick
                || ordered.iter().any(|x| x.issued_tick > seal.recorded_tick)
            {
                status = "hold_chronology_receipt_or_order";
            } else if owner_issue_hash(&plan_hash, id, &ordered) != seal.predictions_sha256 {
                return Err(
                    "independent owner receipt does not bind these exact ordered predictions"
                        .into(),
                );
            }
        } else {
            status = "hold_missing_prior_joint_receipt";
        }
        let mut peak = None;
        if status == "complete_qualified" {
            for (j, cell) in ordered.iter().enumerate() {
                let ys = cell
                    .repeats
                    .iter()
                    .map(|r| r.curve_a.clone().expect("checked complete curve"))
                    .collect::<Vec<_>>();
                let s = core::score(&cell.predicted_a, &ys, &p.scales_a)?;
                by_mode[j].push(s.clone());
                current.push(s);
            }
            let m = core::paired_max(&current)?;
            scores.push(m.clone());
            peak = Some(m);
        }
        summaries.push(json!({"owner":id,"status":status,"missing_modes":missing,"incomplete_modes":incomplete,"mode_scores_cf":if current.is_empty(){None}else{Some(current)},"max_normalized_residual_cf":peak}));
    }
    let usable = qualified && scores.len() == p.calibration_owners.len();
    let mut out = json!({"schema":"clotho.iv-paired-mode-calibration-result.v1","plan_sha256":plan_hash,
        "input_sha256":digest(raw),"model_sha256":p.model_sha256,"policy_id":p.policy_id,"protocol_id":p.protocol_id,"fixture_id":p.fixture_id,
        "registered_tick":p.registered_tick,"ready_tick":c.ready_tick,"modes":p.modes,"repeat_ids":p.repeat_ids,
        "registered_owners":p.calibration_owners.len(),"fully_observed_owners":complete,"fully_qualified_owners":scores.len(),
        "observed_mode_cells":cells.len(),"registered_mode_cells":p.modes.len()*p.calibration_owners.len(),
        "status":if usable{"calibrated"}else{"hold_incomplete_or_unqualified_registered_cohort"},
        "alpha":p.alpha,"joint":null,"bonferroni":null,"separate":null,"owner_scores":summaries});
    if usable {
        out["joint"] = render(&scores, p.alpha, 1)?;
        let mut b = BTreeMap::new();
        let mut m = BTreeMap::new();
        for (mname, v) in p.modes.iter().zip(&by_mode) {
            b.insert(mname, render(v, p.alpha, p.modes.len())?);
            m.insert(mname, render(v, p.alpha, 1)?);
        }
        out["bonferroni"] = json!(b);
        out["separate"] = json!(m);
    }
    Ok((p, c, out))
}
pub(super) fn run(o: &HashMap<String, String>) -> Result<()> {
    if o.keys()
        .any(|k| !matches!(k.as_str(), "--input" | "--plan" | "--out"))
    {
        return Err("only plan, calibration input and new output accepted".into());
    }
    let (_, _, v) = replay(&file(o, "--plan")?, &file(o, "--input")?)?;
    publish(Path::new(required(o, "--out")?), &serde_json::to_vec(&v)?)
}
