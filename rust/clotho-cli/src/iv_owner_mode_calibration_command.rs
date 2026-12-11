use super::{
    iv_complete_grid_ridge_command::{check_signed_grid, Knot},
    iv_shared_lead_tree_score::read_frozen,
    iv_square_transfer_command::valid_id,
    numeric_json, required,
    ridge_inference::publish,
    Result,
};
use clotho_core::{iv_common_decay_contrast::Fraction, iv_owner_mode_band as core};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    path::Path,
};

pub(super) fn digest(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}
pub(super) fn sha(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|x| x.is_ascii_digit() || (b'a'..=b'f').contains(&x))
}
pub(super) fn safe_json(b: &[u8]) -> Result<()> {
    numeric_json::reject_numeric_underflow(b)
}
pub(super) fn file(o: &HashMap<String, String>, key: &str) -> Result<Vec<u8>> {
    read_frozen(Path::new(required(o, key)?))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Row {
    pub(super) owner: String,
    pub(super) mode: String,
    pub(super) mode_ready_tick: i64,
    pub(super) issued_tick: i64,
    pub(super) sweep_start_tick: i64,
    independently_recorded_issue_tick: Option<i64>,
    independent_pre_acquisition_publication_qualified: bool,
    pub(super) revealed_tick: i64,
    pub(super) predicted_a: Vec<f64>,
    repeat_ticks: Vec<i64>,
    repeats_a: Vec<Vec<f64>>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Cal {
    schema: String,
    pub(super) protocol_id: String,
    pub(super) fixture_id: String,
    pub(super) grid: Vec<Knot>,
    pub(super) policy_id: String,
    pub(super) model_sha256: String,
    pub(super) modes: Vec<String>,
    pub(super) scales_a: Vec<Fraction>,
    pub(super) required_repeats_per_owner: usize,
    alpha: Fraction,
    pub(super) registered_tick: i64,
    pub(super) fit_frozen_tick: i64,
    pub(super) ready_tick: i64,
    pub(super) training_owners: Vec<String>,
    owner_identities_qualified: bool,
    policy_unchanged_owner_exchangeability_qualified: bool,
    pub(super) rows: Vec<Row>,
}
pub(super) fn replay(raw: &[u8]) -> Result<(Cal, Value)> {
    safe_json(raw)?;
    let q: Cal = serde_json::from_slice(raw)?;
    if q.schema != "clotho.iv-owner-mode-calibration.v1"
        || !sha(&q.model_sha256)
        || [&q.protocol_id, &q.fixture_id, &q.policy_id]
            .into_iter()
            .any(|x| !valid_id(x))
        || !(1..=64).contains(&q.modes.len())
        || !(1..=2048).contains(&q.training_owners.len())
        || !(4..=512).contains(&q.grid.len())
        || !(1..=128).contains(&q.required_repeats_per_owner)
        || q.scales_a.len() != q.grid.len()
        || q.scales_a.iter().any(|x| x[0] <= 0 || x[1] <= 0)
        || q.rows.len() > 2048
        || q.modes
            .iter()
            .chain(q.training_owners.iter())
            .any(|s| !valid_id(s))
    {
        return Err("invalid owner-mode calibration identity, scope, scales or array sizes".into());
    }
    check_signed_grid(&q.grid)?;
    core::rank(&[], q.alpha)?;
    let roster = q.modes.iter().map(String::as_str).collect::<BTreeSet<_>>();
    let mut used = q
        .training_owners
        .iter()
        .map(String::as_str)
        .collect::<BTreeSet<_>>();
    if used.len() != q.training_owners.len() || roster.len() != q.modes.len() {
        return Err("duplicate registered mode or training owner".into());
    }
    if q.rows
        .iter()
        .any(|r| !valid_id(&r.owner) || !used.insert(&r.owner) || !roster.contains(r.mode.as_str()))
    {
        return Err(
            "owner overlap or duplicate across modes, or unregistered calibration mode".into(),
        );
    }
    let incomplete = q.rows.iter().any(|r| {
        r.repeats_a.len() != q.required_repeats_per_owner
            || r.repeat_ticks.len() != q.required_repeats_per_owner
            || r.repeat_ticks.first() != Some(&r.sweep_start_tick)
            || r.repeat_ticks.windows(2).any(|w| w[0] >= w[1])
            || r.repeat_ticks
                .last()
                .map_or(true, |t| *t >= r.revealed_tick)
    });
    let gate=if !q.owner_identities_qualified||!q.policy_unchanged_owner_exchangeability_qualified {
        Some("hold_unqualified_physical_owners_or_mode_exchangeability")
    } else if incomplete {
        Some("hold_incomplete_registered_calibration_repeats")
    } else if !(q.registered_tick<=q.fit_frozen_tick && q.fit_frozen_tick<q.ready_tick)
      ||q.rows.iter().any(|r|!(q.registered_tick<=r.mode_ready_tick&&r.mode_ready_tick<r.issued_tick&&q.fit_frozen_tick<r.issued_tick&&r.independent_pre_acquisition_publication_qualified&& matches!(r.independently_recorded_issue_tick,Some(t) if r.issued_tick<=t&&t<r.sweep_start_tick)&&r.sweep_start_tick<r.revealed_tick&&r.revealed_tick<=q.ready_tick)){
        Some("hold_nonprospective_mode_or_calibration_chronology")
    } else {None};
    let mut out = json!({"schema":"clotho.iv-owner-mode-calibration-result.v1","status":gate.unwrap_or("calibrated"),
      "input_sha256":digest(raw),"model_sha256":q.model_sha256,"protocol_id":q.protocol_id,"fixture_id":q.fixture_id,"policy_id":q.policy_id,
      "ready_tick":q.ready_tick,"required_repeats_per_owner":q.required_repeats_per_owner,"alpha":q.alpha,"modes":null,"pooled":null,"owner_scores":null});
    if gate.is_none() {
        let mut score_map = BTreeMap::<&str, Vec<_>>::new();
        let mut pooled = Vec::new();
        let mut owners = Vec::new();
        for row in &q.rows {
            let s = core::score(&row.predicted_a, &row.repeats_a, &q.scales_a)?;
            owners.push(json!({"owner":row.owner,"mode":row.mode,"max_normalized_residual_cf":s,"observed_repeats":row.repeats_a.len()}));
            score_map.entry(&row.mode).or_default().push(s.clone());
            pooled.push(s);
        }
        let render = |scores: &[clotho_core::iv_short_clock_moments::Exact]| -> Result<Value> {
            let (k, r) = core::rank(scores, q.alpha)?;
            Ok(
                json!({"calibration_owners":scores.len(),"order_rank":k,"radius_cf":r,
             "status":if r.is_some(){"finite"}else{"hold_missing_finite_rank"}}),
            )
        };
        let mut m = BTreeMap::new();
        for mode in &q.modes {
            m.insert(
                mode,
                render(
                    score_map
                        .get(mode.as_str())
                        .map(Vec::as_slice)
                        .unwrap_or(&[]),
                )?,
            );
        }
        out["modes"] = json!(m);
        out["pooled"] = render(&pooled)?;
        out["owner_scores"] = json!(owners);
    }
    Ok((q, out))
}
pub(super) fn run(o: &HashMap<String, String>) -> Result<()> {
    if o.keys().any(|k| !matches!(k.as_str(), "--input" | "--out")) {
        return Err("only calibration input and new output accepted".into());
    }
    let (_, out) = replay(&file(o, "--input")?)?;
    publish(Path::new(required(o, "--out")?), &serde_json::to_vec(&out)?)
}
