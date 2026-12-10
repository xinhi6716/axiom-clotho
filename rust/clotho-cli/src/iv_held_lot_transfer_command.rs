//! Compare prespecified, post-target curve losses on one digest-bound held-lot roster.
use super::{create_file, iv_shared_lead_tree_score::read_frozen, required, Result};
use clotho_core::iv_held_lot_transfer as gate;
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, path::Path};
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Reg {
    schema: String,
    candidate_id: String,
    baseline_id: String,
    information_set_id: String,
    knot_mask_id: String,
    asinh_scale_a: [i64; 2],
    loss_denominators: [i64; 2],
    comparison_and_roster_frozen_before_labels: bool,
    disjoint_held_owners_and_lots: bool,
    independent_fair_lot_signs_under_null: bool,
    #[serde(default)]
    independent_material_success_at_most_half_under_null: bool,
    lots: Vec<Lot>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Lot {
    lot_id: String,
    owner_ids: Vec<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Loss {
    raw_mae_a: [i64; 2],
    asinh_mae: [i64; 2],
}
impl From<Loss> for gate::ArmLoss {
    fn from(x: Loss) -> Self {
        Self {
            raw_mae_a: x.raw_mae_a,
            asinh_mae: x.asinh_mae,
        }
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Pair {
    lot_id: String,
    owner_id: String,
    common_complete_curve_qualified: bool,
    candidate: Option<Loss>,
    baseline: Option<Loss>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Held {
    schema: String,
    registration_sha256: String,
    rows: Vec<Pair>,
}
fn score(reg_bytes: &[u8], held_bytes: &[u8]) -> Result<Value> {
    let r: Reg = serde_json::from_slice(reg_bytes)?;
    let h: Held = serde_json::from_slice(held_bytes)?;
    let digest = format!("{:x}", Sha256::digest(reg_bytes));
    if r.schema != "clotho.iv-held-lot-registration.v1"
        || h.schema != "clotho.iv-held-lot-losses.v1"
        || h.registration_sha256 != digest
    {
        return Err("Held-lot schema or exact registered-manifest SHA256 mismatch".into());
    }
    let r = gate::Registration {
        candidate_id: r.candidate_id,
        baseline_id: r.baseline_id,
        information_set_id: r.information_set_id,
        knot_mask_id: r.knot_mask_id,
        asinh_scale_a: r.asinh_scale_a,
        loss_denominators: r.loss_denominators,
        comparison_and_roster_frozen_before_labels: r.comparison_and_roster_frozen_before_labels,
        disjoint_held_owners_and_lots: r.disjoint_held_owners_and_lots,
        independent_fair_lot_signs_under_null: r.independent_fair_lot_signs_under_null,
        independent_material_success_at_most_half_under_null: r
            .independent_material_success_at_most_half_under_null,
        lots: r
            .lots
            .into_iter()
            .map(|l| gate::RegisteredLot {
                lot_id: l.lot_id,
                owner_ids: l.owner_ids,
            })
            .collect(),
    };
    let rows: Vec<_> = h
        .rows
        .into_iter()
        .map(|p| gate::Evidence {
            lot_id: p.lot_id,
            owner_id: p.owner_id,
            common_complete_curve_qualified: p.common_complete_curve_qualified,
            candidate: p.candidate.map(Into::into),
            baseline: p.baseline.map(Into::into),
        })
        .collect();
    let c = gate::compare(&r, &rows)?;
    let lots:Vec<_>=c.rows.iter().map(|l| json!({"lot_id":l.lot_id,"offered_owners":l.offered_owners,"qualified_owners":l.qualified_owners,
        "raw_comparison":l.raw_comparison,"material_margin_win":l.material_margin_win,"means_cf":l.means_cf})).collect();
    let tail = c
        .sign_p
        .map(|[n, d]| json!({"numerator":n.to_string(),"denominator":d.to_string()}));
    let joint_tail = c
        .joint_margin_p
        .map(|[n, d]| json!({"numerator":n.to_string(),"denominator":d.to_string()}));
    Ok(
        json!({"schema":"clotho.iv-held-lot-transfer-score.v1","registration_sha256":digest,"candidate_id":r.candidate_id,"baseline_id":r.baseline_id,
        "information_set_id":r.information_set_id,"knot_mask_id":r.knot_mask_id,"asinh_scale_a":r.asinh_scale_a,"status":c.status,
        "offered_lots":r.lots.len(),"complete_lots":c.complete_lots,"offered_owners":c.offered_owners,"qualified_owners":c.qualified_owners,
        "raw_sign_wins":c.raw_sign_wins,"raw_sign_losses":c.raw_sign_losses,"raw_sign_ties":c.raw_sign_ties,
        "joint_material_lot_wins":c.joint_material_lot_wins,"joint_material_lot_wins_denominator":r.lots.len(),
        "joint_margin_p":joint_tail,"joint_margin_pass":c.joint_margin_pass,
        "equal_lot_means_cf":c.equal_lot_means_cf,"raw_strict_five_percent":c.raw_strict_five_percent,
        "asinh_nondegradation":c.asinh_nondegradation,"descriptive_pass":c.descriptive_pass,
        "sign_p":tail,"gate_pass":c.gate_pass,"rows":lots,
        "scope":"Exact arithmetic on declared owner losses, not reconstruction of raw curves, transcendental functions, clocks, identity or independence. Raw sign inference excludes ties. Joint margin successes use every offered lot; missing lots earn no confirmed win. Each tail requires complete data and its own preregistered null qualification. They are not a multiplicity-adjusted combined test or evidence of new silicon."}),
    )
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts
        .keys()
        .any(|k| k != "--input" && k != "--manifest" && k != "--out")
    {
        return Err("Unknown held-lot comparison option".into());
    }
    let reg = read_frozen(Path::new(required(opts, "--manifest")?))?;
    let held = read_frozen(Path::new(required(opts, "--input")?))?;
    let result = score(&reg, &held)?;
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&result)?,
    )
}
