//! Preregistered full-owner upper-rank calibration for partially observed signed curves.
use super::{
    iv_complete_grid_ridge_command::{check_signed_grid, Knot},
    iv_owner_mode_calibration_command::{digest, file, safe_json, sha},
    iv_square_transfer_command::valid_id,
    required,
    ridge_inference::publish,
    Result,
};
use clotho_core::{
    iv_censored_owner_rank::{conservative_radius, CurrentSupport, OwnerBound},
    iv_common_decay_contrast::Fraction,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    path::Path,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Center {
    pub(super) owner: String,
    pub(super) mode: String,
    pub(super) predicted_a: Vec<f64>,
    pub(super) sweep_start_tick: i64,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Plan {
    schema: String,
    pub(super) protocol_id: String,
    pub(super) fixture_id: String,
    pub(super) policy_id: String,
    pub(super) model_sha256: String,
    pub(super) signal_unit: String,
    finite_numerical_targets_predeclared: bool,
    pub(super) modes: Vec<String>,
    pub(super) grid: Vec<Knot>,
    pub(super) scales_a: Vec<Fraction>,
    pub(super) repeat_ids: Vec<String>,
    pub(super) alpha: Fraction,
    pub(super) registered_tick: i64,
    pub(super) fit_frozen_tick: i64,
    pub(super) issue_tick: i64,
    pub(super) training_owners: Vec<String>,
    pub(super) calibration_owners: Vec<String>,
    pub(super) centers: Vec<Center>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Seal {
    schema: String,
    plan_sha256: String,
    recorded_tick: i64,
    independent_pre_acquisition_publication_qualified: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Repeat {
    id: String,
    tick: i64,
    bounds_a: Vec<CurrentSupport>,
}
#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum TargetStatus {
    Defined,
    PhysicallyUndefined,
    Unknown,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Row {
    owner: String,
    mode: String,
    target_status: TargetStatus,
    actual_sweep_start_tick: Option<i64>,
    released_tick: Option<i64>,
    repeats: Vec<Repeat>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Calibration {
    schema: String,
    plan_sha256: String,
    ready_tick: i64,
    same_policy_exchangeable_owners_qualified: bool,
    matched_actual_waveform_and_hard_bounds_qualified: bool,
    rows: Vec<Row>,
}
fn unique(v: &[String]) -> bool {
    v.iter().all(|s| valid_id(s)) && v.iter().collect::<BTreeSet<_>>().len() == v.len()
}
pub(super) fn replay(plan_raw: &[u8], cal_raw: &[u8], seal_raw: &[u8]) -> Result<(Plan, Value)> {
    for x in [plan_raw, cal_raw, seal_raw] {
        safe_json(x)?;
    }
    let p: Plan = serde_json::from_slice(plan_raw)?;
    let s: Seal = serde_json::from_slice(seal_raw)?;
    let c: Calibration = serde_json::from_slice(cal_raw)?;
    let hash = digest(plan_raw);
    if p.schema != "clotho.iv-censored-owner-plan.v1"
        || c.schema != "clotho.iv-censored-owner-calibration.v1"
        || s.schema != "clotho.iv-censored-owner-seal.v1"
        || c.plan_sha256 != hash
        || s.plan_sha256 != hash
        || !sha(&p.model_sha256)
        || p.signal_unit != "A"
        || ![&p.protocol_id, &p.fixture_id, &p.policy_id]
            .iter()
            .all(|v| valid_id(v))
        || !(1..=2048).contains(&p.training_owners.len())
        || !(1..=2048).contains(&p.calibration_owners.len())
        || !(2..=64).contains(&p.modes.len())
        || !(1..=128).contains(&p.repeat_ids.len())
        || !(4..=512).contains(&p.grid.len())
        || p.grid.len() != p.scales_a.len()
        || ![
            &p.training_owners,
            &p.calibration_owners,
            &p.modes,
            &p.repeat_ids,
        ]
        .iter()
        .all(|x| unique(x))
        || p.scales_a.iter().any(|[n, d]| *n <= 0 || *d <= 0)
        || p.centers.len() != p.calibration_owners.len() * p.modes.len()
        || p.centers.len() * p.repeat_ids.len() * p.grid.len() > 262144
    {
        return Err("invalid full-roster frozen plan, schema, measurement scope or digest".into());
    }
    conservative_radius(&[], p.alpha)?;
    check_signed_grid(&p.grid)?;
    let ids = p
        .calibration_owners
        .iter()
        .map(String::as_str)
        .collect::<BTreeSet<_>>();
    if p.training_owners.iter().any(|s| ids.contains(s.as_str())) {
        return Err("physical training/calibration owner overlap".into());
    }
    let mut centers = BTreeMap::new();
    for z in &p.centers {
        if !ids.contains(z.owner.as_str())
            || !p.modes.contains(&z.mode)
            || z.predicted_a.len() != p.grid.len()
            || !z.predicted_a.iter().all(|x| x.is_finite())
            || centers
                .insert((z.owner.as_str(), z.mode.as_str()), z)
                .is_some()
        {
            return Err("missing, extra or duplicate frozen owner/mode center".into());
        }
    }
    let mut obs = BTreeMap::new();
    for x in &c.rows {
        if !centers.contains_key(&(x.owner.as_str(), x.mode.as_str()))
            || obs.insert((x.owner.as_str(), x.mode.as_str()), x).is_some()
        {
            return Err("unregistered or duplicate owner/mode observation".into());
        }
        let mut seen = BTreeSet::new();
        for r in &x.repeats {
            if !p.repeat_ids.contains(&r.id)
                || !seen.insert(&r.id)
                || r.bounds_a.len() != p.grid.len()
            {
                return Err("unknown/duplicate repeat or incomplete explicit knot ledger".into());
            }
            for pair in &r.bounds_a {
                if pair.iter().flatten().any(|v| v[1] <= 0)
                    || matches!(pair,[Some([a,b]),Some([c,d])] if i128::from(*a)*i128::from(*d)>i128::from(*c)*i128::from(*b))
                {
                    return Err("invalid signed current interval or denominator".into());
                }
            }
        }
    }
    let mut out = json!({"schema":"clotho.iv-censored-owner-calibration-result.v1","plan_sha256":hash,"calibration_sha256":digest(cal_raw),"seal_sha256":digest(seal_raw),
        "model_sha256":p.model_sha256,"protocol_id":p.protocol_id,"fixture_id":p.fixture_id,"policy_id":p.policy_id,"ready_tick":c.ready_tick,
        "registered_owners":p.calibration_owners.len(),"alpha":p.alpha,"order_rank":null,"finite_upper_owners":null,
        "lower_radius_diagnostic_cf":null,"upper_radius_cf":null,"owner_scores":[],"status":null,
        "target":"One new complete numerical physical-owner trajectory under the same frozen serial policy, scales and signed knots. Lower rank is diagnostic only; no conditional-on-finite-issuance guarantee."});
    if !s.independent_pre_acquisition_publication_qualified
        || !(p.fit_frozen_tick <= p.registered_tick
            && p.registered_tick <= p.issue_tick
            && p.issue_tick <= s.recorded_tick)
        || p.centers
            .iter()
            .any(|z| z.sweep_start_tick <= s.recorded_tick)
    {
        out["status"] = json!("hold_plan_not_sealed_before_acquisition");
        return Ok((p, out));
    }
    if !p.finite_numerical_targets_predeclared
        || !c.same_policy_exchangeable_owners_qualified
        || !c.matched_actual_waveform_and_hard_bounds_qualified
    {
        out["status"] = json!("hold_target_policy_or_hard_bounds_unqualified");
        return Ok((p, out));
    }
    let mut bounds = Vec::new();
    let mut rows = Vec::new();
    for owner in &p.calibration_owners {
        let mut b = OwnerBound::new();
        let mut last = None;
        let mut complete = true;
        let mut reason = "bounded_owner";
        for mode in &p.modes {
            let center = centers[&(owner.as_str(), mode.as_str())];
            let o = match obs.get(&(owner.as_str(), mode.as_str())) {
                Some(v) => *v,
                None => {
                    reason = "hold_unverified_acquisition";
                    break;
                }
            };
            if !matches!(o.target_status, TargetStatus::Defined) {
                reason = if matches!(o.target_status, TargetStatus::PhysicallyUndefined) {
                    "hold_physically_undefined_target"
                } else {
                    "hold_undefined_or_unknown_target"
                };
                break;
            }
            let (start, released) = match (o.actual_sweep_start_tick, o.released_tick) {
                (Some(a), Some(b)) => (a, b),
                _ => {
                    reason = "hold_unverified_acquisition";
                    break;
                }
            };
            if start != center.sweep_start_tick
                || last.map_or(false, |t| t >= start)
                || released > c.ready_tick
            {
                reason = "hold_achieved_schedule_or_release";
                break;
            }
            let repeats = o
                .repeats
                .iter()
                .map(|r| (r.id.as_str(), r))
                .collect::<BTreeMap<_, _>>();
            if repeats.len() != p.repeat_ids.len() {
                reason = "hold_unverified_acquisition";
                break;
            }
            let mut prev = None;
            for rid in &p.repeat_ids {
                let r = repeats[rid.as_str()];
                if prev.map_or(r.tick != start, |t| t >= r.tick) || r.tick >= released {
                    reason = "hold_achieved_schedule_or_release";
                    break;
                }
                complete &= r.bounds_a.iter().all(|pair|matches!(pair,[Some([a,b]),Some([c,d])] if i128::from(*a)*i128::from(*d)==i128::from(*c)*i128::from(*b)));
                b.add_curve(&center.predicted_a, &p.scales_a, &r.bounds_a)?;
                prev = Some(r.tick);
                last = Some(r.tick);
            }
            if reason != "bounded_owner" {
                break;
            }
        }
        if reason == "bounded_owner" {
            let (lo, hi) = b.encoded();
            rows.push(json!({"owner":owner,"status":if complete {"fully_observed"} else if hi.is_none() {"upper_unbounded"} else {"partially_observed_finite"},"lower_residual_cf":lo,"upper_residual_cf":hi}));
            bounds.push(b);
        } else {
            rows.push(json!({"owner":owner,"status":reason,"lower_residual_cf":null,"upper_residual_cf":null}));
        }
    }
    out["owner_scores"] = json!(rows);
    if bounds.len() != p.calibration_owners.len() {
        out["status"] = json!("hold_undefined_target_or_unverified_registered_cohort");
        return Ok((p, out));
    }
    let r = conservative_radius(&bounds, p.alpha)?;
    out["order_rank"] = json!(r.rank);
    out["finite_upper_owners"] = json!(r.finite_upper_owners);
    out["lower_radius_diagnostic_cf"] = json!(r.lower_diagnostic_cf);
    out["upper_radius_cf"] = json!(r.upper_cf);
    out["status"] = json!(if r.upper_cf.is_some() {
        "calibrated"
    } else if r.rank > p.calibration_owners.len() {
        "hold_insufficient_registered_owners"
    } else {
        "hold_unbounded_upper_rank"
    });
    Ok((p, out))
}
pub(super) fn run(o: &HashMap<String, String>) -> Result<()> {
    if o.keys()
        .any(|k| !matches!(k.as_str(), "--plan" | "--input" | "--seal" | "--out"))
    {
        return Err("only frozen plan, calibration, external seal and new output accepted".into());
    }
    let (_, out) = replay(
        &file(o, "--plan")?,
        &file(o, "--input")?,
        &file(o, "--seal")?,
    )?;
    publish(Path::new(required(o, "--out")?), &serde_json::to_vec(&out)?)
}
