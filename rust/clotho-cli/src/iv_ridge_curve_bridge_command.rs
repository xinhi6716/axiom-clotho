//! Exact, replay-bound lift of one corrected pre-sweep feature into a joint curve.
//! Certificate fields are declarations about external calibration, not facts
//! established by a digest or by fitting to training/held curves.
use super::*;
use crate::{iv_curve_plane_command::window_drop, iv_shared_lead_tree_score::read_frozen};
use clotho_core::{
    iv_affine_gain_target::Fraction,
    iv_curve_plane::{Family, MAX_KNOTS as MAX_CURVE_KNOTS, MAX_VERTICES},
    iv_short_clock_moments::Exact,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    schema: String,
    model_sha256: String,
    query_sha256: String,
    lift_sha256: String,
    qualification_sha256: String,
    spec: Spec,
    owner: String,
    rail_window_ratio: Option<rail_ratio::Contract>,
    window_drop_contract: Option<window_drop::Contract>,
    reference_feature: String,
    feature_units: Vec<String>,
    scales_a: Vec<Fraction>,
    radius: Fraction,
    design_frozen_tick: i64,
    issue_tick: i64,
    sweep_start_tick: i64,
    sweep_end_tick: i64,
    timing_modes: Option<timing_modes::PlanModes>,
    terminal_work: Option<terminal_work::Schedule>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct HardResidualBox {
    model_sha256: String,
    scales_a: Vec<Fraction>,
    radius: Fraction,
    independently_qualified_hard_joint_box: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Qualification {
    rail_window_ratio: Option<rail_ratio::Registration>,
    hard_residual_box: Option<HardResidualBox>,
    conditioned_modes: Option<conditioned_modes::Certificate>,
    schema: String,
    qualification_id: String,
    protocol_id: String,
    fixture_id: String,
    features: Vec<String>,
    grid: Vec<Knot>,
    feature_units: Vec<String>,
    reference_feature: String,
    gain_unit: String,
    zero_unit: String,
    signal_unit: String,
    coordinate_map: String,
    calibration_owners: Vec<String>,
    independently_qualified_joint_path: bool,
    independently_qualified_support: bool,
    qualified_at_tick: i64,
    valid_through_tick: i64,
    timing_modes: Option<timing_modes::ModeCertificate>,
    terminal_work: Option<terminal_work::Qualification>,
    support: Vec<[Fraction; 2]>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Held {
    schema: String,
    issue_sha256: String,
    protocol_id: String,
    fixture_id: String,
    owner: String,
    grid: Vec<Knot>,
    signal_unit: String,
    observed_tick: i64,
    same_path_qualified: bool,
    observed: Option<Vec<Fraction>>,
}
#[path = "iv_ridge_terminal_work_command.rs"]
mod terminal_work;
pub(super) fn work_run(opts: &HashMap<String, String>, joint_charge: bool) -> Result<()> {
    terminal_work::run(opts, joint_charge)
}
#[path = "iv_ridge_timing_modes_command.rs"]
mod timing_modes;
pub(super) fn timing_modes_run(opts: &HashMap<String, String>) -> Result<()> {
    timing_modes::run(opts)
}
#[path = "iv_ridge_rail_window_ratio_command.rs"]
mod rail_ratio;
pub(super) fn rail_ratio_run(o: &HashMap<String,String>) -> Result<()> {
    rail_ratio::run(o)
}
#[path = "iv_ridge_conditioned_modes_command.rs"]
mod conditioned_modes;
pub(super) fn conditioned_modes_run(opts: &HashMap<String,String>) -> Result<()> {
    conditioned_modes::run(opts)
}
pub(super) fn score_conditioned_curve_run(opts: &HashMap<String, String>) -> Result<()> {
    conditioned_modes::score(opts)
}
const ISSUE: &str = "clotho.iv-ridge-curve-issue.v1";
const SCORE: &str = "clotho.iv-ridge-curve-score.v1";
fn hash(raw: &[u8]) -> String {
    format!("{:x}", Sha256::digest(raw))
}
fn unit_token(u: &str) -> bool {
    let b = u.as_bytes();
    !b.is_empty()
        && b.len() <= 40
        && b[0].is_ascii_alphanumeric()
        && b.iter()
            .all(|x| x.is_ascii_alphanumeric() || b"/.*^_-".contains(x))
        && !matches!(
            u.to_ascii_lowercase().as_str(),
            "unknown" | "unreported" | "not_reported" | "n/a" | "na" | "none" | "null"
        )
}
fn frozen(o: &HashMap<String, String>, name: &str) -> Result<Vec<u8>> {
    let p = Path::new(required(o, name)?);
    if !p.symlink_metadata()?.is_file() {
        return Err("expected bounded regular file, not link".into());
    }
    read_frozen(p)
}
fn publication(o: &HashMap<String, String>) -> Result<(Plan, Value, Option<Family>)> {
    let plan = frozen(o, "--plan")?;
    let p: Plan = serde_json::from_slice(&plan)?;
    let model = frozen(o, "--artifact")?;
    let query = frozen(o, "--query")?;
    let lift = frozen(o, "--lift")?;
    let cert = frozen(o, "--qualification")?;
    if p.schema != "clotho.iv-ridge-curve-plan.v1"
        || model.len() > MODEL_BYTES
        || p.model_sha256 != hash(&model)
        || p.query_sha256 != hash(&query)
        || p.lift_sha256 != hash(&lift)
        || p.qualification_sha256 != hash(&cert)
    {
        return Err("wrong plan or frozen model/query/lift/qualification bytes".into());
    }
    let m: Artifact = serde_json::from_slice(&model)?;
    let q: LiftQuery = serde_json::from_slice(&query)?;
    let c: Qualification = serde_json::from_slice(&cert)?;
    if c.conditioned_modes.is_some() && (c.timing_modes.is_some() || c.terminal_work.is_some() || p.terminal_work.is_some()) {
        return Err("conditional and unconditional/single-clock contracts cannot coexist".into());
    }
    p.spec.check()?;
    if p.spec != m.spec
        || p.spec != q.spec
        || p.owner != q.row.owner
        || p.reference_feature != q.reference_feature
        || p.issue_tick != q.row.issue_tick
        || p.sweep_start_tick != q.row.sweep_start_tick
    {
        return Err(
            "model, query, and plan disagree on owner, ordered route, reference, or issuance"
                .into(),
        );
    }
    let reference = p
        .spec
        .features
        .iter()
        .position(|x| x == &p.reference_feature)
        .ok_or("unknown corrected reference feature")?;
    if c.schema != "clotho.iv-ridge-curve-qualification.v1"
        || !canonical_shape_id(&c.qualification_id)
        || c.protocol_id != p.spec.protocol_id
        || c.fixture_id != p.spec.fixture_id
        || c.grid != p.spec.grid
        || c.features != p.spec.features
        || c.feature_units != p.feature_units
        || c.feature_units.len() != c.features.len()
        || !c.feature_units.iter().all(|u| unit_token(u))
        || c.reference_feature != p.reference_feature
        || c.gain_unit != "1"
        || c.zero_unit != c.feature_units[reference]
        || c.signal_unit != p.spec.signal_unit
        || c.coordinate_map != "gain_times_raw_reference_plus_zero"
    {
        return Err("independent calibration must match the route, feature units, dimensionless gain, feature zero and current target".into());
    }
    let owners = roster(&c.calibration_owners)?;
    let held = roster(&m.held_owners)?;
    if !owners.is_disjoint(&held) {
        return Err("calibration owner belongs to protected roster".into());
    }
    if p.spec.grid.len() > MAX_CURVE_KNOTS
        || p.scales_a.len() != p.spec.grid.len()
        || p.scales_a.iter().any(|[n, d]| *n <= 0 || *d <= 0)
        || p.radius[0] < 0
        || p.radius[1] <= 0
        || !(1..=MAX_VERTICES).contains(&c.support.len())
    {
        return Err("invalid joint radius, per-knot scales or support size".into());
    }
    // An ordered simultaneous residual set is a separate object from the
    // upstream gain/zero polygon. Never promote coverage/marginals to a hard set.
    let hard_box = match &c.hard_residual_box {
        Some(b)
            if b.model_sha256 != p.model_sha256
                || b.scales_a != p.scales_a
                || b.radius != p.radius =>
        {
            return Err("independent hard residual certificate disagrees with model or ordered scales/radius".into());
        }
        Some(b) => b.independently_qualified_hard_joint_box,
        None => false,
    };
    let registered = q.row.registered_tick;
    let gain = q.gain_band;
    let zero_band = q.zero_band;
    // Do not trust the emitted plane, even if someone recomputed the plan digest.
    let replay = lift_issue(m, q, &p.model_sha256, true)?;
    if serde_json::to_vec(&replay)? != lift {
        return Err("lift bytes do not match canonical model/query reconstruction".into());
    }
    let common = |status: &str| {
        json!({"schema":ISSUE,"status":status,"plan_sha256":hash(&plan),"model_sha256":p.model_sha256,
        "query_sha256":p.query_sha256,"lift_sha256":p.lift_sha256,"qualification_sha256":p.qualification_sha256,
        "qualification_id":c.qualification_id,"spec":p.spec,"owner":p.owner,"issue_tick":p.issue_tick,
        "reference_feature":p.reference_feature,"feature_units":p.feature_units,"coordinate_map":c.coordinate_map,
        "zero_unit":c.zero_unit,"gain_unit":c.gain_unit,"knots_cf":null,"support_cf":null,"projection_cf":null,
        "radius":null,"scales_a":null})
    };
    let status = if replay["status"] != "issued" {
        "hold_upstream_lift"
    } else if !c.independently_qualified_joint_path || !c.independently_qualified_support {
        "hold_unqualified_transfer"
    } else if !(p.design_frozen_tick <= registered
        && p.design_frozen_tick <= c.qualified_at_tick
        && c.qualified_at_tick < p.issue_tick
        && p.issue_tick < p.sweep_start_tick
        && p.sweep_start_tick < p.sweep_end_tick
        && p.sweep_end_tick <= c.valid_through_tick)
    {
        "hold_ineligible_clock"
    } else {
        "issued"
    };
    let mut out = common(status);
    if p.window_drop_contract.is_some() || p.terminal_work.is_some() || p.timing_modes.is_some() || p.rail_window_ratio.is_some() {
        out["hard_residual_box_qualified"] = json!(hard_box);
    }
    if status != "issued" {
        if status == "hold_upstream_lift" {
            out["upstream_reason"] = replay["reason"].clone();
        }
        return Ok((p, out, None));
    }
    let knots = replay["knots"]
        .as_array()
        .ok_or("issued lift missing knots")?;
    if knots.len() != p.spec.grid.len() {
        return Err("incomplete reconstructed lift".into());
    }
    let mut rows = Vec::with_capacity(knots.len());
    for ((k, route), &scale) in knots.iter().zip(&p.spec.grid).zip(&p.scales_a) {
        if k["branch"] != route.branch || k["bias_uv"] != route.bias_uv {
            return Err("lift knot disagrees with ordered signed grid".into());
        }
        let read = |key: &str| serde_json::from_value::<Exact>(k[key].clone());
        rows.push((
            [
                read("affine_origin_cf")?,
                read("gain_loading_cf")?,
                read("zero_loading_cf")?,
            ],
            scale,
        ));
    }
    let f = Family::from_lift_cf(
        &c.support,
        &rows,
        p.radius,
        gain.ok_or("missing gain")?,
        zero_band.ok_or("missing zero")?,
    )?;
    out["knots_cf"] = json!(rows.iter().map(|(a, _)| a).collect::<Vec<_>>());
    out["support_cf"] = json!(f.support());
    out["projection_cf"] = json!(f.projections());
    out["radius"] = json!(p.radius);
    out["scales_a"] = json!(p.scales_a);
    Ok((p, out, Some(f)))
}
fn score(p: &Plan, f: &Family, digest: &str, h: Held) -> Result<Value> {
    if h.schema != "clotho.iv-ridge-curve-held.v1"
        || h.issue_sha256 != digest
        || h.owner != p.owner
        || h.fixture_id != p.spec.fixture_id
        || h.protocol_id != p.spec.protocol_id
        || h.grid != p.spec.grid
        || h.signal_unit != p.spec.signal_unit
        || h.observed_tick < p.sweep_end_tick
    {
        return Err(
            "held packet must bind issue, owner, route, ordered grid, unit and completed sweep"
                .into(),
        );
    }
    if !h.same_path_qualified {
        return Ok(json!({"schema":SCORE,"status":"hold_held_path_unqualified",
        "issue_sha256":digest,"joint_compatible":null,"separate_compatible":null}));
    }
    let s = f.score(
        h.observed
            .as_deref()
            .ok_or("missing observed current vector")?,
    )?;
    Ok(
        json!({"schema":SCORE,"status":"scored","issue_sha256":digest,"owner":p.owner,
        "required_radius_cf":s.required_radius_cf,"separate_required_radius_cf":s.separate_required_radius_cf,
        "optimal_support_cf":s.optimal_support_cf,"issued_support_cf":s.issued_support_cf,
        "witness_pair_cf":s.witness_pair_cf,"witness_center_cf":s.witness_center_cf,"observed_minus_center_cf":s.observed_minus_center_cf,
        "joint_compatible":s.joint_compatible,"separate_compatible":s.separate_compatible}),
    )
}
pub(super) fn run(o: &HashMap<String, String>, scoring: bool) -> Result<()> {
    if o.keys().any(|k| {
        !matches!(
            k.as_str(),
            "--artifact" | "--query" | "--lift" | "--plan" | "--qualification" | "--out"
        ) && !(scoring && matches!(k.as_str(), "--issue" | "--input"))
    }) {
        return Err("unexpected Ridge bridge option".into());
    }
    let dest = Path::new(required(o, "--out")?);
    let (p, issued, family) = publication(o)?;
    let out = if scoring {
        required(o, "--input")?;
        let before = frozen(o, "--issue")?;
        if serde_json::to_vec(&issued)? != before {
            return Err("issued bridge bytes differ from frozen replay".into());
        }
        let digest = hash(&before);
        match family {
            Some(f) => score(
                &p,
                &f,
                &digest,
                serde_json::from_slice(&frozen(o, "--input")?)?,
            )?,
            None => {
                json!({"schema":SCORE,"status":issued["status"],"issue_sha256":digest,"joint_compatible":null,"separate_compatible":null})
            }
        }
    } else {
        issued
    };
    publish(dest, &serde_json::to_vec(&out)?)
}

/// Prospective action over the *same* CF-backed Family reconstructed by score.
/// No second fit, interval transport, held observation, or float conversion.
pub(super) fn window_run(o: &HashMap<String, String>) -> Result<()> {
    if o.keys().any(|k| {
        !matches!(
            k.as_str(),
            "--artifact"
                | "--query"
                | "--lift"
                | "--qualification"
                | "--plan"
                | "--issue"
                | "--input"
                | "--out"
        )
    }) {
        return Err("unknown Ridge window-drop option".into());
    }
    let dest = Path::new(required(o, "--out")?);
    let (p, issued, f) = publication(o)?;
    let before = frozen(o, "--issue")?;
    if serde_json::to_vec(&issued)? != before {
        return Err("issued bridge bytes differ from frozen replay".into());
    }
    let context = window_drop::Context {
        plan_sha256: issued["plan_sha256"]
            .as_str()
            .ok_or("missing plan digest")?,
        issue_sha256: &hash(&before),
        owner: &p.owner,
        fixture_id: &p.spec.fixture_id,
        signal_unit: &p.spec.signal_unit,
        grid: &p.spec.grid,
        issue_tick: p.issue_tick,
        design_frozen_tick: p.design_frozen_tick,
        status: issued["status"].as_str().ok_or("missing issue status")?,
        contract: p.window_drop_contract.as_ref(),
        issuer_hard_box_qualified: issued["hard_residual_box_qualified"] == true,
    };
    let mut result = window_drop::evaluate(&context, f.as_ref(), &frozen(o, "--input")?)?;
    result["schema"] = json!("clotho.iv-ridge-window-drop-prediction.v1");
    for key in [
        "model_sha256",
        "query_sha256",
        "lift_sha256",
        "qualification_sha256",
    ] {
        result[key] = issued[key].clone();
    }
    publish(dest, &serde_json::to_vec(&result)?)
}
