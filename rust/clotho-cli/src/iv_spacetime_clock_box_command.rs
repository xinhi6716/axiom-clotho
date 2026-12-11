use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::{
    iv_center_standard::same_fraction,
    iv_common_decay_contrast::{Band, Fraction},
    iv_spacetime_clock_box::{ClockBox, ClockCorner},
    iv_spacetime_reference_band::Family,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeSet, HashMap},
    path::Path,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Read {
    reference_id: String,
    path_id: String,
    clock_id: Option<String>,
    signal_unit: String,
    event_tick: i64,
    clock_offset_ticks: Option<Band>,
    received_tick: Option<i64>,
    #[serde(default)]
    independent_attainment: bool,
    achieved: Option<Fraction>,
    report: Option<Fraction>,
}
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Target {
    x: Fraction,
    tick: i64,
    clock_offset_ticks: Option<Band>,
    threshold: Fraction,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    path_id: String,
    clock_id: Option<String>,
    signal_unit: String,
    reference_ids: [String; 4],
    plan_tick: i64,
    clock_contract_ready_tick: Option<i64>,
    issue_tick: i64,
    valid_ticks: [i64; 2],
    #[serde(default)]
    same_path_qualified: bool,
    #[serde(default)]
    cartesian_read_error_qualified: bool,
    #[serde(default)]
    spatial_fourth_derivative_qualified: bool,
    #[serde(default)]
    additive_affine_drift_through_target_qualified: bool,
    #[serde(default)]
    independent_slope_bound_qualified: bool,
    #[serde(default)]
    common_clock_phase_qualified: bool,
    #[serde(default)]
    cartesian_clock_offsets_qualified: bool,
    #[serde(default)]
    clock_offsets_independent_of_response_nuisances_qualified: bool,
    slope_per_tick: Option<Band>,
    radius: Fraction,
    errors: [Fraction; 4],
    fourth_derivative_abs: Fraction,
    target: Target,
    reads: [Read; 4],
}
fn clock(w: &ClockCorner) -> Value {
    json!({"sensitivity_ticks_cf":w.sensitivity_ticks_cf,"clock_offsets_cf":w.clock_offsets_cf})
}
fn process(raw: &[u8]) -> Result<Value> {
    let q: Query = serde_json::from_slice(raw)?;
    if q.schema != "clotho.iv-spacetime-clock-box.v1"
        || !matches!(q.signal_unit.as_str(), "V" | "A")
        || !valid_id(&q.path_id)
        || q.clock_id.as_ref().map_or(false, |s| !valid_id(s))
        || q.reference_ids.iter().any(|s| !valid_id(s))
        || q.reference_ids.iter().collect::<BTreeSet<_>>().len() != 4
        || q.reads
            .iter()
            .zip(&q.reference_ids)
            .any(|(r, id)| &r.reference_id != id)
        || q.radius[0] <= 0
        || q.radius[0] >= q.radius[1]
    {
        return Err(
            "require clock-box schema, A/V, valid four-node reference roster and 0 < radius < 1"
                .into(),
        );
    }
    let mut out = json!({"schema":"clotho.iv-spacetime-clock-box-predicted.v1",
        "query_sha256":format!("{:x}",Sha256::digest(raw)),"path_id":q.path_id,"clock_id":q.clock_id,
        "signal_unit":q.signal_unit,"reference_ids":q.reference_ids,"issue_tick":q.issue_tick,
        "target":q.target,"status":null,"result":null});
    let hold = if !q.same_path_qualified
        || !q.cartesian_read_error_qualified
        || !q.spatial_fourth_derivative_qualified
        || q.reads.iter().any(|r| {
            !r.independent_attainment || r.path_id != q.path_id || r.signal_unit != q.signal_unit
        }) {
        Some("hold_unqualified_path_noise_or_spatial_bound")
    } else if !q.additive_affine_drift_through_target_qualified
        || (q.slope_per_tick.is_some() && !q.independent_slope_bound_qualified)
    {
        Some("hold_unqualified_additive_drift_or_slope_bound")
    } else if !q.cartesian_clock_offsets_qualified
        || !q.common_clock_phase_qualified
        || !q.clock_offsets_independent_of_response_nuisances_qualified
        || !matches!(q.clock_contract_ready_tick,Some(t) if t<=q.plan_tick)
    {
        Some("hold_unqualified_clock_support")
    } else if q.clock_id.is_none()
        || q.reads.iter().any(|r| {
            r.clock_id != q.clock_id || r.received_tick.is_none() || r.clock_offset_ticks.is_none()
        })
        || q.target.clock_offset_ticks.is_none()
    {
        Some("hold_missing_clock_or_event_support")
    } else if q
        .reads
        .iter()
        .any(|r| r.achieved.is_none() || r.report.is_none())
    {
        Some("hold_missing_achieved_or_reported_standard")
    } else {
        None
    };
    if let Some(why) = hold {
        out["status"] = json!(why);
        return Ok(out);
    }
    let time = ClockBox::new(std::array::from_fn(|i| {
        if i == 4 {
            q.target.clock_offset_ticks.unwrap()
        } else {
            q.reads[i].clock_offset_ticks.unwrap()
        }
    }))?;
    let ticks = std::array::from_fn(|i| {
        if i == 4 {
            q.target.tick
        } else {
            q.reads[i].event_tick
        }
    });
    if !time.qualified_chronology(
        ticks,
        std::array::from_fn(|i| q.reads[i].received_tick.unwrap()),
        q.plan_tick,
        q.issue_tick,
        q.valid_ticks,
    ) {
        out["status"] = json!("hold_clock_box_chronology");
        return Ok(out);
    }
    for (r, x) in q
        .reads
        .iter()
        .zip([[-1, 1], [1, 1], [-q.radius[0], q.radius[1]], q.radius])
    {
        if !same_fraction(r.achieved.unwrap(), x)? {
            out["status"] = json!("hold_unmatched_achieved_level");
            return Ok(out);
        }
    }
    let fam = Family::new(
        q.radius,
        q.errors,
        q.fourth_derivative_abs,
        std::array::from_fn(|i| q.reads[i].report.unwrap()),
        std::array::from_fn(|i| ticks[i]),
        q.slope_per_tick,
    )?;
    let p = time.predict(&fam, q.target.x, ticks[4], q.target.threshold)?;
    out["status"] = json!(if p.support_cf.is_some() {
        "predicted"
    } else {
        p.decision
    });
    out["result"] = json!({"baseline_cf":p.baseline_cf,"weights_cf":p.weights_cf,
        "sensitivity_corners":p.sensitivity_corners.iter().map(clock).collect::<Vec<_>>(),
        "noise_cf":p.noise_cf,"spatial_remainder_cf":p.spatial_remainder_cf,
        "drift_support_cf":p.drift_support_cf,"support_cf":p.support_cf,"decision":p.decision,
        "witnesses":p.witnesses.map(|a|a.map(|w|json!({"clock":clock(&w.clock),
        "slope_per_tick_cf":w.slope_per_tick_cf,"read_errors_cf":w.read_errors_cf,"quartic_coefficient_cf":w.quartic_coefficient_cf})))});
    Ok(out)
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts
        .keys()
        .any(|k| !matches!(k.as_str(), "--input" | "--out"))
    {
        return Err("unknown clock-box option".into());
    }
    let raw = read_frozen(Path::new(required(opts, "--input")?))?;
    let v = process(&raw)?;
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&v)?,
    )
}
