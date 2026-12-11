use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::{
    iv_common_decay_contrast::{Band, Fraction},
    iv_paired_current_horizon as core,
};
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{collections::HashMap, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Anchor {
    tick: i64,
    received_tick: Option<i64>,
    drift: Fraction,
    error: Fraction,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Channel {
    center: Fraction,
    slope_per_tick: Fraction,
    jitter_ticks: Band,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    path_id: String,
    pair_id: String,
    acquisition_clock_id: String,
    repeat_clock_id: String,
    signal_unit: String,
    issue_tick: i64,
    target_tick: i64,
    valid_repeat_ticks: [i64; 2],
    basis_ready_tick: Option<i64>,
    anchors: [Anchor; 2],
    channels: [Channel; 2],
    curvature_abs: Fraction,
    threshold: Fraction,
    common_phase_ticks: Band,
    matched_pair_and_path_qualified: bool,
    actual_repeat_ticks_qualified: bool,
    local_affine_response_qualified: bool,
    cartesian_clock_and_response_nuisances_qualified: bool,
    differential_drift_curvature_through_target_qualified: bool,
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts
        .keys()
        .any(|k| !matches!(k.as_str(), "--input" | "--out"))
    {
        return Err("unknown paired-current horizon option".into());
    }
    let b = read_frozen(Path::new(required(opts, "--input")?))?;
    let q: Query = serde_json::from_slice(&b)?;
    if q.schema != "clotho.iv-paired-current-horizon.v1"
        || !["A", "mA", "uA", "nA"].contains(&q.signal_unit.as_str())
        || [
            &q.path_id,
            &q.pair_id,
            &q.acquisition_clock_id,
            &q.repeat_clock_id,
        ]
        .iter()
        .any(|s| !valid_id(s))
    {
        return Err("invalid paired-current horizon schema, units, or IDs".into());
    }
    let [low, high] = q.valid_repeat_ticks;
    let gate = if !q.matched_pair_and_path_qualified
        || !q.actual_repeat_ticks_qualified
        || !q.local_affine_response_qualified
        || !q.cartesian_clock_and_response_nuisances_qualified
    {
        Some("hold_unqualified_pair_timing_or_nuisances")
    } else if !q.differential_drift_curvature_through_target_qualified {
        Some("hold_unqualified_differential_drift_through_target")
    } else if !matches!(q.basis_ready_tick,Some(t) if low<=t && t<q.issue_tick)
        || q.anchors
            .iter()
            .any(|a| !matches!(a.received_tick,Some(t) if a.tick<=t && t<q.issue_tick))
        || !(low <= q.anchors[0].tick
            && q.anchors[0].tick < q.anchors[1].tick
            && q.anchors[1].tick < q.issue_tick
            && q.issue_tick < q.target_tick
            && q.target_tick <= high)
    {
        Some("hold_nonprospective_or_outside_valid_horizon")
    } else {
        None
    };
    let mut out = json!({"schema":"clotho.iv-paired-current-horizon-result.v1","status":gate.unwrap_or("forecast"),
        "query_sha256":format!("{:x}",Sha256::digest(&b)),"path_id":q.path_id,"pair_id":q.pair_id,
        "acquisition_clock_id":q.acquisition_clock_id,"repeat_clock_id":q.repeat_clock_id,"signal_unit":q.signal_unit,
        "target_tick":q.target_tick,"threshold":q.threshold,"contrast_cf":null,"differential_drift_cf":null,
        "local_clock_and_current_contrast_cf":null,"decision":null,"endpoint_witnesses":null});
    if gate.is_none() {
        let p = core::forecast(
            q.anchors.map(|a| core::Anchor {
                tick: a.tick,
                drift: a.drift,
                error: a.error,
            }),
            q.target_tick,
            q.channels.map(|c| core::Channel {
                center: c.center,
                slope_per_tick: c.slope_per_tick,
                jitter_ticks: c.jitter_ticks,
            }),
            q.common_phase_ticks,
            q.curvature_abs,
            q.threshold,
        )?;
        out["contrast_cf"] = json!(p.contrast_cf);
        out["differential_drift_cf"] = json!(p.differential_drift_cf);
        out["local_clock_and_current_contrast_cf"] = json!(p.local_clock_and_current_contrast_cf);
        out["decision"] = json!(p.decision);
        out["endpoint_witnesses"] = json!(p.endpoint_witnesses.map(|w| json!({
            "common_phase_cf":w.common_phase_cf,
            "channel_jitter_cf":w.channel_jitter_cf,
            "anchor_true_drift_cf":w.anchor_true_drift_cf,
            "drift_second_derivative_cf":w.drift_second_derivative_cf,
            "channel_current_at_clock_offset_cf":w.channel_current_at_clock_offset_cf,
            "future_differential_drift_cf":w.future_differential_drift_cf,
            "contrast_cf":w.contrast_cf,
        })));
    }
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&out)?,
    )
}
