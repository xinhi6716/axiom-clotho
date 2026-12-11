#[path = "iv_ridge_curve_bridge_command.rs"]
mod bridge;
pub(super) fn bridge_run(opts: &HashMap<String, String>, score: bool) -> Result<()> {
    bridge::run(opts, score)
}
use super::*;
pub(super) fn bridge_rail_ratio_run(opts: &HashMap<String, String>) -> Result<()> {
    bridge::rail_ratio_run(opts)
}
pub(super) fn bridge_window_run(opts: &HashMap<String, String>) -> Result<()> {
    bridge::window_run(opts)
}
use clotho_core::iv_complete_grid_gain_line::{lift, lift_plane};
use sha2::{Digest, Sha256};
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LiftQuery {
    schema: String,
    spec: Spec,
    row: Visible,
    reference_feature: String,
    gain_band: Option<[f64; 2]>,
    #[serde(default, deserialize_with = "present")]
    zero_band: Option<[f64; 2]>,
    #[serde(default, deserialize_with = "present")]
    independently_qualified_common_gain_zero: Option<bool>,
    gain_certificate_tick: Option<i64>,
    independently_qualified_shared_gain: bool,
}
fn present<'de, D, T>(d: D) -> std::result::Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    T::deserialize(d).map(Some)
}
pub(super) fn bridge_work_run(opts: &HashMap<String, String>, joint_charge: bool) -> Result<()> {
    bridge::work_run(opts, joint_charge)
}
pub(super) fn bridge_conditioned_modes_run(opts: &HashMap<String, String>) -> Result<()> {
    bridge::conditioned_modes_run(opts)
}
pub(super) fn score_conditioned_curve_run(opts: &HashMap<String, String>) -> Result<()> {
    bridge::score_conditioned_curve_run(opts)
}
pub(super) fn bridge_timing_modes_run(opts: &HashMap<String, String>) -> Result<()> {
    bridge::timing_modes_run(opts)
}
fn lift_issue(m: Artifact, q: LiftQuery, model_sha: &str, plane: bool) -> Result<Value> {
    let query_schema = if plane {
        "clotho.iv-complete-grid-affine-plane-query.v1"
    } else {
        "clotho.iv-complete-grid-gain-line-query.v1"
    };
    let issued_schema = if plane {
        "clotho.iv-complete-grid-affine-plane-issued.v1"
    } else {
        "clotho.iv-complete-grid-gain-line-issued.v1"
    };

    if m.schema != "clotho.iv-complete-grid-ridge-model.v1"
        || q.schema != query_schema
        || (!plane
            && (q.zero_band.is_some() || q.independently_qualified_common_gain_zero.is_some()))
        || q.spec != m.spec
        || !(2..=MAX_OWNERS).contains(&m.training_owner_count)
        || !m.alpha.is_finite()
        || m.alpha <= 0.
        || m.feature_scalers.len() != m.spec.features.len()
        || m.heads.len() != m.spec.grid.len()
    {
        return Err("incompatible complete-grid model or gain-line contract".into());
    }
    m.spec.check()?;
    if !roster(&m.held_owners)?.contains(q.row.owner.as_str()) {
        return Err("gain-line query owner outside the protected roster".into());
    }
    let k = m
        .spec
        .features
        .iter()
        .position(|v| v == &q.reference_feature)
        .ok_or("unknown reference feature")?;
    let mut report = json!({"schema":issued_schema,
        "model_sha256":model_sha,"spec":m.spec,"owner":q.row.owner,"issue_tick":q.row.issue_tick,
        "reference_feature":q.reference_feature,"status":null,"reason":null,"gain_band":null,"knots":null});
    if plane {
        report["zero_band"] = Value::Null;
    }
    let hold = |mut report: Value, reason: &str| {
        report["status"] = json!("hold");
        report["reason"] = json!(reason);
        Ok(report)
    };
    let vals = match q.row.as_of(q.spec.features.len()) {
        Ok(x) => x,
        Err(e) => return hold(report, e),
    };
    let (Some(g),Some(t))=(q.gain_band,q.gain_certificate_tick) else {return hold(report,"missing_gain_certificate");};
    if !q.independently_qualified_shared_gain || t >= q.row.issue_tick {
        return hold(report, "unqualified_or_late_gain_certificate");
    }
    if plane && (q.zero_band.is_none() || q.independently_qualified_common_gain_zero != Some(true))
    {
        return hold(
            report,
            "unqualified_or_missing_common_gain_zero_certificate",
        );
    }
    let scalers = m
        .feature_scalers
        .into_iter()
        .map(|s| RidgeFeatureScalerSummary {
            origin: s.origin,
            magnitude: s.magnitude,
            mean_delta: s.mean_delta,
            deviation: s.deviation,
        })
        .collect();
    let mut heads = Vec::new();
    for (h, knot) in m.heads.into_iter().zip(&q.spec.grid) {
        if h.knot != *knot {
            return Err("model head knot mismatch".into());
        }
        heads.push(Head {
            coefficients: h.coefficients,
            intercept: h.intercept,
            target_scaler: RidgeTargetScalerSummary {
                origin: h.target_scaler.origin,
                magnitude: h.target_scaler.magnitude,
                deviation: h.target_scaler.deviation,
            },
        });
    }
    let summary = Summary { scalers, heads };
    if plane {
        let zero = q.zero_band.expect("qualified zero band");
        let result = lift_plane(&summary, &vals, k, g, zero)?;
        if result
            .iter()
            .any(|v| v.support_binary64.iter().any(Option::is_none))
        {
            return hold(report, "support_outside_binary64");
        }
        report["status"] = json!("issued");
        report["gain_band"] = json!(g);
        report["zero_band"] = json!(zero);
        report["knots"]=json!(q.spec.grid.iter().zip(result).map(|(k,x)| json!({"branch":k.branch,"bias_uv":k.bias_uv,
            "affine_origin_cf":x.affine_origin,"gain_loading_cf":x.gain_loading,"zero_loading_cf":x.zero_loading,
            "corners_in_gain_zero_order_cf":x.corners,"support_binary64_outward":x.support_binary64})).collect::<Vec<_>>());
        return Ok(report);
    }
    let result = lift(&summary, &vals, k, g)?;
    if result
        .iter()
        .any(|v| v.support_binary64.iter().any(Option::is_none))
    {
        return hold(report, "support_outside_binary64");
    }
    report["status"] = json!("issued");
    report["gain_band"] = json!(g);
    report["knots"]=json!(q.spec.grid.iter().zip(result).map(|(k,x)| json!({"branch":k.branch,"bias_uv":k.bias_uv,
        "s_zero_base_cf":x.zero_base,"s_shared_slope_cf":x.shared_slope,"endpoints_in_gain_order_cf":x.endpoints,
        "support_binary64_outward":x.support_binary64})).collect::<Vec<_>>());
    Ok(report)
}
pub(super) fn run(opts: &HashMap<String, String>, plane: bool) -> Result<()> {
    if opts
        .keys()
        .any(|k| !matches!(k.as_str(), "--artifact" | "--input" | "--out"))
    {
        return Err("unexpected gain-line option".into());
    }
    let path = Path::new(required(opts, "--artifact")?);
    let b = super::super::iv_shared_lead_tree_score::read_frozen(path)?;
    if b.len() > MODEL_BYTES {
        return Err("not a bounded complete-grid artifact".into());
    }
    let out = lift_issue(
        serde_json::from_slice(&b)?,
        read_json(Path::new(required(opts, "--input")?))?,
        &format!("{:x}", Sha256::digest(&b)),
        plane,
    )?;
    publish(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&out)?,
    )
}
