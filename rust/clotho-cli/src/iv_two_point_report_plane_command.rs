//! Prospective two-point issue with an explicit target surface.
use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::{
    iv_two_point_curvature::TwoPointClock,
    iv_two_point_report_plane::{
        forecast_two_point_report_plane, FutureReportPlane, RawPlaneQualification,
        ReportPlaneWitness, TargetComponent,
    },
    iv_two_point_shared_drift::SharedDriftBounds,
};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};

const QUERY: &str = "clotho.iv-two-point-report-plane-query.v1";
const ISSUED: &str = "clotho.iv-two-point-report-plane-issued.v1";
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    case_id: String,
    signal_unit: String,
    issue_at_s: f64,
    target_at_s: f64,
    bounds_available_at_s: Option<f64>,
    qualified_clock: bool,
    ordered_ties: bool,
    independent_bounds_qualified: bool,
    reference_at_s: Option<Value>,
    offset: Option<Value>,
    drift: Option<Value>,
    curvature_cap: Option<Value>,
    points: [Point; 2],
    target: Target,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Point {
    event_at_s: f64,
    available_at_s: Option<f64>,
    reading: Option<Value>,
    residual: Option<Value>,
}
#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum Mode {
    Latent,
    RawSamePlane,
    RawResetOffset,
    RawResetDrift,
    RawResetBoth,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Target {
    mode: Mode,
    qualified: Option<bool>,
    model_available_at_s: Option<f64>,
    residual: Option<Value>,
    offset: Option<Value>,
    drift: Option<Value>,
}
fn parse<T: DeserializeOwned>(v: Option<Value>) -> Result<Option<T>> {
    Ok(v.map(serde_json::from_value).transpose()?)
}
impl Target {
    /// Defer all numeric model fields until the common and target gates allow
    /// them. Refusals carry no model digest, witness or numerical payload.
    fn plane(self, clock: &TwoPointClock) -> Result<FutureReportPlane> {
        let Self {
            mode,
            qualified,
            model_available_at_s,
            residual,
            offset,
            drift,
        } = self;
        if matches!(mode, Mode::Latent) {
            if qualified.is_some()
                || model_available_at_s.is_some()
                || residual.is_some()
                || offset.is_some()
                || drift.is_some()
            {
                return Err("A latent target cannot carry a raw target model".into());
            }
            return Ok(FutureReportPlane::Latent);
        }
        let qualification = RawPlaneQualification {
            independently_qualified: qualified.unwrap_or(false),
            model_available_at_s,
        };
        if qualification.hold_reason(clock)?.is_some() {
            return Ok(FutureReportPlane::Raw {
                qualification,
                offset: TargetComponent::Shared,
                drift: TargetComponent::Shared,
                residual: None,
            });
        }
        let offset_resets = matches!(mode, Mode::RawResetOffset | Mode::RawResetBoth);
        let drift_resets = matches!(mode, Mode::RawResetDrift | Mode::RawResetBoth);
        let component = |resets: bool, band: Option<Value>| -> Result<TargetComponent> {
            if resets {
                return Ok(TargetComponent::Reset(parse(band)?));
            }
            if band.is_some() {
                return Err("Shared target component cannot supply a replacement box".into());
            }
            Ok(TargetComponent::Shared)
        };
        Ok(FutureReportPlane::Raw {
            qualification,
            offset: component(offset_resets, offset)?,
            drift: component(drift_resets, drift)?,
            residual: parse(residual)?,
        })
    }
}
fn witness(w: ReportPlaneWitness) -> Value {
    json!({
        "past_calibration_cf": w.past_calibration_cf, "past_residuals_cf": w.past_residuals_cf,
        "target_calibration_cf": w.target_calibration_cf, "target_residual_cf": w.target_residual_cf,
        "latent_prefix_cf": w.latent_prefix_cf, "latent_target_cf": w.latent_target_cf,
        "latent_latest_slope_cf": w.latent_latest_slope_cf, "curvature_cf": w.curvature_cf
    })
}
fn issue(q: Query) -> Result<Value> {
    if q.schema != QUERY || !valid_id(&q.case_id) || !matches!(q.signal_unit.as_str(), "A" | "V") {
        return Err(
            "Expected two-point report-plane query, case ID, and signal unit A or V".into(),
        );
    }
    let [p0, p1] = q.points;
    let clock = TwoPointClock {
        event_at_s: [p0.event_at_s, p1.event_at_s],
        available_at_s: [p0.available_at_s, p1.available_at_s],
        issue_at_s: q.issue_at_s,
        target_at_s: q.target_at_s,
        bounds_available_at_s: q.bounds_available_at_s,
        qualified_clock: q.qualified_clock,
        ordered_ties: q.ordered_ties,
        independent_bounds_qualified: q.independent_bounds_qualified,
    };
    let mode = q.target.mode;
    let p = if clock.hold_reason()?.is_some() {
        forecast_two_point_report_plane(&clock, None, [None, None], &FutureReportPlane::Latent)?
    } else {
        let target = q.target.plane(&clock)?;
        let target_qualified = match target {
            FutureReportPlane::Raw { qualification, .. } => {
                qualification.hold_reason(&clock)?.is_none()
            }
            FutureReportPlane::Latent => true,
        };
        if !target_qualified
            || q.reference_at_s.is_none()
            || q.offset.is_none()
            || q.drift.is_none()
            || q.curvature_cap.is_none()
            || p0.residual.is_none()
            || p1.residual.is_none()
        {
            forecast_two_point_report_plane(&clock, None, [None, None], &target)?
        } else {
            let bounds = SharedDriftBounds {
                reference_at_s: parse(q.reference_at_s)?.ok_or("Missing reference coordinate")?,
                offset: parse(q.offset)?.ok_or("Missing prior offset bounds")?,
                drift: parse(q.drift)?.ok_or("Missing prior drift bounds")?,
                curvature_cap: parse(q.curvature_cap)?.ok_or("Missing curvature cap")?,
                residual: [
                    parse(p0.residual)?.ok_or("Missing first residual bounds")?,
                    parse(p1.residual)?.ok_or("Missing second residual bounds")?,
                ],
            };
            forecast_two_point_report_plane(
                &clock,
                Some(&bounds),
                [parse(p0.reading)?, parse(p1.reading)?],
                &target,
            )?
        }
    };
    Ok(json!({
        "schema": ISSUED, "case_id": q.case_id, "signal_unit": q.signal_unit,
        "target_mode": mode, "status": p.status, "issue_at_s": q.issue_at_s, "target_at_s": q.target_at_s,
        "witness_origin_at_s": p.witnesses_cf.as_ref().map(|_| clock.event_at_s[1]),
        "support_cf": p.support_cf, "width_cf": p.width_cf,
        "target_unlinked_support_cf": p.target_unlinked_support_cf,
        "target_unlinked_width_cf": p.target_unlinked_width_cf, "strict_link_gain": p.strict_link_gain,
        "witnesses_cf": p.witnesses_cf.map(|w| w.map(witness)),
        "scope": "Closed, sharp hard support in the selected target mode; compare raw modes to independently copying only target-shared components, keeping both past reads joint. Reading minus latent is offset + drift*(time-reference) + residual. Reset coefficients use the same reference and independent replacement boxes. A raw target requires independent qualification, declared before issue, and its own residual box. Signed exact fields use [negative,[binary CF terms]]. No fitted noise law, hardware qualification, or new-device performance."
    }))
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("Unknown two-point report-plane forecast option".into());
    }
    let query = serde_json::from_slice(&read_frozen(Path::new(required(opts, "--input")?))?)?;
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&issue(query)?)?,
    )
}
