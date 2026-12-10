use super::{
    create_file, iv_curvature_aperture_command::WireWindow, iv_shared_lead_tree_score::read_frozen,
    iv_square_transfer_command::valid_id, required, Result,
};
use clotho_core::iv_curvature_aperture_bank::{plan_aperture_bank, ApertureAction, ApertureBank};
use serde::Deserialize;
use serde_json::json;
use std::{collections::HashMap, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Action {
    id: String,
    window: WireWindow,
    receipt_by_s: f64,
    error: [f64; 2],
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    schema: String,
    case_id: String,
    signal_unit: String,
    design_at_s: f64,
    issue_at_s: f64,
    bounds_available_at_s: f64,
    qualified_design: bool,
    curvature_cap: f64,
    recent_window: WireWindow,
    recent_receipt_by_s: f64,
    recent_error: [f64; 2],
    target_window: WireWindow,
    fixed_baseline: String,
    candidates: Vec<Action>,
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("Unexpected aperture bank option".into());
    }
    let q: Input = serde_json::from_slice(&read_frozen(Path::new(required(opts, "--input")?))?)?;
    if q.schema != "clotho.iv-curvature-aperture-bank-query.v1"
        || !valid_id(&q.case_id)
        || !matches!(q.signal_unit.as_str(), "A" | "V")
    {
        return Err("Expected aperture bank query, valid case ID and A or V".into());
    }
    let fixed = q.fixed_baseline.clone();
    let p = plan_aperture_bank(
        &ApertureBank {
            design_at_s: q.design_at_s,
            issue_at_s: q.issue_at_s,
            bounds_available_at_s: q.bounds_available_at_s,
            qualified_design: q.qualified_design,
            curvature_cap: q.curvature_cap,
            recent_window: q.recent_window.into_core(),
            recent_receipt_by_s: q.recent_receipt_by_s,
            recent_error: q.recent_error,
            target_window: q.target_window.into_core(),
            fixed_baseline: q.fixed_baseline,
        },
        &q.candidates
            .into_iter()
            .map(|a| ApertureAction {
                id: a.id,
                window: a.window.into_core(),
                receipt_by_s: a.receipt_by_s,
                error: a.error,
            })
            .collect::<Vec<_>>(),
    )?;
    let rows:Vec<_>=p.rows.iter().map(|r|json!({
        "id":r.id,"sharp_width_cf":r.sharp_width_cf,"converted_width_cf":r.converted_width_cf
    })).collect();
    let out = json!({"schema":"clotho.iv-curvature-aperture-bank-plan.v1","case_id":q.case_id,
        "signal_unit":q.signal_unit,"status":p.status,"rows":rows,"selected":p.selected,
        "converted_selected":p.converted_selected,"fixed_baseline":fixed,
        "sharp_gain_over_fixed":p.sharp_gain_over_fixed,
        "sharp_gain_over_converted_choice":p.sharp_gain_over_converted_choice,
        "scope":"One fixed target operator and the same certified two-read budget. Conversion ranks the same candidate bank using separate centroid-to-window margins; gain is evaluated using the true operator width. Receipt must be guaranteed strictly before issue. No attained readings, fitted data, delivered forecast, or hardware claims."});
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&out)?,
    )
}
