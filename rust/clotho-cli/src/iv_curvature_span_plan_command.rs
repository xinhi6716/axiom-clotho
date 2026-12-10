use super::{create_file, iv_shared_lead_tree_score::read_frozen, required, Result};
use clotho_core::iv_curvature_span_plan::{plan_curvature_span, SpanCandidate, SpanDesign};
use serde::Deserialize;
use serde_json::json;
use std::{collections::HashMap, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Candidate {
    id: String,
    earlier_event_s: f64,
    earlier_receipt_by_s: f64,
    earlier_error: [f64; 2],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    schema: String,
    signal_unit: String,
    design_at_s: f64,
    issue_at_s: f64,
    target_at_s: f64,
    recent_event_s: f64,
    recent_receipt_by_s: f64,
    recent_error: [f64; 2],
    curvature_cap: f64,
    bounds_available_at_s: f64,
    independent_bounds_and_receipt_guarantees_qualified: bool,
    fixed_baseline: String,
    candidates: Vec<Candidate>,
}

pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("Unsupported two-read curvature design option".into());
    }
    let b = read_frozen(Path::new(required(opts, "--input")?))?;
    let q: Input = serde_json::from_slice(&b)?;
    if q.schema != "clotho.iv-curvature-span-design.v1"
        || !matches!(q.signal_unit.as_str(), "A" | "V")
    {
        return Err("Expected curvature span design in A or V".into());
    }
    let fixed = q.fixed_baseline.clone();
    let bank = q
        .candidates
        .into_iter()
        .map(|c| SpanCandidate {
            id: c.id,
            earlier_event_s: c.earlier_event_s,
            earlier_receipt_by_s: c.earlier_receipt_by_s,
            earlier_error: c.earlier_error,
        })
        .collect::<Vec<_>>();
    let d = SpanDesign {
        design_at_s: q.design_at_s,
        issue_at_s: q.issue_at_s,
        target_at_s: q.target_at_s,
        recent_event_s: q.recent_event_s,
        recent_receipt_by_s: q.recent_receipt_by_s,
        recent_error: q.recent_error,
        curvature_cap: q.curvature_cap,
        bounds_available_at_s: q.bounds_available_at_s,
        independent_bounds_and_receipt_guarantees_qualified: q
            .independent_bounds_and_receipt_guarantees_qualified,
        fixed_baseline: q.fixed_baseline,
    };
    let p = plan_curvature_span(&d, &bank)?;
    let rows = p
        .rows
        .into_iter()
        .map(|r| json!({"id":r.id,"timely_width_cf":r.timely_width_cf}))
        .collect::<Vec<_>>();
    let output = json!({"schema":"clotho.iv-curvature-span-plan.v1","signal_unit":q.signal_unit,
        "fixed_baseline":fixed,"selected":p.selected,"strict_gain_over_fixed":p.strict_gain_over_fixed,
        "rows":rows,"scope":"Label-free two-read design. Widths require certified receipt strictly before issue and independent hard curvature/noise bounds. No past measurements, conditional hardware validation, or actual forecast issuance."});
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&output)?,
    )
}
