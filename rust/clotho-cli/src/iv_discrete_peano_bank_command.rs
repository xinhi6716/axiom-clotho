use super::{
    create_file, iv_curvature_aperture_command::WireWindow, iv_shared_lead_tree_score::read_frozen,
    iv_square_transfer_command::valid_id, required, Result,
};
use clotho_core::{
    iv_curvature_aperture_bank::ApertureAction,
    iv_discrete_peano_bank::{plan_discrete_bank, DiscreteBank},
};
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
impl Action {
    fn core(self) -> ApertureAction {
        ApertureAction {
            id: self.id,
            window: self.window.into_core(),
            receipt_by_s: self.receipt_by_s,
            error: self.error,
        }
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    case_id: String,
    signal_unit: String,
    design_at_s: f64,
    issue_at_s: f64,
    bounds_known_at_s: f64,
    same_cost_qualified: bool,
    curvature_cap: f64,
    first: Action,
    target: WireWindow,
    choices: Vec<Action>,
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|x| x != "--input" && x != "--out") {
        return Err("unexpected discrete bank option".into());
    }
    let q: Query = serde_json::from_slice(&read_frozen(Path::new(required(opts, "--input")?))?)?;
    if q.schema != "clotho.iv-discrete-peano-bank-query.v1"
        || !valid_id(&q.case_id)
        || !matches!(q.signal_unit.as_str(), "A" | "V")
    {
        return Err("bad discrete bank identity".into());
    }
    let p = plan_discrete_bank(
        &DiscreteBank {
            design_at_s: q.design_at_s,
            issue_at_s: q.issue_at_s,
            bounds_known_at_s: q.bounds_known_at_s,
            same_cost_qualified: q.same_cost_qualified,
            curvature_cap: q.curvature_cap,
            first: q.first.core(),
            target: q.target.into_core(),
        },
        &q.choices.into_iter().map(Action::core).collect::<Vec<_>>(),
    )?;
    let rows:Vec<_>=p.rows.iter().map(|a|json!({
        "id":a.id,"status":a.status,"exact_width_cf":a.exact_width_cf,
        "conservative_conversion_width_cf":a.conservative_conversion_width_cf,"endpoint_included":a.endpoint_included
    })).collect();
    let v = json!({"schema":"clotho.iv-discrete-peano-bank-plan.v1","case_id":q.case_id,"signal_unit":q.signal_unit,
        "status":p.status,"rows":rows,"exact_selected":p.exact_selected,"conversion_selected":p.conversion_selected,
        "actual_width_gain_cf":p.actual_width_gain_cf,
        "scope":"Design only: one fixed first read and one cost-matched second read for a frozen future target. Only guarantees strictly before issue enter both rankings. Gain compares exact widths of the two selected designs; no outcomes or actual receipts are accepted."});
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&v)?,
    )
}
