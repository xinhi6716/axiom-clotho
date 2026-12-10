//! Plan before acquisition, without any read or target label.
use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::iv_reference_pair_plan::{plan, Clock, Fraction, Slot};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ClockWire {
    origin_s: Fraction,
    spacing_s: Fraction,
    registered_s: Fraction,
    as_of_s: Fraction,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SlotWire {
    tick: u8,
    id: String,
    eligible: bool,
    halfwidth: Fraction,
    max_receipt_delay_s: Fraction,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    case_id: String,
    signal_unit: String,
    independent_rates_and_transfer_qualified: bool,
    signed_error_and_receipt_limits_qualified: bool,
    clock: Option<Value>,
    rates_per_tick: Option<Value>,
    options: Option<Value>,
}
fn execute(q: Query) -> Result<Value> {
    if q.schema != "clotho.iv-two-mode-reference-pair-plan-query.v1"
        || !valid_id(&q.case_id)
        || !matches!(q.signal_unit.as_str(), "A" | "V")
    {
        return Err("invalid reference-pair plan schema, case id or unit".into());
    }
    let mut out = json!({"schema":"clotho.iv-two-mode-reference-pair-plan-result.v1",
        "case_id":q.case_id,"signal_unit":q.signal_unit,"status":null,"certificate":null});
    if !q.independent_rates_and_transfer_qualified || !q.signed_error_and_receipt_limits_qualified {
        out["status"] = json!("hold_unqualified_design");
        return Ok(out);
    }
    let (Some(c),Some(r),Some(o))=(q.clock,q.rates_per_tick,q.options) else {
        out["status"]=json!("hold_incomplete_design");return Ok(out);
    };
    let c: ClockWire = serde_json::from_value(c)?;
    let rows: [SlotWire; 4] = serde_json::from_value(o)?;
    let p = plan(
        &Clock {
            origin_s: c.origin_s,
            spacing_s: c.spacing_s,
            registered_s: c.registered_s,
            as_of_s: c.as_of_s,
        },
        serde_json::from_value(r)?,
        &rows.map(|w| Slot {
            tick: w.tick,
            id: w.id,
            eligible: w.eligible,
            halfwidth: w.halfwidth,
            max_receipt_delay_s: w.max_receipt_delay_s,
        }),
    )?;
    out["status"] = if p.pairs.is_empty() {
        json!("hold_insufficient_attainable_schedule")
    } else {
        json!("planned")
    };
    let pairs: Vec<_> = p
        .pairs
        .iter()
        .map(|v| {
            json!({"ticks":v.ticks,"ids":v.ids,
        "weights_cf":v.weights_cf,"halfwidth_cf":v.halfwidth_cf})
        })
        .collect();
    out["certificate"] = json!({"pairs":pairs,"optimal_indices":p.optimal_indices,
        "latest_index":p.latest_index,"optimal_tick_zero_indices":p.optimal_tick_zero_indices,
        "availability":p.availability.iter().map(|(tick,status)|json!({"tick":tick,"status":status})).collect::<Vec<_>>()});
    Ok(out)
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts
        .keys()
        .any(|k| !matches!(k.as_str(), "--input" | "--out"))
    {
        return Err("unexpected pair-plan option".into());
    }
    let q = serde_json::from_slice(&read_frozen(Path::new(required(opts, "--input")?))?)?;
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&execute(q)?)?,
    )
}
