use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::iv_common_decay_contrast::{common_zero_decay, Band};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Point {
    id: String,
    event_tick: i64,
    received_tick: Option<i64>,
    true_raw_band: Option<Value>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    case_id: String,
    acquisition_plane_id: String,
    signal_unit: String,
    issue_tick: i64,
    target_tick: i64,
    certificate_frozen_tick: i64,
    qualified_common_pole_independent_bands: bool,
    same_qualified_undisturbed_plane: bool,
    qualified_common_raw_zero: bool,
    pole: Option<Value>,
    raw_zero: Option<Value>,
    dut: Point,
    fixture: Point,
}
fn issue(q: Query) -> Result<Value> {
    if q.schema != "clotho.iv-shared-zero-decay-query.v1"
        || !matches!(q.signal_unit.as_str(), "A" | "V")
        || [
            &q.case_id,
            &q.acquisition_plane_id,
            &q.dut.id,
            &q.fixture.id,
        ]
        .iter()
        .any(|v| !valid_id(v))
        || q.dut.id == q.fixture.id
    {
        return Err("expected shared-zero decay schema, unit and distinct ID pair".into());
    }
    let mut out = json!({"schema":"clotho.iv-shared-zero-decay-issued.v1","case_id":q.case_id,
        "acquisition_plane_id":q.acquisition_plane_id,"signal_unit":q.signal_unit,"issue_tick":q.issue_tick,
        "target_tick":q.target_tick,"status":null,"common_zero_cf":null,"separate_zeros_cf":null,
        "endpoint_witnesses_cf":null});
    let hold = if !q.qualified_common_pole_independent_bands
        || !q.same_qualified_undisturbed_plane
        || !q.qualified_common_raw_zero
    {
        Some("hold_unqualified_transfer")
    } else if q.issue_tick >= q.target_tick
        || q.dut.event_tick.checked_add(1) != Some(q.target_tick)
        || q.fixture.event_tick.checked_add(2) != Some(q.target_tick)
        || q.certificate_frozen_tick >= q.fixture.event_tick
    {
        Some("hold_clock_or_calibration_not_as_of")
    } else if [&q.dut, &q.fixture]
        .iter()
        .any(|p| !matches!(p.received_tick,Some(t) if p.event_tick<=t && t<=q.issue_tick))
    {
        Some("hold_receipt_unavailable")
    } else {
        None
    };
    if let Some(reason) = hold {
        out["status"] = json!(reason);
        return Ok(out);
    }
    if let (Some(r), Some(x), Some(y), Some(z)) = (
        q.pole,
        q.dut.true_raw_band,
        q.fixture.true_raw_band,
        q.raw_zero,
    ) {
        let parse = |v| serde_json::from_value::<Band>(v);
        let p = common_zero_decay(parse(r)?, parse(x)?, parse(y)?, parse(z)?)?;
        out["status"] = json!("issued");
        out["common_zero_cf"] = json!(p.common_zero);
        out["separate_zeros_cf"] = json!(p.separate_zeros);
        out["endpoint_witnesses_cf"] = json!(p.witnesses);
    } else {
        out["status"] = json!("hold_missing_bands");
    }
    Ok(out)
}
pub(super) fn run(o: &HashMap<String, String>) -> Result<()> {
    if o.keys().any(|k| !matches!(k.as_str(), "--input" | "--out")) {
        return Err("unexpected shared-zero option".into());
    }
    let q = serde_json::from_slice(&read_frozen(Path::new(required(o, "--input")?))?)?;
    create_file(
        Path::new(required(o, "--out")?),
        &serde_json::to_vec(&issue(q)?)?,
    )
}
