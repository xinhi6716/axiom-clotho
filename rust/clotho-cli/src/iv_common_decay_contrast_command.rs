//! Issue a strictly timed conditional contrast, not a new stimulus or fit.
use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::iv_common_decay_contrast::{common_decay, Band};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Prior {
    id: String,
    event_tick: i64,
    received_tick: Option<i64>,
    true_offset_corrected: Option<Value>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    case_id: String,
    acquisition_plane_id: String,
    issue_tick: i64,
    target_tick: i64,
    certificate_frozen_tick: i64,
    qualified_common_pole_independent_bands: bool,
    same_qualified_undisturbed_plane: bool,
    pole: Option<Value>,
    dut: Prior,
    fixture: Prior,
}
fn issue(q: Query) -> Result<Value> {
    if q.schema != "clotho.iv-common-decay-contrast-query.v1"
        || [
            &q.case_id,
            &q.acquisition_plane_id,
            &q.dut.id,
            &q.fixture.id,
        ]
        .iter()
        .any(|id| !valid_id(id))
        || q.dut.id == q.fixture.id
    {
        return Err("invalid schema, plane or distinct case/read IDs".into());
    }
    let mut answer = json!({"schema":"clotho.iv-common-decay-contrast-issued.v1",
        "case_id":q.case_id,"acquisition_plane_id":q.acquisition_plane_id,
        "issue_tick":q.issue_tick,"target_tick":q.target_tick,"status":null,
        "common_cf":null,"independent_cf":null,"endpoint_witnesses_cf":null});
    let reason =
        if !q.qualified_common_pole_independent_bands || !q.same_qualified_undisturbed_plane {
            Some("hold_unqualified_transfer")
        } else if q.target_tick <= q.issue_tick
            || q.dut.event_tick.checked_add(1) != Some(q.target_tick)
            || q.fixture.event_tick.checked_add(2) != Some(q.target_tick)
            || q.certificate_frozen_tick >= q.fixture.event_tick
        {
            Some("hold_clock_or_calibration_not_as_of")
        } else if [&q.dut, &q.fixture]
            .iter()
            .any(|p| !matches!(p.received_tick,Some(t) if p.event_tick <= t && t <= q.issue_tick))
        {
            Some("hold_receipt_unavailable")
        } else {
            None
        };
    if let Some(s) = reason {
        answer["status"] = json!(s);
        return Ok(answer);
    }
    let [rate, x, y] = [
        q.pole,
        q.dut.true_offset_corrected,
        q.fixture.true_offset_corrected,
    ];
    if let (Some(rate), Some(x), Some(y)) = (rate, x, y) {
        let parse = |v| serde_json::from_value::<Band>(v);
        let p = common_decay(parse(rate)?, parse(x)?, parse(y)?)?;
        answer["status"] = json!("issued");
        answer["common_cf"] = json!(p.common);
        answer["independent_cf"] = json!(p.independent);
        answer["endpoint_witnesses_cf"] = json!(p.witnesses);
    } else {
        answer["status"] = json!("hold_missing_bands");
    }
    Ok(answer)
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts
        .keys()
        .any(|k| !matches!(k.as_str(), "--input" | "--out"))
    {
        return Err("unexpected contrast option".into());
    }
    let q = serde_json::from_slice(&read_frozen(Path::new(required(opts, "--input")?))?)?;
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&issue(q)?)?,
    )
}
