//! Strict, target-free retrospective one-pole fixture family audit.
use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::iv_equal_step_one_pole::{
    audit_equal_step_one_pole, has_equal_step, ExactRate, Fraction, RateComponent,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    case_id: String,
    signal_unit: String,
    qualified: bool,
    event_s: Option<Value>,
    curvature_cap: Option<Value>,
    rate_band: Option<Value>,
    readings: Option<Value>,
    error_bounds: Option<Value>,
}
fn endpoint(r: &ExactRate) -> Value {
    json!({"offset_cf":r.offset_cf,"root_sign":r.root_sign,"radicand_cf":r.radicand_cf})
}
fn component(c: &RateComponent) -> Value {
    json!({"lower":endpoint(&c.lower),"upper":endpoint(&c.upper),
           "lower_attained":c.lower_attained,"upper_attained":c.upper_attained})
}
fn field<T: serde::de::DeserializeOwned>(v: Option<Value>) -> Result<T> {
    Ok(serde_json::from_value(v.ok_or(
        "Missing numerical field in qualified observation packet",
    )?)?)
}
fn audit(q: Query) -> Result<Value> {
    if q.schema != "clotho.iv-equal-step-one-pole-query.v1"
        || !valid_id(&q.case_id)
        || !matches!(q.signal_unit.as_str(), "A" | "V")
    {
        return Err("Expected equal-step one-pole schema, valid case_id and A or V".into());
    }
    let mut out = json!({"schema":"clotho.iv-equal-step-one-pole-audit.v1",
        "case_id":q.case_id,"signal_unit":q.signal_unit,"status":"unqualified_packet",
        "joint_rate_set":null,"independent_rate_set":null,"joint_rate_witness":null,
        "independent_rate_witness":null,"endpoint_sides":null,
        "scope":"Retrospective four-point test of one declared C2 trace plus an affine term and one unrestricted signed-amplitude pole. No forecast, fixture identification or intrinsic device-memory conclusion."});
    if !q.qualified {
        return Ok(out);
    }
    let times: [Fraction; 4] = field(q.event_s)?;
    if !has_equal_step(times)? {
        out["status"] = json!("nonpositive_or_unequal_event_spacing");
        return Ok(out);
    }
    let r = audit_equal_step_one_pole(
        times,
        field(q.curvature_cap)?,
        field(q.rate_band)?,
        field(q.readings)?,
        field(q.error_bounds)?,
    )?
    .ok_or("Inconsistent event spacing")?;
    out["status"] = json!(if r.joint_rate_set.is_empty() {
        "excluded"
    } else {
        "compatible"
    });
    out["joint_rate_set"] = Value::Array(r.joint_rate_set.iter().map(component).collect());
    out["independent_rate_set"] =
        Value::Array(r.independent_rate_set.iter().map(component).collect());
    out["joint_rate_witness"] = json!(r.joint_rate_witness.as_ref().map(endpoint));
    out["independent_rate_witness"] = json!(r.independent_rate_witness.as_ref().map(endpoint));
    out["endpoint_sides"] = json!(r.endpoint_sides);
    Ok(out)
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("Unexpected one-pole audit option".into());
    }
    let q = serde_json::from_slice(&read_frozen(Path::new(required(opts, "--input")?))?)?;
    let buf = serde_json::to_vec(&audit(q)?)?;
    create_file(Path::new(required(opts, "--out")?), &buf)
}
