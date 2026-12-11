use super::*;
use clotho_core::iv_affine_gain_target::Band;
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    curve: Plan,
    rails: Vec<Band>,
    registered_tick: i64,
    joint_residual_box_qualified: bool,
}
pub(crate) fn run(o: &HashMap<String, String>) -> Result<()> {
    if o.keys().any(|k| !matches!(k.as_str(), "--input" | "--out")) {
        return Err("unknown rail support option".into());
    }
    let b = read_frozen(Path::new(required(o, "--input")?))?;
    let q: Query = serde_json::from_slice(&b)?;
    if q.schema != "clotho.iv-curve-rail-support-query.v1" {
        return Err("invalid rail support schema".into());
    }
    let f = q.curve.check()?;
    let mut v = json!({"schema":"clotho.iv-curve-rail-support-issued.v1","query_sha256":sha(&b),"owner":q.curve.owner,"status":null,"result":null});
    if q.curve.status() != "issued" {
        v["status"] = json!(q.curve.status());
    } else if !q.joint_residual_box_qualified || q.registered_tick > q.curve.design_frozen_tick {
        v["status"] = json!("hold_unqualified_or_late_rails");
    } else {
        let r = f.rail_support(&q.rails)?;
        v["status"] = json!("issued");
        v["result"] = json!({"membership":r.status,"marginal_possible":r.marginal_possible,
            "feasible_support_cf":r.feasible_support_cf,"witness_parameters_cf":r.witness_parameters_cf,"witness_curve_cf":r.witness_curve_cf});
    }
    publish(Path::new(required(o, "--out")?), &serde_json::to_vec(&v)?)
}
