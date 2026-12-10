//! Post-acquisition conditional rank-one diagnostic; no target forecast.
use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::iv_five_point_hankel::{
    audit_five_point_hankel, clock_hold, Audit, Fraction, Qualifications,
};
use serde::{de::DeserializeOwned, Deserialize};
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Packet {
    schema: String,
    case_id: String,
    signal_unit: String,
    affine_latent_independently_qualified: bool,
    attained_point_samples_qualified: bool,
    common_undisturbed_path_qualified: bool,
    simultaneous_error_qualified: bool,
    point_times_s: Option<Value>,
    readings: Option<Value>,
    report_minus_truth: Option<Value>,
}
fn parse<T: DeserializeOwned>(v: Option<Value>) -> Result<Option<T>> {
    Ok(v.map(serde_json::from_value).transpose()?)
}
fn score(p: Packet) -> Result<Value> {
    if p.schema != "clotho.iv-five-point-hankel-query.v1"
        || !valid_id(&p.case_id)
        || !matches!(p.signal_unit.as_str(), "A" | "V")
    {
        return Err("Expected five-point Hankel schema, valid case ID, and A or V".into());
    }
    let q = Qualifications {
        affine_latent_independently_qualified: p.affine_latent_independently_qualified,
        attained_point_samples_qualified: p.attained_point_samples_qualified,
        common_undisturbed_path_qualified: p.common_undisturbed_path_qualified,
        simultaneous_error_qualified: p.simultaneous_error_qualified,
    };
    let scored = if let Some(why) = q.hold_reason() {
        Audit::Hold(why)
    } else {
        let t: Option<[Fraction; 5]> = parse(p.point_times_s)?;
        if let Some(why) = clock_hold(q, t)? {
            Audit::Hold(why)
        } else {
            audit_five_point_hankel(q, t, parse(p.readings)?, parse(p.report_minus_truth)?)?
        }
    };
    let mut v = json!({"schema":"clotho.iv-five-point-hankel-audited.v1",
        "case_id": p.case_id, "signal_unit": p.signal_unit, "determinant_unit":format!("{}^2",p.signal_unit),
        "status":null,"determinant_cf":null,"second_differences_cf":null,"determinant_support_outer_cf":null,"determinant_support_kind":null,
        "scope":"Post-acquisition necessary rank-one diagnostic conditional on independently qualified affine latent path, common undisturbed point sampling and joint hard errors. The determinant range is exact for the supplied box with at most one varying read, otherwise conservative. Neither a fit, a pole count, intrinsic memory, nor a forecast."});
    match scored {
        Audit::Hold(why) => v["status"] = json!(why),
        Audit::Scored(s) => {
            v["status"] = json!(s.status);
            v["second_differences_cf"] = json!(s.second_differences_cf);
            v["determinant_cf"] = json!(s.determinant_cf);
            v["determinant_support_outer_cf"] = json!(s.determinant_support_outer_cf);
            v["determinant_support_kind"] = json!(s.determinant_support_kind);
        }
    }
    Ok(v)
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("Unexpected five-point Hankel option".into());
    }
    let p = serde_json::from_slice(&read_frozen(Path::new(required(opts, "--input")?))?)?;
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&score(p)?)?,
    )
}
