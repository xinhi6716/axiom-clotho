//! Conditional retrospective fixture-family membership. No hardware interface.
use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::iv_five_point_hankel::{clock_hold, Fraction, Qualifications};
use clotho_core::iv_sparse_decaying_pole::{audit_sparse_decaying_pole, Audit};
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
    independent_rate_band_qualified: bool,
    point_times_s: Option<Value>,
    rate_band: Option<Value>,
    readings: Option<Value>,
    report_minus_truth: Option<Value>,
}
fn parse<T: DeserializeOwned>(v: Option<Value>) -> Result<Option<T>> {
    Ok(v.map(serde_json::from_value).transpose()?)
}
fn score(p: Packet) -> Result<Value> {
    if p.schema != "clotho.iv-sparse-decaying-pole-query.v1"
        || !valid_id(&p.case_id)
        || !matches!(p.signal_unit.as_str(), "A" | "V")
    {
        return Err("Expected sparse decaying-pole schema, valid case ID, and A or V".into());
    }
    let q = Qualifications {
        affine_latent_independently_qualified: p.affine_latent_independently_qualified,
        attained_point_samples_qualified: p.attained_point_samples_qualified,
        common_undisturbed_path_qualified: p.common_undisturbed_path_qualified,
        simultaneous_error_qualified: p.simultaneous_error_qualified,
    };
    let audit = if let Some(why) = q.hold_reason() {
        Audit::Hold(why)
    } else if !p.independent_rate_band_qualified {
        Audit::Hold("hold_independent_rate_band_unqualified")
    } else {
        let t: Option<[Fraction; 5]> = parse(p.point_times_s)?;
        if let Some(why) = clock_hold(q, t)? {
            Audit::Hold(why)
        } else if p.rate_band.is_none() {
            Audit::Hold("hold_missing_rate_band")
        } else {
            audit_sparse_decaying_pole(
                q,
                true,
                t,
                parse(p.rate_band)?,
                parse(p.readings)?,
                parse(p.report_minus_truth)?,
            )?
        }
    };
    let (status, certificate) = match audit {
        Audit::Hold(s) => (s, Value::Null),
        Audit::Scored(s) => {
            let branches=s.branches.iter().map(|b|json!({"curvature_sign":b.curvature_sign,"kind":b.kind,"endpoints_cf":b.endpoints_cf,"closed":b.closed})).collect::<Vec<_>>();
            (
                s.status,
                json!({"coordinate_index":s.coordinate_index,"varying_read_index":s.varying_read_index,
                "true_coordinate_domain_cf":s.true_coordinate_domain_cf,"determinant_polynomial_c0_c1_c2_cf":s.polynomial_cf,
                "affine_compatible":s.affine_coordinate_cf.is_some(),"affine_coordinate_cf":s.affine_coordinate_cf,
                "nonaffine_compatible":!branches.is_empty(),"hankel_zero_possible":s.hankel_zero_possible,
                "nonaffine_root_components":branches}),
            )
        }
    };
    Ok(
        json!({"schema":"clotho.iv-sparse-decaying-pole-audited.v1","case_id":p.case_id,"signal_unit":p.signal_unit,
        "status":status,"certificate":certificate,
        "scope":"Post-acquisition existence in an affine plus signed single-decay family, conditional on an independently qualified per-step rate band and simultaneous raw hard box. No pole attribution, forecast, hardware or population claim."}),
    )
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("Unexpected sparse decaying-pole option".into());
    }
    let p = serde_json::from_slice(&read_frozen(Path::new(required(opts, "--input")?))?)?;
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&score(p)?)?,
    )
}
