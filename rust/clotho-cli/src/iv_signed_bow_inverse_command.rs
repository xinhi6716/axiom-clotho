//! Prospective same-path signed inverse: no held DUT report, no label/reveal.
use super::{
    iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id, required,
    ridge_inference::publish, Result,
};
use clotho_core::{
    iv_common_decay_contrast::{Band, Fraction},
    iv_signed_bow_inverse::{self as core, Model, Witness},
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeSet, HashMap},
    path::Path,
};

#[derive(Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct PathKey {
    monitor_id: String,
    plane_id: String,
    route_id: String,
    range_id: String,
    setup_id: String,
    polarity_id: String,
    aperture_id: String,
    clock_id: String,
    signal_unit: String,
}
impl PathKey {
    fn valid(&self) -> bool {
        [
            &self.monitor_id,
            &self.plane_id,
            &self.route_id,
            &self.range_id,
            &self.setup_id,
            &self.polarity_id,
            &self.aperture_id,
            &self.clock_id,
        ]
        .iter()
        .all(|x| valid_id(x))
            && matches!(self.signal_unit.as_str(), "A" | "V")
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Qualification {
    id: String,
    path: PathKey,
    frozen_tick: i64,
    valid_ticks: [i64; 2],
    family: String,
    same_fixed_path_verified: bool,
    joint_hard_error_box: bool,
    scale: Option<Fraction>,
    minimum_gain: Option<Fraction>,
    bow_band: Option<Band>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Standard {
    id: String,
    path: PathKey,
    event_tick: i64,
    received_tick: Option<i64>,
    independent_attainment: bool,
    achieved: Option<Fraction>,
    reported: Option<Fraction>,
    error: Option<Band>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Forecast {
    dut_id: String,
    forecast_id: String,
    path: PathKey,
    available_tick: Option<i64>,
    target_tick: i64,
    target_free: bool,
    raw_report_band: Option<Band>,
    error: Option<Band>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    case_id: String,
    issue_tick: i64,
    qualification: Qualification,
    standards: [Standard; 3],
    forecast: Forecast,
}
fn witness(w: &Witness) -> Value {
    json!({"params_a_d_bow_cf":w.params_cf,"standard_errors_cf":w.standard_errors_cf,
        "raw_report_cf":w.raw_report_cf,"dut_error_cf":w.dut_error_cf,"polynomial_cf":w.polynomial_cf,
        "rational_x_cf":w.rational_x_cf,"x_display_bracket":w.x_display_bracket,"sign":w.sign})
}
fn model(m: Model) -> Value {
    match m {
        Model::IncompatibleStandards => json!({"status":"incompatible_standards"}),
        Model::OutsideCommonDomain { common_raw_cf } => {
            json!({"status":"hold_outside_common_raw_domain","common_true_raw_cf":common_raw_cf})
        }
        Model::Issued {
            nvertices,
            endpoints,
        } => {
            json!({"status":"issued","vertices":nvertices,"endpoints":[witness(&endpoints[0]),witness(&endpoints[1])]})
        }
    }
}
fn issue(q: &Query, bytes: &[u8]) -> Result<Value> {
    let k = &q.qualification;
    let d = &q.forecast;
    if q.schema != "clotho.iv-signed-bow-inverse-query.v1"
        || [&q.case_id, &k.id, &d.dut_id, &d.forecast_id]
            .iter()
            .any(|s| !valid_id(s))
        || !k.path.valid()
        || !d.path.valid()
        || q.standards
            .iter()
            .any(|s| !s.path.valid() || !valid_id(&s.id))
        || q.standards
            .iter()
            .map(|s| s.id.as_str())
            .chain(std::iter::once(d.dut_id.as_str()))
            .collect::<BTreeSet<_>>()
            .len()
            != 4
    {
        return Err(
            "require exact schema, valid calibrated paths and distinct physical standard/DUT IDs"
                .into(),
        );
    }
    let mut o = json!({"schema":"clotho.iv-signed-bow-inverse.v1","case_id":q.case_id,"query_sha256":format!("{:x}",Sha256::digest(bytes)),
        "qualification_id":k.id,"physical_path":k.path,"physical_standard_ids":q.standards.iter().map(|s|&s.id).collect::<Vec<_>>(),
        "issue_tick":q.issue_tick,"target_tick":d.target_tick,"dut_id":d.dut_id,"forecast_id":d.forecast_id,
        "symmetric_physical_scale":k.scale,"status":null,"affine":null,"bounded_even_bow":null});
    let [lo, hi] = k.valid_ticks;
    let reason = if k.family != "fixed_even_quadratic_on_signed_domain"
        || !k.same_fixed_path_verified
        || !k.joint_hard_error_box
    {
        Some("hold_unqualified_transfer_or_error_model")
    } else if d.path != k.path || q.standards.iter().any(|s| s.path != k.path) {
        Some("hold_path_mismatch")
    } else if !d.target_free || q.standards.iter().any(|s| !s.independent_attainment) {
        Some("hold_unqualified_attainment_or_forecast")
    } else if q
        .standards
        .iter()
        .map(|s| s.event_tick)
        .collect::<BTreeSet<_>>()
        .len()
        != 3
    {
        Some("hold_unresolved_standard_events")
    } else if lo > hi
        || q.issue_tick < lo
        || q.issue_tick > hi
        || d.target_tick <= q.issue_tick
        || d.target_tick > hi
        || q.standards.iter().any(|s| {
            s.event_tick <= k.frozen_tick || s.event_tick < lo || s.event_tick > q.issue_tick
        })
    {
        Some("hold_time_scope")
    } else if !matches!(d.available_tick,Some(t) if t>=k.frozen_tick && t<=q.issue_tick)
        || q.standards
            .iter()
            .any(|s| !matches!(s.received_tick,Some(t) if s.event_tick<=t && t<=q.issue_tick))
    {
        Some("hold_missing_or_late_receipt")
    } else if k.scale.is_none()
        || k.minimum_gain.is_none()
        || k.bow_band.is_none()
        || d.raw_report_band.is_none()
        || d.error.is_none()
        || q.standards
            .iter()
            .any(|s| s.achieved.is_none() || s.reported.is_none() || s.error.is_none())
    {
        Some("hold_missing_bounds_or_standard")
    } else {
        None
    };
    if let Some(s) = reason {
        o["status"] = json!(s);
        return Ok(o);
    }
    let scale = k.scale.unwrap();
    if scale[0] <= 0 || scale[1] <= 0 {
        return Err("positive signed-domain scale required".into());
    }
    for (s, sign) in q.standards.iter().zip([-1, 0, 1]) {
        if !core::same_level(s.achieved.unwrap(), scale, sign)? {
            o["status"] = json!("hold_unmatched_achieved_standard");
            return Ok(o);
        }
    }
    let p = core::project(
        scale,
        k.minimum_gain.unwrap(),
        k.bow_band.unwrap(),
        std::array::from_fn(|i| q.standards[i].reported.unwrap()),
        std::array::from_fn(|i| q.standards[i].error.unwrap()),
        d.raw_report_band.unwrap(),
        d.error.unwrap(),
    )?;
    o["status"] = json!("compared_qualified_models");
    o["affine"] = model(p.affine);
    o["bounded_even_bow"] = model(p.bounded_even_bow);
    Ok(o)
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts
        .keys()
        .any(|k| !matches!(k.as_str(), "--input" | "--out"))
    {
        return Err("unexpected signed-bow inverse option".into());
    }
    let bytes = read_frozen(Path::new(required(opts, "--input")?))?;
    let q = serde_json::from_slice(&bytes)?;
    publish(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&issue(&q, &bytes)?)?,
    )
}
