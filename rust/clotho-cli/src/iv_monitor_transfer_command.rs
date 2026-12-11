//! Target-free wire for qualifying a signed monitor's inverse transfer.
use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::{
    iv_common_decay_contrast::Fraction,
    iv_monitor_transfer::{self as core, Functional, Knot, Outcome, Standard, UnpriorGain},
};
use serde::{de::DeserializeOwned, Deserialize};
use serde_json::{json, Value};
use std::{
    collections::{BTreeSet, HashMap},
    path::Path,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RefWire {
    id: String,
    event_tick: i64,
    received_tick: Option<i64>,
    amplitude: Option<Value>,
    reported: Option<Value>,
    error: Option<Value>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct KnotWire {
    id: String,
    available_tick: Option<i64>,
    target_tick: i64,
    raw_forecast: Option<Value>,
    error: Option<Value>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    case_id: String,
    monitor_id: String,
    plane_id: String,
    signal_unit: String,
    prior_id: String,
    prior_frozen_tick: i64,
    valid_from_tick: i64,
    valid_through_tick: i64,
    issue_tick: i64,
    independent_reference_standards: bool,
    same_fixed_affine_transfer: bool,
    gain_prior: Option<Value>,
    zero_prior: Option<Value>,
    qualified_raw_domain: Option<Value>,
    standards: Vec<RefWire>,
    knots: Vec<KnotWire>,
    functional_weights: Option<Value>,
}
fn parse<T: DeserializeOwned>(v: &Value) -> Result<T> {
    Ok(serde_json::from_value(v.clone())?)
}
fn unprior(g: &UnpriorGain) -> Value {
    json!({"lower_cf":g.lower_cf,"lower_closed":g.lower_closed,"upper_cf":g.upper_cf})
}
fn functional(t: Functional) -> Value {
    json!({"corrected_cf":t.corrected_cf,"separate_knots_cf":t.separate_knots_cf,
        "endpoints": t.endpoints.map(|a|json!({"vertex":a.vertex,"raw_error_cf":a.raw_error_cf}))})
}
fn issue(q: Query) -> Result<Value> {
    if q.schema != "clotho.iv-monitor-transfer-query.v1"
        || !matches!(q.signal_unit.as_str(), "A" | "V")
        || [&q.case_id, &q.prior_id, &q.plane_id, &q.monitor_id]
            .iter()
            .any(|s| !valid_id(s))
        || q.standards.len() > core::MAX_STANDARDS
        || !(1..=core::MAX_KNOTS).contains(&q.knots.len())
    {
        return Err(
            "expected monitor-transfer schema, explicit A or V, valid IDs and bounded roster"
                .into(),
        );
    }
    let mut ids = BTreeSet::new();
    if q.standards
        .iter()
        .map(|s| &s.id)
        .chain(q.knots.iter().map(|k| &k.id))
        .any(|s| !valid_id(s) || !ids.insert(s))
    {
        return Err("unique standard and knot IDs are required".into());
    }
    let mut o = json!({"schema":"clotho.iv-monitor-transfer-issued.v1","case_id":q.case_id,"prior_id":q.prior_id,
        "monitor_id":q.monitor_id,"plane_id":q.plane_id,"signal_unit":q.signal_unit,"issue_tick":q.issue_tick,
        "standard_ids":q.standards.iter().map(|s|&s.id).collect::<Vec<_>>(),
        "status":null,"incompatibility_origin":null,"standards_only_gain":null,"rank":null,"rank_one_witness":null,
        "vertices":null,"gain_cf":null,"zero_cf":null,"nominal_supported":null,"polygon_dimension":null,"knots":null,"functional":null});
    // Never coerce, use or echo numeric payload from an unavailable/late evidence roster.
    let hold = if !q.independent_reference_standards || !q.same_fixed_affine_transfer {
        Some("hold_unqualified_transfer")
    } else if q.standards.is_empty() {
        Some("hold_no_attained_standards")
    } else if q.valid_from_tick > q.valid_through_tick
        || q.prior_frozen_tick >= q.issue_tick
        || q.standards.iter().any(|r| {
            r.event_tick <= q.prior_frozen_tick
                || r.event_tick < q.valid_from_tick
                || r.event_tick > q.valid_through_tick
        })
        || q.knots.iter().any(|k| {
            k.target_tick <= q.issue_tick
                || k.target_tick < q.valid_from_tick
                || k.target_tick > q.valid_through_tick
        })
    {
        Some("hold_clock_or_out_of_validity")
    } else if q
        .standards
        .iter()
        .any(|s| !matches!(s.received_tick,Some(t) if s.event_tick<=t && t<=q.issue_tick))
        || q.knots
            .iter()
            .any(|k| !matches!(k.available_tick,Some(t) if t<=q.issue_tick))
    {
        Some("hold_receipt_unavailable")
    } else if q.gain_prior.is_none()
        || q.zero_prior.is_none()
        || q.qualified_raw_domain.is_none()
        || q.standards
            .iter()
            .any(|r| r.amplitude.is_none() || r.error.is_none() || r.reported.is_none())
        || q.knots
            .iter()
            .any(|k| k.raw_forecast.is_none() || k.error.is_none())
    {
        Some("hold_missing_hard_input")
    } else {
        None
    };
    if let Some(status) = hold {
        o["status"] = json!(status);
        return Ok(o);
    }
    let mut rows = Vec::new();
    let mut knots = Vec::new();
    for r in &q.standards {
        rows.push(Standard {
            amplitude: parse(r.amplitude.as_ref().unwrap())?,
            reported: parse(r.reported.as_ref().unwrap())?,
            error: parse(r.error.as_ref().unwrap())?,
        });
    }
    for k in &q.knots {
        knots.push(Knot {
            raw_forecast: parse(k.raw_forecast.as_ref().unwrap())?,
            error: parse(k.error.as_ref().unwrap())?,
        });
    }
    let weights: Option<Vec<Fraction>> = q.functional_weights.as_ref().map(parse).transpose()?;
    let r = core::qualify(
        parse(q.gain_prior.as_ref().unwrap())?,
        parse(q.zero_prior.as_ref().unwrap())?,
        parse(q.qualified_raw_domain.as_ref().unwrap())?,
        &rows,
        &knots,
        weights.as_deref(),
    )?;
    match r {
        Outcome::OutsideRawDomain => o["status"] = json!("hold_outside_qualified_raw_domain"),
        Outcome::Incompatible {
            standards_only_gain,
        } => {
            o["status"] = json!("incompatible_standards_and_prior");
            o["incompatibility_origin"] = json!(if standards_only_gain.is_some() {
                "qualified_prior"
            } else {
                "standards_alone"
            });
            o["standards_only_gain"] = json!(standards_only_gain.as_ref().map(unprior));
        }
        Outcome::Issued {
            standards_only_gain,
            fit,
        } => {
            o["status"] = json!("issued");
            o["standards_only_gain"] = unprior(&standards_only_gain);
            o["gain_cf"] = json!(fit.gain_cf);
            o["zero_cf"] = json!(fit.zero_cf);
            o["nominal_supported"] = json!(fit.nominal_supported);
            o["polygon_dimension"] = json!(fit.polygon_dimension);
            o["rank"] = json!(if fit.rank_one_witness.is_some() {
                "equal_load_world_feasible"
            } else {
                "rank_two_necessary"
            });
            o["rank_one_witness"] =
                json!(fit.rank_one_witness.map(|z| json!({"gain_cf":z.gain_cf,
                "zero_cf":z.zero_cf,"amplitude_cf":z.amplitude_cf,"errors_cf":z.errors_cf})));
            o["vertices"] = json!(fit
                .vertices
                .into_iter()
                .map(|p| json!({"gain_cf":p.gain_cf,"zero_cf":p.zero_cf,
                "standards":p.standards}))
                .collect::<Vec<_>>());
            o["knots"]=json!(fit.knots.into_iter().zip(&q.knots).map(|(k,r)|json!({"id":r.id,"target_tick":r.target_tick,
                "corrected_cf":k.corrected_cf,"nominal_unqualified_cf":k.nominal_unqualified_cf,
                "endpoints":k.endpoints.map(|a|json!({"vertex":a.vertex,"raw_cf":a.raw_cf,"error_cf":a.error_cf}))})).collect::<Vec<_>>());
            o["functional"] = json!(fit.functional.map(functional));
        }
    }
    Ok(o)
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts
        .keys()
        .any(|k| !matches!(k.as_str(), "--input" | "--out"))
    {
        return Err("unexpected monitor-transfer option".into());
    }
    let q = serde_json::from_slice(&read_frozen(Path::new(required(opts, "--input")?))?)?;
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&issue(q)?)?,
    )
}
