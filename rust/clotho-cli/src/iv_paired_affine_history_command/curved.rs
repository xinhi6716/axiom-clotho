//! Three observed matched differences; H1 has an attained target, H2 does not.
use super::{transfer::timing, History, Point};
use crate::{create_file, iv_three_point_curvature_command::read_bounded_bytes, required, Result};
use clotho_core::{
    iv_affine_gain_target::{Band, Fraction},
    iv_paired_affine_history::{
        curved::{forecast, Witness},
        Reading,
    },
};
use serde::{de::IgnoredAny, Deserialize};
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Packet<Y, E> {
    schema: String,
    signal_unit: String,
    common_fixture_qualified: Option<bool>,
    matched_preparation_qualified: Option<bool>,
    matched_readout_qualified: Option<bool>,
    joint_signed_errors_qualified: Option<bool>,
    discrete_curvature_prespecified: Option<bool>,
    target_fixture_difference_qualified: Option<bool>,
    registered_tick: Option<i64>,
    issue_tick: Option<i64>,
    target_tick: Option<i64>,
    max_trigger_gap_ticks: Option<i64>,
    registered_delays: Option<Vec<i64>>,
    histories: Option<[History<Y, E>; 2]>,
    target_signed_error: Option<E>,
    curvature_band: Option<E>,
    target_fixture_difference: Option<E>,
}
fn cert(v: &Witness) -> Value {
    let prefix=v.prefix.iter().map(|r|json!({"h1_corrected_cf":r.h1_corrected_cf,
        "h2_corrected_cf":r.h2_corrected_cf,"h1_error_cf":r.h1_error_cf,"h2_error_cf":r.h2_error_cf})).collect::<Vec<_>>();
    json!({"differences_cf":v.differences_cf, "curvatures_cf":v.curvatures_cf,
        "prefix":prefix, "target_h1_corrected_cf":v.target_h1_corrected_cf,
        "target_h1_error_cf":v.target_h1_error_cf, "target_fixture_difference_cf":v.target_fixture_difference_cf,
        "target_h2_error_cf":v.target_h2_error_cf, "target_report_cf":v.target_report_cf})
}
fn evaluate(bytes: &[u8]) -> Result<Value> {
    // Audit labels and clocks with no deserialization of signed reading values.
    let gate: Packet<IgnoredAny, IgnoredAny> = serde_json::from_slice(bytes)?;
    if gate.schema != "clotho.iv-curvature-history-target-query.v1"
        || !matches!(gate.signal_unit.as_str(), "A" | "V")
    {
        return Err("expected curvature-history-target query, A or V".into());
    }
    if gate
        .histories
        .as_ref()
        .and_then(|h| h[1].points.as_ref())
        .map_or(false, |p| p.len() > 3)
    {
        return Err(
            "a target-bearing or extra H2 point is not a prospective 3-prefix query".into(),
        );
    }
    let empty = |s: &str, r: Option<&str>| {
        json!({"schema":"clotho.iv-curvature-history-target-result.v1",
        "signal_unit":gate.signal_unit,"status":s,"reason":r,"differential_cf":null,"target_report_cf":null,
        "latest_pair_target_report_cf":null,"affine_target_report_cf":null,"affine_control_status":null,"witnesses":null})
    };
    let hold = |s: &str| empty("hold", Some(s));
    if gate.discrete_curvature_prespecified != Some(true) || gate.curvature_band.is_none() {
        return Ok(hold("missing_independent_discrete_curvature_contract"));
    }
    if gate.target_fixture_difference_qualified != Some(true)
        || gate.target_fixture_difference.is_none()
    {
        return Ok(hold("unbounded_or_unqualified_target_only_fixture_change"));
    }
    if [
        gate.common_fixture_qualified,
        gate.matched_preparation_qualified,
        gate.matched_readout_qualified,
        gate.joint_signed_errors_qualified,
    ]
    .iter()
    .any(|v| *v != Some(true))
    {
        return Ok(hold("unqualified_transfer_or_signed_errors"));
    }
    let (reg, issue, target, age, t, h) = match (
        gate.registered_tick,
        gate.issue_tick,
        gate.target_tick,
        gate.max_trigger_gap_ticks,
        gate.registered_delays,
        gate.histories,
    ) {
        (Some(a), Some(b), Some(c), Some(d), Some(e), Some(f)) => (a, b, c, d, e, f),
        _ => return Ok(hold("incomplete_packet")),
    };
    if let Some(s) = timing(
        reg,
        issue,
        target,
        age,
        &t,
        &h,
        gate.target_signed_error.is_some(),
        4..=4,
    )? {
        return Ok(hold(s));
    }
    let ready: Packet<Fraction, Band> = serde_json::from_slice(bytes)?;
    let [a, b] = ready.histories.ok_or("missing histories")?;
    let read = |p: Point<Fraction, Band>| -> Result<Reading> {
        Ok(Reading {
            report: p.report.ok_or("missing report")?,
            signed_error: p.signed_error.ok_or("missing error")?,
        })
    };
    let mut h1 = a.points.ok_or("missing H1")?;
    let earlier = read(h1.pop().ok_or("missing earlier target")?)?;
    let pairs: Vec<_> = h1
        .into_iter()
        .zip(b.points.ok_or("missing H2")?)
        .map(|(a, b)| Ok([read(a)?, read(b)?]))
        .collect::<Result<_>>()?;
    let pairs: [[Reading; 2]; 3] = pairs
        .try_into()
        .map_err(|_| "expected three matched prefix pairs")?;
    let dates: [i64; 4] = t
        .try_into()
        .map_err(|_| "expected four registered delays")?;
    match forecast(
        dates,
        &pairs,
        &earlier,
        ready.target_signed_error.ok_or("missing target error")?,
        ready.curvature_band.ok_or("missing curvature band")?,
        ready
            .target_fixture_difference
            .ok_or("missing fixture band")?,
    )? {
        None => Ok(empty(
            "incompatible_prefix",
            Some("registered_curvature_inconsistent_with_attained_prefix"),
        )),
        Some(p) => {
            let mut out = empty("predicted", None);
            out["differential_cf"] = json!(p.differential_cf);
            out["target_report_cf"] = json!(p.target_report_cf);
            out["latest_pair_target_report_cf"] = json!(p.latest_pair_target_report_cf);
            out["affine_control_status"] = json!(if p.affine_target_report_cf.is_some() {
                "feasible"
            } else {
                "incompatible_prefix"
            });
            out["affine_target_report_cf"] = json!(p.affine_target_report_cf);
            out["witnesses"] = json!([cert(&p.witnesses[0]), cert(&p.witnesses[1])]);
            out["source_history_id"] = json!(a.history_id);
            out["forecast_history_id"] = json!(b.history_id);
            out["issue_tick"] = json!(issue);
            out["target_tick"] = json!(target);
            out["registered_delays"] = json!(dates);
            Ok(out)
        }
    }
}
pub(crate) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("unexpected curvature history target option".into());
    }
    let bytes = read_bounded_bytes(Path::new(required(opts, "--input")?))?;
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&evaluate(&bytes)?)?,
    )
}
