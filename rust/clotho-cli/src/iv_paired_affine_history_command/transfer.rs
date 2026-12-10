//! H1 attained target is legally available; an H2 target report is not an input.
use super::{known, same, History, Point};
use crate::{create_file, iv_three_point_curvature_command::read_bounded_bytes, required, Result};
use clotho_core::{
    iv_affine_gain_target::{Band, Fraction},
    iv_paired_affine_history::{
        transfer::{forecast, Outcome, Witness},
        Reading,
    },
};
use serde::{de::IgnoredAny, Deserialize};
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Packet<T, G, H, E> {
    schema: String,
    signal_unit: String,
    common_fixture_qualified: Option<bool>,
    matched_preparation_qualified: Option<bool>,
    matched_readout_qualified: Option<bool>,
    joint_signed_errors_qualified: Option<bool>,
    affine_transfer_prespecified: Option<bool>,
    registered_tick: Option<T>,
    issue_tick: Option<T>,
    target_tick: Option<T>,
    max_trigger_gap_ticks: Option<T>,
    registered_delays: Option<G>,
    histories: Option<H>,
    target_signed_error: Option<E>,
}
fn cert(v: &Witness) -> Value {
    let prefix=v.prefix.iter().map(|r|json!({"h1_corrected_cf":r.h1_corrected_cf,
        "h2_corrected_cf":r.h2_corrected_cf,"h1_error_cf":r.h1_error_cf,"h2_error_cf":r.h2_error_cf})).collect::<Vec<_>>();
    json!({"offset_cf":v.offset_cf,"slope_cf":v.slope_cf,"prefix":prefix,
        "target_h1_error_cf":v.target_h1_error_cf,"target_h1_corrected_cf":v.target_h1_corrected_cf,
        "differential_cf":v.differential_cf,"target_h2_error_cf":v.target_h2_error_cf,"target_report_cf":v.target_report_cf})
}
/// Both history-target experiments use identical acquisition and label gates.
/// Measurements are still IgnoredAny and the future error contract is presence-only.
pub(super) fn timing(
    reg: i64,
    issue: i64,
    target: i64,
    age: i64,
    t: &[i64],
    h: &[History<IgnoredAny, IgnoredAny>; 2],
    has_future_error: bool,
    counts: std::ops::RangeInclusive<usize>,
) -> Result<Option<&'static str>> {
    if !counts.contains(&t.len()) || t[0] < 0 || t.windows(2).any(|v| v[0] >= v[1]) {
        return Ok(Some("unsupported_registered_delays"));
    }
    let [a, b] = h;
    if !known(&a.history_id)
        || !known(&b.history_id)
        || a.history_id == b.history_id
        || !same(&a.device_id, &b.device_id)
        || !same(&a.path_id, &b.path_id)
        || !same(&a.plane_id, &b.plane_id)
        || !same(&a.reference_id, &b.reference_id)
        || !same(&a.protocol_id, &b.protocol_id)
    {
        return Ok(Some("history_or_configuration_mismatch"));
    }
    let (a0, b0) = match (a.trigger_tick, b.trigger_tick) {
        (Some(x), Some(y)) => (x, y),
        _ => return Ok(Some("missing_trigger")),
    };
    if age < 0 {
        return Err("maximum trigger gap must be nonnegative".into());
    }
    let gap = i128::from(b0) - i128::from(a0);
    if reg >= a0 || gap <= 0 || i128::from(a0) + i128::from(*t.last().unwrap()) >= i128::from(b0) {
        return Ok(Some("unregistered_or_overlapping_histories"));
    }
    if gap > i128::from(age) {
        return Ok(Some("source_history_too_old"));
    }
    if i128::from(target) - i128::from(b0) != i128::from(*t.last().unwrap()) || issue >= target {
        return Ok(Some("future_target_not_attainable_at_registered_delay"));
    }
    if !has_future_error {
        return Ok(Some("missing_future_error_contract"));
    }
    for (idx, run) in h.iter().enumerate() {
        let want = t.len() - idx;
        let points = match run.points.as_ref() {
            Some(p) => p,
            None => return Ok(Some("incomplete_history")),
        };
        if idx == 1 && points.len() > want {
            return Err("a target-bearing second history is not a prospective query".into());
        }
        if points.len() != want {
            return Ok(Some("incomplete_history"));
        }
        let origin = if idx == 0 { a0 } else { b0 };
        let deadline = if idx == 0 { b0 } else { issue };
        for (p, delay) in points.iter().zip(t) {
            let (at, received) = match (p.acquired_tick, p.received_tick) {
                (Some(x), Some(y)) => (x, y),
                _ => return Ok(Some("missing_acquisition_clock")),
            };
            if i128::from(at) - i128::from(origin) != i128::from(*delay) {
                return Ok(Some("unmatched_attained_delay"));
            }
            if received < at || received >= deadline {
                return Ok(Some("ineligible_receipt"));
            }
            if p.report.is_none() || p.signed_error.is_none() {
                return Ok(Some("missing_read_or_error"));
            }
        }
    }
    Ok(None)
}
fn evaluate(bytes: &[u8]) -> Result<Value> {
    type Gate = Packet<IgnoredAny, IgnoredAny, IgnoredAny, IgnoredAny>;
    let gate: Gate = serde_json::from_slice(bytes)?;
    if gate.schema != "clotho.iv-paired-history-target-query.v1"
        || !matches!(gate.signal_unit.as_str(), "A" | "V")
    {
        return Err("expected paired-history-target query and signal unit A or V".into());
    }
    let empty = |status: &str, reason: Option<&str>| {
        json!({"schema":"clotho.iv-paired-history-target-result.v1",
        "signal_unit":gate.signal_unit,"status":status,"reason":reason,"differential_cf":null,
        "target_report_cf":null,"latest_pair_target_report_cf":null,"witnesses":null})
    };
    let hold = |reason: &str| empty("hold", Some(reason));
    if [
        gate.common_fixture_qualified,
        gate.matched_preparation_qualified,
        gate.matched_readout_qualified,
        gate.joint_signed_errors_qualified,
        gate.affine_transfer_prespecified,
    ]
    .iter()
    .any(|x| *x != Some(true))
    {
        return Ok(hold("unqualified_transfer_or_prespecification"));
    }
    type Timed = Packet<i64, Vec<i64>, [History<IgnoredAny, IgnoredAny>; 2], IgnoredAny>;
    let g: Timed = serde_json::from_slice(bytes)?;
    let (reg, issue, target, age, t, h) = match (
        g.registered_tick,
        g.issue_tick,
        g.target_tick,
        g.max_trigger_gap_ticks,
        g.registered_delays,
        g.histories,
    ) {
        (Some(a), Some(b), Some(c), Some(d), Some(e), Some(f)) => (a, b, c, d, e, f),
        _ => return Ok(hold("incomplete_packet")),
    };
    if let Some(reason) = timing(
        reg,
        issue,
        target,
        age,
        &t,
        &h,
        g.target_signed_error.is_some(),
        3..=6,
    )? {
        return Ok(hold(reason));
    }
    type Ready = Packet<i64, Vec<i64>, [History<Fraction, Band>; 2], Band>;
    let ready: Ready = serde_json::from_slice(bytes)?;
    let [a, b] = ready.histories.ok_or("missing histories")?;
    let read = |p: Point<Fraction, Band>| -> Result<Reading> {
        Ok(Reading {
            report: p.report.ok_or("missing report")?,
            signed_error: p.signed_error.ok_or("missing error")?,
        })
    };
    let mut first = a.points.ok_or("missing H1")?;
    let first_target = read(first.pop().ok_or("missing earlier target")?)?;
    let pairs: Vec<_> = first
        .into_iter()
        .zip(b.points.ok_or("missing H2 prefix")?)
        .map(|(x, y)| Ok([read(x)?, read(y)?]))
        .collect::<Result<_>>()?;
    let z = forecast(
        &t[..t.len() - 1],
        &pairs,
        *t.last().unwrap(),
        &first_target,
        ready
            .target_signed_error
            .ok_or("missing future error contract")?,
    )?;
    match z {
        Outcome::IncompatiblePrefix => Ok(empty(
            "incompatible_prefix",
            Some("no_affine_differential_fits_all_attained_prefix"),
        )),
        Outcome::Predicted(p) => {
            let mut out = empty("predicted", None);
            out["differential_cf"] = json!(p.differential_cf);
            out["target_report_cf"] = json!(p.target_report_cf);
            out["latest_pair_target_report_cf"] = json!(p.latest_pair_target_report_cf);
            out["witnesses"] = json!([cert(&p.witnesses[0]), cert(&p.witnesses[1])]);
            out["source_history_id"] = json!(a.history_id);
            out["forecast_history_id"] = json!(b.history_id);
            out["issue_tick"] = json!(issue);
            out["target_tick"] = json!(target);
            out["registered_delays"] = json!(t);
            Ok(out)
        }
    }
}
pub(crate) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("unexpected paired history target option".into());
    }
    let bytes = read_bounded_bytes(Path::new(required(opts, "--input")?))?;
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&evaluate(&bytes)?)?,
    )
}
