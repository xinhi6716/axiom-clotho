//! Match attained clock metadata before inspecting either history's readings.
pub(crate) mod transfer;
pub(crate) mod curved;

use super::{
    create_file, iv_square_transfer_command::valid_id,
    iv_three_point_curvature_command::read_bounded_bytes, required, Result,
};
use clotho_core::{
    iv_affine_gain_target::{Band, Fraction},
    iv_paired_affine_history::{audit, Reading},
};
use serde::{de::IgnoredAny, Deserialize};
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Packet<T, G, H> {
    schema: String,
    signal_unit: String,
    common_fixture_qualified: Option<bool>,
    matched_preparation_qualified: Option<bool>,
    matched_readout_qualified: Option<bool>,
    joint_signed_errors_qualified: Option<bool>,
    registered_tick: Option<T>,
    issue_tick: Option<T>,
    registered_delays: Option<G>,
    histories: Option<H>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct History<Y, E> {
    history_id: Option<String>,
    device_id: Option<String>,
    path_id: Option<String>,
    plane_id: Option<String>,
    reference_id: Option<String>,
    protocol_id: Option<String>,
    trigger_tick: Option<i64>,
    points: Option<Vec<Point<Y, E>>>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Point<Y, E> {
    acquired_tick: Option<i64>,
    received_tick: Option<i64>,
    report: Option<Y>,
    signed_error: Option<E>,
}
fn known(s: &Option<String>) -> bool {
    s.as_deref().map_or(false, |x| {
        valid_id(x)
            && !matches!(
                x.to_ascii_lowercase().as_str(),
                "?" | "na" | "n/a" | "none" | "unknown" | "unverified" | "missing"
            )
    })
}
fn same(a: &Option<String>, b: &Option<String>) -> bool {
    known(a) && a == b
}
fn timing(
    h: &[History<IgnoredAny, IgnoredAny>; 2],
    t: &[i64],
    reg: i64,
    issue: i64,
) -> Option<&'static str> {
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
        return Some("history_or_configuration_mismatch");
    }
    if !(3..=5).contains(&t.len()) || t[0] < 0 || t.windows(2).any(|w| w[0] >= w[1]) {
        return Some("unsupported_registered_delays");
    }
    let mut spans = [[0i64; 2]; 2];
    for (i, run) in h.iter().enumerate() {
        let (origin, points) = match (run.trigger_tick, run.points.as_ref()) {
            (Some(o), Some(p)) if p.len() == t.len() => (o, p),
            _ => return Some("incomplete_history_or_roster"),
        };
        if reg >= origin {
            return Some("late_registration");
        }
        spans[i][0] = origin;
        for (p, dt) in points.iter().zip(t) {
            let (at, receipt) = match (p.acquired_tick, p.received_tick) {
                (Some(at), Some(re)) => (at, re),
                _ => return Some("unavailable_acquisition_clock"),
            };
            if i128::from(at) - i128::from(origin) != i128::from(*dt) {
                return Some("unmatched_attained_delay");
            }
            if receipt < at || receipt >= issue {
                return Some("ineligible_receipt");
            }
            if p.report.is_none() || p.signed_error.is_none() {
                return Some("incomplete_read_or_error");
            }
            spans[i][1] = at;
        }
    }
    if spans[0][0] <= spans[1][1] && spans[1][0] <= spans[0][1] {
        return Some("overlapping_histories");
    }
    None
}
fn evaluate(bytes: &[u8]) -> Result<Value> {
    let gate: Packet<IgnoredAny, IgnoredAny, IgnoredAny> = serde_json::from_slice(bytes)?;
    if gate.schema != "clotho.iv-paired-affine-history-query.v1"
        || !matches!(gate.signal_unit.as_str(), "A" | "V")
    {
        return Err("expected paired-affine-history schema and A or V".into());
    }
    let result = |status: &str, reason: Option<&str>| {
        json!({
            "schema":"clotho.iv-paired-affine-history-result.v1","signal_unit":gate.signal_unit,
            "status":status,"reason":reason,"differences_cf":null,"affine_extra_cf":null,
            "constant_extra_cf":null,"adjacent_extra_cf":null,"tight_triple":null,"witness":null
        })
    };
    if [
        gate.common_fixture_qualified,
        gate.matched_preparation_qualified,
        gate.matched_readout_qualified,
        gate.joint_signed_errors_qualified,
    ]
    .iter()
    .any(|f| *f != Some(true))
    {
        return Ok(result("hold", Some("unqualified_pairing_or_signed_errors")));
    }
    type Timed = Packet<i64, Vec<i64>, [History<IgnoredAny, IgnoredAny>; 2]>;
    let g: Timed = serde_json::from_slice(bytes)?;
    let (delays, histories, reg, issue) = match (
        g.registered_delays,
        g.histories,
        g.registered_tick,
        g.issue_tick,
    ) {
        (Some(t), Some(h), Some(r), Some(i)) => (t, h, r, i),
        _ => return Ok(result("hold", Some("incomplete_packet"))),
    };
    if let Some(reason) = timing(&histories, &delays, reg, issue) {
        return Ok(result("hold", Some(reason)));
    }
    type Complete = Packet<i64, Vec<i64>, [History<Fraction, Band>; 2]>;
    let p: Complete = serde_json::from_slice(bytes)?;
    let [a, b] = p.histories.ok_or("missing pair")?;
    let read = |p: Point<Fraction, Band>| -> Result<Reading> {
        Ok(Reading {
            report: p.report.ok_or("missing report")?,
            signed_error: p.signed_error.ok_or("missing errors")?,
        })
    };
    let pairs: Vec<_> = a
        .points
        .ok_or("missing history")?
        .into_iter()
        .zip(b.points.ok_or("missing history")?)
        .map(|(a, b)| Ok([read(a)?, read(b)?]))
        .collect::<Result<_>>()?;
    let z = audit(&delays, &pairs)?;
    let mut out = result(
        if z.feasible {
            "compatible"
        } else {
            "affine_excluded"
        },
        None,
    );
    out["differences_cf"] = json!(z.differences_cf);
    out["affine_extra_cf"] = json!(z.affine_extra_cf);
    out["constant_extra_cf"] = json!(z.constant_extra_cf);
    out["adjacent_extra_cf"] = json!(z.adjacent_extra_cf);
    out["tight_triple"] = json!(z
        .tight_triple
        .map(|c| json!({"indices":c.indices,"middle_side":c.middle_side})));
    out["witness"] = json!({"offset_cf":z.offset_cf,"slope_cf":z.slope_cf,"line_cf":z.line_cf});
    Ok(out)
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("unexpected paired affine history option".into());
    }
    let bytes = read_bounded_bytes(Path::new(required(opts, "--input")?))?;
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&evaluate(&bytes)?)?,
    )
}
