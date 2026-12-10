//! Archive a matched two-history, two-attained-time additive fixture contrast.
//! Unqualified or post-cutoff payloads never enter an archive or checksum.
use super::{
    create_file,
    iv_square_transfer_command::valid_id,
    iv_three_point_curvature_command::{number, read_query_bytes},
    required, Result,
};
use clotho_core::iv_history_fixture_contrast::{
    bound_qualified_history_fixture_contrast, history_clock_hold, HistoryClock, HistoryContrast,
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
    cutoff_at_s: Option<Value>,
    matched_triggers_qualified: Option<bool>,
    matched_point_probe_qualified: Option<bool>,
    matched_preparation_qualified: Option<bool>,
    additive_reference_qualified: Option<bool>,
    joint_hard_bands_qualified: Option<bool>,
    histories: [History; 2],
    fixture: Option<Fixture>,
    unlinked_control: Option<Control>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct History {
    history_id: Option<String>,
    device_id: Option<String>,
    plane_id: Option<String>,
    path_id: Option<String>,
    reference_id: Option<String>,
    probe_protocol_id: Option<String>,
    trigger_at_s: Option<Value>,
    points: [Point; 2],
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Point {
    acquired_at_s: Option<Value>,
    available_at_s: Option<Value>,
    band: Option<Value>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Fixture {
    independent_qualified: Option<bool>,
    available_at_s: Option<Value>,
    differential_change: Option<Value>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Control {
    independent_qualified: Option<bool>,
    available_at_s: Option<Value>,
    history_changes: Option<Value>,
}
fn known(v: Option<&str>) -> bool {
    v.map_or(false, |s| {
        valid_id(s)
            && !matches!(
                s.to_ascii_lowercase().as_str(),
                "unknown" | "unverified" | "n/a" | "na" | "?"
            )
    })
}
fn same(a: &Option<String>, b: &Option<String>) -> bool {
    known(a.as_deref()) && a == b
}
fn time(v: &Option<Value>) -> Result<Option<f64>> {
    v.as_ref().map(number).transpose()
}
fn clock(h: &History) -> Result<HistoryClock> {
    Ok(HistoryClock {
        trigger_at_s: time(&h.trigger_at_s)?,
        acquired_at_s: [
            time(&h.points[0].acquired_at_s)?,
            time(&h.points[1].acquired_at_s)?,
        ],
        available_at_s: [
            time(&h.points[0].available_at_s)?,
            time(&h.points[1].available_at_s)?,
        ],
    })
}
fn hard(v: &Value) -> Result<[f64; 2]> {
    let a = v
        .as_array()
        .filter(|p| p.len() == 2)
        .ok_or("Expected two hard endpoints")?;
    let b = [number(&a[0])?, number(&a[1])?];
    if b[0] > b[1] {
        return Err("Reversed hard endpoints".into());
    }
    Ok(b)
}

fn certificate(q: &Query) -> Result<HistoryContrast> {
    if [
        q.matched_triggers_qualified,
        q.matched_point_probe_qualified,
        q.matched_preparation_qualified,
        q.additive_reference_qualified,
        q.joint_hard_bands_qualified,
    ]
    .iter()
    .any(|&v| v != Some(true))
    {
        return Ok(HistoryContrast::hold(
            "hold_unqualified_matching_or_readout",
        ));
    }
    let [a, b] = &q.histories;
    if !(known(a.history_id.as_deref())
        && known(b.history_id.as_deref())
        && a.history_id != b.history_id
        && same(&a.device_id, &b.device_id)
        && same(&a.plane_id, &b.plane_id)
        && same(&a.path_id, &b.path_id)
        && same(&a.reference_id, &b.reference_id)
        && same(&a.probe_protocol_id, &b.probe_protocol_id))
    {
        return Ok(HistoryContrast::hold(
            "hold_history_identity_or_configuration",
        ));
    }
    let f = match &q.fixture {
        Some(f) if f.independent_qualified == Some(true) && f.differential_change.is_some() => f,
        _ => {
            return Ok(HistoryContrast::hold(
                "hold_unqualified_differential_fixture_change",
            ))
        }
    };
    let cutoff = match time(&q.cutoff_at_s)? {
        Some(c) => c,
        None => return Ok(HistoryContrast::hold("hold_missing_cutoff")),
    };
    let clocks = [clock(a)?, clock(b)?];
    if let Some(reason) = history_clock_hold(&clocks, cutoff)? {
        return Ok(HistoryContrast::hold(reason));
    }
    // Both clock origins are present when the timing check succeeds.
    let earliest = clocks[0]
        .trigger_at_s
        .unwrap()
        .min(clocks[1].trigger_at_s.unwrap());
    if !time(&f.available_at_s)?.map_or(false, |t| t < earliest) {
        return Ok(HistoryContrast::hold(
            "hold_fixture_not_available_before_histories",
        ));
    }
    if q.histories
        .iter()
        .any(|h| h.points.iter().any(|p| p.band.is_none()))
    {
        return Ok(HistoryContrast::hold("hold_missing_measured_band"));
    }
    let mut bands = [[[0.; 2]; 2]; 2];
    for (i, h) in q.histories.iter().enumerate() {
        for (j, p) in h.points.iter().enumerate() {
            bands[i][j] = hard(p.band.as_ref().unwrap())?;
        }
    }
    let linked = hard(f.differential_change.as_ref().unwrap())?;
    let mut unlinked = None;
    if let Some(c) = &q.unlinked_control {
        if c.independent_qualified == Some(true)
            && time(&c.available_at_s)?.map_or(false, |t| t < earliest)
        {
            if let Some(w) = &c.history_changes {
                let v = w
                    .as_array()
                    .filter(|x| x.len() == 2)
                    .ok_or("Expected two fixture-change marginals")?;
                unlinked = Some([hard(&v[0])?, hard(&v[1])?]);
            }
        }
    }
    Ok(bound_qualified_history_fixture_contrast(
        bands, linked, unlinked,
    )?)
}

fn issue(q: Query) -> Result<Value> {
    if q.schema != "clotho.iv-history-fixture-contrast-query.v1"
        || !valid_id(&q.case_id)
        || !matches!(q.signal_unit.as_str(), "A" | "V")
    {
        return Err("Expected history-fixture schema, case ID and A or V".into());
    }
    let z = certificate(&q)?;
    Ok(
        json!({"schema":"clotho.iv-history-fixture-contrast-bounded.v1","case_id":q.case_id,"signal_unit":q.signal_unit,
        "status":z.status,"decision":z.decision,"observed_contrast_cf":z.observed_contrast_cf,
        "effective_fixture_contrast_cf":z.effective_fixture_contrast_cf,"adjusted_contrast_cf":z.adjusted_contrast_cf,
        "unlinked_fixture_contrast_cf":z.unlinked_fixture_contrast_cf,
        "unlinked_adjusted_contrast_cf":z.unlinked_adjusted_contrast_cf,"strict_gain":z.strict_gain,
        "scope":"Retrospective signed change(H2) minus change(H1), corrected only for an externally qualified additive fixture contrast at the same attained probe delays. Strict sign excludes zero for this adjusted terminal observable, not intrinsic memory, mechanism, causation or predictive gain. Closed bands; signed exact continued fractions with binary terms."}),
    )
}

pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("Unknown matched history contrast option".into());
    }
    let q = serde_json::from_slice(&read_query_bytes(Path::new(required(opts, "--input")?))?)?;
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&issue(q)?)?,
    )
}
