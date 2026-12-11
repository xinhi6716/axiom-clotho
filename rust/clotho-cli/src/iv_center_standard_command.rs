//! Registered endpoint-only issue; no center report is accepted until scoring.
use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::{
    iv_center_standard::{self as core, Prepared, Witness},
    iv_common_decay_contrast::{Band, Fraction},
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
struct Route {
    monitor_id: String,
    plane_id: String,
    range_id: String,
    setup_id: String,
}
impl Route {
    fn valid(&self) -> bool {
        [
            &self.monitor_id,
            &self.plane_id,
            &self.range_id,
            &self.setup_id,
        ]
        .into_iter()
        .all(|s| valid_id(s))
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    case_id: String,
    path: Route,
    signal_unit: String,
    design_tick: i64,
    valid_ticks: [i64; 2],
    issue_tick: i64,
    center_tick: i64,
    reference_ids: [String; 3],
    levels: [Fraction; 3],
    gain_band: Band,
    errors: [Band; 3],
    independent_standards: bool,
    attained_matched_anchors: bool,
    anchor_event_ticks: [i64; 2],
    anchor_received_ticks: [Option<i64>; 2],
    anchor_reports: [Option<Value>; 2],
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Reveal {
    schema: String,
    case_id: String,
    path: Route,
    signal_unit: String,
    reference_id: String,
    issue_sha256: String,
    event_tick: i64,
    received_tick: Option<i64>,
    score_tick: i64,
    qualified_independent_attainment: bool,
    achieved: Option<Value>,
    reported: Option<Value>,
}
fn hash(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}
fn witness(w: Witness) -> Value {
    json!({"a_cf":w.a_cf,"d_cf":w.d_cf,"bow_cf":w.bow_cf,"errors_cf":w.errors_cf})
}
fn frozen(q: &Query, source: &[u8]) -> Result<(Value, Option<Prepared>)> {
    if q.schema != "clotho.iv-center-standard-query.v1"
        || !q.path.valid()
        || !valid_id(&q.case_id)
        || !matches!(q.signal_unit.as_str(), "A" | "V")
        || q.reference_ids.iter().any(|i| !valid_id(i))
        || q.reference_ids.iter().collect::<BTreeSet<_>>().len() != 3
    {
        return Err(
            "require exact schema, A or V, route and three distinct physical reference IDs".into(),
        );
    }
    let mut o = json!({"schema":"clotho.iv-center-standard-issued.v1","query_sha256":hash(source),"case_id":q.case_id,
        "path":q.path,"signal_unit":q.signal_unit,"reference_ids":q.reference_ids,"issue_tick":q.issue_tick,"center_tick":q.center_tick,
        "status":null,"normalized_t_cf":null,"bow_shape_cf":null,"raw_cf":null,"endpoint_witnesses":null});
    let [lo, hi] = q.valid_ticks;
    let why = if !q.independent_standards || !q.attained_matched_anchors {
        Some("hold_unqualified_anchors")
    } else if lo > hi
        || q.issue_tick >= q.center_tick
        || q.center_tick < lo
        || q.center_tick > hi
        || q.anchor_event_ticks
            .iter()
            .any(|e| *e <= q.design_tick || *e < lo || *e > hi || *e > q.issue_tick)
    {
        Some("hold_clock_or_validity")
    } else if q
        .anchor_event_ticks
        .iter()
        .zip(q.anchor_received_ticks)
        .any(|(e, r)| !matches!(r,Some(t) if *e<=t && t<=q.issue_tick))
    {
        Some("hold_anchor_receipt")
    } else if q.anchor_reports.iter().any(Option::is_none) {
        Some("hold_missing_report")
    } else {
        None
    };
    if let Some(s) = why {
        o["status"] = json!(s);
        return Ok((o, None));
    }
    let get = |k: usize| serde_json::from_value(q.anchor_reports[k].as_ref().unwrap().clone());
    let p = core::prepare(q.levels, q.gain_band, q.errors, [get(0)?, get(1)?])?;
    if let Some(p) = p {
        let v = p.issue();
        o["status"] = json!("issued");
        o["normalized_t_cf"] = json!(v.t_cf);
        o["bow_shape_cf"] = json!(v.shape_cf);
        o["raw_cf"] = json!(v.raw_cf);
        o["endpoint_witnesses"] = json!(v.witnesses.map(witness));
        Ok((o, Some(p)))
    } else {
        o["status"] = json!("incompatible_anchors_and_secant_gain");
        Ok((o, None))
    }
}
fn scored(q: &Query, p: &Prepared, b: &[u8], r: Reveal) -> Result<Value> {
    if r.schema != "clotho.iv-center-standard-reveal.v1"
        || r.issue_sha256 != hash(b)
        || r.case_id != q.case_id
        || r.reference_id != q.reference_ids[2]
    {
        return Err("center reveal is not bound to original issue, case and reference".into());
    }
    let mut o = json!({"schema":"clotho.iv-center-standard-scored.v1","case_id":q.case_id,"reference_id":r.reference_id,
        "issue_sha256":r.issue_sha256,"status":null,"gap_cf":null,"unrestricted_bow_cf":null,"monotone_bow_cf":null,"monotone_witnesses":null});
    let why = if r.path != q.path
        || r.signal_unit != q.signal_unit
        || !r.qualified_independent_attainment
    {
        Some("hold_unqualified_center_path")
    } else if r.event_tick != q.center_tick
        || !matches!(r.received_tick,Some(t) if r.event_tick<=t && t<=r.score_tick)
    {
        Some("hold_center_clock_or_receipt")
    } else if r.reported.is_none() || r.achieved.is_none() {
        Some("hold_missing_center")
    } else {
        None
    };
    if let Some(s) = why {
        o["status"] = json!(s);
        return Ok(o);
    }
    if !core::same_fraction(serde_json::from_value(r.achieved.unwrap())?, q.levels[2])? {
        o["status"] = json!("hold_unmatched_achieved_level");
        return Ok(o);
    }
    let s = p.score(serde_json::from_value(r.reported.unwrap())?)?;
    o["status"] = json!(match s.direction {
        1 => "affine_excluded_above",
        -1 => "affine_excluded_below",
        _ => "affine_not_excluded",
    });
    o["gap_cf"] = json!(s.gap_cf);
    o["unrestricted_bow_cf"] = json!(s.unrestricted_bow_cf);
    if let Some((x, w)) = s.monotone {
        o["monotone_bow_cf"] = json!(x);
        o["monotone_witnesses"] = json!(w.map(witness))
    };
    Ok(o)
}
pub(super) fn run(cmd: &str, o: &HashMap<String, String>) -> Result<()> {
    let score = cmd == "score-iv-center-standard";
    if o.keys().any(|k| {
        !matches!(k.as_str(), "--input" | "--out")
            && !(score && matches!(k.as_str(), "--reveal" | "--issue"))
    }) {
        return Err("unexpected center-standard option for this operation".into());
    }
    let get = |k: &str| -> Result<Vec<u8>> { read_frozen(Path::new(required(o, k)?)) };
    let source = get("--input")?;
    let q: Query = serde_json::from_slice(&source)?;
    let (expected, p) = frozen(&q, &source)?;
    let output = if score {
        let issued = get("--issue")?;
        if serde_json::from_slice::<Value>(&issued)? != expected {
            return Err("issue differs from frozen endpoint-only replay".into());
        }
        let p = p.ok_or("cannot score a withheld center prediction")?;
        scored(&q, &p, &issued, serde_json::from_slice(&get("--reveal")?)?)?
    } else {
        expected
    };
    create_file(
        Path::new(required(o, "--out")?),
        &serde_json::to_vec(&output)?,
    )
}
