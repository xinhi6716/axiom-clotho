//! Two separately registered future mirror reads; owner, evidence and clock gates precede scoring.
use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::{
    iv_center_standard::same_fraction,
    iv_common_decay_contrast::{Band, Fraction},
    iv_mirror_standards::{self as core, Prepared},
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
    interior_ticks: [i64; 2],
    reference_ids: [String; 4],
    levels: [Fraction; 4],
    gain_band: Band,
    errors: [Band; 4],
    same_path_stable: bool,
    independent_standards: bool,
    attained_matched_anchors: bool,
    anchor_event_ticks: [i64; 2],
    anchor_received_ticks: [Option<i64>; 2],
    anchor_reports: [Option<Value>; 2],
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Read {
    reference_id: String,
    path: Route,
    signal_unit: String,
    event_tick: i64,
    received_tick: Option<i64>,
    qualified_independent_attainment: bool,
    achieved: Option<Value>,
    reported: Option<Value>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Reveal {
    schema: String,
    case_id: String,
    issue_sha256: String,
    score_tick: i64,
    reads: [Read; 2],
}
fn hash(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}
fn frozen(q: &Query, source: &[u8]) -> Result<(Value, Option<Prepared>)> {
    if q.schema != "clotho.iv-mirror-standards-query.v1"
        || !q.path.valid()
        || !valid_id(&q.case_id)
        || !matches!(q.signal_unit.as_str(), "A" | "V")
        || q.reference_ids.iter().any(|r| !valid_id(r))
        || q.reference_ids.iter().collect::<BTreeSet<_>>().len() != 4
    {
        return Err("require mirror schema, A or V, a registered route and four distinct physical reference IDs".into());
    }
    let mut o = json!({"schema":"clotho.iv-mirror-standards-issued.v1","case_id":q.case_id,"query_sha256":hash(source),
        "path":q.path,"signal_unit":q.signal_unit,"issue_tick":q.issue_tick,"reference_ids":q.reference_ids,
        "interior_ticks":q.interior_ticks,"status":null,"s_cf":null,"raw_pair_polygon_cf":null,"vertex_witnesses_cf":null});
    let [lo, hi] = q.valid_ticks;
    let [tm, tp] = q.interior_ticks;
    let why = if !q.same_path_stable || !q.independent_standards || !q.attained_matched_anchors {
        Some("hold_unqualified_anchors_or_common_path")
    } else if lo > hi
        || q.issue_tick >= tm
        || tm >= tp
        || tm < lo
        || tp > hi
        || q.anchor_event_ticks[0] == q.anchor_event_ticks[1]
        || q.anchor_event_ticks
            .iter()
            .any(|e| *e <= q.design_tick || *e < lo || *e > hi || *e >= q.issue_tick)
    {
        Some("hold_clock_or_validity")
    } else if q
        .anchor_event_ticks
        .iter()
        .zip(q.anchor_received_ticks)
        .any(|(e, r)| !matches!(r,Some(t) if *e<=t && t<q.issue_tick))
    {
        Some("hold_anchor_receipt")
    } else if q.anchor_reports.iter().any(Option::is_none) {
        Some("hold_missing_anchor")
    } else {
        None
    };
    if let Some(why) = why {
        o["status"] = json!(why);
        return Ok((o, None));
    }
    let get = |i: usize| serde_json::from_value(q.anchor_reports[i].clone().unwrap());
    let p = core::prepare(q.levels, q.gain_band, q.errors, [get(0)?, get(1)?])?;
    if let Some(p) = p {
        let v = p.issue();
        o["status"] = json!("issued");
        o["s_cf"] = json!(v.s_cf);
        o["raw_pair_polygon_cf"] = json!(v.raw_pair_polygon_cf);
        o["vertex_witnesses_cf"] = json!(v.vertex_witnesses_cf);
        Ok((o, Some(p)))
    } else {
        o["status"] = json!("incompatible_anchors_and_secant_gain");
        Ok((o, None))
    }
}
fn scored(q: &Query, p: &Prepared, issued: &[u8], r: Reveal) -> Result<Value> {
    if r.schema != "clotho.iv-mirror-standards-reveal.v1"
        || r.case_id != q.case_id
        || r.issue_sha256 != hash(issued)
        || (0..2).any(|i| r.reads[i].reference_id != q.reference_ids[i + 2])
    {
        return Err("mirror reveal is not bound to exact issue bytes, case and both registered reference IDs in order".into());
    }
    let mut o = json!({"schema":"clotho.iv-mirror-standards-scored.v1","case_id":q.case_id,"issue_sha256":r.issue_sha256,
        "status":null,"coefficient_polygon_cf":null,"vertex_witnesses_cf":null,"even_bounds_cf":null,"odd_bounds_cf":null,
        "affine_compatible":null,"quadratic_compatible":null,"odd_only_compatible":null,"separate_affine_compatible":null});
    let why = if r.reads.iter().any(|v| {
        v.path != q.path || v.signal_unit != q.signal_unit || !v.qualified_independent_attainment
    }) {
        Some("hold_unqualified_interior_or_path")
    } else if r.reads.iter().zip(q.interior_ticks).any(|(v, t)| {
        v.event_tick != t || !matches!(v.received_tick, Some(s) if t<=s && s<=r.score_tick)
    }) {
        Some("hold_interior_clock_or_receipt")
    } else if r
        .reads
        .iter()
        .any(|v| v.reported.is_none() || v.achieved.is_none())
    {
        Some("hold_missing_interior")
    } else {
        None
    };
    if let Some(why) = why {
        o["status"] = json!(why);
        return Ok(o);
    }
    for (i, v) in r.reads.iter().enumerate() {
        if !same_fraction(
            serde_json::from_value(v.achieved.clone().unwrap())?,
            q.levels[i + 2],
        )? {
            o["status"] = json!("hold_unmatched_achieved_level");
            return Ok(o);
        }
    }
    let [a, b] = r.reads;
    let s = p.score([
        serde_json::from_value(a.reported.unwrap())?,
        serde_json::from_value(b.reported.unwrap())?,
    ])?;
    o["status"] = json!(if s.affine_compatible {
        "affine_not_excluded"
    } else {
        "shared_affine_excluded"
    });
    o["coefficient_polygon_cf"] = json!(s.coefficient_polygon_cf);
    o["vertex_witnesses_cf"] = json!(s.vertex_witnesses_cf);
    o["even_bounds_cf"] = json!(s.even_bounds_cf);
    o["odd_bounds_cf"] = json!(s.odd_bounds_cf);
    o["affine_compatible"] = json!(s.affine_compatible);
    o["quadratic_compatible"] = json!(s.quadratic_compatible);
    o["odd_only_compatible"] = json!(s.odd_only_compatible);
    o["separate_affine_compatible"] = json!(s.separate_affine_compatible);
    Ok(o)
}
pub(super) fn run(cmd: &str, opts: &HashMap<String, String>) -> Result<()> {
    let score = cmd == "score-iv-mirror-standards";
    if opts.keys().any(|k| {
        !matches!(k.as_str(), "--input" | "--out")
            && !(score && matches!(k.as_str(), "--issue" | "--reveal"))
    }) {
        return Err("unexpected mirror-standards option for this phase".into());
    }
    let get = |k: &str| -> Result<Vec<u8>> { read_frozen(Path::new(required(opts, k)?)) };
    let qbytes = get("--input")?;
    let q: Query = serde_json::from_slice(&qbytes)?;
    let (issued, p) = frozen(&q, &qbytes)?;
    let output = if score {
        let ib = get("--issue")?;
        if ib != serde_json::to_vec(&issued)? {
            return Err("issued bytes differ from original endpoint-only replay".into());
        }
        let p = p.ok_or("cannot score a withheld mirror forecast")?;
        let r: Reveal = serde_json::from_slice(&get("--reveal")?)?;
        scored(&q, &p, &ib, r)?
    } else {
        issued
    };
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&output)?,
    )
}
