//! Only registered achieved same-level standard reads can constrain a shared time drift.
use super::{
    iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id, required,
    ridge_inference::publish, Result,
};
use clotho_core::{
    iv_center_standard::same_fraction,
    iv_common_decay_contrast::{Band, Fraction},
    iv_repeat_drift::{self as core, Identification},
};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeSet, HashMap},
    path::Path,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Level {
    reference_id: String,
    level: Fraction,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Read {
    read_id: String,
    reference_id: String,
    path_id: Option<String>,
    clock_id: Option<String>,
    epoch_id: Option<String>,
    stimulus_unit: Option<String>,
    response_unit: Option<String>,
    event_tick: Option<i64>,
    received_tick: Option<i64>,
    #[serde(default)]
    independent_attainment: bool,
    achieved: Option<Fraction>,
    report: Option<Fraction>,
    error: Option<Band>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    path_id: Option<String>,
    clock_id: Option<String>,
    epoch_id: Option<String>,
    stimulus_unit: Option<String>,
    response_unit: Option<String>,
    anchor_tick: i64,
    registered_tick: i64,
    qualification_ready_tick: Option<i64>,
    issue_tick: i64,
    valid_ticks: [i64; 2],
    #[serde(default)]
    additive_affine_drift_qualified: bool,
    #[serde(default)]
    static_level_response_qualified: bool,
    #[serde(default)]
    cartesian_read_errors_qualified: bool,
    #[serde(default)]
    attained_ticks_exact_qualified: bool,
    levels: Vec<Level>,
    reads: Vec<Read>,
}
fn witness(w: &core::Witness) -> Value {
    json!({"slope_cf":w.slope_cf,"intercepts_cf":w.intercepts_cf,"read_errors_cf":w.read_errors_cf})
}
fn bound(b: &core::Bound) -> Value {
    json!({"value_cf":b.value_cf,"read_pair":b.read_pair})
}
fn process(q: Query, raw: &[u8]) -> Result<Value> {
    let mut level_ids = BTreeSet::new();
    let mut read_ids = BTreeSet::new();
    if q.schema != "clotho.iv-repeat-drift-query.v1"
        || !(1..=32).contains(&q.levels.len())
        || !(1..=128).contains(&q.reads.len())
        || q.levels.iter().any(|l| {
            !valid_id(&l.reference_id)
                || !level_ids.insert(l.reference_id.as_str())
                || l.level[1] <= 0
        })
        || q.reads.iter().any(|r| {
            !valid_id(&r.read_id)
                || !read_ids.insert(r.read_id.as_str())
                || !level_ids.contains(r.reference_id.as_str())
        })
    {
        return Err(
            "require repeat drift schema, unique reference/read IDs and registered bounded roster"
                .into(),
        );
    }
    for (i, l) in q.levels.iter().enumerate() {
        for r in &q.levels[i + 1..] {
            if same_fraction(l.level, r.level)? {
                return Err("each physical calibrated level must appear once in the roster".into());
            }
        }
    }
    let route_ids = [
        q.path_id.as_deref(),
        q.clock_id.as_deref(),
        q.epoch_id.as_deref(),
    ];
    if route_ids.iter().flatten().any(|s| !valid_id(s)) {
        return Err("malformed route/clock/epoch id".into());
    }
    let unit = |s: Option<&str>| matches!(s, Some("V" | "A" | "mV" | "mA" | "uV" | "uA"));
    let refs: Vec<_> = q.levels.iter().map(|l| &l.reference_id).collect();
    let mut out = json!({"schema":"clotho.iv-repeat-drift-result.v1","input_sha256":format!("{:x}",Sha256::digest(raw)),
    "path_id":q.path_id,"clock_id":q.clock_id,"epoch_id":q.epoch_id,"stimulus_unit":q.stimulus_unit,"response_unit":q.response_unit,
    "rate_time_unit":"clock_tick","anchor_tick":q.anchor_tick,"issue_tick":q.issue_tick,"valid_ticks":q.valid_ticks,
    "reference_ids":refs,"levels":q.levels.iter().map(|v|v.level).collect::<Vec<_>>(),
    "read_ids":q.reads.iter().map(|r|&r.read_id).collect::<Vec<_>>(),"status":null,"result":null});
    let [from, through] = q.valid_ticks;
    let hold=if !q.attained_ticks_exact_qualified || !q.additive_affine_drift_qualified ||!q.static_level_response_qualified ||!q.cartesian_read_errors_qualified {
    Some("hold_unqualified_transfer_or_errors")
 } else if route_ids.iter().any(Option::is_none)||!unit(q.stimulus_unit.as_deref())||!unit(q.response_unit.as_deref())||
     q.reads.iter().any(|r|r.path_id!=q.path_id ||r.clock_id!=q.clock_id ||r.epoch_id!=q.epoch_id ||
         r.stimulus_unit!=q.stimulus_unit ||r.response_unit!=q.response_unit ||!r.independent_attainment){
    Some("hold_unqualified_route_epoch_or_attainment")
 } else if from>through ||q.anchor_tick<from||q.anchor_tick>through||q.registered_tick>=q.issue_tick||
     q.issue_tick<from||q.issue_tick>through||!matches!(q.qualification_ready_tick,Some(s) if q.registered_tick<=s && s<q.issue_tick)||
     q.reads.iter().any(|r|!matches!((r.event_tick,r.received_tick),(Some(t),Some(s)) if q.registered_tick<t && from<=t && t<=through && t<=s && s<q.issue_tick)){
    Some("hold_clock_or_validity")
 } else if q.reads.iter().any(|r|r.achieved.is_none()||r.report.is_none()||r.error.is_none())||
           q.levels.iter().any(|l|!q.reads.iter().any(|r|r.reference_id==l.reference_id)){
    Some("hold_missing_standard")
 }else{None};
    if let Some(s) = hold {
        out["status"] = json!(s);
        return Ok(out);
    }
    // One exact acquisition instant on a scalar physical path cannot carry
    // two different attained stimuli. Two independent observations of the
    // same level at one instant can still check mutual consistency.
    if q.reads.iter().enumerate().any(|(i, r)| {
        q.reads[i + 1..]
            .iter()
            .any(|s| r.event_tick == s.event_tick && r.reference_id != s.reference_id)
    }) {
        out["status"] = json!("hold_conflicting_simultaneous_levels");
        return Ok(out);
    }
    let mut rows = Vec::with_capacity(q.reads.len());
    for r in &q.reads {
        let i = q
            .levels
            .iter()
            .position(|l| l.reference_id == r.reference_id)
            .unwrap();
        if !same_fraction(r.achieved.unwrap(), q.levels[i].level)? {
            out["status"] = json!("hold_unmatched_achieved_level");
            return Ok(out);
        }
        rows.push(core::Read {
            level: i,
            tick: r.event_tick.unwrap(),
            report: r.report.unwrap(),
            error: r.error.unwrap(),
        });
    }
    let (s, result) = match core::identify(q.levels.len(), q.anchor_tick, &rows)? {
        Identification::Bounded {
            lower,
            upper,
            witnesses,
        } => (
            "identified",
            json!({"slope_cf":[lower.value_cf,upper.value_cf],
       "active_pairs":[lower.read_pair,upper.read_pair],"witnesses":witnesses.iter().map(witness).collect::<Vec<_>>()}),
        ),
        Identification::AllSlopes {
            base,
            intercept_direction_cf,
        } => (
            "unbounded",
            json!({"slope_cf":null,"set":"all_real",
       "base":witness(&base),"intercept_direction_cf":intercept_direction_cf}),
        ),
        Identification::DisjointAtTick { read_pair } => (
            "inconsistent",
            json!({"slope_cf":null,"conflict":"same_tick_disjoint","read_pair":read_pair}),
        ),
        Identification::CrossingBounds { lower, upper } => (
            "inconsistent",
            json!({"slope_cf":null,"conflict":"lower_above_upper",
       "lower":bound(&lower),"upper":bound(&upper)}),
        ),
    };
    out["status"] = json!(s);
    out["result"] = result;
    Ok(out)
}
// Replay the actual identification, not caller-supplied endpoints.
pub(super) fn replay(raw: &[u8]) -> Result<Value> {
    process(serde_json::from_slice(raw)?, raw)
}
pub(super) fn run(o: &HashMap<String, String>) -> Result<()> {
    if o.keys().any(|k| !matches!(k.as_str(), "--input" | "--out")) {
        return Err("unexpected repeat-drift option".into());
    }
    let raw = read_frozen(Path::new(required(o, "--input")?))?;
    let out = replay(&raw)?;
    publish(Path::new(required(o, "--out")?), &serde_json::to_vec(&out)?)
}
