//! Score externally registered forecasts, not a post-hoc choice of a common
//! offset. The two input byte digests and independent clocks are separate.
use super::{create_file, iv_three_point_curvature_command::read_bounded_bytes, required, Result};
use clotho_core::{
    iv_affine_gain_target::{Band, Fraction},
    iv_shared_offset_loss::{compare, Row, Witness},
};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    path::Path,
};

const PLAN: &str = "clotho.iv-shared-offset-loss-plan.v1";
const SEAL: &str = "clotho.iv-shared-offset-loss-seal.v1";
const HELD: &str = "clotho.iv-shared-offset-loss-held.v1";
const RECEIPT: &str = "clotho.iv-shared-offset-loss-receipt.v1";
const RESULT: &str = "clotho.iv-shared-offset-loss-result.v1";
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    schema: String,
    slot_id: String,
    route: String,
    clock: String,
    unit: String,
    baseline_id: String,
    candidate_id: String,
    alpha: Fraction,
    offset: Band,
    law_registered: Option<i64>,
    shared_law_qualified: bool,
    same_inputs_qualified: bool,
    rows: Vec<Planned>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Planned {
    id: String,
    device: String,
    group: String,
    shared_input_sha256: String,
    ready: Option<i64>,
    target: [i64; 2],
    loading: Fraction,
    baseline: Band,
    candidate: Band,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Seal {
    schema: String,
    slot_id: String,
    clock: String,
    attestor: String,
    plan_sha256: String,
    issued: Option<i64>,
    independent: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Held {
    schema: String,
    slot_id: String,
    route: String,
    clock: String,
    unit: String,
    recorder: String,
    rows: Vec<Observed>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Observed {
    id: String,
    device: String,
    group: String,
    acquired: Option<i64>,
    available: Option<i64>,
    anchor: Option<Value>,
    qualified: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Receipt {
    schema: String,
    slot_id: String,
    clock: String,
    attestor: String,
    held_sha256: String,
    logged: Option<i64>,
    independent: bool,
}

fn id(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && s.bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"_-.".contains(&c))
}
fn dig(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}
fn hash(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}
fn read(o: &HashMap<String, String>, k: &str) -> Result<Vec<u8>> {
    read_bounded_bytes(Path::new(required(o, k)?))
}
fn witness(w: &Witness) -> Value {
    json!({"offset_cf":w.offset_cf,"truths_cf":w.truths_cf,"advantage_cf":w.advantage_cf})
}
fn compute(o: &HashMap<String, String>) -> Result<Value> {
    let raw = read(o, "--plan")?;
    let s: Seal = serde_json::from_slice(&read(o, "--seal")?)?;
    let plan_hash = hash(&raw);
    if s.schema != SEAL || s.plan_sha256 != plan_hash {
        return Err("invalid plan seal schema or byte digest".into());
    }
    let p: Plan = serde_json::from_slice(&raw)?;
    if p.schema != PLAN
        || p.rows.is_empty()
        || p.rows.len() > 64
        || !matches!(
            p.unit.as_str(),
            "A" | "mA" | "uA" | "nA" | "pA" | "V" | "mV" | "W" | "mW" | "uW" | "nW"
        )
        || [
            &p.slot_id,
            &p.route,
            &p.clock,
            &p.baseline_id,
            &p.candidate_id,
            &s.slot_id,
            &s.clock,
            &s.attestor,
        ]
        .iter()
        .any(|x| !id(x))
        || p.baseline_id == p.candidate_id
    {
        return Err("malformed registered identity or roster size".into());
    }
    let mut ids = BTreeSet::new();
    let mut owners = BTreeSet::new();
    for k in &p.rows {
        if [&k.id, &k.device, &k.group].iter().any(|x| !id(x))
            || !ids.insert(&k.id)
            || !owners.insert(&k.device)
            || !dig(&k.shared_input_sha256)
            || k.target[0] > k.target[1]
        {
            return Err("require distinct slots and physical devices, valid shared-input digest and ordered acquisition windows".into());
        }
    }
    let n = p.rows.len();
    let hold = |reason: &str, hh: Option<&str>| {
        json!({"schema":RESULT,"status":reason,"slot_id":p.slot_id,"plan_sha256":plan_hash,
        "held_sha256":hh,"registered_rows":n,"scored_rows":0,"coupled_advantage_cf":null,"independent_advantage_cf":null,"decision":null,"witnesses":null})
    };
    if s.slot_id != p.slot_id || s.clock != p.clock {
        return Ok(hold("hold_identity", None));
    }
    if !s.independent
        || !p.shared_law_qualified
        || !p.same_inputs_qualified
        || s.attestor == p.baseline_id
        || s.attestor == p.candidate_id
    {
        return Ok(hold("hold_unqualified_issue", None));
    }
    let issued = match (s.issued, p.law_registered) {
        (Some(i), Some(r))
            if r < i
                && p.rows
                    .iter()
                    .all(|x| matches!(x.ready,Some(t) if t<i) && i < x.target[0]) =>
        {
            i
        }
        _ => return Ok(hold("hold_issue_chronology", None)),
    };
    if !o.contains_key("--held") || !o.contains_key("--receipt") {
        return Ok(hold("hold_missing_held_artifact", None));
    }
    let bytes = read(o, "--held")?;
    let held_hash = hash(&bytes);
    let r: Receipt = serde_json::from_slice(&read(o, "--receipt")?)?;
    if r.schema != RECEIPT || r.held_sha256 != held_hash {
        return Err("invalid held receipt schema or byte digest".into());
    }
    let h: Held = serde_json::from_slice(&bytes)?;
    if h.schema != HELD
        || [
            &h.slot_id,
            &h.route,
            &h.clock,
            &h.recorder,
            &r.slot_id,
            &r.clock,
            &r.attestor,
        ]
        .iter()
        .any(|x| !id(x))
    {
        return Err("malformed held identity".into());
    }
    let stop = |x: &str| hold(x, Some(&held_hash));
    if h.slot_id != p.slot_id
        || h.clock != p.clock
        || h.route != p.route
        || h.unit != p.unit
        || r.slot_id != p.slot_id
        || r.clock != p.clock
    {
        return Ok(stop("hold_identity"));
    }
    if !r.independent
        || r.attestor == h.recorder
        || s.attestor == h.recorder
        || [&p.baseline_id, &p.candidate_id]
            .iter()
            .any(|x| x.as_str() == r.attestor)
    {
        return Ok(stop("hold_unqualified_receipt"));
    }
    let logged = match r.logged {
        Some(t) if t > issued => t,
        _ => return Ok(stop("hold_receipt_chronology")),
    };
    let roster: BTreeMap<_, _> = h.rows.iter().map(|x| (&x.id, x)).collect();
    if roster.len() != n || h.rows.len() != n {
        return Ok(stop("hold_roster"));
    }
    let mut pairs = Vec::with_capacity(n);
    for k in &p.rows {
        let v = match roster.get(&k.id) {
            Some(x) if x.device == k.device && x.group == k.group => x,
            _ => return Ok(stop("hold_roster")),
        };
        if !v.qualified {
            return Ok(stop("hold_unqualified_anchor"));
        }
        if !matches!((v.acquired,v.available),(Some(a),Some(f)) if k.target[0]<=a && a<=k.target[1] && a<=f && f<=logged)
        {
            return Ok(stop("hold_held_chronology"));
        }
        let anchor = match &v.anchor {
            Some(a) => serde_json::from_value(a.clone())?,
            None => return Ok(stop("hold_missing_anchor")),
        };
        pairs.push(Row {
            group: k.group.clone(),
            baseline: k.baseline,
            candidate: k.candidate,
            loading: k.loading,
            anchor,
        });
    }
    let z = compare(p.offset, p.alpha, &pairs)?;
    Ok(
        json!({"schema":RESULT,"status":"scored","slot_id":p.slot_id,"baseline_id":p.baseline_id,"candidate_id":p.candidate_id,
        "plan_sha256":plan_hash,"held_sha256":held_hash,"alpha":p.alpha,"offset":p.offset,"groups":z.groups,"registered_rows":n,"scored_rows":n,
        "row_ids":p.rows.iter().map(|r|&r.id).collect::<Vec<_>>(),"kink_count":z.kink_count,
        "coupled_advantage_cf":z.coupled_advantage_cf,"independent_advantage_cf":z.independent_advantage_cf,"decision":z.decision,
        "witnesses":[witness(&z.witnesses[0]),witness(&z.witnesses[1])]}),
    )
}
pub(super) fn run(o: &HashMap<String, String>) -> Result<()> {
    if o.keys().any(|k| {
        !matches!(
            k.as_str(),
            "--plan" | "--seal" | "--held" | "--receipt" | "--out"
        )
    }) {
        return Err("unknown shared-offset interval loss option".into());
    }
    let v = compute(o)?;
    create_file(Path::new(required(o, "--out")?), &serde_json::to_vec(&v)?)
}
