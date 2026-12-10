//! A shared prospective score issue and a separately attested closed truth roster.
use super::{
    create_file,
    iv_three_point_curvature_command::{canonical_query_bytes, read_bounded_bytes},
    required, Result,
};
use clotho_core::{
    iv_affine_gain_target::{Band, Fraction},
    iv_paired_forecast_loss::{compare, Metric, Pair},
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    path::Path,
};
type W = [i64; 2];
const PLAN: &str = "clotho.paired-forecast-loss-plan.v1";
const FROZEN: &str = "clotho.paired-forecast-loss-frozen.v1";
const HELD: &str = "clotho.paired-forecast-loss-held.v1";
const SEAL: &str = "clotho.paired-forecast-loss-seal.v1";
const RECEIPT: &str = "clotho.paired-forecast-loss-receipt.v1";
const RESULT: &str = "clotho.paired-forecast-loss-result.v1";
fn id(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && s.bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"_-.".contains(&c))
}
fn checked(w: Option<W>) -> Result<()> {
    if matches!(w,Some([a,b]) if a>b) {
        Err("reversed clock window".into())
    } else {
        Ok(())
    }
}
fn before(a: Option<W>, b: Option<W>) -> bool {
    matches!((a,b),(Some(x),Some(y)) if x[1]<y[0])
}
fn inside(a: Option<W>, b: W) -> bool {
    matches!(a,Some(x) if b[0]<=x[0] && x[1]<=b[1])
}
fn read(o: &HashMap<String, String>, k: &str) -> Result<Vec<u8>> {
    read_bounded_bytes(Path::new(required(o, k)?))
}
fn hash(x: &[u8]) -> String {
    format!("{:x}", Sha256::digest(x))
}
#[derive(Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Identity {
    route: String,
    plane: String,
    operator: String,
    unit: String,
    clock: String,
}
impl Identity {
    fn valid(&self) -> bool {
        [&self.route, &self.plane, &self.operator, &self.clock]
            .iter()
            .all(|v| id(v))
            && matches!(
                self.unit.as_str(),
                "V" | "mV" | "A" | "mA" | "uA" | "nA" | "pA" | "W" | "mW" | "uW" | "nW"
            )
    }
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Row {
    id: String,
    device: String,
    group: String,
    shared_input_sha256: String,
    features_ready: Option<W>,
    target_window: W,
    candidate: Band,
    baseline: Band,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    schema: String,
    slot_id: String,
    identity: Identity,
    candidate_id: String,
    baseline_id: String,
    metric: String,
    alpha: Option<Fraction>,
    same_inputs_qualified: bool,
    rows: Vec<Row>,
}
impl Plan {
    fn metric(&self) -> Result<Metric> {
        match (self.metric.as_str(), self.alpha) {
            ("absolute_error", None) => Ok(Metric::Absolute),
            ("central_interval_score", Some(a)) => Ok(Metric::Central(a)),
            _ => Err("unrecognized metric/alpha pair".into()),
        }
    }
    fn pairs(&self) -> Vec<Pair> {
        self.rows
            .iter()
            .map(|r| Pair {
                group: r.group.clone(),
                candidate: r.candidate,
                baseline: r.baseline,
                truth: None,
            })
            .collect()
    }
    fn bytes(&self) -> Result<Vec<u8>> {
        if self.schema != PLAN
            || !id(&self.slot_id)
            || !self.identity.valid()
            || !id(&self.candidate_id)
            || !id(&self.baseline_id)
            || self.candidate_id == self.baseline_id
            || self.rows.is_empty()
            || self.rows.len() > 64
        {
            return Err("invalid score plan identity or roster size".into());
        }
        let (mut ids, mut devices) = (BTreeSet::new(), BTreeSet::new());
        for r in &self.rows {
            if [&r.id, &r.device, &r.group].iter().any(|x| !id(x))
                || !ids.insert(&r.id)
                || !devices.insert(&r.device)
            {
                return Err("require unique slot and device in frozen roster".into());
            }
            if r.shared_input_sha256.len() != 64
                || !r
                    .shared_input_sha256
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            {
                return Err("invalid registered shared feature packet digest".into());
            }
            checked(r.features_ready)?;
            checked(Some(r.target_window))?;
        }
        compare(self.metric()?, &self.pairs())?;
        #[derive(Serialize)]
        struct Issue<'a> {
            schema: &'static str,
            plan: &'a Plan,
        }
        Ok(serde_json::to_vec(&Issue {
            schema: FROZEN,
            plan: self,
        })?)
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Frozen {
    schema: String,
    plan: Plan,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Seal {
    schema: String,
    slot_id: String,
    clock: String,
    attestor: String,
    prediction_sha256: String,
    issue: Option<W>,
    independent_unique_slot_qualified: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Receipt {
    schema: String,
    slot_id: String,
    clock: String,
    attestor: String,
    held_sha256: String,
    logged: Option<W>,
    independent_receipts_qualified: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Observed {
    id: String,
    device: String,
    group: String,
    acquired: Option<W>,
    available: Option<W>,
    qualified: bool,
    truth: Option<Value>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Held {
    schema: String,
    slot_id: String,
    identity: Identity,
    recorder: String,
    rows: Vec<Observed>,
}
fn score(o: &HashMap<String, String>) -> Result<Vec<u8>> {
    let raw = read(o, "--prediction")?;
    let f: Frozen = serde_json::from_slice(&raw)?;
    let p = &f.plan;
    let s: Seal = serde_json::from_slice(&read(o, "--seal")?)?;
    let fhash = hash(&raw);
    if f.schema != FROZEN || s.schema != SEAL || s.prediction_sha256 != fhash || p.bytes()? != raw {
        return Err("invalid issue schema, digest or canonical frozen bytes".into());
    }
    if [&s.slot_id, &s.attestor, &s.clock].iter().any(|x| !id(x)) {
        return Err("malformed issue seal identity".into());
    }
    checked(s.issue)?;
    let n = p.rows.len();
    let held_status = |status: &str, hh: Option<&str>| -> Result<Vec<u8>> {
        Ok(serde_json::to_vec(
            &json!({"schema":RESULT,"slot_id":p.slot_id,"prediction_sha256":fhash,"held_sha256":hh,"candidate_id":p.candidate_id,"baseline_id":p.baseline_id,"metric":p.metric,"alpha":p.alpha,"status":status,"registered_rows":n,"scored_rows":0,"unscored_rows":n,"full_roster_advantage_cf":null,"full_roster_decision":null,"rows":null}),
        )?)
    };
    if s.slot_id != p.slot_id || s.clock != p.identity.clock {
        return held_status("hold_identity", None);
    }
    if !p.same_inputs_qualified || !s.independent_unique_slot_qualified {
        return held_status("hold_unqualified_issue", None);
    }
    if p.rows
        .iter()
        .any(|r| !before(r.features_ready, s.issue) || !before(s.issue, Some(r.target_window)))
    {
        return held_status("hold_issue_chronology", None);
    }
    if !o.contains_key("--input") || !o.contains_key("--receipt") {
        return held_status("hold_missing_held_artifact", None);
    }
    let raw_h = read(o, "--input")?;
    let hh = hash(&raw_h);
    let receipt: Receipt = serde_json::from_slice(&read(o, "--receipt")?)?;
    if receipt.schema != RECEIPT || receipt.held_sha256 != hh {
        return Err("invalid held digest or receipt schema".into());
    }
    let h: Held = serde_json::from_slice(&canonical_query_bytes(&raw_h)?)?;
    if h.schema != HELD
        || !h.identity.valid()
        || [
            &receipt.slot_id,
            &receipt.clock,
            &receipt.attestor,
            &h.slot_id,
            &h.recorder,
        ]
        .iter()
        .any(|x| !id(x))
    {
        return Err("invalid held identity/schema".into());
    }
    checked(receipt.logged)?;
    let hold = |status| held_status(status, Some(&hh));
    if receipt.slot_id != p.slot_id
        || receipt.clock != p.identity.clock
        || h.slot_id != p.slot_id
        || h.identity != p.identity
    {
        return hold("hold_identity");
    }
    if !receipt.independent_receipts_qualified
        || receipt.attestor == h.recorder
        || s.attestor == h.recorder
    {
        return hold("hold_unqualified_attestation");
    }
    // A signed empty/partial roster closes only once every scheduled acquisition
    // window is over; an upcoming target is not prematurely counted as missing.
    if p.rows
        .iter()
        .any(|r| !before(Some(r.target_window), receipt.logged))
    {
        return hold("hold_receipt_chronology");
    }
    let declared: BTreeMap<_, _> = p.rows.iter().map(|r| (&r.id, r)).collect();
    let mut observed = BTreeMap::new();
    for r in &h.rows {
        if [&r.id, &r.group, &r.device].iter().any(|x| !id(x)) {
            return Err("invalid observation key".into());
        }
        checked(r.acquired)?;
        checked(r.available)?;
        if !matches!(declared.get(&r.id),Some(k) if k.device==r.device&&k.group==r.group)
            || observed.insert(&r.id, r).is_some()
        {
            return hold("hold_roster");
        }
    }
    let mut pairs = p.pairs();
    let mut statuses = Vec::with_capacity(n);
    let mut scored = 0;
    for (k, x) in p.rows.iter().zip(&mut pairs) {
        let status = match observed.get(&k.id) {
            None => "hold_missing_row",
            Some(r) if !r.qualified => "hold_unqualified_truth",
            Some(r)
                if !(inside(r.acquired, k.target_window)
                    && before(s.issue, r.acquired)
                    && before(r.acquired, r.available)
                    && before(r.available, receipt.logged)) =>
            {
                "hold_held_chronology"
            }
            Some(r) => match &r.truth {
                None => "hold_missing_truth",
                Some(t) => {
                    x.truth = Some(serde_json::from_value(t.clone())?);
                    scored += 1;
                    "scored"
                }
            },
        };
        statuses.push(status);
    }
    let result = compare(p.metric()?, &pairs)?;
    let rows:Vec<_>=p.rows.iter().zip(statuses).zip(result.rows).map(|((r,status),z)|json!({"id":r.id,"device":r.device,"group":r.group,"status":status,"advantage_cf":z.advantage_cf,"truth_witness_cf":z.truth_witness_cf,"decision":z.decision})).collect();
    Ok(serde_json::to_vec(
        &json!({"schema":RESULT,"slot_id":p.slot_id,"prediction_sha256":fhash,"held_sha256":hh,"candidate_id":p.candidate_id,"baseline_id":p.baseline_id,"metric":p.metric,"alpha":p.alpha,"status":if scored==n{"scored"}else if scored>0{"partial"}else{"no_scored_truth"},"registered_rows":n,"scored_rows":scored,"unscored_rows":n-scored,"groups":result.groups,"full_roster_advantage_cf":result.full_roster_advantage_cf,"full_roster_decision":result.full_roster_decision,"rows":rows}),
    )?)
}
pub(super) fn run(o: &HashMap<String, String>, scoring: bool) -> Result<()> {
    if o.keys().any(|k| {
        !matches!(k.as_str(), "--input" | "--out")
            && !(scoring && matches!(k.as_str(), "--prediction" | "--seal" | "--receipt"))
    }) {
        return Err("unknown paired forecast loss option".into());
    }
    let bytes = if scoring {
        score(o)?
    } else {
        let p: Plan = serde_json::from_slice(&read(o, "--input")?)?;
        p.bytes()?
    };
    create_file(Path::new(required(o, "--out")?), &bytes)
}
