//! Predeclare a whole curve, bind two externally logged artifacts, and only
//! then test one affine transfer against every held point.
mod summary;
use super::{
    create_file,
    iv_three_point_curvature_command::{canonical_query_bytes, read_bounded_bytes},
    required, Result,
};
use clotho_core::iv_affine_gain_target::{
    curve_score::{check_box, distinct_voltages, prior_qualified, same_voltage, score, HardRow},
    Band, Fraction,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeSet, HashMap},
    path::Path,
};

type W = [i64; 2];
const PLAN: &str = "clotho.iv-affine-curve-plan.v1";
const FROZEN: &str = "clotho.iv-affine-curve-frozen.v1";
const HELD: &str = "clotho.iv-affine-curve-held.v1";
const SEAL: &str = "clotho.iv-affine-curve-seal.v1";
const RECEIPT: &str = "clotho.iv-affine-curve-receipt.v1";
const SCORED: &str = "clotho.iv-affine-curve-scored.v1";

fn label(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && s.bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-' | b'.'))
}
fn window(w: Option<W>) -> Result<()> {
    if matches!(w,Some([a,b]) if a>b) {
        Err("reversed clock window".into())
    } else {
        Ok(())
    }
}
fn before(x: Option<W>, y: Option<W>) -> bool {
    matches!((x,y),(Some(a),Some(b)) if a[1]<b[0])
}
#[derive(Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Identity {
    device: String,
    route: String,
    plane: String,
    preparation: String,
    point_operator: String,
    grid_clock: String,
    receipt_clock: String,
    current_unit: String,
    voltage_unit: String,
}
impl Identity {
    fn valid(&self) -> bool {
        [
            &self.device,
            &self.route,
            &self.plane,
            &self.preparation,
            &self.point_operator,
            &self.grid_clock,
            &self.receipt_clock,
        ]
        .iter()
        .all(|x| label(x))
            && matches!(self.current_unit.as_str(), "A" | "mA" | "uA" | "nA" | "pA")
            && self.voltage_unit == "V"
    }
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Key {
    id: String,
    branch: String,
    voltage: Fraction,
    grid_tick: i64,
}
impl Key {
    fn valid(&self) -> bool {
        label(&self.id) && label(&self.branch) && self.voltage[1] > 0
    }
    fn matches(&self, k: &Key) -> Result<bool> {
        Ok(self.id == k.id
            && self.branch == k.branch
            && self.grid_tick == k.grid_tick
            && same_voltage(self.voltage, k.voltage)?)
    }
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Past {
    key: Key,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    qualified: Option<bool>,
    acquired: Option<W>,
    available: Option<W>,
    device: Option<Band>,
    reference: Option<Band>,
    latent: Option<Band>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Knot {
    key: Key,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    qualified: Option<bool>,
    available: Option<W>,
    reference: Option<Band>,
    latent: Option<Band>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    schema: String,
    slot_id: String,
    identity: Identity,
    same_transfer_qualified: bool,
    joint_boxes_qualified: bool,
    independent_calibration_qualified: bool,
    target_boxes_prespecified: bool,
    clock_qualified: bool,
    calibration_ready: Option<W>,
    gain: Option<Band>,
    offset: Option<Band>,
    past: Vec<Past>,
    knots: Vec<Knot>,
}
impl Plan {
    fn past_rows(&self) -> Result<Vec<HardRow>> {
        self.past
            .iter()
            .map(|p| {
                Ok((
                    p.device.ok_or("no past D")?,
                    p.reference.ok_or("no past R")?,
                    p.latent.ok_or("no past L")?,
                ))
            })
            .collect()
    }
    fn check(&self) -> Result<&'static str> {
        if self.schema != PLAN
            || !label(&self.slot_id)
            || !self.identity.valid()
            || self.past.len() > 24
            || !(2..=32).contains(&self.knots.len())
        {
            return Err("invalid plan schema/identity or roster sizes".into());
        }
        let mut ids = BTreeSet::new();
        let keys = self
            .past
            .iter()
            .map(|p| &p.key)
            .chain(self.knots.iter().map(|p| &p.key))
            .collect::<Vec<_>>();
        if keys
            .iter()
            .any(|k| !k.valid() || !ids.insert(k.id.as_str()))
        {
            return Err("invalid or duplicated plan key".into());
        }
        window(self.calibration_ready)?;
        for p in &self.past {
            window(p.acquired)?;
            window(p.available)?;
        }
        for k in &self.knots {
            window(k.available)?;
        }
        if !(self.same_transfer_qualified
            && self.joint_boxes_qualified
            && self.independent_calibration_qualified
            && self.target_boxes_prespecified
            && self.clock_qualified
            && self.identity.point_operator == "instantaneous"
            && self.past.iter().all(|p| p.qualified != Some(false))
            && self.knots.iter().all(|k| k.qualified != Some(false)))
        {
            return Ok("hold_unqualified_plan");
        }
        if self.past.len() < 3
            || distinct_voltages(&self.past.iter().map(|p| p.key.voltage).collect::<Vec<_>>())?
                != self.past.len()
        {
            return Ok("hold_past_voltage_design");
        }
        if keys.windows(2).any(|p| p[0].grid_tick >= p[1].grid_tick)
            || self.past.iter().any(|p| {
                !before(self.calibration_ready, p.acquired) || !before(p.acquired, p.available)
            })
            || self
                .past
                .windows(2)
                .any(|p| !before(p[0].acquired, p[1].acquired))
            || self.knots.iter().any(|k| k.available.is_none())
        {
            return Ok("hold_plan_chronology");
        }
        let (Some(g),Some(b))=(self.gain,self.offset) else{return Ok("hold_missing_plan_box");};
        if self
            .past
            .iter()
            .any(|p| p.device.is_none() || p.reference.is_none() || p.latent.is_none())
        {
            return Ok("hold_missing_plan_box");
        }
        for k in &self.knots {
            let (Some(r),Some(l))=(k.reference,k.latent) else{return Ok("hold_missing_plan_box");};
            check_box(r)?;
            check_box(l)?;
        }
        if !prior_qualified(g, b, &self.past_rows()?)? {
            return Ok("hold_prior_incompatible");
        }
        Ok("frozen")
    }
    fn bytes(&self) -> Result<Vec<u8>> {
        #[derive(Serialize)]
        struct Issue<'a> {
            schema: &'static str,
            status: &'static str,
            plan: &'a Plan,
        }
        Ok(serde_json::to_vec(&Issue {
            schema: FROZEN,
            status: self.check()?,
            plan: self,
        })?)
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Frozen {
    schema: String,
    status: String,
    plan: Plan,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Seal {
    schema: String,
    slot_id: String,
    receipt_clock: String,
    attestor: String,
    prediction_sha256: String,
    issue_window: Option<W>,
    independent_unique_slot_qualified: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Receipt {
    schema: String,
    slot_id: String,
    receipt_clock: String,
    attestor: String,
    held_sha256: String,
    logged_window: Option<W>,
    independent_receipts_qualified: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    key: Key,
    acquired: Option<W>,
    available: Option<W>,
    qualified: bool,
    device: Option<Value>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Held {
    schema: String,
    slot_id: String,
    identity: Identity,
    recorder: String,
    qualified: bool,
    rows: Vec<Observation>,
}
fn read(k: &str, o: &HashMap<String, String>) -> Result<Vec<u8>> {
    read_bounded_bytes(Path::new(required(o, k)?))
}
struct Counts<'a> {
    summary: bool,
    slot: &'a str,
    prediction: &'a str,
    held: Option<&'a str>,
    n: usize,
}
impl Counts<'_> {
    fn report(
        &self,
        status: &str,
        marginal: Option<Vec<bool>>,
        joint: Option<Value>,
    ) -> Result<Vec<u8>> {
        if self.summary {
            return summary::report(self, status, marginal, joint);
        }
        let scored = marginal.is_some();
        Ok(serde_json::to_vec(&json!({
            "schema":SCORED,"slot_id":self.slot,"prediction_sha256":self.prediction,"held_sha256":self.held,
            "status":status,"registered_curves":1,"scored_curves":usize::from(scored),
            "unscored_curves":usize::from(!scored),"registered_knots":self.n,
            "scored_knots":if scored{self.n}else{0},"unscored_knots":if scored{0}else{self.n},
            "marginal_compatible":marginal,"joint":joint
        }))?)
    }
}
fn adjudicate(o: &HashMap<String, String>, summary_mode: bool) -> Result<Vec<u8>> {
    let fraw = read("--prediction", o)?;
    let s: Seal = serde_json::from_slice(&read("--seal", o)?)?;
    let fdig = format!("{:x}", Sha256::digest(&fraw));
    if s.schema != SEAL || s.prediction_sha256 != fdig {
        return Err("wrong independent issue fingerprint or seal schema".into());
    }
    let f: Frozen;
    let sf: summary::Frozen;
    let (p, issue_status, summary_plan) = if summary_mode {
        sf = serde_json::from_slice(&fraw)?;
        if sf.schema != summary::FROZEN || sf.plan.bytes()? != fraw {
            return Err("original canonical frozen summary bytes required".into());
        }
        (&sf.plan.curve_plan, sf.status.as_str(), Some(&sf.plan))
    } else {
        f = serde_json::from_slice(&fraw)?;
        if f.schema != FROZEN || f.plan.bytes()? != fraw {
            return Err("original canonical frozen curve bytes required".into());
        }
        (&f.plan, f.status.as_str(), None)
    };
    if [&s.slot_id, &s.receipt_clock, &s.attestor]
        .iter()
        .any(|x| !label(x))
    {
        return Err("invalid seal identity".into());
    }
    window(s.issue_window)?;
    let n = p.knots.len();
    let mut counts = Counts {
        summary: summary_mode,
        slot: &p.slot_id,
        prediction: &fdig,
        held: None,
        n,
    };
    // A registered slot may not even have an observed file/independent receipt.
    // Omit the missing option to close the entire declared denominator as held.
    if !o.contains_key("--input") || !o.contains_key("--receipt") {
        let status = if s.slot_id != p.slot_id || s.receipt_clock != p.identity.receipt_clock {
            "hold_identity"
        } else if !s.independent_unique_slot_qualified {
            "hold_unqualified_attestation"
        } else if issue_status != "frozen" {
            issue_status
        } else if s.issue_window.is_none()
            || p.past.iter().any(|r| !before(r.available, s.issue_window))
            || p.knots.iter().any(|r| !before(r.available, s.issue_window))
        {
            "hold_chronology"
        } else {
            "hold_missing_held_artifact"
        };
        return counts.report(status, None, None);
    }
    let hraw = read("--input", o)?;
    let receipt: Receipt = serde_json::from_slice(&read("--receipt", o)?)?;
    let hdig = format!("{:x}", Sha256::digest(&hraw));
    if receipt.schema != RECEIPT || receipt.held_sha256 != hdig {
        return Err("wrong independent held fingerprint or receipt schema".into());
    }
    let h: Held = serde_json::from_slice(&canonical_query_bytes(&hraw)?)?;
    if h.schema != HELD
        || [
            &h.slot_id,
            &h.recorder,
            &receipt.slot_id,
            &receipt.receipt_clock,
            &receipt.attestor,
        ]
        .iter()
        .any(|x| !label(x))
        || !h.identity.valid()
    {
        return Err("invalid held/receipt schema or identity".into());
    }
    window(receipt.logged_window)?;
    for r in &h.rows {
        if !r.key.valid() {
            return Err("invalid held key".into());
        }
        window(r.acquired)?;
        window(r.available)?;
    }
    counts.held = Some(&hdig);
    let result = |status: &str, marginal: Option<Vec<bool>>, joint: Option<Value>| {
        counts.report(status, marginal, joint)
    };
    if s.slot_id != p.slot_id
        || h.slot_id != p.slot_id
        || receipt.slot_id != p.slot_id
        || s.receipt_clock != p.identity.receipt_clock
        || receipt.receipt_clock != p.identity.receipt_clock
        || h.identity != p.identity
    {
        return result("hold_identity", None, None);
    }
    if !s.independent_unique_slot_qualified
        || !receipt.independent_receipts_qualified
        || s.attestor == h.recorder
        || receipt.attestor == h.recorder
        || !h.qualified
    {
        return result("hold_unqualified_attestation", None, None);
    }
    if issue_status != "frozen" {
        return result(issue_status, None, None);
    }
    if h.rows.len() != n {
        return result("hold_roster", None, None);
    }
    for (k, r) in p.knots.iter().zip(&h.rows) {
        if !k.key.matches(&r.key)? {
            return result("hold_roster", None, None);
        }
    }
    if h.rows.iter().any(|r| !r.qualified) {
        return result("hold_unqualified_observation", None, None);
    }
    // All observations must be later than the independently witnessed issue;
    // from the same registered physical acquisition order; delivered and logged.
    if p.past.iter().any(|r| !before(r.available, s.issue_window))
        || p.knots.iter().any(|k| !before(k.available, s.issue_window))
        || h.rows.iter().any(|r| {
            !before(s.issue_window, r.acquired)
                || !before(r.acquired, r.available)
                || !before(r.available, receipt.logged_window)
        })
        || h.rows
            .windows(2)
            .any(|r| !before(r[0].acquired, r[1].acquired))
    {
        return result("hold_chronology", None, None);
    }
    if h.rows.iter().any(|r| r.device.is_none()) {
        return result("hold_missing_held_box", None, None);
    }
    let mut rows = Vec::with_capacity(n);
    for (k, r) in p.knots.iter().zip(&h.rows) {
        let d: Band = serde_json::from_value(r.device.clone().ok_or("no held D")?)?;
        rows.push((d, k.reference.ok_or("no R")?, k.latent.ok_or("no L")?));
    }
    if let Some(sp) = summary_plan {
        return summary::geometry(sp, &rows.iter().map(|r| r.0).collect::<Vec<_>>(), &counts);
    }
    let z = score(
        p.gain.ok_or("no gain")?,
        p.offset.ok_or("no offset")?,
        &p.past_rows()?,
        &rows,
    )?
    .ok_or("prior changed on replay")?;
    let joint=z.common.map(|w|json!({"gain_support_cf":w.gain_support_cf,"gain_cf":w.gain_cf,"offset_cf":w.offset_cf}));
    result(
        if joint.is_some() {
            "joint_compatible"
        } else {
            "joint_incompatible"
        },
        Some(z.pointwise),
        joint,
    )
}
pub(super) fn run(o: &HashMap<String, String>, scoring: bool) -> Result<()> {
    run_mode(o, scoring, false)
}
pub(super) fn run_mode(
    o: &HashMap<String, String>,
    scoring: bool,
    summary_mode: bool,
) -> Result<()> {
    if o.keys().any(|k| {
        !matches!(k.as_str(), "--input" | "--out")
            && !(scoring && matches!(k.as_str(), "--prediction" | "--seal" | "--receipt"))
    }) {
        return Err("unknown affine curve option".into());
    }
    let bytes = if scoring {
        adjudicate(o, summary_mode)?
    } else if summary_mode {
        summary::freeze(o)?
    } else {
        let p: Plan = serde_json::from_slice(&read("--input", o)?)?;
        p.bytes()?
    };
    create_file(Path::new(required(o, "--out")?), &bytes)
}
