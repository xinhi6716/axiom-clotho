//! Freeze the complete held-owner roster before planning, then score both
//! immutable calibrated/nominal issue arms after *every* registered target.
//! Missing records are handled by a left join from the roster, not discarded.
use super::{
    create_file, iv_calibrated_forecast_command::issue,
    iv_joint_forecast_calibration_command::model_from_bytes,
    iv_shared_lead_tree_score::read_frozen, numeric_json::reject_numeric_underflow, required,
    Result,
};
use clotho_core::{
    iv_forecast_opportunity_score::{
        score, Archive, Arm, Counts, Offer, Pair, Record, Roster, Target,
    },
    iv_short_clock_moments::Exact,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
};

const QUERY: &str = "clotho.iv-forecast-opportunity-roster-query.v1";
const MANIFEST: &str = "clotho.iv-forecast-opportunity-roster.v1";
const OUTCOMES: &str = "clotho.iv-forecast-opportunity-outcomes.v1";
const SCORED: &str = "clotho.iv-forecast-opportunity-scored.v1";
const ROSTER_SCOPE:&str="One offered opportunity for every registered held owner. Identity, prespecified strata and common-clock ex-ante registration are externally attested; a digest cannot prove a timestamp.";
const SCORE_SCOPE:&str="Empirical fixed-denominator audit, not conditional or future-population coverage. Correct means a documented, on-deadline issued closed interval contains an independently qualified target available at scoring. Cold issues count as forecasts, not conditioned probes. A later archive is not evidence of delivery by the deadline. Missing or undocumented is never counted correct; none of these retrospective labels updates the forecast.";
fn sha(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct OfferRow {
    owner_id: String,
    stratum: String,
    plan_at_s: f64,
    issue_at_s: f64,
    target_at_s: f64,
}
impl OfferRow {
    fn core(&self) -> Offer {
        Offer {
            owner_id: self.owner_id.clone(),
            stratum: self.stratum.clone(),
            plan_at: self.plan_at_s,
            issue_at: self.issue_at_s,
            target_at: self.target_at_s,
        }
    }
}
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Freeze {
    schema: String,
    protocol_id: String,
    roster_frozen_at_s: f64,
    roster_qualified: bool,
    offers: Vec<OfferRow>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    schema: String,
    calibration_sha256: String,
    roster: Freeze,
    scope: String,
}
fn frozen(a: &[u8], mut q: Freeze) -> Result<(Vec<u8>, Roster)> {
    let cal = model_from_bytes(a)?;
    if q.schema != QUERY || q.protocol_id != cal.protocol_id() {
        return Err("wrong roster schema or protocol".into());
    }
    let roster = Roster::freeze(
        &cal.record().held_owners,
        q.offers.iter().map(OfferRow::core).collect(),
        cal.available_at(),
        q.roster_frozen_at_s,
        q.roster_qualified,
    )?;
    q.offers.sort_by(|a, b| a.owner_id.cmp(&b.owner_id));
    let m = Manifest {
        schema: MANIFEST.into(),
        calibration_sha256: sha(a),
        roster: q,
        scope: ROSTER_SCOPE.into(),
    };
    Ok((serde_json::to_vec(&m)?, roster))
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    owner_id: String,
    protocol_id: String,
    target_at_s: f64,
    available_at_s: Option<f64>,
    same_clock: bool,
    qualified: bool,
    value_v: f64,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Forecast {
    archived_at_s: f64,
    archived_issue_sha256: String,
    plan_json: String,
    receipt_json: String,
    issued_json: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AuditRow {
    owner_id: String,
    abstained_at_s: Option<f64>,
    forecast: Option<Forecast>,
    observation: Option<Observation>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Audit {
    schema: String,
    manifest_sha256: String,
    score_at_s: f64,
    archive_qualified: bool,
    records: Vec<AuditRow>,
}
// These projections read only the fields needed for identity/score. The complete
// untrusted bytes must replay canonically first; dropping fields is not verification.
#[derive(Deserialize)]
struct PlanId {
    query: QueryId,
}
#[derive(Deserialize)]
struct QueryId {
    owner_id: String,
    protocol_id: String,
    future: Times,
}
#[derive(Deserialize)]
struct Times {
    plan_at_s: f64,
    issue_at_s: f64,
    target_at_s: f64,
}
#[derive(Deserialize)]
struct IssuedArms {
    calibrated: WireArm,
    nominal_same_inputs: WireArm,
}
#[derive(Deserialize)]
struct WireArm {
    status: String,
    support_cf: Option<[Exact; 2]>,
}
impl WireArm {
    fn arm(self) -> Result<Arm> {
        match (self.status.as_str(), self.support_cf) {
            ("cold_no_qualified_receipt", Some(b)) => Ok(Arm::Cold(b)),
            ("conditioned_before_target", Some(b)) => Ok(Arm::Conditioned(b)),
            ("cold_no_qualified_receipt" | "conditioned_before_target", None) => {
                Err("issued support absent".into())
            }
            (s, None) => Ok(Arm::NoSupport {
                incompatible_timely: s == "incompatible_qualified_report",
            }),
            (_, Some(_)) => Err("unrecognized issued support".into()),
        }
    }
}
fn archived(a: &[u8], f: Forecast, o: &Offer, protocol: &str) -> Result<Archive> {
    // Nested files are passed as exact UTF-8 strings, not as map reserialization
    // (different encoders can spell binary64 numbers differently).
    let plan = f.plan_json.as_bytes();
    let receipt = f.receipt_json.as_bytes();
    let issued = f.issued_json.as_bytes();
    for b in [plan, receipt, issued] {
        reject_numeric_underflow(b)?;
    }
    if sha(issued) != f.archived_issue_sha256 {
        return Err("original issue digest mismatch".into());
    }
    let p: PlanId = serde_json::from_slice(plan)?;
    let q = p.query;
    if q.owner_id != o.owner_id
        || q.protocol_id != protocol
        || q.future.plan_at_s != o.plan_at
        || q.future.issue_at_s != o.issue_at
        || q.future.target_at_s != o.target_at
    {
        return Err(
            "original forecast belongs to another owner, protocol or opportunity clock".into(),
        );
    }
    if issue(a, plan, receipt)? != issued {
        return Err(
            "archived issue bytes do not match original plan/calibration/receipt replay".into(),
        );
    }
    let arms: IssuedArms = serde_json::from_slice(issued)?;
    Ok(Archive::Forecast {
        at: f.archived_at_s,
        calibrated: arms.calibrated.arm()?,
        nominal: arms.nominal_same_inputs.arm()?,
    })
}
fn counts(x: &Counts) -> Value {
    json!({
        "offered":x.offered,"known_targets":x.known_targets,"issued":x.issued,
        "timely_receipt_issued":x.timely_receipt_issued,"cold_issued":x.cold_issued,
        "correct":x.correct,"wrong":x.wrong,"unverified_issued":x.unverified_issued,
        "undocumented":x.undocumented,"abstained":x.abstained,"late_archive":x.late_archive,
        "held_without_support":x.held_without_support,"incompatible_timely_holds":x.incompatible_timely_holds,
        "correct_per_offered":x.correct_per_offered(),"correct_per_issued":x.correct_per_issued(),
        "verified_coverage":x.verified_coverage()
    })
}
fn pair(x: &Pair) -> Value {
    json!({"calibrated":counts(&x.calibrated),"nominal_same_inputs":counts(&x.nominal)})
}
fn scored(a: &[u8], m: &[u8], q: Audit) -> Result<Vec<u8>> {
    let cert: Manifest = serde_json::from_slice(m)?;
    let protocol = cert.roster.protocol_id.clone();
    let (canonical, roster) = frozen(a, cert.roster)?;
    if canonical != m || q.manifest_sha256 != sha(m) || q.schema != OUTCOMES {
        return Err(
            "altered roster, wrong calibration, or wrong outcome manifest digest/schema".into(),
        );
    }
    if !q.archive_qualified
        || !q.score_at_s.is_finite()
        || roster.ordered().any(|o| q.score_at_s <= o.target_at)
        || q.records.len() > roster.ordered().count()
    {
        return Err("qualified archive and post-target score time required".into());
    }
    let mut rows = Vec::new();
    for r in q.records {
        let o = roster
            .offer(&r.owner_id)
            .ok_or("unknown opportunity owner")?;
        let archive = match (r.abstained_at_s, r.forecast) {
            (Some(_), Some(_)) => {
                return Err("cannot both abstain and archive an issued record".into())
            }
            (Some(at), None) => Some(Archive::Abstained { at }),
            (None, Some(f)) => Some(archived(a, f, o, &protocol)?),
            (None, None) => None,
        };
        let observation = if let Some(y) = r.observation {
            if y.owner_id != o.owner_id || y.protocol_id != protocol {
                return Err("target evidence identity mismatch".into());
            }
            Some(Target {
                at: y.target_at_s,
                available_at: y.available_at_s,
                same_clock: y.same_clock,
                qualified: y.qualified,
                value: y.value_v,
            })
        } else {
            None
        };
        rows.push(Record {
            owner_id: r.owner_id,
            archive,
            observation,
        });
    }
    let s = score(&roster, &rows, q.score_at_s, q.archive_qualified)?;
    let strata: BTreeMap<_, _> = s.by_stratum.iter().map(|(k, p)| (k, pair(p))).collect();
    Ok(serde_json::to_vec(
        &json!({"schema":SCORED,"manifest_sha256":q.manifest_sha256,"calibration_sha256":sha(a),
        "score_at_s":q.score_at_s,"overall":pair(&s.overall),"by_stratum":strata,"scope":SCORE_SCOPE}),
    )?)
}
pub(super) fn run(cmd: &str, opts: &HashMap<String, String>) -> Result<()> {
    let score_mode = cmd == "score-iv-forecast-opportunities";
    if (!score_mode && cmd != "freeze-iv-forecast-opportunities")
        || opts.keys().any(|k| {
            k != "--calibration"
                && k != "--input"
                && k != "--out"
                && !(score_mode && k == "--manifest")
        })
    {
        return Err("unknown opportunity score command or option".into());
    }
    let a = read_frozen(Path::new(required(opts, "--calibration")?))?;
    let q = read_frozen(Path::new(required(opts, "--input")?))?;
    let result = if score_mode {
        let m = read_frozen(Path::new(required(opts, "--manifest")?))?;
        scored(&a, &m, serde_json::from_slice(&q)?)?
    } else {
        frozen(&a, serde_json::from_slice(&q)?)?.0
    };
    create_file(Path::new(required(opts, "--out")?), &result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_joint_forecast_calibration_command::{fit_bytes, tests::query as cq};
    fn roster(a: &[u8]) -> (Vec<u8>, Value) {
        let q = json!({"schema":QUERY,"protocol_id":"declared","roster_frozen_at_s":0.5,"roster_qualified":true,
            "offers":[{"owner_id":"hold","stratum":"H","plan_at_s":2.,"issue_at_s":2.875,"target_at_s":3.}]});
        (
            frozen(a, serde_json::from_value(q.clone()).unwrap())
                .unwrap()
                .0,
            q,
        )
    }
    fn audit(m: &[u8]) -> Value {
        json!({"schema":OUTCOMES,"manifest_sha256":sha(m),"score_at_s":4.,
        "archive_qualified":true,"records":[]})
    }
    fn run_score(a: &[u8], m: &[u8], q: &Value) -> Result<Value> {
        Ok(serde_json::from_slice(&scored(
            a,
            m,
            serde_json::from_value(q.clone())?,
        )?)?)
    }
    #[test]
    fn full_held_roster_altered_digest_and_canonical_freeze() {
        let a = fit_bytes(&serde_json::to_vec(&cq()).unwrap()).unwrap();
        let (m, mut f) = roster(&a);
        let mut q = audit(&m);
        let s = run_score(&a, &m, &q).unwrap();
        assert_eq!(
            s["overall"]["calibrated"]["correct_per_offered"],
            json!([0, 1])
        );
        assert!(s["overall"]["nominal_same_inputs"]["verified_coverage"].is_null());
        q["manifest_sha256"] = json!("0");
        assert!(run_score(&a, &m, &q).is_err());
        f["offers"][0]["owner_id"] = json!("design");
        assert!(frozen(&a, serde_json::from_value(f).unwrap()).is_err());
        let mut alt = m.clone();
        alt.push(b' ');
        let q = audit(&alt);
        assert!(run_score(&a, &alt, &q).is_err());
    }
    #[test]
    fn joined_outcomes_cannot_change_frozen_stratum_time_or_physical_owner() {
        let a = fit_bytes(&serde_json::to_vec(&cq()).unwrap()).unwrap();
        let (m, _) = roster(&a);
        let mut q = audit(&m);
        q["records"] = json!([{"owner_id":"hold","abstained_at_s":2.5,"observation":{
            "owner_id":"hold","protocol_id":"declared","target_at_s":3.,"available_at_s":3.1,
            "same_clock":true,"qualified":true,"value_v":0.}}]);
        let x = run_score(&a, &m, &q).unwrap();
        assert_eq!(x["by_stratum"]["H"]["calibrated"]["known_targets"], 1);
        assert_eq!(x["overall"]["calibrated"]["correct"], 0);
        for (key, bad) in [
            ("owner_id", json!("other")),
            ("protocol_id", json!("other")),
            ("target_at_s", json!(3.25)),
        ] {
            let mut r = q.clone();
            r["records"][0]["observation"][key] = bad;
            assert!(run_score(&a, &m, &r).is_err());
        }
        let mut r = q.clone();
        r["records"][0]["stratum"] = json!("other");
        assert!(run_score(&a, &m, &r).is_err());
        q["score_at_s"] = json!(3.);
        assert!(run_score(&a, &m, &q).is_err());
    }
}
