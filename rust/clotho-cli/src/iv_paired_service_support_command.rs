//! Digest-bound, post-target, fixed-denominator two-service comparison.
//! A frozen caller-supplied archive is not authentication of a real instrument.
use super::{create_file, iv_shared_lead_tree_score::read_frozen, required, Result};
use clotho_core::iv_paired_service_support::{
    bound, freeze, Decision, Evidence, Opportunity, Population, Truth,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, path::Path};

const REGISTER: &str = "clotho.iv-paired-service-arm-query.v1";
const FROZEN: &str = "clotho.iv-paired-service-arm-manifest.v1";
const EVIDENCE: &str = "clotho.iv-paired-service-evidence.v1";
const SCORE: &str = "clotho.iv-paired-service-bounds.v1";
const FREEZE_SCOPE:&str="Predeclared physical owners and two externally documented fixed predictions or no-issue decisions, archived before all targets. The digest does not prove the roster, physical identity, times, or an instrument's issuance; no target evidence is accepted here.";
const SCORE_SCOPE:&str="Service success per original offer. Both arms see the SAME real target per owner, with inclusive finite binary64 endpoints and all real values between them. Missing/unqualified/not-yet-visible truth leaves the whole real line; a documented no-issue delivers no success. Tight only under the declared Cartesian feasible set across owners; otherwise an outer bound (not evidence of attainment). Not conditional coverage or a statistical test.";

#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Arm {
    Issued { at_s: f64, support: Vec<[f64; 2]> },
    NoIssue { at_s: f64 },
}
impl Arm {
    fn core(&self) -> Decision {
        match self {
            Self::Issued { at_s, support } => Decision::Issued {
                at: *at_s,
                support: support.clone(),
            },
            Self::NoIssue { at_s } => Decision::NoIssue { at: *at_s },
        }
    }
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Offer {
    owner_id: String,
    issue_at_s: f64,
    target_at_s: f64,
    arm_a: Arm,
    arm_b: Arm,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Register {
    schema: String,
    protocol_id: String,
    signal_unit: String,
    roster_registered_at_s: f64,
    archived_at_s: f64,
    registration_and_clock_qualified: bool,
    registered_owners: Vec<String>,
    offers: Vec<Offer>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    schema: String,
    registration: Register,
    scope: String,
}

fn hash(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}
fn build(mut q: Register) -> Result<(Vec<u8>, Population)> {
    if q.schema != REGISTER
        || !super::iv_square_transfer_command::valid_id(&q.protocol_id)
        || !matches!(q.signal_unit.as_str(), "A" | "V")
    {
        return Err("expected service-arm schema, protocol identity and signal unit A or V".into());
    }
    let o = q
        .offers
        .iter()
        .map(|v| Opportunity {
            owner_id: v.owner_id.clone(),
            issue_at_s: v.issue_at_s,
            target_at_s: v.target_at_s,
            arm_a: v.arm_a.core(),
            arm_b: v.arm_b.core(),
        })
        .collect();
    let p = freeze(
        &q.registered_owners,
        o,
        q.roster_registered_at_s,
        q.archived_at_s,
        q.registration_and_clock_qualified,
    )?;
    q.registered_owners.sort();
    q.offers.sort_by(|a, b| a.owner_id.cmp(&b.owner_id));
    let m = Manifest {
        schema: FROZEN.into(),
        registration: q,
        scope: FREEZE_SCOPE.into(),
    };
    Ok((serde_json::to_vec(&m)?, p))
}
#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum TargetSet {
    Known { value: f64 },
    Bounded { support: Vec<[f64; 2]> },
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Row {
    owner_id: String,
    target_at_s: f64,
    available_at_s: Option<f64>,
    same_clock: bool,
    qualified: bool,
    truth: Option<Value>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Post {
    schema: String,
    manifest_sha256: String,
    score_at_s: f64,
    product_support_qualified: bool,
    records: Vec<Row>,
}

fn evaluate(m: &[u8], e: Post) -> Result<Vec<u8>> {
    if e.schema != EVIDENCE || e.manifest_sha256 != hash(m) {
        return Err("wrong evidence schema or frozen file digest".into());
    }
    let saved: Manifest = serde_json::from_slice(m)?;
    let (canonical, p) = build(saved.registration)?;
    if canonical != m {
        return Err("noncanonical or modified arm manifest".into());
    }
    let mut records = Vec::new();
    for v in e.records {
        let visible =
            v.qualified && v.same_clock && v.available_at_s.map_or(false, |t| t <= e.score_at_s);
        let truth = if visible {
            let y: TargetSet = serde_json::from_value(
                v.truth
                    .ok_or("qualified visible evidence has no truth record")?,
            )?;
            Some(match y {
                TargetSet::Known { value } => Truth::Known(value),
                TargetSet::Bounded { support } => Truth::Bounded(support),
            })
        } else {
            None
        }; // Never parse unavailable outcome payload as a target.
        records.push(Evidence {
            owner_id: v.owner_id,
            target_at_s: v.target_at_s,
            available_at_s: v.available_at_s,
            same_clock: v.same_clock,
            qualified: v.qualified,
            truth,
        });
    }
    let b = bound(&p, &records, e.score_at_s, e.product_support_qualified)?;
    let r = b
        .rows
        .iter()
        .map(|x| {
            json!({"owner_id":x.owner_id,"truth_status":x.truth_status,
        "possible_cells":x.possible_cells,"differences":x.differences})
        })
        .collect::<Vec<_>>();
    let d = b.paired_difference;
    let v = json!({"schema":SCORE,"manifest_sha256":e.manifest_sha256,"score_at_s":e.score_at_s,"offered":b.offered,
        "qualification":if b.product_qualified {"exact_product"}else{"outer_only"},
        "issued":b.issued,"truth_count":{"known":b.truth_count[0],"bounded":b.truth_count[1],"unrestricted":b.truth_count[2]},
        "arm_success_ranges":b.arm_success_ranges,"independent_difference_range":b.independent_difference_range,
        "paired_difference":{"min":d.min,"max":d.max,"step":d.step,"tie_possible":d.tie_possible},
        "cell_order":["neither","a_only","b_only","both"],"rows":r,"scope":SCORE_SCOPE});
    Ok(serde_json::to_vec(&v)?)
}
pub(super) fn run(cmd: &str, opts: &HashMap<String, String>) -> Result<()> {
    let score = cmd == "bound-iv-paired-service-success";
    if (!score && cmd != "freeze-iv-paired-service-arms")
        || opts
            .keys()
            .any(|k| k != "--input" && k != "--out" && !(score && k == "--prediction"))
    {
        return Err("unknown service comparison command or option".into());
    }
    let q = read_frozen(Path::new(required(opts, "--input")?))?;
    let out = if score {
        let m = read_frozen(Path::new(required(opts, "--prediction")?))?;
        evaluate(&m, serde_json::from_slice(&q)?)?
    } else {
        build(serde_json::from_slice(&q)?)?.0
    };
    create_file(Path::new(required(opts, "--out")?), &out)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn q() -> Value {
        json!({"schema":REGISTER,"protocol_id":"pair-test","signal_unit":"A","roster_registered_at_s":0,
        "archived_at_s":2,"registration_and_clock_qualified":true,"registered_owners":["a"],"offers":[{
          "owner_id":"a","issue_at_s":1,"target_at_s":3,"arm_a":{"kind":"issued","at_s":1,"support":[[-1,-1]]},
          "arm_b":{"kind":"issued","at_s":1,"support":[[1,1]]}}]})
    }
    fn make(q: &Value) -> Result<Vec<u8>> {
        Ok(build(serde_json::from_value(q.clone())?)?.0)
    }
    fn score(m: &[u8], e: &Value) -> Result<Value> {
        Ok(serde_json::from_slice(&evaluate(
            m,
            serde_json::from_value(e.clone())?,
        )?)?)
    }
    #[test]
    fn freeze_accepts_no_targets_or_undocumented_service_and_replay_binds_exact_bytes() {
        let mut f = q();
        let m = make(&f).unwrap();
        let mut e = json!({"schema":EVIDENCE,"manifest_sha256":hash(&m),"score_at_s":4,"product_support_qualified":true,"records":[]});
        assert_eq!(score(&m, &e).unwrap()["truth_count"]["unrestricted"], 1);
        let mut altered = m.clone();
        altered.push(b' ');
        e["manifest_sha256"] = json!(hash(&altered));
        assert!(score(&altered, &e).is_err());
        f["offers"][0]["truth"] = json!(3.);
        assert!(make(&f).is_err());
        let mut f = q();
        f["offers"][0]["arm_b"] = Value::Null;
        assert!(make(&f).is_err());
        let mut f = q();
        f["archived_at_s"] = json!(3.);
        assert!(make(&f).is_err());
        let mut f = q();
        f["registered_owners"] = json!(["a", "missing"]);
        assert!(make(&f).is_err());
        let mut f = q();
        f["offers"][0]["arm_a"]["support"] = json!([[0, 1], [1, 2]]);
        assert!(make(&f).is_err());
    }
    #[test]
    fn real_domain_islands_and_unseen_not_parsed_or_echoed() {
        let m = make(&q()).unwrap();
        let mut e = json!({"schema":EVIDENCE,"manifest_sha256":hash(&m),"score_at_s":4,"product_support_qualified":true,
           "records":[{"owner_id":"a","target_at_s":3,"available_at_s":3.5,"same_clock":true,"qualified":true,
           "truth":{"kind":"bounded","support":[[-1,-1],[1,1]]}}]});
        assert_eq!(
            score(&m, &e).unwrap()["paired_difference"],
            json!({"min":-1,"max":1,"step":2,"tie_possible":false})
        );
        e["records"][0]["available_at_s"] = json!(5);
        let a = score(&m, &e).unwrap();
        e["records"][0]["truth"] = json!({"unknown_payload":"never inspect"});
        assert_eq!(score(&m, &e).unwrap(), a);
        assert_eq!(a["truth_count"]["unrestricted"], 1);
        assert_eq!(a["paired_difference"]["tie_possible"], true);
        e["records"][0]["available_at_s"] = json!(3.5);
        assert!(score(&m, &e).is_err());
    }
}
