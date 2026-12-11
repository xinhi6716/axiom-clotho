//! Register a separate preparation before its reads, then test reuse of a rate.
use super::{
    iv_repeat_drift_command::replay, iv_shared_lead_tree_score::read_frozen,
    iv_square_transfer_command::valid_id, required, ridge_inference::publish, Result,
};
use clotho_core::{
    iv_center_standard::same_fraction,
    iv_common_decay_contrast::{Band, Fraction},
    iv_drift_reuse_challenge::compare,
    iv_short_clock_moments::Exact,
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
struct PlannedRead {
    read_id: String,
    event_tick: i64,
    error: Band,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    schema: String,
    history_sha256: String,
    path_id: String,
    clock_id: String,
    history_epoch_id: String,
    replicate_epoch_id: String,
    stimulus_unit: String,
    response_unit: String,
    reference_id: String,
    reference_level: Fraction,
    issue_tick: i64,
    valid_ticks: [i64; 2],
    basis_ready_tick: Option<i64>,
    registered_replicate_tick: i64,
    expected_reads: Vec<PlannedRead>,
    horizon_ticks: i64,
    mismatch_budget: Fraction,
    #[serde(default)]
    distinct_preparations_and_cartesian_errors_qualified: bool,
    #[serde(default)]
    common_physical_clock_and_standard_qualified: bool,
}
// Strict parse and numeric source validation are delegated to the same canonical
// replay used by identify-iv-repeat-drift. These are its registration fields.
#[derive(Deserialize)]
struct RawRead {
    read_id: String,
    event_tick: Option<i64>,
    error: Option<Band>,
}
#[derive(Deserialize)]
struct Calendar {
    registered_tick: i64,
    qualification_ready_tick: Option<i64>,
    reads: Vec<RawRead>,
}
fn hash(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}
fn same_band(a: Band, b: Band) -> Result<bool> {
    Ok(same_fraction(a[0], b[0])? && same_fraction(a[1], b[1])?)
}
fn plan_shape(p: &Plan, hist: &[u8]) -> Result<()> {
    if p.schema != "clotho.iv-drift-reuse-challenge.v1"
        || p.history_sha256 != hash(hist)
        || ![
            &p.path_id,
            &p.clock_id,
            &p.history_epoch_id,
            &p.replicate_epoch_id,
            &p.reference_id,
        ]
        .iter()
        .all(|s| valid_id(s))
        || p.history_epoch_id == p.replicate_epoch_id
        || p.reference_level[0] == 0
        || p.reference_level[1] <= 0
        || p.horizon_ticks <= 0
        || p.mismatch_budget[0] < 0
        || p.mismatch_budget[1] <= 0
        || !(2..=128).contains(&p.expected_reads.len())
        || p.expected_reads
            .iter()
            .map(|r| &r.read_id)
            .collect::<BTreeSet<_>>()
            .len()
            != p.expected_reads.len()
        || p.expected_reads
            .iter()
            .map(|r| r.event_tick)
            .collect::<BTreeSet<_>>()
            .len()
            < 2
        || p.expected_reads.iter().any(|r| {
            !valid_id(&r.read_id)
                || r.error[0][1] <= 0
                || r.error[1][1] <= 0
                || r.error[0][0] as i128 * r.error[1][1] as i128
                    > r.error[1][0] as i128 * r.error[0][1] as i128
        })
    {
        return Err("invalid registered challenge, history hash, independent epochs, signed standard, signed error bands, or roster".into());
    }
    Ok(())
}
fn same_setup(source: &Value, p: &Plan, epoch: &str) -> Result<bool> {
    if source["path_id"] != p.path_id
        || source["clock_id"] != p.clock_id
        || source["epoch_id"] != epoch
        || source["stimulus_unit"] != p.stimulus_unit
        || source["response_unit"] != p.response_unit
        || source["reference_ids"] != json!([p.reference_id])
    {
        return Ok(false);
    }
    let q: [Fraction; 1] = serde_json::from_value(source["levels"].clone())?;
    Ok(same_fraction(p.reference_level, q[0])?)
}
struct Early {
    p: Plan,
    issued: Value,
    history: Value,
}
fn issue(plan: &[u8], hist: &[u8]) -> Result<Early> {
    let p: Plan = serde_json::from_slice(plan)?;
    plan_shape(&p, hist)?;
    let h = replay(hist)?;
    let hc: Calendar = serde_json::from_slice(hist)?;
    let [low, high] = p.valid_ticks;
    let h_issue = h["issue_tick"]
        .as_i64()
        .ok_or("source issue tick unavailable")?;
    let mut all_ids = hc
        .reads
        .iter()
        .map(|v| v.read_id.as_str())
        .collect::<BTreeSet<_>>();
    let status = if !p.common_physical_clock_and_standard_qualified
        || !p.distinct_preparations_and_cartesian_errors_qualified
    {
        "hold_common_clock_standard_or_error_support_unqualified"
    } else if h["status"] != "identified" {
        "hold_history_rate_not_identified"
    } else if !same_setup(&h, &p, &p.history_epoch_id)? {
        "hold_unmatched_historical_setup"
    } else if !matches!((hc.qualification_ready_tick,hc.reads.iter().filter_map(|r|r.event_tick).min()),(Some(t),Some(first)) if t<first)
        || !(low <= h_issue
            && h_issue < p.issue_tick
            && p.issue_tick <= high
            && low <= p.registered_replicate_tick
            && p.registered_replicate_tick <= p.issue_tick)
        || !matches!(p.basis_ready_tick,Some(t) if low<=t && t<=p.issue_tick)
        || p.expected_reads
            .iter()
            .any(|r| r.event_tick <= p.issue_tick || r.event_tick >= high)
    {
        "hold_challenge_basis_or_registration_not_prospective"
    } else if p.expected_reads.iter().any(|r| !all_ids.insert(&r.read_id)) {
        "hold_reused_read_identity"
    } else {
        "issued"
    };
    let issued = json!({"schema":"clotho.iv-drift-reuse-challenge-issued.v1","plan_sha256":hash(plan),
      "history_sha256":hash(hist),"history_identification_sha256":hash(&serde_json::to_vec(&h)?),
      "issue_tick":p.issue_tick,"valid_ticks":p.valid_ticks,"path_id":p.path_id,"clock_id":p.clock_id,
      "history_epoch_id":p.history_epoch_id,"replicate_epoch_id":p.replicate_epoch_id,
      "signed_standard":p.reference_level,"rate_unit":format!("{}/clock_tick",p.response_unit),
      "history_status":h["status"],"history_rate_cf":if status=="issued"{h["result"]["slope_cf"].clone()}else{Value::Null},
      "status":status});
    Ok(Early {
        p,
        issued,
        history: h,
    })
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Receipt {
    schema: String,
    plan_sha256: String,
    issue_sha256: String,
    path_id: String,
    clock_id: String,
    recorded_tick: Option<i64>,
    #[serde(default)]
    independent_immutable_publication_qualified: bool,
}
fn score(early: Early, sealed: &[u8], raw: &[u8], receipt: Option<&[u8]>) -> Result<Value> {
    let Early {
        p,
        issued,
        history: h,
    } = early;
    if serde_json::to_vec(&issued)? != sealed {
        return Err("supplied issue is not the canonical pre-reveal challenge".into());
    }
    let mut out = json!({"schema":"clotho.iv-drift-reuse-challenge-score.v1",
      "issue_sha256":hash(sealed),"plan_sha256":issued["plan_sha256"],"history_sha256":p.history_sha256,
      "replicate_sha256":hash(raw),"publication_receipt_sha256":receipt.map(hash),"rate_unit":issued["rate_unit"],"response_unit":p.response_unit,
      "status":issued["status"],"result":null});
    if issued["status"] != "issued" {
        return Ok(out);
    }
    let receipt = match receipt {
        None => {
            out["status"] = json!("hold_missing_pre_reveal_publication_receipt");
            return Ok(out);
        }
        Some(b) => serde_json::from_slice::<Receipt>(b)?,
    };
    if receipt.schema != "clotho.iv-drift-reuse-publication.v1"
        || receipt.plan_sha256 != issued["plan_sha256"]
        || receipt.issue_sha256 != hash(sealed)
    {
        return Err("publication receipt is not bound to this exact registered issue".into());
    }
    let first = p
        .expected_reads
        .iter()
        .map(|r| r.event_tick)
        .min()
        .ok_or("empty planned roster")?;
    if !receipt.independent_immutable_publication_qualified
        || receipt.path_id != p.path_id
        || receipt.clock_id != p.clock_id
        || !matches!(receipt.recorded_tick,Some(t) if p.issue_tick<=t && t<first)
    {
        out["status"] = json!("hold_unverified_or_late_pre_reveal_publication");
        return Ok(out);
    }
    let r = replay(raw)?;
    let rc: Calendar = serde_json::from_slice(raw)?;
    if r["status"] != "identified" {
        out["status"] = json!("hold_replicate_not_individually_identified");
        out["replicate_status"] = r["status"].clone();
        return Ok(out);
    }
    if !same_setup(&r, &p, &p.replicate_epoch_id)? {
        out["status"] = json!("hold_unmatched_replicate_setup");
        return Ok(out);
    }
    let r_issue = r["issue_tick"]
        .as_i64()
        .ok_or("missing replayed issue tick")?;
    if rc.registered_tick != p.registered_replicate_tick
        || !matches!(rc.qualification_ready_tick,Some(t) if t<=p.issue_tick)
        || r_issue <= p.issue_tick
        || r_issue > p.valid_ticks[1]
        || rc.reads.len() != p.expected_reads.len()
    {
        out["status"] = json!("hold_replicate_not_preregistered_or_expired");
        return Ok(out);
    }
    for (row, w) in rc.reads.iter().zip(&p.expected_reads) {
        if row.read_id != w.read_id
            || row.event_tick != Some(w.event_tick)
            || !same_band(row.error.ok_or("missing replayed error")?, w.error)?
        {
            out["status"] = json!("hold_replicate_roster_clock_or_error_support_changed");
            return Ok(out);
        }
    }
    let intervals =
        |s: &Value| serde_json::from_value::<[Exact; 2]>(s["result"]["slope_cf"].clone());
    let a = compare(
        &intervals(&h)?,
        &intervals(&r)?,
        p.horizon_ticks,
        p.mismatch_budget,
    )?;
    let common_witness = a.common_weights.as_ref().map(|w| {
        json!({
            "slope_cf":a.common_rate.as_ref().unwrap()[0],"upper_weight_by_block_cf":w
        })
    });
    let witness = |s: &Value| {
        json!({"input_sha256":s["input_sha256"],"slope_cf":s["result"]["slope_cf"],
       "active_pairs":s["result"]["active_pairs"],"ordered_read_ids":s["read_ids"],
       "endpoint_witnesses":s["result"]["witnesses"]})
    };
    let blocks = [&h, &r];
    let conflict = a.separating_blocks.map(|[i, j]| {
        json!({
            "lower_rate_block":i,"upper_rate_block":j,
            "lower_rate_upper_bound_read_pair":blocks[i]["result"]["active_pairs"][1],
            "upper_rate_lower_bound_read_pair":blocks[j]["result"]["active_pairs"][0],
            "separation_cf":a.separation
        })
    });
    out["status"] = json!("scored");
    out["result"] = json!({"shared_rate_decision":if a.common_rate.is_some(){"compatible_not_proven"}else{"falsified_under_registered_bounds"},
     "rate_difference_cf":a.rate_difference,"accumulated_difference_cf":a.accumulated_difference,
     "common_rate_cf":a.common_rate,"separation_cf":a.separation,"horizon_ticks":p.horizon_ticks,
     "mismatch_budget":p.mismatch_budget,"budget_decision":a.budget_decision,
     "block_order":["history","replicate"],"separating_read_pairs":conflict,"block_certificates":[witness(&h),witness(&r)],
     "difference_endpoint_witness_indices":[[1,0],[0,1]],"shared_rate_witness":common_witness});
    Ok(out)
}
pub(super) fn run(cmd: &str, o: &HashMap<String, String>) -> Result<()> {
    let scoring = cmd == "score-iv-drift-reuse-challenge";
    if o.keys().any(|k| {
        !matches!(k.as_str(), "--plan" | "--history" | "--out")
            && !(scoring && matches!(k.as_str(), "--issue" | "--replicate" | "--receipt"))
    }) {
        return Err(
            "unexpected challenge input; never reveal replicate observations during issue".into(),
        );
    }
    let read = |k| read_frozen(Path::new(required(o, k)?));
    let early = issue(&read("--plan")?, &read("--history")?)?;
    let out = if scoring {
        let receipt = if o.contains_key("--receipt") {
            Some(read("--receipt")?)
        } else {
            None
        };
        score(
            early,
            &read("--issue")?,
            &read("--replicate")?,
            receipt.as_deref(),
        )?
    } else {
        early.issued
    };
    publish(Path::new(required(o, "--out")?), &serde_json::to_vec(&out)?)
}
