//! Transport a replayed historical slope set, not a fitted intercept or held response.
use super::{
    iv_repeat_drift_command::replay,
    iv_shared_lead_tree_score::read_frozen,
    iv_spacetime_reference_band_command::{evaluate, prepare_query, Query as Forecast},
    iv_square_transfer_command::valid_id,
    required,
    ridge_inference::publish,
    Result,
};
use clotho_core::iv_short_clock_moments::Exact;
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeSet, HashMap},
    path::Path,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Acquisition {
    read_id: String,
    reference_id: String,
    event_tick: i64,
    path_id: String,
    clock_id: String,
    epoch_id: String,
    stimulus_unit: String,
    response_unit: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Transfer {
    schema: String,
    calibration_sha256: String,
    identification_sha256: String,
    epoch_id: String,
    stimulus_unit: String,
    registered_tick: i64,
    qualification_ready_tick: Option<i64>,
    #[serde(default)]
    common_additive_rate_through_targets_qualified: bool,
    #[serde(default)]
    separate_static_responses_and_error_sets_qualified: bool,
    #[serde(default)]
    preregistered_acquisitions_and_targets: bool,
    fresh_acquisitions: [Acquisition; 4],
    forecast: Forecast,
}
// Subset extracted ONLY after full strict typed replay validated the original bytes.
#[derive(Deserialize)]
struct Calendar {
    registered_tick: i64,
    qualification_ready_tick: Option<i64>,
    reads: Vec<Event>,
}
#[derive(Deserialize)]
struct Event {
    read_id: String,
    event_tick: Option<i64>,
}
fn hash(raw: &[u8]) -> String {
    format!("{:x}", Sha256::digest(raw))
}

fn transfer(cal: &[u8], issued: &[u8], input: &[u8]) -> Result<Value> {
    let t: Transfer = serde_json::from_slice(input)?;
    let (hcal, hissue, hin) = (hash(cal), hash(issued), hash(input));
    if t.schema != "clotho.iv-repeat-drift-transfer.v1"
        || !valid_id(&t.epoch_id)
        || t.calibration_sha256 != hcal
        || t.identification_sha256 != hissue
        || t.forecast.slope_per_tick.is_some()
        || t.forecast.independent_slope_bound_qualified
    {
        return Err("wrong transfer schema, epoch, digest, or caller-supplied slope".into());
    }
    let ident = replay(cal)?;
    if serde_json::to_vec(&ident)? != issued {
        return Err(
            "identified packet is not the exact canonical replay of the supplied calibration"
                .into(),
        );
    }
    let c: Calendar = serde_json::from_slice(cal)?;
    let source_status = ident["status"]
        .as_str()
        .ok_or("missing identification status")?;
    let (f, mut base, fam) =
        prepare_query(t.forecast, input, "clotho.iv-spacetime-reference-band.v1")?;
    let ids: Vec<_> = t.fresh_acquisitions.iter().map(|a| &a.read_id).collect();
    let mut out = json!({"schema":"clotho.iv-repeat-drift-transfer-predicted.v1",
        "input_sha256":hin,"calibration_sha256":hcal,"identification_sha256":hissue,
        "source_status":source_status,"source_slope_cf":ident["result"]["slope_cf"],
        "path_id":f.path_id,"clock_id":f.clock_id,"epoch_id":t.epoch_id,
        "stimulus_unit":t.stimulus_unit,"response_unit":f.signal_unit,"issue_tick":f.issue_tick,
        "fresh_read_ids":ids,"targets":f.targets,"status":null,"result":null
    });
    let mut cal_ids: BTreeSet<_> = c.reads.iter().map(|r| r.read_id.as_str()).collect();
    let hits = t
        .fresh_acquisitions
        .iter()
        .any(|a| !valid_id(&a.read_id) || !cal_ids.insert(&a.read_id));
    if hits {
        out["status"] = json!("hold_duplicate_or_invalid_acquisition_identity");
        return Ok(out);
    }
    if source_status != "identified" && source_status != "unbounded" {
        out["status"] = json!("hold_source_calibration_not_feasible_or_qualified");
        return Ok(out);
    }
    if fam.is_none() {
        out["status"] = base["status"].clone();
        return Ok(out);
    }
    if !t.common_additive_rate_through_targets_qualified
        || !t.separate_static_responses_and_error_sets_qualified
        || !t.preregistered_acquisitions_and_targets
    {
        out["status"] = json!("hold_unqualified_transfer_law_or_design");
        return Ok(out);
    }
    if ident["path_id"].as_str() != Some(f.path_id.as_str())
        || ident["clock_id"].as_str() != f.clock_id.as_deref()
        || ident["epoch_id"].as_str() != Some(t.epoch_id.as_str())
        || ident["response_unit"].as_str() != Some(f.signal_unit.as_str())
        || ident["stimulus_unit"].as_str() != Some(t.stimulus_unit.as_str())
        || t.fresh_acquisitions.iter().zip(&f.reads).any(|(a, r)| {
            a.reference_id != r.reference_id
                || a.event_tick != r.event_tick
                || a.path_id != r.path_id
                || Some(a.clock_id.as_str()) != r.clock_id.as_deref()
                || a.epoch_id != t.epoch_id
                || a.stimulus_unit != t.stimulus_unit
                || a.response_unit != r.signal_unit
        })
    {
        out["status"] = json!("hold_transfer_route_epoch_unit_or_binding_mismatch");
        return Ok(out);
    }
    let old_issue = ident["issue_tick"]
        .as_i64()
        .ok_or("invalid canonical issue time")?;
    let win: [i64; 2] = serde_json::from_value(ident["valid_ticks"].clone())?;
    let valid = |v: i64| (win[0]..=win[1]).contains(&v);
    let first = c
        .reads
        .iter()
        .filter_map(|r| r.event_tick)
        .min()
        .ok_or("missing replayed times")?;
    if t.registered_tick > c.registered_tick
        || t.registered_tick > f.plan_tick
        || !matches!(c.qualification_ready_tick, Some(v) if v<first)
        || f.plan_tick >= first
        || !matches!(t.qualification_ready_tick,Some(v) if t.registered_tick<=v && v<first)
        || !valid(f.issue_tick)
        || f.reads
            .iter()
            .any(|r| r.event_tick <= old_issue || !valid(r.event_tick))
        || f.targets
            .iter()
            .any(|x| x.tick <= f.issue_tick || !valid(x.tick))
    {
        out["status"] = json!("hold_transfer_chronology_or_expired_calibration");
        return Ok(out);
    }
    let fam = if source_status == "identified" {
        let endpoints: [Exact; 2] = serde_json::from_value(ident["result"]["slope_cf"].clone())?;
        Some(
            fam.ok_or("qualified forecast missing")?
                .with_identified_slope(&endpoints)?,
        )
    } else {
        fam
    };
    evaluate(&f, &mut base, fam)?;
    // Link each fresh endpoint to an actual historical slope witness. With an
    // unbounded consistent source, point() uses the all-slopes base at beta=0
    // when drift cancels. Never manufacture an endpoint for an unbounded row.
    if let Some(rows) = base["result"].as_array_mut() {
        for row in rows {
            if let Some(ws) = row["witnesses"].as_array_mut() {
                for w in ws {
                    let key = &w["slope_per_tick_cf"];
                    if source_status == "identified" {
                        let history = ident["result"]["witnesses"]
                            .as_array()
                            .ok_or("missing historical witnesses")?;
                        let idx = history
                            .iter()
                            .position(|h| &h["slope_cf"] == key)
                            .ok_or("no historical witness for forecast endpoint")?;
                        w["source_witness_index"] = json!(idx);
                    } else if &ident["result"]["base"]["slope_cf"] == key {
                        w["source_all_slopes_base"] = json!(true);
                    } else {
                        return Err("no historical base witness for cancelled forecast".into());
                    }
                }
            }
        }
    }
    out["status"] = base["status"].clone();
    out["result"] = base["result"].take();
    Ok(out)
}

pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| {
        !matches!(
            k.as_str(),
            "--input" | "--calibration" | "--identified" | "--out"
        )
    }) {
        return Err("unexpected repeat-drift transfer option".into());
    }
    let read = |k| read_frozen(Path::new(required(opts, k)?));
    let v = transfer(
        &read("--calibration")?,
        &read("--identified")?,
        &read("--input")?,
    )?;
    publish(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&v)?,
    )
}
