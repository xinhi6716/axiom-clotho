//! Strict pretarget I/O adapter for the common-route multi-reference polytope.
use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::{
    iv_multi_reference_fifth::{forecast, Joint, Read as BandRead},
    iv_reference_mode_observability::{timing_eligible, Fraction as F},
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::{BTreeSet, HashMap},
    path::Path,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RegisteredRead {
    id: String,
    tick: u8,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Clock {
    registered_reads: Option<Vec<RegisteredRead>>,
    origin_s: F,
    spacing_s: F,
    calibration_frozen_s: F,
    as_of_s: F,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Transfer {
    rates_per_tick: [F; 2],
    monitor_loadings: [F; 2],
    fifth_loading: [F; 2],
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Qualifications {
    independently_calibrated_modes_and_loadings: bool,
    common_amplitudes_and_offset_correction: bool,
    achieved_point_grid_and_same_plane: bool,
    known_timing_and_provenance: bool,
    joint_reference_bounds: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct R {
    id: String,
    tick: u8,
    attained_s: Option<F>,
    received_s: Option<F>,
    truth_band: Option<[F; 2]>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Packet {
    schema: String,
    case_id: String,
    signal_unit: String,
    qualifications: Qualifications,
    clock: Option<Clock>,
    transfer: Option<Transfer>,
    reads: Vec<R>,
}
fn score(mut p: Packet) -> Result<Value> {
    if p.schema != "clotho.iv-multi-reference-fifth-query.v1"
        || !valid_id(&p.case_id)
        || !matches!(p.signal_unit.as_str(), "A" | "V")
        || !(3..=4).contains(&p.reads.len())
        || p.reads.iter().any(|r| !valid_id(&r.id))
    {
        return Err(
            "expected multi-reference fifth schema, A/V, valid IDs and 3 or 4 reads".into(),
        );
    }
    let mut out = json!({"schema":"clotho.iv-multi-reference-fifth-result.v1","case_id":p.case_id,"signal_unit":p.signal_unit,
        "status":null,"fifth_fixture_bounds_cf":null,"joint_width_cf":null,"endpoint_amplitudes_cf":null,
        "amplitude_vertices_cf":null,"pairs":null,"narrowest_pairs":null,"narrowest_pair_width_cf":null,"conflicting_ticks":null,
        "scope":"Pretarget conditional fixture support, not a fifth DUT forecast; no material attribution, prior, hardware validation or authentication of supplied qualifications."});
    let q = p.qualifications;
    if !(q.independently_calibrated_modes_and_loadings
        && q.common_amplitudes_and_offset_correction
        && q.achieved_point_grid_and_same_plane
        && q.known_timing_and_provenance
        && q.joint_reference_bounds)
    {
        out["status"] = json!("hold_unqualified_reference_transfer");
        return Ok(out);
    }
    p.reads.sort_by_key(|r| r.tick);
    if p.reads.iter().map(|r| &r.id).collect::<BTreeSet<_>>().len() != p.reads.len()
        || p.reads.windows(2).any(|w| w[0].tick == w[1].tick)
    {
        out["status"] = json!("hold_repeated_acquisition_identity_or_tick");
        return Ok(out);
    }
    let Some(c)=p.clock else{out["status"]=json!("hold_unknown_clock");return Ok(out);};
    let Some(roster)=c.registered_reads else {
        out["status"]=json!("hold_unknown_registered_roster");return Ok(out);
    };
    if !(3..=4).contains(&roster.len()) || roster.iter().any(|r| !valid_id(&r.id) || r.tick > 3) {
        return Err("invalid registered roster".into());
    }
    let declared = roster
        .iter()
        .map(|r| (&r.id, r.tick))
        .collect::<BTreeSet<_>>();
    let given = p
        .reads
        .iter()
        .map(|r| (&r.id, r.tick))
        .collect::<BTreeSet<_>>();
    if roster.len() != declared.len() || declared != given {
        out["status"] = json!("hold_registered_roster_mismatch");
        return Ok(out);
    }
    for w in p.reads.windows(2) {
        let (Some(a),Some(b),Some(ca),Some(cb))=(w[0].attained_s,w[1].attained_s,w[0].received_s,w[1].received_s) else{
            out["status"]=json!("hold_unknown_clock");return Ok(out);};
        if !timing_eligible(
            c.origin_s,
            c.spacing_s,
            [w[0].tick, w[1].tick],
            [a, b],
            [ca, cb],
            c.calibration_frozen_s,
            c.as_of_s,
        )? {
            out["status"] = json!("hold_misaligned_or_out_of_time");
            return Ok(out);
        }
    }
    let Some(t)=p.transfer else{out["status"]=json!("hold_missing_transfer_or_read");return Ok(out);};
    let reads = p
        .reads
        .iter()
        .map(|r| {
            Some(BandRead {
                tick: r.tick,
                truth_band: r.truth_band?,
            })
        })
        .collect::<Option<Vec<_>>>();
    let Some(reads)=reads else{out["status"]=json!("hold_missing_transfer_or_read");return Ok(out);};
    let r = forecast(
        t.rates_per_tick,
        t.monitor_loadings,
        t.fifth_loading,
        &reads,
    )?;
    out["read_ids_tick_order"] = json!(p.reads.iter().map(|a| &a.id).collect::<Vec<_>>());
    out["pairs"]=json!(r.pairs.iter().map(|a|json!({"ticks":a.ticks,"fixture_bounds_cf":a.fixture_bounds_cf,"width_cf":a.width_cf})).collect::<Vec<_>>());
    out["narrowest_pairs"] = json!(r.narrowest_pairs);
    out["narrowest_pair_width_cf"] = json!(r.narrowest_pair_width_cf);
    match r.joint {
        Joint::Empty { conflicting_ticks } => {
            out["status"] = json!("incompatible_reference_bands");
            out["conflicting_ticks"] = json!(conflicting_ticks);
        }
        Joint::Bounded(b) => {
            out["status"] = json!("bounded_fixture_at_fifth");
            out["fifth_fixture_bounds_cf"] = json!(b.fifth_fixture_bounds_cf);
            out["joint_width_cf"] = json!(b.joint_width_cf);
            out["endpoint_amplitudes_cf"] = json!(b.endpoint_amplitudes_cf);
            out["amplitude_vertices_cf"] = json!(b.amplitude_vertices_cf);
        }
    }
    Ok(out)
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("unexpected multi-reference fifth option".into());
    }
    let p = serde_json::from_slice(&read_frozen(Path::new(required(opts, "--input")?))?)?;
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&score(p)?)?,
    )
}
