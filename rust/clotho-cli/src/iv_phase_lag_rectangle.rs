//! Outcome-blind exact common support for equal-budget phase-by-lag masks.
//! Uses only archival attained coordinates and metadata; never ingests current.
use super::{create_file, iv_shared_lead_tree_score::read_frozen, required, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeSet, HashMap},
    path::Path,
};

const CELLS: [&str; 4] = ["near_outward", "near_return", "far_outward", "far_return"];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Menu {
    schema: String,
    owner_id: String,
    waveform_id: String,
    fixture_path_id: String,
    target_contract_id: String,
    block_id: String,
    tick_ps: u64,
    qualified_same_block_and_clock: bool,
    frozen_outcome_blind_roster: bool,
    anchor_ordinal: u32,
    target_ordinal: u32,
    anchor_uv: i64,
    probe_uv: i64,
    anchor_phase: Phase,
    anchor_lag_ticks: i64,
    lag_ticks: [i64; 2],
    issue_lead_ticks: i64,
    episodes: Vec<Episode>,
}

#[derive(Deserialize, Copy, Clone, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
enum Phase {
    Outward,
    Return,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Episode {
    trace_id: String,
    registered_tick: i64,
    target_tick: i64,
    points: Vec<Point>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Point {
    ordinal: u32,
    tick: i64,
    available_tick: Option<i64>,
    uv: i64,
}

fn id(s: &str) -> bool {
    s.len() <= 128
        && s.as_bytes()
            .first()
            .map_or(false, u8::is_ascii_alphanumeric)
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b':' | b'_' | b'-'))
}
fn minus(a: i64, b: i64) -> Result<i64> {
    a.checked_sub(b)
        .ok_or_else(|| "Clock subtraction overflows i64".into())
}

impl Menu {
    fn validate(&self) -> Result<()> {
        if self.schema != "clotho.iv-phase-lag-rectangle.v1"
            || [
                &self.owner_id,
                &self.waveform_id,
                &self.fixture_path_id,
                &self.target_contract_id,
                &self.block_id,
            ]
            .iter()
            .any(|s| !id(s))
            || self.tick_ps == 0
            || self.anchor_ordinal < 2
            || self.anchor_ordinal >= self.target_ordinal
            || self.anchor_uv == 0
            || self.probe_uv == 0
            || !(0 < self.issue_lead_ticks
                && self.issue_lead_ticks < self.lag_ticks[0]
                && self.lag_ticks[0] < self.lag_ticks[1]
                && self.lag_ticks[1] < self.anchor_lag_ticks)
            || self.episodes.is_empty()
            || self.episodes.len() > 128
        {
            return Err("Invalid registered block, tick resolution, signed voltages, anchor, target, lag order, or roster size (1..128)".into());
        }
        let mut ids = BTreeSet::new();
        for e in &self.episodes {
            let issue = minus(e.target_tick, self.issue_lead_ticks)?;
            let anchor = minus(e.target_tick, self.anchor_lag_ticks)?;
            if !id(&e.trace_id)
                || !ids.insert(&e.trace_id)
                || e.points.len() > 4096
                || e.registered_tick >= anchor
            {
                return Err("Invalid or duplicate episode, oversized prefix, or registration not before anchor".into());
            }
            if e.points
                .windows(2)
                .any(|w| w[0].ordinal >= w[1].ordinal || w[0].tick >= w[1].tick)
                || e.points.iter().any(|p| {
                    p.ordinal == 0
                        || p.ordinal >= self.target_ordinal
                        || p.tick <= e.registered_tick
                        || p.tick >= issue
                        || p.available_tick.map_or(false, |a| a < p.tick)
                })
            {
                return Err("Prefix violates acquisition order, pre-registration, strict issue cutoff, or metadata availability chronology".into());
            }
        }
        Ok(())
    }
}

// Classify only a documented adjacent attained edge. No interpolation or
// nearest timestamp; a plateau, missing ordinal, or crossed sign gives no edge.
fn phase(e: &Episode, i: usize, issue: i64) -> std::result::Result<Phase, &'static str> {
    let p = &e.points[i];
    let prev = i
        .checked_sub(1)
        .and_then(|j| e.points.get(j))
        .ok_or("missing_immediate_predecessor")?;
    if prev.ordinal.checked_add(1) != Some(p.ordinal) {
        return Err("missing_immediate_predecessor");
    }
    if [prev, p]
        .iter()
        .any(|x| !x.available_tick.map_or(false, |t| t < issue))
    {
        return Err("metadata_unavailable_before_issue");
    }
    if p.uv == 0 || prev.uv != 0 && prev.uv.signum() != p.uv.signum() {
        return Err("zero_or_polarity_crossing");
    }
    if prev.uv == p.uv {
        return Err("attained_plateau");
    }
    Ok(if (p.uv > 0) == (p.uv > prev.uv) {
        Phase::Outward
    } else {
        Phase::Return
    })
}

struct Support<'a> {
    e: &'a Episode,
    probes: [Option<u32>; 4],
    mask: u8,
    note: Value,
}

fn support<'a>(m: &Menu, e: &'a Episode) -> Result<Support<'a>> {
    let issue = minus(e.target_tick, m.issue_lead_ticks)?;
    let anchor_tick = minus(e.target_tick, m.anchor_lag_ticks)?;
    let anchor = e
        .points
        .binary_search_by_key(&m.anchor_ordinal, |p| p.ordinal);
    let anchor_ok = match anchor {
        Err(_) => Err("missing_registered_anchor"),
        Ok(i) if e.points[i].tick != anchor_tick || e.points[i].uv != m.anchor_uv => {
            Err("anchor_signed_coordinate_or_lag_mismatch")
        }
        Ok(i) => phase(e, i, issue).and_then(|p| {
            if p == m.anchor_phase {
                Ok(())
            } else {
                Err("anchor_phase_mismatch")
            }
        }),
    };
    let mut probes = [None; 4];
    let mut diagnostics = Vec::new();
    for (j, lag) in m.lag_ticks.iter().enumerate() {
        let when = minus(e.target_tick, *lag)?;
        let slot: std::result::Result<(usize, u32), &str> = anchor_ok.and_then(|_| {
            let i = e
                .points
                .binary_search_by_key(&when, |p| p.tick)
                .map_err(|_| "no_exact_acquisition_tick")?;
            let p = &e.points[i];
            if p.ordinal <= m.anchor_ordinal || p.uv != m.probe_uv {
                return Err("probe_order_or_signed_voltage_mismatch");
            }
            let sign = phase(e, i, issue)?;
            Ok((2 * j + usize::from(sign == Phase::Return), p.ordinal))
        });
        match slot {
            Ok((c, k)) => {
                probes[c] = Some(k);
                diagnostics.push(json!({"lag_ticks":lag,"cell":CELLS[c],"probe_ordinal":k}));
            }
            Err(reason) => {
                diagnostics.push(json!({"lag_ticks":lag,"hold":reason}));
            }
        }
    }
    let mask = probes
        .iter()
        .enumerate()
        .fold(0, |q, (j, v)| q | (u8::from(v.is_some()) << j));
    Ok(Support {
        e,
        probes,
        mask,
        note: json!({"trace_id":e.trace_id,"eligible_cell_mask":mask,"anchor_hold":anchor_ok.err(), "lag_diagnostics":diagnostics}),
    })
}

// Hall for equally many copies of four cell types. The obstruction for k+1
// is a verifiable *distinct trace roster* rather than a missing marginal count.
fn hall(masks: &[u8]) -> (usize, u8) {
    let n = |s: u8| masks.iter().filter(|&&m| m & s != 0).count();
    let k = (1u8..16)
        .map(|s| n(s) / s.count_ones() as usize)
        .min()
        .unwrap();
    let obstruction = (1u8..16)
        .filter(|&s| n(s) < (k + 1) * s.count_ones() as usize)
        .min_by_key(|&s| (s.count_ones(), s))
        .unwrap();
    (k, obstruction)
}

fn augment(slot: usize, masks: &[u8], taken: &mut [Option<usize>], seen: &mut [bool]) -> bool {
    for i in 0..masks.len() {
        if seen[i] || masks[i] & (1 << (slot % 4)) == 0 {
            continue;
        }
        seen[i] = true;
        if taken[i].map_or(true, |s| augment(s, masks, taken, seen)) {
            taken[i] = Some(slot);
            return true;
        }
    }
    false
}

fn evaluate(m: &Menu, sha: &str) -> Result<Value> {
    m.validate()?;
    let mut out = json!({"schema":"clotho.iv-phase-lag-rectangle.report.v1","source_sha256":sha,
        "owner_id":m.owner_id,"block_id":m.block_id,"waveform_id":m.waveform_id,"fixture_path_id":m.fixture_path_id,
        "target_contract_id":m.target_contract_id,"tick_ps":m.tick_ps,"cell_names":CELLS,"lag_ticks":m.lag_ticks,
        "anchor_uv":m.anchor_uv,"probe_uv":m.probe_uv,"anchor_lag_ticks":m.anchor_lag_ticks,"issue_lead_ticks":m.issue_lead_ticks,
        "currents_per_episode_if_executed":2,"registered_trace_count":m.episodes.len(),"rectangles":[],
        "scope":"archival_within_owner_mask_support_only_no_phase_effect_or_forecast_score"});
    if !m.qualified_same_block_and_clock || !m.frozen_outcome_blind_roster {
        out["status"] = json!("hold_unqualified");
        out["qualification"] = json!({"qualified_same_block_and_clock":m.qualified_same_block_and_clock,"frozen_outcome_blind_roster":m.frozen_outcome_blind_roster});
        out["max_disjoint_rectangles"] = Value::Null;
        return Ok(out);
    }
    let mut supports = m
        .episodes
        .iter()
        .map(|e| support(m, e))
        .collect::<Result<Vec<_>>>()?;
    supports.sort_by(|a, b| a.e.trace_id.cmp(&b.e.trace_id));
    let masks = supports.iter().map(|s| s.mask).collect::<Vec<_>>();
    let (k, ob) = hall(&masks);
    let counts = (0..4)
        .map(|c| masks.iter().filter(|&&m| m & (1 << c) != 0).count())
        .collect::<Vec<_>>();
    let neighbors = supports
        .iter()
        .filter(|s| s.mask & ob != 0)
        .map(|s| s.e.trace_id.as_str())
        .collect::<Vec<_>>();
    out["status"] = json!(if k == 0 {
        "hold_no_disjoint_rectangle"
    } else {
        "eligible_exact_rectangles"
    });
    out["max_disjoint_rectangles"] = json!(k);
    out["marginal_trace_counts"] = json!(counts);
    out["episode_support"] = json!(supports.iter().map(|s| &s.note).collect::<Vec<_>>());
    out["next_rectangle_obstruction"] = json!({"requested_rectangle_count":k+1,"cell_mask":ob,
        "cells":(0..4).filter(|c|ob&(1<<c)!=0).map(|c|CELLS[c]).collect::<Vec<_>>(),
        "needed_distinct_traces":(k+1)*ob.count_ones() as usize,"available_distinct_traces":neighbors.len(),"eligible_neighbor_trace_ids":neighbors});
    let mut taken = vec![None; supports.len()];
    for s in 0..4 * k {
        if !augment(s, &masks, &mut taken, &mut vec![false; supports.len()]) {
            return Err(
                "Internal consistency error: failed to match a Hall-certified design".into(),
            );
        }
    }
    let mut assigned = vec![None; 4 * k];
    for (i, x) in taken.iter().enumerate() {
        if let Some(s) = x {
            assigned[*s] = Some(i);
        }
    }
    let mut rectangles = Vec::new();
    for (r, ids) in assigned.chunks_exact(4).enumerate() {
        let mut rows = Vec::new();
        for (c, i) in ids.iter().enumerate() {
            let s = &supports[i.ok_or("Unassigned design slot")?];
            let e = s.e;
            let ord = s.probes[c].ok_or("Assigned design slot without an exact coordinate")?;
            rows.push(json!({"cell":CELLS[c],"trace_id":e.trace_id, "phase":if c%2==0{"outward"}else{"return"},"lag_ticks":m.lag_ticks[c/2],
                "target_tick":e.target_tick,"target_ordinal":m.target_ordinal,"issue_tick":minus(e.target_tick,m.issue_lead_ticks)?,
                "anchor_ordinal":m.anchor_ordinal,"anchor_tick":minus(e.target_tick,m.anchor_lag_ticks)?,
                "probe_ordinal":ord,"probe_tick":minus(e.target_tick,m.lag_ticks[c/2])?,"read_ordinals":[m.anchor_ordinal,ord]}));
        }
        rectangles.push(json!({"rectangle_index":r,"rows":rows}));
    }
    out["rectangles"] = json!(rectangles);
    Ok(out)
}

pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("Unknown phase/lag design option".into());
    }
    let bytes = read_frozen(Path::new(required(opts, "--input")?))?;
    let m: Menu = serde_json::from_slice(&bytes)?;
    let sha = format!("{:x}", Sha256::digest(&bytes));
    let report = evaluate(&m, &sha)?;
    let mut rendered = serde_json::to_vec_pretty(&report)?;
    rendered.push(b'\n');
    create_file(Path::new(required(opts, "--out")?), &rendered)
}
