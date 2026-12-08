//! Label-free issue and a separate exact-byte-bound held scoring command.
use super::{
    create_file, numeric_json::reject_numeric_underflow, repeat_endpoint_command::read_json,
    required, Result,
};
use clotho_core::{
    iv_effective_geometry::EffectiveGeometry,
    iv_interval_partition::PartitionStatus,
    iv_inverse_offset_forward::CurrentBound,
    iv_inverse_offset_search::InverseOffsetConfig,
    iv_inverse_offset_trajectory::{search_inverse_offset_trajectory, OffsetTrajectoryBranch},
    iv_inverse_series_audit::InverseSeriesTrace,
    iv_monotone_inverse::MonotoneSample,
    iv_sampled_first_attainment::{first_attainment, first_attainment_static},
    iv_shared_leaf_curve::{score_shared_leaf_curve, SharedCurveStatus},
    iv_shared_leaf_events::{
        compare_leaf_events, BranchEventQuery, EventCompatibility, LeafBranchEvents, LeafEvents,
        RequestedEvent,
    },
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    fs::File,
    io::Read,
    path::Path,
};

const ISSUE: &str = "clotho.iv-offset-trajectory-issued.v1";
const MAX_ISSUE_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Geometry {
    area_um2: [f64; 2],
    perimeter_um: [f64; 2],
}
impl From<Geometry> for EffectiveGeometry {
    fn from(g: Geometry) -> Self {
        Self { area_um2: g.area_um2, perimeter_um: g.perimeter_um }
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Sample { voltage_v: [f64; 2], current_a: [f64; 2] }
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Trace {
    id: String,
    area_um2: [f64; 2],
    perimeter_um: [f64; 2],
    samples: Vec<Sample>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Branch {
    id: String,
    densities_a_per_um2: Vec<f64>,
    traces: Vec<Trace>,
    query_voltage_v: Vec<[f64; 2]>,
    threshold_a: f64,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    schema: String,
    delta_um: [f64; 2],
    rs_ohm: [f64; 2],
    max_depth: u8,
    max_leaves: usize,
    holdout: Geometry,
    branches: Vec<Branch>,
}
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Registered {
    id: String,
    query_voltage_v: Vec<[f64; 2]>,
    threshold_a: f64,
}
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Cell {
    delta_um: [f64; 2],
    depth: u8,
    status: String,
    exclusion: Option<Value>,
}
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct IssuedBranch {
    current_a: Vec<CurrentBound>,
    candidate_ordinals: Vec<usize>,
    no_hit_possible: bool,
}
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Leaf { cell: usize, branches: Vec<IssuedBranch> }
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Issued {
    schema: String,
    branches: Vec<Registered>,
    cells: Vec<Cell>,
    leaves: Vec<Leaf>,
    scope: String,
}
#[derive(Deserialize)]
#[serde(untagged)]
enum EventInput { Ordinal(usize), Name(String) }
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct HeldBranch {
    id: String,
    observed_a: Vec<Option<[f64; 2]>>,
    event: Option<EventInput>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Held {
    schema: String,
    prediction_sha256: String,
    branches: Vec<HeldBranch>,
}

fn status(s: PartitionStatus) -> &'static str {
    match s {
        PartitionStatus::Excluded => "excluded",
        PartitionStatus::Retained => "retained",
        PartitionStatus::ResolutionLimit => "resolution_limit",
        PartitionStatus::BudgetLimit => "budget_limit",
        PartitionStatus::Adjacent => "adjacent",
    }
}
fn predict(r: Request) -> Result<Issued> {
    if r.schema != "clotho.iv-offset-trajectory-request.v1" {
        return Err("Unsupported trajectory request schema".into());
    }
    let mut data = Vec::new();
    let mut rosters = Vec::new();
    for b in r.branches {
        let traces: Vec<_> = b.traces.into_iter().map(|t| InverseSeriesTrace {
            id: t.id, geometry: EffectiveGeometry { area_um2: t.area_um2, perimeter_um: t.perimeter_um }, samples: t.samples.into_iter().map(|s| {
                MonotoneSample { voltage_v: s.voltage_v, current_a: s.current_a }
            }).collect(),
        }).collect();
        rosters.push(Registered { id: b.id, query_voltage_v: b.query_voltage_v, threshold_a: b.threshold_a });
        data.push((traces, b.densities_a_per_um2));
    }
    let branches: Vec<_> = rosters.iter().zip(&data).map(|(r, (traces, densities))| OffsetTrajectoryBranch {
        id: &r.id, traces, densities, query_v: &r.query_voltage_v, threshold_a: r.threshold_a,
    }).collect();
    let run = search_inverse_offset_trajectory(&branches, r.holdout.into(), InverseOffsetConfig {
        delta_um: r.delta_um, rs_ohm: r.rs_ohm, max_depth: r.max_depth, max_leaves: r.max_leaves,
    })?;
    let cells = run.cells.into_iter().map(|c| Cell {
        delta_um: c.delta_um, depth: c.depth, status: status(c.status).into(),
        exclusion: c.exclusion.map(|(k, cause)| {
            let witnesses: Vec<_> = cause.witness.into_iter().map(|w| json!({
                "j": data[k].0[w.j].id, "k": data[k].0[w.k].id,
                "density_a_per_um2": w.density_a_per_um2,
                "coefficient": w.constraint.coefficient, "voltage_v": w.constraint.voltage_v,
            })).collect();
            json!({"branch": rosters[k].id, "witnesses": witnesses})
        }),
    }).collect();
    let leaves = run.leaves.into_iter().map(|l| Leaf {
        cell: l.cell, branches: l.branches.into_iter().map(|b| IssuedBranch {
            current_a: b.current_a, candidate_ordinals: b.event.candidate_ordinals,
            no_hit_possible: b.event.no_hit_possible,
        }).collect(),
    }).collect();
    Ok(Issued {
        schema: ISSUE.into(), branches: rosters, cells, leaves,
        scope: "Label-free outer trajectory cover. One offset cell is reused across all registered branches. Distinct branch inverse laws and resistance choices within the common prior are allowed. Null current wings are unbounded. Events use forced static voltage order, and are first observed-knot attainment I >= threshold, not interpolated crossings or physical SET/RESET. A surviving leaf does not guarantee a feasible parameter or trajectory.".into(),
    })
}

fn closed([lo, hi]: [f64; 2]) -> bool { lo.is_finite() && hi.is_finite() && lo <= hi }

fn validate_issued(p: &Issued) -> Result<()> {
    if p.schema != ISSUE || !(1..=16).contains(&p.branches.len()) || !(1..=2048).contains(&p.cells.len()) {
        return Err("Invalid issued trajectory schema or roster".into());
    }
    let mut seen = HashSet::new();
    for b in &p.branches {
        if b.id.trim().is_empty() || b.id.len() > 128 || !seen.insert(&b.id)
            || !(1..=128).contains(&b.query_voltage_v.len()) || !b.threshold_a.is_finite()
            || b.query_voltage_v.iter().any(|&v| !closed(v))
        {
            return Err("Invalid issued branch or voltage roster".into());
        }
    }
    let mut surviving = Vec::new();
    for (i, c) in p.cells.iter().enumerate() {
        if !closed(c.delta_um) || c.depth > 64
            || (i > 0 && p.cells[i-1].delta_um[1] != c.delta_um[0])
            || (p.cells.len() > 1 && c.delta_um[0] == c.delta_um[1])
        {
            return Err("Invalid closed issued offset partition".into());
        }
        match c.status.as_str() {
            "excluded" if c.exclusion.is_some() => (),
            "retained" | "resolution_limit" | "budget_limit" | "adjacent" if c.exclusion.is_none() => surviving.push(i),
            _ => return Err("Invalid issued cell classification".into()),
        }
    }
    if !p.leaves.iter().map(|l| l.cell).eq(surviving) {
        return Err("Issued leaf roster differs from the retained cell roster".into());
    }
    for l in &p.leaves {
        if l.branches.len() != p.branches.len() {
            return Err("Issued leaf branch count differs from the registered roster".into());
        }
        for (b, registered) in l.branches.iter().zip(&p.branches) {
            if b.current_a.len() != registered.query_voltage_v.len() {
                return Err("Issued leaf knot count differs from the registered roster".into());
            }
            let events = first_attainment_static(&registered.query_voltage_v, &b.current_a, registered.threshold_a)?
                .ok_or("Issued current bounds contradict their registered static voltage order")?;
            if b.candidate_ordinals != events.candidate_ordinals || b.no_hit_possible != events.no_hit_possible {
                return Err("Issued event candidates disagree with issued current bounds".into());
            }
        }
    }
    Ok(())
}

fn event_status(s: EventCompatibility) -> &'static str {
    match s {
        EventCompatibility::Unscored => "unscored",
        EventCompatibility::NoSurvivingLeaf => "no_surviving_leaf",
        EventCompatibility::ExcludedByBranch => "excluded_by_branch",
        EventCompatibility::ExcludedByJoint => "excluded_by_joint",
        EventCompatibility::NotExcluded => "common_leaf_not_excluded",
    }
}

fn curve_status(s: SharedCurveStatus) -> &'static str {
    match s {
        SharedCurveStatus::NoObservedKnots => "unscored",
        SharedCurveStatus::NoSurvivingLeaves => "no_surviving_leaf",
        SharedCurveStatus::PointwiseContradiction => "excluded_at_knot",
        SharedCurveStatus::CrossLeafOnly => "excluded_by_joint",
        SharedCurveStatus::CommonLeafNotExcluded => "common_leaf_not_excluded",
    }
}

// None denotes disjoint. An entirely unknown observation does not narrow.
fn narrowed(b: CurrentBound, obs: Option<[f64; 2]>) -> Option<CurrentBound> {
    let Some([lo, hi]) = obs else { return Some(b); };
    let lo = b[0].map_or(lo, |v| v.max(lo));
    let hi = b[1].map_or(hi, |v| v.min(hi));
    (lo <= hi).then_some([Some(lo), Some(hi)])
}

fn score(p: Issued, h: Held, digest: String) -> Result<Value> {
    if h.schema != "clotho.iv-offset-trajectory-score-request.v1"
        || h.prediction_sha256 != digest || p.branches.len() != h.branches.len()
    {
        return Err("Held score schema, prediction digest, or branch roster mismatch".into());
    }
    validate_issued(&p)?;
    let mut queries = Vec::new();
    let mut all_observed = Vec::new();
    for (held, b) in h.branches.iter().zip(&p.branches) {
        if held.id != b.id || held.observed_a.len() != b.query_voltage_v.len()
            || held.observed_a.iter().flatten().any(|&r| !closed(r))
        {
            return Err("Held branch ID, observed roster, or interval is invalid".into());
        }
        let requested = match held.event.as_ref() {
            None => None,
            Some(EventInput::Ordinal(n)) if *n < held.observed_a.len() => Some(RequestedEvent::Hit(*n)),
            Some(EventInput::Name(n)) if n == "no_hit" => Some(RequestedEvent::NoHit),
            _ => return Err("Held event must be a zero-based in-roster ordinal, no_hit, or null".into()),
        };
        let bands: Vec<_> = held.observed_a.iter().map(|v| v.map_or([None, None], |[lo, hi]| [Some(lo), Some(hi)])).collect();
        let independent = first_attainment(&bands, b.threshold_a)?;
        if !admits(requested.as_ref(), &independent.candidate_ordinals, independent.no_hit_possible) {
            return Err("Held event contradicts its own observed current bounds".into());
        }
        queries.push(BranchEventQuery { branch: b.id.clone(), knots: held.observed_a.len(), requested });
        all_observed.extend_from_slice(&held.observed_a);
    }
    let values: Vec<_> = p.leaves.iter().map(|l| (l.cell,
        l.branches.iter().flat_map(|b| b.current_a.iter().copied()).collect(),
    )).collect();
    let events: Vec<_> = p.leaves.iter().map(|l| LeafEvents { leaf: l.cell, branches: l.branches.iter().zip(&p.branches).map(|(b, r)| {
        LeafBranchEvents { branch: r.id.clone(), indices: b.candidate_ordinals.clone(), no_hit: b.no_hit_possible }
    }).collect() }).collect();
    let current = score_shared_leaf_curve(&values, &all_observed)?;
    let event = compare_leaf_events(&queries, &events)?;
    let scored = current.observed_knots > 0 || queries.iter().any(|q| q.requested.is_some());
    let mut together = Vec::new();
    if scored {
        'leaf: for l in &p.leaves {
            for (k, ((issued, hold), q)) in l.branches.iter().zip(&h.branches).zip(&queries).enumerate() {
                let Some(bounds) = issued.current_a.iter().zip(&hold.observed_a)
                    .map(|(&b, &o)| narrowed(b, o)).collect::<Option<Vec<_>>>()
                    else { continue 'leaf; };
                let Some(a) = first_attainment_static(&p.branches[k].query_voltage_v, &bounds, p.branches[k].threshold_a)?
                    else { continue 'leaf; };
                if !admits(q.requested.as_ref(), &a.candidate_ordinals, a.no_hit_possible) {
                    continue 'leaf;
                }
            }
            together.push(l.cell);
        }
    }
    let combined = if !scored { "unscored" }
        else if p.leaves.is_empty() { "no_surviving_leaf" }
        else if together.is_empty() { "excluded_by_joint" }
        else { "common_leaf_not_excluded" };
    let roster: Vec<_> = p.branches.iter().map(|r| json!({"id": r.id,"knots": r.query_voltage_v.len()})).collect();
    Ok(json!({
        "schema": "clotho.iv-offset-trajectory-scored.v1", "prediction_sha256": digest, "branches":roster,
        "current": {"status":curve_status(current.status),"observed_knots":current.observed_knots,
            "pointwise_intersects":current.pointwise_intersects,"first_disjoint":current.first_disjoint,"common_cells":current.common_cells,"fully_bounded_common_cells":current.fully_bounded_common_cells},
        "event":{"status":event_status(event.status),"pointwise":event.pointwise,"common_cells":event.matching_leaves,"first_rejections":event.first_rejections},
        "combined":{"status":combined,"common_cells":together},
        "scope":"Score supplied held observations on the exact issued bytes and registered acquisition ordinals. Common-cell compatibility on these outer intervals does not identify a physical trajectory or prove issuance chronology. The caller attests that held acquisition ordinals match the registered voltage windows. Null observations remain absent."
    }))
}

fn admits(q: Option<&RequestedEvent>, indices: &[usize], no_hit: bool) -> bool {
    match q {
        None => true,
        Some(RequestedEvent::Hit(n)) => indices.binary_search(n).is_ok(),
        Some(RequestedEvent::NoHit) => no_hit,
    }
}

fn read_issued(path: &Path) -> Result<(Issued, String)> {
    if !path.metadata()?.is_file() { return Err("Prediction must be a regular file".into()); }
    let file = File::open(path)?;
    if !file.metadata()?.is_file() { return Err("Prediction must be a regular file".into()); }
    let mut bytes = Vec::new();
    file.take(MAX_ISSUE_BYTES + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_ISSUE_BYTES { return Err("Issued trajectory exceeds 64 MiB".into()); }
    reject_numeric_underflow(&bytes)?;
    Ok((serde_json::from_slice(&bytes)?, format!("{:x}", Sha256::digest(&bytes))))
}

pub(super) fn run(opts: &HashMap<String, String>, scoring: bool) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out" && (!scoring || k != "--prediction")) {
        return Err("Unknown trajectory option".into());
    }
    let input = Path::new(required(opts, "--input")?);
    let out = Path::new(required(opts, "--out")?);
    let bytes = if scoring {
        let (issued, digest) = read_issued(Path::new(required(opts, "--prediction")?))?;
        serde_json::to_vec(&score(issued, read_json(input)?, digest)?)?
    } else {
        let bytes = serde_json::to_vec(&predict(read_json(input)?)?)?;
        if bytes.len() as u64 > MAX_ISSUE_BYTES { return Err("Issued trajectory exceeds 64 MiB".into()); }
        bytes
    };
    create_file(out, &bytes)
}
