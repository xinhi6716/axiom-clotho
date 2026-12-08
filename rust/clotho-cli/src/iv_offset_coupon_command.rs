//! Frozen coupon assignment and separate target-label-free conditioning.
use super::{create_file, numeric_json::reject_numeric_underflow, repeat_endpoint_command::read_json, required, Result};
use clotho_core::{
    iv_effective_geometry::EffectiveGeometry,
    iv_interval_partition::PartitionStatus,
    iv_inverse_offset_forward::CurrentBound,
    iv_inverse_offset_search::InverseOffsetConfig,
    iv_inverse_offset_coupon::{coupon_leaves, plan_offset_coupons, OffsetCouponDevice},
    iv_inverse_series_audit::InverseSeriesTrace,
    iv_monotone_inverse::MonotoneSample,
    iv_offset_coupon_condition::{condition_offset_coupon, CouponCondition, CouponConditionStatus, CouponLeaf},
    iv_offset_coupon_design::{rank_coupon_designs, CouponDesignPoint, CouponDesignStatus},
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{collections::{HashMap, HashSet}, fs::File, io::Read, path::Path};

const ISSUED: &str = "clotho.iv-offset-coupon-issued.v1";
const MAX_BYTES: u64 = 32 * 1024 * 1024;

#[derive(Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Device {
    pub(super) id: String,
    area_um2: [f64; 2],
    perimeter_um: [f64; 2],
    pub(super) query_voltage_v: Vec<[f64; 2]>,
}
impl Device {
    pub(super) fn as_input(&self) -> OffsetCouponDevice<'_> {
        OffsetCouponDevice { id: &self.id, geometry: EffectiveGeometry {
            area_um2: self.area_um2, perimeter_um: self.perimeter_um,
        }, query_v: &self.query_voltage_v }
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Sample { voltage_v: [f64; 2], current_a: [f64; 2] }
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Trace { id: String, area_um2: [f64; 2], perimeter_um: [f64; 2], samples: Vec<Sample> }
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    schema: String,
    delta_um: [f64; 2],
    rs_ohm: [f64; 2],
    max_depth: u8,
    max_leaves: usize,
    densities_a_per_um2: Vec<f64>,
    traces: Vec<Trace>,
    target: Device,
    coupons: Vec<Device>,
    error_a: f64,
    criterion_target_ordinal: usize,
    registered_coupon: Option<String>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Cell { delta_um: [f64; 2], retained: bool }

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct BoundLeaf {
    cell: usize,
    coupon_a: Vec<CurrentBound>,
    target_a: Vec<CurrentBound>,
}
impl From<CouponLeaf> for BoundLeaf {
    fn from(l: CouponLeaf) -> Self { Self { cell: l.cell, coupon_a: l.coupon_a, target_a: l.target_a } }
}
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct CandidateReport {
    id: String,
    device: Device,
    status: String,
    compatible_pairs: usize,
    worst_target_a: Option<[f64; 2]>,
    worst_cells: Option<[usize; 2]>,
}
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct PriorCurrent {
    current_union_a: Vec<CurrentBound>,
    current_hull_a: Option<CurrentBound>,
}
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Issued {
    schema: String,
    target: Device,
    prior_target: Vec<PriorCurrent>,
    selected_coupon: Option<Device>,
    selection_mode: String,
    planned_error_a: f64,
    criterion_target_ordinal: usize,
    cells: Vec<Cell>,
    leaves: Vec<BoundLeaf>,
    candidate_rank: Vec<CandidateReport>,
    best_ids: Vec<String>,
    scope: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    schema: String,
    prediction_sha256: String,
    coupon_id: String,
    observed_a: Vec<Option<[f64; 2]>>,
}

pub(super) fn source_traces(traces: Vec<Trace>) -> Vec<InverseSeriesTrace> {
    traces.into_iter().map(|t| InverseSeriesTrace {
        id: t.id,
        geometry: EffectiveGeometry { area_um2: t.area_um2, perimeter_um: t.perimeter_um },
        samples: t.samples.into_iter().map(|s| MonotoneSample { voltage_v: s.voltage_v, current_a: s.current_a }).collect(),
    }).collect()
}

fn planning(p: Plan) -> Result<Issued> {
    if p.schema != "clotho.iv-offset-coupon-plan.v1" {
        return Err("Unknown offset coupon plan schema".into());
    }
    if p.registered_coupon.as_ref().is_some_and(|id| !p.coupons.iter().any(|d| &d.id == id)) {
        return Err("Pinned coupon is not in the registered candidate roster".into());
    }
    let traces = source_traces(p.traces);
    let device_inputs: Vec<_> = p.coupons.iter().map(Device::as_input).collect();
    let frozen = plan_offset_coupons(&traces, &p.densities_a_per_um2, InverseOffsetConfig {
        delta_um: p.delta_um, rs_ohm: p.rs_ohm, max_depth: p.max_depth, max_leaves: p.max_leaves,
    }, p.target.as_input(), &device_inputs, p.error_a, p.criterion_target_ordinal)?;
    let best = frozen.design().best_ids.clone();
    let nominated = p.registered_coupon.as_ref().or_else(|| best.first());
    let selected = nominated.and_then(|id| p.coupons.iter().position(|d| &d.id == id));
    let leaves = if let Some(i) = selected {
        coupon_leaves(&frozen, i)?.into_iter().map(BoundLeaf::from).collect()
    } else {
        Vec::new()
    };
    let cells = frozen.search().cells.iter().map(|c| Cell {
        delta_um: c.bounds, retained: c.status != PartitionStatus::Excluded,
    }).collect();
    let prior_target = frozen.target().iter().map(|r| PriorCurrent {
        current_union_a: r.current_union_a.clone(), current_hull_a: r.current_hull_a,
    }).collect();
    let candidate_rank = frozen.design().ranked.iter().map(|r| CandidateReport {
        id: r.id.clone(), device: p.coupons.iter().find(|d| d.id == r.id).unwrap().clone(), status: match r.status {
            CouponDesignStatus::Finite => "finite",
            CouponDesignStatus::Unbounded => "unbounded",
            CouponDesignStatus::NoCells => "no_training_leaves",
        }.into(),
        compatible_pairs: r.compatible_pairs,
        worst_target_a: r.worst_target_a, worst_cells: r.worst_cells,
    }).collect();
    let selection_mode = if p.registered_coupon.is_some() { "pinned_before_read" }
        else if selected.is_some() { "finite_minimax" }
        else { "hold_no_finite_choice" };
    Ok(Issued {
        schema: ISSUED.into(), target: p.target, prior_target, selected_coupon: selected.and_then(|i| p.coupons.into_iter().nth(i)),
        selection_mode: selection_mode.into(), planned_error_a: p.error_a,
        criterion_target_ordinal: p.criterion_target_ordinal, cells, leaves,
        candidate_rank, best_ids: best,
        scope: "Training-only shared offset partition. Physical roles and identity are declared by the caller. Label-free design minimizes the worst remaining target outer diameter at one registered ordinal under a hard coupon point-error radius. The target's labels are never an input; this does not certify a feasible physical world.".into(),
    })
}

fn closed([l, u]: [f64; 2]) -> bool { l.is_finite() && u.is_finite() && l <= u }
pub(super) fn good_device(d: &Device) -> bool {
    !d.id.trim().is_empty() && d.id.len() <= 128 && closed(d.area_um2) && d.area_um2[0] > 0.
        && closed(d.perimeter_um) && d.perimeter_um[0] > 0. && (1..=128).contains(&d.query_voltage_v.len())
        && d.query_voltage_v.iter().all(|&v| closed(v))
}

fn validate_assignment(p: &Issued, selected: &Device) -> Result<()> {
    if !(1..=16).contains(&p.candidate_rank.len()) {
        return Err("Invalid issued candidate roster size".into());
    }
    let mut ids = HashSet::new();
    for r in &p.candidate_rank {
        if r.id != r.device.id || !good_device(&r.device)
            || r.device.query_voltage_v.len() != 1 || r.id == p.target.id || !ids.insert(&r.id)
            || !match r.status.as_str() {
                "finite" => r.worst_target_a.is_some_and(closed) && r.worst_cells.is_some(),
                "unbounded" => r.worst_target_a.is_none() && r.worst_cells.is_some(),
                "no_training_leaves" => r.worst_target_a.is_none() && r.worst_cells.is_none() && r.compatible_pairs == 0,
                _ => false,
            }
        {
            return Err("Invalid issued candidate identity or certificate".into());
        }
    }
    if !p.candidate_rank.iter().any(|r| &r.device == selected)
        || p.best_ids.windows(2).any(|w| w[0] >= w[1])
        || p.best_ids.iter().any(|id| !p.candidate_rank.iter().any(|r| &r.id == id && r.status == "finite"))
        || !match p.selection_mode.as_str() {
            "pinned_before_read" => true,
            "finite_minimax" => p.best_ids.first() == Some(&selected.id)
                && p.candidate_rank.first().map(|r| &r.id) == Some(&selected.id),
            _ => false,
        }
    {
        return Err("Selected coupon does not match the issued assignment".into());
    }
    Ok(())
}

fn reading(p: Issued, h: Observation, digest: String) -> Result<Value> {
    let Some(ref c) = p.selected_coupon else {
        return Err("No coupon was selected before acquisition; pin a control or resolve the design HOLD".into());
    };
    if p.schema != ISSUED || h.schema != "clotho.iv-offset-coupon-observation.v1"
        || h.prediction_sha256 != digest || h.coupon_id != c.id
        || !good_device(c) || !good_device(&p.target) || c.id == p.target.id
        || c.query_voltage_v.len() != 1 || h.observed_a.len() != 1
        || p.criterion_target_ordinal >= p.target.query_voltage_v.len()
        || !p.planned_error_a.is_finite() || p.planned_error_a < 0.
        || !(1..=2048).contains(&p.cells.len())
    {
        return Err("Coupon observation or fixed issued certificate is invalid, stale, or misaligned".into());
    }
    validate_assignment(&p, c)?;
    for (i, k) in p.cells.iter().enumerate() {
        if !closed(k.delta_um) || (p.cells.len() > 1 && k.delta_um[0] == k.delta_um[1])
            || (i > 0 && p.cells[i - 1].delta_um[1] != k.delta_um[0])
        {
            return Err("Invalid issued closed partition".into());
        }
    }
    if !p.leaves.iter().map(|l| l.cell).eq(p.cells.iter().enumerate().filter_map(|(i, c)| c.retained.then_some(i))) {
        return Err("Issued coupon and target bounds must cover exactly the training survivors".into());
    }
    let leaves: Vec<_> = p.leaves.into_iter().map(|b| CouponLeaf {
        cell: b.cell, coupon_a: b.coupon_a, target_a: b.target_a,
    }).collect();
    let knots = p.target.query_voltage_v.len();
    let before = condition_offset_coupon(&leaves, &[None], knots)?;
    let frozen_cells: Vec<_> = leaves.iter().map(|l| l.cell).collect();
    let coupon_a = leaves.iter().map(|l| l.coupon_a[0]).collect();
    let at_target: Vec<_> = leaves.iter().map(|l| l.target_a[p.criterion_target_ordinal]).collect();
    let selection = p.candidate_rank.iter().find(|r| r.id == c.id).unwrap();
    let recalc = rank_coupon_designs(&frozen_cells, &at_target, &[CouponDesignPoint {
        id: c.id.clone(), error_a: p.planned_error_a, coupon_a,
    }])?;
    let r = &recalc.ranked[0];
    let kind = match r.status {
        CouponDesignStatus::Finite => "finite",
        CouponDesignStatus::Unbounded => "unbounded",
        CouponDesignStatus::NoCells => "no_training_leaves",
    };
    if kind != selection.status || r.compatible_pairs != selection.compatible_pairs
        || r.worst_target_a != selection.worst_target_a || r.worst_cells != selection.worst_cells
    {
        return Err("Selected design certificate disagrees with the issued leaf bounds".into());
    }
    if p.prior_target.len() != knots || !p.prior_target.iter().zip(&before.target).all(|(x,y)|
        x.current_union_a == y.union_a && x.current_hull_a == y.hull_a) {
        return Err("Issued prior summary differs from its frozen cell alternatives".into());
    }
    let after = condition_offset_coupon(&leaves, &h.observed_a, knots)?;
    let status = match after.status {
        CouponConditionStatus::NoTrainingLeaves => "no_training_leaves",
        CouponConditionStatus::Unobserved => "unobserved",
        CouponConditionStatus::AllContradicted => "all_contradicted",
        CouponConditionStatus::RetainedUnbounded => "retained_unbounded_coupon",
        CouponConditionStatus::RetainedFinite => "retained_finite_coupon",
    };
    fn target(x: &CouponCondition) -> Vec<Value> {
        x.target.iter().map(|t| json!({"current_union_a":t.union_a,"current_hull_a":t.hull_a,
                                      "component_cells":t.component_cells})).collect()
    }
    Ok(json!({
        "schema":"clotho.iv-offset-coupon-conditioned.v1","prediction_sha256":digest,"coupon_id":c.id,
        "target":p.target, "status":status,"observed_knots":after.observed_knots,
        "prior_cells":before.surviving_cells,"surviving_cells":after.surviving_cells,
        "fully_bounded_coupon_cells":after.fully_bounded_cells,"first_disjoint_coupon":after.first_disjoint,
        "pointwise_coupon_intersects":after.pointwise_coupon_intersects,
        "prior_target":target(&before),"conditioned_target":target(&after),
        "scope":"Auxiliary coupon conditioning of a separately held target. This observation interval has its own validity; no declared design-error guarantee is asserted for it. No held target current entered inference. A surviving outer cell is not a physical witness. The hash identifies the exact issued file and does not prove chronology or physical coupon identity."
    }))
}

fn read_frozen(p: &Path) -> Result<(Issued, String)> {
    if !p.metadata()?.is_file() { return Err("Issued coupon plan must be a regular file".into()); }
    let f = File::open(p)?;
    if !f.metadata()?.is_file() { return Err("Issued coupon plan must be a regular file".into()); }
    let mut bytes = Vec::new();
    f.take(MAX_BYTES + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_BYTES { return Err("Issued coupon plan exceeds 32 MiB".into()); }
    reject_numeric_underflow(&bytes)?;
    Ok((serde_json::from_slice(&bytes)?, format!("{:x}", Sha256::digest(&bytes))))
}

pub(super) fn run(opts: &HashMap<String, String>, conditioning: bool) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out" && (!conditioning || k != "--prediction")) {
        return Err("Unknown offset coupon option".into());
    }
    let input = Path::new(required(opts, "--input")?);
    let out = Path::new(required(opts, "--out")?);
    let bytes = if conditioning {
        let (p, hash) = read_frozen(Path::new(required(opts, "--prediction")?))?;
        serde_json::to_vec(&reading(p, read_json(input)?, hash)?)?
    } else {
        serde_json::to_vec(&planning(read_json(input)?)?)?
    };
    if bytes.len() as u64 > MAX_BYTES { return Err("Coupon output exceeds 32 MiB".into()); }
    create_file(out, &bytes)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ResistancePlan {
    schema: String,
    delta_um: [f64; 2],
    rs_ohm: [f64; 2],
    branches: Vec<ResistanceInputBranch>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ResistanceInputBranch {
    id: String,
    densities_a_per_um2: Vec<f64>,
    traces: Vec<Trace>,
}

pub(super) fn run_common_r(opts: &HashMap<String, String>) -> Result<()> {
    use clotho_core::{
        iv_inverse_series_support::{SeriesBound, SeriesSupport},
        iv_offset_common_resistance::{common_resistance_on_cell, CommonResistance, ResistanceBranch},
        iv_rect_offset_domain::RectangleOffsetDomain,
    };
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("Unknown common resistance option".into());
    }
    let p: ResistancePlan = read_json(Path::new(required(opts, "--input")?))?;
    if p.schema != "clotho.iv-offset-common-resistance-request.v1" {
        return Err("Unknown common resistance schema".into());
    }
    let data: Vec<_> = p.branches.into_iter().map(|b| (b.id, b.densities_a_per_um2, source_traces(b.traces))).collect();
    let branches: Vec<_> = data.iter().map(|(id, densities, traces)| ResistanceBranch { id, densities, traces }).collect();
    let a = common_resistance_on_cell(&branches, p.delta_um, p.rs_ohm)?;
    let bound = |x: SeriesBound| json!({"numerator":x.numerator,"denominator":x.denominator});
    let branch_reports: Vec<_> = a.branches.iter().zip(&data).map(|(b,(id,_,t))| {
        let witnesses: Vec<_> = b.witness.iter().map(|r| json!({
            "j":t[r.j].id,"k":t[r.k].id,"density_a_per_um2":r.density_a_per_um2,
            "coefficient":r.constraint.coefficient,"voltage_v":r.constraint.voltage_v
        })).collect();
        json!({
            "id":id, "geometry":match b.geometry {
                RectangleOffsetDomain::Certified => "certified",
                RectangleOffsetDomain::Unresolved => "unresolved",
                RectangleOffsetDomain::Invalid => "invalid",
            },
            "expected_rows":b.expected_rows,"usable_rows":b.usable_rows,"witness_indices":b.witness_indices,"witnesses":witnesses,
            "status":match &b.support {
                Some(SeriesSupport::Feasible{..}) if b.usable_rows>0 => "outer",
                Some(SeriesSupport::Contradiction{..}) => "excluded",
                _ => "unresolved",
            },
            "bounds":match &b.support {
                Some(SeriesSupport::Feasible{lower,upper}) => Some([bound(*lower),bound(*upper)]),
                _ => None,
            },
        })
    }).collect();
    let common = match a.common {
        CommonResistance::NoEvidence => json!({"status":"no_evidence"}),
        CommonResistance::Outer {lower,upper} => json!({"status":"outer","lower":bound(lower),"upper":bound(upper)}),
        CommonResistance::ExcludedWithin{branch,rows} =>
            json!({"status":"excluded_within_branch","branch":data[branch].0,"rows":rows}),
        CommonResistance::ExcludedAcross {lower_branch,upper_branch,lower,upper} =>
            json!({"status":"excluded_across_branches","lower_branch":data[lower_branch].0,
                   "upper_branch":data[upper_branch].0,"lower":bound(lower),"upper":bound(upper)}),
    };
    let output = json!({
        "schema":"clotho.iv-offset-common-resistance-report.v1","delta_um":p.delta_um,"rs_ohm":p.rs_ohm,
        "branches":branch_reports,"common":common,
        "scope":"Necessary common series resistance for this fixed closed offset cell. Branch inverse laws may differ. Strict separation rejects the shared-static-resistance family; overlapping outer supports do not identify a physical resistor or a common offset."
    });
    create_file(Path::new(required(opts,"--out")?), &serde_json::to_vec(&output)?)
}
