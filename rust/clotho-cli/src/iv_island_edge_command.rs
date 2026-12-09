//! One signed operating point, five registered geometries, and optional
//! predeclared raw candidate boxes. No acquisition, fitting, or held labels.
use super::{create_file, repeat_endpoint_command::read_json, required, Result};
use clotho_core::{
    iv_island_edge_invariant::{project_island_edge_invariant, single_rectangle_closure, IslandEdgeStatus, IslandEdgeWitness, IslandXChoice, IslandYChoice},
    iv_island_edge_layout::{audit_island_layout, IslandLayoutPacket, IslandRect},
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::{HashMap, HashSet}, path::Path};

const SCHEMA: &str = "clotho.iv-island-edge.v1";
const ROLES: [&str; 5] = ["x", "y", "z", "d", "s"];
const MAX_CANDIDATES: usize = 256;
const MAX_HELD: usize = 256;
type Band = [f64; 2];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Rect { cx_um: f64, cy_um: f64, width_um: f64, height_um: f64 }

impl From<Rect> for IslandRect {
    fn from(r: Rect) -> Self {
        Self { cx_um: r.cx_um, cy_um: r.cy_um, width_um: r.width_um, height_um: r.height_um }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Layout { delta_um: Band, x: Rect, y: Rect, z: Rect, d: [Rect; 2], s: Rect }

impl From<Layout> for IslandLayoutPacket {
    fn from(p: Layout) -> Self {
        Self { delta_um:p.delta_um, x:p.x.into(), y:p.y.into(), z:p.z.into(), d:p.d.map(Into::into), s:p.s.into() }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Candidate { id: String, readings_a: [Band; 5], held_a: Vec<Band> }

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Packet {
    schema: String,
    common_regime: bool,
    isotropic_miter_model: bool,
    layout: Layout,
    readings_a: [Option<Band>; 5],
    per_island_leak_a: Option<Band>,
    #[serde(default)]
    candidate_forecasts: Vec<Candidate>,
}

fn ordered(&[l, u]: &Band) -> bool { l.is_finite() && u.is_finite() && l <= u }

fn validate_candidates(c: &[Candidate]) -> Result<usize> {
    let n = c.first().map_or(0, |c| c.held_a.len());
    if c.len() > MAX_CANDIDATES || n > MAX_HELD || (!c.is_empty() && n == 0) {
        return Err("Invalid island candidate or held-query count".into());
    }
    let mut seen = HashSet::new();
    for row in c {
        if row.id.is_empty() || row.id.len() > 128 || row.id.trim() != row.id
            || row.id.chars().any(char::is_control) || !seen.insert(&row.id)
            || row.held_a.len() != n || !row.held_a.iter().chain(&row.readings_a).all(ordered)
        {
            return Err("Invalid or duplicate island candidate, or inconsistent held roster".into());
        }
    }
    Ok(n)
}

fn overlap([l, u]: Band, [a, b]: Band) -> bool { l <= b && a <= u }

fn hull<'a>(c: impl Iterator<Item = &'a Candidate>, n: usize) -> Vec<Option<Band>> {
    let mut h: Vec<Option<Band>> = vec![None; n];
    for row in c {
        for (k, &[l, u]) in row.held_a.iter().enumerate() {
            h[k] = Some(h[k].map_or([l, u], |[a, b]| [a.min(l), b.max(u)]));
        }
    }
    h
}

fn witness(w: IslandEdgeWitness) -> Value {
    let x = match w.x {
        IslandXChoice::XLower => "x_lower",
        IslandXChoice::XUpper => "x_upper",
        IslandXChoice::YLower => "y_lower",
        IslandXChoice::YUpper => "y_upper",
        IslandXChoice::YLowerPlusHalfContrast => "y_lower_plus_half_contrast",
        IslandXChoice::YUpperPlusHalfContrast => "y_upper_plus_half_contrast",
    };
    let y = match w.y {
        IslandYChoice::YLower => "y_lower",
        IslandYChoice::YUpper => "y_upper",
        IslandYChoice::SharedX => "shared_x",
    };
    json!({"x": x, "y": y, "z_upper": w.z_upper, "contrast_upper": w.contrast_upper})
}

fn audit(p: Packet) -> Result<Value> {
    if p.schema != SCHEMA { return Err("Unknown island edge schema".into()); }
    let n = validate_candidates(&p.candidate_forecasts)?;
    let layout = audit_island_layout(&p.layout.into())?;
    // Always validate numeric inputs, including when the physical gate is held.
    if !p.readings_a.iter().flatten().all(ordered) || p.per_island_leak_a.as_ref().is_some_and(|b| !ordered(b)) {
        return Err("Invalid measured island current interval".into());
    }
    let effect = if layout.admitted && p.common_regime && p.isotropic_miter_model {
        Some(project_island_edge_invariant(p.readings_a, p.per_island_leak_a)?)
    } else { None };
    let closure = if layout.admitted && p.common_regime && p.isotropic_miter_model {
        single_rectangle_closure(p.readings_a)?
    } else { None };
    let status = match effect.as_ref().map(|q| &q.status) {
        None if !layout.admitted => "hold_layout",
        None if !p.isotropic_miter_model => "hold_geometry_model",
        None => "hold_regime",
        Some(IslandEdgeStatus::PositiveExcludesZeroEdge) => "positive_excludes_zero_edge",
        Some(IslandEdgeStatus::NegativeRejectsModel) => "negative_rejects_model",
        Some(IslandEdgeStatus::ZeroCompatible) => "zero_compatible",
        Some(IslandEdgeStatus::MissingReadings) => "missing_readings",
        Some(IslandEdgeStatus::UnboundedIslandLeak) => "unbounded_island_leak",
    };
    let disposition = if closure.as_ref().is_some_and(|b| !b.zero_possible) {
        "model_rejected_by_single_rectangle_closure"
    } else {
        match status {
            "negative_rejects_model" => "model_rejected_by_edge_invariant",
            "positive_excludes_zero_edge" => "zero_edge_excluded_under_model",
            "zero_compatible" => "edge_not_resolved",
            _ => "hold",
        }
    };
    let prior = hull(p.candidate_forecasts.iter(), n);
    // Every candidate stays coupled across the entire five-read roster. A
    // surviving Cartesian outer box is not a witness to physical feasibility.
    let use_evidence = matches!(status, "positive_excludes_zero_edge" | "zero_compatible")
        && closure.as_ref().is_some_and(|b| b.zero_possible);
    let compatible: Vec<_> = p.candidate_forecasts.iter().filter(|c| {
        !use_evidence || p.readings_a.iter().zip(c.readings_a).all(|(o, f)| o.map_or(true, |a| overlap(a, f)))
    }).collect();
    let conditioning = if p.candidate_forecasts.is_empty() { "no_candidate_forecasts" }
        else if !use_evidence { "hold_prior" }
        else if compatible.is_empty() { "all_candidates_contradicted" }
        else { "retained_outer_candidates" };
    let held = hull(compatible.iter().copied(), n);
    let missing: Vec<_> = p.readings_a.iter().enumerate().filter_map(|(i,r)| r.is_none().then_some(i)).collect();
    Ok(json!({
        "schema": "clotho.iv-island-edge-audit.v1",
        "status": status,
        "model_disposition": disposition,
        "role_order": ROLES,
        "layout": {"admitted":layout.admitted,"status":layout.status,
                   "double_axes":layout.double_axes,"double_nominal_axes":layout.double_nominal_axes,
                   "noncanonical_roles":layout.noncanonical_roles,"collapsed_axes":layout.collapsed_axes},
        "missing_ordinals": missing,
        "invariant_16_a2": effect.as_ref().and_then(|q| q.invariant_16_a2),
        "extremizer_recipes": effect.and_then(|q| q.witnesses).map(|w| w.map(witness)),
        "single_rectangle_closure": closure.map(|c| json!({"residual_a":c.residual_a, "zero_possible":c.zero_possible})),
        "conditioning_status": conditioning,
        "compatible_candidates": compatible.iter().map(|q|&q.id).collect::<Vec<_>>(),
        "prior_held_hull_a": prior, "held_hull_a": held,
        "scope": "Signed terminal observation at an attested common local voltage/state and common positive gain/additive offset. The caller must explicitly attest shared isotropic sharp-corner edge displacement and a common edge coefficient; the layout is nominal under that model. As-built isolation and actual electrical independence are not verified. The bounded extra current per additional island is in measured ampere coordinates. Positive excludes zero edge only under the stated affine geometry family; negative rejects the family, not a physical mechanism. The independent S−3Y+2Z closure must permit zero for filtering. Separate invariant and closure checks are necessary only, not joint feasibility. Candidate boxes must include their raw nuisances, must be fixed before evaluation by the caller, and are filtered by necessary overlap only; held values are predeclared predictions, not observed labels."
    }))
}

pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("Unknown island edge option".into());
    }
    let value = audit(read_json(Path::new(required(opts,"--input")?))?)?;
    create_file(Path::new(required(opts,"--out")?), &serde_json::to_vec(&value)?)
}
