//! Coverage identification with held **outer** measurement intervals.
//! An overlap is not a witness that the real device was covered.
use crate::{
    iv_complete_grid_ridge_command::Knot,
    iv_owner_mode_calibration_command::{digest, file},
    iv_ridge_paired_mode_command::censored::release,
    required,
    ridge_inference::publish,
    Result,
};
use clotho_core::{
    iv_censored_owner_rank::{CurrentSupport, OwnerBound},
    iv_common_decay_contrast::Fraction,
    iv_owner_mode_band::covered,
    iv_short_clock_moments::Exact,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    path::Path,
};
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Seal {
    schema: String,
    issue_sha256: String,
    recorded_tick: i64,
    independent_pre_acquisition_publication_qualified: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Repeat {
    id: String,
    tick: i64,
    bounds_a: Vec<CurrentSupport>,
}
#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Kind {
    Defined,
    PhysicallyUndefined,
    Unknown,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Cell {
    owner: String,
    mode: String,
    target_status: Kind,
    actual_sweep_start_tick: Option<i64>,
    released_tick: Option<i64>,
    repeats: Vec<Repeat>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Held {
    schema: String,
    issue_sha256: String,
    grid: Vec<Knot>,
    actual_paired_owner_order_and_fixture_qualified: bool,
    #[serde(default)]
    hard_current_support_qualified: bool,
    rows: Vec<Cell>,
}

fn evaluate(
    row: &Value,
    cells: &BTreeMap<(&str, &str), &Cell>,
    rr: &[String],
    scales: &[Fraction],
    radius: &Exact,
    seal: i64,
) -> Result<(&'static str, Option<Exact>, Option<Exact>)> {
    let miss = |r| Ok((r, None, None));
    let id = row["owner"].as_str().ok_or("issued owner missing")?;
    let targets = row["modes"].as_array().ok_or("missing planned modes")?;
    let mut b = OwnerBound::new();
    let mut prev = None;
    // An independently qualified physical competing event is not a missing
    // numeric label. Do not drop or score it by completing a hypothetical I-V.
    if targets.iter().any(|v| {
        v["mode"]
            .as_str()
            .and_then(|m| cells.get(&(id, m)))
            .map_or(false, |c| {
                matches!(c.target_status, Kind::PhysicallyUndefined)
            })
    }) {
        return miss("physically_undefined");
    }
    for v in targets {
        let m = v["mode"].as_str().ok_or("issued mode missing")?;
        let c = match cells.get(&(id, m)) {
            Some(c) => *c,
            None => return miss("unverified_registered_acquisition"),
        };
        if !matches!(c.target_status, Kind::Defined) {
            return miss("unknown_numerical_target");
        }
        let (start, end) = match (c.actual_sweep_start_tick, c.released_tick) {
            (Some(a), Some(b)) => (a, b),
            _ => return miss("unverified_registered_acquisition"),
        };
        if start <= seal
            || v["sweep_start_tick"].as_i64() != Some(start)
            || start >= end
            || prev.map_or(false, |last| last >= start)
        {
            return miss("unverified_achieved_chronology");
        }
        let ds = c
            .repeats
            .iter()
            .map(|r| (&r.id, r))
            .collect::<BTreeMap<_, _>>();
        if ds.len() != rr.len() {
            return miss("unverified_registered_acquisition");
        }
        let pred: Vec<f64> = serde_json::from_value(v["curve_a"].clone())?;
        for (i, id) in rr.iter().enumerate() {
            let r = ds.get(id).ok_or("repeat roster mismatch")?;
            if (i == 0 && r.tick != start)
                || prev.map_or(false, |last| last >= r.tick)
                || r.tick >= end
            {
                return miss("unverified_achieved_chronology");
            }
            b.add_curve(&pred, scales, &r.bounds_a)?;
            prev = Some(r.tick);
        }
    }
    let (lo, hi) = b.encoded();
    let class = if !covered(&lo, radius)? {
        "certain_missed"
    } else if hi
        .as_ref()
        .map(|u| covered(u, radius))
        .transpose()?
        .unwrap_or(false)
    {
        "certain_covered"
    } else {
        "unresolved"
    };
    Ok((class, Some(lo), hi))
}
pub(super) fn run(o: &HashMap<String, String>) -> Result<()> {
    if o.keys().any(|k| {
        !matches!(
            k.as_str(),
            "--artifact"
                | "--plan"
                | "--calibration"
                | "--cal-seal"
                | "--cal-issued"
                | "--cal-query"
                | "--input"
                | "--issue"
                | "--seal"
                | "--held"
                | "--out"
        )
    }) {
        return Err("unsupported censored held score option".into());
    }
    let i = release(o)?;
    let ir = file(o, "--issue")?;
    let sb = file(o, "--seal")?;
    let seal: Seal = serde_json::from_slice(&sb)?;
    let sha = digest(&ir);
    if ir != serde_json::to_vec(&i)?
        || seal.schema != "clotho.iv-censored-ridge-issued-seal.v1"
        || seal.issue_sha256 != sha
    {
        return Err(
            "censored forecast is not canonical or independent receipt binds different bytes"
                .into(),
        );
    }
    let rows = i["rows"].as_array().ok_or("missing issue roster")?;
    let rr: Vec<String> = serde_json::from_value(i["repeat_ids"].clone())?;
    let scales: Vec<Fraction> = serde_json::from_value(i["scales_a"].clone())?;
    let modes: Vec<String> = serde_json::from_value(i["modes"].clone())?;
    let radius: Option<Exact> = serde_json::from_value(i["upper_radius_cf"].clone())?;
    let issued = rows
        .iter()
        .filter(|r| r["upper_issued"] == true)
        .collect::<Vec<_>>();
    let mut out = json!({"schema":"clotho.iv-ridge-censored-owner-score.v1","issue_sha256":sha,"seal_sha256":digest(&sb),
        "held_sha256":null,"registered_owners":rows.len(),"upper_issued_owners":issued.len(),"status":null,"summary":null,"rows":null,
        "scope":"Observed coverage of frozen, finite upper bands. No point imputation; mere interval overlap is unresolved. Physically undefined, unverified and unissued targets stay in separate counts, not numerical denominators."});
    let mut process = || -> Result<()> {
        if issued.is_empty() {
            out["status"] = json!("hold_no_finite_forecast");
            return Ok(());
        }
        let ux = radius
            .as_ref()
            .ok_or("issued forecast lacks finite upper rank")?;
        if !seal.independent_pre_acquisition_publication_qualified
            || i["issue_tick"]
                .as_i64()
                .map_or(true, |t| seal.recorded_tick < t)
            || issued.iter().any(|r| {
                r["modes"].as_array().map_or(true, |cells| {
                    cells.iter().any(|c| {
                        c["sweep_start_tick"]
                            .as_i64()
                            .map_or(true, |s| s <= seal.recorded_tick)
                    })
                })
            })
        {
            out["status"] = json!("hold_not_sealed_before_first_issued_sweep");
            return Ok(());
        }
        let hb = file(o, "--held")?;
        let h: Held = serde_json::from_slice(&hb)?;
        if h.schema != "clotho.iv-censored-ridge-held.v1"
            || h.issue_sha256 != sha
            || json!(h.grid) != i["grid"]
        {
            return Err(
                "wrong censored held schema, issue binding, or signed waveform grid".into(),
            );
        }
        out["held_sha256"] = json!(digest(&hb));
        if !h.actual_paired_owner_order_and_fixture_qualified || !h.hard_current_support_qualified {
            out["status"] = json!("hold_unqualified_actual_support_or_protocol");
            return Ok(());
        }
        let ids = rows
            .iter()
            .filter_map(|r| r["owner"].as_str())
            .collect::<BTreeSet<_>>();
        let mut obs = BTreeMap::new();
        for c in &h.rows {
            if !ids.contains(c.owner.as_str())
                || !modes.contains(&c.mode)
                || obs.insert((c.owner.as_str(), c.mode.as_str()), c).is_some()
            {
                return Err("unregistered or repeated actual owner/mode".into());
            }
            let mut seen = BTreeSet::new();
            for r in &c.repeats {
                if !rr.contains(&r.id)|| !seen.insert(&r.id) || r.bounds_a.len()!=scales.len() ||
                  r.bounds_a.iter().any(|v|v.iter().flatten().any(|b|b[1]<=0) || matches!(v,[Some([a,b]),Some([c,d])] if i128::from(*a)*i128::from(*d)> i128::from(*c)*i128::from(*b))) {
                    return Err("incomplete or invalid held knot ledger, duplicate or unexpected repeat".into());
                }
            }
        }
        let mut report = Vec::new();
        let (mut yes, mut no, mut unresolved, mut undefined, mut unverified, mut not_issued) =
            (0, 0, 0, 0, 0, 0);
        for row in rows {
            let (class, lo, hi) = if row["upper_issued"] != true {
                ("not_issued", None, None)
            } else {
                evaluate(row, &obs, &rr, &scales, ux, seal.recorded_tick)?
            };
            match class {
                "certain_covered" => yes += 1,
                "certain_missed" => no += 1,
                "unresolved" => unresolved += 1,
                "physically_undefined" => undefined += 1,
                "not_issued" => not_issued += 1,
                _ => unverified += 1,
            };
            report.push(json!({"owner":row["owner"],"status":class,"lower_residual_cf":lo,"upper_residual_cf":hi}));
        }
        let n = yes + no + unresolved;
        out["status"] = json!("scored");
        out["summary"] = json!({"registered":rows.len(),"not_issued":not_issued,"physically_undefined":undefined,
            "unverified":unverified,"verified_numerical_owners":n,"certain_covered":yes,"certain_missed":no,"unresolved":unresolved,
            "covered_count_bounds_on_verified_numerical_owners":if n>0{Some([yes,yes+unresolved])}else{None}});
        out["rows"] = json!(report);
        Ok(())
    };
    process()?;
    publish(Path::new(required(o, "--out")?), &serde_json::to_vec(&out)?)
}
