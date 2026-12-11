//! Issue both (or more) pre-registered serial schedule-mode curves for one new
//! physical owner before ANY of its sweeps. No target-label field is accepted.
use super::{
    iv_complete_grid_ridge_command::replay_for_mode,
    iv_owner_mode_calibration_command::{digest, file, safe_json},
    iv_paired_mode_calibration_command::replay,
    required,
    ridge_inference::publish,
    Result,
};
use clotho_core::{
    iv_owner_mode_band::bands, iv_shape_basis::canonical_shape_id, iv_short_clock_moments::Exact,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    path::Path,
};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Row {
    owner: String,
    registered_tick: i64,
    features_ready_tick: i64,
    issue_tick: i64,
    sweep_start_tick: i64,
    features: Vec<Option<f64>>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Mode {
    mode: String,
    rows: Vec<Row>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CalQ {
    schema: String,
    queries: Vec<Mode>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Future {
    schema: String,
    policy_id: String,
    registered_tick: i64,
    issue_tick: i64,
    mode_schedule_ready_tick: Option<i64>,
    same_paired_design_qualified: bool,
    owners: Vec<String>,
    queries: Vec<Mode>,
}

struct Cell {
    registered: i64,
    issue: i64,
    sweep: i64,
    center: Option<Vec<f64>>,
}
type Grid = BTreeMap<(String, String), Cell>;

fn replay_modes(
    m: &[u8],
    spec: &Value,
    queries: &[Mode],
    modes: &[String],
    owners: &BTreeSet<&str>,
    out: &mut Grid,
) -> Result<()> {
    let mut seen = BTreeSet::new();
    for mode in queries {
        if !modes.contains(&mode.mode) || !seen.insert(&mode.mode) {
            return Err("unknown or duplicate query mode".into());
        }
        if mode.rows.iter().any(|r| !owners.contains(r.owner.as_str())) {
            return Err("query row outside frozen physical-owner roster".into());
        }
        if mode.rows.is_empty() {
            continue;
        }
        let q = serde_json::to_vec(
            &json!({"schema":"clotho.iv-complete-grid-ridge-query.v1","spec":spec,"rows":mode.rows}),
        )?;
        let (p, points, _) = replay_for_mode(m, &q)?;
        for v in p["rows"]
            .as_array()
            .ok_or("no portable model predictions")?
        {
            let id = v["owner"].as_str().ok_or("missing physical owner")?;
            if let Some(&(registered, issue, sweep)) = points.get(id) {
                let center: Option<Vec<f64>> = serde_json::from_value(v["curve_a"].clone())?;
                out.insert(
                    (id.to_string(), mode.mode.clone()),
                    Cell {
                        registered,
                        issue,
                        sweep,
                        center,
                    },
                );
            }
        }
    }
    Ok(())
}
#[path = "iv_ridge_censored_owner_command.rs"]
pub(super) mod censored;
fn checked_rosters<'a>(
    mb: &[u8],
    model: &Value,
    spec: &Value,
    training_owners: &[String],
    calibration_owners: &'a [String],
    q: &'a Future,
) -> Result<(BTreeSet<&'a str>, BTreeSet<&'a str>)> {
    let cids = calibration_owners
        .iter()
        .map(String::as_str)
        .collect::<BTreeSet<_>>();
    let fids = q.owners.iter().map(String::as_str).collect::<BTreeSet<_>>();
    let tr = training_owners
        .iter()
        .map(String::as_str)
        .collect::<BTreeSet<_>>();
    let held: Vec<String> = serde_json::from_value(model["held_owners"].clone())?;
    let prot = held.iter().map(String::as_str).collect::<BTreeSet<_>>();
    if fids.is_empty()
        || fids.len() != q.owners.len()
        || q.owners.iter().any(|x| !canonical_shape_id(x))
        || !fids.is_disjoint(&cids)
        || !fids.is_disjoint(&tr)
        || !tr.is_disjoint(&prot)
        || held.len() != prot.len()
        || cids.union(&fids).copied().collect::<BTreeSet<_>>() != prot
    {
        return Err("calibration and prospective physical owner rosters must partition the protected fit roster".into());
    }
    // Validate even if every supplied mode is empty. Never use the dummy prediction.
    let ft = spec["features"]
        .as_array()
        .ok_or("missing model feature order")?
        .len();
    let empty = serde_json::to_vec(
        &json!({"schema":"clotho.iv-complete-grid-ridge-query.v1","spec":spec,
      "rows":[{"owner":q.owners[0],"registered_tick":0,"features_ready_tick":0,"issue_tick":1,"sweep_start_tick":2,"features":vec![Value::Null;ft]}]}),
    )?;
    replay_for_mode(&mb, &empty)?;
    Ok((cids, fids))
}
fn owner_status(
    q: &Future,
    plan_registered_tick: i64,
    cal_ready_tick: i64,
    cal_ok: bool,
    cols: &[Option<&Cell>],
) -> &'static str {
    if !cal_ok || !q.same_paired_design_qualified {
        "hold_calibration_or_paired_policy"
    } else if q.registered_tick < plan_registered_tick
        || q.registered_tick >= q.issue_tick
        || cal_ready_tick >= q.issue_tick
        || !matches!(q.mode_schedule_ready_tick,Some(t) if q.registered_tick<=t && t<q.issue_tick)
    {
        "hold_design_or_issue_chronology"
    } else if cols.iter().any(|v| v.is_none()) {
        "hold_missing_registered_mode_query"
    } else if cols.iter().flatten().any(|x| {
        x.registered < q.registered_tick
            || x.registered >= q.issue_tick
            || x.issue != q.issue_tick
            || x.sweep <= q.issue_tick
            || x.center.is_none()
    }) {
        "hold_nonprospective_or_incomplete_inputs"
    } else if cols
        .windows(2)
        .any(|w| matches!((w[0],w[1]),(Some(a),Some(b)) if a.sweep>=b.sweep))
    {
        "hold_serial_mode_schedule"
    } else {
        "eligible"
    }
}
pub(super) fn release(o: &HashMap<String, String>) -> Result<Value> {
    let mb = file(o, "--artifact")?;
    let pb = file(o, "--plan")?;
    let cb = file(o, "--calibration")?;
    let sb = file(o, "--cal-issued")?;
    let cqb = file(o, "--cal-query")?;
    let qb = file(o, "--input")?;
    for b in [&mb, &cqb, &qb] {
        safe_json(b)?
    }
    let (p, c, r) = replay(&pb, &cb)?;
    let cal: CalQ = serde_json::from_slice(&cqb)?;
    let q: Future = serde_json::from_slice(&qb)?;
    let model: Value = serde_json::from_slice(&mb)?;
    let spec = &model["spec"];
    if cal.schema != "clotho.iv-paired-ridge-cal-query.v1"
        || q.schema != "clotho.iv-paired-ridge-query.v1"
        || q.policy_id != p.policy_id
        || serde_json::to_vec(&r)? != sb
        || digest(&mb) != p.model_sha256
        || model["schema"] != "clotho.iv-complete-grid-ridge-model.v1"
        || model["training_owner_count"].as_u64() != Some(p.training_owners.len() as u64)
        || spec["protocol_id"] != p.protocol_id
        || spec["fixture_id"] != p.fixture_id
        || spec["signal_unit"] != "A"
        || spec["grid"] != json!(p.grid)
    {
        return Err("calibration/model scope, result, or frozen policy differs".into());
    }
    let (cids, fids) = checked_rosters(
        &mb,
        &model,
        spec,
        &p.training_owners,
        &p.calibration_owners,
        &q,
    )?;
    let mut calibrated = Grid::new();
    replay_modes(&mb, spec, &cal.queries, &p.modes, &cids, &mut calibrated)?;
    if r["status"] == "calibrated" {
        if calibrated.len() != c.rows.len() {
            return Err("incomplete native calibration replay".into());
        }
        for row in &c.rows {
            let x = calibrated
                .get(&(row.owner.clone(), row.mode.clone()))
                .ok_or("missing mode-specific native calibration query")?;
            if x.registered < p.registered_tick
                || x.issue != row.issued_tick
                || x.sweep != row.sweep_start_tick
                || !x.center.as_ref().map_or(false, |ys| {
                    ys.iter()
                        .map(|v| v.to_bits())
                        .eq(row.predicted_a.iter().map(|v| v.to_bits()))
                })
            {
                return Err(
                    "registered pre-sweep native Ridge center differs from paired calibration"
                        .into(),
                );
            }
        }
    }
    let mut future = Grid::new();
    replay_modes(&mb, spec, &q.queries, &p.modes, &fids, &mut future)?;
    let axes = ["joint", "bonferroni", "separate"];
    let mut rows = Vec::new();
    for owner in &q.owners {
        let cols = p
            .modes
            .iter()
            .map(|mode| future.get(&(owner.to_owned(), mode.clone())))
            .collect::<Vec<_>>();
        let status = owner_status(
            &q,
            p.registered_tick,
            c.ready_tick,
            r["status"] == "calibrated",
            &cols,
        );
        let mut cells = Vec::new();
        let mut all = [status == "eligible"; 3];
        for (mode, opt) in p.modes.iter().zip(cols) {
            let mut cell = json!({"mode":mode,"sweep_start_tick":opt.map(|x|x.sweep),"curve_a":null,
                                "joint":null,"bonferroni":null,"separate":null});
            if status == "eligible" {
                let center = opt
                    .and_then(|x| x.center.as_deref())
                    .ok_or("missing checked center")?;
                cell["curve_a"] = json!(center);
                for (j, &axis) in axes.iter().enumerate() {
                    let rank = if j == 0 { &r[axis] } else { &r[axis][mode] };
                    let rad: Option<Exact> = serde_json::from_value(rank["radius_cf"].clone())?;
                    all[j] &= rad.is_some();
                    cell[axis] = json!({"order_rank":rank["order_rank"],"calibration_owners":rank["calibration_owners"],"radius_cf":rad,
                        "bands_a_cf":rad.as_ref().map(|z|bands(center,&p.scales_a,z)).transpose()?});
                }
            }
            cells.push(cell);
        }
        rows.push(
            json!({"owner":owner,"status":status,"joint_issued":all[0],"bonferroni_issued":all[1],
                         "separate_issued":all[2],"modes":cells}),
        );
    }
    Ok(
        json!({"schema":"clotho.iv-ridge-paired-mode-issued.v1","artifact_sha256":digest(&mb),"plan_sha256":digest(&pb),
       "calibration_sha256":digest(&cb),"cal_issued_sha256":digest(&sb),"cal_query_sha256":digest(&cqb),"input_sha256":digest(&qb),
       "protocol_id":p.protocol_id,"fixture_id":p.fixture_id,"policy_id":p.policy_id,"signal_unit":"A","grid":p.grid,
       "modes":p.modes,"scales_a":p.scales_a,"repeat_ids":p.repeat_ids,"issue_tick":q.issue_tick,
       "joint_target":"all_registered_modes_repeats_and_knots_of_one_new_physical_owner_under_same_serial_policy",
       "separate_target":"marginal_per_mode_only_not_a_joint_coverage_guarantee","rows":rows}),
    )
}
pub(super) fn run(o: &HashMap<String, String>) -> Result<()> {
    if o.keys().any(|k| {
        !matches!(
            k.as_str(),
            "--artifact"
                | "--plan"
                | "--calibration"
                | "--cal-issued"
                | "--cal-query"
                | "--input"
                | "--out"
        )
    }) {
        return Err("unsupported paired prediction option".into());
    }
    let bytes = serde_json::to_vec(&release(o)?)?;
    // read_frozen, used by the scorer, admits 1 MiB. Refuse an unscoreable issue.
    if bytes.len() > 1024 * 1024 {
        return Err("paired issue exceeds 1 MiB; pre-register a smaller forecast batch".into());
    }
    publish(Path::new(required(o, "--out")?), &bytes)
}
