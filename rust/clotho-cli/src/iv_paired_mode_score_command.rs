//! Recompute a frozen multischedule issue, check its separately recorded digest,
//! then (and only then) expose held measurements for complete physical owners.
use super::{
    iv_complete_grid_ridge_command::Knot,
    iv_owner_mode_calibration_command::{digest, file},
    iv_ridge_paired_mode_command::release,
    required,
    ridge_inference::publish,
    Result,
};
use clotho_core::{
    iv_common_decay_contrast::Fraction, iv_owner_mode_band as core, iv_short_clock_moments::Exact,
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
    curve_a: Option<Vec<f64>>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Cell {
    owner: String,
    mode: String,
    actual_sweep_start_tick: i64,
    released_tick: i64,
    repeats: Vec<Repeat>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Held {
    schema: String,
    issue_sha256: String,
    grid: Vec<Knot>,
    actual_paired_owner_order_and_fixture_qualified: bool,
    rows: Vec<Cell>,
}
#[derive(Default)]
struct Margin {
    issued: usize,
    scored: usize,
    covered: usize,
}
impl Margin {
    fn add(&mut self, issued: bool, x: Option<bool>) {
        self.issued += issued as usize;
        self.scored += x.is_some() as usize;
        self.covered += (x == Some(true)) as usize
    }
    fn get(&self) -> Value {
        json!({"issued":self.issued,"scored":self.scored,"covered":self.covered})
    }
}
#[derive(Default)]
struct Pair {
    n: usize,
    both: usize,
    none: usize,
    only_joint: usize,
    only_control: usize,
}
impl Pair {
    fn add(&mut self, a: Option<bool>, b: Option<bool>) {
        if let (Some(x), Some(y)) = (a, b) {
            self.n += 1;
            match (x, y) {
                (true, true) => self.both += 1,
                (false, false) => self.none += 1,
                (true, false) => self.only_joint += 1,
                (false, true) => self.only_control += 1,
            }
        }
    }
    fn get(&self) -> Value {
        json!({"scored_on_both":self.n,"both_cover":self.both,"neither_covers":self.none,"joint_only_covers":self.only_joint,"comparator_only_covers":self.only_control})
    }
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
                | "--issue"
                | "--seal"
                | "--held"
                | "--out"
        )
    }) {
        return Err("unsupported paired scorer option".into());
    }
    let v = release(o)?;
    let ib = file(o, "--issue")?;
    let sb = file(o, "--seal")?;
    let s: Seal = serde_json::from_slice(&sb)?;
    let hi = digest(&ib);
    let at = v["issue_tick"].as_i64().ok_or("missing issue tick")?;
    if serde_json::to_vec(&v)? != ib
        || s.schema != "clotho.iv-paired-ridge-seal.v1"
        || s.issue_sha256 != hi
    {
        return Err(
            "forecast not the exact replayed issue, or independent receipt binds another issue"
                .into(),
        );
    }
    let hb = file(o, "--held")?;
    let h: Held = serde_json::from_slice(&hb)?;
    if h.schema != "clotho.iv-paired-ridge-held.v1"
        || h.issue_sha256 != hi
        || v["grid"] != json!(h.grid)
    {
        return Err("held signed grid or issue differs".into());
    }
    let rr: Vec<String> = serde_json::from_value(v["repeat_ids"].clone())?;
    let modes: Vec<String> = serde_json::from_value(v["modes"].clone())?;
    let scales: Vec<Fraction> = serde_json::from_value(v["scales_a"].clone())?;
    let rows = v["rows"].as_array().ok_or("missing issue roster")?;
    let ids = rows
        .iter()
        .filter_map(|w| w["owner"].as_str())
        .collect::<BTreeSet<_>>();
    let mut obs = BTreeMap::new();
    for x in &h.rows {
        if !ids.contains(x.owner.as_str())
            || !modes.contains(&x.mode)
            || obs.insert((x.owner.as_str(), x.mode.as_str()), x).is_some()
        {
            return Err("unknown or duplicate held owner/mode cell".into());
        }
        let mut seen = BTreeSet::new();
        if x.repeats
            .iter()
            .any(|r| !rr.contains(&r.id) || !seen.insert(&r.id))
        {
            return Err("extra or duplicate held repeat".into());
        }
    }
    let axes = ["joint", "bonferroni", "separate"];
    let mut totals: [Margin; 3] = std::array::from_fn(|_| Margin::default());
    let mut pairs: [Pair; 2] = std::array::from_fn(|_| Pair::default());
    let mut marginals: BTreeMap<&str, [Margin; 3]> = modes
        .iter()
        .map(|m| (m.as_str(), std::array::from_fn(|_| Margin::default())))
        .collect();
    let mut owners = Vec::new();
    let mut complete_n = 0;
    let mut sealed_issued = [0usize; 3];
    for row in rows {
        let id = row["owner"].as_str().ok_or("missing owner")?;
        let cells = row["modes"].as_array().ok_or("missing issued cells")?;
        let issue_flags = axes.map(|a| row[format!("{a}_issued")].as_bool().unwrap_or(false));
        let seal_ok = s.independent_pre_acquisition_publication_qualified
            && s.recorded_tick >= at
            && cells.iter().all(|x| {
                x["sweep_start_tick"]
                    .as_i64()
                    .map_or(true, |t| s.recorded_tick < t)
            })
            && modes.iter().all(|m| {
                obs.get(&(id, m.as_str()))
                    .map_or(true, |o| s.recorded_tick < o.actual_sweep_start_tick)
            });
        let actual_ok = h.actual_paired_owner_order_and_fixture_qualified;
        let mut previous = None;
        let mut ordered = true;
        for m in &modes {
            if let Some(c) = obs.get(&(id, m.as_str())) {
                if previous.map_or(false, |t| t >= c.actual_sweep_start_tick) {
                    ordered = false;
                }
                previous = Some(
                    c.repeats
                        .iter()
                        .map(|r| r.tick)
                        .max()
                        .unwrap_or(c.actual_sweep_start_tick)
                        .max(c.actual_sweep_start_tick),
                )
            }
        }
        let scope_ok = actual_ok && ordered;
        let mut all_complete = true;
        let mut all_cover = [true; 3];
        let mut cell_reports = Vec::new();
        for cell in cells {
            let m = cell["mode"].as_str().ok_or("missing mode")?;
            let center: Option<Vec<f64>> = serde_json::from_value(cell["curve_a"].clone())?;
            let mut score = None;
            let mut complete = false;
            let acquired = if !actual_ok {
                "hold_unqualified_paired_acquisition"
            } else if !ordered {
                "hold_achieved_modes_overlap_or_reverse"
            } else if let Some(x) = obs.get(&(id, m)) {
                let by_id = x
                    .repeats
                    .iter()
                    .map(|a| (a.id.as_str(), a))
                    .collect::<BTreeMap<_, _>>();
                let ordered_repeats = rr
                    .iter()
                    .filter_map(|k| by_id.get(k.as_str()).copied())
                    .collect::<Vec<_>>();
                if cell["sweep_start_tick"].as_i64() != Some(x.actual_sweep_start_tick)
                    || x.actual_sweep_start_tick >= x.released_tick
                {
                    "hold_mismatched_achieved_mode_timing"
                } else if ordered_repeats.len() != rr.len()
                    || !ordered_repeats.iter().all(|a| {
                        a.curve_a.as_ref().map_or(false, |y| {
                            y.len() == scales.len() && y.iter().all(|z| z.is_finite())
                        })
                    })
                {
                    "hold_incomplete_registered_repeats"
                } else if ordered_repeats[0].tick != x.actual_sweep_start_tick
                    || ordered_repeats.windows(2).any(|w| w[0].tick >= w[1].tick)
                    || ordered_repeats
                        .last()
                        .map_or(true, |a| a.tick >= x.released_tick)
                {
                    "hold_mismatched_achieved_repeat_chronology"
                } else {
                    complete = true;
                    if seal_ok {
                        let ys = ordered_repeats
                            .iter()
                            .filter_map(|a| a.curve_a.clone())
                            .collect::<Vec<_>>();
                        score = center
                            .as_deref()
                            .map(|p| core::score(p, &ys, &scales))
                            .transpose()?;
                    }
                    "observed_complete"
                }
            } else {
                "hold_missing_registered_mode"
            };
            let reason = if seal_ok {
                acquired
            } else {
                "hold_no_independent_pre_acquisition_seal"
            };
            all_complete &= complete;
            let mut co = json!({"mode":m,"observation_status":reason,"acquisition_status":acquired,"max_normalized_residual_cf":score});
            for (i, &axis) in axes.iter().enumerate() {
                let rad: Option<Exact> = serde_json::from_value(cell[axis]["radius_cf"].clone())?;
                let covered = score
                    .as_ref()
                    .zip(rad.as_ref())
                    .map(|(a, b)| core::covered(a, b))
                    .transpose()?;
                all_cover[i] &= covered == Some(true);
                marginals.get_mut(m).ok_or("missing registered mode")?[i]
                    .add(rad.is_some(), covered);
                co[format!("{axis}_covered")] = json!(covered);
            }
            cell_reports.push(co);
        }
        complete_n += all_complete as usize;
        let mut outcomes = [None; 3];
        let mut report = json!({"owner":id,"complete_acquisition":all_complete,
            "independent_pre_acquisition_seal":seal_ok,"registered_mode_order_qualified":scope_ok,"modes":cell_reports});
        for (i, &axis) in axes.iter().enumerate() {
            sealed_issued[i] += usize::from(seal_ok && issue_flags[i]);
            outcomes[i] = (all_complete && seal_ok && issue_flags[i]).then_some(all_cover[i]);
            totals[i].add(issue_flags[i], outcomes[i]);
            report[format!("{axis}_covered")] = json!(outcomes[i]);
        }
        pairs[0].add(outcomes[0], outcomes[1]);
        pairs[1].add(outcomes[0], outcomes[2]);
        owners.push(report);
    }
    let mut summary = json!({"registered_owners":rows.len(),"fully_observed_owners":complete_n,
        "joint_vs_bonferroni":pairs[0].get(),"joint_vs_separate":pairs[1].get()});
    for (i, &axis) in axes.iter().enumerate() {
        summary[axis] = totals[i].get();
        summary["independently_sealed_issuance"][axis] = json!(sealed_issued[i]);
    }
    let mm=marginals.into_iter().map(|(mode,ct)|json!({"mode":mode,"joint":ct[0].get(),"bonferroni":ct[1].get(),"separate":ct[2].get()})).collect::<Vec<_>>();
    let result = json!({"schema":"clotho.iv-ridge-paired-mode-score.v1","issue_sha256":hi,"seal_sha256":digest(&sb),"held_sha256":digest(&hb),
        "summary":summary,"by_mode":mm,"owners":owners,"comparison_unit":"one_same_physical_owner_all_registered_cells",
        "scope":"same_ordered_protocol_observational_owner_coverage_not_causal_mode_effect"});
    publish(
        Path::new(required(o, "--out")?),
        &serde_json::to_vec(&result)?,
    )
}
