use super::{
    iv_complete_grid_ridge_command::{check_signed_grid, Knot},
    iv_owner_mode_calibration_command::{digest, file, safe_json},
    iv_square_transfer_command::valid_id,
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
struct Repeat {
    id: String,
    tick: i64,
    curve_a: Option<Vec<f64>>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    owner: String,
    mode: Option<String>,
    actual_sweep_start_tick: i64,
    released_tick: i64,
    repeats: Vec<Repeat>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Held {
    schema: String,
    plan_sha256: String,
    issue_sha256: String,
    grid: Vec<Knot>,
    actual_physical_owners_and_modes_qualified: bool,
    rows: Vec<Observation>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PlanRow {
    owner: String,
    repeat_ids: Vec<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    schema: String,
    grid: Vec<Knot>,
    policy_id: String,
    fixture_id: String,
    protocol_id: String,
    frozen_tick: i64,
    locked_owner_and_repeat_design_qualified: bool,
    rows: Vec<PlanRow>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Seal {
    schema: String,
    plan_sha256: String,
    issue_sha256: String,
    recorded_tick: i64,
    independent_pre_acquisition_publication_qualified: bool,
}
#[derive(Default)]
struct Counts {
    registered: usize,
    fully_observed: usize,
    conditional_issued: usize,
    pooled_issued: usize,
    conditional_scored: usize,
    pooled_scored: usize,
    conditional_covered: usize,
    pooled_covered: usize,
    both_scored: usize,
    both_covered: usize,
    neither_covered: usize,
    conditional_only_covered: usize,
    pooled_only_covered: usize,
}
impl Counts {
    fn push(&mut self, complete: bool, c: bool, p: bool, cs: Option<bool>, ps: Option<bool>) {
        self.registered += 1;
        self.fully_observed += usize::from(complete);
        self.conditional_issued += usize::from(c);
        self.pooled_issued += usize::from(p);
        self.conditional_scored += usize::from(cs.is_some());
        self.pooled_scored += usize::from(ps.is_some());
        self.conditional_covered += usize::from(cs == Some(true));
        self.pooled_covered += usize::from(ps == Some(true));
        if let (Some(a), Some(b)) = (cs, ps) {
            self.both_scored += 1;
            match (a, b) {
                (true, true) => self.both_covered += 1,
                (false, false) => self.neither_covered += 1,
                (true, false) => self.conditional_only_covered += 1,
                (false, true) => self.pooled_only_covered += 1,
            }
        }
    }
    fn summary(&self) -> Value {
        json!({"registered_owners":self.registered,"fully_observed_owners":self.fully_observed,
          "conditional":{"issued":self.conditional_issued,"scored":self.conditional_scored,"covered":self.conditional_covered},
          "pooled":{"issued":self.pooled_issued,"scored":self.pooled_scored,"covered":self.pooled_covered},
          "common":{"scored":self.both_scored,"both_cover":self.both_covered,"neither_covers":self.neither_covered,
             "conditional_only_covers":self.conditional_only_covered,"pooled_only_covers":self.pooled_only_covered}})
    }
}
pub(super) fn run(o: &HashMap<String, String>) -> Result<()> {
    if o.keys().any(|k| {
        !matches!(
            k.as_str(),
            "--plan" | "--issue" | "--seal" | "--held" | "--out"
        )
    }) {
        return Err("unsupported scoring option".into());
    }
    let fplan = file(o, "--plan")?;
    let fissue = file(o, "--issue")?;
    let fseal = file(o, "--seal")?;
    let fheld = file(o, "--held")?;
    for b in [&fplan, &fissue, &fseal, &fheld] {
        safe_json(b)?;
    }
    let p: Plan = serde_json::from_slice(&fplan)?;
    let s: Seal = serde_json::from_slice(&fseal)?;
    let h: Held = serde_json::from_slice(&fheld)?;
    let v: Value = serde_json::from_slice(&fissue)?;
    let hp = digest(&fplan);
    let hi = digest(&fissue);
    if p.schema != "clotho.iv-owner-mode-score-plan.v1"
        || s.schema != "clotho.iv-owner-mode-score-seal.v1"
        || h.schema != "clotho.iv-owner-mode-held.v1"
        || v["schema"] != "clotho.iv-ridge-owner-mode-band-issued.v1"
        || v["signal_unit"] != "A"
        || v["policy_id"].as_str() != Some(&p.policy_id)
        || v["fixture_id"].as_str() != Some(&p.fixture_id)
        || v["protocol_id"].as_str() != Some(&p.protocol_id)
        || v["grid"] != json!(p.grid)
        || p.grid != h.grid
        || s.plan_sha256 != hp
        || h.plan_sha256 != hp
        || s.issue_sha256 != hi
        || h.issue_sha256 != hi
        || !(1..=2048).contains(&p.rows.len())
        || h.rows.len() > p.rows.len()
    {
        return Err("held scope, registered plan, or independent issue seal mismatch".into());
    }
    check_signed_grid(&p.grid)?;
    let plan = p
        .rows
        .iter()
        .map(|r| (r.owner.as_str(), r))
        .collect::<BTreeMap<_, _>>();
    let held = h
        .rows
        .iter()
        .map(|r| (r.owner.as_str(), r))
        .collect::<BTreeMap<_, _>>();
    let rows = v["rows"].as_array().ok_or("missing issue roster")?;
    let mut issued = BTreeMap::new();
    for r in rows {
        let id = r["owner"].as_str().ok_or("invalid issued owner")?;
        if !plan.contains_key(id) || issued.insert(id, r).is_some() {
            return Err("unregistered or duplicate issued owner".into());
        }
    }
    let required_repeats = v["required_repeats_per_owner"]
        .as_u64()
        .filter(|n| (1..=128).contains(n))
        .ok_or("invalid frozen repeat count")? as usize;
    if issued.len() != plan.len()
        || held.len() != h.rows.len()
        || h.rows.iter().any(|r| !plan.contains_key(r.owner.as_str()))
        || plan.len() != p.rows.len()
        || p.rows.iter().any(|r| {
            !valid_id(&r.owner)
                || r.repeat_ids.len() != required_repeats
                || r.repeat_ids.iter().any(|x| !valid_id(x))
                || r.repeat_ids.iter().collect::<BTreeSet<_>>().len() != r.repeat_ids.len()
        })
    {
        return Err("invalid or substituted registered owner and repeat roster".into());
    }
    let scoped = |r: &Value| {
        matches!((r["issue_tick"].as_i64(),r["sweep_start_tick"].as_i64()),
         (Some(i),Some(t)) if p.frozen_tick<i && i<=s.recorded_tick && s.recorded_tick<t)
    };
    let gate = if !p.locked_owner_and_repeat_design_qualified
        || !s.independent_pre_acquisition_publication_qualified
        || !h.actual_physical_owners_and_modes_qualified
        || !rows.iter().all(scoped)
    {
        Some("hold_unqualified_split_timing_or_independent_pre_acquisition_seal")
    } else {
        None
    };
    let mut report = json!({"schema":"clotho.iv-owner-mode-score-result.v1","status":gate.unwrap_or("scored"),
        "plan_sha256":hp,"issue_sha256":hi,"seal_sha256":digest(&fseal),"held_sha256":digest(&fheld),
        "summary":null,"by_mode":null,"owners":null});
    if gate.is_none() {
        let scales: Vec<Fraction> = serde_json::from_value(v["scales_a"].clone())?;
        if scales.len() != p.grid.len() || scales.iter().any(|x| x[0] <= 0 || x[1] <= 0) {
            return Err("malformed frozen score scales".into());
        }
        let mut summary = Counts::default();
        let mut mode_ct = BTreeMap::<Option<String>, Counts>::new();
        let mut results = Vec::new();
        for (_, r) in plan {
            let issue = issued[r.owner.as_str()];
            let obs = held.get(r.owner.as_str());
            let m: Option<String> = serde_json::from_value(issue["mode"].clone())?;
            if m.as_ref().map_or(false, |x| !valid_id(x)) {
                return Err("invalid issued mode label".into());
            }
            let c: Option<Exact> =
                serde_json::from_value(issue["conditional"]["radius_cf"].clone())?;
            let p: Option<Exact> = serde_json::from_value(issue["pooled"]["radius_cf"].clone())?;
            let pred: Option<Vec<f64>> = serde_json::from_value(issue["curve_a"].clone())?;
            let expected = r.repeat_ids.iter().collect::<BTreeSet<_>>();
            let mut complete = false;
            let mut observed = Vec::new();
            let mut reason = "hold_missing_owner_observation";
            if let Some(o) = obs {
                let seen = o.repeats.iter().map(|w| &w.id).collect::<BTreeSet<_>>();
                let time_ok = o.mode == m
                    && Some(o.actual_sweep_start_tick) == issue["sweep_start_tick"].as_i64()
                    && o.actual_sweep_start_tick < o.released_tick
                    && o.repeats
                        .iter()
                        .all(|w| o.actual_sweep_start_tick <= w.tick && w.tick < o.released_tick);
                if seen.len() != o.repeats.len() || seen.iter().any(|w| !expected.contains(w)) {
                    return Err("extra or duplicate held repeat".into());
                }
                let time_ok = time_ok
                    && o.repeats
                        .first()
                        .map_or(false, |r| r.tick == o.actual_sweep_start_tick)
                    && o.repeats.windows(2).all(|w| w[0].tick < w[1].tick);
                if !time_ok {reason="hold_mismatched_achieved_mode_or_acquisition";}
                else if seen!=expected || o.repeats.iter().any(|w|!matches!(&w.curve_a,Some(v) if v.len()==scales.len()&&v.iter().all(|x|x.is_finite()))) {
                    reason="hold_incomplete_registered_repeats";
                } else {
                    complete=true;observed=o.repeats.iter().filter_map(|w|w.curve_a.clone()).collect();
                    reason="observed_complete";
                }
            }
            let score = if complete {
                pred.as_ref()
                    .map(|x| core::score(x, &observed, &scales))
                    .transpose()?
            } else {
                None
            };
            let cov = |a: &Option<Exact>| {
                score
                    .as_ref()
                    .zip(a.as_ref())
                    .map(|(x, y)| core::covered(x, y))
                    .transpose()
            };
            let cs = cov(&c)?;
            let ps = cov(&p)?;
            summary.push(complete, c.is_some(), p.is_some(), cs, ps);
            mode_ct
                .entry(m.clone())
                .or_default()
                .push(complete, c.is_some(), p.is_some(), cs, ps);
            results.push(json!({"owner":r.owner,"mode":m,"observation_status":reason,"max_normalized_residual_cf":score,
                "conditional_issued":c.is_some(),"pooled_issued":p.is_some(),"conditional_covered":cs,"pooled_covered":ps}));
        }
        report["summary"] = summary.summary();
        report["by_mode"] = json!(mode_ct
            .into_iter()
            .map(|(m, c)| json!({"mode":m,"metrics":c.summary()}))
            .collect::<Vec<_>>());
        report["owners"] = json!(results);
    }
    publish(
        Path::new(required(o, "--out")?),
        &serde_json::to_vec(&report)?,
    )
}
