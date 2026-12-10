//! Frozen whole-owner fit and row-free prediction. No fit at query time.
#[path = "iv_paired_reference_oof_blend_command.rs"]
mod oof_blend;
use super::{
    repeat_endpoint_command::read_json,
    required,
    ridge_inference::{publish, State},
    Result,
};
use clotho_core::{
    iv_paired_reference_ridge::{Models, Plan, Prediction},
    iv_shape_basis::canonical_shape_id,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::{BTreeSet, HashMap},
    path::Path,
};

const CAP: usize = 4096;

#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Spec {
    protocol_id: String,
    fixture_id: String,
    plane_id: String,
    group_unit: String,
    signal_unit: String,
    delay_ticks: [u32; 3],
    fixture_h2_minus_h1_a: [f64; 3],
}
impl Spec {
    fn plan(&self) -> Result<Plan> {
        if self.signal_unit != "A"
            || !matches!(self.group_unit.as_str(), "device" | "lot")
            || ![&self.protocol_id, &self.fixture_id, &self.plane_id]
                .iter()
                .all(|s| canonical_shape_id(s))
        {
            return Err(
                "require exact named protocol, fixture, plane, device or lot grouping, and amperes"
                    .into(),
            );
        }
        let plan = Plan {
            delay: self.delay_ticks,
            fixture_h2_minus_h1: self.fixture_h2_minus_h1_a,
        };
        plan.validate()?;
        Ok(plan)
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Read {
    acquired: Option<i64>,
    received: Option<i64>,
    current_a: Option<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Visible {
    owner: String,
    matched_pair_and_calibration_qualified: bool,
    registered_tick: i64,
    h1_trigger: i64,
    h2_trigger: i64,
    issue_tick: i64,
    h1: [Read; 3],
    h2_prefix: [Read; 2],
}
impl Visible {
    // Failure of a valid query row is an explicit HOLD, never dropped or imputed.
    fn visible(&self, spec: &Spec) -> std::result::Result<[f64; 5], &'static str> {
        if !self.matched_pair_and_calibration_qualified {
            return Err("unqualified_pair_or_fixture");
        }
        let [t0, t1, t2] = spec.delay_ticks;
        let at = |trigger: i64, dt: u32| trigger.checked_add(i64::from(dt)).ok_or("clock_overflow");
        if self.registered_tick >= self.h1_trigger
            || at(self.h1_trigger, t2)? >= self.h2_trigger
            || self.issue_tick >= at(self.h2_trigger, t2)?
        {
            return Err("registration_history_order_or_target_cutoff");
        }
        let current = |r: &Read, expected: i64| {
            if r.acquired != Some(expected) {
                return Err("unmatched_attained_delay");
            }
            match r.received {
                Some(rt) if rt >= expected && rt < self.issue_tick => (),
                _ => return Err("not_available_before_issue"),
            }
            r.current_a
                .filter(|v| v.is_finite())
                .ok_or("missing_visible_current")
        };
        Ok([
            current(&self.h1[0], at(self.h1_trigger, t0)?)?,
            current(&self.h1[1], at(self.h1_trigger, t1)?)?,
            current(&self.h1[2], at(self.h1_trigger, t2)?)?,
            current(&self.h2_prefix[0], at(self.h2_trigger, t0)?)?,
            current(&self.h2_prefix[1], at(self.h2_trigger, t1)?)?,
        ])
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TrainRow {
    visible: Visible,
    h2_later: Read,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Fit {
    schema: String,
    spec: Spec,
    alpha: f64,
    held_owners: Vec<String>,
    rows: Vec<TrainRow>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Model {
    schema: String,
    spec: Spec,
    alpha: f64,
    training_owner_count: usize,
    held_owners: Vec<String>,
    direct: State,
    residual: State,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    spec: Spec,
    rows: Vec<Visible>,
}

fn roster(ids: &[String]) -> Result<BTreeSet<&str>> {
    if ids.is_empty() || ids.len() > CAP || ids.iter().any(|id| !canonical_shape_id(id)) {
        return Err("invalid predeclared held physical owner roster".into());
    }
    let out: BTreeSet<_> = ids.iter().map(String::as_str).collect();
    if out.len() != ids.len() {
        return Err("duplicate held physical owner".into());
    }
    Ok(out)
}

fn training_pair(r: &TrainRow, spec: &Spec) -> Result<([f64; 5], f64)> {
    let x = r.visible.visible(spec)?;
    let t = r
        .visible
        .h2_trigger
        .checked_add(i64::from(spec.delay_ticks[2]))
        .ok_or("clock overflow")?;
    if r.h2_later.acquired != Some(t) || !matches!(r.h2_later.received,Some(v) if v>=t) {
        return Err("training target must be the actual later H2 report".into());
    }
    let y = r
        .h2_later
        .current_a
        .filter(|v| v.is_finite())
        .ok_or("missing training target")?;
    Ok((x, y))
}

fn fit(f: Fit) -> Result<Model> {
    if f.schema != "clotho.iv-paired-reference-ridge-fit.v1" || !(2..=CAP).contains(&f.rows.len()) {
        return Err("unsupported paired-reference training schema or size".into());
    }
    let plan = f.spec.plan()?;
    let held = roster(&f.held_owners)?;
    let mut seen = BTreeSet::new();
    // Canonical order makes a training row shuffle irrelevant to floating sums.
    let mut rows = f.rows;
    rows.sort_by(|a, b| a.visible.owner.cmp(&b.visible.owner));
    let mut x = Vec::with_capacity(rows.len());
    let mut y = Vec::with_capacity(rows.len());
    for r in &rows {
        let id = r.visible.owner.as_str();
        if !canonical_shape_id(id) || held.contains(id) || !seen.insert(id) {
            return Err("invalid, repeated, or held training owner".into());
        }
        let (features, target) = training_pair(r, &f.spec)?;
        x.push(features);
        y.push(target);
    }
    let [d, c] = Models::fit(plan, &x, &y, f.alpha)?.summaries();
    Ok(Model {
        schema: "clotho.iv-paired-reference-ridge-model.v1".into(),
        spec: f.spec,
        alpha: f.alpha,
        training_owner_count: rows.len(),
        held_owners: held.into_iter().map(str::to_owned).collect(),
        direct: State::from_core(d),
        residual: State::from_core(c),
    })
}

fn predict(m: Model, q: Query) -> Result<Value> {
    if m.schema != "clotho.iv-paired-reference-ridge-model.v1"
        || !(2..=CAP).contains(&m.training_owner_count)
        || !m.alpha.is_finite()
        || m.alpha <= 0.0
        || q.schema != "clotho.iv-paired-reference-ridge-query.v1"
        || q.rows.is_empty()
        || q.rows.len() > CAP
        || q.spec != m.spec
    {
        return Err("invalid fitted model, row count, or mismatched registered query".into());
    }
    let model = Models::restore(
        m.spec.plan()?,
        [m.direct.into_core(), m.residual.into_core()],
    )?;
    let held = roster(&m.held_owners)?;
    let (issued, rows) = issue_rows(&m.spec, &held, q.rows, &model, |p| Ok(arm_values(p)))?;
    Ok(
        json!({"schema":"clotho.iv-paired-reference-ridge-prediction.v1","spec":q.spec,
        "registered_held_owners":held.len(),"submitted_owners":rows.len(),"issued":issued,"rows":rows}),
    )
}

fn arm_values(p: &Prediction) -> Value {
    json!({"affine_reference":p.anchor,"direct_ridge":p.direct,
           "residual_correction":p.correction,"reference_plus_ridge":p.hybrid})
}

fn issue_rows(
    spec: &Spec,
    held: &BTreeSet<&str>,
    submitted: Vec<Visible>,
    model: &Models,
    forecast: impl Fn(&Prediction) -> Result<Value>,
) -> Result<(usize, Vec<Value>)> {
    let mut seen = BTreeSet::new();
    let mut rows = Vec::new();
    for r in submitted {
        if !held.contains(r.owner.as_str()) || !seen.insert(r.owner.clone()) {
            return Err("new or repeated query owner outside the predeclared held roster".into());
        }
        let v = match r.visible(spec) {
            Ok(x) => {
                let point = forecast(&model.predict(&x)?)?;
                json!({"owner":r.owner,"status":"predicted","reason":null,"prediction_a":point})
            }
            Err(reason) => {
                json!({"owner":r.owner,"status":"hold","reason":reason,"prediction_a":null})
            }
        };
        rows.push(v);
    }
    let issued = rows.iter().filter(|v| v["status"] == "predicted").count();
    Ok((issued, rows))
}

pub(super) fn run(cmd: &str, opts: &HashMap<String, String>) -> Result<()> {
    if cmd.ends_with("-oof-blend") {
        return oof_blend::run(cmd, opts);
    }
    let is_fit = cmd == "fit-iv-paired-reference-ridge";
    if opts
        .keys()
        .any(|k| k != "--input" && k != "--out" && (is_fit || k != "--artifact"))
    {
        return Err("unexpected paired-reference ridge option".into());
    }
    let path = Path::new(required(opts, "--input")?);
    let bytes = if is_fit {
        serde_json::to_vec(&fit(read_json(path)?)?)?
    } else {
        let file = Path::new(required(opts, "--artifact")?);
        serde_json::to_vec(&predict(read_json(file)?, read_json(path)?)?)?
    };
    publish(Path::new(required(opts, "--out")?), &bytes)
}
