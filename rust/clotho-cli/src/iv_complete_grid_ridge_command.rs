//! Fixed-grid, whole-owner Ridge fit/predict. Held observations are never a query input.
#[path = "iv_complete_grid_gain_line_command.rs"]
mod gain_line;
use super::{repeat_endpoint_command::read_json, required, ridge_inference::publish, Result};
use clotho_core::{
    iv_complete_grid_ridge::{
        owner_curve, Head, Model, Summary, MAX_FEATURES, MAX_KNOTS, MAX_OWNERS, MAX_REPEATS,
    },
    iv_shape_basis::canonical_shape_id,
    regression::{RidgeFeatureScalerSummary, RidgeTargetScalerSummary},
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet, HashMap},
    path::Path,
};

#[path = "iv_branch_basis_ridge_command.rs"]
mod basis;
#[path = "iv_oof_basis_ridge_command.rs"]
mod oof_basis;

const MODEL_BYTES: usize = 256 * 1024;

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(super) struct Knot {
    pub(super) branch: String,
    pub(super) bias_uv: i64,
}
#[derive(Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Spec {
    protocol_id: String,
    fixture_id: String,
    features: Vec<String>,
    grid: Vec<Knot>,
    signal_unit: String,
}
impl Spec {
    fn check(&self) -> Result<()> {
        if !canonical_shape_id(&self.protocol_id)
            || !canonical_shape_id(&self.fixture_id)
            || self.signal_unit != "A"
            || !(1..=MAX_FEATURES).contains(&self.features.len())
            || !(4..=MAX_KNOTS).contains(&self.grid.len())
        {
            return Err(
                "invalid protocol, fixture, feature width, signed grid size, or current unit"
                    .into(),
            );
        }
        let mut names = BTreeSet::new();
        for name in &self.features {
            if !canonical_shape_id(name)
                || !names.insert(name)
                || matches!(
                    name.to_ascii_lowercase().as_str(),
                    "owner"
                        | "repeat_id"
                        | "branch"
                        | "bias_uv"
                        | "current_a"
                        | "curve_a"
                        | "target"
                        | "targets"
                        | "points"
                        | "repeats"
                        | "held_owners"
                )
            {
                return Err("feature order must use unique preregistered non-target names".into());
            }
        }
        check_signed_grid(&self.grid)
    }
}
/// Check order, polarities and contiguous monotone branch runs without converting integer bias.
pub(super) fn check_signed_grid(grid: &[Knot]) -> Result<()> {
    if !grid.iter().any(|k| k.bias_uv < 0) || !grid.iter().any(|k| k.bias_uv > 0) {
        return Err("complete signed grid requires negative and positive voltage".into());
    }
    let mut seen = BTreeSet::new();
    let (mut up, mut down) = (false, false);
    let mut first = 0;
    while first < grid.len() {
        let label = &grid[first].branch;
        if !canonical_shape_id(label) || !seen.insert(label) {
            return Err("branch runs must be unique and contiguous".into());
        }
        let mut end = first + 1;
        while end < grid.len() && grid[end].branch == *label {
            end += 1;
        }
        if end - first < 2 {
            return Err("each branch requires at least two distinct registered knots".into());
        }
        let run = &grid[first..end];
        let order = run[1].bias_uv.cmp(&run[0].bias_uv);
        if order == Ordering::Equal
            || run
                .windows(2)
                .any(|p| p[1].bias_uv.cmp(&p[0].bias_uv) != order)
        {
            return Err(
                "branch knots must be strictly monotone in their registered order".into(),
            );
        }
        up |= order == Ordering::Greater;
        down |= order == Ordering::Less;
        first = end;
    }
    if !up || !down {
        return Err("complete grid requires increasing and decreasing branches".into());
    }
    Ok(())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Visible {
    owner: String,
    registered_tick: i64,
    features_ready_tick: i64,
    issue_tick: i64,
    sweep_start_tick: i64,
    features: Vec<Option<f64>>,
}
impl Visible {
    fn as_of(&self, n: usize) -> std::result::Result<Vec<f64>, &'static str> {
        if self.features.len() != n {
            return Err("feature_width");
        }
        if self.registered_tick >= self.issue_tick || self.issue_tick >= self.sweep_start_tick {
            return Err("registration_issue_or_sweep_order");
        }
        if self.features_ready_tick >= self.issue_tick {
            return Err("features_not_available_before_issue");
        }
        self.features
            .iter()
            .map(|x| {
                x.filter(|v| v.is_finite())
                    .ok_or("missing_pre_sweep_feature")
            })
            .collect()
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Point {
    branch: String,
    bias_uv: i64,
    current_a: Option<f64>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Repeat {
    repeat_id: String,
    start_tick: i64,
    points: Vec<Point>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Training {
    visible: Visible,
    repeats: Vec<Repeat>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Fit {
    schema: String,
    spec: Spec,
    alpha: f64,
    held_owners: Vec<String>,
    rows: Vec<Training>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    spec: Spec,
    rows: Vec<Visible>,
}
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct FScaler {
    origin: f64,
    magnitude: f64,
    mean_delta: f64,
    deviation: f64,
}
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct TScaler {
    origin: f64,
    magnitude: f64,
    deviation: f64,
}
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct HeadWire {
    knot: Knot,
    coefficients: Vec<f64>,
    intercept: f64,
    target_scaler: TScaler,
}
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Artifact {
    schema: String,
    spec: Spec,
    alpha: f64,
    training_owner_count: usize,
    held_owners: Vec<String>,
    feature_scalers: Vec<FScaler>,
    heads: Vec<HeadWire>,
}
fn roster(owners: &[String]) -> Result<BTreeSet<&str>> {
    let s: BTreeSet<_> = owners.iter().map(String::as_str).collect();
    if owners.is_empty()
        || owners.len() > MAX_OWNERS
        || s.len() != owners.len()
        || owners.iter().any(|o| !canonical_shape_id(o))
    {
        return Err("invalid, duplicate or unbounded held physical owner roster".into());
    }
    Ok(s)
}
fn training_data(f: &mut Fit) -> Result<(Vec<Vec<f64>>, Vec<Vec<f64>>)> {
    if f.schema != "clotho.iv-complete-grid-ridge-fit.v1"
        || !(2..=MAX_OWNERS).contains(&f.rows.len())
    {
        return Err("invalid complete-grid fit schema or owner count".into());
    }
    f.spec.check()?;
    let held = roster(&f.held_owners)?;
    let mut seen = BTreeSet::new();
    let mut x = Vec::new();
    let mut y = Vec::new();
    f.rows.sort_by(|a, b| a.visible.owner.cmp(&b.visible.owner));
    for r in &mut f.rows {
        let id = r.visible.owner.as_str();
        if !canonical_shape_id(id) || held.contains(id) || !seen.insert(id) {
            return Err("invalid, duplicated or protected owner in training".into());
        }
        x.push(r.visible.as_of(f.spec.features.len())?);
        if !(1..=MAX_REPEATS).contains(&r.repeats.len())
            || r.repeats.iter().map(|a| a.start_tick).min() != Some(r.visible.sweep_start_tick)
        {
            return Err("register the actual first full sweep and bounded nonempty repeats".into());
        }
        r.repeats.sort_by(|a, b| a.repeat_id.cmp(&b.repeat_id));
        let mut repeat_ids = BTreeSet::new();
        let mut starts = BTreeSet::new();
        let mut curves = Vec::new();
        for t in &r.repeats {
            if !canonical_shape_id(&t.repeat_id)
                || !repeat_ids.insert(&t.repeat_id)
                || !starts.insert(t.start_tick)
                || t.points.len() != f.spec.grid.len()
            {
                return Err("invalid repeat identity, time, or incomplete curve".into());
            }
            let mut curve = Vec::new();
            for (k, p) in f.spec.grid.iter().zip(&t.points) {
                if p.branch != k.branch || p.bias_uv != k.bias_uv {
                    return Err("off-grid, reordered or substituted acquisition knot".into());
                }
                curve.push(
                    p.current_a
                        .filter(|v| v.is_finite())
                        .ok_or("missing signed target at a registered knot")?,
                );
            }
            curves.push(curve);
        }
        y.push(owner_curve(&curves, f.spec.grid.len())?);
    }
    Ok((x, y))
}
fn fit(mut f: Fit) -> Result<Artifact> {
    let (x, y) = training_data(&mut f)?;
    fit_ready(f, &x, &y)
}
fn fit_ready(f: Fit, x: &[Vec<f64>], y: &[Vec<f64>]) -> Result<Artifact> {
    let held = roster(&f.held_owners)?;
    let summary = Model::fit(x, y, f.alpha)?.summary();
    let feature_scalers = summary
        .scalers
        .into_iter()
        .map(|s| FScaler {
            origin: s.origin,
            magnitude: s.magnitude,
            mean_delta: s.mean_delta,
            deviation: s.deviation,
        })
        .collect();
    let heads = f
        .spec
        .grid
        .iter()
        .cloned()
        .zip(summary.heads)
        .map(|(knot, h)| HeadWire {
            knot,
            coefficients: h.coefficients,
            intercept: h.intercept,
            target_scaler: TScaler {
                origin: h.target_scaler.origin,
                magnitude: h.target_scaler.magnitude,
                deviation: h.target_scaler.deviation,
            },
        })
        .collect();
    Ok(Artifact {
        schema: "clotho.iv-complete-grid-ridge-model.v1".into(),
        spec: f.spec,
        alpha: f.alpha,
        training_owner_count: x.len(),
        held_owners: held.into_iter().map(str::to_owned).collect(),
        feature_scalers,
        heads,
    })
}
fn predict(m: Artifact, q: Query) -> Result<Value> {
    predict_rows(m, q, |id, result| match result {
        Ok(curve) => (
            json!({"owner":id,"status":"predicted","reason":null,"curve_a":curve}),
            true,
        ),
        Err(reason) => (
            json!({"owner":id,"status":"hold","reason":reason,"curve_a":null}),
            false,
        ),
    })
}
fn predict_rows(
    m: Artifact,
    q: Query,
    render: impl Fn(&str, std::result::Result<Vec<f64>, &'static str>) -> (Value, bool),
) -> Result<Value> {
    if m.schema != "clotho.iv-complete-grid-ridge-model.v1"
        || q.schema != "clotho.iv-complete-grid-ridge-query.v1"
        || q.spec != m.spec
        || !(2..=MAX_OWNERS).contains(&m.training_owner_count)
        || !m.alpha.is_finite()
        || m.alpha <= 0.
        || m.feature_scalers.len() != m.spec.features.len()
        || m.heads.len() != m.spec.grid.len()
        || q.rows.is_empty()
        || q.rows.len() > MAX_OWNERS
    {
        return Err("incompatible complete-grid model, query or protocol".into());
    }
    m.spec.check()?;
    let held = roster(&m.held_owners)?;
    let scalers = m
        .feature_scalers
        .into_iter()
        .map(|s| RidgeFeatureScalerSummary {
            origin: s.origin,
            magnitude: s.magnitude,
            mean_delta: s.mean_delta,
            deviation: s.deviation,
        })
        .collect();
    let mut heads = Vec::new();
    for (h, k) in m.heads.into_iter().zip(&m.spec.grid) {
        if h.knot != *k {
            return Err("fitted head not bound to registered branch/voltage".into());
        }
        heads.push(Head {
            coefficients: h.coefficients,
            intercept: h.intercept,
            target_scaler: RidgeTargetScalerSummary {
                origin: h.target_scaler.origin,
                magnitude: h.target_scaler.magnitude,
                deviation: h.target_scaler.deviation,
            },
        });
    }
    let model = Model::restore(Summary { scalers, heads })?;
    let mut submitted = BTreeMap::new();
    for v in &q.rows {
        if !held.contains(v.owner.as_str()) || submitted.insert(v.owner.as_str(), v).is_some() {
            return Err("query owner duplicated or outside protected roster".into());
        }
        if v.features.len() != m.spec.features.len() {
            return Err("unexpected feature width in query".into());
        }
    }
    let mut rows = Vec::new();
    let mut issued = 0;
    for id in &held {
        let result = submitted
            .get(id)
            .ok_or("not_submitted")
            .and_then(|v| v.as_of(m.spec.features.len()))
            .and_then(|x| model.predict(&x).map_err(|_| "prediction_numeric_range"));
        let (row, both_issued) = render(id, result);
        if both_issued {
            issued += 1;
        }
        rows.push(row);
    }
    Ok(
        json!({"schema":"clotho.iv-complete-grid-ridge-prediction.v1","spec":m.spec,"registered_held_owners":held.len(),
        "submitted_owners":submitted.len(),"issued":issued,"rows":rows}),
    )
}
// Mode calibration and target forecasts must replay this exact portable model.
pub(super) fn replay_for_mode(
    model: &[u8],
    query: &[u8],
) -> Result<(Value, BTreeMap<String, (i64, i64, i64)>, usize)> {
    if model.len() > MODEL_BYTES {return Err("portable complete-grid artifact too large".into());}
    super::numeric_json::reject_numeric_underflow(model)?;
    super::numeric_json::reject_numeric_underflow(query)?;
    let m: Artifact=serde_json::from_slice(model)?;
    let q: Query=serde_json::from_slice(query)?;
    let signed=m.training_owner_count;
    let rows=q.rows.iter().map(|r|(r.owner.clone(),(r.registered_tick,r.issue_tick,r.sweep_start_tick))).collect();
    Ok((predict(m,q)?,rows,signed))
}
pub(super) fn run(cmd: &str, opts: &HashMap<String, String>) -> Result<()> {
    if cmd == "predict-iv-ridge-rail-window-ratio" {
        return gain_line::bridge_rail_ratio_run(opts);
    }
    if cmd == "predict-iv-ridge-window-drop" {
        return gain_line::bridge_window_run(opts);
    }
    if matches!(cmd, "issue-iv-ridge-curve-plane" | "score-iv-ridge-curve-plane") {
        return gain_line::bridge_run(opts, cmd.starts_with("score-"));
    }
    if cmd == "lift-iv-complete-grid-gain-line" || cmd == "lift-iv-complete-grid-affine-plane" { return gain_line::run(opts, cmd == "lift-iv-complete-grid-affine-plane"); }
    if cmd == "score-iv-ridge-conditioned-curve" {
        return gain_line::score_conditioned_curve_run(opts);
    }
    if cmd == "predict-iv-ridge-conditioned-work-charge" {
        return gain_line::bridge_conditioned_modes_run(opts);
    }
    if cmd == "predict-iv-ridge-work-charge-modes" {
        return gain_line::bridge_timing_modes_run(opts);
    }
    if matches!(cmd, "predict-iv-ridge-terminal-work" | "predict-iv-ridge-work-charge") {
        return gain_line::bridge_work_run(opts, cmd == "predict-iv-ridge-work-charge");
    }
    if matches!(
        cmd,
        "fit-iv-branch-basis-ridge" | "predict-iv-branch-basis-ridge"
    ) {
        return basis::run(cmd, opts);
    }
    if matches!(cmd, "fit-iv-gap-basis-ridge" | "predict-iv-gap-basis-ridge") {
        return oof_basis::gap::run(cmd, opts);
    }
    if matches!(cmd, "fit-iv-oof-basis-ridge" | "predict-iv-oof-basis-ridge") {
        return oof_basis::run(cmd, opts);
    }
    let is_fit = cmd == "fit-iv-complete-grid-ridge";
    if opts
        .keys()
        .any(|k| k != "--out" && k != "--input" && (is_fit || k != "--artifact"))
    {
        return Err("unexpected complete-grid Ridge option".into());
    }
    let input = Path::new(required(opts, "--input")?);
    let bytes = if is_fit {
        let b = serde_json::to_vec(&fit(read_json(input)?)?)?;
        if b.len() > MODEL_BYTES {
            return Err("complete-grid artifact exceeds 256 KiB".into());
        }
        b
    } else {
        let path = Path::new(required(opts, "--artifact")?);
        if !path.symlink_metadata()?.is_file() || path.metadata()?.len() > MODEL_BYTES as u64 {
            return Err("not a bounded regular complete-grid artifact".into());
        }
        serde_json::to_vec(&predict(read_json(path)?, read_json(input)?)?)?
    };
    publish(Path::new(required(opts, "--out")?), &bytes)
}
