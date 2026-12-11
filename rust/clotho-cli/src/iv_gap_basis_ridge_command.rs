//! Grouped, embargoed donor-gap validation of one signed-curve smoother.
use super::*;
use clotho_core::iv_oof_basis_ridge::gap::{Design, Fold};

#[derive(Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Gap {
    feature: String,
    cutpoints: Vec<f64>,
    embargo: f64,
    registered_tick: i64,
}
impl Gap {
    fn register(&self, s: &Spec) -> Result<(Design, usize)> {
        if s.features.iter().any(|n| {
            matches!(
                n.to_ascii_lowercase().as_str(),
                "worst_block_mse_cf"
                    | "validation_owners"
                    | "donor_owners"
                    | "purged_owners"
                    | "positive_owners"
                    | "new_misses"
                    | "misses"
                    | "false_alarms"
                    | "eligible"
            )
        }) {
            return Err("gap audit outputs are not valid pre-sweep features".into());
        }
        let i = s
            .features
            .iter()
            .position(|n| n == &self.feature)
            .ok_or("gap feature is not in the registered pre-sweep vector")?;
        Ok((Design::new(&self.cutpoints, self.embargo)?, i))
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GapTrain {
    schema: String,
    gap: Gap,
    selection: Selection,
    training: Fit,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GapAsk {
    schema: String,
    gap: Gap,
    selection: Selection,
    query: Query,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FoldAudit {
    validation_owners: usize,
    donor_owners: usize,
    purged_owners: usize,
    positive_owners: usize,
    cv: Vec<Audit>,
}
impl From<Fold> for FoldAudit {
    fn from(f: Fold) -> Self {
        Self {
            validation_owners: f.validation_owners,
            donor_owners: f.donor_owners,
            purged_owners: f.purged_owners,
            positive_owners: f.positive_owners,
            cv: f.cv.into_iter().map(Audit::from).collect(),
        }
    }
}
impl From<FoldAudit> for Fold {
    fn from(f: FoldAudit) -> Self {
        Self {
            validation_owners: f.validation_owners,
            donor_owners: f.donor_owners,
            purged_owners: f.purged_owners,
            positive_owners: f.positive_owners,
            cv: f.cv.into_iter().map(Candidate::from).collect(),
        }
    }
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct GapModel {
    schema: String,
    gap: Gap,
    selection: Selection,
    selected_shrink_ppm: u32,
    folds: Vec<FoldAudit>,
    direct: Artifact,
}
fn train_gap(mut f: GapTrain) -> Result<GapModel> {
    if f.schema != "clotho.iv-gap-basis-ridge-fit.v1"
        || !(3..=MAX_OOF_OWNERS).contains(&f.training.rows.len())
        || f.training
            .rows
            .iter()
            .any(|r| f.gap.registered_tick >= r.visible.issue_tick)
    {
        return Err("invalid gap fit schema, owner count or late split registration".into());
    }
    let c = f.selection.register(&f.training.spec)?;
    let (design, i) = f.gap.register(&f.training.spec)?;
    let (x, y) = training_data(&mut f.training)?;
    let (folds, e) = design.select(&c, &x, &y, i, f.training.alpha)?;
    let direct = fit_ready(f.training, &x, &y)?;
    Ok(GapModel {
        schema: "clotho.iv-gap-basis-ridge-model.v1".into(),
        gap: f.gap,
        selection: f.selection,
        selected_shrink_ppm: e.selected,
        folds: folds.into_iter().map(FoldAudit::from).collect(),
        direct,
    })
}
fn forecast_gap(m: GapModel, q: GapAsk) -> Result<Value> {
    if m.schema != "clotho.iv-gap-basis-ridge-model.v1"
        || q.schema != "clotho.iv-gap-basis-ridge-query.v1"
        || m.gap != q.gap
        || m.selection != q.selection
        || q.query
            .rows
            .iter()
            .any(|r| m.gap.registered_tick >= r.issue_tick)
    {
        return Err("incompatible gap model, query, registration or candidate menu".into());
    }
    let c = m.selection.register(&m.direct.spec)?;
    let (design, _) = m.gap.register(&m.direct.spec)?;
    let e = design.reduce(
        &c,
        m.direct.training_owner_count,
        m.direct.spec.grid.len(),
        &m.folds.into_iter().map(Fold::from).collect::<Vec<_>>(),
    )?;
    if e.selected != m.selected_shrink_ppm {
        return Err("selected shrink is not the eligible minimax gap candidate".into());
    }
    let mut v = issue_curves(
        m.direct,
        q.query,
        m.selection,
        &c,
        e.selected,
        "clotho.iv-gap-basis-ridge-prediction.v1",
    )?;
    v["gap"] = serde_json::to_value(m.gap)?;
    v["validation"] = json!({"positive_design_owners":e.positive_owners,"candidates":e.cv.into_iter().map(|x|json!({
        "shrink_ppm":x.shrink_ppm,"worst_block_mse_cf":x.sse_cf,"new_misses":x.new_misses,
        "misses":x.misses,"false_alarms":x.false_alarms,"eligible":x.eligible})).collect::<Vec<_>>()});
    Ok(v)
}
pub(in super::super) fn run(cmd: &str, opts: &HashMap<String, String>) -> Result<()> {
    let fitting = cmd == "fit-iv-gap-basis-ridge";
    if opts
        .keys()
        .any(|k| k != "--input" && k != "--out" && (fitting || k != "--artifact"))
    {
        return Err("unexpected gap basis Ridge option".into());
    }
    let input = Path::new(required(opts, "--input")?);
    let bytes = if fitting {
        let b = serde_json::to_vec(&train_gap(read_json(input)?)?)?;
        if b.len() > MODEL_BYTES {
            return Err("gap artifact exceeds 256 KiB".into());
        }
        b
    } else {
        let path = Path::new(required(opts, "--artifact")?);
        if !path.symlink_metadata()?.is_file() || path.metadata()?.len() > MODEL_BYTES as u64 {
            return Err("not a bounded regular gap model".into());
        }
        serde_json::to_vec(&forecast_gap(read_json(path)?, read_json(input)?)?)?
    };
    publish(Path::new(required(opts, "--out")?), &bytes)
}
