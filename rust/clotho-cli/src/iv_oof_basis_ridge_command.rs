//! Select one registered complete-curve basis strength on design owners only.
use super::*;
use clotho_core::{
    iv_oof_basis_ridge::{Candidate, Config, Evidence, MAX_OOF_OWNERS},
    iv_short_clock_moments::Exact,
};

#[derive(Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Shape {
    end: usize,
    degree: u8,
}
#[derive(Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct DropSpec {
    left_index: usize,
    threshold_a: f64,
    protect_direct_hits: bool,
}
#[derive(Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Selection {
    blocks: Vec<Shape>,
    candidate_shrink_ppm: Vec<u32>,
    drop: DropSpec,
}
impl Selection {
    fn register(&self, s: &Spec) -> Result<Config> {
        s.check()?;
        if s.features.len() > 8
            || s.features.iter().any(|f| {
                matches!(
                    f.to_ascii_lowercase().as_str(),
                    "direct_curve_a"
                        | "selected_curve_a"
                        | "basis_curve_a"
                        | "full_basis_curve_a"
                        | "direct_drop"
                        | "selected_drop"
                        | "full_basis_drop"
                        | "sse_cf"
                        | "selected_shrink_ppm"
                )
            })
        {
            return Err("invalid OOF feature or width".into());
        }
        let grid: Vec<_> = s
            .grid
            .iter()
            .map(|k| (k.branch.as_str(), k.bias_uv))
            .collect();
        let blocks: Vec<_> = self.blocks.iter().map(|b| (b.end, b.degree)).collect();
        Ok(Config::register(
            &grid,
            &blocks,
            &self.candidate_shrink_ppm,
            self.drop.left_index,
            self.drop.threshold_a,
            self.drop.protect_direct_hits,
        )?)
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Train {
    schema: String,
    selection: Selection,
    training: Fit,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Ask {
    schema: String,
    selection: Selection,
    query: Query,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Audit {
    shrink_ppm: u32,
    new_misses: usize,
    misses: usize,
    false_alarms: usize,
    sse_cf: Exact,
    eligible: bool,
}
impl From<Candidate> for Audit {
    fn from(c: Candidate) -> Self {
        Self {
            shrink_ppm: c.shrink_ppm,
            new_misses: c.new_misses,
            misses: c.misses,
            false_alarms: c.false_alarms,
            sse_cf: c.sse_cf,
            eligible: c.eligible,
        }
    }
}
impl From<Audit> for Candidate {
    fn from(c: Audit) -> Self {
        Self {
            shrink_ppm: c.shrink_ppm,
            new_misses: c.new_misses,
            misses: c.misses,
            false_alarms: c.false_alarms,
            sse_cf: c.sse_cf,
            eligible: c.eligible,
        }
    }
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct OofModel {
    schema: String,
    selection: Selection,
    selected_shrink_ppm: u32,
    positive_owners: usize,
    cv: Vec<Audit>,
    direct: Artifact,
}
fn train(mut f: Train) -> Result<OofModel> {
    if f.schema != "clotho.iv-oof-basis-ridge-fit.v1"
        || !(3..=MAX_OOF_OWNERS).contains(&f.training.rows.len())
    {
        return Err("invalid OOF basis Ridge fit".into());
    }
    let config = f.selection.register(&f.training.spec)?;
    // Uses the very same complete-repeat gates and stable owner order as the direct CLI.
    let (x, y) = training_data(&mut f.training)?;
    let e = config.select(&x, &y, f.training.alpha)?;
    let direct = fit_ready(f.training, &x, &y)?;
    Ok(OofModel {
        schema: "clotho.iv-oof-basis-ridge-model.v1".into(),
        selection: f.selection,
        selected_shrink_ppm: e.selected,
        positive_owners: e.positive_owners,
        cv: e.cv.into_iter().map(Audit::from).collect(),
        direct,
    })
}
fn forecast(m: OofModel, q: Ask) -> Result<Value> {
    if m.schema != "clotho.iv-oof-basis-ridge-model.v1"
        || q.schema != "clotho.iv-oof-basis-ridge-query.v1"
        || m.selection != q.selection
    {
        return Err("incompatible OOF model, query, or registered menu".into());
    }
    let c = m.selection.register(&m.direct.spec)?;
    let e = Evidence {
        selected: m.selected_shrink_ppm,
        positive_owners: m.positive_owners,
        cv: m.cv.into_iter().map(Candidate::from).collect(),
    };
    c.check(m.direct.training_owner_count, &e)?;
    issue_curves(
        m.direct,
        q.query,
        m.selection,
        &c,
        e.selected,
        "clotho.iv-oof-basis-ridge-prediction.v1",
    )
}
fn issue_curves(
    direct: Artifact,
    query: Query,
    selection: Selection,
    c: &Config,
    selected: u32,
    schema: &str,
) -> Result<Value> {
    let mut report = predict_rows(direct, query, |id, result| {
        let mut v = json!({"owner":id,"status":"hold","reason":null,"direct_curve_a":null,"direct_drop":null,
            "selected_curve_a":null,"selected_drop":null,"full_basis_curve_a":null,"full_basis_drop":null,"full_basis_reason":null});
        let mut issue = |direct: Vec<f64>| -> std::result::Result<(), &'static str> {
            v["direct_drop"] = json!(c.drop_hit(&direct)?);
            v["direct_curve_a"] = json!(direct);
            match c.curve(&direct, 1_000_000) {
                Ok(p) => {
                    v["full_basis_drop"] = json!(c.drop_hit(&p)?);
                    v["full_basis_curve_a"] = json!(p);
                }
                Err(why) => v["full_basis_reason"] = json!(why),
            }
            let p = c.curve(&direct, selected)?;
            v["selected_drop"] = json!(c.drop_hit(&p)?);
            v["selected_curve_a"] = json!(p);
            v["status"] = json!("predicted");
            Ok(())
        };
        match result.and_then(&mut issue) {
            Ok(()) => (v, true),
            Err(why) => {
                v["reason"] = json!(why);
                (v, false)
            }
        }
    })?;
    report["schema"] = json!(schema);
    report["selected_shrink_ppm"] = json!(selected);
    report["selection"] = serde_json::to_value(selection)?;
    Ok(report)
}
pub(super) fn run(cmd: &str, opts: &HashMap<String, String>) -> Result<()> {
    let is_fit = cmd == "fit-iv-oof-basis-ridge";
    if opts
        .keys()
        .any(|k| k != "--input" && k != "--out" && (is_fit || k != "--artifact"))
    {
        return Err("unexpected OOF basis Ridge option".into());
    }
    let input = Path::new(required(opts, "--input")?);
    let output = if is_fit {
        let b = serde_json::to_vec(&train(read_json(input)?)?)?;
        if b.len() > MODEL_BYTES {
            return Err("OOF artifact exceeds 256 KiB".into());
        }
        b
    } else {
        let path = Path::new(required(opts, "--artifact")?);
        if !path.symlink_metadata()?.is_file() || path.metadata()?.len() > MODEL_BYTES as u64 {
            return Err("not a bounded regular OOF artifact".into());
        }
        serde_json::to_vec(&forecast(read_json(path)?, read_json(input)?)?)?
    };
    publish(Path::new(required(opts, "--out")?), &output)
}

#[path = "iv_gap_basis_ridge_command.rs"]
pub(super) mod gap;
