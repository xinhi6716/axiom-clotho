use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::iv_finite_mode_curve::{self as core, Calibration, Curves, Cutoff};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    path::Path,
};

#[derive(Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Knot {
    branch: String,
    bias_uv: i64,
}
#[derive(Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Spec {
    protocol_id: String,
    mode_ids: Vec<String>,
    knots: Vec<Knot>,
    repeat_ids: Vec<String>,
    training_owners: Vec<String>,
    calibration_owners: Vec<String>,
    held_owners: Vec<String>,
    design_tick: i64,
}
fn ids(xs: &[String], max: usize) -> bool {
    !xs.is_empty()
        && xs.len() <= max
        && xs.iter().all(|s| valid_id(s))
        && xs.iter().collect::<HashSet<_>>().len() == xs.len()
}
impl Spec {
    fn valid(&self) -> bool {
        valid_id(&self.protocol_id)
            && self.mode_ids.len() >= 2
            && ids(&self.mode_ids, 8)
            && ids(&self.repeat_ids, 16)
            && ids(&self.training_owners, 256)
            && ids(&self.calibration_owners, 256)
            && ids(&self.held_owners, 256)
            && self
                .training_owners
                .iter()
                .chain(&self.calibration_owners)
                .chain(&self.held_owners)
                .collect::<HashSet<_>>()
                .len()
                == self.training_owners.len()
                    + self.calibration_owners.len()
                    + self.held_owners.len()
            && (2..=128).contains(&self.knots.len())
            && self.knots.iter().all(|k| valid_id(&k.branch))
            && self.knots.iter().any(|k| k.bias_uv > 0)
            && self.knots.iter().any(|k| k.bias_uv < 0)
            && self
                .knots
                .iter()
                .map(|k| (&k.branch, k.bias_uv))
                .collect::<HashSet<_>>()
                .len()
                == self.knots.len()
    }
    fn forecast(&self, f: &Forecast) -> Result<()> {
        let c = &f.mode_curves_a;
        core::check(c)?;
        if c.len() != self.mode_ids.len()
            || c[0].len() != self.repeat_ids.len()
            || c[0][0].len() != self.knots.len()
            || self.design_tick > f.inputs_ready_tick
            || f.inputs_ready_tick >= f.issue_tick
            || f.issue_tick >= f.target_tick
        {
            return Err("frozen mode/repeat/knot dimensions or chronology mismatch".into());
        }
        Ok(())
    }
}
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Forecast {
    owner: String,
    inputs_ready_tick: i64,
    issue_tick: i64,
    target_tick: i64,
    mode_curves_a: Curves,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CalRow {
    forecast: Forecast,
    observed_tick: i64,
    observed_a: Vec<Vec<f64>>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Train {
    schema: String,
    spec: Spec,
    coverage: [u32; 2],
    calibration_ready_tick: i64,
    rows: Vec<CalRow>,
}
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Model {
    schema: String,
    spec: Spec,
    coverage: [u32; 2],
    calibration_ready_tick: i64,
    rank: usize,
    cutoffs_cf: Cutoff,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    protocol_id: String,
    forecast: Forecast,
}
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Issued {
    schema: String,
    artifact_sha256: String,
    forecast: Forecast,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Held {
    schema: String,
    issue_sha256: String,
    owner: String,
    repeat_ids: Vec<String>,
    knots: Vec<Knot>,
    observed_tick: i64,
    observed_a: Vec<Vec<f64>>,
}
fn digest(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}
fn bytes(p: &str) -> Result<Vec<u8>> {
    read_frozen(Path::new(p))
}
fn read<T: DeserializeOwned>(p: &str) -> Result<T> {
    Ok(serde_json::from_slice(&bytes(p)?)?)
}
fn fit(t: Train) -> Result<Model> {
    if t.schema != "clotho.iv-finite-mode-curve-fit.v1"
        || !t.spec.valid()
        || t.rows.len() != t.spec.calibration_owners.len()
    {
        return Err("incorrect fit schema or incomplete calibration owners".into());
    }
    let mut seen = HashSet::new();
    for r in &t.rows {
        t.spec.forecast(&r.forecast)?;
        if !t.spec.calibration_owners.contains(&r.forecast.owner)
            || !seen.insert(&r.forecast.owner)
            || r.observed_tick < r.forecast.target_tick
            || r.observed_tick >= t.calibration_ready_tick
        {
            return Err("calibration owner or delayed observation mismatch".into());
        }
    }
    let input = t
        .rows
        .iter()
        .map(|r| Calibration {
            curves: &r.forecast.mode_curves_a,
            truth: &r.observed_a,
        })
        .collect::<Vec<_>>();
    let (rank, cutoffs_cf) = core::fit(&input, t.coverage)?;
    Ok(Model {
        schema: "clotho.iv-finite-mode-curve-artifact.v1".into(),
        spec: t.spec,
        coverage: t.coverage,
        calibration_ready_tick: t.calibration_ready_tick,
        rank,
        cutoffs_cf,
    })
}
fn validate(m: &Model, f: &Forecast) -> Result<()> {
    let k = core::rank(m.spec.calibration_owners.len(), m.coverage)?;
    if m.schema != "clotho.iv-finite-mode-curve-artifact.v1"
        || !m.spec.valid()
        || k != m.rank
        || (k <= m.spec.calibration_owners.len()) != m.cutoffs_cf.is_some()
        || !m.spec.held_owners.contains(&f.owner)
        || m.calibration_ready_tick >= f.issue_tick
    {
        return Err("invalid artifact, held owner or calibration cutoff".into());
    }
    if let Some(c) = &m.cutoffs_cf {
        core::check_cutoffs(c)?;
    }
    m.spec.forecast(f)
}
pub(super) fn run(cmd: &str, o: &HashMap<String, String>) -> Result<()> {
    let keys: &[&str] = match cmd {
        "fit-iv-finite-mode-curve" => &["--input", "--out"],
        "issue-iv-finite-mode-curve" => &["--artifact", "--input", "--out"],
        "score-iv-finite-mode-curve" => &["--artifact", "--issue", "--input", "--out"],
        _ => return Err("unknown finite-mode command".into()),
    };
    if o.len() != keys.len() || o.keys().any(|k| !keys.contains(&k.as_str())) {
        return Err("unexpected finite-mode options".into());
    }
    let p = required(o, "--input")?;
    let v: Value = if cmd == "fit-iv-finite-mode-curve" {
        serde_json::to_value(fit(read(p)?)?)?
    } else {
        let b = bytes(required(o, "--artifact")?)?;
        let m: Model = serde_json::from_slice(&b)?;
        if cmd == "issue-iv-finite-mode-curve" {
            let q: Query = read(p)?;
            if q.schema != "clotho.iv-finite-mode-curve-query.v1"
                || q.protocol_id != m.spec.protocol_id
            {
                return Err("unmatched query protocol".into());
            }
            validate(&m, &q.forecast)?;
            serde_json::to_value(Issued {
                schema: "clotho.iv-finite-mode-curve-issued.v1".into(),
                artifact_sha256: digest(&b),
                forecast: q.forecast,
            })?
        } else {
            let x = bytes(required(o, "--issue")?)?;
            let i: Issued = serde_json::from_slice(&x)?;
            let h: Held = read(p)?;
            validate(&m, &i.forecast)?;
            if i.schema != "clotho.iv-finite-mode-curve-issued.v1"
                || h.schema != "clotho.iv-finite-mode-curve-held.v1"
                || i.artifact_sha256 != digest(&b)
                || h.issue_sha256 != digest(&x)
                || i.forecast.owner != h.owner
                || h.knots != m.spec.knots
                || h.repeat_ids != m.spec.repeat_ids
                || h.observed_tick < i.forecast.target_tick
            {
                return Err(
                    "held outcomes differ from original issued owner/coordinates/bytes".into(),
                );
            }
            if h.observed_a.len() != m.spec.repeat_ids.len()
                || h.observed_a
                    .iter()
                    .any(|r| r.len() != m.spec.knots.len() || r.iter().any(|v| !v.is_finite()))
            {
                return Err("incomplete or nonfinite held repeats".into());
            }
            match m.cutoffs_cf {
                None => {
                    json!({"schema":"clotho.iv-finite-mode-curve-scored.v1","owner":h.owner,"status":"hold_calibration_rank"})
                }
                Some(a) => {
                    let s = core::score(&i.forecast.mode_curves_a, &h.observed_a, &a)?;
                    json!({"schema":"clotho.iv-finite-mode-curve-scored.v1","owner":h.owner,"status":"scored",
                     "same_mode_covered":!s.survivors.is_empty(),"surviving_mode_ids":s.survivors.iter().map(|&j|&m.spec.mode_ids[j]).collect::<Vec<_>>(),
                     "per_mode_max_residual_cf":s.per_mode,"marginal_residual_cf":s.marginal,
                     "marginal_at_same_radius":s.marginal_at_shared,"marginal_at_own_radius":s.marginal_at_own})
                }
            }
        }
    };
    create_file(Path::new(required(o, "--out")?), &serde_json::to_vec(&v)?)
}
