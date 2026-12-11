//! Freeze one signed-grid owner score, issue without labels, and replay before scoring.
use super::{
    iv_complete_grid_ridge_command::{check_signed_grid, Knot},
    iv_shared_lead_tree_score::read_frozen,
    required,
    ridge_inference::publish,
    Result,
};
use clotho_core::{
    iv_shape_basis::canonical_shape_id,
    iv_shared_curve_gain::{
        calibrate, local_gain, rank, validate_gain, Band, Curve, Fraction, Radius, MAX_KNOTS,
        MAX_OWNERS,
    },
    iv_short_clock_moments::Exact,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeSet, HashMap},
    path::Path,
};

const FIT: &str = "clotho.iv-shared-curve-gain-fit.v1";
const ART: &str = "clotho.iv-shared-curve-gain-artifact.v1";
const QUERY: &str = "clotho.iv-shared-curve-gain-query.v1";
const ISSUE: &str = "clotho.iv-shared-curve-gain-issue.v1";
const HELD: &str = "clotho.iv-shared-curve-gain-held.v1";
const SCORE: &str = "clotho.iv-shared-curve-gain-score.v1";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Spec {
    protocol_id: String,
    fixture_id: String,
    predictor_id: String,
    design_frozen_tick: i64,
    gain_band: Band,
    coverage: [u64; 2],
    grid: Vec<Knot>,
    training_owners: Vec<String>,
    calibration_owners: Vec<String>,
    held_owners: Vec<String>,
}
impl Spec {
    fn validate(&self) -> Result<usize> {
        if ![&self.protocol_id, &self.fixture_id, &self.predictor_id]
            .iter()
            .all(|s| canonical_shape_id(s))
            || !(4..=MAX_KNOTS).contains(&self.grid.len())
            || self.training_owners.len() > MAX_OWNERS
            || self.held_owners.is_empty()
            || self.held_owners.len() > MAX_OWNERS
        {
            return Err(
                "unknown identifiers, incomplete signed grid, or invalid registered role size"
                    .into(),
            );
        }
        let k = rank(self.calibration_owners.len(), self.coverage)?;
        validate_gain(self.gain_band)?;
        check_signed_grid(&self.grid)?;
        let mut unique = BTreeSet::new();
        if self
            .training_owners
            .iter()
            .chain(&self.calibration_owners)
            .chain(&self.held_owners)
            .any(|s| !canonical_shape_id(s) || !unique.insert(s))
        {
            return Err("invalid physical owner, duplicate owner, or overlapping train/calibration/held roles".into());
        }
        Ok(k)
    }
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Forecast {
    owner: String,
    inputs_ready_tick: i64,
    issue_tick: i64,
    sweep_tick: i64,
    #[serde(
        default,
        deserialize_with = "supplied_gain",
        skip_serializing_if = "Option::is_none"
    )]
    gain_band: Option<Band>,
    base_a: Vec<Fraction>,
    reference_a: Vec<Fraction>,
}
// Absence means use the registered global prior. An explicitly missing/null
// standards report must not silently be replaced by that prior.
fn supplied_gain<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> std::result::Result<Option<Band>, D::Error> {
    Band::deserialize(d).map(Some)
}
impl Forecast {
    fn curve(&self, spec: &Spec) -> Result<Curve> {
        if self.inputs_ready_tick < spec.design_frozen_tick
            || self.inputs_ready_tick >= self.issue_tick
            || self.issue_tick >= self.sweep_tick
            || self.base_a.len() != spec.grid.len()
            || self.reference_a.len() != spec.grid.len()
        {
            return Err("invalid pre-sweep clock order or incomplete signed curve".into());
        }
        Ok(Curve::new(
            local_gain(spec.gain_band, self.gain_band)?,
            &self.base_a,
            &self.reference_a,
        )?)
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CalibrationRow {
    forecast: Forecast,
    observed_tick: i64,
    observed_a: Vec<Fraction>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Fit {
    schema: String,
    spec: Spec,
    artifact_ready_tick: i64,
    rows: Vec<CalibrationRow>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Artifact {
    schema: String,
    spec: Spec,
    artifact_ready_tick: i64,
    rank: usize,
    radius_cf: Option<Exact>,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    protocol_id: String,
    fixture_id: String,
    predictor_id: String,
    grid: Vec<Knot>,
    forecast: Forecast,
}
#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Issued {
    schema: String,
    status: String,
    artifact_sha256: String,
    query: Query,
    gain_band: Band,
    radius_cf: Option<Exact>,
    /// Coordinate projections only; the signed base and loadings remain in the query.
    projection_a_cf: Option<Vec<[Exact; 2]>>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Held {
    schema: String,
    issue_sha256: String,
    owner: String,
    grid: Vec<Knot>,
    observed_tick: i64,
    observed_a: Vec<Fraction>,
}

fn fit(f: Fit) -> Result<Artifact> {
    if f.schema != FIT {
        return Err("wrong shared-curve calibration schema".into());
    }
    let k = f.spec.validate()?;
    let expected: BTreeSet<_> = f
        .spec
        .calibration_owners
        .iter()
        .map(String::as_str)
        .collect();
    if f.rows.len() != expected.len() {
        return Err("incomplete preregistered calibration roster".into());
    }
    let mut used = BTreeSet::new();
    let mut scores = Vec::with_capacity(f.rows.len());
    for row in &f.rows {
        let g = &row.forecast;
        if !expected.contains(g.owner.as_str())
            || !used.insert(g.owner.as_str())
            || row.observed_tick < g.sweep_tick
            || row.observed_tick >= f.artifact_ready_tick
        {
            return Err(
                "unregistered/repeated calibration owner or invalid observation/availability clock"
                    .into(),
            );
        }
        let c = g.curve(&f.spec)?;
        scores.push(c.required(&row.observed_a)?.joint);
    }
    let radius_cf = calibrate(scores, f.spec.coverage)?.map(|r| r.exact());
    Ok(Artifact {
        schema: ART.into(),
        spec: f.spec,
        artifact_ready_tick: f.artifact_ready_tick,
        rank: k,
        radius_cf,
    })
}
impl Artifact {
    fn restore(&self) -> Result<Option<Radius>> {
        let k = self.spec.validate()?;
        if self.schema != ART
            || self.rank != k
            || self.artifact_ready_tick <= self.spec.design_frozen_tick
            || self.radius_cf.is_some() != (k <= self.spec.calibration_owners.len())
        {
            return Err("inconsistent frozen artifact".into());
        }
        Ok(self.radius_cf.as_ref().map(Radius::restore).transpose()?)
    }
}
fn issue(art: &Artifact, digest: &str, q: &Query) -> Result<Issued> {
    let r = art.restore()?;
    if q.schema != QUERY
        || q.protocol_id != art.spec.protocol_id
        || q.fixture_id != art.spec.fixture_id
        || q.predictor_id != art.spec.predictor_id
        || q.grid != art.spec.grid
        || !art.spec.held_owners.contains(&q.forecast.owner)
        || art.artifact_ready_tick >= q.forecast.issue_tick
    {
        return Err(
            "unregistered held query, late artifact, or mismatched frozen grid/predictor".into(),
        );
    }
    let c = q.forecast.curve(&art.spec)?;
    let status = if r.is_some() {
        "issued"
    } else {
        "hold_insufficient_owners"
    };
    Ok(Issued {
        schema: ISSUE.into(),
        status: status.into(),
        artifact_sha256: digest.into(),
        query: q.clone(),
        gain_band: local_gain(art.spec.gain_band, q.forecast.gain_band)?,
        radius_cf: art.radius_cf.clone(),
        projection_a_cf: r.as_ref().map(|r| c.projections(r)),
    })
}
fn sha(raw: &[u8]) -> String {
    format!("{:x}", Sha256::digest(raw))
}
fn score(art: &Artifact, art_digest: &str, raw: &[u8], h: Held) -> Result<Value> {
    let issued: Issued = serde_json::from_slice(raw)?;
    let issue_digest = sha(raw);
    if h.schema != HELD
        || h.issue_sha256 != issue_digest
        || issued.artifact_sha256 != art_digest
        || issued != issue(art, art_digest, &issued.query)?
    {
        return Err(
            "held packet is not bound to the deterministic replay of the supplied artifact/query"
                .into(),
        );
    }
    let f = &issued.query.forecast;
    if h.owner != f.owner || h.grid != issued.query.grid || h.observed_tick < f.sweep_tick {
        return Err("wrong held owner, grid, or observation clock".into());
    }
    let curve = f.curve(&art.spec)?;
    // Check held vector even on nonissuance, but never count a HOLD as a miss/pass.
    let req = curve.required(&h.observed_a)?;
    if let Some(r) = art.restore()? {
        let witness = curve.witness(&h.observed_a, &r)?;
        Ok(
            json!({"schema":SCORE,"status":"scored","owner":h.owner,"issue_sha256":issue_digest,
            "radius_cf":r.exact(),"required_radius_cf":req.joint.exact(),
            "separate_required_radius_cf":req.separate.exact(),"optimal_gain_cf":req.optimal_gain_cf,
            "gain_witness_cf":witness,"joint_compatible":req.joint<=r,
            "separate_compatible":req.separate<=r}),
        )
    } else {
        Ok(
            json!({"schema":SCORE,"status":"hold_insufficient_owners","owner":h.owner,"issue_sha256":issue_digest,
            "radius_cf":null,"required_radius_cf":null,"separate_required_radius_cf":null,"optimal_gain_cf":null,
            "gain_witness_cf":null,"joint_compatible":null,"separate_compatible":null}),
        )
    }
}
pub(super) fn run(cmd: &str, opts: &HashMap<String, String>) -> Result<()> {
    let is_fit = cmd == "fit-iv-shared-curve-gain";
    let is_score = cmd == "score-iv-shared-curve-gain";
    if (!is_fit && !is_score && cmd != "issue-iv-shared-curve-gain")
        || opts.keys().any(|k| {
            k != "--input"
                && k != "--out"
                && (is_fit || k != "--artifact")
                && (!is_score || k != "--issue")
        })
    {
        return Err("unknown shared-curve-gain command or option".into());
    }
    let read = |key: &str| -> Result<Vec<u8>> {
        let p = Path::new(required(opts, key)?);
        if !p.symlink_metadata()?.is_file() {
            return Err("expected a bounded regular input".into());
        }
        read_frozen(p)
    };
    let input = read("--input")?;
    let result = if is_fit {
        serde_json::to_vec(&fit(serde_json::from_slice(&input)?)?)?
    } else {
        let raw = read("--artifact")?;
        let a: Artifact = serde_json::from_slice(&raw)?;
        let hash = sha(&raw);
        if is_score {
            serde_json::to_vec(&score(
                &a,
                &hash,
                &read("--issue")?,
                serde_json::from_slice(&input)?,
            )?)?
        } else {
            serde_json::to_vec(&issue(&a, &hash, &serde_json::from_slice(&input)?)?)?
        }
    };
    if result.len() > 1024 * 1024 {
        return Err("result exceeds replay byte budget".into());
    }
    publish(Path::new(required(opts, "--out")?), &result)
}
