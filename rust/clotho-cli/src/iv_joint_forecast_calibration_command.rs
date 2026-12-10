//! Whole-owner, row-free calibration artifact; no training labels are exported.
use super::{create_file, iv_shared_lead_tree_score::read_frozen, required, Result};
use clotho_core::iv_joint_forecast_calibration::{
    calibrate_joint_forecast, JointCalibrationEpisode, JointCalibrationSpec,
};
use serde::{Deserialize, Serialize};
use std::{collections::HashMap, path::Path};

pub(super) const FIT_QUERY: &str = "clotho.iv-joint-forecast-calibration-query.v1";
pub(super) const ARTIFACT: &str = "clotho.iv-joint-forecast-calibration.v1";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Spec {
    pub(super) protocol_id: String,
    pub(super) rate_scale: f64,
    pub(super) endpoint_scale: f64,
    pub(super) coverage: [u64; 2],
    pub(super) available_at: f64,
    pub(super) evidence_qualified: bool,
}
impl Spec {
    pub(super) fn core(&self) -> JointCalibrationSpec {
        JointCalibrationSpec {
            protocol_id: self.protocol_id.clone(),
            rate_scale: self.rate_scale,
            endpoint_scale: self.endpoint_scale,
            coverage: self.coverage,
            available_at: self.available_at,
            evidence_qualified: self.evidence_qualified,
        }
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Episode {
    owner: String,
    episode: String,
    base_rate: f64,
    required_rate: f64,
    right_band: [f64; 2],
    observed_right: f64,
}
impl Episode {
    pub(super) fn core(self) -> JointCalibrationEpisode {
        JointCalibrationEpisode {
            owner: self.owner,
            episode: self.episode,
            base_rate: self.base_rate,
            required_rate: self.required_rate,
            right_band: self.right_band,
            observed_right: self.observed_right,
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Fit {
    schema: String,
    spec: Spec,
    design_owners: Vec<String>,
    calibration_roster: Vec<(String, String)>,
    held_owners: Vec<String>,
    episodes: Vec<Episode>,
}

const SCOPE:&str="Whole-owner rank calibration. The recorded rosters contain owner IDs but no per-episode labels, scores or files. Nominal coverage is marginal over comparable exchangeable held owners under the frozen protocol, not a deterministic hardware bound or per-diameter guarantee.";
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Artifact {
    schema: String,
    spec: Spec,
    design_owners: Vec<String>,
    calibration_owners: Vec<String>,
    held_owners: Vec<String>,
    episode_count: usize,
    rank: usize,
    status: String,
    cutoffs_cf: Option<[Vec<String>; 3]>,
    covered: Option<[usize; 4]>,
    scope: String,
}
use clotho_core::iv_joint_forecast_calibration::{JointForecastCalibration, JointForecastRecord};
impl Artifact {
    fn from_model(cal: &JointForecastCalibration) -> Self {
        let r = cal.record();
        let s = r.spec;
        Self {
            schema: ARTIFACT.into(),
            spec: Spec {
                protocol_id: s.protocol_id,
                rate_scale: s.rate_scale,
                endpoint_scale: s.endpoint_scale,
                coverage: s.coverage,
                available_at: s.available_at,
                evidence_qualified: s.evidence_qualified,
            },
            design_owners: r.design_owners,
            calibration_owners: r.calibration_owners,
            held_owners: r.held_owners,
            episode_count: r.episode_count,
            rank: r.rank,
            cutoffs_cf: r.cutoffs_cf,
            covered: r.covered,
            status: cal.status().into(),
            scope: SCOPE.into(),
        }
    }
}
pub(super) fn model_from_bytes(bytes: &[u8]) -> Result<JointForecastCalibration> {
    let wire: Artifact = serde_json::from_slice(bytes)?;
    if wire.schema != ARTIFACT || wire.scope != SCOPE {
        return Err("Expected row-free joint calibration artifact".into());
    }
    let r = JointForecastRecord {
        spec: wire.spec.core(),
        design_owners: wire.design_owners,
        calibration_owners: wire.calibration_owners,
        held_owners: wire.held_owners,
        episode_count: wire.episode_count,
        rank: wire.rank,
        cutoffs_cf: wire.cutoffs_cf,
        covered: wire.covered,
    };
    let model = JointForecastCalibration::from_record(&r)?;
    if wire.status != model.status() || serde_json::to_vec(&Artifact::from_model(&model))? != bytes
    {
        return Err("Calibration artifact does not match canonical aggregate".into());
    }
    Ok(model)
}
pub(super) fn fit_bytes(bytes: &[u8]) -> Result<Vec<u8>> {
    let q: Fit = serde_json::from_slice(bytes)?;
    if q.schema != FIT_QUERY {
        return Err("Wrong joint calibration query schema".into());
    }
    let episodes = q.episodes.into_iter().map(Episode::core).collect::<Vec<_>>();
    let cal = calibrate_joint_forecast(
        &q.spec.core(),
        &q.design_owners,
        &q.calibration_roster,
        &q.held_owners,
        &episodes,
    )?;
    Ok(serde_json::to_vec(&Artifact::from_model(&cal))?)
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("Unsupported joint calibration fit option".into());
    }
    let b = read_frozen(Path::new(required(opts, "--input")?))?;
    create_file(Path::new(required(opts, "--out")?), &fit_bytes(&b)?)
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use serde_json::{json, Value};
    pub(crate) fn query() -> Value {
        json!({"schema":FIT_QUERY,"spec":{"protocol_id":"declared","rate_scale":1.,"endpoint_scale":1.,
        "coverage":[2,3],"available_at":0.,"evidence_qualified":true},"design_owners":["design"],
        "calibration_roster":[["a","one"],["a","two"],["b","one"],["c","one"]],
        "held_owners":["hold"],"episodes":[
            {"owner":"a","episode":"one","base_rate":1.,"required_rate":1.125,"right_band":[3.,3.],"observed_right":3.},
            {"owner":"a","episode":"two","base_rate":1.,"required_rate":1.,"right_band":[3.,3.],"observed_right":3.},
            {"owner":"b","episode":"one","base_rate":1.,"required_rate":1.,"right_band":[3.,3.],"observed_right":3.125},
            {"owner":"c","episode":"one","base_rate":1.,"required_rate":1.,"right_band":[3.,3.],"observed_right":3.}
        ]})
    }
    #[test]
    fn grouped_aggregate_roundtrips_without_labels() {
        let out = fit_bytes(&serde_json::to_vec(&query()).unwrap()).unwrap();
        let text = String::from_utf8(out.clone()).unwrap();
        assert!(
            !text.contains("required_rate")
                && !text.contains("observed_right")
                && !text.contains("calibration_roster")
        );
        assert!(!text.contains("\"two\""));
        model_from_bytes(&out).unwrap();
        let v: Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v["rank"], json!(3));
        let mut tampered = out;
        tampered.push(b' ');
        assert!(model_from_bytes(&tampered).is_err());
    }
    #[test]
    fn failed_selection_or_incomplete_labels_does_not_get_normalized_silently() {
        let mut q = query();
        q["held_owners"] = json!(["a"]);
        assert!(fit_bytes(&serde_json::to_vec(&q).unwrap()).is_err());
        let mut q = query();
        q["episodes"].as_array_mut().unwrap().pop();
        assert!(fit_bytes(&serde_json::to_vec(&q).unwrap()).is_err());
    }
}
