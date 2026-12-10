//! Explicit opt-in strict numeric Ridge; prediction never invokes fit.
use super::*;
use clotho_core::regression::{
    RidgeFeatureScalerSummary, RidgeInferenceSummary, RidgeTargetScalerSummary,
};

const SCHEMA: &str = "clotho.ridge_inference.v1";
const LIMIT: u64 = 64 * 1024;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Summary {
    schema_version: String,
    model: String,
    features: Vec<String>,
    target: String,
    state: State,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct State {
    feature_scalers: Vec<Feature>,
    coefficients: Vec<f64>,
    intercept: f64,
    target_scaler: Target,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Feature {
    origin: f64,
    magnitude: f64,
    mean_delta: f64,
    deviation: f64,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Target {
    origin: f64,
    magnitude: f64,
    deviation: f64,
}

impl State {
    pub(super) fn from_core(summary: RidgeInferenceSummary) -> Self {
        Self {
            feature_scalers: summary
                .feature_scalers
                .into_iter()
                .map(|x| Feature {
                    origin: x.origin,
                    magnitude: x.magnitude,
                    mean_delta: x.mean_delta,
                    deviation: x.deviation,
                })
                .collect(),
            coefficients: summary.coefficients,
            intercept: summary.intercept,
            target_scaler: Target {
                origin: summary.target_scaler.origin,
                magnitude: summary.target_scaler.magnitude,
                deviation: summary.target_scaler.deviation,
            },
        }
    }

    pub(super) fn into_core(self) -> RidgeInferenceSummary {
        RidgeInferenceSummary {
            feature_scalers: self
                .feature_scalers
                .into_iter()
                .map(|x| RidgeFeatureScalerSummary {
                    origin: x.origin,
                    magnitude: x.magnitude,
                    mean_delta: x.mean_delta,
                    deviation: x.deviation,
                })
                .collect(),
            coefficients: self.coefficients,
            intercept: self.intercept,
            target_scaler: RidgeTargetScalerSummary {
                origin: self.target_scaler.origin,
                magnitude: self.target_scaler.magnitude,
                deviation: self.target_scaler.deviation,
            },
        }
    }
}

impl Summary {
    fn validate_metadata(&self) -> Result<()> {
        if self.schema_version != SCHEMA || self.model != "ridge" {
            return Err("Unsupported Ridge inference schema or model".into());
        }
        validate_features(&self.features, &self.target, None)?;
        if self
            .features
            .iter()
            .chain(std::iter::once(&self.target))
            .any(|s| s.len() > 256 || s.trim() != s || s.chars().any(char::is_control))
        {
            return Err("Ridge inference names must be bounded nonblank literal names".into());
        }
        if self.features.len() != self.state.feature_scalers.len()
            || self.features.len() != self.state.coefficients.len()
        {
            return Err("Ridge inference state does not match feature width".into());
        }
        Ok(())
    }
}

pub(super) fn export(artifact: &Artifact, output: &Path) -> Result<()> {
    let fitted = artifact.fit()?;
    let regressor = match fitted.model {
        Model::Ridge(model) if fitted.preprocessing.is_none() => model,
        _ => return Err("Ridge inference requires strict numeric Ridge".into()),
    };
    let summary = Summary {
        schema_version: SCHEMA.into(),
        model: "ridge".into(),
        features: artifact.features.clone(),
        target: artifact.target.clone(),
        state: State::from_core(regressor.inference_summary()),
    };
    summary.validate_metadata()?;
    let bytes = serde_json::to_vec(&summary)?;
    if bytes.len() as u64 > LIMIT {
        return Err("Ridge inference artifact exceeds 64 KiB".into());
    }
    publish(output, &bytes)?;
    println!("Wrote Ridge inference summary (no training rows; not a confidentiality guarantee)");
    Ok(())
}

pub(super) fn predict(
    opts: &HashMap<String, String>,
    output: &Path,
    data: &Table,
) -> Result<()> {
    let path = Path::new(required(opts, "--artifact")?);
    if !path.symlink_metadata()?.is_file() {
        return Err("Ridge inference artifact must be a regular file".into());
    }
    let file = File::open(path)?;
    if !file.metadata()?.is_file() {
        return Err("Ridge inference artifact must be a regular file".into());
    }
    let mut bytes = Vec::new();
    file.take(LIMIT + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > LIMIT {
        return Err("Ridge inference artifact exceeds 64 KiB".into());
    }
    if bytes.iter().copied().find(|b| !b.is_ascii_whitespace()) != Some(b'{') {
        return Err("Ridge inference artifact must be a JSON object".into());
    }
    numeric_json::reject_numeric_underflow(&bytes)?;
    let summary: Summary =
        serde_json::from_slice(&bytes).map_err(|_| "Invalid strict Ridge inference JSON")?;
    summary.validate_metadata()?;
    if data.headers.contains(&summary.target) {
        return Err("Ridge inference requires a label-free query without the target column".into());
    }
    let model = RidgeRegressor::from_inference_summary(summary.state.into_core())?;
    let values = model.predict(&data.numeric(&summary.features)?)?;
    publish(output, &predictions_bytes(&values)?)?;
    println!("Wrote {} predictions without refitting", values.len());
    Ok(())
}

// Stage and sync the complete result beside its destination, then link without
// overwriting a concurrent writer. The existing create_file handles old modes.
pub(super) fn publish(path: &Path, bytes: &[u8]) -> Result<()> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let timestamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?;
    let nonce = NEXT.fetch_add(1, Ordering::Relaxed);
    let pending = path.with_file_name(format!(
        ".clotho-ridge-{}-{}-{nonce}.tmp",
        std::process::id(),
        timestamp.as_nanos()
    ));
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&pending)?;
    let cleanup = Cleanup(pending);
    let result = (|| -> Result<()> {
        file.write_all(bytes)?;
        file.sync_all()?;
        Ok(())
    })();
    drop(file);
    result?;
    std::fs::hard_link(&cleanup.0, path)?;
    Ok(())
}
