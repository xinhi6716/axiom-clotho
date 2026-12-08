//! Native, detached fit and inference for a completed previous sweep endpoint.
use super::{create_file, numeric_json::reject_numeric_underflow, required, Result};
use clotho_core::repeat_persistence::persistence_pmf;
use clotho_core::repeat_transition::{fit_transition, RepeatTransition};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::{collections::HashMap, fs::File, io::Read, path::Path};

const SCHEMA: &str = "clotho-repeat-history-pmf-v1";
const MAX_BYTES: u64 = 16 * 1024 * 1024;
const MAX_TRAIN: usize = 100_000;
const MAX_QUERY: usize = 4_096;

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Model {
    schema: String,
    transition: TransitionWire,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct TransitionWire {
    schema: String,
    boundary: String,
    n_bins: usize,
    marginal: Vec<f64>,
    by_previous_bin: Vec<Vec<f64>>,
}

impl From<RepeatTransition> for TransitionWire {
    fn from(m: RepeatTransition) -> Self {
        let RepeatTransition { schema, boundary, n_bins, marginal, by_previous_bin } = m;
        Self { schema, boundary, n_bins, marginal, by_previous_bin }
    }
}

impl From<TransitionWire> for RepeatTransition {
    fn from(w: TransitionWire) -> Self {
        let TransitionWire { schema, boundary, n_bins, marginal, by_previous_bin } = w;
        Self { schema, boundary, n_bins, marginal, by_previous_bin }
    }
}

#[derive(Serialize)]
struct Arms<'a> {
    unconditional: &'a [f64],
    persistence: Vec<f64>,
    spread_persistence: Vec<f64>,
    transition: Vec<f64>,
}

pub(super) fn read_json<T: DeserializeOwned>(path: &Path) -> Result<T> {
    if !path.metadata()?.is_file() {
        return Err("Repeat endpoint input must be a regular file".into());
    }
    let f = File::open(path)?;
    if !f.metadata()?.is_file() {
        return Err("Repeat endpoint input must be a regular file".into());
    }
    let mut bytes = Vec::new();
    f.take(MAX_BYTES + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_BYTES {
        return Err("Repeat endpoint input exceeds 16 MiB".into());
    }
    reject_numeric_underflow(&bytes)?;
    Ok(serde_json::from_slice(&bytes)?)
}

pub(super) fn run(opts: &HashMap<String, String>, train: bool) -> Result<()> {
    let allowed: &[&str] = if train {
        &["--train", "--bins", "--out"]
    } else {
        &["--artifact", "--query", "--out"]
    };
    if opts.keys().any(|k| !allowed.contains(&k.as_str())) {
        return Err("Unknown repeat endpoint option".into());
    }
    let out = Path::new(required(opts, "--out")?);
    let data = if train {
        let rows: Vec<(Option<usize>, usize)> = read_json(Path::new(required(opts, "--train")?))?;
        if rows.len() > MAX_TRAIN {
            return Err("Repeat endpoint training roster exceeds 100000 rows".into());
        }
        let n = opts.get("--bins").map_or(Ok(22), |s| s.parse::<usize>())?;
        let transition = fit_transition(&rows, n, 5.0, 2.0)?;
        transition.validate()?;
        serde_json::to_vec(&Model { schema: SCHEMA.into(), transition: transition.into() })?
    } else {
        let input: Model = read_json(Path::new(required(opts, "--artifact")?))?;
        if input.schema != SCHEMA {
            return Err("Unrecognized repeat endpoint artifact schema".into());
        }
        let transition: RepeatTransition = input.transition.into();
        transition.validate()?;
        let q: Vec<Option<usize>> = read_json(Path::new(required(opts, "--query")?))?;
        if q.is_empty() || q.len() > MAX_QUERY {
            return Err("Repeat endpoint query requires between 1 and 4096 rows".into());
        }
        let marginal = transition.predict(None)?;
        let mut forecasts = Vec::with_capacity(q.len());
        for prior in q {
            forecasts.push(Arms {
                unconditional: &marginal,
                persistence: persistence_pmf(prior, &marginal, &[1.0], 1, 0.0)?,
                spread_persistence: persistence_pmf(prior, &marginal, &[0.5, 0.5], 1, 0.0)?,
                transition: transition.predict(prior)?,
            });
        }
        serde_json::to_vec(&forecasts)?
    };
    create_file(out, &data)
}
