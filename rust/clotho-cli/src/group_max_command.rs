//! Fit-free native group-max intervals on explicitly declared row rosters.
use super::{create_file, numeric_json::reject_numeric_underflow, required, Result};
use clotho_core::group_max_calibration::{CalibrationRow, RowKey};
use clotho_core::group_max_intervals::{
    calibrate_group_max_exact_intervals, GroupMaxIntervals, QueryCenter,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

const INPUT_SCHEMA: &str = "clotho.group-max-request.v1";
const OUTPUT_SCHEMA: &str = "clotho.group-max-exact-binary64.v1";
const MAX_BYTES: u64 = 40 * 1024 * 1024;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    schema_version: String,
    coverage: (u64, u64),
    calibration_roster: Vec<(String, String)>,
    calibration_rows: Vec<(String, String, f64, f64)>,
    query_roster: Vec<(String, String)>,
    query_centers: Vec<(String, String, f64)>,
}

#[derive(Serialize)]
struct Interval<'a> {
    group: &'a str,
    row: &'a str,
    lower: f64,
    upper: f64,
}

#[derive(Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
enum Report<'a> {
    Finite {
        groups: usize,
        rank: usize,
        radius: f64,
        intervals: Vec<Interval<'a>>,
    },
    InsufficientFinite { groups: usize, rank: usize },
}

#[derive(Serialize)]
struct Output<'a> {
    schema_version: &'static str,
    fit_performed: bool,
    provenance_verified: bool,
    coverage_assumptions_verified: bool,
    #[serde(flatten)]
    report: Report<'a>,
}

fn key<'a>(group: &'a str, row: &'a str) -> RowKey<'a> {
    RowKey { group, row }
}

fn read_manifest(path: &Path) -> Result<Manifest> {
    if !path.metadata()?.is_file() {
        return Err("Group-max manifest must be a regular file".into());
    }
    let file = File::open(path)?;
    if !file.metadata()?.is_file() {
        return Err("Group-max manifest must be a regular file".into());
    }
    let mut bytes = Vec::new();
    file.take(MAX_BYTES + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_BYTES {
        return Err("Group-max manifest exceeds 40 MiB".into());
    }
    if bytes.iter().copied().find(|b| !matches!(b, b' ' | b'\r' | b'\n' | b'\t'))
        != Some(b'{')
    {
        return Err("Group-max manifest must be a JSON object".into());
    }
    reject_numeric_underflow(&bytes)?;
    let manifest: Manifest = serde_json::from_slice(&bytes)
        .map_err(|_| "Invalid strict group-max manifest JSON")?;
    if manifest.schema_version != INPUT_SCHEMA {
        return Err("Unknown group-max request schema".into());
    }
    Ok(manifest)
}

pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| !["--manifest", "--out", "--exact-binary64"].contains(&k.as_str())) {
        return Err("Unknown option for group-max-intervals".into());
    }
    if required(opts, "--exact-binary64")? != "true" {
        return Err("Explicit --exact-binary64 true is required".into());
    }
    let output = Path::new(required(opts, "--out")?);
    if output.symlink_metadata().is_ok() {
        return Err("Output already exists; choose a new path".into());
    }
    let manifest = read_manifest(Path::new(required(opts, "--manifest")?))?;
    let cal_roster: Vec<_> = manifest.calibration_roster.iter().map(|(g, r)| key(g, r)).collect();
    let cal_rows: Vec<_> = manifest.calibration_rows.iter().map(|(g, r, observed, prediction)| {
        CalibrationRow { key: key(g, r), observed: *observed, prediction: *prediction }
    }).collect();
    let query_roster: Vec<_> = manifest.query_roster.iter().map(|(g, r)| key(g, r)).collect();
    let query_centers: Vec<_> = manifest.query_centers.iter().map(|(g, r, center)| {
        QueryCenter { key: key(g, r), center: *center }
    }).collect();
    let (numerator, denominator) = manifest.coverage;
    let result = calibrate_group_max_exact_intervals(
        &cal_roster, &cal_rows, &query_roster, &query_centers, numerator, denominator,
    ).map_err(|error| format!("Group-max interval validation failed: {error:?}"))?;
    let report = match result {
        GroupMaxIntervals::Finite { groups, rank, radius, intervals } => Report::Finite {
            groups, rank, radius,
            intervals: intervals.into_iter().map(|i| Interval {
                group: i.key.group, row: i.key.row, lower: i.lower, upper: i.upper,
            }).collect(),
        },
        GroupMaxIntervals::InsufficientFinite { groups, rank } => {
            Report::InsufficientFinite { groups, rank }
        }
    };
    let bytes = serde_json::to_vec_pretty(&Output {
        schema_version: OUTPUT_SCHEMA,
        fit_performed: false,
        provenance_verified: false,
        coverage_assumptions_verified: false,
        report,
    })?;
    create_file(output, &bytes)
}
