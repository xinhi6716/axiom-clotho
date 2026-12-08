//! Compare anchor-only signed geometry hypotheses. No responses or device
//! records are accepted in the query; unknown information fails closed.
use super::{create_file, repeat_endpoint_command::read_json, required, Result};
use clotho_core::iv_geometry_families::{compare_geometry_families, FamilyAnchorKnot};
use serde::Deserialize;
use serde_json::json;
use std::{collections::HashMap, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Knot { branch: String, voltage_v: f64, low_a: f64, high_a: f64 }

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    schema: String,
    low_diameter_um: f64,
    high_diameter_um: f64,
    query_diameter_um: f64,
    knots: Vec<Knot>,
}

pub(super) fn run(opts: &HashMap<String,String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("Unknown option for geometry-family comparison".into());
    }
    let input: Request = read_json(Path::new(required(opts,"--input")?))?;
    let output = Path::new(required(opts,"--out")?);
    if input.schema != "clotho.iv-geometry-families-request.v1" {
        return Err("Unsupported geometry-family request schema".into());
    }
    let knots:Vec<_> = input.knots.into_iter().map(|k| FamilyAnchorKnot {
        branch:k.branch, voltage_v:k.voltage_v, low_a:k.low_a, high_a:k.high_a,
    }).collect();
    let predictions = compare_geometry_families(
        input.low_diameter_um, input.high_diameter_um, input.query_diameter_um, &knots,
    )?;
    let rows:Vec<_> = knots.iter().zip(predictions).map(|(k,r)| json!({
        "branch":k.branch, "voltage_v":k.voltage_v, "p1_a":r.p1_a, "power_a":r.power_a,
        "affine_a":r.affine_a, "periarea_a":r.periarea_a,
    })).collect();
    let result = json!({
        "schema":"clotho.iv-geometry-families-report.v1",
        "low_diameter_um":input.low_diameter_um, "high_diameter_um":input.high_diameter_um,
        "query_diameter_um":input.query_diameter_um, "knots":rows,
        "scope":"Conditional point predictions from two aggregate training anchors; null means the arm is inapplicable. No model selection or probabilistic coverage.",
    });
    create_file(output,&serde_json::to_vec_pretty(&result)?)
}
