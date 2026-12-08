//! Compare anchor-only signed geometry hypotheses. No responses or device
//! records are accepted in the query; unknown information fails closed.
use super::{create_file, repeat_endpoint_command::read_json, required, Result};
use clotho_core::{
    iv_geometry_endpoint_audit::GeometryEndpoint,
    iv_geometry_families::{compare_geometry_families, FamilyAnchorKnot},
    iv_geometry_family_decision::{compare_family_crossings, FamilyDecision, GeometryFamilyArm},
};
use serde::Deserialize;
use serde_json::{json, Value};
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
    crossing: Option<Crossing>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Crossing { threshold_a: f64, arms: Vec<String> }

fn endpoint(e:GeometryEndpoint)->Value {
    match e {
        GeometryEndpoint::Hit(i)=>json!({"kind":"hit","ordinal":i}),
        GeometryEndpoint::NoHit=>json!({"kind":"no_hit"}),
        GeometryEndpoint::Hold=>json!({"kind":"hold"}),
    }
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
    let crossing = input.crossing.map(|c| -> Result<Value> {
        let arms = c.arms.iter().map(|x| match x.as_str() {
            "p1"=>Ok(GeometryFamilyArm::Perimeter), "power"=>Ok(GeometryFamilyArm::Power),
            "affine"=>Ok(GeometryFamilyArm::LogAffine), "periarea"=>Ok(GeometryFamilyArm::PerimeterArea),
            _=>Err("Unknown geometry-family crossing arm"),
        }).collect::<std::result::Result<Vec<_>,_>>()?;
        let branches:Vec<_> = knots.iter().map(|k|k.branch.clone()).collect();
        let out = compare_family_crossings(&branches,&predictions,&arms,c.threshold_a)?;
        Ok(json!({"threshold_a":c.threshold_a,"scope":"First signed sampled crossing only.",
            "branches":out.into_iter().map(|r| {
                let status = match r.decision {
                    FamilyDecision::Agreement(e)=>json!({"kind":"agreement","endpoint":endpoint(e)}),
                    FamilyDecision::Disagreement=>json!({"kind":"disagreement"}),
                    FamilyDecision::Unresolved=>json!({"kind":"unresolved"}),
                };
                let arms:Vec<_> = r.arms.into_iter().map(|(a,e)|json!({"arm":a.name(),"endpoint":endpoint(e)})).collect();
                json!({"branch":r.branch,"arms":arms,"result":status})
            }).collect::<Vec<_>>()
        }))
    }).transpose()?;
    let rows:Vec<_> = knots.iter().zip(predictions).map(|(k,r)| json!({
        "branch":k.branch, "voltage_v":k.voltage_v, "p1_a":r.p1_a, "power_a":r.power_a,
        "affine_a":r.affine_a, "periarea_a":r.periarea_a,
    })).collect();
    let mut result = json!({
        "schema":"clotho.iv-geometry-families-report.v1",
        "low_diameter_um":input.low_diameter_um, "high_diameter_um":input.high_diameter_um,
        "query_diameter_um":input.query_diameter_um, "knots":rows,
        "scope":"Conditional point predictions from two aggregate training anchors; null means the arm is inapplicable. No model selection or probabilistic coverage.",
    });
    if let Some(c)=crossing { result["crossing"]=c; }
    create_file(output,&serde_json::to_vec_pretty(&result)?)
}
