//! Apply a subset of the preregistered common-nuisance operator values.
//! The supplied design and admission flag are external, not a clock audit.
use super::{create_file, iv_fusion_shared_nuisance_command::{Query as Design, QUERY as DESIGN},
            iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id, required, Result};
use clotho_core::iv_fusion_shared_nuisance::SharedNuisanceRow;
use clotho_core::iv_shared_nuisance_section::{condition_shared_nuisance, SharedNuisanceObservation, SharedNuisanceSection};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::{BTreeMap, BTreeSet, HashMap}, path::Path};

const SECTION:&str="clotho.iv-shared-nuisance-section-query.v1";
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Observed { id:String, value_v:f64 }
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    schema:String,
    design:Design,
    delivered_reports_qualified:bool,
    reports:Vec<Observed>,
}

fn section(q:Request)->Result<Value> {
    let d=q.design;
    let n=d.caps_v.len(); let mut ids=BTreeSet::new();
    if q.schema!=SECTION || d.schema!=DESIGN || n==0 || d.target.len()!=n || !d.end_change_v.is_finite()
        || d.caps_v.iter().any(|x|!x.is_finite()||*x<0.) || d.target.iter().any(|x|!x.is_finite())
        || d.nuisance_v.iter().any(|x|!x.is_finite()) || d.nuisance_v[0]>d.nuisance_v[1]
        || d.rows.iter().any(|r|!valid_id(&r.id)||!ids.insert(&r.id)
            ||r.coefficients.len()!=n||r.coefficients.iter().any(|x|!x.is_finite())||!r.sensitivity.is_finite()
            || r.residual_v.iter().any(|x|!x.is_finite()) || r.residual_v[0]>r.residual_v[1]) {
        return Err("Invalid registered shared-nuisance design in realized section".into());
    }
    let mut by_id=BTreeMap::new();
    for r in q.reports {
        if !ids.contains(&r.id) || !r.value_v.is_finite() || by_id.insert(r.id,r.value_v).is_some() {
            return Err("Unknown, duplicate or nonfinite measured reference".into());
        }
    }
    let bank_exceeds_design_limit = d.rows.len() > 16;
    let mut use_ids=Vec::new();
    let mut observations=Vec::new();
    for r in d.rows {
        if let Some(&report)=by_id.get(&r.id) {
            use_ids.push(r.id);
            observations.push(SharedNuisanceObservation {
                row:SharedNuisanceRow{coefficients:r.coefficients,sensitivity:r.sensitivity,residual:r.residual_v}, report,
            });
        }
    }
    let s=if bank_exceeds_design_limit {
        SharedNuisanceSection {status:"HOLD_EXACT_WORK_LIMIT",witness:None}
    } else {
        condition_shared_nuisance(&d.caps_v,d.end_change_v,&d.target,d.nuisance_v,&observations,
                                  d.assumptions_qualified && q.delivered_reports_qualified)?
    };
    let w=s.witness.as_ref();
    if w.is_none() {use_ids.clear();}
    Ok(json!({"schema":"clotho.iv-shared-nuisance-section.v1","status":s.status,"used_ids":use_ids,
        "target_range_cf":w.map(|p|&p.target_values),"increments_cf":w.map(|p|&p.increments),
        "nuisance_cf":w.map(|p|&p.nuisance),"residuals_cf":w.map(|p|&p.residuals),
        "scope":"Exact conditional target for the supplied subset, not its worst pre-observation width or a timing attestation. Each endpoint uses one simultaneous nuisance and original registered residual bands. Missing rows provide no measurement; used_ids follow registration order, not arrival order."}))
}

pub(super) fn run(opts:&HashMap<String,String>)->Result<()> {
    if opts.keys().any(|k|k!="--input"&&k!="--out"){return Err("Unknown shared-nuisance section option".into());}
    let raw=read_frozen(Path::new(required(opts,"--input")?))?;
    let result=section(serde_json::from_slice(&raw)?)?;
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec(&result)?)
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_short_seventh_joint_command::tests::Temp;
    fn query(y:f64)->Value {
        json!({"schema":SECTION,"design":{"schema":DESIGN,"caps_v":[1,1],"end_change_v":0,"target":[1,0],
            "nuisance_v":[-1,1],"assumptions_qualified":true,"rows":[
              {"id":"A","coefficients":[1,0],"sensitivity":1,"residual_v":[-0.0625,0.0625]},
              {"id":"B","coefficients":[-1,0],"sensitivity":1,"residual_v":[-0.0625,0.0625]}]},
            "delivered_reports_qualified":true,"reports":[{"id":"B","value_v":y},{"id":"A","value_v":y}]})
    }
    #[test]
    fn valid_common_mode_boundary_but_larger_equal_report_pair_rejected() {
        let t=Temp::new();t.write("q",&query(1.0625));
        run(&t.opts(&[("--input","q"),("--out","s")])).unwrap();
        let s=t.read("s");assert_eq!(s["status"],"EXACT_SECTION");
        assert_eq!(s["used_ids"],json!(["A","B"]));
        assert_eq!(s["target_range_cf"],json!([[false,["0"]],[false,["0"]]]));
        assert_eq!(s["nuisance_cf"],json!([[false,["1"]],[false,["1"]]]));
        assert_eq!(s["increments_cf"][0].as_array().unwrap().len(),2);
        assert_eq!(s["residuals_cf"][0].as_array().unwrap().len(),2);
        t.write("q",&query(1.125));run(&t.opts(&[("--input","q"),("--out","no")])).unwrap();
        let no=t.read("no");assert_eq!(no["status"],"INFEASIBLE_COMMON_REPORTS");assert!(no["nuisance_cf"].is_null());
    }
    #[test]
    fn even_undelivered_malformed_rows_are_rejected_and_unqualified_has_no_numbers() {
        let t=Temp::new();
        let mut q=query(0.);q["reports"]=json!([]);
        q["design"]["rows"][1]["coefficients"]=json!([0.,1.,0.]);
        t.write("bad",&q);
        assert!(run(&t.opts(&[("--input","bad"),("--out","missing")])).is_err());
        assert!(!t.0.join("missing").exists());
        let mut q=query(0.);q["delivered_reports_qualified"]=false.into();t.write("q",&q);
        run(&t.opts(&[("--input","q"),("--out","hold")])).unwrap();
        let h=t.read("hold");assert_eq!(h["used_ids"],json!([]));assert!(h["target_range_cf"].is_null());
        for bad in [json!([{"id":"C","value_v":0}]),json!([{"id":"A","value_v":1},{"id":"A","value_v":1}])] {
            let mut q=query(0.);q["reports"]=bad;t.write("bad",&q);
            assert!(run(&t.opts(&[("--input","bad"),("--out","missing")])).is_err());
        }
    }
}
