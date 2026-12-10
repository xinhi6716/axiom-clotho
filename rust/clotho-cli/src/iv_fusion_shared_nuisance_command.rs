//! Pre-observation shared-reference design; publish only to a new file.
use super::{create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id, required, Result};
use clotho_core::iv_fusion_shared_nuisance::{fuse_shared_nuisance, SharedNuisanceRow};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::{BTreeSet, HashMap}, path::Path};

pub(super) const QUERY: &str = "clotho.iv-shared-nuisance-fusion-query.v1";
const DESIGNED: &str = "clotho.iv-shared-nuisance-fusion-designed.v1";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Row {
    pub(super) id: String,
    pub(super) coefficients: Vec<f64>,
    pub(super) sensitivity: f64,
    pub(super) residual_v: [f64;2],
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Query {
    pub(super) schema: String,
    pub(super) caps_v: Vec<f64>,
    pub(super) end_change_v: f64,
    pub(super) target: Vec<f64>,
    pub(super) nuisance_v: [f64;2],
    pub(super) rows: Vec<Row>,
    pub(super) assumptions_qualified: bool,
}

fn design(q: Query) -> Result<Value> {
    if q.schema != QUERY {return Err("Expected shared-nuisance fusion design schema".into());}
    let mut seen = BTreeSet::new();
    if q.rows.iter().any(|r| !valid_id(&r.id) || !seen.insert(r.id.as_str())) {
        return Err("Expected distinct registered finite report identifiers".into());
    }
    let ids:Vec<_> = q.rows.iter().map(|r|r.id.clone()).collect();
    let rows:Vec<_> = q.rows.into_iter().map(|r|SharedNuisanceRow{
        coefficients:r.coefficients, sensitivity:r.sensitivity, residual:r.residual_v,
    }).collect();
    let result = fuse_shared_nuisance(&q.caps_v,q.end_change_v,&q.target,q.nuisance_v,&rows,q.assumptions_qualified)?;
    let w = result.witness.as_ref();
    Ok(json!({
        "schema":DESIGNED,"status":result.status,"row_ids":ids,
        "worst_width_cf":w.map(|v|&v.width),"target_values_cf":w.map(|v|&v.target_values),
        "increments_cf":w.map(|v|&v.increments),"nuisance_cf":w.map(|v|&v.nuisance),
        "common_reports_cf":w.map(|v|&v.common_reports),"residuals_cf":w.map(|v|&v.residuals),
        "scope":"Design over hypothetical common finite reports, not observed reads or coverage. One bounded scalar nuisance per path is shared by every row with the declared signed loadings; independent residuals are additional. Target is linear in pinned path increments only. Witness order: lower then upper target; report columns follow row_ids."
    }))
}

pub(super) fn run(opts: &HashMap<String,String>) -> Result<()> {
    if opts.keys().any(|k| k!="--input" && k!="--out") {
        return Err("Unknown shared-nuisance fusion option".into());
    }
    let bytes=read_frozen(Path::new(required(opts,"--input")?))?;
    let result=design(serde_json::from_slice(&bytes)?)?;
    create_file(Path::new(required(opts,"--out")?), &serde_json::to_vec(&result)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_short_seventh_joint_command::tests::Temp;

    fn q() -> Value {
        json!({"schema":QUERY,"caps_v":[1,1],"end_change_v":0,"target":[1,0],"nuisance_v":[3,5],
            "rows":[{"id":"a","coefficients":[1,0],"sensitivity":1,"residual_v":[2,2]},
                    {"id":"b","coefficients":[-1,0],"sensitivity":1,"residual_v":[-1,-1]}],
            "assumptions_qualified":true})
    }

    #[test]
    fn actual_wire_uses_one_offset_per_world_and_never_overwrites() {
        let t=Temp::new(); t.write("in",&q());
        let args=t.opts(&[("--input","in"),("--out","out")]);
        run(&args).unwrap();
        let out=t.read("out");
        assert_eq!(out["schema"],DESIGNED); assert_eq!(out["status"],"issued");
        assert_eq!(out["worst_width_cf"],json!([false,["0"]]));
        assert_eq!(out["row_ids"],json!(["a","b"]));
        assert_eq!(out["target_values_cf"][0],out["target_values_cf"][1]);
        assert_eq!(out["nuisance_cf"][0],out["nuisance_cf"][1]);
        assert_eq!(out["residuals_cf"],json!([[[false,["10"]],[true,["1"]]],[[false,["10"]],[true,["1"]]]]));
        assert!(run(&args).is_err()); assert_eq!(out,t.read("out"));
    }
    #[test]
    fn hold_has_no_hypothetical_observations_and_unregistered_inputs_leave_no_file() {
        let t=Temp::new(); let mut v=q(); v["assumptions_qualified"]=false.into();t.write("in",&v);
        run(&t.opts(&[("--input","in"),("--out","hold")])).unwrap();
        let h=t.read("hold");assert_eq!(h["status"],"hold_unqualified_shared_nuisance");
        for key in ["worst_width_cf","increments_cf","common_reports_cf","nuisance_cf","residuals_cf","target_values_cf"] {
            assert!(h[key].is_null());
        }
        let mut cases=Vec::new();
        let mut c=q(); c["rows"][1]["id"]="a".into();cases.push(c);
        let mut c=q(); c["rows"][0]["observed_report_v"]=0.into();cases.push(c);
        let mut c=q(); c["target_offset_v"]=0.into();cases.push(c);
        let mut c=q(); c["nuisance_v"]=json!([-1,1,1]);cases.push(c);
        let mut c=q(); c["rows"][0]["sensitivity"]=json!(false);cases.push(c);
        for c in cases {
            t.write("malformed",&c);
            assert!(run(&t.opts(&[("--input","malformed"),("--out","absent")])).is_err());
            assert!(!t.0.join("absent").exists());
        }
    }
}
