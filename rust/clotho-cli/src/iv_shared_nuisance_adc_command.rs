//! Exhaustive finite codes with one common offset *before* conversion.
//! Numeric reports belong to a qualified finite relation, not a hardware read.
use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::{
    iv_fusion_shared_nuisance::SharedNuisanceRow,
    iv_shared_nuisance_adc::{design_shared_adc, SharedAdcBook},
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::{BTreeSet, HashMap},
    path::Path,
};

const QUERY: &str = "clotho.iv-shared-nuisance-adc-query.v1";
const RESULT: &str = "clotho.iv-shared-nuisance-adc-designed.v1";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Book {
    id: String,
    coefficients: Vec<f64>,
    sensitivity: f64,
    residual_v: [f64; 2],
    codes: Vec<f64>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    caps_v: Vec<f64>,
    end_change_v: f64,
    target: Vec<f64>,
    nuisance_v: [f64; 2],
    qualified_exhaustive_closed_relation: bool,
    books: Vec<Book>,
}
fn design(q: Query) -> Result<Value> {
    if q.schema != QUERY {
        return Err("Expected a shared-nuisance finite ADC design query".into());
    }
    let mut names = BTreeSet::new();
    if q.books
        .iter()
        .any(|b| !valid_id(&b.id) || !names.insert(b.id.as_str()))
    {
        return Err("Shared ADC books require unique valid original row IDs".into());
    }
    let mut ids = Vec::new();
    let books: Vec<_> = q
        .books
        .into_iter()
        .map(|b| {
            ids.push(b.id);
            SharedAdcBook {
                row: SharedNuisanceRow {
                    coefficients: b.coefficients,
                    sensitivity: b.sensitivity,
                    residual: b.residual_v,
                },
                codes: b.codes,
            }
        })
        .collect();
    let p = design_shared_adc(
        &q.caps_v,
        q.end_change_v,
        &q.target,
        q.nuisance_v,
        &books,
        q.qualified_exhaustive_closed_relation,
    )?;
    let coverage: Vec<_> = p
        .coverage
        .into_iter()
        .zip(&ids)
        .map(|(c, id)| {
            json!({"id":id,
        "analog_range_cf":c.analog_range_cf,"gap_witness_cf":c.gap_witness_cf})
        })
        .collect();
    let sections: Vec<_> = p
        .sections
        .into_iter()
        .map(|s| {
            json!({"codes":s.codes,
        "width_cf":s.width_cf,"target_range_cf":s.target_range_cf,"increments_cf":s.increments_cf,
        "nuisance_cf":s.nuisance_cf,"residuals_cf":s.residuals_cf,
        "independent_offsets_target_range_cf":s.independent_offsets_target_range_cf,
        "independent_offsets_width_cf":s.independent_offsets_width_cf})
        })
        .collect();
    Ok(
        json!({"schema":RESULT,"status":p.status,"row_ids":ids,"coverage":coverage,"sections":sections,
        "worst_width_cf":p.worst_width_cf,"worst_codes":p.worst_codes,
        "continuous_shared_width_cf":p.continuous_shared_width_cf,
        "independent_offsets_worst_width_cf":p.independent_offsets_worst_width_cf,
        "scope":"Finite decoded reports y_i = B_i*d + s_i*eta + residual_i. In each world eta is shared before digitization; given the analog state, all independently matching codes in closed bands are allowed, including ties. Null shared range means an impossible tuple, not zero width. The independent-offset comparator uses the very same target, prior, per-row ranges, and codebooks, but separate eta_i. The continuous shared comparator drops only alphabet restrictions. No saturation, timing, dropout, or actual converter qualification is inferred."}),
    )
}

pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("Unknown shared-nuisance ADC option".into());
    }
    let bytes = read_frozen(Path::new(required(opts, "--input")?))?;
    let out = design(serde_json::from_slice(&bytes)?)?;
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&out)?,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_short_seventh_joint_command::tests::Temp;
    fn query() -> Value {
        json!({"schema":QUERY,"caps_v":[0],"end_change_v":0,"target":[1],"nuisance_v":[0,1],
            "qualified_exhaustive_closed_relation":true,"books":[
                {"id":"Y","coefficients":[0],"sensitivity":1,"residual_v":[-0.5,0.5],"codes":[0,1]},
                {"id":"X","coefficients":[0],"sensitivity":-1,"residual_v":[-0.5,0.5],"codes":[-1,0]}]})
    }
    #[test]
    fn tuple_order_ties_ids_witnesses_and_non_overwrite() {
        let t = Temp::new();
        t.write("q", &query());
        let opts = t.opts(&[("--input", "q"), ("--out", "r")]);
        run(&opts).unwrap();
        let v = t.read("r");
        assert_eq!(v["status"], "issued");
        assert_eq!(v["schema"], RESULT);
        assert_eq!(v["row_ids"], json!(["Y", "X"]));
        assert_eq!(v["sections"].as_array().unwrap().len(), 4);
        assert_eq!(v["sections"][0]["codes"], json!([0.0, -1.0]));
        let half = json!([false, ["0", "10"]]);
        assert_eq!(v["sections"][0]["nuisance_cf"], json!([half, half]));
        assert!(v["continuous_shared_width_cf"].is_array());
        assert!(run(&opts).is_err());
        assert_eq!(t.read("r"), v);
    }
    #[test]
    fn declarations_gaps_and_invalid_queries_keep_distinct_outputs() {
        let t = Temp::new();
        let mut v = query();
        v["books"][1]["codes"] = json!([-1]);
        t.write("q", &v);
        let opts = t.opts(&[("--input", "q"), ("--out", "r")]);
        run(&opts).unwrap();
        let result = t.read("r");
        assert_eq!(result["status"], "HOLD_INCOMPLETE_CODEBOOK");
        assert!(result["worst_width_cf"].is_null());
        assert!(result["coverage"][1]["gap_witness_cf"].is_array());
        for bad in [
            ("id", json!("Y")),
            ("codes", json!([0, -0.0])),
            ("raw_offset_v", json!(5)),
        ] {
            let mut v = query();
            v["books"][1][bad.0] = bad.1;
            t.write("q", &v);
            assert!(run(&t.opts(&[("--input", "q"), ("--out", "absent")])).is_err());
            assert!(!t.0.join("absent").exists());
        }
        let mut v = query();
        v["qualified_exhaustive_closed_relation"] = false.into();
        t.write("q", &v);
        run(&t.opts(&[("--input", "q"), ("--out", "h")])).unwrap();
        assert_eq!(t.read("h")["status"], "HOLD_UNQUALIFIED_CODE_RELATION");
        assert_eq!(t.read("h")["sections"], json!([]));
        assert!(t.read("h")["independent_offsets_worst_width_cf"].is_null());
    }
}
