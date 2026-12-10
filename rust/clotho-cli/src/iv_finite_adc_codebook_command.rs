//! Design over complete finite decoded-value alphabets, not an ADC bit count.
//! The result is a table of genuine joint-code sections, not a live read.
use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::{
    iv_finite_adc_codebook::{design_adc_codebooks, AdcCodebook},
    iv_finite_reference_fusion::FiniteReferenceRow,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::{BTreeSet, HashMap},
    path::Path,
};

const QUERY: &str = "clotho.iv-finite-adc-codebook-query.v1";
const RESULT: &str = "clotho.iv-finite-adc-codebook-designed.v1";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Book {
    id: String,
    coefficients: Vec<f64>,
    raw_offset_v: f64,
    error_v: [f64; 2],
    codes: Vec<f64>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    caps_v: Vec<f64>,
    end_change_v: f64,
    target: Vec<f64>,
    target_offset_v: f64,
    qualified_exhaustive_closed_relation: bool,
    books: Vec<Book>,
}
fn design(q: Query) -> Result<Value> {
    if q.schema != QUERY {
        return Err("Expected finite ADC codebook design schema".into());
    }
    let mut ids = BTreeSet::new();
    if q.books
        .iter()
        .any(|b| !valid_id(&b.id) || !ids.insert(b.id.as_str()))
    {
        return Err("ADC books require unique valid original row IDs".into());
    }
    let mut row_ids = Vec::new();
    let books = q
        .books
        .into_iter()
        .map(|b| {
            row_ids.push(b.id);
            AdcCodebook {
                row: FiniteReferenceRow {
                    coefficients: b.coefficients,
                    raw_offset: b.raw_offset_v,
                    error: b.error_v,
                },
                codes: b.codes,
            }
        })
        .collect::<Vec<_>>();
    let p = design_adc_codebooks(
        &q.caps_v,
        q.end_change_v,
        &q.target,
        q.target_offset_v,
        &books,
        q.qualified_exhaustive_closed_relation,
    )?;
    let coverage=p.coverage.into_iter().zip(&row_ids).map(|(c,id)|
        json!({"id":id,"analog_range_cf":c.analog_range_cf,"gap_witness_cf":c.gap_witness_cf})).collect::<Vec<_>>();
    let sections = p
        .sections
        .into_iter()
        .map(|s| {
            json!({"codes":s.codes,"target_range_cf":s.target_range_cf,
        "width_cf":s.width_cf,"increments_cf":s.increments_cf,"errors_cf":s.errors_cf})
        })
        .collect::<Vec<_>>();
    Ok(
        json!({"schema":RESULT,"status":p.status,"row_ids":row_ids,"coverage":coverage,
        "continuous_worst_width_cf":p.continuous_worst_width_cf,"worst_width_cf":p.worst_width_cf,
        "worst_codes":p.worst_codes,"sections":sections,
        "scope":"Exhaustive pre-observation finite code design with arbitrary choices at inclusive overlapping bins. Each numeric code preimage is [code-error_hi,code-error_lo]. Returned tuples follow row_ids, including impossible tuples with null range. Not a hardware characterization, observed read, or unique tie/saturation rule."}),
    )
}

pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("Unknown finite ADC codebook option".into());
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
    fn q() -> Value {
        json!({"schema":QUERY,"caps_v":[0.5,0.5],"end_change_v":0,"target":[1,0],"target_offset_v":0.5,
            "qualified_exhaustive_closed_relation":true,"books":[
                {"id":"A","coefficients":[1,0],"raw_offset_v":0.5,"error_v":[-0.5,0.5],"codes":[1,0]},
                {"id":"B","coefficients":[1,0],"raw_offset_v":0.5,"error_v":[-0.375,0.375],"codes":[0.5,1.25,-0.25]}]})
    }
    #[test]
    fn all_joint_codes_include_impossible_rows_and_attaining_paths() {
        let t = Temp::new();
        t.write("query", &q());
        let opts = t.opts(&[("--input", "query"), ("--out", "new")]);
        run(&opts).unwrap();
        let out = t.read("new");
        assert_eq!(out["schema"], RESULT);
        assert_eq!(out["status"], "issued");
        assert_eq!(out["row_ids"], json!(["A", "B"]));
        let rows = out["sections"].as_array().unwrap();
        assert_eq!(rows.len(), 6);
        assert_eq!(rows[0]["codes"], json!([0., -0.25]));
        assert_eq!(
            rows.iter()
                .filter(|r| r["target_range_cf"].is_array())
                .count(),
            4
        );
        // 3/8=[0;2,1,2]; continued fraction digits themselves are base two.
        assert_eq!(
            out["worst_width_cf"],
            json!([false, ["0", "10", "1", "10"]])
        );
        assert_eq!(out["worst_codes"], json!([[0., 0.5], [1., 0.5]]));
        assert!(!rows[0]["increments_cf"].is_null());
        assert!(run(&opts).is_err());
        assert_eq!(out, t.read("new"));
    }
    #[test]
    fn unknown_fields_malformed_code_and_duplicate_id_are_not_silent_holds() {
        let t = Temp::new();
        let mut cases = Vec::new();
        let mut v = q();
        v["observed_target_v"] = json!(1.);
        cases.push(v);
        let mut v = q();
        v["books"][0]["codes"] = json!([1, "0"]);
        cases.push(v);
        let mut v = q();
        v["books"][1]["id"] = "A".into();
        cases.push(v);
        let mut v = q();
        v["books"][0]["codes"] = json!([0., -0.]);
        cases.push(v);
        for v in cases {
            t.write("query", &v);
            assert!(run(&t.opts(&[("--input", "query"), ("--out", "none")])).is_err());
            assert!(!t.0.join("none").exists());
        }
    }
    #[test]
    fn partial_coverage_has_gap_certificate_but_no_published_diameter() {
        let mut v = q();
        v["books"][0]["codes"] = json!([0.]);
        let t = Temp::new();
        t.write("query", &v);
        run(&t.opts(&[("--input", "query"), ("--out", "r")])).unwrap();
        let out = t.read("r");
        assert_eq!(out["status"], "HOLD_INCOMPLETE_CODEBOOK");
        assert!(out["coverage"][0]["gap_witness_cf"].is_array());
        assert_eq!(out["sections"], json!([]));
        assert!(out["worst_width_cf"].is_null());
        assert!(out["continuous_worst_width_cf"].is_null());
        v["qualified_exhaustive_closed_relation"] = false.into();
        t.write("unqualified", &v);
        run(&t.opts(&[("--input", "unqualified"), ("--out", "hold")])).unwrap();
        assert_eq!(t.read("hold")["status"], "HOLD_UNQUALIFIED_CODE_RELATION");
    }
}
