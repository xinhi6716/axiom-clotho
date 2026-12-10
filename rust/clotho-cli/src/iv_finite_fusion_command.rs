//! Strict wire for planning discrete calibration fusion and applying acquired reports.
use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::{
    iv_finite_reference_fusion::{fuse_finite_references, FiniteReferenceRow},
    iv_finite_reference_section::{condition_finite_references, ObservedReference},
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::{BTreeSet, HashMap},
    path::Path,
};

pub(super) const DESIGN: &str = "clotho.iv-finite-reference-fusion-query.v1";
const SECTION: &str = "clotho.iv-finite-reference-section-query.v1";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Row {
    pub(super) id: String,
    pub(super) coefficients: Vec<f64>,
    raw_offset_v: f64,
    error_v: [f64; 2],
}
impl Row {
    pub(super) fn core(&self) -> FiniteReferenceRow {
        FiniteReferenceRow {
            coefficients: self.coefficients.clone(),
            raw_offset: self.raw_offset_v,
            error: self.error_v,
        }
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Design {
    schema: String,
    pub(super) caps_v: Vec<f64>,
    pub(super) end_change_v: f64,
    pub(super) target: Vec<f64>,
    pub(super) target_offset_v: f64,
    pub(super) rows: Vec<Row>,
    pub(super) assumptions_qualified: bool,
}
impl Design {
    pub(super) fn validate(&self) -> Result<()> {
        let mut ids = BTreeSet::new();
        if self.schema != DESIGN
            || self
                .rows
                .iter()
                .any(|r| !valid_id(&r.id) || !ids.insert(&r.id))
        {
            return Err("Expected a finite fusion query with distinct valid operator IDs".into());
        }
        // Check the full bank even when no option ever arrives or the claim is unqualified.
        let n = self.caps_v.len();
        if n == 0
            || n > 16
            || self.rows.len() > 16
            || self.target.len() != n
            || self.caps_v.iter().any(|x| !x.is_finite() || *x < 0.)
            || !self.end_change_v.is_finite()
            || !self.target_offset_v.is_finite()
            || self.target.iter().any(|x| !x.is_finite())
            || self.rows.iter().any(|r| {
                r.coefficients.len() != n
                    || r.coefficients.iter().any(|x| !x.is_finite())
                    || !r.raw_offset_v.is_finite()
                    || r.error_v.iter().any(|x| !x.is_finite())
                    || r.error_v[0] > r.error_v[1]
            })
        {
            return Err("Malformed finite fusion coefficients, caps, endpoints or errors".into());
        }
        Ok(())
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    id: String,
    value_v: f64,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Section {
    schema: String,
    design: Design,
    delivered_reports_qualified: bool,
    reports: Vec<Observation>,
}
fn section(q: &Section) -> Result<Value> {
    q.design.validate()?;
    if q.schema != SECTION || q.reports.len() > q.design.rows.len() {
        return Err(
            "Expected a finite reference section query with a registered report subset".into(),
        );
    }
    let mut known = BTreeSet::new();
    for r in &q.reports {
        if !r.value_v.is_finite()
            || !q.design.rows.iter().any(|row| row.id == r.id)
            || !known.insert(&r.id)
        {
            return Err("Duplicate, foreign, or malformed report".into());
        }
    }
    // Canonical order by registered operator, rather than observed packet order.
    let observations: Vec<_> = q
        .design
        .rows
        .iter()
        .filter_map(|row| {
            q.reports
                .iter()
                .find(|r| r.id == row.id)
                .map(|r| ObservedReference {
                    row: row.core(),
                    report: r.value_v,
                })
        })
        .collect();
    let d = &q.design;
    let s = condition_finite_references(
        &d.caps_v,
        d.end_change_v,
        &d.target,
        d.target_offset_v,
        &observations,
        d.assumptions_qualified && q.delivered_reports_qualified,
    )?;
    Ok(
        json!({"schema":"clotho.iv-finite-reference-section.v1","status":s.status,
        "used_ids":if s.incumbent.is_some() {d.rows.iter().filter(|row| known.contains(&row.id)).map(|r| &r.id).collect::<Vec<_>>()} else {vec![]},
        "target_range_cf":s.incumbent.as_ref().map(|w| &w.target_values),
        "increments_cf":s.incumbent.as_ref().map(|w| &w.increments),
        "errors_cf":s.incumbent.as_ref().map(|w| &w.errors),
        "scope":"One fixed set of reported values, not worst-case design or a timing attestation. Independent hard errors and qualified delivered IDs. Missing rows impose no value or constraint."}),
    )
}
pub(super) fn run(cmd: &str, opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("Unknown finite fusion option".into());
    }
    let bytes = read_frozen(Path::new(required(opts, "--input")?))?;
    let out = if cmd == "condition-iv-finite-reference-fusion" {
        section(&serde_json::from_slice(&bytes)?)?
    } else {
        let q: Design = serde_json::from_slice(&bytes)?;
        q.validate()?;
        let rows = q.rows.iter().map(Row::core).collect::<Vec<_>>();
        let r = fuse_finite_references(
            &q.caps_v,
            q.end_change_v,
            &q.target,
            q.target_offset_v,
            &rows,
            q.assumptions_qualified,
        )?;
        json!({"schema":"clotho.iv-finite-reference-fusion-designed.v1","status":r.status(),
            "worst_width_cf":r.worst_width_cf(),"target_values_cf":r.target_values_cf(),"increments_cf":r.increments_cf(),
            "common_reports_cf":r.common_reports_cf(),"errors_cf":r.errors_cf(),
            "scope":"Sharp maximum conditional width over feasible common reports in this finite sampled operator model. Independent hard errors, not a continuous average or a realized interval."})
    };
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&out)?,
    )
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::iv_short_seventh_joint_command::tests::Temp;
    pub(crate) fn design() -> Value {
        json!({"schema":DESIGN,"caps_v":[1.,2.,1.,6.],"end_change_v":0.,"target":[1.,1.,1.,0.],"target_offset_v":0.,
               "rows":[{"id":"A","coefficients":[1.,0.,0.,0.],"raw_offset_v":0.,"error_v":[0.,0.]},
                       {"id":"B","coefficients":[1.,0.5,0.,0.],"raw_offset_v":0.,"error_v":[0.,0.]}],
               "assumptions_qualified":true})
    }
    #[test]
    fn joint_roster_and_realized_section_are_different_claims() {
        let t = Temp::new();
        t.write("q", &design());
        run(
            "design-iv-finite-reference-fusion",
            &t.opts(&[("--input", "q"), ("--out", "r")]),
        )
        .unwrap();
        assert_eq!(t.read("r")["worst_width_cf"], json!([false, ["10"]]));
        t.write(
            "q",
            &json!({"schema":SECTION,"design":design(),"delivered_reports_qualified":true,
            "reports":[{"id":"B","value_v":1.},{"id":"A","value_v":1.}]}),
        );
        run(
            "condition-iv-finite-reference-fusion",
            &t.opts(&[("--input", "q"), ("--out", "s")]),
        )
        .unwrap();
        let s = t.read("s");
        assert_eq!(s["used_ids"], json!(["A", "B"]));
        assert_eq!(
            s["target_range_cf"],
            json!([[false, ["0"]], [false, ["10"]]])
        );
    }
    #[test]
    fn foreign_or_repeated_report_rejected_and_unqualified_has_no_projection() {
        let t = Temp::new();
        for reports in [
            json!([{"id":"ZZ","value_v":0.}]),
            json!([{"id":"A","value_v":0.},{"id":"A","value_v":0.}]),
        ] {
            t.write("q",&json!({"schema":SECTION,"design":design(),"delivered_reports_qualified":true,"reports":reports}));
            assert!(run(
                "condition-iv-finite-reference-fusion",
                &t.opts(&[("--input", "q"), ("--out", "must_not_exist")])
            )
            .is_err());
        }
        t.write(
            "q",
            &json!({"schema":SECTION,"design":design(),"delivered_reports_qualified":false,
            "reports":[{"id":"A","value_v":99.}]}),
        );
        run(
            "condition-iv-finite-reference-fusion",
            &t.opts(&[("--input", "q"), ("--out", "s")]),
        )
        .unwrap();
        assert!(t.read("s")["target_range_cf"].is_null());
        assert_eq!(t.read("s")["used_ids"], json!([]));
    }
}
