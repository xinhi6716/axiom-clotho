//! Retrospective compatibility on the supplied signed waveform knots.
use super::{create_file, repeat_endpoint_command::read_json, required, Result};
use clotho_core::{
    iv_shared_scale_ratio::ScaleRatio,
    iv_waveform_gain_join::{
        join_waveform_gain, GainBound, GainBoundSource, GainConflict, GainIntersection,
        GainKnot, WaveformGainRow, WaveformGainStatus,
    },
    iv_waveform_gain_knot::knot_gain_constraint,
    iv_waveform_gain_score::{
        summarize_waveform_branch_support, summarize_waveform_gain, WaveformGainBranchSupport,
        WaveformGainScoreCase,
    },
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::{BTreeMap, HashMap}, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    schema_version: u32,
    cases: Vec<Case>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    case_id: String,
    group_id: String,
    prior_lower: f64,
    prior_upper: f64,
    rows: Vec<Row>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Row {
    branch: String,
    ordinal: u64,
    anchor_a: f64,
    // A missing observation is never filled or counted as a fit.
    band: Option<Band>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Band {
    lower_a: f64,
    upper_a: f64,
}

fn knot(k: &GainKnot) -> Value {
    json!({"branch":k.branch,"ordinal":k.ordinal})
}

fn bound(b: &GainBound) -> Value {
    let source = match &b.source {
        GainBoundSource::PriorLower => json!({"kind":"prior_lower"}),
        GainBoundSource::PriorUpper => json!({"kind":"prior_upper"}),
        GainBoundSource::Knot(k) => json!({"kind":"knot","knot":knot(k)}),
    };
    json!({"numerator":b.ratio.numerator(),"denominator":b.ratio.denominator(),"source":source})
}

fn conflict(i: &GainConflict) -> Value {
    match i {
        GainConflict::ImpossibleKnot(k) => json!({"kind":"impossible_knot","knot":knot(k)}),
        GainConflict::Disjoint {lower, upper} =>
            json!({"kind":"disjoint","lower":bound(lower),"upper":bound(upper)}),
    }
}

fn intersection(i: &GainIntersection) -> Value {
    match i {
        GainIntersection::Feasible {lower, upper} =>
            json!({"kind":"feasible","lower":bound(lower),"upper":bound(upper)}),
        GainIntersection::Contradiction(c) => conflict(c),
    }
}

fn status(s: WaveformGainStatus) -> &'static str {
    match s {
        WaveformGainStatus::FeasibleShared => "feasible_shared",
        WaveformGainStatus::FeasiblePerBranchOnly => "feasible_per_branch_only",
        WaveformGainStatus::InfeasibleEvenIndependent => "infeasible_even_independent",
        WaveformGainStatus::HoldMissing => "hold_missing",
    }
}

fn compare(q: Request) -> Result<Value> {
    if q.schema_version != 1 || !(1..=4096).contains(&q.cases.len()) {
        return Err("Unsupported waveform gain schema or case count".into());
    }
    if q.cases.iter().any(|c| !(1..=4096).contains(&c.rows.len()))
        || q.cases.iter().map(|c| c.rows.len()).sum::<usize>() > 200_000
    {
        return Err("Waveform gain roster exceeds row budget or is empty".into());
    }
    let mut output = Vec::new();
    let mut scores = Vec::new();
    for c in q.cases {
        let mut support = BTreeMap::<String, [usize;3]>::new();
        let mut rows = Vec::new();
        for r in c.rows {
            if !r.anchor_a.is_finite() {
                return Err("Nonfinite waveform gain anchor".into());
            }
            let t = support.entry(r.branch.clone()).or_default();
            t[0] += 1;
            t[1] += usize::from(r.band.is_some());
            t[2] += usize::from(r.band.is_some() && r.anchor_a != 0.0);
            let constraint = r.band.map(|b| knot_gain_constraint(r.anchor_a,b.lower_a,b.upper_a)).transpose()?;
            rows.push(WaveformGainRow {branch:r.branch,ordinal:r.ordinal,constraint});
        }
        let observed = join_waveform_gain(&rows, ScaleRatio::new(c.prior_lower,1.0)?, ScaleRatio::new(c.prior_upper,1.0)?)?;
        let counts:Vec<_> = support.into_iter().map(|(branch_id,t)| WaveformGainBranchSupport {
            branch_id,expected_knots:t[0],observed_knots:t[1],nonzero_anchor_knots:t[2],
        }).collect();
        let counts = summarize_waveform_branch_support(&counts)?;
        let branches:Vec<_> = observed.branches.iter().map(|b| json!({
            "branch":b.branch,"intersection":intersection(&b.intersection),
        })).collect();
        let support:Vec<_> = counts.iter().map(|b| json!({
            "branch":b.branch_id,"expected_knots":b.expected_knots,"observed_knots":b.observed_knots,
            "nonzero_anchor_knots":b.nonzero_anchor_knots,"zero_anchor_knots":b.zero_anchor_knots,
            "missing_knots":b.missing_knots,
        })).collect();
        output.push(json!({
            "case_id":c.case_id,"group_id":c.group_id,"status":status(observed.status),
            "shared":intersection(&observed.shared),"branches":branches,
            "per_knot_conflicts":observed.per_knot_conflicts,
            "first_per_knot_conflict":observed.first_per_knot_conflict.as_ref().map(|(k,c)| json!({"knot":knot(k),"intersection":conflict(c)})),
            "support":support,"missing":observed.missing.iter().map(knot).collect::<Vec<_>>(),
        }));
        scores.push(WaveformGainScoreCase {case_id:c.case_id,group_id:c.group_id,status:observed.status});
    }
    let score = summarize_waveform_gain(&scores)?;
    let groups:Vec<_> = score.groups.iter().map(|g| json!({
        "group_id":g.group_id,"cases":g.counts.case_count(),
        "feasible_shared":g.counts.feasible_shared,"feasible_per_branch_only":g.counts.feasible_per_branch_only,
        "infeasible_even_independent":g.counts.infeasible_even_independent,"hold_missing":g.counts.hold_missing,
    })).collect();
    Ok(json!({
        "groups":groups,
        "schema_version":1,"cases":output,
        "totals":{"feasible_shared":score.total.feasible_shared,
            "feasible_per_branch_only":score.total.feasible_per_branch_only,
            "infeasible_even_independent":score.total.infeasible_even_independent,
            "hold_missing":score.total.hold_missing},
        "macro_fractions":{"feasible_shared":score.macro_fractions.feasible_shared,
            "feasible_per_branch_only":score.macro_fractions.feasible_per_branch_only,
            "infeasible_even_independent":score.macro_fractions.infeasible_even_independent,
            "hold_missing":score.macro_fractions.hold_missing},
        "scope":"Exact on declared binary64 knot bands; retrospective, not metrology or continuous waveform inference.",
    }))
}

pub(super) fn run(opts:&HashMap<String,String>) -> Result<()> {
    if opts.keys().any(|k| k!="--input"&&k!="--output") {
        return Err("Unknown waveform gain option".into());
    }
    let q = read_json(Path::new(required(opts,"--input")?))?;
    let v = compare(q)?;
    create_file(Path::new(required(opts,"--output")?), &serde_json::to_vec_pretty(&v)?)
}
