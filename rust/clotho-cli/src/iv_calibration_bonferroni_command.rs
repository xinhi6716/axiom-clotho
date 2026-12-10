use super::{
    create_file,
    iv_joint_forecast_calibration_command::{Episode, Spec},
    iv_shared_lead_tree_score::read_frozen,
    required, Result,
};
use clotho_core::iv_calibration_bonferroni::{compare_owner_calibrations, ComparisonArm};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};

const QUERY: &str = "clotho.iv-owner-calibration-comparison-query.v1";
const REPORT: &str = "clotho.iv-owner-calibration-comparison.v1";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PairComparisonQuery {
    schema: String,
    spec: Spec,
    design_owners: Vec<String>,
    calibration_roster: Vec<(String, String)>,
    held_owners: Vec<String>,
    episodes: Vec<Episode>,
    rate_error_share: [u64; 2],
    held_roster: Option<Vec<(String, String)>>,
    held_episodes: Option<Vec<Episode>>,
    held_labels_qualified: Option<bool>,
    registered_baseline: Option<RegisteredBaseline>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RegisteredBaseline {
    base_rate: f64,
    right_band: [f64; 2],
}

fn compare(bytes: &[u8]) -> Result<Value> {
    let q: PairComparisonQuery = serde_json::from_slice(bytes)?;
    if q.schema != QUERY {
        return Err("Expected owner calibration comparison query".into());
    }
    if !matches!(
        (&q.held_roster, &q.held_episodes, q.held_labels_qualified),
        (None, None, None) | (Some(_), Some(_), Some(_))
    ) {
        return Err("Held roster, outcomes and qualification must be supplied together".into());
    }
    let rows = q
        .episodes
        .into_iter()
        .map(Episode::core)
        .collect::<Vec<_>>();
    let matched = compare_owner_calibrations(
        &q.spec.core(),
        &q.design_owners,
        &q.calibration_roster,
        &q.held_owners,
        &rows,
        q.rate_error_share,
    )?;
    let held = match (q.held_roster, q.held_episodes, q.held_labels_qualified) {
        (Some(roster), Some(rows), Some(qualified)) => {
            let rows = rows.into_iter().map(Episode::core).collect::<Vec<_>>();
            let result = matched.score_held(&roster, &rows, qualified)?;
            json!({"owners":result.owners,"episodes":result.episodes,"covered":result.covered,"cells":result.cells})
        }
        _ => Value::Null,
    };
    let limits = if let Some(b) = q.registered_baseline {
        if !b.base_rate.is_finite()
            || b.base_rate < 0.
            || !b.right_band.into_iter().all(f64::is_finite)
            || b.right_band[0] > b.right_band[1]
        {
            return Err(
                "Expected nonnegative baseline rate and finite closed baseline right band".into(),
            );
        }
        let compare_arm = |arm| match matched.limits(arm, b.base_rate, b.right_band) {
            Ok(limit) => json!({"rate_upper":limit.rate_upper,"right_band":limit.right_band}),
            Err(reason) => json!({ "hold": reason }),
        };
        json!([
            compare_arm(ComparisonArm::Joint),
            compare_arm(ComparisonArm::Bonferroni)
        ])
    } else {
        Value::Null
    };
    Ok(json!({
        "schema":REPORT,
        "protocol_id":q.spec.protocol_id,
        "calibration_available_at":q.spec.available_at,
        "coverage":q.spec.coverage,
        "score_units":[q.spec.rate_scale,q.spec.endpoint_scale],
        "status":[matched.status(ComparisonArm::Joint),matched.status(ComparisonArm::Bonferroni)],
        "baseline_limits":limits,
        "rate_error_share":q.rate_error_share,
        "calibration_owners":matched.calibration_owners,
        "episode_count":matched.episode_count,
        "ranks":matched.ranks,
        "joint_cutoff_cf":matched.joint_cutoff_cf,
        "bonferroni_cutoffs_cf":matched.bonferroni_cutoffs_cf,
        "calibration_by_arm":matched.calibration_by_arm,
        "held":held,
        "arm_order":["joint","bonferroni"],
        "held_cells_order":["both","joint_only","bonferroni_only","neither"],
        "scope":"Aggregate, whole-owner, same total nominal error comparison. A null cutoff is HOLD; held counts, if qualified, are outcome compatibility, not actual issue rate or conditional coverage. This is not a live forecast artifact."
    }))
}

pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("Unsupported owner calibration comparison option".into());
    }
    let bytes = read_frozen(Path::new(required(opts, "--input")?))?;
    let report = serde_json::to_vec(&compare(&bytes)?)?;
    create_file(Path::new(required(opts, "--out")?), &report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn query(n: usize) -> Value {
        let rows: Vec<_> = (0..n)
            .map(|i| {
                json!({
                    "owner":format!("c{i}"),"episode":"a","base_rate":0,"required_rate":i,
                    "right_band":[0,0],"observed_right":n-i
                })
            })
            .collect();
        let roster: Vec<_> = (0..n).map(|i| json!([format!("c{i}"), "a"])).collect();
        json!({"schema":QUERY,"spec":{"protocol_id":"frozen","rate_scale":1,"endpoint_scale":1,
              "coverage":[9,10],"available_at":0,"evidence_qualified":true},
              "design_owners":["d"],"calibration_roster":roster,"held_owners":["h"],
              "episodes":rows,"rate_error_share":[1,2]})
    }

    #[test]
    fn fair_rank_needs_more_owners_without_using_held_labels() {
        let eval = |n| compare(&serde_json::to_vec(&query(n)).unwrap()).unwrap();
        let ten = eval(10);
        assert_eq!(ten["ranks"], json!([10, 11, 11]));
        assert!(ten["joint_cutoff_cf"].is_array());
        assert!(ten["bonferroni_cutoffs_cf"].is_null());
        let nineteen = eval(19);
        assert_eq!(nineteen["ranks"], json!([18, 19, 19]));
        assert!(nineteen["bonferroni_cutoffs_cf"].is_array());
        assert!(nineteen["held"].is_null());
        let mut incomplete = query(19);
        incomplete["held_labels_qualified"] = json!(true);
        assert!(compare(&serde_json::to_vec(&incomplete).unwrap()).is_err());
    }
}
