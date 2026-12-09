//! Finite, label-free design screening before predicting/acquiring a fourth read.
use super::{
    create_file, iv_four_read_terminal_command::Query, iv_shared_lead_tree_score::read_frozen,
    required, Result,
};
use clotho_core::iv_four_read_discriminability::rank_four_read_designs;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};

const PLAN_QUERY: &str = "clotho.iv-four-read-terminal-plan-query.v1";
pub(super) const PLANNED: &str = "clotho.iv-four-read-terminal-planned.v1";
const MAX_PLAN_BYTES: usize = 1024 * 1024;
const MAX_CANDIDATES: usize = 16;
const MAX_PROBES: usize = 128;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct PlanQuery {
    schema: String,
    pub(super) template: Query,
    candidate_terminal_v: Vec<f64>,
    probe_current_a: Vec<f64>,
}

fn check_bank(values: &[f64], max: usize, name: &str) -> Result<()> {
    if values.is_empty()
        || values.len() > max
        || values.iter().any(|v| !v.is_finite() || (v.is_sign_negative() && *v == 0.0))
        || values.windows(2).any(|w| w[0] >= w[1])
    {
        return Err(format!("{name} needs 1 to {max} distinct, ascending, finite entries; use +0 for zero").into());
    }
    Ok(())
}

impl PlanQuery {
    pub(super) fn build(&self) -> Result<(Vec<u8>, Option<f64>)> {
        if self.schema != PLAN_QUERY || self.template.terminal_v().to_bits() != 0 {
            return Err("Expected planning query schema and a +0 template terminal voltage placeholder".into());
        }
        self.template.validate()?;
        check_bank(&self.candidate_terminal_v, MAX_CANDIDATES, "Terminal voltage bank")?;
        check_bank(&self.probe_current_a, MAX_PROBES, "Hypothetical current probe bank")?;
        let c = &self.template.config;
        let [a, b] = c.qualified_current_a;
        if !a.is_finite()
            || !b.is_finite()
            || a > b
            || self.probe_current_a.iter().any(|&p| p < a || p > b)
        {
            return Err("Hypothetical probe currents must lie inside the qualified current aperture".into());
        }

        let sweeps = std::array::from_fn(|j| c.sweeps[j].prepared());
        let screen = rank_four_read_designs(
            &sweeps,
            c.held_side,
            c.prefix_port_v,
            c.prefix_current_a,
            c.local_window,
            &self.candidate_terminal_v,
            &self.probe_current_a,
            c.r_ohm,
            c.k_v_per_a3,
            c.qualified_current_a,
            c.qualified,
            c.local_domain_attested,
        )?;
        let selected = screen.recommended_index.map(|j| self.candidate_terminal_v[j]);
        let rows: Vec<Value> = screen.candidates.iter().map(|row| json!({
            "terminal_v": row.terminal_v,
            "screen_status": row.status.as_str(),
            "reason": row.reason,
            "joint_status": row.joint_status.as_str(),
            "pair_status": row.pair_status.map(|s| s.as_str()),
            "continuum_relation": row.continuum_relation.as_str(),
            "joint_supported_probe_count": row.joint_supported_count,
            "pair_intersection_probe_count": row.pair_intersection_count,
            "discriminating_probe_current_a": row.discriminating_a,
        })).collect();
        let out = serde_json::to_vec(&json!({
            "schema": PLANNED,
            "case_id": self.template.case_id,
            "query": self,
            "selected_terminal_v": selected,
            "candidates": rows,
            "pair_order_zero_based": [[0, 1], [0, 2], [1, 2]],
            "scope": "Finite hypothetical singleton probes, not held labels. A witness is accepted by all three separately conditioned pairs at the same current and excluded by the one-common-source forecast. Only settings with nonempty common support and a witnessed separation can be selected. Prefer more witnesses on this same declared bank, then lower voltage. The continuum relation compares complete current sets only at each listed voltage. No selection is not proof of equality over unlisted voltages. Coverage, expected accuracy, branch stability, acquisition and provenance are untested."
        }))?;
        if out.len() > MAX_PLAN_BYTES {
            return Err("Canonical fourth-read plan exceeds 1 MiB".into());
        }
        Ok((out, selected))
    }
}

pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("Unknown four-read terminal plan option".into());
    }
    let bytes = read_frozen(Path::new(required(opts, "--input")?))?;
    let q: PlanQuery = serde_json::from_slice(&bytes)?;
    let (out, _) = q.build()?;
    create_file(Path::new(required(opts, "--out")?), &out)
}
