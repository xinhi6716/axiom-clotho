//! Freeze a label-free fixed-terminal query and its exact static support display.
use super::{
    create_file, iv_joint_lead_plan::Plane, iv_square_transfer_command::valid_id,
    repeat_endpoint_command::read_json, required, Result,
};
use clotho_core::iv_square_folded_terminal::{
    predict_folded_terminal_current, FoldedPrediction, FoldedTerminalModel,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};

pub(super) const QUERY: &str = "clotho.iv-folded-terminal-query.v1";
pub(super) const ISSUED: &str = "clotho.iv-folded-terminal-issued.v1";
// Includes denied cells: keep a canonical issue well below the delayed reader cap.
const MAX_KNOTS: usize = 4_097;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Query {
    schema: String,
    pub(super) case_id: String,
    pub(super) plane: Plane,
    config: Config,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    terminal_v: f64,
    knots_vi: Vec<[f64; 2]>,
    segment_allowed: Vec<bool>,
    r_ohm: f64,
    k_v_per_a3: f64,
    qualified: bool,
    local_domain_attested: bool,
}

impl Query {
    pub(super) fn terminal_v(&self) -> f64 {
        self.config.terminal_v
    }

    pub(super) fn build(&self) -> Result<(Value, FoldedPrediction)> {
        self.plane.check()?;
        if self.schema != QUERY || !valid_id(&self.case_id) {
            return Err("Wrong folded terminal query schema or case ID".into());
        }
        let c = &self.config;
        if c.knots_vi.len() > MAX_KNOTS {
            return Err("Folded terminal query exceeds the 4097-knot packet limit".into());
        }
        let model = FoldedTerminalModel {
            knots_vi: c.knots_vi.clone(),
            segment_allowed: c.segment_allowed.clone(),
            r_ohm: c.r_ohm,
            k_v_per_a3: c.k_v_per_a3,
            qualified: c.qualified,
            local_domain_attested: c.local_domain_attested,
        };
        let p = predict_folded_terminal_current(&model, c.terminal_v)?;
        let components: Vec<_> = p.components.iter().map(|part| json!({
            "kind": part.kind.as_str(), "lower_a": part.lower_a,
            "upper_a": part.upper_a, "segment_indices": part.segment_indices,
            "max_root_multiplicity": part.max_root_multiplicity
        })).collect();
        let out = json!({
            "schema": ISSUED, "case_id": self.case_id, "query": self,
            "result": {
                "status": p.status.as_str(), "reason": p.reason, "components": components,
                "scope": "Exact static support on independently qualified cells and declared exhaustive local domain. Each endpoint pair is a directed numeric display, not a physical interval. This forecast neither infers a piecewise law from sampled knots nor selects a dynamically reached branch."
            }
        });
        Ok((out, p))
    }
}

pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("Unknown folded terminal prediction option".into());
    }
    let q: Query = read_json(Path::new(required(opts, "--input")?))?;
    let (out, _) = q.build()?;
    create_file(Path::new(required(opts, "--out")?), &serde_json::to_vec(&out)?)
}
