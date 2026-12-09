//! Preissue a terminal forecast from qualified source sweeps and two known reads.
use super::{
    create_file,
    iv_joint_lead_plan::{Plane, Sweep},
    iv_square_transfer_command::valid_id,
    repeat_endpoint_command::read_json,
    required, Result,
};
use clotho_core::iv_square_registered_terminal::{
    predict_registered_terminal, RegisteredTerminalPrediction,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};

pub(super) const QUERY: &str = "clotho.iv-registered-terminal-query.v1";
pub(super) const ISSUED: &str = "clotho.iv-registered-terminal-issued.v1";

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
    sweeps: [Sweep; 3],
    held_side: f64,
    prefix_port_v: [f64; 2],
    prefix_current_a: [f64; 2],
    local_window: [f64; 2],
    terminal_v: f64,
    r_ohm: f64,
    k_v_per_a3: f64,
    qualified_current_a: [f64; 2],
    qualified: bool,
    local_domain_attested: bool,
}

impl Query {
    pub(super) fn terminal_v(&self) -> f64 {
        self.config.terminal_v
    }

    pub(super) fn build(&self) -> Result<(Value, RegisteredTerminalPrediction)> {
        self.plane.check()?;
        if self.schema != QUERY || !valid_id(&self.case_id) {
            return Err("Wrong registered terminal query schema or case ID".into());
        }
        let c = &self.config;
        for s in &c.sweeps {
            s.check()?;
        }
        let sweeps = std::array::from_fn(|j| c.sweeps[j].prepared());
        let p = predict_registered_terminal(
            &sweeps,
            c.held_side,
            c.prefix_port_v,
            c.prefix_current_a,
            c.local_window,
            c.terminal_v,
            c.r_ohm,
            c.k_v_per_a3,
            c.qualified_current_a,
            c.qualified,
            c.local_domain_attested,
        )?;
        let components: Vec<_> = p.components.iter().map(|part| json!({
            "kind": part.kind.as_str(), "lower_a": part.lower_a, "upper_a": part.upper_a
        })).collect();
        let out = json!({
            "schema": ISSUED, "case_id": self.case_id, "query": self,
            "result": {
                "status": p.status.as_str(), "reason": p.reason, "components": components,
                "source_piece_count": p.source_piece_count,
                "scope": "One frozen terminal setting. Static, pointwise support derived from qualified source sweeps, the same fixed lead law and two attained prefix reads. Directed endpoint brackets are display only. Attestation must cover every admissible local solution in scope. The forecast does not select a dynamic branch or establish joint future support across settings."
            }
        });
        Ok((out, p))
    }
}

pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("Unknown registered terminal prediction option".into());
    }
    let q: Query = read_json(Path::new(required(opts, "--input")?))?;
    let (out, _) = q.build()?;
    create_file(Path::new(required(opts, "--out")?), &serde_json::to_vec(&out)?)
}
