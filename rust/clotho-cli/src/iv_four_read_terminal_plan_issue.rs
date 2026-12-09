//! Replay a valid, discriminating design and freeze its selected single read.
use super::{
    create_file,
    iv_four_read_terminal_plan::{PlanQuery, PLANNED},
    iv_shared_lead_tree_score::read_frozen,
    required, Result,
};
use clotho_core::iv_square_four_read_terminal::FourReadTerminalStatus;
use serde::Deserialize;
use std::{collections::HashMap, path::Path};

#[derive(Deserialize)]
struct Planned {
    schema: String,
    query: PlanQuery,
}

pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--plan" && k != "--out") {
        return Err("Unknown planned fourth-read issue option".into());
    }
    let bytes = read_frozen(Path::new(required(opts, "--plan")?))?;
    let Planned { schema, query } = serde_json::from_slice(&bytes)?;
    if schema != PLANNED {
        return Err("Expected a frozen fourth-read plan schema".into());
    }
    let (canonical, selected) = query.build()?;
    if bytes != canonical {
        return Err("Expected the original canonical fourth-read plan bytes".into());
    }
    let mut standard = query.template;
    standard.config.terminal_v =
        selected.ok_or("No discriminating fourth-read setting was selected")?;
    let (frozen, prediction) = standard.build()?;
    if prediction.status != FourReadTerminalStatus::StaticSupport {
        return Err("Planned setting did not replay to nonempty common support".into());
    }
    create_file(Path::new(required(opts, "--out")?), &serde_json::to_vec(&frozen)?)
}
