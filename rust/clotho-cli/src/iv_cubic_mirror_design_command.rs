use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::{iv_common_decay_contrast::Fraction, iv_cubic_mirror_design::design};
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{collections::HashMap, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    path_id: String,
    same_path_qualified: bool,
    #[serde(default)]
    common_transfer_through_predict_qualified: bool,
    cartesian_standard_error_qualified: bool,
    derivative_bound_qualified: bool,
    radii: Vec<Fraction>,
    targets: Vec<Fraction>,
    errors: [Fraction; 4],
    fourth_derivative_abs: Fraction,
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts
        .keys()
        .any(|k| !matches!(k.as_str(), "--input" | "--out"))
    {
        return Err("unexpected mirror design option".into());
    }
    let raw = read_frozen(Path::new(required(opts, "--input")?))?;
    let q: Query = serde_json::from_slice(&raw)?;
    if q.schema != "clotho.iv-cubic-mirror-design.v1" || !valid_id(&q.path_id) {
        return Err("require mirror design schema and registered path id".into());
    }
    let issue = if !q.same_path_qualified
        || !q.cartesian_standard_error_qualified
        || !q.derivative_bound_qualified
    {
        "hold_unqualified_path_noise_or_fourth_derivative_bound"
    } else if !q.common_transfer_through_predict_qualified {
        "hold_unqualified_common_transfer"
    } else {
        "planned"
    };
    let answer = if issue == "planned" {
        let p = design(&q.radii, &q.targets, q.errors, q.fourth_derivative_abs)?;
        Some(
            json!({"optimal_radii_cf":p.optimal_radii_cf,"minimax_error_cf":p.minimax_error_cf,
        "candidates":p.candidates.into_iter().map(|c|json!({"radius_cf":c.radius_cf,"max_error_cf":c.max_error_cf,
        "target_error_cf":c.target_error_cf,"target_read_error_cf":c.target_read_error_cf,"target_fourth_order_error_cf":c.target_fourth_order_error_cf,
        "worst_target_indices":c.worst_target_indices})).collect::<Vec<_>>() }),
        )
    } else {
        None
    };
    let out = json!({"schema":"clotho.iv-cubic-mirror-design-planned.v1","path_id":q.path_id,"query_sha256":format!("{:x}", Sha256::digest(&raw)),
        "status":issue,
        "targets":q.targets,"node_order":["left","right","minus","plus"],"plan":answer});
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&out)?,
    )
}
