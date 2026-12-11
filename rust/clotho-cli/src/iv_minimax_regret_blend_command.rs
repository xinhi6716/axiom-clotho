use super::{
    iv_complete_grid_ridge_command::{check_signed_grid, Knot},
    iv_shared_lead_tree_score::read_frozen,
    required,
    ridge_inference::publish,
    Result,
};
use clotho_core::{
    iv_affine_gain_target::{Band, Fraction},
    iv_minimax_regret_blend::{operating_drop, predict, Knot as Row},
};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{collections::HashMap, path::Path};
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct InputRow {
    baseline: Fraction,
    candidate: Fraction,
    anchor: Fraction,
    gain_loading: Fraction,
    zero_loading: Fraction,
}
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct DropRegistration {
    left_index: usize,
    threshold: Fraction,
    registered_tick: i64,
}
// A missing contract is distinguishable from a present JSON null. The latter
// must fail both wire schemas, rather than weakening the old strict query.
fn present_guard<'de, D: Deserializer<'de>>(
    de: D,
) -> std::result::Result<Option<DropRegistration>, D::Error> {
    DropRegistration::deserialize(de).map(Some)
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    route: String,
    owner: String,
    signal_unit: String,
    frozen_tick: i64,
    inputs_ready_tick: i64,
    independent_truth_ready_tick: i64,
    issue_tick: i64,
    future_sweep_tick: i64,
    independent_truth_support_qualified: bool,
    same_route_and_inputs_qualified: bool,
    gain: Band,
    zero: Band,
    #[serde(default, deserialize_with = "present_guard")]
    operating_drop: Option<DropRegistration>,
    grid: Vec<Knot>,
    rows: Vec<InputRow>,
}
pub(super) fn run(o: &HashMap<String, String>) -> Result<()> {
    run_mode(o, false)
}
pub(super) fn run_mode(o: &HashMap<String, String>, guarded: bool) -> Result<()> {
    if o.keys().any(|k| !matches!(k.as_str(), "--input" | "--out")) {
        return Err("unexpected minimax regret blend option".into());
    }
    let raw = read_frozen(Path::new(required(o, "--input")?))?;
    let q: Query = serde_json::from_slice(&raw)?;
    let id = |s: &str| {
        !s.is_empty()
            && s.len() <= 64
            && s.bytes()
                .all(|x| x.is_ascii_alphanumeric() || b"._-".contains(&x))
    };
    let (schema, issued_schema) = if guarded {
        (
            "clotho.iv-drop-guarded-regret-blend-query.v1",
            "clotho.iv-drop-guarded-regret-blend-issued.v1",
        )
    } else {
        (
            "clotho.iv-minimax-regret-blend-query.v1",
            "clotho.iv-minimax-regret-blend-issued.v1",
        )
    };
    if q.schema != schema
        || q.operating_drop.is_some() != guarded
        || !id(&q.owner)
        || !id(&q.route)
        || !matches!(q.signal_unit.as_str(), "A" | "uA")
        || q.grid.len() != q.rows.len()
        || !(4..=128).contains(&q.rows.len())
    {
        return Err("invalid minimax regret blend identity, grid or unit".into());
    }
    check_signed_grid(&q.grid)?;
    if let Some(d) = &q.operating_drop {
        let pair = q.grid.get(d.left_index..).and_then(|s| s.get(..2));
        if pair.map(|p| p[0].branch == p[1].branch) != Some(true)
            || d.threshold[0] <= 0
            || d.threshold[1] <= 0
        {
            return Err(
                "require a same-branch adjacent pair and strictly positive threshold".into(),
            );
        }
    }
    let mut v = json!({"schema":issued_schema,"query_sha256":format!("{:x}",Sha256::digest(&raw)),
        "owner":q.owner,"route":q.route,"issue_tick":q.issue_tick,"grid":q.grid,"signal_unit":q.signal_unit,
        "status":null,"candidate_weight_cf":null,"worst_regret_cf":null,"fixed_arm_worst_regrets_cf":null,
        "arm_advantage_cf":null,"witness_gain_zero_cf":null,"witness_oracle_arm":null,"curve_cf":null});
    if let Some(d) = &q.operating_drop {
        v["operating_drop"] = json!(d);
        for key in [
            "truth_decision",
            "truth_drop_cf",
            "unrestricted_weight_cf",
            "unrestricted_regret_cf",
            "weight_support_cf",
            "weight_endpoint_included",
            "infimum_weight_cf",
            "infimum_regret_cf",
        ] {
            v[key] = serde_json::Value::Null;
        }
    }
    if !q.independent_truth_support_qualified || !q.same_route_and_inputs_qualified {
        v["status"] = json!("hold_unqualified_support");
    } else if !(q
        .operating_drop
        .as_ref()
        .map_or(true, |d| d.registered_tick <= q.frozen_tick)
        && q.frozen_tick <= q.inputs_ready_tick
        && q.frozen_tick <= q.independent_truth_ready_tick
        && q.inputs_ready_tick < q.issue_tick
        && q.independent_truth_ready_tick < q.issue_tick
        && q.issue_tick < q.future_sweep_tick)
    {
        v["status"] = json!("hold_ineligible_chronology");
    } else {
        let rows: Vec<_> = q
            .rows
            .into_iter()
            .map(|r| Row {
                baseline: r.baseline,
                candidate: r.candidate,
                anchor: r.anchor,
                gain_loading: r.gain_loading,
                zero_loading: r.zero_loading,
            })
            .collect();
        let issued = if let Some(d) = q.operating_drop {
            let s = operating_drop::predict(q.gain, q.zero, &rows, d.left_index, d.threshold)?;
            v["status"] = json!(s.status);
            v["truth_decision"] = json!(s.truth_decision);
            v["truth_drop_cf"] = json!(s.truth_drop_cf);
            v["unrestricted_weight_cf"] = json!(s.unrestricted_weight_cf);
            v["unrestricted_regret_cf"] = json!(s.unrestricted_regret_cf);
            v["weight_support_cf"] = json!(s.weight_support_cf);
            v["weight_endpoint_included"] = json!(s.weight_endpoint_included);
            v["infimum_weight_cf"] = json!(s.infimum_weight_cf);
            v["infimum_regret_cf"] = json!(s.infimum_regret_cf);
            s.issued
        } else {
            v["status"] = json!("issued");
            Some(predict(q.gain, q.zero, &rows)?)
        };
        if let Some(r) = issued {
            v["candidate_weight_cf"] = json!(r.weight_cf);
            v["worst_regret_cf"] = json!(r.regret_cf);
            v["fixed_arm_worst_regrets_cf"] = json!(r.fixed_regrets_cf);
            v["arm_advantage_cf"] = json!(r.arm_advantage_cf);
            v["witness_gain_zero_cf"] = json!(r.regret_witness_cf);
            v["witness_oracle_arm"] = json!(r.regret_witness_arm);
            v["curve_cf"] = json!(r.curve_cf);
        }
    }
    publish(Path::new(required(o, "--out")?), &serde_json::to_vec(&v)?)
}
