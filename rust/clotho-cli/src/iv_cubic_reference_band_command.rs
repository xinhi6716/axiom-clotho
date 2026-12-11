use super::{
    create_file, iv_shared_lead_tree_score::read_frozen, iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::{
    iv_center_standard::same_fraction, iv_common_decay_contrast::Fraction,
    iv_cubic_reference_band::predict,
};
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeSet, HashMap},
    path::Path,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Read {
    reference_id: String,
    path_id: String,
    signal_unit: String,
    clock_id: String,
    event_tick: i64,
    received_tick: Option<i64>,
    independent_attainment: bool,
    achieved: Option<Fraction>,
    report: Option<Fraction>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    path_id: String,
    signal_unit: String,
    clock_id: String,
    reference_ids: [String; 4],
    plan_tick: i64,
    predict_tick: i64,
    valid_ticks: [i64; 2],
    same_path_qualified: bool,
    #[serde(default)]
    common_transfer_through_predict_qualified: bool,
    cartesian_standard_error_qualified: bool,
    derivative_bound_qualified: bool,
    radius: Fraction,
    targets: Vec<Fraction>,
    errors: [Fraction; 4],
    fourth_derivative_abs: Fraction,
    threshold: Fraction,
    reads: [Read; 4],
}
pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts
        .keys()
        .any(|k| !matches!(k.as_str(), "--input" | "--out"))
    {
        return Err("unexpected cubic reference band option".into());
    }
    let raw = read_frozen(Path::new(required(opts, "--input")?))?;
    let q: Query = serde_json::from_slice(&raw)?;
    if q.schema != "clotho.iv-cubic-reference-band.v1"
        || !matches!(q.signal_unit.as_str(), "A" | "V")
        || [&q.path_id, &q.clock_id]
            .into_iter()
            .chain(q.reference_ids.iter())
            .any(|r| !valid_id(r))
        || q.reference_ids.iter().collect::<BTreeSet<_>>().len() != 4
        || q.reads
            .iter()
            .zip(q.reference_ids.iter())
            .any(|(r, reg)| r.reference_id != *reg)
    {
        return Err("require cubic reference band schema, supported unit, IDs and four distinct registered reads in node order".into());
    }
    if q.radius[0] <= 0 || q.radius[0] >= q.radius[1] {
        return Err("require signed interior mirror radius".into());
    }
    let mut why = None;
    let [lo, hi] = q.valid_ticks;
    if !q.same_path_qualified
        || !q.cartesian_standard_error_qualified
        || !q.derivative_bound_qualified
        || q.reads.iter().any(|r| {
            !r.independent_attainment
                || r.path_id != q.path_id
                || r.signal_unit != q.signal_unit
                || r.clock_id != q.clock_id
        })
    {
        why = Some("hold_unqualified_path_noise_or_fourth_derivative_bound");
    } else if !q.common_transfer_through_predict_qualified {
        why = Some("hold_unqualified_common_transfer");
    } else if lo > hi
        || q.plan_tick >= q.predict_tick
        || !(lo <= q.predict_tick && q.predict_tick <= hi)
        || q.reads
            .iter()
            .map(|r| r.event_tick)
            .collect::<BTreeSet<_>>()
            .len()
            != 4
        || q.reads.iter().any(|r| {
            r.event_tick <= q.plan_tick
                || r.event_tick < lo
                || r.event_tick > hi
                || !matches!(r.received_tick,Some(t) if r.event_tick<=t && t<q.predict_tick)
        })
    {
        why = Some("hold_unknown_clock_order_or_receipt");
    } else if q
        .reads
        .iter()
        .any(|r| r.achieved.is_none() || r.report.is_none())
    {
        why = Some("hold_missing_standard");
    } else {
        let nodes = [[-1, 1], [1, 1], [-q.radius[0], q.radius[1]], q.radius];
        for (r, node) in q.reads.iter().zip(nodes) {
            if !same_fraction(r.achieved.unwrap(), node)? {
                why = Some("hold_unmatched_achieved_level");
                break;
            }
        }
    }
    let rows = if why.is_none() {
        let reports = std::array::from_fn(|i| q.reads[i].report.unwrap());
        Some(predict(q.radius,&q.targets,q.errors,q.fourth_derivative_abs,reports,q.threshold)?.into_iter()
            .map(|t| json!({"center_cf":t.center_cf,"support_cf":t.support_cf,"noise_cf":t.noise_cf,
            "remainder_cf":t.remainder_cf,"decision":t.decision,"witnesses":t.witnesses.into_iter().map(|w|
              json!({"read_errors_cf":w.read_errors_cf,"quartic_coefficient_cf":w.quartic_coefficient_cf})).collect::<Vec<_>>()
            })).collect::<Vec<_>>())
    } else {
        None
    };
    let out = json!({"schema":"clotho.iv-cubic-reference-band-predicted.v1","input_sha256":format!("{:x}",Sha256::digest(&raw)),
        "path_id":q.path_id,"signal_unit":q.signal_unit,"clock_id":q.clock_id,"reference_ids":q.reference_ids,
        "status":why.unwrap_or("predicted"),"targets":q.targets,"support_kind":"pointwise_only","rows":rows});
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&out)?,
    )
}
