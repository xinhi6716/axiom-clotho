use super::{
    iv_spacetime_reference_band_command::{prepare, publish},
    Result,
};
use clotho_core::iv_spacetime_reference_pair::Witness;
use serde_json::{json, Value};
use std::collections::HashMap;
fn evidence(w: Witness) -> Value {
    json!({"slope_per_tick_cf":w.slope_per_tick_cf,"read_errors_cf":w.read_errors_cf})
}
pub(super) fn run(o: &HashMap<String, String>) -> Result<()> {
    let (q, mut v, f) = prepare(o, "clotho.iv-spacetime-reference-pair.v1")?;
    v["schema"] = json!("clotho.iv-spacetime-reference-pair-predicted.v1");
    if q.targets.len() != 2 {
        return Err("paired forecast requires exactly two targets".into());
    }
    if let Some(f) = f {
        let t =
            std::array::from_fn(|i| (q.targets[i].x, q.targets[i].tick, q.targets[i].threshold));
        if let Some(p) = f.reference_pair(t)? {
            v["status"] = json!(match (p.vertices.is_some(), p.contrast_cf.is_some()) {
                (true, _) => "predicted",
                (false, true) => "contrast_only_unbounded_absolute_response",
                (false, false) => "hold_unbounded_uncancelled_drift",
            });
            v["result"] = json!({"sensitivities_ticks_cf":p.sensitivities_ticks_cf,
                "vertices":p.vertices.map(|vs|vs.into_iter().map(|r|json!({"response_cf":r.response_cf,"witness":evidence(r.witness)})).collect::<Vec<_>>()),
                "contrast_cf":p.contrast_cf,"contrast_threshold_cf":p.contrast_threshold_cf,
                "contrast_decision":p.contrast_decision,"contrast_witnesses":p.contrast_witnesses.map(|a|a.map(evidence))});
        } else {
            v["status"] = json!("hold_joint_requires_cubic_spatial_response");
        }
    }
    publish(o, &v)
}
