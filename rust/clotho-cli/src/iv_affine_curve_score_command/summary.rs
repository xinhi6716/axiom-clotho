//! A separately sealed pair of functionals of the same future branch.
//! Curve receipt guards are shared; the *scored object* is not the raw curve.
use super::{before, read, window, Counts, Plan, Result, W};
use clotho_core::iv_calibrated_summary_region::{
    qualified_support, Band, Cal, Fraction, Knot, Support,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;

const PLAN: &str = "clotho.iv-summary-region-plan.v1";
pub(super) const FROZEN: &str = "clotho.iv-summary-region-frozen.v1";
const SCORED: &str = "clotho.iv-summary-region-scored.v1";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Weight {
    knot_id: String,
    pair: [Fraction; 2],
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct SummaryPlan {
    schema: String,
    pub(super) curve_plan: Plan,
    weights_registered: Option<W>,
    registered_weights_qualified: bool,
    weights: Vec<Weight>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Frozen {
    pub(super) schema: String,
    pub(super) status: String,
    pub(super) plan: SummaryPlan,
    #[serde(rename = "forecast")]
    _forecast: Value,
}
impl SummaryPlan {
    pub(super) fn support(&self) -> Result<Support> {
        let p = &self.curve_plan;
        let cal = p
            .past
            .iter()
            .map(|x| -> Result<Cal> {
                Ok(Cal {
                    id: x.key.id.clone(),
                    voltage: x.key.voltage,
                    received_tick: x.available.ok_or("missing prior receipt")?[1],
                    device: x.device.ok_or("missing prior D")?,
                    reference: x.reference.ok_or("missing prior R")?,
                    latent: x.latent.ok_or("missing prior L")?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let ks = p
            .knots
            .iter()
            .zip(&self.weights)
            .map(|(x, w)| -> Result<Knot> {
                Ok(Knot {
                    id: x.key.id.clone(),
                    voltage: x.key.voltage,
                    reference: x.reference.ok_or("missing held reference prior")?,
                    latent: x.latent.ok_or("missing held latent prior")?,
                    weights: w.pair,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(qualified_support(
            p.gain.ok_or("missing gain")?,
            p.offset.ok_or("missing offset")?,
            &cal,
            &ks,
        )?
        .ok_or("qualified calibration has no summary support")?)
    }
    pub(super) fn bytes(&self) -> Result<Vec<u8>> {
        let p = &self.curve_plan;
        if self.schema != PLAN
            || p.knots.len() > 16
            || p.past.len() > 16
            || self.weights.len() != p.knots.len()
            || self
                .weights
                .iter()
                .zip(&p.knots)
                .any(|(w, k)| w.knot_id != k.key.id || w.pair.iter().any(|r| r[1] <= 0))
        {
            return Err("invalid summary plan schema, weights, or co-registered roster".into());
        }
        window(self.weights_registered)?;
        let mut status = p.check()?;
        if status == "frozen" {
            if !self.registered_weights_qualified {
                status = "hold_unqualified_weights";
            } else if !before(self.weights_registered, p.calibration_ready) {
                status = "hold_weight_registration";
            } else {
                let volts: Vec<_> = p
                    .past
                    .iter()
                    .map(|r| r.key.voltage)
                    .chain(p.knots.iter().map(|r| r.key.voltage))
                    .collect();
                if p.knots
                    .iter()
                    .any(|k| k.key.branch != p.knots[0].key.branch)
                    || super::distinct_voltages(&volts)? != volts.len()
                    || p.knots.windows(2).any(|a| {
                        let [u, v] = a[0].key.voltage;
                        let [x, y] = a[1].key.voltage;
                        i128::from(u) * i128::from(y) >= i128::from(x) * i128::from(v)
                    })
                {
                    status = "hold_summary_branch";
                }
            }
        }
        let forecast = if status == "frozen" {
            let s = self.support()?;
            let f = &s.forecast;
            Some(
                json!({"dimension":f.dimension,"axis_bounds_cf":f.axis_bounds_cf,
                "vertices_cf":f.vertices.iter().map(|v|&v.coords_cf).collect::<Vec<_>>() }),
            )
        } else {
            None
        };
        // Typed fields plus deterministic coordinate encoding; any changed or
        // reformatted prediction fails the independent seal or canonical replay.
        #[derive(Serialize)]
        struct Issue<'a> {
            schema: &'static str,
            status: &'a str,
            plan: &'a SummaryPlan,
            forecast: Option<Value>,
        }
        Ok(serde_json::to_vec(&Issue {
            schema: FROZEN,
            status,
            plan: self,
            forecast,
        })?)
    }
}
pub(super) fn freeze(o: &HashMap<String, String>) -> Result<Vec<u8>> {
    let p: SummaryPlan = serde_json::from_slice(&read("--input", o)?)?;
    p.bytes()
}
pub(super) fn geometry(p: &SummaryPlan, rows: &[Band], c: &Counts<'_>) -> Result<Vec<u8>> {
    let s = p.support()?.score_summaries(rows)?;
    let ok = s.overlap_point_cf.is_some();
    let joint =
        json!({"held_vertices_cf":s.held_vertices_cf,"overlap_point_cf":s.overlap_point_cf});
    c.report(
        if ok {
            "joint_compatible"
        } else {
            "joint_incompatible"
        },
        Some(s.axis_compatible.to_vec()),
        Some(joint),
    )
}
pub(super) fn report(
    c: &Counts<'_>,
    status: &str,
    axis: Option<Vec<bool>>,
    joint: Option<Value>,
) -> Result<Vec<u8>> {
    let scored = axis.is_some();
    Ok(serde_json::to_vec(&json!({
        "schema":SCORED,"slot_id":c.slot,"prediction_sha256":c.prediction,"held_sha256":c.held,
        "status":status,"registered_summary_pairs":1,"scored_summary_pairs":usize::from(scored),
        "unscored_summary_pairs":usize::from(!scored),"registered_knots":c.n,
        "scored_knots":if scored{c.n}else{0},"unscored_knots":if scored{0}else{c.n},
        "axis_compatible":axis,"joint":joint
    }))?)
}
