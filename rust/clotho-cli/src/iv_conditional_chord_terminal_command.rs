//! Preissue one raw voltage from an attained prefix on the same branch.
use super::{
    create_file,
    iv_joint_lead_plan::Plane,
    iv_shared_lead_tree_score::read_frozen,
    iv_square_transfer_command::valid_id,
    required, Result,
};
use clotho_core::{
    iv_square_conditional_chord::{predict_conditional_chord, ConditionalChordForecast},
    iv_square_lead_coupon::{LeadCoupon, LeadCouponKind},
    iv_square_shared_chord::{ChordOrientation, SharedChordModel},
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{collections::{HashMap, HashSet}, path::Path};

const QUERY: &str = "clotho.iv-conditional-chord-terminal-query.v1";
pub(super) const ISSUED: &str = "clotho.iv-conditional-chord-terminal-issued.v1";

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Query {
    schema: String,
    pub(super) case_id: String,
    pub(super) plane: Plane,
    config: Config,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum Orientation {
    CurrentParametrized,
    PositiveLocalDerivative,
    NegativeLocalDerivative,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Control {
    id: String,
    copies: u32,
    side: f64,
    current_a: [f64; 2],
    voltage_v: [f64; 2],
    qualified: bool,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Config {
    anchors_iv: [[f64; 2]; 2],
    prefix_iv: [f64; 2],
    query_current_a: f64,
    source_side: f64,
    training_side: f64,
    r_prior_ohm: [f64; 2],
    k_prior_v_per_a3: [f64; 2],
    training_controls: Vec<Control>,
    fixture_aperture_a: [f64; 2],
    local_curvature_v_per_a2: [f64; 2],
    orientation: Orientation,
    common_setup_qualified: bool,
    curvature_family_qualified: bool,
    panel_exhaustive_for_query: bool,
}

impl Query {
    pub(super) fn current_a(&self) -> f64 {
        self.config.query_current_a
    }

    pub(super) fn build(&self) -> Result<(Vec<u8>, ConditionalChordForecast)> {
        self.plane.check()?;
        if self.schema != QUERY || !valid_id(&self.case_id) {
            return Err("Expected conditional-chord query schema and valid case ID".into());
        }
        let c = &self.config;
        let mut ids = HashSet::new();
        if c.training_controls.len() > 64
            || c.training_controls.iter().any(|r| !valid_id(&r.id) || !ids.insert(&r.id))
        {
            return Err("Expected at most 64 training controls with distinct valid IDs".into());
        }
        let m = SharedChordModel {
            anchors_iv: c.anchors_iv,
            source_side: c.source_side,
            training_side: c.training_side,
            r_prior_ohm: c.r_prior_ohm,
            k_prior_v_per_a3: c.k_prior_v_per_a3,
            training_controls: c.training_controls.iter().map(|r| LeadCoupon {
                id: r.id.clone(),
                kind: LeadCouponKind::Parallel { copies: r.copies, side: r.side },
                current_a: r.current_a,
                voltage_v: r.voltage_v,
                qualified: r.qualified,
            }).collect(),
            fixture_aperture_a: c.fixture_aperture_a,
            local_curvature_v_per_a2: c.local_curvature_v_per_a2,
            orientation: match c.orientation {
                Orientation::CurrentParametrized => ChordOrientation::CurrentParametrized,
                Orientation::PositiveLocalDerivative => ChordOrientation::PositiveLocalDerivative,
                Orientation::NegativeLocalDerivative => ChordOrientation::NegativeLocalDerivative,
            },
            common_setup_qualified: c.common_setup_qualified,
            curvature_family_qualified: c.curvature_family_qualified,
            panel_exhaustive_for_query: c.panel_exhaustive_for_query,
        };
        let p = predict_conditional_chord(&m, c.prefix_iv, c.query_current_a)?;
        let out = serde_json::to_vec(&json!({
            "schema": ISSUED, "case_id": self.case_id, "query": self,
            "result": {
                "status": p.status.as_str(), "reason": p.reason,
                "lower_v": p.lower_v, "upper_v": p.upper_v,
                "conditioned_k_bounds": p.conditioned_k_bounds,
                "extremizing_k": p.extremizing_k,
            },
            "scope": "Static raw terminal voltage at one frozen attained current, conditioned on two anchors and one attained interior prefix on the same local branch. One fixture and one allowable curvature function are shared. Fixture training takes only matched parallel controls from its declared training side, never a held metal short. Endpoint brackets are for display, not scoring. This does not establish a dynamic trajectory, physical provenance, or joint support for several future currents."
        }))?;
        Ok((out, p))
    }
}

pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("Unknown conditional-chord prediction option".into());
    }
    let bytes = read_frozen(Path::new(required(opts, "--input")?))?;
    let q: Query = serde_json::from_slice(&bytes)?;
    let (out, _) = q.build()?;
    create_file(Path::new(required(opts, "--out")?), &out)
}
