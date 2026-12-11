//! Bind the meter's independently validated true-minus-indicated support to
//! the same pre-sweep receipt as the canonical fitted forecast.
use super::*;
use clotho_core::iv_curve_plane::conditioned_mode::curve_distance::meter::SetScore;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Contract {
    schema: String,
    owner: String,
    protocol_id: String,
    fixture_id: String,
    clock_id: Option<String>,
    grid: Vec<Knot>,
    signal_unit: String,
    qualified_at_tick: Option<i64>,
    valid_through_tick: Option<i64>,
    #[serde(default)]
    independently_qualified_joint_use_with_forecast: bool,
    support: Support,
}
#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Support {
    CoordinateBox {
        lower_a: Vec<Fraction>,
        upper_a: Vec<Fraction>,
    },
}
impl Contract {
    pub(super) fn hold(&self, p: &Plan, clock_id: &Option<String>) -> Result<Option<&'static str>> {
        if self.schema != "clotho.iv-current-error-contract.v1" {
            return Err("unknown current error contract schema".into());
        }
        if self.owner != p.owner
            || self.protocol_id != p.spec.protocol_id
            || self.fixture_id != p.spec.fixture_id
            || self.grid != p.spec.grid
            || self.clock_id.is_none()
            || &self.clock_id != clock_id
            || self.signal_unit != "A"
        {
            return Ok(Some("hold_unmatched_meter_contract_scope"));
        }
        if !self.independently_qualified_joint_use_with_forecast
            || !matches!(self.qualified_at_tick,Some(t) if p.design_frozen_tick<=t && t<p.issue_tick)
            || !matches!(self.valid_through_tick,Some(t) if t>=p.sweep_end_tick)
        {
            return Ok(Some("hold_unqualified_or_stale_meter_contract"));
        }
        Ok(None)
    }
    pub(super) fn score(&self, f: &Family, atoms: &[Atom], obs: &[Fraction]) -> Result<Value> {
        match &self.support {
            Support::CoordinateBox { lower_a, upper_a } => {
                let z = f.score_conditioned_meter_box(atoms, obs, lower_a, upper_a)?;
                let mut v = result(&z);
                v["support_kind"] = json!("coordinate_box");
                Ok(v)
            }
        }
    }
}
fn result(z: &SetScore) -> Value {
    json!({"distance_a_cf":z.distance_a_cf,"intersects":z.intersects,
        "nearest_forecast_a_cf":z.nearest_forecast_a_cf,"nearest_true_a_cf":z.nearest_true_a_cf,
        "forecast_weights_cf":z.forecast_weights_cf,"separating_normal_cf":z.separating_normal_cf})
}
