//! Conditioned read-window action for the same byte-replayed row-free Ridge family.
use super::*;
use crate::iv_curve_plane_command::rail_window_ratio::{apply_ratio, check_windows};
use clotho_core::iv_affine_gain_target::Band;

#[derive(Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct Contract {
    registration_id: String,
    clock_id: String,
    registered_tick: i64,
    windows: [[usize; 2]; 2],
    rails_a: Vec<Band>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Registration {
    owner: String,
    contract: Contract,
    #[serde(default)]
    independently_registered_on_bridge_clock: bool,
}
impl Contract {
    fn validate(&self, grid: &[Knot]) -> Result<()> {
        if !canonical_shape_id(&self.registration_id)
            || !canonical_shape_id(&self.clock_id)
            || self.rails_a.len() != grid.len()
            || self.rails_a.iter().any(|[[a, b], [c, d]]| {
                *b <= 0
                    || *d <= 0
                    || i128::from(*a) * i128::from(*d) > i128::from(*c) * i128::from(*b)
            })
        {
            return Err("require a named preregistration, named bridge clock and ordered closed ampere rails at every knot".into());
        }
        check_windows(grid, self.windows)
    }
}
pub(super) fn run(o: &HashMap<String, String>) -> Result<()> {
    if o.keys().any(|k| {
        !matches!(
            k.as_str(),
            "--artifact"
                | "--query"
                | "--lift"
                | "--plan"
                | "--qualification"
                | "--issue"
                | "--out"
        )
    }) {
        return Err(
            "rail-window Ridge action accepts only the six frozen inputs and a new output".into(),
        );
    }
    let dest = Path::new(required(o, "--out")?);
    let (p, issued, f) = publication(o)?;
    let raw = frozen(o, "--issue")?;
    if raw != serde_json::to_vec(&issued)? {
        return Err("issued Ridge curve differs from canonical frozen replay".into());
    }
    let cert = frozen(o, "--qualification")?;
    if hash(&cert) != p.qualification_sha256 {
        return Err("rail/window registration changed after issue replay".into());
    }
    let c: super::Qualification = serde_json::from_slice(&cert)?;
    if let Some(a) = &p.rail_window_ratio {
        a.validate(&p.spec.grid)?;
    }
    if let (Some(a), Some(b)) = (&p.rail_window_ratio, &c.rail_window_ratio) {
        if b.owner != p.owner || b.contract != *a {
            return Err("rail/window registration disagrees on owner, clock, windows, or exact ordered rails".into());
        }
    }
    let mut out = json!({"schema":"clotho.iv-ridge-rail-window-ratio.v1","issue_sha256":hash(&raw),
        "model_sha256":p.model_sha256,"query_sha256":p.query_sha256,"lift_sha256":p.lift_sha256,
        "qualification_sha256":p.qualification_sha256,"plan_sha256":issued["plan_sha256"],"owner":p.owner,
        "spec":p.spec,"current_unit":p.spec.signal_unit,"ratio_unit":"1","rail_window_ratio":p.rail_window_ratio,
        "status":issued["status"],"result":null,"diagnostic":null});
    if let Some(f) = f {
        match (p.rail_window_ratio, c.rail_window_ratio) {
            (Some(a), Some(b)) => {
                if !b.independently_registered_on_bridge_clock
                    || a.registered_tick > p.design_frozen_tick
                    || issued["hard_residual_box_qualified"] != true
                {
                    out["status"] = json!("hold_unqualified_or_late_rail_window");
                } else {
                    apply_ratio(&mut out, &f, &p.spec.grid, a.windows, &a.rails_a)?;
                }
            }
            _ => out["status"] = json!("hold_missing_rail_window_registration"),
        }
    }
    publish(dest, &serde_json::to_vec(&out)?)
}
