//! Prospective two-factor curve issuance and exact, digest-bound joint scoring.
use super::{
    iv_complete_grid_ridge_command::{check_signed_grid, Knot},
    iv_shared_lead_tree_score::read_frozen,
    required,
    ridge_inference::publish,
    Result,
};
use clotho_core::{
    iv_affine_gain_target::Fraction,
    iv_curve_plane::{Family, Knot as Row, MAX_KNOTS},
    iv_shape_basis::canonical_shape_id,
};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, path::Path};

#[path = "iv_paired_gain_area_command.rs"]
pub(super) mod paired_area;
#[path="iv_window_read_ratio_command.rs"]
pub(super) mod window_ratio;
#[path="iv_curve_rail_support_command.rs"]
pub(super) mod rails;
#[path = "iv_rail_window_ratio_command.rs"]
pub(super) mod rail_window_ratio;

#[path = "iv_window_drop_command.rs"]
pub(crate) mod window_drop;

const PLAN: &str = "clotho.iv-curve-plane-plan.v1";
const ISSUE: &str = "clotho.iv-curve-plane-issue.v1";
const HELD: &str = "clotho.iv-curve-plane-held.v1";
const SCORE: &str = "clotho.iv-curve-plane-score.v1";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct InputRow {
    base: Fraction,
    gain_loading: Fraction,
    zero_loading: Fraction,
    scale: Fraction,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    schema: String,
    protocol_id: String,
    fixture_id: String,
    owner: String,
    signal_unit: String,
    joint_path_qualified: bool,
    independent_support_qualified: bool,
    design_frozen_tick: i64,
    inputs_ready_tick: i64,
    issue_tick: i64,
    sweep_start_tick: i64,
    sweep_end_tick: i64,
    valid_through_tick: i64,
    grid: Vec<Knot>,
    support: Vec<[Fraction; 2]>,
    radius: Fraction,
    window_drop_contract: Option<window_drop::Contract>,
    paired_area_contract: Option<paired_area::Contract>,
    rows: Vec<InputRow>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Held {
    schema: String,
    issue_sha256: String,
    fixture_id: String,
    owner: String,
    grid: Vec<Knot>,
    observed_tick: i64,
    same_path_qualified: bool,
    observed: Option<Vec<Fraction>>,
}
impl Plan {
    fn check(&self) -> Result<Family> {
        if self.schema != PLAN
            || ![&self.protocol_id, &self.fixture_id, &self.owner]
                .iter()
                .all(|s| canonical_shape_id(s))
            || !matches!(self.signal_unit.as_str(), "A" | "uA")
            || !(4..=MAX_KNOTS).contains(&self.grid.len())
            || self.grid.len() != self.rows.len()
        {
            return Err("invalid plan, current unit, or incomplete ordered curve".into());
        }
        check_signed_grid(&self.grid)?;
        let r: Vec<_> = self
            .rows
            .iter()
            .map(|k| Row {
                base: k.base,
                gain_loading: k.gain_loading,
                zero_loading: k.zero_loading,
                scale: k.scale,
            })
            .collect();
        Ok(Family::new(&self.support, &r, self.radius)?)
    }
    fn status(&self) -> &'static str {
        if !self.joint_path_qualified || !self.independent_support_qualified {
            "hold_unqualified_transfer"
        } else if !(self.design_frozen_tick <= self.inputs_ready_tick
            && self.inputs_ready_tick < self.issue_tick
            && self.issue_tick < self.sweep_start_tick
            && self.sweep_start_tick < self.sweep_end_tick
            && self.sweep_end_tick <= self.valid_through_tick)
        {
            "hold_ineligible_clock"
        } else {
            "issued"
        }
    }
}
fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn issue(p: &Plan, f: &Family, hash: &str) -> Value {
    let status = p.status();
    let issued = status == "issued";
    json!({"schema":ISSUE,"status":status,"plan_sha256":hash,"owner":p.owner,"fixture_id":p.fixture_id,
        "protocol_id":p.protocol_id, "grid":p.grid,"signal_unit":p.signal_unit,"issue_tick":p.issue_tick,
        "radius":if issued{Some(p.radius)}else{None},"support_cf":if issued{Some(f.support())}else{None},
        "projection_cf":if issued{Some(f.projections())}else{None},
        "semantics":"one_shared_gain_zero_per_curve_not_cartesian_projections"})
}
fn score(f: &Family, p: &Plan, hash: &str, h: Held) -> Result<Value> {
    if h.schema != HELD
        || h.issue_sha256 != hash
        || h.owner != p.owner
        || h.fixture_id != p.fixture_id
        || h.grid != p.grid
    {
        return Err(
            "held evidence must bind issued bytes, owner, fixture, and identical ordered grid"
                .into(),
        );
    }
    if h.observed_tick < p.sweep_end_tick {
        return Err("whole-curve observation precedes end of registered sweep".into());
    }
    if !h.same_path_qualified {
        return Ok(
            json!({"schema":SCORE,"status":"hold_held_path_unqualified","issue_sha256":hash,"joint_compatible":null,"separate_compatible":null}),
        );
    }
    let s = f.score(h.observed.as_deref().ok_or("missing held current vector")?)?;
    Ok(
        json!({"schema":SCORE,"status":"scored","owner":p.owner,"issue_sha256":hash,"required_radius_cf":s.required_radius_cf,
        "separate_required_radius_cf":s.separate_required_radius_cf, "optimal_support_cf":s.optimal_support_cf, "issued_support_cf":s.issued_support_cf,
        "witness_pair_cf":s.witness_pair_cf,"witness_center_cf":s.witness_center_cf,"observed_minus_center_cf":s.observed_minus_center_cf,
        "joint_compatible":s.joint_compatible,"separate_compatible":s.separate_compatible}),
    )
}
pub(super) fn run(cmd: &str, o: &HashMap<String, String>) -> Result<()> {
    if cmd == "predict-iv-window-drop" {
        return window_drop::run(o);
    }
    let scoring = cmd == "score-iv-curve-plane";
    if (!scoring && cmd != "issue-iv-curve-plane")
        || o.keys().any(|k| {
            k != "--input" && k != "--out" && (!scoring || (k != "--plan" && k != "--issue"))
        })
    {
        return Err("unknown curve-plane command or option".into());
    }
    let read = |k: &str| -> Result<Vec<u8>> {
        let p = Path::new(required(o, k)?);
        if !p.symlink_metadata()?.is_file() {
            return Err("expected regular input file".into());
        }
        read_frozen(p)
    };
    let raw = read(if scoring { "--plan" } else { "--input" })?;
    let p: Plan = serde_json::from_slice(&raw)?;
    let f = p.check()?;
    let i = issue(&p, &f, &sha(&raw));
    let result = if scoring {
        required(o, "--input")?;
        let before = read("--issue")?;
        if serde_json::to_vec(&i)? != before {
            return Err("issued bytes do not match deterministic replay of the frozen plan".into());
        }
        let ih = sha(&before);
        if p.status() != "issued" {
            json!({"schema":SCORE,"status":p.status(),"issue_sha256":ih,"joint_compatible":null,"separate_compatible":null})
        } else {
            score(&f, &p, &ih, serde_json::from_slice(&read("--input")?)?)?
        }
    } else {
        i
    };
    publish(
        Path::new(required(o, "--out")?),
        &serde_json::to_vec(&result)?,
    )
}
