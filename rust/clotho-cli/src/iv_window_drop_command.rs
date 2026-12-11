//! Frozen window decision. No held-current option or fitting path.
use super::*;
use clotho_core::iv_curve_plane::window_drop::{Bounds, Witness, MAX_WINDOW};

const ACTION: &str = "clotho.iv-window-drop-action.v1";
const RESULT: &str = "clotho.iv-window-drop-prediction.v1";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Action {
    schema: String,
    plan_sha256: String,
    owner: String,
    fixture_id: String,
    window: [usize; 2],
    threshold: Fraction,
    comparison: String,
    registered_tick: i64,
    joint_residual_box_qualified: bool,
}
// Part of the raw immutable plan before the base curve is issued. Deliberately
// explicit, rather than trusting an action packet that can backdate its own clock.
#[derive(Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(crate) struct Contract {
    window: [usize; 2],
    threshold: Fraction,
    comparison: String,
    registered_tick: i64,
    joint_residual_box_qualified: bool,
}
impl Contract {
    fn agrees(&self, a: &Action) -> bool {
        self.window == a.window
            && self.threshold == a.threshold
            && self.comparison == a.comparison
            && self.registered_tick == a.registered_tick
            && self.joint_residual_box_qualified == a.joint_residual_box_qualified
    }
}
fn bounds(b: &Bounds) -> Value {
    json!({"bounds_cf":b.bounds_cf,"decision":b.decision})
}
fn witness(w: &Witness) -> Value {
    json!({"pair_cf":w.pair_cf,"currents_cf":w.currents_cf})
}

pub(super) fn run(o: &HashMap<String, String>) -> Result<()> {
    if o.keys()
        .any(|k| !matches!(k.as_str(), "--input" | "--plan" | "--issue" | "--out"))
    {
        return Err("unknown window-drop option".into());
    }
    let read = |k: &str| -> Result<Vec<u8>> {
        let path = Path::new(required(o, k)?);
        if !path.symlink_metadata()?.is_file() {
            return Err("expected regular input file".into());
        }
        read_frozen(path)
    };
    let raw = read("--plan")?;
    let ph = sha(&raw);
    let p: Plan = serde_json::from_slice(&raw)?;
    let f = p.check()?;
    let ib = read("--issue")?;
    if serde_json::to_vec(&issue(&p, &f, &ph))? != ib {
        return Err("issue bytes do not match frozen plan".into());
    }
    let ab = read("--input")?;
    let context = Context {
        plan_sha256: &ph,
        issue_sha256: &sha(&ib),
        owner: &p.owner,
        fixture_id: &p.fixture_id,
        signal_unit: &p.signal_unit,
        grid: &p.grid,
        issue_tick: p.issue_tick,
        design_frozen_tick: p.design_frozen_tick,
        status: p.status(),
        contract: p.window_drop_contract.as_ref(),
        // The legacy plan includes the external joint-box declaration in its contract.
        issuer_hard_box_qualified: true,
    };
    let j = evaluate(&context, Some(&f), &ab)?;
    publish(Path::new(required(o, "--out")?), &serde_json::to_vec(&j)?)
}

/// The caller must reconstruct the exact Family and byte-check its issue before
/// offering this view. No observed currents participate in an action decision.
pub(crate) struct Context<'a> {
    pub(crate) plan_sha256: &'a str,
    pub(crate) issue_sha256: &'a str,
    pub(crate) owner: &'a str,
    pub(crate) fixture_id: &'a str,
    pub(crate) signal_unit: &'a str,
    pub(crate) grid: &'a [Knot],
    pub(crate) issue_tick: i64,
    pub(crate) design_frozen_tick: i64,
    pub(crate) status: &'a str,
    pub(crate) contract: Option<&'a Contract>,
    pub(crate) issuer_hard_box_qualified: bool,
}

pub(crate) fn evaluate(p: &Context<'_>, f: Option<&Family>, ab: &[u8]) -> Result<Value> {
    let a: Action = serde_json::from_slice(ab)?;
    if a.schema != ACTION
        || a.plan_sha256 != p.plan_sha256
        || a.owner != p.owner
        || a.fixture_id != p.fixture_id
    {
        return Err("action must bind frozen plan, owner and fixture".into());
    }
    let [l, r] = a.window;
    if l >= r
        || r >= p.grid.len()
        || r - l >= MAX_WINDOW
        || p.grid[l..=r].iter().any(|k| k.branch != p.grid[l].branch)
    {
        return Err("window needs 2..9 consecutive ordered knots on one registered branch".into());
    }
    let strict = match a.comparison.as_str() {
        "gt" => true,
        "ge" => false,
        _ => return Err("comparison must be ge or gt".into()),
    };
    if a.threshold[0] <= 0 || a.threshold[1] <= 0 {
        return Err("threshold must be positive".into());
    }
    if let Some(c) = p.contract {
        if !c.agrees(&a) {
            return Err("action differs from the contract frozen into the issued plan".into());
        }
    }
    let status = if p.status != "issued" {
        p.status
    } else if p.contract.is_none() {
        "hold_action_not_bound"
    } else if a.registered_tick > p.design_frozen_tick {
        "hold_action_not_preregistered"
    } else if !a.joint_residual_box_qualified || !p.issuer_hard_box_qualified {
        "hold_uncertified_residual_box"
    } else {
        "predicted"
    };
    let mut j = json!({"schema":RESULT,"status":status,"plan_sha256":p.plan_sha256,"issue_sha256":p.issue_sha256,"action_sha256":sha(ab),
        "owner":p.owner,"fixture_id":p.fixture_id,"signal_unit":p.signal_unit,"issue_tick":p.issue_tick,
        "window":a.window,"branch":p.grid[l].branch,"threshold":a.threshold,"comparison":a.comparison,
        "joint":null,"independent_knots":null,"edges":null,"joint_witnesses":null});
    if status == "predicted" {
        let v = f
            .ok_or("issued family is unavailable")?
            .window_drop(l, r, a.threshold, strict)?;
        j["joint"] = bounds(&v.joint);
        j["independent_knots"] = bounds(&v.independent_knots);
        j["joint_witnesses"] = json!(v.joint_witnesses.iter().map(witness).collect::<Vec<_>>());
        j["edges"] = json!(v
            .edges_cf
            .iter()
            .enumerate()
            .map(|(k, b)| json!({"indices":[l+k,l+k+1],
            "bias_uv":[p.grid[l+k].bias_uv,p.grid[l+k+1].bias_uv],"bounds_cf":b}))
            .collect::<Vec<_>>());
    }
    Ok(j)
}
