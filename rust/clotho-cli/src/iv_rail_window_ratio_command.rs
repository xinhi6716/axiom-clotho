use super::*;
use clotho_core::{
    iv_affine_gain_target::Band,
    iv_curve_plane::rail_window_ratio::{ConditionalRatio, Witness, MAX_READ_KNOTS},
};
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    curve: Plan,
    windows: [[usize; 2]; 2],
    rails: Vec<Band>,
    registered_tick: i64,
    #[serde(default)]
    joint_residual_box_qualified: bool,
}
fn as_json(w: &Witness) -> Value {
    json!({"parameters_cf":w.parameters_cf,"curve_cf":w.curve_cf,"means_cf":w.means_cf})
}
pub(crate) fn run(o: &HashMap<String, String>) -> Result<()> {
    if o.keys().any(|k| !matches!(k.as_str(), "--input" | "--out")) {
        return Err("unknown rail/window ratio option".into());
    }
    let b = read_frozen(Path::new(required(o, "--input")?))?;
    let q: Query = serde_json::from_slice(&b)?;
    if q.schema != "clotho.iv-rail-window-ratio-query.v1" {
        return Err("invalid conditional ratio schema".into());
    }
    let f = q.curve.check()?;
    let mut v = json!({"schema":"clotho.iv-rail-window-ratio-issued.v1","query_sha256":sha(&b),"owner":q.curve.owner,
        "fixture_id":q.curve.fixture_id,"signal_unit":q.curve.signal_unit,"windows":q.windows,"status":null,"result":null,"diagnostic":null});
    if q.curve.status() != "issued" {
        v["status"] = json!(q.curve.status());
    } else if !q.joint_residual_box_qualified || q.registered_tick > q.curve.design_frozen_tick {
        v["status"] = json!("hold_unqualified_or_late_rail_window");
    } else {
        apply_ratio(&mut v, &f, &q.curve.grid, q.windows, &q.rails)?;
    }
    publish(Path::new(required(o, "--out")?), &serde_json::to_vec(&v)?)
}

/// Both entry points evaluate the very same affine family and rail constraints.
pub(crate) fn apply_ratio(
    v: &mut Value,
    f: &Family,
    grid: &[Knot],
    windows: [[usize; 2]; 2],
    rails: &[Band],
) -> Result<()> {
    check_windows(grid, windows)?;
    match f.rail_window_ratio(windows.map(|[l, r]| (l, r)), rails)? {
        ConditionalRatio::Empty => v["status"] = json!("hold_no_jointly_rail_feasible_curve"),
        ConditionalRatio::Nonpositive {
            denominator_cf,
            witness,
        } => {
            v["status"] = json!("hold_denominator_not_strictly_positive");
            v["diagnostic"] =
                json!({"denominator_cf":denominator_cf,"minimum_witness":as_json(&witness)});
        }
        ConditionalRatio::Issued {
            ratio_cf,
            denominator_cf,
            independent_window_ratio_cf,
            witnesses,
        } => {
            v["status"] = json!("issued");
            v["result"] = json!({"ratio_cf":ratio_cf,"denominator_cf":denominator_cf,
                    "independent_window_ratio_cf":independent_window_ratio_cf,"witnesses":witnesses.iter().map(as_json).collect::<Vec<_>>()});
        }
    }
    Ok(())
}

pub(crate) fn check_windows(grid: &[Knot], windows: [[usize; 2]; 2]) -> Result<()> {
    for [l, r] in windows {
        if l > r || r >= grid.len() || grid[l..=r].iter().any(|k| k.branch != grid[l].branch) {
            return Err("each inclusive read window must lie on one registered branch".into());
        }
    }
    let [[a, b], [c, d]] = windows;
    if !(b < c || d < a) || (b - a + 1) + (d - c + 1) > MAX_READ_KNOTS {
        return Err("require two disjoint read windows with at most 16 knots total".into());
    }
    Ok(())
}
