use super::*;
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    curve: Plan,
    windows: [[usize; 2]; 2],
    registered_tick: i64,
    joint_residual_box_qualified: bool,
}
pub(crate) fn run(o: &HashMap<String, String>) -> Result<()> {
    if o.keys().any(|k| !matches!(k.as_str(), "--input" | "--out")) {
        return Err("unknown read ratio option".into());
    }
    let b = read_frozen(Path::new(required(o, "--input")?))?;
    let q: Query = serde_json::from_slice(&b)?;
    if q.schema != "clotho.iv-window-read-ratio-query.v1" {
        return Err("invalid read ratio schema".into());
    }
    let f = q.curve.check()?;
    let mut v = json!({"schema":"clotho.iv-window-read-ratio-issued.v1","query_sha256":sha(&b),"owner":q.curve.owner,"window":q.windows,"status":null,"result":null});
    if q.curve.status() != "issued" {
        v["status"] = json!(q.curve.status());
    } else if !q.joint_residual_box_qualified || q.registered_tick > q.curve.design_frozen_tick {
        v["status"] = json!("hold_unqualified_or_late_windows");
    } else {
        let [a, c] = q.windows;
        for [l, r] in [a, c] {
            if l > r
                || r >= q.curve.grid.len()
                || q.curve.grid[l..=r]
                    .iter()
                    .any(|k| k.branch != q.curve.grid[l].branch)
            {
                return Err("each read window must stay inside one registered branch".into());
            }
        }
        match f.window_read_ratio([(a[0], a[1]), (c[0], c[1])])? {
            None => v["status"] = json!("hold_denominator_not_strictly_positive"),
            Some(r) => {
                v["status"] = json!("issued");
                v["result"] = json!({"ratio_cf":r.ratio_cf,"separate_ratio_cf":r.separate_cf,
                    "denominator_cf":r.denominator_cf,"witnesses_cf":r.witnesses_cf});
            }
        }
    }
    publish(Path::new(required(o, "--out")?), &serde_json::to_vec(&v)?)
}
