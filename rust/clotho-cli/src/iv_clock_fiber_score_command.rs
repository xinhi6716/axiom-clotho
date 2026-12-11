//! Blind publication check first; only then read the matching held sweep.
use super::*;
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Seal {
    schema: String,
    forecast_sha256: String,
    owner_id: String,
    sweep_id: String,
    recorded_tick: Option<i64>,
    independent_pre_sweep_publication_qualified: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Held {
    schema: String,
    forecast_sha256: String,
    owner_id: String,
    sweep_id: String,
    path_id: String,
    clock_id: String,
    grid: Vec<Knot>,
    actual_start_tick: Option<i64>,
    released_tick: Option<i64>,
    matched_complete_sweep_qualified: bool,
    curve_a: Option<Vec<Option<Fraction>>>,
}
pub(crate) fn run(o: &HashMap<String, String>) -> Result<()> {
    if o.keys().any(|k| {
        !matches!(
            k.as_str(),
            "--plan"
                | "--design"
                | "--input"
                | "--receipt"
                | "--forecast"
                | "--publication"
                | "--held"
                | "--out"
        )
    }) {
        return Err("unknown clock-fiber score option".into());
    }
    let (v, maybe) = conditioned(o)?;
    let fb = load(o, "--forecast")?;
    if serde_json::to_vec(&v)? != fb {
        return Err("not the canonical pre-sweep clock-fiber forecast".into());
    }
    let digest = sha(&fb);
    let raw = load(o, "--publication")?;
    let s: Seal = serde_json::from_slice(&raw)?;
    if s.schema != "clotho.iv-clock-fiber-publication.v1" || s.forecast_sha256 != digest {
        return Err("forecast does not match independent publication bytes".into());
    }
    let mut out = json!({"schema":"clotho.iv-clock-fiber-curve-score.v1","forecast_sha256":digest,"publication_sha256":sha(&raw),"held_sha256":null,
        "owner_id":v["owner_id"],"sweep_id":v["sweep_id"],"path_id":v["path_id"],"clock_id":v["clock_id"],"status":v["status"],"result":null});
    if v["status"] == "issued" {
        let at = v["as_of_tick"].as_i64().ok_or("no as-of tick")?;
        let start = v["target_tick"].as_i64().ok_or("no planned target")?;
        if !s.independent_pre_sweep_publication_qualified
            || !matches!(s.recorded_tick, Some(k) if at<=k && k<start)
            || v["owner_id"] != s.owner_id
            || v["sweep_id"] != s.sweep_id
        {
            out["status"] = json!("hold_no_independent_prior_forecast");
        } else {
            let raw = load(o, "--held")?;
            let h: Held = serde_json::from_slice(&raw)?;
            out["held_sha256"] = json!(sha(&raw));
            if h.schema != "clotho.iv-clock-fiber-held.v1" || h.forecast_sha256 != digest {
                return Err("held packet is not bound to the published forecast".into());
            }
            if v["owner_id"] != h.owner_id
                || v["sweep_id"] != h.sweep_id
                || v["path_id"] != h.path_id
                || v["clock_id"] != h.clock_id
                || v["grid"] != json!(h.grid)
                || !h.matched_complete_sweep_qualified
                || h.actual_start_tick != Some(start)
                || !matches!(h.released_tick,Some(k) if start<k)
            {
                out["status"] = json!("hold_unmatched_actual_complete_sweep");
            } else if let Some(y) = h
                .curve_a
                .filter(|x| x.len() == h.grid.len())
                .and_then(|x| x.into_iter().collect::<Option<Vec<_>>>())
            {
                let z = maybe
                    .ok_or("issued forecast missing geometry")?
                    .score_held(&y)?;
                out["status"] = json!("scored");
                out["result"] = json!({"distance_a_cf":z.distance_a_cf,"best_mode_index":z.best_mode,"compatible":z.compatible,
                 "modes":z.modes.iter().enumerate().map(|(i,m)|m.as_ref().map(|x|json!({
                     "id":v["result"]["modes"][i]["id"],"distance_a_cf":x.score.distance_a_cf,"compatible":x.score.intersects,
                     "nearest_a_cf":x.score.nearest_forecast_a_cf,"generator_weights_cf":x.score.forecast_weights_cf,
                     "original_vertex_weights_cf":x.original_weights_cf,"lag_ticks_cf":x.lag_ticks_cf,
                     "separating_normal_cf":x.score.separating_normal_cf}))).collect::<Vec<_>>()});
            } else {
                out["status"] = json!("hold_incomplete_signed_trajectory");
            }
        }
    }
    publish(Path::new(required(o, "--out")?), &serde_json::to_vec(&out)?)
}
