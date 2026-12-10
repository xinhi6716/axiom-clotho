//! Separate wire contract: a registered common error and signed probe loadings.
//! A baseline independent-pair packet must never silently acquire sharing.
use super::*;
use clotho_core::iv_calibrated_summary_region::pair_read::mixed::{
    plan_mixed, JoinedCert, JoinedWorld, MixedOutcome,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MixedProbe {
    id: String,
    voltage: Fraction,
    reference: Fraction,
    latent: Fraction,
    acquire_tick: i64,
    available_tick: i64,
    cost: u32,
    attainable: bool,
    common_loading: Fraction,
    error: Band,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MixedQuery {
    schema: String,
    case_id: String,
    independent_calibration_qualified: bool,
    shared_loading_law_qualified: bool,
    nondisturbing_route_qualified: bool,
    target_preregistered: bool,
    clock: Option<Time>,
    gain: Option<Band>,
    offset: Option<Band>,
    common_error: Option<Band>,
    calibration: Option<Vec<Prior>>,
    target: Option<Vec<TargetWire>>,
    probes: Option<Vec<MixedProbe>>,
    pairs: Option<Vec<ScheduleWire>>,
}
fn joined_world(w: JoinedWorld) -> Value {
    let mut z = world(w.base);
    z["common_error_cf"] = json!(w.common_error_cf);
    z["local_errors_cf"] = json!(w.local_errors_cf);
    z
}
fn joined_cert(c: JoinedCert) -> Value {
    json!({"width_cf":c.width_cf,"same_report_cf":c.same_report_cf,
        "low_world":joined_world(c.low_world),"high_world":joined_world(c.high_world)})
}
fn score(q: MixedQuery) -> Result<Value> {
    if q.schema != "clotho.iv-minimax-mixed-pair-query.v1" || !valid_id(&q.case_id) {
        return Err("invalid mixed minimax query".into());
    }
    let mut z = json!({"schema":"clotho.iv-minimax-mixed-pair-result.v1","case_id":q.case_id,
        "registered_count":q.pairs.as_ref().map(Vec::len),"status":null,"certificate":null});
    if !(q.independent_calibration_qualified
        && q.shared_loading_law_qualified
        && q.nondisturbing_route_qualified
        && q.target_preregistered)
    {
        z["status"] = json!("hold_unqualified");
        return Ok(z);
    }
    let (Some(c),Some(g),Some(b),Some(e),Some(r),Some(t),Some(p),Some(s))=
        (q.clock,q.gain,q.offset,q.common_error,q.calibration,q.target,q.probes,q.pairs)
        else {z["status"]=json!("hold_missing_input"); return Ok(z)};
    let r: Vec<_> = r.into_iter().map(Earlier::from).collect();
    let t: Vec<_> = t.into_iter().map(Target::from).collect();
    let s: Vec<_> = s.into_iter().map(Schedule::from).collect();
    let mut cs = Vec::new();
    let p: Vec<_> = p
        .into_iter()
        .map(|p| {
            cs.push(p.common_loading);
            Probe {
                id: p.id,
                voltage: p.voltage,
                reference: p.reference,
                latent: p.latent,
                acquire_tick: p.acquire_tick,
                available_tick: p.available_tick,
                cost: p.cost,
                attainable: p.attainable,
                error: p.error,
            }
        })
        .collect();
    match plan_mixed(
        Clock {
            registered_tick: c.registered_tick,
            issue_tick: c.issue_tick,
            target_tick: c.target_tick,
        },
        g,
        b,
        &r,
        &t,
        &p,
        &s,
        e,
        &cs,
    )? {
        MixedOutcome::TimingHold => z["status"] = json!("hold_timing"),
        MixedOutcome::Incompatible => z["status"] = json!("calibration_incompatible"),
        MixedOutcome::Scored(p) => {
            z["status"] = json!(if p.eligible_count == 0 {
                "hold_no_eligible"
            } else {
                "planned"
            });
            z["certificate"] = json!({"registered_count":p.pairs.len(),"eligible_count":p.eligible_count,
                "no_read":certificate(p.no_read),"best_ids":p.best_ids,"marginal_best_ids":p.marginal_best_ids,
                "latest_ids":p.latest_ids,"recommend_no_read":p.recommend_no_read,
                "pairs":p.pairs.into_iter().map(|r|json!({"id":r.id,"status":r.status,
                    "worst_case":r.worst_case.map(joined_cert),"single_widths_cf":r.single_widths_cf,
                    "independent_marginal_width_cf":r.independent_marginal_width_cf})).collect::<Vec<_>>()});
        }
    }
    Ok(z)
}
pub(crate) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("unexpected mixed minimax option".into());
    }
    let q = serde_json::from_slice(&read_frozen(Path::new(required(opts, "--input")?))?)?;
    create_file(
        Path::new(required(opts, "--out")?),
        &serde_json::to_vec(&score(q)?)?,
    )
}
