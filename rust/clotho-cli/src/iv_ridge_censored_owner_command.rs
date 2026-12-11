//! Apply the conservative upper rank to complete curves predicted by a saved
//! Ridge model. A radius derived from lower limits is never a forecast.
use super::*;
use crate::iv_censored_owner_calibration_command as censor;

pub(crate) fn release(o: &HashMap<String, String>) -> Result<Value> {
    let mb = file(o, "--artifact")?;
    let pb = file(o, "--plan")?;
    let cb = file(o, "--calibration")?;
    let ks = file(o, "--cal-seal")?;
    let sb = file(o, "--cal-issued")?;
    let cqb = file(o, "--cal-query")?;
    let qb = file(o, "--input")?;
    for b in [&mb, &cqb, &qb] {
        safe_json(b)?;
    }
    let (p, r) = censor::replay(&pb, &cb, &ks)?;
    let cal: CalQ = serde_json::from_slice(&cqb)?;
    let q: Future = serde_json::from_slice(&qb)?;
    let model: Value = serde_json::from_slice(&mb)?;
    let spec = &model["spec"];
    if q.schema != "clotho.iv-paired-ridge-query.v1"
        || cal.schema != "clotho.iv-paired-ridge-cal-query.v1"
        || q.policy_id != p.policy_id
        || serde_json::to_vec(&r)? != sb
        || digest(&mb) != p.model_sha256
        || model["schema"] != "clotho.iv-complete-grid-ridge-model.v1"
        || model["training_owner_count"].as_u64() != Some(p.training_owners.len() as u64)
        || spec["protocol_id"] != p.protocol_id
        || spec["fixture_id"] != p.fixture_id
        || spec["grid"] != json!(p.grid)
        || spec["signal_unit"] != "A"
    {
        return Err(
            "censored model, plan, exact calibrated result, feature schema or policy mismatch"
                .into(),
        );
    }
    let (cids, fids) = checked_rosters(
        &mb,
        &model,
        spec,
        &p.training_owners,
        &p.calibration_owners,
        &q,
    )?;
    let mut cg = Grid::new();
    replay_modes(&mb, spec, &cal.queries, &p.modes, &cids, &mut cg)?;
    if cg.len() != p.centers.len() {
        return Err(
            "all planned centers, including censored owners, need prospective model inputs".into(),
        );
    }
    for c in &p.centers {
        let x = cg
            .get(&(c.owner.clone(), c.mode.clone()))
            .ok_or("missing protected calibration mode")?;
        if x.registered < p.registered_tick
            || x.issue != p.issue_tick
            || x.sweep != c.sweep_start_tick
            || !x.center.as_ref().map_or(false, |ys| {
                ys.iter()
                    .map(|y| y.to_bits())
                    .eq(c.predicted_a.iter().map(|y| y.to_bits()))
            })
        {
            return Err(
                "supplied calibration center was not the saved model's exact registered prediction"
                    .into(),
            );
        }
    }
    let mut fg = Grid::new();
    replay_modes(&mb, spec, &q.queries, &p.modes, &fids, &mut fg)?;
    let radius: Option<Exact> = serde_json::from_value(r["upper_radius_cf"].clone())?;
    let calibrated = r["status"] == "calibrated" && radius.is_some();
    let ready = r["ready_tick"]
        .as_i64()
        .ok_or("missing prior calibration ready tick")?;
    let mut owners = Vec::new();
    for id in &q.owners {
        let cols = p
            .modes
            .iter()
            .map(|m| fg.get(&(id.clone(), m.clone())))
            .collect::<Vec<_>>();
        let status = owner_status(&q, p.registered_tick, ready, calibrated, &cols);
        let issued = status == "eligible";
        let mut cells = Vec::new();
        for (mode, x) in p.modes.iter().zip(cols) {
            let center = if issued {
                x.and_then(|c| c.center.as_ref())
            } else {
                None
            };
            let band = center
                .zip(radius.as_ref())
                .map(|(c, u)| bands(c, &p.scales_a, u))
                .transpose()?;
            cells.push(json!({"mode":mode,"sweep_start_tick":x.map(|v|v.sweep),"curve_a":center,"upper_bands_a_cf":band}));
        }
        owners.push(json!({"owner":id,"status":status,"upper_issued":issued,"modes":cells}));
    }
    Ok(
        json!({"schema":"clotho.iv-ridge-censored-owner-issued.v1","artifact_sha256":digest(&mb),"plan_sha256":digest(&pb),
        "calibration_sha256":digest(&cb),"cal_seal_sha256":digest(&ks),"cal_issued_sha256":digest(&sb),
        "cal_query_sha256":digest(&cqb),"input_sha256":digest(&qb),"protocol_id":p.protocol_id,"fixture_id":p.fixture_id,
        "policy_id":p.policy_id,"signal_unit":"A","grid":p.grid,"repeat_ids":p.repeat_ids,"modes":p.modes,
        "scales_a":p.scales_a,"issue_tick":q.issue_tick,"calibration_status":r["status"],"order_rank":r["order_rank"],
        "lower_radius_diagnostic_cf":r["lower_radius_diagnostic_cf"],"upper_radius_cf":r["upper_radius_cf"],
        "scope":"Upper band only, simultaneously for registered modes, repeats and knots of a numerical whole owner under the frozen exchangeable policy. Lower radius is a calibration diagnostic, never a band.",
        "rows":owners}),
    )
}
pub(crate) fn run(o: &HashMap<String, String>) -> Result<()> {
    if o.keys().any(|k| {
        !matches!(
            k.as_str(),
            "--artifact"
                | "--plan"
                | "--calibration"
                | "--cal-seal"
                | "--cal-issued"
                | "--cal-query"
                | "--input"
                | "--out"
        )
    }) {
        return Err("unsupported censored Ridge option".into());
    }
    let b = serde_json::to_vec(&release(o)?)?;
    if b.len() > 1024 * 1024 {
        return Err("censored issue exceeds scoreable 1 MiB limit".into());
    }
    publish(Path::new(required(o, "--out")?), &b)
}
