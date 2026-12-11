use super::*;
pub(crate) fn run(o: &HashMap<String, String>) -> Result<()> {
    if o.keys().any(|k| !matches!(k.as_str(), "--input" | "--out")) {
        return Err("unknown work-charge envelope option".into());
    }
    let raw = read_frozen(Path::new(required(o, "--input")?))?;
    let q: Query = serde_json::from_slice(&raw)?;
    let id = |s: &str| {
        !s.is_empty()
            && s.len() <= 64
            && s.bytes()
                .all(|x| x.is_ascii_alphanumeric() || b"._-".contains(&x))
    };
    if q.schema != "clotho.iv-work-charge-envelope-query.v1"
        || !id(&q.owner)
        || !id(&q.route)
        || !id(&q.clock)
        || !matches!(q.signal_unit.as_str(), "A" | "uA")
        || q.grid.len() != q.rows.len()
        || !(4..=64).contains(&q.rows.len())
    {
        return Err("invalid work-charge envelope, owner, units, or grid".into());
    }
    check_signed_grid(&q.grid)?;
    let mut v = json!({"schema":"clotho.iv-work-charge-envelope-issued.v1","query_sha256":format!("{:x}",Sha256::digest(&raw)),
      "owner":q.owner,"route":q.route,"clock":q.clock,"signal_unit":q.signal_unit,"issue_tick":q.issue_tick,
      "grid":q.grid,"ticks":q.rows.iter().map(|r|r.tick).collect::<Vec<_>>(),"status":null,"vertices":null});
    if !q.same_path_and_residual_box_qualified || !q.linear_segments_and_achieved_schedule_qualified
    {
        v["status"] = json!("hold_unqualified_family_or_schedule");
    } else if !(q.frozen_tick <= q.support_ready_tick
        && q.support_ready_tick < q.issue_tick
        && q.rows.iter().all(|r| q.issue_tick < r.tick))
    {
        v["status"] = json!("hold_ineligible_chronology");
    } else {
        let rows = q
            .rows
            .into_iter()
            .zip(q.grid)
            .map(|(r, k)| ModelKnot {
                bias_uv: k.bias_uv,
                tick: r.tick,
                origin: r.origin,
                gain_loading: r.gain_loading,
                zero_loading: r.zero_loading,
                residual_radius: r.residual_radius,
            })
            .collect::<Vec<_>>();
        let r = clotho_core::iv_work_charge::envelope(
            &q.support,
            &rows,
            q.tick_ns,
            q.signal_unit == "uA",
        )?;
        v["status"] = json!("issued");
        v["vertices"] = json!(r
            .iter()
            .map(
                |x| json!({"work_charge_cf":x.work_charge_cf,"gain_zero_cf":x.gain_zero_cf,
            "currents_cf":x.currents_cf})
            )
            .collect::<Vec<_>>());
    }
    publish(Path::new(required(o, "--out")?), &serde_json::to_vec(&v)?)
}
