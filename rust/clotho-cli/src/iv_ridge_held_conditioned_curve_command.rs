//! Score a later acquired whole trajectory against precisely one achieved mode.
//! No observed held responses participate in producing or selecting a forecast.
use super::*;
#[path = "iv_held_current_meter_command.rs"]
mod meter;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Receipt {
    schema: String,
    forecast_sha256: String,
    error_contract_sha256: Option<String>,
    clock_id: Option<String>,
    available_tick: Option<i64>,
    #[serde(default)]
    independently_attested_before_sweep: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct HeldCurve {
    schema: String,
    publication_sha256: String,
    forecast_sha256: String,
    owner: String,
    protocol_id: String,
    fixture_id: String,
    clock_id: Option<String>,
    mode_id: Option<String>,
    grid: Option<Vec<Knot>>,
    ticks: Option<Vec<i64>>,
    tick_ns: Option<Fraction>,
    signal_unit: String,
    observed_a: Option<Vec<Option<Fraction>>>,
    received_tick: Option<i64>,
    #[serde(default)]
    actual_voltage_clock_and_same_path_qualified: bool,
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
                | "--evidence"
                | "--forecast"
                | "--receipt"
                | "--error-contract"
                | "--held"
                | "--out"
        )
    }) {
        return Err("unexpected held conditioned curve score option".into());
    }
    let (p, forecast, family, atoms) = replay(o)?;
    let raw = frozen(o, "--forecast")?;
    if serde_json::to_vec(&forecast)? != raw {
        return Err("conditioned forecast bytes differ from canonical replay".into());
    }
    let digest = hash(&raw);
    let receipt_raw = frozen(o, "--receipt")?;
    let receipt_hash = hash(&receipt_raw);
    let r: Receipt = serde_json::from_slice(&receipt_raw)?;
    if r.forecast_sha256 != digest {
        return Err("publication forecast digest mismatch".into());
    }
    let meter = if o.contains_key("--error-contract") {
        let source = frozen(o, "--error-contract")?;
        let d = hash(&source);
        if r.schema != "clotho.iv-conditioned-curve-error-publication.v1"
            || r.error_contract_sha256.as_ref() != Some(&d)
        {
            return Err("wrong error-contract publication schema or digest".into());
        }
        Some((d, serde_json::from_slice::<meter::Contract>(&source)?))
    } else {
        if r.schema != "clotho.iv-conditioned-curve-publication.v1"
            || r.error_contract_sha256.is_some()
        {
            return Err("point scoring cannot consume an error-contract publication".into());
        }
        None
    };
    let mut out = json!({"schema":"clotho.iv-ridge-conditioned-curve-score.v1","status":forecast["status"],
        "owner":p.owner,"spec":p.spec,"forecast_sha256":digest,"publication_sha256":receipt_hash,
        "issue_sha256":forecast["issue_sha256"],"evidence_sha256":forecast["evidence_sha256"],
        "held_sha256":null,"mode_id":null,"metric":"linf_signed_current_A","result":null});
    if let Some((d, _)) = &meter {
        out["schema"] = json!("clotho.iv-ridge-conditioned-curve-error-score.v1");
        out["error_contract_sha256"] = json!(d);
        out["metric"] = json!("linf_between_forecast_and_possible_true_current_sets_A");
    }
    if forecast["status"] == "issued" {
        let f = family.ok_or("issued conditioned family missing")?;
        let m = p
            .timing_modes
            .as_ref()
            .ok_or("issued mode schedule missing")?;
        if !r.independently_attested_before_sweep
            || r.clock_id.is_none()
            || r.clock_id != m.time_support.clock_id
            || !matches!(r.available_tick,Some(t) if p.issue_tick<=t && t<p.sweep_start_tick)
        {
            out["status"] = json!("hold_unverified_pre_sweep_publication");
        } else if let Some(reason) = meter
            .as_ref()
            .map(|(_, x)| x.hold(&p, &r.clock_id))
            .transpose()?
            .flatten()
        {
            out["status"] = json!(reason);
        } else {
            let hraw = frozen(o, "--held")?;
            let h: HeldCurve = serde_json::from_slice(&hraw)?;
            if h.schema != "clotho.iv-conditioned-curve-held.v1"
                || h.publication_sha256 != receipt_hash
                || h.forecast_sha256 != digest
            {
                return Err("wrong held schema or frozen publication binding".into());
            }
            out["held_sha256"] = json!(hash(&hraw));
            let mode = m
                .time_support
                .schedules
                .iter()
                .position(|s| Some(s.id.as_str()) == h.mode_id.as_deref());
            if h.protocol_id != p.spec.protocol_id
                || h.fixture_id != p.spec.fixture_id
                || h.owner != p.owner
                || h.signal_unit != "A"
                || h.grid.as_ref() != Some(&p.spec.grid)
                || !h.actual_voltage_clock_and_same_path_qualified
            {
                out["status"] = json!("hold_unmatched_achieved_grid_route_or_owner");
            } else if mode.is_none()
                || h.clock_id != r.clock_id
                || h.tick_ns != Some(m.time_support.tick_ns)
                || !matches!(h.received_tick,Some(t) if t>=p.sweep_end_tick)
            {
                out["status"] = json!("hold_unmatched_actual_clock_or_receipt");
            } else {
                let i = mode.ok_or("missing declared clock mode")?;
                let s = &m.time_support.schedules[i];
                if h.ticks.as_ref() != Some(&s.ticks) {
                    out["status"] = json!("hold_unmatched_actual_clock_or_receipt");
                } else if let Some(obs) = h
                    .observed_a
                    .filter(|v| v.len() == p.spec.grid.len())
                    .and_then(|v| v.into_iter().collect::<Option<Vec<_>>>())
                {
                    out["status"] = json!("scored");
                    out["mode_id"] = json!(s.id);
                    let mode_atoms = atoms.get(i).ok_or("missing prior mode atoms")?;
                    if let Some((_, x)) = &meter {
                        out["result"] = x.score(&f, mode_atoms, &obs)?;
                    } else {
                        let grid = p
                            .spec
                            .grid
                            .iter()
                            .zip(&s.ticks)
                            .map(|(k, t)| (k.bias_uv, *t))
                            .collect::<Vec<_>>();
                        let z = f.score_conditioned_curve(
                            &grid,
                            m.time_support.tick_ns,
                            mode_atoms,
                            &obs,
                        )?;
                        out["result"] = json!({"distance_a_cf":z.distance_a_cf,"marginal_distance_a_cf":z.marginal_distance_a_cf,
                        "nearest_currents_a_cf":z.nearest_currents_a_cf,"held_minus_nearest_a_cf":z.held_minus_nearest_a_cf,
                        "atom_weights_cf":z.atom_weights_cf,"separating_normal_cf":z.separating_normal_cf,
                        "observed_work_charge_cf":z.observed_work_charge_cf,"work_charge_compatible":z.work_charge_compatible,
                        "curve_compatible":z.curve_compatible});
                    }
                } else {
                    out["status"] = json!("hold_incomplete_signed_current_trajectory");
                }
            }
        }
    }
    publish(Path::new(required(o, "--out")?), &serde_json::to_vec(&out)?)
}
