//! As-of issuance from the two physical acquisition operators. This entry
//! point takes no target label or target reading (not even in HOLD). Numeric
//! read payloads are interpreted only after the complete clock/window gate.
use super::iv_curvature_aperture_command::WireWindow;
use super::{
    create_file,
    iv_discrete_peano_command::sha,
    iv_square_transfer_command::valid_id,
    iv_three_point_curvature_command::{canonical_query_bytes, number, RawValue},
    required, Result,
};
use clotho_core::{
    iv_curvature_aperture::{AcquisitionWindow, ApertureClock},
    iv_discrete_peano_contrast::{contrast_hold, issue_discrete_contrast, DiscreteContrast},
};
use serde::{de::DeserializeOwned, Deserialize};
use serde_json::{json, Value};
use std::{collections::HashMap, fs::File, io::Read, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    case_id: String,
    signal_unit: String,
    issue_at_s: Box<RawValue>,
    operators_available_at_s: Option<Box<RawValue>>,
    bounds_available_at_s: Option<Box<RawValue>>,
    received_at_s: [Option<Box<RawValue>>; 2],
    qualified_clock: bool,
    ordered_ties: bool,
    operators_qualified: bool,
    independent_bounds_qualified: bool,
    windows: Option<Box<RawValue>>,
    curvature_cap: Option<Box<RawValue>>,
    readings: Option<Box<RawValue>>,
    errors: Option<Box<RawValue>>,
}
fn parse<T: DeserializeOwned>(v: Option<Box<RawValue>>) -> Result<Option<T>> {
    Ok(v.map(|raw| serde_json::from_value(*raw)).transpose()?)
}
fn complete<T>(xs: Option<[Option<T>; 2]>) -> Option<[T; 2]> {
    let [a, b] = xs?;
    Some([a?, b?])
}
fn compute(q: Query) -> Result<(Value, DiscreteContrast)> {
    if q.schema != "clotho.iv-discrete-peano-contrast-query.v1"
        || !valid_id(&q.case_id)
        || !matches!(q.signal_unit.as_str(), "A" | "V")
    {
        return Err("expected finite-aperture Peano query, case ID and signal unit A or V".into());
    }
    let [early, recent] = q.received_at_s;
    let clk = ApertureClock {
        issue_at_s: number(&q.issue_at_s)?,
        operators_available_at_s: q
            .operators_available_at_s
            .as_deref()
            .map(number)
            .transpose()?,
        bounds_available_at_s: q.bounds_available_at_s.as_deref().map(number).transpose()?,
        received_at_s: [
            early.as_deref().map(number).transpose()?,
            recent.as_deref().map(number).transpose()?,
        ],
        qualified_clock: q.qualified_clock,
        ordered_ties: q.ordered_ties,
        operators_qualified: q.operators_qualified,
        independent_bounds_qualified: q.independent_bounds_qualified,
    };
    let ws = if clk.metadata_hold()?.is_none() {
        parse::<[WireWindow; 4]>(q.windows)?.map(|x| x.map(WireWindow::into_core))
    } else {
        None
    };
    let authorized = match &ws {
        Some(w) => contrast_hold(&clk, w)?.is_none(),
        None => false,
    };
    let forecast = if authorized {
        issue_discrete_contrast(
            &clk,
            ws.as_ref(),
            parse(q.curvature_cap)?,
            complete(parse::<[Option<f64>; 2]>(q.readings)?),
            complete(parse::<[Option<[f64; 2]>; 2]>(q.errors)?),
        )?
    } else {
        issue_discrete_contrast(&clk, ws.as_ref(), None, None, None)?
    };
    Ok((
        json!({"schema":"clotho.iv-discrete-peano-contrast-issued.v1","case_id":q.case_id,"signal_unit":q.signal_unit,
        "issue_at_s":clk.issue_at_s,"status":forecast.status,
        "kernel_area_cf":forecast.kernel_area_cf,"support_cf":forecast.support_cf,"endpoints_included":forecast.endpoints_included,
        "independent_difference_cf":forecast.independent_difference_cf,
        "independent_endpoints_included":forecast.independent_endpoints_included,
        "strict_width_gain":forecast.strict_width_gain,
        "scope":"Sharp conditional support for the later minus earlier future finite-atom acquisition means on one qualified C2 trace. Kernel areas are [signed, absolute]. Error bands are past report minus latent means. The independent comparator subtracts two individually sharp marginals with the same inputs but independent witness paths. Exact coordinates use [negative,[binary continued-fraction terms]]. Endpoint bits indicate actual C2 attainment, not statistical coverage. No future observations accepted."}),
        forecast,
    ))
}

#[cfg(test)]
fn issue(q: Query) -> Result<Value> {
    Ok(compute(q)?.0)
}

pub(super) const BOUND: &str = "clotho.iv-discrete-peano-contrast-issued.v2";
pub(super) const LEGACY: &str = "clotho.iv-discrete-peano-contrast-issued.v1";

#[derive(Deserialize)]
struct Registration {
    windows: [WireWindow; 4],
    ordered_ties: bool,
}
pub(super) struct Replay {
    pub document: Value,
    pub forecast: DiscreteContrast,
    pub targets: Option<([AcquisitionWindow; 2], bool)>,
}

/// Read original bytes even when a deferred numerical field is out of range.
/// The canonical guard/parser will decode only qualified evidence. Query
/// commitments are over original bytes, never their sanitizer projection.
pub(super) fn raw(path: &Path) -> Result<Vec<u8>> {
    const MAX: u64 = 1024 * 1024;
    if !path.metadata()?.is_file() {
        return Err("contrast packet must be a regular file".into());
    }
    let f = File::open(path)?;
    if !f.metadata()?.is_file() {
        return Err("contrast packet must be a regular file".into());
    }
    let mut b = Vec::new();
    f.take(MAX + 1).read_to_end(&mut b)?;
    if b.len() as u64 > MAX {
        return Err("contrast packet exceeds 1 MiB".into());
    }
    Ok(b)
}

pub(super) fn replay(bytes: &[u8], bind: bool) -> Result<Replay> {
    let json = canonical_query_bytes(bytes)?;
    let (mut document, forecast) = compute(serde_json::from_slice(&json)?)?;
    let mut targets = None;
    if bind {
        document["schema"] = json!(BOUND);
        document["query_sha256"] = if forecast.status == "issued" {
            // Typed replay rejects duplicate nested window fields that
            // values deferred by the issuer could otherwise collapse.
            let registration: Registration = serde_json::from_slice(&json)?;
            let [_, _, early, late] = registration.windows;
            targets = Some((
                [early.into_core(), late.into_core()],
                registration.ordered_ties,
            ));
            json!(sha(bytes))
        } else {
            Value::Null
        };
    }
    Ok(Replay {
        document,
        forecast,
        targets,
    })
}

pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts
        .keys()
        .any(|k| !matches!(k.as_str(), "--input" | "--out" | "--bind-query"))
    {
        return Err("unexpected finite-aperture Peano option".into());
    }
    let bind = match opts.get("--bind-query").map(String::as_str) {
        None | Some("false") => false,
        Some("true") => true,
        _ => return Err("--bind-query expects true or false".into()),
    };
    let q = raw(Path::new(required(opts, "--input")?))?;
    let bytes = serde_json::to_vec(&replay(&q, bind)?.document)?;
    create_file(Path::new(required(opts, "--out")?), &bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn go(x: Value) -> Result<Value> {
        issue(serde_json::from_slice(&serde_json::to_vec(&x)?)?)
    }
    #[test]
    fn all_readings_are_past_targets_registered_and_bad_clock_never_echoes_payload() {
        let mut q = json!({"schema":"clotho.iv-discrete-peano-contrast-query.v1","case_id":"joint","signal_unit":"A",
        "issue_at_s":0.5,"operators_available_at_s":-2.,"bounds_available_at_s":-2.,"received_at_s":[-0.75,0.25],
        "qualified_clock":true,"ordered_ties":true,"operators_qualified":true,"independent_bounds_qualified":true,
        "windows":[{"kind":"point","at_s":-1},{"kind":"point","at_s":0},{"kind":"point","at_s":1},{"kind":"point","at_s":2}],
        "curvature_cap":1,"readings":[0,0],"errors":[[0,0],[0,0]]});
        assert_eq!(go(q.clone()).unwrap()["strict_width_gain"], true);
        q["future_reading"] = json!(1);
        assert!(go(q.clone()).is_err());
        q.as_object_mut().unwrap().remove("future_reading");
        q["received_at_s"][1] = json!(0.75);
        let held = go(q.clone()).unwrap();
        assert_eq!(held["status"], "missing_or_late_receipt");
        assert!(held["support_cf"].is_null());
        q["windows"] = json!("not available");
        q["readings"] = json!({"not available":123});
        assert_eq!(go(q).unwrap(), held);
        let raw = r#"{"schema":"clotho.iv-discrete-peano-contrast-query.v1","case_id":"joint","signal_unit":"A",
        "issue_at_s":0.5,"operators_available_at_s":-2,"bounds_available_at_s":-2,"received_at_s":[-0.75,0.75],
        "qualified_clock":true,"ordered_ties":true,"operators_qualified":true,"independent_bounds_qualified":true,
        "windows":1e999,"curvature_cap":1e999,"readings":[1e999,1e-999],"errors":1e999}"#;
        let bytes =
            super::super::iv_three_point_curvature_command::canonical_query_bytes(raw.as_bytes())
                .unwrap();
        assert_eq!(
            issue(serde_json::from_slice(&bytes).unwrap()).unwrap(),
            held
        );
    }
}
