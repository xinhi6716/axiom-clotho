//! A registered fifth-point slot: canonical issue, separate external seal,
//! independent physical arrival and result-availability windows.
use super::{
    create_file,
    iv_square_transfer_command::valid_id,
    iv_three_point_curvature_command::{canonical_query_bytes, read_bounded_bytes},
    required, Result,
};
use clotho_core::iv_sealed_affine_fifth::{predict, Support};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeSet, HashMap},
    path::Path,
};

const QUERY: &str = "clotho.iv-sealed-affine-fifth-query.v1";
const ISSUED: &str = "clotho.iv-sealed-affine-fifth-issued.v1";
const SEAL: &str = "clotho.iv-sealed-affine-fifth-seal.v1";
const OBSERVED: &str = "clotho.iv-sealed-affine-fifth-observed.v1";
const SCORED: &str = "clotho.iv-sealed-affine-fifth-scored.v1";
type W = [i64; 2];

#[derive(Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Identity {
    device: String,
    route: String,
    plane: String,
    preparation: String,
    point_operator: String,
    grid_clock: String,
    receipt_clock: String,
    unit: String,
}
impl Identity {
    fn valid(&self) -> bool {
        [
            &self.device,
            &self.route,
            &self.plane,
            &self.preparation,
            &self.point_operator,
            &self.grid_clock,
            &self.receipt_clock,
        ]
        .iter()
        .all(|x| valid_id(x))
            && matches!(self.unit.as_str(), "A" | "V")
    }
}
#[derive(Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Target {
    id: String,
    grid_tick: i64,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Past {
    id: String,
    grid_tick: i64,
    acquisition: Option<W>,
    available: Option<W>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Calibration {
    id: String,
    available: Option<W>,
    independent_qualified: bool,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    slot_id: String,
    identity: Identity,
    prefix_qualified: bool,
    calibration: Calibration,
    prefix: [Past; 4],
    target: Target,
    readings: Option<Value>,
    rate_band: Option<Value>,
    fourth_error: Option<Value>,
    fifth_error: Option<Value>,
}
#[derive(Deserialize)]
struct Reissue {
    schema: String,
    query: Query,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Seal {
    schema: String,
    slot_id: String,
    receipt_clock: String,
    prediction_sha256: String,
    issue_window: Option<W>,
    unique_external_slot_qualified: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Held {
    schema: String,
    slot_id: String,
    identity: Identity,
    target: Target,
    acquisition: Option<W>,
    available: Option<W>,
    qualified: bool,
    reported_band: Option<Value>,
}
fn ordered(x: Option<W>) -> Result<()> {
    if x.is_some_and(|[a, b]| a > b) {
        Err("Reversed clock enclosure".into())
    } else {
        Ok(())
    }
}
fn before(x: Option<W>, y: Option<W>) -> bool {
    matches!((x,y),(Some(a),Some(b)) if a[1]<b[0])
}
impl Query {
    fn support(&self) -> Result<(&'static str, Option<Support>)> {
        if self.schema != QUERY
            || !valid_id(&self.slot_id)
            || !self.identity.valid()
            || !valid_id(&self.calibration.id)
            || !valid_id(&self.target.id)
            || self.prefix.iter().any(|p| !valid_id(&p.id))
        {
            return Err("Invalid query schema, identity, slot, unit or point ID".into());
        }
        let mut ids = BTreeSet::new();
        ids.insert(self.target.id.as_str());
        if self.prefix.iter().any(|p| !ids.insert(p.id.as_str())) {
            return Err("Duplicate prefix or target ID in a single trial".into());
        }
        if !self.prefix_qualified {
            return Ok(("hold_unqualified_prefix", None));
        }
        if self.identity.point_operator != "instantaneous" {
            return Ok(("hold_nonpoint_operator", None));
        }
        let times: [i64; 5] = [
            self.prefix[0].grid_tick,
            self.prefix[1].grid_tick,
            self.prefix[2].grid_tick,
            self.prefix[3].grid_tick,
            self.target.grid_tick,
        ];
        let step = i128::from(times[1]) - i128::from(times[0]);
        if step <= 0
            || times
                .windows(2)
                .any(|x| i128::from(x[1]) - i128::from(x[0]) != step)
        {
            return Ok(("hold_grid", None));
        }
        for p in &self.prefix {
            ordered(p.acquisition)?;
            ordered(p.available)?
        }
        if self
            .prefix
            .iter()
            .any(|p| !before(p.acquisition, p.available))
            || self
                .prefix
                .windows(2)
                .any(|p| !before(p[0].acquisition, p[1].acquisition))
        {
            return Ok(("hold_prefix_chronology", None));
        }
        ordered(self.calibration.available)?;
        if !self.calibration.independent_qualified
            || !before(self.calibration.available, self.prefix[0].acquisition)
        {
            return Ok(("hold_prior", None));
        }
        let (Some(y),Some(r),Some(e3),Some(e4))=(&self.readings,&self.rate_band,&self.fourth_error,&self.fifth_error)
            else {return Ok(("hold_missing_model_inputs",None))};
        let s = predict(
            serde_json::from_value(y.clone())?,
            serde_json::from_value(r.clone())?,
            serde_json::from_value(e3.clone())?,
            serde_json::from_value(e4.clone())?,
        )?;
        Ok((
            if s.is_some() {
                "issued"
            } else {
                "prefix_incompatible"
            },
            s,
        ))
    }
    fn build(&self) -> Result<(Vec<u8>, Option<Support>)> {
        let (status, s) = self.support()?;
        let result=s.as_ref().map(|p|json!({"reported_band_cf":p.reported_cf(),"fitted_rate_band_cf":p.rate_cf(),
            "true_fourth_band_cf":p.fourth_cf(),"affine_only":p.affine_only,"endpoints_attained":true}));
        let mut query = serde_json::to_value(self)?;
        if status.starts_with("hold_") {
            for field in ["readings", "rate_band", "fourth_error", "fifth_error"] {
                query[field] = Value::Null;
            }
        }
        Ok((
            serde_json::to_vec(
                &json!({"schema":ISSUED,"status":status,"query":query,"result":result}),
            )?,
            s,
        ))
    }
}
fn read(name: &str, opts: &HashMap<String, String>) -> Result<Vec<u8>> {
    read_bounded_bytes(Path::new(required(opts, name)?))
}
fn scoring(opts: &HashMap<String, String>) -> Result<Vec<u8>> {
    let bytes = read("--prediction", opts)?;
    let f: Reissue = serde_json::from_slice(&bytes)?;
    let seal: Seal = serde_json::from_slice(&read("--seal", opts)?)?;
    let h: Held = serde_json::from_slice(&canonical_query_bytes(&read("--input", opts)?)?)?;
    let digest = format!("{:x}", Sha256::digest(&bytes));
    if f.schema != ISSUED
        || seal.schema != SEAL
        || h.schema != OBSERVED
        || seal.prediction_sha256 != digest
    {
        return Err("Wrong schema or external seal fingerprint".into());
    }
    let q = &f.query;
    let (canonical, s) = q.build()?;
    if canonical != bytes {
        return Err("Original canonical prediction bytes required".into());
    }
    if !valid_id(&seal.slot_id)
        || !valid_id(&seal.receipt_clock)
        || !valid_id(&h.slot_id)
        || !h.identity.valid()
        || !valid_id(&h.target.id)
    {
        return Err("Invalid seal or held identity".into());
    }
    ordered(seal.issue_window)?;
    ordered(h.acquisition)?;
    ordered(h.available)?;
    let (status, scored) = if seal.slot_id != q.slot_id
        || h.slot_id != q.slot_id
        || seal.receipt_clock != q.identity.receipt_clock
        || q.identity != h.identity
        || q.target != h.target
    {
        ("hold_mismatched_slot_or_target", false)
    } else if !seal.unique_external_slot_qualified || !h.qualified {
        ("hold_unqualified_seal_or_observation", false)
    } else if s.is_none() {
        ("hold_no_issued_forecast", false)
    } else if q
        .prefix
        .iter()
        .any(|p| !before(p.available, seal.issue_window))
        || !before(seal.issue_window, h.acquisition)
        || !before(h.acquisition, h.available)
    {
        ("hold_chronology", false)
    } else if let (Some(plan), Some(b)) = (&s, h.reported_band) {
        (plan.relation(serde_json::from_value(b)?)?, true)
    } else {
        ("hold_missing_report", false)
    };
    let out: Value = json!({"schema":SCORED,"slot_id":q.slot_id,"prediction_sha256":digest,"status":status,
       "registered":1,"scored":usize::from(scored),"unscored":usize::from(!scored)});
    Ok(serde_json::to_vec(&out)?)
}
pub(super) fn run(opts: &HashMap<String, String>, score: bool) -> Result<()> {
    if opts.keys().any(|k| {
        !matches!(k.as_str(), "--input" | "--out")
            && !(score && matches!(k.as_str(), "--prediction" | "--seal"))
    }) {
        return Err("Unexpected sealed affine fifth option".into());
    }
    let out = if score {
        scoring(opts)?
    } else {
        let q: Query = serde_json::from_slice(&canonical_query_bytes(&read("--input", opts)?)?)?;
        q.build()?.0
    };
    create_file(Path::new(required(opts, "--out")?), &out)
}
