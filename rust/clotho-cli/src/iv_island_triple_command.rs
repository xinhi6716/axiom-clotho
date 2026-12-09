//! Issue signed held-triple knot bands, then score separately bound evidence.
use super::{create_file, numeric_json::reject_numeric_underflow, repeat_endpoint_command::read_json, required, Result};
use clotho_core::{
    iv_island_edge_layout::{IslandLayoutPacket, IslandRect},
    iv_island_triple_forecast::{forecast_island_triple, predict_island_triple_unit_additive, IslandTripleStatus},
    iv_island_triple_layout::audit_island_triple_layout,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{collections::{HashMap, HashSet}, fs::File, io::Read, path::Path};

type Band = [f64; 2];
type Directed = [Option<f64>; 2];
const MAX_KNOTS: usize = 8192;
const MAX_ISSUED: u64 = 16 * 1024 * 1024;
const QUERY: &str = "clotho.iv-island-triple-query.v1";
const ISSUED: &str = "clotho.iv-island-triple-issued.v1";
const OBSERVED: &str = "clotho.iv-island-triple-observed.v1";
const SCOPE: &str = "Signed current at declared closed voltage/state knots. Attest shared readout regime and the effective raw affine law in nominal A,P,N; nominal layout is not as-built metrology or electrical additivity. Affine and target-discrepancy bands are distinct; the latter assumes an independently bounded additive discrepancy at the held triple only. Optional unit-additive 2D−U is a separate model, not a sharp intersection. No laws between knots, mechanism, timestamp, or unseen-lot coverage are inferred.";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Rect { cx_um: f64, cy_um: f64, width_um: f64, height_um: f64 }

impl From<Rect> for IslandRect {
    fn from(r: Rect) -> Self {
        Self { cx_um:r.cx_um, cy_um:r.cy_um, width_um:r.width_um, height_um:r.height_um }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Layout { delta_um: Band, x: Rect, y: Rect, z: Rect, d: [Rect; 2], s: Rect }

impl From<Layout> for IslandLayoutPacket {
    fn from(p: Layout) -> Self {
        Self { delta_um:p.delta_um, x:p.x.into(), y:p.y.into(), z:p.z.into(), d:p.d.map(Into::into), s:p.s.into() }
    }
}

#[derive(Clone, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Registered { branch: String, voltage_v: f64 }

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct QueryKnot {
    branch: String,
    voltage_v: f64,
    readings_a: [Option<Band>; 5],
    target_discrepancy_a: Option<Band>,
    single_u_a: Option<Band>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    layout: Layout,
    held: [Rect; 3],
    single_u: Option<Rect>,
    common_affine_regime: bool,
    knots: Vec<QueryKnot>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct IssuedKnot {
    branch: String,
    voltage_v: f64,
    status: String,
    affine_a: Option<Directed>,
    target_a: Option<Directed>,
    unconditioned_affine_a: Option<Directed>,
    unit_additive_a: Option<Directed>,
    used_single_closure: bool,
    bound_dual_sixths: Option<[u8; 2]>,
    missing_required_ordinals: Vec<usize>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Geometry {
    primary_admitted: bool,
    u_admitted: Option<bool>,
    status: String,
    calibration_status: String,
    first_held_contact_delta_um: Option<Directed>,
    limiting_held_pairs: Vec<[usize;2]>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Forecast {
    schema: String,
    geometry: Geometry,
    knots: Vec<IssuedKnot>,
    scope: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    schema: String,
    prediction_sha256: String,
    registered_knots: Vec<Registered>,
    observed_a: Vec<Option<Band>>,
}

fn numeric(&[l,u]: &Band) -> bool { l.is_finite() && u.is_finite() && l<=u }
fn check_roster<'a>(knots: impl Iterator<Item=(&'a str,f64)>) -> Result<()> {
    let mut set=HashSet::new();
    for (b,v) in knots {
        if b.is_empty() || b.len()>128 || b.trim()!=b || b.chars().any(char::is_control) || !v.is_finite()
            || !set.insert((b, if v==0. {0} else {v.to_bits()})) {
            return Err("Invalid or duplicate signed triple knot identity".into());
        }
        if set.len()>MAX_KNOTS { return Err("Too many triple forecast knots".into()); }
    }
    if set.is_empty() { return Err("No triple forecast knots".into()); }
    Ok(())
}

fn issue(q: Query) -> Result<Forecast> {
    if q.schema!=QUERY { return Err("Unknown triple forecast query schema".into()); }
    check_roster(q.knots.iter().map(|k| (k.branch.as_str(), k.voltage_v)))?;
    let geometry=audit_island_triple_layout(&q.layout.into(),q.held.map(Into::into),q.single_u.map(Into::into))?;
    let mut knots=Vec::with_capacity(q.knots.len());
    for k in q.knots {
        if k.single_u_a.as_ref().is_some_and(|a| !numeric(a)) ||
            (k.single_u_a.is_some() && geometry.u_admitted.is_none()) {
            return Err("Invalid or unregistered unit-additive current band".into());
        }
        // Also validates intervals on held or missing knots, before any write.
        let p=forecast_island_triple(k.readings_a,k.target_discrepancy_a)?;
        let enabled=geometry.primary_admitted && q.common_affine_regime;
        let status=if !geometry.primary_admitted {"hold_layout"}
            else if !q.common_affine_regime {"hold_regime"}
            else {match p.status{
                IslandTripleStatus::ConditionalAffine=>"conditional_affine",
                IslandTripleStatus::BoundedDiscrepancy=>"bounded_discrepancy",
                IslandTripleStatus::InfeasibleClosure=>"infeasible_closure",
                IslandTripleStatus::MissingRequiredReadings=>"missing_required_readings",
            }};
        let unit=if enabled && geometry.u_admitted==Some(true) {
            match (k.readings_a[3],k.single_u_a) {
                (Some(d),Some(u))=>Some(predict_island_triple_unit_additive(d,u)?),
                _=>None,
            }
        } else {None};
        knots.push(IssuedKnot {
            branch:k.branch,voltage_v:k.voltage_v,status:status.into(),
            affine_a:if enabled {p.affine_a}else{None},
            target_a:if enabled {p.target_a}else{None},
            unconditioned_affine_a:if enabled {p.unconditioned_affine_a}else{None},
            unit_additive_a:unit,
            used_single_closure:enabled && p.used_single_closure,
            bound_dual_sixths:if enabled {p.bound_dual_sixths}else{None},
            missing_required_ordinals:p.missing_required_ordinals,
        });
    }
    Ok(Forecast {schema:ISSUED.into(), scope:SCOPE.into(), knots,
        geometry:Geometry { primary_admitted:geometry.primary_admitted, u_admitted:geometry.u_admitted,
            status:geometry.status.into(), calibration_status:geometry.calibration.status.into(),
            first_held_contact_delta_um:geometry.first_held_contact_delta_um,
            limiting_held_pairs:geometry.limiting_held_pairs }})
}

fn valid_directed(b: Option<Directed>) -> bool {
    match b {
        None=>true,
        Some([l,u])=>l.iter().chain(u.iter()).all(|x|x.is_finite())
            && match (l,u) {(Some(l),Some(u))=>l<=u,_=>true},
    }
}

fn compare(b: Option<Directed>, obs: Option<Band>) -> &'static str {
    let Some([a,c])=obs else {return "missing"};
    let Some([l,h])=b else {return "no_band"};
    if l.is_some_and(|l| l>c)||h.is_some_and(|h| h<a) {return "disjoint";}
    match (l,h) {
        (Some(l),Some(h))=>if l<=a && c<=h {"contains"} else {"overlap"},
        _=>"unbounded",
    }
}

fn read_forecast(path:&Path)->Result<(Forecast,String)> {
    if !path.metadata()?.is_file(){return Err("Triple prediction must be a regular file".into());}
    let f=File::open(path)?;
    if !f.metadata()?.is_file(){return Err("Triple prediction must be a regular file".into());}
    let mut bytes=Vec::new();
    f.take(MAX_ISSUED+1).read_to_end(&mut bytes)?;
    if bytes.len() as u64>MAX_ISSUED {return Err("Triple prediction exceeds 16 MiB".into());}
    reject_numeric_underflow(&bytes)?;
    Ok((serde_json::from_slice(&bytes)?,format!("{:x}",Sha256::digest(&bytes))))
}

fn legal_knot(k:&IssuedKnot)->bool {
    let intervals=[k.affine_a,k.target_a,k.unconditioned_affine_a,k.unit_additive_a];
    let values_ok=intervals.into_iter().all(valid_directed)
        && k.missing_required_ordinals.iter().all(|i|*i<4)
        && k.bound_dual_sixths.map_or(true, |t| t.into_iter().all(|u| matches!(u,0|1|3)));
    values_ok && match k.status.as_str(){
        "bounded_discrepancy"=>k.affine_a.is_some() && k.target_a.is_some() && k.unconditioned_affine_a.is_some(),
        "conditional_affine"=>k.affine_a.is_some() && k.target_a.is_none() && k.unconditioned_affine_a.is_some(),
        "hold_layout" | "hold_regime" | "missing_required_readings" | "infeasible_closure"=>{
            k.affine_a.is_none() && k.target_a.is_none() && k.unconditioned_affine_a.is_none()
        },
        _=>false,
    }
}

fn score(f: Forecast, digest: String, o: Observation)->Result<Value> {
    if f.schema!=ISSUED || o.schema!=OBSERVED || o.prediction_sha256!=digest || f.scope!=SCOPE {
        return Err("Triple prediction digest or schema mismatch".into());
    }
    check_roster(f.knots.iter().map(|k|(k.branch.as_str(),k.voltage_v)))?;
    if !valid_directed(f.geometry.first_held_contact_delta_um) { return Err("Invalid issued triple geometry enclosure".into()); }
    if o.registered_knots.len()!=f.knots.len() || o.observed_a.len()!=f.knots.len() ||
        !f.knots.iter().all(legal_knot) || !o.observed_a.iter().flatten().all(numeric) ||
        f.knots.iter().zip(o.registered_knots).any(|(k,o)|k.branch!=o.branch||k.voltage_v!=o.voltage_v) {
        return Err("Triple issued/observed knot identity or band mismatch".into());
    }
    let rows:Vec<_>=f.knots.iter().zip(o.observed_a).enumerate().map(|(i,(k,o))|json!({
        "ordinal":i,"branch":k.branch,"voltage_v":k.voltage_v,"forecast_status":k.status,
        "affine_relation":compare(k.affine_a,o),"target_relation":compare(k.target_a,o),
        "unit_additive_relation":compare(k.unit_additive_a,o),
    })).collect();
    let tally=|key:&str| {
        let mut m=serde_json::Map::new();
        for category in ["contains","disjoint","overlap","unbounded","missing","no_band"] {
            m.insert(category.into(),json!(rows.iter().filter(|row|row[key]==category).count()));
        }
        Value::Object(m)
    };
    Ok(json!({"schema":"clotho.iv-island-triple-scored.v1","prediction_sha256":digest,"knots":rows,
        "affine_counts":tally("affine_relation"),"target_counts":tally("target_relation"),
        "unit_additive_counts":tally("unit_additive_relation"),
        "scope":"Retrospective score for the exact issued bytes and registered knot roster. Digest is not a trusted timestamp or proof of independent measurement. Relations use the issued outward-rounded binary64 intervals, not exact physical attainability or probabilistic coverage."}))
}

pub(super) fn run(opts:&HashMap<String,String>,scoring:bool)->Result<()> {
    if opts.keys().any(|k| k!="--input" && k!="--out" && (!scoring||k!="--prediction")) {
        return Err("Unknown triple forecast option".into());
    }
    let path=Path::new(required(opts,"--input")?);
    let bytes=if scoring{
        let (forecast,digest)=read_forecast(Path::new(required(opts,"--prediction")?))?;
        serde_json::to_vec(&score(forecast,digest,read_json(path)?)?)?
    }else{serde_json::to_vec(&issue(read_json(path)?)?)?};
    if bytes.len() as u64>MAX_ISSUED { return Err("Triple forecast output exceeds 16 MiB".into()); }
    create_file(Path::new(required(opts,"--out")?),&bytes)
}
