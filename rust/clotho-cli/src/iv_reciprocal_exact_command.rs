//! Label-free exact reciprocal projections. Each mode keeps a distinct information set.
use super::{
    create_file, iv_shared_lead_tree_command::valid_roster, repeat_endpoint_command::read_json,
    required, Result,
};
use clotho_core::{
    iv_reciprocal_four_port::{forecast_reciprocal_four_port, FourPortStatus, FourPortSupport},
    iv_reciprocal_loaded_idle::{forecast_loaded_idle, LoadedIdleRead, LoadedIdleStatus},
    iv_reciprocal_multiquadratic::{forecast_reciprocal_multiquadratic_three_port, MultiquadraticStatus},
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode { Multi, Loaded, Four }
impl Mode {
    pub(super) fn stem(self) -> &'static str {
        match self { Self::Multi=>"multiquadratic", Self::Loaded=>"loaded-idle", Self::Four=>"four-port" }
    }
    pub(super) fn schema(self, suffix: &str) -> String {
        format!("clotho.iv-reciprocal-{}-{suffix}.v1", self.stem())
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct MultiQuery {
    schema: String,
    branch_ids: [String; 3],
    voltage_v: f64,
    common_qualified_path: bool,
    singles_s: [f64; 3],
    pairs_s: [f64; 3],
}

#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct LoadRead {
    drive: usize,
    sense: usize,
    drive_v: f64,
    sense_v: f64,
    drive_a: f64,
    other_port_open: bool,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct LoadedQuery {
    schema: String,
    branch_ids: [String; 3],
    voltage_v: f64,
    common_qualified_path: bool,
    singles_s: [f64; 3],
    pairs_s: [Option<f64>; 3],
    read: LoadRead,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct FourQuery {
    schema: String,
    branch_ids: [String; 4],
    voltage_v: f64,
    common_qualified_path: bool,
    singles_s: [f64; 4],
    pairs_s: [Option<f64>; 6],
}

pub(super) enum Query { Multi(MultiQuery), Loaded(LoadedQuery), Four(FourQuery) }

fn positive<'a>(values: impl Iterator<Item=&'a f64>) -> bool {
    values.into_iter().all(|x| x.is_finite() && *x > 0.)
}
fn support(x: FourPortSupport) -> Value {
    json!({"lower":x.lower,"upper":x.upper,
        "lower_attained":x.lower_attained,"upper_attained":x.upper_attained})
}

impl Query {
    pub(super) fn from_value(mode: Mode, raw: Value) -> Result<Self> {
        Ok(match mode {
            Mode::Multi => Self::Multi(serde_json::from_value(raw)?),
            Mode::Loaded => Self::Loaded(serde_json::from_value(raw)?),
            Mode::Four => Self::Four(serde_json::from_value(raw)?),
        })
    }
    pub(super) fn identity(&self) -> (&[String], f64) {
        match self {
            Self::Multi(q) => (&q.branch_ids,q.voltage_v),
            Self::Loaded(q) => (&q.branch_ids,q.voltage_v),
            Self::Four(q) => (&q.branch_ids,q.voltage_v),
        }
    }
    pub(super) fn issue(&self) -> Result<Value> {
        let (ids,v)=self.identity();
        match self {
            Self::Multi(q)=>{
                let mode=Mode::Multi;
                if q.schema!=mode.schema("query") || !valid_roster(&q.branch_ids,v)
                    || !positive(q.singles_s.iter().chain(&q.pairs_s)) {
                    return Err("Invalid multiquadratic forecast schema, ordered ports, bias, or six positive readings".into());
                }
                let mut f=json!({"schema":mode.schema("issued"),"query":q,"branch_ids":ids,"voltage_v":v,
                    "status":"hold_path","triple_s":null,"mutual_ohm":null,"square_class_rank":null,
                    "effective_tree_compatible":null,"mutual_minimum_repeated":null,
                    "scope":"Six exact positive terminal conductance readings in one unchanged, reciprocal grounded passive state with unused ports electrically open. Not a claim about effective wiring or external process accuracy."});
                if q.common_qualified_path {
                    let w=forecast_reciprocal_multiquadratic_three_port(q.singles_s,q.pairs_s)?;
                    f["status"]=json!(match w.status {
                        MultiquadraticStatus::Projected=>"projected",
                        MultiquadraticStatus::IncompatiblePair=>"incompatible_pair",
                        MultiquadraticStatus::NotPositiveDefinite=>"not_positive_definite",
                        MultiquadraticStatus::NonPassiveAdmittance=>"nonpassive_admittance",
                    });
                    f["triple_s"]=json!(w.triple_s);
                    f["mutual_ohm"]=json!(w.mutual_ohm);
                    f["square_class_rank"]=json!(w.square_class_rank);
                    f["effective_tree_compatible"]=json!(w.effective_tree_compatible);
                    f["mutual_minimum_repeated"]=json!(w.mutual_minimum_repeated);
                }
                Ok(f)
            }
            Self::Loaded(q)=>{
                let mode=Mode::Loaded;
                let r=q.read;
                let missing=q.pairs_s.iter().position(Option::is_none);
                if q.schema!=mode.schema("query") || !valid_roster(&q.branch_ids,v)
                    || q.pairs_s.iter().flatten().count()!=2
                    || !positive(q.singles_s.iter().chain(q.pairs_s.iter().flatten()))
                    || r.drive>=3 || r.sense>=3 || r.drive==r.sense
                    || r.drive_v.to_bits()!=v.to_bits() || !r.sense_v.is_finite() || !r.drive_a.is_finite()
                    || r.drive_a==0. || r.drive_a.is_sign_positive()!=v.is_sign_positive() {
                    return Err("Invalid loaded-idle schema, named ports or simultaneous drive readings".into());
                }
                if missing!=Some(r.drive+r.sense-1) {
                    return Err("The loaded idle reading must name the withheld drive–sense pair".into());
                }
                let mut f=json!({"schema":mode.schema("issued"),"query":q,"branch_ids":ids,"voltage_v":v,
                    "status":"hold_path","missing_pair":missing,"triple_s":null,
                    "mutual_ohm":null,"sense_load_s":null,"missing_pair_s":null,
                    "scope":"The declared bias names the achieved driven voltage in the additional simultaneous voltage/current and idle voltage record; the separately unloaded calibration must describe the same local linear state. The third port must be certified open and only the idle sense load may change. Not equal-information to a five-mask forecast or a general probe-loading correction."});
                if q.common_qualified_path {
                    let w=forecast_loaded_idle(q.singles_s,q.pairs_s,r.into())?;
                    f["status"]=json!(match w.status {
                        LoadedIdleStatus::Projected=>"projected",
                        LoadedIdleStatus::UnqualifiedOtherPort=>"hold_unqualified_other_port",
                        LoadedIdleStatus::IncompatiblePair=>"incompatible_pair",
                        LoadedIdleStatus::NonRationalKnownMutual=>"hold_nonrational_known_mutual",
                        LoadedIdleStatus::IncompatibleLoadedRead=>"incompatible_loaded_read",
                        LoadedIdleStatus::NotPositiveDefinite=>"not_positive_definite",
                        LoadedIdleStatus::NonPassiveAdmittance=>"nonpassive_admittance",
                    });
                    f["missing_pair"]=json!(w.missing_pair);
                    f["triple_s"]=json!(w.triple_s);
                    f["mutual_ohm"]=json!(w.mutual_ohm);
                    f["sense_load_s"]=json!(w.sense_load_s);
                    f["missing_pair_s"]=json!(w.missing_pair_s);
                }
                Ok(f)
            }
            Self::Four(q)=>{
                let mode=Mode::Four;
                // Validate every three-port subset's IDs, not only the prefix.
                let roster=(0..4).all(|omit| {
                    let mut it=ids.iter().enumerate().filter(|(i,_)|*i!=omit);
                    let array=std::array::from_fn(|_|it.next().expect("three IDs").1.clone());
                    valid_roster(&array,v)
                });
                if q.schema!=mode.schema("query") || !roster
                    || q.pairs_s.iter().flatten().count()!=5
                    || !positive(q.singles_s.iter().chain(q.pairs_s.iter().flatten())) {
                    return Err("Invalid four-port schema, ordered ports, bias, or nine positive readings".into());
                }
                let mut f=json!({"schema":mode.schema("issued"),"query":q,"branch_ids":ids,"voltage_v":v,
                    "status":"hold_path","missing_pair":q.pairs_s.iter().position(Option::is_none),
                    "all_on_s":null,"mutual_ohm":null,
                    "scope":"Four singleton and five pair readings, ordered AB,AC,AD,BC,BD,CD. One stable passive grounded reciprocal port response with other ports open; not a new fabricated process geometry. Only rational known mutuals are supported."});
                if q.common_qualified_path {
                    let w=forecast_reciprocal_four_port(q.singles_s,q.pairs_s)?;
                    f["status"]=json!(match w.status {
                        FourPortStatus::Projected=>"projected",
                        FourPortStatus::IncompatiblePair=>"incompatible_pair",
                        FourPortStatus::NonRationalMutual=>"hold_nonrational_mutual",
                        FourPortStatus::NotPositiveDefinite=>"not_positive_definite",
                        FourPortStatus::NoPassiveCompletion=>"no_passive_completion",
                    });
                    f["missing_pair"]=json!(w.missing_pair);
                    f["all_on_s"]=json!(w.all_on_s.map(support));
                    f["mutual_ohm"]=json!(w.mutual_ohm.map(support));
                }
                Ok(f)
            }
        }
    }
    pub(super) fn held(&self, band:[f64;2])->Result<Option<bool>> {
        Ok(match self {
            Self::Multi(q) if q.common_qualified_path =>
                forecast_reciprocal_multiquadratic_three_port(q.singles_s,q.pairs_s)?.accepts_held_band(band)?,
            Self::Loaded(q) if q.common_qualified_path =>
                forecast_loaded_idle(q.singles_s,q.pairs_s,q.read.into())?.accepts_held_band(band)?,
            Self::Four(q) if q.common_qualified_path =>
                forecast_reciprocal_four_port(q.singles_s,q.pairs_s)?.accepts_held_band(band)?,
            _=>None,
        })
    }
}

impl From<LoadRead> for LoadedIdleRead {
    fn from(x:LoadRead)->Self {
        Self{drive:x.drive,sense:x.sense,drive_v:x.drive_v,sense_v:x.sense_v,
            drive_a:x.drive_a,other_port_open:x.other_port_open}
    }
}

pub(super) fn run(opts:&HashMap<String,String>,mode:Mode)->Result<()> {
    if opts.keys().any(|x|x!="--input"&&x!="--out") {
        return Err("Unknown exact reciprocal forecasting option".into());
    }
    let path=Path::new(required(opts,"--input")?);
    let q=match mode {
        Mode::Multi=>Query::Multi(read_json(path)?),
        Mode::Loaded=>Query::Loaded(read_json(path)?),
        Mode::Four=>Query::Four(read_json(path)?),
    };
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec(&q.issue()?)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn complete_cross_field_fit_does_not_accept_a_held_label() {
        let raw=json!({"schema":Mode::Multi.schema("query"),"branch_ids":["A","B","C"],
            "voltage_v":0.25,"common_qualified_path":true,"singles_s":[1,1,2],
            "pairs_s":[1.75,2.25,2.5]});
        let out=Query::from_value(Mode::Multi,raw.clone()).unwrap().issue().unwrap();
        assert_eq!(out["status"],"projected");
        assert_eq!(out["square_class_rank"],2);
        let mut labeled=raw;
        labeled["observed_triple_s"]=json!(2.7);
        assert!(Query::from_value(Mode::Multi,labeled).is_err());
    }
    #[test]
    fn finite_load_uses_actual_same_event_bias_and_certified_other_port() {
        let raw=json!({"schema":Mode::Loaded.schema("query"),"branch_ids":["A","B","C"],
            "voltage_v":511./512.,"common_qualified_path":true,"singles_s":[85,85,85],
            "pairs_s":[136,136,null],"read":{"drive":1,"sense":2,"drive_v":511./512.,
            "sense_v":1./32.,"drive_a":85,"other_port_open":true}});
        let get=|q|Query::from_value(Mode::Loaded,q).unwrap().issue();
        assert_eq!(get(raw.clone()).unwrap()["triple_s"],json!([187.,187.]));
        let mut drift=raw.clone();
        drift["read"]["drive_v"]=json!(1.);
        assert!(get(drift).is_err());
        let mut other_unknown=raw;
        other_unknown["read"]["other_port_open"]=json!(false);
        let hold=get(other_unknown).unwrap();
        assert_eq!(hold["status"],"hold_unqualified_other_port");
        assert!(hold["triple_s"].is_null());
    }
    #[test]
    fn fourth_id_and_nine_observations_are_required() {
        let raw=json!({"schema":Mode::Four.schema("query"),"branch_ids":["A","B","C","D"],
            "voltage_v":0.25,"common_qualified_path":true,"singles_s":[39,39,39,39],
            "pairs_s":[48,48,52,null,52,52]});
        let get=|q|Query::from_value(Mode::Four,q).unwrap().issue();
        let out=get(raw.clone()).unwrap();
        assert_eq!(out["status"],"projected");
        assert_eq!(out["missing_pair"],3);
        assert_eq!(out["all_on_s"]["lower_attained"],false);
        let mut malformed=raw;
        malformed["branch_ids"][3]=json!("B");
        assert!(get(malformed).is_err());
    }
}
