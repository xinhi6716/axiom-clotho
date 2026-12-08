//! Separate scoring: do not require observations when predicting.
use super::{create_file,repeat_endpoint_command::read_json,required,Result};
use clotho_core::{iv_certificate_skill::{evaluate_certificates,CertificateRow,CertificateSupport,HitOutcome},iv_shape_basis::canonical_shape_id};
use serde::Deserialize;
use std::{collections::{BTreeMap,HashMap},path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {schema_version:String,expected:Vec<Expected>,forecasts:Vec<Forecast>,observations:Vec<Observation>}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Expected {group_id:String,device_id:String,event_id:String,sample_count:usize}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Forecast {device_id:String,event_id:String,acquired_indices:Vec<usize>,no_hit:bool}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {device_id:String,event_id:String,outcome:Observed}
#[derive(Deserialize)]
#[serde(rename_all="snake_case")]
enum Observed {Acquired(usize),Never}

fn score(i:Input)->Result<serde_json::Value> {
    if i.schema_version!="clotho.iv_certificate_score.v1"||!(1..=20_000).contains(&i.expected.len())||
        i.forecasts.len()>i.expected.len()||i.observations.len()>i.expected.len() {return Err("Invalid enrolled acquisition scoring roster".into());}
    let mut map=BTreeMap::new();
    for r in i.expected {
        if ![&r.group_id,&r.device_id,&r.event_id].iter().all(|x|canonical_shape_id(x))||!(1..=1024).contains(&r.sample_count) {
            return Err("Invalid enrolled acquisition event".into());
        }
        let key=(r.device_id.clone(),r.event_id.clone());
        if map.insert(key,CertificateRow{group_id:r.group_id,device_id:r.device_id,event_id:r.event_id,
            sample_count:r.sample_count,support:None,observed:None}).is_some() {return Err("Repeated enrolled acquisition event".into());}
    }
    for f in i.forecasts {
        let row=map.get_mut(&(f.device_id,f.event_id)).ok_or("Unexpected acquisition forecast")?;
        if row.support.replace(CertificateSupport{acquired_indices:f.acquired_indices,no_hit:f.no_hit}).is_some() {
            return Err("Duplicate acquisition forecast".into());
        }
    }
    for y in i.observations {
        let row=map.get_mut(&(y.device_id,y.event_id)).ok_or("Unexpected acquired observation")?;
        let observed=match y.outcome {Observed::Acquired(j)=>HitOutcome::Acquired(j),Observed::Never=>HitOutcome::Never};
        if row.observed.replace(observed).is_some(){return Err("Duplicate acquired observation".into());}
    }
    let m=evaluate_certificates(&map.into_values().collect::<Vec<_>>())?;
    Ok(serde_json::json!({
        "schema_version":"clotho.iv_certificate_metrics.v1",
        "groups":m.groups,"devices":m.devices,"rows":m.rows,"missing_forecasts":m.missing_forecasts,
        "missing_observations":m.missing_observations,"device_equal_mean_support_size":m.device_equal_mean_support_size,
        "issued":m.issued,"issued_without_observation":m.issued_without_observation,
        "wrong_and_issued_lower_count":m.wrong_and_issued,
        "wrong_and_issued_upper_count":m.wrong_and_issued+m.issued_without_observation,
        "group_joint_covered":m.group_joint_covered,"group_known_missed":m.group_known_missed,
        "group_unresolved":m.group_unresolved,"group_with_missing_evidence":m.group_with_missing_evidence
    }))
}
pub(super) fn run(opts:&HashMap<String,String>)->Result<()> {
    if opts.keys().any(|k| !["--input","--out"].contains(&k.as_str())) {return Err("Unknown acquisition score option".into());}
    let report=score(read_json(Path::new(required(opts,"--input")?))?)?;
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec(&report)?)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn partial_roster_cannot_be_reported_as_covered() {
        let i=serde_json::from_value(serde_json::json!({
           "schema_version":"clotho.iv_certificate_score.v1",
           "expected":[{"group_id":"g","device_id":"d","event_id":"a","sample_count":2},
                       {"group_id":"g","device_id":"e","event_id":"a","sample_count":2}],
           "forecasts":[{"device_id":"d","event_id":"a","acquired_indices":[],"no_hit":true}],
           "observations":[{"device_id":"e","event_id":"a","outcome":"never"}]
        })).unwrap();
        let v=score(i).unwrap();
        assert_eq!(v["issued"],1); assert_eq!(v["wrong_and_issued_lower_count"],0);
        assert_eq!(v["wrong_and_issued_upper_count"],1); assert_eq!(v["group_unresolved"],1);
        assert_eq!(v["group_joint_covered"],0);
    }
}
