//! Before-pair design and a separate equal-branch count-only forecast.
use super::{create_file,repeat_endpoint_command::read_json,required,Result};
use clotho_core::{
    iv_shared_lead_count_envelope::{forecast_shared_lead_count,SharedLeadCountStatus},
    iv_shared_lead_pair_design::{rank_shared_lead_pairs,PairDesignStatus,PairEligibility},
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::HashMap,path::Path};

type Band=[f64;2];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Count {
    schema:String, single_a:Option<Band>, double_a:Option<Band>, background_a:Option<Band>,
    qualified_identical_branches:bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Design {
    schema:String, singles_s:[Option<Band>;3], reference_ohm:f64, common_qualified_path:bool,
}

fn count(q:Count)->Result<Value>{
    if q.schema!="clotho.iv-shared-lead-count.v1" {return Err("Unknown shared-lead count schema".into());}
    let p=forecast_shared_lead_count(q.single_a,q.double_a,q.background_a)?;
    let enabled=q.qualified_identical_branches;
    let status=if !enabled {"hold_path"}else{match p.status{
        SharedLeadCountStatus::MissingReadings=>"missing_readings",
        SharedLeadCountStatus::NotUniformlyIncreasing=>"not_uniformly_increasing",
        SharedLeadCountStatus::BackgroundNotUniformlyPassive=>"background_not_uniformly_passive",
        SharedLeadCountStatus::UnknownBackgroundEnvelope=>"unknown_background_envelope",
        SharedLeadCountStatus::BoundedBackground=>"bounded_background",
    }};
    Ok(json!({"schema":"clotho.iv-shared-lead-count-forecast.v1","status":status,
        "triple_a":if enabled {p.triple_a}else{None},
        "additive_a":if enabled {p.additive_a}else{None},
        "attained":if enabled {p.attained}else{None},
        "scope":"Positive-directed currents at a qualified common bias, unchanged identical linear branches, one shared passive lead, one common additive background. No background interval is not zero; the unknown-background lower endpoint is a limit for finite parameters. Attainment pertains to mathematical extrema, not rounded endpoints. Not a bound for different branches, state changes, or arbitrary interaction."}))
}

fn design(q:Design)->Result<Value>{
    if q.schema!="clotho.iv-shared-lead-pair-design.v1" {return Err("Unknown shared-lead pair-design schema".into());}
    let p=rank_shared_lead_pairs(q.singles_s,q.reference_ohm)?;
    let enabled=q.common_qualified_path;
    let state=if !enabled {"hold_path"}else{match p.status{
        PairDesignStatus::Ranked=>"ranked",
        PairDesignStatus::ZeroReference=>"zero_reference",
        PairDesignStatus::NoAdmissiblePair=>"no_admissible_pair",
    }};
    let pairs=p.pairs.into_iter().map(|r| {
        let status=if !enabled {"hold_path"}else{match r.status{
            PairEligibility::Admitted=>"admitted",
            PairEligibility::MissingSingle=>"missing_single",
            PairEligibility::NonpositiveSingle=>"nonpositive_single",
            PairEligibility::ReferencePole=>"reference_pole",
        }};
        json!({"indices":r.indices,"status":status,
            "pair_s":if enabled {r.pair_s}else{None},
            "suppression_s":if enabled {r.suppression_s}else{None}})
    }).collect::<Vec<_>>();
    Ok(json!({"schema":"clotho.iv-shared-lead-pair-design-report.v1","status":state,
        "reference_ohm":q.reference_ohm,"pairs":pairs,
        "best_pairs":if enabled {p.best_pairs}else{Vec::new()},
        "scope":"Ranks exact worst-case absolute suppression using singles only and an independently chosen hypothetical reference resistance. Ties are retained. This is a pair-search objective, not an estimated resistance or a guarantee of best parameter precision."}))
}

pub(super) fn run(opts:&HashMap<String,String>,planning:bool)->Result<()>{
    if opts.keys().any(|k|k!="--input"&&k!="--out"){return Err("Unknown shared-lead design option".into());}
    let path=Path::new(required(opts,"--input")?);
    let val=if planning{design(read_json(path)?)?}else{count(read_json(path)?)?};
    create_file(Path::new(required(opts,"--out")?),&serde_json::to_vec(&val)?)
}
