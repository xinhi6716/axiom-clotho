//! Resolve the *one* selected read against the full original bank and the
//! previously realized pair, including an exact witness on every surviving
//! component. No alternative candidate is tried after a third voltage arrives.
use super::*;
use clotho_core::iv_short_clock_moments::mixture_aperture::shared_mixture::{
    SharedWitness, third_window::{ThirdConditionStatus, ThirdRawWitness}};

const OBSERVED:&str="clotho.iv-third-short-observed.v1";
const SCORED:&str="clotho.iv-third-short-scored.v1";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Observed {
    schema:String, identity:Identity, prediction_sha256:String,
    measurement:Option<PriorRead>, still_qualified:bool,
}
fn status(s:ThirdConditionStatus)->&'static str {
    use ThirdConditionStatus::*;
    match s { NoSelectedWindow=>"no_selected_window", AcquisitionUnqualified=>"acquisition_unqualified",
        Incompatible=>"incompatible", Compatible=>"compatible" }
}
pub(super) fn prior(w:&SharedWitness)->Value {
    json!({"kappa":exact(&w.kappa),"fixture_r":exact(&w.fixture_r),"fraction_b":exact(&w.fraction_b),
        "fraction_range":exact_vec(&w.fraction_range),"clock_coefficients":exact_vec(&w.clock_coefficients),
        "fixed_short_volts":exact_vec(&w.fixed_short_volts),
        "endpoint_operator_volts":w.endpoint_operator_volts.iter().map(|x|exact_vec(x)).collect::<Vec<_>>(),
        "mixed_short_volts":exact_vec(&w.mixed_short_volts),"first_pair_v":exact_vec(&w.first_pair_v),
        "first_local_mean_v":exact(&w.first_local_mean_v),"second_contrast_v":exact(&w.second_contrast_v),
        "second_pair_v":exact_vec(&w.second_pair_v),"second_local_mean_v":exact(&w.second_local_mean_v)})
}
fn witness(w:&ThirdRawWitness)->Value {
    json!({"prior":prior(&w.prior),"fraction_range_all_three":exact_vec(&w.fraction_range_all_three),
        "endpoint_operator_volts":exact_vec(&w.endpoint_operator_volts),"actual_v":exact(&w.actual_v),
        "actual_minus_reported_v":exact(&w.actual_minus_reported_v)})
}

pub(super) fn score(b:&[u8],payload:&[u8])->Result<Vec<u8>>{
    score_as(b,payload,false)
}
pub(super) fn score_as(b:&[u8],payload:&[u8],minimax_mode:bool)->Result<Vec<u8>>{
    let observed:Observed=serde_json::from_slice(payload)?;
    let (observed_schema,scored_schema)=if minimax_mode {(minimax::OBSERVED,minimax::SCORED)} else {(OBSERVED,SCORED)};
    if observed.schema!=observed_schema || observed.prediction_sha256!=sha(b) {
        return Err("Third read does not bind the exact canonical issued SHORT selection".into());
    }
    let (query,issued)=if minimax_mode {minimax::recover_issue(b)?} else {recover_issue(b)?};
    if !query.identity.matches(&observed.identity) {
        return Err("Third read case, clock or acquisition plane differs".into());
    }
    let selected=issued.selected().map(|c|c.id.as_str());
    let result=match (selected,observed.measurement.as_ref()) {
        (None,None)=>json!({"status":"no_selected_window","by_prior_island":null}),
        (None,Some(_))=>return Err("No operator was selected: cannot score an unsolicited third reading".into()),
        (Some(_),None)=>return Err("Supply the registered third reading, not a missing or replacement acquisition".into()),
        (Some(id),Some(m))=>{
            let registered=query.candidates.iter().find(|c|c.window.id==id).expect("selection belongs to the bank");
            // Preserve ID/atom integrity even when external qualification failed.
            if id!=m.id || !same_ops(&registered.window.operators,&m.operators) || !m.reported_v.is_finite() {
                return Err("Third read did not deliver the selected ID and both registered ordered atom lists".into());
            }
            let reading=ReportedMixedShort{id:m.id.clone(),reported_v:m.reported_v};
            let z=issued.condition(&reading,&to_ops(&m.operators),observed.still_qualified)?;
            let islands=z.by_prior_island.map(|v| v.iter().map(|pieces|pieces.iter().map(|piece|
                json!({"kappa":exact_vec(&piece.kappa),"endpoints":piece.endpoints.iter().map(witness).collect::<Vec<_>>()})
            ).collect::<Vec<_>>()).collect::<Vec<_>>());
            json!({"status":status(z.status),"by_prior_island":islands})
        }
    };
    encode(json!({"schema":scored_schema,"prediction_sha256":observed.prediction_sha256,"identity":query.identity,
        "selected":selected,"prior_status":prior_status(issued.prior_status()),
        "observation_sha256":sha(payload),"reported_v":observed.measurement.as_ref().map(|m|m.reported_v),
        "result":result,"scope":"Components are in original k-island order (empty lists mean exclusion; null means not scored). Endpoints share the previous raw witnesses and one fraction across all three readings. Witness second-pair values are conditional realizations, not new measured voltages. No independent hardware qualification."}))
}
