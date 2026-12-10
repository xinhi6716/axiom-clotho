//! A separate pre-prior wire for worst residual k diameter. No flag in the
//! prior or observation is permitted to switch to/from island-pair counting.
//! An absent closed-form rational width is still supplied exactly as high-low.
//! Digest checks bind content, not real-world measurement chronology.
use super::*;
use clotho_core::iv_short_clock_moments::mixture_aperture::shared_mixture::third_window::minimax::{
    MinimaxBank,MinimaxStatus,
};
pub(super) const QUERY:&str="clotho.iv-third-short-minimax-query.v1";
const FROZEN:&str="clotho.iv-third-short-minimax-bank.v1";
pub(super) const PRIOR:&str="clotho.iv-third-short-minimax-prior.v1";
const ISSUED:&str="clotho.iv-third-short-minimax-issued.v1";
pub(super) const OBSERVED:&str="clotho.iv-third-short-minimax-observed.v1";
pub(super) const SCORED:&str="clotho.iv-third-short-minimax-scored.v1";
const RULE:&str="Before prior reads: minimize the greatest attainable remaining k diameter over all possible real reports, on the entire registered roster of qualified fixed A=B affine voltage laws, with closed signed errors. Select the first minimizer only if the worst diameter strictly decreases. No switch to island separation.";
fn state(s:MinimaxStatus)->&'static str {
    use MinimaxStatus::*;
    match s {Selected=>"selected", NoStrictImprovement=>"no_strict_improvement",NoCompatiblePrior=>"no_compatible_prior",
        UnqualifiedCandidate=>"unqualified_candidate",FractionDependentCandidate=>"fraction_dependent_candidate",
        DisconnectedNonrationalOutsideScope=>"disconnected_nonrational_outside_scope"}
}
pub(super) fn freeze(q:&Query)->Result<(Vec<u8>,MinimaxBank)> {
    if q.schema!=QUERY {return Err("Expected preregistered minimax query; incompatible design objective".into());}
    let (p,candidates)=q.design()?;
    let status=plan_status(p.status());
    let bank=p.freeze_third_minimax_bank(&candidates)?;
    Ok((encode(json!({"schema":FROZEN,"query":q,"plan_status":status,"selection_rule":RULE}))?,bank))
}
fn issue(q:&Query,prior:&Prior,b:&[u8],bank:MinimaxBank)->Result<(Vec<u8>,IssuedThird)> {
    let (refs,old,second)=prior.readings(q,b,PRIOR)?;
    let z=bank.issue(&refs,[&old[0],&old[1]],second.as_ref(),prior.still_qualified)?;
    let k=z.issued().k_components().map(|v|v.iter().map(|p|exact_vec(p)).collect::<Vec<_>>());
    let forecasts=z.forecasts.as_ref().map(|f|f.iter().zip(&q.candidates).map(|(w,c)|
        json!({"id":c.window.id,"width_as_hi_minus_lo":exact_vec(&w.width_endpoints),
               "width_rational":w.width_rational.as_ref().map(exact),
               "affine_intercept_v":exact(&w.affine_intercept_v),"affine_slope_v":exact(&w.affine_slope_v),
               "common_report_v":exact(&w.common_report_v),"actual_v":exact_vec(&w.actual_v),
               "prior_worlds":w.prior_worlds.iter().map(score::prior).collect::<Vec<_>>()})
    ).collect::<Vec<_>>());
    let result=json!({"design_status":state(z.status),"prior_status":prior_status(z.issued().prior_status()),
        "k_by_prior_island":k,"candidates":forecasts,"tied_strict_minimizers":z.tied_ids,
        "selected":z.issued().selected().map(|c|&c.id)});
    let encoded=encode(json!({"schema":ISSUED,"query":q,"prior":prior,"result":result,"selection_rule":RULE,
        "scope":"Exact real-report hard-set diameter for a fixed affine read on compatible prior support; endpoints, common report and both complete prior worlds certify attainability. Disconnected support is not filled; unsupported comparisons stay unissued. The mathematical common report is a real voltage; command inputs carry binary64 reports, so a general exact real extremizer need not itself be encodable. No chronology or hardware claim."}))?;
    Ok((encoded,z.into_selected_issue()))
}
pub(super) fn issue_from_bytes(b:&[u8],packet:&[u8])->Result<Vec<u8>> {
    let FrozenRead{query}=serde_json::from_slice(b)?;
    let (canonical,bank)=freeze(&query)?;
    if canonical!=b {return Err("Noncanonical or altered minimax bank".into());}
    let prior:Prior=serde_json::from_slice(packet)?;
    Ok(issue(&query,&prior,b,bank)?.0)
}
pub(super) fn recover_issue(b:&[u8])->Result<(Query,IssuedThird)> {
    let IssuedRead{query,prior}=serde_json::from_slice(b)?;
    let (bank_bytes,bank)=freeze(&query)?;
    let (canonical,z)=issue(&query,&prior,&bank_bytes,bank)?;
    if canonical!=b {return Err("Noncanonical or altered minimax selection".into());}
    Ok((query,z))
}
