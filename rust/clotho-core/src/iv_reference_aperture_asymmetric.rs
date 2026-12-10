//! Choose a registered finite reference using its exact worst target-contrast
//! width over ALL feasible reports when the two pinned endpoint voltages may
//! differ. The conditioning value producing that width is not a measurement.
//!
//! The width is the concave, piecewise-affine difference between the upper
//! and lower boundaries of one compact convex joint report/contrast set.
//! Its maximum is attained at the union of their knots; affine interpolation
//! attains the same maximum on the entire interval between any two maximizers.
//! With unequal pins the worst report need not be a linear bridge estimate,
//! the midpoint of possible reports, or the hypothetical mean of either path.
//! No assumption on a distribution of reports is required.

use super::{cf, pinned_reference_read_profile, ApertureTimeAtom, Exact, Rat, ReferenceReadProfile,
            ReportSection, Vertex};
use super::super::design::ReferenceCandidate;
use std::collections::BTreeSet;

fn cf_pair(p: &[Rat;2])->[Exact;2] { [cf(&p[0]),cf(&p[1])] }

/// Exact witness pair at each END of the worst-report plateau. The actual
/// report can be anywhere in that plateau; it has not been observed.
#[derive(Clone,Debug)]
pub struct PinnedCandidateScore {
    id:String, width:Rat, reports:[Rat;2], witnesses:[ReportSection;2],
}
impl PinnedCandidateScore {
    pub fn id(&self)->&str {&self.id}
    pub fn worst_width_cf(&self)->Exact {cf(&self.width)}
    pub fn worst_report_range_cf(&self)->[Exact;2] {cf_pair(&self.reports)}
    /// Min and max contrast at the LOWEST worst report; both attained.
    pub fn contrast_at_worst_cf(&self)->[Exact;2] {
        self.witnesses[0].bounds_cf().expect("issued worst report")
    }
    /// Two original [time,zero] paths at the LOWEST worst report.
    pub fn witness_paths_cf(&self)->[Vec<[Exact;2]>;2] {
        self.witnesses[0].witness_paths_cf().expect("issued worst report")
    }
    /// Lower/upper target witnesses, raw reference and error at EACH end.
    pub fn worst_sections(&self)->&[ReportSection;2] {&self.witnesses}
}

#[derive(Clone,Debug)]
pub struct PinnedReferencePlan {
    status:&'static str, prior:Option<Rat>, scores:Vec<PinnedCandidateScore>, winners:Vec<usize>,
}
impl PinnedReferencePlan {
    pub fn status(&self)->&'static str {self.status}
    /// Lexical tie-break, independent of container iteration or input order.
    pub fn winner_id(&self)->Option<&str> {self.winners.first().map(|&i|self.scores[i].id())}
    pub fn tied_best_ids(&self)->Vec<&str> {self.winners.iter().map(|&i|self.scores[i].id()).collect()}
    pub fn unconditioned_width_cf(&self)->Option<Exact> {self.prior.as_ref().map(cf)}
    pub fn candidates(&self)->&[PinnedCandidateScore] {&self.scores}
}

fn ordinate(chain:&[Vertex], x:&Rat)->Rat {
    match chain.binary_search_by(|v|v.report.cmp(x)) {
        Ok(i)=>chain[i].path.contrast.clone(),
        Err(i)=>{
            let a=&chain[i-1];let b=&chain[i];
            let f=x.sub(&a.report).div(&b.report.sub(&a.report));
            a.path.contrast.add(&f.mul(&b.path.contrast.sub(&a.path.contrast)))
        }
    }
}

fn worst(id:&str, profile:&ReferenceReadProfile)->(Rat,PinnedCandidateScore) {
    let body=profile.body.as_ref().expect("issue profile before ranking");
    let [lo,hi]=&body.hulls;
    let prior=hi.iter().map(|v|&v.path.contrast).max().expect("nonempty upper hull")
        .sub(lo.iter().map(|v|&v.path.contrast).min().expect("nonempty lower hull"));
    let knots:BTreeSet<_>=lo.iter().chain(hi.iter()).map(|v|&v.report).collect();
    let mut best:Option<(Rat,[Rat;2])>=None;
    for x in knots {
        let w=ordinate(hi,x).sub(&ordinate(lo,x));
        match best.as_mut() {
            Some((width,r)) if w==*width=>{ r[1]=x.clone(); }
            Some((width,_)) if w<*width=>{}
            _=>{best=Some((w,[x.clone(),x.clone()]));}
        }
    }
    let (width,reports)=best.expect("at least one feasible report");
    let witnesses=std::array::from_fn(|i|profile.section_exact(&reports[i]));
    (prior,PinnedCandidateScore{id:id.to_owned(),width,reports,witnesses})
}

/// Predict each candidate's worst possible remaining width and select the
/// smallest. Every measurement is a preregistered weighted atomic read of one
/// common trace with qualified slope and fixed known endpoint values. Read
/// error is a symmetric independent hard interval in report coordinates.
/// Equality of endpoint voltages is allowed but not required. Any missing
/// candidate error holds the entire bank. This API does not model late arrival
/// or prove the declared endpoint information was available before issuance.
pub fn rank_pinned_reference_apertures(
    first:&[ApertureTimeAtom],second:&[ApertureTimeAtom],endpoint_times_s:[f64;2],
    endpoint_zero_v:[f64;2],rate_v_per_s:Option<f64>,independently_qualified:bool,
    candidates:&[ReferenceCandidate<'_>],
)->Result<PinnedReferencePlan,String> {
    if candidates.is_empty() || candidates.len()>32 {return Err("register 1..32 reference candidates".into());}
    let mut seen=BTreeSet::new();
    let mut scores=Vec::with_capacity(candidates.len());let mut prior=None;let mut hold=None;
    for c in candidates {
        if c.id.is_empty() || c.id.len()>160 || c.id.trim()!=c.id || c.id.chars().any(char::is_control)
            || !seen.insert(c.id) {return Err("distinct valid registered reference identifiers required".into());}
        let p=pinned_reference_read_profile(first,second,c.atoms,endpoint_times_s,endpoint_zero_v,rate_v_per_s,
                                          c.symmetric_read_error_v,independently_qualified)?;
        if p.status()!="issued" {
            // Point-time/rate/pin qualification is shared by every candidate.
            // Continue validating later inputs even when a previous one holds.
            hold=Some(match p.status() {"unqualified_reference_aperture"=>"unqualified_reference_design",s=>s});
            continue;
        }
        let (unconditioned,s)=worst(c.id,&p);
        if let Some(before)=&prior { debug_assert_eq!(before,&unconditioned); }
        prior=Some(unconditioned);
        scores.push(s);
    }
    if let Some(status)=hold {return Ok(PinnedReferencePlan{status,prior:None,scores:vec![],winners:vec![]});}
    scores.sort_by(|a,b|a.id.cmp(&b.id));
    let min=&scores.iter().min_by(|a,b|a.width.cmp(&b.width)).expect("nonempty bank").width;
    let winners=scores.iter().enumerate().filter_map(|(i,c)|(&c.width==min).then_some(i)).collect();
    Ok(PinnedReferencePlan{status:"issued",prior,scores,winners})
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::super::design::rank_reference_apertures;
    fn r(x:i64)->Rat {Rat::from_i64(x)}
    fn q(n:i64,d:i64)->Rat {r(n).div(&r(d))}
    fn at(t:f64)->Vec<ApertureTimeAtom> {vec![ApertureTimeAtom{time_s:t,weight:1}]}
    fn c<'a>(id:&'a str,atoms:&'a [ApertureTimeAtom],e:f64)->ReferenceCandidate<'a>{
        ReferenceCandidate{id,atoms,symmetric_read_error_v:Some(e)}
    }
    fn width(p:&ReferenceReadProfile,x:Rat)->Rat {
        let s=p.section_exact(&x);let a=s.records.unwrap();a[1][0].sub(&a[0][0])
    }

    #[test]
    fn linear_bridge_chooses_the_wrong_control_against_a_fully_attainable_worst_report() {
        let (first,second,r0,r1)=(at(1.),at(0.),at(2.),at(1.));
        let cand=[c("A",&r0,0.),c("B",&r1,0.75)];
        let plan=rank_pinned_reference_apertures(&first,&second,[0.,3.],[0.,1.],Some(1.),true,&cand).unwrap();
        assert_eq!(plan.status(),"issued");assert_eq!(plan.winner_id(),Some("B"));
        assert_eq!(plan.unconditioned_width_cf(),Some(cf(&r(2))));
        let make=|i:usize|pinned_reference_read_profile(&first,&second,cand[i].atoms,
                              [0.,3.],[0.,1.],Some(1.),cand[i].symmetric_read_error_v,true).unwrap();
        assert_eq!(width(&make(0),q(2,3)),q(4,3));assert_eq!(width(&make(1),q(1,3)),q(17,12));
        assert_eq!(plan.candidates()[0].width,r(2));assert_eq!(plan.candidates()[1].width,q(3,2));
        assert_eq!(plan.scores[0].reports,[r(0),r(0)]);
        assert_eq!(plan.scores[1].reports,[q(-1,4),q(1,4)]);
        for s in &plan.scores {
            for (report,section) in s.reports.iter().zip(s.worst_sections()) {
                let records=section.records.as_ref().unwrap();
                assert_eq!(records[1][0].sub(&records[0][0]),s.width);
                for (i,path) in section.paths.as_ref().unwrap().iter().enumerate(){
                    let val=|t:&Rat|&path.iter().find(|pt|pt[0]==*t).unwrap()[1];
                    assert_eq!(val(&r(0)),&r(0));assert_eq!(val(&r(3)),&r(1));
                    assert_eq!(val(&r(1)),&records[i][0]);
                    assert_eq!(val(&r(if s.id=="A"{2}else{1})),&records[i][1]);
                    assert_eq!(&records[i][1].add(&records[i][2]),report);
                }
            }
        }
    }

    #[test]
    fn exact_equal_pins_match_symmetric_shortcut_including_tied_and_flat_profiles() {
        let (one,zero,flat)=(at(0.5),at(0.),at(1.));
        let a=vec![ApertureTimeAtom{time_s:0.25,weight:1},ApertureTimeAtom{time_s:0.75,weight:1}];
        for e in [0.,0.125,0.25,0.5,4.] {
            let cand=[c("z",&flat,e),c("a",&one,e),c("b",&a,e),c("d",&one,e)];
            let new=rank_pinned_reference_apertures(&one,&zero,[0.,1.],[2.;2],Some(1.),true,&cand).unwrap();
            let legacy=rank_reference_apertures(&one,&zero,[0.,1.],2.,Some(1.),true,&cand).unwrap();
            assert_eq!(new.tied_best_ids(),legacy.tied_best_ids());
            assert_eq!(new.unconditioned_width_cf(),legacy.unconditioned_width_cf());
            for (x,y) in new.candidates().iter().zip(legacy.candidates()) {
                assert_eq!(x.id(),y.id());assert_eq!(x.worst_width_cf(),y.worst_width_cf());
                assert!(x.reports[0]<=r(2) && x.reports[1]>=r(2));
            }
        }
    }

    #[test]
    fn interval_plateaus_and_zero_width_are_real_results_not_hold_or_fictitious_improvements() {
        let v=at(1.);let w=at(0.);
        let mut bank=[c("B",&v,0.25),c("A",&v,0.25)];
        let run=|pins,qual:bool,cs:&[ReferenceCandidate<'_>]| rank_pinned_reference_apertures(&v,&w,[0.,2.],pins,Some(1.),qual,cs);
        let p=run([0.,2.],true,&bank).unwrap();
        assert_eq!(p.prior,Some(r(0)));assert_eq!(p.tied_best_ids(),vec!["A","B"]);
        assert_eq!(p.scores[0].reports,[q(3,4),q(5,4)]);
        let mut z=run([0.,2.5],true,&bank).unwrap();assert_eq!(z.status(),"incompatible_endpoint_offsets");assert!(z.winner_id().is_none());
        bank[0].symmetric_read_error_v=None;
        z=run([0.,1.],true,&bank).unwrap();assert_eq!(z.status(),"missing_reference_error");assert!(z.candidates().is_empty());
        bank[1].symmetric_read_error_v=Some(-1.);assert!(run([0.,1.],false,&bank).is_err());
    }
}
