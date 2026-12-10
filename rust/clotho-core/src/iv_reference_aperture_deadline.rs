//! Rank a fixed bank of finite reference reads by what they can deliver by a deadline.
//!
//! For a preregistered candidate there are two possible branches. With the
//! full report use that candidate's sharp worst conditional contrast width.
//! Without a complete report keep the unconditioned target width, *not* the
//! result of conditioning on zero. With no separately justified relationship
//! between delay and state we retain the full prior on this branch. This
//! makes no claim that a state-dependent trigger or latency is uninformative.
//! There are no probabilities: a receipt deadline is not an average latency.
//!
//! This is conditional finite-window design with two equal pinned endpoints.
//! The prior, including BOTH boundary constraints, must already be available at
//! selection. A future observed endpoint cannot be relabelled as known; an
//! exogenous controlled/predetermined boundary is a different assumption.
//! IDs, clocks, drop guarantees, trace semantics and atom supports are supplied
//! evidence, not attested by this computation.

#[path = "iv_reference_deadline_portfolio.rs"]
pub mod portfolio;

use super::{cf, rank_reference_apertures, ApertureTimeAtom, CandidateScore, Exact, Rat, ReferenceCandidate};

#[derive(Clone, Copy, Debug)]
pub struct DeadlineClock<'a> {
    /// Common seconds axis of planning, registered atoms, issue and target.
    pub clock_id: &'a str,
    pub plan_at_s: f64,
    pub deadline_s: f64,
    /// When the entire independently specified prior was available, not the
    /// timestamp of a measurement subsequently used to estimate that prior.
    pub prior_available_at_s: Option<f64>,
    pub qualified_common_clock: bool,
    /// Independent sequencing resolves applicable equal timestamps (including
    /// whether a result at the exact issue time had actually become visible).
    pub ordered_ties: bool,
}

#[derive(Clone, Debug)]
pub struct DeadlineCandidate<'a> {
    pub reference: ReferenceCandidate<'a>,
    pub receipt_clock_id: &'a str,
    /// Closed bounds on *completed report delivery*, conditional on delivery,
    /// not acquisition onset/centroid or a mean latency. None: no guarantee.
    pub receipt_window_s: Option<[f64; 2]>,
    /// A possible drop precludes a delivery guarantee even with an early window.
    pub may_drop: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arrival {
    Guaranteed, Possible, Impossible,
}
impl Arrival {
    fn label(self) -> &'static str {
        match self { Self::Guaranteed => "guaranteed_by_deadline",
            Self::Possible => "not_guaranteed_by_deadline",
            Self::Impossible => "not_observable_by_deadline" }
    }
}

#[derive(Clone, Debug)]
pub struct DeadlineScore {
    on_time: CandidateScore,
    arrival: Arrival,
    missed_width: Option<Rat>,
    worst: Rat,
}
impl DeadlineScore {
    pub fn id(&self) -> &str { self.on_time.id() }
    pub fn arrival_status(&self) -> &'static str { self.arrival.label() }
    /// Comparator from the allowed geometry *as if delivered in time*;
    /// not a real branch if this candidate cannot arrive by the deadline.
    pub fn on_time_width_cf(&self) -> Exact { self.on_time.worst_width_cf() }
    pub fn on_time_geometry(&self) -> &CandidateScore { &self.on_time }
    pub fn no_arrival_width_cf(&self) -> Option<Exact> { self.missed_width.as_ref().map(cf) }
    pub fn worst_width_cf(&self) -> Exact { cf(&self.worst) }
}

#[derive(Clone, Debug)]
pub struct DeadlinePlan {
    status: &'static str,
    prior: Option<Rat>,
    candidates: Vec<DeadlineScore>,
    winners: Vec<usize>,
    on_time_winner: Option<String>,
}
impl DeadlinePlan {
    pub fn status(&self) -> &'static str { self.status }
    /// No selection when every candidate's robust width equals the prior.
    pub fn winner_id(&self) -> Option<&str> { self.winners.first().map(|&i|self.candidates[i].id()) }
    /// Strictly gainful minimizers only. Lexical first is the deterministic choice.
    pub fn tied_best_ids(&self) -> Vec<&str> { self.winners.iter().map(|&i|self.candidates[i].id()).collect() }
    pub fn on_time_only_winner_id(&self) -> Option<&str> { self.on_time_winner.as_deref() }
    pub fn prior_width_cf(&self) -> Option<Exact> { self.prior.as_ref().map(cf) }
    pub fn candidates(&self) -> &[DeadlineScore] { &self.candidates }
}

fn name_ok(s:&str)->bool { !s.is_empty() && s.len()<=160 && s.trim()==s && !s.chars().any(char::is_control) }

fn hold(status:&'static str)->DeadlinePlan {
    DeadlinePlan {status,prior:None,candidates:Vec::new(),winners:Vec::new(),on_time_winner:None}
}

/// The clock is for actual registered atoms, never an inferred midpoint.
/// Plan before any candidate opens, deadline before either target starts.
/// A known record at exactly the deadline counts only under qualified ordered
/// ties; otherwise conservatively retain the no-arrival branch. Invalid receipt
/// windows (e.g. delivery before the last atom on the same clock) are errors.
/// Missing physical/noise/clock or prior evidence produces a nonnumeric HOLD.
/// A complete valid bank can instead return `no_guaranteed_gain` with widths
/// and no winner, distinctly different from unknown/invalid inputs.
pub fn rank_reference_by_deadline(
    first:&[ApertureTimeAtom], second:&[ApertureTimeAtom], span:[f64;2], endpoint:f64,
    rate:Option<f64>, geometry_qualified:bool, clock:&DeadlineClock<'_>,
    candidates:&[DeadlineCandidate<'_>],
) -> Result<DeadlinePlan,String> {
    if !name_ok(clock.clock_id) || !clock.plan_at_s.is_finite() || !clock.deadline_s.is_finite()
        || clock.plan_at_s > clock.deadline_s || clock.prior_available_at_s.map_or(false,|v| !v.is_finite()) {
        return Err("invalid planning clock, prior release or decision horizon".into());
    }
    if candidates.is_empty() || candidates.len()>32 { return Err("need 1..32 registered candidates".into()); }
    let precedes=|a:f64,b:f64| a < b || (a==b && clock.ordered_ties);
    for c in candidates {
        if !name_ok(c.receipt_clock_id) {
            return Err("invalid receipt clock".into());
        }
        if let Some([lo,hi])=c.receipt_window_s {
            if !lo.is_finite() || !hi.is_finite() || lo>hi {
                return Err("expected ordered finite receipt bounds".into());
            }
            if c.receipt_clock_id==clock.clock_id && c.reference.atoms.iter().any(|a|a.time_s>lo) {
                return Err("earliest registered receipt precedes completion of reference aperture".into());
            }
        }
    }
    let refs:Vec<_>=candidates.iter().map(|x|x.reference.clone()).collect();
    let geom=rank_reference_apertures(first,second,span,endpoint,rate,geometry_qualified,&refs)?;
    if geom.status()!="issued" { return Ok(hold(geom.status())); }
    if !clock.qualified_common_clock { return Ok(hold("unqualified_deadline_clock")); }
    if candidates.iter().any(|c| c.receipt_clock_id!=clock.clock_id) {
        return Ok(hold("incomparable_receipt_clock"));
    }
    if !precedes(clock.plan_at_s,clock.deadline_s) { return Ok(hold("unresolved_plan_deadline_order")); }
    if !clock.prior_available_at_s.map_or(false,|s|precedes(s,clock.plan_at_s)) {
        return Ok(hold("prior_unavailable_at_selection"));
    }
    if first.iter().chain(second).any(|a|!precedes(clock.deadline_s,a.time_s)) {
        return Ok(hold("target_started_or_unordered_at_deadline"));
    }
    if candidates.iter().any(|c|c.reference.atoms.iter().any(|a|!precedes(clock.plan_at_s,a.time_s))) {
        return Ok(hold("candidate_started_or_unordered_at_selection"));
    }
    let prior=geom.unconditioned_width.as_ref().expect("issued geometry has a prior").clone();
    let on_time_winner=geom.winner_id().map(str::to_owned);
    let mut scores=Vec::with_capacity(geom.candidates.len());
    for on_time in geom.candidates {
        let c=candidates.iter().find(|c|c.reference.id==on_time.id()).expect("known option");
        let complete_by_cutoff=c.reference.atoms.iter().all(|a|a.time_s<=clock.deadline_s);
        let arrival=match c.receipt_window_s {
            _ if !complete_by_cutoff=>Arrival::Impossible,
            Some([lo,_]) if lo>clock.deadline_s=>Arrival::Impossible,
            Some([_,hi]) if !c.may_drop && precedes(hi,clock.deadline_s)=>Arrival::Guaranteed,
            _=>Arrival::Possible,
        };
        let missed_width=(arrival!=Arrival::Guaranteed).then(||prior.clone());
        let worst=missed_width.clone().unwrap_or_else(||on_time.width.clone());
        debug_assert!(on_time.width<=prior);
        scores.push(DeadlineScore{on_time,arrival,missed_width,worst});
    }
    let best=scores.iter().map(|s|&s.worst).min().expect("nonempty bank");
    let winners:Vec<_>=(best<&prior).then(||scores.iter().enumerate().filter_map(|(i,s)|
        if &s.worst==best {Some(i)} else {None}).collect()).unwrap_or_default();
    let status=if winners.is_empty() {"no_guaranteed_gain"} else {"issued"};
    Ok(DeadlinePlan{status,prior:Some(prior),candidates:scores,winners,on_time_winner})
}

#[cfg(test)]
mod tests {
    use super::*;
    fn at(t:f64)->[ApertureTimeAtom;1]{[ApertureTimeAtom{time_s:t,weight:1}]}
    fn row<'a>(id:&'a str,atoms:&'a [ApertureTimeAtom],window:Option<[f64;2]>,drop:bool)->DeadlineCandidate<'a> {
        DeadlineCandidate{reference:ReferenceCandidate{id,atoms,symmetric_read_error_v:Some(0.)},
            receipt_clock_id:"clock",receipt_window_s:window,may_drop:drop}
    }
    fn clock()->DeadlineClock<'static>{DeadlineClock{clock_id:"clock",plan_at_s:0.25,deadline_s:3.5,
        prior_available_at_s:Some(0.),qualified_common_clock:true,ordered_ties:true}}
    fn run(clock:&DeadlineClock<'_>, rows:&[DeadlineCandidate<'_>])->Result<DeadlinePlan,String>{
        rank_reference_by_deadline(&at(4.),&at(10.),[0.,10.],0.,Some(1.),true,clock,rows)
    }
    fn width(n:i64)->Exact {cf(&Rat::from_i64(n))}
    #[test]
    fn stronger_if_on_time_but_worse_by_actual_issue_deadline(){
        let (a,b)=(at(1.),at(3.));
        let p=run(&clock(),&[row("B",&b,Some([3.25,4.]),false),row("A",&a,Some([1.5,2.]),false)]).unwrap();
        assert_eq!(p.status(),"issued");assert_eq!(p.winner_id(),Some("A"));
        assert_eq!(p.on_time_only_winner_id(),Some("B"));assert_eq!(p.prior_width_cf(),Some(width(8)));
        let (a,b)=(&p.candidates()[0],&p.candidates()[1]);
        assert_eq!(a.on_time_width_cf(),width(6));assert_eq!(a.worst_width_cf(),width(6));assert!(a.no_arrival_width_cf().is_none());
        assert_eq!(b.on_time_width_cf(),width(2));assert_eq!(b.worst_width_cf(),width(8));assert_eq!(b.no_arrival_width_cf(),Some(width(8)));
    }
    #[test]
    fn missing_drop_always_late_and_unordered_cutoff_do_not_fake_gains(){
        let (a,b)=(at(1.),at(3.));let mut c=clock();c.ordered_ties=false;
        for (w,drop,arrival) in [(None,false,"not_guaranteed_by_deadline"),(Some([3.1,3.2]),true,"not_guaranteed_by_deadline"),
            (Some([4.,5.]),false,"not_observable_by_deadline"),(Some([3.5,3.5]),false,"not_guaranteed_by_deadline")] {
            let p=run(&c,&[row("A",&a,None,true),row("B",&b,w,drop)]).unwrap();
            assert_eq!(p.status(),"no_guaranteed_gain");assert_eq!(p.winner_id(),None);
            assert!(p.tied_best_ids().is_empty());assert_eq!(p.candidates()[1].arrival_status(),arrival);
        }
        c.ordered_ties=true;
        assert_eq!(run(&c,&[row("B",&b,Some([3.5,3.5]),false)]).unwrap().winner_id(),Some("B"));
        c.ordered_ties=false;
        let below=f64::from_bits(3.5_f64.to_bits()-1);
        assert_eq!(run(&c,&[row("B",&b,Some([3.,below]),false)]).unwrap().winner_id(),Some("B"));
    }
    #[test]
    fn require_complete_apertures_prior_clock_and_future_target_support(){
        let r=[ApertureTimeAtom{time_s:1.,weight:100},ApertureTimeAtom{time_s:3.,weight:1}];
        assert!(run(&clock(),&[row("R",&r,Some([2.,2.]),false)]).is_err()); // weighted centroid would have passed
        let mut c=clock();c.plan_at_s=1.01;
        assert_eq!(run(&c,&[row("R",&r,Some([3.,3.1]),false)]).unwrap().status(),"candidate_started_or_unordered_at_selection");
        let mut c=clock();c.prior_available_at_s=Some(10.);
        assert_eq!(run(&c,&[row("R",&r,Some([3.,3.1]),false)]).unwrap().status(),"prior_unavailable_at_selection");
        let mut c=clock();c.qualified_common_clock=false;
        assert_eq!(run(&c,&[row("R",&r,Some([3.,3.1]),false)]).unwrap().status(),"unqualified_deadline_clock");
        let mut r0=row("R",&r,Some([3.,3.1]),false);r0.receipt_clock_id="other";
        assert_eq!(run(&clock(),&[r0]).unwrap().status(),"incomparable_receipt_clock");
        let targets=[ApertureTimeAtom{time_s:3.4,weight:1},ApertureTimeAtom{time_s:5.,weight:20}];
        let q=rank_reference_by_deadline(&targets,&at(10.),[0.,10.],0.,Some(1.),true,&clock(),&[row("R",&r,None,false)]).unwrap();
        assert_eq!(q.status(),"target_started_or_unordered_at_deadline");assert!(q.prior_width_cf().is_none());
    }
    #[test]
    fn controls_with_equal_gain_retain_all_ties_but_not_input_order(){
        let a=at(1.);
        let bank=[row("z",&a,Some([1.,2.]),false),row("a",&a,Some([1.,1.5]),false)];
        let p=run(&clock(),&bank).unwrap();assert_eq!(p.tied_best_ids(),["a","z"]);
        assert_eq!(p.winner_id(),Some("a"));
    }
}
