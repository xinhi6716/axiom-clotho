//! A genuinely forward control choice: one available point anchor, one planned
//! calibration (at most), and one future point target. No right-end anchor.
//! Silence is assumed non-informative: the entire original prior remains when
//! there is no qualified result by issue. Delivery windows are external facts,
//! and time equality requires explicit ordering on the common clock.
use crate::{iv_forest_rational::Rat, iv_short_clock_moments::Exact, iv_square_joint_exact_triplet::cf};
use std::collections::BTreeSet;
type Band=[Rat;2];
fn f(x:f64)->Rat {Rat::from_f64(x)}
fn enc(b:&Band)->[Exact;2] {[cf(&b[0]),cf(&b[1])]}
fn gain(b:&Band)->Rat {b[1].sub(&b[0])}
fn grow(b:&Band,r:&Rat)->Band {[b[0].sub(r),b[1].add(r)]}
fn intersect(a:&Band,b:&Band)->Band {[a[0].clone().max(b[0].clone()),a[1].clone().min(b[1].clone())]}
fn before(a:f64,b:f64,ties:bool)->bool {a<b || (a==b && ties)}

#[derive(Clone,Copy,Debug)]
pub struct PointDeadline {
    pub plan_at:f64,
    pub issue_at:f64,
    pub target_at:f64,
    pub clock_qualified:bool,
    pub ordered_ties:bool,
    pub drift_qualified:bool,
    pub noninformative_delivery:bool,
    pub rate:Option<f64>,
    pub anchor_time:f64,
    pub anchor_available_at:Option<f64>,
    pub anchor_zero:[f64;2],
}

#[derive(Clone,Debug)]
pub struct PlannedPoint<'a> {
    pub id:&'a str,
    pub time:f64,
    pub error:f64,
    pub latest_receipt:Option<f64>,
    pub same_clock:bool,
    pub may_drop:bool,
}

#[derive(Clone,Debug)]
pub struct PointCandidateScore {
    id:String, time:f64, error:Rat,
    arrival:&'static str,
    pre_read:Band, after_reach:Rat,
    on_time:Option<Rat>, robust:Rat,
}
impl PointCandidateScore {
    pub fn id(&self)->&str {&self.id}
    pub fn arrival_status(&self)->&'static str {self.arrival}
    pub fn on_time_width_cf(&self)->Option<Exact> {self.on_time.as_ref().map(cf)}
    pub fn robust_width_cf(&self)->Exact {cf(&self.robust)}
}

#[derive(Clone,Debug)]
pub struct PointDeadlinePlan {
    status:&'static str, prior:Option<Band>, candidates:Vec<PointCandidateScore>,
    best:Vec<usize>, on_time_best:Option<usize>, cfg:PointDeadline,
}

impl PointDeadlinePlan {
    pub fn status(&self)->&'static str {self.status}
    pub fn prior_cf(&self)->Option<[Exact;2]> {self.prior.as_ref().map(enc)}
    pub fn prior_width_cf(&self)->Option<Exact> {self.prior.as_ref().map(|b|cf(&gain(b)))}
    pub fn winner_id(&self)->Option<&str> {self.best.first().map(|&i|self.candidates[i].id())}
    pub fn tied_best_ids(&self)->Vec<&str> {self.best.iter().map(|&i|self.candidates[i].id()).collect()}
    pub fn on_time_only_winner_id(&self)->Option<&str> {self.on_time_best.map(|i|self.candidates[i].id())}
    pub fn candidates(&self)->&[PointCandidateScore] {&self.candidates}
}

fn finite_nonneg(x:f64)->bool { x.is_finite() && x>=0. }

/// Exact prior/ontime width/worst-width ordering, no observations accepted.
/// On-time width conditional on receiving a read is a comparator, not a promise.
/// With report y and hard error e, intersect the reachable calibration band with
/// [y-e,y+e], then propagate to target. The largest intersection has width
/// min(pre-read width,2e), attained by centering at the band's midpoint.
pub fn plan_point_by_deadline(cfg:PointDeadline, bank:&[PlannedPoint<'_>])->Result<PointDeadlinePlan,String> {
    let malformed=!([cfg.plan_at,cfg.issue_at,cfg.target_at,cfg.anchor_time,cfg.anchor_zero[0],cfg.anchor_zero[1]]
        .iter().all(|x|x.is_finite()))||cfg.anchor_zero[0]>cfg.anchor_zero[1]
        || cfg.plan_at>cfg.issue_at || cfg.issue_at>cfg.target_at
        || cfg.anchor_available_at.map_or(false,|t|!t.is_finite()||t<cfg.anchor_time)
        || cfg.rate.map_or(false,|r|!finite_nonneg(r));
    let mut ids=BTreeSet::new();
    if malformed || bank.is_empty() || bank.len()>32 || bank.iter().any(|c|
        c.id.is_empty() || c.id.len()>160 || c.id.trim()!=c.id || c.id.chars().any(char::is_control)
        || !ids.insert(c.id) || !c.time.is_finite() || c.time<cfg.plan_at || !finite_nonneg(c.error)
        || c.latest_receipt.map_or(false,|t|!t.is_finite() || (c.same_clock && t<c.time))) {
        return Err("Expected ordered finite times and anchor band, 1..32 unique planned future controls, and physically possible same-clock receipt bounds".into());
    }
    let stop=|status|PointDeadlinePlan{status,prior:None,candidates:vec![],best:vec![],on_time_best:None,cfg};
    if !cfg.clock_qualified || !cfg.drift_qualified || !cfg.noninformative_delivery {
        return Ok(stop("unqualified_forward_model"));
    }
    if !before(cfg.issue_at,cfg.target_at,cfg.ordered_ties) {
        return Ok(stop("unresolved_issue_target_tie"));
    }
    if cfg.anchor_available_at.map_or(true,|t|!before(t,cfg.plan_at,cfg.ordered_ties)) {
        return Ok(stop("anchor_not_known_at_plan"));
    }
    let Some(rate)=cfg.rate else {return Ok(stop("missing_rate"));};
    let radius=|a,b| f(b).sub(&f(a)).mul(&f(rate));
    let base=cfg.anchor_zero.map(f);
    let prior=grow(&base,&radius(cfg.anchor_time,cfg.target_at));
    let pw=gain(&prior);
    let rows:Vec<_>=bank.iter().map(|c| {
        let comparable=before(cfg.plan_at,c.time,cfg.ordered_ties)
            && before(c.time,cfg.issue_at,cfg.ordered_ties);
        let arrival=if !comparable { "point_cannot_qualify_before_issue" }
            else if !c.same_clock { "foreign_delivery_clock" }
            else if c.may_drop { "may_drop" }
            else if c.latest_receipt.map_or(true,|t|!before(t,cfg.issue_at,cfg.ordered_ties)) {
                "no_timely_delivery_bound"
            } else {"guaranteed_by_issue"};
        let (pre_read,after_reach,on_time)=if comparable {
            let p=grow(&base,&radius(cfg.anchor_time,c.time));
            let s=radius(c.time,cfg.target_at);let err=f(c.error);
            let width=gain(&p).min(err.add(&err)).add(&s.add(&s));
            (p,s,Some(width))
        } else {(base.clone(),f(0.),None)};
        let robust=if arrival=="guaranteed_by_issue" {
            on_time.clone().expect("on-time score for guaranteed delivery")
        } else {pw.clone()};
        PointCandidateScore{id:c.id.into(),time:c.time,error:f(c.error),arrival,pre_read,after_reach,on_time,robust}
    }).collect();
    let mut p=PointDeadlinePlan{status:"no_guaranteed_gain",prior:Some(prior),
        candidates:rows,best:vec![],on_time_best:None,cfg};
    p.candidates.sort_by(|a,b|a.id.cmp(&b.id));
    let best=p.candidates.iter().map(|c|&c.robust).min().expect("nonempty bank");
    if best<&pw {
        p.status="selected";
        p.best=p.candidates.iter().enumerate().filter_map(|(i,c)|(&c.robust==best).then_some(i)).collect();
    }
    p.on_time_best=p.candidates.iter().enumerate().filter_map(|(i,c)|c.on_time.as_ref().map(|w|(i,w)))
        .min_by(|(i,w),(j,v)|w.cmp(v).then(i.cmp(j))).map(|(i,_)|i);
    Ok(p)
}

#[derive(Clone,Copy,Debug)]
pub struct ReceivedPoint<'a> {
    pub id:&'a str,
    pub event_at:f64,
    pub available_at:Option<f64>,
    pub same_clock:bool,
    pub report:f64,
}

#[derive(Debug)]
pub struct PointIssue {status:&'static str, support:Option<Band>}
impl PointIssue {
    pub fn status(&self)->&'static str {self.status}
    pub fn support_cf(&self)->Option<[Exact;2]> {self.support.as_ref().map(enc)}
}

impl PointDeadlinePlan {
    /// Apply only the chosen read if on-time and identity-matched; no search on
    /// delivered voltages. A failed delivery retains the exact original prior,
    /// does not fabricate a zero, and does not publish the unavailable report.
    /// This interprets declared receipt timestamps, not a signed clock service.
    pub fn issue(&self, received:Option<ReceivedPoint<'_>>)->Result<PointIssue,String> {
        let stop=|status|PointIssue{status,support:None};
        let fallback=|status|PointIssue{status,support:self.prior.clone()};
        let Some(&i)=self.best.first() else {
            if received.is_some() {return Err("No selected operator may consume a result".into());}
            return Ok(fallback(self.status));
        };
        let Some(read)=received else {return Ok(fallback("no_qualified_receipt"))};
        let c=&self.candidates[i];
        if read.id!=c.id || read.event_at.to_bits()!=c.time.to_bits() {
            return Err("Delayed report must match the frozen selected point and event time".into());
        }
        if read.available_at.map_or(false,|t|!t.is_finite() || (read.same_clock && t<read.event_at)) {
            return Err("A point result cannot be available before its event".into());
        }
        if !read.same_clock || read.available_at.map_or(true,|t|!before(t,self.cfg.issue_at,self.cfg.ordered_ties)) {
            return Ok(fallback("no_qualified_receipt"));
        }
        if !read.report.is_finite() {return Err("A consumed report must be finite".into());}
        let y=f(read.report);
        let p=intersect(&c.pre_read,&[y.sub(&c.error),y.add(&c.error)]);
        if p[0]>p[1] { return Ok(stop("incompatible_qualified_report")); }
        Ok(PointIssue{status:"conditioned_by_issue",support:Some(grow(&p,&c.after_reach))})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn cfg()->PointDeadline {PointDeadline {plan_at:0.,issue_at:3.,target_at:4.,clock_qualified:true,ordered_ties:true,
        drift_qualified:true,noninformative_delivery:true,rate:Some(1.),anchor_time:0.,anchor_available_at:Some(0.),anchor_zero:[0.,0.]}}
    fn op(id:&str,t:f64,latest:f64,err:f64)->PlannedPoint<'_> {PlannedPoint{id,time:t,error:err,
        latest_receipt:Some(latest),same_clock:true,may_drop:false}}
    #[test]
    fn next_point_is_best_if_on_time_but_loses_with_a_no_arrival_branch() {
        let p=plan_point_by_deadline(cfg(),&[op("A",1.,2.,0.),op("B",2.,3.5,0.)]).unwrap();
        assert_eq!(p.winner_id(),Some("A"));assert_eq!(p.on_time_only_winner_id(),Some("B"));
        assert_eq!(p.prior_width_cf(),Some(cf(&f(8.))));
        assert_eq!(p.candidates()[0].robust_width_cf(),cf(&f(6.)));
        assert_eq!(p.candidates()[1].robust_width_cf(),cf(&f(8.)));
        assert_eq!(p.candidates()[1].on_time_width_cf(),Some(cf(&f(4.))));
        let p=plan_point_by_deadline(cfg(),&[op("A",1.,3.5,0.),op("B",2.,3.5,0.)]).unwrap();
        assert_eq!(p.status(),"no_guaranteed_gain");assert_eq!(p.winner_id(),None);
    }
    #[test]
    fn no_receipt_keeps_both_prior_endpoints_and_late_report_is_not_used() {
        let p=plan_point_by_deadline(cfg(),&[op("A",1.,2.,0.)]).unwrap();
        for report in [-1.,0.,1.,100.] {
            let r=ReceivedPoint{id:"A",event_at:1.,available_at:Some(3.5),same_clock:true,report};
            let x=p.issue(Some(r)).unwrap();assert_eq!(x.status(),"no_qualified_receipt");
            assert_eq!(x.support_cf(),p.prior_cf());
        }
        let r=ReceivedPoint{id:"A",event_at:1.,available_at:Some(2.),same_clock:true,report:1.};
        assert_eq!(p.issue(Some(r)).unwrap().support_cf(),Some(enc(&[-2.,4.].map(f))));
        assert_eq!(p.issue(Some(ReceivedPoint{report:2.,..r})).unwrap().status(),"incompatible_qualified_report");
        assert!(p.issue(Some(ReceivedPoint{id:"B",..r})).is_err());
    }
    #[test]
    fn all_binary_half_steps_reach_the_exact_worst_width_with_bounded_error() {
        for t in 1..=3 {for err in 0..=4 {
            let mut c=cfg();c.anchor_zero=[-0.5,0.5];
            let p=plan_point_by_deadline(c,&[op("p",t as f64,3.,err as f64/2.)]).unwrap();
            let s=&p.candidates()[0];let mut oracle=0;
            // All half-grid attained values, with all half-grid reports.
            for yy in -20..=20 {
                let mut lo=99;let mut hi=-99;
                for zt in -2*t-1..=2*t+1 {if (yy as i32-zt).abs()<=err {
                    lo=lo.min(zt-2*(4-t));hi=hi.max(zt+2*(4-t));
                }}
                oracle=oracle.max(hi-lo);
            }
            assert_eq!(s.on_time_width_cf(),Some(cf(&f(oracle as f64/2.))));
        }}
    }
    #[test]
    fn refuses_retrospective_anchor_and_unordered_receipt_tie() {
        let mut c=cfg();c.anchor_available_at=Some(0.5);
        assert_eq!(plan_point_by_deadline(c,&[op("P",1.,2.,0.)]).unwrap().status(),"anchor_not_known_at_plan");
        c=cfg();c.ordered_ties=false;c.anchor_time=-1.;c.anchor_available_at=Some(-0.5);
        let p=plan_point_by_deadline(c,&[op("P",1.,3.,0.)]).unwrap();
        assert_eq!(p.status(),"no_guaranteed_gain");
    }
}
