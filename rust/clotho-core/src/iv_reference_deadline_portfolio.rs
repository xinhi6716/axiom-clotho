//! Choose a portfolio over explicitly admissible *joint* receipt scenarios.
//!
//! The scope is a fixed conservative estimator: among the requested controls
//! actually available, use the one with the smallest preregistered worst width
//! (lexical ID for ties). Select that ID from the receipt mask only, never the
//! reported voltages. No receipt means exactly the prior. We do **not** claim
//! that ignoring the other on-time readings is optimal for a multi-read fit.
//!
//! If receipt scenarios are complete, exogenous, and unchanged by taking
//! a subset of acquisitions, each scenario's selected marginal section is
//! attainable and its width is exact for this policy. The robust portfolio
//! objective is the maximum of those widths. Marginal on-time frequencies
//! do not determine the set of admissible joint scenarios. A bus backlog,
//! state-based trigger, mutually exclusive operator, or incomplete scenario
//! model requires a different qualification; do not synthesize independence.
//!
//! We minimize width, then number of requested controls (at most budget),
//! then the sorted ID list. No strict improvement over the prior means abstain.

use super::{cf, name_ok, Arrival, DeadlinePlan, Exact, Rat};
use std::collections::{BTreeMap,BTreeSet};

#[derive(Clone, Copy, Debug)]
pub struct DeliveryScenario<'a> {
    pub id: &'a str,
    /// IDs which would deliver by the deadline on the common registered clock.
    pub arrived_ids: &'a [&'a str],
}

#[derive(Clone, Debug)]
pub struct ScenarioUse {
    id: String,
    used_id: Option<String>,
    width: Rat,
}
impl ScenarioUse {
    pub fn id(&self)->&str {&self.id}
    /// None means do not consume a voltage and keep the full original prior.
    pub fn used_id(&self)->Option<&str> {self.used_id.as_deref()}
    pub fn worst_width_cf(&self)->Exact {cf(&self.width)}
}

#[derive(Clone, Debug)]
pub struct DeadlinePortfolio {
    status: &'static str,
    prior: Option<Rat>,
    worst: Option<Rat>,
    selected: Vec<String>,
    tied_minimal: usize,
    scenarios: Vec<ScenarioUse>,
}
impl DeadlinePortfolio {
    pub fn status(&self)->&'static str {self.status}
    pub fn selected_ids(&self)->&[String] {&self.selected}
    pub fn tied_minimal_portfolios(&self)->usize {self.tied_minimal}
    pub fn worst_width_cf(&self)->Option<Exact> {self.worst.as_ref().map(cf)}
    pub fn prior_width_cf(&self)->Option<Exact> {self.prior.as_ref().map(cf)}
    pub fn scenario_actions(&self)->&[ScenarioUse] {&self.scenarios}
}

fn unissued(status:&'static str)->DeadlinePortfolio{
    DeadlinePortfolio{status,prior:None,worst:None,selected:Vec::new(),tied_minimal:0,scenarios:Vec::new()}
}

/// Exact minimax for at most 16 prequalified single-reference controls, a
/// budget of 1..=4 concurrent requests, and 1..=128 externally predeclared
/// distinct receipt masks. No probabilities. For, e.g., 'exactly one of A,B
/// arrives', supply both singleton masks, not independent Bernoulli flags.
/// Evidence for the model and concurrent operator independence is external.
pub fn choose_deadline_portfolio(
    plan:&DeadlinePlan, budget:usize, scenarios:&[DeliveryScenario<'_>],
    exhaustive_exogenous_subset_stable:bool, concurrent_operators_qualified:bool,
)->Result<DeadlinePortfolio,String>{
    if !(1..=4).contains(&budget) || scenarios.is_empty() || scenarios.len()>128 {
        return Err("need a budget of 1..4 and 1..128 registered scenarios".into());
    }
    let Some(prior)=plan.prior.as_ref() else {return Ok(unissued(plan.status()));};
    let n=plan.candidates.len();
    if n>16 || budget>n {return Err("portfolio requires budget <= candidate count <= 16".into());}
    let ids:BTreeMap<_,_>=plan.candidates.iter().enumerate().map(|(i,c)|(c.id(),i)).collect();
    let mut forced=0u32;let mut impossible=0u32;
    for (i,c) in plan.candidates.iter().enumerate() {
        match c.arrival { Arrival::Guaranteed=>forced|=1<<i,Arrival::Impossible=>impossible|=1<<i,_=>{} }
    }
    let mut states=Vec::with_capacity(scenarios.len());let mut known=BTreeSet::new();let mut masks=BTreeSet::new();
    for s in scenarios {
        if !name_ok(s.id) || !known.insert(s.id) || s.arrived_ids.len()>n {
            return Err("invalid scenario ID or excessive receipt set".into());
        }
        let mut m=0u32;
        for id in s.arrived_ids {
            let &i=ids.get(id).ok_or("receipt scenario includes unregistered control")?;
            let b=1<<i;
            if m&b!=0{return Err("duplicate control in a receipt scenario".into());}
            m|=b;
        }
        if m&forced!=forced || m&impossible!=0 {
            return Err("joint receipt scenario contradicts an individual hard arrival bound".into());
        }
        if !masks.insert(m){return Err("duplicate joint receipt mask".into());}
        states.push((s.id,m));
    }
    if !exhaustive_exogenous_subset_stable {return Ok(unissued("unqualified_joint_delivery_scenarios"));}
    if !concurrent_operators_qualified {return Ok(unissued("unqualified_concurrent_operators"));}
    states.sort_unstable_by_key(|&(id,_)| id);

    // Rank once in exact arithmetic. Within each mask the best action is
    // admissible independent of actual observed values, even for equal ranks.
    let mut widths=plan.candidates.iter().map(|x|&x.on_time.width).collect::<Vec<_>>();
    widths.push(prior);widths.sort();widths.dedup();
    let prior_rank=widths.binary_search(&prior).expect("included prior");
    let rank:Vec<_>=plan.candidates.iter().map(|x|widths.binary_search(&&x.on_time.width)
        .expect("included response width")).collect();
    // n<=16 makes all 2^n masks representable in usize even on 32-bit hosts.
    let limit=1usize<<n;
    // Sentinel n = no selected receipt. 'prior' is itself an allowed fallback.
    let mut action=vec![n;limit];let mut ranks=vec![prior_rank;limit];
    for m in 1..limit {
        let i=m.trailing_zeros() as usize;let rest=m&(m-1);let other=action[rest];
        // Smaller index = lexically smaller ID: the parent plan guarantees ordering.
        if rank[i]<ranks[rest] || (rank[i]==ranks[rest] && i<other) {
            action[m]=i;ranks[m]=rank[i];
        } else {action[m]=other;ranks[m]=ranks[rest];}
    }
    let mut best_rank=prior_rank;let mut best_size=0usize;let mut best_ids=Vec::new();
    let mut best_mask=0usize;let mut tied=0usize;
    for mask in 1..limit {
        let count=mask.count_ones() as usize;
        if count>budget {continue;}
        let score=states.iter().map(|&(_,s)|ranks[mask&(s as usize)]).max().expect("nonempty scenarios");
        if score>=prior_rank || score>best_rank || (score==best_rank && count>best_size) {continue;}
        let indices=(0..n).filter(|&i|mask&(1<<i)!=0).collect::<Vec<_>>();
        if score<best_rank || count<best_size {
            best_rank=score;best_size=count;best_ids=indices;best_mask=mask;tied=1;
        } else {
            tied+=1;
            if indices<best_ids {best_ids=indices;best_mask=mask;}
        }
    }
    let scenarios=states.into_iter().map(|(id,state)|{
        let i=action[best_mask&(state as usize)];
        if i==n { ScenarioUse{id:id.into(),used_id:None,width:prior.clone()} }
        else { let c=&plan.candidates[i];ScenarioUse{id:id.into(),used_id:Some(c.id().into()),width:c.on_time.width.clone()} }
    }).collect();
    Ok(DeadlinePortfolio{status:if best_mask==0{"no_guaranteed_gain"}else{"issued"},
        prior:Some(prior.clone()),worst:Some(widths[best_rank].clone()),
        selected:best_ids.iter().map(|&i|plan.candidates[i].id().to_owned()).collect(),
        tied_minimal:tied,scenarios})
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::{rank_reference_by_deadline,DeadlineCandidate,DeadlineClock};
    use super::super::super::{ApertureTimeAtom,ReferenceCandidate};
    fn s<'a>(id:&'a str,arrived_ids:&'a [&'a str])->DeliveryScenario<'a>{DeliveryScenario{id,arrived_ids}}
    fn bank(times:&[(f64,&'static str)], guaranteed:Option<&str>)->DeadlinePlan{
        let a:Vec<_>=times.iter().map(|(t,_)|[ApertureTimeAtom{time_s:*t,weight:1}]).collect();
        let target=[ApertureTimeAtom{time_s:4.,weight:1}]; let base=[ApertureTimeAtom{time_s:10.,weight:1}];
        let c=DeadlineClock{clock_id:"common",plan_at_s:0.25,deadline_s:3.5,prior_available_at_s:Some(0.),qualified_common_clock:true,ordered_ties:true};
        let rows:Vec<_>=times.iter().zip(&a).map(|((t,id),v)|DeadlineCandidate{
            reference:ReferenceCandidate{id,atoms:v,symmetric_read_error_v:Some(0.)},
            receipt_clock_id:"common",receipt_window_s:Some([*t,3.4]),may_drop:guaranteed!=Some(*id)}).collect();
        rank_reference_by_deadline(&target,&base,[0.,10.],0.,Some(1.),true,&c,&rows).unwrap()
    }
    fn bound(x:i64)->Option<Exact>{Some(cf(&Rat::from_i64(x)))}
    #[test]
    fn identical_marginal_delivery_rates_do_not_determine_minimax_portfolio(){
        let p=bank(&[(1.,"A"),(3.,"B")],None);
        assert_eq!(p.status(),"no_guaranteed_gain");
        let exclusive=[s("one-A",&["A"]),s("one-B",&["B"])];
        let correlated=[s("both",&["A","B"]),s("neither",&[])];
        // Both equiprobable illustrations have the same 1/2 marginal for A
        // and B; probabilities are neither used nor accepted by the solver.
        let robust=choose_deadline_portfolio(&p,2,&exclusive,true,true).unwrap();
        assert_eq!(robust.status(),"issued");assert_eq!(robust.selected_ids(),["A","B"]);
        assert_eq!(robust.worst_width_cf(),bound(6));assert_eq!(robust.prior_width_cf(),bound(8));
        assert_eq!(robust.scenario_actions()[0].used_id(),Some("A"));assert_eq!(robust.scenario_actions()[1].used_id(),Some("B"));
        for r in [choose_deadline_portfolio(&p,2,&correlated,true,true).unwrap(),
            choose_deadline_portfolio(&p,1,&exclusive,true,true).unwrap()] {
            assert_eq!(r.status(),"no_guaranteed_gain");assert!(r.selected_ids().is_empty());
            assert_eq!(r.worst_width_cf(),bound(8));assert_eq!(r.tied_minimal_portfolios(),0);
            assert!(r.scenario_actions().iter().all(|s|s.used_id().is_none()));
        }
    }
    #[test]
    fn minimum_cardinality_and_lexical_ties_and_hard_conflict(){
        let p=bank(&[(1.,"A"),(3.,"C"),(3.,"B")],Some("A"));
        let states=[s("all",&["A","B","C"])];
        let q=choose_deadline_portfolio(&p,3,&states,true,true).unwrap();
        assert_eq!(q.selected_ids(),["B"]);assert_eq!(q.worst_width_cf(),bound(2));
        assert_eq!(q.tied_minimal_portfolios(),2);assert_eq!(q.scenario_actions()[0].used_id(),Some("B"));
        assert!(choose_deadline_portfolio(&p,1,&[s("bad",&["B"])],true,true).is_err());
        assert!(choose_deadline_portfolio(&p,1,&[s("bad",&["A","not-registered"])],true,true).is_err());
        assert!(choose_deadline_portfolio(&p,1,&[s("bad",&["A","A"])],true,true).is_err());
        assert!(choose_deadline_portfolio(&p,1,&[s("same",&["A"]),s("same",&["A","B"])],true,true).is_err());
        assert!(choose_deadline_portfolio(&p,1,&[s("s",&["A"]),s("t",&["A"])],true,true).is_err());
        assert!(choose_deadline_portfolio(&p,3,&states,false,true).unwrap().worst_width_cf().is_none());
        assert!(choose_deadline_portfolio(&p,3,&states,true,false).unwrap().worst_width_cf().is_none());
    }
    #[test]
    fn exact_portfolio_against_direct_roster_enumeration(){
        // Independent point-width formula in this fixture: 2*(4-t).
        let names=["A","B","C","D"];let times=[0.5,1.,2.,3.];
        let p=bank(&[(3.,"D"),(2.,"C"),(1.,"B"),(0.5,"A")],None);
        for seed in 0..32 {
            let states:Vec<usize>=(0..16).filter(|&m|(m*11+seed*7)%13 < (seed%5+3)).collect();
            let idstrings:Vec<_>=states.iter().map(|m|m.to_string()).collect();
            let lists:Vec<Vec<_>>=states.iter().map(|&m|(0..4).filter(|&i|m&(1<<i)!=0).map(|i|names[i]).collect()).collect();
            let scenarios:Vec<_>=lists.iter().zip(&idstrings).map(|(v,id)|s(id,v)).collect();
            for k in 1..=3 {
                let q=choose_deadline_portfolio(&p,k,&scenarios,true,true).unwrap();
                let mut oracle=Vec::new();
                for pick in 0u32..16 {
                    let ids:Vec<_>=(0..4).filter(|&i|pick&(1<<i)!=0).collect();
                    if ids.len()>k {continue;}
                    let worst=states.iter().map(|s|ids.iter().filter(|&&i|s&(1<<i)!=0)
                        .map(|&i|(2.*(4.-times[i])) as i64).min().unwrap_or(8)).max().unwrap();
                    oracle.push((worst,ids.len(),ids));
                }
                oracle.sort();let (w,size,first)=&oracle[0];
                assert_eq!(q.worst_width_cf(),bound(*w));
                let ids:Vec<_>=first.iter().map(|&i|names[i].to_owned()).collect();
                assert_eq!(q.selected_ids(),ids);
                if *w<8 {assert_eq!(q.tied_minimal_portfolios(),oracle.iter().filter(|(a,b,_)| a==w && b==size).count());}
            }
        }
    }
}
