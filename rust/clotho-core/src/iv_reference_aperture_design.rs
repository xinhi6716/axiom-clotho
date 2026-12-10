//! Select an independent finite reference read **before** any reference report
//! or held target, using the registered operators and hard error bounds only.
//! The loss is the full remaining width of the signed first-minus-second target
//! after that report. Minimize the worst possible such loss over a fixed bank.
//!
//! Let K be the compact convex joint set of (reported reference, contrast).
//! The raw bounded-slope paths through equal endpoints c are symmetric under
//! b(t) -> 2c-b(t). An additive error in [-e,e] preserves symmetry of K about
//! (c,0). The upper conditional envelope is concave; the lower is convex;
//! their difference W(x) is concave and satisfies W(2c-x)=W(x). Therefore
//! W(c)>=W(x) for every feasible x. Its value follows from a SINGLE exact
//! upper support solve with raw reference in [c-e,c+e]; reflecting its
//! increments gives the attaining lower path. No report had to equal c.
//! The argument fails with asymmetric path restrictions or biased/one-sided
//! reporting errors. This is neither average-case optimality nor evidence that
//! a chosen read will be acquired or available in time.

#[path = "iv_reference_aperture_deadline.rs"]
pub mod deadline;

use super::{cf, profile::knot_values, reference_design, zero, ApertureTimeAtom, Exact, Rat};
use std::collections::BTreeSet;

/// An option is a separate, preregistered control (never a target label).
/// A common acquisition may not masquerade as an independently noisy option.
#[derive(Clone, Debug)]
pub struct ReferenceCandidate<'a> {
    pub id: &'a str,
    pub atoms: &'a [ApertureTimeAtom],
    pub symmetric_read_error_v: Option<f64>,
}

/// Attaining witnesses refer to the hypothetical worst report, not a real read.
#[derive(Clone, Debug)]
pub struct CandidateScore {
    id: String,
    width: Rat,
    bounds: [Rat; 2],
    raw_reference: [Rat; 2],
    paths: [Vec<[Rat; 2]>; 2],
}

impl CandidateScore {
    pub fn id(&self) -> &str { &self.id }
    pub fn worst_width_cf(&self) -> Exact { cf(&self.width) }
    pub fn bounds_at_worst_cf(&self) -> [Exact; 2] { [cf(&self.bounds[0]), cf(&self.bounds[1])] }
    pub fn attained_reference_cf(&self) -> [Exact; 2] { [cf(&self.raw_reference[0]), cf(&self.raw_reference[1])] }
    pub fn witness_paths_cf(&self) -> [Vec<[Exact; 2]>; 2] {
        std::array::from_fn(|i| self.paths[i].iter().map(|[t, v]| [cf(t), cf(v)]).collect())
    }
}

#[derive(Clone, Debug)]
pub struct ReferencePlan {
    status: &'static str,
    unconditioned_width: Option<Rat>,
    candidates: Vec<CandidateScore>,
    winners: Vec<usize>,
}

impl ReferencePlan {
    pub fn status(&self) -> &'static str { self.status }
    /// The deterministic tie break is lexical identifier, not caller order.
    pub fn winner_id(&self) -> Option<&str> {
        self.winners.first().map(|&i| self.candidates[i].id())
    }
    pub fn tied_best_ids(&self) -> Vec<&str> {
        self.winners.iter().map(|&i| self.candidates[i].id()).collect()
    }
    /// Same target and original drift assumptions, without using a control.
    pub fn unconditioned_width_cf(&self) -> Option<Exact> {
        self.unconditioned_width.as_ref().map(cf)
    }
    /// Every registered control, ordered by ID; no partial ranking on HOLD.
    pub fn candidates(&self) -> &[CandidateScore] { &self.candidates }
}

/// Register 1..32 named alternatives. True physical path equivalence, a
/// realizable finite aperture, trace-independent hard errors and equal known
/// endpoint offsets require independent support. Missing one candidate's
/// error prevents a ranking of the full bank; it does not silently disqualify
/// that candidate. No available_at/issue_at evidence is inferred here.
pub fn rank_reference_apertures(
    first: &[ApertureTimeAtom], second: &[ApertureTimeAtom], endpoint_times_s: [f64; 2],
    same_endpoint_zero_v: f64, rate_v_per_s: Option<f64>, independently_qualified: bool,
    candidates: &[ReferenceCandidate<'_>],
) -> Result<ReferencePlan, String> {
    if candidates.is_empty() || candidates.len() > 32 {
        return Err("register 1..32 reference candidates".into());
    }
    let mut ids = BTreeSet::new();
    let mut designs = Vec::with_capacity(candidates.len());
    for c in candidates {
        if c.id.is_empty() || c.id.len()>160 || c.id.trim()!=c.id || c.id.chars().any(char::is_control) || !ids.insert(c.id) {
            return Err("distinct valid registered reference identifiers required".into());
        }
        if c.symmetric_read_error_v.map_or(false, |e| !e.is_finite() || e < 0.) {
            return Err("nonnegative finite candidate symmetric error required".into());
        }
        designs.push(reference_design(first, second, c.atoms, endpoint_times_s, same_endpoint_zero_v, rate_v_per_s)?);
    }
    let hold = |status| ReferencePlan { status, unconditioned_width: None, candidates: Vec::new(), winners: Vec::new() };
    if !independently_qualified { return Ok(hold("unqualified_reference_design")); }
    if rate_v_per_s.is_none() { return Ok(hold("missing_drift_rate")); }
    if candidates.iter().any(|c| c.symmetric_read_error_v.is_none()) { return Ok(hold("missing_reference_error")); }

    let mut scores = Vec::with_capacity(candidates.len());
    let mut unconditioned_width = None;
    for (c, d) in candidates.iter().zip(designs) {
        let d = d.expect("validated finite rate");
        let e = Rat::from_f64(c.symmetric_read_error_v.expect("checked complete bank"));
        let band = [d.center.sub(&e), d.center.add(&e)];
        let neg_b: Vec<_> = d.b.iter().map(|b| zero().sub(b)).collect();
        let upper = d.optimum(true, &band, &neg_b)?;
        let lower = d.at(upper.increments.iter().map(|v| zero().sub(v)).collect());
        let width = upper.contrast.sub(&lower.contrast);
        if unconditioned_width.is_none() {
            let prior = d.pick(&d.a, &d.b).contrast;
            unconditioned_width = Some(prior.add(&prior));
        }
        scores.push(CandidateScore {
            id: c.id.into(), width,
            bounds: [lower.contrast.clone(), upper.contrast.clone()],
            raw_reference: [lower.reference.clone(), upper.reference.clone()],
            paths: [knot_values(&d, &lower), knot_values(&d, &upper)],
        });
    }
    scores.sort_by(|a,b|a.id.cmp(&b.id));
    let best = &scores.iter().min_by(|a,b|a.width.cmp(&b.width)).expect("nonempty bank").width;
    let winners = scores.iter().enumerate().filter_map(|(i,s)| if &s.width==best {Some(i)} else {None}).collect();
    Ok(ReferencePlan { status: "issued", unconditioned_width, candidates: scores, winners })
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::profile::reference_read_profile;

    fn atoms(ts: &[(f64,u32)]) -> Vec<ApertureTimeAtom> {
        ts.iter().map(|&(time_s,weight)|ApertureTimeAtom{ time_s, weight }).collect()
    }
    fn candidate<'a>(id:&'a str, atoms:&'a [ApertureTimeAtom], e:f64) -> ReferenceCandidate<'a> {
        ReferenceCandidate { id, atoms, symmetric_read_error_v:Some(e) }
    }
    fn certify(c:&CandidateScore,e:f64,span:[f64;2],center:f64,a:&[ApertureTimeAtom],b:&[ApertureTimeAtom],r:&[ApertureTimeAtom]) {
        let z=Rat::from_f64(center);
        let e=Rat::from_f64(e);
        for i in 0..2 {
            let trace=&c.paths[i];
            assert_eq!(trace.first().unwrap(),&[Rat::from_f64(span[0]),z.clone()]);
            assert_eq!(trace.last().unwrap(),&[Rat::from_f64(span[1]),z.clone()]);
            let read=|measure:&[ApertureTimeAtom]|{
                let mut total=0_i64;
                let mut sum=zero();
                for atom in measure {
                    let w=i64::from(atom.weight); total+=w;
                    let t=Rat::from_f64(atom.time_s);
                    let v=&trace.iter().find(|q|q[0]==t).unwrap()[1];
                    sum=sum.add(&v.mul(&Rat::from_i64(w)));
                }
                sum.div(&Rat::from_i64(total))
            };
            assert_eq!(read(a).sub(&read(b)),c.bounds[i]);
            assert_eq!(read(r),c.raw_reference[i]);
            let err=z.sub(&c.raw_reference[i]);
            assert!(err<=e && err>=zero().sub(&e));
        }
    }

    #[test]
    fn same_centroid_alternatives_reverse_rank_with_target_and_registered_resolution() {
        let point=atoms(&[(0.5,1)]);
        let ends=atoms(&[(0.,1),(1.,1)]);
        let wide=atoms(&[(0.25,1),(0.75,1)]);
        let bank=|e| [candidate("A-finite",&wide,0.),candidate("B-point",&point,e)];
        let run=|f:&[ApertureTimeAtom],e|rank_reference_apertures(f,&ends,[0.,1.],2.,Some(1.),true,&bank(e)).unwrap();
        let p=run(&point,0.);
        assert_eq!(p.winner_id(),Some("B-point"));
        assert_eq!(p.unconditioned_width_cf(),Some(cf(&Rat::from_i64(1))));
        // Collapsing both true acquisition operators to their common centroid
        // would incorrectly tie these at width 0.
        assert_eq!(p.candidates()[0].worst_width_cf(),cf(&Rat::from_f64(0.5)));
        assert_eq!(p.candidates()[1].worst_width_cf(),cf(&zero()));
        let q=run(&wide,0.);
        assert_eq!(q.winner_id(),Some("A-finite"));
        assert_eq!(run(&point,0.25).tied_best_ids(),vec!["A-finite","B-point"]);
        assert_eq!(run(&point,f64::from_bits(0.25_f64.to_bits()+1)).winner_id(),Some("A-finite"));
        assert_eq!(run(&point,f64::from_bits(0.25_f64.to_bits()-1)).winner_id(),Some("B-point"));
        for (score,opt) in p.candidates().iter().zip(&bank(0.)) {
            certify(score,0.,[0.,1.],2.,&point,&ends,opt.atoms);
        }
    }

    #[test]
    fn worst_center_agrees_with_independent_complete_report_polygons_and_every_attained_edge_extremum() {
        let centers=[0.,3.,2_f64.powi(53)];
        let endpoint=atoms(&[(0.,1),(1.,1)]);
        let target=atoms(&[(0.25,1),(0.5,3),(0.875,2)]);
        let a=atoms(&[(0.5,1)]); let b=atoms(&[(0.25,1),(0.75,1)]);
        let c=atoms(&[(0.,1),(0.25,2),(0.5,2),(0.875,2),(1.,1)]);
        for center in centers {
            for eps in [0., 0.0625, 0.25] {
                let bank=[candidate("z",&a,eps),candidate("c",&b,eps/2.),candidate("a",&c,3.*eps/2.)];
                let p=rank_reference_apertures(&target,&endpoint,[0.,1.],center,Some(1.),true,&bank).unwrap();
                assert_eq!(p.candidates().iter().map(|x|x.id()).collect::<Vec<_>>(),vec!["a","c","z"]);
                for opt in bank.iter(){
                    let profile=reference_read_profile(&target,&endpoint,opt.atoms,[0.,1.],center,Some(1.),opt.symmetric_read_error_v,true).unwrap();
                    let score=p.candidates().iter().find(|s|s.id()==opt.id).unwrap();
                    assert_eq!(profile.section(center).unwrap().bounds_cf(),Some(score.bounds_at_worst_cf()));
                    certify(score,opt.symmetric_read_error_v.unwrap(),[0.,1.],center,&target,&endpoint,opt.atoms);
                    // W(x) is piecewise linear on the union of the two
                    // boundary knot lists; checking every knot checks all x.
                    assert_eq!(profile.max_width_on_recorded_hulls_for_tests(),score.width);
                }
            }
        }
    }

    #[test]
    fn do_not_discard_an_unqualified_candidate_or_allow_impossible_bank_data_to_hide_behind_a_hold() {
        let a=atoms(&[(0.5,1)]);
        let mut bank=[candidate("z",&a,0.),candidate("a",&a,0.)];
        let run=|opts:&[ReferenceCandidate<'_>],rate,ok|rank_reference_apertures(&a,&a,[0.,1.],0.,rate,ok,opts);
        let p=run(&bank,Some(0.),true).unwrap();
        assert_eq!(p.winner_id(),Some("a")); assert_eq!(p.tied_best_ids(),vec!["a","z"]);
        assert_eq!(p.unconditioned_width_cf(),Some(cf(&zero())));
        bank[1].symmetric_read_error_v=None;
        let p=run(&bank,Some(1.),true).unwrap();assert_eq!(p.status(),"missing_reference_error");
        assert!(p.winner_id().is_none() && p.candidates().is_empty() && p.unconditioned_width_cf().is_none());
        assert_eq!(run(&bank,None,true).unwrap().status(),"missing_drift_rate");
        assert_eq!(run(&bank,Some(0.),false).unwrap().status(),"unqualified_reference_design");
        bank[1].id="z";assert!(run(&bank,None,false).is_err());
        for invalid in [""," name","bad\nname"] {bank[1].id=invalid;assert!(run(&bank,None,false).is_err());}
        assert!(run(&[],Some(1.),true).is_err());
        let mut x=vec![candidate("x",&a,0.);33];x[10].id="y";
        assert!(run(&x,Some(1.),true).is_err());
        let bad=atoms(&[(0.5,0)]);assert!(run(&[candidate("x",&bad,0.)],None,false).is_err());
        assert!(run(&[candidate("x",&a,f64::NAN)],Some(1.),false).is_err());
    }
}
