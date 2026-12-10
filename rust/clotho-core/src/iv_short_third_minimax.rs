//! A separately precommitted design objective: minimize the worst *remaining
//! diameter in k* after one more real-valued report. This is not the count of
//! separated pairs. Only fixed affine voltage laws are eligible. The actual
//! endpoints can have different atom lists if their induced laws agree.
//!
//! Two worlds with k=x,z admit a common report iff |b| |x-z| <= e_hi-e_lo
//! for y=a+b*k and signed acquisition error true-minus-reported in [e_lo,e_hi].
//! Maximizing their distance gives exactly sup_report diam(K | report).
//! Every reported maximum below comes with two original feasible worlds and
//! one common report; it is not twice a nominal estimation standard error.
use super::*;
use super::super::Rat;

#[derive(Clone,Debug)]
pub struct MinimaxBank(ThirdBank);
impl SharedHardBandPlan {
    /// Freeze this particular objective and all candidate contracts before
    /// either mixed reading is supplied. There is no post-read fallback.
    pub fn freeze_third_minimax_bank(self, bank:&[ThirdCandidate])->Result<MinimaxBank,String> {
        Ok(MinimaxBank(self.freeze_third_bank(bank)?))
    }
}

#[derive(Copy,Clone,Debug,PartialEq,Eq)]
pub enum MinimaxStatus {
    Selected, NoStrictImprovement, NoCompatiblePrior,
    UnqualifiedCandidate, FractionDependentCandidate, DisconnectedNonrationalOutsideScope,
}
/// An exactly attained width, always the difference between the two listed
/// kappa values in ascending order. The optional rational form is redundant;
/// unlike the endpoint expression, it need not exist in the quadratic field.
#[derive(Clone,Debug)]
pub struct AttainedLoss {
    pub width_endpoints:[A;2],
    pub width_rational:Option<A>,
    pub prior_worlds:[SharedWitness;2],
    pub actual_v:[A;2],
    pub common_report_v:A,
    pub affine_intercept_v:A,
    pub affine_slope_v:A,
}
#[derive(Clone,Debug)]
pub struct MinimaxIssued {
    inner:IssuedThird,
    pub status:MinimaxStatus,
    /// In frozen order. None means that the entire comparison was not issued.
    pub forecasts:Option<Vec<AttainedLoss>>,
    /// All tied strict-improvement minimizers, including the first selected.
    pub tied_ids:Vec<String>,
}
impl MinimaxIssued {
    pub fn issued(&self)->&IssuedThird { &self.inner }
    pub fn into_selected_issue(self)->IssuedThird { self.inner }
}

#[derive(Clone,Debug,PartialEq,Eq,PartialOrd,Ord)]
enum Loss { Smaller(Rat), Full }
#[derive(Clone,Debug)]
struct Opt { ends:Piece, rational:Option<Rat>, loss:Loss }

fn rat_width(s:&Piece)->Option<Rat> {
    if s[0]==s[1] {return Some(n(0));}
    Some(s[1].x.as_rational()?.sub(s[0].x.as_rational()?))
}

fn farthest(s:&[Piece], cap:Option<&Rat>)->Option<Opt> {
    let (first,last)=(s.first()?,s.last()?);
    let outer=[first[0].clone(),last[1].clone()];
    let full=|rational| Opt{ends:outer.clone(),rational,loss:Loss::Full};
    let Some(d)=cap else {return Some(full(rat_width(&outer)));};
    let right=outer[0].add(&A::embedding(d.clone()));
    if right>=outer[1] {
        let width=if right==outer[1] {Some(d.clone())} else {rat_width(&outer)};
        return Some(full(width));
    }
    if s.len()==1 {
        return Some(Opt{ends:[outer[0].clone(),right],rational:Some(d.clone()),loss:Loss::Smaller(d.clone())});
    }
    // For components [l_i,h_i],[l_j,h_j], all ordered separations in
    // [max(0,l_j-h_i),h_j-l_i] are attained. Never bridge a support hole.
    let intervals=s.iter().map(|p|Some([p[0].x.as_rational()?,p[1].x.as_rational()?])).collect::<Option<Vec<_>>>()?;
    let mut best:Option<(Rat,Piece)>=None;
    for (i,[li,hi]) in intervals.iter().copied().enumerate() {
        for [lj,hj] in intervals[i..].iter().copied() {
            if lj.sub(hi)>*d {continue;}
            let dist=hj.sub(li).min(d.clone());
            if best.as_ref().map_or(true,|(v,_)|dist>*v) {
                let x=li.clone().max(lj.sub(&dist));
                let z=x.add(&dist);
                best=Some((dist,[A::embedding(x),A::embedding(z)]));
            }
        }
    }
    best.map(|(d,ends)|Opt{ends,rational:Some(d.clone()),loss:Loss::Smaller(d)})
}

fn witness(j:&Joint,e:&Entry,law:&Aff,o:Opt)->AttainedLoss {
    let y=std::array::from_fn(|i|A::from_line(law,&o.ends[i]));
    let common=std::cmp::max(y[0].clone(),y[1].clone()).sub(&A::embedding(e.error[1].clone()));
    // The two world's errors may differ, but each is authorized by the same
    // registered *signed* interval. Use comparisons across fields, never
    // subtract unrelated quadratic endpoint values.
    debug_assert!(y.iter().all(|z| common<=z.sub(&A::embedding(e.error[0].clone()))));
    AttainedLoss {
        prior_worlds:std::array::from_fn(|i|j.witness_with(&o.ends[i],None).expect("attained prior world")),
        width_endpoints:o.ends,width_rational:o.rational.map(A::embedding),actual_v:y,common_report_v:common,
        affine_intercept_v:A::embedding(law.a.clone()),affine_slope_v:A::embedding(law.b.clone()),
    }
}

impl MinimaxBank {
    pub fn issue(&self,refs:&[RawBand],mixed:[&ReportedMixedShort;2],second:Option<&SecondBands>,
                 still_qualified:bool)->Result<MinimaxIssued,String> {
        let prior=self.0.prior.profile_reported(refs,mixed,second,still_qualified)?;
        let mut out=MinimaxIssued{inner:IssuedThird{prior,bank:self.0.bank.clone(),summaries:vec![],selected:None},
            status:MinimaxStatus::NoCompatiblePrior,forecasts:None,tied_ids:vec![]};
        if out.inner.prior.status!=SharedStatus::Compatible {return Ok(out);}
        let j=out.inner.prior.joint.as_ref().expect("compatible nonempty support");
        if self.0.bank.iter().any(|e|!e.candidate.independently_qualified) {
            out.status=MinimaxStatus::UnqualifiedCandidate;return Ok(out);
        }
        let mut opts=Vec::new();
        for e in &self.0.bank {
            let l=row_law(&e.rows[0],&j.first.coeff);
            let r=row_law(&e.rows[1],&j.first.coeff);
            if l.a!=r.a || l.b!=r.b {
                out.status=MinimaxStatus::FractionDependentCandidate;return Ok(out);
            }
            let magnitude=if l.b<n(0) {n(0).sub(&l.b)} else {l.b.clone()};
            let d=(!zero(&magnitude)).then(||e.error[1].sub(&e.error[0]).div(&magnitude));
            let Some(o)=farthest(&j.support,d.as_ref()) else {
                out.status=MinimaxStatus::DisconnectedNonrationalOutsideScope;return Ok(out);
            };
            opts.push((o.loss.clone(),witness(j,e,&l,o)));
        }
        let best=opts.iter().map(|v|&v.0).min().expect("nonempty registered bank");
        if *best<Loss::Full {
            for (i,(loss,_)) in opts.iter().enumerate().filter(|(_,v)|&v.0==best) {
                debug_assert_eq!(loss,best);
                out.inner.selected.get_or_insert(i);
                out.tied_ids.push(self.0.bank[i].candidate.id.clone());
            }
            out.status=MinimaxStatus::Selected;
        } else {out.status=MinimaxStatus::NoStrictImprovement;}
        out.forecasts=Some(opts.into_iter().map(|(_,w)|w).collect());
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::super::{issue_shared,MixedErrorOffsets,tests::{setup,qual}};
    fn q(v:i64,d:i64)->Rat {n(v).div(&n(d))}
    fn a(v:i64,d:i64)->A {A::embedding(q(v,d))}
    fn atom(i:f64)->ClockAtom {ClockAtom{time:1.,current_a:i,weight:1}}
    fn fixed(id:&str,op:Vec<ClockAtom>,error:[f64;2])->ThirdCandidate {
        ThirdCandidate{id:id.into(),operators:[op.clone(),op],true_minus_reported_v:error,independently_qualified:true}
    }
    fn example(bank:&[ThirdCandidate],clip:bool)->MinimaxIssued {
        let(mut d,e,first,refs,m)=setup();
        if clip {d.prior_k=Some([1./32.,1./16.]);}
        let errors=[&m[0],&m[1]].map(|r|MixedErrorOffsets{id:r.id.clone(),true_minus_reported_v:[-1./1024.,1./1024.]});
        let reports=m.map(|r|ReportedMixedShort{id:r.id,reported_v:r.volts[0]});
        let before=issue_shared(&d,&e,qual(),true,&first).unwrap().freeze_mixed_errors(errors,true).unwrap();
        before.freeze_third_minimax_bank(bank).unwrap().issue(&refs,[&reports[0],&reports[1]],None,true).unwrap()
    }
    #[test]
    fn minimax_one_island_achieves_real_width_where_separation_cannot_select() {
        let repeat=fixed("repeat",vec![atom(-0.5)],[0.;2]);
        let split=fixed("split",vec![atom(-2.),atom(1.)],[-1./1024.,1./1024.]);
        let mut biased=split.clone();biased.id="biased".into();biased.true_minus_reported_v=[1./128.,5./512.];
        let issue=example(&[repeat,split.clone(),biased],true);
        assert_eq!(issue.status,MinimaxStatus::Selected);
        assert_eq!(issue.issued().k_components().unwrap().len(),1);
        assert_eq!(issue.issued().selected().unwrap().id,"split");assert_eq!(issue.tied_ids,["split","biased"]);
        let candidates=issue.forecasts.as_ref().unwrap();
        assert_eq!(candidates[1].width_rational,Some(a(1,1728)));
        assert_eq!(candidates[1].affine_intercept_v,a(145,64));
        assert_eq!(candidates[1].affine_slope_v,a(-27,8));
        for (i,s) in [a(1,1024),a(5,512)].into_iter().enumerate() {
            let w=&candidates[1+i];assert_eq!(w.width_endpoints[0].add(&a(1,1728)),w.width_endpoints[1]);
            assert_eq!(w.actual_v[0].sub(&s),w.common_report_v);
            for (o,world) in w.prior_worlds.iter().enumerate() {assert_eq!(world.kappa,w.width_endpoints[o]);}
        }
        let actual=ReportedMixedShort{id:"split".into(),reported_v:2185./1024.};
        let score=issue.issued().condition(&actual,&split.operators,true).unwrap();
        let groups=score.by_prior_island.unwrap();
        assert_eq!(groups[0][0].kappa,[a(67,1728),a(17,432)]);
        assert_eq!(groups[0][0].endpoints[0].prior.fraction_b,a(2957,14021));
        assert_eq!(groups[0][0].endpoints[1].prior.fraction_b,a(739,3481));
    }
    #[test]
    fn rational_union_is_not_the_hull_and_zero_gain_never_selects() {
        let pieces=[[a(0,1),a(1,1)],[a(4,1),a(5,1)]];
        for (d,expected) in [(0,0),(1,1),(2,1),(3,3),(4,4),(5,5),(6,5)] {
            let o=farthest(&pieces,Some(&n(d))).unwrap();assert_eq!(o.rational,Some(n(expected)));
            assert_eq!(o.ends[0].add(&a(expected,1)),o.ends[1]);
            assert!(o.ends.iter().all(|k|pieces.iter().any(|p|p[0]<=*k && *k<=p[1])));
        }
        let repeat=fixed("repeat",vec![atom(-0.5)],[0.;2]);
        let issue=example(&[repeat],true);
        assert_eq!(issue.status,MinimaxStatus::NoStrictImprovement);assert!(issue.issued().selected().is_none());
    }
    #[test]
    fn never_drop_an_unsupported_competitor_to_manufacture_a_winner() {
        let split=fixed("split",vec![atom(-2.),atom(1.)],[-1./1024.,1./1024.]);
        let mut other=split.clone();other.id="other".into();other.operators[0]=vec![atom(-0.5)];
        let h=example(&[split.clone(),other.clone()],true);assert_eq!(h.status,MinimaxStatus::FractionDependentCandidate);
        assert!(h.forecasts.is_none() && h.issued().selected().is_none());
        other.independently_qualified=false;
        let h=example(&[split,other],true);assert_eq!(h.status,MinimaxStatus::UnqualifiedCandidate);
        assert!(h.forecasts.is_none() && h.issued().selected().is_none());
    }
    #[test]
    fn one_island_in_different_quadratic_fields_does_not_round_or_subtract_across_fields() {
        let sqrt=|d:i64| roots(&[n(-d),n(0),n(1)]).unwrap().pop().unwrap();
        let s=[[sqrt(2),sqrt(5)]];
        let complete=farthest(&s,Some(&n(1))).unwrap();
        assert_eq!(complete.loss,Loss::Full);assert!(complete.rational.is_none());
        assert_eq!(complete.ends,s[0]);
        let narrow=farthest(&s,Some(&q(1,2))).unwrap();
        assert_eq!(narrow.rational,Some(q(1,2)));assert_eq!(narrow.ends[1],sqrt(2).add(&a(1,2)));
    }
}
