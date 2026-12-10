//! Pre-register a finite bank of candidate third SHORT operators, then choose
//! a discriminating read using **only the first two mixed readouts**, their
//! fixed references and any previously allowed second-size evidence. All three
//! use the same physical fraction p. A fully attained fixed window is the
//! special case of identical endpoint operators. No clock, aperture or
//! measurement accuracy is inferred from a packet's numeric values.

use super::{
    clock_row, f, hardbands, in_span, n, product, roots, row_law, valid_band,
    valid_id, zero, Aff, AlgebraicValue as A, ClockAtom, Joint, Piece,
    RawBand, ReportedMixedShort, Row, SecondBands, SharedHardBandPlan,
    SharedProfile, SharedStatus, SharedWitness, Span,
};
use std::collections::BTreeSet;

#[path = "iv_short_third_condition.rs"]
mod condition;
pub use condition::{ThirdCondition, ThirdConditionStatus, ThirdKComponent, ThirdRawWitness};

#[derive(Clone,Debug)]
pub struct ThirdCandidate {
    pub id: String,
    /// Two independently normalized attained operators; p is the fraction of B.
    pub operators: [Vec<ClockAtom>;2],
    /// Independently qualified closed bounds for actual minus reported volts.
    pub true_minus_reported_v: [f64;2],
    /// Covers this candidate's same route, common p, attained operators,
    /// unchanged clock/fixture and signed acquisition error.
    pub independently_qualified: bool,
}

#[derive(Clone,Debug)]
struct Entry { candidate:ThirdCandidate, rows:[Row;2], error:Span }
#[derive(Clone,Debug)]
pub struct ThirdBank { prior:SharedHardBandPlan, bank:Vec<Entry> }

impl SharedHardBandPlan {
    /// Freeze the complete ordered roster and all error contracts BEFORE
    /// viewing either original mixed readout. No held third voltage argument.
    pub fn freeze_third_bank(self, bank:&[ThirdCandidate]) -> Result<ThirdBank,String> {
        if bank.is_empty() || bank.len()>16 {return Err("expected 1..16 preregistered candidate windows".into());}
        let p=&self.plan;
        let mut names:BTreeSet<&str>=p.first.ref_ids.iter().map(String::as_str)
            .chain([p.first_size_id.as_str(),&p.first.second_id,&p.first.mixed_id,&p.extra_id]).collect();
        let mut entries=Vec::with_capacity(bank.len());
        for w in bank {
            if !valid_id(&w.id) || !names.insert(&w.id) || !valid_band(w.true_minus_reported_v) {
                return Err("expected a distinct candidate ID and finite ordered signed error".into());
            }
            let rows=[clock_row(&w.id,&w.operators[0],&p.clock_cols)?,
                      clock_row(&w.id,&w.operators[1],&p.clock_cols)?];
            if w.operators.iter().flatten().any(|v| !in_span(&f(v.current_a),&p.current_window)) {
                return Err("third operator exceeds the registered fixture current window".into());
            }
            entries.push(Entry{candidate:w.clone(),rows,error:w.true_minus_reported_v.map(f)});
        }
        Ok(ThirdBank{prior:self,bank:entries})
    }
}

#[derive(Clone,Debug)]
struct Point { k:A, p:A, y:A }

/// Each endpoint includes ONE full earlier-read and active-pair assignment;
/// fraction_b need not be the lower bound of the prior fraction interval.
#[derive(Clone,Debug)]
pub struct PredictedEndpoint {
    pub prior_witness:SharedWitness,
    pub actual_v:A,
    pub reported_v:A,
}

#[derive(Clone,Debug)]
pub struct ThirdCandidateForecast {
    pub id:String,
    /// In original k-island order, [minimum report, maximum report].
    /// None means no issued prior or candidate not independently qualified.
    pub by_island:Option<Vec<[PredictedEndpoint;2]>>,
    /// Number of unordered pairs whose closed reported supports are disjoint.
    pub separated_pairs:usize,
}

#[derive(Clone,Debug)]
pub struct IssuedThird {
    prior:SharedProfile, bank:Vec<Entry>, summaries:Vec<ThirdCandidateForecast>, selected:Option<usize>,
}

fn difference(a:&[super::Rat;3],b:&[super::Rat;3])->[super::Rat;3] {
    std::array::from_fn(|i|a[i].sub(&b[i]))
}

fn projected(old:[&[Aff;2];2],bands:&[Span;2],p:&Span,components:&[Piece],law:&[Aff;2])
    -> Vec<[Point;2]> {
    let step=law[1].sub(&law[0]);
    let one=Aff{a:n(1),b:n(0)};
    let constant=|v:&super::Rat|Aff{a:v.clone(),b:n(0)};
    // Every finite active p boundary is N(k)/D(k), or a constant.
    let mut curves=vec![(constant(&p[0]),one.clone()),(constant(&p[1]),one)];
    let mut events=BTreeSet::new();
    let mut add=|poly:[super::Rat;3]| {
        if let Some(xs)=roots(&poly) {events.extend(xs);}
    };
    add([step.a.clone(),step.b.clone(),n(0)]);
    for (i,prior) in old.iter().enumerate() {
        let g=prior[1].sub(&prior[0]);
        // If g vanishes everywhere, the earlier certified k support already
        // enforces this row and it cannot introduce a fraction boundary.
        if zero(&g.a) && zero(&g.b) {continue;}
        add([g.a.clone(),g.b.clone(),n(0)]);
        for y in &bands[i] {curves.push((constant(y).sub(&prior[0]),g.clone()));}
    }
    for (i,(num,den)) in curves.iter().enumerate() {
        for (on,od) in &curves[..i] {
            add(difference(&product(num,od),&product(on,den)));
        }
        // On an active fraction boundary the actual future response is
        // W(k)/D(k), W = Y_A D + (Y_B-Y_A) N, deg W<=2, deg D<=1.
        // Its stationary points have at most quadratic degree, even when
        // their field differs from that of the island endpoints.
        let a=product(&law[0],den); let b=product(&step,num);
        let w:[super::Rat;3]=std::array::from_fn(|i|a[i].add(&b[i]));
        add([w[1].mul(&den.a).sub(&w[0].mul(&den.b)),
             n(2).mul(&w[2]).mul(&den.a),w[2].mul(&den.b)]);
    }
    components.iter().map(|piece|{
        let mut xs:BTreeSet<A>=events.range(piece[0].clone()..=piece[1].clone()).cloned().collect();
        xs.extend(piece.iter().cloned());
        let mut ext:Option<[Point;2]>=None;
        for k in xs {
            // At a pole recompute the complete interval, never evaluate 0/0
            // or project only a single one-sided continuation.
            let ps=hardbands::fraction_at(old,bands,p,&k)
                .expect("every point of an attained k component has a common fraction");
            let a=A::from_line(&law[0],&k); let g=A::from_line(&step,&k);
            for v in ps {
                let point=Point{k:k.clone(),y:a.add(&g.mul(&v)),p:v};
                match &mut ext {
                    None=>ext=Some([point.clone(),point]),
                    Some([lo,hi])=>{
                        if point.y<lo.y {*lo=point.clone();}
                        if point.y>hi.y {*hi=point;}
                    }
                }
            }
        }
        ext.expect("closed nonempty k component")
    }).collect()
}

fn forecast(j:&Joint,e:&Entry)->Vec<[PredictedEndpoint;2]> {
    let law=std::array::from_fn(|i|row_law(&e.rows[i],&j.first.coeff));
    projected([&j.first.law,&j.extra_laws], &j.bands, &j.first.f.p, &j.support, &law)
        .into_iter().map(|[lo,hi]|{
        let endpoint=|w:Point,offset:&super::Rat|PredictedEndpoint{
            prior_witness:j.witness_with(&w.k,Some(&w.p)).expect("extremum reconstructs all previous raw reads"),
            reported_v:w.y.sub(&A::embedding(offset.clone())),actual_v:w.y,
        };
        [endpoint(lo,&e.error[1]), endpoint(hi,&e.error[0])]
    }).collect()
}

/// Closed intervals that merely touch do not distinguish a read.
fn separated(lo_a:&A,hi_a:&A,lo_b:&A,hi_b:&A)->bool {hi_a<lo_b || hi_b<lo_a}

impl ThirdBank {
    /// Use the same frozen signed hard errors for the first two reported
    /// reads. Within any nonempty k-component the total feasible set is
    /// compact and connected: every k fibre is a closed interval in p;
    /// a separation into two disjoint compact sets would separate their
    /// projections or disconnect a fibre. Its continuous scalar image is
    /// therefore exactly one closed interval, not merely a bounding box.
    pub fn issue(&self,refs:&[RawBand],mixed:[&ReportedMixedShort;2],second:Option<&SecondBands>,
                 still_qualified:bool)->Result<IssuedThird,String>{
        let prior=self.prior.profile_reported(refs,mixed,second,still_qualified)?;
        let mut summaries=Vec::new();
        let mut selected=None;let mut best=0;
        for (i,e) in self.bank.iter().enumerate() {
            let parts=prior.joint.as_ref().filter(|_|e.candidate.independently_qualified).map(|j|forecast(j,e));
            let mut count=0;
            if let Some(v)=&parts {for a in 0..v.len(){for b in 0..a{
                if separated(&v[a][0].reported_v,&v[a][1].reported_v,&v[b][0].reported_v,&v[b][1].reported_v) {count+=1;}
            }}}
            if count>best {selected=Some(i);best=count;}
            summaries.push(ThirdCandidateForecast{id:e.candidate.id.clone(),by_island:parts,separated_pairs:count});
        }
        Ok(IssuedThird{prior,bank:self.bank.clone(),summaries,selected})
    }
}

impl IssuedThird {
    pub fn prior_status(&self)->SharedStatus {self.prior.status}
    pub fn k_components(&self)->Option<Vec<[A;2]>> {self.prior.k_components()}
    pub fn candidates(&self)->&[ThirdCandidateForecast] {&self.summaries}
    /// First registered candidate maximizing strictly separated pairs.
    /// None if no pair can be guaranteed distinguishable with the roster.
    /// This is not an optimum over unregistered operators or a success rate.
    pub fn selected(&self)->Option<&ThirdCandidate> {Some(&self.bank[self.selected?].candidate)}
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::{issue_shared, MixedErrorOffsets, ExactAlgebraic};
    use super::super::tests::{setup,qual};

    fn a(t:f64,i:f64,w:u32)->ClockAtom {ClockAtom{time:t,current_a:i,weight:w}}
    fn q(a:i64,b:i64)->super::super::Rat {n(a).div(&n(b))}
    fn av(a:i64,b:i64)->A {A::embedding(q(a,b))}
    fn lin(a:i64,b:i64)->Aff {Aff{a:n(a),b:n(b)}}
    fn window(id:&str, ops:[Vec<ClockAtom>;2], e:[f64;2])->ThirdCandidate {
        ThirdCandidate{id:id.into(),operators:ops,true_minus_reported_v:e,independently_qualified:true}
    }
    fn fixed(id:&str, op:Vec<ClockAtom>, e:[f64;2])->ThirdCandidate {window(id,[op.clone(),op],e)}
    fn calc(bank:&[ThirdCandidate],sigma:f64,state:bool)->Result<IssuedThird,String>{
        let (d,e,first,refs,m)=setup();
        let errors=[&m[0],&m[1]].map(|r|MixedErrorOffsets{id:r.id.clone(),true_minus_reported_v:[-sigma,sigma]});
        let reads=m.map(|r|ReportedMixedShort{id:r.id,reported_v:r.volts[0]});
        let issue=issue_shared(&d,&e,qual(),true,&first)?.freeze_mixed_errors(errors,true)?.freeze_third_bank(bank)?;
        issue.issue(&refs,[&reads[1],&reads[0]],None,state)
    }

    #[test]
    fn same_mean_attained_third_moment_selects_a_read_without_a_third_label() {
        let candidate=fixed("split",vec![a(1.,-2.,1),a(1.,1.,1)],[-13./128.,13./128.]);
        let mut ties=candidate.clone();ties.id="tie".into();
        let mut wide=candidate.clone();wide.id="wide".into();wide.true_minus_reported_v=[-27./256.,27./256.];
        let z=calc(&[fixed("repeat",vec![a(1.,-0.5,1)],[0.;2]),wide,candidate,ties],1./1024.,true).unwrap();
        assert_eq!(z.selected().unwrap().id,"split");
        assert_eq!(z.candidates().iter().map(|s|s.separated_pairs).collect::<Vec<_>>(),[0,0,1,1]);
        let ks=z.k_components().unwrap();
        let bands=z.candidates()[2].by_island.as_ref().unwrap();
        assert_eq!(ks.len(),2);
        let law=Aff{a:q(145,64),b:q(-27,8)};
        for (part,ends) in ks.iter().zip(bands) {
            for i in 0..2 {
                let e=&ends[i];
                assert_eq!(e.prior_witness.kappa,part[1-i]);
                assert_eq!(e.actual_v,A::from_line(&law,&part[1-i]));
                assert_eq!(e.reported_v,e.actual_v.sub(&av(if i==0{13}else{-13},128)));
                assert!(e.prior_witness.fraction_range[0]<=e.prior_witness.fraction_b);
                assert!(e.prior_witness.fraction_b<=e.prior_witness.fraction_range[1]);
            }
        }
        // Under a single attained point both branches give precisely the same raw.
        for e in z.candidates()[0].by_island.as_ref().unwrap().iter().flatten() {
            assert_eq!(e.actual_v,av(145,64));
        }
    }

    #[test]
    fn the_third_operator_reuses_the_one_realized_fraction_not_a_cartesian_p_box() {
        let (d,_,_,_,m)=setup();
        let z=calc(&[window("same-acquired",d.operators,[0.;2])],0.,true).unwrap();
        assert!(z.selected().is_none());
        let data=z.candidates()[0].by_island.as_ref().unwrap();
        assert_eq!(data.len(),2);
        for e in data.iter().flatten() {
            assert_eq!(e.actual_v,A::embedding(f(m[0].volts[0])));
            assert_eq!(e.actual_v,e.prior_witness.mixed_short_volts[0]);
            assert!(e.prior_witness.endpoint_operator_volts[0][0]!=e.prior_witness.endpoint_operator_volts[0][1]);
        }
    }

    #[test]
    fn extrema_can_be_strictly_inside_an_island_and_need_a_new_quadratic_field() {
        // k in [0,1], (1+k)p=1. Third voltage k/2+p has its unique minimum
        // at sqrt(2)-1, NOT an endpoint of the component or of a p slab.
        let l1=[lin(0,0),lin(1,1)];let l2=[lin(0,0),lin(0,0)];
        let z=[Aff{a:n(0),b:q(1,2)},Aff{a:n(1),b:q(1,2)}];
        let old=[[n(1),n(1)],[n(0),n(0)]];
        let r=projected([&l1,&l2],&old,&[n(0),n(1)],&[[av(0,1),av(1,1)]],&z);
        let [lo,hi]=&r[0];
        assert_eq!(hi.y,av(1,1));
        assert_eq!(lo.k.exact(),ExactAlgebraic::Quadratic {
            linear:super::super::cf(&n(2)),constant:super::super::cf(&n(-1)),upper:true});
        assert_eq!(lo.y.exact(),ExactAlgebraic::Quadratic{
            linear:super::super::cf(&n(1)),constant:super::super::cf(&q(-7,4)),upper:true});
        assert_eq!(lo.p.mul(&lo.k.add(&av(1,1))),av(1,1));
        assert_eq!(lo.y,lo.k.div(&av(2,1)).add(&lo.p));
    }

    #[test]
    fn zero_direction_can_expand_the_attained_fibre_at_an_interior_point() {
        // Only at k=0 may p differ from zero. Third read p has attained
        // closed range [0,1], despite the limit from either side being 0.
        let old=[lin(0,0),lin(0,1)];let silent=[lin(0,0),lin(0,0)];
        let z=[lin(0,0),lin(1,0)];
        let r=projected([&old,&silent],&[[n(0),n(0)],[n(0),n(0)]],
            &[n(0),n(1)],&[[av(-1,1),av(1,1)]],&z);
        assert_eq!(r[0][0].y,av(0,1));assert_eq!(r[0][1].y,av(1,1));
        assert_eq!(r[0][1].k,av(0,1));assert_eq!(r[0][1].p,av(1,1));
    }

    #[test]
    fn ill_formed_unqualified_or_reused_candidates_never_become_a_selected_read() {
        let c=fixed("any",vec![a(0.,1.,1)],[1./32.,1./16.]);
        let mut invalid=c.clone();invalid.id="m1".into();assert!(calc(&[invalid],0.,true).is_err());
        assert!(calc(&[],0.,true).is_err());
        assert!(calc(&[c.clone(),c.clone()],0.,true).is_err());
        let mut badly=c.clone();badly.operators[1][0].current_a=3.;assert!(calc(&[badly],0.,true).is_err());
        let mut unfixed=c.clone();unfixed.independently_qualified=false;
        let h=calc(&[unfixed],0.,true).unwrap();assert!(h.selected().is_none());
        assert!(h.candidates()[0].by_island.is_none());
        let prior_hold=calc(&[c],0.,false).unwrap();assert_eq!(prior_hold.prior_status(),SharedStatus::AcquisitionUnqualified);
        assert!(prior_hold.candidates()[0].by_island.is_none());
        // Explicitly retain when endpoints touch (strict separation only).
        assert!(!separated(&av(0,1),&av(1,1),&av(2,2),&av(3,1)));
        assert!(separated(&av(0,1),&av(1,1),&av(9007199254740993,9007199254740992),&av(3,1)));
    }

    #[test]
    fn selected_raw_narrows_one_specific_island_and_reconstructs_all_three() {
        let probe=fixed("split",vec![a(1.,-2.,1),a(1.,1.,1)],[1./64.,1./64.]);
        let z=calc(&[probe.clone()],1./1024.,true).unwrap();
        for (axis,k,report) in [(0,5,2169.),(1,13,1953.)] {
            let value=ReportedMixedShort {id:"split".into(),reported_v:report/1024.};
            let result=z.condition(&value,&probe.operators,true).unwrap();
            assert_eq!(result.status,ThirdConditionStatus::Compatible);
            let groups=result.by_prior_island.unwrap();
            assert_eq!(groups.len(),2);assert!(groups[1-axis].is_empty());
            assert_eq!(groups[axis].len(),1);
            let interval=&groups[axis][0];assert_eq!(interval.kappa,[av(k,128),av(k,128)]);
            let out=&interval.endpoints[0];assert_eq!(out,&interval.endpoints[1]);
            assert_eq!(out.actual_minus_reported_v,av(1,64));
            assert_eq!(out.actual_v,av(report as i64+16,1024));
            assert_eq!(out.prior.kappa,av(k,128));
            assert_eq!(out.prior.fraction_b,out.fraction_range_all_three[0]);
            assert_eq!(out.endpoint_operator_volts,[out.actual_v.clone(),out.actual_v.clone()]);
            assert!(out.prior.mixed_short_volts[0]>=av(143*8-1,1024));
            assert!(out.prior.mixed_short_volts[0]<=av(143*8+1,1024));
            assert!(out.prior.mixed_short_volts[1]>=av(21*128-1,1024));
            assert!(out.prior.mixed_short_volts[1]<=av(21*128+1,1024));
        }
        let invalid=ReportedMixedShort{id:"split".into(),reported_v:2.};
        let rejected=z.condition(&invalid,&probe.operators,true).unwrap();
        assert_eq!(rejected.status,ThirdConditionStatus::Incompatible);
        assert!(rejected.by_prior_island.unwrap().iter().all(Vec::is_empty));
    }

    #[test]
    fn delayed_read_checks_selected_identity_attained_operators_and_external_qualifications() {
        let mut w=fixed("first",vec![a(1.,-2.,1),a(1.,1.,1)],[0.;2]);
        // B has a distinct attained window with the same mean current. It is
        // close to A but depends genuinely on the one physical fraction.
        w.operators[1]=vec![a(1.,-2.,511),a(1.,1.,511),a(1.,-0.5,2)];
        let mut tie=w.clone();tie.id="second".into();
        let z=calc(&[w.clone(),tie.clone()],1./1024.,true).unwrap();
        assert_eq!(z.selected().unwrap().id,"first");
        let report=ReportedMixedShort{id:"first".into(),reported_v:2185./1024.};
        let result=z.condition(&report,&w.operators,true).unwrap();
        assert_eq!(result.status,ThirdConditionStatus::Compatible);
        let groups=result.by_prior_island.unwrap();assert!(groups[1].is_empty());
        for part in &groups[0] { for e in &part.endpoints {
            assert_ne!(e.endpoint_operator_volts[0],e.endpoint_operator_volts[1]);
            let rhs=e.endpoint_operator_volts[0].add(&e.prior.fraction_b.mul(
                &e.endpoint_operator_volts[1].sub(&e.endpoint_operator_volts[0])));
            assert_eq!(rhs,e.actual_v);assert_eq!(e.actual_v,av(2185,1024));
            assert_eq!(e.actual_minus_reported_v,av(0,1));
        }}
        let mut changed=w.operators.clone();changed.swap(0,1);
        assert!(z.condition(&report,&changed,true).is_err());
        changed=w.operators.clone(); changed[0].swap(0,1);
        assert!(z.condition(&report,&changed,true).is_err());
        let other=ReportedMixedShort{id:tie.id,reported_v:report.reported_v};
        assert!(z.condition(&other,&tie.operators,true).is_err());
        let bad=ReportedMixedShort{id:"first".into(),reported_v:f64::NAN};
        assert!(z.condition(&bad,&w.operators,true).is_err());
        let h=z.condition(&report,&w.operators,false).unwrap();
        assert_eq!(h.status,ThirdConditionStatus::AcquisitionUnqualified);assert!(h.by_prior_island.is_none());
        let flat=fixed("no-split",vec![a(1.,-0.5,1)],[0.;2]);
        let unresolved=calc(&[flat.clone()],1./1024.,true).unwrap();
        let none=unresolved.condition(&report,&flat.operators,true).unwrap();
        assert_eq!(none.status,ThirdConditionStatus::NoSelectedWindow);assert!(none.by_prior_island.is_none());
    }
}

#[path = "iv_short_third_minimax.rs"]
pub mod minimax;
