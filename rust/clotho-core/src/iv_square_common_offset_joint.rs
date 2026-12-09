//! Exact consistency of a *single*, independently bounded additive terminal
//! calibration offset shared by repeated static events. Sign convention:
//! `indicated_v + delta = x + r I + k I^3`. Event-specific hard V/I boxes
//! describe attained simultaneous observations, not commands or independent
//! fits. Each event may have its own local solution x but must use ONE delta.
//! No stochastic independence, trajectory selection or physical-cause claim.
//!
//! For a nonconstant local current cell invert its affine law analytically:
//! `w(I)=a+b I+k I^3`. On the cell restricted to the observed current box
//! its exact terminal image is the interval between attained extrema; these
//! occur at endpoints or, for k>0 and b<0, at ±sqrt(-b/(3k)). Flat-current
//! cells retain the whole voltage span. Subtract the indicated voltage band,
//! union cells WITHOUT filling gaps, clip to the independent prior, then
//! intersect the sets from all events. Cross-field order is exact even if
//! different cells contribute unrelated irrational extrema.
use crate::iv_forest_quadratic::{Quad, QuadField};
use crate::iv_forest_rational::Rat;
use crate::iv_square_folded_terminal::{FoldedKind, FoldedRelation, FoldedStatus, FoldedTerminalModel};
use std::cmp::Ordering::{self, Equal, Greater, Less};

type Range = [Quad; 2];
type CellPoint = (Quad, Quad); // (current, corrected terminal voltage)
fn n(i: i64) -> Rat { Rat::from_i64(i) }
fn q(x: Rat) -> Quad { QuadField::new(n(0)).expect("zero field").rational(x) }
fn bq(b: [f64; 2]) -> Range { b.map(|x| q(Rat::from_f64(x))) }
fn valid(b: [f64; 2]) -> bool { b[0].is_finite() && b[1].is_finite() && b[0] <= b[1] }
fn within(a: [f64; 2], b: [f64; 2]) -> bool { a[0] <= b[0] && b[1] <= a[1] }
fn display(x: &Quad) -> [f64; 2] {
    // All public outputs are constrained by finite offset/current bounds.
    x.bracket().map(|v| v.expect("finite independently bounded endpoint"))
}
fn overlap(a: &Range, b: &Range) -> bool { a[0] <= b[1] && b[0] <= a[1] }
fn cap(a: &Range, b: &Range) -> Option<Range> {
    overlap(a,b).then(|| [a[0].clone().max(b[0].clone()), a[1].clone().min(b[1].clone())])
}
fn union(mut ranges: Vec<Range>) -> Vec<Range> {
    ranges.sort_unstable_by(|a,b| a[0].cmp(&b[0]));
    let mut out: Vec<Range> = Vec::with_capacity(ranges.len());
    for r in ranges {
        if let Some(last) = out.last_mut() {
            if last[1] >= r[0] {
                if last[1] < r[1] { last[1] = r[1].clone(); }
                continue;
            }
        }
        out.push(r);
    }
    out
}
// Input sets are already sorted unions of disjoint closed components.
fn intersect(a: &[Range], b: &[Range]) -> Vec<Range> {
    let (mut i,mut j)=(0,0);
    let mut out=Vec::new();
    while i<a.len() && j<b.len() {
        if let Some(c)=cap(&a[i],&b[j]) { out.push(c); }
        match a[i][1].cmp(&b[j][1]) { Less=>i+=1, Greater=>j+=1, Equal=>{i+=1;j+=1;} }
    }
    out
}
fn any_intersect(a: &[Range], b: &[Range]) -> bool {
    let (mut i,mut j)=(0,0);
    while i<a.len() && j<b.len() {
        if a[i][1]<b[j][0] { i+=1; } else if b[j][1]<a[i][0] { j+=1; } else { return true; }
    }
    false
}

#[derive(Clone, Debug)]
struct Graph { a: Rat, b: Rat, k: Rat, domain: [Rat;2], turns: Vec<CellPoint> }
impl Graph {
    fn w(&self, i: &Rat) -> Rat { self.a.add(&i.mul(&self.b.add(&self.k.mul(i).mul(i)))) }
    fn points(&self, lo: &Rat, hi: &Rat) -> Vec<CellPoint> {
        let (l,h)=(q(lo.clone()),q(hi.clone()));
        let mut out=vec![(l.clone(),q(self.w(lo)))];
        for p in &self.turns { if l<p.0 && p.0<h { out.push(p.clone()); } }
        if lo!=hi { out.push((h,q(self.w(hi)))); }
        out
    }
}
#[derive(Clone, Debug)]
enum Cell { Flat{ i: Rat, w: Range }, Graph(Graph) }
impl Cell {
    fn make(p: [f64;2], p1: [f64;2], r: &Rat, k: &Rat) -> Self {
        let [x0,i0]=p.map(Rat::from_f64);
        let [x1,i1]=p1.map(Rat::from_f64);
        if i0==i1 {
            let h=i0.mul(&r.add(&k.mul(&i0).mul(&i0)));
            return Self::Flat { i:i0, w:[q(x0.add(&h)),q(x1.add(&h))] };
        }
        let dx_di=x1.sub(&x0).div(&i1.sub(&i0));
        let a=x0.sub(&dx_di.mul(&i0));
        let b=dx_di.add(r);
        let (lo,hi)=if i0<i1 {(i0,i1)} else {(i1,i0)};
        let mut turns=Vec::new();
        if k.sign()==Greater && b.sign()==Less {
            let d=n(0).sub(&b).div(&n(3).mul(k));
            let field=QuadField::new(d).expect("positive stationary square");
            for sign in [-1,1] {
                let i=field.element(n(0),n(sign));
                if q(lo.clone())<i && i<q(hi.clone()) {
                    // k i³ = -b i/3 exactly at stationarity.
                    let w=field.element(a.clone(),n(2*sign).mul(&b).div(&n(3)));
                    turns.push((i,w));
                }
            }
        }
        Self::Graph(Graph{a,b,k:k.clone(),domain:[lo,hi],turns})
    }
    fn voltage_image(&self, ib: &[Rat;2]) -> Option<Range> {
        match self {
            Self::Flat{i,w} => (ib[0]<=*i && *i<=ib[1]).then(|| w.clone()),
            Self::Graph(g) => {
                let lo=g.domain[0].clone().max(ib[0].clone());
                let hi=g.domain[1].clone().min(ib[1].clone());
                if lo>hi { return None; }
                let s=g.points(&lo,&hi);
                let low=s.iter().map(|p|&p.1).min().expect("closed current box");
                let high=s.iter().map(|p|&p.1).max().expect("closed current box");
                Some([low.clone(),high.clone()])
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct OffsetEvent {
    /// Achieved *indicated* terminal voltage before applying the shared offset.
    pub indicated_v: [f64;2],
    pub current_a: [f64;2],
    /// This simultaneous hard Cartesian box is valid at the common law/state,
    /// route and sense plane. Endpoint channels from different runs do not count.
    pub same_event_qualified: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct OffsetComponent {
    pub kind: FoldedKind,
    /// Directed display of each exact, closed offset endpoint in volts.
    pub lower_v: [f64;2],
    pub upper_v: [f64;2],
}
fn show(x: &Range)->OffsetComponent {
    OffsetComponent {kind:if x[0]==x[1]{FoldedKind::Point}else{FoldedKind::Interval},
        lower_v:display(&x[0]),upper_v:display(&x[1])}
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OffsetStatus {
    Compatible, IndividualConflict, PairConflict,
    /// All individual and all pairwise offset sets intersect; the full family does not.
    HigherOrderConflict,
    Hold,
}

#[derive(Clone, Debug)]
pub struct CommonOffsetFit {
    pub status: OffsetStatus,
    pub reason: &'static str,
    /// Prior-clipped separate event components, in input order.
    pub event_components: Vec<Vec<OffsetComponent>>,
    /// Exactly the common-offset set conditioned on every supplied event.
    pub components: Vec<OffsetComponent>,
    /// Zero-based first individually impossible event or first incompatible
    /// pair (lexicographic); neither a mechanism diagnosis nor a minimal
    /// higher-order conflict certificate.
    pub first_bad_event: Option<usize>,
    pub first_bad_pair: Option<[usize;2]>,
    exact: Vec<Range>,
    cells: Vec<(usize,Cell)>,
    aperture: [f64;2],
}
impl CommonOffsetFit {
    /// True/false is exact for the whole closed candidate offset band, not its
    /// midpoint. None means this fit is unqualified; false is possible for a
    /// qualified but inconsistent packet.
    pub fn intersects_offset(&self, candidate_v: [f64;2]) -> Result<Option<bool>,String> {
        if !valid(candidate_v) { return Err("finite ordered candidate offset band required".into()); }
        Ok(if self.status==OffsetStatus::Hold { None } else {
            Some(any_intersect(&self.exact, &[bq(candidate_v)]))
        })
    }
    fn hold(reason: &'static str, aperture: [f64;2]) -> Self {
        Self{ status:OffsetStatus::Hold, reason, event_components:vec![],components:vec![],
            first_bad_event:None,first_bad_pair:None,exact:vec![],cells:vec![],aperture }
    }
}
fn event_support(cells: &[(usize,Cell)], e: &OffsetEvent, prior: &Range) -> Vec<Range> {
    let v=bq(e.indicated_v); let i=e.current_a.map(Rat::from_f64);
    let out=cells.iter().filter_map(|(_,c)| {
        let w=c.voltage_image(&i)?;
        cap(&[w[0].sub(&v[1]),w[1].sub(&v[0])],prior)
    }).collect();
    union(out)
}

/// No events means prior-only, not evidence that any future static solution
/// exists. Common qualification covers the independent prior, offset constancy
/// across all events, calibrated current aperture and whole stated law/domain.
/// Ineligible inputs HOLD before any inference; malformed inputs are errors.
pub fn condition_common_terminal_offset(model: &FoldedTerminalModel, prior_delta_v: [f64;2],
    qualified_current_a: [f64;2], events: &[OffsetEvent], common_offset_qualified: bool)
    -> Result<CommonOffsetFit,String> {
    let knots=&model.knots_vi;
    if !valid(prior_delta_v)||!valid(qualified_current_a)||!model.r_ohm.is_finite()
        ||model.r_ohm<0.||!model.k_v_per_a3.is_finite()||model.k_v_per_a3<0.
        ||knots.len()<2||model.segment_allowed.len()!=knots.len()-1
        ||!knots.iter().flatten().all(|v|v.is_finite())
        ||!knots.windows(2).all(|p|p[0][0]<p[1][0])
        ||events.iter().any(|e|!valid(e.indicated_v)||!valid(e.current_a)) {
        return Err("expected finite ordered bands, increasing local knots, segment flags and nonnegative finite common lead".into());
    }
    let hold=|why|Ok(CommonOffsetFit::hold(why,qualified_current_a));
    if !common_offset_qualified||!model.qualified||!model.local_domain_attested {
        return hold("common_offset_law_or_exhaustive_local_domain_not_attested");
    }
    let count=model.segment_allowed.iter().filter(|&&v|v).count();
    if count==0 { return hold("no_qualified_local_segment"); }
    if count>256||events.len()>64 { return hold("active_segment_or_event_budget_exceeded"); }
    if events.iter().any(|e|!e.same_event_qualified||!within(qualified_current_a,e.current_a)) {
        return hold("unqualified_event_or_observation_outside_current_aperture");
    }
    let (r,k)=(Rat::from_f64(model.r_ohm),Rat::from_f64(model.k_v_per_a3));
    let mut cells=Vec::new();
    for (j,p) in knots.windows(2).enumerate() {
        if !model.segment_allowed[j] { continue; }
        if p.iter().any(|v|!within(qualified_current_a,[v[1];2])) {
            return hold("permitted_local_excursion_outside_qualified_current_aperture");
        }
        cells.push((j,Cell::make(p[0],p[1],&r,&k)));
    }
    let prior=bq(prior_delta_v);
    let sets:Vec<_>=events.iter().map(|e|event_support(&cells,e,&prior)).collect();
    let mut exact=vec![prior];
    for s in &sets { exact=intersect(&exact,s); if exact.is_empty() { break; } }
    let bad=sets.iter().position(Vec::is_empty);
    let mut pair=None;
    if exact.is_empty() && bad.is_none() {
        'outer: for j in 0..sets.len() { for t in j+1..sets.len() {
            if !any_intersect(&sets[j],&sets[t]) {pair=Some([j,t]);break 'outer;}
        }}
    }
    let (status,reason)=if !exact.is_empty() {
        (OffsetStatus::Compatible,"one_common_offset_set_remains")
    } else if bad.is_some(){(OffsetStatus::IndividualConflict,"one_event_fails_even_alone")}
    else if pair.is_some(){(OffsetStatus::PairConflict,"at_least_one_pair_has_no_common_offset")}
    else {(OffsetStatus::HigherOrderConflict,"every_pair_passes_but_no_single_offset_fits_all")};
    Ok(CommonOffsetFit {status,reason,event_components:sets.iter().map(|s|s.iter().map(show).collect()).collect(),
        components:exact.iter().map(show).collect(),first_bad_event:bad,first_bad_pair:pair,
        exact,cells,aperture:qualified_current_a})
}

/// Closed preimage atom on one monotone branch. The forecast is the union of
/// ALL atoms, which may overlap or repeat at knots. They are intentionally not
/// merged using binary64 readouts. Each pair brackets one exact endpoint.
#[derive(Clone,Debug,PartialEq)]
pub struct FutureCurrentAtom {
    pub segment_index: usize,
    pub offset_component_index: usize,
    pub kind: FoldedKind,
    pub lower_a: [f64;2],
    pub upper_a: [f64;2],
}
#[derive(Clone,Debug)]
pub struct CommonOffsetForecast {
    pub status: FoldedStatus,
    pub reason: &'static str,
    pub atoms: Vec<FutureCurrentAtom>,
    // Independent exact scoring representation; never consult the displays.
    w: Vec<Range>,
    cells: Vec<(usize,Cell)>,
    aperture: [f64;2],
}
impl CommonOffsetForecast {
    pub fn score_current(&self, observed_a: [f64;2], same_event_qualified: bool)
        -> Result<FoldedRelation,String> {
        if !valid(observed_a) {return Err("finite ordered measured current band required".into());}
        if self.status==FoldedStatus::Hold || !same_event_qualified || !within(self.aperture,observed_a) {
            return Ok(FoldedRelation::NoPrediction);
        }
        let i=observed_a.map(Rat::from_f64);
        // Each image is connected on the original restricted local segment.
        let hit=self.cells.iter().any(|(_,cell)| cell.voltage_image(&i)
            .map_or(false,|v|any_intersect(&self.w,&[v])));
        Ok(if hit{FoldedRelation::IntersectsStaticSupport}else{FoldedRelation::Disjoint})
    }
}
const SIGN:u64=1<<63;
fn order_key(f:f64)->u64 {
    let u=f.to_bits(); if u&SIGN==0 {u^SIGN} else {!u}
}
fn from_key(u:u64)->f64 { f64::from_bits(if u&SIGN==0{!u}else{u^SIGN}) }
/// Invert only on a strictly monotone cell piece. No degree-six isolation
/// is needed when a target is algebraic: for binary64 probe i, w(i) is
/// rational, so its sign relative to the quadratic target is exact. The
/// bisection certifies *adjacent floating readouts*, not a numerical root
/// used for subsequent scoring or for joining atoms.
fn inverse_display(g:&Graph, left:&CellPoint, right:&CellPoint, target:&Quad) -> [f64;2] {
    if *target==left.1 {return display(&left.0);}
    if *target==right.1 {return display(&right.0);}
    let inc=left.1<right.1;
    let mut lo=order_key(display(&left.0)[0]);
    let mut hi=order_key(display(&right.0)[1]);
    while hi-lo>1 {
        let mid=lo+(hi-lo)/2;
        let x=from_key(mid);
        let rx=Rat::from_f64(x);
        let ix=q(rx.clone());
        let ord:Ordering=if ix<=left.0 {Greater} else if ix>=right.0 {Less} else {
            let s=target.cmp(&q(g.w(&rx)));
            if inc{s}else{s.reverse()}
        };
        match ord {
            Equal=>return [if x==0.{0.}else{x};2],
            Greater=>lo=mid,
            Less=>hi=mid,
        }
    }
    [from_key(lo),from_key(hi)]
}
impl CommonOffsetFit {
    /// Freeze the *indicated* voltage before the future current is observed.
    /// Evaluates the exact union of preimages of V + conditioned delta on the
    /// full allowed local domain. An atom list is a union, not disjoint counts
    /// or per-branch probabilities. Separate forecast calls are marginal; do
    /// NOT score several future events independently and assert one common
    /// witness. Recondition on all of those event rectangles jointly instead.
    pub fn forecast_at(&self, indicated_v:f64, same_law_and_offset_qualified:bool)
        -> Result<CommonOffsetForecast,String> {
        if !indicated_v.is_finite(){return Err("finite frozen indicated voltage required".into());}
        let hold=|why|Ok(CommonOffsetForecast{status:FoldedStatus::Hold,reason:why,
            atoms:vec![],w:vec![],cells:vec![],aperture:self.aperture});
        if self.status!=OffsetStatus::Compatible||!same_law_and_offset_qualified {
            return hold("no_consistent_shared_calibration_or_future_event_unqualified");
        }
        // Bound output/work without returning partial support as complete.
        if self.exact.len().saturating_mul(self.cells.len())>4096 {
            return hold("future_projection_component_product_budget_exceeded");
        }
        let v=q(Rat::from_f64(indicated_v));
        let w:Vec<Range>=self.exact.iter().map(|d|[d[0].add(&v),d[1].add(&v)]).collect();
        let mut atoms=Vec::new();
        for (index,cell) in &self.cells {
            let atom=|j,kind,lower_a,upper_a| FutureCurrentAtom{segment_index:*index,
                offset_component_index:j,kind,lower_a,upper_a};
            match cell {
                Cell::Flat{i,w:span}=>for (j,t) in w.iter().enumerate() {
                    if overlap(span,t) {
                        let a=display(&q(i.clone()));
                        atoms.push(atom(j,FoldedKind::Point,a,a));
                    }
                },
                Cell::Graph(g)=>{
                    let points=g.points(&g.domain[0],&g.domain[1]);
                    for pp in points.windows(2) {
                        let (l,h)=(&pp[0],&pp[1]);
                        let increasing=l.1<h.1;
                        let reachable=if increasing{[l.1.clone(),h.1.clone()]}else{[h.1.clone(),l.1.clone()]};
                        for (j,t) in w.iter().enumerate() {
                            if let Some(s)=cap(&reachable,t) {
                                if l.1==h.1 {
                                    // No stationary point inside a piece. Equal
                                    // endpoint voltages here mean the polynomial
                                    // is constant throughout this current span.
                                    atoms.push(atom(j,FoldedKind::Interval,display(&l.0),display(&h.0)));
                                } else {
                                    let (lower,upper)=if increasing{(&s[0],&s[1])}else{(&s[1],&s[0])};
                                    let kind=if s[0]==s[1]{FoldedKind::Point}else{FoldedKind::Interval};
                                    let low=inverse_display(g,l,h,lower);
                                    let high=if kind==FoldedKind::Point{low}else{inverse_display(g,l,h,upper)};
                                    atoms.push(atom(j,kind,low,high));
                                }
                            }
                        }
                    }
                }
            }
        }
        let (status,reason)=if atoms.is_empty(){(FoldedStatus::NoStaticSolution,"no_future_static_solution")}
            else{(FoldedStatus::StaticSupport,"sharp_union_of_closed_monotone_preimages")};
        Ok(CommonOffsetForecast{status,reason,atoms,w,cells:self.cells.clone(),aperture:self.aperture})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use FoldedRelation::{Disjoint,IntersectsStaticSupport as Hit,NoPrediction};
    use OffsetStatus::{Compatible,HigherOrderConflict,Hold,IndividualConflict,PairConflict};

    fn model(p:&[[f64;2]],r:f64,k:f64)->FoldedTerminalModel {
        FoldedTerminalModel{knots_vi:p.to_vec(),segment_allowed:vec![true;p.len()-1],r_ohm:r,
            k_v_per_a3:k,qualified:true,local_domain_attested:true}
    }
    fn obs(v:f64,i:f64,ev:f64,ei:f64)->OffsetEvent {
        OffsetEvent{indicated_v:[v-ev,v+ev],current_a:[i-ei,i+ei],same_event_qualified:true}
    }
    fn fit(m:&FoldedTerminalModel,d:[f64;2],ev:&[OffsetEvent])->CommonOffsetFit {
        condition_common_terminal_offset(m,d,[-32.,32.],ev,true).unwrap()
    }
    #[test]
    fn independent_and_all_pair_calibrations_pass_but_triple_fails() {
        let m=model(&[[1.,1.],[4.,4.],[7.,1.]],0.125,1./64.);
        for (vnoise,inoise) in [(0.,0.),(1./64.,1./32.)] {
            let e=[obs(1565./512.,2.5,vnoise,inoise),obs(2359./512.,3.5,vnoise,inoise),
                obs(179./64.,3.,vnoise,inoise)];
            let full=fit(&m,[0.,3.],&e);
            assert_eq!(full.status,HigherOrderConflict);
            assert!(full.components.is_empty()&&full.first_bad_pair.is_none()&&full.first_bad_event.is_none());
            assert_eq!(full.intersects_offset([0.,3.]).unwrap(),Some(false));
            for (j,w) in [[0.,3.],[0.,1.],[1.,3.]].iter().enumerate() {
                let marginal=fit(&m,[0.,3.],&[e[j]]);
                assert_eq!(marginal.components.len(),2);
                for &d in w {assert_eq!(marginal.intersects_offset([d,d]).unwrap(),Some(true));}
                assert_eq!(marginal.intersects_offset([(w[0]+w[1])/2.;2]).unwrap(),Some(false));
                if inoise==0. {
                    assert_eq!(marginal.components[0].lower_v,[w[0];2]);
                    assert_eq!(marginal.components[1].upper_v,[w[1];2]);
                    assert!(marginal.components.iter().all(|c|c.kind==FoldedKind::Point));
                }
            }
            for (j,t,d) in [(0,1,0.),(0,2,3.),(1,2,1.)] {
                let pair=fit(&m,[0.,3.],&[e[j],e[t]]);
                assert_eq!(pair.status,Compatible);
                assert_eq!(pair.intersects_offset([d,d]).unwrap(),Some(true));
            }
            assert_eq!(full.forecast_at(1.,true).unwrap().score_current([1.;2],true).unwrap(),NoPrediction);
        }
    }
    #[test]
    fn same_witness_432_shifted_scaled_and_noisy_packets() {
        let mut count=0;
        for c in [3.,4.,5.] { for span in [2.,3.] { for unit in [0.5,0.75,1.] {
            for slope in [0.5,1.,2.] { for r in [0.,0.125] {for k in [0.,1./64.] {
                let top=4.;
                let m=model(&[[c-span,top-slope*span],[c,top],[c+span,top-slope*span]],r,k);
                for e in [0.,1./128.] {
                    let pair=|s:f64,delta0:f64| {
                        let i=top-slope*s;
                        obs(c-s+r*i+k*i*i*i-delta0,i,e,e)
                    };
                    let events=[pair(1.5*unit,0.),pair(0.5*unit,0.),pair(unit,unit)];
                    let f=fit(&m,[0.,3.*unit],&events);
                    assert_eq!(f.status,HigherOrderConflict);
                    assert!(f.event_components.iter().all(|s|s.len()==2));
                    count+=1;
                }
            }}} }}}
        assert_eq!(count,432);
    }
    #[test]
    fn label_free_disconnected_forecast_closes_after_second_event() {
        let m=model(&[[1.,1.],[4.,4.],[7.,1.]],0.,0.);
        let a=obs(2.5,2.5,0.,0.); // two possible corrections: 0 or 3
        let b=obs(3.5,3.5,0.,0.); // two possible corrections: 0 or 1
        let f=fit(&m,[0.,3.],&[a]);
        let issued=f.forecast_at(3.,true).unwrap();
        assert_eq!(issued.status,FoldedStatus::StaticSupport);
        assert_eq!(issued.atoms.len(),2);
        for i in [2.,3.] {assert_eq!(issued.score_current([i;2],true).unwrap(),Hit);}
        assert_eq!(issued.score_current([2.125,2.875],true).unwrap(),Disjoint);
        assert_eq!(issued.score_current([2.,2.875],false).unwrap(),NoPrediction);
        let f=fit(&m,[0.,3.],&[a,b]);
        let issued=f.forecast_at(3.,true).unwrap();
        assert_eq!(issued.atoms.len(),1);
        assert_eq!(issued.atoms[0].lower_a,[3.;2]);
        assert_eq!(issued.score_current([2.;2],true).unwrap(),Disjoint);
        assert_eq!(issued.score_current([3.;2],true).unwrap(),Hit);
        assert_eq!(f.forecast_at(10.,true).unwrap().status,FoldedStatus::NoStaticSolution);
    }
    #[test]
    fn flat_current_and_constant_terminal_are_not_interchanged() {
        // Current fixed at 2 for every x in [0,2].
        let m=model(&[[0.,2.],[2.,2.]],0.,0.);
        let a=obs(2.,2.,0.,0.); let b=obs(-3.,2.,0.,0.);
        let p=fit(&m,[0.,3.],&[a,b]);
        assert_eq!((p.status,p.first_bad_pair),(PairConflict,Some([0,1])));
        let bad=fit(&m,[0.,3.],&[obs(-4.,2.,0.,0.),a]);
        assert_eq!((bad.status,bad.first_bad_event),(IndividualConflict,Some(0)));
        let s=fit(&m,[-2.,3.],&[OffsetEvent{indicated_v:[0.,1.],current_a:[2.;2],same_event_qualified:true}]);
        assert_eq!(s.components.len(),1);
        assert_eq!(s.components[0].lower_v,[-1.;2]);
        assert_eq!(s.components[0].upper_v,[2.;2]);
        let pred=s.forecast_at(3.,true).unwrap();
        assert_eq!(pred.atoms[0].kind,FoldedKind::Point);
        assert_eq!(pred.score_current([2.;2],true).unwrap(),Hit);
        // By contrast, x=-I with r=1 gives constant w=0 and continuum of I.
        let m=model(&[[-1.,1.],[1.,-1.]],1.,0.);
        let p=fit(&m,[0.;2],&[]).forecast_at(0.,true).unwrap();
        assert_eq!(p.atoms.len(),1);
        assert_eq!(p.atoms[0].kind,FoldedKind::Interval);
        assert_eq!((p.atoms[0].lower_a,p.atoms[0].upper_a),([-1.;2],[1.;2]));
    }
    #[test]
    fn irrational_offset_extremum_and_future_projection_use_exact_signs() {
        // x=-I and k=1: w=I³-I. For I in [0,1], w in [-2/sqrt(27),0].
        let m=model(&[[-2.,2.],[2.,-2.]],0.,1.);
        let ev=OffsetEvent{indicated_v:[0.;2],current_a:[0.,1.],same_event_qualified:true};
        let f=fit(&m,[-1.,1.],&[ev]);
        let [below,above]=f.components[0].lower_v;
        assert!(below<above);
        assert_eq!(below.to_bits(),above.to_bits()+1);
        assert_eq!(f.intersects_offset([below;2]).unwrap(),Some(false));
        assert_eq!(f.intersects_offset([above;2]).unwrap(),Some(true));
        let v=0.125;
        let pred=f.forecast_at(v,true).unwrap();
        assert!(pred.atoms.len()>=2);
        for j in -64..=64 {
            let i=f64::from(j)/32.;
            let d=i*i*i-i-v;
            // Exact dyadics here, independent of stationary-root arithmetic:
            // for d<=0, d>=-2/sqrt(27) iff 27*d²<=4.
            let want=d<=0.&&27.*d*d<=4.;
            assert_eq!(pred.score_current([i;2],true).unwrap()==Hit,want);
            let extended=fit(&m,[-1.,1.],&[ev,obs(v,i,0.,0.)]);
            assert_eq!(extended.status==Compatible,want);
        }
    }
    #[test]
    fn sub_ulp_future_points_do_not_merge_via_their_displays() {
        // w=2-9I+27I³ is tangent to zero at I=1/3. Two points for V>0,
        // both strictly between the same two representable currents.
        let m=model(&[[-7.,1.],[2.,0.]],0.,27.);
        let f=fit(&m,[0.;2],&[]);
        let p=f.forecast_at(2f64.powi(-125),true).unwrap();
        assert_eq!(p.atoms.len(),2);
        assert!(p.atoms.iter().all(|a|a.kind==FoldedKind::Point));
        assert_eq!(p.atoms[0].lower_a,p.atoms[1].lower_a);
        let bounds=p.atoms[0].lower_a;
        assert_eq!(bounds[0].to_bits()+1,bounds[1].to_bits());
        for x in bounds {assert_eq!(p.score_current([x;2],true).unwrap(),Disjoint);}
        assert_eq!(p.score_current(bounds,true).unwrap(),Hit);
        let tangent=f.forecast_at(0.,true).unwrap();
        assert_eq!(tangent.score_current(bounds,true).unwrap(),Hit);
        assert_eq!(f.forecast_at(-2f64.powi(-125),true).unwrap().status,FoldedStatus::NoStaticSolution);
    }
    #[test]
    fn invalid_whole_event_or_unqualified_route_is_not_clipped() {
        let mut m=model(&[[0.,0.],[1.,1.],[2.,3.]],0.,0.);
        let e=obs(0.,0.,0.,0.);
        assert_eq!(condition_common_terminal_offset(&m,[0.,1.],[0.,2.],&[],true).unwrap().status,Hold);
        m.segment_allowed[1]=false;
        let f=condition_common_terminal_offset(&m,[0.,1.],[0.,2.],&[e],true).unwrap();
        assert_eq!(f.status,Compatible);
        assert_eq!(f.forecast_at(1.,true).unwrap().score_current([1.,3.],true).unwrap(),NoPrediction);
        assert_eq!(f.forecast_at(1.,false).unwrap().status,FoldedStatus::Hold);
        let out=OffsetEvent{current_a:[1.,3.],..e};
        assert_eq!(condition_common_terminal_offset(&m,[0.,1.],[0.,2.],&[out],true).unwrap().status,Hold);
        let mut unq=e;unq.same_event_qualified=false;
        assert_eq!(fit(&m,[0.,1.],&[e,unq]).status,Hold);
        assert_eq!(condition_common_terminal_offset(&m,[0.,1.],[0.,2.],&[e],false).unwrap().status,Hold);
        m.local_domain_attested=false;
        assert_eq!(fit(&m,[0.,1.],&[]).intersects_offset([0.;2]).unwrap(),None);
        assert!(condition_common_terminal_offset(&m,[1.,0.],[0.,2.],&[],false).is_err());
        assert!(condition_common_terminal_offset(&m,[0.,1.],[0.,2.],&[OffsetEvent{indicated_v:[f64::NAN;2],..e}],false).is_err());
        assert!(f.forecast_at(f64::INFINITY,true).is_err());
        assert_eq!(fit(&m,[0.,1.],&[e;65]).status,Hold);
    }
}
