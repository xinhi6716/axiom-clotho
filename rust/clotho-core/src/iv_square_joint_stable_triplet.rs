//! Exact same-trajectory assessment of three *specified* terminal reads with
//! one unknown common lead H(I) = r I + k I³ in a calibrated closed polygon.
//!
//! For exact achieved (V,I), the registered coordinate V-H(I) is affine in
//! (r,k). We certify source order, the order of the three registered reads,
//! and all cells that bracket them over the source-consistent polygon. Changing
//! support is HOLD: testing nominal topology must never reject other leads.
//! Closed-on-one-side contacts and lower-dimensional parameter faces are valid.
//!
//! Within this stable topology, split each measured source cell into four
//! bins by the three held coordinates. For row j its total T_j is fixed,
//! while its signed, geometry-weighted increment bounds L_jc, U_jc are affine
//! in the lead. Feasibility of this bounded transportation problem requires
//! and suffices that every nonempty proper column subset S satisfies
//! d(S) <= Σ_j min(U_j(S), T_j-L_j(complement S)), with total conservation.
//! These are cuts for one set of source paths, including nonconsecutive bins.
//! At any trial parameter, a violated subset chooses one affine upper bound
//! per row: their sum is a necessary half-plane on the *whole* stable polygon.
//! Clip exactly; a surviving rational point is replayed through the fixed
//! solver's constructive transportation witness. Absence of a sampled point
//! or a limited cut budget never signifies exclusion.
//!
//! Sources are static separately qualified branch laws, absolutely continuous
//! on qualified cells with bounded secants. Their quadratic geometry transfer
//! is a hypothesis. Neither physical identity nor measured-device accuracy
//! follows. Do not use this fixed-current assessment to predict an unknown
//! current at a terminal voltage; the registration would no longer be affine.

use crate::iv_forest_rational::Rat;
use crate::iv_square_joint_exact_pair::certify_square_joint_exact_pair_at;
use crate::iv_square_joint_exact_triplet::{certify_square_joint_exact_triplet_at, cf, TripletReport, TripletStatus};
use crate::iv_square_lead_coupon::{clip_closed, LeadCouponFit, LeadCouponStatus};
use crate::iv_square_port_derivative::DerivativeSweep;
use std::cmp::Ordering;

type Point = [Rat; 2];
type Poly = Vec<Point>;
type Four = [Rat;4];
pub type StableTripletBracket = [Option<f64>;2];

fn z() -> Rat { Rat::from_i64(0) }
fn r(x:f64) -> Rat { Rat::from_f64(x) }
fn neg(v:&Rat)->Rat { z().sub(v) }

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum StableTripletStatus {
    Compatible, TrajectoryIncompatible, SourceIncompatible, FixtureIncompatible, Hold,
}
#[derive(Clone,Debug)]
pub struct StableTripletReport {
    pub status:StableTripletStatus,
    pub reason:&'static str,
    pub separated_cuts:usize,
    /// Original indices in increasing registered voltage order at the witness.
    pub registered_order:Option<[usize;3]>,
    /// Outward display brackets for ONE point; not two independent tolerances.
    pub lead_witness:Option<[StableTripletBracket;2]>,
    /// Source by original held index; cf methods reproduce all exact values.
    pub source_witness_a:Option<[[StableTripletBracket;3];3]>,
    lead:Option<Point>,
    fixed:Option<TripletReport>,
}
impl StableTripletReport {
    fn empty(status:StableTripletStatus,reason:&'static str,cuts:usize)->Self {
        Self{status,reason,separated_cuts:cuts,registered_order:None,
             lead_witness:None,source_witness_a:None,lead:None,fixed:None}
    }
    /// Sign and binary coefficients of the regular continued fraction.
    pub fn lead_witness_cf(&self,axis:usize)->Option<(bool,Vec<String>)>{
        Some(cf(self.lead.as_ref()?.get(axis)?))
    }
    pub fn source_witness_cf(&self,source:usize,read:usize)->Option<(bool,Vec<String>)>{
        self.fixed.as_ref()?.source_witness_cf(source,read)
    }
}

// Intercept, r coefficient, k coefficient. Evaluations are exact.
#[derive(Clone,Debug)]
struct Aff([Rat;3]);
impl Aff {
    fn constant(v:Rat)->Self { Self([v,z(),z()]) }
    fn zero()->Self { Self::constant(z()) }
    fn registered(v:f64,i:&Rat)->Self {
        Self([r(v),neg(i),neg(&i.mul(i).mul(i))])
    }
    fn add(&self,v:&Aff)->Aff { Self(std::array::from_fn(|j|self.0[j].add(&v.0[j]))) }
    fn sub(&self,v:&Aff)->Aff { Self(std::array::from_fn(|j|self.0[j].sub(&v.0[j]))) }
    fn scale(&self,v:&Rat)->Aff { Self(std::array::from_fn(|j|self.0[j].mul(v))) }
    fn at(&self,p:&Point)->Rat { self.0[0].add(&self.0[1].mul(&p[0])).add(&self.0[2].mul(&p[1])) }
    fn le(&self,v:&Aff,p:&[Point])->bool {
        let d=self.sub(v); p.iter().all(|x|d.at(x).sign()!=Ordering::Greater)
    }
    fn strictly_before(&self,v:&Aff,p:&[Point])->bool {
        let d=self.sub(v); p.iter().all(|x|d.at(x).sign()==Ordering::Less)
    }
    fn identically_zero(&self,p:&[Point])->bool { p.iter().all(|x|self.at(x).sign()==Ordering::Equal) }
    fn clip_le_zero(&self,p:&[Point])->Poly { clip_closed(p,&self.0[1],&self.0[2],&neg(&self.0[0])) }
}
struct Source { x:Vec<Aff>, y:Vec<Rat>, slopes:Vec<Option<[Rat;2]>> }
impl Source {
    fn new(s:&DerivativeSweep)->Self {
        let y:Vec<_>=s.current_a.iter().copied().map(r).collect();
        let x=s.port_v.iter().zip(&y).map(|(&v,i)|Aff::registered(v,i)).collect();
        Self{x,y,slopes:s.slope_bounds.iter().map(|v|v.map(|b|b.map(r))).collect()}
    }
    fn orient(&mut self,p:&[Point])->bool {
        if self.x.windows(2).all(|v|v[0].strictly_before(&v[1],p)) {return true;}
        if self.x.windows(2).all(|v|v[1].strictly_before(&v[0],p)) {
            self.x.reverse();self.y.reverse();self.slopes.reverse();return true;
        }
        false
    }
}
fn secant(p:&[Point],dx:&Aff,dy:&Rat,g:&[Rat;2])->Poly {
    let y=Aff::constant(dy.clone());
    let p=dx.scale(&g[0]).sub(&y).clip_le_zero(p);
    y.sub(&dx.scale(&g[1])).clip_le_zero(&p)
}

// Endpoints of the two-point slope cone give the maximum possible excursion,
// not an extra aperture constraint on otherwise admissible unknown paths.
fn aperture(s:&Source,range:&[Rat;2],poly:&[Point])->bool {
    for (j,b) in s.slopes.iter().enumerate() {
        let Some([m,h])=b else {continue;};
        if m.sign()!=Ordering::Less || h.sign()!=Ordering::Greater {continue;}
        let width=h.sub(m);
        let dx=s.x[j+1].sub(&s.x[j]);
        let dy=Aff::constant(s.y[j+1].sub(&s.y[j]));
        let y=Aff::constant(s.y[j].clone());
        let min=y.add(&dx.scale(h).sub(&dy).scale(&m.div(&width)));
        let max=y.add(&dy.sub(&dx.scale(m)).scale(&h.div(&width)));
        if !Aff::constant(range[0].clone()).le(&min,poly) || !max.le(&Aff::constant(range[1].clone()),poly) {return false;}
    }
    true
}

// Some(value) only when one closed clamp branch works on the whole polygon.
fn clamp_cell(q:&Aff,l:&Aff,h:&Aff,p:&[Point])->Option<Aff> {
    if q.le(l,p) {Some(l.clone())}
    else if h.le(q,p) {Some(h.clone())}
    else if l.le(q,p) && q.le(h,p) {Some(q.clone())}
    else {None}
}
struct Row { lower:[Aff;4], upper:[Aff;4], total:Rat }
struct Constraint { demand:Rat, choices:Vec<[Aff;2]> }
impl Constraint {
    // If violated, return a globally valid necessary demand − upper <= 0.
    fn separate(&self,p:&Point)->Option<Aff> {
        let mut delta=Aff::constant(self.demand.clone());
        for [a,b] in &self.choices {
            delta=delta.sub(if a.at(p)<=b.at(p) {a} else {b});
        }
        (delta.at(p).sign()==Ordering::Greater).then_some(delta)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn certify_square_joint_stable_triplet(
    sweeps:&[DerivativeSweep;3],held_side:f64,port_v:[f64;3],current_a:[f64;3],
    fixture:&LeadCouponFit,qualified_current_a:[f64;2],assumptions_qualified:bool,
)->Result<StableTripletReport,String>{
    use StableTripletStatus::*;
    let no=|st,reason|Ok(StableTripletReport::empty(st,reason,0));
    // Always validate the whole packet, even if its physical qualifications fail.
    certify_square_joint_exact_pair_at(sweeps,held_side,[port_v[0],port_v[1]],
        [current_a[0],current_a[1]],&z(),&z(),qualified_current_a,false)?;
    if !port_v[2].is_finite() || !current_a[2].is_finite(){ return Err("third terminal pair must be finite".into()); }
    if !assumptions_qualified || fixture.status==LeadCouponStatus::Unqualified {
        return no(Hold,"qualified_common_source_and_sense_plane_required");
    }
    if fixture.status==LeadCouponStatus::Incompatible {
        return no(FixtureIncompatible,"calibration_controls_incompatible");
    }

    let mut p=fixture.exact_vertices().to_vec();
    if p.is_empty(){return Err("feasible calibration has no vertices".into());}
    let range=qualified_current_a.map(r);let held=current_a.map(r);
    let mut src:[Source;3]=std::array::from_fn(|j|Source::new(&sweeps[j]));
    if held.iter().chain(src.iter().flat_map(|s|s.y.iter())).any(|v| *v<range[0] || *v>range[1]){
        return no(Hold,"source_or_held_read_outside_signed_current_aperture");
    }
    // A one-sign slope with a nonzero measured increment forces local direction
    // even when orientation could not have been proved from the prior alone.
    for s in &src {for (j,b) in s.slopes.iter().enumerate(){
        let Some(g)=b else {continue;};let dy=s.y[j+1].sub(&s.y[j]);let sign=dy.sign();
        if sign==Ordering::Equal {continue;}
        if g[0]==z() && g[1]==z(){return no(SourceIncompatible,"nonzero_change_on_zero_slope_cell");}
        let fwd=if g[0].sign()!=Ordering::Less {sign==Ordering::Greater}
            else if g[1].sign()!=Ordering::Greater {sign==Ordering::Less}
            else {continue;};
        let dx=s.x[j+1].sub(&s.x[j]);
        p=if fwd {secant(&p,&dx,&dy,g)}else{secant(&p,&s.x[j].sub(&s.x[j+1]),&neg(&dy),g)};
        if p.is_empty(){return no(SourceIncompatible,"no_common_acquired_source_secants");}
    }}
    let mut done=[false;3];
    while done.contains(&false){
        let mut progress=false;
        for j in 0..3 {
            if done[j] || !src[j].orient(&p){continue;}
            let s=&src[j];
            for (e,b) in s.slopes.iter().enumerate(){
                if let Some(g)=b {
                    p=secant(&p,&s.x[e+1].sub(&s.x[e]),&s.y[e+1].sub(&s.y[e]),g);
                    if p.is_empty(){return no(SourceIncompatible,"no_common_acquired_source_secants");}
                }
            }
            done[j]=true;progress=true;
        }
        if !progress {return no(Hold,"source_order_varies_or_touches_a_fold");}
    }
    if src.iter().any(|s|!aperture(s,&range,&p)){return no(Hold,"source_excursion_not_qualified_across_leads");}
    let x:[Aff;3]=std::array::from_fn(|q|Aff::registered(port_v[q],&held[q]));
    let orders=[[0,1,2],[0,2,1],[1,0,2],[1,2,0],[2,0,1],[2,1,0]];
    let Some(order)=orders.into_iter().find(|q|x[q[0]].le(&x[q[1]],&p) && x[q[1]].le(&x[q[2]],&p))
        else {return no(Hold,"held_registered_order_not_stable");};
    let sides:[Rat;3]=std::array::from_fn(|i|r(sweeps[i].side)); let h=r(held_side);
    let weights:[Rat;3]=std::array::from_fn(|j|{
        let (a,b)=(&sides[(j+1)%3],&sides[(j+2)%3]);
        h.sub(a).mul(&h.sub(b)).div(&sides[j].sub(a).mul(&sides[j].sub(b)))
    });
    let mut start=z();let mut end=z();let mut fixed:Four=std::array::from_fn(|_|z());
    let mut rows=Vec::new();
    for (j,s) in src.iter().enumerate(){
        let left=s.x.iter().rposition(|v|v.le(&x[order[0]],&p));
        let right=s.x.iter().position(|v|x[order[2]].le(v,&p));
        let (Some(l),Some(h))=(left,right) else {return no(Hold,"held_coordinate_not_inside_qualified_domain");};
        if l>h {return Err("incoherent bracketing source topology".into());}
        start=start.add(&s.y[l].mul(&weights[j]));end=end.add(&s.y[h].mul(&weights[j]));
        for e in l..h {
            let Some(g)=&s.slopes[e] else{return no(Hold,"triplet_crosses_unsupported_source_cell");};
            let mut last=s.x[e].clone();let mut lengths:[Aff;4]=std::array::from_fn(|_|Aff::zero());
            for c in 0..3{
                let Some(next)=clamp_cell(&x[order[c]],&s.x[e],&s.x[e+1],&p) else {
                    return no(Hold,"registered_read_crosses_acquired_knot_in_lead_region");
                };
                lengths[c]=next.sub(&last);last=next;
            }
            lengths[3]=s.x[e+1].sub(&last);
            let total=weights[j].mul(&s.y[e+1].sub(&s.y[e]));
            let active:Vec<_>=(0..4).filter(|&c|!lengths[c].identically_zero(&p)).collect();
            if active.len()==1 {
                fixed[active[0]]=fixed[active[0]].add(&total);
                continue;
            }
            let (a,b)=(weights[j].mul(&g[0]),weights[j].mul(&g[1]));
            let (a,b)=if a<=b {(a,b)}else{(b,a)};
            rows.push(Row{lower:std::array::from_fn(|c|lengths[c].scale(&a)),
                          upper:std::array::from_fn(|c|lengths[c].scale(&b)),total});
        }
    }
    // An interior held coordinate can split at most one cell per source.
    if rows.len()>9 {return no(Hold,"unexpected_topology_exceeds_nine_split_rows");}
    let mut d=[held[order[0]].sub(&start),held[order[1]].sub(&held[order[0]]),
               held[order[2]].sub(&held[order[1]]),end.sub(&held[order[2]])];
    for c in 0..4 {d[c]=d[c].sub(&fixed[c]);}
    let mut conditions=Vec::with_capacity(14);
    for mask in 1_u8..15 {
        let inside=|c|mask & (1u8<<c)!=0u8;
        let demand=(0..4).filter(|&c|inside(c)).fold(z(),|a,c|a.add(&d[c]));
        let choices=rows.iter().map(|row|{
            let upper=(0..4).filter(|&c|inside(c)).fold(Aff::zero(),|a,c|a.add(&row.upper[c]));
            let total_minus=(0..4).filter(|&c|!inside(c))
                .fold(Aff::constant(row.total.clone()),|a,c|a.sub(&row.lower[c]));
            [upper,total_minus]
        }).collect();
        conditions.push(Constraint{demand,choices});
    }
    let mut cuts=0;
    loop {
        let point=p[0].clone();
        if let Some(line)=conditions.iter().find_map(|s|s.separate(&point)){
            if cuts==512{return Ok(StableTripletReport::empty(Hold,"cut_budget_exhausted",cuts));}
            cuts+=1;
            p=line.clip_le_zero(&p);
            if p.is_empty(){return Ok(StableTripletReport::empty(TrajectoryIncompatible,"no_common_three_read_lead_and_source_trajectory",cuts));}
            continue;
        }
        // Necessary cuts become a positive only when the existing independent
        // fixed-rational transport solver constructs three common source paths.
        let fixed=certify_square_joint_exact_triplet_at(sweeps,held_side,port_v,current_a,
            &point[0],&point[1],qualified_current_a,true)?;
        if fixed.status!=TripletStatus::Compatible {
            return Err("continuous lead candidate failed exact common three-point replay".into());
        }
        return Ok(StableTripletReport{status:Compatible,reason:"one_exact_common_lead_and_three_source_paths",
            separated_cuts:cuts,registered_order:fixed.registered_order,
            lead_witness:Some([point[0].bracket(),point[1].bracket()]),
            source_witness_a:fixed.source_witness_a,lead:Some(point),fixed:Some(fixed)});
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_square_joint_exact_pair::{certify_square_joint_exact_pair,PairStatus};
    use crate::iv_square_joint_exact_triplet::certify_square_joint_exact_triplet;
    use crate::iv_square_lead_coupon::{fit_lead_coupon,LeadCoupon,LeadCouponKind};
    use StableTripletStatus::*;

    const AP:[f64;2]=[-32.,32.];
    fn fit(a:[f64;2],k:[f64;2])->LeadCouponFit {fit_lead_coupon(a,k,&[],true).unwrap()}
    fn port(x:f64,y:f64,a:f64,k:f64)->f64{x+a*y+k*y*y*y}
    fn sweep(side:f64,knots:&[f64],y:&[f64],g:Vec<Option<[f64;2]>>,a:f64,k:f64)->DerivativeSweep{
        DerivativeSweep{side,current_a:y.to_vec(),port_v:knots.iter().zip(y).map(|(&x,&i)|port(x,i,a,k)).collect(),slope_bounds:g}
    }
    fn ask(s:&[DerivativeSweep;3],v:[f64;3],y:[f64;3],f:&LeadCouponFit)->StableTripletReport{
        certify_square_joint_stable_triplet(s,4.,v,y,f,AP,true).unwrap()
    }
    fn forced()->[DerivativeSweep;3] {
        std::array::from_fn(|j|sweep((j+1) as f64,&[-1.,1.],&[-1.,1.],vec![Some([1.,1.])],1.,0.))
    }
    fn free(a:f64,k:f64)->[DerivativeSweep;3] {
        [sweep(1.,&[0.,4.],&[0.,3.],vec![Some([0.,3.])],a,k),
         sweep(2.,&[0.,4.],&[0.,0.],vec![Some([0.,0.])],a,k),
         sweep(3.,&[0.,4.],&[0.,3.],vec![Some([0.,1.])],a,k)]
    }
    #[test]
    fn three_exact_dyadic_packets_identify_a_nonbinary_lead() {
        let q=ask(&forced(),[3./4.,-3./4.,11./32.],[0.5,-0.5,0.25],&fit([0.,2.],[0.,2.]));
        assert_eq!(q.status,Compatible);assert!(q.separated_cuts>0);
        assert_eq!(q.registered_order,Some([1,2,0]));
        assert_eq!(q.lead_witness_cf(0),Some((false,vec!["0".into(),"11".into()])));
        assert_eq!(q.lead_witness_cf(1),Some((false,vec!["0".into(),"1".into(),"10".into()])));
        assert_eq!(q.lead_witness_cf(2),None);
        for j in 0..3 {
            assert_eq!(q.source_witness_cf(j,1),Some((true,vec!["0".into(),"10".into()])));
            assert_eq!(q.source_witness_cf(j,2),Some((false,vec!["0".into(),"100".into()])));
        }
        assert!(q.source_witness_cf(10,0).is_none());
    }
    #[test]
    fn individually_feasible_all_three_pairs_need_not_have_one_common_trajectory() {
        let s=free(0.,0.);let x=[1.,2.,3.];let y=[6.,6.,12.];
        for [a,b] in [[0,1],[0,2],[1,2]] {
            let pair=certify_square_joint_exact_pair(&s,4.,[x[a],x[b]],[y[a],y[b]],0.,0.,AP,true).unwrap();
            assert_eq!(pair.status,PairStatus::Compatible);
        }
        // Every pair has a witness at the calibration corner (0,0); a
        // continuous, positive-area search still cannot explain all three.
        let f=fit([0.,1./4096.],[0.,1./65536.]);
        let joint=ask(&s,x,y,&f);
        assert_eq!(joint.status,TrajectoryIncompatible);
        assert!(joint.separated_cuts>0);assert!(joint.source_witness_a.is_none());
        let valid=ask(&s,x,[6.,6.,9.],&f);
        assert_eq!(valid.status,Compatible);
        assert_eq!(valid.source_witness_a.unwrap()[2],[[Some(1.);2],[Some(1.);2],[Some(2.);2]]);
    }
    #[test]
    fn unresolved_crossing_of_held_order_or_acquired_knot_abstains() {
        let s: [DerivativeSweep;3]=std::array::from_fn(|j|sweep((j+1)as f64,&[0.,1.,2.],&[0.,1.,2.],vec![Some([0.,8.]);2],0.,0.));
        let f=fit([0.,0.25],[0.;2]);
        let q=ask(&s,[0.4,0.9,1.2],[0.3,0.5,1.2],&f);
        assert_eq!(q.status,Hold);assert_eq!(q.reason,"registered_read_crosses_acquired_knot_in_lead_region");
        let q=ask(&s,[0.4,0.4125,0.6],[0.,0.25,0.],&f);
        assert_eq!(q.status,Hold);assert_eq!(q.reason,"held_registered_order_not_stable");
        let mut gap=s;
        gap[0].slope_bounds[1]=None;
        assert_eq!(ask(&gap,[0.25,1.,1.5],[0.25,1.,1.5],&fit([0.;2],[0.;2])).status,Hold);
        // All three reads exactly at the observed node bordering the gap.
        assert_eq!(ask(&gap,[1.;3],[1.;3],&fit([0.;2],[0.;2])).status,Compatible);
    }
    #[test]
    fn row_subset_oracle_for_locally_linear_but_mixed_leads() {
        let src=forced();let f=fit([0.375,0.625],[0.375,0.625]);let y=[-0.5,0.25,0.5];
        let mut good=0;
        for a in 0..=4 {for b in 0..=4 {for c in 0..=4 {
            let v=std::array::from_fn(|q|{let h=0.375+[a,b,c][q] as f64/16.;port(y[q],y[q],h,1.-h)});
            let q=ask(&src,v,y,&f);
            // Each observation's nonzero i-i³ identifies its own linear
            // coefficient once the sources alone enforce r+k=1.
            if a==b && b==c {assert_eq!(q.status,Compatible);good+=1;}
            else {assert_eq!(q.status,TrajectoryIncompatible);}
        }}}
        assert_eq!(good,5);
    }
    #[test]
    fn stable_multicell_and_negative_weight_match_known_lead_transport() {
        let mut n=0;let mut hits=0;let mut misses=0;
        for (a,k) in [(0.,0.),(0.125,0.015625)] {
            let values=[[0.,1.,2.],[0.,-1.,-2.],[0.,0.,0.]];
            let gs=[[0.,2.],[-2.,0.],[-1.,1.]];
            let mut s:[DerivativeSweep;3]=std::array::from_fn(|j|sweep((j+1)as f64,&[0.,1.,2.],&values[j],vec![Some(gs[j]);2],a,k));
            s[1].port_v.reverse();s[1].current_a.reverse();s[1].slope_bounds.reverse();
            let f=fit([a;2],[k;2]);
            let x=[1.75,0.25,1.25];
            for aa in [3.,5.,7.] {for bb in [0.,1.,2.] {for cc in [3.,4.,6.] {
                let y=[aa,bb,cc];let v=std::array::from_fn(|j|port(x[j],y[j],a,k));
                let h=ask(&s,v,y,&f);
                let known=certify_square_joint_exact_triplet(&s,4.,v,y,a,k,AP,true).unwrap();
                let expected=match known.status {
                    TripletStatus::Compatible=>{hits+=1;Compatible},
                    TripletStatus::PairIncompatible|TripletStatus::PairwisePassJointFail=>{misses+=1;TrajectoryIncompatible},
                    other=>panic!("unexpected fixed classification {other:?}"),
                };
                assert_eq!(h.status,expected);
                if h.status==Compatible {
                    assert_eq!(h.registered_order,Some([1,2,0]));
                    assert_eq!(h.source_witness_cf(1,2),known.source_witness_cf(1,2));
                }
                n+=1;
            }}}
        }
        assert_eq!(n,54);assert!(hits>0 && misses>0);
    }
    #[test]
    fn proper_status_of_invalid_inputs_fixture_source_and_unqualified_aperture() {
        let mut s=forced();let f=fit([0.,1.],[0.,1.]);
        assert!(certify_square_joint_stable_triplet(&s,4.,[0.,0.,f64::NAN],[0.;3],&f,AP,false).is_err());
        assert_eq!(certify_square_joint_stable_triplet(&s,4.,[0.;3],[0.;3],&f,AP,false).unwrap().status,Hold);
        assert_eq!(ask(&s,[0.;3],[33.;3],&f).status,Hold);
        let no=fit_lead_coupon([0.,1.],[0.,1.],&[LeadCoupon{id:"short".into(),kind:LeadCouponKind::MetalShort,
            current_a:[1.;2],voltage_v:[-1.;2],qualified:true}],true).unwrap();
        assert_eq!(ask(&s,[0.;3],[0.;3],&no).status,FixtureIncompatible);
        s[0].slope_bounds[0]=Some([0.,0.]);
        assert_eq!(ask(&s,[0.;3],[0.;3],&f).status,SourceIncompatible);
    }
    #[test]
    fn genuine_two_dimensional_slack_prior_has_only_one_nonbinary_path() {
        // The source endpoints alone admit this entire rectangle with slack.
        // Only source 1 contributes: the other two curves are identically zero.
        // At the true r=1/3,k=2/3 the four successive local slopes are 1,2,1,2.
        // Let R,K be perturbations of that lead. On a slope-1 segment we
        // need R+A K >= 0; on a slope-2 segment R+A K <= 0, where
        // A=i_left²+i_left*i_right+i_right² strictly increases between bins.
        // The first two prohibit K>0; the next adjacent pair prohibits K<0.
        // Thus the unique compatible lead is not a dyadic sample in the box.
        let s=[DerivativeSweep{side:1.,current_a:vec![0.,1.5],port_v:vec![0.,3.75],slope_bounds:vec![Some([1.,2.])]},
            sweep(2.,&[-4.,4.],&[0.,0.],vec![Some([0.,0.])],0.,0.),
            sweep(3.,&[-4.,4.],&[0.,0.],vec![Some([0.,0.])],0.,0.)];
        let a=[0.25,0.375];let k=[0.625,0.6875];let v=[11./32.,33./32.,7./4.];let y=[0.25,0.75,1.];
        for ra in a { for rk in k {
            let sec=1.5/(3.75-ra*1.5-rk*1.5*1.5*1.5);
            assert!(1.<sec && sec<2.);
            assert_ne!(certify_square_joint_exact_triplet(&s,4.,v,y,ra,rk,AP,true).unwrap().status,TripletStatus::Compatible);
        }}
        let out=ask(&s,v,y,&fit(a,k));assert_eq!(out.status,Compatible);
        assert!(out.separated_cuts>=2);
        assert_eq!(out.lead_witness_cf(0),Some((false,vec!["0".into(),"11".into()])));
        assert_eq!(out.lead_witness_cf(1),Some((false,vec!["0".into(),"1".into(),"10".into()])));
    }
}
