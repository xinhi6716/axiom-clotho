//! Two delayed, exact terminal reads on ONE geometry-transferred static trajectory.
//!
//! Registration is per observation and per source knot: x=V-rI-kI³. At common
//! x the held current is quadratic in drawn square side, determined by three
//! independent source functions. For each source, two evaluations (u,v) belong
//! to the intersection of their pointwise cones and a strip on v-u. In one
//! derivative-qualified cell this last bound is m*(x2-x1)..M*(x2-x1), sorted;
//! in different cells a measured knot separates the free pieces. Each admissible
//! assignment is realized by linear interpolation through the original knots
//! and the two inserted values, in local-coordinate order. A denied gap is
//! NEVER interpreted as an unbounded-slope cell.
//!
//! A polygon whose edge normals lie in ±{(1,0),(0,1),(-1,1)} stays in that
//! family under scalar multiplication, including a negative geometry weight,
//! and Minkowski addition: in the plane the edge directions of a polygon sum
//! are the merged directions of its summands. Degenerate segments/points are
//! included. Adding the six individually attained supports is therefore exact,
//! not an axis-aligned independence approximation. Back-substitution supplies
//! one common source-trajectory witness, not just three inequalities.
//!
//! This tests two *specified* observations, not measurement intervals, Q>=3,
//! an unknown lead, unique inversion at a port, an intrinsic material law, or
//! a general predictive-accuracy result. Source/branch/state/plane, independent
//! derivative bounds in registered coordinates, and coefficient provenance
//! must be qualified separately. The signed current aperture qualifies the
//! use of H at observed source/held currents; reject no source by silently
//! clipping its allowed excursions: unsupported aperture gives HOLD. Only two held terminal
//! observations are asserted; no intermediate terminal waveform is observed.

use crate::iv_forest_rational::Rat;
use crate::iv_square_port_derivative::DerivativeSweep;
use std::cmp::Ordering;

type Band = [Rat; 2];
pub type PairDisplayBand = [Option<f64>; 2];
type Point = [Rat; 2];

fn i(n: i64) -> Rat { Rat::from_i64(n) }
fn r(x: f64) -> Rat { Rat::from_f64(x) }
fn singleton(x: &Rat) -> Band { [x.clone(), x.clone()] }
fn sorted(a: Rat, b: Rat) -> Band { if a <= b { [a, b] } else { [b, a] } }
fn contains(b: &Band, x: &Rat) -> bool { &b[0] <= x && x <= &b[1] }
fn clip(a: &Band, b: &Band) -> Band {
    [a[0].clone().max(b[0].clone()), a[1].clone().min(b[1].clone())]
}
fn diff(u: &Band, v: &Band) -> Band { [v[0].sub(&u[1]), v[1].sub(&u[0])] }
fn display(b: &Band) -> PairDisplayBand { [b[0].bracket()[0], b[1].bracket()[1]] }
fn finite_band(b: [f64; 2]) -> bool { b[0].is_finite() && b[1].is_finite() && b[0]<=b[1] }
fn reg(v: f64, y: &Rat, a: &Rat, k: &Rat) -> Rat {
    r(v).sub(&y.mul(&a.add(&k.mul(y).mul(y))))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairStatus {
    Compatible,
    MarginalPassJointFail,
    PointIncompatible,
    SourceIncompatible,
    Hold,
}

#[derive(Clone, Debug)]
pub struct PairReport {
    pub status: PairStatus,
    pub reason: &'static str,
    pub marginal_pass: Option<[bool; 2]>,
    /// Outward brackets of the two individual registered coordinates.
    pub local_v: Option<[PairDisplayBand; 2]>,
    /// Sharp, registered-coordinate current marginals, outward for display.
    /// These are evaluated at the two candidate-specific local coordinates,
    /// not predictive current intervals at unconstrained terminal voltages.
    pub marginal_a: Option<[PairDisplayBand; 2]>,
    /// Sharp band for I2-I1 at these same fixed registered coordinates.
    pub difference_a: Option<PairDisplayBand>,
    /// Display only: adjacent f64 bracketing each of the six exact currents.
    pub source_witness_a: Option<[[PairDisplayBand; 2]; 3]>,
    exact_witness: Option<[Point; 3]>,
}

impl PairReport {
    fn empty(status: PairStatus, reason: &'static str) -> Self {
        Self { status, reason, marginal_pass:None, local_v:None, marginal_a:None,
            difference_a:None, source_witness_a:None, exact_witness:None }
    }
    /// Exact, portable value: (negative, regular continued fraction of abs(value)).
    /// Each nonnegative integer coefficient is written in base two (no prefix).
    /// [a0,a1,...] means a0+1/(a1+1/(...)); zero -> (false,["0"]).
    /// Unlike the display brackets this also encodes non-dyadic witness values.
    pub fn source_witness_cf(&self, source: usize, point: usize) -> Option<(bool, Vec<String>)> {
        let z=self.exact_witness.as_ref()?.get(source)?.get(point)?;
        Some(continued_fraction(z))
    }
}

fn continued_fraction(z: &Rat) -> (bool,Vec<String>) {
    let negative=z.sign()==Ordering::Less;
    let mut x=if negative {i(0).sub(z)} else {z.clone()};
    let mut terms=Vec::new();
    loop {
        let mut powers=Vec::new();
        let mut p=i(1);
        while p<=x {powers.push(p.clone());p=p.add(&p);}
        let mut q=String::new();
        for p in powers.iter().rev(){
            if p<=&x {q.push('1');x=x.sub(p);} else {q.push('0');}
        }
        if q.is_empty(){q.push('0');}
        terms.push(q);
        if x.sign()==Ordering::Equal {break;}
        x=i(1).div(&x);
    }
    (negative,terms)
}

#[derive(Clone, Debug)]
struct Hex { u:Band, v:Band, d:Band }
impl Hex {
    fn zero() -> Self {Self{u:singleton(&i(0)),v:singleton(&i(0)),d:singleton(&i(0))}}
    fn contains(&self, p:&Point) -> bool {
        contains(&self.u,&p[0]) && contains(&self.v,&p[1]) && contains(&self.d,&p[1].sub(&p[0]))
    }
    /// Eliminate the other coordinate separately for each normal; the three
    /// intersections are independent calculations from the ORIGINAL bounds.
    fn tightened(&self) -> Option<Self> {
        if [&self.u,&self.v,&self.d].iter().any(|b|b[0]>b[1]) {return None;}
        let u=clip(&self.u,&[self.v[0].sub(&self.d[1]),self.v[1].sub(&self.d[0])]);
        let v=clip(&self.v,&[self.u[0].add(&self.d[0]),self.u[1].add(&self.d[1])]);
        let d=clip(&self.d,&diff(&self.u,&self.v));
        if u[0]>u[1] || v[0]>v[1] || d[0]>d[1] {None} else {Some(Self{u,v,d})}
    }
    /// Inputs have already been tightened, so all six supports are attained.
    fn add(&self, b:&Self) -> Self {
        let f=|x:&Band,y:&Band|[x[0].add(&y[0]),x[1].add(&y[1])];
        Self{u:f(&self.u,&b.u),v:f(&self.v,&b.v),d:f(&self.d,&b.d)}
    }
    fn scaled(&self, w:&Rat) -> Self {
        let f=|b:&Band|sorted(w.mul(&b[0]),w.mul(&b[1]));
        Self{u:f(&self.u),v:f(&self.v),d:f(&self.d)}
    }
    /// Pick a point in A intersect (target-B), lexicographically smallest.
    fn split(&self, b:&Self, target:&Point) -> Option<Point> {
        let f=|a:&Band,b:&Band,t:&Rat|clip(a,&[t.sub(&b[1]),t.sub(&b[0])]);
        let u=f(&self.u,&b.u,&target[0]);
        let v=f(&self.v,&b.v,&target[1]);
        let d=f(&self.d,&b.d,&target[1].sub(&target[0]));
        let h=Self{u,v,d}.tightened()?;
        let u=h.u[0].clone();let v=h.v[0].clone().max(u.add(&h.d[0]));
        let p=[u,v];
        if h.contains(&p) {Some(p)} else {None}
    }
}

struct Trace {x:Vec<Rat>, y:Vec<Rat>, slopes:Vec<Option<Band>>}
impl Trace {
    fn new(s:&DerivativeSweep,a:&Rat,k:&Rat,range:&Band)->Result<Self,(PairStatus,&'static str)> {
        use PairStatus::{Hold,SourceIncompatible};
        let mut y:Vec<_>=s.current_a.iter().copied().map(r).collect();
        if y.iter().any(|z|!contains(range,z)) {return Err((Hold,"source_read_outside_signed_current_aperture"));}
        let mut x:Vec<_>=s.port_v.iter().zip(&y).map(|(&v,z)|reg(v,z,a,k)).collect();
        let mut slopes:Vec<_>=s.slope_bounds.iter().map(|b|b.map(|c|c.map(r))).collect();
        if x.len()>1 && x[0]>x[1] {x.reverse();y.reverse();slopes.reverse();}
        if x.windows(2).any(|v|v[0]>=v[1]) {return Err((Hold,"source_turn_or_duplicate_registered_voltage"));}
        for (j,b) in slopes.iter().enumerate() {
            if let Some(g)=b {
                let dx=x[j+1].sub(&x[j]);let dy=y[j+1].sub(&y[j]);
                let lo=g[0].mul(&dx);let hi=g[1].mul(&dx);
                if dy<lo || dy>hi {
                    return Err((SourceIncompatible,"source_secant_outside_hard_derivative_bounds"));
                }
                // Universal source aperture, not extra information silently
                // clipping a previously admissible trace. The lower/upper
                // cone envelopes attain their extrema at their switches.
                if g[0].sign()==Ordering::Less && g[1].sign()==Ordering::Greater && dy>lo && dy<hi {
                    let width=g[1].sub(&g[0]);
                    let min=y[j].add(&g[0].mul(&hi.sub(&dy).div(&width)));
                    let max=y[j].add(&g[1].mul(&dy.sub(&lo).div(&width)));
                    if min<range[0] || max>range[1] {
                        return Err((Hold,"source_excursion_outside_signed_current_aperture"));
                    }
                }
            }
        }
        Ok(Self{x,y,slopes})
    }
    fn at(&self,x:&Rat,range:&Band)->Option<(Band,Option<usize>)>{
        match self.x.binary_search(x) {
            Ok(j)=>Some((singleton(&self.y[j]),None)),
            Err(j) if j>0 && j<self.x.len()=>{
                let e=j-1;let g=self.slopes[e].as_ref()?;
                let dl=x.sub(&self.x[e]);let dr=self.x[j].sub(x);
                let lo=self.y[e].add(&g[0].mul(&dl)).max(self.y[j].sub(&g[1].mul(&dr)));
                let hi=self.y[e].add(&g[1].mul(&dl)).min(self.y[j].sub(&g[0].mul(&dr)));
                Some((clip(&[lo,hi],range),Some(e)))
            }
            _=>None,
        }
    }
    fn pair(&self,x:&Point,range:&Band)->Result<Hex,&'static str> {
        let (u,a)=self.at(&x[0],range).ok_or("first_registered_coordinate_outside_qualified_source_support")?;
        let (v,b)=self.at(&x[1],range).ok_or("second_registered_coordinate_outside_qualified_source_support")?;
        let path=sorted(x[0].clone(),x[1].clone());
        if path[0]<path[1] && self.slopes.iter().enumerate().any(|(j,g)|g.is_none() && self.x[j]<path[1] && path[0]<self.x[j+1]) {
            return Err("registered_pair_crosses_denied_source_edge");
        }
        let d=if x[0]==x[1] {singleton(&i(0))}
            else if let (Some(j),Some(l))=(a,b) {
                if j==l {
                    let dx=x[1].sub(&x[0]);let g=self.slopes[j].as_ref().expect("supported cell");
                    sorted(g[0].mul(&dx),g[1].mul(&dx))
                } else {diff(&u,&v)}
            } else {diff(&u,&v)};
        Hex{u,v,d}.tightened().ok_or("no_source_pair_in_qualified_current_aperture")
    }
}

#[allow(clippy::too_many_arguments)]
pub fn certify_square_joint_exact_pair(
    sweeps:&[DerivativeSweep;3],held_side:f64,port_v:[f64;2],current_a:[f64;2],
    series_ohm:f64,lead_cubic:f64,qualified_current_a:[f64;2],assumptions_qualified:bool,
) -> Result<PairReport,String> {
    if !series_ohm.is_finite() || !lead_cubic.is_finite() {return Err("finite fixed lead coefficients required".into());}
    certify_square_joint_exact_pair_at(sweeps,held_side,port_v,current_a,&r(series_ohm),&r(lead_cubic),qualified_current_a,assumptions_qualified)
}

/// Internal entry for certified non-dyadic rational fixed coefficients; do not
/// round a calibrated vertex, line point, or cusp to call the public f64 API.
#[allow(clippy::too_many_arguments)]
pub(crate) fn certify_square_joint_exact_pair_at(
    sweeps:&[DerivativeSweep;3],held_side:f64,port_v:[f64;2],current_a:[f64;2],
    series_ohm:&Rat,lead_cubic:&Rat,qualified_current_a:[f64;2],assumptions_qualified:bool,
) -> Result<PairReport,String> {
    use PairStatus::*;
    let sides=[sweeps[0].side,sweeps[1].side,sweeps[2].side,held_side];
    if sides.iter().enumerate().any(|(j,z)|!z.is_finite() || *z<=0. || sides[..j].contains(z)) {
        return Err("require four distinct positive finite drawn square sides".into());
    }
    if !port_v.iter().chain(&current_a).all(|z|z.is_finite()) || !finite_band(qualified_current_a) {
        return Err("two finite paired terminal observations and finite ordered current aperture required".into());
    }
    for s in sweeps {
        let n=s.current_a.len();
        if !(1..=512).contains(&n) || n!=s.port_v.len() || s.slope_bounds.len()!=n-1
            || !s.current_a.iter().chain(&s.port_v).all(|z|z.is_finite())
            || s.slope_bounds.iter().flatten().any(|&b|!finite_band(b)) {
            return Err("require 1..512 paired finite knots and an ordered slope bound or explicit gap per edge".into());
        }
    }
    if !assumptions_qualified {return Ok(PairReport::empty(Hold,"same_branch_plane_lead_or_independent_derivative_laws_unqualified"));}
    if series_ohm.sign()==Ordering::Less || lead_cubic.sign()==Ordering::Less {
        return Ok(PairReport::empty(Hold,"passive_nonnegative_lead_law_required"));
    }
    let range=qualified_current_a.map(r);let observed=current_a.map(r);
    if observed.iter().any(|z|!contains(&range,z)) {return Ok(PairReport::empty(Hold,"held_read_outside_signed_current_aperture"));}
    let x:Point=std::array::from_fn(|j|reg(port_v[j],&observed[j],series_ohm,lead_cubic));
    let mut result=PairReport::empty(Hold,"registered_pair_support_unavailable");
    result.local_v=Some(std::array::from_fn(|t|x[t].bracket()));
    let sides=sides.map(r);
    let w:[Rat;3]=std::array::from_fn(|j|{
        let a=&sides[(j+1)%3];let b=&sides[(j+2)%3];
        sides[3].sub(a).mul(&sides[3].sub(b)).div(&sides[j].sub(a).mul(&sides[j].sub(b)))
    });
    let mut original=Vec::with_capacity(3);
    let mut pending=None;
    for s in sweeps {
        match Trace::new(s,series_ohm,lead_cubic,&range) {
            Err((SourceIncompatible,why)) => {result.status=SourceIncompatible;result.reason=why;return Ok(result);}
            Err((_,why)) => {pending.get_or_insert(why);}
            Ok(t) => match t.pair(&x,&range) {
                Ok(h)=>original.push(h),
                Err(why)=>{pending.get_or_insert(why);}
            },
        }
    }
    if let Some(why)=pending {result.reason=why;return Ok(result);}
    let weighted:[Hex;3]=std::array::from_fn(|j|original[j].scaled(&w[j]));
    let tail1=weighted[1].add(&weighted[2]);let sum=weighted[0].add(&tail1);
    let marg=[contains(&sum.u,&observed[0]),contains(&sum.v,&observed[1])];
    result.marginal_pass=Some(marg);
    result.marginal_a=Some([display(&sum.u),display(&sum.v)]);
    result.difference_a=Some(display(&sum.d));
    if !marg.iter().all(|b|*b) {
        result.status=PointIncompatible;result.reason="held_point_outside_registered_current_marginal";return Ok(result);
    }
    if !contains(&sum.d,&observed[1].sub(&observed[0])) {
        result.status=MarginalPassJointFail;result.reason="individual_points_pass_but_held_difference_outside_common_trajectory_strip";
        return Ok(result);
    }
    let tail=[tail1,weighted[2].clone(),Hex::zero()];
    let mut rest=observed.clone();let mut exact:Vec<Point>=Vec::with_capacity(3);
    for j in 0..3 {
        let z=weighted[j].split(&tail[j],&rest).ok_or("internal joint-pair witness decomposition failed")?;
        rest=[rest[0].sub(&z[0]),rest[1].sub(&z[1])];
        let p=[z[0].div(&w[j]),z[1].div(&w[j])];
        if !original[j].contains(&p){return Err("internal witness violates source polygon".into());}
        exact.push(p);
    }
    if rest.iter().any(|v|v.sign()!=Ordering::Equal){return Err("internal witness sum mismatch".into());}
    let exact:[Point;3]=exact.try_into().expect("three constructed source pairs");
    result.source_witness_a=Some(std::array::from_fn(|j|std::array::from_fn(|t|exact[j][t].bracket())));
    result.exact_witness=Some(exact);result.status=Compatible;result.reason="attained_two_point_common_static_source_trajectory";
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use PairStatus::*;
    const RANGE:[f64;2]=[-32.,32.];
    fn term(x:f64,y:f64,a:f64,k:f64)->f64 { x+a*y+k*y*y*y }
    fn sweep(side:f64,x:&[f64],y:&[f64],g:&[Option<[f64;2]>],a:f64,k:f64)->DerivativeSweep {
        DerivativeSweep {side,current_a:y.to_vec(),port_v:x.iter().zip(y).map(|(&x,&y)|term(x,y,a,k)).collect(),slope_bounds:g.to_vec()}
    }
    fn sources(active:usize,a:f64,k:f64)->[DerivativeSweep;3] {
        std::array::from_fn(|j|if j==active {
            sweep(j as f64+1.,&[0.,1.],&[0.,1.],&[Some([0.,2.])],a,k)
        } else {sweep(j as f64+1.,&[0.,1.],&[0.,0.],&[Some([0.,0.])],a,k)})
    }
    fn call(s:&[DerivativeSweep;3],x:[f64;2],y:[f64;2],a:f64,k:f64)->PairReport{
        let v=std::array::from_fn(|j|term(x[j],y[j],a,k));
        certify_square_joint_exact_pair(s,4.,v,y,a,k,RANGE,true).unwrap()
    }
    fn some(b:[f64;2])->PairDisplayBand { b.map(Some) }
    #[test]
    fn two_individually_admissible_reads_do_not_make_one_curve() {
        let x=[3./8.,5./8.];
        for (a,k) in [(0.,0.),(0.5,0.125)] {
            let s=sources(0,a,k);
            let f=call(&s,x,[0.,1.],a,k);
            assert_eq!(f.status,MarginalPassJointFail);
            assert_eq!(f.local_v,Some([some([x[0];2]),some([x[1];2])]));
            assert_eq!(f.marginal_pass,Some([true,true]));
            assert_eq!(f.marginal_a,Some([some([0.,0.75]),some([0.25,1.])]));
            assert_eq!(f.difference_a,Some(some([0.,0.5])));
            assert!(f.source_witness_a.is_none());
            let good=call(&s,x,[0.25,0.75],a,k);
            assert_eq!(good.status,Compatible);
            assert_eq!(good.source_witness_a.unwrap()[0],[some([0.25;2]),some([0.75;2])]);
            let rev=call(&s,[x[1],x[0]],[0.75,0.25],a,k);
            assert_eq!(rev.status,Compatible);
            assert_eq!(rev.difference_a,Some(some([-0.5,0.])));
            let one=call(&s,x,[1.,0.75],a,k);
            assert_eq!(one.status,PointIncompatible);
            assert_eq!(one.marginal_pass,Some([false,true]));
        }
        let over=f64::from_bits(0.75f64.to_bits()+1);
        assert_eq!(call(&sources(0,0.,0.),x,[0.25,over],0.,0.).status,MarginalPassJointFail);
    }
    #[test]
    fn negative_geometry_weight_has_real_nondyadic_witness() {
        let a=0.5;let k=0.125;let s=sources(1,a,k);
        let p=call(&s,[0.375,0.625],[-0.5,-0.75],a,k);
        assert_eq!(p.status,Compatible);
        assert_eq!(p.difference_a,Some(some([-1.5,0.])));
        assert_eq!(p.source_witness_cf(1,0),Some((false,vec!["0".into(),"110".into()])));
        assert_eq!(p.source_witness_cf(1,1),Some((false,vec!["0".into(),"100".into()])));
        assert_eq!(p.source_witness_cf(3,0),None);
        assert_eq!(p.source_witness_cf(0,2),None);
        let b=p.source_witness_a.unwrap()[1][0];
        assert_eq!(b[0].unwrap().to_bits()+1,b[1].unwrap().to_bits());
        let s=[s[2].clone(),s[0].clone(),s[1].clone()];
        let p=call(&s,[0.375,0.625],[-0.5,-0.75],a,k);
        assert_eq!(p.status,Compatible);
        assert_eq!(p.source_witness_cf(2,0),Some((false,vec!["0".into(),"110".into()])));
    }
    #[test]
    fn independent_pieces_are_split_at_known_knot_not_across_a_denied_gap() {
        let mut s=sources(0,0.,0.);
        s[0]=sweep(1.,&[0.,0.5,1.],&[0.,0.5,1.],&[Some([0.,2.]);2],0.,0.);
        assert_eq!(call(&s,[0.25,0.75],[0.,1.],0.,0.).status,Compatible);
        let a=call(&s,[0.25,0.5],[0.,0.5],0.,0.);
        assert_eq!(a.status,Compatible);
        assert_eq!(a.difference_a,Some(some([0.,0.5])));
        s[0].slope_bounds[1]=None;
        let p=call(&s,[0.5,1.],[0.5,1.],0.,0.);
        assert_eq!(p.status,Hold);
        assert_eq!(p.reason,"registered_pair_crosses_denied_source_edge");
        // Passing over a denied cell from points EACH in qualified cells is
        // not repaired by taking the product of their individual envelopes.
        s[0]=sweep(1.,&[0.,0.25,0.75,1.],&[0.,0.25,0.75,1.],&[Some([1.,1.]),None,Some([1.,1.])],0.,0.);
        assert_eq!(call(&s,[0.125,0.875],[0.125,0.875],0.,0.).reason,"registered_pair_crosses_denied_source_edge");
        assert_eq!(call(&s,[0.,0.125],[0.,0.125],0.,0.).status,Compatible);
        assert_eq!(call(&s,[0.25,0.625],[0.25,0.625],0.,0.).status,Hold);
    }
    #[test]
    fn repeats_reverse_acquisition_and_no_subnormal_tolerance() {
        let mut s=sources(0,0.5,0.);
        for sweep in &mut s {sweep.current_a.reverse();sweep.port_v.reverse();sweep.slope_bounds.reverse();}
        let pass=call(&s,[0.5,0.5],[0.25,0.25],0.5,0.);
        assert_eq!(pass.status,Compatible);
        let fail=call(&s,[0.5,0.5],[0.25,0.75],0.5,0.);
        assert_eq!(fail.status,MarginalPassJointFail);
        assert_eq!(fail.difference_a,Some(some([0.,0.])));
        let sub=f64::from_bits(1);
        let fail=call(&sources(0,0.,0.),[0.,sub],[0.,f64::from_bits(3)],0.,0.);
        assert_eq!(fail.status,PointIncompatible);
        assert_eq!(fail.marginal_pass,Some([true,false]));
    }
    #[test]
    fn distinct_invalid_hold_and_excluded_raw_source_cases() {
        let mut s=sources(0,0.,0.);
        assert_eq!(certify_square_joint_exact_pair(&s,4.,[0.,1.],[0.,1.],0.,0.,RANGE,false).unwrap().status,Hold);
        assert_eq!(certify_square_joint_exact_pair(&s,4.,[0.,1.],[0.,1.],-1.,0.,RANGE,true).unwrap().status,Hold);
        assert!(certify_square_joint_exact_pair(&s,4.,[0.,f64::NAN],[0.,1.],0.,0.,RANGE,true).is_err());
        assert!(certify_square_joint_exact_pair(&s,1.,[0.,1.],[0.,1.],0.,0.,RANGE,true).is_err());
        assert_eq!(call(&s,[0.,2.],[0.,1.],0.,0.).status,Hold);
        s[0].slope_bounds[0]=Some([0.,0.5]);
        assert_eq!(call(&s,[0.,1.],[0.,1.],0.,0.).status,SourceIncompatible);
        s[0].slope_bounds[0]=Some([2.,0.5]);
        assert!(certify_square_joint_exact_pair(&s,4.,[0.,1.],[0.,1.],0.,0.,RANGE,true).is_err());
        s[0]=sweep(1.,&[0.,0.5,0.25],&[0.,0.,0.],&[Some([0.,0.]);2],0.,0.);
        assert_eq!(call(&s,[0.,1.],[0.,1.],0.,0.).reason,"source_turn_or_duplicate_registered_voltage");
        s[0]=sweep(1.,&[0.,1.],&[0.,0.],&[Some([-2.,2.])],0.,0.);
        let p=certify_square_joint_exact_pair(&s,4.,[0.25,0.75],[0.,0.],0.,0.,[-0.125,0.125],true).unwrap();
        assert_eq!(p.status,Hold);
        assert_eq!(p.reason,"source_excursion_outside_signed_current_aperture");
    }
    #[test]
    fn rational_calibration_not_converted_to_its_nearest_float() {
        let s=std::array::from_fn(|j|sweep(j as f64+1.,&[0.,1.],&[1.,1.],&[Some([0.,0.])],0.,0.));
        let a=i(1).div(&i(3));let p=certify_square_joint_exact_pair_at(&s,4.,[0.5,0.75],[1.,1.],&a,&i(0),RANGE,true).unwrap();
        assert_eq!(p.status,Compatible);
        assert_eq!(p.local_v.unwrap()[0],i(1).div(&i(6)).bracket());
        fn decode(sign:bool,terms:Vec<String>)->Rat {
            let mut n=i(1);let mut d=i(0);
            for t in terms.into_iter().rev() {
                let mut a=i(0);for b in t.bytes(){a=a.add(&a).add(&i((b-b'0')as i64));}
                let u=a.mul(&n).add(&d);d=n;n=u;
            }
            let z=n.div(&d);if sign{i(0).sub(&z)}else{z}
        }
        for n in -32..=32 {for d in 1..=17 {
            let z=i(n).div(&i(d));let (s,t)=continued_fraction(&z);assert_eq!(decode(s,t),z);
        }}
    }
}
