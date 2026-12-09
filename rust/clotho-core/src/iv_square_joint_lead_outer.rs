//! Necessary, not sufficient, two-read test under an unknown common odd-cubic
//! terminal drop H(I)=r I+k I³. Every node represents a closed set of *shared*
//! coefficients, not separately tunable drops on the source/held voltages.
//! Optional coupon polygons are kept correlated, including lines and points.
//!
//! For a fixed lead, three absolutely continuous source currents f_j(x) on
//! their qualified acquisition edges lift to the held side as sum(w_j f_j(x)),
//! with signed quadratic Lagrange weights. Source slopes enclose secants on
//! the entire connected path between the two registered x values. Therefore
//! one needed change in held current lies in (x2-x1) times the signed sum
//! of those slope bands. This can refute two separately attainable readings.
//! Affine x differences attain their extrema at polygon vertices. Interval
//! products and marginal current cones enlarge the attainable set, never
//! shrink it. Strict separation alone is used to refute the whole node.
//! A retained parameter box is not a feasible lead, curve or measurement.
//!
//! Qualification means: same state/branch, sense plane and actual through
//! current, valid static lead law over the relevant currents, quadratic
//! side interpolation at common x, hard a.e. slope bounds. No assumption
//! about connections through missing edges, unregistered endpoints, unknown
//! branches or extrapolation in x. A stated geometry extrapolation in side
//! requires the same qualified quadratic model over all four drawn sides.

use crate::iv_forest_rational::Rat;
use crate::iv_square_lead_coupon::{clip_closed, LeadCouponFit, LeadCouponStatus};
use crate::iv_square_port_derivative::DerivativeSweep;
use std::collections::VecDeque;

type Band = [Rat; 2];
type Point = [Rat; 2]; // (r,k)
fn n(x: i64) -> Rat { Rat::from_i64(x) }
fn r(x: f64) -> Rat { Rat::from_f64(x) }
fn pt(x: &Rat) -> Band { [x.clone(), x.clone()] }
fn inside(x: &Rat, b: &Band) -> bool { b[0] <= *x && *x <= b[1] }
fn join(slot: &mut Option<Band>, candidate: Band) {
    *slot = Some(match slot.take() {
        None => candidate,
        Some([l,h]) => [l.min(candidate[0].clone()), h.max(candidate[1].clone())],
    });
}
fn bounds(mut values: impl Iterator<Item = Rat>) -> Band {
    let a = values.next().expect("bounds of nonempty set");
    values.fold(pt(&a), |[l,h],v| [l.min(v.clone()),h.max(v)])
}
fn add(a: &Band,b: &Band) -> Band { [a[0].add(&b[0]),a[1].add(&b[1])] }
fn sub(a: &Band,b: &Band) -> Band { [a[0].sub(&b[1]),a[1].sub(&b[0])] }
fn mul(a: &Band,b: &Band) -> Band {
    bounds(a.iter().flat_map(|x| b.iter().map(move |y| x.mul(y))))
}
fn intersect(a: &Band,b: &Band) -> Option<Band> {
    let l=a[0].clone().max(b[0].clone()); let h=a[1].clone().min(b[1].clone());
    (l<=h).then_some([l,h])
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LeadRectangle {
    /// Closed, independently qualified hard parameter priors.
    pub series_ohm: [f64;2],
    /// V / A³ for H(I)=r I+k I³. Both coefficients are nonnegative.
    pub lead_cubic: [f64;2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OuterStatus { Excluded, Hold }

#[derive(Clone, Debug, PartialEq)]
pub struct OuterScreen {
    pub status: OuterStatus,
    pub reason: &'static str,
    /// Outward, coordinatewise projections of the unresolved exact nodes.
    /// Entries can overlap, and points in them need not obey the coupon.
    pub survivors: Vec<LeadRectangle>,
    pub marginal_pruned: usize,
    pub joint_difference_pruned: usize,
    pub splits: usize,
    /// Leaves retained because order or connected query support was unresolved.
    pub unsupported_leaves: usize,
}

#[derive(Clone)]
struct Read { v:Rat, i:Rat, cube:Rat }
impl Read {
    fn new(v:f64,i:f64)->Self {
        let i=r(i);
        Self {v:r(v), cube:i.mul(&i).mul(&i), i}
    }
    // Range of x(self)-x(other) on the SAME lead polygon, not independently
    // chosen endpoints for two different r,k pairs.
    fn delta(&self, other:&Self, poly:&[Point])->Band {
        let dv=self.v.sub(&other.v); let di=self.i.sub(&other.i);
        let dc=self.cube.sub(&other.cube);
        bounds(poly.iter().map(|p|dv.sub(&p[0].mul(&di)).sub(&p[1].mul(&dc))))
    }
}

struct Src { knots:Vec<Read>, slopes:Vec<Option<Band>> }
struct SourceBounds { marginal:[Band;2], slope:Option<Band> }

fn possible_current(d:&[Band],knots:&[&Read],slopes:&[&Option<Band>])->Option<Band> {
    let zero=n(0);
    let mut out=None;
    for (d,k) in d.iter().zip(knots) {
        if inside(&zero,d) { join(&mut out,pt(&k.i)); }
    }
    for (e,slope) in slopes.iter().enumerate() {
        if d[e][1]<=zero || d[e+1][0]>=zero { continue; }
        // Strict interior potentially contains the query. Ranges of distances
        // are only used CONDITIONALLY on membership in this edge.
        let s=slope.as_ref()?;
        let dl=[zero.clone().max(d[e][0].clone()), d[e][1].clone()];
        let dr=[zero.clone().max(zero.sub(&d[e+1][1])),zero.sub(&d[e+1][0])];
        let l=add(&pt(&knots[e].i),&mul(s,&dl));
        let h=sub(&pt(&knots[e+1].i),&mul(s,&dr));
        if let Some(cur)=intersect(&l,&h) { join(&mut out,cur); }
    }
    out
}

impl Src {
    fn enclose(&self,q:&[Read;2],poly:&[Point])->Option<SourceBounds> {
        let zero=n(0);
        let mut knots:Vec<_>=self.knots.iter().collect();
        let mut slopes:Vec<_>=self.slopes.iter().collect();
        let order:Vec<_>=self.knots.windows(2).map(|p| p[1].delta(&p[0],poly)).collect();
        if order.iter().all(|d|d[0]>zero) { /* increasing */ }
        else if order.iter().all(|d|d[1]<zero) { knots.reverse(); slopes.reverse(); }
        else { return None; } // possible fold, tie or direction change
        let d:[Vec<Band>;2]=std::array::from_fn(|h|knots.iter().map(|p|q[h].delta(p,poly)).collect());
        let last=knots.len()-1;
        if d.iter().any(|row|row[0][0]<zero||row[last][1]>zero){return None;}
        let mut slope=None;
        for (e,s) in slopes.iter().enumerate() {
            // If any actual intervening open interval meets this edge, these
            // two strict tests must both hold. False positives merely HOLD.
            if (d[0][e][1]>zero || d[1][e][1]>zero)
                && (d[0][e+1][0]<zero || d[1][e+1][0]<zero) {
                join(&mut slope,s.as_ref()?.clone());
            }
        }
        let marginal=[possible_current(&d[0],&knots,&slopes)?,possible_current(&d[1],&knots,&slopes)?];
        Some(SourceBounds{marginal,slope})
    }
}

#[derive(Clone, Copy)]
enum NodeState { Unsupported, Marginal, Difference, Unresolved }
fn inspect(src:&[Src;3],q:&[Read;2],w:&[Rat;3],poly:&[Point])->NodeState {
    let dx=q[1].delta(&q[0],poly);
    let zero=n(0);
    let mut total=[pt(&zero),pt(&zero)];
    let mut slopes=pt(&zero);
    for (j,s) in src.iter().enumerate(){
        let Some(z)=s.enclose(q,poly) else { return NodeState::Unsupported; };
        for (acc,m) in total.iter_mut().zip(z.marginal.iter()) { *acc=add(acc,&mul(&pt(&w[j]),m)); }
        match z.slope {
            Some(m)=> slopes=add(&slopes,&mul(&pt(&w[j]),&m)),
            None if dx[0]==zero && dx[1]==zero=>{},
            None=>return NodeState::Unsupported,
        }
    }
    if q.iter().zip(total.iter()).any(|(p,a)|!inside(&p.i,a)) { return NodeState::Marginal; }
    if !inside(&q[1].i.sub(&q[0].i),&mul(&dx,&slopes)) { return NodeState::Difference; }
    NodeState::Unresolved
}

fn valid(a:[f64;2])->bool { a.iter().all(|x|x.is_finite()) && a[0]<=a[1] }
fn axis_clip(poly:&[Point],axis:usize,lim:&Rat,upper:bool)->Vec<Point>{
    let sign=n(if upper{1}else{-1});
    let [a,b]=if axis==0{[sign.clone(),n(0)]}else{[n(0),sign.clone()]};
    clip_closed(poly,&a,&b,&lim.mul(&sign))
}
fn rectangle(p:LeadRectangle)->Vec<Point>{
    let [a,b]=p.series_ohm.map(r); let [c,d]=p.lead_cubic.map(r);
    let mut v=vec![[a.clone(),c.clone()],[b.clone(),c],[b,d.clone()],[a,d]];
    v.dedup(); if v.len()>1 && v.first()==v.last(){v.pop();} v
}
fn extent(poly:&[Point],axis:usize)->Band {
    bounds(poly.iter().map(|p|p[axis].clone()))
}
fn receipt(poly:&[Point])->LeadRectangle {
    let f=|i|{let [a,b]=extent(poly,i);[a.bracket()[0].expect("finite prior"),b.bracket()[1].expect("finite prior")]};
    LeadRectangle{series_ohm:f(0),lead_cubic:f(1)}
}

fn run(sweeps:&[DerivativeSweep;3],held_side:f64,port_v:[f64;2],current_a:[f64;2],
       prior:LeadRectangle,coupon:Option<&LeadCouponFit>,max_splits:usize,qualified:bool)
       ->Result<OuterScreen,String> {
    if !valid(prior.series_ohm)||!valid(prior.lead_cubic)||prior.series_ohm[0]<0.0||prior.lead_cubic[0]<0.0 {
        return Err("finite ordered nonnegative r,k rectangle required".into());
    }
    if max_splits>4096 {return Err("at most 4096 lead-region splits".into());}
    if !port_v.iter().chain(current_a.iter()).all(|v|v.is_finite()){
        return Err("two finite exact signed terminal voltage/current pairs required".into());
    }
    let side=[sweeps[0].side,sweeps[1].side,sweeps[2].side,held_side];
    for (j,v) in side.iter().enumerate(){
        if !v.is_finite()||*v<=0.0||side[..j].contains(v) {return Err("four distinct finite positive sides required".into());}
    }
    for s in sweeps {
        if s.current_a.is_empty() || s.current_a.len()>512 || s.port_v.len()!=s.current_a.len()
            || s.slope_bounds.len()!=s.current_a.len()-1
            || !s.current_a.iter().chain(s.port_v.iter()).all(|v|v.is_finite())
            || !s.slope_bounds.iter().flatten().all(|b|valid(*b)) {
            return Err("source requires 1..512 finite paired knots and one finite ordered slope band or gap per edge".into());
        }
    }
    let mut out=OuterScreen{status:OuterStatus::Hold,reason:"no_certified_trajectory",survivors:vec![],
        unsupported_leaves:0,marginal_pruned:0,joint_difference_pruned:0,splits:0};
    if !qualified {
        out.reason="unqualified_common_state_branch_plane_or_model";out.survivors.push(prior);
        out.unsupported_leaves=1;return Ok(out);
    }
    let mut poly=rectangle(prior);
    if let Some(c)=coupon {
        if c.status!=LeadCouponStatus::Feasible {
            out.reason=if c.status==LeadCouponStatus::Unqualified{"unqualified_coupon"}else{"incompatible_coupon_not_held_trajectory_evidence"};
            out.survivors.push(prior);out.unsupported_leaves=1;return Ok(out);
        }
        poly=c.exact_vertices().to_vec();
        for (i,b) in [prior.series_ohm,prior.lead_cubic].into_iter().enumerate() {
            poly=axis_clip(&poly,i,&r(b[0]),false);poly=axis_clip(&poly,i,&r(b[1]),true);
        }
        if poly.is_empty() {
            out.reason="coupon_and_prior_disjoint_not_held_trajectory_evidence";
            return Ok(out);
        }
    }
    let q=std::array::from_fn(|i|Read::new(port_v[i],current_a[i]));
    let sides=side.map(r);
    let w=std::array::from_fn(|i|(0..3).filter(|j|*j!=i).fold(n(1),|a,j|
        a.mul(&sides[3].sub(&sides[j])).div(&sides[i].sub(&sides[j]))));
    let src=std::array::from_fn(|j|Src{
        knots:sweeps[j].port_v.iter().zip(&sweeps[j].current_a).map(|(&v,&i)|Read::new(v,i)).collect(),
        slopes:sweeps[j].slope_bounds.iter().map(|op|op.map(|a|a.map(r))).collect(),
    });
    let mut queue=VecDeque::from([(poly,0_usize)]);
    while let Some((p,depth))=queue.pop_front() {
        let state=inspect(&src,&q,&w,&p);
        match state {
            NodeState::Marginal=>{out.marginal_pruned+=1;continue;},
            NodeState::Difference=>{out.joint_difference_pruned+=1;continue;},
            _=>{}
        }
        if out.splits<max_splits {
            // Alternate dimensions; raw numeric magnitudes have different units.
            let first=depth%2;
            let next=[first,1-first].into_iter().find_map(|axis|{
                let [l,h]=extent(&p,axis); (l<h).then(||(axis,l.add(&h).div(&n(2))))
            });
            if let Some((axis,m))=next {
                out.splits+=1;
                queue.push_back((axis_clip(&p,axis,&m,true),depth+1));
                queue.push_back((axis_clip(&p,axis,&m,false),depth+1));continue;
            }
        }
        if matches!(state,NodeState::Unsupported){out.unsupported_leaves+=1;}
        out.survivors.push(receipt(&p));
    }
    if out.survivors.is_empty(){out.status=OuterStatus::Excluded;out.reason="all_lead_regions_strictly_separated";}
    else if out.unsupported_leaves>0{out.reason="unresolved_order_or_connected_support";}
    Ok(out)
}

/// Eliminate a box only when every lead in it fails a necessary two-read
/// condition. Zero splits still tests the complete prior once. Both reads
/// may be supplied in either order, including coincident observations.
pub fn screen_two_ports_outer(sweeps:&[DerivativeSweep;3],held_side:f64,port_v:[f64;2],
    current_a:[f64;2],prior:LeadRectangle,max_splits:usize,qualified:bool)->Result<OuterScreen,String>{
    run(sweeps,held_side,port_v,current_a,prior,None,max_splits,qualified)
}

/// As above, intersecting the *exact polygon* of a common qualified coupon
/// with the prior and with each branch-and-bound child. A contradictory
/// calibration is not reported as a held-trajectory refutation.
pub fn screen_two_ports_with_coupon(sweeps:&[DerivativeSweep;3],held_side:f64,port_v:[f64;2],
    current_a:[f64;2],prior:LeadRectangle,coupon:&LeadCouponFit,max_splits:usize,qualified:bool)->Result<OuterScreen,String>{
    run(sweeps,held_side,port_v,current_a,prior,Some(coupon),max_splits,qualified)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_square_lead_coupon::{fit_lead_coupon,LeadCoupon,LeadCouponKind};

    fn rect(r0:f64,r1:f64,k0:f64,k1:f64)->LeadRectangle {
        LeadRectangle{series_ohm:[r0,r1],lead_cubic:[k0,k1]}
    }
    fn sw(side:f64,v:&[f64],i:&[f64],bands:&[Option<[f64;2]>])->DerivativeSweep {
        DerivativeSweep{side,port_v:v.to_vec(),current_a:i.to_vec(),slope_bounds:bands.to_vec()}
    }
    fn same(v:&[f64],i:&[f64],b:&[Option<[f64;2]>])->[DerivativeSweep;3] {
        [1.,2.,4.].map(|side|sw(side,v,i,b))
    }
    fn short(id:&str,i:f64,v:f64)->LeadCoupon {
        LeadCoupon{id:id.into(),kind:LeadCouponKind::MetalShort,current_a:[i,i],voltage_v:[v,v],qualified:true}
    }
    fn screen(s:&[DerivativeSweep;3],v:[f64;2],i:[f64;2],p:LeadRectangle,b:usize)->OuterScreen {
        screen_two_ports_outer(s,3.,v,i,p,b,true).unwrap()
    }
    fn keeps(s:&OuterScreen,r:f64,k:f64)->bool {
        s.survivors.iter().any(|a|a.series_ohm[0]<=r&&r<=a.series_ohm[1]
                 &&a.lead_cubic[0]<=k&&k<=a.lead_cubic[1])
    }
    fn port(x:f64,i:f64,r:f64,k:f64)->f64 { x+r*i+k*i*i*i }

    #[test]
    fn joint_change_refutes_entire_nonzero_area_prior_missed_by_both_marginals(){
        let s=same(&[0.,1.],&[0.,1.],&[Some([0.875,1.125])]);
        let p=rect(0.,1./64.,0.,1./128.);
        let v=[31./64.,33./64.];let i=[33./64.,31./64.];
        for h in 0..2 {
            let single=screen(&s,[v[h];2],[i[h];2],p,0);
            assert_eq!(single.status,OuterStatus::Hold);
            assert_eq!(single.unsupported_leaves,0);
        }
        let two=screen(&s,v,i,p,0);
        assert_eq!(two.status,OuterStatus::Excluded);
        assert_eq!((two.marginal_pruned,two.joint_difference_pruned,two.splits),(0,1,0));
        assert!(two.survivors.is_empty());
        assert_eq!(two,screen(&s,[v[1],v[0]],[i[1],i[0]],p,0));
    }

    #[test]
    fn known_endpoint_equality_survives_and_wrong_current_strictly_separates(){
        let s=same(&[0.,1.],&[0.,1.],&[Some([1.,1.])]);let p=rect(0.,0.,0.,0.);
        let z=screen(&s,[0.,1.],[0.,1.],p,7);
        assert_eq!(z.status,OuterStatus::Hold);assert_eq!(z.splits,0);
        assert_eq!(z.survivors,vec![p]);assert_eq!(z.unsupported_leaves,0);
        let z=screen(&s,[0.,1.],[0.,f64::from_bits(1.0f64.to_bits()-1)],p,0);
        assert_eq!(z.status,OuterStatus::Excluded);assert_eq!(z.marginal_pruned,1);
    }

    #[test]
    fn missing_edge_keeps_two_exact_opposite_knots_and_does_not_join_components(){
        let s=same(&[0.,0.25,0.75,1.],&[0.,0.25,0.75,1.],
                   &[Some([1.,1.]),None,Some([1.,1.])]);
        let p=rect(0.,0.,0.,0.);
        // Individually the two correct knots are asserted, not open gap support.
        for x in [0.25,0.75] {
            assert_eq!(screen(&s,[x;2],[x;2],p,0).unsupported_leaves,0);
        }
        let z=screen(&s,[0.25,0.75],[0.25,0.75],p,0);
        assert_eq!((z.status,z.unsupported_leaves),(OuterStatus::Hold,1));
        let w=screen(&s,[0.25,0.75],[0.75,0.25],p,0);
        assert_eq!((w.status,w.unsupported_leaves),(OuterStatus::Hold,1));
        assert_eq!(w.survivors,vec![p]);
    }

    #[test]
    fn unsupported_out_of_range_and_possible_change_in_knot_order_never_refute(){
        let s=same(&[0.,1.],&[0.,1.],&[Some([1.,1.])]);let p=rect(0.,1.,0.,1.);
        let q=screen(&s,[0.125,0.5],[0.75,0.25],p,0);
        assert_eq!((q.status,q.unsupported_leaves),(OuterStatus::Hold,1));
        let w=screen(&s,[-1.,0.5],[0.75,0.25],rect(0.,0.,0.,0.),0);
        assert_eq!((w.status,w.unsupported_leaves),(OuterStatus::Hold,1));
    }

    #[test]
    fn polygon_correlation_matters_even_when_coordinate_bounds_are_unchanged(){
        // r+k=1. The square contains folds forbidden by the coupon. Every
        // point on the true diagonal gives endpoint x=1, not x in [0,2].
        let p=rect(0.,1.,0.,1.);let c=fit_lead_coupon([0.,1.],[0.,1.],&[short("short",1.,1.)],true).unwrap();
        let s=same(&[0.,2.],&[0.,1.],&[Some([1.,1.])]);
        let v=[0.25,0.75]; let i=[0.;2];
        assert_eq!(screen(&s,v,i,p,0).status,OuterStatus::Hold);
        let z=screen_two_ports_with_coupon(&s,3.,v,i,p,&c,0,true).unwrap();
        assert_eq!((z.status,z.marginal_pruned),(OuterStatus::Excluded,1));
        let z=screen_two_ports_with_coupon(&s,3.,v,i,rect(0.,0.,0.,0.),&c,0,true).unwrap();
        assert_eq!(z.status,OuterStatus::Hold);assert_eq!(z.reason,"coupon_and_prior_disjoint_not_held_trajectory_evidence");
    }

    #[test]
    fn unique_nondyadic_coupon_point_and_planted_two_read_trajectory_are_never_lost(){
        let c=fit_lead_coupon([0.,1.],[0.,1.],&[short("at-one",1.,1.),short("at-half",0.5,0.25)],true).unwrap();
        let s=same(&[-2.,2.],&[-1.,1.],&[Some([1.,1.])]);
        let z=screen_two_ports_with_coupon(&s,3.,[11./32.,0.75],[0.25,0.5],rect(0.,1.,0.,1.),&c,12,true).unwrap();
        assert_eq!((z.status,z.unsupported_leaves,z.splits),(OuterStatus::Hold,0,0));
        let b=z.survivors[0];
        for ([l,h],num) in [(b.series_ohm,1),(b.lead_cubic,2)] {
            let exact=n(num).div(&n(3));
            assert!(r(l)<exact && exact<r(h));assert_eq!(l.to_bits()+1,h.to_bits());
        }
    }

    #[test]
    fn unqualified_or_contradictory_coupons_are_not_attributed_to_held_cells(){
        let p=rect(0.,1.,0.,1.);let s=same(&[0.,1.],&[0.,1.],&[Some([1.,1.])]);
        for (c,reason) in [
            (fit_lead_coupon([0.,1.],[0.,1.],&[],false).unwrap(),"unqualified_coupon"),
            (fit_lead_coupon([0.,1.],[0.,1.],&[short("wrong",1.,3.)],true).unwrap(),"incompatible_coupon_not_held_trajectory_evidence")
        ]{
            let z=screen_two_ports_with_coupon(&s,3.,[0.25,0.75],[0.75,0.25],p,&c,3,true).unwrap();
            assert_eq!((z.status,z.reason),(OuterStatus::Hold,reason));
            assert_eq!(z.survivors,vec![p]);assert_eq!(z.marginal_pruned+z.joint_difference_pruned,0);
        }
        let z=screen_two_ports_outer(&s,3.,[0.25,0.75],[0.75,0.25],p,12,false).unwrap();
        assert_eq!(z.status,OuterStatus::Hold);assert_eq!(z.survivors,vec![p]);
    }

    #[test]
    fn planted_signed_piecewise_source_paths_survive_multiple_known_knots_and_splits(){
        // Piecewise linear in registered voltage, quadratic in side with
        // negative geometry weight on one donor. Unequal independent source
        // slopes, positive/negative reads, descending acquisition on one side.
        fn value(l:f64,x:f64)->f64{
            (l*l/32.-0.25) + if x<=0.{(0.5+l/8.)*x}else{(1.25-l/16.)*x}
        }
        for (rr,kk) in [(0.,0.),(1./16.,1./32.),(1./8.,0.),(0.,1./16.)]{
            let p=rect(0.,1./8.,0.,1./16.);
            let s=[1.,2.,4.].map(|l|{
                let mut x=vec![-1.,0.,1.];let mut bands=vec![Some([0.5+l/8.;2]),Some([1.25-l/16.;2])];
                if l==2.{x.reverse();bands.reverse();}
                let i:Vec<_>=x.iter().map(|&x|value(l,x)).collect();
                let v:Vec<_>=x.iter().zip(&i).map(|(&x,&i)|port(x,i,rr,kk)).collect();
                sw(l,&v,&i,&bands)
            });
            for a in [-0.5,-0.25,0.] {for b in [0.,0.25,0.5] {
                let i=[value(3.,a),value(3.,b)];
                let q=screen(&s,[port(a,i[0],rr,kk),port(b,i[1],rr,kk)],i,p,5);
                assert_eq!(q.status,OuterStatus::Hold);assert!(keeps(&q,rr,kk));
            }}
        }
    }

    #[test]
    fn singleton_support_and_invalid_input_are_distinct(){
        let p=rect(0.,0.,0.,0.);let s=same(&[0.5],&[-0.25],&[]);
        assert_eq!(screen(&s,[0.5;2],[-0.25;2],p,0).unsupported_leaves,0);
        assert_eq!(screen(&s,[0.5,0.75],[-0.25;2],p,0).unsupported_leaves,1);
        assert!(screen_two_ports_outer(&s,3.,[0.;2],[0.;2],rect(-1.,0.,0.,0.),0,true).is_err());
        assert!(screen_two_ports_outer(&s,3.,[0.;2],[f64::NAN,0.],p,0,true).is_err());
        assert!(screen_two_ports_outer(&s,3.,[0.;2],[0.;2],p,4097,true).is_err());
        let mut bad=s;bad[1].slope_bounds.push(None);
        assert!(screen_two_ports_outer(&bad,3.,[0.;2],[0.;2],p,0,true).is_err());
    }
}
