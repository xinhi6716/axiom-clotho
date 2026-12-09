//! Exact continuous common-lead feasibility for two exact terminal reads.
//!
//! The shared parameters (r,k) range over an independently calibrated, bounded
//! polygon. At a specified terminal (V,I) the registered voltage V-rI-kI^3
//! is affine in those parameters, including for acquired source knots. This
//! solver first intersects the source secants, then proves the source order,
//! support cells, and (when needed) query order over the entire remaining
//! polygon. It does not select a cell using a nominal lead. Unsupported or
//! changing topology is HOLD, not exclusion. A query may touch an edge endpoint.
//!
//! Within a stable cell every lower directional support is a maximum of
//! affine forms and every upper support a minimum. The two-point attainable
//! source polygon has only the directions u, v and v-u; the signed quadratic
//! geometry transfer preserves those edge normals under Minkowski addition.
//! At a candidate lead, selecting the maximizing form for each source
//! furnishes a necessary *affine half-plane for the entire lead polygon*.
//! Each violated cut permanently removes that candidate and can never be
//! selected as a violation again. There are finitely many affine sums, so
//! this is exact separation, not subdivision, sampling or a tolerance test.
//! A nonempty answer includes an independently reconstructed common source
//! witness at the exact rational lead (not its binary display brackets).
//!
//! Only exact paired currents are supported: variable currents would make
//! V-rI-kI^3 nonlinear in the unknowns. Nothing here establishes that two
//! physical structures share a cell law or that an unseen batch transfers.
use crate::iv_forest_rational::Rat;
use crate::iv_square_joint_exact_pair::{certify_square_joint_exact_pair_at, PairReport, PairStatus};
use crate::iv_square_lead_coupon::{clip_closed, LeadCouponFit, LeadCouponStatus};
use crate::iv_square_port_derivative::DerivativeSweep;
use std::cmp::Ordering;

type Point = [Rat; 2];
type Poly = Vec<Point>;
fn n(x: i64) -> Rat { Rat::from_i64(x) }
fn r(x: f64) -> Rat { Rat::from_f64(x) }
fn neg(x: &Rat) -> Rat { n(0).sub(x) }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StableLeadStatus {
    Compatible,
    PairIncompatible,
    SourceIncompatible,
    FixtureIncompatible,
    Hold,
}
#[derive(Clone, Debug)]
pub struct StableLeadReport {
    pub status: StableLeadStatus,
    pub reason: &'static str,
    /// Directed binary64 brackets for one common (r,k), not a rectangle of
    /// admissible parameters. Use lead_witness_cf to exactly reproduce it.
    pub lead_witness: Option<[[Option<f64>; 2]; 2]>,
    /// Constructive, fixed-at-the-exact-lead source decomposition.
    pub pair: Option<PairReport>,
    /// Strictly violated pair half-planes removed after source calibration.
    pub separating_cuts: usize,
    point: Option<Point>,
}
impl StableLeadReport {
    fn empty(status: StableLeadStatus, reason: &'static str, separating_cuts: usize) -> Self {
        Self { status, reason, lead_witness: None, pair: None, separating_cuts, point: None }
    }
    /// (sign, base-two integer terms of the regular continued fraction of
    /// the absolute value), the same representation as PairReport's currents.
    pub fn lead_witness_cf(&self, axis: usize) -> Option<(bool, Vec<String>)> {
        let q = self.point.as_ref()?.get(axis)?;
        let sign = q.sign() == Ordering::Less;
        let mut x = if sign { neg(q) } else { q.clone() };
        let mut terms = Vec::new();
        loop {
            let mut powers = Vec::new();
            let mut power = n(1);
            while power <= x { powers.push(power.clone()); power = power.add(&power); }
            let mut a = String::new();
            for power in powers.iter().rev() {
                if power <= &x { a.push('1'); x = x.sub(power); } else { a.push('0'); }
            }
            if a.is_empty() { a.push('0'); }
            terms.push(a);
            if x.sign() == Ordering::Equal { break; }
            x = n(1).div(&x);
        }
        Some((sign, terms))
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct Aff { c: Rat, a: Rat, b: Rat }
impl Aff {
    fn constant(q: Rat) -> Self { Self { c: q, a: n(0), b: n(0) } }
    fn registered(v: f64, y: &Rat) -> Self {
        Self { c: r(v), a: neg(y), b: neg(&y.mul(y).mul(y)) }
    }
    fn add(&self, x: &Self) -> Self { Self { c:self.c.add(&x.c), a:self.a.add(&x.a), b:self.b.add(&x.b) } }
    fn sub(&self, x: &Self) -> Self { Self { c:self.c.sub(&x.c), a:self.a.sub(&x.a), b:self.b.sub(&x.b) } }
    fn scale(&self, x:&Rat) -> Self { Self { c:self.c.mul(x), a:self.a.mul(x), b:self.b.mul(x) } }
    fn at(&self, q:&Point) -> Rat { self.c.add(&self.a.mul(&q[0])).add(&self.b.mul(&q[1])) }
    fn le_zero(&self, p:&[Point]) -> bool { p.iter().all(|v|self.at(v).sign()!=Ordering::Greater) }
    fn gt_zero(&self, p:&[Point]) -> bool { p.iter().all(|v|self.at(v).sign()==Ordering::Greater) }
    fn clip_le_zero(&self, p:&[Point]) -> Poly { clip_closed(p,&self.a,&self.b,&neg(&self.c)) }
}

#[derive(Clone)]
struct Trace { x: Vec<Aff>, y: Vec<Rat>, slopes: Vec<Option<[Rat;2]>> }
impl Trace {
    fn from(s:&DerivativeSweep) -> Self {
        let y:Vec<_> = s.current_a.iter().copied().map(r).collect();
        let x=s.port_v.iter().zip(&y).map(|(&v,i)|Aff::registered(v,i)).collect();
        let slopes=s.slope_bounds.iter().map(|g|g.map(|b|b.map(r))).collect();
        Self { x,y,slopes }
    }
    fn orient(&mut self,p:&[Point])->bool {
        if self.x.windows(2).all(|e|e[1].sub(&e[0]).gt_zero(p)) { return true; }
        if self.x.windows(2).all(|e|e[0].sub(&e[1]).gt_zero(p)) {
            self.x.reverse(); self.y.reverse(); self.slopes.reverse(); return true;
        }
        false
    }
}
// For a known increasing local edge, slope[0]*dx <= dy <= slope[1]*dx.
fn secant(mut p:Poly, dx:&Aff, dy:&Rat, g:&[Rat;2])->Poly {
    let d=Aff::constant(dy.clone());
    p=dx.scale(&g[0]).sub(&d).clip_le_zero(&p);
    d.sub(&dx.scale(&g[1])).clip_le_zero(&p)
}

#[derive(Clone)]
struct Band { lo:Vec<Aff>, hi:Vec<Aff> }
impl Band {
    fn single(z:Aff)->Self { Self { lo:vec![z.clone()], hi:vec![z] } }
    fn minus(&self,b:&Self)->Self {
        Self { lo: products(&self.lo,&b.hi,Aff::sub), hi:products(&self.hi,&b.lo,Aff::sub) }
    }
    fn plus(&self,b:&Self)->Self {
        Self { lo:products(&self.lo,&b.lo,Aff::add), hi:products(&self.hi,&b.hi,Aff::add) }
    }
    fn meet(&self,b:&Self)->Self {
        let merge=|a:&[Aff],b:&[Aff]|{ let mut out=a.to_vec();
            for f in b { if !out.contains(f) {out.push(f.clone());} } out };
        Self {lo:merge(&self.lo,&b.lo),hi:merge(&self.hi,&b.hi)}
    }
}
fn products(a:&[Aff],b:&[Aff],op:fn(&Aff,&Aff)->Aff)->Vec<Aff>{
    let mut out=Vec::new();
    for x in a {for y in b { let z=op(x,y); if !out.contains(&z){out.push(z);} }}
    out
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum Place { Knot(usize), Edge(usize) }
impl Place {
    fn low(self)->usize { match self {Self::Knot(j)|Self::Edge(j)=>j} }
    fn high(self)->usize { match self {Self::Knot(j)=>j,Self::Edge(j)=>j+1} }
}
fn locate(t:&Trace,x:&Aff,p:&[Point])->Option<Place>{
    // Equality on a lower-dimensional calibrated segment/point counts, even
    // if the affine formulas are not identical on the full parameter plane.
    for (j,z) in t.x.iter().enumerate() {
        let d=x.sub(z);
        if p.iter().all(|a|d.at(a).sign()==Ordering::Equal) {return Some(Place::Knot(j));}
    }
    for (j,e) in t.x.windows(2).enumerate() {
        if t.slopes[j].is_some() && e[0].sub(x).le_zero(p) && x.sub(&e[1]).le_zero(p) {
            return Some(Place::Edge(j));
        }
    }
    None
}
fn at(t:&Trace,x:&Aff,s:Place)->Band {
    let j=match s {Place::Knot(j)=>return Band::single(Aff::constant(t.y[j].clone())),Place::Edge(j)=>j};
    let g=t.slopes[j].as_ref().expect("located qualified cell");
    let l=Aff::constant(t.y[j].clone());let h=Aff::constant(t.y[j+1].clone());
    let dx=x.sub(&t.x[j]); let dr=t.x[j+1].sub(x);
    Band{lo:vec![l.add(&dx.scale(&g[0])),h.sub(&dr.scale(&g[1]))],
         hi:vec![l.add(&dx.scale(&g[1])),h.sub(&dr.scale(&g[0]))]}
}
fn supports(t:&Trace,x:&[Aff;2],p:&[Point])->Result<[Band;3],&'static str>{
    let q0=locate(t,&x[0],p).ok_or("first_held_support_cell_not_stable_or_qualified")?;
    let q1=locate(t,&x[1],p).ok_or("second_held_support_cell_not_stable_or_qualified")?;
    let l=q0.low().min(q1.low()); let h=q0.high().max(q1.high());
    if t.slopes[l..h].iter().any(Option::is_none) { return Err("registered_pair_crosses_denied_source_edge"); }
    let u=at(t,&x[0],q0);let v=at(t,&x[1],q1);
    if let (Place::Edge(j),Place::Edge(k))=(q0,q1) {
        if j==k {
            let g=t.slopes[j].as_ref().unwrap();
            let dx=x[1].sub(&x[0]);
            let (m,b)=if x[0].sub(&x[1]).le_zero(p) {(&g[0],&g[1])}
                else if dx.le_zero(p) {(&g[1],&g[0])}
                else {return Err("held_local_voltage_order_not_stable_across_lead_region");};
            let d=Band{lo:vec![dx.scale(m)],hi:vec![dx.scale(b)]};
            // The raw hexagon is nonempty because a source curve through
            // these endpoints exists for every point of the calibrated set.
            let uu=u.meet(&v.minus(&d));let vv=v.meet(&u.plus(&d));let dd=d.meet(&v.minus(&u));
            return Ok([uu,vv,dd]);
        }
    }
    // In different cells a measured knot separates the free pieces; if one
    // coordinate is a measured knot its current is already fixed.
    let d=v.minus(&u); Ok([u,v,d])
}

// Max of all source-affine triplets minus the observed directional bound.
// Evaluate by three independent maximizations, without materializing the
// Cartesian product. A positive result cuts away invalid leads without discarding any compatible lead, not just
// testing only points with the same active forms.
struct Direction { lists:[Vec<Aff>;3], bound:Rat }
impl Direction {
    fn violation(&self,p:&Point)->Option<Aff> {
        let mut line=Aff::constant(neg(&self.bound));
        for terms in &self.lists {
            let mut chosen=&terms[0];let mut val=chosen.at(p);
            for f in &terms[1..] {let v=f.at(p); if v>val {chosen=f;val=v;} }
            line=line.add(chosen);
        }
        (line.at(p).sign()==Ordering::Greater).then_some(line)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn certify_square_joint_stable_lead(
    sweeps:&[DerivativeSweep;3],held_side:f64,port_v:[f64;2],current_a:[f64;2],
    fixture:&LeadCouponFit,qualified_current_a:[f64;2],assumptions_qualified:bool,
)->Result<StableLeadReport,String>{
    use StableLeadStatus::*;
    let no=|status,reason|Ok(StableLeadReport::empty(status,reason,0));
    // Reuse the exact packet validator before any optional-data early return.
    certify_square_joint_exact_pair_at(sweeps,held_side,port_v,current_a,&n(0),&n(0),qualified_current_a,false)?;
    if !assumptions_qualified || fixture.status==LeadCouponStatus::Unqualified {
        return no(Hold,"source_or_fixture_assumptions_unqualified");
    }
    if fixture.status==LeadCouponStatus::Incompatible {return no(FixtureIncompatible,"declared_fixture_controls_conflict");}
    let range=qualified_current_a.map(r);
    let obs=current_a.map(r);
    let inside=|i:&Rat|&range[0]<=i && i<=&range[1];
    let mut t:[Trace;3]=std::array::from_fn(|i|Trace::from(&sweeps[i]));
    if obs.iter().any(|i|!inside(i)) || t.iter().any(|s|s.y.iter().any(|i|!inside(i))) {
        return no(Hold,"read_outside_signed_current_aperture");
    }
    let mut poly=fixture.exact_vertices().to_vec();
    if poly.is_empty() {return Err("feasible fixture lacks vertices".into());}
    // Infer necessary signed secants only where a nonzero acquired difference
    // and a one-sign slope band force the local order. Thus the exact r+k=1
    // line can emerge even when a prior corner registers coincident knots.
    for s in &t {
        for (j,g) in s.slopes.iter().enumerate() {
            let Some(g)=g else {continue};
            let dy=s.y[j+1].sub(&s.y[j]);
            if dy.sign()==Ordering::Equal {continue;}
            if g[0].sign()==Ordering::Equal && g[1].sign()==Ordering::Equal {
                return no(SourceIncompatible,"nonzero_acquired_difference_on_zero_slope_edge");
            }
            let increasing_y=dy.sign()==Ordering::Greater;
            let increasing=if g[0].sign()!=Ordering::Less {increasing_y}
                else if g[1].sign()!=Ordering::Greater {!increasing_y} else {continue;};
            let dx=s.x[j+1].sub(&s.x[j]);
            poly=if increasing {secant(poly,&dx,&dy,g)} else {secant(poly,&dx.scale(&n(-1)),&neg(&dy),g)};
            if poly.is_empty() {return no(SourceIncompatible,"no_common_lead_for_acquired_secants");}
        }
    }
    // Process any already-stable source. Its constraints can stabilize a
    // different source that could not be oriented on the original polygon.
    let mut done=[false;3];
    while done.iter().any(|v|!*v) {
        let mut advanced=false;
        for j in 0..3 {
            if done[j] || !t[j].orient(&poly) {continue;}
            let s=&t[j];
            for (e,g) in s.slopes.iter().enumerate() {
                if let Some(g)=g {
                    poly=secant(poly,&s.x[e+1].sub(&s.x[e]),&s.y[e+1].sub(&s.y[e]),g);
                    if poly.is_empty(){return no(SourceIncompatible,"no_common_lead_for_acquired_secants");}
                }
            }
            done[j]=true;advanced=true;
        }
        if !advanced {return no(Hold,"source_order_not_strict_and_stable_across_lead_region");}
    }
    // Check full possible excursions over the *whole* source domain. Do not
    // use the signed aperture as a new constraint on otherwise allowed paths.
    for s in &t {for (j,g) in s.slopes.iter().enumerate() {
        let Some([m,b])=g else {continue;};
        if m.sign()!=Ordering::Less || b.sign()!=Ordering::Greater {continue;}
        let dx=s.x[j+1].sub(&s.x[j]); let dy=Aff::constant(s.y[j+1].sub(&s.y[j]));
        let start=Aff::constant(s.y[j].clone());let width=b.sub(m);
        let min=start.add(&dx.scale(b).sub(&dy).scale(&m.div(&width)));
        let max=start.add(&dy.sub(&dx.scale(m)).scale(&b.div(&width)));
        if !Aff::constant(range[0].clone()).sub(&min).le_zero(&poly) ||
           !max.sub(&Aff::constant(range[1].clone())).le_zero(&poly) {
            return no(Hold,"source_excursion_not_qualified_across_lead_region");
        }
    }}
    let x=std::array::from_fn(|j|Aff::registered(port_v[j],&obs[j]));
    let mut bands=Vec::with_capacity(3);
    for s in &t {match supports(s,&x,&poly) {Ok(z)=>bands.push(z),Err(reason)=>return no(Hold,reason)}}
    let sides:[Rat;3]=std::array::from_fn(|j|r(sweeps[j].side));
    let h=r(held_side);
    let weights:[Rat;3]=std::array::from_fn(|j|{
        let a=&sides[(j+1)%3];let b=&sides[(j+2)%3];
        h.sub(a).mul(&h.sub(b)).div(&sides[j].sub(a).mul(&sides[j].sub(b)))
    });
    let target=[obs[0].clone(),obs[1].clone(),obs[1].sub(&obs[0])];
    let mut dirs=Vec::with_capacity(6);
    for d in 0..3 {for sign in [1,-1] {
        // sign=+1: lower support <= target. sign=-1: -upper <= -target.
        let lists=std::array::from_fn(|j|{
            let w=weights[j].mul(&n(sign));
            let a=if w.sign()==Ordering::Greater { &bands[j][d].lo } else { &bands[j][d].hi };
            a.iter().map(|v|v.scale(&w)).collect::<Vec<_>>()
        });
        dirs.push(Direction{lists,bound:target[d].mul(&n(sign))});
    }}
    let max_cuts:usize=dirs.iter().map(|d|d.lists.iter().map(Vec::len).product::<usize>()).sum();
    let mut cuts=0;
    loop {
        let p=poly[0].clone();
        if let Some(line)=dirs.iter().find_map(|d|d.violation(&p)) {
            if cuts>=max_cuts {return Err("internal finite affine separation bound exceeded".into());}
            cuts+=1;poly=line.clip_le_zero(&poly);
            if poly.is_empty() {return Ok(StableLeadReport::empty(PairIncompatible,"no_common_continuous_lead_and_source_pair",cuts));}
            continue;
        }
        let pair=certify_square_joint_exact_pair_at(sweeps,held_side,port_v,current_a,&p[0],&p[1],qualified_current_a,true)?;
        if pair.status!=PairStatus::Compatible {return Err("internal affine solution failed exact source-witness replay".into());}
        return Ok(StableLeadReport{status:Compatible,reason:"attained_exact_rational_common_lead_and_source_pair",
            lead_witness:Some([p[0].bracket(),p[1].bracket()]),pair:Some(pair),separating_cuts:cuts,point:Some(p)});
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_square_joint_exact_pair::certify_square_joint_exact_pair;
    use crate::iv_square_lead_coupon::{fit_lead_coupon, LeadCoupon, LeadCouponKind};
    use StableLeadStatus::*;
    const Z:[f64;2]=[0.,0.];
    const RANGE:[f64;2]=[-16.,16.];
    fn fit(r:[f64;2],k:[f64;2])->LeadCouponFit {fit_lead_coupon(r,k,&[],true).unwrap()}
    fn good_sources()->[DerivativeSweep;3] {
        std::array::from_fn(|j|DerivativeSweep{side:1.+j as f64,port_v:vec![-2.,2.],
            current_a:vec![-1.,1.],slope_bounds:vec![Some([1.,1.])]})
    }
    fn ramp(active:usize,a:f64,k:f64)->[DerivativeSweep;3] {
        std::array::from_fn(|j|{
            let u=if j==active {1.0}else{0.0};
            DerivativeSweep{side:(j+1) as f64,port_v:vec![0.,1.+a*u+k*u],
                current_a:vec![0.,u],slope_bounds:vec![Some([0.,2.*u])]}
        })
    }
    fn ask(s:&[DerivativeSweep;3],v:[f64;2],y:[f64;2],f:&LeadCouponFit)->StableLeadReport{
        certify_square_joint_stable_lead(s,4.,v,y,f,RANGE,true).unwrap()
    }
    #[test]
    fn unique_interior_nondyadic_lead_is_recovered_without_sampling() {
        let s=good_sources();
        let f=fit([0.,2.],[0.,2.]);
        let q=ask(&s,[11./32.,3./4.],[1./4.,1./2.],&f);
        assert_eq!(q.status,Compatible);
        assert!(q.separating_cuts>0);
        assert_eq!(q.lead_witness_cf(0),Some((false,vec!["0".into(),"11".into()])));
        assert_eq!(q.lead_witness_cf(1),Some((false,vec!["0".into(),"1".into(),"10".into()])));
        assert_eq!(q.lead_witness_cf(2),None);
        let d=q.lead_witness.unwrap();
        assert!(d.iter().all(|v|v[0].unwrap().to_bits()+1==v[1].unwrap().to_bits()));
        assert_eq!(q.pair.unwrap().source_witness_cf(2,0),Some((false,vec!["0".into(),"100".into()])));
        assert_ne!(certify_square_joint_exact_pair(&s,4.,[11./32.,3./4.],[1./4.,1./2.],
             1./3.,2./3.,RANGE,true).unwrap().status,PairStatus::Compatible);
        let mut reversed=s;
        for row in &mut reversed {row.port_v.reverse();row.current_a.reverse();row.slope_bounds.reverse();}
        let qr=ask(&reversed,[3./4.,11./32.],[1./2.,1./4.],&f);
        assert_eq!(qr.status,Compatible);assert_eq!(qr.lead_witness,q.lead_witness);
    }
    #[test]
    fn individually_valid_continuous_fixtures_can_disagree() {
        let s=good_sources();let f=fit([0.,2.],[0.,2.]);
        // At y=1/4 and y=1/2 these are terminal readings for r=1/4 and
        // r=3/4, respectively, each with k=1-r.
        let v=[83./256.,29./32.];let y=[0.25,0.5];
        assert_eq!(ask(&s,[v[0];2],[y[0];2],&f).status,Compatible);
        assert_eq!(ask(&s,[v[1];2],[y[1];2],&f).status,Compatible);
        let no=ask(&s,v,y,&f);
        assert_eq!(no.status,PairIncompatible);assert!(no.pair.is_none());assert!(no.lead_witness.is_none());
        assert!(no.separating_cuts>0);
    }
    #[test]
    fn negative_weights_ties_and_nonzero_slope_slack_obey_fixed_solver() {
        for active in [0,1,2] {for (a,k) in [(0.,0.),(0.5,0.125)] {
            let s=ramp(active,a,k);let f=fit([a;2],[k;2]);
            for (u,v) in [(0.375,0.625),(0.5,0.5),(1.,0.),(0.625,0.375)] {
                for m in -4..=4 {for t in -4..=4 {
                    let y=[m as f64/4.,t as f64/4.];
                    let port=std::array::from_fn(|j|[u,v][j]+a*y[j]+k*y[j]*y[j]*y[j]);
                    let fixed=certify_square_joint_exact_pair(&s,4.,port,y,a,k,RANGE,true).unwrap();
                    let q=ask(&s,port,y,&f);
                    assert_eq!(q.status,match fixed.status{
                        PairStatus::Compatible=>Compatible, PairStatus::MarginalPassJointFail|PairStatus::PointIncompatible=>PairIncompatible,
                        PairStatus::SourceIncompatible=>SourceIncompatible,PairStatus::Hold=>Hold,
                    },"active={active}, a={a}, uv={u},{v}, y={y:?}");
                }}
            }
        }}
    }
    #[test]
    fn raw_secant_failure_is_not_delayed_failure_and_unqualified_remains_unknown() {
        let s=good_sources();let f=fit([0.,0.25],[0.,0.25]);
        assert_eq!(ask(&s,[0.;2],[0.;2],&f).status,SourceIncompatible);
        let c=LeadCoupon{id:"short".into(),kind:LeadCouponKind::MetalShort,current_a:[1.;2],
            voltage_v:[8.;2],qualified:true};
        let bad=fit_lead_coupon([0.,1.],[0.,1.],&[c],true).unwrap();
        assert_eq!(ask(&s,[0.;2],[0.;2],&bad).status,FixtureIncompatible);
        let none=fit_lead_coupon(Z,Z,&[],false).unwrap();
        assert_eq!(ask(&s,[0.;2],[0.;2],&none).status,Hold);
        assert!(certify_square_joint_stable_lead(&s,4.,[f64::NAN,0.],[0.;2],&none,RANGE,false).is_err());
    }
    #[test]
    fn a_denied_middle_edge_and_lead_dependent_topology_are_not_exclusions() {
        let mut s=ramp(0,0.,0.);
        s[0].port_v=vec![0.,0.25,0.75,1.];s[0].current_a=s[0].port_v.clone();
        s[0].slope_bounds=vec![Some([1.,1.]),None,Some([1.,1.])];
        let f=fit(Z,Z);
        assert_eq!(ask(&s,[0.125,0.875],[0.125,0.875],&f).status,Hold);
        assert_eq!(ask(&s,[0.125,0.25],[0.125,0.25],&f).status,Compatible);
        let s=ramp(0,0.,0.);let f=fit([0.,0.5],Z);
        let q=ask(&s,[0.375,0.625],[0.,0.75],&f);
        assert_eq!(q.status,Hold);assert_eq!(q.reason,"held_local_voltage_order_not_stable_across_lead_region");
        let f=fit([0.,1.],Z);
        assert_eq!(ask(&s,[-0.25,0.75],[0.,0.5],&f).status,Hold);
    }
    #[test]
    fn extremal_aperture_gaps_and_singletons_are_not_artificial_extra_information() {
        let mut s=ramp(0,0.,0.);
        for row in &mut s {row.current_a=vec![0.,0.];row.slope_bounds=vec![Some([-2.,2.])];}
        let f=fit(Z,Z);
        let q=certify_square_joint_stable_lead(&s,4.,[0.25,0.75],[0.,0.],&f,[-0.125,0.125],true).unwrap();
        assert_eq!(q.status,Hold);assert_eq!(q.reason,"source_excursion_not_qualified_across_lead_region");
        for row in &mut s {row.port_v=vec![0.5];row.current_a=vec![1.];row.slope_bounds.clear();}
        assert_eq!(ask(&s,[0.5;2],[1.;2],&f).status,Compatible);
        assert_eq!(ask(&s,[0.25,0.5],[1.;2],&f).status,Hold);
    }
    #[test]
    fn independent_cells_reconnect_only_at_acquired_knot() {
        let mut s=ramp(0,0.,0.);
        s[0].port_v=vec![0.,0.5,1.];s[0].current_a=s[0].port_v.clone();
        s[0].slope_bounds=vec![Some([0.,2.]);2];
        let q=ask(&s,[0.25,0.75],[0.,1.],&fit(Z,Z));
        assert_eq!(q.status,Compatible);assert_eq!(q.pair.unwrap().status,PairStatus::Compatible);
        s[0].slope_bounds[0]=Some([0.,0.]);
        assert_eq!(ask(&s,[0.25,0.75],[0.,1.],&fit(Z,Z)).status,SourceIncompatible);
    }
    #[test]
    fn exact_changing_slope_and_unconstrained_shared_lead_continuum() {
        // At dy=0, mixed slopes permit nontrivial changes (no inverse
        // monotonicity may be assumed). At this generous aperture all trials
        // are physically admissible under the stated synthetic assumptions.
        let mut s=ramp(0,0.,0.);
        for row in &mut s {row.port_v=vec![-2.,2.];row.current_a=vec![0.,0.];row.slope_bounds=vec![Some([-1.,1.])];}
        let f=fit([0.,0.125],[0.,0.125]);
        let q=ask(&s,[-0.5,0.5],[-0.25,0.25],&f);
        assert_eq!(q.status,Compatible);assert!(q.pair.unwrap().source_witness_a.is_some());
        // One raw registered segment collapses inside the prior for a
        // mixed-sign slope edge: neither orientation is globally certified.
        s[0].current_a=vec![0.,1.];s[0].port_v=vec![0.,0.0625];
        let q=ask(&s,[0.;2],[0.;2],&f);assert_eq!(q.status,Hold);
    }
}
