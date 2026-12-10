//! Preissue a sharp current range from an **attained inequality**, not an
//! assumed tent-shaped trace. A continuous, absolutely continuous branch has
//! two registered endpoint currents and bounded derivative. An earlier
//! point, known only to lie in a registered interval P, attained at least z
//! (at most z for a minimum). The future query has its own registered
//! coordinate interval; no future current enters issuance.
//!
//! Reflect a minimum and write the derivative bounds as -K and H. The
//! endpoint cones give a floor B(x) and roof T(x). A qualifying earlier
//! position must lie in the interval J = P intersect {s:T(s)>=z}. Given
//! Y(x)=y, the maximum permitted at s<=x is min(T(s), y+K(x-s)); at s>=x
//! it is min(T(s), y+H(s-x)). These cones themselves form an admissible
//! upper interpolant through both endpoints and (x,y). It follows that the
//! following interval is **attained**, with independent branch realization
//! permitted for each outcome, not necessarily by one branch for all x:
//!
//!   max(B(x), z - max(K(x-inf J), H(sup J-x))) <= y <= T(x).
//!
//! The bounds vary continuously. Over an interval of x the vertical slices
//! have a connected union and its extrema occur at endpoints or affine
//! intersections. A compatible current can be replayed with a piecewise
//! linear original-coordinate branch through the two endpoints, one
//! qualifying prior point and the query. Finite decimals are interpreted as
//! their actual binary64 values; rounded displays are never used in scoring.
//!
//! These are registered, drift-free point readings at one resettable state.
//! A programmed voltage, a window average, or a peak fitted to the held
//! answer cannot supply this evidence. This model does not infer an unknown
//! lead, handle hidden drift, or transfer a slope bound between devices.

use crate::iv_forest_rational::Rat;
use crate::iv_forced_extremum_drift::{BandRelation, Edge, Extremum};
use crate::iv_square_joint_exact_triplet::cf;

type Pair = [Rat; 2];
pub type Directed = [Option<f64>; 2];
pub type Exact = (bool, Vec<String>);

fn r(x: f64) -> Rat { Rat::from_f64(x) }
fn neg(x: &Rat) -> Rat { r(0.).sub(x) }
fn ordered(b: [f64; 2]) -> bool { b[0].is_finite() && b[1].is_finite() && b[0] <= b[1] }
fn lesser(x: Rat, y: Rat) -> Rat { x.min(y) }
fn greater(x: Rat, y: Rat) -> Rat { x.max(y) }

#[derive(Clone, Copy, Debug)]
pub struct PeakQuery {
    /// Hard permitted coordinates of the attained prior observation, not
    /// necessarily its exact location; use the registered edge for no location.
    pub prior_registered_v: [f64; 2],
    /// Current reached or exceeded for Maximum, reached or undershot for Minimum.
    pub prior_threshold_a: f64,
    /// Closed registered-coordinate interval for the prospective point. Set
    /// both entries equal when the achieved query coordinate is known exactly.
    pub query_registered_v: [f64; 2],
}

#[derive(Clone, Copy, Debug)]
pub struct PeakQualifications {
    pub registered_edge_and_slopes: bool,
    pub qualifying_prior_point_already_attained: bool,
    pub same_drift_free_registered_point_law: bool,
    /// Coordinates range independently in their declared intervals, and no
    /// hidden restrictions beyond the model further prune the source family.
    pub independent_coordinates_and_full_family: bool,
}

#[derive(Clone, Debug)]
pub enum PeakForecast {
    Predicted(PeakSupport),
    Hold(&'static str),
    SourceIncompatible,
    PriorIncompatible,
}

#[derive(Clone, Debug)]
struct Line { a: Rat, b: Rat }
impl Line {
    fn through(x:&Rat, y:&Rat, a:&Rat)->Self{
        Self { a:a.clone(), b:y.sub(&a.mul(x)) }
    }
    fn at(&self,x:&Rat)->Rat{self.a.mul(x).add(&self.b)}
    fn down(&self,d:&Rat)->Self{Self{a:self.a.clone(),b:self.b.sub(d)}}
}

#[derive(Clone, Debug)]
pub struct Attained { x:Rat, y:Rat }
impl Attained {
    /// [registered voltage, original signed current], with directed enclosures.
    pub fn directed(&self)->[Directed;2]{[self.x.bracket(),self.y.bracket()]}
    pub fn exact_cf(&self)->[Exact;2]{[cf(&self.x),cf(&self.y)]}
}
#[derive(Clone, Debug)]
pub struct PeakWitness {
    /// Piecewise linear interpolation of these original signed knots realizes
    /// the entire branch; coincident threshold/query/endpoints are coalesced.
    pub knots:Vec<Attained>,
    pub prior:Attained,
    pub query:Attained,
}

#[derive(Clone, Debug)]
pub struct PeakSupport {
    sign:Rat, h:Rat, k:Rat, edge:Pair, endpoints:Pair, target:Pair,
    threshold:Rat, j:Pair, roof:[Line;2], floor:[Line;2],
    bounds:Pair, global_bounds:Pair, global_gap:Rat,
    lower_x:Rat, upper_x:Rat,
}

fn floor_at(lower:&[Line;2], prior:&[Line;2], x:&Rat)->Rat {
    greater(greater(lower[0].at(x),lower[1].at(x)),lesser(prior[0].at(x),prior[1].at(x)))
}
fn minimum_floor(lower:&[Line;2], prior:&[Line;2], range:&Pair)->(Rat,Rat) {
    // max(max(A,B),min(C,D)) is affine between intersections of these four lines.
    let all=[&lower[0],&lower[1],&prior[0],&prior[1]];
    let mut xs=range.to_vec();
    for (i,a) in all.iter().enumerate(){for b in &all[i+1..]{
        let d=a.a.sub(&b.a);
        if d!=r(0.) {
            let x=b.b.sub(&a.b).div(&d);
            if x>range[0] && x<range[1]{xs.push(x);}
        }
    }}
    xs.into_iter().map(|x|(floor_at(lower,prior,&x),x)).min().expect("two edges")
}

impl PeakSupport {
    fn physical(&self,x:&Pair)->Pair {
        if self.sign==r(1.) {x.clone()} else {[neg(&x[1]),neg(&x[0])]}
    }
    /// Lower/upper in the original current sign, including both endpoints.
    pub fn current_range(&self)->[Directed;2]{self.physical(&self.bounds).map(|v|v.bracket())}
    pub fn current_range_cf(&self)->[Exact;2]{self.physical(&self.bounds).map(|v|cf(&v))}
    /// The same threshold and location information, compressed to the best
    /// global deficit (roof minus curve) and intersected with endpoint cones.
    pub fn global_baseline(&self)->[Directed;2]{self.physical(&self.global_bounds).map(|v|v.bracket())}
    pub fn global_deficit_cf(&self)->Exact{cf(&self.global_gap)}
    pub fn score(&self, held:[f64;2])->Result<BandRelation,String>{
        if !ordered(held){return Err("finite ordered held current band required".into());}
        let b=held.map(r);let a=self.physical(&self.bounds);
        Ok(if b[0]>a[1] || b[1]<a[0]{BandRelation::Disjoint}
           else if a[0]<=b[0] && b[1]<=a[1]{BandRelation::Contained}
           else {BandRelation::Intersects})
    }
    fn raw_witness(&self, x:Rat, y:Rat)->PeakWitness {
        // One of the two extreme locations in J admits the threshold. Choose
        // the one with the greatest available query-to-prior increase.
        let left=self.k.mul(&x.sub(&self.j[0]));
        let right=self.h.mul(&self.j[1].sub(&x));
        let (s,rise)=if left>=right{(self.j[0].clone(),left)}else{(self.j[1].clone(),right)};
        let sy=lesser(lesser(self.roof[0].at(&s),self.roof[1].at(&s)),y.add(&rise));
        debug_assert!(sy >= self.threshold);
        let point=|a:&Rat,b:&Rat|Attained{x:a.clone(),y:b.mul(&self.sign)};
        let prior=point(&s,&sy);
        let query=point(&x,&y);
        let mut knots=vec![point(&self.edge[0],&self.endpoints[0]),prior.clone(),query.clone(),
                           point(&self.edge[1],&self.endpoints[1])];
        knots.sort_by(|a,b|a.x.cmp(&b.x));
        knots.dedup_by(|a,b|{if a.x==b.x{debug_assert_eq!(a.y,b.y);true}else{false}});
        PeakWitness{knots,prior,query}
    }
    pub fn endpoint_witness(&self,upper:bool)->PeakWitness{
        let hi=upper==(self.sign==r(1.));
        let x=if hi{&self.upper_x}else{&self.lower_x};
        self.raw_witness(x.clone(),self.bounds[usize::from(hi)].clone())
    }
    /// Reconstruct one admissible raw path for an exact delayed current;
    /// coordinates are chosen only after the forecast is already issued.
    pub fn witness_for_current(&self,held_a:f64)->Result<Option<PeakWitness>,String>{
        if !held_a.is_finite(){return Err("finite held current required".into());}
        let y=r(held_a).mul(&self.sign);
        if y<self.bounds[0]||y>self.bounds[1]{return Ok(None);}
        // Intersect the two endpoint Lipschitz cones with the query coordinate.
        let mut domain=self.target.clone();
        for line in &self.floor {
            let boundary=y.sub(&line.b).div(&line.a);
            if line.a>r(0.){domain[1]=lesser(domain[1].clone(),boundary);}
            else {domain[0]=greater(domain[0].clone(),boundary);}
        }
        for line in &self.roof {
            let boundary=y.sub(&line.b).div(&line.a);
            if line.a>r(0.){domain[0]=greater(domain[0].clone(),boundary);}
            else {domain[1]=lesser(domain[1].clone(),boundary);}
        }
        let d=self.threshold.sub(&y);
        let left=self.j[0].add(&d.div(&self.k));
        let right=self.j[1].sub(&d.div(&self.h));
        if domain[0]<=domain[1] {
            let x=if domain[0]<=right {Some(domain[0].clone())}
                  else if domain[1]>=left {Some(domain[1].clone())}else{None};
            if let Some(x)=x{return Ok(Some(self.raw_witness(x,y)));}
        }
        Err("attainment and exact envelope disagree".into())
    }
}

/// Accepts no held current. Static registration and external qualification
/// are inputs; neither independence nor acquisition chronology is inferred.
pub fn predict(edge:Edge, q:PeakQuery, ok:PeakQualifications)->Result<PeakForecast,String>{
    if !ordered(edge.registered_v)||edge.registered_v[0]==edge.registered_v[1]||
        !edge.endpoint_a.iter().all(|y|y.is_finite())||!ordered(edge.derivative_a_per_v)||
        !ordered(q.prior_registered_v)||!ordered(q.query_registered_v)||!q.prior_threshold_a.is_finite(){
        return Err("require finite ordered raw coordinates/derivatives, finite thresholds and unequal edge endpoints".into());
    }
    if !(ok.registered_edge_and_slopes && ok.qualifying_prior_point_already_attained &&
        ok.same_drift_free_registered_point_law && ok.independent_coordinates_and_full_family){
        return Ok(PeakForecast::Hold("registered branch, attained inequality, drift-free point law or joint boxes not qualified"));
    }
    if [q.prior_registered_v,q.query_registered_v].iter().any(|b|b[0]<edge.registered_v[0]||b[1]>edge.registered_v[1]){
        return Ok(PeakForecast::Hold("raw coordinate range extends beyond the registered edge"));
    }
    let sign=match edge.extremum{Extremum::Maximum=>r(1.),Extremum::Minimum=>r(-1.)};
    let e=edge.registered_v.map(r);
    let y=edge.endpoint_a.map(|v|r(v).mul(&sign));
    let der=edge.derivative_a_per_v.map(|a|r(a).mul(&sign));
    let h=greater(der[0].clone(),der[1].clone());
    let k=neg(&lesser(der[0].clone(),der[1].clone()));
    let dx=e[1].sub(&e[0]);let dy=y[1].sub(&y[0]);
    if dy>h.mul(&dx)||dy<neg(&k).mul(&dx){return Ok(PeakForecast::SourceIncompatible);}
    if h<=r(0.)||k<=r(0.){return Ok(PeakForecast::Hold("oppositely signed allowed slopes required"));}
    let roof=[Line::through(&e[0],&y[0],&h),Line::through(&e[1],&y[1],&neg(&k))];
    let floor=[Line::through(&e[0],&y[0],&neg(&k)),Line::through(&e[1],&y[1],&h)];
    let peak=roof[1].b.sub(&roof[0].b).div(&h.add(&k));
    let roof_at=|x:&Rat|lesser(roof[0].at(x),roof[1].at(x));
    let z=r(q.prior_threshold_a).mul(&sign);
    let p=q.prior_registered_v.map(r);
    // The candidate prior locations are exact even if the threshold
    // intersects a roof arm between adjacent representable voltages.
    let j=[greater(p[0].clone(),z.sub(&roof[0].b).div(&h)),
           lesser(p[1].clone(),roof[1].b.sub(&z).div(&k))];
    if j[0]>j[1]{return Ok(PeakForecast::PriorIncompatible);}
    let lens=[Line::through(&j[0],&z,&neg(&k)),Line::through(&j[1],&z,&h)];
    let target=q.query_registered_v.map(r);
    let (lo,lx)=minimum_floor(&floor,&lens,&target);
    let ux=lesser(greater(peak.clone(),target[0].clone()),target[1].clone());
    let hi=roof_at(&ux);
    // T-Y is nondecreasing to the roof peak, nonincreasing thereafter, for
    // every admissible source. Its sharp global maximum occurs at that peak.
    let gap=roof_at(&peak).sub(&floor_at(&floor,&lens,&peak));
    let loose=[roof[0].down(&gap),roof[1].down(&gap)];
    let (glob,_)=minimum_floor(&floor,&loose,&target);
    Ok(PeakForecast::Predicted(PeakSupport{sign,h,k,edge:e,endpoints:y,target,threshold:z,j,roof,floor,
        bounds:[lo,hi.clone()],global_bounds:[glob,hi],global_gap:gap,lower_x:lx,upper_x:ux}))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn ratio(a:i64,b:i64)->Rat {Rat::from_i64(a).div(&Rat::from_i64(b))}
    fn qual()->PeakQualifications {PeakQualifications{registered_edge_and_slopes:true,
        qualifying_prior_point_already_attained:true,same_drift_free_registered_point_law:true,
        independent_coordinates_and_full_family:true}}
    fn issued(edge:Edge,q:PeakQuery)->PeakSupport{
        match predict(edge,q,qual()).unwrap(){PeakForecast::Predicted(p)=>p,x=>panic!("unexpected: {x:?}")}
    }
    fn symmetric()->Edge{Edge{registered_v:[0.,4.],endpoint_a:[0.;2],derivative_a_per_v:[-1.,1.],extremum:Extremum::Maximum}}
    fn query(z:f64,p:[f64;2],target:[f64;2])->PeakQuery{PeakQuery{prior_registered_v:p,prior_threshold_a:z,query_registered_v:target}}
    fn validate_path(edge:Edge,q:PeakQuery,w:&PeakWitness){
        let k=&w.knots;assert_eq!(k[0].x,r(edge.registered_v[0]));assert_eq!(k[0].y,r(edge.endpoint_a[0]));
        assert_eq!(k.last().unwrap().x,r(edge.registered_v[1]));assert_eq!(k.last().unwrap().y,r(edge.endpoint_a[1]));
        for a in k.windows(2) {
            let dx=a[1].x.sub(&a[0].x);let dy=a[1].y.sub(&a[0].y);assert!(dx>r(0.));
            assert!(r(edge.derivative_a_per_v[0]).mul(&dx)<=dy && dy<=r(edge.derivative_a_per_v[1]).mul(&dx));
        }
        assert!(k.iter().any(|p|p.x==w.query.x && p.y==w.query.y));
        assert!(k.iter().any(|p|p.x==w.prior.x && p.y==w.prior.y));
        assert!(r(q.prior_registered_v[0])<=w.prior.x && w.prior.x<=r(q.prior_registered_v[1]));
        assert!(r(q.query_registered_v[0])<=w.query.x && w.query.x<=r(q.query_registered_v[1]));
        match edge.extremum {
            Extremum::Maximum=>assert!(w.prior.y>=r(q.prior_threshold_a)),
            Extremum::Minimum=>assert!(w.prior.y<=r(q.prior_threshold_a)),
        }
    }
    #[test]
    fn a_near_peak_does_not_force_the_tent(){
        let e=Edge{registered_v:[-2.,2.],endpoint_a:[-4.,-2.],derivative_a_per_v:[-1.,2.],extremum:Extremum::Maximum};
        let q=query(-0.125,e.registered_v,[0.5;2]);let p=issued(e,q);
        assert_eq!(p.bounds,[ratio(-11,16),ratio(-1,2)]);
        assert_eq!(p.global_bounds,[ratio(-7,8),ratio(-1,2)]);
        assert_eq!(p.global_deficit_cf(),cf(&ratio(3,8)));
        for y in [-0.6875,-0.625,-0.5] {validate_path(e,q,&p.witness_for_current(y).unwrap().unwrap());}
        assert!(p.witness_for_current(-0.75).unwrap().is_none());
        assert_eq!(p.score([-0.8,-0.7]),Ok(BandRelation::Disjoint));
        assert_eq!(p.score([-0.75,-0.6875]),Ok(BandRelation::Intersects));
        assert_eq!(p.score([-0.65,-0.6]),Ok(BandRelation::Contained));
    }
    #[test]
    fn prior_location_and_interior_query_extremum_are_not_discarded(){
        let e=symmetric(); let q=query(1.,[1.,1.5],[0.,1.]);
        let p=issued(e,q);assert_eq!(p.bounds,[r(-0.25),r(1.)]);
        assert_eq!(p.endpoint_witness(false).query.x,r(0.25));
        // The two extreme query coordinates alone give minima 0 and 0.5.
        for (x,y) in [(0.,0.),(1.,0.5)] {
            let k=issued(e,query(1.,[1.,1.5],[x;2]));assert_eq!(k.bounds[0],r(y));
        }
        let unlocated=issued(e,query(1.,e.registered_v,q.query_registered_v));
        assert!(unlocated.bounds[0]<p.bounds[0]);
        for i in -2..=8{
            let y=f64::from(i)/8.;
            let w=p.witness_for_current(y).unwrap().unwrap();assert_eq!(w.query.y,r(y));validate_path(e,q,&w);
        }
        let mut valley=e;valley.extremum=Extremum::Minimum;
        let vq=query(-1.,[1.,1.5],[0.,1.]);let v=issued(valley,vq);
        assert_eq!(v.current_range(),[r(-1.).bracket(),r(0.25).bracket()]);
        for upper in [false,true]{validate_path(valley,vq,&v.endpoint_witness(upper));}
        validate_path(valley,vq,&v.witness_for_current(-0.875).unwrap().unwrap());
    }
    #[test]
    fn exact_nonbinary_peak_and_forced_affine_boundary(){
        let mut e=symmetric();e.registered_v=[0.,1.];e.derivative_a_per_v=[-1.,2.];
        let q=query(0.5,e.registered_v,e.registered_v);let p=issued(e,q);
        assert_eq!(p.bounds[1],ratio(2,3));
        let w=p.endpoint_witness(true);
        assert_eq!(w.query.x,ratio(1,3));assert_eq!(w.query.exact_cf(),[cf(&ratio(1,3)),cf(&ratio(2,3))]);
        let hi=p.current_range()[1];assert_eq!(hi[0].unwrap().to_bits()+1,hi[1].unwrap().to_bits());
        assert_eq!(p.score([hi[1].unwrap();2]),Ok(BandRelation::Disjoint));
        assert_eq!(p.score([hi[0].unwrap();2]),Ok(BandRelation::Contained));
        e.endpoint_a=[3.,5.];let s=issued(e,query(3.,[0.,0.5],[0.25;2]));
        assert_eq!(s.bounds,[r(3.5),r(3.5)]);assert_eq!(s.global_gap,r(0.));
    }
    #[test]
    fn qualification_and_incompatibility_are_not_negative_scores(){
        let e=symmetric();let q=query(1.,[0.,0.5],[1.,1.25]);
        assert!(matches!(predict(e,q,qual()),Ok(PeakForecast::PriorIncompatible)));
        let mut bad=e;bad.endpoint_a=[0.,5.];
        assert!(matches!(predict(bad,q,qual()),Ok(PeakForecast::SourceIncompatible)));
        let mut monotone=e;monotone.derivative_a_per_v=[0.,1.];
        assert!(matches!(predict(monotone,q,qual()),Ok(PeakForecast::Hold(_))));
        for i in 0..4{
            let mut ok=qual();
            match i{0=>ok.registered_edge_and_slopes=false,1=>ok.qualifying_prior_point_already_attained=false,
                2=>ok.same_drift_free_registered_point_law=false,_=>ok.independent_coordinates_and_full_family=false};
            assert!(matches!(predict(e,q,ok),Ok(PeakForecast::Hold(_))));
        }
        assert!(matches!(predict(e,query(0.,[-1.,1.],[0.,1.]),qual()),Ok(PeakForecast::Hold(_))));
        assert!(matches!(predict(e,query(0.,[0.,1.],[3.,5.]),qual()),Ok(PeakForecast::Hold(_))));
        assert!(predict(e,query(f64::NAN,[0.,1.],[0.,1.]),qual()).is_err());
        assert!(predict(e,query(0.,[1.,0.],[0.,1.]),qual()).is_err());
        let p=issued(e,query(1.,[0.,4.],[1.,2.]));
        assert!(p.score([0.5,-0.5]).is_err());assert!(p.witness_for_current(f64::NAN).is_err());
    }
    #[test]
    fn independent_deficit_construction_1080_full_edge_point_cases(){
        // Independent calculation using the least tent deficit which covers
        // the query. It grows on the first arm and decreases on the second,
        // with slope magnitude <=H+K. A deficit d at x leaves the better
        // of two shoulders available to attain the threshold.
        let mut count=0;
        for h0 in [0.5,1.,2.]{for k0 in [0.5,1.,3.]{for (l0,u0) in [(1.,2.),(2.,1.)]{
            let e=Edge{registered_v:[-l0,u0],endpoint_a:[8.-h0*l0,8.-k0*u0],
                derivative_a_per_v:[-k0,h0],extremum:Extremum::Maximum};
            for d0 in [0.,0.125,0.5,1.,2.,8.] {
                for x0 in [-l0,-0.75*l0,-0.5*l0,-0.25*l0,0.,0.125*u0,0.25*u0,0.5*u0,0.75*u0,u0] {
                    let q=query(8.-d0,e.registered_v,[x0;2]);let got=issued(e,q);
                    let (h,k,l,u,d,x)=(r(h0),r(k0),r(l0),r(u0),r(d0),r(x0));
                    let m=h.add(&k);
                    let deficit=if x<=r(0.) {
                        lesser(m.mul(&lesser(l.add(&x),u)),greater(m.mul(&d.div(&k)),m.mul(&d.div(&h).add(&x))))
                    }else{
                        lesser(m.mul(&lesser(l,u.sub(&x))),greater(m.mul(&d.div(&h)),m.mul(&d.div(&k).sub(&x))))
                    };
                    let top=r(8.).add(&lesser(h.mul(&x),neg(&k.mul(&x))));
                    assert_eq!(got.bounds,[top.sub(&deficit),top]);
                    for upper in [false,true]{validate_path(e,q,&got.endpoint_witness(upper));}count+=1;
                }
            }
        }}}
        assert_eq!(count,1080);
    }
}
