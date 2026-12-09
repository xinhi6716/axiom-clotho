//! Finite hard calibration bands for **one real shared SHORT** at one frequency.
//!
//! Three distinct positive sides supply exact measured port values. On an
//! independently established real axis and common measurement plane/state, the
//! model is P(L)=1/(s-M(L)), quadratic in side L. Neither nearly collinear
//! complex measurements nor three noisy source bands satisfy this contract.
//! Separate calibration sizes constrain the same s; untouched sizes are
//! forecast before any observed values there are used. The complete real image
//! retains disconnected components, attainable endpoints and poles. Membership
//! of several held bands is existential at **one** s, not intersection of
//! marginal hulls. These are deterministic hard supports, not confidence bands.

use crate::iv_forest_rational::Rat;
use std::cmp::Ordering::{self, Equal, Greater, Less};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RealShortCalibration { pub side: f64, pub band: [f64; 2] }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RealShortFiniteStatus { Issued, Unqualified, SourceSingularity, CalibrationIncompatible }

/// Finite exact endpoint -> adjacent binary64 bracket (a missing side means
/// directional overflow). Outer None means the actual endpoint is infinite.
/// Closure describes the *exact* endpoint, not each rounded bracket value.
#[derive(Clone, Debug, PartialEq)]
pub struct RealShortFiniteInterval {
    pub lower: Option<[Option<f64>; 2]>,
    pub upper: Option<[Option<f64>; 2]>,
    pub lower_closed: bool,
    pub upper_closed: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RealShortFiniteTarget {
    pub held_side: f64,
    /// At least one admissible SHORT yields no finite measured value here.
    pub pole_possible: bool,
    /// Only finite port outcomes. Empty with pole_possible means only a pole.
    pub bands: Vec<RealShortFiniteInterval>,
}

#[derive(Clone, Debug)]
pub struct RealShortFiniteForecast {
    pub status: RealShortFiniteStatus,
    pub short_support: Vec<RealShortFiniteInterval>,
    pub targets: Vec<RealShortFiniteTarget>,
    slots: usize,
    frozen: Option<Frozen>,
}

fn r(x: i64) -> Rat { Rat::from_i64(x) }
fn neg(x: &Rat) -> Rat { r(0).sub(x) }
fn sq(x: &Rat) -> Rat { x.mul(x) }
fn by_sign(a: Ordering, b: Ordering) -> Ordering {
    match a { Less => b.reverse(), Greater => b, Equal => Equal }
}
fn one_sign(a: &Rat, b: &Rat, d: &Rat) -> Ordering {
    let sa=a.sign(); let sb=b.sign();
    if sb==Equal || d.sign()==Equal {return sa;}
    if sa==Equal || sa==sb {return sb;}
    by_sign(sa, sq(a).cmp(&sq(b).mul(d)))
}

/// a+b*sqrt(d). Rational squares are always reduced before a field division.
/// Arithmetic during map evaluation stays inside its argument's single field;
/// ordering two unrelated fields needs only sign-safe squaring, not rounding.
#[derive(Clone, Debug)]
struct A {a: Rat, b: Rat, d: Rat}
impl A {
    fn rat(a: Rat) -> Self {Self{a,b:r(0),d:r(0)}}
    fn cmp_r(&self, z: &Rat) -> Ordering {one_sign(&self.a.sub(z), &self.b, &self.d)}
    fn cmp(&self, z: &Self) -> Ordering {
        let u=self.a.sub(&z.a);
        if self.d==z.d {return one_sign(&u,&self.b.sub(&z.b),&self.d);}
        // (u+b*sqrt(d)) - z.b*sqrt(z.d)
        let left=one_sign(&u,&self.b,&self.d);
        let right=z.b.sign().reverse();
        if right==Equal {return left;}
        if left==Equal || left==right {return right;}
        let g=sq(&u).add(&sq(&self.b).mul(&self.d)).sub(&sq(&z.b).mul(&z.d));
        let h=r(2).mul(&u).mul(&self.b);
        by_sign(left,one_sign(&g,&h,&self.d))
    }
    fn view(&self) -> [Option<f64>;2] {
        if self.b.sign()==Equal || self.d.sign()==Equal {return self.a.bracket();}
        let sign=self.cmp_r(&r(0));
        if sign==Equal {return [Some(0.);2];}
        let cmp_mag=|x:f64| if sign==Less {self.cmp_r(&Rat::from_f64(-x)).reverse()}
            else {self.cmp_r(&Rat::from_f64(x))};
        let max=f64::MAX.to_bits();
        let b=if cmp_mag(f64::MAX)==Greater {[Some(f64::MAX),None]} else {
            let(mut lo,mut hi)=(0u64,max);
            while lo<hi {let m=lo+(hi-lo+1)/2;if cmp_mag(f64::from_bits(m))==Less {hi=m-1}else{lo=m}}
            let x=f64::from_bits(lo);
            if cmp_mag(x)==Equal {[Some(x);2]} else {[Some(x),Some(f64::from_bits(lo+1))]}
        };
        if sign==Less {
            let minus=|x:f64|if x==0.{0.}else{-x};[b[1].map(minus),b[0].map(minus)]
        }else{b}
    }
}
type P=[Rat;3];
fn at(p:&P,x:&A)->A {
    let a=p[0].add(&p[1].mul(&x.a)).add(&p[2].mul(&sq(&x.a).add(&sq(&x.b).mul(&x.d))));
    let b=x.b.mul(&p[1].add(&r(2).mul(&p[2]).mul(&x.a)));
    A{a,b,d:x.d.clone()}
}
fn side_sign(p:&P,x:&A,dir:i8)->Ordering {
    let at_x=at(p,x).cmp_r(&r(0)); if at_x!=Equal || dir==0 {return at_x;}
    let diff=[p[1].clone(),r(2).mul(&p[2]),r(0)];
    let d=at(&diff,x).cmp_r(&r(0));
    if d==Equal {p[2].sign()} else if dir<0 {d.reverse()}else{d}
}
fn roots(p:&P)->Vec<A> {
    if p[2].sign()==Equal {
        return if p[1].sign()==Equal {vec![]} else {vec![A::rat(neg(&p[0]).div(&p[1]))]};
    }
    let den=r(2).mul(&p[2]);let a=neg(&p[1]).div(&den);
    let d=sq(&p[1]).sub(&r(4).mul(&p[0]).mul(&p[2]));
    match d.sign(){
        Less=>vec![],Equal=>vec![A::rat(a)],Greater=>{
            let b=r(1).div(&den);
            if let Some(v)=d.sqrt_exact(){let u=b.mul(&v);vec![A::rat(a.sub(&u)),A::rat(a.add(&u))]}
            else {vec![A{a:a.clone(),b:neg(&b),d:d.clone()},A{a,b,d}]}
        }
    }
}
fn ratio(n:&A,q:&A)->A {
    // Both come from evaluating the same scalar x. The denominator is known
    // nonzero and the discriminant is either zero or nonsquare rational.
    let d=&n.d;
    let norm=sq(&q.a).sub(&sq(&q.b).mul(d));
    let a=n.a.mul(&q.a).sub(&n.b.mul(&q.b).mul(d)).div(&norm);
    let b=n.b.mul(&q.a).sub(&n.a.mul(&q.b)).div(&norm);
    A{a,b,d:d.clone()}
}

#[derive(Clone,Debug)]
struct Map {n:P,q:P}
fn image(l:&[Rat;3],m:&[Rat;3],h:&Rat)->Map {
    // Q=sum wi*(s-mj)*(s-mk), monic because sum(wi)=1.
    let(mut q0,mut q1)=(r(0),r(0));
    for i in 0..3{
        let (j,k)=((i+1)%3,(i+2)%3);
        let w=h.sub(&l[j]).mul(&h.sub(&l[k])).div(&l[i].sub(&l[j]).mul(&l[i].sub(&l[k])));
        q0=q0.add(&w.mul(&m[j]).mul(&m[k]));
        q1=q1.sub(&w.mul(&m[j].add(&m[k])));
    }
    let sum=m[0].add(&m[1]).add(&m[2]);
    let pairs=m[0].mul(&m[1]).add(&m[0].mul(&m[2])).add(&m[1].mul(&m[2]));
    let n=[m[0].mul(&m[1]).mul(&m[2]),q0.sub(&pairs),q1.add(&sum)];
    Map{n,q:[q0,q1,r(1)]}
}
fn critical(m:&Map)->P{
    let (n,q)=(&m.n,&m.q);
    [n[1].mul(&q[0]).sub(&n[0].mul(&q[1])),
    r(2).mul(&n[2].mul(&q[0]).sub(&n[0].mul(&q[2]))),
    n[2].mul(&q[1]).sub(&n[1].mul(&q[2]))]
}

#[derive(Clone,Debug)]
struct Rule {lo:P,hi:P,q:P}
fn rule(map:&Map,band:[f64;2])->Rule {
    let f=|y:&Rat| std::array::from_fn(|i|map.n[i].sub(&y.mul(&map.q[i])));
    Rule{lo:f(&Rat::from_f64(band[0])),hi:f(&Rat::from_f64(band[1])),q:map.q.clone()}
}
fn accepts(rr:&[Rule],x:&A,dir:i8)->bool {
    rr.iter().all(|v|side_sign(&v.q,x,dir)!=Equal &&
        by_sign(side_sign(&v.lo,x,dir),side_sign(&v.hi,x,dir))!=Greater)
}
fn sorted_cuts(lo:&A,hi:&A,extra:Vec<A>)->Vec<A>{
    let mut a=vec![lo.clone(),hi.clone()];
    a.extend(extra.into_iter().filter(|x|x.cmp(lo)!=Less && x.cmp(hi)!=Greater));
    a.sort_by(A::cmp);a.dedup_by(|u,v|u.cmp(v)==Equal);a
}
#[derive(Clone,Debug)]
enum End {Minus,Finite(A),Plus}
impl End {
    fn cmp(&self,z:&Self)->Ordering {match (self,z){
        (Self::Minus,Self::Minus)|(Self::Plus,Self::Plus)=>Equal,
        (Self::Minus,_)|(_,Self::Plus)=>Less,
        (Self::Plus,_)|(_,Self::Minus)=>Greater,
        (Self::Finite(x),Self::Finite(y))=>x.cmp(y),
    }}
    fn view(&self)->Option<[Option<f64>;2]>{match self{Self::Finite(v)=>Some(v.view()),_=>None}}
}
#[derive(Clone,Debug)]
struct Seg {lo:End,hi:End,lc:bool,hc:bool}
impl Seg{
    fn point(x:A)->Self {Self{lo:End::Finite(x.clone()),hi:End::Finite(x),lc:true,hc:true}}
    fn view(&self)->RealShortFiniteInterval{RealShortFiniteInterval{lower:self.lo.view(),upper:self.hi.view(),
        lower_closed:self.lc,upper_closed:self.hc}}
}
fn merge(mut rows:Vec<Seg>)->Vec<Seg>{
    rows.sort_by(|a,b|a.lo.cmp(&b.lo).then_with(||b.lc.cmp(&a.lc)));
    let mut out:Vec<Seg>=vec![];
    for h in rows {
        if let Some(t)=out.last_mut() {
            let hit=t.hi.cmp(&h.lo);
            if hit==Greater || (hit==Equal && (t.hc || h.lc)) {
                match h.hi.cmp(&t.hi) {Greater=>{t.hi=h.hi;t.hc=h.hc},Equal=>t.hc|=h.hc,Less=>{}}
                continue;
            }
        }
        out.push(h);
    }
    out
}
fn support(prior:&[A;2],rr:&[Rule])->Vec<Seg>{
    let mut extra=vec![];for k in rr{for f in [&k.lo,&k.hi,&k.q]{extra.extend(roots(f));}}
    let c=sorted_cuts(&prior[0],&prior[1],extra);
    let mut s=vec![];
    for (i,x) in c.iter().enumerate() {
        if accepts(rr,x,0){s.push(Seg::point(x.clone()));}
        if i+1<c.len() && accepts(rr,x,1){s.push(Seg{lo:End::Finite(x.clone()),hi:End::Finite(c[i+1].clone()),lc:false,hc:false});}
    }
    merge(s)
}
fn value_or_limit(m:&Map,x:&A,dir:i8)->End {
    let q=at(&m.q,x);let n=at(&m.n,x);
    if q.cmp_r(&r(0))!=Equal{return End::Finite(ratio(&n,&q));}
    // A common numerator/denominator zero would require s=m_i, already
    // excluded on the *entire prior*. This is a real pole, not a cancellation.
    if by_sign(n.cmp_r(&r(0)),side_sign(&m.q,x,dir))==Less {End::Minus}else{End::Plus}
}
fn project(map:&Map,support:&[Seg])->(bool,Vec<RealShortFiniteInterval>) {
    let mut roots_map=roots(&map.q);roots_map.extend(roots(&critical(map)));
    let mut acc=vec![];let mut pole=false;
    for s in support {
        let (lo,hi)=match (&s.lo,&s.hi){(End::Finite(a),End::Finite(b))=>(a,b),_=>unreachable!("bounded SHORT prior")};
        let c=sorted_cuts(lo,hi,roots_map.clone());
        for (i,x) in c.iter().enumerate() {
            let admitted=(i!=0 || s.lc) && (i+1!=c.len() || s.hc);
            if admitted{
                let q=at(&map.q,x);
                if q.cmp_r(&r(0))==Equal{pole=true;}
                else {acc.push(Seg::point(ratio(&at(&map.n,x),&q)));}
            }
            if i+1<c.len() {
                let a=value_or_limit(map,x,1);
                let b=value_or_limit(map,&c[i+1],-1);
                // Open cell with no pole and no stationary point: either
                // strictly monotone or constant everywhere on that cell.
                match a.cmp(&b) {
                    Equal=>if let End::Finite(v)=a {acc.push(Seg::point(v))},
                    Less=>acc.push(Seg{lo:a,hi:b,lc:false,hc:false}),
                    Greater=>acc.push(Seg{lo:b,hi:a,lc:false,hc:false}),
                }
            }
        }
    }
    (pole,merge(acc).iter().map(Seg::view).collect())
}
#[derive(Clone,Debug)]
struct Frozen {prior:[A;2],rules:Vec<Rule>,maps:Vec<Map>}
fn valid_band(b:[f64;2])->bool{b[0].is_finite()&&b[1].is_finite()&&b[0]<=b[1]}

/// Use true only when the exact scalar plane, shared SHORT, state, frequency
/// and inverse-quadratic geometry transfer are independently qualified. Source
/// values and sides are exact binary64 observations. Calibration bands are
/// closed, finite and independently acquired at separate non-target sides.
pub fn predict_real_short_finite(source_sides:[f64;3],source_measured:[f64;3],
    short_prior:[f64;2],calibrations:&[RealShortCalibration],held_sides:&[f64],
    qualified_real_common_plane:bool)->Result<RealShortFiniteForecast,String> {
    if !valid_band(short_prior) || source_measured.iter().any(|s|!s.is_finite()) {
        return Err("finite ordered SHORT prior and finite exact source readings required".into());
    }
    if held_sides.is_empty() || held_sides.len()>32 || calibrations.len()>32 {
        return Err("expected 1..=32 held sides and at most 32 independent calibration sides".into());
    }
    let mut labels=source_sides.to_vec();
    for c in calibrations{if !valid_band(c.band){return Err("calibration band must be finite and ordered".into());}labels.push(c.side);}
    labels.extend_from_slice(held_sides);
    if labels.iter().any(|s|!s.is_finite()||*s<=0.){return Err("all geometry sides must be positive and finite".into());}
    labels.sort_by(|a,b|a.partial_cmp(b).unwrap());
    if labels.windows(2).any(|w|w[0]==w[1]) {return Err("sources, independent calibrations and held sides must all be distinct".into());}
    let none=|status|RealShortFiniteForecast{status,short_support:vec![],targets:vec![],slots:held_sides.len(),frozen:None};
    if !qualified_real_common_plane {return Ok(none(RealShortFiniteStatus::Unqualified));}
    if source_measured.iter().any(|m|short_prior[0]<=*m&&*m<=short_prior[1]) {
        return Ok(none(RealShortFiniteStatus::SourceSingularity));}
    let l=source_sides.map(Rat::from_f64);let m=source_measured.map(Rat::from_f64);
    let prior=short_prior.map(|x|A::rat(Rat::from_f64(x)));
    let rules:Vec<_>=calibrations.iter().map(|c|rule(&image(&l,&m,&Rat::from_f64(c.side)),c.band)).collect();
    let s=support(&prior,&rules);if s.is_empty(){return Ok(none(RealShortFiniteStatus::CalibrationIncompatible));}
    let maps:Vec<_>=held_sides.iter().map(|h|image(&l,&m,&Rat::from_f64(*h))).collect();
    let targets=held_sides.iter().zip(&maps).map(|(h,f)|{let(pole_possible,bands)=project(f,&s);
        RealShortFiniteTarget{held_side:*h,pole_possible,bands}}).collect();
    Ok(RealShortFiniteForecast{status:RealShortFiniteStatus::Issued,short_support:s.iter().map(Seg::view).collect(),
        targets,slots:held_sides.len(),frozen:Some(Frozen{prior,rules,maps})})
}
impl RealShortFiniteForecast{
    /// An existential finite *common* SHORT witness for the complete held
    /// packet. A partial overlap with each marginal band is insufficient.
    /// None is a nonissued forecast, not evidence that the packet is impossible.
    pub fn score_same_short(&self,bands:&[[f64;2]])->Result<Option<bool>,String>{
        if bands.len()!=self.slots||bands.iter().any(|b|!valid_band(*b)){
            return Err("one finite ordered hard band per issued target is required, in issued order".into());}
        let f=match &self.frozen{Some(x)=>x,None=>return Ok(None)};
        let mut rr=f.rules.clone();rr.extend(f.maps.iter().zip(bands).map(|(m,b)|rule(m,*b)));
        Ok(Some(!support(&f.prior,&rr).is_empty()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn p(x:f64)->Option<[Option<f64>;2]>{Some([Some(x);2])}
    fn bits(a:u64,b:u64)->Option<[Option<f64>;2]>{Some([Some(f64::from_bits(a)),Some(f64::from_bits(b))])}
    fn twin(scale:f64,epsilon:f64,extra:&[RealShortCalibration],held:&[f64])->RealShortFiniteForecast{
        let mut c=vec![RealShortCalibration{side:3.,band:[33.*scale-epsilon,33.*scale+epsilon]}];
        c.extend_from_slice(extra);
        predict_real_short_finite([1.,2.,4.],[12.*scale,25.*scale,38.*scale],[51.*scale,103.*scale],&c,held,true).unwrap()
    }
    #[test]
    fn exact_split_short_and_held_bands_do_not_fill_the_nonphysical_gap() {
        let f=twin(1.,1./64.,&[],&[5.]);
        assert_eq!(f.status,RealShortFiniteStatus::Issued);let s=&f.short_support;
        assert_eq!(s.len(),2);assert_eq!(s[0].lower,p(51.));
        // Exact roots (9918 +/- 13 sqrt(60298))/131, independent arbitrary-
        // precision evaluation and directed binary64 conversion of the image.
        assert_eq!(s[0].upper,bits(0x4049abbd7da7bd3d,0x4049abbd7da7bd3e));
        assert_eq!(s[1].lower,bits(0x4059050008802932,0x4059050008802933));assert_eq!(s[1].upper,p(103.));
        let k=&f.targets[0];assert!(!k.pole_possible);assert_eq!(k.bands.len(),2);
        assert_eq!(k.bands[0].lower,bits(0x40447a2e8ba2e8ba,0x40447a2e8ba2e8bb));
        assert_eq!(k.bands[0].upper,bits(0x40448265bb2aac11,0x40448265bb2aac12));
        assert_eq!(k.bands[1].lower,p(41.25));assert_eq!(k.bands[1].upper,bits(0x4044a3ffa921dd15,0x4044a3ffa921dd16));
        assert!(k.bands.iter().chain(s).all(|h|h.lower_closed&&h.upper_closed));
        assert_eq!(f.score_same_short(&[[41.125;2]]).unwrap(),Some(false));
        assert_eq!(f.score_same_short(&[[41.25;2]]).unwrap(),Some(true));
        // Independent second calibration removes the high SHORT branch, not
        // all fifth-geometry predictions on the high measured-value branch.
        let g=twin(1.,1./64.,&[RealShortCalibration{side:7.,band:[45.,45.125]}],&[5.]);
        assert_eq!(g.short_support,vec![s[0].clone()]);assert_eq!(g.targets[0].bands,vec![k.bands[1].clone()]);
    }

    #[test]
    fn inclusion_at_two_distinct_exact_topology_thresholds() {
        // Scale all measured responses and SHORT by 205 so both rational
        // thresholds 3/41 and 1/5 are exact declared binary64 hard edges.
        for (e,ns,nt) in [(0.,2,2),(14.,2,2),(15.,2,1),(16.,2,1),(40.,2,1),(41.,1,1),(42.,1,1)] {
            let f=twin(205.,e,&[],&[5.]);
            assert_eq!((f.short_support.len(),f.targets[0].bands.len()),(ns,nt));
        }
        // At s=64 the unseen measured value has an interior maximum that
        // cannot be recovered from the endpoints of the connected prior.
        let g=twin(205.,42.,&[],&[5.]);
        let ordinate=Rat::from_i64(38*64*64-1068*64+11400)
            .div(&r(64*64-37*64+638)).mul(&r(205));
        assert_eq!(g.targets[0].bands[0].upper,Some(ordinate.bracket()));
    }
    #[test]
    fn two_held_calibration_bands_must_intersect_at_the_same_short() {
        let f=twin(66.,0.,&[],&[5.,7.]);
        let (a,b,c,d)=(66.*165./4.,66.*45.,3.*901.,22.*127.);
        assert_eq!(f.score_same_short(&[[a;2],[b;2]]).unwrap(),Some(true));
        assert_eq!(f.score_same_short(&[[c;2],[d;2]]).unwrap(),Some(true));
        assert_eq!(f.score_same_short(&[[a-0.5,a+0.5],[d-0.5,d+0.5]]).unwrap(),Some(false));
        assert_eq!(f.score_same_short(&[[c-0.5,c+0.5],[b-0.5,b+0.5]]).unwrap(),Some(false));
    }
    #[test]
    fn poles_split_true_unbounded_images_and_cannot_satisfy_finite_observations() {
        let f=|prior,c:&[RealShortCalibration],h:&[f64]|predict_real_short_finite([1.,2.,3.],[-1.,-1.,-1.5],prior,c,h,true).unwrap();
        let a=f([0.,0.],&[],&[4.]);assert!(a.targets[0].pole_possible);assert!(a.targets[0].bands.is_empty());
        assert_eq!(a.score_same_short(&[[-1e80,1e80]]).unwrap(),Some(false));
        let b=f([-0.25,0.25],&[],&[4.]);let t=&b.targets[0];
        assert!(t.pole_possible);assert_eq!(t.bands.len(),2);
        assert_eq!(t.bands[0].lower,None);assert!(!t.bands[0].lower_closed);
        assert_eq!(t.bands[1].upper,None);assert!(!t.bands[1].upper_closed);
        assert!(t.bands[0].upper_closed && t.bands[1].lower_closed);
        // At L=4 the three interpolation weights are [1,-3,3], yielding
        // M4 = -5/2 - 3/(2s). Thus a broad finite calibration still deletes
        // the pole and hollows a gap in the latent prior.
        assert_eq!(b.score_same_short(&[[0.;2]]).unwrap(),Some(false));
        let g=f([-0.25,0.25],&[RealShortCalibration{side:4.,band:[-30.,30.]}],&[5.]);
        assert_eq!(g.short_support.len(),2);
        let c=f([0.,0.],&[RealShortCalibration{side:4.,band:[-30.,30.]}],&[5.]);
        assert_eq!(c.status,RealShortFiniteStatus::CalibrationIncompatible);
        assert_eq!(c.score_same_short(&[[0.;2]]).unwrap(),None);
    }
    #[test]
    fn constant_ports_and_independent_qualification() {
        let src=[1.,2.,4.];let m=[3.;3];let prior=[4.,9.];
        let c=[RealShortCalibration{side:3.,band:[3.,6.]}];
        let f=predict_real_short_finite(src,m,prior,&c,&[5.,7.],true).unwrap();
        assert_eq!(f.short_support.len(),1);
        for t in &f.targets {assert_eq!(t.bands[0].lower,p(3.));assert_eq!(t.bands[0].upper,p(3.));assert!(!t.pole_possible);}
        assert_eq!(f.score_same_short(&[[2.,3.],[3.,4.]]).unwrap(),Some(true));
        assert_eq!(f.score_same_short(&[[2.,3.],[4.,5.]]).unwrap(),Some(false));
        let bad=predict_real_short_finite(src,m,[3.,9.],&c,&[5.],true).unwrap();assert_eq!(bad.status,RealShortFiniteStatus::SourceSingularity);
        let u=predict_real_short_finite(src,m,prior,&c,&[5.],false).unwrap();assert_eq!(u.status,RealShortFiniteStatus::Unqualified);
        assert!(u.score_same_short(&[]).is_err());assert!(u.score_same_short(&[[0.,f64::INFINITY]]).is_err());
        assert!(predict_real_short_finite(src,m,prior,&c,&[3.],true).is_err());
        assert!(predict_real_short_finite(src,m,prior,&[c[0];2],&[5.],true).is_err());
        assert!(predict_real_short_finite(src,[f64::NAN;3],prior,&c,&[5.],true).is_err());
        assert!(predict_real_short_finite(src,m,prior,&[],&[0.],true).is_err());
        assert!(predict_real_short_finite(src,m,[9.,4.],&[],&[5.],true).is_err());
    }
    #[test]
    fn frozen_singleton_short_matches_independently_interpolated_physical_forward_values() {
        // Direct evaluation of P(L) through source reciprocal differences uses
        // neither the numerator/denominator construction nor its root solver.
        let l=[1.,2.,4.];
        for j in 0..24i64 {
            let m=[-2.+(j%3) as f64,3.+(j%5) as f64,8.+(j%7) as f64];
            let s=20.+j as f64;let sr=Rat::from_f64(s);
            let f=predict_real_short_finite(l,m,[s,s],&[],&[3.,5.,6.],true).unwrap();
            for (target,w) in f.targets.iter().zip([[-1,3,1],[3,-6,6],[8,-15,10]]) {
                // All Lagrange weights below share denominator 3.
                let mut inv=r(0);
                for i in 0..3 {inv=inv.add(&r(w[i]).div(&r(3)).div(&sr.sub(&Rat::from_f64(m[i]))));}
                if inv.sign()==Equal {assert!(target.pole_possible);assert!(target.bands.is_empty());}
                else {let y=sr.sub(&r(1).div(&inv));assert!(!target.pole_possible);assert_eq!(target.bands.len(),1);
                    assert_eq!(target.bands[0].lower,Some(y.bracket()));assert_eq!(target.bands[0].upper,Some(y.bracket()));}
            }
        }
    }
    #[test]
    fn distinct_radicals_order_exactly_even_with_equivalent_square_classes() {
        let f=|a,b,d|A{a:r(a),b:r(b),d:r(d)};
        assert_eq!(f(3,2,2).cmp(&f(3,1,8)),Equal);
        assert_eq!(f(3,-2,2).cmp(&f(3,-1,8)),Equal);
        assert_eq!(f(3,-2,2).cmp(&f(2,-1,3)),Less);
        assert_eq!(f(4,-1,5).cmp(&f(0,1,3)),Greater);
        assert_eq!(f(3,2,2).cmp(&f(0,0,0)),Greater);
    }
}
