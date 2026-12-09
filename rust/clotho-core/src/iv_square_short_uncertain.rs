//! Measured complex port at a held geometry, with **one uncertain SHORT**.
//!
//! At one frequency and qualified path/state, exact source points m_i and one
//! common s in a closed complex calibration disk obey P(L)=1/(s-M(L)), a
//! quadratic in drawn side. No intrinsic admittance or full fixture calibration
//! is inferred. This contract is not noisy source disks *and* uncertain SHORT.
//! The short disk must exclude all m_i; never draw a new short at each width.
//!
//! With real side weights summing to one, D3=product(s-m_i),
//! Q2=sum w_i product_{j!=i}(s-m_j), N2=s Q2-D3. The issued measured set is
//! the rational image N2/Q2 of the short disk, optionally constrained by one
//! independently measured calibration size. Degree is at most two. Finite
//! target y is compatible iff y Q2-N2 has an eligible root; several observed
//! targets require ONE common root. Since source singularities were excluded,
//! a pole of Q2 cannot also give a false finite equality. Rounding a short,
//! target, or calibration reading and then claiming exact coincidence is not a
//! supported measurement-error model. Multiple frequencies remain separate.

use crate::iv_forest_rational::Rat;
use std::cmp::Ordering::{self,Equal,Greater,Less};

#[derive(Clone, Copy, Debug)]
pub struct UncertainShortDisk { pub center:[f64;2], pub radius:f64 }
#[derive(Clone, Copy, Debug)]
pub struct ShortCalibration { pub side:f64, pub measured:[f64;2] }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UncertainShortStatus { Issued, Unqualified, SourceSingularity, CalibrationIncompatible }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UncertainTargetStatus { Bounded, PolePossible, OnlyPole }

/// Each component is its exact adjacent binary64 bracket; None on the outside
/// means directional overflow. These coordinates of a single value are not
/// two independently free measurement intervals.
#[derive(Clone, Debug, PartialEq)]
pub struct ShortComplexValue { pub re:[Option<f64>;2], pub im:[Option<f64>;2] }

#[derive(Clone, Debug)]
pub struct UncertainShortPoint {
    pub held_side:f64,
    pub status:UncertainTargetStatus,
    /// Gaussian-rational coefficients in increasing powers of the common short.
    pub numerator:[ShortComplexValue;3],
    pub denominator:[ShortComplexValue;3],
    /// Distinct finite alternatives when the short is discrete or the map is
    /// constant; empty for pole only, None for a continuous nonconstant image.
    pub finite_values:Option<Vec<ShortComplexValue>>,
}

fn r(v:i64)->Rat{Rat::from_i64(v)}
fn sq(v:&Rat)->Rat{v.mul(v)}
fn exact(x:f64)->Rat{Rat::from_f64(x)}
#[derive(Clone,Debug,PartialEq,Eq)]
struct C(Rat,Rat);
impl C{
    fn zero()->Self{Self(r(0),r(0))}
    fn one()->Self{Self(r(1),r(0))}
    fn parse(v:[f64;2])->Result<Self,String>{
        if v.iter().any(|x|!x.is_finite()){return Err("complex coordinates must be finite".into());}
        Ok(Self(exact(v[0]),exact(v[1])))
    }
    fn add(&self,b:&Self)->Self{Self(self.0.add(&b.0),self.1.add(&b.1))}
    fn sub(&self,b:&Self)->Self{Self(self.0.sub(&b.0),self.1.sub(&b.1))}
    fn neg(&self)->Self{Self::zero().sub(self)}
    fn scale(&self,b:&Rat)->Self{Self(self.0.mul(b),self.1.mul(b))}
    fn mul(&self,b:&Self)->Self{
        Self(self.0.mul(&b.0).sub(&self.1.mul(&b.1)),self.0.mul(&b.1).add(&self.1.mul(&b.0)))
    }
    fn conj(&self)->Self{Self(self.0.clone(),r(0).sub(&self.1))}
    fn n(&self)->Rat{sq(&self.0).add(&sq(&self.1))}
    fn div(&self,b:&Self)->Self{self.mul(&b.conj()).scale(&r(1).div(&b.n()))}
    fn view(&self)->ShortComplexValue{ShortComplexValue{re:self.0.bracket(),im:self.1.bracket()}}
    fn sqrt_rational(&self)->Option<Self>{
        // Principal square root in Q(i), when it exists. Either root leads to
        // the same unordered pair; the convention makes enumeration stable.
        let h=self.n().sqrt_exact()?;
        let a=h.add(&self.0).div(&r(2)).sqrt_exact()?;
        if a.sign()==Equal{return Some(Self(a,r(0).sub(&self.0).sqrt_exact()?));}
        Some(Self(a.clone(),self.1.div(&r(2).mul(&a))))
    }
}
type P=Vec<C>;
fn trim(mut p:P)->P{while p.last()==Some(&C::zero()){p.pop();}p}
fn plus(a:&P,b:&P)->P{trim((0..a.len().max(b.len())).map(|i|{
    a.get(i).cloned().unwrap_or_else(C::zero).add(&b.get(i).cloned().unwrap_or_else(C::zero))
}).collect())}
fn scale(p:&P,a:&C)->P{trim(p.iter().map(|x|x.mul(a)).collect())}
fn prod(p:&P,q:&P)->P{
    if p.is_empty()||q.is_empty(){return vec![];}
    let mut v=vec![C::zero();p.len()+q.len()-1];
    for (i,x) in p.iter().enumerate(){for (j,y) in q.iter().enumerate(){v[i+j]=v[i+j].add(&x.mul(y));}}
    trim(v)
}
fn rem(mut a:P,b:&P)->P{
    while a.len()>=b.len(){
        let k=a.len()-b.len();let v=a.last().unwrap().div(b.last().unwrap());
        for (j,p) in b.iter().enumerate(){a[j+k]=a[j+k].sub(&p.mul(&v));}
        a=trim(a);
    }
    a
}
fn gcd(mut a:P,mut b:P)->P{
    while !b.is_empty(){let c=rem(a,&b);a=b;b=c;}
    if a.is_empty(){a}else{scale(&a,&C::one().div(a.last().unwrap()))}
}
fn image(l:&[Rat;3],m:&[C;3],h:&Rat)->(P,P){
    let f: [P;3]=std::array::from_fn(|i|vec![m[i].neg(),C::one()]);
    let den=prod(&prod(&f[0],&f[1]),&f[2]);let mut q=vec![];
    for i in 0..3{
        let (j,k)=((i+1)%3,(i+2)%3);
        let w=h.sub(&l[j]).mul(&h.sub(&l[k])).div(&l[i].sub(&l[j]).mul(&l[i].sub(&l[k])));
        q=plus(&q,&scale(&prod(&f[j],&f[k]),&C(w,r(0))));
    }
    let mut sqp=vec![C::zero()];sqp.extend(q.clone());
    (plus(&sqp,&scale(&den,&C::one().neg())),q)
}
fn condition(p:&(P,P),y:&C)->P{plus(&scale(&p.1,y),&scale(&p.0,&C::one().neg()))}
fn eval(p:&P,z:&C)->C{p.iter().rev().fold(C::zero(),|a,b|a.mul(z).add(b))}
fn coeff(p:&P)->[ShortComplexValue;3]{std::array::from_fn(|i|p.get(i).cloned().unwrap_or_else(C::zero).view())}

/// Sign of a+b*sqrt(n) for n>=0. Compare squares only for opposite signs.
fn radical_sign(a:&Rat,b:&Rat,n:&Rat)->Ordering{
    if n.sign()==Equal||b.sign()==Equal{return a.sign();}
    if a.sign()==Equal||a.sign()==b.sign(){return b.sign();}
    let cmp=sq(a).cmp(&sq(b).mul(n));
    if a.sign()==Less{cmp.reverse()}else{cmp}
}

/// Sign of Re(b*sqrt(d)) for the principal complex root.
fn re_sign(b:&C,d:&C)->Ordering{
    if d==&C::zero(){return Equal;}
    if d.1.sign()==Equal{
        return if d.0.sign()==Less{b.1.sign().reverse()}else{b.0.sign()};
    }
    let sa=b.0.sign();let sb=if d.1.sign()==Less{b.1.sign()}else{b.1.sign().reverse()};
    if sa==Equal{return sb;} if sb==Equal||sa==sb{return sa;}
    // 2[(Re b*Re sqrt d)^2-(Im b*Im sqrt d)^2]
    let cmp=radical_sign(&b.n().mul(&d.0),&sq(&b.0).sub(&sq(&b.1)),&d.n());
    if sa==Less{cmp.reverse()}else{cmp}
}
#[derive(Clone,Debug)]
struct Orbit{c:C,r2:Rat}
fn center_disc(p:&P)->(C,C){
    let g=p[1].neg().div(&p[2].scale(&r(2)));
    let d=g.mul(&g).sub(&p[0].div(&p[2]));(g,d)
}
/// Number of distinct eligible polynomial roots, or None for the entire
/// non-singleton disk. Both min and max tests are exact on the boundary.
fn count(p:&P,f:&Orbit)->Option<usize>{
    if f.r2.sign()==Equal{return Some(usize::from(eval(p,&f.c)==C::zero()));}
    match p.len(){
        0=>None,1=>Some(0),
        2=>Some(usize::from(p[0].neg().div(&p[1]).sub(&f.c).n()<=f.r2)),
        _=>{
            let (g,d)=center_disc(p);let t=g.sub(&f.c);
            if d==C::zero(){return Some(usize::from(t.n()<=f.r2));}
            let a=t.n().sub(&f.r2);let n=d.n();
            let c=t.mul(&t).mul(&d.conj()).0;
            let b=sq(&a).add(&n).sub(&r(2).mul(&c));
            let t0=radical_sign(&a,&r(1),&n);
            let t1=radical_sign(&b,&r(-2).mul(&f.r2),&n);
            if t0==Greater && t1==Greater {Some(0)}
            else if t0!=Greater && t1!=Less {Some(2)}
            else {Some(1)}
        }
    }
}

/// a+b*sqrt(d), with one fixed nonsquare Gaussian rational d when b!=0.
#[derive(Clone, Debug, PartialEq, Eq)]
struct E(C,C);
impl E{
    fn base(a:C)->Self{Self(a,C::zero())}
    fn mul(&self,z:&Self,d:&C)->Self{
        Self(self.0.mul(&z.0).add(&self.1.mul(&z.1).mul(d)),self.0.mul(&z.1).add(&self.1.mul(&z.0)))
    }
    fn div(&self,z:&Self,d:&C)->Self{
        let norm=z.0.mul(&z.0).sub(&z.1.mul(&z.1).mul(d));
        let a=self.mul(&Self(z.0.clone(),z.1.neg()),d);
        Self(a.0.div(&norm),a.1.div(&norm))
    }
    fn view(&self,d:&C)->ShortComplexValue{
        if self.1==C::zero(){return self.0.view();}
        ShortComplexValue{
            re:component(&self.0.0,&self.1,d),
            im:component(&self.0.1,&C(self.1.1.clone(),r(0).sub(&self.1.0)),d),
        }
    }
}
/// Adjacent binary64 brackets for a+Re(b sqrt d), not decimal estimates.
fn component(a:&Rat,b:&C,d:&C)->[Option<f64>;2]{
    let sn=re_sign(b,d);
    if sn==Equal{return a.bracket();}
    let k=b.mul(b).mul(d).0;let bn=b.n();let dn=d.n();
    let cmp=|x:&Rat|{
        let t=x.sub(a);
        if t.sign()!=sn {return sn;}
        let c=radical_sign(&k.sub(&r(2).mul(&sq(&t))),&bn,&dn);
        if sn==Less{c.reverse()}else{c}
    };
    let sign=cmp(&r(0));
    if sign==Equal{return [Some(0.);2];}
    let mag=|x:f64|if sign==Less{cmp(&exact(-x)).reverse()}else{cmp(&exact(x))};
    let max=f64::MAX.to_bits();
    let brackets=if mag(f64::MAX)==Greater {[Some(f64::MAX),None]} else {
        let(mut lo,mut hi)=(0u64,max);
        while lo<hi{let mid=lo+(hi-lo+1)/2;if mag(f64::from_bits(mid))==Less{hi=mid-1;}else{lo=mid;}}
        let x=f64::from_bits(lo);
        if mag(x)==Equal{[Some(x);2]}else{[Some(x),Some(f64::from_bits(lo+1))]}
    };
    if sign==Less{
        let neg=|x:f64|if x==0.{0.}else{-x};[brackets[1].map(neg),brackets[0].map(neg)]
    }else{brackets}
}
fn eval_e(p:&P,z:&E,d:&C)->E{
    p.iter().rev().fold(E::base(C::zero()),|a,b|{
        let x=a.mul(z,d);E(x.0.add(b),x.1)
    })
}
fn roots(p:&P,f:&Orbit,n:Option<usize>)->Option<(C,Vec<E>)>{
    n?;if f.r2.sign()==Equal{return Some((C::zero(),vec![E::base(f.c.clone())]));}
    if p.len()==2{return Some((C::zero(),vec![E::base(p[0].neg().div(&p[1]))]));}
    let(g,d)=center_disc(p);
    if let Some(v)=d.sqrt_rational(){
        let mut out=vec![];
        for s in [g.add(&v),g.sub(&v)]{
            let z=E::base(s.clone());
            if s.sub(&f.c).n()<=f.r2 && !out.contains(&z){out.push(z);}
        }
        return Some((C::zero(),out));
    }
    let sign=re_sign(&g.sub(&f.c).conj(),&d);
    // At one eligible root, pick the nearer conjugate, sign fixed by
    // Re(conj(g-c) sqrt(d)); if it vanished both distances would be equal.
    let mut out=vec![];
    if n==Some(2)||sign==Less{out.push(E(g.clone(),C::one()));}
    if n==Some(2)||sign==Greater{out.push(E(g,C::one().neg()));}
    Some((d,out))
}

#[derive(Clone,Debug)]
struct Frozen{orbit:Orbit,base:P,maps:Vec<(P,P)>}
#[derive(Clone,Debug)]
pub struct UncertainShortForecast{
    pub status:UncertainShortStatus,
    pub short_candidates:Option<Vec<ShortComplexValue>>,
    pub points:Vec<UncertainShortPoint>,
    slots:usize,frozen:Option<Frozen>,
}
impl UncertainShortForecast{
    /// Exact membership for a single finite measured-port point.
    pub fn score_held(&self,slot:usize,measured:[f64;2])->Result<Option<bool>,String>{
        if slot>=self.slots{return Err("unregistered held slot".into());}
        let y=C::parse(measured)?;
        let Some(f)=&self.frozen else{return Ok(None)};
        Ok(Some(count(&gcd(f.base.clone(),condition(&f.maps[slot],&y)),&f.orbit)!=Some(0)))
    }
    /// Require one short, including the independent calibration if present,
    /// for both held finite measured outcomes. Never refit a physical label.
    pub fn score_pair(&self,a:usize,ma:[f64;2],b:usize,mb:[f64;2])->Result<Option<bool>,String>{
        if a==b||a>=self.slots||b>=self.slots{return Err("two distinct registered slots required".into());}
        let va=C::parse(ma)?;let vb=C::parse(mb)?;
        let Some(f)=&self.frozen else{return Ok(None)};
        let p=gcd(gcd(f.base.clone(),condition(&f.maps[a],&va)),condition(&f.maps[b],&vb));
        Ok(Some(count(&p,&f.orbit)!=Some(0)))
    }
}

/// Freeze 1..=96 new geometry slots; the optional independent calibration size
/// must differ from all training and held sizes. Qualification includes one
/// common plane/frequency/branch, a valid prior disk on one physical SHORT,
/// exact finite *point* source and calibration readings, and transformed
/// quadratic transfer. It is not independently established by three points.
pub fn forecast_square_short_uncertain(train_sides:[f64;3],source_measured:[[f64;2];3],
    short:UncertainShortDisk,held_sides:&[f64],calibration:Option<ShortCalibration>,qualified:bool)
    ->Result<UncertainShortForecast,String>
{
    if held_sides.is_empty()||held_sides.len()>96{return Err("register 1..=96 held sizes".into());}
    let mut all=train_sides.to_vec();all.extend_from_slice(held_sides);
    if let Some(a)=calibration{all.push(a.side);}
    for(i,&s)in all.iter().enumerate(){if !s.is_finite()||s<=0.||all[..i].contains(&s){
        return Err("all train, held and independent calibration sides must be distinct, positive and finite".into());
    }}
    if !short.radius.is_finite()||short.radius<0.{return Err("SHORT radius must be finite and nonnegative".into());}
    let orbit=Orbit{c:C::parse(short.center)?,r2:sq(&exact(short.radius))};
    let[a,b,c]=source_measured.map(C::parse);let src=[a?,b?,c?];
    let y=calibration.map(|cal|C::parse(cal.measured)).transpose()?;
    let hold=|status|UncertainShortForecast{status,short_candidates:None,points:vec![],slots:held_sides.len(),frozen:None};
    if !qualified{return Ok(hold(UncertainShortStatus::Unqualified));}
    if src.iter().any(|s|s.sub(&orbit.c).n()<=orbit.r2){return Ok(hold(UncertainShortStatus::SourceSingularity));}
    let l=train_sides.map(exact);
    let base=match(calibration,y){(Some(cal),Some(y))=>condition(&image(&l,&src,&exact(cal.side)),&y),_=>vec![]};
    let total=count(&base,&orbit);
    if total==Some(0){return Ok(hold(UncertainShortStatus::CalibrationIncompatible));}
    let finite=roots(&base,&orbit,total);
    let candidates=finite.as_ref().map(|(d,v)|v.iter().map(|x|x.view(d)).collect());
    let mut points=vec![];let mut maps=vec![];
    for &h in held_sides{
        let pair=image(&l,&src,&exact(h));
        let poles=count(&gcd(base.clone(),pair.1.clone()),&orbit);
        let status=if poles==Some(0){UncertainTargetStatus::Bounded}
            else if total.is_some() && poles==total {UncertainTargetStatus::OnlyPole}
            else{UncertainTargetStatus::PolePossible};
        let values=if let Some((d,shorts))=&finite{
            let mut vals=vec![];
            for s in shorts{
                let den=eval_e(&pair.1,s,d);
                if den==E::base(C::zero()){continue;}
                let v=eval_e(&pair.0,s,d).div(&den,d);
                if !vals.contains(&v){vals.push(v);}
            }
            Some(vals.iter().map(|v|v.view(d)).collect())
        }else{
            // A continuum can still predict exactly one constant measured value.
            let v=pair.0.get(2).cloned().unwrap_or_else(C::zero).div(&pair.1[2]);
            if condition(&pair,&v).is_empty(){Some(vec![v.view()])}else{None}
        };
        points.push(UncertainShortPoint{held_side:h,status,numerator:coeff(&pair.0),denominator:coeff(&pair.1),
            finite_values:values});
        maps.push(pair);
    }
    Ok(UncertainShortForecast{status:UncertainShortStatus::Issued,short_candidates:candidates,points,slots:held_sides.len(),
        frozen:Some(Frozen{orbit,base,maps})})
}

#[cfg(test)]
mod tests{
    use super::*;
    fn raw(n:f64)->[f64;2]{[n,0.]}
    fn sv(a:f64,b:f64)->ShortComplexValue{ShortComplexValue{re:[Some(a);2],im:[Some(b);2]}}
    fn spans(a:[u64;2],b:[u64;2])->ShortComplexValue{
        ShortComplexValue{re:a.map(|v|Some(f64::from_bits(v))),im:b.map(|v|Some(f64::from_bits(v)))}
    }
    fn dc(radius:f64,measured:Option<[f64;2]>)->UncertainShortForecast{
        forecast_square_short_uncertain([1.,2.,4.],[raw(12.),raw(25.),raw(38.)],
            UncertainShortDisk{center:raw(77.),radius},&[5.],
            measured.map(|v|ShortCalibration{side:3.,measured:v}),true).unwrap()
    }
    #[test]
    fn one_independent_size_can_still_leave_two_shared_shorts_for_the_fifth(){
        let f=dc(26.,Some(raw(33.)));
        assert_eq!(f.status,UncertainShortStatus::Issued);
        let s=f.short_candidates.as_ref().unwrap();
        assert_eq!(s.len(),2);assert!(s.contains(&sv(51.,0.)));assert!(s.contains(&sv(103.,0.)));
        let p=&f.points[0];assert_eq!(p.status,UncertainTargetStatus::Bounded);
        let a=p.finite_values.as_ref().unwrap();assert_eq!(a.len(),2);assert!(a.contains(&sv(41.25,0.)));
        let other=Rat::from_i64(901).div(&r(22)).bracket();
        assert!(a.contains(&ShortComplexValue{re:other,im:[Some(0.);2]}));
        assert_eq!(f.score_held(0,raw(41.25)).unwrap(),Some(true));
        for n in other.map(Option::unwrap){assert_eq!(f.score_held(0,raw(n)).unwrap(),Some(false));}
        // No center solution and no epsilon at either boundary.
        let g=dc(f64::from_bits(26_f64.to_bits()-1),Some(raw(33.)));
        assert_eq!(g.status,UncertainShortStatus::CalibrationIncompatible);
        assert_eq!(g.score_held(0,raw(41.25)).unwrap(),None);
    }
    #[test]
    fn both_complex_algebraic_short_and_port_component_brackets_match_high_precision(){
        // Independent 100-decimal-digit complex oracle, then outward binary64.
        // The calibration lies strictly off the real axis; neither candidate is
        // a Gaussian rational. Keep two alternatives, not a rectangle product.
        let f=dc(30.,Some([33.,0.0625]));
        let s=f.short_candidates.as_ref().unwrap();assert_eq!(s.len(),2);
        let v1=spans([0x40496a0473ba1262,0x40496a0473ba1263],[0xbff4a415e69e84f0,0xbff4a415e69e84ef]);
        let v2=spans([0x40598c2b20188e3a,0x40598c2b20188e3b],[0x40278564c04c022e,0x40278564c04c022f]);
        assert!(s.contains(&v1));assert!(s.contains(&v2));
        let t=f.points[0].finite_values.as_ref().unwrap();
        let near=spans([0x40449f695923c332,0x40449f695923c333],[0xbfbf9b1cd6c38ae5,0xbfbf9b1cd6c38ae4]);
        let far=spans([0x40447ab3dfb5087e,0x40447ab3dfb5087f],[0xbfd085f1891672df,0xbfd085f1891672de]);
        assert!(t.contains(&near));assert!(t.contains(&far));
        let one=dc(27.,Some([33.,0.0625]));
        assert_eq!(one.short_candidates,Some(vec![v1]));
        assert_eq!(one.points[0].finite_values,Some(vec![near.clone()]));
        assert_eq!(one.score_held(0,[near.re[0].unwrap(),near.im[0].unwrap()]).unwrap(),Some(false));
    }
    #[test]
    fn same_short_for_two_targets_is_stricter_than_each_point_membership(){
        // Scale all port values and SHORTs by 66 so every actual score below
        // is exactly binary64. Three identical sources; geometry 3 is reserved
        // only as an independent calibration. y5 and y7 can come from 51 or
        // 103 (before scaling). Select 51 for y5 and 103 for y7: impossible.
        let f=forecast_square_short_uncertain([1.,2.,4.],[raw(792.),raw(1650.),raw(2508.)],
            UncertainShortDisk{center:raw(5082.),radius:1716.},&[5.,7.],
            Some(ShortCalibration{side:3.,measured:raw(2178.)}),true).unwrap();
        let a=raw(66.*165./4.);let b=raw(66.*45.);
        let c=raw(3.*901.);let d=raw(22.*127.);
        for (i,m) in [(0,a),(0,c),(1,b),(1,d)]{assert_eq!(f.score_held(i,m).unwrap(),Some(true));}
        assert_eq!(f.score_pair(0,a,1,b).unwrap(),Some(true));
        assert_eq!(f.score_pair(0,c,1,d).unwrap(),Some(true));
        assert_eq!(f.score_pair(0,a,1,d).unwrap(),Some(false));
        assert_eq!(f.score_pair(1,b,0,c).unwrap(),Some(false));
    }
    #[test]
    fn prospective_continuum_map_can_admit_poles_without_admitting_source_singularities(){
        let raw3=[raw(-1.),raw(-1.),raw(-1.5)];
        for (rad,want) in [(0.,UncertainTargetStatus::OnlyPole),(0.25,UncertainTargetStatus::PolePossible)]{
            let f=forecast_square_short_uncertain([1.,2.,3.],raw3,UncertainShortDisk{center:raw(0.),radius:rad},
                &[4.],None,true).unwrap();
            assert_eq!(f.status,UncertainShortStatus::Issued);assert_eq!(f.points[0].status,want);
            if rad==0.{assert_eq!(f.points[0].finite_values,Some(vec![]));assert_eq!(f.score_held(0,raw(1.)).unwrap(),Some(false));}
            else{assert!(f.short_candidates.is_none());assert!(f.points[0].finite_values.is_none());}
        }
        let f=dc(1.,None);assert_eq!(f.points[0].status,UncertainTargetStatus::Bounded);
        assert!(f.short_candidates.is_none());assert_eq!(f.points[0].denominator[2],sv(1.,0.));
    }
    #[test]
    fn constant_physical_response_removes_no_possible_short(){
        let m=[2.,-1.];
        let f=forecast_square_short_uncertain([1.,2.,3.],[m;3],UncertainShortDisk{center:raw(7.),radius:1.},
            &[5.,6.],Some(ShortCalibration{side:4.,measured:m}),true).unwrap();
        assert!(f.short_candidates.is_none());assert_eq!(f.points[0].finite_values,Some(vec![sv(2.,-1.)]));
        assert_eq!(f.score_pair(0,m,1,m).unwrap(),Some(true));
        assert_eq!(f.score_held(1,[2.,0.]).unwrap(),Some(false));
    }
    #[test]
    fn closed_disk_root_counts_agree_with_direct_factored_complex_pairs(){
        let cs=[C(r(0),r(0)),C(r(1),r(-1)),C(r(-2),r(1))];
        let rv=[C(r(0),r(0)),C(r(1),r(0)),C(r(0),r(-2)),C(r(3),r(4)),C(r(-1),r(1))];
        for x in &rv{for y in &rv{
            let p=prod(&vec![x.neg(),C::one()],&vec![y.neg(),C::one()]);
            for c in &cs{for radius in [0,1,2,5]{
                let f=Orbit{c:c.clone(),r2:sq(&r(radius))};
                let n=usize::from(x.sub(c).n()<=f.r2)+usize::from(x!=y&&y.sub(c).n()<=f.r2);
                assert_eq!(count(&p,&f),Some(n));
            }}
        }}
    }
    #[test]
    fn irrational_component_real_axis_imag_axis_sign_and_exact_zero(){
        // Independent elementary algebra, principal root of 3+4i = 2+i.
        let d=C(r(3),r(4));
        for a in [-3,0,5]{for br in [-3,0,5]{for bi in [-4,0,2]{
            let v=component(&r(a),&C(r(br),r(bi)),&d);
            assert_eq!(v,r(a+2*br-bi).bracket());
        }}}
        // sqrt(-4) principal = +2i. Re((3+5i) sqrt(-4))=-10.
        assert_eq!(component(&r(4),&C(r(3),r(5)),&C(r(-4),r(0))),r(-6).bracket());
    }
    #[test]
    fn common_registration_scope_and_malformed_fields_fail_closed(){
        let s=UncertainShortDisk{center:raw(0.),radius:1.};
        let m=[raw(1.),raw(2.),raw(3.)];
        let f=forecast_square_short_uncertain([1.,2.,3.],m,s,&[4.],None,true).unwrap();
        assert_eq!(f.status,UncertainShortStatus::SourceSingularity);
        let u=forecast_square_short_uncertain([1.,2.,3.],m,s,&[4.],None,false).unwrap();
        assert_eq!(u.status,UncertainShortStatus::Unqualified);
        assert!(u.score_pair(0,raw(1.),0,raw(1.)).is_err());assert!(u.score_held(1,raw(2.)).is_err());
        assert!(u.score_held(0,raw(f64::NAN)).is_err());
        assert!(forecast_square_short_uncertain([1.,2.,3.],m,s,&[4.],Some(ShortCalibration{side:4.,measured:raw(7.)}),true).is_err());
        assert!(forecast_square_short_uncertain([1.,2.,3.],m,s,&[],None,true).is_err());
        assert!(forecast_square_short_uncertain([1.,2.,3.],m,UncertainShortDisk{center:raw(0.),radius:-1.},&[4.],None,true).is_err());
    }
}
