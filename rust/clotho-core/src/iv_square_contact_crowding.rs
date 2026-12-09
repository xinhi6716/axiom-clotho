//! Front-only slope prediction for one-sided contacts on physical squares.
//!
//! On the same qualified local ohmic state, negligible counterelectrode sheet
//! drop and unchanged sensing/access path, suppose
//! R_n = R0 + B (1+q^n) / (n (1-q^n)), R0≥0, B>0, 0<q<1.
//! The *actual* sides must be 2d,3d,6d (training) and 4d,5d (withheld).
//! A front resistance includes the stipulated common series path. These three
//! inputs do not prove crowding: a passive a+b/n+c/n² can fit them too.
//! None of the following identifies switching state, local density or actual
//! lithographic dimensions from nominal mask labels.

use crate::iv_forest_rational::Rat;
use std::cmp::Ordering;

pub type ContactBand = [Option<f64>;2];
type Pair = [Rat;2];
type Poly = Vec<Rat>;
fn n(x:i64)->Rat {Rat::from_i64(x)}
fn sq(x:&Rat)->Rat{x.mul(x)}
fn cube(x:&Rat)->Rat{sq(x).mul(x)}
fn display(lo:&Rat,hi:&Rat)->ContactBand{[lo.bracket()[0],hi.bracket()[1]]}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContactStatus { Forecast, Incompatible, Hold }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContactQuantity { R4, R5, R4MinusR5 }

#[derive(Clone, Debug)]
pub struct ContactCrowdingForecast {
    pub status: ContactStatus,
    pub reason: &'static str,
    /// Certified directed outer enclosures of sharp scalar extrema; a finite
    /// bisection budget may leave additional endpoint width.
    pub r4_ohm: Option<ContactBand>,
    pub r5_ohm: Option<ContactBand>,
    /// Same-circuit R4 − R5 at equal total current. Not a difference of two
    /// independent marginal ends or an equal-density voltage contrast.
    pub r4_minus_r5_ohm: Option<ContactBand>,
    /// Same-front-input rival a+b/n+c/n², trained at 2d,3d,6d. These are not
    /// measured values or an independently calibrated baseline.
    pub lumped_r4_ohm: Option<ContactBand>,
    pub lumped_r5_ohm: Option<ContactBand>,
    ends: Option<[Solution;4]>,
}

impl ContactCrowdingForecast {
    fn empty(status:ContactStatus,reason:&'static str)->Self{
        Self{status,reason,r4_ohm:None,r5_ohm:None,r4_minus_r5_ohm:None,
             lumped_r4_ohm:None,lumped_r5_ohm:None,ends:None}
    }
    /// Intersects the *sharp scalar support* at this registered pair of sides,
    /// not just the outward printed bracket. True for one scalar does not
    /// assert a shared witness for several separate scores. No model returns
    /// None, not a measured-device rejection.
    pub fn score_band(&self,quantity:ContactQuantity,observed:[f64;2])->Result<Option<bool>,String>{
        let b=closed(observed,"held slope")?;
        let e=match &self.ends{Some(e)=>e,None=>return Ok(None)};
        let k=if quantity==ContactQuantity::R4MinusR5{2}else{0};
        Ok(Some(e[k].compare(quantity,&b[1])!=Ordering::Greater &&
                e[k+1].compare(quantity,&b[0])!=Ordering::Less))
    }
}

fn closed(x:[f64;2],what:&str)->Result<Pair,String>{
    if !x[0].is_finite() || !x[1].is_finite() || x[0]>x[1] {return Err(format!("{what}: finite ordered band required"))}
    Ok(x.map(Rat::from_f64))
}

fn shape(a:&Rat,b:&Rat,c:&Rat)->bool{
    a>b && b>c && *c>n(0) && n(8).mul(b)>n(3).mul(a).add(&n(5).mul(c)) && n(2).mul(b)<a.add(c)
}

// Exact sign of the common series intercept inside the finite-shape wedge.
// Eliminating the unique root gives this raw polynomial gate. No tolerance at
// R0=0. The special comparisons strip spurious roots from squaring.
fn nonnegative_r0(a:&Rat,b:&Rat,c:&Rat)->bool{
    let x=a.sub(&n(3).mul(c));
    if x.sign()!=Ordering::Greater {return true}
    if *a>=n(9).mul(c){return false}
    let g=b.sub(&n(2).mul(c));
    g.sign()!=Ordering::Greater || n(4).mul(&cube(&x))>=n(27).mul(&a.sub(c)).mul(&sq(&g))
}

fn trim(mut a:Poly)->Poly{while a.last().map(|x|x.sign()==Ordering::Equal)==Some(true){a.pop();}a}
fn coeffs(x:&[i64])->Poly{x.iter().map(|&v|n(v)).collect()}
fn pv(a:&[Rat],v:&Rat)->Rat{a.iter().rev().fold(n(0),|s,k|s.mul(v).add(k))}
fn mul(a:&[Rat],b:&[Rat])->Poly{
    if a.is_empty()||b.is_empty(){return vec![]}
    let mut c=vec![n(0);a.len()+b.len()-1];
    for (i,u) in a.iter().enumerate(){for (j,v) in b.iter().enumerate(){c[i+j]=c[i+j].add(&u.mul(v));}}
    trim(c)
}
fn scaled(a:&[Rat],q:&Rat)->Poly{trim(a.iter().map(|x|x.mul(q)).collect())}
fn plus(a:&[Rat],b:&[Rat])->Poly{
    let mut c=vec![n(0);a.len().max(b.len())];
    for (i,v) in a.iter().enumerate(){c[i]=v.clone()}
    for (i,v) in b.iter().enumerate(){c[i]=c[i].add(v)}
    trim(c)
}
fn rem(mut a:Poly,b:&[Rat])->Poly{
    debug_assert!(!b.is_empty());
    while a.len()>=b.len(){
        let at=a.len()-b.len();let ratio=a.last().unwrap().div(b.last().unwrap());
        for (i,v) in b.iter().enumerate(){a[at+i]=a[at+i].sub(&ratio.mul(v))}
        a=trim(a);
    }
    a
}
fn variations(seq:&[Poly],v:Rat)->i32{
    let mut prev=Ordering::Equal;let mut count=0;
    for p in seq {
        let s=pv(p,&v).sign();
        if s!=Ordering::Equal{if prev!=Ordering::Equal&&prev!=s{count+=1}prev=s}
    }
    count
}

// Sturm–Tarski sign at the only simple root of f on (0,1/2).
// Index of f'P/f = sum_{f(x)=0} sign(P(x)); zero is handled without
// guessing a midpoint. Reduction mod f removes only a polynomial part.
fn sign_at_root(u:&Rat,p:Poly)->Ordering{
    let f=vec![n(0).sub(u),n(0),n(3),n(-4)];
    let g=rem(mul(&coeffs(&[0,6,-12]),&p),&f);
    if g.is_empty(){return Ordering::Equal}
    let mut seq=vec![f,g];
    loop{
        let k=seq.len();
        let r=scaled(&rem(seq[k-2].clone(),&seq[k-1]),&n(-1));
        if r.is_empty(){break}
        seq.push(r);
    }
    (variations(&seq,n(0))-variations(&seq,n(1).div(&n(2)))).cmp(&0)
}

fn h_parts(what:ContactQuantity)->(Poly,Poly){
    // h4=(1-3y²+6y⁴)/2; h5=(1+y-4y²-3y³+3y⁴+12y⁵)/(5(1+y-y²)).
    let n4=coeffs(&[1,0,-3,0,6]);let d4=coeffs(&[2]);
    let n5=coeffs(&[1,1,-4,-3,3,12]);let d5=coeffs(&[5,5,-5]);
    match what{
        ContactQuantity::R4=>(n4,d4),ContactQuantity::R5=>(n5,d5),
        ContactQuantity::R4MinusR5=>(plus(&mul(&n4,&d5),&scaled(&mul(&n5,&d4),&n(-1))),mul(&d4,&d5)),
    }
}

#[derive(Clone,Debug)]
struct Solution {c:Rat,s:Rat,u:Rat,y:Pair}
impl Solution{
    fn new(a:&Rat,b:&Rat,c:&Rat,steps:usize)->Self{
        let diff=a.sub(c);
        let u=a.sub(&n(2).mul(b)).add(c).div(&diff);
        let mut lo=n(0);let mut hi=n(1).div(&n(2));
        for _ in 0..steps{
            let mid=lo.add(&hi).div(&n(2));let val=sq(&mid).mul(&n(3).sub(&n(4).mul(&mid)));
            match val.cmp(&u){Ordering::Less=>lo=mid,Ordering::Greater=>hi=mid,
                Ordering::Equal=>{lo=mid.clone();hi=mid;break}}
        }
        Self{c:c.clone(),s:diff.div(&n(2)),u,y:[lo,hi]}
    }
    fn offset(&self,w:ContactQuantity)->Rat{if w==ContactQuantity::R4MinusR5{n(0)}else{self.c.clone()}}
    fn range(&self,w:ContactQuantity)->Pair{
        let (p,d)=h_parts(w);let off=self.offset(w);
        let val=|y:&Rat|off.add(&self.s.mul(&pv(&p,y)).div(&pv(&d,y)));
        // All three h's strictly decrease on (0,1/2). For h4-h5 the derivative
        // wrt u has negative sign times 10y⁵−9y⁴−24y³+y²+12y+3>0 there
        // (3−24y³≥0, 12y−9y⁴>0). Denominators are positive.
        [val(&self.y[1]),val(&self.y[0])]
    }
    fn compare(&self,w:ContactQuantity,v:&Rat)->Ordering{
        let b=self.range(w);
        if b[0]>*v{return Ordering::Greater} if b[1]<*v{return Ordering::Less}
        if b[0]==b[1]{return b[0].cmp(v)}
        let (p,d)=h_parts(w);
        sign_at_root(&self.u,plus(&scaled(&d,&self.offset(w).sub(v)),&scaled(&p,&self.s)))
    }
}

fn lumped(inputs:&[Pair;3],co:[i64;3],div:i64)->ContactBand{
    let mut b=[n(0),n(0)];
    for (r,k) in inputs.iter().zip(co){
        let w=n(k).div(&n(div));let lo=usize::from(k<0);
        b[0]=b[0].add(&w.mul(&r[lo]));b[1]=b[1].add(&w.mul(&r[1-lo]));
    }
    display(&b[0],&b[1])
}

/// Predict two *resistances* from the same three actual front measurements.
/// Lengths have one common unit. Use ordered input [2d,3d,6d] and outputs
/// [4d,5d]; these are actual qualified dimensions, not fitted aspect ratios.
/// Values are exact encoded dyadics or independently established hard boxes.
/// Distinct model-specific endpoint regimes (pure edge or area) are not
/// silently declared fitted finite transfer lengths.
///
/// With A=R2,B=R3,C=R6, u=(A−2B+C)/(A−C)=3y²−4y³, y=q/(1+q²).
/// The strict finite wedge is convex: A>B>C>0, 8B>3A+5C, 2B<A+C.
/// For R4,R5 the raw-coordinate gradient signs are (−,+,+), for R4−R5
/// (−,+,−), and for R0 (+,−,+). Thus extrema on a wholly qualified box
/// occur at the signed corners used below. If a non-singleton box crosses
/// the shape or nonnegative-series boundary, abstain rather than infer that
/// no physical triple is possible. Closed source boxes include R0=0.
pub fn forecast_square_contact_crowding(
    train_sides:[f64;3], held_sides:[f64;2], front_ohm:[[f64;2];3],
    actual_geometry_qualified:bool, common_front_path_qualified:bool,
    max_bisections:usize,
)->Result<ContactCrowdingForecast,String>{
    use ContactStatus::{Forecast,Hold,Incompatible};
    let empty=|s,r|Ok(ContactCrowdingForecast::empty(s,r));
    if max_bisections>128{return Err("contact shape max_bisections must be in 0..=128".into())}
    if !train_sides.iter().chain(&held_sides).all(|x|x.is_finite()&&*x>0.0){return Err("positive finite sides are required".into())}
    let f=[closed(front_ohm[0],"R2")?,closed(front_ohm[1],"R3")?,closed(front_ohm[2],"R6")?];
    if !actual_geometry_qualified{return empty(Hold,"unqualified_actual_squares")}
    if !common_front_path_qualified{return empty(Hold,"unqualified_common_front_path_or_state")}
    let unit=Rat::from_f64(train_sides[0]).div(&n(2));
    for (x,k) in train_sides.iter().chain(&held_sides).zip([2,3,6,4,5]){
        if Rat::from_f64(*x)!=unit.mul(&n(k)){return empty(Hold,"actual_side_ratio_outside_registered_family")}
    }
    let (a,b,c)=(&f[0],&f[1],&f[2]);
    let points=f.iter().all(|s|s[0]==s[1]);
    if !(a[0]>b[1] && b[0]>c[1] && c[0]>n(0) &&
         n(8).mul(&b[0])>n(3).mul(&a[1]).add(&n(5).mul(&c[1])) &&
         n(2).mul(&b[1])<a[0].add(&c[0])){
        if !points{return empty(Hold,"hard_box_not_wholly_in_finite_shape_wedge")}
        if a[0]>b[0] && b[0]>c[0] && c[0]>n(0){
            if n(2).mul(&b[0])==a[0].add(&c[0]){return empty(Incompatible,"edge_limit_not_a_finite_shape")}
            if n(8).mul(&b[0])==n(3).mul(&a[0]).add(&n(5).mul(&c[0])){return empty(Incompatible,"area_limit_not_a_finite_shape")}
        }
        return empty(Incompatible,"front_slopes_outside_finite_shape_wedge")
    }
    debug_assert!(shape(&a[0],&b[1],&c[0]));
    if !nonnegative_r0(&a[0],&b[1],&c[0]){
        return if points{empty(Incompatible,"negative_common_external_series")}
               else{empty(Hold,"hard_box_not_wholly_nonnegative_series")}
    }
    let order=[[1,0,0],[0,1,1],[1,0,1],[0,1,0]];
    let mut corners:Vec<Solution>=Vec::with_capacity(4);
    for i in 0..4{
        let raw=[&a[order[i][0]],&b[order[i][1]],&c[order[i][2]]];
        let prior=(0..i).find(|j|[&a[order[*j][0]],&b[order[*j][1]],&c[order[*j][2]]]==raw);
        let sol=if let Some(j)=prior{corners[j].clone()}else{Solution::new(raw[0],raw[1],raw[2],max_bisections)};
        corners.push(sol);
    }
    let ends:[Solution;4]=corners.try_into().map_err(|_|"internal corner count")?;
    let bounds=|w,k:usize|display(&ends[k].range(w)[0],&ends[k+1].range(w)[1]);
    let mut out=ContactCrowdingForecast::empty(Forecast,"finite_registered_contact_family");
    out.r4_ohm=Some(bounds(ContactQuantity::R4,0));out.r5_ohm=Some(bounds(ContactQuantity::R5,0));
    out.r4_minus_r5_ohm=Some(bounds(ContactQuantity::R4MinusR5,2));
    out.lumped_r4_ohm=Some(lumped(&f,[-1,6,3],8));out.lumped_r5_ohm=Some(lumped(&f,[-2,9,18],25));
    out.ends=Some(ends);
    Ok(out)
}

#[cfg(test)]
mod tests{
    use super::*;
    use ContactQuantity::{R4,R5,R4MinusR5};
    const L:[f64;3]=[20.,30.,60.];const H:[f64;2]=[40.,50.];
    fn run(a:[[f64;2];3],steps:usize)->ContactCrowdingForecast{
        forecast_square_contact_crowding(L,H,a,true,true,steps).unwrap()
    }
    fn point(x:[f64;3])->[[f64;2];3]{x.map(|v|[v;2])}
    fn fr(x:i64,y:i64)->Rat{n(x).div(&n(y))}
    fn tlm(q:&Rat,b:&Rat,pad:&Rat,k:i64)->Rat{
        let pow=(0..k).fold(n(1),|x,_|x.mul(q));
        pad.add(&b.mul(&n(1).add(&pow)).div(&n(k).mul(&n(1).sub(&pow))))
    }
    #[test]
    fn exact_scaled_forward_points_score_with_or_without_any_root_refinement(){
        // Each row scaled to make the true forward values integer inputs.
        for (x,y,z) in [
            ([208900692.,145446730.,94978048.],119252133.,104561730.),
            ([161423262.,97969300.,47500618.],71774703.,57084300.),
            ([97650.,50220.,20150.],33201.,24948.),
            ([5945940.,4539920.,3525940.],3996993.,3708432.),
        ]{
            for budget in [0,7,72]{
                let r=run(point(x),budget);
                assert_eq!(r.status,ContactStatus::Forecast);
                for (k,v,disp) in [(R4,y,r.r4_ohm),(R5,z,r.r5_ohm),(R4MinusR5,y-z,r.r4_minus_r5_ohm)]{
                    let [lo,hi]=disp.unwrap();
                    assert!(lo.unwrap()<=v && v<=hi.unwrap());
                    assert_eq!(r.score_band(k,[v,v]).unwrap(),Some(true));
                    let wrong=f64::from_bits(v.to_bits()+1);
                    assert_eq!(r.score_band(k,[wrong,wrong]).unwrap(),Some(false));
                }
            }
        }
    }
    #[test]
    fn wrong_wedge_limits_and_a_negative_series_are_not_fitted(){
        for (x,why) in [([5.,4.,3.],"edge_limit_not_a_finite_shape"),
                        ([10.,5.,2.],"area_limit_not_a_finite_shape"),
                        ([1.,2.,3.],"front_slopes_outside_finite_shape_wedge"),
                        ([97649.,50219.,20149.],"negative_common_external_series")]{
            let r=run(point(x),40);assert_eq!(r.status,ContactStatus::Incompatible);
            assert_eq!(r.reason,why);assert_eq!(r.score_band(R4,[0.,5.]).unwrap(),None);
        }
        let zero=[97650.,50220.,20150.];let eps=2.0f64.powi(-35);
        assert_eq!(run(point(zero),8).status,ContactStatus::Forecast);
        assert_eq!(run(point(zero.map(|v|v-eps)),8).reason,"negative_common_external_series");
        assert_eq!(run(point(zero.map(|v|v+eps)),8).status,ContactStatus::Forecast);
    }
    #[test]
    fn boxes_crossing_boundaries_return_hold_not_no_circuit(){
        let r=run([[4.95,5.05],[3.95,4.05],[3.,3.]],8);
        assert_eq!(r.reason,"hard_box_not_wholly_in_finite_shape_wedge");assert_eq!(r.status,ContactStatus::Hold);
        let x=[97650.,50220.,20150.];
        assert_eq!(run(point(x),8).status,ContactStatus::Forecast);
        let r=run(x.map(|v|[v-0.5,v+0.5]),8);
        assert_eq!(r.reason,"hard_box_not_wholly_nonnegative_series");
        assert_eq!(r.status,ContactStatus::Hold);
    }
    #[test]
    fn distinct_corners_for_same_source_difference_and_same_information_lumped_control(){
        let xs=[[208895692.,208905692.],[145443730.,145449730.],[94976048.,94980048.]];
        let r=run(xs,72);
        assert_eq!(r.status,ContactStatus::Forecast);
        let a=r.r4_ohm.unwrap().map(Option::unwrap);
        let b=r.r5_ohm.unwrap().map(Option::unwrap);
        let d=r.r4_minus_r5_ohm.unwrap().map(Option::unwrap);
        assert!(d[0]>a[0]-b[1] && d[1]<a[1]-b[0]);
        assert!(d[1]-d[0] < 0.5*(a[1]-a[0]+b[1]-b[0]));
        let bad_min=run(point([xs[0][1],xs[1][0],xs[2][0]]),72).r4_minus_r5_ohm.unwrap()[0].unwrap();
        let bad_max=run(point([xs[0][0],xs[1][1],xs[2][1]]),72).r4_minus_r5_ohm.unwrap()[1].unwrap();
        assert!(bad_min>d[0] && bad_max<d[1]);
        let r=run(point([208900692.,145446730.,94978048.]),0);
        let raw=(-208900692.+6.*145446730.+3.*94978048.)/8.;
        assert_eq!(r.lumped_r4_ohm,Some([Some(raw);2]));
        assert_eq!(r.score_band(R4,[raw,raw]).unwrap(),Some(false));
    }
    #[test]
    fn exact_independent_forward_model_is_in_each_qualified_box(){
        let mut admitted=0;
        for qi in 1..16{for b in [2,17]{for pad in [2,9]{
            let q=fr(qi,16);let b=n(b);let pad=n(pad);
            let train=[2,3,6].map(|k|{
                let lim=tlm(&q,&b,&pad,k).bracket().map(Option::unwrap);
                [lim[0]-0.00001,lim[1]+0.00001]
            });
            let out=run(train,40);if out.status==ContactStatus::Hold{continue}
            assert_eq!(out.status,ContactStatus::Forecast);admitted+=1;
            let r4=tlm(&q,&b,&pad,4);let r5=tlm(&q,&b,&pad,5);
            for (k,exact) in [(R4,r4.clone()),(R5,r5.clone()),(R4MinusR5,r4.sub(&r5))]{
                assert_eq!(out.score_band(k,exact.bracket().map(Option::unwrap)).unwrap(),Some(true));
            }
        }}}
        assert!(admitted>=36);
    }
    #[test]
    fn tarski_when_true_root_equals_a_non_dyadic_level_or_overlaps_display(){
        for t in [fr(1,19),fr(1,8),fr(4,17),fr(11,23)]{
            let u=sq(&t).mul(&n(3).sub(&n(4).mul(&t)));
            let p=mul(&[n(0).sub(&t),n(1)],&coeffs(&[2,-5,-7,11]));
            assert_eq!(sign_at_root(&u,p.clone()),Ordering::Equal);
            for lead in [-1,1]{
                let small=n(lead).mul(&Rat::from_f64(f64::from_bits(1)));
                assert_eq!(sign_at_root(&u,plus(&p,&[small])),lead.cmp(&0));
            }
            for j in 0..9{let a=coeffs(&[j-4,3*j-7,j*j-5,4-j,j+2]);
                assert_eq!(sign_at_root(&u,a.clone()),pv(&a,&t).sign());
            }
        }
    }
    #[test]
    fn algebraic_gradient_certificates_for_extremizing_corners(){
        // Certify *global* signs, not just a numerical grid. In the coordinate
        // y=z/(2+2z), z>0, same-signed numerator coefficients and at least one
        // nonzero coefficient prove a strict derivative sign across the wedge.
        fn diff(p:&[Rat])->Poly{trim((1..p.len()).map(|j|p[j].mul(&n(j as i64))).collect())}
        fn subst(p:&[Rat])->Poly{
            let deg=p.len().saturating_sub(1);let mut all=Vec::new();
            for (j,a) in p.iter().enumerate(){
                let mut term=vec![n(0);j];term.push(a.clone());
                for _ in j..deg{term=mul(&term,&coeffs(&[2,2]))}
                all=plus(&all,&term);
            }
            all
        }
        let tests=[(h_parts(R4),1,[-1,1,1]),(h_parts(R5),1,[-1,1,1]),
            (h_parts(R4MinusR5),0,[-1,1,-1]),((coeffs(&[-1,0,3]),coeffs(&[1])),1,[1,-1,1])];
        for ((p,d),base,signs) in tests{
            let uy=coeffs(&[0,6,-12]);let one_minus_u=coeffs(&[1,0,-3,4]);let one_plus_u=coeffs(&[1,0,3,-4]);
            let hp_top=plus(&mul(&diff(&p),&d),&scaled(&mul(&p,&diff(&d)),&n(-1)));
            let x=mul(&mul(&p,&d),&uy);let den=mul(&mul(&d,&d),&uy);
            let grad=[plus(&x,&mul(&one_minus_u,&hp_top)),scaled(&hp_top,&n(-2)),
                plus(&plus(&scaled(&den,&n(2*base)),&scaled(&x,&n(-1))),&mul(&one_plus_u,&hp_top))];
            for (g,s) in grad.iter().zip(signs){
                let a=subst(g);assert!(!a.is_empty());assert!(a.iter().all(|x|x.mul(&n(s)).sign()!=Ordering::Less));
            }
        }
    }
    #[test]
    fn raw_nonnegative_intercept_gate_matches_exact_rational_forward_sign(){
        for qi in 1..15{for bi in [1,7]{for ri in [-1,0,1,4]{
            let q=fr(qi,16);let b=n(bi);let r0=fr(ri,64);
            let v=[2,3,6].map(|k|tlm(&q,&b,&r0,k));
            assert!(shape(&v[0],&v[1],&v[2]));
            assert_eq!(nonnegative_r0(&v[0],&v[1],&v[2]),ri>=0);
        }}}
    }
    #[test]
    fn qualification_geometry_and_nonfinite_numbers_are_not_guessed(){
        let x=point([208900692.,145446730.,94978048.]);
        for (l,h,geom,path) in [(L,H,false,true),(L,H,true,false),([20.,31.,60.],H,true,true),(L,[50.,40.],true,true)]{
            let r=forecast_square_contact_crowding(l,h,x,geom,path,24).unwrap();
            assert_eq!(r.status,ContactStatus::Hold);assert_eq!(r.r4_ohm,None);
        }
        assert!(forecast_square_contact_crowding(L,H,x,true,true,129).is_err());
        assert!(forecast_square_contact_crowding(L,[f64::NAN,50.],x,true,true,0).is_err());
        assert!(forecast_square_contact_crowding(L,H,[[3.,2.],x[1],x[2]],true,true,0).is_err());
        assert!(run(x,0).score_band(R4,[f64::NAN,0.]).is_err());
    }
}
