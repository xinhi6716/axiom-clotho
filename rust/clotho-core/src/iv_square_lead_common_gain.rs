//! Shared gain and a single local current-to-voltage law across bias.
//!
//! An exact acquired total current I gives reference coordinate x=I for a
//! single cell, or x=(I/m)u for m parallel cells, where u=1/g is one unknown
//! positive reciprocal mean gain for the entire cohort. The measured terminal
//! voltage gives y=V-rI-kI^3 at that coordinate. For one specified u, all
//! records lie on one single-valued function with every secant in [s,t] iff
//! every pair satisfies the signed secant bounds (ties require equal y).
//! Interpolating the sorted points constructs a piecewise-linear witness.
//! For each possible order of two coordinates those inequalities are affine
//! in u. Intersect their exact closed solution sets, preserving holes.
//!
//! A new terminal voltage at prescribed *achieved current* has a sharp
//! prediction: at each surviving u the new local value must lie in every
//! observed point's slope cone. Its two envelopes can attain their extrema
//! strictly inside a gain component. No held voltage enters issuance.
//!
//! "Feasible" concerns this function class. No smoothness beyond bounded
//! secants or invertibility beyond a qualified branch is proved. If a
//! strictly monotone branch is required, supply a signed slope band bounded
//! away from zero. One shared gain relative to the single-cell reference,
//! unchanged state, common sense plane and fixture, actual currents, and the
//! slope band on the whole declared domain need independent qualification.
//! Neither common nominal geometry nor dividing total current by m establishes
//! those premises. Unknown lead, voltage/current measurement apertures and
//! bias-dependent per-array gains are not estimated here.

use crate::iv_forest_rational::Rat;
use crate::iv_square_lead_coupon::LeadCouponBand;
use std::cmp::Ordering;

#[derive(Clone,Copy,Debug)]
pub struct CommonGainSpec {
    pub r_ohm: f64,
    pub k_v_per_a3: f64,
    /// Externally certified positive closed range for one common g.
    pub mean_gain: [f64;2],
    pub inverse_slope_v_per_a: [f64;2],
    pub reference_domain_a: [f64;2],
    pub qualified: bool,
}

#[derive(Clone,Copy,Debug)]
pub struct CommonGainRead {
    pub copies: u32,
    /// Measured total source current, not a setpoint or an inferred cell current.
    pub total_current_a: f64,
    pub terminal_v: f64,
}

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum CommonGainStatus { Feasible, Incompatible, Hold }

type Span = [Rat;2];
fn z() -> Rat { Rat::from_i64(0) }
fn one() -> Rat { Rat::from_i64(1) }
fn neg(x:&Rat) -> Rat { z().sub(x) }
fn reciprocal(x:&Rat) -> Rat { one().div(x) }
fn f(x:f64) -> Rat { Rat::from_f64(x) }
fn ordered(b:[f64;2]) -> bool { b[0].is_finite() && b[1].is_finite() && b[0]<=b[1] }
fn display(b:&Span) -> LeadCouponBand { LeadCouponBand {lower:b[0].bracket(),upper:b[1].bracket()} }
fn overlaps(a:&Span,b:&Span)->bool {a[0]<=b[1] && b[0]<=a[1]}

#[derive(Clone,Debug)]
struct Line { a:Rat, b:Rat } // a + b*u
impl Line {
    fn at(&self,u:&Rat)->Rat {self.a.add(&self.b.mul(u))}
    fn sub(&self,x:&Self)->Self {Self{a:self.a.sub(&x.a), b:self.b.sub(&x.b)}}
    fn scale(&self,h:&Rat)->Self {Self{a:self.a.mul(h),b:self.b.mul(h)}}
    fn plus(&self,h:&Rat)->Self {Self{a:self.a.add(h),b:self.b.clone()}}
    fn root(&self)->Option<Rat> {
        (self.b.sign()!=Ordering::Equal).then(||neg(&self.a).div(&self.b))
    }
}
#[derive(Clone,Debug)]
struct Point { x:Line,y:Rat }
fn coord(copies:u32,i:&Rat)->Line {
    if copies==1 { Line{a:i.clone(),b:z()} }
    else { Line{a:z(),b:i.div(&Rat::from_i64(i64::from(copies)))} }
}
fn drop_v(r:&Rat,k:&Rat,i:&Rat)->Rat { i.mul(&r.add(&k.mul(i).mul(i))) }

// Intersect a closed span with a+b*u <= 0. Equality and singleton spans survive.
fn cut(mut s:Span,h:&Line)->Option<Span>{
    match h.b.sign() {
        Ordering::Equal=>return (h.a.sign()!=Ordering::Greater).then_some(s),
        Ordering::Greater=>s[1]=s[1].clone().min(h.root().unwrap()),
        Ordering::Less=>s[0]=s[0].clone().max(h.root().unwrap()),
    }
    (s[0]<=s[1]).then_some(s)
}

fn merge(mut spans:Vec<Span>)->Vec<Span>{
    spans.sort();
    let mut out:Vec<Span>=Vec::new();
    for s in spans {
        if let Some(t)=out.last_mut() {
            if s[0]<=t[1] {t[1]=t[1].clone().max(s[1].clone());continue;}
        }
        out.push(s);
    }
    out
}

fn oriented(s:Span,dx:&Line,dy:&Rat,sl:&Span)->Option<Span>{
    let h=cut(s,&dx.scale(&Rat::from_i64(-1)))?; // dx >= 0
    let h=cut(h,&dx.scale(&sl[0]).plus(&neg(dy)))?; // s*dx <= dy
    cut(h,&dx.scale(&neg(&sl[1])).plus(dy)) // dy <= t*dx
}

fn full_domain(x:&Line,prior:&Span,domain:&Span)->bool {
    prior.iter().all(|u|{let v=x.at(u); domain[0]<=v && v<=domain[1]})
}

#[derive(Clone,Debug)]
pub struct CommonGainFit {
    pub status: CommonGainStatus,
    pub reason: &'static str,
    u: Vec<Span>, points:Vec<Point>, slope:Span, domain:Span, r:Rat, k:Rat,
}

/// Calibrate one shared gain from raw reference and parallel terminal reads.
/// All declared currents must have reference-domain support over the full
/// external gain prior, not just over the part which happens to fit labels.
pub fn fit_common_gain(spec:&CommonGainSpec,reads:&[CommonGainRead])->Result<CommonGainFit,String>{
    if reads.is_empty() || reads.len()>32 || !reads.iter().any(|p|p.copies==1)
        || !reads.iter().any(|p|p.copies>1) {
        return Err("need 1..32 exact terminal records including a single and an array".into());
    }
    if !ordered(spec.mean_gain) || spec.mean_gain[0]<=0. || !ordered(spec.inverse_slope_v_per_a)
        || !ordered(spec.reference_domain_a) || !spec.r_ohm.is_finite() || spec.r_ohm<0.
        || !spec.k_v_per_a3.is_finite() || spec.k_v_per_a3<0. {
        return Err("invalid fixed lead, mean gain, slope or reference domain".into());
    }
    let (r,k)=(f(spec.r_ohm),f(spec.k_v_per_a3));
    let gain=spec.mean_gain.map(f);
    let prior=[reciprocal(&gain[1]),reciprocal(&gain[0])];
    let mut pts=Vec::with_capacity(reads.len());
    for read in reads {
        if read.copies==0 || !read.total_current_a.is_finite() || !read.terminal_v.is_finite(){
            return Err("need positive multiplicity and finite achieved current/voltage".into());
        }
        let i=f(read.total_current_a);
        pts.push(Point{x:coord(read.copies,&i),y:f(read.terminal_v).sub(&drop_v(&r,&k,&i))});
    }
    let mut fit=CommonGainFit{status:CommonGainStatus::Hold, reason:"common_gain_or_local_law_unqualified",
        u:vec![], points:pts, slope:spec.inverse_slope_v_per_a.map(f),domain:spec.reference_domain_a.map(f),r,k};
    if !spec.qualified{return Ok(fit);}
    if !fit.points.iter().all(|p|full_domain(&p.x,&prior,&fit.domain)){
        fit.reason="reference_domain_does_not_cover_full_external_gain_prior"; return Ok(fit);
    }
    let mut support=vec![prior];
    for (j,b) in fit.points.iter().enumerate(){
        for a in &fit.points[..j] {
            let dx=b.x.sub(&a.x); let dy=b.y.sub(&a.y);
            let rev=dx.scale(&Rat::from_i64(-1)); let dy_rev=neg(&dy);
            let mut next=Vec::new();
            for s in support {
                if let Some(x)=oriented(s.clone(),&dx,&dy,&fit.slope){next.push(x);}
                if let Some(x)=oriented(s,&rev,&dy_rev,&fit.slope){next.push(x);}
            }
            support=merge(next);
            if support.is_empty(){
                fit.status=CommonGainStatus::Incompatible;
                fit.reason="no_common_gain_and_single_source_curve";
                return Ok(fit);
            }
        }
    }
    fit.u=support; fit.status=CommonGainStatus::Feasible;
    fit.reason="attained_common_gain_and_piecewise_linear_local_curve"; Ok(fit)
}

// Return (negative, ordinary continued fraction of magnitude), writing every
// nonnegative integer coefficient in base two, no binary64 approximation.
fn cf(q:&Rat)->(bool,Vec<String>){
    let negative=q.sign()==Ordering::Less;
    let mut x=if negative {neg(q)} else {q.clone()};
    let mut terms=Vec::new();
    loop {
        let mut bits=Vec::new();let mut p=one();
        while p<=x {bits.push(p.clone());p=p.add(&p);}
        let mut v=String::new();
        for w in bits.iter().rev(){if &x>=w {x=x.sub(w);v.push('1');} else {v.push('0');}}
        if v.is_empty(){v.push('0');}
        terms.push(v);
        if x==z(){return (negative,terms);}
        x=reciprocal(&x);
    }
}

impl CommonGainFit {
    /// Closed components in increasing g (not 1/g). Endpoints are directed
    /// binary64 brackets, not tolerances, and gaps must not be filled.
    pub fn gain_support(&self)->Vec<LeadCouponBand>{
        self.u.iter().rev().map(|s|display(&[reciprocal(&s[1]),reciprocal(&s[0])])).collect()
    }
    pub fn gain_endpoint_cf(&self,component:usize,end:usize)->Option<(bool,Vec<String>)>{
        if end>1{return None;}
        let i=self.u.len().checked_sub(1)?.checked_sub(component)?;
        Some(cf(&reciprocal(&self.u[i][1-end])))
    }
    /// Test an independent positive hard gain interval; no inference is made
    /// from unavailable or already contradictory calibrations.
    pub fn allows_gain(&self,band:[f64;2])->Result<Option<bool>,String>{
        if !ordered(band)||band[0]<=0. {return Err("finite positive ordered gain interval required".into());}
        let u=[reciprocal(&f(band[1])),reciprocal(&f(band[0]))];
        Ok((self.status==CommonGainStatus::Feasible).then(||self.u.iter().any(|s|overlaps(s,&u))))
    }

    /// Predict BEFORE the new terminal voltage is available. The same branch,
    /// common gain, fixed lead, and external qualifications must cover the new
    /// multiplicity and total current. No projection beyond the certified
    /// domain: if even one feasible gain would leave it, return HOLD.
    pub fn predict_voltage(&self,copies:u32,total_current_a:f64)->Result<CommonGainPrediction,String>{
        if copies==0||!total_current_a.is_finite(){return Err("invalid multiplicity or total current".into());}
        let mut out=CommonGainPrediction{status:self.status,reason:self.reason,parts:Vec::new()};
        if self.status!=CommonGainStatus::Feasible {return Ok(out);}
        let i=f(total_current_a);
        let x=coord(copies,&i);let h=drop_v(&self.r,&self.k,&i);
        let shifts:Vec<_>=self.points.iter().map(|p|x.sub(&p.x)).collect();
        if self.u.iter().any(|s|!full_domain(&x,s,&self.domain)){
            out.status=CommonGainStatus::Hold;out.reason="new_reference_current_outside_certified_domain";
            return Ok(out);
        }
        for s in &self.u {
            let mut edges=vec![s[0].clone(),s[1].clone()];
            for d in &shifts {if let Some(a)=d.root(){if s[0]<a&&a<s[1]{edges.push(a);}}}
            edges.sort();edges.dedup();
            // Include a collapsed parameter component once, not zero times.
            if edges.len()==1 {edges.push(edges[0].clone());}
            for w in edges.windows(2) {
                let cell=[w[0].clone(),w[1].clone()];
                let u=cell[0].add(&cell[1]).div(&Rat::from_i64(2));
                let mut lo=Vec::new();let mut hi=Vec::new();
                for (d,p) in shifts.iter().zip(&self.points){
                    let j=usize::from(d.at(&u).sign()==Ordering::Less);
                    let y=p.y.add(&h);
                    lo.push(d.scale(&self.slope[j]).plus(&y));
                    hi.push(d.scale(&self.slope[1-j]).plus(&y));
                }
                let (l,ul)=extremum(&lo,&cell,true);
                let (v,uv)=extremum(&hi,&cell,false);
                out.parts.push(Part{voltage:[l,v],u:[ul,uv]});
            }
        }
        out.parts.sort_by(|a,b|a.voltage.cmp(&b.voltage));
        let mut joined:Vec<Part>=Vec::new();
        for p in out.parts {
            if let Some(t)=joined.last_mut(){
                if p.voltage[0]<=t.voltage[1]{
                    if p.voltage[1]>t.voltage[1]{ t.voltage[1]=p.voltage[1].clone();t.u[1]=p.u[1].clone(); }
                    continue;
                }
            }
            joined.push(p);
        }
        out.parts=joined;out.reason="sharp_attainable_terminal_voltage_components";
        Ok(out)
    }
}

// Minimize maximum lower line, or maximize minimum upper line. Restrict each
// affine line in turn to the closed subset where it is active. On that subset
// extremizing it needs only the endpoints. This includes interior envelope
// kinks, lower-dimensional cells and ties. At each u training feasibility
// guarantees lo(u)<=hi(u); each cell's feasible (u,V) strip is a convex
// polygon, hence its voltage projection is the full attained interval.
fn extremum(lines:&[Line],cell:&Span,lower:bool)->(Rat,Rat){
    let mut best:Option<(Rat,Rat)>=None;
    for (j,a) in lines.iter().enumerate(){
        let mut span=Some(cell.clone());
        for (k,b) in lines.iter().enumerate(){
            if j==k{continue;}
            let d=if lower{b.sub(a)}else{a.sub(b)};
            span=span.and_then(|s|cut(s,&d));
            if span.is_none(){break;}
        }
        if let Some(s)=span {
            for u in s {
                let v=a.at(&u);
                if best.as_ref().map_or(true,|(w,_)|if lower{v<*w}else{v>*w}){best=Some((v,u));}
            }
        }
    }
    best.expect("one active affine line on a nonempty closed parameter cell")
}

#[derive(Clone,Debug)]
struct Part {voltage:Span, u:Span}
#[derive(Clone,Debug)]
pub struct CommonGainPrediction{
    pub status:CommonGainStatus,
    pub reason:&'static str,
    parts:Vec<Part>,
}
impl CommonGainPrediction{
    /// Non-overlapping attained closed terminal-voltage intervals, never one
    /// silently stitched envelope across different possible gains.
    pub fn voltage_support(&self)->Vec<LeadCouponBand>{
        self.parts.iter().map(|p|display(&p.voltage)).collect()
    }
    pub fn endpoint_cf(&self,component:usize,end:usize)->Option<(bool,Vec<String>)>{
        Some(cf(self.parts.get(component)?.voltage.get(end)?))
    }
    /// A gain attaining the named endpoint; append that exact voltage to the
    /// observations at this gain and linearly join sorted reference points.
    pub fn witness_gain_cf(&self,component:usize,end:usize)->Option<(bool,Vec<String>)>{
        Some(cf(&reciprocal(self.parts.get(component)?.u.get(end)?)))
    }
    pub fn score(&self,observed_v:[f64;2])->Result<Option<bool>,String>{
        if !ordered(observed_v){return Err("finite ordered held voltage interval required".into());}
        let v=observed_v.map(f);
        Ok((self.status==CommonGainStatus::Feasible).then(||self.parts.iter().any(|p|overlaps(&p.voltage,&v))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use CommonGainStatus::*;
    fn spec(s:[f64;2])->CommonGainSpec {
        CommonGainSpec{r_ohm:0.,k_v_per_a3:0.,mean_gain:[0.5,2.],inverse_slope_v_per_a:s,
            reference_domain_a:[-32.,32.],qualified:true}
    }
    fn row(m:u32,i:f64,v:f64)->CommonGainRead{CommonGainRead {copies:m,total_current_a:i,terminal_v:v}}
    fn rational(a:i64,b:i64)->Rat{Rat::from_i64(a).div(&Rat::from_i64(b))}
    fn assert_closed(p:&CommonGainPrediction,s:&[(f64,f64)]){
        assert_eq!(p.status,Feasible);
        assert_eq!(p.voltage_support().len(),s.len());
        for (d,&(l,h)) in p.voltage_support().iter().zip(s) {
            assert_eq!(d.lower,[Some(l);2]);assert_eq!(d.upper,[Some(h);2]);
        }
    }

    #[test]
    fn exact_nondyadic_gain_and_voltage_need_not_contain_their_printed_float() {
        let mut s=spec([1.,1.]);s.r_ohm=0.25;s.k_v_per_a3=0.0625;
        let reads=[row(1,1.,1.3125),row(2,10.,68.)];
        let a=fit_common_gain(&s,&reads).unwrap();
        assert_eq!(a.status,Feasible);
        assert_eq!(a.u,[[rational(3,5),rational(3,5)]]);
        assert_eq!(a.gain_endpoint_cf(0,0),Some(cf(&rational(5,3))));
        assert_eq!(a.gain_endpoint_cf(0,2),None);assert_eq!(a.gain_endpoint_cf(3,0),None);
        assert_eq!(a.allows_gain([5./3.;2]).unwrap(),Some(false));
        let gb=a.gain_support()[0].lower.map(Option::unwrap);
        assert_eq!(a.allows_gain(gb).unwrap(),Some(true));
        // H(12)=111, reference-equivalent current 12/5; V=567/5.
        let p=a.predict_voltage(3,12.).unwrap();
        assert_eq!(p.endpoint_cf(0,0),Some(cf(&rational(567,5))));
        assert_eq!(p.witness_gain_cf(0,1),Some(cf(&rational(5,3))));
        assert_eq!(p.score([567./5.;2]).unwrap(),Some(false));
        let b=p.voltage_support()[0].upper.map(Option::unwrap);
        assert_eq!(p.score(b).unwrap(),Some(true));
    }

    #[test]
    fn common_bias_gain_rejects_individually_attainable_mixtures() {
        let s=spec([1.,1.]);let mut passed=0;let mut incompatible=0;
        for i in [-2.,-1.,1.,2.] {for j in [-3.,-2.,1.] {
            for u in [0.5,0.75,1.,1.25,1.5] {for v in [0.5,0.75,1.,1.25,1.5] {
                let a=row(2,2.*i,i*u);let b=row(3,3.*j,j*v);let single=row(1,0.,0.);
                assert_eq!(fit_common_gain(&s,&[single,a]).unwrap().status,Feasible);
                assert_eq!(fit_common_gain(&s,&[single,b]).unwrap().status,Feasible);
                let fit=fit_common_gain(&s,&[single,a,b]).unwrap();
                if u==v{assert_eq!(fit.status,Feasible);passed+=1;}
                else {assert_eq!(fit.status,Incompatible);incompatible+=1;}
            }}
        }}
        assert_eq!((passed,incompatible),(60,240));
    }

    #[test]
    fn sharing_one_gain_also_requires_one_local_curve_not_only_pointwise_gaps(){
        let mut s=spec([0.,1.]);s.mean_gain=[1.,1.];
        let single=row(1,0.,0.);let a=row(2,2.,1.);let b=row(2,4.,0.);
        for point in [a,b]{
            assert_eq!(fit_common_gain(&s,&[single,point]).unwrap().allows_gain([1.,1.]).unwrap(),Some(true));
        }
        assert_eq!(fit_common_gain(&s,&[a,single,b]).unwrap().status,Incompatible);
        let f0=fit_common_gain(&s,&[a,single]).unwrap();
        assert_closed(&f0.predict_voltage(2,4.).unwrap(),&[(1.,2.)]);
    }

    #[test]
    fn gain_and_voltage_support_can_both_be_disconnected(){
        let s=spec([-1.,1.]);
        let r=[row(1,-4.,-4.),row(1,-1.,-1.),row(1,1.,0.),row(2,2.,0.25)];
        let a=fit_common_gain(&s,&r).unwrap();assert_eq!(a.status,Feasible);
        assert_eq!(a.u,[[rational(1,2),rational(3,4)],[rational(5,4),rational(2,1)]]);
        assert_eq!(a.gain_endpoint_cf(0,1),Some(cf(&rational(4,5))));
        assert_eq!(a.gain_endpoint_cf(1,0),Some(cf(&rational(4,3))));
        assert_eq!(a.allows_gain([1.,1.]).unwrap(),Some(false));
        let p=a.predict_voltage(2,-4.).unwrap();
        assert_closed(&p,&[(-4.,-2.5),(-1.5,-1.)]);
        assert_eq!(p.score([-2.,-2.]).unwrap(),Some(false));
        assert_eq!(p.score([-2.5,-2.]).unwrap(),Some(true));
        assert_eq!(p.score([-2.,-1.5]).unwrap(),Some(true));
        assert_eq!(p.witness_gain_cf(0,1),Some(cf(&rational(4,5))));
        assert_eq!(p.witness_gain_cf(1,0),Some(cf(&rational(4,3))));
    }

    #[test]
    fn interior_gain_required_for_the_extreme_delayed_voltage(){
        let s=spec([-1.,1.]);
        let r=[row(1,0.,0.),row(1,2.,0.),row(2,0.,0.)];
        let a=fit_common_gain(&s,&r).unwrap();let p=a.predict_voltage(2,2.).unwrap();
        assert_closed(&p,&[(-1.,1.)]);
        for end in 0..=1 {assert_eq!(p.witness_gain_cf(0,end),Some(cf(&one())));}
        for (g,h) in [(0.5,0.),(2.,0.5)] {
            let mut t=s;t.mean_gain=[g;2];
            let b=fit_common_gain(&t,&r).unwrap().predict_voltage(2,2.).unwrap();
            assert_closed(&b,&[(-h,h)]);
        }
    }

    #[test]
    fn qualification_ties_outside_domain_and_malformed_inputs(){
        let mut s=spec([-1.,1.]);let rows=[row(1,0.,0.),row(2,0.,1.)];
        let bad=fit_common_gain(&s,&rows).unwrap();assert_eq!(bad.status,Incompatible);
        assert_eq!(bad.predict_voltage(2,1.).unwrap().score([1.,1.]).unwrap(),None);
        s.qualified=false;assert_eq!(fit_common_gain(&s,&rows).unwrap().status,Hold);
        let r=[row(1,0.,0.),row(2,2.,1.)];s.qualified=true;s.reference_domain_a=[0.,1.];
        // Some compatible gains would remain after pruning; no culling by data gaps.
        assert_eq!(fit_common_gain(&s,&r).unwrap().status,Hold);
        s.reference_domain_a=[0.,2.];let f=fit_common_gain(&s,&r).unwrap();
        assert_eq!(f.status,Feasible);assert_eq!(f.predict_voltage(2,6.).unwrap().status,Hold);
        assert!(f.predict_voltage(0,0.).is_err());assert!(f.allows_gain([-1.,1.]).is_err());
        assert!(fit_common_gain(&s,&[row(0,0.,0.),r[0],r[1]]).is_err());
        assert!(fit_common_gain(&s,&[row(1,0.,f64::NAN),r[1]]).is_err());
        assert!(fit_common_gain(&s,&[r[1]]).is_err());
        s.mean_gain=[0.,1.];assert!(fit_common_gain(&s,&r).is_err());
    }

    // Independent integer event oracle for exact voltages (zero lead):
    // try all rational coordinate and slope-equality events plus prior ends,
    // and validate by sorting and checking only adjacent slopes with integer
    // cross products. If a feasible closed component exists, an endpoint
    // occurs at an event; this is not a uniform grid approximation.
    #[derive(Clone,Copy)]
    struct P(i64,i64,i64); // (fixed_part,coefficient_of_u,voltage)
    fn oracle(points:&[P],a:i64,b:i64)->bool{
        let mut events=vec![(1_i64,2_i64),(2,1)];
        let mut push=|mut p:i64,mut q:i64|{
            if q<0{p=-p;q=-q;}
            if q>0&&2*p>=q&&p<=2*q{events.push((p,q));}
        };
        for (i,&P(c,d,y)) in points.iter().enumerate(){for &P(e,f,v) in &points[..i]{
            push(e-c,d-f);
            for h in [a,b]{push(y-v-h*(c-e),h*(d-f));}
        }}
        events.into_iter().any(|(p,q)|{
            let mut knots:Vec<_>=points.iter().map(|&P(c,d,y)|(c*q+d*p,y)).collect();
            knots.sort();
            knots.windows(2).all(|v|{
                let dx=v[1].0-v[0].0;let dy=q*(v[1].1-v[0].1);
                a*dx<=dy&&dy<=b*dx
            })
        })
    }
    #[test]
    fn prediction_replays_independent_integer_events_not_just_sampled_gains(){
        let mut accepted=0;let mut rejected=0;let mut calibrations=0;
        for (a,b) in [(-2,1),(-1,2),(0,2),(-2,0)] {
            for y in -2..=2 { for w in -2..=2 {
                let base=[P(-2,0,-1),P(0,1,y),P(2,0,w)];
                let raw=[row(1,-2.,-1.),row(2,2.,y as f64),row(1,2.,w as f64)];
                let t=fit_common_gain(&spec([a as f64,b as f64]),&raw).unwrap();
                assert_eq!(t.status==Feasible,oracle(&base,a,b));
                if t.status!=Feasible{continue;}
                calibrations+=1;
                for q in [-2_i64,1,2,3]{
                    let pred=t.predict_voltage(3,(q*3) as f64).unwrap();
                    for v in -5..=5 {
                        let mut all=base.to_vec();all.push(P(0,q,v));
                        let truth=oracle(&all,a,b);
                        assert_eq!(pred.score([v as f64;2]).unwrap(),Some(truth));
                        if truth{accepted+=1;}else{rejected+=1;}
                    }
                }
            }}
        }
        assert!(calibrations>30 && accepted>250 && rejected>500);
    }
}
