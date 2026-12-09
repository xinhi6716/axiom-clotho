//! At an independently acquired fourth square's exact DC terminal read, condition
//! three derivative-bounded source traces and forecast a truly unmeasured fifth.
//! All five drawn sides are distinct. At common local voltage ξ=V−H(I) current
//! is quadratic in side. H(i)=r i+κ i³ is independently known on a signed
//! current aperture. A matched fourth port pair determines *its own* ξ;
//! candidate fifth current i must instead be checked at ξ=V_fifth−H(i).
//!
//! At two chosen local coordinates each source has a rectangle of attainable
//! currents, cut by a difference strip when both coordinates share an open
//! slope-bounded cell. Linear interpolation through all sorted actual and query
//! knots constructs a witness. Slicing the three weighted polygons at the one
//! fourth current is a one-constraint separable concave allocation (see below).
//! The possible fifth currents at each fixed local ξ form a closed interval.
//! Under a sufficient signed derivative gate every admissible fifth curve is
//! nondecreasing; hence its port voltage is strictly increasing in ξ. The fixed
//! calibration class is convex and uniformly Lipschitz on its single component,
//! so each pointwise extremum is attained, both envelopes are continuous and
//! monotone, and intermediate currents at that port are attainable. Scores at
//! different voltages are marginal, not one joint trajectory certificate.

use crate::iv_forest_rational::Rat;
use crate::iv_square_port_derivative::{DerivativePoint, DerivativeStatus, DerivativeSweep};
use std::cmp::Ordering;

type Band = [Rat; 2];
fn r(v:f64)->Rat { Rat::from_f64(v) }
fn n(v:i64)->Rat { Rat::from_i64(v) }
fn neg(v:&Rat)->Rat { n(0).sub(v) }
fn valid(b:[f64;2])->bool { b[0].is_finite() && b[1].is_finite() && b[0]<=b[1] }
fn ord(a:Rat,b:Rat)->Band { if a<=b {[a,b]} else {[b,a]} }
fn weights(s:&[Rat;3], target:&Rat)->[Rat;3] {
    std::array::from_fn(|j| {
        let a=&s[(j+1)%3];let b=&s[(j+2)%3];
        target.sub(a).mul(&target.sub(b)).div(&s[j].sub(a).mul(&s[j].sub(b)))
    })
}

#[derive(Clone,Debug)]
struct Lead { linear:Rat, cubic:Rat }
impl Lead {
    fn drop(&self,i:&Rat)->Rat {self.linear.mul(i).add(&self.cubic.mul(i).mul(i).mul(i))}
    fn is_zero(&self)->bool {self.linear.sign()==Ordering::Equal && self.cubic.sign()==Ordering::Equal}
}
#[derive(Clone,Debug)]
struct Trace { x:Vec<Rat>, y:Vec<Rat>, slope:Vec<Option<Band>> }
impl Trace {
    // The admission cap is universal, not a clipping of an excursion.
    fn build(s:&DerivativeSweep,lead:&Lead,range:&Band)->Result<Self,(DerivativeStatus,&'static str)> {
        use DerivativeStatus::{Hold,Incompatible};
        let mut y:Vec<_>=s.current_a.iter().copied().map(r).collect();
        if y.iter().any(|i| i < &range[0] || i > &range[1]) {
            return Err((Hold,"source_read_outside_signed_current_aperture"));
        }
        let mut x:Vec<_>=s.port_v.iter().zip(&y).map(|(&v,i)|r(v).sub(&lead.drop(i))).collect();
        let mut slope:Vec<_>=s.slope_bounds.iter().map(|b|b.map(|z|z.map(r))).collect();
        if x.len()>1 && x[0]>x[1] { x.reverse(); y.reverse(); slope.reverse(); }
        if x.windows(2).any(|p|p[0]>=p[1]) {
            return Err((Hold,"source_turn_or_duplicate_registered_voltage"));
        }
        for (j,e) in slope.iter_mut().enumerate() {
            let Some(s)=e else {continue};
            let dx=x[j+1].sub(&x[j]); let dy=y[j+1].sub(&y[j]);
            let lo=s[0].mul(&dx);let hi=s[1].mul(&dx);
            if dy<lo || dy>hi {return Err((Incompatible,"source_secant_outside_hard_derivative_bounds"));}
            if dy==lo || dy==hi {let g=dy.div(&dx); *s=[g.clone(),g];}
            else if s[0].sign()==Ordering::Less && s[1].sign()==Ordering::Greater {
                // Left/right affine cones attain their extrema at the two kinks.
                let width=s[1].sub(&s[0]);
                let min=y[j].add(&s[0].mul(&hi.sub(&dy).div(&width)));
                let max=y[j].add(&s[1].mul(&dy.sub(&lo).div(&width)));
                if min<range[0] || max>range[1] {
                    return Err((Hold,"source_excursion_outside_signed_current_aperture"));
                }
            }
        }
        Ok(Self{x,y,slope})
    }
    /// Exact marginal and strict interior cell ID (none when this is a fixed knot).
    fn at(&self,x:&Rat)->Option<(Band,Option<usize>)> {
        match self.x.binary_search(x) {
            Ok(j)=>Some(([self.y[j].clone(),self.y[j].clone()],None)),
            Err(j) if j>0 && j<self.x.len()=>{
                let k=j-1;let s=self.slope[k].as_ref()?;
                let left=x.sub(&self.x[k]);let right=self.x[j].sub(x);
                Some(([self.y[k].add(&s[0].mul(&left)).max(self.y[j].sub(&s[1].mul(&right))),
                       self.y[k].add(&s[1].mul(&left)).min(self.y[j].sub(&s[0].mul(&right)))],Some(k)))
            }
            _=>None,
        }
    }
    fn component(&self,x:&Rat)->Option<Band> {
        let (mut a,mut b)=match self.x.binary_search(x) {
            Ok(j)=>(j,j),
            Err(j) if j>0 && j<self.x.len() && self.slope[j-1].is_some()=>(j-1,j),
            _=>return None,
        };
        while a>0 && self.slope[a-1].is_some(){a-=1;}
        while b+1<self.x.len() && self.slope[b].is_some(){b+=1;}
        Some([self.x[a].clone(),self.x[b].clone()])
    }
    fn slope_right(&self,x:&Rat)->Option<&Band> {
        let j=match self.x.binary_search(x){Ok(j)=>j,Err(j)=>j.checked_sub(1)?};
        self.slope.get(j)?.as_ref()
    }
}

#[derive(Clone,Debug)]
struct Axis { t:Trace, a:Rat, b:Rat, u:Band, ccell:Option<usize> }
#[derive(Clone,Debug)]
struct Model { axis:Vec<Axis>, lead:Lead, xc:Rat, ic:Rat, domain:Band }
#[derive(Clone)]
struct Slice { a:Rat,b:Rat,u:Band,v:Band,diff:Option<Band> }

impl Model {
    fn slices(&self,x:&Rat)->Vec<Slice> {
        self.axis.iter().map(|axis|{
            let (v,cell)=axis.t.at(x).expect("inside verified common component");
            let diff=match (cell,axis.ccell) {
                (Some(j),Some(k)) if j==k=>{
                    let slope=axis.t.slope[j].as_ref().expect("qualified shared cell");
                    let dx=x.sub(&self.xc); Some(ord(slope[0].mul(&dx),slope[1].mul(&dx)))
                }
                _=>None,
            };
            Slice{a:axis.a.clone(),b:axis.b.clone(),u:axis.u.clone(),v,diff}
        }).collect()
    }

    /// Maximize sign*Σ b v given Σ a u=ic. A polygon at fixed u permits
    /// lower=max(vlo,u+dlo), upper=min(vhi,u+dhi), or just the marginal
    /// if a measured knot separates coordinates. The signed upper objective
    /// on z=a*u is a concave polyline with at most two segments. Sorting all
    /// segment slopes therefore solves this bounded resource allocation
    /// exactly (ties can be assigned in source order with identical value).
    fn support(&self,sl:&[Slice],up:bool)->Rat {
        let mut value=n(0);let mut budget=self.ic.clone();
        let mut pieces=Vec::<(Rat,Rat)>::with_capacity(6);
        for s in sl {
            let w=if up {s.b.clone()} else {neg(&s.b)};
            let high=w.sign()==Ordering::Greater;
            let i=usize::from(high);
            let val=|u:&Rat|{
                let v=if let Some(d)=&s.diff {
                    let shifted=u.add(&d[i]);
                    if high {s.v[i].clone().min(shifted)} else {s.v[i].clone().max(shifted)}
                } else {s.v[i].clone()};
                w.mul(&v)
            };
            let mut us=vec![s.u[0].clone()];
            if let Some(d)=&s.diff {
                let kink=s.v[i].sub(&d[i]);
                if s.u[0]<kink && kink<s.u[1] {us.push(kink);}
            }
            if s.u[0]!=s.u[1] {us.push(s.u[1].clone());}
            if s.a.sign()==Ordering::Less {us.reverse();}
            let mut z=s.a.mul(&us[0]);let mut y=val(&us[0]);
            budget=budget.sub(&z);value=value.add(&y);
            for u in &us[1..] {
                let nz=s.a.mul(u);let ny=val(u);let width=nz.sub(&z);
                pieces.push((ny.sub(&y).div(&width),width));z=nz;y=ny;
            }
        }
        pieces.sort_by(|a,b|b.0.cmp(&a.0));
        for (slope,width) in pieces {
            if budget.sign()==Ordering::Equal {break;}
            let used=width.min(budget.clone());value=value.add(&slope.mul(&used));budget=budget.sub(&used);
        }
        debug_assert_eq!(budget.sign(),Ordering::Equal);
        value
    }
    fn band(&self,x:&Rat)->Band {
        let s=self.slices(x);[neg(&self.support(&s,false)),self.support(&s,true)]
    }
    /// Sign(test current − true lower/upper endpoint at an actual terminal V).
    fn compare(&self,q:&Rat,i:&Rat,up:bool)->Ordering {
        let x=q.sub(&self.lead.drop(i));
        if x<self.domain[0] {return Ordering::Greater;}
        if x>self.domain[1] {return Ordering::Less;}
        let s=self.slices(&x);let value=self.support(&s,up);
        if up {i.cmp(&value)} else {i.cmp(&neg(&value))}
    }
    fn bracket(&self,q:&Rat,up:bool,grid:&[(Rat,Band)],depth:usize)->Band {
        if self.lead.is_zero() {let v=self.band(q)[usize::from(up)].clone();return [v.clone(),v];}
        let j=usize::from(up);
        let port=|(x,band):&(Rat,Band)|x.add(&self.lead.drop(&band[j]));
        let k=match grid.binary_search_by(|p|port(p).cmp(q)) {
            Ok(k)=>{let v=grid[k].1[j].clone();return [v.clone(),v];}
            Err(k)=>k,
        };
        let mut lo=grid[k-1].1[j].clone();let mut hi=grid[k].1[j].clone();
        if lo==hi {return [lo,hi];}
        let (xa,ia)=(&grid[k-1].0,&lo);let (xb,ib)=(&grid[k].0,&hi);
        if self.lead.cubic.sign()==Ordering::Equal {
            // On an affine active face this secant candidate is exact; always
            // verify against the original moving-coordinate polygon before use.
            let slope=ib.sub(ia).div(&xb.sub(xa));
            let trial=ia.add(&slope.mul(&q.sub(xa))).div(&n(1).add(&slope.mul(&self.lead.linear)));
            match self.compare(q,&trial,up){
                Ordering::Equal=>return [trial.clone(),trial],
                Ordering::Less=>lo=lo.max(trial),
                Ordering::Greater=>hi=hi.min(trial),
            }
        }
        for _ in 0..depth {
            let mid=lo.add(&hi).div(&n(2));
            match self.compare(q,&mid,up) {
                Ordering::Less=>lo=mid,Ordering::Greater=>hi=mid,
                Ordering::Equal=>return [mid.clone(),mid],
            }
        }
        [lo,hi]
    }
}

#[derive(Clone,Debug)]
pub struct FourthForecast {
    pub status:DerivativeStatus,
    pub reason:&'static str,
    pub points:Vec<DerivativePoint>,
    model:Option<Model>,
    // Public display is deliberately not trusted by the frozen scorer.
    issued:Vec<Option<Rat>>,
}
impl FourthForecast {
    fn empty(st:DerivativeStatus,reason:&'static str,q:&[f64])->Self {
        Self{status:st,reason,points:q.iter().map(|&v|DerivativePoint{port_v:v,current_a:None,reason}).collect(),
             model:None,issued:vec![None;q.len()]}
    }
    /// Exact marginal intersection (not containment) with a closed measured
    /// band; missing support -> None. Display precision never affects this.
    pub fn score_current_band(&self,index:usize,observed:[f64;2])->Result<Option<bool>,String> {
        if !valid(observed){return Err("held observation requires finite ordered bounds".into());}
        let q=self.issued.get(index).ok_or("index not in preissued fifth voltage roster")?;
        Ok(q.as_ref().map(|q|{
            let m=self.model.as_ref().expect("issued query has frozen model");
            m.compare(q,&r(observed[1]),false)!=Ordering::Less &&
            m.compare(q,&r(observed[0]),true)!=Ordering::Greater
        }))
    }
}

/// Static local-branch model with exact binary64 input semantics. The
/// qualification flag attests independent path/derivative bounds and a fourth
/// calibration of the same law/state/voltage plane, not a fifth target/proxy.
/// Conservative gates restrict inference to the connected common qualified
/// component containing the fourth read. Unknown endpoints are never bridged.
#[allow(clippy::too_many_arguments)]
pub fn forecast_square_dc_independent_fourth(
    sweeps:&[DerivativeSweep;3],calibration_side:f64,calibration_port_v:f64,
    calibration_current_a:f64,held_side:f64,query_port_v:&[f64],series_ohm:f64,
    lead_cubic:f64,qualified_current_a:[f64;2],assumptions_qualified:bool,
    max_bisections:usize,
)->Result<FourthForecast,String>{
    use DerivativeStatus::{Forecast,Hold,Incompatible};
    if max_bisections>128 || query_port_v.is_empty() || query_port_v.len()>128 ||
        !query_port_v.iter().all(|v|v.is_finite()) {
        return Err("require 1..128 finite preissued ports and at most 128 display bisections".into());
    }
    if query_port_v.len()>1 {
        let asc=query_port_v[0]<query_port_v[1];
        if query_port_v.windows(2).any(|v|if asc {v[0]>=v[1]}else{v[0]<=v[1]}) {
            return Err("fifth port raster must be strictly monotone".into());
        }
    }
    if ![calibration_port_v,calibration_current_a,series_ohm,lead_cubic].iter().all(|v|v.is_finite())
       || !valid(qualified_current_a){return Err("invalid calibration, lead or current aperture".into());}
    let sides=[sweeps[0].side,sweeps[1].side,sweeps[2].side,calibration_side,held_side];
    for (j,&v) in sides.iter().enumerate(){
        if !v.is_finite() || v<=0. || sides[..j].contains(&v){return Err("require five distinct positive finite drawn square sides".into());}
    }
    for s in sweeps {
        let k=s.current_a.len();
        if k==0 || k>512 || s.port_v.len()!=k || s.slope_bounds.len()!=k-1 ||
            !s.current_a.iter().chain(&s.port_v).all(|v|v.is_finite()) ||
            !s.slope_bounds.iter().flatten().copied().all(valid) {
            return Err("require 1..512 paired finite source knots and one ordered slope bound or explicit gap per edge".into());
        }
    }
    let empty=|st,reason|Ok(FourthForecast::empty(st,reason,query_port_v));
    if !assumptions_qualified{return empty(Hold,"independent_fourth_same_plane_geometry_or_static_derivative_law_unqualified");}
    if series_ohm<0. || lead_cubic<0. {return empty(Incompatible,"negative_passive_lead_coefficient");}
    let range=qualified_current_a.map(r);
    let ic=r(calibration_current_a);
    if ic<range[0] || ic>range[1]{return empty(Hold,"fourth_read_outside_signed_current_aperture");}
    let lead=Lead{linear:r(series_ohm),cubic:r(lead_cubic)};
    let xc=r(calibration_port_v).sub(&lead.drop(&ic));
    let src_sides=[r(sides[0]),r(sides[1]),r(sides[2])];
    let wc=weights(&src_sides,&r(calibration_side));let wh=weights(&src_sides,&r(held_side));
    let mut axis=Vec::with_capacity(3);let mut domain:Option<Band>=None;let mut allowed=[n(0),n(0)];
    for j in 0..3{
        let t=match Trace::build(&sweeps[j],&lead,&range){Ok(t)=>t,Err((st,why))=>return empty(st,why)};
        let Some(z)=t.component(&xc)else{return empty(Hold,"fourth_registered_voltage_not_on_common_qualified_support")};
        domain=Some(match domain{None=>z,Some([a,b])=>[a.max(z[0].clone()),b.min(z[1].clone())]});
        let (u,ccell)=t.at(&xc).expect("supported fourth coordinate");
        let span=ord(wc[j].mul(&u[0]),wc[j].mul(&u[1]));
        for k in 0..2{allowed[k]=allowed[k].add(&span[k]);}
        axis.push(Axis{t,a:wc[j].clone(),b:wh[j].clone(),u,ccell});
    }
    if ic<allowed[0] || ic>allowed[1] {return empty(Incompatible,"independent_fourth_read_outside_source_geometry_class");}
    let domain=domain.expect("three sources");
    let mut cuts=vec![domain[0].clone(),domain[1].clone(),xc.clone()];
    for a in &axis {cuts.extend(a.t.x.iter().filter(|x|*x>&domain[0]&&*x<&domain[1]).cloned());}
    cuts.sort();cuts.dedup();
    for x in cuts.iter().take(cuts.len()-1){
        let mut slope=n(0);
        for a in &axis{let s=a.t.slope_right(x).expect("connected qualification");let k=usize::from(a.b.sign()==Ordering::Less);
            slope=slope.add(&a.b.mul(&s[k]));}
        if slope.sign()==Ordering::Less {return empty(Hold,"held_fifth_monotonicity_not_certified");}
    }
    let m=Model{axis,lead,xc:xc.clone(),ic,domain};
    // Three anchors suffice; exact active face changes are evaluated at each
    // tentative current, not approximated by the line joining these anchors.
    let mut anchors=vec![m.domain[0].clone(),xc,m.domain[1].clone()];anchors.dedup();
    let grid:Vec<_>=anchors.into_iter().map(|x|{let b=m.band(&x);(x,b)}).collect();
    let (left,lb)=&grid[0];let (right,rb)=&grid[grid.len()-1];
    if lb[0]<range[0] || rb[1]>range[1] {return empty(Hold,"conditioned_fifth_component_exceeds_signed_current_aperture");}
    let qlo=left.add(&m.lead.drop(&lb[1]));let qhi=right.add(&m.lead.drop(&rb[0]));
    let mut out=FourthForecast::empty(Forecast,"all_ports_supported_after_independent_fourth_read",query_port_v);
    let mut hits=0;
    for (j,&v) in query_port_v.iter().enumerate(){
        let q=r(v);
        if q<qlo || q>qhi {out.points[j].reason="not_universally_supported_on_fourth_reference_component";continue;}
        let l=m.bracket(&q,false,&grid,max_bisections);let h=m.bracket(&q,true,&grid,max_bisections);
        out.points[j].current_a=Some([l[0].bracket()[0],h[1].bracket()[1]]);
        out.points[j].reason="attained_fourth_conditioned_fifth_marginal";out.issued[j]=Some(q);hits+=1;
    }
    if hits==0 {out.status=Hold;out.reason="no_universally_supported_fifth_port";}
    else if hits<query_port_v.len(){out.reason="partially_supported_fifth_ports";}
    out.model=Some(m);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fr(a:i64,b:i64)->Rat {n(a).div(&n(b))}
    fn lead(i:f64,rr:f64,k:f64)->f64 {rr*i+k*i*i*i}
    fn rec(rr:f64,k:f64,x:&[f64],bounds:&[Option<[f64;2]>])->[DerivativeSweep;3] {
        [1.,2.,4.].map(|side|DerivativeSweep{side,port_v:x.iter().map(|&i|i+lead(i,rr,k)).collect(),
                              current_a:x.to_vec(),slope_bounds:bounds.to_vec()})
    }
    fn fit(s:&[DerivativeSweep;3],c:[f64;2],q:&[f64],rr:f64,k:f64,d:usize)->FourthForecast {
        forecast_square_dc_independent_fourth(s,3.,c[0],c[1],2.5,q,rr,k,[-4.,4.],true,d).unwrap()
    }
    #[test]
    fn independent_fourth_makes_actual_fifth_port_threshold_decidable() {
        let s=rec(1.,0.,&[0.,1.],&[Some([0.5,1.5])]);
        let f=fit(&s,[1.,0.5],&[1.],1.,0.,60); assert_eq!(f.status,DerivativeStatus::Forecast);
        let m=f.model.as_ref().unwrap();assert_eq!(m.band(&fr(1,2)),[fr(13,32),fr(19,32)]);
        assert_eq!(m.compare(&n(1),&fr(17,40),false),Ordering::Equal);
        assert_eq!(m.compare(&n(1),&fr(23,40),true),Ordering::Equal);
        assert_eq!(f.points[0].current_a,Some([fr(17,40).bracket()[0],fr(23,40).bracket()[1]]));
        // The old unconditioned port interval is [4/11,7/11]. A fixed local
        // slice [13/32,19/32] is *also* not the new remote port answer.
        assert_eq!(f.score_current_band(0,[0.4;2]).unwrap(),Some(false));
        assert_eq!(f.score_current_band(0,[0.41;2]).unwrap(),Some(false));
        assert_eq!(f.score_current_band(0,[0.5;2]).unwrap(),Some(true));
        assert_eq!(f.score_current_band(0,[0.59;2]).unwrap(),Some(false));
    }
    #[test]
    fn cubic_root_uses_exact_sign_even_after_public_display_is_changed() {
        let (rr,k)=(0.5,0.25);
        let s=rec(rr,k,&[0.,1.],&[Some([0.5,1.5])]);let c=[0.5+lead(0.5,rr,k),0.5];
        let (lo,hi)=(13./32.,19./32.);let q=[lo,hi].map(|i|0.5+lead(i,rr,k));
        let mut f=fit(&s,c,&q,rr,k,0);
        assert_eq!(f.status,DerivativeStatus::Forecast);
        f.points[0].port_v=-91.;f.points[0].current_a=Some([Some(-9.0),Some(8.0)]);
        assert_eq!(f.score_current_band(0,[lo;2]).unwrap(),Some(true));
        assert_eq!(f.score_current_band(0,[f64::from_bits(lo.to_bits()-1);2]).unwrap(),Some(false));
        assert_eq!(f.score_current_band(1,[hi;2]).unwrap(),Some(true));
        assert_eq!(f.score_current_band(1,[f64::from_bits(hi.to_bits()+1);2]).unwrap(),Some(false));
    }
    #[test]
    fn fixed_knot_between_probes_removes_spurious_correlation() {
        let s=rec(0.,0.,&[0.,1.,2.],&[Some([0.5,1.5]);2]);
        let f=fit(&s,[0.5,0.5],&[0.5,1.,1.5],0.,0.,0);
        assert_eq!(f.points[0].current_a,Some([Some(13./32.),Some(19./32.)]));
        assert_eq!(f.points[1].current_a,Some([Some(1.);2]));
        assert_eq!(f.points[2].current_a,Some([Some(1.125),Some(1.875)]));
        let mut rev=s.clone();for x in &mut rev{x.current_a.reverse();x.port_v.reverse();x.slope_bounds.reverse();}
        let b=fit(&rev,[0.5,0.5],&[1.5,1.,0.5],0.,0.,0);
        assert!(f.points.iter().zip(b.points.iter().rev()).all(|(a,b)|a.current_a==b.current_a));
    }
    #[test]
    fn denied_gap_is_not_crossed_and_missing_support_is_not_incompatibility() {
        let s=rec(0.,0.,&[0.,1.,2.,3.],&[Some([0.5,1.5]),None,Some([0.5,1.5])]);
        let f=fit(&s,[0.5,0.5],&[0.5,1.5,2.5],0.,0.,0);
        assert_eq!(f.reason,"partially_supported_fifth_ports");
        assert_eq!(f.score_current_band(2,[-3.,3.]).unwrap(),None);
        assert_eq!(fit(&s,[1.5,1.5],&[0.5],0.,0.,10).status,DerivativeStatus::Hold);
        // Impossible compared at a truly supported local coordinate.
        assert_eq!(fit(&s,[0.5,2.5],&[0.5],0.,0.,10).status,DerivativeStatus::Incompatible);
    }
    #[test]
    fn exact_secant_saturation_and_signed_cubic_restore_a_single_curve(){
        let (rr,kk)=(0.5,0.25);let s=rec(rr,kk,&[-1.,0.,1.],&[Some([1.,2.]),Some([0.,1.])]);
        let currents=[-0.75,-0.25,0.,0.25,0.75];let q=currents.map(|i|i+lead(i,rr,kk));
        let f=fit(&s,[-0.5+lead(-0.5,rr,kk),-0.5],&q,rr,kk,0);
        assert_eq!(f.status,DerivativeStatus::Forecast);
        for (j,i) in currents.into_iter().enumerate(){
            assert_eq!(f.score_current_band(j,[i;2]).unwrap(),Some(true));
            assert_eq!(f.score_current_band(j,[i+1./1024.;2]).unwrap(),Some(false));
            assert_eq!(f.score_current_band(j,[i-1./1024.;2]).unwrap(),Some(false));
        }
    }
    #[test]
    fn rejects_invalid_provenance_ranges_and_insufficient_monotonicity() {
        let s=rec(0.,0.,&[0.,1.],&[Some([-1.,3.])]);
        assert_eq!(fit(&s,[0.5,0.5],&[0.5],0.,0.,32).reason,"held_fifth_monotonicity_not_certified");
        assert_eq!(forecast_square_dc_independent_fourth(&s,3.,0.5,0.5,2.5,&[0.5],0.,0.,[0.,1.],true,2).unwrap().reason,
                   "source_excursion_outside_signed_current_aperture");
        assert!(forecast_square_dc_independent_fourth(&s,2.5,0.5,0.5,2.5,&[0.5],0.,0.,[0.,1.],true,2).is_err());
        let bad=rec(0.,0.,&[0.,1.],&[Some([0.,0.5])]);
        assert_eq!(fit(&bad,[0.5,0.5],&[0.5],0.,0.,32).status,DerivativeStatus::Incompatible);
        assert_eq!(forecast_square_dc_independent_fourth(&s,3.,0.5,0.5,2.5,&[0.5],0.,0.,[0.,1.],false,2).unwrap().status,DerivativeStatus::Hold);
        assert!(fit(&s,[0.5,0.5],&[0.5],0.,0.,2).score_current_band(0,[2.,1.]).is_err());
    }
    // Independent small-polytope vertex enumeration: choose kink/boundary u
    // for two source cells, solve the fourth-current equality for the last,
    // then impose each source's own difference half-planes directly.
    fn vertices(sl:&[Slice],ic:&Rat)->Band {
        let knots:Vec<Vec<Rat>>=sl.iter().map(|s|{
            let mut u=s.u.to_vec();
            if let Some(d)=&s.diff{for j in 0..2{let v=s.v[j].sub(&d[j]);
                if v>s.u[0]&&v<s.u[1]{u.push(v);}}}
            u.sort();u.dedup();u
        }).collect();
        let mut extrema:Option<Band>=None;
        for f in 0..3 {
            let (a,b)=((f+1)%3,(f+2)%3);
            for ua in &knots[a]{for ub in &knots[b]{
                let uf=ic.sub(&sl[a].a.mul(ua)).sub(&sl[b].a.mul(ub)).div(&sl[f].a);
                if uf<sl[f].u[0] || uf>sl[f].u[1]{continue;}
                let mut bounds=[n(0),n(0)];
                for (j,u) in [(a,ua),(b,ub),(f,&uf)]{
                    let s=&sl[j];let mut z=s.v.clone();if let Some(d)=&s.diff{
                        z[0]=z[0].clone().max(u.add(&d[0]));z[1]=z[1].clone().min(u.add(&d[1]));
                    }
                    assert!(z[0]<=z[1]);let o=ord(s.b.mul(&z[0]),s.b.mul(&z[1]));
                    for k in 0..2 {bounds[k]=bounds[k].add(&o[k]);}
                }
                extrema=Some(match extrema {None=>bounds,Some([l,h])=>[l.min(bounds[0].clone()),h.max(bounds[1].clone())]});
            }}
        }
        extrema.unwrap()
    }
    #[test]
    fn independent_vertex_enumeration_supports_both_strip_directions_and_mixed_weights(){
        let s=rec(0.,0.,&[-1.,0.,1.,2.],&[Some([0.5,1.5]);3]);
        for side in [1.5,2.5,3.25] {
            for ci in [0.375,0.5,0.625] {
                let f=forecast_square_dc_independent_fourth(&s,3.,0.5,ci,side,&[0.5],0.,0.,[-4.,4.],true,0).unwrap();
                let m=f.model.unwrap();let mut checked=0;
                for k in -4..=16{
                    let x=fr(k,8);let sl=m.slices(&x);
                    assert_eq!(m.band(&x),vertices(&sl,&m.ic));checked+=1;
                }
                assert_eq!(checked,21);
            }
        }
    }
}
