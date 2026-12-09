//! Sharp projection of a registered five-geometry voltage contrast from relative readings.
//!
//! The five positive equally spaced sides define C=V0-4V1+6V2-4V3+V4. Each
//! submitted edge bounds V[to]-V[from] on the *same* lot, registered state,
//! branch, actual density and voltage plane. Node 5 optionally represents one
//! qualified common reference. Missing links are absent, never zero. Nothing
//! here recovers absolute voltages from a purely relative graph, bounds an
//! unobserved continuous derivative or establishes physical qualification.
//!
//! All arithmetic until display uses integers on the binary64 voltage lattice.
//! Difference-constraint closure catches infeasible cycles. A balanced
//! transportation dual has only four candidate allocations for this stencil;
//! tight primal potentials are reconstructed and checked against every raw edge.

use crate::iv_affine_coupon_projection::{outward_ratio,Z};
use std::cmp::Ordering::{Greater,Less};

const W:[i32;5]=[1,-4,6,-4,1];

#[derive(Clone,Debug,PartialEq)]
pub struct VoltageDifference {
    pub from:usize, pub to:usize,
    /// Finite closed bounds on V[to] - V[from], in volts.
    pub voltage_v:[f64;2],
}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum RelativeStatus { Bounded, Unbounded, Incompatible, Unqualified }
#[derive(Clone,Debug,PartialEq)]
pub struct RelativeBand { pub lower:[Option<f64>;2], pub upper:[Option<f64>;2] }
#[derive(Clone,Debug,PartialEq,Eq)]
pub struct RelativeBandScore {
    pub intersects:Option<bool>,
    /// Every value of the supplied observation is in the graph image.
    pub observed_contained:Option<bool>,
    /// Every value allowed by the graph is in the supplied observation.
    pub graph_contained:Option<bool>,
}
/// A graph-specific aggregate; NOT an all-absolute calibration-V1 numerator.
/// The nonnegative integer numerator uses little-endian base-2^32 digits in
/// units of 2^-1074 volts, divided by scale_v. Empty digits mean zero.
/// The bracket displays the exact normalized loss, not a bound to round back.
#[derive(Clone,Debug,PartialEq)]
pub struct RelativeLoss {
    pub bracket:[Option<f64>;2], pub error_le_u32:Vec<u32>, pub scale_v:f64,
}
#[derive(Clone,Debug)]
pub struct RelativeContrast {
    status:RelativeStatus,
    range:Option<[Z;2]>,
    attained:Option<[Vec<Z>;2]>,
}
type Matrix=Vec<Vec<Option<Z>>>;
type Shipments=Vec<(usize,usize)>;

fn scalar(k:i32)->Z{Z::new(k<0,vec![u64::from(k.unsigned_abs())])}
fn band_ok(b:[f64;2])->bool{b.iter().all(|q|q.is_finite())&&b[0]<=b[1]}
fn read(n:&Z)->[Option<f64>;2]{
    let one=scalar(1);[outward_ratio(n,&one,true),outward_ratio(n,&one,false)]
}
fn set_min(x:&mut Option<Z>,v:Z){if x.as_ref().map_or(true,|b|v.cmp(b)==Less){*x=Some(v);}}
fn floyd(d:&mut Matrix)->bool{
    let n=d.len();let zero=Z::default();
    for k in 0..n {
        for i in 0..n {
            let Some(a)=d[i][k].clone() else{continue};
            for j in 0..n {
                if let Some(b)=&d[k][j]{let path=a.add(b);set_min(&mut d[i][j],path);}
            }
        }
        if (0..n).any(|i|d[i][i].as_ref().is_some_and(|x|x.cmp(&zero)==Less)){return false;}
    } true
}
/// Each of the two sources supplies four units; demands at 0,2,4 are 1,6,1.
/// The two binary choices exhaust integral min-cost transport plans. For the
/// opposite objective, reverse directions rather than negating path distances.
fn extremum(d:&Matrix,reverse:bool)->Option<(Z,Shipments)>{
    let mut best:Option<(Z,Shipments)>=None;
    for a in 0..=1{for b in 0..=1{
        let flows=[[a,4-a-b,b],[1-a,2+a+b,1-b]];
        let mut v=Z::default();let mut plan=Vec::with_capacity(6);let mut feasible=true;
        for (s,amounts) in [1,3].into_iter().zip(flows){
            for (t,unit) in [0,2,4].into_iter().zip(amounts) {
                if unit==0{continue;}
                let (u,w)=if reverse{(t,s)}else{(s,t)};
                if let Some(dist)=&d[u][w] {v=v.add(&dist.mul(&scalar(unit)));plan.push((u,w));}
                else{feasible=false;}
            }
        }
        if feasible && best.as_ref().map_or(true,|(c,_)|v.cmp(c)==Less){best=Some((v,plan));}
    }}
    best
}
/// Optimal transports can be made tight simultaneously. Recover one exact
/// feasible primal endpoint and *check* all original readings + the objective.
fn witness(d:&Matrix,flow:&[(usize,usize)],ref_node:usize,edges:&[VoltageDifference],value:&Z)->Result<Vec<Z>,String>{
    let mut x=d.clone();
    for &(i,j) in flow {
        let path=d[i][j].as_ref().ok_or("internal: unreachable chosen transport")?;
        set_min(&mut x[j][i],path.negated());
    }
    if !floyd(&mut x){return Err("internal: selected dual paths could not be jointly attained".into());}
    let p:Vec<_>=(0..x.len()).map(|i|{
        x.iter().filter_map(|r|r[i].as_ref()).min_by(|a,b|a.cmp(b)).cloned()
            .expect("zero diagonal gives a feasible upper potential")
    }).collect();
    let offset=p[ref_node].clone();let p:Vec<_>=p.iter().map(|v|v.sub(&offset)).collect();
    for e in edges {
        let y=p[e.to].sub(&p[e.from]);
        if y.cmp(&Z::lattice(e.voltage_v[0]))==Less || y.cmp(&Z::lattice(e.voltage_v[1]))==Greater {
            return Err("internal: endpoint witness violates an original reading".into());
        }
    }
    let c=W.iter().enumerate().fold(Z::default(),|s,(i,&w)|s.add(&p[i].mul(&scalar(w))));
    if c.cmp(value)!=std::cmp::Ordering::Equal{return Err("internal: incorrect attained stencil endpoint".into());}
    Ok(p)
}
fn empty(status:RelativeStatus)->RelativeContrast{RelativeContrast{status,range:None,attained:None}}

/// Register one point of a fixed branch/density grid. The five side lengths
/// determine the stencil only, not the existence or direction of any edge.
/// Qualified contradictions take precedence over unobservable components.
/// With this stencil every proper nonempty subset of sides has nonzero total
/// weight, so all five must connect (possibly via a true reference); an
/// isolated optional zero-weight reference does not affect the answer.
pub fn project_relative_contrast(sides:[f64;5],has_reference:bool,edges:&[VoltageDifference],qualified:bool)
    ->Result<RelativeContrast,String>{
    if !sides.iter().all(|q|q.is_finite()&&*q>0.){return Err("five finite positive printed sides required".into());}
    let side=sides.map(Z::lattice);
    let step=side[1].sub(&side[0]);
    if step.cmp(&Z::default())!=Greater || side.windows(2).any(|v|v[1].sub(&v[0]).cmp(&step)!=std::cmp::Ordering::Equal){
        return Err("side grid must increase with exactly equal spacing".into());
    }
    let n=if has_reference{6}else{5};
    if edges.len()>256 || edges.iter().any(|e|e.from>=n || e.to>=n || !band_ok(e.voltage_v)){
        return Err("at most 256 finite ordered edge bands on registered nodes required".into());
    }
    if !qualified{return Ok(empty(RelativeStatus::Unqualified));}
    let mut d:Matrix=(0..n).map(|i|(0..n).map(|j|if i==j{Some(Z::default())}else{None}).collect()).collect();
    for e in edges{
        set_min(&mut d[e.from][e.to],Z::lattice(e.voltage_v[1]));
        set_min(&mut d[e.to][e.from],Z::lattice(e.voltage_v[0]).negated());
    }
    if !floyd(&mut d){return Ok(empty(RelativeStatus::Incompatible));}
    if (1..5).any(|i|d[0][i].is_none()){return Ok(empty(RelativeStatus::Unbounded));}
    let (up,upflow)=extremum(&d,false).ok_or("internal: connected stencil has no upper transport")?;
    let (neglo,loflow)=extremum(&d,true).ok_or("internal: connected stencil has no lower transport")?;
    let lo=neglo.negated();let gauge=if has_reference{5}else{0};
    if lo.cmp(&up)==Greater{return Err("internal: negative width for feasible stencil".into());}
    let low=witness(&d,&loflow,gauge,edges,&lo)?;
    let high=witness(&d,&upflow,gauge,edges,&up)?;
    Ok(RelativeContrast{status:RelativeStatus::Bounded,range:Some([lo,up]),attained:Some([low,high])})
}
impl RelativeContrast{
    pub(crate) fn exact_range_lattice(&self)->Option<&[Z;2]>{self.range.as_ref()}
    pub fn status(&self)->RelativeStatus{self.status}
    pub fn contrast_v(&self)->Option<RelativeBand>{
        self.range.as_ref().map(|b|RelativeBand{lower:read(&b[0]),upper:read(&b[1])})
    }
    /// One attaining potential vector per extremum (minimum, maximum);
    /// displays are per-coordinate tight brackets. Relative-only coordinates
    /// are arbitrary gauges, never additional observations or absolute labels.
    pub fn endpoint_witnesses(&self)->Option<[Vec<[Option<f64>;2]>;2]>{
        self.attained.as_ref().map(|a|[a[0].iter().map(read).collect(),a[1].iter().map(read).collect()])
    }
    /// Conservative optional export. Precision loss is explicit. A truly
    /// finite exact contrast can overflow this display; use the exact loss or
    /// score methods rather than converting an absent bound to infinity.
    pub fn finite_contrast_enclosure(&self)->Option<[f64;2]>{
        let b=self.contrast_v()?;Some([b.lower[0]?,b.upper[1]?])
    }
    /// Exact closed-box comparison on the signed contrast, not on either
    /// displayed endpoint or any individually imputed voltage.
    pub fn score_contrast_band(&self,observed:[f64;2])->Result<RelativeBandScore,String>{
        if !band_ok(observed){return Err("observed contrast band must be finite and ordered".into());}
        let (mut i,mut ob,mut gr)=(None,None,None);
        if let Some(b)=&self.range{
            let [l,h]=observed.map(Z::lattice);
            i=Some(l.cmp(&b[1])!=Greater && b[0].cmp(&h)!=Greater);
            ob=Some(b[0].cmp(&l)!=Greater && h.cmp(&b[1])!=Greater);
            gr=Some(l.cmp(&b[0])!=Greater && b[1].cmp(&h)!=Greater);
        }
        Ok(RelativeBandScore{intersects:i,observed_contained:ob,graph_contained:gr})
    }
    fn error(&self,center:[f64;2],scale:f64)->Result<Option<Z>,String>{
        if !band_ok(center) || !scale.is_finite() || scale<=0.{
            return Err("frozen center band and finite positive preregistered scale required".into());
        }
        Ok(self.range.as_ref().map(|b|{
            let e=b[0].sub(&Z::lattice(center[1]));let f=b[1].sub(&Z::lattice(center[0]));
            let e=Z::new(false,e.magnitude_words().to_vec());let f=Z::new(false,f.magnitude_words().to_vec());
            if e.cmp(&f)==Greater{e}else{f}
        }))
    }
    /// Worst attainable absolute C error over the graph and the frozen center
    /// box (opposite endpoints), divided by one fixed raw-voltage scale. This
    /// is a potential calibration ROW, not a whole-lot calibrated interval.
    pub fn worst_loss(&self,center_v:[f64;2],scale_v:f64)->Result<Option<RelativeLoss>,String>{
        let Some(e)=self.error(center_v,scale_v)? else{return Ok(None)};
        let mut words=Vec::with_capacity(e.magnitude_words().len()*2);
        for &w in e.magnitude_words(){words.push(w as u32);words.push((w>>32) as u32);}
        while words.last()==Some(&0){words.pop();}
        let numerator=e.mul(&Z::lattice(1.));let den=Z::lattice(scale_v);
        Ok(Some(RelativeLoss{bracket:[outward_ratio(&numerator,&den,true),outward_ratio(&numerator,&den,false)],
            error_le_u32:words,scale_v}))
    }
    /// Direct check of a finite nonnegative dimensionless loss budget, without
    /// rounding a nonrepresentable normalized error before comparison.
    pub fn loss_within(&self,center_v:[f64;2],scale_v:f64,maximum:f64)->Result<Option<bool>,String>{
        if !maximum.is_finite()||maximum<0.{return Err("finite nonnegative loss budget required".into());}
        let Some(e)=self.error(center_v,scale_v)? else{return Ok(None)};
        Ok(Some(e.mul(&Z::lattice(1.)).cmp(&Z::lattice(maximum).mul(&Z::lattice(scale_v)))!=Greater))
    }
}
#[cfg(test)]
mod tests{
    use super::*;
    const S:[f64;5]=[1.,2.,3.,4.,5.];
    fn e(from:usize,to:usize,a:f64,b:f64)->VoltageDifference{VoltageDifference{from,to,voltage_v:[a,b]}}
    fn chain()->Vec<VoltageDifference>{(0..4).map(|i|e(i,i+1,-1.,1.)).collect()}
    fn exact(l:f64,h:f64)->RelativeBand{RelativeBand{lower:[Some(l);2],upper:[Some(h);2]}}
    fn proj(es:&[VoltageDifference])->RelativeContrast{project_relative_contrast(S,false,es,true).unwrap()}
    #[test]
    fn adjacent_differences_and_two_redundant_edges_tighten_common_world(){
        let mut es=chain();let before=proj(&es);
        assert_eq!(before.contrast_v(),Some(exact(-8.,8.)));
        es.push(e(0,3,0.,0.));es.push(e(1,4,0.,0.));
        let after=proj(&es);assert_eq!(after.contrast_v(),Some(exact(-6.,6.)));
        let witnesses=after.endpoint_witnesses().unwrap();
        for (k,p) in witnesses.iter().enumerate(){
            assert_eq!(p[0],[Some(0.);2]);
            let v:Vec<_>=p.iter().map(|x|{assert_eq!(x[0],x[1]);x[0].unwrap()}).collect();
            for b in &es{let y=v[b.to]-v[b.from];assert!(b.voltage_v[0]<=y&&y<=b.voltage_v[1]);}
            let c:f64=W.iter().zip(v).map(|(&w,v)|f64::from(w)*v).sum();assert_eq!(c,[-6.,6.][k]);
        }
        let sc=after.score_contrast_band([-7.,6.]).unwrap();
        assert_eq!((sc.intersects,sc.observed_contained,sc.graph_contained),(Some(true),Some(false),Some(true)));
        let sc=after.score_contrast_band([7.;2]).unwrap();assert_eq!(sc.intersects,Some(false));
        assert_eq!(after.worst_loss([-2.,3.],3.).unwrap().unwrap().bracket,[Some(3.);2]);
        assert_eq!(after.loss_within([-2.,3.],3.,3.).unwrap(),Some(true));
    }
    #[test]
    fn relative_and_true_common_reference_are_distinct(){
        let d=chain();
        let gauge=project_relative_contrast(S,true,&d,true).unwrap();
        assert_eq!(gauge.contrast_v(),Some(exact(-8.,8.))); // node 5 disconnected, w5=0
        for p in gauge.endpoint_witnesses().unwrap(){assert_eq!(p[5],[Some(0.);2]);}
        let abs:Vec<_>=(0..5).map(|i|e(5,i,i as f64,i as f64+1.)).collect();
        assert!(project_relative_contrast(S,false,&abs,true).is_err());
        let m=project_relative_contrast(S,true,&abs,true).unwrap();assert_eq!(m.contrast_v(),Some(exact(-8.,8.)));
        let shifted:Vec<_>=abs.into_iter().map(|x|e(x.from,x.to,x.voltage_v[0]+100.,x.voltage_v[1]+100.)).collect();
        assert_eq!(project_relative_contrast(S,true,&shifted,true).unwrap().contrast_v(),m.contrast_v());
    }
    #[test]
    fn every_proper_nonempty_split_of_the_specific_stencil_is_unbounded(){
        for mask in 1u32..31{
            let mut es=Vec::new(); let mut sum=0;
            for (i,&w) in W.iter().enumerate(){
                if mask>>i&1!=0{sum+=w;}
                for j in 0..i{if (mask>>i)&1==(mask>>j)&1{es.push(e(i,j,-3.,7.));}}
            }
            assert_ne!(sum,0);
            let a=proj(&es);assert_eq!(a.status(),RelativeStatus::Unbounded);
            assert_eq!(a.endpoint_witnesses(),None);
            assert_eq!(a.score_contrast_band([-1.,1.]).unwrap().intersects,None);
            assert_eq!(a.worst_loss([0.,0.],1.).unwrap(),None);
        }
    }
    #[test]
    fn inconsistent_cycle_or_self_contradiction_precedes_missing_connectivity(){
        let chain=[e(0,1,0.,1.),e(1,2,0.,1.),e(2,0,1.,1.)];
        assert_eq!(proj(&chain).status(),RelativeStatus::Incompatible);
        assert_eq!(proj(&[e(2,2,2.,3.)]).status(),RelativeStatus::Incompatible);
        assert_eq!(proj(&[e(2,2,-1.,0.)]).status(),RelativeStatus::Unbounded);
        assert_eq!(project_relative_contrast(S,false,&chain,false).unwrap().status(),RelativeStatus::Unqualified);
        let mut boxx=super::tests::chain();boxx.push(e(1,0,2.,3.));
        assert_eq!(proj(&boxx).status(),RelativeStatus::Incompatible);
    }
    #[test]
    fn nonrepresentable_dyadic_singleton_is_not_its_display_neighbors(){
        let u=2f64.powi(-54);
        let es=[e(0,1,-1.,-1.),e(1,2,u,u),e(2,3,0.,0.),e(3,4,0.,0.)];
        // C=1+3*2^-54 lies between successive representable values.
        let m=proj(&es);let v=m.contrast_v().unwrap();let hi=f64::from_bits(1.0f64.to_bits()+1);
        assert_eq!(v.lower,[Some(1.),Some(hi)]);assert_eq!(v.lower,v.upper);
        assert_eq!(m.finite_contrast_enclosure(),Some([1.,hi]));
        for f in [1.,hi]{assert_eq!(m.score_contrast_band([f;2]).unwrap().intersects,Some(false));}
        let s=m.score_contrast_band([1.,hi]).unwrap();
        assert_eq!((s.intersects,s.observed_contained,s.graph_contained),(Some(true),Some(false),Some(true)));
        assert_eq!(m.worst_loss([1.;2],u).unwrap().unwrap().bracket,[Some(3.);2]);
        assert_eq!(m.loss_within([1.;2],u,f64::from_bits(3f64.to_bits()-1)).unwrap(),Some(false));
    }
    #[test]
    fn overflowed_finite_graph_residual_is_not_a_missing_absolute_input(){
        let m=f64::MAX;let k=[1usize,3,0,4,2];
        let es=k.windows(2).map(|p|e(p[0],p[1],m,m)).collect::<Vec<_>>();
        let c=proj(&es);assert_eq!(c.status(),RelativeStatus::Bounded);
        let b=c.contrast_v().unwrap();assert_eq!(b.lower,[Some(m),None]);assert_eq!(b.lower,b.upper);
        assert_eq!(c.finite_contrast_enclosure(),None);
        assert_eq!(c.score_contrast_band([m,m]).unwrap().intersects,Some(false));
        let loss=c.worst_loss([-m;2],m).unwrap().unwrap(); // 25M contrast, error 26M
        assert_eq!(loss.bracket,[Some(26.);2]);assert_eq!(loss.error_le_u32.len(),66);
        assert_eq!(c.loss_within([-m;2],m,25.),Ok(Some(false)));assert_eq!(c.loss_within([-m;2],m,26.),Ok(Some(true)));
    }
    #[test]
    fn registered_orientation_duplicates_and_immutable_score_policy(){
        let mut x=chain();x.push(e(0,3,-0.5,0.25));x.push(e(0,3,-1.,1.));
        let reversed=x.iter().rev().map(|b|e(b.to,b.from,-b.voltage_v[1],-b.voltage_v[0])).collect::<Vec<_>>();
        let r=proj(&x);assert_eq!(r.contrast_v(),proj(&reversed).contrast_v());
        let c=proj(&[e(0,1,0.,0.),e(1,2,0.,0.),e(2,3,0.,0.),e(3,4,1.,1.)]);
        let z=c.worst_loss([1.;2],1.).unwrap().unwrap();assert!(z.error_le_u32.is_empty());assert_eq!(z.bracket,[Some(0.);2]);
        let loss=c.worst_loss([0.;2],3.).unwrap().unwrap();let [l,h]=loss.bracket.map(Option::unwrap);
        assert!(l<h);assert_eq!(c.loss_within([0.;2],3.,l),Ok(Some(false)));assert_eq!(c.loss_within([0.;2],3.,h),Ok(Some(true)));
        assert!(c.loss_within([0.;2],3.,-1.).is_err());assert!(c.worst_loss([0.;2],0.).is_err());
        assert!(c.score_contrast_band([1.,0.]).is_err());assert!(c.worst_loss([f64::NAN;2],1.).is_err());
    }
    #[test]
    fn malformed_graph_is_not_reinterpreted_as_missing_data(){
        assert!(project_relative_contrast([1.,2.,3.,4.,5.25],false,&[],true).is_err());
        assert!(project_relative_contrast([0.,1.,2.,3.,4.],false,&[],true).is_err());
        for x in [e(0,1,2.,1.),e(0,1,0.,f64::INFINITY),e(6,1,1.,3.)]{
            assert!(project_relative_contrast(S,true,&[x],false).is_err());
        }
        assert!(project_relative_contrast(S,false,&vec![e(0,1,-1.,1.);257],true).is_err());
        assert!(project_relative_contrast(S,false,&vec![e(0,1,-1.,1.);256],true).is_ok());
    }
    #[test]
    fn raw_integer_voltage_census_confirms_exact_ranges_and_attainment(){
        // Set V0=0 as arbitrary gauge and give each other node an integer
        // star band in [-2,2]. A vertex uses a spanning tree of tight integer
        // differences, so integer enumeration here also covers real extrema.
        let mut seed=824u32;let mut roll=||{seed=seed.wrapping_mul(1664525).wrapping_add(1013904223);seed>>12};
        let mut sat=0;let mut failed=0;
        for k in 0..100{
            let mut es=(1..5).map(|i|e(0,i,-2.,2.)).collect::<Vec<_>>();
            for _ in 0..1+k%5{
                let i=(roll()%5) as usize;let j=(i+1+(roll()%4) as usize)%5;
                let x=(roll()%9) as i32-4;let y=(roll()%9) as i32-4;
                es.push(e(i,j,f64::from(x.min(y)),f64::from(x.max(y))));
            }
            let mut lo=i32::MAX;let mut hi=i32::MIN;
            for a in -2..=2{for b in -2..=2{for c in -2..=2{for d in -2..=2{
                let v=[0,a,b,c,d];if es.iter().all(|s|{let x=f64::from(v[s.to]-v[s.from]);s.voltage_v[0]<=x&&x<=s.voltage_v[1]}){
                    let y= -4*a+6*b-4*c+d;lo=lo.min(y);hi=hi.max(y);
                }
            }}}}
            let got=proj(&es);
            if lo<=hi{sat+=1;assert_eq!(got.contrast_v(),Some(exact(f64::from(lo),f64::from(hi))));}
            else{failed+=1;assert_eq!(got.status(),RelativeStatus::Incompatible);}
        }
        assert!(sat>0&&failed>0);
    }
}
