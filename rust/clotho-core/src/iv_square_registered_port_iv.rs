//! Remote-terminal I(V) on an unseen square in a frozen, static branch.
//!
//! Independently matched *true local* voltage within each reference pair removes
//! the common local term ξ=k v_local+d (k≠0); no held voltage or fitted local
//! voltage is used to establish a match. For H(i)=r i+κ i³, the pair secant is
//! r+κ(x²+xy+y²). First two distinct secant shapes fit the apparent port drop;
//! a third distinct, predesignated pair must agree without refitting. A
//! successful finite challenge does not establish H globally or identify a
//! physical resistor. A bypass, unstable source, different state, or a nonlinear
//! drop carrying a different branch current can invalidate the shared law.
//!
//! At fixed ξ=V_port−H(I_port) the current is assumed quadratic in drawn side.
//! Lagrange-interpolate the three *registered curves* across side, never subtract
//! the lead twice or interpolate across a nonauthorized gap. Then restore
//! V_port=ξ+H(I). This transfers terminal values, not oxide voltage, actual
//! local density, mechanism or a new-lot guarantee.

use crate::iv_forest_rational::Rat;
use std::cmp::Ordering;

pub type PortBand = [Option<f64>;2];
type B = [Rat;2];
fn n(x:i64)->Rat {Rat::from_i64(x)}
fn r(x:f64)->Rat {Rat::from_f64(x)}
fn cube(x:&Rat)->Rat{x.mul(x).mul(x)}
fn displayed(b:&B)->PortBand{[b[0].bracket()[0],b[1].bracket()[1]]}
fn closed(b:[f64;2],name:&str)->Result<B,String>{
    if !b[0].is_finite() || !b[1].is_finite() || b[0]>b[1]{return Err(format!("{name}: finite ordered bounds required"))}
    Ok(b.map(r))
}

#[derive(Clone,Debug)]
pub struct MatchedLocalPair {
    pub id:String,
    pub current_a:[f64;2],
    pub port_v:[f64;2],
    /// Equality at the local voltage plane established apart from the port fit.
    pub independently_matched:bool,
}

#[derive(Clone,Debug)]
pub struct PortSweep {
    pub side:f64,
    pub current_a:Vec<f64>,
    pub port_v:Vec<f64>,
    /// One flag per acquisition interval; false keeps both knots but denies
    /// interpolation between them. A nonunique/turning ξ run must be split
    /// into prospectively separate branches rather than sorted to hide a turn.
    pub interpolate:Vec<bool>,
}

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum PortIvStatus{Forecast,Hold,Incompatible}

#[derive(Clone,Debug)]
pub struct PortIvPoint{
    pub port_v:f64,
    pub current_a:Option<PortBand>,
    pub reason:&'static str,
    exact:Option<Root>,
}

#[derive(Clone,Debug)]
pub struct PortIvForecast{
    pub status:PortIvStatus,
    pub reason:&'static str,
    pub series_ohm:Option<PortBand>,
    pub lead_cubic:Option<PortBand>,
    /// Every requested port coordinate, in the original ordered roster.
    /// A missing point is unsupported, not a zero-ampere prediction.
    pub points:Vec<PortIvPoint>,
    pub supported_knots:usize,
    pub supported_cells:usize,
}

impl PortIvForecast{
    fn empty(status:PortIvStatus, reason:&'static str, q:&[f64])->Self{
        Self{status,reason,series_ohm:None,lead_cubic:None,supported_knots:0,supported_cells:0,
             points:q.iter().map(|&v|PortIvPoint{port_v:v,current_a:None,reason,exact:None}).collect()}
    }
    /// Exact comparison of the unique issued *supported* branch current to a
    /// closed held interval. A coarse printed root bracket is never a witness.
    /// Missing/unsupported entries are indeterminate. Index is the frozen
    /// port-voltage roster index, not a nearest-voltage rematch.
    pub fn score_current_band(&self,index:usize,observed:[f64;2])->Result<Option<bool>,String>{
        let o=closed(observed,"held current")?;
        let pt=self.points.get(index).ok_or("held index outside the issued port raster")?;
        Ok(pt.exact.as_ref().map(|root|root.in_band(&o)))
    }
}

#[derive(Clone,Debug)]
struct Law{linear:Rat,cubic:Rat}
impl Law{
    fn drop(&self,i:&Rat)->Rat{self.linear.mul(i).add(&self.cubic.mul(&cube(i)))}
}
#[derive(Clone,Debug)]
enum Root{
    Point(Rat),
    /// alpha I³+beta I−rhs strictly increases on all real I: alpha>0,beta>0.
    Cubic{alpha:Rat,beta:Rat,rhs:Rat},
}
impl Root{
    fn compare(&self,v:&Rat)->Ordering{
        // sign(v - unique root).
        match self{
            Root::Point(x)=>v.cmp(x),
            Root::Cubic{alpha,beta,rhs}=>alpha.mul(&cube(v)).add(&beta.mul(v)).cmp(rhs),
        }
    }
    fn in_band(&self,b:&B)->bool{
        self.compare(&b[0])!=Ordering::Greater&&self.compare(&b[1])!=Ordering::Less
    }
    fn outer(&self,mut bounds:B,steps:usize)->B{
        if let Root::Point(x)=self{return [x.clone(),x.clone()]}
        for end in &bounds{if self.compare(end)==Ordering::Equal{return [end.clone(),end.clone()]}}
        for _ in 0..steps{
            let m=bounds[0].add(&bounds[1]).div(&n(2));
            match self.compare(&m){Ordering::Less=>bounds[0]=m,Ordering::Greater=>bounds[1]=m,
                Ordering::Equal=>return [m.clone(),m]}
        }
        bounds
    }
}

enum Fit{Ok(Law),Hold(&'static str),Bad(&'static str)}
fn calibrate(p:&[MatchedLocalPair;3])->Fit{
    let mut secants=Vec::with_capacity(3);
    for pair in p{
        let [x,y]=pair.current_a.map(r);let [a,b]=pair.port_v.map(r);
        if x==y{
            if a!=b{return Fit::Bad("same_current_matched_pair_has_distinct_port_voltages")}
            return Fit::Hold("matched_pair_has_no_current_contrast")
        }
        let s=x.mul(&x).add(&x.mul(&y)).add(&y.mul(&y));
        let c=a.sub(&b).div(&x.sub(&y));
        secants.push((s,c));
    }
    let (s0,c0)=&secants[0];let (s1,c1)=&secants[1];let (s2,c2)=&secants[2];
    if secants.iter().any(|(_,c)| c.sign()==Ordering::Less){return Fit::Bad("negative_matched_secant_on_passive_route")}
    if s0==s1{
        if c0!=c1 || (s2==s0 && c2!=c0){return Fit::Bad("equal_secant_shape_disagrees")}
        return Fit::Hold("frozen_fit_requires_distinct_secant_shapes")
    }
    let cubic=c1.sub(c0).div(&s1.sub(s0));let linear=c0.sub(&cubic.mul(s0));
    if cubic.sign()==Ordering::Less||linear.sign()==Ordering::Less{return Fit::Bad("negative_registered_lead_coefficient")}
    if linear.add(&cubic.mul(s2))!=*c2{return Fit::Bad("independent_third_match_failed")}
    if s2==s0||s2==s1{return Fit::Hold("third_match_repeats_a_fit_shape")}
    Fit::Ok(Law{linear,cubic})
}

struct Curve{x:Vec<Rat>,i:Vec<Rat>,ok:Vec<bool>}
impl Curve{
    fn from(s:&PortSweep,l:&Law)->Option<Self>{
        let mut i=s.current_a.iter().copied().map(r).collect::<Vec<_>>();
        let mut x=s.port_v.iter().zip(&i).map(|(&v,i)|r(v).sub(&l.drop(i))).collect::<Vec<_>>();
        let mut ok=s.interpolate.clone();
        if x.len()>1 && x[0]>x[1]{x.reverse();i.reverse();ok.reverse()}
        if x.windows(2).any(|z|z[0]>=z[1]){return None}
        Some(Self{x,i,ok})
    }
    fn read(&self,x:&Rat)->Option<Rat>{
        match self.x.binary_search(x){
            Ok(k)=>Some(self.i[k].clone()),
            Err(k) if k>0 && self.ok.get(k-1)==Some(&true)=>{
                let f=x.sub(&self.x[k-1]).div(&self.x[k].sub(&self.x[k-1]));
                Some(self.i[k-1].add(&f.mul(&self.i[k].sub(&self.i[k-1]))))
            }
            _=>None,
        }
    }
    fn covers_open(&self,mid:&Rat)->bool{
        // mid lies between consecutive knots of the *union*, so cannot be one
        // of the source knots. Only an authorized source edge can support it.
        match self.x.binary_search(mid){Err(k) if k>0=>self.ok.get(k-1)==Some(&true),_=>false}
    }
}
#[derive(Clone)]
struct Knot{x:Rat,i:Rat,v:Rat}
struct Cell{left:Knot,right:Knot}
impl Cell{
    fn root(&self,v:&Rat,law:&Law)->Root{
        let i0=&self.left.i;let di=self.right.i.sub(i0);
        if di.sign()==Ordering::Equal{return Root::Point(i0.clone())}
        let b=di.div(&self.right.x.sub(&self.left.x));
        let rhs=i0.add(&b.mul(&v.sub(&self.left.x)));
        let alpha=b.mul(&law.cubic);let beta=n(1).add(&b.mul(&law.linear));
        if alpha.sign()==Ordering::Equal{Root::Point(rhs.div(&beta))}
        else{Root::Cubic{alpha,beta,rhs}}
    }
}

/// The qualified finite current window is an external declaration for *both*
/// the observation path and transfer law on this branch, not inferred by
/// looking at the examples. Three sweeps may have different raw port grids and
/// signed currents. Their transformed ξ grids must be strictly ordered on each
/// supplied branch (descending acquisition order is fine). Use multiple calls
/// for separate states or sweeps; never sort away a real turn. Only the common
/// registered knot/edge support enters. A negative lifted held slope or a
/// decrease across disconnected supported pieces makes this monotone inversion
/// abstain. No conclusion about diode behavior in an unobserved gap is implied.
pub fn forecast_square_registered_port_iv(
    pairs:&[MatchedLocalPair;3],sweeps:&[PortSweep;3],held_side:f64,
    query_port_v:&[f64],qualified_current_a:[f64;2],common_branch_and_path_qualified:bool,
    max_bisections:usize,
)->Result<PortIvForecast,String>{
    use PortIvStatus::{Forecast,Hold,Incompatible};
    if max_bisections>128{return Err("max_bisections must be in 0..=128".into())}
    if query_port_v.is_empty() || query_port_v.len()>128 || !query_port_v.iter().all(|v|v.is_finite()){
        return Err("need 1..128 finite preissued port voltages".into())
    }
    if query_port_v.len()>1{
        let asc=query_port_v[1]>query_port_v[0];
        if query_port_v.windows(2).any(|q|if asc{q[1]<=q[0]}else{q[1]>=q[0]}){return Err("port voltage raster must be strictly monotone".into())}
    }
    let range=closed(qualified_current_a,"qualified path current range")?;
    let side=[sweeps[0].side,sweeps[1].side,sweeps[2].side,held_side];
    for (i,v) in side.iter().enumerate(){
        if !v.is_finite()||*v<=0.0||side[..i].contains(v){return Err("four distinct positive finite drawn sides required".into())}
    }
    for (k,p) in pairs.iter().enumerate(){
        if p.id.is_empty()||p.id.len()>160||p.id.trim()!=p.id||p.id.chars().any(char::is_control)||pairs[..k].iter().any(|q|q.id==p.id){return Err("three distinct nonempty ordered reference IDs required".into())}
        if !p.current_a.iter().chain(&p.port_v).all(|x|x.is_finite()){return Err("nonfinite matched reference reading".into())}
    }
    for s in sweeps{
        if s.current_a.is_empty()|| s.current_a.len()>512|| s.current_a.len()!=s.port_v.len()|| s.interpolate.len()+1!=s.port_v.len(){
            return Err("each source needs 1..512 paired knots and N-1 interpolation flags".into())
        }
        if !s.current_a.iter().chain(&s.port_v).all(|v|v.is_finite()){return Err("nonfinite source readings".into())}
    }
    let empty=|s,why|Ok(PortIvForecast::empty(s,why,query_port_v));
    if !common_branch_and_path_qualified{return empty(Hold,"common_static_branch_and_path_unqualified")}
    if pairs.iter().any(|p|!p.independently_matched){return empty(Hold,"independent_local_voltage_match_missing")}
    if pairs.iter().flat_map(|p|p.current_a.iter()).chain(sweeps.iter().flat_map(|s|s.current_a.iter()))
        .any(|&i|i<qualified_current_a[0]||i>qualified_current_a[1]) {
        return empty(Hold,"reference_or_source_outside_qualified_current_range")
    }
    let law=match calibrate(pairs){Fit::Ok(l)=>l,Fit::Hold(why)=>return empty(Hold,why),
                                   Fit::Bad(why)=>return empty(Incompatible,why)};
    let calibrated=|status,reason|{
        let mut z=PortIvForecast::empty(status,reason,query_port_v);
        z.series_ohm=Some(law.linear.bracket());z.lead_cubic=Some(law.cubic.bracket());z
    };
    let mut curves=Vec::with_capacity(3);
    for s in sweeps{match Curve::from(s,&law){Some(c)=>curves.push(c),None=>return Ok(calibrated(Hold,"transformed_source_turn_or_duplicate"))}}
    let sides=side.map(r);
    let w:[Rat;3]=std::array::from_fn(|j|{
        let k=(j+1)%3;let m=(j+2)%3;
        sides[3].sub(&sides[k]).mul(&sides[3].sub(&sides[m])).div(&sides[j].sub(&sides[k]).mul(&sides[j].sub(&sides[m])))
    });
    let mut cuts:Vec<Rat>=curves.iter().flat_map(|c|c.x.iter().cloned()).collect();
    cuts.sort();cuts.dedup();
    let mut nodes=Vec::with_capacity(cuts.len());
    let mut cells=Vec::with_capacity(cuts.len());
    let mut last:Option<Knot>=None;
    for (j,x) in cuts.iter().enumerate(){
        let i=curves.iter().zip(&w).try_fold(n(0),|a,(c,w)|c.read(x).map(|v|a.add(&w.mul(&v))));
        if let Some(i)=i{
            if last.as_ref().is_some_and(|p| i<p.i){return Ok(calibrated(Hold,"lifted_held_current_not_monotone"))}
            let knot=Knot{x:x.clone(),v:x.add(&law.drop(&i)),i};
            if let Some(p)=&last{
                if j>0 && p.x==cuts[j-1]{
                    let mid=x.add(&p.x).div(&n(2));
                    if curves.iter().all(|c|c.covers_open(&mid)){cells.push(Cell{left:p.clone(),right:knot.clone()})}
                }
            }
            nodes.push(knot.clone());last=Some(knot);
        }
    }
    let mut out=calibrated(Forecast,"all_queries_on_registered_branch");
    out.supported_knots=nodes.len();out.supported_cells=cells.len();
    if nodes.is_empty(){return Ok(calibrated(Hold,"no_common_transformed_source_support"))}
    let mut hits=0;
    for point in &mut out.points{
        let x=r(point.port_v);
        let (root,ib,reason)=match nodes.binary_search_by(|p|p.v.cmp(&x)){
            Ok(j)=>(Root::Point(nodes[j].i.clone()),[nodes[j].i.clone(),nodes[j].i.clone()],"registered_knot"),
            Err(_)=>{
                let k=cells.partition_point(|c| c.right.v<=x);
                let c=match cells.get(k){
                    Some(c) if c.left.v<x && x<c.right.v=>c,
                    _=>{point.reason="outside_registered_port_support";continue}
                };
                let answer=c.root(&x,&law);
                let why=match answer{Root::Point(_)=>"registered_affine_or_constant_cell",Root::Cubic{..}=>"registered_monotone_cubic_cell"};
                (answer,[c.left.i.clone(),c.right.i.clone()],why)
            }
        };
        if !root.in_band(&range){point.reason="held_current_outside_qualified_path_range";continue}
        let ib=[ib[0].clone().max(range[0].clone()),ib[1].clone().min(range[1].clone())];
        let b=root.outer(ib,max_bisections);
        point.current_a=Some(displayed(&b));point.reason=reason;point.exact=Some(root);hits+=1;
    }
    if hits==0{out.status=Hold;out.reason="no_requested_port_voltage_supported";}
    else if hits<query_port_v.len(){out.reason="partially_supported_port_raster";}
    Ok(out)
}

#[cfg(test)]
mod tests{
    use super::*;
    fn pair(id:&str,i:[f64;2],xi:f64,h:&impl Fn(f64)->f64)->MatchedLocalPair{
        MatchedLocalPair{id:id.to_string(),current_a:i,port_v:i.map(|x|xi+h(x)),independently_matched:true}
    }
    fn refs(h:&impl Fn(f64)->f64)->[MatchedLocalPair;3]{
        [pair("fit-a",[1.,2.],1.,h),pair("fit-b",[2.,4.],2.,h),pair("challenge",[1.,3.],3.,h)]
    }
    fn hl(i:f64)->f64{i/4.+i*i*i/16.}
    fn sw(side:f64,x:&[f64],i:&impl Fn(f64)->f64,h:&impl Fn(f64)->f64)->PortSweep{
        PortSweep{side,current_a:x.iter().map(|&z|i(z)).collect(),port_v:x.iter().map(|&z|z+h(i(z))).collect(),
            interpolate:vec![true;x.len()-1]}
    }
    fn sweeps(h:&impl Fn(f64)->f64)->[PortSweep;3]{
        let grid=[vec![-2.,0.,2.],vec![-2.,-1.,1.,2.],vec![-2.,-0.5,0.5,2.]];
        std::array::from_fn(|j|{
            let side=[1.,2.,4.][j];
            sw(side,&grid[j],&|z|(side+1.)*z+side*side/8.,h)
        })
    }
    fn vheld(x:f64,h:&impl Fn(f64)->f64)->(f64,f64){
        let i=4.*x+9./8.;(x+h(i),i)
    }
    fn run(p:&[MatchedLocalPair;3],s:&[PortSweep;3],v:&[f64],k:usize)->PortIvForecast{
        forecast_square_registered_port_iv(p,s,3.,v,[-32.,32.],true,k).unwrap()
    }
    #[test]
    fn actual_registered_remote_voltages_distinct_grids_and_exact_scoring(){
        let ss=sweeps(&hl);let pp=refs(&hl);let xi=[-1.5,-1.,-0.25,0.125,1.25,2.];
        let rows=xi.map(|x|vheld(x,&hl));let qs=rows.map(|x|x.0);
        let x=run(&pp,&ss,&qs,0);
        assert_eq!(x.status,PortIvStatus::Forecast);assert_eq!(x.series_ohm,Some([Some(0.25);2]));assert_eq!(x.lead_cubic,Some([Some(1./16.);2]));
        assert_eq!(x.supported_knots,7);assert_eq!(x.supported_cells,6);
        for k in [0,11,72]{let x=run(&pp,&ss,&qs,k);
            for (j,&(_,i)) in rows.iter().enumerate(){
                let [a,b]=x.points[j].current_a.unwrap().map(Option::unwrap);assert!(a<=i&&i<=b);
                assert_eq!(x.score_current_band(j,[i;2]).unwrap(),Some(true));
                let u=f64::from_bits(i.to_bits()+1);assert_eq!(x.score_current_band(j,[u;2]).unwrap(),Some(false));
            }
        }
        assert!(x.score_current_band(6,[0.;2]).is_err());
    }
    #[test]
    fn gapped_acquisition_keeps_measured_endpoints_but_not_a_fictitious_root(){
        let mut s=sweeps(&hl);s[1].interpolate[1]=false;
        let qs=[-500.,vheld(-1.,&hl).0,vheld(0.,&hl).0,vheld(1.,&hl).0,500.];
        let x=run(&refs(&hl),&s,&qs,16);
        assert_eq!(x.status,PortIvStatus::Forecast);assert_eq!(x.reason,"partially_supported_port_raster");
        assert_eq!(x.supported_knots,4);assert_eq!(x.supported_cells,2);
        assert_eq!(x.points.iter().map(|p|p.current_a.is_some()).collect::<Vec<_>>(),[false,true,false,true,false]);
        assert_eq!(x.score_current_band(2,[-100.,100.]).unwrap(),None);
        for b in &mut s{b.current_a.reverse();b.port_v.reverse();b.interpolate.reverse();}
        let mut rr=qs;rr.reverse();let y=run(&refs(&hl),&s,&rr,16);
        assert_eq!(x.points[1].current_a,y.points[3].current_a);assert_eq!(x.points[2].current_a,y.points[2].current_a);
    }
    #[test]
    fn calibration_is_fixed_and_uses_independent_distinct_third_shape(){
        let mut p=refs(&hl);let s=sweeps(&hl);p[1]=pair("mirrored",[-1.,-2.],3.,&hl);
        let x=run(&p,&s,&[0.],12);assert_eq!(x.reason,"frozen_fit_requires_distinct_secant_shapes");assert_eq!(x.status,PortIvStatus::Hold);
        p[1].port_v[0]+=0.125;assert_eq!(run(&p,&s,&[0.],12).status,PortIvStatus::Incompatible);
        let mut p=refs(&hl);p[2].port_v[0]+=2.0f64.powi(-40);assert_eq!(run(&p,&s,&[0.],12).reason,"independent_third_match_failed");
        let mut p=refs(&hl);p[2]=pair("fresh-acquisition",[2.,1.],7.,&hl);
        assert_eq!(run(&p,&s,&[0.],12).reason,"third_match_repeats_a_fit_shape");
        let h=|i:f64|i/8.+(7./16.)*i*i.abs();
        // Positive pairs (1,2),(2,4) match r=1,κ=1/16; independently (1,3) does not.
        assert_eq!(run(&refs(&h),&s,&[0.],12).reason,"independent_third_match_failed");
        let mut p=refs(&hl);p[2].independently_matched=false;
        assert_eq!(run(&p,&s,&[0.],12).status,PortIvStatus::Hold);
        assert!(run(&p,&s,&[0.],12).series_ohm.is_none());
    }
    #[test]
    fn an_affine_route_returns_the_exact_rational_source_interpolant(){
        let h=|i:f64|i/2.;
        let (q,i)=vheld(-0.375,&h);
        let x=run(&refs(&h),&sweeps(&h),&[q],0);
        assert_eq!(x.lead_cubic,Some([Some(0.);2]));
        assert_eq!(x.points[0].reason,"registered_affine_or_constant_cell");
        assert_eq!(x.points[0].current_a,Some([Some(i);2]));
        // Rational 1/3 on the affine zero-route held line I=ξ/3.
        let h0=|_:f64|0.;let s=[1.,2.,4.].map(|l|sw(l,&[0.,3.],&|x|x/3.,&h0));
        let y=run(&refs(&h0),&s,&[1.],0);let b=y.points[0].current_a.unwrap().map(Option::unwrap);
        assert_eq!(y.score_current_band(0,b).unwrap(),Some(true));assert_ne!(b[0],b[1]);
        assert_eq!(y.score_current_band(0,[b[0];2]).unwrap(),Some(false));
        assert_eq!(y.score_current_band(0,[b[1];2]).unwrap(),Some(false));
    }
    #[test]
    fn constant_current_cell_and_single_supported_knot(){
        let mut s=[1.,2.,4.].map(|l|sw(l,&[-1.,1.],&|_|2.,&hl));
        let p=refs(&hl);let x=run(&p,&s,&[hl(2.)-0.5,hl(2.)+0.5],0);
        for k in &x.points{assert_eq!(k.current_a,Some([Some(2.);2]));}
        s[1]=sw(2.,&[0.],&|_|2.,&hl);
        let y=run(&p,&s,&[hl(2.),hl(2.)+0.25],64);
        assert_eq!((y.supported_knots,y.supported_cells),(1,0));
        assert!(y.points[0].current_a.is_some());assert!(y.points[1].current_a.is_none());
    }
    #[test]
    fn negative_lift_and_turning_or_duplicate_coordinates_abstain(){
        let s=[1.,2.,4.].map(|l|sw(l,&[-1.,1.],&|x|if l==1.{10.*x}else{x},&hl));
        assert_eq!(run(&refs(&hl),&s,&[0.],32).reason,"lifted_held_current_not_monotone");
        let mut s=sweeps(&hl);s[0].port_v[1]=hl(s[0].current_a[1])-2.;
        assert_eq!(run(&refs(&hl),&s,&[0.],32).reason,"transformed_source_turn_or_duplicate");
        let mut s=sweeps(&hl);s[0].port_v[1]=hl(s[0].current_a[1])+3.;
        assert_eq!(run(&refs(&hl),&s,&[0.],32).reason,"transformed_source_turn_or_duplicate");
    }
    #[test]
    fn independent_signed_range_binds_the_predicted_current_not_just_training(){
        let p=refs(&hl);let s=[1.,2.,4.].map(|l|sw(l,&[-1.,1.],&|x|l*x,&hl));
        let q=[0.,0.25+hl(4.),5./16.+hl(5.)];
        let x=forecast_square_registered_port_iv(&p,&s,16.,&q,[-4.,4.],true,0).unwrap();
        assert!(x.points[0].current_a.is_some());assert_eq!(x.score_current_band(1,[4.;2]).unwrap(),Some(true));assert_eq!(x.points[2].reason,"held_current_outside_qualified_path_range");
        assert_eq!(x.score_current_band(2,[-1000.,1000.]).unwrap(),None);
        let y=forecast_square_registered_port_iv(&p,&s,16.,&q,[-3.,3.],true,8).unwrap();
        assert_eq!(y.reason,"reference_or_source_outside_qualified_current_range");
    }
    #[test]
    fn malformed_roster_and_calibration_are_not_guessed(){
        let mut p=refs(&hl);let mut s=sweeps(&hl);
        p[2].id=p[0].id.clone();assert!(forecast_square_registered_port_iv(&p,&s,3.,&[0.],[-32.,32.],true,0).is_err());
        let p=refs(&hl);assert!(forecast_square_registered_port_iv(&p,&s,2.,&[0.],[-32.,32.],true,0).is_err());
        for q in [vec![],vec![0.,0.],vec![1.,0.,2.]]{assert!(forecast_square_registered_port_iv(&p,&s,3.,&q,[-32.,32.],true,0).is_err())}
        assert_eq!(forecast_square_registered_port_iv(&p,&s,3.,&[0.],[-32.,32.],false,0).unwrap().status,PortIvStatus::Hold);
        s[1].interpolate.pop();assert!(forecast_square_registered_port_iv(&p,&s,3.,&[0.],[-32.,32.],true,0).is_err());
    }
}
