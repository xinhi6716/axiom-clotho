//! Preissue raw 1×/m× parallel-cell transfer without choosing a fixture polynomial.
//!
//! At *independently qualified, actually attained* per-cell j, write terminal
//! W(m,L,j)=X_L(j)+H(mj). The two sizes have separate local laws. Nodes are
//! H(q), Z_L(j)=-X_L(j), and an origin. Every raw measurement is an interval
//! for one node difference. Independent derivative bounds give the two secant
//! inequalities on adjacent nodes of each function. Finite feasible potentials
//! therefore extend by linear interpolation to absolutely continuous functions
//! on the declared apertures, with the declared slopes almost everywhere.
//! This is sharp for that class, not for a narrower everywhere-C1 class.
//!
//! A negative directed cycle proves incompatibility; shortest-path differences
//! give exact coordinate projections. Register two second-size pairs and an
//! independent same-path metal SHORT *without their voltages*. Score all seven
//! nonempty subsets of their delayed raw bands under one fixture. Cartesian
//! raw voltage tolerances, matching branches/state/plane/order, independently
//! qualified equal sharing, and prior aperture/slope bounds are premises, not
//! conclusions. Failure does not identify a material or mechanism.

use crate::iv_forest_rational::Rat;
use crate::iv_square_held_standards_joint::{ParallelCalibration, ParallelRegistration, ShortRegistration};
use crate::iv_square_joint_exact_triplet::cf;
use std::collections::BTreeSet;

type Band = [f64; 2];
pub type GraphBracket = [Option<f64>; 2];
pub type GraphExact = (bool, Vec<String>);
fn f(x:f64)->Rat { Rat::from_f64(x) }
fn z()->Rat { Rat::from_i64(0) }
fn neg(x:&Rat)->Rat { z().sub(x) }
fn band(a:Band)->bool { a[0].is_finite() && a[1].is_finite() && a[0]<=a[1] }
fn inside(x:f64, a:Band)->bool { a[0]<=x && x<=a[1] }
fn id(x:&str)->bool { !x.is_empty() && x.len()<=128 && x.trim()==x && !x.chars().any(char::is_control) }
fn valid(r:&ParallelRegistration)->bool {
    id(&r.id) && r.side.is_finite() && r.side>0. && r.copies>=2 &&
        r.single_current_a.is_finite() && r.array_total_a.is_finite()
}
fn matched(r:&ParallelRegistration)->bool {
    f(r.single_current_a).mul(&Rat::from_i64(i64::from(r.copies)))==f(r.array_total_a)
}
fn same(a:f64,b:f64)->bool {a.to_bits()==b.to_bits()}
fn same_reg(a:&ParallelRegistration,b:&ParallelRegistration)->bool {
    a.id==b.id && same(a.side,b.side) && a.copies==b.copies &&
        same(a.single_current_a,b.single_current_a) && same(a.array_total_a,b.array_total_a)
}

#[derive(Clone,Debug)]
pub struct ShapeFreeDesign {
    /// In array order these are targets C and D; both must be the same second size.
    pub second:[ParallelRegistration;2],
    pub short:ShortRegistration,
}
#[derive(Clone,Debug)]
pub struct ShapeFreeObserved {
    /// The four raw terminal readings are not prematurely reduced to differences.
    pub second:[ParallelCalibration;2],
    pub short:ShortRegistration,
    /// Known metal voltage, if nonnegligible, has already been independently removed.
    pub corrected_short_v:Band,
}
#[derive(Clone,Debug)]
pub struct ShapeFreeSpec {
    pub fixture_current_a:Band,
    pub fixture_slope_ohm:Band,
    /// Original size, then held size; these domains and bounds are independent.
    pub local_current_a:[Band;2],
    pub minus_local_slope_ohm:[Band;2],
    /// Impose H(0)=0 only if independently justified and 0 is in the fixture aperture.
    pub zero_drop_at_zero_qualified:bool,
    pub route_branches_and_derivatives_qualified:bool,
}
#[derive(Clone,Debug)]
pub struct LocalAnchor {
    pub id:String, pub side:f64, pub attained_current_a:f64,
    /// Independent original-size local X, not a second terminal reading.
    pub local_voltage_v:Band, pub qualified:bool,
}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum ShapeFreeStatus { Issued, Hold, TrainingIncompatible }
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum ShapeFreeTarget { ContrastC, ContrastD, CorrectedShort }
#[derive(Clone,Copy,Debug,PartialEq)]
pub enum ShapeFreeNode { Origin, Fixture(f64), NegativeTrainingLocal(f64), NegativeHeldLocal(f64) }

/// Sharp lower/upper endpoints. A missing endpoint is unbounded, unlike an
/// individual missing display neighbor (finite exact value with f64 overflow).
#[derive(Clone,Debug)]
pub struct ShapeFreeProjection { lo:Option<Rat>, hi:Option<Rat> }
impl ShapeFreeProjection {
    pub fn bounds_v(&self)->[Option<GraphBracket>;2] {
        [self.lo.as_ref().map(Rat::bracket),self.hi.as_ref().map(Rat::bracket)]
    }
    pub fn bounds_cf(&self)->[Option<GraphExact>;2] {
        [self.lo.as_ref().map(cf),self.hi.as_ref().map(cf)]
    }
}
/// For a contradiction, `potential[to] - potential[from] <= upper_v` for
/// every step; endpoints close and their upper bounds sum to minus deficit.
#[derive(Clone,Debug)]
pub struct GraphCycleStep {
    pub from:ShapeFreeNode, pub to:ShapeFreeNode, pub source:String, upper:Rat,
}
impl GraphCycleStep {
    pub fn upper_v(&self)->GraphBracket { self.upper.bracket() }
    pub fn upper_cf(&self)->GraphExact { cf(&self.upper) }
}
#[derive(Clone,Debug)]
pub struct GraphContradiction { pub steps:Vec<GraphCycleStep>, deficit:Rat }
impl GraphContradiction {
    pub fn deficit_v(&self)->GraphBracket { self.deficit.bracket() }
    pub fn deficit_cf(&self)->GraphExact { cf(&self.deficit) }
}
#[derive(Clone,Debug)]
pub struct GraphWitness { coordinates:Vec<ShapeFreeNode>, values:Vec<Rat> }
impl GraphWitness {
    /// The ordinates of one simultaneous piecewise-linear witness; local nodes are -X.
    pub fn nodes_v(&self)->Vec<(ShapeFreeNode,GraphBracket)> {
        self.coordinates.iter().copied().zip(self.values.iter().map(Rat::bracket)).collect()
    }
    pub fn node_cf(&self,i:usize)->Option<GraphExact> {self.values.get(i).map(cf)}
}
#[derive(Clone,Debug)]
pub struct ShapeFreeScore {
    /// Index mask-1, with bits 1=C, 2=D, 4=SHORT. Each included pair contributes
    /// both raw readings, with its own size's SAME local law in every subset.
    pub subset_compatible:[bool;7],
    pub joint_witness:Option<GraphWitness>, pub joint_contradiction:Option<GraphContradiction>,
}
#[derive(Clone,Debug)]
struct Edge<T> { u:usize,v:usize,w:T, group:u8 }
#[derive(Clone,Debug)]
struct Rows { e:Vec<Edge<Rat>>, names:Vec<String> }
impl Rows {
    fn new()->Self {Self{e:vec![],names:vec![]}}
    fn band(&mut self, u:usize,v:usize,lo:Rat,hi:Rat,tag:String,group:u8) {
        self.e.push(Edge{u,v,w:hi,group});self.names.push(format!("{tag}:upper"));
        self.e.push(Edge{u:v,v:u,w:neg(&lo),group});self.names.push(format!("{tag}:lower"));
    }
    fn raw(&mut self,u:usize,v:usize,b:Band,tag:String,group:u8) {
        self.band(u,v,f(b[0]),f(b[1]),tag,group);
    }
}
trait Weight:Clone+Ord {fn zero()->Self;fn plus(&self,other:&Self)->Self;}
impl Weight for Rat {fn zero()->Self{z()}fn plus(&self,o:&Self)->Self{self.add(o)}}
impl Weight for i128 {fn zero()->Self{0}fn plus(&self,o:&Self)->Self{self+o}}
struct Walk<W>{d:Vec<Option<W>>,pred:Vec<Option<usize>>,cycle:Vec<usize>}
// All-zero initialization is an implicit super-source to ALL components.
// A true source gives shortest paths in an already-feasible base system.
fn walk<W:Weight>(n:usize,edges:&[Edge<W>],src:Option<usize>,mask:u8)->Walk<W>{
    let mut d:Vec<Option<W>>=(0..n).map(|i| if src.is_none()||src==Some(i){Some(W::zero())}else{None}).collect();
    let mut pred=vec![None;n]; let mut cycle=Vec::new();
    for round in 0..n {
        let mut last=None;
        for (k,e) in edges.iter().enumerate(){
            if e.group!=0 && e.group&mask==0 {continue;}
            if let Some(x)=&d[e.u] {
                let a=x.plus(&e.w);
                if d[e.v].as_ref().map_or(true,|b| a<*b) {
                    d[e.v]=Some(a);pred[e.v]=Some(k);last=Some(e.v);
                }
            }
        }
        let Some(mut i)=last else{break;};
        if round+1==n {
            for _ in 0..n {i=edges[pred[i].expect("relaxed cycle predecessor")].u;}
            let start=i;
            loop {let k=pred[i].unwrap();cycle.push(k);i=edges[k].u;if i==start{break;}}
            cycle.reverse();
        }
    }
    Walk{d,pred,cycle}
}
struct Layout {q:[Vec<f64>;3],off:[usize;3]}
impl Layout {
    fn at(&self,g:usize,x:f64)->usize {self.off[g]+self.q[g].binary_search_by(|y|y.partial_cmp(&x).unwrap()).unwrap()}
    fn nodes(&self)->Vec<ShapeFreeNode>{
        let mut n=vec![ShapeFreeNode::Origin];
        for (g,xs) in self.q.iter().enumerate(){for &x in xs{n.push(match g{
            0=>ShapeFreeNode::Fixture(x),1=>ShapeFreeNode::NegativeTrainingLocal(x),_=>ShapeFreeNode::NegativeHeldLocal(x)
        });}} n
    }
}
fn certificate<'a>(iter:impl Iterator<Item=(&'a Edge<Rat>,&'a str)>,nodes:&[ShapeFreeNode])->GraphContradiction {
    let mut sum=z();let mut steps=Vec::new();
    for(e,s)in iter {sum=sum.add(&e.w);steps.push(GraphCycleStep{from:nodes[e.u],to:nodes[e.v],source:s.to_owned(),upper:e.w.clone()});}
    debug_assert!(sum<z());GraphContradiction{steps,deficit:neg(&sum)}
}
#[derive(Clone,Debug)]
struct Tree {d:Vec<Option<Rat>>,pred:Vec<Option<usize>>}
#[derive(Clone,Debug)]
struct Base {
    nodes:Vec<ShapeFreeNode>, rows:Rows, terms:Vec<usize>, trees:Vec<Tree>,
    projected:Vec<Edge<Rat>>, packed:Vec<Option<(i64,i32)>>,
    // compact indices: [origin; three nodes per raw pair = H(j), H(mj), Z_second(j); H(short)]
    slots:[usize;8],
}
/// Exact mantissa and binary exponent, excluding zeros, for the fast-path solver.
fn dy(x:f64)->(i64,i32){
    let b=x.to_bits();let e=((b>>52)&2047) as i32;
    let m=(b&((1u64<<52)-1)) | (u64::from(e!=0)<<52);
    if m==0{return (0,0);}
    let k=m.trailing_zeros();let v=(m>>k) as i64;
    (if b>>63==0{v}else{-v},(if e==0{-1074}else{e-1075})+k as i32)
}
fn packable(x:&Rat)->Option<(i64,i32)>{
    let b=x.bracket();let a=b[0]?;if b[1]==Some(a) {Some(dy(a))}else{None}
}
// If all arc weights are exactly representable on this narrow common lattice, use
// i128 Bellman-Ford. At most 8 nodes and 66 edges, hence < 530 relaxations along
// any walk considered. Reserving 14 high bits covers *even infeasible* graphs.
// Otherwise fall back to arbitrary-width rationals, with identical stopping rules.
fn pack(es:&[Edge<Rat>],ds:&[Option<(i64,i32)>])->Option<Vec<Edge<i128>>>{
    let mut low=i32::MAX;let mut high=i32::MIN;
    for &q in ds{let(m,k)=q?;if m!=0{low=low.min(k);high=high.max(k+63-m.unsigned_abs().leading_zeros() as i32);}}
    if low==i32::MAX {low=0;high=0;}
    if high-low>111{return None;}
    Some(es.iter().zip(ds).map(|(e,x)|{
        let(m,k)=x.unwrap();Edge{u:e.u,v:e.v,group:e.group,w:if m==0{0}else{i128::from(m)<<(k-low)}}
    }).collect())
}

#[derive(Clone,Debug)]
pub struct ShapeFreeForecast {
    pub status:ShapeFreeStatus, pub reason:&'static str, pub training_contradiction:Option<GraphContradiction>,
    design:ShapeFreeDesign, base:Option<Base>,
}
/// Register 1..64 original-size raw pairs, an optional independent original-size
/// local anchor, and design-only held currents. A failed premise is HOLD; a
/// contradictory, qualified calibration returns its actual negative cycle.
pub fn issue_shape_free_standards(training:&[ParallelCalibration],anchor:Option<&LocalAnchor>,design:&ShapeFreeDesign,spec:&ShapeFreeSpec)->Result<ShapeFreeForecast,String>{
    let mut result=ShapeFreeForecast{status:ShapeFreeStatus::Hold,reason:"unqualified_route_current_size_or_aperture",training_contradiction:None,design:design.clone(),base:None};
    let h=&design.short;
    if training.is_empty()||training.len()>64||!id(&h.id)||!h.total_current_a.is_finite()||
        !band(spec.fixture_current_a)||!band(spec.fixture_slope_ohm)||!spec.local_current_a.iter().copied().all(band)||
        !spec.minus_local_slope_ohm.iter().copied().all(band){return Err("need 1..64 training pairs and finite named, ordered inputs".into());}
    let l=training[0].registration.side;let l2=design.second[0].side;
    let mut ids=BTreeSet::new();ids.insert(h.id.as_str());
    let mut ok=h.qualified && spec.route_branches_and_derivatives_qualified && l!=l2 &&
        inside(h.total_current_a,spec.fixture_current_a) && (!spec.zero_drop_at_zero_qualified || inside(0.,spec.fixture_current_a));
    let mut q:[Vec<f64>;3]=[spec.fixture_current_a.to_vec(),spec.local_current_a[0].to_vec(),spec.local_current_a[1].to_vec()];
    q[0].push(h.total_current_a);if spec.zero_drop_at_zero_qualified{q[0].push(0.);}
    for(i,c)in training.iter().enumerate(){if !band(c.single_terminal_v)||!band(c.array_terminal_v){return Err(format!("invalid training voltage band at {i}"));}}
    for (g,r) in training.iter().map(|c|(1,&c.registration)).chain(design.second.iter().map(|c|(2,c))){
        if !valid(r)||!ids.insert(r.id.as_str()){return Err("malformed or repeated parallel acquisition ID/registration".into());}
        ok &= r.qualified && matched(r) && r.side==if g==1{l}else{l2} && inside(r.single_current_a,spec.local_current_a[g-1])
            && inside(r.single_current_a,spec.fixture_current_a) && inside(r.array_total_a,spec.fixture_current_a);
        q[0].extend([r.single_current_a,r.array_total_a]);q[g].push(r.single_current_a);
    }
    if let Some(a)=anchor{
        if !id(&a.id)||!ids.insert(a.id.as_str())||!a.side.is_finite()||a.side<=0.||!a.attained_current_a.is_finite()||!band(a.local_voltage_v){
            return Err("malformed or repeated independent local anchor".into());}
        ok &= a.qualified && a.side==l && inside(a.attained_current_a,spec.local_current_a[0]);q[1].push(a.attained_current_a);
    }
    if !ok{return Ok(result);}
    for x in &mut q {for t in x.iter_mut(){if *t==0.{*t=0.;}}x.sort_by(|a,b|a.partial_cmp(b).unwrap());x.dedup();}
    let off=[1,1+q[0].len(),1+q[0].len()+q[1].len()];let layout=Layout{q,off};let nodes=layout.nodes();
    let n=nodes.len();let mut rows=Rows::new();let slopes=[spec.fixture_slope_ohm,spec.minus_local_slope_ohm[0],spec.minus_local_slope_ohm[1]];
    for (g,xs) in layout.q.iter().enumerate(){for(i,a)in xs.windows(2).enumerate(){
        let d=f(a[1]).sub(&f(a[0]));rows.band(off[g]+i,off[g]+i+1,d.mul(&f(slopes[g][0])),d.mul(&f(slopes[g][1])),format!("slope[{g}]:{}..{}",a[0],a[1]),0);
    }}
    if spec.zero_drop_at_zero_qualified{rows.raw(0,layout.at(0,0.),[0.,0.],"H(0)=0".into(),0);}
    for c in training{let r=&c.registration;let t=layout.at(1,r.single_current_a);
        rows.raw(t,layout.at(0,r.single_current_a),c.single_terminal_v,format!("{}:single",r.id),0);
        rows.raw(t,layout.at(0,r.array_total_a),c.array_terminal_v,format!("{}:array",r.id),0);
    }
    if let Some(a)=anchor{rows.raw(layout.at(1,a.attained_current_a),0,a.local_voltage_v,format!("{}:local-X",a.id),0);}
    let check=walk(n,&rows.e,None,0);
    if !check.cycle.is_empty(){result.status=ShapeFreeStatus::TrainingIncompatible;result.reason="negative_training_cycle";
        result.training_contradiction=Some(certificate(check.cycle.iter().map(|&k|(&rows.e[k],rows.names[k].as_str())),&nodes));return Ok(result);}
    let mut raw=[0;8];for(k,r)in design.second.iter().enumerate(){
        let i=1+3*k;raw[i]=layout.at(0,r.single_current_a);raw[i+1]=layout.at(0,r.array_total_a);raw[i+2]=layout.at(2,r.single_current_a);
    }raw[7]=layout.at(0,h.total_current_a);
    let mut terms=raw.to_vec();terms.sort_unstable();terms.dedup();
    let slots=raw.map(|i|terms.binary_search(&i).unwrap());let mut trees=Vec::new();let mut projected=Vec::new();
    for (s,&u)in terms.iter().enumerate(){let w=walk(n,&rows.e,Some(u),0);debug_assert!(w.cycle.is_empty());
        for(t,&v)in terms.iter().enumerate(){if s!=t{if let Some(x)=&w.d[v]{projected.push(Edge{u:s,v:t,w:x.clone(),group:0});}}}
        trees.push(Tree{d:w.d,pred:w.pred});
    }
    let packed=projected.iter().map(|e|packable(&e.w)).collect();
    result.base=Some(Base{nodes,rows,terms,trees,slots,projected,packed});result.status=ShapeFreeStatus::Issued;result.reason="raw_training_only_exact_shape_free_support";Ok(result)
}
impl ShapeFreeForecast {
    /// Individually sharp pre-reveal projections, not their joint Cartesian product.
    pub fn projection(&self,target:ShapeFreeTarget)->Option<ShapeFreeProjection> {
        let b=self.base.as_ref()?;let (a,c)=match target {ShapeFreeTarget::ContrastC=>(1,2),ShapeFreeTarget::ContrastD=>(4,5),ShapeFreeTarget::CorrectedShort=>(0,7)};
        let(u,v)=(b.slots[a],b.slots[c]);
        Some(ShapeFreeProjection{lo:b.trees[v].d[b.terms[u]].as_ref().map(neg),hi:b.trees[u].d[b.terms[v]].clone()})
    }
    /// All seven independently tested subset decisions, with a materialized raw
    /// witness or an expanded, named original-edge contradiction for the joint.
    /// Unqualified or changed delayed registrations are not scientific failures.
    pub fn score(&self,held:&ShapeFreeObserved)->Result<ShapeFreeScore,String>{
        let b=self.base.as_ref().ok_or("no qualified issued forecast")?;let s=&held.short;
        if !s.qualified || !same(s.total_current_a,self.design.short.total_current_a)||s.id!=self.design.short.id||!band(held.corrected_short_v){
            return Err("SHORT must retain its frozen qualified registration and provide a finite corrected band".into());
        }
        let mut add=Rows::new();
        for(i,(row,r))in held.second.iter().zip(&self.design.second).enumerate(){
            if !row.registration.qualified||!same_reg(&row.registration,r)||!band(row.single_terminal_v)||!band(row.array_terminal_v){
                return Err("both second-size records must retain their frozen qualified registrations and finite raw bands".into());}
            let k=1+3*i;let g=1<<i;
            add.raw(b.slots[k+2],b.slots[k],row.single_terminal_v,format!("{}:single",r.id),g);
            add.raw(b.slots[k+2],b.slots[k+1],row.array_terminal_v,format!("{}:array",r.id),g);
        }
        add.raw(b.slots[0],b.slots[7],held.corrected_short_v,format!("{}:SHORT",s.id),4);
        let mut packed=b.packed.clone();packed.extend(add.e.iter().map(|e|packable(&e.w)));
        let mut es=b.projected.clone();es.extend(add.e.iter().cloned());let short=pack(&es,&packed);
        let m=b.terms.len();let solve=|mask|->(Vec<Option<usize>>,Vec<usize>) {
            if let Some(small)=short.as_ref(){let w=walk(m,small,None,mask);(w.pred,w.cycle)}
            else{let w=walk(m,&es,None,mask);(w.pred,w.cycle)}
        };
        let mut subset=[false;7];for mask in 1..7u8{subset[usize::from(mask)-1]=solve(mask).1.is_empty();}
        let (pred,cycle)=solve(7);subset[6]=cycle.is_empty();
        let mut report=ShapeFreeScore{subset_compatible:subset,joint_witness:None,joint_contradiction:None};
        if !cycle.is_empty() {
            // Expand projected shortest arcs back into original named constraints.
            let mut chain:Vec<(Edge<Rat>,String)>=Vec::new();
            for k in cycle{let e=&es[k];if k<b.projected.len(){
                let(mut v,u)=(b.terms[e.v],b.terms[e.u]);let mut path=Vec::new();
                while v!=u {let p=b.trees[e.u].pred[v].expect("reachable shortest-path predecessor");
                    path.push(p);v=b.rows.e[p].u;}
                for p in path.into_iter().rev(){chain.push((b.rows.e[p].clone(),b.rows.names[p].clone()));}
            }else{
                let mut a=e.clone();a.u=b.terms[e.u];a.v=b.terms[e.v];
                chain.push((a,add.names[k-b.projected.len()].clone()));
            }}
            report.joint_contradiction=Some(certificate(chain.iter().map(|(e,s)|(e,s.as_str())),&b.nodes));
        }else{
            // Recover exact compact potentials using their predecessor forest; this
            // works also when the narrow common-lattice i128 path was selected.
            let mut p=vec![z();m];for(i,pi)in p.iter_mut().enumerate(){let mut u=i;
                for _ in 0..m {if let Some(k)=pred[u]{*pi=pi.add(&es[k].w);u=es[k].u;}else{break;}}
                debug_assert!(pred[u].is_none());}
            // Extension by the min of shortest-path cones equals p on frozen nodes
            // and respects every original arc by the triangle inequality. Every
            // base component contains a terminal (fixture, each Z, or origin).
            let origin=&p[b.slots[0]];let values=(0..b.nodes.len()).map(|v|{
                b.trees.iter().zip(&p).filter_map(|(t,pi)|t.d[v].as_ref().map(|d|pi.add(d))).min()
                    .expect("bidirectional finite-band component contains a terminal").sub(origin)
            }).collect::<Vec<_>>();
            debug_assert!(b.rows.e.iter().all(|e|values[e.v].sub(&values[e.u])<=e.w));
            debug_assert!(add.e.iter().all(|e|values[b.terms[e.v]].sub(&values[b.terms[e.u]])<=e.w));
            report.joint_witness=Some(GraphWitness{coordinates:b.nodes.clone(),values});
        }Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn h(q:f64)->f64 {q/8.+q*q*q/2.}
    fn reg(id:&str,side:f64,copies:u32,j:f64)->ParallelRegistration{
        ParallelRegistration{id:id.into(),side,copies,single_current_a:j,array_total_a:j*f64::from(copies),qualified:true}
    }
    fn v(x:f64,s:f64)->Band{[x-s,x+s]}
    fn raw(r:ParallelRegistration,offset:f64,delta:f64,s:f64)->ParallelCalibration{
        let x=offset-r.single_current_a;ParallelCalibration{single_terminal_v:v(x+h(r.single_current_a),s),
            array_terminal_v:v(x+h(r.array_total_a)+delta,s),registration:r}
    }
    fn setup(s:f64)->(Vec<ParallelCalibration>,LocalAnchor,ShapeFreeDesign,ShapeFreeSpec){
        let training=(4..=16).map(|k|raw(reg(&format!("train-{k}"),1.,2,f64::from(k)/16.),3.,0.,s)).collect();
        let anchor=LocalAnchor{id:"independent-local".into(),side:1.,attained_current_a:0.25,local_voltage_v:v(2.75,s),qualified:true};
        let d=ShapeFreeDesign{second:[reg("C",2.,3,0.25),reg("D",2.,3,0.375)],
            short:ShortRegistration{id:"metal".into(),total_current_a:1.125,qualified:true}};
        let spec=ShapeFreeSpec{fixture_current_a:[0.,2.],fixture_slope_ohm:[1./16.,7.],local_current_a:[[0.25,1.];2],
            minus_local_slope_ohm:[[15./16.,17./16.];2],zero_drop_at_zero_qualified:true,route_branches_and_derivatives_qualified:true};
        (training,anchor,d,spec)
    }
    fn obs(d:&ShapeFreeDesign,delta:[f64;3],s:f64)->ShapeFreeObserved{
        ShapeFreeObserved{second:[raw(d.second[0].clone(),3.125,delta[0],s),raw(d.second[1].clone(),3.125,delta[1],s)],
            short:d.short.clone(),corrected_short_v:v(h(d.short.total_current_a)+delta[2],s)}
    }
    #[test]
    fn synthetic_225_raw_targets_three_tolerances_with_and_without_local_anchor(){
        let a=1./2048.;
        for (s,expected) in [(0.,25),(1./32768.,73),(1./16384.,117)]{
            let(tr,anchor,design,spec)=setup(s);
            for anchor_present in [true,false]{let forecast=issue_shape_free_standards(&tr,anchor_present.then_some(&anchor),&design,&spec).unwrap();
                assert_eq!(forecast.status,ShapeFreeStatus::Issued);let mut count=0;
                for c in -2..=2{for d in -4..=4{for t in -2..=2{
                    let read=obs(&design,[f64::from(c)*a/2.,f64::from(d)*a/2.,f64::from(t)*a/2.],s);
                    let got=forecast.score(&read).unwrap();
                    assert_eq!(&got.subset_compatible[..6],&[true;6]);
                    assert_eq!(got.joint_witness.is_some(),got.subset_compatible[6]);
                    assert_eq!(got.joint_contradiction.is_some(),!got.subset_compatible[6]);
                    if let Some(cert)=&got.joint_contradiction{
                        assert!(cert.deficit>z());
                        for i in 0..cert.steps.len(){assert_eq!(cert.steps[i].to,cert.steps[(i+1)%cert.steps.len()].from);}
                        assert_eq!(cert.steps.iter().fold(cert.deficit.clone(),|p,e|p.add(&e.upper)),z());
                    }
                    count+=usize::from(got.subset_compatible[6]);
                }}}
                assert_eq!(count,if anchor_present{expected}else{225});
            }
        }
    }
    #[test]
    fn exact_contradiction_and_witness_raw_inequalities_without_using_cubic_to_fit(){
        let(tr,anchor,d,spec)=setup(1./32768.);let p=issue_shape_free_standards(&tr,Some(&anchor),&d,&spec).unwrap();
        let bad=p.score(&obs(&d,[1./2048.,0.,0.],1./32768.)).unwrap();assert_eq!(bad.subset_compatible,[true,true,true,true,true,true,false]);
        let cert=bad.joint_contradiction.unwrap();assert_eq!(cert.deficit_v(),[Some(7./32768.);2]);
        assert!(cert.steps.iter().any(|s|s.source.starts_with("independent-local:")));
        let good=p.score(&obs(&d,[0.;3],1./32768.)).unwrap().joint_witness.unwrap();
        assert_eq!(good.values[0],z());assert!(good.nodes_v().iter().any(|(n,_)|matches!(n,ShapeFreeNode::NegativeHeldLocal(_))));
        let interval=p.projection(ShapeFreeTarget::CorrectedShort).unwrap();assert!(interval.lo.unwrap()<=f(h(1.125)));
        assert!(interval.hi.unwrap()>=f(h(1.125)));
    }
    #[test]
    fn sharp_forecast_endpoints_attained_and_unanchored_absolute_short_unbounded(){
        let(tr,_,mut d,mut spec)=setup(0.);
        // Collapse to frozen fixture slope, retain distinct local functions. No
        // absolute LOCAL anchor and no H(0) anchor leaves an additive gauge.
        spec.fixture_slope_ohm=[0.5,0.5];spec.zero_drop_at_zero_qualified=false;
        let mut train=tr[0].clone();train.single_terminal_v=[2.,2.];train.array_terminal_v=[2.125,2.125];
        let p=issue_shape_free_standards(&[train],None,&d,&spec).unwrap();
        assert_eq!(p.projection(ShapeFreeTarget::CorrectedShort).unwrap().bounds_v(),[None,None]);
        assert_eq!(p.projection(ShapeFreeTarget::ContrastC).unwrap().bounds_v(),[Some([Some(0.25);2]);2]);
        let good=ShapeFreeObserved{second:[
            ParallelCalibration{registration:d.second[0].clone(),single_terminal_v:[1.,1.],array_terminal_v:[1.25,1.25]},
            ParallelCalibration{registration:d.second[1].clone(),single_terminal_v:[0.9375,0.9375],array_terminal_v:[1.3125,1.3125]}],
            short:d.short.clone(),corrected_short_v:[1000.,1000.]};
        assert_eq!(p.score(&good).unwrap().subset_compatible,[true;7]);
        d.second[0].array_total_a=f64::from_bits(d.second[0].array_total_a.to_bits()+1);
        assert_eq!(issue_shape_free_standards(&tr,None,&d,&spec).unwrap().status,ShapeFreeStatus::Hold);
    }
    #[test]
    fn stale_metadata_aliases_qualification_and_training_contradiction_never_issue_as_success(){
        let(mut tr,a,d,mut spec)=setup(0.);
        let mut bad=obs(&d,[0.;3],0.);bad.second[0].registration.id="not-C".into();
        assert!(issue_shape_free_standards(&tr,Some(&a),&d,&spec).unwrap().score(&bad).is_err());
        let mut wrong=d.clone();wrong.second[0].id=wrong.short.id.clone();
        assert!(issue_shape_free_standards(&tr,None,&wrong,&spec).is_err());
        spec.route_branches_and_derivatives_qualified=false;
        assert_eq!(issue_shape_free_standards(&tr,None,&d,&spec).unwrap().status,ShapeFreeStatus::Hold);
        spec.route_branches_and_derivatives_qualified=true;tr[0].array_terminal_v=[-500.,-500.];
        let e=issue_shape_free_standards(&tr,None,&d,&spec).unwrap();
        assert_eq!(e.status,ShapeFreeStatus::TrainingIncompatible);assert!(e.training_contradiction.unwrap().deficit>z());
    }
    #[test]
    fn arbitrary_precision_solver_preserves_subnormal_slope_products_and_ties(){
        let tiny=f64::from_bits(1);let mut t=reg("original",1.,2,tiny);
        let source=ParallelCalibration{registration:t.clone(),single_terminal_v:[0.,tiny],array_terminal_v:[0.,tiny]};
        t.id="second-a".into();t.side=2.;let mut t2=t.clone();t2.id="second-b".into();
        let d=ShapeFreeDesign{second:[t,t2],short:ShortRegistration{id:"short".into(),total_current_a:tiny,qualified:true}};
        let spec=ShapeFreeSpec{fixture_current_a:[0.,tiny*2.],fixture_slope_ohm:[tiny,tiny],local_current_a:[[tiny,tiny];2],
            minus_local_slope_ohm:[[0.;2];2],zero_drop_at_zero_qualified:true,route_branches_and_derivatives_qualified:true};
        let p=issue_shape_free_standards(&[source],None,&d,&spec).unwrap();
        let a=p.projection(ShapeFreeTarget::CorrectedShort).unwrap();
        assert_eq!(a.bounds_v(),[Some([Some(0.),Some(tiny)]);2]);assert_eq!(a.lo.as_ref().unwrap(),&f(tiny).mul(&f(tiny)));
        let raw=d.second.clone().map(|registration|ParallelCalibration{registration,single_terminal_v:[0.,tiny],array_terminal_v:[0.,tiny]});
        let mut saw=ShapeFreeObserved{second:raw,short:d.short.clone(),corrected_short_v:[0.,0.]};
        assert!(!p.score(&saw).unwrap().subset_compatible[6]);saw.corrected_short_v=[0.,tiny];
        assert_eq!(p.score(&saw).unwrap().subset_compatible,[true;7]);
    }
}
