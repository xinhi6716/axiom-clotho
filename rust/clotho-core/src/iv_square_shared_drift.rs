//! A fourth terminal current, issued from three reads on the same unknown
//! affine-drifting voltage meter. The independent training edges have known
//! calibration. All compatible reads obey
//! `x_j = indicated_j + a + b*(time_j - fourth_time) - r I_j - k I_j^3`.
//! The offset and slope are shared, not three separately adjustable errors.
//!
//! Scope: one aligned, closed, independently qualified source edge per
//! training size. Each source trajectory is absolutely continuous with a hard
//! derivative interval and both endpoints fixed. At common x, held current is
//! quadratic in drawn square side. An exact strict signed-slope bound makes
//! current order determine spatial order, NOT acquisition order. For each of
//! the four possible spatial insertions of the unknown read, the five source
//! bins must satisfy every bounded-transport subset cut, including
//! nonconsecutive subsets. These cuts are necessary and sufficient: subtract
//! lower capacities and apply the bipartite flow cut criterion; interpolate
//! each realizing allocation linearly within its bins.
//!
//! In variables (offset, drift, I, u), with u temporarily independent of I,
//! those conditions are rational halfplanes: selected widths are linear and
//! capacities are minima of affine functions. Eliminate offset and drift by
//! exact Fourier–Motzkin, clip the resulting (I,u) polygon, then impose
//! u = indicated_fourth - r I - k I^3 by exact closed cubic inequalities.
//! Empty, boundary and lower-dimensional projections are handled explicitly.
//! Binary64 endpoints enclose algebraic roots for display, not scoring.
//!
//! This is pointwise static support, not a drift fit or a claim that a real
//! hysteretic device can be reordered. Reproducible equivalent preparations,
//! effective times, attained meter readings, independent source registration,
//! a valid fixture, and exhaustive support must be established independently.

use crate::iv_cubic_closed_support::{solve_closed, Support};
use crate::iv_forest_rational::Rat;
use crate::iv_square_port_derivative::DerivativeSweep;
pub use crate::iv_square_registered_terminal::{
    RegisteredTerminalComponent as DriftComponent, RegisteredTerminalKind as DriftKind,
    RegisteredTerminalRelation as DriftRelation, RegisteredTerminalStatus as DriftStatus,
};
use std::cmp::Ordering::{Equal, Greater, Less};
use std::collections::BTreeMap;

fn z() -> Rat { Rat::from_i64(0) }
fn one() -> Rat { Rat::from_i64(1) }
fn f(x:f64) -> Rat { Rat::from_f64(x) }
fn neg(x:&Rat) -> Rat { z().sub(x) }
fn ordered(x:[f64;2]) -> bool { x[0].is_finite() && x[1].is_finite() && x[0]<=x[1] }
fn drop_v(i:&Rat,r:&Rat,k:&Rat) -> Rat { i.mul(&r.add(&k.mul(i).mul(i))) }

#[derive(Clone,Copy,Debug)]
pub struct TimedAchievedRead {
    pub indicated_v:f64,
    pub current_a:f64,
    pub effective_time:f64,
}

#[derive(Clone,Copy,Debug)]
pub struct SharedDriftQuery {
    pub held_side:f64,
    pub prefix:[TimedAchievedRead;3],
    /// Frozen, attained indication and effective time of the prospective read.
    /// No fourth measured current, local voltage, or offset witness is an input.
    pub fourth_indicated_v:f64,
    pub fourth_time:f64,
    pub r_ohm:f64,
    pub k_v_per_a3:f64,
    pub qualified_current_a:[f64;2],
    /// None means unrestricted. If both are supplied their box must be
    /// independently qualified in this exact time basis (offset AT fourth_time).
    pub offset_at_fourth_v:Option<[f64;2]>,
    pub drift_v_per_time:Option<[f64;2]>,
    pub independent_source_calibration:bool,
    pub common_affine_meter_and_fixture:bool,
    pub reproducible_branch_and_effective_times:bool,
    pub exhaustive_local_edge:bool,
}

#[derive(Clone,Debug)]
pub struct SharedDriftPrediction {
    pub status:DriftStatus,
    pub reason:&'static str,
    pub components:Vec<DriftComponent>,
    support:Option<Support>,
    aperture:[f64;2],
}
impl SharedDriftPrediction {
    /// Does a closed, delayed fourth-current observation intersect the exact
    /// preissued set? An unqualified band is not a rejection.
    pub fn score_current(&self, observed_a:[f64;2]) -> Result<DriftRelation,String> {
        if !ordered(observed_a) { return Err("finite ordered observed-current band required".into()); }
        let Some(s)=&self.support else {return Ok(DriftRelation::NoPrediction)};
        if observed_a[0]<self.aperture[0] || observed_a[1]>self.aperture[1] {return Ok(DriftRelation::NoPrediction);}
        Ok(if s.intersects(&observed_a.map(f))? {DriftRelation::IntersectsStaticSupport} else {DriftRelation::Disjoint})
    }
}

struct Edge { span:[Rat;2], endpoints:[Rat;2], slopes:[Rat;2], total:Rat }
struct Model {
    span:[Rat;2], endpoints:[Rat;2], increasing:bool,
    /// Upper aggregate increment over an arbitrary selected width w. Each pair
    /// (intercept,slope) is a supporting affine facet of its concave envelope.
    cap:Vec<[Rat;2]>,
}
enum Problem { Err(&'static str), Stop(DriftStatus,&'static str) }

fn model(sweeps:&[DerivativeSweep;3], q:&SharedDriftQuery, r:&Rat,k:&Rat) -> Result<Model,Problem> {
    use Problem::{Err as Input,Stop};
    let sf=[sweeps[0].side,sweeps[1].side,sweeps[2].side,q.held_side];
    if sf.iter().enumerate().any(|(j,t)|!t.is_finite() || *t<=0. || sf[..j].contains(t)) {
        return Err(Input("four distinct finite positive drawn sides required"));
    }
    let sides=sf.map(f);
    let ap=q.qualified_current_a.map(f);
    let mut edges=Vec::new();
    for (j,s) in sweeps.iter().enumerate() {
        if s.port_v.len()!=s.current_a.len() || s.port_v.is_empty() || s.slope_bounds.len()!=s.port_v.len()-1 ||
           s.port_v.iter().chain(&s.current_a).any(|t|!t.is_finite()) ||
           s.slope_bounds.iter().flatten().any(|b|!ordered(*b)) {
            return Err(Input("invalid raw calibration arrays or derivative interval"));
        }
        if s.port_v.len()!=2 {return Err(Stop(DriftStatus::Hold,"one_complete_source_edge_per_size_required"));}
        let Some(bounds)=s.slope_bounds[0] else {return Err(Stop(DriftStatus::Hold,"source_edge_not_qualified"))};
        let mut y=[f(s.current_a[0]),f(s.current_a[1])];
        let mut x:[Rat;2]=std::array::from_fn(|t|f(s.port_v[t]).sub(&drop_v(&y[t],r,k)));
        if x[1]<x[0] {x.swap(0,1);y.swap(0,1);}
        let d=x[1].sub(&x[0]);
        if d.sign()!=Greater {return Err(Stop(DriftStatus::Hold,"distinct_registered_source_endpoints_required"));}
        let total=y[1].sub(&y[0]);
        let [mut g,mut h]=bounds.map(f);
        if total<g.mul(&d) || total>h.mul(&d) {
            return Err(Stop(DriftStatus::SourceIncompatible,"source_secant_outside_hard_derivative_bounds"));
        }
        if total==g.mul(&d) {h=g.clone();}
        if total==h.mul(&d) {g=h.clone();}
        let (mut low,mut high)=(y[0].clone().min(y[1].clone()),y[0].clone().max(y[1].clone()));
        if g.sign()==Less && h.sign()==Greater {
            let gap=h.sub(&g);
            low=y[0].add(&g.mul(&h.mul(&d).sub(&total)).div(&gap));
            high=y[0].add(&h.mul(&total.sub(&g.mul(&d))).div(&gap));
        }
        if low<ap[0] || high>ap[1] {return Err(Stop(DriftStatus::Hold,"source_excursion_outside_qualified_current_aperture"));}
        let (p,b)=(&sides[(j+1)%3],&sides[(j+2)%3]);
        let w=sides[3].sub(p).mul(&sides[3].sub(b)).div(&sides[j].sub(p).mul(&sides[j].sub(b)));
        let (a,b)=(w.mul(&g),w.mul(&h));
        let slopes=if a<=b {[a,b]} else {[b,a]};
        edges.push(Edge{span:x,endpoints:y.map(|i|i.mul(&w)),slopes,total:w.mul(&total)});
    }
    let span=edges[0].span.clone();
    if edges.iter().any(|e|e.span!=span) {return Err(Stop(DriftStatus::Hold,"registered_source_edges_are_not_aligned"));}
    let d=span[1].sub(&span[0]);
    let sums=|j|edges.iter().fold(z(),|a,e|a.add(&e.slopes[j]));
    let increasing=if sums(0).sign()==Greater {true} else if sums(1).sign()==Less {false}
        else {return Err(Stop(DriftStatus::Hold,"no_strict_direction_certificate_for_unordered_reads"));};
    let endpoints=std::array::from_fn(|j|edges.iter().fold(z(),|a,e|a.add(&e.endpoints[j])));
    if endpoints.iter().any(|u|u<&ap[0] || u>&ap[1]) {
        return Err(Stop(DriftStatus::Hold,"held_curve_exceeds_qualified_current_aperture"));
    }
    let mut breaks=vec![z(),d.clone()];
    for e in &edges {let [g,h]=&e.slopes;
        if g!=h {breaks.push(e.total.sub(&g.mul(&d)).div(&h.sub(g)));}
    }
    breaks.sort(); breaks.dedup();
    let mut cap=Vec::new();
    for w in breaks.windows(2) {
        let mid=w[0].add(&w[1]).div(&Rat::from_i64(2));
        let (mut intercept,mut slope)=(z(),z());
        for e in &edges {let [g,h]=&e.slopes;
            let c=e.total.sub(&g.mul(&d));
            if h.mul(&mid)<=c.add(&g.mul(&mid)) {slope=slope.add(h);}
            else {slope=slope.add(g);intercept=intercept.add(&c);}
        }
        cap.push([intercept,slope]);
    }
    Ok(Model {span,endpoints,increasing,cap})
}

// [constant, unknown I, unregistered fourth u, offset, drift] >= 0.
type Row=[Rat;5];
type Plane=[Rat;3];
type XY=[Rat;2];
fn blank()->Row {std::array::from_fn(|_|z())}
fn constant(n:&Rat)->Row {let mut a=blank();a[0]=n.clone();a}
fn coordinate(j:usize)->Row {let mut a=blank();a[j]=one();a}
fn add(a:&Row,b:&Row)->Row {std::array::from_fn(|i|a[i].add(&b[i]))}
fn sub(a:&Row,b:&Row)->Row {std::array::from_fn(|i|a[i].sub(&b[i]))}
fn scale(a:&Row,b:&Rat)->Row {std::array::from_fn(|i|a[i].mul(b))}
fn rows(m:&Model, order:&[usize], xx:&[Row;4], yy:&[Row;4], q:&SharedDriftQuery)->Vec<Row> {
    let mut xs=vec![constant(&m.span[0])];
    let mut ys=vec![constant(&m.endpoints[0])];
    for &j in order {xs.push(xx[j].clone());ys.push(yy[j].clone());}
    xs.push(constant(&m.span[1])); ys.push(constant(&m.endpoints[1]));
    let dx:Vec<_>=xs.windows(2).map(|w|sub(&w[1],&w[0])).collect();
    let dy:Vec<_>=ys.windows(2).map(|w|sub(&w[1],&w[0])).collect();
    let mut out=dx.clone();
    for mask in 1..(1<<dx.len())-1 {
        let (mut w, mut t)=(blank(),blank());
        for j in 0..dx.len() {if mask>>j&1==1 {w=add(&w,&dx[j]);t=add(&t,&dy[j]);}}
        for [c,g] in &m.cap {out.push(sub(&add(&constant(c),&scale(&w,g)),&t));}
    }
    for (i,band) in [(3,q.offset_at_fourth_v),(4,q.drift_v_per_time)] {if let Some([lo,hi])=band {
        out.push(sub(&coordinate(i),&constant(&f(lo))));
        out.push(sub(&constant(&f(hi)),&coordinate(i)));
    }}
    out
}

fn plane_val(p:&Plane,xy:&XY)->Rat {p[0].add(&p[1].mul(&xy[0])).add(&p[2].mul(&xy[1]))}
fn box_points(y:&XY,u:&XY)->Vec<XY> {vec![[y[0].clone(),u[0].clone()],[y[1].clone(),u[0].clone()],
    [y[1].clone(),u[1].clone()],[y[0].clone(),u[1].clone()]]}
fn plane(r:&Row)->Plane {[r[0].clone(),r[1].clone(),r[2].clone()]}
fn normalize(a:&Row, k:&Rat)->Row {std::array::from_fn(|i|a[i].div(k))}

// Remove duplicate parallel rows. A smaller constant is a stronger inequality.
// Equality contacts survive because every inequality is weak throughout.
fn tighten(rows:Vec<Row>)->Vec<Row> {
    let mut map=BTreeMap::new();
    for row in rows {
        let k=(1..5).rev().find_map(|j| (row[j].sign()!=Equal).then(||row[j].clone()));
        let Some(k)=k else {
            if row[0].sign()==Less {return vec![constant(&Rat::from_i64(-1))];} else {continue;}
        };
        let r=normalize(&row,&if k.sign()==Less {neg(&k)} else {k});
        let key:[Rat;4]=std::array::from_fn(|j|r[j+1].clone());
        let c=map.entry(key).or_insert_with(||r[0].clone());
        if r[0]<*c {*c=r[0].clone();}
    }
    map.into_iter().map(|([i,u,a,b],c)|[c,i,u,a,b]).collect()
}

fn split(rows:Vec<Row>,axis:usize)->(Vec<Row>,Vec<Row>,Vec<Row>) {
    let (mut pos,mut minus,mut zeros)=(vec![],vec![],vec![]);
    for r in rows {
        match r[axis].sign() {
            Greater=>pos.push(normalize(&r,&r[axis])),
            Less=>minus.push(normalize(&r,&neg(&r[axis]))),
            Equal=>zeros.push(r),
        }
    }
    (pos,minus,zeros)
}

// Within each normalized drift-sign group, the remaining expression is affine
// in (I,u). Discard a looser row only when dominated at every rectangle corner.
// One source cell per size gives at most four capacity facets and five
// widths: <= 5+30*4+4 = 129 raw rows even with both optional priors. First
// elimination has <= 4,160 pair sums. Bound the second envelope *before*
// materializing its pair products; never return a truncated projection.
const MAX_SURVIVING_DRIFT_BOUNDS:usize=256;
const MAX_FINAL_PAIRS:usize=16_384;
fn pareto(rows:Vec<Row>,rect:&[XY])->Result<Vec<Row>,&'static str> {
    let mut kept:Vec<(Row,Vec<Rat>)>=Vec::new();
    for r in rows {
        let p=plane(&r);
        let v:Vec<_>=rect.iter().map(|x|plane_val(&p,x)).collect();
        if kept.iter().any(|(_,a)|a.iter().zip(&v).all(|(a,b)|a<=b)) { continue; }
        kept.retain(|(_,a)|!v.iter().zip(a).all(|(a,b)|a<=b));
        kept.push((r,v));
        if kept.len()>MAX_SURVIVING_DRIFT_BOUNDS {return Err("shared_drift_envelope_resource_limit");}
    }
    Ok(kept.into_iter().map(|(r,_)|r).collect())
}

fn project(rows:Vec<Row>,rect:&[XY])->Result<Vec<Plane>,&'static str> {
    let (hi,lo,mut no)=split(tighten(rows),3);
    for a in &hi {for b in &lo {no.push(add(a,b));}}
    let (hi,lo,mut no)=split(tighten(no),4);
    let (hi,lo)=(pareto(hi,rect)?,pareto(lo,rect)?);
    if hi.len()*lo.len()>MAX_FINAL_PAIRS {return Err("shared_drift_projection_resource_limit");}
    for a in &hi {for b in &lo {no.push(add(a,b));}}
    Ok(tighten(no).iter().map(plane).collect())
}

fn simplify(poly:&mut Vec<XY>) {
    poly.dedup();
    if poly.len()>1 && poly.first()==poly.last() {poly.pop();}
    if poly.len()>2 && poly.iter().all(|p|cross(&poly[0],&poly[1],p).sign()==Equal) {
        let h=poly.iter().max().unwrap().clone(); let l=poly.iter().min().unwrap().clone();
        *poly=if h==l {vec![l]} else {vec![l,h]};
    }
}
fn cross(a:&XY,b:&XY,c:&XY)->Rat {
    b[0].sub(&a[0]).mul(&c[1].sub(&a[1])).sub(&b[1].sub(&a[1]).mul(&c[0].sub(&a[0])))
}
fn clip(poly:Vec<XY>,p:&Plane)->Vec<XY> {
    let vals:Vec<_>=poly.iter().map(|q|plane_val(p,q)).collect();
    if vals.iter().all(|x|x.sign()!=Less) {return poly;}
    if vals.iter().all(|x|x.sign()==Less) {return vec![];}
    let mut out=Vec::new();
    for i in 0..poly.len() {
        let j=(i+1)%poly.len(); let (a,b)=(&vals[i],&vals[j]);
        if a.sign()!=Less {out.push(poly[i].clone());}
        if (a.sign()==Less && b.sign()==Greater) || (b.sign()==Less && a.sign()==Greater) {
            let t=a.div(&a.sub(b));
            out.push(std::array::from_fn(|k|poly[i][k].add(&t.mul(&poly[j][k].sub(&poly[i][k])))));
        }
    }
    simplify(&mut out); out
}

fn edge(a:&XY,b:&XY)->Plane {
    let dx=b[0].sub(&a[0]); let dy=b[1].sub(&a[1]);
    [dy.mul(&a[0]).sub(&dx.mul(&a[1])), neg(&dy),dx]
}
fn facets(poly:&[XY])->Vec<Plane> {
    let mut p=Vec::new();
    if poly.len()<=2 {
        let (a,b)=(&poly[0],&poly[poly.len()-1]);
        if a!=b {let line=edge(a,b);let opposite=std::array::from_fn(|i|neg(&line[i]));p.push(line);p.push(opposite);}
        for k in 0..2 {
            let (l,h)=if a[k]<b[k] {(&a[k],&b[k])} else {(&b[k],&a[k])};
            let mut low=[neg(l),z(),z()];low[k+1]=one();p.push(low);
            let mut high=[h.clone(),z(),z()];high[k+1]=Rat::from_i64(-1);p.push(high);
        }
    } else {
        for j in 0..poly.len() {p.push(edge(&poly[j],&poly[(j+1)%poly.len()]));}
    }
    p
}

/// Preissue before reading the fourth current. An impossible prefix is not
/// scored as a rejected future read; an actually issued empty set is distinct.
pub fn predict_shared_drift(sweeps:&[DerivativeSweep;3],q:&SharedDriftQuery)->Result<SharedDriftPrediction,String> {
    let no=|status,reason|SharedDriftPrediction{status,reason,components:vec![],support:None,aperture:q.qualified_current_a};
    if !ordered(q.qualified_current_a) || ![q.r_ohm,q.k_v_per_a3,q.fourth_indicated_v,q.fourth_time].iter().all(|x|x.is_finite())
        || q.prefix.iter().any(|v|![v.indicated_v,v.current_a,v.effective_time].iter().all(|x|x.is_finite()))
        || [q.offset_at_fourth_v,q.drift_v_per_time].into_iter().flatten().any(|b|!ordered(b)) {
        return Err("finite readings, times, fixed lead and ordered qualification boxes required".into());
    }
    if q.prefix.iter().enumerate().any(|(i,v)|v.effective_time>=q.fourth_time ||
       q.prefix[..i].iter().any(|other|v.effective_time==other.effective_time)) {
        return Err("three distinct known acquisition times must precede the fourth".into());
    }
    if !(q.independent_source_calibration && q.common_affine_meter_and_fixture &&
         q.reproducible_branch_and_effective_times && q.exhaustive_local_edge) {
        return Ok(no(DriftStatus::Hold,"independent_sources_shared_affine_meter_equivalent_state_and_exhaustive_edge_required"));
    }
    if q.r_ohm<0. || q.k_v_per_a3<0. {return Ok(no(DriftStatus::Hold,"passive_calibrated_fixture_required"));}
    if q.prefix.iter().any(|p|p.current_a<q.qualified_current_a[0] || p.current_a>q.qualified_current_a[1]) {
        return Ok(no(DriftStatus::Hold,"prefix_current_outside_fixture_aperture"));
    }
    let (r,k)=(f(q.r_ohm),f(q.k_v_per_a3));
    let m=match model(sweeps,q,&r,&k) {Ok(v)=>v,Err(Problem::Err(e))=>return Err(e.into()),
        Err(Problem::Stop(s,x))=>return Ok(no(s,x))};
    let v=f(q.fourth_indicated_v);
    let t=f(q.fourth_time);
    let xx:[Row;4]=std::array::from_fn(|j| {
        let mut a=if j<3 {
            let p=q.prefix[j]; let mut c=constant(&f(p.indicated_v).sub(&drop_v(&f(p.current_a),&r,&k)));
            c[4]=f(p.effective_time).sub(&t);c
        } else {coordinate(2)};
        a[3]=one();a
    });
    let yy:[Row;4]=std::array::from_fn(|j|if j<3 {constant(&f(q.prefix[j].current_a))} else {coordinate(1)});
    let mut order=[0,1,2];
    order.sort_by(|&a,&b| {
        let s=yy[a][0].cmp(&yy[b][0]); if m.increasing {s} else {s.reverse()}
    });
    let origin=[z(),z()];
    let prefix=match project(rows(&m,&order,&xx,&yy,q),std::slice::from_ref(&origin)) {
        Ok(x)=>x, Err(reason)=>return Ok(no(DriftStatus::Hold,reason)),
    };
    if prefix.iter().any(|p|p[0].sign()==Less) {
        return Ok(no(DriftStatus::PrefixIncompatible,"no_single_drift_and_source_path_for_three_known_reads"));
    }
    let mut knots=vec![m.endpoints[0].clone()];
    knots.extend(order.iter().map(|&j|yy[j][0].clone()));knots.push(m.endpoints[1].clone());
    let mut parts=Vec::new();
    for (i,pair) in knots.windows(2).enumerate() {
        let band=if pair[0]<=pair[1] {[pair[0].clone(),pair[1].clone()]} else {[pair[1].clone(),pair[0].clone()]};
        let u=[v.sub(&drop_v(&band[1],&r,&k)),v.sub(&drop_v(&band[0],&r,&k))];
        let rect=box_points(&band,&u);
        let mut ord=order.to_vec();ord.insert(i,3);
        let mut poly=rect.clone();simplify(&mut poly);
        let planes=match project(rows(&m,&ord,&xx,&yy,q),&rect) {
            Ok(v)=>v,Err(reason)=>return Ok(no(DriftStatus::Hold,reason)),
        };
        for plane in planes {
            poly=clip(poly,&plane); if poly.is_empty(){break;}
        }
        if poly.is_empty(){continue;}
        let cuts:Vec<_>=facets(&poly).into_iter().map(|[c,i,u]|
            [c.add(&u.mul(&v)),i.sub(&u.mul(&r)),z(),neg(&u.mul(&k))]).collect();
        match solve_closed(&cuts,&band) {Ok(s)=>parts.push(s), Err(reason)=>return Ok(no(DriftStatus::Hold,reason))}
    }
    let support=Support::union_all(parts);
    let mut components=Vec::new();
    for c in support.components() {
        let finite=|p:[Option<f64>;2]|match p {[Some(l),Some(h)]=>Ok([l,h]),_=>Err("current outside finite aperture")};
        let point=c.is_point();let lower_a=finite(c.lower.bracket())?;
        components.push(DriftComponent{kind:if point {DriftKind::Point} else {DriftKind::Interval},lower_a,
            upper_a:if point {lower_a} else {finite(c.upper.bracket())?}});
    }
    let (status,reason)=if components.is_empty(){(DriftStatus::NoStaticSolution,"no_fourth_current_under_shared_drift")}
        else {(DriftStatus::StaticSupport,"attained_fourth_current_set_under_shared_affine_meter_drift")};
    Ok(SharedDriftPrediction{status,reason,components,support:Some(support),aperture:q.qualified_current_a})
}

#[cfg(test)]
mod tests {
    use super::*;
    use DriftRelation::{Disjoint,IntersectsStaticSupport as Hit,NoPrediction};
    use DriftStatus::*;
    fn port(x:f64,y:f64,r:f64,k:f64)->f64 { x+r*y+k*y*y*y }
    fn edge(side:f64,x:[f64;2],i:[f64;2],sl:[f64;2],r:f64,k:f64)->DerivativeSweep {
        DerivativeSweep{side,port_v:(0..2).map(|j|port(x[j],i[j],r,k)).collect(),current_a:i.to_vec(),
            slope_bounds:vec![Some(sl)]}
    }
    fn case(r:f64,k:f64)->([DerivativeSweep;3],SharedDriftQuery) {
        let s=[edge(1.,[1.,6.],[1.,9.],[1.,4.],r,k),edge(2.,[1.,6.],[10.,16.],[1.,2.],r,k),
            edge(3.,[1.,6.],[10.,20.],[2.,2.],r,k)];
        let y=[3.5,9.375,12.625];
        (s,SharedDriftQuery {held_side:4.,prefix:std::array::from_fn(|j|TimedAchievedRead{
           effective_time:j as f64,indicated_v:port(j as f64+2.,y[j],r,k),current_a:y[j]}),
           fourth_indicated_v:port(5.,18.5,r,k),fourth_time:3.,r_ohm:r,k_v_per_a3:k,
           qualified_current_a:[-128.,128.],offset_at_fourth_v:None,drift_v_per_time:None,
           independent_source_calibration:true,common_affine_meter_and_fixture:true,
           reproducible_branch_and_effective_times:true,exhaustive_local_edge:true})
    }
    fn times(q:&mut SharedDriftQuery,order:[usize;3]){
        for (t,j) in order.into_iter().enumerate(){q.prefix[j].effective_time=t as f64;}
    }
    fn pval(x:f64,p:[i64;3])->Rat {
        let x=f(x);Rat::from_i64(p[0]).mul(&x).mul(&x).mul(&x)
            .add(&Rat::from_i64(p[1]).mul(&x)).add(&Rat::from_i64(p[2]))
    }
    #[test]
    fn four_last_six_orders_issue_before_the_fourth_label() {
        let (s,mut q)=case(0.125,1./64.);
        let rows=[
            ([0,1,2],18.4172487143,18.5413745866,true),
            ([0,2,1],18.4320496783,18.5609841346,true),
            ([1,0,2],18.4090159040,18.4885726901,false),
            ([1,2,0],18.3966531834,18.4885726901,false),
            ([2,0,1],18.4271186044,18.5325736776,true),
            ([2,1,0],18.3889068877,18.5081539263,true),
        ];
        for (seq,lo,hi,allow) in rows {
            times(&mut q,seq);
            let p=predict_shared_drift(&s,&q).unwrap();
            assert_eq!(p.status,StaticSupport,"{:?} {}",seq,p.reason);
            assert_eq!(p.components.len(),1);
            let c=&p.components[0];assert_eq!(c.kind,DriftKind::Interval);
            assert!((c.lower_a[0]-lo).abs()<1.0e-10 && (c.upper_a[1]-hi).abs()<1.0e-10);
            assert_eq!(p.score_current([18.5;2]).unwrap(),if allow {Hit} else {Disjoint});
            assert_eq!(p.score_current([c.lower_a[0];2]).unwrap(),Disjoint);
            assert_eq!(p.score_current([c.lower_a[1];2]).unwrap(),Hit);
            assert_eq!(p.score_current([c.upper_a[0];2]).unwrap(),Hit);
            assert_eq!(p.score_current([c.upper_a[1];2]).unwrap(),Disjoint);
            if seq==[1,0,2] || seq==[0,1,2] {
                let roots=if allow {[[56,1344,-374587],[56,960,-374755]]} else {[[56,1344,-374107],[8,192,-54109]]};
                for (br,coef) in [(c.lower_a,roots[0]),(c.upper_a,roots[1])] {
                    assert!(pval(br[0],coef)<z() && pval(br[1],coef)>z());
                }
            }
        }
    }

    #[test]
    fn constrained_zero_drift_matches_nondrifting_native_product() {
        use crate::iv_square_four_read_terminal::predict_four_read_terminal;
        let (s,mut q)=case(0.125,1./64.);
        let pri=q.prefix; q.offset_at_fourth_v=Some([0.;2]);q.drift_v_per_time=Some([0.;2]);
        let new=predict_shared_drift(&s,&q).unwrap();
        let base=predict_four_read_terminal(&s,4.,pri.map(|p|p.indicated_v),pri.map(|p|p.current_a),
            [1.,6.],q.fourth_indicated_v,q.r_ohm,q.k_v_per_a3,q.qualified_current_a,true,true).unwrap();
        assert_eq!(new.status,StaticSupport);assert_eq!(base.components,new.components);
        // Clipping a known nuisance to a subset cannot create a witness.
        q.offset_at_fourth_v=Some([40.,50.]);
        let impossible=predict_shared_drift(&s,&q).unwrap();
        assert_eq!(impossible.status,PrefixIncompatible);
        assert_eq!(impossible.score_current([18.;2]).unwrap(),NoPrediction);
    }

    // Independent original-coordinate oracle when every training edge is an
    // actual line. The prefix uniquely fixes offset+slope; the fourth solves
    // a scalar monotonically increasing terminal-voltage balance.
    #[test]
    fn deterministic_source_replay_across_polarities_offsets_and_irregular_times() {
        let mut checked=0;
        for sign in [-1.,1.] {for k in [0.,1./16.] {for fixed in [false,true] {
            let r=0.25;
            let s=std::array::from_fn(|j|edge(j as f64+1.,[0.,5.],[0.,sign*5.],[sign,sign],r,k));
            for (a,b) in [(0.,0.),(-0.5,0.25),(0.25,-0.5)] {
                let (_,mut q)=case(r,k);q.fourth_time=5.5;
                let t=[0.,1.5,4.];q.prefix=std::array::from_fn(|j|{
                    let x=(j+1) as f64;let i=sign*x;
                    TimedAchievedRead{indicated_v:port(x,i,r,k)-a-b*(t[j]-q.fourth_time),current_a:i,effective_time:t[j]}
                });
                if fixed {q.offset_at_fourth_v=Some([a;2]);q.drift_v_per_time=Some([b;2]);}
                // x + H(sign*x) may fold for a decreasing source: use exact
                // membership at each rational probe rather than assert uniqueness.
                for (x,tick) in [(0.,0),(2.5,5),(4.,8),(5.,10)] {
                    let y=sign*x;q.fourth_indicated_v=port(x,y,r,k)-a;
                    let got=predict_shared_drift(&s,&q).unwrap();
                    assert_eq!(got.status,StaticSupport,"{sign} {k} {fixed} {a} {b} {x} {}",got.reason);
                    for j in 0..=10 {
                        let xx=j as f64/2.;let i=sign*xx;
                        let yes=port(xx,i,r,k)-a==q.fourth_indicated_v;
                        assert_eq!(got.score_current([i;2]).unwrap(),if yes {Hit} else {Disjoint});
                        if j==tick {assert!(yes);}
                        checked+=1;
                    }
                }
            }
        }}}
        assert_eq!(checked,1056);
    }

    #[test]
    fn gauge_changes_and_reversed_raw_edges_do_not_change_inference() {
        let (mut s,mut q)=case(0.125,1./64.);times(&mut q,[1,0,2]);
        let reference=predict_shared_drift(&s,&q).unwrap();
        for p in &mut q.prefix {p.indicated_v+=2.-0.125*p.effective_time;p.effective_time=30.+4.*p.effective_time;}
        q.fourth_indicated_v+=2.-0.125*q.fourth_time;q.fourth_time=30.+4.*q.fourth_time;
        for t in &mut s {t.current_a.reverse();t.port_v.reverse();}s.swap(0,2);q.prefix.swap(0,1);
        let other=predict_shared_drift(&s,&q).unwrap();
        assert_eq!(other.components,reference.components);
    }

    #[test]
    fn refuses_uncalibrated_laws_unvalidated_order_domains_and_postrevealed_times() {
        let (s,q)=case(0.,0.);
        for j in 0..4 {
            let mut b=q;
            match j {0=>b.independent_source_calibration=false,1=>b.common_affine_meter_and_fixture=false,
                2=>b.reproducible_branch_and_effective_times=false,_=>b.exhaustive_local_edge=false};
            assert_eq!(predict_shared_drift(&s,&b).unwrap().status,Hold);
        }
        let mut ss=s.clone();ss[2].slope_bounds[0]=None;
        assert_eq!(predict_shared_drift(&ss,&q).unwrap().status,Hold);
        let mut ss=s.clone();ss[2].port_v[0]=0.875;ss[2].slope_bounds[0]=Some([1.,3.]);
        assert_eq!(predict_shared_drift(&ss,&q).unwrap().reason,"registered_source_edges_are_not_aligned");
        let mut ss=s.clone();ss[0].slope_bounds[0]=Some([3.,4.]);
        assert_eq!(predict_shared_drift(&ss,&q).unwrap().status,SourceIncompatible);
        let mut ss=s.clone();ss[0].slope_bounds[0]=Some([-4.,4.]);
        assert_eq!(predict_shared_drift(&ss,&q).unwrap().reason,"no_strict_direction_certificate_for_unordered_reads");
        let mut n=q;n.fourth_time=n.prefix[1].effective_time;
        assert!(predict_shared_drift(&s,&n).is_err());
        let mut n=q;n.drift_v_per_time=Some([0.25,-0.25]);
        assert!(predict_shared_drift(&s,&n).is_err());
        let mut n=q;n.prefix[2].indicated_v=f64::NAN;
        assert!(predict_shared_drift(&s,&n).is_err());
        let mut n=q;n.fourth_indicated_v=256.;
        let g=predict_shared_drift(&s,&n).unwrap();assert_eq!(g.status,NoStaticSolution);
        assert_eq!(g.score_current([0.,2.]).unwrap(),Disjoint);
        assert_eq!(g.score_current([-130.,0.]).unwrap(),NoPrediction);
    }
    #[test]
    fn equal_prefix_insertions_degenerate_line_and_folded_three_point_support() {
        let lines=|sign:f64,span:[f64;2],r:f64,k:f64|std::array::from_fn(|i|
            edge(i as f64+1.,span,span.map(|x|sign*x),[sign;2],r,k));
        let (_,mut q)=case(0.,0.);
        let s=lines(1.,[0.,4.],0.,0.);
        for a in &mut q.prefix {a.indicated_v=2.;a.current_a=2.;}
        q.fourth_indicated_v=2.;
        let single=predict_shared_drift(&s,&q).unwrap();
        assert_eq!(single.status,StaticSupport);
        assert_eq!(single.components.len(),1);assert_eq!(single.components[0].kind,DriftKind::Point);
        assert_eq!(single.components[0].lower_a,[2.;2]);
        // Full cell mapped to one terminal voltage V=x+I=0. Distinct
        // currents at that same terminal indication are all statically valid.
        q.r_ohm=1.;q.fourth_indicated_v=0.;
        for (j,a) in q.prefix.iter_mut().enumerate(){a.current_a=-(j as f64);a.indicated_v=0.;}
        let many=predict_shared_drift(&lines(-1.,[0.,4.],1.,0.),&q).unwrap();
        assert_eq!(many.components.len(),1);assert_eq!(many.components[0].kind,DriftKind::Interval);
        assert_eq!(many.components[0].lower_a,[-4.;2]);assert_eq!(many.components[0].upper_a,[0.;2]);
        // V=x-x^3, I=-x. Clipping to the interval hull would wrongly keep
        // both interior gaps; the inverse of the projected line must keep all
        // three singleton roots in separate components.
        q.r_ohm=0.;q.k_v_per_a3=1.;
        for (j,x) in [-1.5,0.,1.5].into_iter().enumerate(){
            q.prefix[j].current_a=-x;q.prefix[j].indicated_v=port(x,-x,0.,1.);
        }
        let folded=predict_shared_drift(&lines(-1.,[-2.,2.],0.,1.),&q).unwrap();
        assert_eq!(folded.components.len(),3);
        for (c,val) in folded.components.iter().zip([-1.,0.,1.]) {
            assert_eq!(c.kind,DriftKind::Point);assert_eq!(c.lower_a,[val;2]);
        }
        assert_eq!(folded.score_current([-0.75,-0.25]).unwrap(),Disjoint);
        assert_eq!(folded.score_current([0.25,0.75]).unwrap(),Disjoint);
        assert_eq!(folded.score_current([-0.5,0.5]).unwrap(),Hit);
    }

}
