//! Predict a prospective signed point current on a registered, drift-free
//! absolutely continuous branch. Two **already attained inequalities** on
//! that same branch are evidence: somewhere in one closed coordinate box
//! the current was >= a high threshold; somewhere in a second it was <= a
//! low threshold. Neither inequality is replaced by equality at its unknown
//! location. The query coordinate ranges independently inside its own box.
//! There is no held-current argument to issuance.
//!
//! Why the result can have holes: both witnesses and the query must lie on
//! *one* slope-bounded graph. For endpoints (0,0),(4,0), slopes [-1,1],
//! thresholds +/-7/8 anywhere and query x=1, independent prior predictions
//! intersect in [-1,1]. Jointly the current is in [-1,-1/2] or [1/2,1].
//! A single near-peak envelope, a convex hull or a forced tent misses this.
//!
//! For a fixed weak spatial order i<=j, let H>0 and K>0 bound rising and
//! falling slopes. Write L_i,U_i for a node's value bounds; the query has
//! L_q=U_q=y, and one side of each threshold is unbounded. Fixed positions
//! permit a graph iff, for every i<j, x_j-x_i is at least 0,
//! (L_j-U_i)/H and (L_i-U_j)/K whenever the indicated terms exist. Indeed,
//! the maximum of the lower cones from all finite L_i picks compatible raw
//! values; linear interpolation between them is admissible. This also
//! proves that coincident knots must agree even when their labels differ.
//!
//! Each duration inequality is affine in the unknown y. Earliest feasible
//! positions in the order are longest paths in a five-node DAG, starting
//! with each position's lower limit. Enforcing each path against its upper
//! limit gives a finite intersection of closed scalar halfspaces. Six weak
//! spatial orders cover all cases, ties included. Union only touching or
//! overlapping intervals; never bridge a strict gap. The same computation
//! with only one prior gives an exact separate-prior control.
//!
//! Scope: registered achieved coordinates, equivalent resettable state,
//! independently qualified slope bounds and point readout. Temporal order
//! of acquisition is not a spatial order. No drift, lead de-embedding,
//! causal mechanism, hardware calibration or measured device gain is inferred.

use crate::iv_forest_rational::Rat;
use crate::iv_forced_extremum_drift::BandRelation;
use crate::iv_square_joint_exact_triplet::cf;
use std::cmp::Ordering;
use std::collections::BTreeMap;

type Pair = [Rat; 2];
pub type Directed = [Option<f64>; 2];
pub type Exact = (bool, Vec<String>);

fn r(a: f64) -> Rat { Rat::from_f64(a) }
fn ordered(x: [f64; 2]) -> bool { x[0].is_finite() && x[1].is_finite() && x[0] <= x[1] }

#[derive(Clone, Copy, Debug)]
pub struct OppositeEdge {
    pub registered_v: [f64; 2],
    pub endpoint_a: [f64; 2],
    pub derivative_a_per_v: [f64; 2],
}

#[derive(Clone, Copy, Debug)]
pub struct OppositeQuery {
    /// Use the full edge if the high-side crossing was not localized.
    pub high_registered_v: [f64; 2],
    pub high_at_least_a: f64,
    /// Use the full edge if the low-side crossing was not localized.
    pub low_registered_v: [f64; 2],
    pub low_at_most_a: f64,
    /// A singleton is a known achieved coordinate, not a command.
    pub query_registered_v: [f64; 2],
}

#[derive(Clone, Copy, Debug)]
pub struct OppositeQualifications {
    pub registered_edge_and_slopes: bool,
    pub both_prior_inequalities_already_attained: bool,
    pub same_drift_free_registered_point_law: bool,
    pub independent_coordinates_and_full_family: bool,
}

#[derive(Clone, Debug)]
pub enum OppositeForecast {
    Predicted(OppositeSupport),
    Hold(&'static str),
    SourceIncompatible,
    PriorIncompatible,
}

/// Labels refer to attained inequalities, not to certified global extrema.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event { High, Low, Query }
use Event::{High, Low, Query};
const ORDERS: [[Event; 3]; 6] = [
    [High, Low, Query], [High, Query, Low], [Low, High, Query],
    [Low, Query, High], [Query, High, Low], [Query, Low, High],
];

#[derive(Clone, Debug)]
struct Line { m: Rat, b: Rat }
impl Line {
    fn c(y: Rat) -> Self { Self {m: r(0.), b: y} }
    fn y() -> Self { Self {m: r(1.), b: r(0.)} }
    fn add(&self, s: &Self) -> Self { Self {m:self.m.add(&s.m), b:self.b.add(&s.b)} }
    fn sub_div(&self, s: &Self, d: &Rat) -> Self {
        Self {m:self.m.sub(&s.m).div(d), b:self.b.sub(&s.b).div(d)}
    }
    fn at(&self, y: &Rat) -> Rat { self.b.add(&self.m.mul(y)) }
}
#[derive(Clone, Debug)]
struct Node { x: Pair, lo: Option<Line>, hi: Option<Line>, event: Option<Event> }

#[derive(Clone, Debug)]
struct Model {
    edge: Pair, end: Pair, h: Rat, k: Rat,
    high: Pair, low: Pair, target: Pair, upper_threshold: Rat, lower_threshold: Rat,
}

impl Model {
    fn end_node(&self, side: usize) -> Node {
        let x = self.edge[side].clone();
        let v = Line::c(self.end[side].clone());
        Node {x:[x.clone(),x], lo:Some(v.clone()), hi:Some(v), event:None}
    }
    fn node(&self, e: Event) -> Node {
        let (x,lo,hi) = match e {
            High => (self.high.clone(), Some(Line::c(self.upper_threshold.clone())), None),
            Low => (self.low.clone(), None, Some(Line::c(self.lower_threshold.clone()))),
            Query => (self.target.clone(), Some(Line::y()), Some(Line::y())),
        };
        Node {x,lo,hi,event:Some(e)}
    }
}
#[derive(Clone, Debug)]
struct Cell { nodes: Vec<Node>, earliest: Vec<Vec<Line>>, band: Pair }

fn cell(m: &Model, order: &[Event]) -> Option<Cell> {
    let mut nodes = vec![m.end_node(0)];
    nodes.extend(order.iter().map(|&e|m.node(e)));
    nodes.push(m.end_node(1));
    let length = m.edge[1].sub(&m.edge[0]);
    let mut band = [m.end[0].sub(&m.k.mul(&length)),m.end[0].add(&m.h.mul(&length))];
    let mut earliest: Vec<Vec<Line>> = Vec::new();
    for (j, dest) in nodes.iter().enumerate() {
        // Only the greatest intercept of each parallel line can be binding.
        let mut paths: BTreeMap<Rat,Rat> = BTreeMap::new();
        paths.insert(r(0.),dest.x[0].clone());
        for i in 0..j {
            let src = &nodes[i];
            let mut durations = vec![Line::c(r(0.))];
            if let (Some(l),Some(u)) = (&dest.lo,&src.hi) {durations.push(l.sub_div(u,&m.h));}
            if let (Some(l),Some(u)) = (&src.lo,&dest.hi) {durations.push(l.sub_div(u,&m.k));}
            for prefix in &earliest[i] {for d in &durations {
                let a = prefix.add(d);
                let b = paths.entry(a.m).or_insert_with(||a.b.clone());
                if a.b > *b { *b = a.b; }
            }}
        }
        let mut lines = Vec::with_capacity(paths.len());
        for (slope,b) in paths {
            let rhs = dest.x[1].sub(&b);
            match slope.sign() {
                Ordering::Equal if rhs.sign()==Ordering::Less => return None,
                Ordering::Equal => {},
                Ordering::Greater => {band[1]=band[1].clone().min(rhs.div(&slope));}
                Ordering::Less => {band[0]=band[0].clone().max(rhs.div(&slope));}
            }
            if band[0]>band[1] {return None;}
            lines.push(Line{m:slope,b});
        }
        earliest.push(lines);
    }
    Some(Cell{nodes,earliest,band})
}

fn merge(mut bands: Vec<Pair>) -> Vec<Pair> {
    bands.sort();
    let mut out: Vec<Pair> = Vec::new();
    for band in bands {
        if let Some(prev)=out.last_mut() {
            if band[0]<=prev[1] {prev[1]=prev[1].clone().max(band[1].clone()); continue;}
        }
        out.push(band);
    }
    out
}

fn separate(m: &Model, e: Event) -> Vec<Pair> {
    merge([[e,Query],[Query,e]].iter().filter_map(|order|cell(m,order).map(|c|c.band)).collect())
}

#[derive(Clone, Debug)]
pub struct RawPoint { x: Rat, y: Rat }
impl RawPoint {
    /// Registered voltage then original signed current.
    pub fn directed(&self) -> [Directed;2] { [self.x.bracket(),self.y.bracket()] }
    pub fn exact_cf(&self) -> [Exact;2] { [cf(&self.x),cf(&self.y)] }
}
#[derive(Clone, Debug)]
pub struct OppositeWitness {
    /// Closed weak spatial order; ties have no implied temporal precedence.
    pub order: [Event;3],
    /// Interpolate these distinct, increasing coordinates linearly.
    pub knots: Vec<RawPoint>,
    pub high: RawPoint,
    pub low: RawPoint,
    pub query: RawPoint,
}

fn raw(m: &Model, c: &Cell, order: [Event;3], y: &Rat) -> OppositeWitness {
    let xs: Vec<_> = c.earliest.iter().map(|a|a.iter().map(|l|l.at(y)).max().unwrap()).collect();
    let mut pts = Vec::with_capacity(xs.len());
    for (i,x) in xs.iter().enumerate() {
        // Slopes of every lower cone are +H on its left and -K on its right.
        let v = c.nodes.iter().enumerate().filter_map(|(j,n)|n.lo.as_ref().map(|l|{
            let drop = if j<=i {m.k.mul(&x.sub(&xs[j]))} else {m.h.mul(&xs[j].sub(x))};
            l.at(y).sub(&drop)
        })).max().unwrap(); // at least one endpoint is present
        pts.push(RawPoint{x:x.clone(),y:v});
    }
    let get = |event|pts[c.nodes.iter().position(|n|n.event==Some(event)).unwrap()].clone();
    let (high,low,query)=(get(High),get(Low),get(Query));
    pts.dedup_by(|a,b|a.x==b.x);
    OppositeWitness{order, knots:pts, high, low, query}
}

#[derive(Clone, Debug)]
pub struct OppositeSupport {
    m:Model, cells:Vec<([Event;3],Cell)>, bands:Vec<Pair>, baseline:Vec<Pair>,
}
fn display(bands:&[Pair])->Vec<[Directed;2]> {
    bands.iter().map(|b|[b[0].bracket(),b[1].bracket()]).collect()
}
fn exact(bands:&[Pair])->Vec<[Exact;2]> {
    bands.iter().map(|b|[cf(&b[0]),cf(&b[1])]).collect()
}
impl OppositeSupport {
    /// The original signed current's closed components, sorted and merged.
    pub fn current_components(&self)->Vec<[Directed;2]> {display(&self.bands)}
    pub fn current_components_cf(&self)->Vec<[Exact;2]> {exact(&self.bands)}
    /// Intersection of the two exact single-prior supports under identical
    /// inputs. The single-prior realizations need not be one common branch.
    pub fn separate_baseline(&self)->Vec<[Directed;2]> {display(&self.baseline)}
    pub fn separate_baseline_cf(&self)->Vec<[Exact;2]> {exact(&self.baseline)}
    pub fn orders_cf(&self)->Vec<([Event;3],[Exact;2])> {
        self.cells.iter().map(|(o,c)|(*o,[cf(&c.band[0]),cf(&c.band[1])])).collect()
    }
    pub fn score(&self,held:[f64;2])->Result<BandRelation,String> {
        if !ordered(held) {return Err("finite ordered held band required".into());}
        let [l,u]=held.map(r);
        Ok(if self.bands.iter().any(|b|b[0]<=l && u<=b[1]) {BandRelation::Contained}
        else if self.bands.iter().any(|b|b[0]<=u && l<=b[1]) {BandRelation::Intersects}
        else {BandRelation::Disjoint})
    }
    fn exact_witness(&self, y:&Rat)->Option<OppositeWitness> {
        self.cells.iter().find(|(_,c)|&c.band[0]<=y && y<=&c.band[1]).map(|(o,c)|raw(&self.m,c,*o,y))
    }
    /// Reconstruct a compatible branch for an exact binary64 candidate;
    /// this post-issue operation cannot alter the issued support.
    pub fn witness(&self, y:f64)->Result<Option<OppositeWitness>,String> {
        if !y.is_finite(){return Err("finite held current required".into());}
        Ok(self.exact_witness(&r(y)))
    }
    /// Attainment at exact component boundaries, including non-binary ones.
    pub fn endpoint_witnesses(&self)->Vec<[OppositeWitness;2]> {
        self.bands.iter().map(|b|[
            self.exact_witness(&b[0]).unwrap(),self.exact_witness(&b[1]).unwrap()
        ]).collect()
    }
}

/// Issue before seeing the future current. Evidence for qualification is
/// external; malformed fields are errors, absence of qualification is HOLD.
pub fn predict(edge:OppositeEdge, q:OppositeQuery, ok:OppositeQualifications)
               ->Result<OppositeForecast,String> {
    let ranges = [q.high_registered_v,q.low_registered_v,q.query_registered_v];
    if !ordered(edge.registered_v) || edge.registered_v[0]==edge.registered_v[1]
        || !ordered(edge.derivative_a_per_v) || !edge.endpoint_a.iter().all(|y|y.is_finite())
        || !ranges.iter().copied().all(ordered) || !q.high_at_least_a.is_finite() || !q.low_at_most_a.is_finite() {
        return Err("require finite ordered boxes, nonzero edge length and finite original current values".into());
    }
    if !(ok.registered_edge_and_slopes && ok.both_prior_inequalities_already_attained
         && ok.same_drift_free_registered_point_law && ok.independent_coordinates_and_full_family) {
        return Ok(OppositeForecast::Hold("both attained priors, same registered branch and independent full-family boxes must be qualified"));
    }
    if ranges.iter().any(|b|b[0]<edge.registered_v[0] || b[1]>edge.registered_v[1]) {
        return Ok(OppositeForecast::Hold("a declared coordinate box extends outside the registered edge"));
    }
    let [g,h]=edge.derivative_a_per_v.map(r);
    let x=edge.registered_v.map(r);
    let a=edge.endpoint_a.map(r);
    let dx=x[1].sub(&x[0]); let dy=a[1].sub(&a[0]);
    if dy<g.mul(&dx) || dy>h.mul(&dx) {return Ok(OppositeForecast::SourceIncompatible);}
    if g.sign()!=Ordering::Less || h.sign()!=Ordering::Greater {
        return Ok(OppositeForecast::Hold("nonmonotone family requires both negative and positive allowed slopes"));
    }
    let m=Model{edge:x, end:a, h, k:r(0.).sub(&g), high:q.high_registered_v.map(r),
        low:q.low_registered_v.map(r), target:q.query_registered_v.map(r),
        upper_threshold:r(q.high_at_least_a), lower_threshold:r(q.low_at_most_a)};
    let cells:Vec<_>=ORDERS.iter().filter_map(|o|cell(&m,o).map(|c|(*o,c))).collect();
    if cells.is_empty(){return Ok(OppositeForecast::PriorIncompatible);}
    let bands=merge(cells.iter().map(|(_,c)|c.band.clone()).collect());
    let (high_only,low_only)=(separate(&m,High),separate(&m,Low));
    let mut intersection=Vec::new();
    for a in &high_only { for b in &low_only {
        let l=a[0].clone().max(b[0].clone());let u=a[1].clone().min(b[1].clone());
        if l<=u {intersection.push([l,u]);}
    }}
    Ok(OppositeForecast::Predicted(OppositeSupport{m,cells,bands,baseline:merge(intersection)}))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ok()->OppositeQualifications {OppositeQualifications{
        registered_edge_and_slopes:true,both_prior_inequalities_already_attained:true,
        same_drift_free_registered_point_law:true,independent_coordinates_and_full_family:true}}
    fn edge()->OppositeEdge{OppositeEdge{registered_v:[0.,4.],endpoint_a:[0.,0.],derivative_a_per_v:[-1.,1.]}}
    fn q(d:f64,eta:f64)->OppositeQuery{OppositeQuery{
        high_registered_v:[0.,4.],high_at_least_a:1.-d,low_registered_v:[0.,4.],low_at_most_a:d-1.,
        query_registered_v:[1.-eta,1.+eta]}}
    fn must(e:OppositeEdge,q:OppositeQuery)->OppositeSupport{
        match predict(e,q,ok()).unwrap(){OppositeForecast::Predicted(s)=>s,other=>panic!("{other:?}")}
    }
    fn check_raw(s:&OppositeSupport,w:&OppositeWitness,y:&Rat){
        let m=&s.m;
        assert_eq!(&w.query.y,y);
        assert!(w.high.y>=m.upper_threshold && w.low.y<=m.lower_threshold);
        for (p,b) in [(&w.high,&m.high),(&w.low,&m.low),(&w.query,&m.target)] {
            assert!(b[0]<=p.x && p.x<=b[1]);
            assert!(w.knots.iter().any(|k|k.x==p.x && k.y==p.y));
        }
        let last=w.knots.last().unwrap();
        assert_eq!([&w.knots[0].x,&last.x],[&m.edge[0],&m.edge[1]]);
        assert_eq!([&w.knots[0].y,&last.y],[&m.end[0],&m.end[1]]);
        for p in w.knots.windows(2){
            let dx=p[1].x.sub(&p[0].x);let dy=p[1].y.sub(&p[0].y);
            assert!(dx>r(0.) && dy<=m.h.mul(&dx) && dy>=r(0.).sub(&m.k.mul(&dx)));
        }
        let pos=|e:Event|match e{High=>&w.high.x,Low=>&w.low.x,Query=>&w.query.x};
        assert!(w.order.windows(2).all(|o|pos(o[0])<=pos(o[1])));
    }

    #[test]
    fn opposite_priors_open_a_true_half_amp_hole() {
        let s=must(edge(),q(0.125,0.));
        assert_eq!(s.bands,vec![[-1.,-0.5].map(r),[0.5,1.].map(r)]);
        assert_eq!(s.baseline,vec![[-1.,1.].map(r)]);
        assert_eq!(s.score([-0.25,0.25]).unwrap(),BandRelation::Disjoint);
        assert_eq!(s.score([-0.5,0.5]).unwrap(),BandRelation::Intersects);
        assert_eq!(s.score([0.5,0.75]).unwrap(),BandRelation::Contained);
        assert_eq!(s.score([-2.,-1.]).unwrap(),BandRelation::Intersects);
        assert!(s.witness(0.).unwrap().is_none());
        assert!(s.witness(f64::from_bits(0.5f64.to_bits()-1)).unwrap().is_none());
        for y in [-1.,-0.75,-0.5,0.5,0.75,1.]{
            check_raw(&s,&s.witness(y).unwrap().unwrap(),&r(y));
        }
        for (b,w) in s.bands.iter().zip(s.endpoint_witnesses()){check_raw(&s,&w[0],&b[0]);check_raw(&s,&w[1],&b[1]);}
    }

    #[test]
    fn registered_query_box_closed_form_grid_ties_and_collapse() {
        for n in 0..=8{for m in 0..=4{
            let d=(n as f64)/32.; let eta=(m as f64)/16.;
            let s=must(edge(),q(d,eta));
            let u=1.+d.min(eta); let gap=(1.-4.*d-eta).max(0.);
            let expected=if gap==0.{vec![[-u,u].map(r)]}
                else{vec![[-u,-gap].map(r),[gap,u].map(r)]};
            assert_eq!(s.bands,expected,"d={d}, eta={eta}");
            assert_eq!(s.baseline,vec![[-u,u].map(r)],"individual exact d={d}, eta={eta}");
            for (b,w) in s.bands.iter().zip(s.endpoint_witnesses()){check_raw(&s,&w[0],&b[0]);check_raw(&s,&w[1],&b[1]);}
        }}
        let s=must(edge(),q(0.,0.));
        assert_eq!(s.bands,vec![[-1.,-1.].map(r),[1.,1.].map(r)]);
    }

    #[test]
    fn localized_inequality_not_equality_and_triple_coordinate_tie() {
        // The endpoint arc saturates -1 everywhere. At the named locations
        // neither prior equals its threshold, although both inequalities hold.
        let mut e=edge();e.endpoint_a=[2.,-2.];
        let mut k=q(0.,0.);
        k.high_registered_v=[0.,0.]; k.high_at_least_a=1.5;
        k.low_registered_v=[4.,4.]; k.low_at_most_a=-1.5;
        k.query_registered_v=[1.,2.];
        let s=must(e,k);
        assert_eq!(s.bands,vec![[0.,1.].map(r)]);
        let w=s.witness(0.25).unwrap().unwrap();
        assert_eq!(w.query.x,r(1.75)); check_raw(&s,&w,&r(0.25));
        k.query_registered_v=[0.,0.];
        let s=must(e,k);let w=s.witness(2.).unwrap().unwrap();
        check_raw(&s,&w,&r(2.)); assert_eq!(w.knots.len(),2);
        // Oppositely named priors can share a node if their inequalities agree.
        k.low_registered_v=[0.,0.]; k.low_at_most_a=2.;
        let s=must(e,k);let w=s.witness(2.).unwrap().unwrap();
        assert_eq!(s.orders_cf().len(),6); check_raw(&s,&w,&r(2.));
        k.low_at_most_a=1.25;
        assert!(matches!(predict(e,k,ok()).unwrap(),OppositeForecast::PriorIncompatible));
    }

    #[test]
    fn asymmetry_exact_fraction_and_outward_display_not_scoring() {
        let e=OppositeEdge{registered_v:[0.,1.],endpoint_a:[0.,0.],derivative_a_per_v:[-1.,2.]};
        let k=OppositeQuery{high_registered_v:[0.,1.],high_at_least_a:0.,
            low_registered_v:[0.,1.],low_at_most_a:0.,query_registered_v:[0.,1.]};
        let s=must(e,k);let t=r(2.).div(&r(3.));
        assert_eq!(s.bands,vec![[r(0.).sub(&t),t.clone()]]);
        let hi=s.current_components()[0][1];assert!(hi[0]<hi[1]);
        assert_eq!(s.score([hi[1].unwrap();2]).unwrap(),BandRelation::Disjoint);
        assert_eq!(s.score([hi[0].unwrap();2]).unwrap(),BandRelation::Contained);
        let w=s.endpoint_witnesses();
        check_raw(&s,&w[0][0],&r(0.).sub(&t));check_raw(&s,&w[0][1],&t);
        assert_eq!(w[0][1].query.x,r(1.).div(&r(3.)));
        assert_eq!(w[0][0].query.x,t);
    }

    #[test]
    fn localized_attainments_select_a_single_spatial_orientation() {
        let mut k=q(0.125,0.);k.high_registered_v=[0.,2.];k.low_registered_v=[2.,4.];
        let s=must(edge(),k);assert_eq!(s.bands,vec![[0.5,1.].map(r)]);
        let w=s.witness(0.5).unwrap().unwrap();check_raw(&s,&w,&r(0.5));
        std::mem::swap(&mut k.high_registered_v,&mut k.low_registered_v);
        let s=must(edge(),k);assert_eq!(s.bands,vec![[-1.,-0.5].map(r)]);
    }

    #[test]
    fn holds_bad_input_and_incompatible_sources_are_distinct() {
        let mut o=ok(); o.both_prior_inequalities_already_attained=false;
        assert!(matches!(predict(edge(),q(0.,0.),o).unwrap(),OppositeForecast::Hold(_)));
        let mut e=edge();e.endpoint_a=[0.,5.];
        assert!(matches!(predict(e,q(0.,0.),ok()).unwrap(),OppositeForecast::SourceIncompatible));
        e=edge();e.derivative_a_per_v=[0.,1.];
        assert!(matches!(predict(e,q(0.,0.),ok()).unwrap(),OppositeForecast::Hold(_)));
        let mut k=q(0.,0.);k.query_registered_v=[-0.125,1.];
        assert!(matches!(predict(edge(),k,ok()).unwrap(),OppositeForecast::Hold(_)));
        let k=q(-0.125,0.);
        assert!(matches!(predict(edge(),k,ok()).unwrap(),OppositeForecast::PriorIncompatible));
        let mut k=q(0.,0.);k.low_at_most_a=f64::NAN;
        assert!(predict(edge(),k,ok()).is_err());
        k=q(0.,0.);k.high_registered_v=[1.,0.];
        assert!(predict(edge(),k,ok()).is_err());
        let s=must(edge(),q(0.,0.));assert!(s.score([1.,-1.]).is_err());assert!(s.witness(f64::NAN).is_err());
    }
}
