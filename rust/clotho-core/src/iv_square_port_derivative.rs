//! Held-square terminal current at preissued port voltages, with unknown
//! between-knot curvature. On each independently qualified edge the source
//! current is *absolutely continuous* in ξ=V_port−H(I) with a.e. derivative
//! in [m,M]. These are bounds on the static branch, not raw port secants or
//! a small-signal measurement at one bias. H(i)=r i+κ i³ is independently
//! known on the declared signed-current range and carries the actual current.
//!
//! At each common ξ, current is quadratic in drawn side. Opposite geometry
//! weight signs select opposite source extremals. The lower and upper curves
//! of a source are attained by switching between its allowed slopes; they
//! agree at every acquired knot. Under independent source/edge bounds the
//! two *whole* lifted extremal curves are feasible. A signed derivative
//! certificate makes every admissible held curve nondecreasing on the
//! supported component. Thus ξ+H(I(ξ)) strictly increases, even when I
//! plateaus. Invert BOTH extremal responses at the SAME remote V. On common
//! port support the attained currents span a closed interval (continuous
//! convex mixtures of source curves connect the extremes). This marginal
//! certificate at one voltage is not a joint claim about different voltages.
//!
//! Missing edge qualifications never connect knots. All claims are restricted
//! to the selected branch on connected, observed/qualified support; nothing
//! is inferred about unknown loops in denied gaps. No midpoint is substituted
//! for any uncertain current, lead coefficient or omitted observation.

use crate::iv_forest_rational::Rat;
use std::cmp::Ordering;

type Band = [Rat; 2];
pub type DerivativeBand = [Option<f64>; 2];

fn n(a: i64) -> Rat { Rat::from_i64(a) }
fn r(a: f64) -> Rat { Rat::from_f64(a) }
fn cube(a: &Rat) -> Rat { a.mul(a).mul(a) }
fn finite_band(b: [f64; 2], name: &str) -> Result<Band, String> {
    if !b.iter().all(|v| v.is_finite()) || b[0] > b[1] {
        return Err(format!("{name}: finite ordered bounds required"));
    }
    Ok(b.map(r))
}

#[derive(Clone, Debug)]
pub struct DerivativeSweep {
    pub side: f64,
    pub current_a: Vec<f64>,
    pub port_v: Vec<f64>,
    /// In acquisition order; units are amperes per volt of registered ξ.
    /// None keeps both endpoints but denies the open source interval.
    pub slope_bounds: Vec<Option<[f64; 2]>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DerivativeStatus { Forecast, Hold, Incompatible }

#[derive(Clone, Debug)]
pub struct DerivativePoint {
    pub port_v: f64,
    /// Outward display of the sharp current endpoints, not scoring data.
    pub current_a: Option<DerivativeBand>,
    pub reason: &'static str,
}

#[derive(Clone, Debug)]
pub struct DerivativeForecast {
    pub status: DerivativeStatus,
    pub reason: &'static str,
    pub points: Vec<DerivativePoint>,
    /// Counts include exact envelope breakpoints, not merely acquired knots.
    pub supported_knots: usize,
    pub supported_cells: usize,
    pub supported_components: usize,
    // Kept independently from the public display and in frozen query order.
    exact: Vec<Option<[Root; 2]>>,
}

impl DerivativeForecast {
    fn empty(status: DerivativeStatus, why: &'static str, q: &[f64]) -> Self {
        Self {
            status, reason: why, supported_knots: 0, supported_cells: 0, supported_components: 0,
            points: q.iter().map(|&v| DerivativePoint { port_v: v, current_a: None, reason: why }).collect(),
            exact: vec![None; q.len()],
        }
    }

    /// Does a closed observation intersect the *attained* marginal interval at
    /// this frozen index? Not containment of the observed band. Printed bounds
    /// and bisection depth do not affect this answer. Missing support -> None.
    pub fn score_current_band(&self, index: usize, observed: [f64; 2]) -> Result<Option<bool>, String> {
        let b = finite_band(observed, "held current")?;
        let pair = self.exact.get(index).ok_or("held index outside preissued voltage raster")?;
        Ok(pair.as_ref().map(|[lo, hi]| {
            lo.compare(&b[1]) != Ordering::Less && hi.compare(&b[0]) != Ordering::Greater
        }))
    }
}

struct Law { r: Rat, k: Rat }
impl Law {
    fn drop(&self, i: &Rat) -> Rat { self.r.mul(i).add(&self.k.mul(&cube(i))) }
}

#[derive(Clone, Debug)]
enum Root {
    Point(Rat),
    /// Residual a i³+b i−rhs strictly increases on all real i (a,b>0).
    Cubic { a: Rat, b: Rat, rhs: Rat, outer: Band },
}
impl Root {
    /// sign(test − true endpoint)
    fn compare(&self, test: &Rat) -> Ordering {
        match self {
            Self::Point(p) => test.cmp(p),
            Self::Cubic { a, b, rhs, .. } => a.mul(&cube(test)).add(&b.mul(test)).cmp(rhs),
        }
    }
    fn enclosure(&self, range: &Band, steps: usize) -> Band {
        let mut x = match self {
            Self::Point(p) => return [p.clone(), p.clone()],
            Self::Cubic { outer, .. } => [
                outer[0].clone().max(range[0].clone()), outer[1].clone().min(range[1].clone()),
            ],
        };
        for p in &x {
            if self.compare(p) == Ordering::Equal { return [p.clone(), p.clone()]; }
        }
        for _ in 0..steps {
            let z = x[0].add(&x[1]).div(&n(2));
            match self.compare(&z) {
                Ordering::Less => x[0] = z,
                Ordering::Greater => x[1] = z,
                Ordering::Equal => return [z.clone(), z],
            }
        }
        x
    }
}

struct Edge {
    slope: Band,
    /// Only strict interior kinks. Degenerate/exactly saturated edges are affine.
    kink: Vec<Rat>,
}
struct Source {
    x: Vec<Rat>,
    i: Vec<Rat>,
    edge: Vec<Option<Edge>>,
}
enum SourceError {
    Hold(&'static str), Incompatible(&'static str),
}
impl Source {
    fn new(s: &DerivativeSweep, law: &Law, range: &Band) -> Result<Self, SourceError> {
        let mut i: Vec<_> = s.current_a.iter().copied().map(r).collect();
        let mut x: Vec<_> = s.port_v.iter().zip(&i).map(|(&v,i)| r(v).sub(&law.drop(i))).collect();
        let mut slopes = s.slope_bounds.clone();
        if x.len() > 1 && x[0] > x[1] { x.reverse(); i.reverse(); slopes.reverse(); }
        if x.windows(2).any(|x| x[0] >= x[1]) {
            return Err(SourceError::Hold("transformed_source_turn_or_duplicate"));
        }
        let mut edge = Vec::with_capacity(slopes.len());
        for (j, pair) in slopes.into_iter().enumerate() {
            let Some(input) = pair else { edge.push(None); continue; };
            let mut slope = input.map(r);
            let dx = x[j+1].sub(&x[j]);
            let di = i[j+1].sub(&i[j]);
            let low = slope[0].mul(&dx);
            let high = slope[1].mul(&dx);
            if di < low || di > high {
                return Err(SourceError::Incompatible("source_secant_outside_qualified_derivative_bounds"));
            }
            let kink = if di == low || di == high {
                // Equality of the integral with either bound forces that slope a.e.
                let g = di.div(&dx);
                slope = [g.clone(), g];
                Vec::new()
            } else {
                let width = slope[1].sub(&slope[0]);
                vec![x[j].add(&high.sub(&di).div(&width)), x[j].add(&di.sub(&low).div(&width))]
            };
            edge.push(Some(Edge { slope, kink }));
        }
        let src = Self { x, i, edge };
        // An interior excursion can exceed the signed path aperture even with
        // both endpoint currents inside. These extrema occur at knots/kinks.
        for (j,e) in src.edge.iter().enumerate() {
            if let Some(e) = e {
                for cut in &e.kink {
                    let z = src.within(j, e, cut);
                    if z[0] < range[0] || z[1] > range[1] {
                        return Err(SourceError::Hold("source_envelope_outside_qualified_current_range"));
                    }
                }
            }
        }
        Ok(src)
    }
    fn within(&self, j: usize, e: &Edge, x: &Rat) -> Band {
        let l = x.sub(&self.x[j]);
        let h = self.x[j+1].sub(x);
        let [m, big] = &e.slope;
        let lower = self.i[j].add(&m.mul(&l)).max(self.i[j+1].sub(&big.mul(&h)));
        let upper = self.i[j].add(&big.mul(&l)).min(self.i[j+1].sub(&m.mul(&h)));
        [lower, upper]
    }
    fn at(&self, x: &Rat) -> Option<Band> {
        match self.x.binary_search(x) {
            Ok(j) => Some([self.i[j].clone(), self.i[j].clone()]),
            Err(j) if j > 0 && j < self.x.len() => self.edge[j-1].as_ref().map(|e| self.within(j-1,e,x)),
            _ => None,
        }
    }
    fn right_of(&self, x: &Rat) -> Option<&Edge> {
        let j = match self.x.binary_search(x) {
            Ok(j) => j, Err(j) => j.checked_sub(1)?,
        };
        self.edge.get(j)?.as_ref()
    }
    fn cuts(&self) -> impl Iterator<Item=&Rat> {
        self.x.iter().chain(self.edge.iter().flatten().flat_map(|e| e.kink.iter()))
    }
}

struct Node { x: Rat, i: Band, v: Band }
impl Node {
    fn new(x: Rat, i: Band, law: &Law) -> Self {
        let v = [x.add(&law.drop(&i[0])), x.add(&law.drop(&i[1]))];
        Self { x, i, v }
    }
}

/// Invert one attained piecewise-linear extremal at the same measured port V.
fn inverse(nodes: &[Node], side: usize, q: &Rat, law: &Law) -> Root {
    match nodes.binary_search_by(|z| z.v[side].cmp(q)) {
        Ok(i) => Root::Point(nodes[i].i[side].clone()),
        Err(j) => {
            let (u,v) = (&nodes[j-1], &nodes[j]);
            let g = v.i[side].sub(&u.i[side]).div(&v.x.sub(&u.x));
            let rhs = u.i[side].add(&g.mul(&q.sub(&u.x)));
            let a = g.mul(&law.k);
            let b = n(1).add(&g.mul(&law.r));
            if a.sign() == Ordering::Equal { Root::Point(rhs.div(&b)) }
            else { Root::Cubic { a, b, rhs, outer: [u.i[side].clone(), v.i[side].clone()] } }
        }
    }
}

/// Supply exact independently qualified common (r,κ), not a rounded midpoint of
/// a previous interval. The qualification flag covers the static shared branch
/// and same path/current, the side-quadratic law at common ξ, and independent
/// per-source derivative freedom on approved edges. Endpoints are exact
/// binary64 observations. Descending acquisition is accepted; never sort a
/// turning branch. A sufficient signed slope gate may abstain on unsupported
/// or non-certified monotonicity. The signed path aperture is required for all
/// source values admitted by the bounds and every issued held current.
/// Bisection controls display width ONLY; no nominal point prediction is made.
#[allow(clippy::too_many_arguments)]
pub fn forecast_square_port_derivative(
    sweeps: &[DerivativeSweep; 3], held_side: f64, query_port_v: &[f64],
    series_ohm: f64, lead_cubic: f64, qualified_current_a: [f64; 2],
    assumptions_qualified: bool, max_bisections: usize,
) -> Result<DerivativeForecast, String> {
    use DerivativeStatus::{Forecast, Hold, Incompatible};
    if max_bisections > 128 { return Err("max_bisections must be in 0..=128".into()); }
    if query_port_v.is_empty() || query_port_v.len()>128 || !query_port_v.iter().all(|v|v.is_finite()) {
        return Err("need 1..128 finite preissued measured port voltages".into());
    }
    if query_port_v.len()>1 {
        let asc = query_port_v[1]>query_port_v[0];
        if query_port_v.windows(2).any(|z| if asc {z[1]<=z[0]} else {z[1]>=z[0]}) {
            return Err("port voltage raster must be strictly monotone".into());
        }
    }
    if !series_ohm.is_finite() || !lead_cubic.is_finite() { return Err("nonfinite lead coefficient".into()); }
    let range = finite_band(qualified_current_a,"signed path current range")?;
    let sides = [sweeps[0].side,sweeps[1].side,sweeps[2].side,held_side];
    for (j,s) in sides.iter().enumerate() {
        if !s.is_finite() || *s<=0. || sides[..j].contains(s) { return Err("four distinct positive finite drawn sides required".into()); }
    }
    for s in sweeps {
        let k=s.current_a.len();
        if k==0 || k>512 || s.port_v.len()!=k || s.slope_bounds.len()!=k-1 { return Err("need 1..512 paired source knots and N-1 explicitly qualified or denied slope intervals".into()); }
        if !s.current_a.iter().chain(&s.port_v).all(|x| x.is_finite()) { return Err("nonfinite source reading".into()); }
        for b in s.slope_bounds.iter().flatten() { finite_band(*b,"slope")?; }
    }
    let empty=|s,reason| Ok(DerivativeForecast::empty(s,reason,query_port_v));
    if !assumptions_qualified { return empty(Hold,"common_path_geometry_or_independent_derivative_class_unqualified"); }
    if series_ohm<0. || lead_cubic<0. { return empty(Incompatible,"negative_passive_registered_lead_coefficient"); }
    if sweeps.iter().flat_map(|s|s.current_a.iter()).any(|v| *v<qualified_current_a[0] || *v>qualified_current_a[1]) {
        return empty(Hold,"source_current_outside_qualified_current_range");
    }
    let law=Law { r:r(series_ohm), k:r(lead_cubic) };
    let mut sources=Vec::with_capacity(3);
    for s in sweeps {
        match Source::new(s,&law,&range) {
            Ok(z)=>sources.push(z), Err(SourceError::Hold(r))=>return empty(Hold,r),
            Err(SourceError::Incompatible(r))=>return empty(Incompatible,r),
        }
    }
    let s=sides.map(r);
    let w:[Rat;3]=std::array::from_fn(|j| {
        let (p,k)=((j+1)%3,(j+2)%3);
        s[3].sub(&s[p]).mul(&s[3].sub(&s[k])).div(&s[j].sub(&s[p]).mul(&s[j].sub(&s[k])))
    });
    let mut cuts:Vec<Rat>=sources.iter().flat_map(Source::cuts).cloned().collect();
    cuts.sort(); cuts.dedup();
    let mut groups:Vec<Vec<Node>>=Vec::new();
    let mut last_index=None;
    for (j,x) in cuts.iter().enumerate() {
        let mut i=[n(0),n(0)]; let mut present=true;
        for (src,w) in sources.iter().zip(&w) {
            let Some(z)=src.at(x) else { present=false; break; };
            let k=usize::from(w.sign()==Ordering::Less);
            i[0]=i[0].add(&w.mul(&z[k])); i[1]=i[1].add(&w.mul(&z[1-k]));
        }
        if !present { continue; }
        let mut contiguous=false;
        if j>0 && last_index==Some(j-1) {
            let mut lower_slope=n(0); contiguous=true;
            for (src,w) in sources.iter().zip(&w) {
                let Some(e)=src.right_of(&cuts[j-1]) else { contiguous=false; break; };
                let k=usize::from(w.sign()==Ordering::Less);
                lower_slope=lower_slope.add(&w.mul(&e.slope[k]));
            }
            if contiguous && lower_slope.sign()==Ordering::Less {
                return empty(Hold,"signed_held_derivative_not_certified_nonnegative");
            }
        }
        if !contiguous {
            if let Some(prev)=groups.last().and_then(|g|g.last()) {
                // Sufficient disjoint ordering, not an inferred gap trajectory.
                if prev.i[1]>i[0] { return empty(Hold,"disconnected_held_order_not_certified"); }
            }
            groups.push(Vec::new());
        }
        groups.last_mut().expect("start component before inserting").push(Node::new(x.clone(),i,&law));
        last_index=Some(j);
    }
    if groups.is_empty() { return empty(Hold,"no_common_registered_support"); }
    let mut out=DerivativeForecast::empty(Forecast,"all_queries_have_universal_port_support",query_port_v);
    out.supported_knots=groups.iter().map(Vec::len).sum();
    out.supported_components=groups.len();
    out.supported_cells=out.supported_knots-groups.len();
    let mut hits=0;
    for (j,&v) in query_port_v.iter().enumerate() {
        let q=r(v); let pt=&mut out.points[j]; pt.reason="outside_registered_port_support";
        // Distinct components have strictly separated port ranges after the
        // ordering gate. Both ends are closed; a single common knot is allowed.
        let h=groups.partition_point(|g| g.last().expect("nonempty component").v[1]<q);
        let Some(g)=groups.get(h) else { continue; };
        let first=&g[0]; let last=&g[g.len()-1];
        if q<first.v[0] { continue; }
        if q<first.v[1] || q>last.v[0] { pt.reason="port_support_not_universal_on_component"; continue; }
        let lo=inverse(g,0,&q,&law); let hi=inverse(g,1,&q,&law);
        if lo.compare(&range[0])==Ordering::Greater || hi.compare(&range[1])==Ordering::Less {
            pt.reason="held_current_outside_universal_qualified_range"; continue;
        }
        let lower=lo.enclosure(&range,max_bisections); let upper=hi.enclosure(&range,max_bisections);
        pt.current_a=Some([lower[0].bracket()[0],upper[1].bracket()[1]]);
        pt.reason="attained_marginal_registered_current_range"; out.exact[j]=Some([lo,hi]); hits+=1;
    }
    if hits==0 {out.status=Hold;out.reason="no_requested_port_voltage_universally_supported";}
    else if hits<query_port_v.len(){out.reason="partially_supported_port_raster";}
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sw(side:f64, x:&[f64], i:&[f64], edge:&[Option<[f64;2]>], rr:f64, kk:f64) -> DerivativeSweep {
        DerivativeSweep {
            side, current_a:i.to_vec(),
            port_v:x.iter().zip(i).map(|(&x,&i)| x+rr*i+kk*i*i*i).collect(),
            slope_bounds:edge.to_vec(),
        }
    }
    fn basic(rr:f64,kk:f64)->[DerivativeSweep;3] {
        [1.,2.,4.].map(|s|sw(s,&[0.,1.],&[0.,1.],&[Some([0.5,1.5])],rr,kk))
    }
    fn run(s:&[DerivativeSweep;3], q:&[f64], rr:f64,kk:f64, steps:usize)->DerivativeForecast {
        forecast_square_port_derivative(s,3.,q,rr,kk,[-32.,32.],true,steps).unwrap()
    }
    #[test]
    fn opposite_source_shapes_attain_six_and_eleven_seventeenths_at_the_same_port() {
        let f=run(&basic(1.,0.),&[0.,1.,2.],1.,0.,0);
        assert_eq!(f.status,DerivativeStatus::Forecast);
        assert_eq!((f.supported_knots,f.supported_cells,f.supported_components),(3,2,1));
        let l=n(6).div(&n(17)); let u=n(11).div(&n(17));
        let [lb,ub]=f.exact[1].as_ref().unwrap();
        assert_eq!(lb.compare(&l),Ordering::Equal); assert_eq!(ub.compare(&u),Ordering::Equal);
        assert_eq!(f.points[1].current_a,Some([l.bracket()[0],u.bracket()[1]]));
        let [lout,lin]=l.bracket().map(Option::unwrap);
        let [uin,uout]=u.bracket().map(Option::unwrap);
        assert_eq!(f.score_current_band(1,[lout;2]).unwrap(),Some(false));
        assert_eq!(f.score_current_band(1,[lout,lin]).unwrap(),Some(true));
        assert_eq!(f.score_current_band(1,[uin,uout]).unwrap(),Some(true));
        assert_eq!(f.score_current_band(1,[uout;2]).unwrap(),Some(false));
        assert_eq!(f.score_current_band(1,[0.5;2]).unwrap(),Some(true));
        assert_eq!(f.points[0].current_a,Some([Some(0.);2])); assert_eq!(f.points[2].current_a,Some([Some(1.);2]));
    }
    #[test]
    fn cubic_endpoint_score_refuses_coarse_display_false_positives_and_stays_frozen() {
        let (rr,kk)=(0.25,0.0625);
        // On ξ in [0,1/2], the two attained slopes are 1/6 and 11/6.
        // At ξ=3/8 the actual extremes therefore hit dyadic currents below.
        let lo:f64=1./16.; let hi:f64=11./16.;
        let q=[lo,hi].map(|i|0.375+rr*i+kk*i*i*i);
        let mut f=run(&basic(rr,kk),&q,rr,kk,0);
        assert_eq!(f.status,DerivativeStatus::Forecast);
        let below=f64::from_bits(lo.to_bits()-1); let above=f64::from_bits(hi.to_bits()+1);
        assert!(f.points[0].current_a.unwrap()[0].unwrap()<below);
        assert!(f.points[1].current_a.unwrap()[1].unwrap()>above);
        f.points.swap(0,1); // The scoring roster is not the mutable display.
        assert_eq!(f.score_current_band(0,[lo;2]).unwrap(),Some(true));
        assert_eq!(f.score_current_band(0,[below;2]).unwrap(),Some(false));
        assert_eq!(f.score_current_band(1,[hi;2]).unwrap(),Some(true));
        assert_eq!(f.score_current_band(1,[above;2]).unwrap(),Some(false));
        let g=run(&basic(rr,kk),&q,rr,kk,64);
        assert_eq!(g.score_current_band(0,[below;2]).unwrap(),Some(false));
        assert_eq!(g.score_current_band(1,[hi;2]).unwrap(),Some(true));
    }
    #[test]
    fn zero_lead_and_signed_current_need_no_inverse_drop_or_symmetric_branch() {
        let s=[1.,2.,4.].map(|z|sw(z,&[-1.,0.],&[-1.,0.],&[Some([0.5,1.5])],0.,0.));
        let f=run(&s,&[0.,-0.5,-1.],0.,0.,7); let [a,b]=f.exact[1].as_ref().unwrap();
        assert_eq!(a.compare(&n(-11).div(&n(12))),Ordering::Equal);
        assert_eq!(b.compare(&n(-1).div(&n(12))),Ordering::Equal);
        assert_eq!(f.score_current_band(1,[-1.;2]).unwrap(),Some(false));
    }
    #[test]
    fn saturated_edges_collapse_and_recover_signed_cubic_on_different_raw_grids() {
        let (rr,kk)=(0.25,0.0625);
        let grids=[vec![-2.,0.,2.],vec![-2.,-1.,1.,2.],vec![-2.,-0.5,0.5,2.]];
        let mut s:[DerivativeSweep;3]=std::array::from_fn(|j|{
            let side=[1.,2.,4.][j]; let m=side+1.; let x=&grids[j];
            let i:Vec<_>=x.iter().map(|z| m*z+side*side/8.).collect();
            let slope=if j==0 { [m,100.] } else { [-100.,m] };
            sw(side,x,&i,&vec![Some(slope);x.len()-1],rr,kk)
        });
        s[1].current_a.reverse(); s[1].port_v.reverse(); s[1].slope_bounds.reverse();
        let xi=[-1.25,-0.5,0.375,1.5];
        let i=xi.map(|z|4.*z+9./8.);
        let q:Vec<_>=xi.into_iter().zip(i).map(|(z,i)| z+rr*i+kk*i*i*i).collect();
        let f=run(&s,&q,rr,kk,0);
        assert_eq!(f.status,DerivativeStatus::Forecast);
        assert_eq!((f.supported_knots,f.supported_cells),(7,6));
        for (j,v) in i.into_iter().enumerate(){
            assert_eq!(f.score_current_band(j,[v;2]).unwrap(),Some(true));
            let almost=f64::from_bits(v.to_bits()+1);
            assert_eq!(f.score_current_band(j,[almost;2]).unwrap(),Some(false));
        }
    }
    #[test]
    fn gap_retains_both_endpoints_without_stitching_and_keeps_raster_order() {
        let x=[-2.,-1.,1.,2.];
        let mut s=[1.,2.,4.].map(|z|sw(z,&x,&x,&[Some([1.,1.]);3],1.,0.));
        s[2].slope_bounds[1]=None;
        let f=run(&s,&[4.,2.,0.,-2.,-4.],1.,0.,4);
        assert_eq!((f.supported_knots,f.supported_cells,f.supported_components),(4,2,2));
        assert_eq!(f.reason,"partially_supported_port_raster");
        assert_eq!(f.points[2].reason,"outside_registered_port_support");
        for (i,v) in [2.,1.,0.,-1.,-2.].into_iter().enumerate(){
            assert_eq!(f.score_current_band(i,[v;2]).unwrap(),if i==2{None}else{Some(true)});
        }
    }
    #[test]
    fn partial_port_support_is_not_universal_and_a_single_knot_can_have_width() {
        let mut s=basic(1.,0.);
        s[0]=sw(1.,&[0.5,1.],&[0.5,1.],&[Some([1.,1.])],1.,0.);
        let f=run(&s,&[0.5,1.,1.5,2.],1.,0.,8);
        assert_eq!(f.points[0].reason,"outside_registered_port_support");
        assert_eq!(f.points[1].reason,"port_support_not_universal_on_component");
        assert!(f.points[2].current_a.is_some()); assert!(f.points[3].current_a.is_some());
        let mut t=basic(0.,0.); t[0]=sw(1.,&[0.5],&[0.5],&[],0.,0.);
        let f=run(&t,&[0.5],0.,0.,0);
        assert_eq!((f.supported_knots,f.supported_cells),(1,0));
        let [lo,hi]=f.exact[0].as_ref().unwrap();
        assert_eq!(lo.compare(&n(1).div(&n(6))),Ordering::Equal);
        assert_eq!(hi.compare(&n(5).div(&n(6))),Ordering::Equal);
        s[0]=sw(1.,&[0.5],&[0.5],&[],1.,0.);
        assert_eq!(run(&s,&[1.],1.,0.,8).status,DerivativeStatus::Hold);
    }
    #[test]
    fn qualified_slope_inconsistency_is_not_missing_evidence_or_a_monotonicity_proof() {
        let mut s=basic(0.,0.); s[0].slope_bounds[0]=Some([0.5,0.75]);
        let f=run(&s,&[0.5],0.,0.,4);
        assert_eq!(f.status,DerivativeStatus::Incompatible);
        assert_eq!(f.reason,"source_secant_outside_qualified_derivative_bounds");
        let f=forecast_square_port_derivative(&s,3.,&[0.5],0.,0.,[-2.,2.],false,4).unwrap();
        assert_eq!(f.status,DerivativeStatus::Hold);
        let mut s=basic(0.,0.); for t in &mut s {t.slope_bounds[0]=Some([0.125,3.]);}
        let f=run(&s,&[0.5],0.,0.,0);
        assert_eq!(f.reason,"signed_held_derivative_not_certified_nonnegative");
        // Nonnegative, not strictly positive, lifted derivative suffices.
        for t in &mut s {t.current_a[1]=0.5; t.slope_bounds[0]=Some([0.25,1.]);}
        assert_eq!(run(&s,&[0.5],0.,0.,0).status,DerivativeStatus::Forecast);
    }
    #[test]
    fn gate_source_interior_excursions_and_transfer_output_signed_aperture() {
        let s=[1.,2.,4.].map(|z|sw(z,&[0.,1.],&[0.,0.],&[Some([-1.,1.])],0.,0.));
        let f=forecast_square_port_derivative(&s,3.,&[0.5],0.,0.,[0.,1.],true,0).unwrap();
        assert_eq!(f.reason,"source_envelope_outside_qualified_current_range");
        let s=[(1.,0.),(2.,1.),(4.,1.)].map(|(z,i)|sw(z,&[0.,1.],&[i,i],&[Some([0.,0.])],0.,0.));
        let f=forecast_square_port_derivative(&s,3.,&[0.5],0.,0.,[0.,1.],true,0).unwrap();
        assert_eq!(f.points[0].reason,"held_current_outside_universal_qualified_range");
        assert_eq!(f.score_current_band(0,[-100.,100.]).unwrap(),None);
    }
    #[test]
    fn invalid_rosters_and_turns_fail_before_fabricating_a_branch() {
        let mut s=basic(0.,0.); s[0]=sw(1.,&[0.,1.,0.5],&[0.,1.,0.5],&[Some([1.,1.]);2],0.,0.);
        assert_eq!(run(&s,&[0.5],0.,0.,2).reason,"transformed_source_turn_or_duplicate");
        let s=basic(0.,0.);
        let bad=|q:&[f64], h:f64, rr:f64, k:usize| forecast_square_port_derivative(&s,h,q,rr,0.,[-2.,2.],true,k).is_err();
        assert!(bad(&[0.,1.,0.],3.,0.,1)); assert!(bad(&[0.,0.],3.,0.,0));
        assert!(bad(&[1.],2.,0.,0)); assert!(bad(&[1.],3.,f64::NAN,0)); assert!(bad(&[1.],3.,0.,129));
        let f=run(&s,&[0.5],0.,0.,0); assert!(f.score_current_band(1,[0.;2]).is_err());
        assert!(f.score_current_band(0,[0.,f64::INFINITY]).is_err());
        assert!(f.score_current_band(0,[1.,0.]).is_err());
        assert_eq!(run(&s,&[0.5],-1.,0.,0).status,DerivativeStatus::Incompatible);
    }
}
