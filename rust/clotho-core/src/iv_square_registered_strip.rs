//! Sharp pointwise current bands over a continuous registered-voltage window.
//!
//! Condition on two achieved terminal (V,I) pairs and the existing square-side
//! transfer model. No new held current is supplied. If x is in one fixed
//! source-knot/prefix-order slab, the four-bin transport formulation has an
//! especially simple parametric cut. For a source cell of width D, observed
//! weighted change T, and signed weighted slopes g <= h, let L(x) be the sum
//! of the lengths of the bins in the cut. Its capacity is
//!
//! `min(h * L(x), T - g * (D - L(x)))`.
//!
//! L is affine on the slab. Only a cell containing the moving x can have two
//! competing affine capacities; at most one such cell exists per source.
//! Expanding these minima gives at most eight affine cuts per bin subset.
//! The cuts with coefficient +1 on the missing current give its upper band;
//! coefficient -1 gives its lower band. The closed four-bin transportation
//! polytope attains both endpoints at any fixed x. Its convexity fills the
//! pointwise interval. This does NOT promise that choices at different x
//! have one common trajectory: another held read needs joint conditioning.
//!
//! All switches, line coefficients, domains and feasibility comparisons are
//! rational. No interpolation of previously calculated bounds, rounding of
//! kinks, extrapolation across denied edges or conditioning on withheld
//! currents. The supplied window is independently registered LOCAL voltage,
//! not an achieved terminal voltage. A fixed lead/state/branch/plane and
//! individual derivative bounds are independently required.

use crate::iv_forest_rational::Rat;
use crate::iv_square_joint_exact_pair::{certify_square_joint_exact_pair, PairStatus};
use crate::iv_square_joint_exact_triplet::cf;
use crate::iv_square_port_derivative::DerivativeSweep;

type Bracket = [Option<f64>; 2];
type Exact = (bool, Vec<String>);

fn z() -> Rat { Rat::from_i64(0) }
fn f(v: f64) -> Rat { Rat::from_f64(v) }
fn neg(v: &Rat) -> Rat { z().sub(v) }
fn mid(a: &Rat, b: &Rat) -> Rat { a.add(b).div(&Rat::from_i64(2)) }
fn reg(v: f64, i: &Rat, r: &Rat, k: &Rat) -> Rat {
    f(v).sub(&i.mul(&r.add(&k.mul(i).mul(i))))
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct Line { b: Rat, m: Rat }

impl Line {
    fn c(b: Rat) -> Self { Self { b, m: z() } }
    fn x() -> Self { Self { b: z(), m: Rat::from_i64(1) } }
    fn at(&self, x: &Rat) -> Rat { self.b.add(&self.m.mul(x)) }
    fn add(&self, t: &Self) -> Self { Self { b: self.b.add(&t.b), m: self.m.add(&t.m) } }
    fn sub(&self, t: &Self) -> Self { Self { b: self.b.sub(&t.b), m: self.m.sub(&t.m) } }
    fn mul(&self, v: &Rat) -> Self { Self { b: self.b.mul(v), m: self.m.mul(v) } }
    fn neg(&self) -> Self { Self { b: neg(&self.b), m: neg(&self.m) } }
    fn coeffs(&self) -> [Rat; 2] { [self.b.clone(), self.m.clone()] }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegisteredStripStatus { Predicted, PrefixIncompatible, SourceIncompatible, Hold }

/// One exact closed cell. Coefficient index 0 is the intercept, 1 the slope;
/// bound index 0 is the lower current, 1 the upper. Neighboring cells share
/// their knot and agree on both bounds there.
#[derive(Clone, Debug)]
pub struct RegisteredStripPiece {
    pub(crate) bounds_v: [Rat; 2],
    pub(crate) lower: [Rat; 2],
    pub(crate) upper: [Rat; 2],
}

impl RegisteredStripPiece {
    pub fn local_bounds_v(&self) -> [Bracket; 2] {
        std::array::from_fn(|j| self.bounds_v[j].bracket())
    }
    /// Directed binary64 brackets, for display only.
    pub fn coefficients(&self) -> [[Bracket; 2]; 2] {
        [&self.lower, &self.upper].map(|v| std::array::from_fn(|j| v[j].bracket()))
    }
    pub fn local_bound_cf(&self, endpoint: usize) -> Option<Exact> {
        Some(cf(self.bounds_v.get(endpoint)?))
    }
    pub fn coefficient_cf(&self, bound: usize, term: usize) -> Option<Exact> {
        Some(cf([&self.lower, &self.upper].get(bound)?.get(term)?))
    }
    fn at(&self, x: &Rat) -> [Rat; 2] {
        [&self.lower, &self.upper].map(|t| t[0].add(&t[1].mul(x)))
    }
}

#[derive(Clone, Debug)]
pub struct RegisteredStripForecast {
    pub status: RegisteredStripStatus,
    pub reason: &'static str,
    pieces: Vec<RegisteredStripPiece>,
    aperture: [f64; 2],
}

impl RegisteredStripForecast {
    fn empty(status: RegisteredStripStatus, reason: &'static str, aperture: [f64; 2]) -> Self {
        Self { status, reason, pieces: Vec::new(), aperture }
    }
    pub fn pieces(&self) -> &[RegisteredStripPiece] { &self.pieces }
    fn at(&self, x: f64) -> Result<Option<[Rat; 2]>, String> {
        if !x.is_finite() { return Err("finite registered coordinate required".into()); }
        let x = f(x);
        let j = self.pieces.partition_point(|p| p.bounds_v[1] < x);
        Ok(self.pieces.get(j).filter(|p| p.bounds_v[0] <= x).map(|p| p.at(&x)))
    }
    pub fn bounds_at(&self, x: f64) -> Result<Option<[Bracket; 2]>, String> {
        Ok(self.at(x)?.map(|v| v.map(|a| a.bracket())))
    }
    pub fn bounds_at_cf(&self, x: f64) -> Result<Option<[Exact; 2]>, String> {
        Ok(self.at(x)?.map(|v| v.map(|a| cf(&a))))
    }
    /// Does this one hard observed band intersect the exact pointwise band?
    pub fn score(&self, x: f64, observed_a: [f64; 2]) -> Result<Option<bool>, String> {
        let [a, b] = observed_a;
        if !a.is_finite() || !b.is_finite() || a > b {
            return Err("finite ordered observed current band required".into());
        }
        let v = self.at(x)?;
        if a < self.aperture[0] || b > self.aperture[1] { return Ok(None); }
        Ok(v.map(|[l, h]| f(b) >= l && f(a) <= h))
    }
}

struct Cell { x0: Rat, x1: Rat, g: Rat, h: Rat, total: Rat }
struct Geometry { cells: Vec<Cell>, start: Rat, end: Rat, cuts: Vec<Rat> }

fn geometry(sweeps: &[DerivativeSweep; 3], held: f64, prefix: &[Rat; 2], window: &[Rat; 2],
            r: &Rat, k: &Rat) -> Result<Geometry, &'static str> {
    let left = window[0].clone().min(prefix[0].clone()).min(prefix[1].clone());
    let right = window[1].clone().max(prefix[0].clone()).max(prefix[1].clone());
    let sides = [f(sweeps[0].side), f(sweeps[1].side), f(sweeps[2].side), f(held)];
    let mut out = Geometry { cells: vec![], start: z(), end: z(), cuts: window.to_vec() };
    for x in prefix.iter().filter(|x| window[0] < **x && **x < window[1]) {
        out.cuts.push(x.clone());
    }
    for (j, sweep) in sweeps.iter().enumerate() {
        let (p, q) = (&sides[(j + 1) % 3], &sides[(j + 2) % 3]);
        let w = sides[3].sub(p).mul(&sides[3].sub(q)).div(&sides[j].sub(p).mul(&sides[j].sub(q)));
        // Global order, acquired secants and source-current excursion have
        // already been validated by the exact-pair API for the shared lead.
        let mut y: Vec<_> = sweep.current_a.iter().copied().map(f).collect();
        let mut xs: Vec<_> = sweep.port_v.iter().zip(&y).map(|(&v,i)| reg(v,i,r,k)).collect();
        let mut bounds = sweep.slope_bounds.clone();
        if xs.len() > 1 && xs[0] > xs[1] { xs.reverse(); y.reverse(); bounds.reverse(); }
        if left < xs[0] || right > xs[xs.len() - 1] {
            return Err("registered_strip_outside_common_source_support");
        }
        let first = match xs.binary_search(&left) { Ok(e) => e, Err(e) => e - 1 };
        let last = xs.binary_search(&right).unwrap_or_else(|e| e);
        out.start = out.start.add(&w.mul(&y[first]));
        out.end = out.end.add(&w.mul(&y[last]));
        for e in first..last {
            let [a, b] = bounds[e].ok_or("registered_strip_crosses_denied_source_edge")?;
            let (a, b) = (w.mul(&f(a)), w.mul(&f(b)));
            let (g, h) = if a <= b { (a,b) } else { (b,a) };
            out.cells.push(Cell { x0: xs[e].clone(), x1: xs[e+1].clone(), g, h,
                total: w.mul(&y[e+1].sub(&y[e])) });
        }
        for x in &xs[first..=last] {
            if window[0] < *x && *x < window[1] { out.cuts.push(x.clone()); }
        }
    }
    out.cuts.sort(); out.cuts.dedup();
    Ok(out)
}

/// Segments on the upper envelope (first start = -infinity). Same-slope
/// dominated lines never own a span; a tie only at a point needs no cell.
fn upper_hull(mut lines: Vec<Line>) -> Vec<(Option<Rat>, Line)> {
    lines.sort_by(|p,q| p.m.cmp(&q.m).then_with(|| q.b.cmp(&p.b)));
    lines.dedup_by(|p,q| p.m == q.m);
    let mut out: Vec<(Option<Rat>, Line)> = Vec::new();
    for l in lines {
        let start = loop {
            let Some((start, last)) = out.last() else { break None };
            let cross = last.b.sub(&l.b).div(&l.m.sub(&last.m));
            if start.as_ref().map_or(true, |v| v < &cross) { break Some(cross); }
            out.pop();
        };
        out.push((start, l));
    }
    out
}

fn active(hull: &[(Option<Rat>, Line)], x: &Rat) -> Line {
    let k = hull.partition_point(|(s,_)| s.as_ref().map_or(true, |s| s <= x));
    hull[k-1].1.clone()
}

fn append_piece(pieces: &mut Vec<RegisteredStripPiece>, lo: &Rat, hi: &Rat,
                lower: Line, upper: Line, aperture: &[Rat; 2]) -> Result<bool, String> {
    // The complete prediction must be qualified. Do not clip an excursion.
    for x in [lo, hi] {
        let (l, h) = (lower.at(x), upper.at(x));
        if l > h { return Err("internal empty fiber after compatible prefix".into()); }
        if l < aperture[0] || h > aperture[1] { return Ok(false); }
    }
    let (l, h) = (lower.coeffs(), upper.coeffs());
    if let Some(last) = pieces.last_mut() {
        if last.bounds_v[1] != *lo || last.at(lo) != [lower.at(lo), upper.at(lo)] {
            return Err("internal discontinuity in registered strip".into());
        }
        if last.lower == l && last.upper == h { last.bounds_v[1] = hi.clone(); return Ok(true); }
    }
    pieces.push(RegisteredStripPiece { bounds_v: [lo.clone(),hi.clone()], lower:l, upper:h });
    Ok(true)
}

// A row which is constant with respect to the query position is compressed
// once for all fourteen masks. Only active crossing cells can fork a cut.
struct MovingRow { lengths: [Line; 4], budget: Rat, g: Rat, h: Rat }
fn slab(gm: &Geometry, prefix: &[Rat;2], currents: &[Rat;2], lo: &Rat, hi: &Rat,
        aperture: &[Rat;2], pieces: &mut Vec<RegisteredStripPiece>) -> Result<bool,String> {
    let middle = mid(lo,hi);
    let points = [Line::c(prefix[0].clone()), Line::c(prefix[1].clone()), Line::x()];
    let midpoints = [prefix[0].clone(),prefix[1].clone(),middle.clone()];
    let mut order = [0,1,2];
    order.sort_by(|&a,&b| midpoints[a].cmp(&midpoints[b]).then(a.cmp(&b)));
    let zi = order.iter().position(|&j| j == 2).expect("unseen index");
    let ys = [currents[0].clone(),currents[1].clone(),z()];
    let cols = [ys[order[0]].sub(&gm.start), ys[order[1]].sub(&ys[order[0]]),
                ys[order[2]].sub(&ys[order[1]]), gm.end.sub(&ys[order[2]])];
    let mut constants: [Rat;16] = std::array::from_fn(|mask| {
        let demand = (0..4).filter(|p| (mask >> p) & 1 != 0)
            .fold(z(), |s,p| s.add(&cols[p]));
        neg(&demand)
    });
    let mut moving = Vec::new();
    let mut one_bin = [z(),z(),z(),z()];
    for cell in &gm.cells {
        let mut last = Line::c(cell.x0.clone());
        let len: [Line;4] = std::array::from_fn(|q| {
            let next = if q == 3 || midpoints[order[q]] >= cell.x1 { Line::c(cell.x1.clone()) }
                else if midpoints[order[q]] <= cell.x0 { Line::c(cell.x0.clone()) }
                else { points[order[q]].clone() };
            let diff = next.sub(&last); last = next; diff
        });
        let budget = cell.total.sub(&cell.g.mul(&cell.x1.sub(&cell.x0)));
        if len.iter().all(|t| t.m == z()) {
            // Fully contained cells have only one nonzero bin and their entire
            // observed change belongs in it independently of the slope width.
            if let Some(j) = len.iter().position(|v| v.b == cell.x1.sub(&cell.x0)) {
                one_bin[j] = one_bin[j].add(&cell.total);
                continue;
            }
            for (mask, c) in constants.iter_mut().enumerate().take(15).skip(1) {
                let length = (0..4).filter(|q| (mask >> q) & 1 != 0).fold(z(), |s,q| s.add(&len[q].b));
                *c = c.add(&cell.h.mul(&length).min(budget.add(&cell.g.mul(&length))));
            }
        } else { moving.push(MovingRow {lengths:len, budget, g:cell.g.clone(), h:cell.h.clone()}); }
    }
    if moving.len() > 3 { return Err("internal unresolved source-knot crossing".into()); }
    let (mut lower,mut neg_upper) = (Vec::new(),Vec::new());
    for (mask,c) in constants.iter().enumerate().take(15).skip(1) {
        let has = |q:usize| (mask >> q) & 1 != 0;
        let cost = (0..4).filter(|&q|has(q)).fold(c.clone(), |s,q|s.add(&one_bin[q]));
        let mut partial = vec![Line::c(cost)];
        for row in &moving {
            let len = (0..4).filter(|&q|has(q)).fold(Line::c(z()), |s,q|s.add(&row.lengths[q]));
            let a = len.mul(&row.h);
            let b = len.mul(&row.g).add(&Line::c(row.budget.clone()));
            // Dominance at both endpoints proves dominance throughout the slab.
            let da = a.sub(&b);
            let (dl,dh) = (da.at(lo),da.at(hi));
            if dl <= z() && dh <= z() { for v in &mut partial { *v = v.add(&a); } }
            else if dl >= z() && dh >= z() { for v in &mut partial { *v = v.add(&b); } }
            else {
                let n = partial.len();
                for t in 0..n { partial.push(partial[t].add(&b)); partial[t] = partial[t].add(&a); }
            }
        }
        match (has(zi),has(zi+1)) {
            (true,false) => neg_upper.extend(partial.iter().map(Line::neg)),
            (false,true) => lower.extend(partial.iter().map(Line::neg)),
            _ => if partial.iter().any(|l| l.at(lo) < z() || l.at(hi) < z()) {
                return Err("internal unsupported extension after compatible prefix".into());
            },
        }
    }
    let (lower,neg_upper) = (upper_hull(lower),upper_hull(neg_upper));
    let mut switches = vec![lo.clone(),hi.clone()];
    for (s,_) in lower.iter().chain(&neg_upper) {
        if let Some(s) = s { if lo < s && s < hi { switches.push(s.clone()); } }
    }
    switches.sort(); switches.dedup();
    if lo == hi {
        return append_piece(pieces,lo,hi,active(&lower,lo),active(&neg_upper,lo).neg(),aperture);
    }
    for win in switches.windows(2) {
        let m = mid(&win[0],&win[1]);
        if !append_piece(pieces,&win[0],&win[1],active(&lower,&m),active(&neg_upper,&m).neg(),aperture)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Preissue the complete *pointwise*, sharp band on a finite closed LOCAL
/// window. Nonbinary switch locations stay exact. A computation limit (64
/// acquisition/order slabs) gives HOLD, never a sampled approximation.
#[allow(clippy::too_many_arguments)]
pub fn forecast_registered_strip(sweeps: &[DerivativeSweep;3], held_side:f64,
    prefix_port_v:[f64;2], prefix_current_a:[f64;2], local_window:[f64;2], series_ohm:f64,
    lead_cubic:f64, qualified_current_a:[f64;2], assumptions_qualified:bool)
    -> Result<RegisteredStripForecast,String> {
    use RegisteredStripStatus::*;
    if !local_window.iter().all(|x| x.is_finite()) || local_window[0] > local_window[1] {
        return Err("finite ordered independently registered local window required".into());
    }
    let p = certify_square_joint_exact_pair(sweeps,held_side,prefix_port_v,prefix_current_a,
        series_ohm,lead_cubic,qualified_current_a,assumptions_qualified)?;
    let empty = |status,reason| Ok(RegisteredStripForecast::empty(status,reason,qualified_current_a));
    match p.status {
        PairStatus::Compatible => {},
        PairStatus::SourceIncompatible => return empty(SourceIncompatible,p.reason),
        PairStatus::Hold => return empty(Hold,p.reason),
        PairStatus::MarginalPassJointFail | PairStatus::PointIncompatible => return empty(PrefixIncompatible,p.reason),
    }
    let (r,k) = (f(series_ohm),f(lead_cubic));
    let y = prefix_current_a.map(f);
    let x = std::array::from_fn(|t|reg(prefix_port_v[t],&y[t],&r,&k));
    let gm = match geometry(sweeps,held_side,&x,&local_window.map(f),&r,&k) {
        Ok(g) => g, Err(why) => return empty(Hold,why)
    };
    if gm.cuts.len() > 65 { return empty(Hold,"registered_strip_exceeds_64_source_order_slabs"); }
    let ap = qualified_current_a.map(f);
    let mut pieces = Vec::new();
    for j in 0..gm.cuts.len().saturating_sub(1).max(1) {
        let (l,h) = (&gm.cuts[j], &gm.cuts[(j+1).min(gm.cuts.len()-1)]);
        if !slab(&gm,&x,&y,l,h,&ap,&mut pieces)? {
            return empty(Hold,"full_prediction_exceeds_qualified_current_aperture");
        }
    }
    Ok(RegisteredStripForecast {status:Predicted,reason:"sharp_pointwise_common_source_registered_strip",pieces,aperture:qualified_current_a})
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_square_joint_exact_triplet::forecast_registered_third_current as point;
    use RegisteredStripStatus::*;
    const AP: [f64;2] = [-128.,128.];
    fn term(x:f64, i:f64, r:f64, k:f64) -> f64 { x+r*i+k*i*i*i }
    fn src(side:f64, xs:&[f64], ys:&[f64], g:&[Option<[f64;2]>], r:f64,k:f64)->DerivativeSweep {
        DerivativeSweep {side,port_v:xs.iter().zip(ys).map(|(&x,&y)|term(x,y,r,k)).collect(),
            current_a:ys.to_vec(),slope_bounds:g.to_vec()}
    }
    fn b(v:f64)->Bracket { [Some(v);2] }
    fn flat(side:f64,lo:f64,hi:f64,r:f64,k:f64)->DerivativeSweep {
        src(side,&[lo,hi],&[0.,0.],&[Some([0.,0.])],r,k)
    }
    fn call(s:&[DerivativeSweep;3],p:[f64;2],y:[f64;2],w:[f64;2],r:f64,k:f64)->RegisteredStripForecast {
        let v=std::array::from_fn(|i|term(p[i],y[i],r,k));
        forecast_registered_strip(s,4.,v,y,w,r,k,AP,true).unwrap()
    }
    #[test]
    fn tent_is_not_the_line_between_pins_and_switches_can_be_nonbinary() {
        let s=[src(1.,&[0.,2.],&[0.,2.],&[Some([0.,2.])],0.,0.),
            flat(2.,0.,2.,0.,0.),flat(3.,0.,2.,0.,0.)];
        let o=call(&s,[0.,2.],[0.,2.],[0.,2.],0.,0.);
        assert_eq!(o.status,Predicted);assert_eq!(o.pieces().len(),2);
        let a=&o.pieces()[0];let b0=&o.pieces()[1];
        assert_eq!(a.local_bounds_v(),[b(0.),b(1.)]);
        assert_eq!(a.coefficients(),[[b(0.),b(0.)],[b(0.),b(2.)]]);
        assert_eq!(b0.coefficients(),[[b(-2.),b(2.)],[b(2.),b(0.)]]);
        assert_eq!(o.bounds_at(1.).unwrap(),Some([b(0.),b(2.)]));
        assert_eq!(o.score(1.,[0.,0.]).unwrap(),Some(true));
        assert_eq!(o.score(1.,[2.,2.]).unwrap(),Some(true));
        assert_eq!(o.score(0.5,[1.01,1.02]).unwrap(),Some(false));
        assert_eq!(o.bounds_at(-0.0001).unwrap(),None);
        assert!(o.score(f64::NAN,[0.,0.]).is_err());
        assert!(o.score(1.,[1.,0.]).is_err());
        let s=[src(1.,&[0.,1.],&[0.,1.],&[Some([0.,3.])],0.,0.),
            flat(2.,0.,1.,0.,0.),flat(3.,0.,1.,0.,0.)];
        let o=call(&s,[0.,1.],[0.,1.],[0.,1.],0.,0.);
        assert_eq!(o.pieces().len(),3);
        let p=&o.pieces()[1];
        assert_eq!(p.local_bound_cf(0),Some((false,vec!["0".into(),"11".into()])));
        assert_eq!(p.local_bound_cf(1),Some((false,vec!["0".into(),"1".into(),"10".into()])));
        assert_eq!(p.coefficients(),[[b(0.),b(0.)],[b(1.),b(0.)]]);
        assert_eq!(p.coefficient_cf(1,0),Some((false,vec!["1".into()])));
        assert!(p.local_bound_cf(2).is_none() && p.coefficient_cf(2,0).is_none() && p.coefficient_cf(0,2).is_none());
        let [lo,hi]=p.local_bounds_v()[0].map(Option::unwrap);
        assert_eq!(lo.to_bits()+1,hi.to_bits());
        assert_eq!(o.score(lo,[1.,1.]).unwrap(),Some(false));
        assert_eq!(o.score(hi,[1.,1.]).unwrap(),Some(true));
    }
    #[test]
    fn actual_two_reads_force_the_folded_affine_transfer_before_new_current() {
        let (r,k)=(0.125,0.5);
        let mut s=[src(1.,&[1.,3.],&[4.75,9.],&[Some([2.,3.])],r,k),
               src(2.,&[1.,3.],&[2.,6.],&[Some([2.,2.])],r,k),
               src(3.,&[1.,3.],&[1.,3.],&[Some([1.,1.])],r,k)];
        let plain=call(&s,[1.,3.],[1.75,0.],[1.,3.],r,k);
        assert_eq!(plain.bounds_at(2.).unwrap(),Some([b(0.75),b(1.)]));
        let run=|s:&[DerivativeSweep;3]|forecast_registered_strip(s,4.,[531./128.,27./8.],[1.75,1.5],[1.,3.],r,k,AP,true).unwrap();
        let o=run(&s);
        assert_eq!(o.status,Predicted);assert_eq!(o.pieces().len(),2);
        assert_eq!(o.pieces()[0].local_bounds_v(),[b(1.),b(1.25)]);
        assert_eq!(o.pieces()[0].coefficients(),[[b(1.75),b(0.)];2]);
        assert_eq!(o.pieces()[1].local_bounds_v(),[b(1.25),b(3.)]);
        assert_eq!(o.pieces()[1].coefficients(),[[b(3.),b(-1.)];2]);
        assert_eq!(o.bounds_at(2.).unwrap(),Some([b(1.);2]));
        // Both attainable terminal roots of this qualified static transfer
        // follow from the SAME forced local law, not two guessed source chords.
        for i in [0.5,1.] {
            let x=3.-i;
            assert_eq!(o.score(x,[i,i]).unwrap(),Some(true));
            assert_eq!(term(x,i,r,k),21./8.);
        }
        assert_ne!(term(3.-0.75,0.75,r,k),21./8.);
        s.swap(0,2);
        for s in &mut s {s.port_v.reverse();s.current_a.reverse();s.slope_bounds.reverse();}
        let rev=run(&s);
        for x in [1.,1.125,1.25,2.5,3.] {assert_eq!(rev.bounds_at_cf(x).unwrap(),o.bounds_at_cf(x).unwrap());}
    }
    #[test]
    fn heterogenous_cells_prefix_order_and_aperture_are_not_bspline_assumptions() {
        let (r,k)=(0.25,0.125);
        let mut s=[src(1.,&[0.,4.],&[0.,3.],&[Some([0.,3.])],r,k),
            src(2.,&[0.,4.],&[0.,-3.],&[Some([-1.,0.])],r,k),
            src(3.,&[-1.,0.,1.5,3.25,4.5],&[0.;5],&[None,Some([0.,0.]),Some([0.,0.]),Some([0.,0.])],r,k)];
        let pref=[6.,6.];let px=[1.,2.];
        let o=call(&s,px,pref,[0.,4.],r,k);
        assert_eq!(o.status,Predicted);assert_eq!(o.bounds_at(3.).unwrap(),Some([b(9.);2]));
        let p=std::array::from_fn(|j|term(px[j],pref[j],r,k));
        for j in 0..=32 {
            let x=j as f64/8.;
            let oracle=point(&s,4.,p,pref,x,r,k,AP,true).unwrap();
            assert_eq!(o.bounds_at(x).unwrap(),oracle.current_a);
        }
        let reverse=call(&s,[2.,1.],pref,[0.,4.],r,k);
        assert_eq!(reverse.pieces().len(),o.pieces().len());
        assert_eq!(reverse.bounds_at(3.).unwrap(),o.bounds_at(3.).unwrap());
        assert_eq!(call(&s,px,[111.,6.],[0.,4.],r,k).status,PrefixIncompatible);
        assert_eq!(call(&s,px,pref,[0.,5.],r,k).status,Hold);
        s[2].slope_bounds[2]=None;
        let bad=call(&s,[0.,0.],[0.,0.],[0.,3.25],r,k);
        assert_eq!(bad.status,Hold);assert!(bad.pieces().is_empty());
        assert_eq!(bad.score(1.,[0.,0.]).unwrap(),None);
        let good=call(&s,[0.,0.],[0.,0.],[0.,1.5],r,k);
        assert_eq!(good.status,Predicted);
        s[1].slope_bounds[0]=Some([-4.,-3.]);
        assert_eq!(call(&s,[0.,0.],[0.,0.],[0.,1.],r,k).status,SourceIncompatible);
        let s=[flat(1.,0.,2.,0.,0.),src(2.,&[0.,2.],&[0.,0.],&[Some([-1.,1.])],0.,0.),flat(3.,0.,2.,0.,0.)];
        let clipped=forecast_registered_strip(&s,4.,[0.,2.],[0.,0.],[0.,2.],0.,0.,[-1.,1.],true).unwrap();
        assert_eq!(clipped.status,Hold);assert_eq!(clipped.reason,"full_prediction_exceeds_qualified_current_aperture");
        assert!(clipped.pieces().is_empty());
        let single=forecast_registered_strip(&s,4.,[0.,2.],[0.,0.],[0.,0.],0.,0.,[-1.,1.],true).unwrap();
        assert_eq!(single.bounds_at(0.).unwrap(),Some([b(0.);2]));
        assert_eq!(single.bounds_at(0.25).unwrap(),None);
        assert_eq!(single.score(0.,[-2.,0.]).unwrap(),None);
        assert!(forecast_registered_strip(&s,4.,[0.,2.],[0.,0.],[2.,1.],0.,0.,AP,true).is_err());
        assert_eq!(forecast_registered_strip(&s,4.,[0.,2.],[0.,0.],[0.,1.],0.,0.,AP,false).unwrap().status,Hold);
    }
    #[test]
    fn explicit_arrangement_budget_holds_instead_of_connecting_sparse_samples() {
        let xs:Vec<_>=(0..=68).map(f64::from).collect();
        let s=std::array::from_fn(|j|src(j as f64+1.,&xs,&vec![0.;69],&vec![Some([0.,0.]);68],0.,0.));
        let o=call(&s,[0.,1.],[0.,0.],[0.,68.],0.,0.);
        assert_eq!(o.status,Hold);assert_eq!(o.reason,"registered_strip_exceeds_64_source_order_slabs");
        let o=call(&s,[0.,1.],[0.,0.],[0.,64.],0.,0.);
        assert_eq!(o.status,Predicted);assert_eq!(o.pieces().len(),1);
    }

    #[test]
    fn every_integer_transport_projection_agrees_at_half_knots_for_all_feasible_prefixes() {
        use std::collections::BTreeMap;
        // Independent primal enumeration: in half-current and half-voltage
        // units two signed-weighted rows have per-step capacity 3 and totals
        // 6 and 18. Integral flow vertices exist for integral fixed prefixes.
        fn paths(ticks:&[i32], total:i32)->Vec<Vec<i32>>{
            fn rec(ticks:&[i32],total:i32,sofar:&mut Vec<i32>,out:&mut Vec<Vec<i32>>){
                let j=sofar.len();
                if j==ticks.len(){if sofar[j-1]==total {out.push(sofar.clone());} return;}
                let last=sofar[j-1];
                for v in last..=(last+3*(ticks[j]-ticks[j-1])).min(total){
                    if v+3*(ticks[ticks.len()-1]-ticks[j])<total {continue;}
                    sofar.push(v);rec(ticks,total,sofar,out);sofar.pop();
                }
            }
            let mut out=Vec::new();rec(ticks,total,&mut vec![0],&mut out);out
        }
        let s=[src(1.,&[0.,4.],&[0.,3.],&[Some([0.,3.])],0.,0.),
            src(2.,&[0.,4.],&[0.,-3.],&[Some([-1.,0.])],0.,0.),flat(3.,0.,4.,0.,0.)];
        let mut expected=BTreeMap::<(i32,i32,i32),(i32,i32)>::new();
        for z in 0..=8 {
            let mut t=vec![0,2,4,8,z];t.sort();t.dedup();
            let ix=[2,4,z].map(|x|t.binary_search(&x).unwrap());
            let paths_b=paths(&t,18);
            for a in paths(&t,6) {for b in &paths_b{
                let [p,q,y]=ix.map(|j|a[j]+b[j]);
                let e=expected.entry((p,q,z)).or_insert((y,y));
                e.0=e.0.min(y);e.1=e.1.max(y);
            }}
        }
        let mut exact=0;
        for i in 0..=12 {for j in 0..=24 {
            let o=call(&s,[1.,2.],[i as f64/2.,j as f64/2.],[0.,4.],0.,0.);
            if !expected.contains_key(&(i,j,0)) {assert_eq!(o.status,PrefixIncompatible);continue;}
            assert_eq!(o.status,Predicted);
            for t in 0..=8{
                let &(l,h)=expected.get(&(i,j,t)).unwrap();
                assert_eq!(o.bounds_at(t as f64/2.).unwrap(),Some([b(l as f64/2.),b(h as f64/2.)]));
                exact+=1;
            }
        }}
        assert_eq!(exact,expected.len());assert!(exact>800);
    }
}
