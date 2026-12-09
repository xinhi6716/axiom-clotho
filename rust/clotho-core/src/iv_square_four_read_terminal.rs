//! Preissue a fourth terminal current from three attained reads and three source
//! sweeps. All four reads use one set of source trajectories, one fixed lead,
//! and the signed quadratic transfer in drawn square side at common local x.
//!
//! In local order the four coordinates split every source cell into FIVE bins.
//! Row sums are the observed source changes; column sums are successive held
//! changes including the two measured source margins. For each of the thirty
//! proper, nonempty bin subsets, a row of width D, signed slopes g..h and
//! measured change T has sharp capacity min(h*w, T-g*(D-w)), where w is its
//! total selected width. Bounded-transport cut sufficiency follows by
//! subtracting the lower bounds and applying max-flow/min-cut. Every feasible
//! allocation is realized by a piecewise-linear trajectory through the measured
//! knots and the inserted values on each qualified cell.
//!
//! Within each source-knot/order slab, w is AFFINE before the minimum is
//! taken. Its two endpoint values specify it exactly; we never interpolate
//! already projected bounds. A subset cut has coefficient -1, 0, or +1 on
//! the unknown current. Its exact affine facets give the sharp local strip.
//! Finally intersect each strip piece with x=V-rI-kI³ by four weak cubic
//! inequalities. This preserves isolated points, tangencies and disconnected
//! support. Different fourth setpoints need not share a trajectory witness.
//!
//! Output is conditional static support, not a dynamical branch selection,
//! calibrated predictive coverage or a measured-device accuracy result.

use crate::iv_cubic_closed_support::{solve_closed, Support};
use crate::iv_forest_rational::Rat;
use crate::iv_square_joint_exact_triplet::{certify_square_joint_exact_triplet, TripletStatus};
use crate::iv_square_port_derivative::DerivativeSweep;
pub use crate::iv_square_registered_terminal::{
    RegisteredTerminalComponent as FourReadTerminalComponent,
    RegisteredTerminalKind as FourReadTerminalKind,
    RegisteredTerminalRelation as FourReadTerminalRelation,
    RegisteredTerminalStatus as FourReadTerminalStatus,
};

const BINS: usize = 5;
const FULL: usize = (1 << BINS) - 1;
const MAX_ORDER_SLABS: usize = 64;
const MAX_PIECES: usize = 256;
type EndValues = [Rat; 2];
type BinValues = [Rat; BINS];

fn zero() -> Rat { Rat::from_i64(0) }
fn minus(x: &Rat) -> Rat { zero().sub(x) }
fn mid(a: &Rat, b: &Rat) -> Rat { a.add(b).div(&Rat::from_i64(2)) }
fn reg(v: f64, i: &Rat, r: &Rat, k: &Rat) -> Rat {
    Rat::from_f64(v).sub(&i.mul(&r.add(&k.mul(i).mul(i))))
}
fn selected(values: &BinValues, mask: usize) -> Rat {
    values.iter().enumerate().filter(|(j,_)| (mask >> j) & 1 != 0)
        .fold(zero(), |sum, (_,v)| sum.add(v))
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Line { b: Rat, m: Rat }
impl Line {
    fn through(x: &EndValues, v: &EndValues) -> Self {
        let m = if x[0] == x[1] { zero() } else { v[1].sub(&v[0]).div(&x[1].sub(&x[0])) };
        Self { b: v[0].sub(&m.mul(&x[0])), m }
    }
    fn at(&self, x: &Rat) -> Rat { self.b.add(&self.m.mul(x)) }
    fn neg(&self) -> Self { Self { b: minus(&self.b), m: minus(&self.m) } }
}

/// Slope-ordered upper envelope. A line touching only at a single x creates
/// no new open segment, but the endpoint value is unchanged.
fn envelope(mut lines: Vec<Line>) -> Vec<(Option<Rat>, Line)> {
    lines.sort_by(|a,b| a.m.cmp(&b.m).then_with(|| b.b.cmp(&a.b)));
    lines.dedup_by(|a,b| a.m == b.m);
    let mut hull: Vec<(Option<Rat>, Line)> = Vec::new();
    for line in lines {
        let start = loop {
            let Some((prev,last)) = hull.last() else { break None };
            let t = last.b.sub(&line.b).div(&line.m.sub(&last.m));
            if prev.as_ref().map_or(true, |p| p < &t) { break Some(t); }
            hull.pop();
        };
        hull.push((start,line));
    }
    hull
}

fn active(hull: &[(Option<Rat>,Line)], x: &Rat) -> Line {
    let j = hull.partition_point(|(s,_)| s.as_ref().map_or(true,|s| s<=x));
    hull[j-1].1.clone()
}

struct Cell { a: Rat, b: Rat, d: Rat, g: Rat, h: Rat, total: Rat }
struct Geometry { cells: Vec<Cell>, start: Rat, end: Rat, cuts: Vec<Rat> }

/// The original triplet certifier checks each full source (shape, registered
/// order, hard slopes, raw and possible source excursions, held geometry).
/// The proposed fourth local window is a separate qualification, not inferred
/// from those three reads: its entire span and any intervening edges must exist.
fn geometry(sweeps: &[DerivativeSweep;3], held: f64, x: &[Rat;3], window: &EndValues,
            r: &Rat, k: &Rat) -> Result<Geometry, &'static str> {
    let left = x.iter().min().unwrap().min(&window[0]);
    let right = x.iter().max().unwrap().max(&window[1]);
    let mut cuts = window.to_vec();
    cuts.extend(x.iter().filter(|v| window[0] < **v && **v < window[1]).cloned());
    let mut gm = Geometry { cells: vec![], start: zero(), end: zero(), cuts };
    let sides = [sweeps[0].side,sweeps[1].side,sweeps[2].side,held].map(Rat::from_f64);
    for (j,s) in sweeps.iter().enumerate() {
        let (p,q) = (&sides[(j+1)%3], &sides[(j+2)%3]);
        let w = sides[3].sub(p).mul(&sides[3].sub(q)).div(&sides[j].sub(p).mul(&sides[j].sub(q)));
        let mut ys: Vec<_> = s.current_a.iter().copied().map(Rat::from_f64).collect();
        let mut xs: Vec<_> = s.port_v.iter().zip(&ys).map(|(&v,y)| reg(v,y,r,k)).collect();
        let mut slopes = s.slope_bounds.clone();
        if xs.len()>1 && xs[0]>xs[1] { xs.reverse(); ys.reverse(); slopes.reverse(); }
        if left < &xs[0] || right > xs.last().unwrap() {
            return Err("four_read_window_outside_common_source_support");
        }
        let a = match xs.binary_search(left) { Ok(j)=>j, Err(j)=>j-1 };
        let b = xs.binary_search(right).unwrap_or_else(|j|j);
        gm.start = gm.start.add(&w.mul(&ys[a]));
        gm.end = gm.end.add(&w.mul(&ys[b]));
        for n in a..b {
            let [g,h] = slopes[n].ok_or("four_read_window_crosses_denied_source_edge")?
                .map(|v|w.mul(&Rat::from_f64(v)));
            let (g,h) = if g<=h { (g,h) } else { (h,g) };
            gm.cells.push(Cell { a:xs[n].clone(), b:xs[n+1].clone(), d:xs[n+1].sub(&xs[n]),
                g, h, total:w.mul(&ys[n+1].sub(&ys[n])) });
        }
        gm.cuts.extend(xs[a..=b].iter().filter(|v| window[0]<**v && **v<window[1]).cloned());
    }
    gm.cuts.sort(); gm.cuts.dedup();
    Ok(gm)
}

/// Five lengths for one clipped source cell, in fixed within-slab order.
/// At a shared boundary any interchanged equal coordinates have zero bin width.
fn widths(c: &Cell, x: &[&Rat;4], order: &[usize;4]) -> BinValues {
    let mut last = &c.a;
    std::array::from_fn(|j| {
        let next = if j==BINS-1 { &c.b } else { x[order[j]].clamp(&c.a,&c.b) };
        let d = next.sub(last);
        last = next;
        d
    })
}

struct Row<'a> { cell: &'a Cell, widths: [BinValues;2] }

/// For one selected subset all its capacities are evaluated on the SAME
/// cell allocations. At most three rows straddle moving x, one per source;
/// expansion consequently gives at most 2³ supporting affine facets per cut.
fn bounds(gm: &Geometry, prefix: &[Rat;3], y: &[Rat;3], xx: &EndValues)
          -> Result<(Vec<Line>,Vec<Line>), String> {
    let m = mid(&xx[0],&xx[1]);
    let positions = [&prefix[0],&prefix[1],&prefix[2],&m];
    let mut order = [0,1,2,3];
    order.sort_by(|&p,&q| positions[p].cmp(positions[q]).then(p.cmp(&q)));
    let moving = order.iter().position(|&j|j==3).unwrap();
    let z = zero();
    let yy = [&y[0],&y[1],&y[2],&z]; // unknown I has baseline 0; retain its coefficient below
    let demand: BinValues = std::array::from_fn(|j| {
        let from = if j==0 { &gm.start } else { yy[order[j-1]] };
        let to = if j==BINS-1 { &gm.end } else { yy[order[j]] };
        to.sub(from)
    });
    let mut fixed: BinValues = std::array::from_fn(|j| minus(&demand[j]));
    let mut rows = Vec::new();
    for c in &gm.cells {
        let lens: [BinValues;2] = std::array::from_fn(|j|
            widths(c,&[&prefix[0],&prefix[1],&prefix[2],&xx[j]],&order));
        if let Some(b) = (0..BINS).find(|&b| lens[0][b]==c.d && lens[1][b]==c.d) {
            // A whole measured change belongs to ONE fixed bin.
            fixed[b] = fixed[b].add(&c.total);
        } else { rows.push(Row { cell:c, widths:lens }); }
    }
    let (mut lower,mut neg_upper) = (Vec::new(),Vec::new());
    for mask in 1..FULL {
        let c = selected(&fixed,mask);
        let mut facets = vec![[c.clone(),c]];
        for row in &rows {
            let c = row.cell;
            let width: EndValues = std::array::from_fn(|j| selected(&row.widths[j],mask));
            let u: EndValues = std::array::from_fn(|j| c.h.mul(&width[j]));
            let v: EndValues = std::array::from_fn(|j| c.total.sub(&c.g.mul(&c.d.sub(&width[j]))));
            let add = |p:&EndValues,q:&EndValues| [p[0].add(&q[0]),p[1].add(&q[1])];
            // Exact affine dominance on the two endpoints implies dominance
            // throughout the slab (including arbitrarily narrow interior kinks).
            if (u[0]<=v[0] && u[1]<=v[1]) || (v[0]<=u[0] && v[1]<=u[1]) {
                let q = if u[0]<=v[0] && u[1]<=v[1] {&u} else {&v};
                for p in &mut facets { *p=add(p,q); }
            } else {
                if facets.len()>=8 { return Err("internal unresolved source-order slab".into()); }
                let n = facets.len();
                for i in 0..n {
                    let other = add(&facets[i],&v);
                    facets[i] = add(&facets[i],&u);
                    facets.push(other);
                }
            }
        }
        let plus = (mask>>moving)&1 != 0;
        let neg = (mask>>(moving+1))&1 != 0;
        for v in facets {
            if plus==neg {
                if v[0]<z || v[1]<z { return Err("internal infeasible cut after compatible prefix".into()); }
            } else {
                let line = Line::through(xx,&v).neg();
                if plus { neg_upper.push(line); } else { lower.push(line); }
            }
        }
    }
    Ok((lower,neg_upper))
}

#[derive(Clone)]
struct Piece { x: EndValues, l: Line, u: Line }
enum StripError { Hold(&'static str), Internal(String) }

fn strip(gm: &Geometry, x: &[Rat;3], y: &[Rat;3], ap: &EndValues) -> Result<Vec<Piece>,StripError> {
    let mut pieces: Vec<Piece> = Vec::new();
    if gm.cuts.len()>MAX_ORDER_SLABS+1 {
        return Err(StripError::Hold("four_read_window_exceeds_64_source_order_slabs"));
    }
    for j in 0..gm.cuts.len().saturating_sub(1).max(1) {
        let a=&gm.cuts[j];
        let b=&gm.cuts[(j+1).min(gm.cuts.len()-1)];
        let (lo,hi)=bounds(gm,x,y,&[a.clone(),b.clone()]).map_err(StripError::Internal)?;
        let (lo,hi)=(envelope(lo),envelope(hi));
        let mut cuts=vec![a.clone(),b.clone()];
        cuts.extend(lo.iter().chain(&hi).filter_map(|(q,_)| q.as_ref()).filter(|q|a<*q && *q<b).cloned());
        cuts.sort(); cuts.dedup();
        for i in 0..cuts.len().saturating_sub(1).max(1) {
            let l=&cuts[i];
            let h=&cuts[(i+1).min(cuts.len()-1)];
            let m=mid(l,h);
            let (lower,upper)=(active(&lo,&m),active(&hi,&m).neg());
            for t in [l,h] {
                let (min,max)=(lower.at(t),upper.at(t));
                if min>max { return Err(StripError::Internal("internal empty fourth-current fiber".into())); }
                if min<ap[0] || max>ap[1] { return Err(StripError::Hold("full_prediction_exceeds_qualified_current_aperture")); }
            }
            if let Some(p)=pieces.last_mut() {
                if p.x[1]!=*l || p.l.at(l)!=lower.at(l) || p.u.at(l)!=upper.at(l) {
                    return Err(StripError::Internal("internal discontinuous fourth-current strip".into()));
                }
                if p.l==lower && p.u==upper { p.x[1]=h.clone(); continue; }
            }
            if pieces.len()==MAX_PIECES { return Err(StripError::Hold("four_read_strip_exceeds_256_affine_pieces")); }
            pieces.push(Piece {x:[l.clone(),h.clone()],l:lower,u:upper});
        }
    }
    Ok(pieces)
}

/// Algebraic support and display brackets are intentionally separate. Score
/// a delayed hard interval against the retained exact set, not rounded bounds.
#[derive(Clone,Debug)]
pub struct FourReadTerminalPrediction {
    pub status: FourReadTerminalStatus,
    pub reason: &'static str,
    pub source_piece_count: usize,
    pub components: Vec<FourReadTerminalComponent>,
    support: Option<Support>,
    aperture_a: [f64;2],
}

impl FourReadTerminalPrediction {
    /// Exact static components for in-crate same-information comparisons.
    pub(crate) fn exact_support(&self) -> Option<&Support> { self.support.as_ref() }

    pub fn score_current(&self, observed_a:[f64;2]) -> Result<FourReadTerminalRelation,String> {
        let [a,b]=observed_a;
        if !a.is_finite() || !b.is_finite() || a>b { return Err("finite ordered observed current interval required".into()); }
        let Some(s)=&self.support else { return Ok(FourReadTerminalRelation::NoPrediction); };
        if a<self.aperture_a[0] || b>self.aperture_a[1] { return Ok(FourReadTerminalRelation::NoPrediction); }
        Ok(if s.intersects(&observed_a.map(Rat::from_f64))? { FourReadTerminalRelation::IntersectsStaticSupport }
           else { FourReadTerminalRelation::Disjoint })
    }
}

fn terminal(p:&Piece, v:&Rat, r:&Rat, k:&Rat) -> Result<Support,&'static str> {
    let one=Rat::from_i64(1);
    // x >= a, x <= b, I >= L(x), I <= U(x) at the SAME x = V-H(I).
    let constraints=[
        [v.sub(&p.x[0]),minus(r),zero(),minus(k)],
        [p.x[1].sub(v),r.clone(),zero(),k.clone()],
        [minus(&p.l.at(v)),one.add(&p.l.m.mul(r)),zero(),p.l.m.mul(k)],
        [p.u.at(v),minus(&one.add(&p.u.m.mul(r))),zero(),minus(&p.u.m.mul(k))],
    ];
    let lo=p.l.at(&p.x[0]).min(p.l.at(&p.x[1]));
    let hi=p.u.at(&p.x[0]).max(p.u.at(&p.x[1]));
    solve_closed(&constraints,&[lo,hi])
}

/// No fourth current or fourth local coordinate is accepted at issuance.
/// The three raw achieved prefix voltages and currents must be paired. Both
/// qualification flags represent independent experimental assumptions, never
/// facts inferred from this algorithm or from the eventual target reading.
#[allow(clippy::too_many_arguments)]
pub fn predict_four_read_terminal(
    sweeps:&[DerivativeSweep;3], held_side:f64, prefix_port_v:[f64;3], prefix_current_a:[f64;3],
    local_window:[f64;2], terminal_v:f64, r_ohm:f64, k_v_per_a3:f64,
    qualified_current_a:[f64;2], qualified:bool, local_domain_attested:bool,
) -> Result<FourReadTerminalPrediction,String> {
    use FourReadTerminalStatus as T;
    if !terminal_v.is_finite() || !local_window.iter().all(|v|v.is_finite()) || local_window[0]>local_window[1] {
        return Err("finite preissued terminal voltage and ordered independent local window required".into());
    }
    let no=|status,reason,n| FourReadTerminalPrediction { status,reason,source_piece_count:n,
        components:vec![],support:None,aperture_a:qualified_current_a };
    let p=certify_square_joint_exact_triplet(sweeps,held_side,prefix_port_v,prefix_current_a,
        r_ohm,k_v_per_a3,qualified_current_a,qualified && local_domain_attested)?;
    if !local_domain_attested { return Ok(no(T::Hold,"local_window_not_attested_exhaustive_for_terminal_query",0)); }
    match p.status {
        TripletStatus::Compatible=>{},
        TripletStatus::Hold=>return Ok(no(T::Hold,p.reason,0)),
        TripletStatus::SourceIncompatible=>return Ok(no(T::SourceIncompatible,p.reason,0)),
        TripletStatus::PairIncompatible | TripletStatus::PairwisePassJointFail=>return Ok(no(T::PrefixIncompatible,p.reason,0)),
    }
    let (r,k)=(Rat::from_f64(r_ohm),Rat::from_f64(k_v_per_a3));
    let y=prefix_current_a.map(Rat::from_f64);
    let x=std::array::from_fn(|j|reg(prefix_port_v[j],&y[j],&r,&k));
    let gm=match geometry(sweeps,held_side,&x,&local_window.map(Rat::from_f64),&r,&k) {
        Ok(g)=>g, Err(why)=>return Ok(no(T::Hold,why,0))
    };
    let pieces=match strip(&gm,&x,&y,&qualified_current_a.map(Rat::from_f64)) {
        Ok(s)=>s, Err(StripError::Hold(why))=>return Ok(no(T::Hold,why,0)), Err(StripError::Internal(e))=>return Err(e)
    };
    let v=Rat::from_f64(terminal_v);
    let n=pieces.len();
    let mut parts=Vec::with_capacity(n);
    for p in &pieces {
        match terminal(p,&v,&r,&k) { Ok(s)=>parts.push(s), Err(why)=>return Ok(no(T::Hold,why,n)) }
    }
    let support=Support::union_all(parts);
    let mut components=Vec::new();
    let finite=|pair:[Option<f64>;2]| match pair { [Some(l),Some(h)]=>Ok([l,h]), _=>Err("fourth current endpoint outside finite qualified aperture") };
    for c in support.components() {
        let point=c.is_point();
        let lower_a=finite(c.lower.bracket())?;
        components.push(FourReadTerminalComponent { kind:if point { FourReadTerminalKind::Point } else { FourReadTerminalKind::Interval },
            lower_a, upper_a:if point {lower_a} else {finite(c.upper.bracket())?} });
    }
    let (status,reason)=if components.is_empty() { (T::NoStaticSolution,"no_static_solution_on_exhaustive_four_read_strip") }
        else { (T::StaticSupport,"sharp_preissued_fourth_current_on_three_read_common_source_strip") };
    Ok(FourReadTerminalPrediction { status,reason,source_piece_count:n,components,support:Some(support),aperture_a:qualified_current_a })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_square_registered_terminal::predict_registered_terminal as old;
    use FourReadTerminalKind::{Point,Interval};
    use FourReadTerminalRelation::{Disjoint,IntersectsStaticSupport as Hit,NoPrediction};
    use FourReadTerminalStatus::*;

    const AP:[f64;2]=[-128.,128.];
    fn port(x:f64,y:f64,r:f64,k:f64)->f64 { x+r*y+k*y*y*y }
    fn src(side:f64,x:&[f64],y:&[f64],g:&[Option<[f64;2]>],r:f64,k:f64)->DerivativeSweep {
        DerivativeSweep { side, port_v:x.iter().zip(y).map(|(&x,&y)|port(x,y,r,k)).collect(),
            current_a:y.to_vec(),slope_bounds:g.to_vec() }
    }
    fn toy(r:f64,k:f64)->[DerivativeSweep;3] {
        [src(1.,&[1.,6.],&[1.,9.],&[Some([1.,4.])],r,k),
         src(2.,&[1.,6.],&[10.,16.],&[Some([1.,2.])],r,k),
         src(3.,&[1.,6.],&[10.,20.],&[Some([2.,2.])],r,k)]
    }
    fn issue(s:&[DerivativeSweep;3],x:[f64;3],y:[f64;3],w:[f64;2],v:f64,r:f64,k:f64)->FourReadTerminalPrediction {
        let pref=std::array::from_fn(|j|port(x[j],y[j],r,k));
        predict_four_read_terminal(s,4.,pref,y,w,v,r,k,AP,true,true).unwrap()
    }
    fn polynomial(v:f64,ab:[i64;3])->Rat {
        let y=Rat::from_f64(v);
        Rat::from_i64(ab[0]).mul(&y).mul(&y).mul(&y).add(&Rat::from_i64(ab[1]).mul(&y)).add(&Rat::from_i64(ab[2]))
    }
    #[test]
    fn all_three_pair_conditioned_answers_accept_but_joint_fourth_excludes() {
        let (r,k)=(0.125,1./64.);
        let s=toy(r,k);
        let pv=[1591./512.,558579./32768.,1213085./32768.];
        let y=[3.5,9.375,12.625];
        let v=54397./512.; // fixed before any fourth current
        let q=predict_four_read_terminal(&s,4.,pv,y,[1.,6.],v,r,k,AP,true,true).unwrap();
        assert_eq!(q.status,StaticSupport);
        assert_eq!(q.components.len(),1);
        let c=&q.components[0];
        assert_eq!(c.kind,Interval);
        assert_eq!(c.lower_a,[18.46050421203777,18.460504212037772]);
        assert_eq!(c.upper_a,[18.488572690090756,18.48857269009076]);
        for (br,p) in [(c.lower_a,[56,960,-370027]),(c.upper_a,[8,192,-54109])] {
            assert_eq!(br[0].to_bits()+1,br[1].to_bits());
            assert!(polynomial(br[0],p)<zero() && polynomial(br[1],p)>zero());
        }
        assert_eq!(q.score_current([18.5;2]).unwrap(),Disjoint);
        assert_eq!(q.score_current([18.48;2]).unwrap(),Hit);
        assert_eq!(q.score_current([c.lower_a[0];2]).unwrap(),Disjoint);
        assert_eq!(q.score_current([c.lower_a[1];2]).unwrap(),Hit);
        assert_eq!(q.score_current([c.upper_a[0];2]).unwrap(),Hit);
        assert_eq!(q.score_current([c.upper_a[1];2]).unwrap(),Disjoint);
        assert_eq!(q.score_current(c.upper_a).unwrap(),Hit);
        let mut pair_hi=f64::INFINITY;
        for ix in [[0,1],[0,2],[1,2]] {
            let pair=old(&s,4.,ix.map(|j|pv[j]),ix.map(|j|y[j]),[1.,6.],v,r,k,AP,true,true).unwrap();
            assert_eq!(pair.components.len(),1);
            assert_eq!(pair.components[0].lower_a,c.lower_a);
            pair_hi=pair_hi.min(pair.components[0].upper_a[1]);
            assert_eq!(pair.score_current([18.5;2]).unwrap(),Hit);
        }
        assert_eq!(pair_hi,18.5);
        // Diagnostic using brackets, never the score criterion.
        let width_gain=(pair_hi-c.upper_a[1])/(pair_hi-c.lower_a[0]);
        assert!((width_gain-0.2893298374).abs()<1e-9);
        // For any dropped prefix the compatible old inputs remain real; it is
        // the nonconsecutive 2+4 cut, not access to another measurement, that helps.
        let mut s=s;
        for a in &mut s { a.current_a.reverse(); a.port_v.reverse(); a.slope_bounds.reverse(); }
        s.swap(0,2);
        for ix in [[2,0,1],[1,2,0],[1,0,2]] {
            let alt=predict_four_read_terminal(&s,4.,ix.map(|j|pv[j]),ix.map(|j|y[j]),[1.,6.],v,r,k,AP,true,true).unwrap();
            assert_eq!(alt.components,q.components);
            assert_eq!(alt.source_piece_count,q.source_piece_count);
        }
    }

    #[test]
    fn a_cubic_fold_remains_two_points_not_one_interval() {
        let (r,k)=(0.125,0.5);
        let s=[src(1.,&[1.,3.],&[4.75,9.],&[Some([2.,3.])],r,k),
               src(2.,&[1.,3.],&[2.,6.],&[Some([2.,2.])],r,k),
               src(3.,&[1.,3.],&[1.,3.],&[Some([1.,1.])],r,k)];
        let x=[1.,1.25,1.5];
        let y=[1.75,1.75,1.5];
        let q=issue(&s,x,y,[1.,3.],21./8.,r,k);
        assert_eq!(q.source_piece_count,2);
        assert_eq!(q.components.len(),2);
        for (c,v) in q.components.iter().zip([0.5,1.]) {
            assert_eq!(c.kind,Point); assert_eq!(c.lower_a,[v;2]); assert_eq!(c.upper_a,[v;2]);
            assert_eq!(q.score_current([v;2]).unwrap(),Hit);
        }
        assert_eq!(q.score_current([0.625,0.875]).unwrap(),Disjoint);
        // An identical achieved read is redundant, not extra evidence.
        let repeated=issue(&s,[1.25,1.25,1.5],y,[1.,3.],21./8.,r,k);
        assert_eq!(repeated.components,q.components);
        let conflict=issue(&s,[1.25,1.25,1.5],[1.625,1.75,1.5],[1.,3.],21./8.,r,k);
        assert_eq!(conflict.status,PrefixIncompatible);
        assert_eq!(conflict.score_current([0.5;2]).unwrap(),NoPrediction);
        let outside=issue(&s,x,y,[1.,3.],100.,r,k);
        assert_eq!(outside.status,NoStaticSolution);
        assert!(outside.components.is_empty());
        assert_eq!(outside.score_current([0.,1.]).unwrap(),Disjoint);
    }

    #[test]
    fn exhaustive_domain_and_unclipped_aperture_are_separate_prerequisites() {
        let zero_curve=|side,ranges:&[Option<[f64;2]>]| src(side,&[0.,1.,2.],&[0.;3],ranges,0.,0.);
        let flat=[Some([0.,0.]);2];
        let mut s=[zero_curve(1.,&flat),src(2.,&[0.,2.],&[0.;2],&[Some([-1.,1.])],0.,0.),
            zero_curve(3.,&flat)];
        let checked=|s:&[DerivativeSweep;3],w,v,ap,q,dom|predict_four_read_terminal(
            s,4.,[0.;3],[0.;3],w,v,0.,0.,ap,q,dom).unwrap();
        // All individual sources stay in the aperture; the transferable
        // full strip need not. Clipping the composite law would be unsound.
        let p=checked(&s,[0.,2.],1.,[-1.,1.],true,true);
        assert_eq!(p.status,Hold);
        assert_eq!(p.reason,"full_prediction_exceeds_qualified_current_aperture");
        assert_eq!(p.score_current([0.;2]).unwrap(),NoPrediction);
        for (q,e) in [(true,false),(false,true)] {
            let p=checked(&s,[0.,2.],1.,AP,q,e);
            assert_eq!(p.status,Hold); assert_eq!(p.score_current([0.;2]).unwrap(),NoPrediction);
        }
        assert_eq!(checked(&s,[-1.,2.],1.,AP,true,true).status,Hold);
        s[2].slope_bounds[1]=None;
        assert_eq!(checked(&s,[0.,1.],0.25,AP,true,true).status,StaticSupport);
        let refused=checked(&s,[0.,2.],0.25,AP,true,true);
        assert_eq!(refused.status,Hold);
        assert_eq!(refused.reason,"four_read_window_crosses_denied_source_edge");
        s[1].slope_bounds[0]=Some([1.,1.]);
        assert_eq!(checked(&s,[0.,1.],0.25,AP,true,true).status,SourceIncompatible);
        let point: [DerivativeSweep;3]=std::array::from_fn(|j|src(j as f64+1.,&[2.],&[1.],&[],0.125,0.));
        for (v,status) in [(2.125,StaticSupport),(2.,NoStaticSolution)] {
            let p=issue(&point,[2.;3],[1.;3],[2.;2],v,0.125,0.);
            assert_eq!(p.status,status);
            if status==StaticSupport { assert_eq!(p.components[0].lower_a,[1.,1.]); }
            assert_eq!(p.score_current([-129.,0.]).unwrap(),NoPrediction);
            assert!(p.score_current([f64::NAN,0.]).is_err() && p.score_current([2.,1.]).is_err());
        }
        assert!(predict_four_read_terminal(&point,4.,[2.;3],[1.;3],[1.,0.],2.,0.,0.,AP,true,true).is_err());
        assert!(predict_four_read_terminal(&point,4.,[2.;3],[1.;3],[1.,2.],f64::NAN,0.,0.,AP,true,true).is_err());
        assert!(predict_four_read_terminal(&point,4.,[2.;3],[1.;3],[1.,2.],2.,0.,f64::NAN,AP,true,true).is_err());
    }

    #[test]
    fn missing_joint_prefix_witness_and_resource_hold_cannot_issue() {
        let (r,k)=(0.5,0.125);
        let s=[src(1.,&[0.,4.],&[0.,3.],&[Some([0.,3.])],r,k),
               src(2.,&[0.,4.],&[0.,-3.],&[Some([-1.,0.])],r,k),
               src(3.,&[0.,4.],&[0.,0.],&[Some([0.,0.])],r,k)];
        let p=issue(&s,[1.,2.,3.],[6.,6.,12.],[0.,4.],0.5,r,k);
        assert_eq!(p.status,PrefixIncompatible);
        assert_eq!(p.reason,"three_pairs_pass_but_common_source_increment_cut_fails");
        assert_eq!(p.score_current([0.;2]).unwrap(),NoPrediction);
        let knots:Vec<f64>=(0..=65).map(f64::from).collect();
        let s=std::array::from_fn(|j|src(j as f64+1.,&knots,&[0.;66],&[Some([0.,0.]);65],0.,0.));
        let p=issue(&s,[0.,1.,2.],[0.;3],[0.,65.],32.,0.,0.);
        assert_eq!(p.status,Hold); assert_eq!(p.reason,"four_read_window_exceeds_64_source_order_slabs");
        assert!(p.components.is_empty());
        let p=issue(&s,[0.,1.,2.],[0.;3],[0.,64.],32.,0.,0.);
        assert_eq!(p.status,StaticSupport); assert_eq!(p.source_piece_count,1);
        assert_eq!(p.components[0].lower_a,[0.,0.]);
    }

    // Independent primal on the original positive-slope toy. Write the
    // weighted current as x + A(x) + B(x): A starts at 0 and ends at 3,
    // B starts at 0 and ends at 12, both slopes in [0,3]. At each observed
    // node the SUM is fixed. For each successive interval of length d with
    // residual change h, the actual increment of A ranges over
    // [max(0,h-3d), min(3d,h)]; the remaining increment belongs to B.
    // Propagate that reachable A-interval in observation order. The optional
    // heterogeneous raw source knots further pin A at two nodes. This uses
    // no dual subset masks, affine hull, cubic root or prediction output.
    // All arithmetic fits exact signed integers: 1 tick is 2^-21 local volts
    // / model amps, and queried currents are multiples of 1/32 model amp.
    const D:i64=1<<21;
    fn primal(held_x:i64,tick_i:i64,extra_knots:bool)->bool {
        if !(D..=6*D).contains(&held_x) { return false; }
        let mut xy=[
            (D,D),(2*D,7*D/2),(3*D,75*D/8),(4*D,101*D/8),(6*D,21*D),
            (held_x,tick_i)
        ];
        xy.sort_unstable();
        let (mut alo,mut ahi)=(0,0);
        for pts in xy.windows(2) {
            let (old_x,old_y)=pts[0];
            let (x,y)=pts[1];
            let d=x-old_x;
            let h=y-old_y-d;
            let (l,u)=(0.max(h-3*d),h.min(3*d));
            if l>u { return false; } // also rejects unequal values at one x
            alo+=l; ahi+=u;
            let pin=if x==6*D {Some(3*D)}
                else if extra_knots && x==2*D {Some(D/2)}
                else if extra_knots && x==3*D {Some(21*D/8)}
                else {None};
            if let Some(p)=pin {
                if p<alo || p>ahi { return false; }
                alo=p; ahi=p;
            }
        }
        true
    }
    #[test]
    fn exact_integer_original_node_primal_agrees_with_preissued_cubic_scores() {
        let fixed_v=[D,2*D,5*D/2,3*D,7*D/2,4*D,9*D/2,5*D,11*D/2,6*D,
            8*D,16*D,32*D,64*D,128*D,200*D,54397*D/512];
        let mut checked=0;
        let mut hits=0;
        for extra in [false,true] {
            for (ru,ku) in [(0,0),(1,0),(1,1)] {
                let (r,k)=(ru as f64/8.,ku as f64/64.);
                let s=if extra {
                    [src(1.,&[1.,2.,6.],&[1.,2.5,9.],&[Some([1.,4.]);2],r,k),
                     src(2.,&[0.25,1.,3.,6.],&[8.,10.,12.75,16.],&[None,Some([1.,2.]),Some([1.,2.])],r,k),
                     src(3.,&[1.,2.5,4.5,6.],&[10.,13.,17.,20.],&[Some([2.,2.]);3],r,k)]
                } else { toy(r,k) };
                for v in fixed_v {
                    let q=issue(&s,[2.,3.,4.],[3.5,9.375,12.625],[1.,6.],v as f64/D as f64,r,k);
                    assert!(matches!(q.status,StaticSupport|NoStaticSolution),"extra={extra}, r={r}, k={k}, V ticks={v}: {:?} ({})",q.status,q.reason);
                    for n in (32_i64..=672).step_by(5) {
                        let i=n as f64/32.;
                        let x=v-8192*ru*n-ku*n*n*n;
                        let yes=primal(x,n*(D/32),extra);
                        assert_eq!(q.score_current([i;2]).unwrap(),if yes {Hit} else {Disjoint},
                                   "extra={extra}, r={r}, k={k}, preissued V ticks={v}, I={i}");
                        checked+=1; hits+=usize::from(yes);
                    }
                }
            }
        }
        assert_eq!(checked,13158);
        assert!(hits>100 && hits<checked/2);
    }
}
