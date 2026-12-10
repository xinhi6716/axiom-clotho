//! Exact two-prefix section of a box; no active-box-corner enumeration.
//!
//! Shift every variable to its lower bound, scale each nonzero width to one,
//! and add a bounded slack for each non-singleton raw prefix. The constraints
//! become A t = b, 0 <= t <= 1, with exactly TWO rows in A. For any multiplier
//! y, write h_j = c_j - a_j·y. Then
//!
//!   b·y + sum min(0,h_j) <= c·t <= b·y + sum max(0,h_j).
//!
//! For feasible bounded sections, linear-programming duality makes both
//! bounds sharp. They are piecewise linear on the arrangement of h_j=0.
//! At rank two every cell is pointed, so testing line intersections suffices;
//! rank one uses the breakpoints on a transverse line, rank zero the origin.
//! Fixed signs at a dual optimum pin box coordinates; zero-cost ties form a
//! planar sum of segments. Recover the remaining primal coordinates exactly
//! and verify their objective equals the dual. Arithmetic is rational.

use super::{n, within, Basis, ExactBand, Extremes, Vertex, R};
use std::cmp::Ordering::{Equal, Greater, Less};
use std::collections::BTreeSet;

type Point = [R; 2];
fn zero() -> Point { [n(0), n(0)] }
fn dot(a: &Point, b: &Point) -> R { a[0].mul(&b[0]).add(&a[1].mul(&b[1])) }
fn det(a: &Point, b: &Point) -> R { a[0].mul(&b[1]).sub(&a[1].mul(&b[0])) }
fn sub_scaled(a: &mut Point, d: &Point, t: &R) {
    for j in 0..2 { a[j] = a[j].sub(&d[j].mul(t)); }
}

// Find t_i in [0,1] with sum a_i t_i = target (or prove there is none).
// Removing one segment leaves a zonotope. Its edges are parallel to the
// remaining generators: each perpendicular gives an exact supporting strip.
// Coordinate strips also handle a point or line segment. Thus the admissible
// coefficients for this generator form a computable closed interval.
fn decompose(cols: &[&Point], mut target: Point) -> Option<Vec<R>> {
    let mut out = Vec::with_capacity(cols.len());
    for (i, &col) in cols.iter().enumerate() {
        let rest = &cols[i+1..];
        let normals = [[n(1),n(0)],[n(0),n(1)]].into_iter().chain(
            rest.iter().filter(|a| a[0].sign() != Equal || a[1].sign() != Equal)
                .map(|a| [n(0).sub(&a[1]), a[0].clone()]));
        let (mut low, mut high) = (n(0), n(1));
        for normal in normals {
            let (mut l,mut h) = (n(0),n(0));
            for a in rest {
                let w = dot(a,&normal);
                if w.sign()==Less { l=l.add(&w); } else { h=h.add(&w); }
            }
            let nominal = dot(&target,&normal);
            let weight = dot(col,&normal);
            if weight.sign()==Equal {
                if nominal<l || nominal>h { return None; }
            } else {
                let p = nominal.sub(&h).div(&weight);
                let q = nominal.sub(&l).div(&weight);
                if weight.sign()==Greater { low=low.max(p); high=high.min(q); }
                else { low=low.max(q); high=high.min(p); }
                if low>high { return None; }
            }
        }
        sub_scaled(&mut target,col,&low);
        out.push(low);
    }
    if target==zero() { Some(out) } else { None }
}

struct Column {
    a: Point,
    c: R,
    // Original coordinate and width; None for the two observation slacks.
    axis: Option<(usize,R)>,
}

fn multipliers(cols: &[Column]) -> BTreeSet<Point> {
    let mut out = BTreeSet::new();
    out.insert(zero());
    let mut rank_two = false;
    for (i,x) in cols.iter().enumerate() {
        for z in &cols[i+1..] {
            let d=det(&x.a,&z.a);
            if d.sign()==Equal { continue; }
            rank_two = true;
            out.insert([x.c.mul(&z.a[1]).sub(&x.a[1].mul(&z.c)).div(&d),
                x.a[0].mul(&z.c).sub(&x.c.mul(&z.a[0])).div(&d)]);
        }
    }
    if !rank_two {
        if let Some(axis) = (0..2).find(|&j| cols.iter().any(|u| u.a[j].sign()!=Equal)) {
            for col in cols.iter().filter(|u| u.a[axis].sign()!=Equal) {
                let mut y=zero(); y[axis]=col.c.div(&col.a[axis]); out.insert(y);
            }
        }
    }
    out
}

struct Dual { value: R, y: Point }

// Lower/upper are computed together; changing the sign of the objective
// changes the sign of the multiplier, so both use the same arrangement.
fn extremes(cols: &[Column], target: &Point, constant: &R) -> [Dual;2] {
    let mut best: Option<[Dual;2]> = None;
    for y in multipliers(cols) {
        let mut l=constant.add(&dot(target,&y)); let mut h=l.clone();
        for col in cols {
            let cost=col.c.sub(&dot(&col.a,&y));
            if cost.sign()==Less { l=l.add(&cost); } else { h=h.add(&cost); }
        }
        match &mut best {
            Some(p) => {
                if l>p[0].value { p[0]=Dual {value:l,y:y.clone()}; }
                if h<p[1].value { p[1]=Dual {value:h,y}; }
            }
            None => best=Some([Dual {value:l,y:y.clone()},Dual {value:h,y}]),
        }
    }
    best.expect("the multiplier set contains the origin")
}

fn primal(cols: &[Column], target: &Point, d: &Dual, upper: bool, lower: &[R]) -> Option<Vec<R>> {
    let mut rem=target.clone(); let mut x=lower.to_vec(); let mut ties=Vec::new();
    for (j,col) in cols.iter().enumerate() {
        let s=col.c.cmp(&dot(&col.a,&d.y));
        if s==Equal { ties.push(j); }
        else if (s==Greater)==upper {
            sub_scaled(&mut rem,&col.a,&n(1));
            if let Some((i,w))=&col.axis { x[*i]=x[*i].add(w); }
        }
    }
    let zero_cols:Vec<_>=ties.iter().map(|&j| &cols[j].a).collect();
    for (j,t) in ties.into_iter().zip(decompose(&zero_cols,rem)?) {
        if let Some((i,w))=&cols[j].axis { x[*i]=x[*i].add(&w.mul(&t)); }
    }
    Some(x)
}

pub(super) fn optimize(basis: &Basis, known: &[ExactBand;2]) -> Result<Option<Extremes>,String> {
    let lower:Vec<_>=basis.bounds.iter().map(|s|s[0].clone()).collect();
    let held=&basis.rows[basis.held];
    let pre:Vec<_>=basis.rows.iter().enumerate().filter(|(j,_)|*j!=basis.held).map(|(_,r)|r).collect();
    let target=std::array::from_fn(|j| known[j][0].sub(&pre[j].at(&lower)));
    let mut cols=Vec::new();
    for (i,b) in basis.bounds.iter().enumerate() {
        let w=b[1].sub(&b[0]); if w.sign()==Equal { continue; }
        cols.push(Column {a:std::array::from_fn(|j|pre[j].coeff[i].mul(&w)),
            c:held.coeff[i].mul(&w),axis:Some((i,w))});
    }
    for (j,s) in known.iter().enumerate() {
        let w=s[0].sub(&s[1]); if w.sign()==Equal { continue; }
        let mut a=zero(); a[j]=w;
        cols.push(Column {a,c:n(0),axis:None});
    }
    let [lo,hi]=extremes(&cols,&target,&held.at(&lower));
    let endpoints=if lo.value<=hi.value {
        primal(&cols,&target,&lo,false,&lower).zip(primal(&cols,&target,&hi,true,&lower))
    } else { None };
    let Some((x,y))=endpoints else {
        // Distinguish true empty from an internal dual/recovery mismatch.
        let all:Vec<_>=cols.iter().map(|v| &v.a).collect();
        if decompose(&all,target).is_some() { return Err("feasible mesh section lacks a common primal/dual certificate".into()); }
        return Ok(None);
    };
    for (v,p) in [(&lo.value,&x),(&hi.value,&y)] {
        if held.at(p)!=*v || p.iter().zip(&basis.bounds).any(|(z,s)|!within(z,s))
            || (0..2).any(|j|!within(&pre[j].at(p),&known[j])) {
            return Err("mesh extremum failed exact raw-coordinate replay".into());
        }
    }
    Ok(Some([Vertex {v:lo.value,x},Vertex {v:hi.value,x:y}]))
}
