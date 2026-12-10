//! Project two raw bands with one common fraction, without a k or p grid.
//! Q or one real quadratic field suffices for every component endpoint.
//! Endpoints in unrelated fields are compared exactly, never added.
use super::{n, product, rational_piece, roots, within, zero, Aff, AlgebraicValue, Piece, Rat, Span};

type Poly = [Rat; 3]; // ascending powers of k

fn sub(a: &Poly, b: &Poly) -> Poly {
    std::array::from_fn(|i| a[i].sub(&b[i]))
}
fn linear(a: &Aff) -> Poly {
    [a.a.clone(), a.b.clone(), n(0)]
}
fn scale(a: &Aff, q: &Rat) -> Aff {
    Aff { a: a.a.mul(q), b: a.b.mul(q) }
}
fn cut(domain: &[Piece], l: Option<&AlgebraicValue>, h: Option<&AlgebraicValue>) -> Vec<Piece> {
    domain.iter().filter_map(|[a,b]| {
        let lo = l.map_or(a, |x| a.max(x));
        let hi = h.map_or(b, |x| b.min(x));
        (lo <= hi).then(|| [lo.clone(), hi.clone()])
    }).collect()
}

// Intersect with P(k)>=0, retaining a double root even when surrounded by
// negative values. Constant, linear, rational-root and no-real-root cases
// never require an approximate sample in an event cell.
fn clip_ge(domain: Vec<Piece>, p: Poly) -> Vec<Piece> {
    if domain.is_empty() { return domain; }
    let [c,b,a] = &p;
    if zero(a) && zero(b) { return if c >= &n(0) { domain } else { vec![] }; }
    let ends = roots(&p).expect("nonconstant polynomial");
    if zero(a) {
        return if b > &n(0) { cut(&domain,Some(&ends[0]),None) }
               else { cut(&domain,None,Some(&ends[0])) };
    }
    match &ends[..] {
        [] => if a > &n(0) { domain } else { vec![] },
        [x] => if a > &n(0) { domain } else { cut(&domain,Some(x),Some(x)) },
        [x,y] if a < &n(0) => cut(&domain,Some(x),Some(y)),
        [x,y] => {
            let mut out = cut(&domain,None,Some(x));
            out.extend(cut(&domain,Some(y),None)); out
        }
        _ => unreachable!("degree at most two"),
    }
}

fn union(mut all: Vec<Piece>) -> Vec<Piece> {
    all.sort_by(|a,b| a[0].cmp(&b[0]));
    let mut out: Vec<Piece> = Vec::new();
    for part in all {
        if let Some(prev) = out.last_mut() {
            if part[0] <= prev[1] {
                if part[1] > prev[1] { prev[1] = part[1].clone(); }
                continue;
            }
        }
        out.push(part);
    }
    out
}

// On a direction-sign sector the raw observation is equivalent to
// L(k) <= p*G(k) <= U(k), with G>=0. For G=0 the two box/row tests
// below reduce to L<=0<=U: the row is either impossible or silent.
struct Slab { l: Aff, g: Aff, u: Aff }
impl Slab {
    fn new(law: &[Aff;2], y: &Span, reverse: bool) -> Self {
        let resid = |v: &Rat| Aff { a: v.sub(&law[0].a), b: n(0).sub(&law[0].b) };
        let l = resid(&y[0]); let u = resid(&y[1]); let g = law[1].sub(&law[0]);
        if reverse { Self { l: u.neg(), u: l.neg(), g: g.neg() } } else { Self { l, g, u } }
    }
    fn restrict(&self, d: Vec<Piece>, p: &Span) -> Vec<Piece> {
        let d = clip_ge(d, linear(&self.g));
        let d = clip_ge(d, linear(&scale(&self.g,&p[1]).sub(&self.l)));
        clip_ge(d, linear(&self.u.sub(&scale(&self.g,&p[0]))))
    }
}

/// Necessary and sufficient: every lower p constraint lies below every
/// upper p constraint. The two within-row orders follow from ordered raw
/// bands. Box/row comparisons are affine; the two cross-row comparisons
/// U_i*G_j-L_j*G_i>=0 are quadratic. Keeping G=0 in both sign sectors is
/// harmless since the box/row tests explicitly check its residual.
pub(super) fn support(
    prior: &[Span], laws: [&[Aff;2];2], ys: &[Span;2], p: &Span,
) -> Vec<Piece> {
    let prior: Vec<_> = prior.iter().map(rational_piece).collect();
    let mut out = vec![];
    for ra in [false,true] {
        let a = Slab::new(laws[0],&ys[0],ra);
        let first = a.restrict(prior.clone(),p);
        if first.is_empty() { continue; }
        for rb in [false,true] {
            let b = Slab::new(laws[1],&ys[1],rb);
            let d = b.restrict(first.clone(),p);
            let d = clip_ge(d, sub(&product(&a.u,&b.g),&product(&b.l,&a.g)));
            out.extend(clip_ge(d, sub(&product(&b.u,&a.g),&product(&a.l,&b.g))));
        }
    }
    union(out)
}

pub(super) fn fraction_at(
    laws: [&[Aff;2];2], ys: &[Span;2], p: &Span, k: &AlgebraicValue,
) -> Option<Piece> {
    let mut common = rational_piece(p);
    let zero = AlgebraicValue::embedding(n(0));
    for (law,y) in laws.into_iter().zip(ys) {
        let a = AlgebraicValue::from_line(&law[0],k);
        let g = AlgebraicValue::from_line(&law[1].sub(&law[0]),k);
        let raw = rational_piece(y);
        if g == zero {
            if !within(&a,&raw) { return None; }
        } else {
            let mut range = raw.map(|v| v.sub(&a).div(&g));
            if range[0] > range[1] { range.swap(0,1); }
            if range[0] > common[0] { common[0] = range[0].clone(); }
            if range[1] < common[1] { common[1] = range[1].clone(); }
            if common[0] > common[1] { return None; }
        }
    }
    Some(common)
}

/// Only needed on explicit request for an interior witness, not for scoring.
/// Exact rational bisection (density of Q) works even between unrelated
/// algebraic numbers with overlapping/identical binary64 display brackets.
pub(super) fn representative(s: &Piece, bounding: &Span) -> AlgebraicValue {
    if s[0] == s[1] { return s[0].clone(); }
    let mut lo = s[0].x.as_rational().unwrap_or(&bounding[0]).clone();
    let mut hi = s[1].x.as_rational().unwrap_or(&bounding[1]).clone();
    loop {
        let m = lo.add(&hi).div(&n(2));
        let k = AlgebraicValue::embedding(m.clone());
        if k <= s[0] { lo = m; } else if k >= s[1] { hi = m; } else { return k; }
    }
}
