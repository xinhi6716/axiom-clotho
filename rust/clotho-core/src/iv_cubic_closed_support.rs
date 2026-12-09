//! Exact closed subsets of a rational current window cut out by weak cubic
//! inequalities. Each nonzero polynomial has a constant sign on every open
//! cell between consecutive distinct roots. Sweep those cells without ever
//! sampling a float (there need not be one between two distinct roots).
//!
//! At a shared root, *all* incident inequalities become zero simultaneously.
//! An even root keeps both one-sided signs but can admit an isolated point.
//! Endpoints and unions are compared as rationals or algebraic numbers; their
//! directed binary64 brackets are only for display.

use crate::iv_forest_rational::Rat;
use crate::iv_terminal_cubic::{closed_roots, Root, Roots};
use std::cmp::Ordering::{self, Equal, Greater, Less};

#[derive(Clone, Debug)]
pub(crate) enum Endpoint {
    Rational(Rat),
    Algebraic(Root),
}

impl Endpoint {
    pub(crate) fn compare(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::Rational(a), Self::Rational(b)) => a.cmp(b),
            (Self::Rational(a), Self::Algebraic(b)) => b.cmp_rat(a).reverse(),
            (Self::Algebraic(a), Self::Rational(b)) => a.cmp_rat(b),
            (Self::Algebraic(a), Self::Algebraic(b)) => a.cmp_root(b),
        }
    }

    pub(crate) fn cmp_rat(&self, x: &Rat) -> Ordering {
        match self {
            Self::Rational(a) => a.cmp(x),
            Self::Algebraic(a) => a.cmp_rat(x),
        }
    }

    pub(crate) fn bracket(&self) -> [Option<f64>; 2] {
        match self {
            Self::Rational(a) => a.bracket(),
            Self::Algebraic(a) => a.bracket(),
        }
    }
}

/// A nonempty, closed connected component. A repeated endpoint is a point.
#[derive(Clone, Debug)]
pub(crate) struct Component {
    pub(crate) lower: Endpoint,
    pub(crate) upper: Endpoint,
}

impl Component {
    pub(crate) fn is_point(&self) -> bool {
        self.lower.compare(&self.upper) == Equal
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Support {
    parts: Vec<Component>,
}

impl Support {
    pub(crate) fn empty() -> Self {
        Self::default()
    }

    pub(crate) fn components(&self) -> &[Component] {
        &self.parts
    }

    // Caller supplies nonempty closed intervals in order of their left ends.
    fn append(&mut self, lower: Endpoint, upper: Endpoint) {
        if let Some(tail) = self.parts.last_mut() {
            if lower.compare(&tail.upper) != Greater {
                if upper.compare(&tail.upper) == Greater {
                    tail.upper = upper;
                }
                return;
            }
        }
        self.parts.push(Component { lower, upper });
    }

    pub(crate) fn union_all(parts: Vec<Self>) -> Self {
        let mut flat: Vec<_> = parts.into_iter().flat_map(|s| s.parts).collect();
        flat.sort_by(|a, b| a.lower.compare(&b.lower));
        let mut out = Self::empty();
        for c in flat {
            out.append(c.lower, c.upper);
        }
        out
    }

    /// Intersection with a *closed* observation, not its distance to the hull.
    pub(crate) fn intersects(&self, band: &[Rat; 2]) -> Result<bool, &'static str> {
        if band[0] > band[1] {
            return Err("reversed closed observation window");
        }
        let i = self.parts.partition_point(|c| c.upper.cmp_rat(&band[0]) == Less);
        Ok(self.parts.get(i).is_some_and(|c| c.lower.cmp_rat(&band[1]) != Greater))
    }
}

fn eval(p: &[Rat; 4], x: &Rat) -> Rat {
    p[3].mul(x).add(&p[2]).mul(x).add(&p[1]).mul(x).add(&p[0])
}

// First nonzero Taylor coefficient gives the sign at x+ε for sufficiently
// small positive ε. Identically zero has sign Equal, and never excludes.
fn right_sign(p: &[Rat; 4], x: &Rat, at_x: Ordering) -> Ordering {
    if at_x != Equal {
        return at_x;
    }
    let three_c = p[3].mul(&Rat::from_i64(3));
    let first = three_c.mul(x).add(&p[2].mul(&Rat::from_i64(2)))
        .mul(x).add(&p[1]).sign();
    if first != Equal {
        return first;
    }
    let second_over_two = three_c.mul(x).add(&p[2]).sign();
    if second_over_two != Equal { second_over_two } else { p[3].sign() }
}

struct Event {
    root: Root,
    constraint: usize,
}

/// Solve p(I) >= 0 for every supplied polynomial on a closed rational
/// window. Each row contains [constant, linear, quadratic, cubic].
/// No inequalities means the whole window; a certified empty intersection
/// is a successful empty support, not an indeterminate computation.
pub(crate) fn solve_closed(polys: &[[Rat; 4]], window: &[Rat; 2])
    -> Result<Support, &'static str>
{
    let [lo, hi] = window;
    if lo > hi {
        return Err("reversed closed cubic support window");
    }
    let left = Endpoint::Rational(lo.clone());
    let right = Endpoint::Rational(hi.clone());
    let mut out = Support::empty();
    if lo == hi {
        if polys.iter().all(|p| eval(p, lo).sign() != Less) {
            out.append(left, right);
        }
        return Ok(out);
    }

    let mut events = Vec::new();
    let mut negative = vec![false; polys.len()];
    let (mut left_ok, mut right_ok) = (true, true);
    for (j, p) in polys.iter().enumerate() {
        let at_left = eval(p, lo).sign();
        let at_right = eval(p, hi).sign();
        left_ok &= at_left != Less;
        right_ok &= at_right != Less;
        negative[j] = right_sign(p, lo, at_left) == Less;
        let roots = match closed_roots(p.clone(), lo, hi)? {
            Roots::All => continue,
            Roots::Finite(roots) => roots,
        };
        if roots.is_empty() && negative[j] {
            // No zero on the *closed* window; this constraint fails everywhere.
            return Ok(out);
        }
        events.extend(roots.into_iter().filter(|r| {
            r.cmp_rat(lo) == Greater && r.cmp_rat(hi) == Less
        }).map(|root| Event { root, constraint: j }));
    }
    if left_ok {
        out.append(left.clone(), left.clone());
    }
    events.sort_by(|a, b| a.root.cmp_root(&b.root));
    let mut n_negative = negative.iter().filter(|&&v| v).count();
    let mut before = left;
    let mut i = 0;
    while i < events.len() {
        let mut end = i + 1;
        while end < events.len() && events[i].root.cmp_root(&events[end].root) == Equal {
            end += 1;
        }
        let here = Endpoint::Algebraic(events[i].root.clone());
        if n_negative == 0 {
            // By continuity both ends of this feasible open interval belong.
            out.append(before, here.clone());
        } else if events[i..end].iter().filter(|e| negative[e.constraint]).count() == n_negative {
            // Every constraint failing just to the left vanishes at this root.
            out.append(here.clone(), here.clone());
        }
        for e in &events[i..end] {
            if e.root.multiplicity() % 2 == 1 {
                if negative[e.constraint] { n_negative -= 1; } else { n_negative += 1; }
                negative[e.constraint] = !negative[e.constraint];
            }
        }
        before = here;
        i = end;
    }
    if n_negative == 0 {
        out.append(before, right);
    } else if right_ok {
        out.append(right.clone(), right);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn n(x: i64) -> Rat { Rat::from_i64(x) }
    fn q(a: i64, b: i64) -> Rat { n(a).div(&n(b)) }
    fn coeff(c: [i64; 4]) -> [Rat; 4] { c.map(n) }
    fn win(a: i64, b: i64) -> [Rat; 2] { [n(a), n(b)] }
    fn minus(p: &[Rat; 4]) -> [Rat; 4] { std::array::from_fn(|i| n(0).sub(&p[i])) }
    fn assert_bounds(s: &Support, want: &[[Rat; 2]]) {
        assert_eq!(s.components().len(), want.len(), "component count");
        for (c, [lo, hi]) in s.components().iter().zip(want) {
            assert_eq!(c.lower.cmp_rat(lo), Equal);
            assert_eq!(c.upper.cmp_rat(hi), Equal);
            assert_eq!(c.is_point(), lo == hi);
        }
    }

    #[test]
    fn constants_clipping_and_singleton_window_use_closed_semantics() {
        assert!(solve_closed(&[], &win(1, -1)).is_err());
        assert_bounds(&solve_closed(&[], &win(-3, 2)).unwrap(), &[win(-3, 2)]);
        assert_bounds(&solve_closed(&[coeff([0,0,0,0]), coeff([1,0,0,0])], &win(3,3)).unwrap(),
            &[win(3,3)]);
        assert_bounds(&solve_closed(&[coeff([-1,0,0,0])], &win(-2,2)).unwrap(), &[]);
        let p = coeff([0,-1,0,0]);
        assert_bounds(&solve_closed(&[p.clone()], &win(0,2)).unwrap(), &[win(0,0)]);
        assert_bounds(&solve_closed(&[p.clone()], &win(1,1)).unwrap(), &[]);
        assert_bounds(&solve_closed(&[p], &win(0,0)).unwrap(), &[win(0,0)]);
        assert!(Support::empty().intersects(&win(2,1)).is_err());
    }

    #[test]
    fn even_and_triple_roots_at_either_clipped_boundary() {
        // -(I-1)^2 <= 0 and vanishes only at I=1.
        let neg_square = coeff([-1,2,-1,0]);
        for w in [win(-3,4), win(1,2), win(0,1)] {
            assert_bounds(&solve_closed(&[neg_square.clone()], &w).unwrap(), &[win(1,1)]);
        }
        let cube = coeff([-1,3,-3,1]);
        let p = solve_closed(&[cube.clone(), coeff([2,-1,0,0])], &win(-2,3)).unwrap();
        assert_bounds(&p, &[win(1,2)]);
        assert!(p.intersects(&win(2,4)).unwrap());
        assert!(!p.intersects(&[q(17,8), n(4)]).unwrap());
        assert_bounds(&solve_closed(&[minus(&cube)],&win(1,3)).unwrap(), &[win(1,1)]);
        assert_bounds(&solve_closed(&[cube],&win(-1,1)).unwrap(), &[win(1,1)]);
        // Negative on the interior; both closed boundary points still remain.
        assert_bounds(&solve_closed(&[coeff([-1,0,1,0])],&win(-1,1)).unwrap(),
            &[win(-1,-1),win(1,1)]);
    }

    #[test]
    fn all_polynomials_must_vanish_together_at_a_shared_irrational_contact() {
        let square_minus_two = coeff([-2,0,1,0]);
        // (I²-2)(I-2) and -(I²-2)(I-3) have opposite signs on [1, 7/4]
        // except at their common irrational root. No rational singleton there.
        let p = coeff([4,-2,-2,1]);
        let q1 = coeff([-6,2,3,-1]);
        let s = solve_closed(&[p.clone(), q1.clone()], &[n(1),q(7,4)]).unwrap();
        assert_eq!(s.components().len(), 1);
        assert!(s.components()[0].is_point());
        assert!(s.intersects(&[q(7,5),q(3,2)]).unwrap());
        assert!(!s.intersects(&[q(3,2),q(3,2)]).unwrap());
        let exact = solve_closed(&[square_minus_two.clone(),minus(&square_minus_two)],&win(1,2)).unwrap();
        assert_eq!(s.components()[0].lower.compare(&exact.components()[0].lower), Equal);
        let disjoint = solve_closed(&[p,q1,coeff([-3,2,0,0])], &[n(1),q(7,4)]).unwrap();
        assert!(disjoint.components().is_empty());
    }

    #[test]
    fn same_float_display_is_neither_an_equality_nor_a_gap_witness() {
        // p(1/3)=-2^-125, just below a tangent of the unshifted polynomial.
        // Both positive crossing roots fall between the same consecutive f64s.
        let mut p = coeff([2,-9,0,27]);
        p[0] = p[0].sub(&Rat::from_f64(2.0f64.powi(-125)));
        let dom = [n(0),q(1,2)];
        let isolated = solve_closed(&[p.clone(),minus(&p)], &dom).unwrap();
        let c = isolated.components();
        assert_eq!(c.len(), 2);
        assert!(c.iter().all(Component::is_point));
        assert_eq!(c[0].upper.compare(&c[1].lower), Less);
        assert_eq!(c[0].upper.bracket(), c[1].lower.bracket());
        let [Some(low),Some(high)] = c[0].lower.bracket() else { panic!("finite roots") };
        assert_eq!(low.to_bits()+1, high.to_bits());
        let third = q(1,3);
        assert!(!isolated.intersects(&[third.clone(),third.clone()]).unwrap());
        let outside = solve_closed(&[p.clone()], &dom).unwrap();
        let inside = solve_closed(&[minus(&p)], &dom).unwrap();
        assert!(!outside.intersects(&[third.clone(),third.clone()]).unwrap());
        assert!(inside.intersects(&[third.clone(),third]).unwrap());
        assert_bounds(&Support::union_all(vec![outside, inside]), &[dom]);
    }

    #[test]
    fn union_normalizes_unsorted_touching_atoms_without_covering_disjoint_knot_gaps() {
        let left = solve_closed(&[], &win(-2,0)).unwrap();
        let right = solve_closed(&[], &win(0,2)).unwrap();
        let point = solve_closed(&[], &win(3,3)).unwrap();
        let s = Support::union_all(vec![point.clone(), right, Support::empty(), left, point]);
        assert_bounds(&s, &[win(-2,2),win(3,3)]);
        assert!(!s.intersects(&[q(9,4),q(11,4)]).unwrap());
        assert!(s.intersects(&[q(9,4),n(3)]).unwrap());
    }

    #[test]
    fn two_and_three_inequality_sweeps_match_a_factored_rational_sign_oracle() {
        // The independent classification uses only preselected rational
        // factors and their exact midpoints. It does not call the cubic
        // kernel to find events and does not use its derivative parity.
        struct Fact { roots: Vec<i64>, sign: i64 }
        impl Fact {
            fn p(&self) -> [Rat;4] {
                let mut a = [self.sign, 0, 0, 0];
                for (k, r) in self.roots.iter().enumerate() {
                    for j in (0..=k+1).rev() {
                        a[j] = (if j > 0 { a[j-1] } else { 0 }) - r*a[j];
                    }
                }
                coeff(a)
            }
            fn allows(&self, x: &Rat) -> bool {
                self.roots.iter().fold(n(self.sign), |v,&r| v.mul(&x.sub(&n(r)))).sign() != Less
            }
        }
        let patterns: [&[i64]; 10] = [
            &[], &[0], &[-2,1], &[1,1], &[-2,0,2], &[-2,-2,1],
            &[-1,1,1], &[0,0,0], &[-3,0,1], &[0,2,3],
        ];
        let f:Vec<_> = patterns.iter().flat_map(|&r| [-1,1].map(|sign| Fact{roots:r.to_vec(),sign})).collect();
        let mut checked = 0;
        for (i, a) in f.iter().enumerate() {
            for (j, b) in f.iter().enumerate() {
                let mut constraints = vec![a,b];
                if (i+j)%3 == 0 {constraints.push(&f[(i*7+j*3)%f.len()]);}
                let s = solve_closed(&constraints.iter().map(|t|t.p()).collect::<Vec<_>>(),&win(-2,2)).unwrap();
                let mut knots = vec![-2,2];
                knots.extend(constraints.iter().flat_map(|h| h.roots.iter().copied()).filter(|&r| (-2..=2).contains(&r)));
                knots.sort_unstable();knots.dedup();
                let valid = |x:&Rat| constraints.iter().all(|h|h.allows(x));
                let mut expected:Vec<[Rat;2]> = Vec::new();
                for (k,&v) in knots.iter().enumerate() {
                    if !valid(&n(v)) {continue;}
                    if k>0 && valid(&q(knots[k-1]+v,2)) {
                        expected.last_mut().unwrap()[1] = n(v);
                    } else { expected.push(win(v,v)); }
                }
                assert_bounds(&s, &expected);
                checked += 1;
            }
        }
        assert_eq!(checked,400);
    }
}
