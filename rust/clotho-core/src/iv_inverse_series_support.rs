//! Exact support for one common nonnegative series resistance R, in ohms.
//!
//! A registered row supplies closed independent boxes for C = J·ΔA_eff (A)
//! and ΔV (V). A row is compatible iff some C and ΔV in its boxes obey
//! R·C = ΔV. The same R must work in all rows. These projected boxes can
//! discard shared density, geometry or measurement-error dependencies:
//! nonempty support is not proof of a common physical fit or mechanism.

use crate::iv_shared_scale_ratio::ScaleRatio;
use std::cmp::Ordering;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SeriesConstraint {
    /// Signed finite [minimum, maximum] of C = J·ΔA_eff, in amperes.
    pub coefficient: [f64; 2],
    /// Signed finite [minimum, maximum] of the matched voltage contrast, V.
    pub voltage_v: [f64; 2],
}

/// A nonnegative exact real endpoint in ohms, represented WITHOUT rounding
/// its quotient. Outputs have finite operands, a positive denominator, and
/// represent zero as (0,1). Equivalent ratios compare equal, e.g. 1/3 = 2/6.
#[derive(Clone, Copy, Debug)]
pub struct SeriesBound {
    pub numerator: f64,
    pub denominator: f64,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Bound {
    Zero,
    Positive(ScaleRatio),
}

impl Bound {
    fn new(n: f64, d: f64) -> Option<Self> {
        if n == 0. && d.is_finite() && d > 0. {
            Some(Self::Zero)
        } else {
            ScaleRatio::new(n, d).ok().map(Self::Positive)
        }
    }

    fn endpoint(self) -> SeriesBound {
        let (numerator, denominator) = match self {
            Self::Zero => (0., 1.),
            Self::Positive(r) => (r.numerator(), r.denominator()),
        };
        SeriesBound { numerator, denominator }
    }
}

impl PartialOrd for SeriesBound {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        // Fields are public for serialization. Malformed manually constructed
        // endpoints are incomparable; they are never returned by this module.
        Some(Bound::new(self.numerator, self.denominator)?
            .cmp(&Bound::new(other.numerator, other.denominator)?))
    }
}

impl PartialEq for SeriesBound {
    fn eq(&self, other: &Self) -> bool {
        self.partial_cmp(other) == Some(Ordering::Equal)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum SeriesSupport {
    /// Both bounds are attained in the supplied independent-box model.
    Feasible { lower: SeriesBound, upper: SeriesBound },
    /// A sorted minimum-cardinality list of zero-based input row indices.
    /// The same supplied resistance prior is part of every witness.
    Contradiction { rows: Vec<usize> },
}

fn ordered(x: [f64; 2]) -> bool {
    x[0].is_finite() && x[1].is_finite() && x[0] <= x[1]
}

// Intersect [lo,hi] with k*R <= v, knowing R >= 0. Never multiply or divide
// binary64 values, including when one of the two quantities is subnormal.
fn tighten(range: &mut [Bound; 2], k: f64, v: f64) -> bool {
    if k == 0. {
        return v >= 0.;
    }
    if k > 0. {
        if v < 0. {
            return false;
        }
        let cap = Bound::new(v, k).expect("validated nonnegative ratio");
        range[1] = range[1].min(cap);
    } else if v < 0. {
        let floor = Bound::new(-v, -k).expect("validated positive ratio");
        range[0] = range[0].max(floor);
    }
    range[0] <= range[1]
}

/// Intersect all registered constraints with a finite closed nonnegative
/// resistance prior. Empty input returns that prior. Invalid inputs are
/// errors, not physical contradictions. Equality at a shared cutoff counts.
///
/// For R≥0 a row permits R precisely if c_lo R ≤ v_hi AND c_hi R ≥ v_lo.
/// Thus its projected support is one closed interval (possibly empty).
/// An infeasible row is a one-row witness. Otherwise a strict gap between
/// the greatest lower bound and the least upper bound needs exactly their
/// two owner rows. No midpoint, interpolated grid or epsilon is used.
///
/// Ties: return the earliest infeasible row, or the earliest owner of each
/// strictest end in input order. O(rows) time, O(1) auxiliary space.
pub fn intersect_series_support(
    rows: &[SeriesConstraint],
    rs_ohm: [f64; 2],
) -> Result<SeriesSupport, String> {
    if !ordered(rs_ohm) || rs_ohm[0] < 0. {
        return Err("Expected a finite ordered nonnegative resistance prior (ohms)".into());
    }
    for (i, row) in rows.iter().enumerate() {
        if !ordered(row.coefficient) || !ordered(row.voltage_v) {
            return Err(format!("Row {i}: expected finite ordered coefficient and voltage intervals"));
        }
    }

    let prior = rs_ohm.map(|r| Bound::new(r, 1.).expect("validated resistance prior"));
    let mut common = prior;
    let mut owner = [None; 2];
    for (i, row) in rows.iter().enumerate() {
        let [c0, c1] = row.coefficient;
        let [v0, v1] = row.voltage_v;
        let mut local = prior;
        if !tighten(&mut local, c0, v1) || !tighten(&mut local, -c1, -v0) {
            return Ok(SeriesSupport::Contradiction { rows: vec![i] });
        }
        if local[0] > common[0] {
            common[0] = local[0];
            owner[0] = Some(i);
        }
        if local[1] < common[1] {
            common[1] = local[1];
            owner[1] = Some(i);
        }
        // A later singleton supersedes any two-row obstruction seen so far.
    }
    if common[0] > common[1] {
        // Neither end can still be a prior bound: every row met the prior.
        let i = owner[0].expect("empty common support must have a lower owner");
        let j = owner[1].expect("empty common support must have an upper owner");
        debug_assert_ne!(i, j);
        return Ok(SeriesSupport::Contradiction { rows: vec![i.min(j), i.max(j)] });
    }
    Ok(SeriesSupport::Feasible { lower: common[0].endpoint(), upper: common[1].endpoint() })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(c0: f64, c1: f64, v0: f64, v1: f64) -> SeriesConstraint {
        SeriesConstraint { coefficient: [c0, c1], voltage_v: [v0, v1] }
    }
    fn b(numerator: f64, denominator: f64) -> SeriesBound {
        SeriesBound { numerator, denominator }
    }
    fn closed(lower: SeriesBound, upper: SeriesBound) -> SeriesSupport {
        SeriesSupport::Feasible { lower, upper }
    }
    fn no(rows: &[usize]) -> SeriesSupport {
        SeriesSupport::Contradiction { rows: rows.to_vec() }
    }
    fn solve(rows: &[SeriesConstraint], prior: [f64; 2]) -> SeriesSupport {
        intersect_series_support(rows, prior).unwrap()
    }

    #[test]
    fn empty_uninformative_and_zero_resistance() {
        assert_eq!(solve(&[], [-0., 3.]), closed(b(0., 1.), b(3., 1.)));
        let free = [row(-0., 0., -5., 2.), row(-5., 4., 0., 0.)];
        assert_eq!(solve(&free, [0., 5.]), closed(b(0., 1.), b(5., 1.)));
        assert_eq!(solve(&[row(2., 4., 0., 0.)], [0., 5.]), closed(b(0., 1.), b(0., 1.)));
        assert_eq!(solve(&[row(-4., -2., 0., 1.)], [0., 0.]), closed(b(0., 1.), b(0., 1.)));
        for z in [row(0., 0., -4., -1.), row(0., 0., 1., 3.), row(2., 3., -5., -1.)] {
            assert_eq!(solve(&[z], [0., 5.]), no(&[0]));
        }
    }

    #[test]
    fn signed_straddling_coefficients_and_closed_quotient_boundaries() {
        // [-5R,2R] must reach -3 V, so R >= 3/5, not 3 divided by 2.
        let neg = row(-5., 2., -4., -3.);
        let pos = row(-5., 2., 1., 4.);
        let cap = row(-10., -10., -6., -1.);
        assert_eq!(solve(&[neg], [0., 2.]), closed(b(3., 5.), b(2., 1.)));
        assert_eq!(solve(&[pos], [0., 2.]), closed(b(1., 2.), b(2., 1.)));
        assert_eq!(solve(&[cap], [0., 2.]), closed(b(1., 10.), b(3., 5.)));
        assert_eq!(solve(&[neg, pos, cap], [0., 2.]), closed(b(3., 5.), b(6., 10.)));
    }

    #[test]
    fn min_cardinality_witness_and_deterministic_owners() {
        let a = row(1., 1., 0., 2.);
        let b = row(1., 1., 3., 8.);
        let stricter = row(2., 2., 0., 2.);
        let bad = row(1., 1., 20., 21.);
        let prior = [0., 10.];
        assert_eq!(solve(&[a, b, b, stricter, stricter], prior), no(&[1, 3]));
        assert_eq!(solve(&[a, b, bad, row(0., 0., 1., 2.)], prior), no(&[2]));
        for r in [a, b, stricter] {
            assert!(matches!(solve(&[r], prior), SeriesSupport::Feasible{..}));
        }
    }

    #[test]
    fn near_equal_and_nonrepresentable_quotients_do_not_round_away() {
        let a = (1_u64 << 52) as f64;
        let less = row(a + 1., a + 1., a + 2., a + 2.);
        let greater = row(a, a, a + 1., a + 1.);
        assert_eq!((a + 1.) / a, (a + 2.) / (a + 1.));
        assert_eq!(solve(&[less, greater], [0., 2.]), no(&[0, 1]));
        let tiny = f64::from_bits(1);
        let point = row(f64::MAX, f64::MAX, tiny, tiny);
        assert_eq!(solve(&[point], [0., tiny]), closed(b(tiny, f64::MAX), b(tiny, f64::MAX)));
        assert_eq!(solve(&[point], [0., 0.]), no(&[0]));
        assert_eq!(solve(&[row(tiny, tiny, f64::MAX, f64::MAX)], [0., f64::MAX]), no(&[0]));
    }

    #[test]
    fn malformed_prior_or_later_row_is_not_a_certificate() {
        let bad = row(0., 0., 1., 1.);
        for p in [[-1., 1.], [2., 1.], [0., f64::INFINITY], [f64::NAN, 0.]] {
            assert!(intersect_series_support(&[bad], p).is_err());
        }
        for r in [row(2., 1., 0., 1.), row(0., f64::INFINITY, 0., 1.),
                  row(0., 1., f64::NAN, 1.), row(0., 1., 2., 1.)] {
            assert!(intersect_series_support(&[bad, r], [0., 1.]).unwrap_err().contains("Row 1"));
        }
        assert_eq!(b(-1., 1.).partial_cmp(&b(1., 1.)), None);
        assert_eq!(b(0., 0.).partial_cmp(&b(0., 1.)), None);
    }

    // Independent exact integer boundary oracle: try all nonnegative corner
    // contacts and prior endpoints, and test closed projected voltage overlap
    // by integer multiplication. No quotient, dyadic code or tightening.
    #[test]
    fn exhaustive_signed_integer_boxes_replay_exact_extrema_and_minimality() {
        type Row = [i32; 4];
        let boxes: Vec<_> = (-2..=2).flat_map(|a| (a..=2).map(move |b| (a, b))).collect();
        let rows: Vec<Row> = boxes.iter().flat_map(|&(l,h)| boxes.iter().map(move |&(a,b)| [l,h,a,b])).collect();
        let pass = |r: Row, n: i32, d: i32| r[0]*n <= r[3]*d && r[2]*d <= r[1]*n;
        let expected = |one: Row, two: Row| {
            let mut xs = vec![(0,1), (3,1)];
            for [c0,c1,v0,v1] in [one, two] {
                for c in [c0,c1] {
                    for v in [v0,v1] {
                        if c != 0 {
                            let n = v*c.signum();
                            let d = c.abs();
                            if n >= 0 && n <= 3*d { xs.push((n,d)); }
                        }
                    }
                }
            }
            xs.retain(|&(n,d)| pass(one, n, d) && pass(two, n, d));
            xs.sort_by(|&(a,b),&(c,d)| (a*d).cmp(&(c*b)));
            xs.first().zip(xs.last()).map(|(&(n,d), &(m,e))| closed(b(n as f64,d as f64),b(m as f64,e as f64)))
        };
        let singles: Vec<_> = rows.iter().map(|&r| expected(r,r).is_some()).collect();
        for (i,&x) in rows.iter().enumerate() {
            for (j,&y) in rows.iter().enumerate() {
                let make = |v: Row| row(v[0] as f64,v[1] as f64,v[2] as f64,v[3] as f64);
                let want = expected(x,y).unwrap_or_else(|| {
                    if !singles[i] { no(&[0]) } else if !singles[j] { no(&[1]) } else { no(&[0,1]) }
                });
                assert_eq!(solve(&[make(x),make(y)], [0.,3.]), want, "{x:?} + {y:?}");
            }
        }
        assert_eq!(rows.len() * rows.len(), 50_625);
    }
}
