//! Sharp fixed-transfer nuisance support from THREE or FOUR pretarget reference
//! readings on ONE qualified route. No target observation is an input.
use crate::{
    iv_forest_rational::Rat, iv_reference_mode_observability::Fraction,
    iv_short_clock_moments::Exact, iv_square_joint_exact_triplet::cf,
};
use std::collections::BTreeSet;

type V = [Rat; 2];
pub type Exact2 = [Exact; 2];
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Read {
    pub tick: u8,
    pub truth_band: [Fraction; 2],
}
#[derive(Debug, PartialEq, Eq)]
pub struct Pair {
    pub ticks: [u8; 2],
    pub fixture_bounds_cf: Exact2,
    pub width_cf: Exact,
}
#[derive(Debug, PartialEq, Eq)]
pub struct Bounded {
    pub fifth_fixture_bounds_cf: Exact2,
    pub joint_width_cf: Exact,
    /// Signed (fast/slow according to input order) modal amplitudes at both extrema.
    pub endpoint_amplitudes_cf: [Exact2; 2],
    /// Unique extreme points, lexicographically sorted; NOT boundary order.
    pub amplitude_vertices_cf: Vec<Exact2>,
}
#[derive(Debug, PartialEq, Eq)]
pub enum Joint {
    Bounded(Bounded),
    /// All two-row subsets individually feasible; this triple already contradicts.
    Empty {
        conflicting_ticks: [u8; 3],
    },
}
#[derive(Debug, PartialEq, Eq)]
pub struct Report {
    pub joint: Joint,
    pub pairs: Vec<Pair>,
    pub narrowest_pairs: Vec<[u8; 2]>,
    pub narrowest_pair_width_cf: Exact,
}

fn n(x: i64) -> Rat {
    Rat::from_i64(x)
}
fn rat(f: Fraction) -> Result<Rat, &'static str> {
    if f[1] <= 0 {
        return Err("fraction denominator must be positive");
    }
    Ok(n(f[0]).div(&n(f[1])))
}
fn vec2(x: [Fraction; 2]) -> Result<V, &'static str> {
    Ok([rat(x[0])?, rat(x[1])?])
}
fn enc(v: &V) -> Exact2 {
    [cf(&v[0]), cf(&v[1])]
}
fn det(x: &V, y: &V) -> Rat {
    x[0].mul(&y[1]).sub(&x[1].mul(&y[0]))
}
fn dot(x: &V, y: &V) -> Rat {
    x[0].mul(&y[0]).add(&x[1].mul(&y[1]))
}
struct Strip {
    k: u8,
    row: V,
    band: V,
}
impl Strip {
    fn holds(&self, x: &V) -> bool {
        let v = dot(&self.row, x);
        self.band[0] <= v && v <= self.band[1]
    }
}

/// Reference loadings are constant across this one route, known in advance,
/// and nonzero for both modes. The fifth point can have a DIFFERENT known
/// loading. With distinct achieved ticks, every pair of strip normals is
/// independent: det = g0*g1*r^i*s^i*(s^(j-i) - r^(j-i)). Amplitudes can
/// have EITHER sign; gains also may be signed.
pub fn forecast(
    rates: [Fraction; 2],
    monitor_loadings: [Fraction; 2],
    fifth_loading: [Fraction; 2],
    reads: &[Read],
) -> Result<Report, &'static str> {
    if !(3..=4).contains(&reads.len()) {
        return Err("need all three or four distinct reference ticks");
    }
    let (rates, g, t) = (vec2(rates)?, vec2(monitor_loadings)?, vec2(fifth_loading)?);
    let zero = n(0);
    if rates[0] == rates[1] || rates.iter().any(|x| x <= &zero || x >= &n(1)) {
        return Err("two distinct fixed ratios strictly between zero and one required");
    }
    if g.contains(&zero) || t.iter().all(|v| *v == zero) {
        return Err("both common monitor loadings and the fifth functional must be nonzero");
    }
    let row =
        |g: &V, k| std::array::from_fn(|j| (0..k).fold(g[j].clone(), |v, _| v.mul(&rates[j])));
    let mut s = Vec::new();
    for read in reads {
        let b = vec2(read.truth_band)?;
        if read.tick > 3 || b[0] > b[1] {
            return Err("need pretarget ticks 0..3 and ordered closed bands");
        }
        s.push(Strip {
            k: read.tick,
            row: row(&g, read.tick),
            band: b,
        });
    }
    s.sort_by_key(|a| a.k);
    if s.windows(2).any(|p| p[0].k == p[1].k) {
        return Err("duplicate attained tick");
    }
    let target = row(&t, 4);
    let mut pairs = Vec::new();
    let mut all = BTreeSet::new();
    let mut widths = Vec::new();
    // Each pair forms a bounded parallelogram, possibly a point/segment.
    // A nonempty intersection is compact and has at least one vertex formed
    // by two independent active boundaries; parallel boundaries cannot form one.
    for i in 0..s.len() {
        for j in i + 1..s.len() {
            let (a, b) = (&s[i], &s[j]);
            let d = det(&a.row, &b.row);
            debug_assert_ne!(d, zero);
            let mut values = Vec::with_capacity(4);
            for x in &a.band {
                for y in &b.band {
                    let point = [
                        x.mul(&b.row[1]).sub(&a.row[1].mul(y)).div(&d),
                        a.row[0].mul(y).sub(&x.mul(&b.row[0])).div(&d),
                    ];
                    values.push(dot(&target, &point));
                    all.insert(point);
                }
            }
            values.sort();
            let w = values[3].sub(&values[0]);
            pairs.push(Pair {
                ticks: [a.k, b.k],
                fixture_bounds_cf: [cf(&values[0]), cf(&values[3])],
                width_cf: cf(&w),
            });
            widths.push(w);
        }
    }
    let minimum = widths.iter().min().expect("at least three pairs");
    let narrowest_pairs = pairs
        .iter()
        .zip(&widths)
        .filter_map(|(p, w)| (w == minimum).then_some(p.ticks))
        .collect();
    let mut vertices: Vec<_> = all
        .iter()
        .filter(|x| s.iter().all(|h| h.holds(x)))
        .collect();
    let joint = if vertices.is_empty() {
        // Planar Helly: an incompatible triple is guaranteed; every pair was
        // rank two/nonempty. Its vertices are tested in the same corner set.
        let mut triple = None;
        'triples: for i in 0..s.len() {
            for j in i + 1..s.len() {
                for k in j + 1..s.len() {
                    if !all.iter().any(|x| [i, j, k].iter().all(|&q| s[q].holds(x))) {
                        triple = Some([s[i].k, s[j].k, s[k].k]);
                        break 'triples;
                    }
                }
            }
        }
        Joint::Empty {
            conflicting_ticks: triple.expect("closed bounded planar half-strip intersection"),
        }
    } else {
        let amplitude_vertices_cf = vertices.iter().map(|x| enc(x)).collect();
        vertices.sort_by_cached_key(|x| dot(&target, x));
        let (l, h) = (vertices[0], vertices[vertices.len() - 1]);
        let (lo, hi) = (dot(&target, l), dot(&target, h));
        Joint::Bounded(Bounded {
            fifth_fixture_bounds_cf: [cf(&lo), cf(&hi)],
            joint_width_cf: cf(&hi.sub(&lo)),
            endpoint_amplitudes_cf: [enc(l), enc(h)],
            amplitude_vertices_cf,
        })
    };
    Ok(Report {
        joint,
        pairs,
        narrowest_pairs,
        narrowest_pair_width_cf: cf(minimum),
    })
}
