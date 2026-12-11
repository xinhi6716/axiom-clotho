//! Joint forecast with one clock slope and six *attainable*, independent clock
//! intervals, after factoring out a common choice of origin. Never convexifies
//! two opposite slope signs together. No statistical coverage is inferred.
use crate::{
    iv_common_decay_contrast::{band, f, Band, Fraction},
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_spacetime_reference_band::{minus, n, Family},
    iv_square_joint_exact_triplet::cf,
    iv_square_lead_coupon::hull,
};
use std::collections::BTreeMap;

type Point = [Rat; 2];
type Box6 = [[Rat; 2]; 6];
fn boxes(v: [Band; 6]) -> Result<Box6, &'static str> {
    v.into_iter()
        .map(band)
        .collect::<Result<Vec<_>, _>>()?
        .try_into()
        .map_err(|_| "six clocks")
}
/// Receipt, plan, issue, and validity ticks are on the same qualified clock
/// coordinate as the intervals. Reject rather than clip overlapping windows.
pub fn ordered_ticks(
    v: [Band; 6],
    received: [i64; 4],
    plan: i64,
    issue: i64,
    valid: [i64; 2],
) -> Result<bool, &'static str> {
    let b = boxes(v)?;
    Ok(valid[0] <= issue
        && issue <= valid[1]
        && plan < issue
        && b.iter().all(|r| n(valid[0]) <= r[0] && r[1] <= n(valid[1]))
        && (0..4).all(|i| {
            n(plan) < b[i][0]
                && b[i][1] <= n(received[i])
                && received[i] < issue
                && (0..i).all(|j| b[i][1] < b[j][0] || b[j][1] < b[i][0])
        })
        && n(issue) <= b[4][0]
        && b[4][1] < b[5][0])
}
#[derive(Clone)]
struct W {
    b: Rat,
    t: [Rat; 6],
    e: [Rat; 4],
}
pub struct Witness {
    pub slope_per_tick_cf: Exact,
    pub attained_ticks_cf: [Exact; 6],
    pub read_errors_cf: [Exact; 4],
}
impl W {
    fn to_wire(&self) -> Witness {
        Witness {
            slope_per_tick_cf: cf(&self.b),
            attained_ticks_cf: std::array::from_fn(|i| cf(&self.t[i])),
            read_errors_cf: std::array::from_fn(|i| cf(&self.e[i])),
        }
    }
}
pub struct Vertex {
    pub response_cf: [Exact; 2],
    pub witness: Witness,
}
pub struct Mode {
    pub slope_interval_cf: Option<[Exact; 2]>,
    pub vertices: Vec<Vertex>,
}
pub struct Forecast {
    pub modes: Option<Vec<Mode>>,
    pub contrast_cf: Option<[Exact; 2]>,
    pub contrast_witnesses: Option<[Witness; 2]>,
    /// None means no probe, or full two-coordinate support not computed.
    /// Some(None) means a supplied probe was actually excluded.
    pub probe: Option<Option<Witness>>,
}
fn encoded(p: &Point) -> [Exact; 2] {
    std::array::from_fn(|i| cf(&p[i]))
}
fn boundary<T>(mut a: BTreeMap<Point, T>) -> Vec<(Point, T)> {
    hull(a.keys().cloned().collect())
        .into_iter()
        .map(|p| {
            let v = a.remove(&p).unwrap();
            (p, v)
        })
        .collect()
}
fn cross(a: &Point, b: &Point, p: &Point) -> Rat {
    b[0].sub(&a[0])
        .mul(&p[1].sub(&a[1]))
        .sub(&b[1].sub(&a[1]).mul(&p[0].sub(&a[0])))
}
fn simplex(v: &[(Point, W)], p: &Point) -> Option<Vec<(usize, Rat)>> {
    let zero = n(0);
    let one = n(1);
    if v.len() == 1 {
        return (v[0].0 == *p).then(|| vec![(0, one)]);
    }
    let a = &v[0].0;
    if v.len() == 2 {
        let b = &v[1].0;
        if cross(a, b, p) != zero {
            return None;
        }
        let i = usize::from(a[0] == b[0]);
        let u = p[i].sub(&a[i]).div(&b[i].sub(&a[i]));
        return (u >= zero && u <= one).then(|| vec![(0, one.sub(&u)), (1, u)]);
    }
    for i in 1..v.len() - 1 {
        let b = &v[i].0;
        let c = &v[i + 1].0;
        let d = cross(a, b, c);
        let u = cross(p, b, c).div(&d);
        let w = cross(a, b, p).div(&d);
        let s = one.sub(&u).sub(&w);
        if u >= zero && s >= zero && w >= zero {
            return Some(vec![(0, u), (i, s), (i + 1, w)]);
        }
    }
    None
}
/// For a convex combination within ONE closed slope sign, beta-weight the
/// time vectors, not the responses' unweighted barycentric time average.
fn lift(v: &[(Point, W)], p: &Point) -> Option<W> {
    let l = simplex(v, p)?;
    let b = l.iter().fold(n(0), |s, (i, w)| s.add(&v[*i].1.b.mul(w)));
    let t = std::array::from_fn(|j| {
        if b == n(0) {
            return v[0].1.t[j].clone();
        }
        l.iter()
            .fold(n(0), |s, (i, w)| {
                s.add(&v[*i].1.b.mul(w).mul(&v[*i].1.t[j]))
            })
            .div(&b)
    });
    let e = std::array::from_fn(|j| l.iter().fold(n(0), |s, (i, w)| s.add(&v[*i].1.e[j].mul(w))));
    Some(W { b, t, e })
}
/// The response is a fixed cubic of level plus beta*time. Each report
/// additionally has its own bounded additive read error. The same four errors,
/// six physical event times, and scalar beta must realize BOTH coordinates.
pub fn forecast(
    radius: Fraction,
    reports: [Fraction; 4],
    errors: [Fraction; 4],
    levels: [Fraction; 2],
    ticks: [Band; 6],
    slope: Option<Band>,
    probe: Option<[Fraction; 2]>,
) -> Result<Forecast, &'static str> {
    let b = boxes(ticks)?;
    let fml = Family::new(radius, errors, [0, 1], reports, [0; 4], slope)?;
    let z = [fml.terms(levels[0], 0)?, fml.terms(levels[1], 0)?];
    let probe = match probe {
        Some([a, b]) => Some([f(a)?, f(b)?]),
        None => None,
    };
    let mut d = BTreeMap::new();
    for mask in 0..64 {
        let t: [Rat; 6] = std::array::from_fn(|i| b[i][(mask >> i) & 1].clone());
        let point = std::array::from_fn(|i| {
            (0..4).fold(t[i + 4].clone(), |v, j| v.sub(&z[i].weights[j].mul(&t[j])))
        });
        d.entry(point).or_insert(t);
    }
    let d = boundary(d);
    let mut ns = BTreeMap::new();
    for mask in 0..16 {
        let e: [Rat; 4] = std::array::from_fn(|i| {
            if mask & (1 << i) == 0 {
                minus(&fml.errors()[i])
            } else {
                fml.errors()[i].clone()
            }
        });
        let point = std::array::from_fn(|i| {
            (0..4).fold(z[i].center.clone(), |v, j| {
                v.sub(&z[i].weights[j].mul(&e[j]))
            })
        });
        ns.entry(point).or_insert(e);
    }
    let ns = boundary(ns);
    let zero = n(0);
    let finite = slope.is_some() || d.iter().all(|(p, _)| p[0] == zero && p[1] == zero);
    let gap_finite = finite || d.iter().all(|(p, _)| p[0] == p[1]);
    let sb = fml
        .slope
        .clone()
        .unwrap_or_else(|| [zero.clone(), zero.clone()]);
    let ranges = if sb[0] < zero && sb[1] > zero {
        vec![[sb[0].clone(), zero.clone()], [zero.clone(), sb[1].clone()]]
    } else {
        vec![sb]
    };
    let mut extremal: Option<[(Rat, W); 2]> = None;
    let mut modes = Vec::new();
    let mut checked = None;
    if gap_finite {
        for r in ranges {
            let mut m = BTreeMap::new();
            for beta in &r {
                for (k, t) in &d {
                    for (base, e) in &ns {
                        let v = std::array::from_fn(|i| base[i].add(&beta.mul(&k[i])));
                        m.entry(v).or_insert_with(|| W {
                            b: beta.clone(),
                            t: t.clone(),
                            e: e.clone(),
                        });
                    }
                }
            }
            let vertices = boundary(m);
            for (p, w) in &vertices {
                let g = p[1].sub(&p[0]);
                let ex = extremal
                    .get_or_insert_with(|| [(g.clone(), w.clone()), (g.clone(), w.clone())]);
                if g < ex[0].0 {
                    ex[0] = (g.clone(), w.clone())
                }
                if g > ex[1].0 {
                    ex[1] = (g, w.clone())
                }
            }
            if finite {
                if let Some(p) = &probe {
                    if checked.is_none() {
                        checked = lift(&vertices, p)
                    }
                }
                modes.push(Mode {
                    slope_interval_cf: slope.map(|_| encoded(&r)),
                    vertices: vertices
                        .iter()
                        .map(|(p, w)| Vertex {
                            response_cf: encoded(p),
                            witness: w.to_wire(),
                        })
                        .collect(),
                });
            }
        }
    }
    Ok(Forecast {
        modes: finite.then_some(modes),
        contrast_cf: extremal
            .as_ref()
            .map(|a| std::array::from_fn(|i| cf(&a[i].0))),
        contrast_witnesses: extremal
            .as_ref()
            .map(|a| std::array::from_fn(|i| a[i].1.to_wire())),
        probe: if finite && probe.is_some() {
            Some(checked.map(|w| w.to_wire()))
        } else {
            None
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn z(x: i64) -> Band {
        [[x, 1]; 2]
    }
    #[test]
    fn dead_clock_windows_never_shrunk_into_chronology() {
        let t = [z(2), z(4), z(6), z(8), [[10, 1], [21, 2]], z(12)];
        assert!(ordered_ticks(t, [3, 5, 7, 9], 0, 10, [0, 12]).unwrap());
        let mut a = t;
        a[2][1] = [15, 2];
        assert!(!ordered_ticks(a, [3, 5, 7, 9], 0, 10, [0, 12]).unwrap());
        a = t;
        a[1][0] = [2, 1];
        assert!(!ordered_ticks(a, [3, 5, 7, 9], 0, 10, [0, 12]).unwrap());
        a = t;
        a[5][0] = [21, 2];
        assert!(!ordered_ticks(a, [3, 5, 7, 9], 0, 10, [0, 12]).unwrap());
        a = t;
        a[4][0] = [10, 0];
        assert!(ordered_ticks(a, [3, 5, 7, 9], 0, 10, [0, 12]).is_err());
    }
    #[test]
    fn chronology_does_not_bucket_near_i64_limit() {
        let s = i64::MAX - 20;
        let t = [z(s + 1), z(s + 2), z(s + 3), z(s + 4), z(s + 10), z(s + 11)];
        assert!(ordered_ticks(t, [s + 1, s + 2, s + 3, s + 4], s, s + 7, [s, s + 12]).unwrap());
    }
    #[test]
    fn singletons_equate_the_otherwise_unbounded_common_contrast() {
        let mut t = [z(1), z(3), z(5), z(7), z(10), z(12)];
        let get = |t| {
            forecast(
                [1, 2],
                [[0, 1]; 4],
                [[1, 2]; 4],
                [[-1, 2], [1, 2]],
                t,
                None,
                Some([[11, 1]; 2]),
            )
            .unwrap()
        };
        let a = get(t);
        assert!(a.modes.is_none());
        assert!(a.probe.is_none());
        assert_eq!(a.contrast_cf, Some([cf(&n(-1)), cf(&n(1))]));
        t[5][1] = [25, 2];
        assert!(get(t).contrast_cf.is_none());
    }
    #[test]
    fn no_sign_crossing_hull_even_with_flat_or_degenerate_faces() {
        let t = [
            z(1),
            z(3),
            z(5),
            z(7),
            [[10, 1], [12, 1]],
            [[14, 1], [16, 1]],
        ];
        let get = |s, p| {
            forecast(
                [1, 2],
                [[0, 1]; 4],
                [[0, 1]; 4],
                [[-1, 2], [1, 2]],
                t,
                Some(s),
                Some(p),
            )
            .unwrap()
        };
        let a = get([[-1, 1], [1, 1]], [[1, 2], [-1, 2]]);
        assert_eq!(a.modes.unwrap().len(), 2);
        assert!(a.probe.unwrap().is_none());
        assert_eq!(a.contrast_cf, Some([cf(&n(-4)), cf(&n(4))]));
        let a = get([[0, 1]; 2], [[0, 1]; 2]);
        assert_eq!(a.modes.unwrap()[0].vertices.len(), 1);
        assert!(a.probe.unwrap().is_some());
        let a = get([[-1, 1], [0, 1]], [[-3, 1], [-4, 1]]);
        assert_eq!(a.modes.unwrap().len(), 1);
        assert!(a.probe.unwrap().is_some());
        let t = [z(1), z(3), z(5), z(7), z(10), z(14)];
        let d = forecast(
            [1, 2],
            [[0, 1]; 4],
            [[0, 1]; 4],
            [[-1, 2], [1, 2]],
            t,
            Some([[1, 1], [2, 1]]),
            Some([[15, 2], [21, 2]]),
        )
        .unwrap();
        assert_eq!(d.modes.unwrap()[0].vertices.len(), 2);
        assert_eq!(
            d.probe.unwrap().unwrap().slope_per_tick_cf,
            cf(&f([3, 2]).unwrap())
        );
    }
}
