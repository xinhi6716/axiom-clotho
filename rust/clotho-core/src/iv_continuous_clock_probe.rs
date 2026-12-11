//! Sharp worst-case complete-curve diameter after one continuous past clock report.
//! Each named cell is a convex hull of **joint** attainable reference times
//! and signed curves. Convexity never applies across different physical cells.
use crate::{
    iv_common_decay_contrast::Fraction, iv_forest_rational::Rat, iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};
type R = Rat;
fn n(x: i64) -> R {
    R::from_i64(x)
}
fn q([a, b]: Fraction) -> Result<R, &'static str> {
    if b <= 0 {
        return Err("positive rational denominator required");
    }
    Ok(n(a).div(&n(b)))
}
fn abs(x: R) -> R {
    if x < n(0) {
        n(0).sub(&x)
    } else {
        x
    }
}
#[derive(Clone)]
pub struct Atom {
    pub reference_ticks: Vec<Fraction>,
    pub curve_a: Vec<Fraction>,
}
pub struct Probe {
    pub from: usize,
    pub to: usize,
    pub error_ticks: Fraction,
}
pub struct PhysicalWorld {
    pub cell: usize,
    pub vertices: [usize; 2],
    pub second_weight_cf: Exact,
    pub reference_ticks_cf: Vec<Exact>,
    pub curve_a_cf: Vec<Exact>,
    pub true_lag_ticks_cf: Option<Exact>,
}
pub struct Certificate {
    pub diameter_a_cf: Exact,
    pub critical_knot: usize,
    pub common_report_ticks_cf: Option<Exact>,
    pub worlds: [PhysicalWorld; 2],
}
pub struct Design {
    pub no_read: Certificate,
    pub probes: Vec<Certificate>,
    pub selected: Option<usize>,
}
struct A {
    t: Vec<R>,
    y: Vec<R>,
}
#[derive(Clone)]
struct W {
    c: usize,
    a: usize,
    b: usize,
    wb: R,
}
struct Winner {
    d: R,
    k: usize,
    pair: [W; 2],
}
fn vertex(c: usize, a: usize) -> W {
    W {
        c,
        a,
        b: a,
        wb: n(0),
    }
}
fn interp(a: &R, b: &R, w: &R) -> R {
    a.add(&w.mul(&b.sub(a)))
}
fn value(v: &[Vec<A>], w: &W, i: usize, time: bool) -> R {
    let read = |a: usize| {
        if time {
            &v[w.c][a].t[i]
        } else {
            &v[w.c][a].y[i]
        }
    };
    if w.a == w.b {
        read(w.a).clone()
    } else {
        interp(read(w.a), read(w.b), &w.wb)
    }
}
fn consider(v: &[Vec<A>], w: W, z: W, best: &mut Option<Winner>) {
    for k in 0..v[0][0].y.len() {
        let d = abs(value(v, &w, k, false).sub(&value(v, &z, k, false)));
        if best.as_ref().map_or(true, |b| d > b.d) {
            *best = Some(Winner {
                d,
                k,
                pair: [w.clone(), z.clone()],
            });
        }
    }
}
fn edge_weight(x: &R, z: &R, b: &R) -> Option<R> {
    if (x < b && b < z) || (z < b && b < x) {
        Some(b.sub(x).div(&z.sub(x)))
    } else {
        None
    }
}
fn certificate(v: &[Vec<A>], win: Winner, p: Option<&Probe>) -> Certificate {
    let [left, right] = win.pair;
    let build = |w: W| {
        let ts: Vec<R> = (0..v[0][0].t.len())
            .map(|j| value(v, &w, j, true))
            .collect();
        let lag = p.map(|g| ts[g.to].sub(&ts[g.from]));
        (
            PhysicalWorld {
                cell: w.c,
                vertices: [w.a, w.b],
                second_weight_cf: cf(&w.wb),
                reference_ticks_cf: ts.iter().map(cf).collect(),
                curve_a_cf: (0..v[0][0].y.len())
                    .map(|j| cf(&value(v, &w, j, false)))
                    .collect(),
                true_lag_ticks_cf: lag.as_ref().map(cf),
            },
            lag,
        )
    };
    let (a, g) = build(left);
    let (b, h) = build(right);
    Certificate {
        diameter_a_cf: cf(&win.d),
        critical_knot: win.k,
        common_report_ticks_cf: g.zip(h).map(|(x, y)| cf(&x.add(&y).div(&n(2)))),
        worlds: [a, b],
    }
}
/// Size and chronology are validated even for zero-diameter inputs. The error
/// interval is closed, and may be attained anywhere in each alternative world.
pub fn plan(
    cells: &[Vec<Atom>],
    probes: &[Probe],
    refs: usize,
    knots: usize,
    declared_tick: i64,
    capture_tick: i64,
) -> Result<Design, &'static str> {
    if !(1..=8).contains(&cells.len())
        || !(1..=16).contains(&probes.len())
        || !(2..=16).contains(&refs)
        || !(4..=128).contains(&knots)
        || cells.iter().any(|c| !(1..=16).contains(&c.len()))
        || declared_tick >= capture_tick
    {
        return Err("unsupported certified mode, probe, time, or grid dimensions");
    }
    // Upper bound, including both planes for every vertex-pair edge in either factor.
    let mut per = 0usize;
    for (i, a) in cells.iter().enumerate() {
        for b in &cells[i..] {
            per += a.len() * b.len() * (a.len() + b.len() - 1);
        }
    }
    if per * knots * probes.len() > 500_000 {
        return Err("exact paired-world design work limit exceeded");
    }
    let v = cells
        .iter()
        .map(|c| {
            c.iter()
                .map(|a| {
                    if a.reference_ticks.len() != refs || a.curve_a.len() != knots {
                        return Err("incomplete joint atom");
                    }
                    let t = a
                        .reference_ticks
                        .iter()
                        .copied()
                        .map(q)
                        .collect::<Result<Vec<_>, _>>()?;
                    if t[0] <= n(declared_tick)
                        || t[refs - 1] >= n(capture_tick)
                        || t.windows(2).any(|s| s[0] >= s[1])
                    {
                        return Err("unqualified physical reference chronology");
                    }
                    Ok(A {
                        t,
                        y: a.curve_a
                            .iter()
                            .copied()
                            .map(q)
                            .collect::<Result<Vec<_>, _>>()?,
                    })
                })
                .collect::<Result<Vec<_>, _>>()
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut prior = None;
    for i in 0..v.len() {
        for j in i..v.len() {
            for a in 0..v[i].len() {
                for b in 0..v[j].len() {
                    consider(&v, vertex(i, a), vertex(j, b), &mut prior);
                }
            }
        }
    }
    let base = prior.ok_or("empty no-read support")?;
    let mut optimum = base.d.clone();
    let mut selected = None;
    let mut results = Vec::new();
    for (idx, p) in probes.iter().enumerate() {
        if p.from >= refs || p.to >= refs || p.from == p.to {
            return Err("invalid past reference pair");
        }
        let eps = q(p.error_ticks)?;
        if eps < n(0) {
            return Err("negative hard timing error");
        }
        let tol = eps.add(&eps);
        let neg = n(0).sub(&tol);
        let edges = if tol == n(0) {
            vec![&tol]
        } else {
            vec![&neg, &tol]
        };
        let lag = v
            .iter()
            .map(|m| {
                m.iter()
                    .map(|a| a.t[p.to].sub(&a.t[p.from]))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let mut best = None;
        for i in 0..v.len() {
            for j in i..v.len() {
                let aa = &lag[i];
                let bb = &lag[j];
                // Product cell vertices inside the slab.
                for (a, x) in aa.iter().enumerate() {
                    for (b, y) in bb.iter().enumerate() {
                        let d = x.sub(y);
                        if neg <= d && d <= tol {
                            consider(&v, vertex(i, a), vertex(j, b), &mut best);
                        }
                    }
                }
                // Every edge of P × Q fixes a vertex in one factor. Clipping by
                // parallel planes creates vertices only on those edges (also for
                // a zero-width slice). Testing all within-factor chords includes
                // every actual edge; no spurious extreme can be created because
                // each tested chord stays inside exactly one declared cell.
                for (b, y) in bb.iter().enumerate() {
                    for &e in &edges {
                        let cut = y.add(e);
                        for a in 0..aa.len() {
                            for z in a + 1..aa.len() {
                                if let Some(wb) = edge_weight(&aa[a], &aa[z], &cut) {
                                    consider(&v, W { c: i, a, b: z, wb }, vertex(j, b), &mut best);
                                }
                            }
                        }
                    }
                }
                for (a, x) in aa.iter().enumerate() {
                    for &e in &edges {
                        let cut = x.sub(e);
                        for b in 0..bb.len() {
                            for z in b + 1..bb.len() {
                                if let Some(wb) = edge_weight(&bb[b], &bb[z], &cut) {
                                    consider(
                                        &v,
                                        vertex(i, a),
                                        W {
                                            c: j,
                                            a: b,
                                            b: z,
                                            wb,
                                        },
                                        &mut best,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
        let win = best.ok_or("no identical-world self pair")?;
        if win.d < optimum {
            optimum = win.d.clone();
            selected = Some(idx);
        }
        results.push(certificate(&v, win, Some(p)));
    }
    Ok(Design {
        no_read: certificate(&v, base, None),
        probes: results,
        selected,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn a(t: i64, y: i64) -> Atom {
        Atom {
            reference_ticks: vec![[1, 1], [t, 1], [20, 1]],
            curve_a: vec![[0, 1], [y, 1], [-y, 1], [0, 1]],
        }
    }
    fn p(to: usize, num: i64, den: i64) -> Probe {
        Probe {
            from: 0,
            to,
            error_ticks: [num, den],
        }
    }
    fn d(x: i64) -> Exact {
        cf(&n(x))
    }
    #[test]
    fn indistinguishable_worlds_include_exact_contact_but_not_gaps() {
        let cells = vec![vec![a(9, 0)], vec![a(11, 10)], vec![a(13, 0)]];
        let r = plan(&cells, &[p(2, 1, 4), p(1, 1, 4), p(1, 1, 1)], 3, 4, -5, 26).unwrap();
        assert_eq!(r.no_read.diameter_a_cf, d(10));
        assert_eq!(r.selected, Some(1));
        assert_eq!(r.probes[0].diameter_a_cf, d(10));
        assert_eq!(r.probes[1].diameter_a_cf, d(0));
        assert_eq!(r.probes[2].diameter_a_cf, d(10));
        assert_eq!(r.probes[2].common_report_ticks_cf, Some(d(9)));
    }
    #[test]
    fn continuous_hull_interior_visible_even_when_no_original_pair_overlaps() {
        let cells = vec![vec![a(11, -8), a(13, 8)]];
        let r = plan(&cells, &[p(1, 1, 4)], 3, 4, -5, 26).unwrap();
        let z = &r.probes[0];
        assert_eq!(z.diameter_a_cf, d(4));
        assert_eq!(z.critical_knot, 1);
        assert_eq!(r.no_read.diameter_a_cf, d(16));
        assert!(z.worlds.iter().any(|w| w.vertices[0] != w.vertices[1]));
        for w in &z.worlds {
            assert_eq!(w.curve_a_cf.len(), 4);
            assert_eq!(w.reference_ticks_cf.len(), 3);
        }
        // A common uninformative clock, no matter how precise, does not help.
        let z = plan(&cells, &[p(2, 0, 1)], 3, 4, -5, 26).unwrap();
        assert_eq!(z.selected, None);
        assert_eq!(z.probes[0].diameter_a_cf, d(16));
    }
    #[test]
    fn value_with_shared_clock_can_depend_on_an_unseen_mode() {
        let c = vec![vec![a(11, -3), a(13, 5)], vec![a(12, 8)]];
        let z = plan(&c, &[p(1, 0, 1)], 3, 4, -5, 26).unwrap();
        // Mode 0 at lag 11 is midpoint (response 1); mode 1 gives 8.
        assert_eq!(z.probes[0].diameter_a_cf, d(7));
        assert_ne!(z.probes[0].worlds[0].cell, z.probes[0].worlds[1].cell);
        let t = plan(&c, &[p(1, 0, 1), p(1, 0, 2)], 3, 4, -5, 26).unwrap();
        assert_eq!(t.selected, Some(0)); // preregistered order on improving ties
    }
    #[test]
    fn independent_report_partition_on_discrete_curves() {
        // All events/errors integral on a twice-refined report grid. On this
        // finite family each active set occurs at a boundary or a midpoint.
        for mask in 0..81usize {
            let code = |j: u32| ((mask / 3usize.pow(j)) % 3) as i64;
            let lag = [2 + code(0), 5, 8 - code(1)];
            let ys = [-2 + code(2), 2 - code(3), -1];
            let cells = (0..3)
                .map(|i| vec![a(1 + lag[i], ys[i])])
                .collect::<Vec<_>>();
            for eps in 0..=2 {
                let mut best = 0;
                for half_report in -4..=24 {
                    let visible = (0..3)
                        .filter(|&i| (half_report - 2 * lag[i]).abs() <= 2 * eps)
                        .map(|i| ys[i])
                        .collect::<Vec<_>>();
                    if let (Some(lo), Some(hi)) = (visible.iter().min(), visible.iter().max()) {
                        best = best.max(hi - lo);
                    }
                }
                let z = plan(&cells, &[p(1, eps, 1)], 3, 4, -5, 26).unwrap();
                assert_eq!(z.probes[0].diameter_a_cf, d(best));
            }
        }
    }
    #[test]
    fn unbounded_work_invalid_reference_order_and_negative_error_fail_closed() {
        let cells = vec![vec![a(11, 0)]];
        assert!(plan(&cells, &[p(1, -1, 1)], 3, 4, -5, 26).is_err());
        assert!(plan(&cells, &[p(1, 1, 0)], 3, 4, -5, 26).is_err());
        assert!(plan(&cells, &[p(3, 1, 1)], 3, 4, -5, 26).is_err());
        assert!(plan(&[vec![a(1, 0)]], &[p(1, 0, 1)], 3, 4, -5, 26).is_err());
        assert!(plan(&cells, &[p(1, 0, 1)], 3, 4, -5, 20).is_err());
        assert!(plan(&vec![vec![a(11, 0); 16]; 8], &[p(1, 0, 1)], 3, 4, -5, 26).is_err());
    }
}
