// Independent integer separating-axis oracle. No clipping and no forecast
// hull: enumerate every corner and test projections on all edge normals.
use clotho_core::iv_calibrated_summary_region::{qualified_support, Band, Knot};
use std::collections::BTreeSet;
type Pt = [i64; 2];
fn band(a: i64, b: i64) -> Band {
    [[a, 1], [b, 1]]
}
fn proj(p: Pt, d: Pt) -> i64 {
    p[0] * d[0] + p[1] * d[1]
}
fn ext(p: &[Pt], d: Pt) -> (i64, i64) {
    let mut xs = p.iter().map(|&v| proj(v, d));
    let v = xs.next().unwrap();
    xs.fold((v, v), |(a, b), x| (a.min(x), b.max(x)))
}
fn axes(p: &[Pt]) -> BTreeSet<Pt> {
    let mut ret: BTreeSet<Pt> = [[1, 0], [0, 1]].into_iter().collect();
    for (i, a) in p.iter().enumerate() {
        for b in &p[..i] {
            let d = [a[1] - b[1], b[0] - a[0]];
            if d != [0, 0] {
                ret.insert(d);
            }
        }
    }
    ret
}
fn overlaps(p: &[Pt], q: &[Pt], d: Pt) -> bool {
    let (a, b) = ext(p, d);
    let (c, e) = ext(q, d);
    a <= e && c <= b
}
fn ratio(x: &(bool, Vec<String>)) -> (i64, i64) {
    let (mut p, mut q) = (1, 0);
    for t in x.1.iter().rev() {
        let a = i64::from_str_radix(t, 2).unwrap();
        (p, q) = (a * p + q, p);
    }
    (if x.0 { -p } else { p }, q)
}
fn corners(w: &[Pt], v: &[Pt]) -> Vec<Pt> {
    (0..1 << w.len())
        .map(|mask| {
            let mut xy = [0, 0];
            for (i, (weights, d)) in w.iter().zip(v).enumerate() {
                for j in 0..2 {
                    xy[j] += weights[j] * d[(mask >> i) & 1];
                }
            }
            xy
        })
        .collect()
}
#[test]
fn signed_projected_held_and_forecast_support_vs_independent_all_corner_sat() {
    let mut seed = 178397u32;
    let mut next = |n: u32| -> i64 {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        i64::from((seed >> 12) % n)
    };
    let (mut hit, mut miss, mut trap) = (0, 0, 0);
    for trial in 0..180 {
        let count = 2 + trial % 3;
        let mut w = vec![];
        let mut l = vec![];
        let mut r = vec![];
        let mut h = vec![];
        let mut knots = vec![];
        for i in 0..count {
            let weights = [next(5) - 2, next(5) - 2];
            let lo = next(5) - 2;
            let latent = [lo, lo + next(2)];
            let reflo = next(3) - 1;
            let reference = [reflo, reflo + next(2)];
            let obs = next(13) - 6;
            let actual = [obs, obs + next(4)];
            w.push(weights);
            l.push(latent);
            r.push(reference);
            h.push(actual);
            knots.push(Knot {
                id: format!("k{i}"),
                voltage: [i as i64 + 1, 1],
                reference: band(reference[0], reference[1]),
                latent: band(latent[0], latent[1]),
                weights: weights.map(|v| [v, 1]),
            });
        }
        let g = [1, 1 + next(2)];
        let b = [-next(2), next(2)];
        let s = qualified_support(band(g[0], g[1]), band(b[0], b[1]), &[], &knots)
            .unwrap()
            .unwrap();
        let held = h.iter().map(|v| band(v[0], v[1])).collect::<Vec<_>>();
        let actual = s.score_summaries(&held).unwrap();
        let mut p = vec![];
        for gain in g {
            for offset in b {
                let v = (0..count)
                    .map(|i| {
                        [
                            l[i][0] + gain * r[i][0] + offset,
                            l[i][1] + gain * r[i][1] + offset,
                        ]
                    })
                    .collect::<Vec<_>>();
                p.extend(corners(&w, &v));
            }
        }
        p.sort();
        p.dedup();
        let mut q = corners(&w, &h);
        q.sort();
        q.dedup();
        let mut directions = axes(&p);
        directions.extend(axes(&q));
        let ok = directions.iter().all(|&axis| overlaps(&p, &q, axis));
        let marg = [overlaps(&p, &q, [1, 0]), overlaps(&p, &q, [0, 1])];
        assert_eq!(actual.axis_compatible, marg);
        assert_eq!(actual.overlap_point_cf.is_some(), ok);
        if let Some(x) = actual.overlap_point_cf {
            hit += 1;
            let (a, b) = ratio(&x[0]);
            let (c, d) = ratio(&x[1]);
            for n in directions {
                let value = a * d * n[0] + c * b * n[1];
                for poly in [&p, &q] {
                    let (le, ri) = ext(poly, n);
                    assert!(le * b * d <= value && value <= ri * b * d);
                }
            }
        } else {
            miss += 1;
            if marg == [true, true] {
                trap += 1
            }
        }
    }
    assert!(hit > 0 && miss > 0 && trap > 0);
    eprintln!("180 independent all-corner cases: {hit} intersections, {miss} disjoint, {trap} both-axis traps");
}
