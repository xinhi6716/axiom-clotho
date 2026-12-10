//! Sharp central interval-score difference under one shared gain and one shared offset.
//! All endpoints, line intersections, scores and attainment witnesses are rational.
use crate::{
    iv_affine_gain_target::{band, q, valid_id, Band, Fraction},
    iv_forest_rational::Rat,
    iv_shared_offset_loss::{interval_advantage, rank},
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};
use std::collections::{BTreeMap, BTreeSet};

pub const MAX_ROWS: usize = 16;

pub struct Row {
    pub group: String,
    pub baseline: Band,
    pub candidate: Band,
    pub anchor: Fraction,
    pub gain_loading: Fraction,
    pub offset_loading: Fraction,
}
pub struct Witness {
    pub gain_cf: Exact,
    pub offset_cf: Exact,
    pub truths_cf: Vec<Exact>,
    pub advantage_cf: Exact,
}
pub struct Score {
    pub groups: usize,
    pub vertex_count: usize,
    pub coupled_advantage_cf: [Exact; 2],
    pub independent_advantage_cf: [Exact; 2],
    pub corners_advantage_cf: [Exact; 2],
    pub boundary_advantage_cf: [Exact; 2],
    pub decision: &'static str,
    pub witnesses: [Witness; 2],
}

type Point = (Rat, Rat);
// Normalized supporting line u*g+v*b=w.
type Line = (Rat, Rat, Rat);

struct Pair {
    base: [Rat; 2],
    cand: [Rat; 2],
    a: Rat,
    r: Rat,
    s: Rat,
    divisor: Rat,
}
impl Pair {
    fn truth(&self, (g, b): &Point) -> Rat {
        self.a.add(&self.r.mul(g)).add(&self.s.mul(b))
    }
    fn value(&self, y: &Rat, penalty: &Rat) -> Rat {
        interval_advantage(&self.base, &self.cand, y, penalty).div(&self.divisor)
    }
}

fn intersection((a, b, c): &Line, (d, e, f): &Line) -> Option<Point> {
    let det = a.mul(e).sub(&b.mul(d));
    // Coincident lines add no vertex. Other, nonparallel supports still contribute their crossings.
    if det == Rat::from_i64(0) {
        return None;
    }
    Some((
        c.mul(e).sub(&b.mul(f)).div(&det),
        a.mul(f).sub(&c.mul(d)).div(&det),
    ))
}

fn bounds<T: Ord + Clone>(values: impl IntoIterator<Item = T>) -> [T; 2] {
    let mut it = values.into_iter();
    let first = it.next().expect("nonempty certified roster or support");
    it.fold([first.clone(), first], |[lo, hi], x| {
        [lo.min(x.clone()), hi.max(x)]
    })
}

fn domain(
    gain: Band,
    offset: Band,
    alpha: Fraction,
    n: usize,
) -> Result<([Rat; 2], [Rat; 2], Rat), &'static str> {
    let g = band(gain)?;
    let b = band(offset)?;
    let a = q(alpha)?;
    let z = Rat::from_i64(0);
    if g[0] <= z || a <= z || a >= Rat::from_i64(1) || n == 0 || n > MAX_ROWS {
        return Err("require positive gain, 0 < alpha < 1, and 1..16 rows");
    }
    Ok((g, b, Rat::from_i64(2).div(&a)))
}

fn frozen_row(
    base: Band,
    cand: Band,
    r: Fraction,
    s: Fraction,
) -> Result<([Rat; 2], [Rat; 2], Rat, Rat), &'static str> {
    Ok((band(base)?, band(cand)?, q(r)?, q(s)?))
}

/// Validate all numeric design inputs *without* a held record. The CLI first
/// binds the exact plan bytes and checks its identities; a malformed prior or
/// forecast cannot cause a held file to be opened. The core scoring entry
/// point performs the same checks, including when called without the CLI.
pub fn validate_registration(
    gain: Band,
    offset: Band,
    alpha: Fraction,
    rows: impl ExactSizeIterator<Item = (Band, Band, Fraction, Fraction)>,
) -> Result<(), &'static str> {
    domain(gain, offset, alpha, rows.len())?;
    for (base, cand, r, s) in rows {
        frozen_row(base, cand, r, s)?;
    }
    Ok(())
}

/// Closed rectangular hard prior, including a segment or singleton. The arrangement
/// of both arms' endpoint lines cuts it into closed convex cells. On each cell,
/// every row's score difference and the fixed-weight sum are affine. Its extrema
/// are attained at cell vertices; on a segment the same construction includes
/// all kinks. The continuous image of the connected rectangle is an interval.
pub fn compare(
    gain: Band,
    offset: Band,
    alpha: Fraction,
    rows: &[Row],
) -> Result<Score, &'static str> {
    let ([gl, gh], [bl, bh], penalty) = domain(gain, offset, alpha, rows.len())?;
    let z = Rat::from_i64(0);
    let one = Rat::from_i64(1);
    let mut sizes = BTreeMap::new();
    for row in rows {
        if !valid_id(&row.group) {
            return Err("invalid group");
        }
        *sizes.entry(&row.group).or_insert(0i64) += 1;
    }
    let corners = BTreeSet::from([
        (gl.clone(), bl.clone()),
        (gl.clone(), bh.clone()),
        (gh.clone(), bl.clone()),
        (gh.clone(), bh.clone()),
    ]);
    let mut lines = BTreeSet::from([
        (one.clone(), z.clone(), gl.clone()),
        (one.clone(), z.clone(), gh.clone()),
        (z.clone(), one.clone(), bl.clone()),
        (z.clone(), one.clone(), bh.clone()),
    ]);
    let mut pairs = Vec::with_capacity(rows.len());
    let (mut il, mut ih) = (z.clone(), z.clone());
    for row in rows {
        let (base, cand, r, s) = frozen_row(
            row.baseline,
            row.candidate,
            row.gain_loading,
            row.offset_loading,
        )?;
        let p = Pair {
            base,
            cand,
            r,
            s,
            a: q(row.anchor)?,
            divisor: Rat::from_i64(sizes.len() as i64 * sizes[&row.group]),
        };
        // The linear map from the rectangle to this single truth fills [yl,yh].
        // Both arms must see that *same* truth, even for the Cartesian comparator.
        let [yl, yh] = bounds(corners.iter().map(|v| p.truth(v)));
        let mut local = vec![yl.clone(), yh.clone()];
        for endpoint in p
            .base
            .iter()
            .chain(p.cand.iter())
            .filter(|e| yl <= **e && **e <= yh)
        {
            local.push(endpoint.clone());
            let rhs = endpoint.sub(&p.a);
            if p.r != z {
                lines.insert((one.clone(), p.s.div(&p.r), rhs.div(&p.r)));
            } else if p.s != z {
                lines.insert((z.clone(), one.clone(), rhs.div(&p.s)));
            }
        }
        let [l, h] = bounds(local.iter().map(|y| p.value(y, &penalty)));
        il = il.add(&l);
        ih = ih.add(&h);
        pairs.push(p);
    }
    let mut points = corners.clone();
    let lines: Vec<_> = lines.into_iter().collect();
    for (i, l) in lines.iter().enumerate() {
        for m in &lines[..i] {
            if let Some((g, b)) = intersection(l, m) {
                if gl <= g && g <= gh && bl <= b && b <= bh {
                    points.insert((g, b));
                }
            }
        }
    }
    let scored: Vec<_> = points
        .iter()
        .map(|v| {
            (
                v,
                pairs
                    .iter()
                    .fold(z.clone(), |acc, p| acc.add(&p.value(&p.truth(v), &penalty))),
            )
        })
        .collect();
    let mut lo = &scored[0];
    let mut hi = lo;
    for pair in &scored[1..] {
        if pair.1 < lo.1 {
            lo = pair;
        }
        if pair.1 > hi.1 {
            hi = pair;
        }
    }
    let witness = |(v, value): &(&Point, Rat)| Witness {
        gain_cf: cf(&v.0),
        offset_cf: cf(&v.1),
        truths_cf: pairs.iter().map(|r| cf(&r.truth(v))).collect(),
        advantage_cf: cf(value),
    };
    let [cl, ch] = bounds(
        scored
            .iter()
            .filter(|(v, _)| corners.contains(*v))
            .map(|(_, x)| x),
    );
    let [el, eh] = bounds(
        scored
            .iter()
            .filter(|(v, _)| v.0 == gl || v.0 == gh || v.1 == bl || v.1 == bh)
            .map(|(_, x)| x),
    );
    debug_assert!(il <= lo.1 && &lo.1 <= el && el <= cl && ch <= eh && eh <= &hi.1 && hi.1 <= ih);
    Ok(Score {
        groups: sizes.len(),
        vertex_count: points.len(),
        coupled_advantage_cf: [cf(&lo.1), cf(&hi.1)],
        independent_advantage_cf: [cf(&il), cf(&ih)],
        corners_advantage_cf: [cf(cl), cf(ch)],
        boundary_advantage_cf: [cf(el), cf(eh)],
        decision: rank(&lo.1, &hi.1),
        witnesses: [witness(lo), witness(hi)],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn b(l: i64, h: i64) -> Band {
        [[l, 1], [h, 1]]
    }
    fn exact(n: i64, d: i64) -> Exact {
        cf(&q([n, d]).unwrap())
    }
    fn row(group: &str, base: [i64; 2], cand: [i64; 2], a: i64, r: i64, s: i64) -> Row {
        Row {
            group: group.to_string(),
            baseline: b(base[0], base[1]),
            candidate: b(cand[0], cand[1]),
            anchor: [a, 1],
            gain_loading: [r, 1],
            offset_loading: [s, 1],
        }
    }
    #[test]
    fn the_interior_flips_the_rank_not_corners_or_even_the_boundary() {
        let rows = [
            row("a", [-1, 1], [0, 0], -2, 1, 0),
            row("b", [-1, 1], [0, 0], 0, 0, 1),
        ];
        let v = compare(b(1, 3), b(-1, 1), [1, 2], &rows).unwrap();
        assert_eq!(v.vertex_count, 9);
        assert_eq!(v.decision, "both_signs");
        assert_eq!(v.corners_advantage_cf, [exact(-2, 1), exact(-2, 1)]);
        assert_eq!(v.boundary_advantage_cf, [exact(-2, 1), exact(0, 1)]);
        assert_eq!(v.coupled_advantage_cf, [exact(-2, 1), exact(2, 1)]);
        assert_eq!(v.witnesses[1].gain_cf, exact(2, 1));
        assert_eq!(v.witnesses[1].offset_cf, exact(0, 1));
        assert_eq!(v.witnesses[1].truths_cf, vec![exact(0, 1); 2]);
    }
    #[test]
    fn rational_oblique_intersection_not_any_axis_endpoint() {
        let mut one = row("g", [-10, 10], [0, 0], 0, 1, 2);
        one.anchor = [-5, 2];
        let two = row("g", [-10, 10], [0, 0], -3, 2, -1);
        let v = compare(b(1, 3), b(-1, 1), [1, 2], &[one, two]).unwrap();
        assert_eq!(v.witnesses[1].gain_cf, exact(17, 10));
        assert_eq!(v.witnesses[1].offset_cf, exact(2, 5));
        assert_eq!(v.witnesses[1].advantage_cf, exact(20, 1));
        assert_eq!(v.witnesses[1].truths_cf, vec![exact(0, 1); 2]);
    }
    #[test]
    fn cancellation_needs_both_arms_on_the_same_truth_and_same_law_across_groups() {
        let rows = [
            row("a", [-2, -1], [1, 2], -2, 1, 1),
            row("b", [1, 2], [-2, -1], -2, 1, 1),
        ];
        let v = compare(b(1, 3), b(-1, 1), [1, 2], &rows).unwrap();
        assert_eq!(v.decision, "tie_only");
        assert_eq!(v.independent_advantage_cf, [exact(-12, 1), exact(12, 1)]);
        assert_eq!(v.coupled_advantage_cf, [exact(0, 1), exact(0, 1)]);
    }
    #[test]
    fn degenerate_domains_and_constant_truths() {
        let rows = [row("a", [-1, 1], [0, 0], 0, 0, 1)];
        let v = compare(b(2, 2), b(-1, 1), [1, 2], &rows).unwrap();
        assert_eq!(v.vertex_count, 3);
        assert_eq!(v.coupled_advantage_cf, v.boundary_advantage_cf);
        assert_eq!(v.coupled_advantage_cf, [exact(-2, 1), exact(2, 1)]);
        let v = compare(b(2, 2), b(1, 1), [1, 2], &rows).unwrap();
        assert_eq!(v.vertex_count, 1);
        assert_eq!(v.decision, "baseline_strict");
        assert!(compare(b(0, 2), b(-1, 1), [1, 2], &rows).is_err());
        let fixed = [row("a", [0, 0], [0, 0], 0, 0, 0)];
        let v = compare(b(1, 2), b(0, 0), [1, 2], &fixed).unwrap();
        assert_eq!(v.vertex_count, 2);
        assert_eq!(v.decision, "tie_only");
    }
    #[test]
    fn exact_integer_grid_oracle_for_oblique_signed_laws_and_unequal_groups() {
        // Integer supports with normal components -1,0,1 intersect on a half-grid:
        // non-zero determinants have magnitude 1 or 2. The reference checks all
        // 45 nodes directly, without any intersection or rational-score code.
        let mut state = 0x151b6e8d_u64;
        let mut draw = |n: u64| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((state >> 33) % n) as i64
        };
        for _ in 0..72 {
            let mut rows = Vec::new();
            let mut design = Vec::new();
            for i in 0..4 {
                let mut base = [draw(7) - 3, draw(7) - 3];
                base.sort();
                let mut cand = [draw(7) - 3, draw(7) - 3];
                cand.sort();
                let (a, r, s) = (draw(5) - 2, draw(3) - 1, draw(3) - 1);
                rows.push(row(if i == 3 { "b" } else { "a" }, base, cand, a, r, s));
                design.push((base, cand, a, r, s));
            }
            let mut grid = vec![];
            let mut local = vec![vec![]; 4];
            for x in 2..=6 {
                for y in -4..=4 {
                    let mut total = 0;
                    for (i, &(u, v, a, r, s)) in design.iter().enumerate() {
                        let t = 2 * a + r * x + s * y;
                        let loss = |p: [i64; 2]| {
                            2 * (p[1] - p[0]) + 4 * (2 * p[0] - t).max(0).max(t - 2 * p[1])
                        };
                        let w = if i == 3 { 3 } else { 1 };
                        let av = w * (loss(u) - loss(v));
                        local[i].push(av);
                        total += av;
                    }
                    grid.push((x, y, total));
                }
            }
            let check = |v: [Exact; 2], f: &dyn Fn(i64, i64) -> bool| {
                let points = grid
                    .iter()
                    .filter(|&&(x, y, _)| f(x, y))
                    .map(|&(_, _, value)| value);
                assert_eq!(
                    v,
                    [
                        exact(points.clone().min().unwrap(), 12),
                        exact(points.max().unwrap(), 12)
                    ]
                );
            };
            let v = compare(b(1, 3), b(-2, 2), [1, 2], &rows).unwrap();
            check(v.coupled_advantage_cf, &|_, _| true);
            check(v.corners_advantage_cf, &|x, y| {
                (x == 2 || x == 6) && (y == -4 || y == 4)
            });
            check(v.boundary_advantage_cf, &|x, y| {
                x == 2 || x == 6 || y == -4 || y == 4
            });
            let il = local.iter().map(|l| l.iter().min().unwrap()).sum();
            let ih = local.iter().map(|l| l.iter().max().unwrap()).sum();
            assert_eq!(v.independent_advantage_cf, [exact(il, 12), exact(ih, 12)]);
        }
    }
}
