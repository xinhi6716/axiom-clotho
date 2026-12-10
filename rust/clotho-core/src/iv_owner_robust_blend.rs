//! Convex two-arm blend optimized against the worst training physical owner.
use crate::iv_forest_rational::Rat;
use crate::iv_short_clock_moments::Exact;
use crate::iv_square_joint_exact_triplet::cf;

type Line = (Rat, Rat); // intercept, slope
fn n(i: i64) -> Rat {
    Rat::from_i64(i)
}
fn finite<const N: usize>(x: [f64; N]) -> Result<[Rat; N], &'static str> {
    if x.iter().any(|f| !f.is_finite()) {
        return Err("nonfinite blend data");
    }
    Ok(x.map(Rat::from_f64))
}
fn at((a, b): &Line, w: &Rat) -> Rat {
    a.add(&b.mul(w))
}
fn loss(xs: &[Vec<Line>], offsets: &[Rat], w: &Rat) -> Rat {
    xs.iter()
        .zip(offsets)
        .map(|(g, offset)| {
            g.iter()
                .fold(n(0), |s, l| {
                    let e = at(l, w);
                    s.add(&e.clone().max(n(0).sub(&e)))
                })
                .div(&n(g.len() as i64))
                .add(offset)
        })
        .max()
        .unwrap()
}
#[derive(Debug)]
pub struct RobustBlend {
    pub weight: Exact,
    pub full_optimal: [Exact; 2],
    pub worst_train_mae: Exact,
    pub endpoints_worst_train_mae: [Exact; 2],
}
/// Rows are [arm_a, arm_b, observed], grouped by distinct whole owners.
pub fn fit(groups: &[Vec<[f64; 3]>]) -> Result<RobustBlend, &'static str> {
    roster(groups)?;
    let xs: Vec<Vec<Line>> = groups
        .iter()
        .map(|g| {
            g.iter()
                .map(|v| {
                    let [a, b, y] = finite(*v)?;
                    Ok((b.sub(&y), a.sub(&b)))
                })
                .collect::<Result<_, &'static str>>()
        })
        .collect::<Result<_, _>>()?;
    let offsets = vec![n(0); xs.len()];
    let (best, span) = optimize(&xs, &offsets);
    Ok(report(&xs, &offsets, best, span))
}
fn roster<T>(groups: &[Vec<T>]) -> Result<(), &'static str> {
    if groups.len() < 2
        || groups.len() > 12
        || groups.iter().any(|g| g.is_empty())
        || groups.iter().map(Vec::len).sum::<usize>() > 192
    {
        return Err("require 2–12 whole owners, each with rows, max 192 rows");
    }
    Ok(())
}
#[derive(Debug)]
pub struct BandedBlend {
    pub hard: RobustBlend,
    pub midpoint_weight: Exact,
    pub midpoint_weight_worst_true_mae: Exact,
}
/// Rows are [arm_a, arm_b, truth_lo, truth_hi]. Hard truth coordinates vary
/// independently inside their closed bands. At fixed w the extreme absolute
/// error is abs(pred-midpoint)+radius, so the optimization remains exact.
pub fn fit_bands(groups: &[Vec<[f64; 4]>]) -> Result<BandedBlend, &'static str> {
    roster(groups)?;
    let mut xs = Vec::new();
    let mut offsets = Vec::new();
    for g in groups {
        let mut lines = Vec::new();
        let mut radius = n(0);
        for v in g {
            let [a, b, lo, hi] = finite(*v)?;
            if lo > hi {
                return Err("descending closed truth band");
            }
            let mid = lo.add(&hi).div(&n(2));
            radius = radius.add(&hi.sub(&lo).div(&n(2)));
            lines.push((b.sub(&mid), a.sub(&b)));
        }
        offsets.push(radius.div(&n(g.len() as i64)));
        xs.push(lines);
    }
    let (best, span) = optimize(&xs, &offsets);
    let zeros = vec![n(0); xs.len()];
    let (_, m) = optimize(&xs, &zeros);
    let midpoint = m[0].add(&m[1]).div(&n(2));
    Ok(BandedBlend {
        hard: report(&xs, &offsets, best, span),
        midpoint_weight: cf(&midpoint),
        midpoint_weight_worst_true_mae: cf(&loss(&xs, &offsets, &midpoint)),
    })
}
fn optimize(xs: &[Vec<Line>], offsets: &[Rat]) -> (Rat, [Rat; 2]) {
    let (zero, one) = (n(0), n(1));
    let mut knots = vec![zero.clone(), one.clone()];
    for (a, b) in xs.iter().flatten() {
        if b != &zero {
            let root = zero.sub(a).div(b);
            if root > zero && root < one {
                knots.push(root);
            }
        }
    }
    knots.sort();
    knots.dedup();
    let (mut left, mut right) = (zero.clone(), zero.clone());
    let mut best = loss(xs, offsets, &zero);
    let mut update = |w: &Rat, v: Rat| {
        if v < best {
            best = v;
            left = w.clone();
            right = w.clone();
        } else if v == best {
            left = left.clone().min(w.clone());
            right = right.clone().max(w.clone());
        }
    };
    for window in knots.windows(2) {
        let (l, h) = (&window[0], &window[1]);
        let m = l.add(h).div(&n(2));
        let lines: Vec<Line> = xs
            .iter()
            .zip(offsets)
            .map(|(g, offset)| {
                let (a, b) = g.iter().fold((n(0), n(0)), |(s, t), k| {
                    if at(k, &m) < zero {
                        (s.sub(&k.0), t.sub(&k.1))
                    } else {
                        (s.add(&k.0), t.add(&k.1))
                    }
                });
                let size = n(g.len() as i64);
                (a.div(&size).add(offset), b.div(&size))
            })
            .collect();
        let upper = |w: &Rat| lines.iter().map(|g| at(g, w)).max().unwrap();
        update(h, upper(h));
        for (i, (a, b)) in lines.iter().enumerate() {
            for (c, d) in &lines[..i] {
                if b != d {
                    let cross = c.sub(a).div(&b.sub(d));
                    if *l < cross && cross < *h {
                        update(&cross, upper(&cross));
                    }
                }
            }
        }
    }
    (best, [left, right])
}
fn report(xs: &[Vec<Line>], offsets: &[Rat], best: Rat, [left, right]: [Rat; 2]) -> RobustBlend {
    RobustBlend {
        weight: cf(&left.add(&right).div(&n(2))),
        full_optimal: [cf(&left), cf(&right)],
        worst_train_mae: cf(&best),
        endpoints_worst_train_mae: [cf(&loss(xs, offsets, &n(1))), cf(&loss(xs, offsets, &n(0)))],
    }
}

/// Inference consumes the canonical fraction for a weight, never labels/groups.
pub fn predict(weight: &Exact, arms: [f64; 2]) -> Result<(Exact, [Option<f64>; 2]), &'static str> {
    let (zero, one) = (n(0), n(1));
    let terms = &weight.1;
    if weight.0
        || terms.is_empty()
        || terms.len() > 4096
        || terms.iter().map(String::len).sum::<usize>() > 8192
        || terms.iter().enumerate().any(|(i, s)| {
            s.is_empty()
                || s.len() > 4096
                || (s.starts_with('0') && (i > 0 || s.len() != 1))
                || !s.bytes().all(|b| matches!(b, b'0' | b'1'))
        })
    {
        return Err("malformed binary continued fraction");
    }
    let mut value = zero.clone();
    for (i, s) in terms.iter().rev().enumerate() {
        let digit = s.bytes().fold(zero.clone(), |p, b| {
            p.add(&p).add(if b == b'1' { &one } else { &zero })
        });
        value = if i == 0 {
            digit
        } else {
            digit.add(&one.div(&value))
        };
    }
    if value > one || &cf(&value) != weight {
        return Err("weight must be canonical and in [0,1]");
    }
    apply_weight(&value, arms)
}

// Share the exact interpolation with callers that validated a frozen weight once.
pub(crate) fn apply_weight(
    value: &Rat,
    arms: [f64; 2],
) -> Result<(Exact, [Option<f64>; 2]), &'static str> {
    let [a, b] = finite(arms)?;
    let p = b.add(&value.mul(&a.sub(&b)));
    Ok((cf(&p), p.bracket()))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn complete_owner_worst_differs_from_pooling() {
        let b = fit(&[vec![[0., 1., 0.]; 9], vec![[3., 0., 0.]]]).unwrap();
        let q = |a, b| cf(&n(a).div(&n(b)));
        assert_eq!(b.weight, q(1, 4));
        assert_eq!(b.worst_train_mae, q(3, 4));
        assert_eq!(b.endpoints_worst_train_mae, [q(3, 1), q(1, 1)]);
        assert_eq!(predict(&b.weight, [3., -1.]).unwrap().0, q(0, 1));
    }
    #[test]
    fn complete_flat_optimum_and_internal_kink() {
        let q = |a, b| cf(&n(a).div(&n(b)));
        let b = fit(&[vec![[1., 1., 0.]], vec![[0., 0., 0.]]]).unwrap();
        assert_eq!(b.full_optimal, [q(0, 1), q(1, 1)]);
        assert_eq!(b.weight, q(1, 2));
        let b = fit(&[vec![[4., 0., 3.]], vec![[0., 0., 0.]]]).unwrap();
        assert_eq!(b.weight, q(3, 4));
        assert_eq!(b.worst_train_mae, q(0, 1));
    }
    #[test]
    fn refuses_malformed_weight_or_owner_rosters() {
        assert!(fit(&[vec![[0., 0., 0.]], vec![]]).is_err());
        assert!(predict(&(false, vec!["0".into(), "0".into()]), [0., 0.]).is_err());
        assert!(predict(&(false, vec!["10".into()]), [0., 0.]).is_err());
        assert!(predict(&(false, vec!["1".into()]), [f64::INFINITY, 0.]).is_err());
    }
}

#[cfg(test)]
mod band_tests {
    use super::*;
    #[test]
    fn distinct_midpoint_and_hard_minimax_with_same_truth_bands() {
        let p = fit_bands(&[vec![[0., 1., -0.5, 0.5]; 9], vec![[3., 0., 0., 0.]]]).unwrap();
        let f = |a, b| cf(&n(a).div(&n(b)));
        assert_eq!(p.hard.weight, f(3, 8));
        assert_eq!(p.hard.worst_train_mae, f(9, 8));
        assert_eq!(p.midpoint_weight, f(1, 4));
        assert_eq!(p.midpoint_weight_worst_true_mae, f(5, 4));
    }
    #[test]
    fn point_collapse_and_invalid_restore() {
        let bands = fit_bands(&[vec![[0., 1., 0., 0.]; 9], vec![[3., 0., 0., 0.]]]).unwrap();
        let point = fit(&[vec![[0., 1., 0.]; 9], vec![[3., 0., 0.]]]).unwrap();
        assert_eq!(point.weight, bands.hard.weight);
        assert_eq!(point.full_optimal, bands.hard.full_optimal);
        assert_eq!(point.worst_train_mae, bands.midpoint_weight_worst_true_mae);
        assert!(fit_bands(&[vec![[0., 1., 1., 0.]], vec![[3., 0., 0., 0.]]]).is_err());
    }
}
