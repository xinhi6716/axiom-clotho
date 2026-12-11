//! Exact pre-acquisition ambiguity of equal-cost timestamp bundles in a finite world set.
use crate::{
    iv_common_decay_contrast::Fraction, iv_forest_rational::Rat, iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};

pub struct World {
    pub timestamps: Vec<Fraction>,
    pub currents: Vec<Fraction>,
}
pub struct Witness {
    pub worlds: [usize; 2],
    pub knot: usize,
    pub origin_error_difference: Option<Exact>,
    pub common_report: Option<Vec<Exact>>,
}
pub struct Outcome {
    pub exact_diameter: Exact,
    pub rectangle_diameter: Exact,
    pub exact_witness: Witness,
    pub marginal_aliased_pairs: usize,
}
pub struct Design {
    pub baseline: Exact,
    pub selected: Option<usize>,
    pub bundles: Vec<Outcome>,
}

fn n(x: i64) -> Rat {
    Rat::from_i64(x)
}
fn q([a, b]: Fraction) -> Result<Rat, &'static str> {
    if b <= 0 {
        return Err("expected positive denominator");
    }
    Ok(n(a).div(&n(b)))
}
fn abs(x: Rat) -> Rat {
    x.clone().max(n(0).sub(&x))
}

/// Only finite preregistered worlds, explicitly no interpolation. Each
/// terminal's difference uses the SAME uncertain reading of the origin.
pub fn choose(
    worlds: &[World],
    origin: usize,
    errors: &[Fraction],
    bundles: &[Vec<usize>],
) -> Result<Design, &'static str> {
    let k = worlds.first().map(|w| w.currents.len()).unwrap_or_default();
    if !(1..=64).contains(&worlds.len())
        || !(2..=96).contains(&k)
        || !(3..=16).contains(&errors.len())
        || origin >= errors.len()
        || !(1..=16).contains(&bundles.len())
    {
        return Err("finite clock bundle dimensions out of range");
    }
    let count = bundles[0].len();
    if !(2..=8).contains(&count)
        || bundles.iter().any(|b| {
            b.len() != count
                || b.iter()
                    .enumerate()
                    .any(|(i, t)| *t <= origin || *t >= errors.len() || b[..i].contains(t))
        })
    {
        return Err("equal-cost distinct future terminals relative to a past origin required");
    }
    let e = errors
        .iter()
        .map(|z| q(*z))
        .collect::<Result<Vec<_>, _>>()?;
    if e.iter().any(|r| *r < n(0)) {
        return Err("negative event error");
    }
    let mut t = vec![];
    let mut y = vec![];
    for w in worlds {
        if w.timestamps.len() != e.len() || w.currents.len() != k {
            return Err("each world requires complete original reference times and signed current");
        }
        let a = w
            .timestamps
            .iter()
            .map(|v| q(*v))
            .collect::<Result<Vec<_>, _>>()?;
        if a.windows(2).any(|x| x[0] >= x[1]) {
            return Err("reference times not in registered order");
        }
        t.push(a.iter().map(|r| r.sub(&a[origin])).collect::<Vec<_>>());
        y.push(
            w.currents
                .iter()
                .map(|v| q(*v))
                .collect::<Result<Vec<_>, _>>()?,
        );
    }
    // Shared current ambiguity for any two whole trajectories, computed once.
    let mut pairs = vec![];
    let mut base = n(0);
    for i in 0..t.len() {
        for j in i + 1..t.len() {
            let mut d = n(0);
            let mut knot = 0;
            for l in 0..k {
                let diff = abs(y[i][l].sub(&y[j][l]));
                if diff > d {
                    d = diff;
                    knot = l;
                }
            }
            base = base.max(d.clone());
            pairs.push((i, j, d, knot));
        }
    }
    let widths = e.iter().map(|r| r.mul(&n(2))).collect::<Vec<_>>();
    let mut best = base.clone();
    let mut selected = None;
    let mut out = vec![];
    for (idx, b) in bundles.iter().enumerate() {
        let mut exact = n(0);
        let mut rect = n(0);
        let mut aliases = 0;
        let mut wit = Witness {
            worlds: [0, 0],
            knot: 0,
            origin_error_difference: Some(cf(&n(0))),
            common_report: Some(b.iter().map(|&s| cf(&t[0][s])).collect()),
        };
        for (i, j, d, knot) in &pairs {
            let mut low = n(0).sub(&widths[origin]);
            let mut high = widths[origin].clone();
            let mut rectangle = true;
            for &s in b {
                let diff = t[*i][s].sub(&t[*j][s]);
                rectangle &= abs(diff.clone()) <= widths[origin].add(&widths[s]);
                low = low.max(diff.sub(&widths[s]));
                high = high.min(diff.add(&widths[s]));
            }
            if rectangle {
                rect = rect.max(d.clone());
            }
            if low > high {
                if rectangle {
                    aliases += 1;
                }
            } else if *d > exact {
                exact = d.clone();
                let half = n(2);
                let d0 = low.add(&high).div(&half);
                let report = b
                    .iter()
                    .map(|&s| cf(&t[*i][s].add(&t[*j][s]).div(&half)))
                    .collect();
                wit = Witness {
                    worlds: [*i, *j],
                    knot: *knot,
                    origin_error_difference: Some(cf(&d0)),
                    common_report: Some(report),
                };
            }
        }
        if exact < best {
            selected = Some(idx);
            best = exact.clone();
        }
        out.push(Outcome {
            exact_diameter: cf(&exact),
            rectangle_diameter: cf(&rect),
            exact_witness: wit,
            marginal_aliased_pairs: aliases,
        });
    }
    Ok(Design {
        baseline: cf(&base),
        selected,
        bundles: out,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn w(a: i64, b: i64, c: i64) -> World {
        World {
            timestamps: vec![[0, 1], [a, 1], [b, 1]],
            currents: vec![[0, 1], [c, 1]],
        }
    }
    #[test]
    fn opposite_terminal_shifts_have_no_common_origin_error() {
        let p = choose(
            &[w(2, 6, 0), w(4, 5, 10)],
            0,
            &[[1, 1], [0, 1], [0, 1]],
            &[vec![1, 2]],
        )
        .unwrap();
        assert_eq!(p.baseline, cf(&n(10)));
        assert_eq!(p.bundles[0].exact_diameter, cf(&n(0)));
        assert_eq!(p.bundles[0].rectangle_diameter, cf(&n(10)));
        assert_eq!(p.bundles[0].marginal_aliased_pairs, 1);
        assert_eq!(p.selected, Some(0));
    }
    #[test]
    fn same_translation_at_boundary_is_not_removed() {
        let p = choose(
            &[w(2, 6, 0), w(4, 8, 10)],
            0,
            &[[1, 1], [0, 1], [0, 1]],
            &[vec![1, 2]],
        )
        .unwrap();
        assert_eq!(p.selected, None);
        assert_eq!(p.bundles[0].exact_diameter, cf(&n(10)));
        assert_eq!(
            p.bundles[0].exact_witness.origin_error_difference,
            Some(cf(&n(-2)))
        );
        assert_eq!(
            p.bundles[0].exact_witness.common_report,
            Some(vec![cf(&n(3)), cf(&n(7))])
        );
        assert!(choose(
            &[w(2, 6, 0), w(4, 4, 10)],
            0,
            &[[1, 1], [0, 1], [0, 1]],
            &[vec![1, 2]]
        )
        .is_err());
    }
}
