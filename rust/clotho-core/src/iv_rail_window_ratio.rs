//! Sharp mean-read ratio conditional on **one** entire curve satisfying all rails.
//! Hard independent knot errors and a single shared calibration pair are assumed.
use super::*;
use crate::iv_affine_gain_target::{band, Band};

/// Two inclusive, disjoint windows can together generate at most 32 break lines.
pub const MAX_READ_KNOTS: usize = 16;
pub struct Witness {
    pub parameters_cf: [Exact; 2],
    pub curve_cf: Vec<Exact>,
    pub means_cf: [Exact; 2],
}
pub enum ConditionalRatio {
    Empty,
    Nonpositive {
        denominator_cf: [Exact; 2],
        witness: Witness,
    },
    Issued {
        ratio_cf: [Exact; 2],
        denominator_cf: [Exact; 2],
        independent_window_ratio_cf: [Exact; 2],
        witnesses: [Witness; 2],
    },
}
type Window = (usize, usize);
fn inv(f: &Plane) -> Plane {
    std::array::from_fn(|i| neg(&f[i]))
}
fn inside(w: Window, i: usize) -> bool {
    w.0 <= i && i <= w.1
}
fn mean(w: Window, mut value: impl FnMut(usize) -> Rat) -> Rat {
    (w.0..=w.1)
        .fold(zero(), |v, i| v.add(&value(i)))
        .div(&Rat::from_i64((w.1 - w.0 + 1) as i64))
}
/// All vertices of the arrangement inside a closed convex set, including
/// tangencies, endpoint-only cuts and a prior collapsed to a segment or point.
fn candidates(poly: &[Point], lines: &BTreeSet<Plane>) -> BTreeSet<Point> {
    let mut vertices: BTreeSet<_> = poly.iter().cloned().collect();
    let lines: Vec<_> = lines.iter().collect();
    let z = zero();
    for (j, f) in lines.iter().enumerate() {
        let cut = within(&within(poly, f, &z), &inv(f), &z);
        vertices.extend(cut.iter().cloned());
        if let [a, b] = cut.as_slice() {
            for &h in &lines[j + 1..] {
                let va = at(h, a);
                let vb = at(h, b);
                if (va < z && vb > z) || (va > z && vb < z) {
                    let t = va.div(&va.sub(&vb));
                    vertices.insert(std::array::from_fn(|i| a[i].add(&t.mul(&b[i].sub(&a[i])))));
                }
            }
        }
    }
    vertices
}
impl Family {
    /// Projection of closed linear inequalities in (gain, zero, all currents).
    /// For a fixed pair the surviving ranges at the knots remain Cartesian.
    pub fn rail_window_ratio(
        &self,
        windows: [Window; 2],
        rails: &[Band],
    ) -> Result<ConditionalRatio, ErrStr> {
        let [a, b] = windows;
        let n = self.rows.len();
        if rails.len() != n
            || windows.iter().any(|&(l, r)| l > r || r >= n)
            || !(a.1 < b.0 || b.1 < a.0)
            || a.1 - a.0 + b.1 - b.0 + 2 > MAX_READ_KNOTS
        {
            return Err(
                "one rail per knot and two disjoint windows of at most 16 total knots required",
            );
        }
        let bounds = rails
            .iter()
            .map(|r| band(*r))
            .collect::<Result<Vec<_>, _>>()?;
        let e: Vec<Rat> = self.rows.iter().map(|(_, s)| self.radius.mul(s)).collect();
        let mut poly = self.poly.clone();
        let mut breaks = BTreeSet::new();
        for (i, ((f, _), [lo, hi])) in self.rows.iter().zip(&bounds).enumerate() {
            // At least one current survives iff center - e <= hi and center + e >= lo.
            poly = within(&poly, f, &hi.add(&e[i]));
            poly = within(&poly, &inv(f), &e[i].sub(lo));
            if poly.is_empty() {
                return Ok(ConditionalRatio::Empty);
            }
            if (inside(a, i) || inside(b, i)) && (f[1] != zero() || f[2] != zero()) {
                for threshold in [lo.add(&e[i]), hi.sub(&e[i])] {
                    breaks.insert([f[0].sub(&threshold), f[1].clone(), f[2].clone()]);
                }
            }
        }
        let clipped = |p: &Point, i: usize| {
            let c = at(&self.rows[i].0, p);
            [
                bounds[i][0].clone().max(c.sub(&e[i])),
                bounds[i][1].clone().min(c.add(&e[i])),
            ]
        };
        let witness = |p: &Point, side: [usize; 2]| {
            let y: Vec<_> = (0..n)
                .map(|i| {
                    let j = if inside(a, i) {
                        side[0]
                    } else if inside(b, i) {
                        side[1]
                    } else {
                        0
                    };
                    clipped(p, i)[j].clone()
                })
                .collect();
            Witness {
                parameters_cf: enc(p),
                curve_cf: y.iter().map(cf).collect(),
                means_cf: windows.map(|w| cf(&mean(w, |i| y[i].clone()))),
            }
        };
        type RatioEnd = (Rat, Point, [usize; 2]);
        let (mut lower, mut upper): (Option<RatioEnd>, Option<RatioEnd>) = (None, None);
        let mut marginal: Option<[[Rat; 2]; 2]> = None;
        let mut min_den_p: Option<Point> = None;
        for p in candidates(&poly, &breaks) {
            let values: Vec<_> = (0..n).map(|i| clipped(&p, i)).collect();
            let m = windows.map(|w| std::array::from_fn(|s| mean(w, |i| values[i][s].clone())));
            if marginal.as_ref().map_or(true, |x| m[1][0] < x[1][0]) {
                min_den_p = Some(p.clone());
            }
            marginal = Some(match marginal {
                None => m.clone(),
                Some(x) => std::array::from_fn(|j| {
                    [
                        x[j][0].clone().min(m[j][0].clone()),
                        x[j][1].clone().max(m[j][1].clone()),
                    ]
                }),
            });
            // Every nonpositive denominator anywhere forces a HOLD regardless
            // of numerator (including 0/0). No infinite or spurious finite claim.
            if m[1][0] <= zero() {
                continue;
            }
            for i in 0..2 {
                for j in 0..2 {
                    let r = m[0][i].div(&m[1][j]);
                    if lower.as_ref().map_or(true, |x| r < x.0) {
                        lower = Some((r.clone(), p.clone(), [i, j]));
                    }
                    if upper.as_ref().map_or(true, |x| r > x.0) {
                        upper = Some((r, p.clone(), [i, j]));
                    }
                }
            }
        }
        let [nums, dens] = marginal.ok_or("empty rail arrangement")?;
        let db = [cf(&dens[0]), cf(&dens[1])];
        if dens[0] <= zero() {
            return Ok(ConditionalRatio::Nonpositive {
                denominator_cf: db,
                witness: witness(&min_den_p.ok_or("unattained denominator")?, [0, 0]),
            });
        }
        let [low, high] = [
            lower.ok_or("unattained lower ratio")?,
            upper.ok_or("unattained upper ratio")?,
        ];
        let independent = [
            nums[0].div(&dens[0]),
            nums[0].div(&dens[1]),
            nums[1].div(&dens[0]),
            nums[1].div(&dens[1]),
        ];
        Ok(ConditionalRatio::Issued {
            ratio_cf: [cf(&low.0), cf(&high.0)],
            denominator_cf: db,
            independent_window_ratio_cf: [
                cf(independent.iter().min().unwrap()),
                cf(independent.iter().max().unwrap()),
            ],
            witnesses: [witness(&low.1, low.2), witness(&high.1, high.2)],
        })
    }
}
