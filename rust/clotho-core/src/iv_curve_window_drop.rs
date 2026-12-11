//! Sharp signed threshold event anywhere on a consecutive, ordered knot window.
//! This is a conditional prediction over a declared set, not a slope between samples.
use super::*;

/// The minimax arrangement has n(n-1)/2 affine planes; bound the issued action size.
pub const MAX_WINDOW: usize = 9;

pub struct Bounds {
    pub bounds_cf: [Exact; 2],
    pub decision: &'static str,
}
pub struct Witness {
    pub pair_cf: [Exact; 2],
    pub currents_cf: Vec<Exact>,
}
pub struct Prediction {
    pub joint: Bounds,
    pub independent_knots: Bounds,
    pub edges_cf: Vec<[Exact; 2]>,
    pub joint_witnesses: [Witness; 2],
}

fn signed_bounds(lo: &Rat, hi: &Rat, threshold: &Rat, strict: bool) -> Bounds {
    let decision = if if strict {
        lo > threshold
    } else {
        lo >= threshold
    } {
        "must_hit"
    } else if if strict {
        hi <= threshold
    } else {
        hi < threshold
    } {
        "impossible"
    } else {
        "abstain"
    };
    Bounds {
        bounds_cf: [cf(lo), cf(hi)],
        decision,
    }
}

fn distance(j: usize, i: usize) -> Rat {
    Rat::from_i64((j - i) as i64)
}
fn max_drop(y: &[Rat]) -> Option<Rat> {
    y.windows(2).map(|x| x[0].sub(&x[1])).max()
}

impl Family {
    /// One common (gain,zero) for the whole window and one realizable residual
    /// vector in the explicit product box. Each adjacent difference reuses the
    /// same middle current; independently varying it edge-by-edge is not exact.
    pub fn window_drop(
        &self,
        left: usize,
        right: usize,
        threshold: Fraction,
        strict: bool,
    ) -> Result<Prediction, ErrStr> {
        if left >= right || right >= self.rows.len() || right - left >= MAX_WINDOW {
            return Err("window needs 2..9 consecutive knots");
        }
        let tau = q(threshold)?;
        if tau <= zero() {
            return Err("threshold must be strictly positive");
        }
        let n = right - left + 1;
        let mut lows = Vec::with_capacity(n);
        let mut highs = Vec::with_capacity(n);
        let mut projections = Vec::with_capacity(n);
        for (f, s) in &self.rows[left..=right] {
            let r = s.mul(&self.radius);
            let mut lo = f.clone();
            let mut hi = f.clone();
            lo[0] = lo[0].sub(&r);
            hi[0] = hi[0].add(&r);
            projections.push([self.range(&lo)[0].clone(), self.range(&hi)[1].clone()]);
            lows.push(lo);
            highs.push(hi);
        }
        // Feasibility for D(y) <= d: propagating y_k >= y_{k-1}-d
        // gives lower_i - upper_j <= (j-i)*d for every i<j, sufficient
        // as well as necessary. With fixed theta the minimum is the max of
        // these planes. The knot-wise comparator applies the same identity.
        let mut planes = BTreeSet::new();
        let mut product_lower = None;
        for i in 0..n - 1 {
            for j in i + 1..n {
                let den = distance(j, i);
                let h: Plane = std::array::from_fn(|k| lows[i][k].sub(&highs[j][k]).div(&den));
                planes.insert(h);
                let m = projections[i][0].sub(&projections[j][1]).div(&den);
                if product_lower.as_ref().map_or(true, |v| &m > v) {
                    product_lower = Some(m);
                }
            }
        }
        let product_lower = product_lower.ok_or("missing lower endpoint")?;
        let product_upper = projections
            .windows(2)
            .map(|p| p[0][1].sub(&p[1][0]))
            .max()
            .ok_or("missing upper endpoint")?;
        let mut minimum: Option<(Rat, Point)> = None;
        for f in &planes {
            let mut cell = self.poly.clone();
            for h in &planes {
                if h != f {
                    cell = clip_closed(&cell, &h[1].sub(&f[1]), &h[2].sub(&f[2]), &f[0].sub(&h[0]));
                    if cell.is_empty() {
                        break;
                    }
                }
            }
            for p in cell {
                let d = at(f, &p);
                if minimum.as_ref().map_or(true, |(m, _)| &d < m) {
                    minimum = Some((d, p));
                }
            }
            // Projection relaxation is a certified lower bound.
            if minimum.as_ref().map(|(d, _)| d) == Some(&product_lower) {
                break;
            }
        }
        let (lo, lp) = minimum.ok_or("empty minimax cells")?;
        let mut maximum: Option<(Rat, Point, usize)> = None;
        let mut edges_cf = Vec::with_capacity(n - 1);
        for i in 0..n - 1 {
            let a = std::array::from_fn(|k| lows[i][k].sub(&highs[i + 1][k]));
            let b = std::array::from_fn(|k| highs[i][k].sub(&lows[i + 1][k]));
            let (v, p) = self
                .poly
                .iter()
                .map(|p| (at(&b, p), p))
                .max_by(|x, y| x.0.cmp(&y.0))
                .ok_or("empty prior")?;
            edges_cf.push([cf(&self.range(&a)[0]), cf(&v)]);
            if maximum.as_ref().map_or(true, |(m, _, _)| &v > m) {
                maximum = Some((v, p.clone(), i));
            }
        }
        let (hi, hp, e) = maximum.ok_or("missing maximum")?;
        let mut low_y: Vec<Rat> = Vec::with_capacity(n);
        let mut high_y = Vec::with_capacity(n);
        for i in 0..n {
            let base = at(&lows[i], &lp);
            let x = if i == 0 {
                base
            } else {
                base.max(low_y[i - 1].sub(&lo))
            };
            if x > at(&highs[i], &lp) {
                return Err("unattained minimax witness");
            }
            low_y.push(x);
            high_y.push(at(if i == e { &highs[i] } else { &lows[i] }, &hp));
        }
        if max_drop(&low_y).as_ref() != Some(&lo)
            || max_drop(&high_y).as_ref() != Some(&hi)
            || product_lower > lo
            || lo > hi
            || hi > product_upper
        {
            return Err("invalid extremal witness");
        }
        Ok(Prediction {
            joint: signed_bounds(&lo, &hi, &tau, strict),
            independent_knots: signed_bounds(&product_lower, &product_upper, &tau, strict),
            edges_cf,
            joint_witnesses: [
                Witness {
                    pair_cf: enc(&lp),
                    currents_cf: low_y.iter().map(cf).collect(),
                },
                Witness {
                    pair_cf: enc(&hp),
                    currents_cf: high_y.iter().map(cf).collect(),
                },
            ],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn k(b: i64, g: i64, z: i64, s: i64) -> Knot {
        Knot {
            base: [b, 1],
            gain_loading: [g, 1],
            zero_loading: [z, 1],
            scale: [s, 1],
        }
    }
    fn e(n: i64, d: i64) -> Exact {
        cf(&q([n, d]).unwrap())
    }
    #[test]
    fn staircase_minimax_can_be_strictly_inside_a_two_dimensional_prior() {
        let hull = [
            [[1, 1], [-1, 1]],
            [[3, 1], [-1, 1]],
            [[3, 1], [1, 1]],
            [[1, 1], [1, 1]],
        ];
        // Drops are 1+(g-2), 1+z, 1-(g-2)-z; sum is 3, and the only optimum
        // is g=2,z=0, not a hull vertex or an edge-specific minimum.
        let f = Family::new(
            &hull,
            &[
                k(3, 0, 0, 1),
                k(4, -1, 0, 1),
                k(3, -1, -1, 1),
                k(0, 0, 0, 1),
            ],
            [0, 1],
        )
        .unwrap();
        let v = f.window_drop(0, 3, [1, 1], false).unwrap();
        assert_eq!(v.joint.bounds_cf, [e(1, 1), e(3, 1)]);
        assert_eq!(v.joint_witnesses[0].pair_cf, [e(2, 1), e(0, 1)]);
        assert_eq!(
            v.joint_witnesses[0].currents_cf,
            vec![e(3, 1), e(2, 1), e(1, 1), e(0, 1)]
        );
        assert_eq!(
            v.edges_cf,
            vec![[e(0, 1), e(2, 1)], [e(0, 1), e(2, 1)], [e(-1, 1), e(3, 1)]]
        );
    }
    #[test]
    fn point_and_oblique_line_preserve_shared_witness_and_nonuniform_residual_scales() {
        let f = Family::new(
            &[[[1, 1], [1, 1]], [[2, 1], [0, 1]]],
            &[k(0, 1, 0, 1), k(1, 0, -1, 1)],
            [0, 1],
        )
        .unwrap();
        let v = f.window_drop(0, 1, [1, 1], true).unwrap();
        assert_eq!(v.joint.bounds_cf, [e(1, 1), e(1, 1)]);
        assert_eq!(v.joint.decision, "impossible");
        assert_eq!(v.independent_knots.bounds_cf, [e(0, 1), e(2, 1)]);
        assert_eq!(v.independent_knots.decision, "abstain");
        let f = Family::new(
            &[[[1, 1], [0, 1]]],
            &[k(10, 0, 0, 1), k(10, 0, 0, 4), k(10, 0, 0, 1)],
            [1, 1],
        )
        .unwrap();
        let v = f.window_drop(0, 2, [2, 1], false).unwrap();
        assert_eq!(v.joint.bounds_cf, [e(-1, 1), e(5, 1)]);
        assert_eq!(
            v.joint_witnesses[0].currents_cf,
            vec![e(9, 1), e(10, 1), e(11, 1)]
        );
        assert!(f.window_drop(1, 1, [1, 1], true).is_err());
        assert!(f.window_drop(0, usize::MAX, [1, 1], true).is_err());
        assert!(f.window_drop(0, 2, [0, 1], false).is_err());
    }
}
