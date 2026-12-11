//! Distance of an entire frozen knot vector to one bounded two-factor family.
//! Each knot has its own signed loadings and scale, but every knot uses the
//! same gain and zero. The support is the declared *convex hull*, not its box.
use crate::{
    iv_affine_gain_target::{q, Fraction},
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
    iv_square_lead_coupon::{clip_closed, hull},
};
use std::collections::BTreeSet;

#[path = "iv_paired_gain_area.rs"]
pub mod paired_gain_area;

#[path = "iv_curve_window_drop.rs"]
pub mod window_drop;

pub const MAX_KNOTS: usize = 32;
pub const MAX_VERTICES: usize = 32;
type Point = [Rat; 2];
type Plane = [Rat; 3]; // (constant, gain coefficient, zero coefficient)
type ErrStr = &'static str;

fn zero() -> Rat {
    Rat::from_i64(0)
}
fn neg(x: &Rat) -> Rat {
    zero().sub(x)
}
fn at(f: &Plane, p: &Point) -> Rat {
    f[0].add(&f[1].mul(&p[0])).add(&f[2].mul(&p[1]))
}
fn enc(p: &Point) -> [Exact; 2] {
    [cf(&p[0]), cf(&p[1])]
}
fn within(poly: &[Point], f: &Plane, rhs: &Rat) -> Vec<Point> {
    clip_closed(poly, &f[1], &f[2], &rhs.sub(&f[0]))
}
#[derive(Clone, Copy)]
pub struct Knot {
    pub base: Fraction,
    pub gain_loading: Fraction,
    pub zero_loading: Fraction,
    pub scale: Fraction,
}
pub struct Family {
    poly: Vec<Point>,
    // Signal-valued center plane, positive scale in the same units.
    rows: Vec<(Plane, Rat)>,
    radius: Rat,
}
pub struct Score {
    pub required_radius_cf: Exact,
    pub separate_required_radius_cf: Exact,
    pub optimal_support_cf: Vec<[Exact; 2]>,
    pub issued_support_cf: Vec<[Exact; 2]>,
    pub witness_pair_cf: [Exact; 2],
    pub witness_center_cf: Vec<Exact>,
    pub observed_minus_center_cf: Vec<Exact>,
    pub joint_compatible: bool,
    pub separate_compatible: bool,
}

impl Family {
    pub fn new(support: &[[Fraction; 2]], rows: &[Knot], radius: Fraction) -> Result<Self, ErrStr> {
        if !(1..=MAX_VERTICES).contains(&support.len()) || !(1..=MAX_KNOTS).contains(&rows.len()) {
            return Err("invalid curve or calibration support size");
        }
        let radius = q(radius)?;
        if radius < zero() {
            return Err("radius must be nonnegative");
        }
        let mut points = BTreeSet::new();
        for &[g, z] in support {
            let p = [q(g)?, q(z)?];
            if p[0] <= zero() || !points.insert(p) {
                return Err("gain must be positive and calibration support points distinct");
            }
        }
        let mut rs = Vec::with_capacity(rows.len());
        for k in rows {
            let s = q(k.scale)?;
            if s <= zero() {
                return Err("all registered knot scales must be positive");
            }
            rs.push(([q(k.base)?, q(k.gain_loading)?, q(k.zero_loading)?], s));
        }
        Ok(Self {
            poly: hull(points.into_iter().collect()),
            rows: rs,
            radius,
        })
    }
    pub fn support(&self) -> Vec<[Exact; 2]> {
        self.poly.iter().map(enc).collect()
    }
    fn range(&self, f: &Plane) -> [Rat; 2] {
        let mut a = at(f, &self.poly[0]);
        let mut b = a.clone();
        for p in &self.poly[1..] {
            let v = at(f, p);
            a = a.min(v.clone());
            b = b.max(v);
        }
        [a, b]
    }
    /// Each projection is sharp; their Cartesian product is only a relaxation.
    pub fn projections(&self) -> Vec<[Exact; 2]> {
        self.rows
            .iter()
            .map(|(f, s)| {
                let [a, b] = self.range(f);
                let t = self.radius.mul(s);
                [cf(&a.sub(&t)), cf(&b.add(&t))]
            })
            .collect()
    }
    pub fn score(&self, observed: &[Fraction]) -> Result<Score, ErrStr> {
        if observed.len() != self.rows.len() {
            return Err("held vector does not cover the registered grid");
        }
        let ys = observed
            .iter()
            .map(|&x| q(x))
            .collect::<Result<Vec<_>, _>>()?;
        let mut levels = BTreeSet::new();
        let mut separate = zero();
        for ((f, s), y) in self.rows.iter().zip(&ys) {
            let [lo, hi] = self.range(f);
            separate = separate.max(lo.sub(y).max(y.sub(&hi)).div(s));
            let h = [f[0].sub(y).div(s), f[1].div(s), f[2].div(s)];
            levels.insert([neg(&h[0]), neg(&h[1]), neg(&h[2])]);
            levels.insert(h);
        }
        let levels: Vec<_> = levels.into_iter().collect();
        // On cell C_k where the kth signed residual dominates all others, the
        // objective is a single affine plane. Its minimum over a nonempty
        // closed clipped cell is attained at some vertex, even for a segment
        // or point. Ties are allowed, and the cells cover the whole prior.
        let mut best: Option<Rat> = None;
        for (i, f) in levels.iter().enumerate() {
            let mut cell = self.poly.clone();
            for (j, h) in levels.iter().enumerate() {
                if i == j {
                    continue;
                }
                cell = clip_closed(&cell, &h[1].sub(&f[1]), &h[2].sub(&f[2]), &f[0].sub(&h[0]));
                if cell.is_empty() {
                    break;
                }
            }
            for p in &cell {
                let v = at(f, p);
                if best.as_ref().map_or(true, |b| &v < b) {
                    best = Some(v);
                }
            }
            // Separate score is a certified lower bound, including zero.
            if best.as_ref() == Some(&separate) {
                break;
            }
        }
        let best = best.ok_or("internal error: uncovered closed prior")?;
        let support_at = |r: &Rat| {
            let mut p = self.poly.clone();
            for f in &levels {
                p = within(&p, f, r);
                if p.is_empty() {
                    break;
                }
            }
            p
        };
        let opt = support_at(&best);
        let w = opt.first().ok_or("internal error: unattained minimum")?;
        let issued = if self.radius == best {
            opt.clone()
        } else {
            support_at(&self.radius)
        };
        let centers: Vec<_> = self.rows.iter().map(|(f, _)| at(f, w)).collect();
        Ok(Score {
            required_radius_cf: cf(&best),
            separate_required_radius_cf: cf(&separate),
            optimal_support_cf: opt.iter().map(enc).collect(),
            issued_support_cf: issued.iter().map(enc).collect(),
            witness_pair_cf: enc(w),
            witness_center_cf: centers.iter().map(cf).collect(),
            observed_minus_center_cf: ys
                .iter()
                .zip(&centers)
                .map(|(y, c)| cf(&y.sub(c)))
                .collect(),
            joint_compatible: !issued.is_empty(),
            separate_compatible: separate <= self.radius,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn f(n: i64) -> Fraction {
        [n, 1]
    }
    fn e(n: i64, d: i64) -> Exact {
        cf(&q([n, d]).unwrap())
    }
    fn row(b: i64, g: i64, z: i64, s: i64) -> Knot {
        Knot {
            base: f(b),
            gain_loading: f(g),
            zero_loading: f(z),
            scale: f(s),
        }
    }
    fn square() -> Vec<[Fraction; 2]> {
        vec![[f(1), f(-1)], [f(3), f(-1)], [f(3), f(1)], [f(1), f(1)]]
    }
    #[test]
    fn three_strips_intersect_pairwise_but_need_a_positive_joint_radius_at_an_interior_point() {
        let ks = [row(-2, 1, 0, 1), row(0, 0, 1, 1), row(-2, 1, 1, 1)];
        let y = [f(0), f(0), f(1)];
        for i in 0..3 {
            let j = (i + 1) % 3;
            let s = Family::new(&square(), &[ks[i], ks[j]], f(0))
                .unwrap()
                .score(&[y[i], y[j]])
                .unwrap();
            assert!(s.joint_compatible);
        }
        let s = Family::new(&square(), &ks, f(0))
            .unwrap()
            .score(&y)
            .unwrap();
        assert_eq!(s.required_radius_cf, e(1, 3));
        assert_eq!(s.separate_required_radius_cf, e(0, 1));
        assert_eq!(s.optimal_support_cf, vec![[e(7, 3), e(1, 3)]]);
        assert_eq!(
            s.observed_minus_center_cf,
            vec![e(-1, 3), e(-1, 3), e(1, 3)]
        );
        assert!(s.issued_support_cf.is_empty() && s.separate_compatible && !s.joint_compatible);
        let s = Family::new(&square(), &ks, [1, 3])
            .unwrap()
            .score(&y)
            .unwrap();
        assert!(s.joint_compatible);
        assert_eq!(s.optimal_support_cf, s.issued_support_cf);
    }
    #[test]
    fn coupled_triangular_prior_saturates_oblique_edge_and_unequal_scales_matter() {
        let t = [[f(1), f(0)], [f(2), f(0)], [f(1), f(1)]];
        let k = [row(0, 1, 0, 2), row(0, 0, 1, 1)];
        let y = [f(2), f(1)];
        let s = Family::new(&t, &k, [1, 4]).unwrap().score(&y).unwrap();
        assert_eq!(s.required_radius_cf, e(1, 3));
        assert_eq!(s.optimal_support_cf, vec![[e(4, 3), e(2, 3)]]);
        let mut wrong = t.to_vec();
        wrong.push([f(2), f(1)]);
        let z = Family::new(&wrong, &k, f(0)).unwrap().score(&y).unwrap();
        assert!(z.joint_compatible && s.separate_compatible && !s.joint_compatible);
    }
    #[test]
    fn whole_segment_whole_polygon_singleton_constant_rows_and_tiny_tie_are_not_dropped() {
        let mut t = square();
        t.reverse();
        t.push([f(2), f(0)]);
        let x = Family::new(&t, &[row(0, 0, 0, 2)], f(3)).unwrap();
        let s = x.score(&[f(6)]).unwrap();
        assert_eq!(s.required_radius_cf, e(3, 1));
        assert_eq!(s.optimal_support_cf, x.support());
        assert_eq!(s.issued_support_cf, x.support());
        assert_eq!(x.support().len(), 4);
        let x = Family::new(&square(), &[row(-2, 1, 0, 1)], f(0)).unwrap();
        assert_eq!(
            x.score(&[f(0)]).unwrap().optimal_support_cf,
            vec![[e(2, 1), e(-1, 1)], [e(2, 1), e(1, 1)]]
        );
        let d = 1i64 << 56;
        let x = Family::new(&[[f(1), f(0)]], &[row(0, 1, 1, 1)], f(0)).unwrap();
        let s = x.score(&[[d + 1, d]]).unwrap();
        assert_eq!(s.required_radius_cf, e(1, d));
        assert!(!s.joint_compatible);
        let line = [[f(1), f(0)], [f(2), f(-1)]];
        let x = Family::new(&line, &[row(0, 1, 1, 1)], f(0)).unwrap();
        assert_eq!(x.projections(), vec![[e(1, 1), e(1, 1)]]);
        assert_eq!(x.score(&[f(1)]).unwrap().optimal_support_cf, x.support());
    }
    #[test]
    fn admissible_hull_inputs_and_active_arrays_are_checked() {
        let x = [row(0, 1, 1, 1)];
        assert!(Family::new(&[[f(1), f(0)], [[2, 2], f(0)]], &x, f(0)).is_err());
        assert!(Family::new(&[[f(0), f(0)]], &x, f(0)).is_err());
        assert!(Family::new(&square(), &[row(0, 0, 0, 0)], f(1)).is_err());
        assert!(Family::new(&square(), &x, f(-1)).is_err());
        let z = Family::new(&square(), &x, f(0)).unwrap();
        assert!(z.score(&[]).is_err());
        assert!(z.score(&[[1, 0]]).is_err());
    }
}
