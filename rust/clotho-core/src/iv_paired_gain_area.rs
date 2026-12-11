//! Exact candidate-history minus reference-history signed polygonal I–V area.
//! This projects a single shared calibration, not one extremum per history.
use super::*;

pub struct PairedAreaWitness {
    pub pair_cf: [Exact; 2],
    pub h1_currents_cf: Vec<Exact>,
    pub h2_currents_cf: Vec<Exact>,
    pub contrast_cf: Exact,
}
pub struct PairedArea {
    pub weights_v_cf: Vec<Exact>,
    pub shared_bounds_cf: [Exact; 2],
    pub separate_gain_zero_bounds_cf: [Exact; 2],
    pub sign: &'static str,
    pub joint_witnesses: [PairedAreaWitness; 2],
}
impl Family {
    /// Closed polygonal line integral, counting each actual signed edge once.
    /// Branch identifiers must be contiguous 0..B; a transition is an explicit
    /// paired turning sample at equal bias. Separate residual coordinates at a
    /// turn are allowed: a vertical edge has zero dV. No segment is imputed.
    pub fn paired_gain_area(
        &self,
        other: &Family,
        branch_bias_uv: &[(usize, i64)],
    ) -> Result<PairedArea, &'static str> {
        let n = self.rows.len();
        if !(4..=MAX_KNOTS).contains(&n)
            || other.rows.len() != n
            || branch_bias_uv.len() != n
            || self.poly != other.poly
        {
            return Err("paired histories need equal canonical positive transfer support and complete lengths");
        }
        let g = branch_bias_uv;
        if g[0].0 != 0
            || g[0].1 != g[n - 1].1
            || !g.iter().any(|p| p.1 < 0)
            || !g.iter().any(|p| p.1 > 0)
        {
            return Err("paired signed trajectory must close at a measured common bias");
        }
        let mut weights = vec![zero(); n];
        let den = Rat::from_i64(2_000_000); // half each edge length, microvolt -> volt
        let mut run_dir = None;
        let mut orientations = Vec::new();
        for i in 1..n {
            let (b, v) = g[i - 1];
            let (b2, w) = g[i];
            if b != b2 {
                if b.checked_add(1) != Some(b2) || v != w {
                    return Err(
                        "branch transition must share its actual turning bias; no gap bridging",
                    );
                }
                orientations.push(
                    run_dir
                        .take()
                        .ok_or("each branch needs an actual voltage edge")?,
                );
                continue;
            }
            let dir = w.cmp(&v);
            if dir == std::cmp::Ordering::Equal || run_dir.map_or(false, |d| d != dir) {
                return Err("branch must be strictly monotone in acquisition order");
            }
            run_dir = Some(dir);
            // Difference inside Rat, not machine-sized i64 subtraction.
            let half_dv = Rat::from_i64(w).sub(&Rat::from_i64(v)).div(&den);
            weights[i - 1] = weights[i - 1].add(&half_dv);
            weights[i] = weights[i].add(&half_dv);
        }
        orientations.push(run_dir.ok_or("last branch needs an actual voltage edge")?);
        // The acquisition seam need not be an extremum (0 -> +V -> -V -> 0).
        // Two labels may also split one monotone leg at zero. Both are valid
        // only with explicit equal-bias transitions and signed return travel.
        if !orientations.contains(&std::cmp::Ordering::Less)
            || !orientations.contains(&std::cmp::Ordering::Greater)
        {
            return Err("closed trajectory needs both increasing and decreasing measured branches");
        }
        let reduce = |family: &Family| {
            let mut c = [zero(), zero(), zero()];
            let mut r = zero();
            for ((pl, scale), w) in family.rows.iter().zip(&weights) {
                for j in 0..3 {
                    c[j] = c[j].add(&pl[j].mul(w));
                }
                let aw = if w < &zero() { neg(w) } else { w.clone() };
                r = r.add(&aw.mul(scale).mul(&family.radius));
            }
            (c, r)
        };
        let (c1, r1) = reduce(self);
        let (c2, r2) = reduce(other);
        let diff = [c2[0].sub(&c1[0]), c2[1].sub(&c1[1]), c2[2].sub(&c1[2])];
        let rad = r1.add(&r2);
        let mut lo = 0;
        let mut hi = 0;
        for (i, p) in self.poly.iter().enumerate().skip(1) {
            let v = at(&diff, p);
            if v < at(&diff, &self.poly[lo]) {
                lo = i;
            }
            if v > at(&diff, &self.poly[hi]) {
                hi = i;
            }
        }
        let lower = at(&diff, &self.poly[lo]).sub(&rad);
        let upper = at(&diff, &self.poly[hi]).add(&rad);
        let [l1, h1] = self.range(&c1);
        let [l2, h2] = other.range(&c2);
        let witness = |i: usize, upper_endpoint: bool| {
            let p = &self.poly[i];
            let mut d = zero();
            let mut a = Vec::with_capacity(n);
            let mut b = Vec::with_capacity(n);
            for (((f1, s1), (f2, s2)), w) in self.rows.iter().zip(&other.rows).zip(&weights) {
                let s = if w == &zero() {
                    zero()
                } else if (w > &zero()) == upper_endpoint {
                    Rat::from_i64(1)
                } else {
                    Rat::from_i64(-1)
                };
                let i1 = at(f1, p).sub(&s.mul(&self.radius).mul(s1));
                let i2 = at(f2, p).add(&s.mul(&other.radius).mul(s2));
                d = d.add(&i2.sub(&i1).mul(w));
                a.push(cf(&i1));
                b.push(cf(&i2));
            }
            PairedAreaWitness {
                pair_cf: enc(p),
                h1_currents_cf: a,
                h2_currents_cf: b,
                contrast_cf: cf(&d),
            }
        };
        let sign = if lower > zero() {
            "strictly_positive"
        } else if upper < zero() {
            "strictly_negative"
        } else if lower == zero() && upper == zero() {
            "exactly_zero"
        } else {
            "zero_not_excluded"
        };
        Ok(PairedArea {
            weights_v_cf: weights.iter().map(cf).collect(),
            shared_bounds_cf: [cf(&lower), cf(&upper)],
            separate_gain_zero_bounds_cf: [cf(&l2.sub(&h1).sub(&rad)), cf(&h2.sub(&l1).add(&rad))],
            sign,
            joint_witnesses: [witness(lo, false), witness(hi, true)],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn e(n: i64, d: i64) -> Exact {
        cf(&q([n, d]).unwrap())
    }
    fn row(base: i64, gain: i64, zero_: i64, scale: i64) -> Knot {
        Knot {
            base: [base, 1],
            gain_loading: [gain, 1],
            zero_loading: [zero_, 1],
            scale: [scale, 1],
        }
    }
    fn t() -> Vec<[Fraction; 2]> {
        vec![[[1, 1], [0, 1]], [[2, 1], [0, 1]], [[1, 1], [1, 1]]]
    }
    #[test]
    fn triangular_support_and_correlated_loadings_tighten_scalar_with_witnesses() {
        // A diagonal obstruction: g + z <= 2 in the triangle, not 3.
        let a = [
            row(0, 3, 0, 1),
            row(0, 3, 0, 1),
            row(0, 0, 0, 1),
            row(0, 0, 0, 1),
        ];
        let b = [
            row(0, 4, 1, 1),
            row(0, 4, 1, 2),
            row(0, 0, 0, 1),
            row(0, 0, 0, 1),
        ];
        let grids = [(0, -500000), (0, 500000), (1, 500000), (1, -500000)];
        let fa = Family::new(&t(), &a, [0, 1]).unwrap();
        let fb = Family::new(&t(), &b, [1, 5]).unwrap();
        let ar = fa.paired_gain_area(&fb, &grids).unwrap();
        // b residual budget (1+2+1+1)/2/5 = 1/2.
        assert_eq!(ar.shared_bounds_cf, [e(1, 2), e(5, 2)]);
        assert_eq!(ar.separate_gain_zero_bounds_cf, [e(-5, 2), e(11, 2)]);
        assert_eq!(ar.sign, "strictly_positive");
        assert_eq!(ar.joint_witnesses[0].contrast_cf, ar.shared_bounds_cf[0]);
        assert_eq!(ar.joint_witnesses[1].contrast_cf, ar.shared_bounds_cf[1]);
        let rev = fb.paired_gain_area(&fa, &grids).unwrap();
        assert_eq!(rev.shared_bounds_cf, [e(-5, 2), e(-1, 2)]);
        assert_eq!(rev.sign, "strictly_negative");
    }
    #[test]
    fn explicit_seam_monotone_splits_negative_rational_span_and_open_joins() {
        let grid = [
            (0, 0),
            (0, 100),
            (1, 100),
            (1, 0),
            (2, 0),
            (2, -100),
            (3, -100),
            (3, 0),
        ];
        let rowset = [row(1, 2, 1, 1); 8];
        let a = Family::new(&t(), &rowset, [0, 1]).unwrap();
        let v = a.paired_gain_area(&a, &grid).unwrap();
        assert_eq!(v.sign, "exactly_zero");
        assert_eq!(v.weights_v_cf[0], e(1, 20000));
        let mut skipped = grid;
        skipped[4].1 = -1;
        assert!(a.paired_gain_area(&a, &skipped).is_err());
        let mut unclosed = grid;
        unclosed[7].1 = 1;
        assert!(a.paired_gain_area(&a, &unclosed).is_err());
        let singleton = [[[1, 1], [0, 1]]];
        assert!(a
            .paired_gain_area(&Family::new(&singleton, &rowset, [0, 1]).unwrap(), &grid)
            .is_err());
    }
    #[test]
    fn full_i64_bias_interval_no_sub_overflow_and_constant_zero_cancels() {
        let g = [(0, i64::MIN), (0, i64::MAX), (1, i64::MAX), (1, i64::MIN)];
        let a = Family::new(&t(), &[row(0, 0, 3, 1); 4], [0, 1]).unwrap();
        let b = Family::new(&t(), &[row(2, 0, -71, 1); 4], [0, 1]).unwrap();
        let v = a.paired_gain_area(&b, &g).unwrap();
        assert_eq!(v.sign, "exactly_zero");
        assert_eq!(v.separate_gain_zero_bounds_cf, [e(0, 1), e(0, 1)]);
    }
}
