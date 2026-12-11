//! Sharp ratio of disjoint frozen read windows under one joint curve family.
use super::*;
pub struct Ratio {
    pub ratio_cf: [Exact; 2],
    pub separate_cf: [Exact; 2],
    pub denominator_cf: [Exact; 2],
    pub witnesses_cf: Vec<([Exact; 2], [Exact; 2])>,
}
impl Family {
    pub fn window_read_ratio(&self, windows: [(usize, usize); 2]) -> Result<Option<Ratio>, ErrStr> {
        let [a, b] = windows;
        let n = self.rows.len();
        if [a, b].iter().any(|&(l, r)| l > r || r >= n) || !(a.1 < b.0 || b.1 < a.0) {
            return Err("two nonempty disjoint inclusive windows required");
        }
        let mean = |(l, r): (usize, usize)| {
            let count = Rat::from_i64((r - l + 1) as i64);
            let mut c = [zero(), zero(), zero()];
            let mut e = zero();
            for (p, s) in &self.rows[l..=r] {
                for j in 0..3 {
                    c[j] = c[j].add(&p[j]);
                }
                e = e.add(&self.radius.mul(s));
            }
            (c.map(|v| v.div(&count)), e.div(&count))
        };
        let (num, en) = mean(a);
        let (den, ed) = mean(b);
        let [dl, du] = self.range(&den);
        let dl = dl.sub(&ed);
        let du = du.add(&ed);
        if dl <= zero() {
            return Ok(None);
        }
        let mut lo: Option<(Rat, Point, [Rat; 2])> = None;
        let mut hi = lo.clone();
        for p in &self.poly {
            let n = at(&num, p);
            let d = at(&den, p);
            for x in [n.sub(&en), n.add(&en)] {
                for y in [d.sub(&ed), d.add(&ed)] {
                    let r = x.div(&y);
                    if lo.as_ref().map_or(true, |v| r < v.0) {
                        lo = Some((r.clone(), p.clone(), [x.clone(), y.clone()]));
                    }
                    if hi.as_ref().map_or(true, |v| r > v.0) {
                        hi = Some((r, p.clone(), [x.clone(), y]));
                    }
                }
            }
        }
        let [nl, nu] = self.range(&num);
        let nl = nl.sub(&en);
        let nu = nu.add(&en);
        let values = [nl.div(&dl), nl.div(&du), nu.div(&dl), nu.div(&du)];
        let (l, p, x) = lo.expect("nonempty hull");
        let (h, q, y) = hi.expect("nonempty hull");
        Ok(Some(Ratio {
            ratio_cf: [cf(&l), cf(&h)],
            separate_cf: [
                cf(values.iter().min().unwrap()),
                cf(values.iter().max().unwrap()),
            ],
            denominator_cf: [cf(&dl), cf(&du)],
            witnesses_cf: vec![(enc(&p), x.map(|v| cf(&v))), (enc(&q), y.map(|v| cf(&v)))],
        }))
    }
}
