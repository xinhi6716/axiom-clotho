//! Joint locked rails under one shared gain/zero pair and hard Cartesian residuals.
use super::*;
use crate::iv_affine_gain_target::{band, Band};
pub struct Rail {
    pub status: &'static str,
    pub marginal_possible: bool,
    pub feasible_support_cf: Vec<[Exact; 2]>,
    pub witness_parameters_cf: Option<[Exact; 2]>,
    pub witness_curve_cf: Option<Vec<Exact>>,
}
impl Family {
    pub fn rail_support(&self, rails: &[Band]) -> Result<Rail, ErrStr> {
        if rails.len() != self.rows.len() {
            return Err("one rail band per registered knot required");
        }
        let bounds = rails
            .iter()
            .map(|x| band(*x))
            .collect::<Result<Vec<_>, _>>()?;
        let mut p = self.poly.clone();
        let mut all = true;
        let mut sep = true;
        for ((a, s), [l, u]) in self.rows.iter().zip(&bounds) {
            let e = self.radius.mul(s);
            let [lo, hi] = self.range(a);
            let low = lo.sub(&e);
            let high = hi.add(&e);
            all &= l <= &low && &high <= u;
            sep &= &low <= u && l <= &high;
            let upper = u.add(&e);
            let lower = l.sub(&e);
            p = within(&p, a, &upper);
            let inverse = [neg(&a[0]), neg(&a[1]), neg(&a[2])];
            p = within(&p, &inverse, &neg(&lower));
        }
        let representative = p.first();
        Ok(Rail {
            status: if all {
                "all"
            } else if p.is_empty() {
                "none"
            } else {
                "some"
            },
            marginal_possible: sep,
            feasible_support_cf: p.iter().map(enc).collect(),
            witness_parameters_cf: representative.map(enc),
            witness_curve_cf: representative.map(|p| {
                self.rows
                    .iter()
                    .zip(&bounds)
                    .map(|((a, s), [l, _])| cf(&at(a, p).sub(&self.radius.mul(s)).max(l.clone())))
                    .collect()
            }),
        })
    }
}
