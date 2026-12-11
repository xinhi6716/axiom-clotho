//! Whole-owner out-of-fold selection of one global, preregistered branch shrinkage.
//! All heads, target transforms and feature scalers are fit *without* the validation
//! owner in every fold. Input rows are already registered, owner-mean signed curves.
use crate::{
    iv_branch_residual_basis::{Block, FrozenBasis},
    iv_complete_grid_ridge::Model,
    iv_forest_rational::Rat,
    iv_joint_forecast_calibration::decode_cf,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};
use std::error::Error;

pub const MAX_OOF_OWNERS: usize = 48;
const MAX_CANDIDATES: usize = 9;
#[derive(Clone, Debug)]
pub struct Config {
    bases: Vec<(u32, FrozenBasis)>,
    left: usize,
    threshold: Rat,
    protected: bool,
}
#[derive(Debug, Clone)]
pub struct Candidate {
    pub shrink_ppm: u32,
    pub new_misses: usize,
    pub misses: usize,
    pub false_alarms: usize,
    pub sse_cf: Exact,
    pub eligible: bool,
}
#[derive(Debug)]
pub struct Evidence {
    pub selected: u32,
    pub positive_owners: usize,
    pub cv: Vec<Candidate>,
}
impl Config {
    /// Consecutive (end-exclusive, degree) blocks; every candidate uses the
    /// same partition. The drop is a +current difference in acquisition order.
    pub fn register(
        grid: &[(&str, i64)],
        blocks: &[(usize, u8)],
        ppm: &[u32],
        left: usize,
        threshold: f64,
        protect_direct_hits: bool,
    ) -> Result<Self, &'static str> {
        if grid.len() < 2
            || grid.len() > 64
            || !(2..=MAX_CANDIDATES).contains(&ppm.len())
            || ppm.first() != Some(&0)
            || ppm.last() != Some(&1_000_000)
            || ppm.windows(2).any(|w| w[0] >= w[1])
            || left >= grid.len() - 1
            || grid[left].0 != grid[left + 1].0
            || grid[left].1.signum() != grid[left + 1].1.signum()
            || !threshold.is_finite()
            || threshold <= 0.
        {
            return Err("invalid OOF grid, candidate menu or adjacent drop");
        }
        let mut bases = Vec::new();
        for &a in ppm {
            let bs: Vec<_> = blocks
                .iter()
                .map(|&(end, degree)| Block {
                    end,
                    degree,
                    shrink_ppm: a,
                })
                .collect();
            bases.push((a, FrozenBasis::register(grid, &bs)?));
        }
        Ok(Self {
            bases,
            left,
            threshold: Rat::from_f64(threshold),
            protected: protect_direct_hits,
        })
    }
    pub fn curve(&self, direct: &[f64], ppm: u32) -> Result<Vec<f64>, &'static str> {
        self.bases
            .iter()
            .find(|x| x.0 == ppm)
            .ok_or("unregistered OOF shrink")?
            .1
            .apply(direct)
    }
    pub fn drop_hit(&self, curve: &[f64]) -> Result<bool, &'static str> {
        let p = curve
            .get(self.left..=self.left + 1)
            .ok_or("missing adjacent knot")?;
        if !p[0].is_finite() || !p[1].is_finite() {
            return Err("nonfinite drop current");
        }
        Ok(Rat::from_f64(p[0]).sub(&Rat::from_f64(p[1])) >= self.threshold)
    }

    /// All owners and knots have the same weight. Any failed fold invalidates
    /// the comparison: difficult owners are never silently dropped.
    pub fn select(
        &self,
        x: &[Vec<f64>],
        y: &[Vec<f64>],
        alpha: f64,
    ) -> Result<Evidence, Box<dyn Error>> {
        let n = x.len();
        if !(3..=MAX_OOF_OWNERS).contains(&n) || y.len() != n || x[0].len() > 8 {
            return Err("OOF Ridge needs 3..48 owners and at most eight features".into());
        }
        let mut losses = vec![Rat::from_i64(0); self.bases.len()];
        let mut counts = vec![[0usize; 3]; self.bases.len()];
        let mut positive = 0;
        for i in 0..n {
            let xx: Vec<_> = x
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, r)| r.clone())
                .collect();
            let yy: Vec<_> = y
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, r)| r.clone())
                .collect();
            let direct = Model::fit(&xx, &yy, alpha)?.predict(&x[i])?;
            if direct.len() != y[i].len() || y[i].iter().any(|v| !v.is_finite()) {
                return Err("invalid OOF target curve".into());
            }
            let real = self.drop_hit(&y[i])?;
            let direct_hit = self.drop_hit(&direct)?;
            positive += usize::from(real);
            for (j, (_, b)) in self.bases.iter().enumerate() {
                let p = b.apply(&direct)?;
                let hit = self.drop_hit(&p)?;
                counts[j][0] += usize::from(real && direct_hit && !hit);
                counts[j][1] += usize::from(real && !hit);
                counts[j][2] += usize::from(!real && hit);
                for (v, w) in p.iter().zip(&y[i]) {
                    let delta = Rat::from_f64(*v).sub(&Rat::from_f64(*w));
                    losses[j] = losses[j].add(&delta.mul(&delta));
                }
            }
        }
        let mut best = 0;
        let mut cv = Vec::new();
        for (i, (ppm, _)) in self.bases.iter().enumerate() {
            let [new_misses, misses, false_alarms] = counts[i];
            let eligible = !self.protected || new_misses == 0;
            if eligible && losses[i] < losses[best] {
                best = i;
            }
            cv.push(Candidate {
                shrink_ppm: *ppm,
                new_misses,
                misses,
                false_alarms,
                sse_cf: cf(&losses[i]),
                eligible,
            });
        }
        let e = Evidence {
            selected: self.bases[best].0,
            positive_owners: positive,
            cv,
        };
        self.check(n, &e)?;
        Ok(e)
    }

    /// Validate a row-free selection receipt and its exact tie-break. This is
    /// an internal-consistency check, not proof of the provenance of a file.
    pub fn check(&self, n: usize, e: &Evidence) -> Result<(), &'static str> {
        if !(3..=MAX_OOF_OWNERS).contains(&n)
            || e.positive_owners > n
            || e.cv.len() != self.bases.len()
        {
            return Err("invalid OOF count or receipt width");
        }
        let mut best: Option<(Rat, u32)> = None;
        let positive = e.positive_owners;
        let first = e.cv[0].misses;
        if first > positive || e.cv[0].new_misses != 0 {
            return Err("invalid direct OOF counts");
        }
        for (c, (a, _)) in e.cv.iter().zip(&self.bases) {
            if c.shrink_ppm != *a
                || c.sse_cf.0
                || c.misses > positive
                || c.false_alarms > n - positive
                || c.new_misses > c.misses
                || c.new_misses > positive - first
                || c.misses > first + c.new_misses
                || c.eligible != (!self.protected || c.new_misses == 0)
            {
                return Err("inconsistent OOF candidate");
            }
            let score = decode_cf(&c.sse_cf.1)?;
            if c.eligible && best.as_ref().map_or(true, |(old, _)| score < *old) {
                best = Some((score, *a));
            }
        }
        if best.map(|a| a.1) != Some(e.selected) {
            return Err("selected shrink differs from eligible OOF minimum");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn setup(p: bool, t: f64) -> Config {
        Config::register(
            &[
                ("plus", 1),
                ("plus", 2),
                ("plus", 4),
                ("minus", -1),
                ("minus", -2),
                ("minus", -4),
            ],
            &[(3, 0), (6, 0)],
            &[0, 250000, 500000, 750000, 1000000],
            0,
            t,
            p,
        )
        .unwrap()
    }
    #[test]
    fn smoothing_noise_can_destroy_a_real_independent_fold_drop() {
        let u = 2.0_f64.powi(-20);
        let x = vec![vec![0.]; 4];
        let y: Vec<_> = [20., -20., 20., -20.]
            .iter()
            .map(|&a| vec![2. * u, -2. * u, 0., a * u, -a * u, 0.])
            .collect();
        let mut e = setup(true, 3. * u).select(&x, &y, 3.).unwrap();
        assert_eq!(e.positive_owners, 4);
        assert_eq!(e.selected, 250000);
        assert_eq!(
            e.cv.iter().map(|a| a.new_misses).collect::<Vec<_>>(),
            [0, 0, 4, 4, 4]
        );
        assert_eq!(
            setup(false, 3. * u).select(&x, &y, 3.).unwrap().selected,
            1000000
        );
        let c = setup(true, 3. * u);
        e.selected = 1000000;
        assert!(c.check(4, &e).is_err());
        e.selected = 250000;
        e.cv[2].new_misses = 5;
        assert!(c.check(4, &e).is_err());
    }
    #[test]
    fn equality_first_tie_and_exact_binary64_operating_drop() {
        let c = setup(true, 1.);
        assert!(!c.drop_hit(&[1., 2.0_f64.powi(-100)]).unwrap());
        assert!(c.drop_hit(&[1., 0.]).unwrap());
        let e = c
            .select(&[vec![0.], vec![2.], vec![3.]], &vec![vec![1.; 6]; 3], 0.25)
            .unwrap();
        assert_eq!(e.selected, 0);
        assert!(e
            .cv
            .iter()
            .all(|a| a.eligible && a.sse_cf == (false, vec!["0".into()])));
        let mut bad = e;
        bad.cv[1].sse_cf = (false, vec!["01".into()]);
        assert!(c.check(3, &bad).is_err());
    }
}

#[path = "iv_gap_basis_ridge.rs"]
pub mod gap;
