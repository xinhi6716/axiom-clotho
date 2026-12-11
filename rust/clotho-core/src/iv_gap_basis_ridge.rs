//! Hold out whole, predeclared intervals of one pre-sweep feature. Selection
//! minimizes the worst observed block MSE, not a claimed deployment risk.
use super::*;

#[derive(Clone, Debug)]
pub struct Design {
    cuts: Vec<f64>,
    embargo: Rat,
}

#[derive(Clone, Debug)]
pub struct Fold {
    pub validation_owners: usize,
    pub donor_owners: usize,
    pub purged_owners: usize,
    pub positive_owners: usize,
    pub cv: Vec<Candidate>,
}

impl Design {
    pub fn new(cuts: &[f64], embargo: f64) -> Result<Self, &'static str> {
        if cuts.is_empty()
            || cuts.len() > 7
            || cuts.iter().any(|v| !v.is_finite())
            || cuts.windows(2).any(|p| p[0] >= p[1])
            || !embargo.is_finite()
            || embargo < 0.0
        {
            return Err(
                "register one to seven finite increasing cutpoints and a nonnegative embargo",
            );
        }
        Ok(Self {
            cuts: cuts.to_vec(),
            embargo: Rat::from_f64(embargo),
        })
    }

    // Split uses only features. Equality at a cutpoint belongs to its right
    // interval. A donor exactly on the embargo boundary is purged.
    fn split(
        &self,
        x: &[Vec<f64>],
        feature: usize,
    ) -> Result<Vec<(Vec<usize>, Vec<usize>)>, &'static str> {
        let n = x.len();
        if !(3..=MAX_OOF_OWNERS).contains(&n)
            || x[0].is_empty()
            || x[0].len() > 8
            || feature >= x[0].len()
            || x.iter()
                .any(|r| r.len() != x[0].len() || r.iter().any(|v| !v.is_finite()))
        {
            return Err("invalid gap-validation owners or feature width");
        }
        let bin: Vec<_> = x
            .iter()
            .map(|r| self.cuts.partition_point(|c| *c <= r[feature]))
            .collect();
        let z: Vec<_> = x.iter().map(|r| Rat::from_f64(r[feature])).collect();
        let mut out = Vec::new();
        for b in 0..=self.cuts.len() {
            let held: Vec<_> = (0..n).filter(|&i| bin[i] == b).collect();
            let lo = held
                .iter()
                .map(|&i| &z[i])
                .min()
                .ok_or("empty preregistered validation interval")?;
            let hi = held.iter().map(|&i| &z[i]).max().unwrap();
            let donors: Vec<_> = (0..n)
                .filter(|&i| {
                    bin[i] != b && (lo.sub(&z[i]) > self.embargo || z[i].sub(hi) > self.embargo)
                })
                .collect();
            if donors.len() < 2 {
                return Err("fewer than two donors remain after whole-bin embargo");
            }
            out.push((held, donors));
        }
        Ok(out)
    }

    pub fn select(
        &self,
        config: &Config,
        x: &[Vec<f64>],
        y: &[Vec<f64>],
        feature: usize,
        alpha: f64,
    ) -> Result<(Vec<Fold>, Evidence), Box<dyn Error>> {
        let split = self.split(x, feature)?;
        let n = x.len();
        if y.len() != n
            || y[0].is_empty()
            || y.iter()
                .any(|r| r.len() != y[0].len() || r.iter().any(|v| !v.is_finite()))
        {
            return Err("invalid gap target curves".into());
        }
        let mut folds = Vec::new();
        for (held, donor) in split {
            let xx: Vec<_> = donor.iter().map(|&i| x[i].clone()).collect();
            let yy: Vec<_> = donor.iter().map(|&i| y[i].clone()).collect();
            let model = Model::fit(&xx, &yy, alpha)?;
            let mut losses = vec![Rat::from_i64(0); config.bases.len()];
            let mut counts = vec![[0usize; 3]; config.bases.len()];
            let mut positive_owners = 0;
            for &i in &held {
                let direct = model.predict(&x[i])?;
                let truth = config.drop_hit(&y[i])?;
                let d = config.drop_hit(&direct)?;
                positive_owners += usize::from(truth);
                for (j, (_, b)) in config.bases.iter().enumerate() {
                    let p = b.apply(&direct)?;
                    if p.len() != y[i].len() {
                        return Err("gap target/prediction width mismatch".into());
                    }
                    let hit = config.drop_hit(&p)?;
                    counts[j][0] += usize::from(truth && d && !hit);
                    counts[j][1] += usize::from(truth && !hit);
                    counts[j][2] += usize::from(!truth && hit);
                    for (v, w) in p.iter().zip(&y[i]) {
                        let diff = Rat::from_f64(*v).sub(&Rat::from_f64(*w));
                        losses[j] = losses[j].add(&diff.mul(&diff));
                    }
                }
            }
            let cv = config
                .bases
                .iter()
                .enumerate()
                .map(|(j, (ppm, _))| {
                    let [new_misses, misses, false_alarms] = counts[j];
                    Candidate {
                        shrink_ppm: *ppm,
                        new_misses,
                        misses,
                        false_alarms,
                        sse_cf: cf(&losses[j]),
                        eligible: !config.protected || new_misses == 0,
                    }
                })
                .collect();
            folds.push(Fold {
                validation_owners: held.len(),
                donor_owners: donor.len(),
                purged_owners: n - held.len() - donor.len(),
                positive_owners,
                cv,
            });
        }
        let e = self.reduce(config, n, y[0].len(), &folds)?;
        Ok((folds, e))
    }

    /// Validate row-free per-bin receipts and independently recompute the
    /// minimax criterion and global guard. Exact scores of returned candidates
    /// are worst-block mean-squared errors (not summed squared errors).
    pub fn reduce(
        &self,
        config: &Config,
        n: usize,
        knots: usize,
        folds: &[Fold],
    ) -> Result<Evidence, &'static str> {
        if !(3..=MAX_OOF_OWNERS).contains(&n)
            || !(2..=64).contains(&knots)
            || folds.len() != self.cuts.len() + 1
        {
            return Err("invalid gap receipt dimensions");
        }
        let m = config.bases.len();
        let mut counts = vec![[0usize; 3]; m];
        let mut worst = vec![Rat::from_i64(0); m];
        let mut total = 0;
        let mut pos = 0;
        for f in folds {
            let v = f.validation_owners;
            if v == 0
                || v > n
                || f.donor_owners < 2
                || f.donor_owners > n - v
                || f.purged_owners != n - v - f.donor_owners
                || (self.embargo == Rat::from_i64(0) && f.purged_owners != 0)
                || f.positive_owners > v
                || f.cv.len() != m
            {
                return Err("invalid gap fold size, purge count or candidate width");
            }
            total += v;
            pos += f.positive_owners;
            let first = f.cv[0].misses;
            if first > f.positive_owners || f.cv[0].new_misses != 0 {
                return Err("invalid direct gap receipt");
            }
            let div = Rat::from_i64((v * knots) as i64);
            for (j, c) in f.cv.iter().enumerate() {
                if c.shrink_ppm != config.bases[j].0
                    || c.sse_cf.0
                    || c.misses > f.positive_owners
                    || c.false_alarms > v - f.positive_owners
                    || c.new_misses > c.misses
                    || c.new_misses > f.positive_owners - first
                    || c.misses > first + c.new_misses
                    || c.eligible != (!config.protected || c.new_misses == 0)
                {
                    return Err("inconsistent gap fold receipt");
                }
                let exact = decode_cf(&c.sse_cf.1)?.div(&div);
                if exact > worst[j] {
                    worst[j] = exact;
                }
                counts[j][0] += c.new_misses;
                counts[j][1] += c.misses;
                counts[j][2] += c.false_alarms;
            }
        }
        if total != n {
            return Err("gap folds do not partition the design owners");
        }
        let mut best = 0;
        let cv = config
            .bases
            .iter()
            .enumerate()
            .map(|(j, (ppm, _))| {
                let [new_misses, misses, false_alarms] = counts[j];
                let eligible = !config.protected || new_misses == 0;
                if eligible && worst[j] < worst[best] {
                    best = j;
                }
                Candidate {
                    shrink_ppm: *ppm,
                    new_misses,
                    misses,
                    false_alarms,
                    sse_cf: cf(&worst[j]),
                    eligible,
                }
            })
            .collect();
        let e = Evidence {
            selected: config.bases[best].0,
            positive_owners: pos,
            cv,
        };
        config.check(n, &e)?;
        Ok(e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn cfg(guard: bool) -> Config {
        Config::register(
            &[("p", 1), ("p", 2), ("n", -1), ("n", -2)],
            &[(2, 0), (4, 0)],
            &[0, 500000, 1000000],
            0,
            1.,
            guard,
        )
        .unwrap()
    }
    fn cut(c: &[f64], e: f64) -> Design {
        Design::new(c, e).unwrap()
    }
    fn xs(v: &[f64]) -> Vec<Vec<f64>> {
        v.iter().map(|a| vec![*a]).collect()
    }
    #[test]
    fn closed_embargo_half_open_bins_ties_and_position_are_feature_only() {
        let x = xs(&[-3., -2., -1., -1., 0., 1., 2., 4.]);
        let f = cut(&[-1., 1.], 1.).split(&x, 0).unwrap();
        assert_eq!(
            f,
            vec![
                (vec![0, 1], vec![4, 5, 6, 7]),
                (vec![2, 3, 4], vec![0, 6, 7]),
                (vec![5, 6, 7], vec![0, 1, 2, 3])
            ]
        );
        // An unused coordinate may change without changing the registered split.
        let x2: Vec<_> = x
            .iter()
            .enumerate()
            .map(|(j, r)| vec![100. - j as f64, r[0]])
            .collect();
        assert_eq!(f, cut(&[-1., 1.], 1.).split(&x2, 1).unwrap());
    }
    #[test]
    fn reject_unregistered_sparse_or_collapsed_comparisons() {
        for (c, e) in [
            (vec![], 0.),
            (vec![0., 0.], 0.),
            (vec![f64::INFINITY], 0.),
            (vec![0.], f64::NAN),
            (vec![0.], -1.),
        ] {
            assert!(Design::new(&c, e).is_err());
        }
        let x = xs(&[-2., -1., 1., 2.]);
        assert!(cut(&[4.], 0.).split(&x, 0).is_err()); // an empty group is not skipped
        assert!(cut(&[1., 2.], 10.).split(&x, 0).is_err()); // no donors
        assert!(cut(&[0.], 0.)
            .split(&xs(&[0., f64::NAN, 2., 3.]), 0)
            .is_err());
        // Comparisons are exact even if subtracting the f64 inputs would overflow.
        let extreme = xs(&[-f64::MAX, -f64::MAX, f64::MAX, f64::MAX]);
        assert_eq!(
            cut(&[0.], f64::MAX).split(&extreme, 0).unwrap()[0].1,
            vec![2, 3]
        );
    }
    fn receipt(v: usize, n: usize, losses: [i64; 3]) -> Fold {
        Fold {
            validation_owners: v,
            donor_owners: n - v,
            purged_owners: 0,
            positive_owners: 0,
            cv: [0, 500000, 1000000]
                .iter()
                .zip(losses)
                .map(|(p, s)| Candidate {
                    shrink_ppm: *p,
                    new_misses: 0,
                    misses: 0,
                    false_alarms: 0,
                    eligible: true,
                    sse_cf: cf(&Rat::from_i64(s)),
                })
                .collect(),
        }
    }
    #[test]
    fn exact_minimax_resists_fold_size_and_rejects_invalid_receipts() {
        let d = cut(&[0.], 0.);
        let c = cfg(true);
        let mut f = vec![receipt(2, 8, [48, 24, 24]), receipt(6, 8, [0, 48, 48])];
        // Direct has the lowest pooled SSE (48 vs 72), yet its worst-block
        // MSE is 6 vs 3. The two eligible smoothers tie; pick the smaller.
        let e = d.reduce(&c, 8, 4, &f).unwrap();
        assert_eq!(e.selected, 500000);
        assert_eq!(e.cv[1].sse_cf, cf(&Rat::from_i64(3)));
        f[0].cv[1].sse_cf.1 = vec!["01".into()];
        assert!(d.reduce(&c, 8, 4, &f).is_err());
        f[0] = receipt(2, 8, [48, 24, 24]);
        f[1].donor_owners = usize::MAX;
        assert!(d.reduce(&c, 8, 4, &f).is_err());
        f[1] = receipt(6, 8, [0, 48, 48]);
        f[0].positive_owners = 1;
        f[0].cv[1].new_misses = 1;
        f[0].cv[1].misses = 1;
        f[0].cv[1].eligible = false;
        assert_eq!(d.reduce(&c, 8, 4, &f).unwrap().selected, 1000000);
        f[0].cv[1].eligible = true;
        assert!(d.reduce(&c, 8, 4, &f).is_err());
    }
    #[test]
    fn held_and_purged_targets_cannot_enter_the_first_fold_fit() {
        let x = xs(&[-3., -2., -1., -1., 0., 1., 2., 4.]);
        let y: Vec<_> = x
            .iter()
            .map(|r| vec![r[0], r[0] + 2., 2. * r[0], 3. * r[0]])
            .collect();
        let c = cfg(true);
        let d = cut(&[-1., 1.], 1.);
        let (f, _) = d.select(&c, &x, &y, 0, 1.).unwrap();
        let mut yy = y.clone();
        // Owners 2 and 3 are purged from fold 0, and not its validation
        // targets either; perturbing them cannot change any fold-0 score.
        for i in [2, 3] {
            yy[i] = vec![1000., -199., 999., 0.];
        }
        let (other, _) = d.select(&c, &x, &yy, 0, 1.).unwrap();
        for (a, b) in f[0].cv.iter().zip(&other[0].cv) {
            assert_eq!(a.sse_cf, b.sse_cf);
        }
        // Independent per-fold direct fits, with each complete held block and
        // both closed-margin rows absent.
        let held = [0, 1];
        let donors = [4, 5, 6, 7];
        let m = Model::fit(
            &donors.map(|i| x[i].clone()),
            &donors.map(|i| y[i].clone()),
            1.,
        )
        .unwrap();
        let mut s = Rat::from_i64(0);
        for i in held {
            for (a, b) in m.predict(&x[i]).unwrap().iter().zip(&y[i]) {
                let diff = Rat::from_f64(*a).sub(&Rat::from_f64(*b));
                s = s.add(&diff.mul(&diff));
            }
        }
        assert_eq!(f[0].cv[0].sse_cf, cf(&s));
    }
}
