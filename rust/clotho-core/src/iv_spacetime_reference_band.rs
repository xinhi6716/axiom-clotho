//! Spatial interpolation with one separate, additive affine clock drift.
//! Units of the signed drift slope are response units per attained clock tick.
use crate::{
    iv_common_decay_contrast::{band, f, Band, Fraction},
    iv_cubic_mirror_design::{absolute, Contract, Nodes},
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};
pub(crate) fn n(x: i64) -> Rat {
    Rat::from_i64(x)
}
pub(crate) fn minus(x: &Rat) -> Rat {
    n(0).sub(x)
}
pub(crate) fn oriented(a: &Rat, c: &Rat, high: bool) -> Rat {
    if *c == n(0) {
        n(0)
    } else if (*c > n(0)) == high {
        a.clone()
    } else {
        minus(a)
    }
}
pub(crate) fn interval_at(c: &Rat, b: &[Rat; 2], high: bool) -> Rat {
    b[usize::from((*c >= n(0)) == high)].clone()
}

pub struct Family {
    nodes: Nodes,
    contract: Contract,
    reports: [Rat; 4],
    ticks: [Rat; 4],
    pub(crate) slope: Option<[Rat; 2]>,
}
pub(crate) struct Terms {
    pub(crate) weights: [Rat; 4],
    pub(crate) center: Rat,
    pub(crate) delta: Rat,
    pub(crate) nodal_product: Rat,
    pub(crate) noise: Rat,
    pub(crate) remainder: Rat,
}
pub struct Witness {
    pub slope_per_tick_cf: Exact,
    pub read_errors_cf: [Exact; 4],
    pub quartic_coefficient_cf: Exact,
}
pub struct Target {
    pub baseline_cf: Exact,
    pub sensitivity_ticks_cf: Exact,
    pub noise_cf: Exact,
    pub spatial_remainder_cf: Exact,
    pub support_cf: Option<[Exact; 2]>,
    pub witnesses: Option<[Witness; 2]>,
    pub decision: &'static str,
}

impl Family {
    pub fn new(
        r: Fraction,
        errors: [Fraction; 4],
        derivative: Fraction,
        reports: [Fraction; 4],
        ticks: [i64; 4],
        slope: Option<Band>,
    ) -> Result<Self, &'static str> {
        let contract = Contract::new(&[[0, 1]], errors, derivative)?;
        let nodes = Nodes::new(&f(r)?)?;
        let reports = [
            f(reports[0])?,
            f(reports[1])?,
            f(reports[2])?,
            f(reports[3])?,
        ];
        let ticks = ticks.map(n);
        Ok(Self {
            nodes,
            contract,
            reports,
            ticks,
            slope: slope.map(band).transpose()?,
        })
    }

    /// Import the exact signed endpoints of a replayed repeat-standard projection.
    /// CF coefficients are never narrowed to an i64 fraction or binary64.
    pub fn with_identified_slope(mut self, limits: &[Exact; 2]) -> Result<Self, &'static str> {
        let decode = |v: &Exact| -> Result<Rat, &'static str> {
            let m = crate::iv_joint_forecast_calibration::decode_cf(&v.1)?;
            if v.0 && m == n(0) {
                return Err("negative zero slope is not canonical");
            }
            Ok(if v.0 { minus(&m) } else { m })
        };
        let pair = [decode(&limits[0])?, decode(&limits[1])?];
        if pair[0] > pair[1] || self.slope.is_some() {
            return Err("reversed or overridden slope projection");
        }
        self.slope = Some(pair);
        Ok(self)
    }

    pub(crate) fn terms(&self, x: Fraction, tick: i64) -> Result<Terms, &'static str> {
        let x = f(x)?;
        if absolute(&x) > n(1) {
            return Err("target beyond the qualified spatial interval");
        }
        let a = self.nodes.at(&x, &self.contract);
        let dot = |rows: &[Rat; 4]| {
            a.weights
                .iter()
                .zip(rows.iter())
                .fold(n(0), |v, (l, y)| v.add(&l.mul(y)))
        };
        Ok(Terms {
            center: dot(&self.reports),
            delta: n(tick).sub(&dot(&self.ticks)),
            weights: a.weights,
            nodal_product: a.product,
            noise: a.noise,
            remainder: a.allowance,
        })
    }

    pub(crate) fn errors(&self) -> &[Rat; 4] {
        &self.contract.errors
    }
    pub(crate) fn derivative(&self) -> &Rat {
        &self.contract.fourth
    }

    pub fn point(
        &self,
        x: Fraction,
        tick: i64,
        threshold: Fraction,
    ) -> Result<Target, &'static str> {
        let z = self.terms(x, tick)?;
        let k = f(threshold)?;
        let (support_cf, witnesses, decision) = if self.slope.is_none() && z.delta != n(0) {
            (None, None, "hold_unbounded_uncancelled_drift")
        } else {
            let mut y = [n(0), n(0)];
            let ws = std::array::from_fn(|i| {
                let upper = i == 1;
                let beta = self
                    .slope
                    .as_ref()
                    .map_or_else(|| n(0), |b| interval_at(&z.delta, b, upper));
                let r = z.noise.add(&z.remainder);
                y[i] = z
                    .center
                    .add(&beta.mul(&z.delta))
                    .add(&if upper { r } else { minus(&r) });
                Witness {
                    slope_per_tick_cf: cf(&beta),
                    read_errors_cf: std::array::from_fn(|j| {
                        cf(&oriented(&self.errors()[j], &z.weights[j], !upper))
                    }),
                    quartic_coefficient_cf: cf(&oriented(
                        &self.derivative().div(&n(24)),
                        &z.nodal_product,
                        upper,
                    )),
                }
            });
            let answer = if y[0] > k {
                "above"
            } else if y[1] < k {
                "below"
            } else {
                "undecided"
            };
            (Some([cf(&y[0]), cf(&y[1])]), Some(ws), answer)
        };
        Ok(Target {
            baseline_cf: cf(&z.center),
            sensitivity_ticks_cf: cf(&z.delta),
            noise_cf: cf(&z.noise),
            spatial_remainder_cf: cf(&z.remainder),
            support_cf,
            witnesses,
            decision,
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unknown_slope_cancels_only_at_exact_time() {
        let x = Family::new([1, 2], [[0, 1]; 4], [0, 1], [[1, 1]; 4], [1, 9, 3, 7], None).unwrap();
        let p = x.point([0, 1], 5, [0, 1]).unwrap();
        assert_eq!(p.support_cf, Some([cf(&n(1)), cf(&n(1))]));
        assert_eq!(p.sensitivity_ticks_cf, cf(&n(0)));
        assert!(x.point([0, 1], 6, [0, 1]).unwrap().support_cf.is_none());
    }
    #[test]
    fn hard_slope_sign_and_spatial_alias() {
        let x = Family::new(
            [1, 2],
            [[0, 1]; 4],
            [24, 1],
            [[1, 1]; 4],
            [1, 9, 3, 7],
            Some([[1, 2], [2, 1]]),
        )
        .unwrap();
        let p = x.point([0, 1], 6, [5, 4]).unwrap();
        assert_eq!(
            p.support_cf,
            Some([cf(&f([5, 4]).unwrap()), cf(&f([13, 4]).unwrap())])
        );
        assert_eq!(p.decision, "undecided");
        assert_eq!(
            p.witnesses.unwrap()[0].slope_per_tick_cf,
            cf(&f([1, 2]).unwrap())
        );
    }
}
