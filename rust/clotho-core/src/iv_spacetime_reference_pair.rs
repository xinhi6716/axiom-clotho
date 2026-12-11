//! Two chronological or signed targets, with the SAME clock slope and read errors.
use crate::{
    iv_common_decay_contrast::{f, Fraction},
    iv_cubic_mirror_design::absolute,
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_spacetime_reference_band::{interval_at, minus, n, oriented, Family},
    iv_square_joint_exact_triplet::cf,
    iv_square_lead_coupon::hull,
};
use std::collections::BTreeMap;

pub struct Witness {
    pub slope_per_tick_cf: Exact,
    pub read_errors_cf: [Exact; 4],
}
pub struct Vertex {
    pub response_cf: [Exact; 2],
    pub witness: Witness,
}
pub struct Pair {
    pub sensitivities_ticks_cf: [Exact; 2],
    pub vertices: Option<Vec<Vertex>>,
    pub contrast_cf: Option<[Exact; 2]>,
    pub contrast_witnesses: Option<[Witness; 2]>,
    pub contrast_threshold_cf: Exact,
    pub contrast_decision: &'static str,
}
fn w(beta: &Rat, e: &[Rat; 4]) -> Witness {
    Witness {
        slope_per_tick_cf: cf(beta),
        read_errors_cf: std::array::from_fn(|i| cf(&e[i])),
    }
}
impl Family {
    /// Degree is at most 3. An arbitrary bounded fourth derivative does NOT
    /// make remainders at two target levels independently attainable.
    pub fn reference_pair(
        &self,
        p: [(Fraction, i64, Fraction); 2],
    ) -> Result<Option<Pair>, &'static str> {
        if p[0].1 == p[1].1 && f(p[0].0)? == f(p[1].0)? {
            return Err("two distinct reference targets required");
        }
        if self.derivative() != &n(0) {
            return Ok(None);
        }
        let z = [self.terms(p[0].0, p[0].1)?, self.terms(p[1].0, p[1].1)?];
        let threshold = f(p[1].2)?.sub(&f(p[0].2)?);
        let offset = z[1].center.sub(&z[0].center);
        let sensitivity = z[1].delta.sub(&z[0].delta);
        let e_coeff: [Rat; 4] = std::array::from_fn(|i| z[0].weights[i].sub(&z[1].weights[i]));
        let rad = e_coeff
            .iter()
            .zip(self.errors())
            .fold(n(0), |s, (a, e)| s.add(&absolute(a).mul(e)));
        let mut values = [n(0), n(0)];
        let dc = if self.slope.is_none() && sensitivity != n(0) {
            None
        } else {
            Some(std::array::from_fn(|i| {
                let high = i == 1;
                let b = self
                    .slope
                    .as_ref()
                    .map_or_else(|| n(0), |r| interval_at(&sensitivity, r, high));
                values[i] = offset.add(&b.mul(&sensitivity)).add(&if high {
                    rad.clone()
                } else {
                    minus(&rad)
                });
                let e = std::array::from_fn(|j| oriented(&self.errors()[j], &e_coeff[j], high));
                w(&b, &e)
            }))
        };
        let (support, decision) = if dc.is_none() {
            (None, "hold_unbounded_uncancelled_drift")
        } else {
            (
                Some([cf(&values[0]), cf(&values[1])]),
                if values[0] > threshold {
                    "above"
                } else if values[1] < threshold {
                    "below"
                } else {
                    "undecided"
                },
            )
        };

        let vertices = if self.slope.is_none() && z.iter().any(|v| v.delta != n(0)) {
            None
        } else {
            let beta = self.slope.clone().unwrap_or_else(|| [n(0), n(0)]);
            let mut source = BTreeMap::new();
            for b in beta {
                for mask in 0..16 {
                    let errors: [Rat; 4] = std::array::from_fn(|i| {
                        if mask & (1 << i) == 0 {
                            minus(&self.errors()[i])
                        } else {
                            self.errors()[i].clone()
                        }
                    });
                    let y = std::array::from_fn(|j| {
                        z[j].weights
                            .iter()
                            .zip(&errors)
                            .fold(z[j].center.add(&b.mul(&z[j].delta)), |v, (l, e)| {
                                v.sub(&l.mul(e))
                            })
                    });
                    source.entry(y).or_insert_with(|| w(&b, &errors));
                }
            }
            let poly = hull(source.keys().cloned().collect());
            Some(
                poly.into_iter()
                    .map(|p| Vertex {
                        response_cf: [cf(&p[0]), cf(&p[1])],
                        witness: source.remove(&p).unwrap(),
                    })
                    .collect(),
            )
        };
        Ok(Some(Pair {
            sensitivities_ticks_cf: [cf(&z[0].delta), cf(&z[1].delta)],
            vertices,
            contrast_cf: support,
            contrast_witnesses: dc,
            contrast_threshold_cf: cf(&threshold),
            contrast_decision: decision,
        }))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn paired_gap_can_identify_under_unknown_absolute_slope() {
        // Equal achieved time sensitivity at x=−1/2,+1/2 when target times differ by t4−t3.
        let m = Family::new(
            [1, 2],
            [[0, 1]; 4],
            [0, 1],
            [[0, 1], [0, 1], [2, 1], [5, 1]],
            [1, 2, 3, 4],
            None,
        )
        .unwrap();
        let a = m
            .reference_pair([([-1, 2], 10, [0, 1]), ([1, 2], 11, [0, 1])])
            .unwrap()
            .unwrap();
        assert!(a.vertices.is_none());
        assert_eq!(a.contrast_cf, Some([cf(&n(3)), cf(&n(3))]));
        assert_eq!(a.contrast_decision, "above");
        let a = m
            .reference_pair([([-1, 2], 10, [0, 1]), ([1, 2], 12, [0, 1])])
            .unwrap()
            .unwrap();
        assert!(a.contrast_cf.is_none());
    }
    #[test]
    fn one_noise_and_slope_make_non_cartesian_joint_coordinates() {
        let m = Family::new(
            [1, 2],
            [[0, 1]; 4],
            [0, 1],
            [[0, 1]; 4],
            [1, 2, 3, 4],
            Some([[1, 1], [2, 1]]),
        )
        .unwrap();
        let a = m
            .reference_pair([([-1, 2], 10, [0, 1]), ([1, 2], 11, [0, 1])])
            .unwrap()
            .unwrap();
        let p = a.vertices.unwrap();
        assert_eq!(p.len(), 2);
        assert_eq!(p[0].response_cf, [cf(&n(7)), cf(&n(7))]);
        assert_eq!(p[1].response_cf, [cf(&n(14)), cf(&n(14))]);
        assert_eq!(a.contrast_cf, Some([cf(&n(0)), cf(&n(0))]));
        assert_eq!(a.contrast_decision, "undecided");
    }
    #[test]
    fn bounded_non_cubic_curve_is_not_joint_rectangle() {
        let m = Family::new(
            [1, 2],
            [[0, 1]; 4],
            [1, 1],
            [[0, 1]; 4],
            [1, 2, 3, 4],
            Some([[0, 1]; 2]),
        )
        .unwrap();
        assert!(m
            .reference_pair([([0, 1], 10, [0, 1]), ([1, 4], 10, [0, 1])])
            .unwrap()
            .is_none());
    }
}
