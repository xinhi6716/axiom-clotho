//! One attained-clock-box target after four signed standards. Shared clock
//! origin is unrestricted; per-event jitter is closed, Cartesian, and joint
//! with the read errors, spatial model and slope.
use crate::{
    iv_common_decay_contrast::{band, f, Band, Fraction},
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_spacetime_reference_band::{interval_at, minus, n, oriented, Family},
    iv_square_joint_exact_triplet::cf,
};

/// Inputs are *offsets* relative to each supplied nominal tick in a common
/// coordinate; all events and control times also carry one common phase.
pub struct ClockBox {
    offsets: [[Rat; 2]; 5],
}
pub struct ClockCorner {
    pub sensitivity_ticks_cf: Exact,
    /// Reference order, then target. Phase = 0 is one admissible gauge.
    pub clock_offsets_cf: [Exact; 5],
}
pub struct Witness {
    pub clock: ClockCorner,
    pub slope_per_tick_cf: Exact,
    pub read_errors_cf: [Exact; 4],
    pub quartic_coefficient_cf: Exact,
}
pub struct Forecast {
    pub baseline_cf: Exact,
    pub weights_cf: [Exact; 4],
    pub sensitivity_corners: [ClockCorner; 2],
    pub noise_cf: Exact,
    pub spatial_remainder_cf: Exact,
    pub drift_support_cf: Option<[Exact; 2]>,
    pub support_cf: Option<[Exact; 2]>,
    pub witnesses: Option<[Witness; 2]>,
    pub decision: &'static str,
}
impl ClockBox {
    pub fn new(offsets: [Band; 5]) -> Result<Self, &'static str> {
        Ok(Self {
            offsets: [
                band(offsets[0])?,
                band(offsets[1])?,
                band(offsets[2])?,
                band(offsets[3])?,
                band(offsets[4])?,
            ],
        })
    }

    /// Condition on the *whole* box. Do not silently clip inadmissible
    /// times: clipping by read-order constraints creates a different family.
    pub fn qualified_chronology(
        &self,
        ticks: [i64; 5],
        received: [i64; 4],
        plan: i64,
        issue: i64,
        valid: [i64; 2],
    ) -> bool {
        if plan >= issue || valid[0] > issue || issue > valid[1] {
            return false;
        }
        let times: [[Rat; 2]; 5] =
            std::array::from_fn(|j| std::array::from_fn(|k| n(ticks[j]).add(&self.offsets[j][k])));
        for i in 0..4 {
            if times[i][0] <= n(plan)
                || times[i][0] < n(valid[0])
                || times[i][1] > n(received[i])
                || received[i] >= issue
            {
                return false;
            }
            for j in i + 1..4 {
                // Different attained levels must never share an instant.
                if times[i][1] >= times[j][0] && times[j][1] >= times[i][0] {
                    return false;
                }
            }
        }
        times[4][0] >= n(issue) && times[4][1] <= n(valid[1])
    }

    pub fn predict(
        &self,
        fam: &Family,
        x: Fraction,
        tick: i64,
        threshold: Fraction,
    ) -> Result<Forecast, &'static str> {
        let z = fam.terms(x, tick)?;
        let threshold = f(threshold)?;
        let coeff: [Rat; 5] =
            std::array::from_fn(|i| if i == 4 { n(1) } else { minus(&z.weights[i]) });
        // sum_i L_i=1, so the same absolute phase appears with coefficient
        // zero even when an individual L_i is negative or not representable
        // in binary64. Independent event offsets do not share this property.
        let coords: [[Rat; 5]; 2] = std::array::from_fn(|side| {
            std::array::from_fn(|i| interval_at(&coeff[i], &self.offsets[i], side == 1))
        });
        let d: [Rat; 2] = std::array::from_fn(|s| {
            coeff
                .iter()
                .zip(&coords[s])
                .fold(z.delta.clone(), |sum, (a, e)| sum.add(&a.mul(e)))
        });
        let corner = |s: usize| ClockCorner {
            sensitivity_ticks_cf: cf(&d[s]),
            clock_offsets_cf: std::array::from_fn(|i| cf(&coords[s][i])),
        };
        let mut out = Forecast {
            baseline_cf: cf(&z.center),
            weights_cf: std::array::from_fn(|i| cf(&z.weights[i])),
            sensitivity_corners: [corner(0), corner(1)],
            noise_cf: cf(&z.noise),
            spatial_remainder_cf: cf(&z.remainder),
            drift_support_cf: None,
            support_cf: None,
            witnesses: None,
            decision: "hold_unbounded_uncancelled_drift",
        };
        if fam.slope.is_none() && (d[0] != n(0) || d[1] != n(0)) {
            return Ok(out);
        }
        let beta = fam.slope.clone().unwrap_or_else(|| [n(0), n(0)]);
        let mut extrema = [(n(0), 0usize, 0usize), (n(0), 0usize, 0usize)];
        for (s, v) in beta.iter().enumerate() {
            for (t, w) in d.iter().enumerate() {
                let v = v.mul(w);
                for (side, best) in extrema.iter_mut().enumerate() {
                    if (s == 0 && t == 0) || (side == 0 && v < best.0) || (side == 1 && v > best.0)
                    {
                        *best = (v.clone(), s, t);
                    }
                }
            }
        }
        let error = z.noise.add(&z.remainder);
        let low = z.center.add(&extrema[0].0).sub(&error);
        let high = z.center.add(&extrema[1].0).add(&error);
        out.support_cf = Some([cf(&low), cf(&high)]);
        out.drift_support_cf = Some([cf(&extrema[0].0), cf(&extrema[1].0)]);
        out.witnesses = Some(std::array::from_fn(|side| {
            let (_, b, t) = &extrema[side];
            Witness {
                clock: corner(*t),
                slope_per_tick_cf: cf(&beta[*b]),
                read_errors_cf: std::array::from_fn(|i| {
                    cf(&oriented(&fam.errors()[i], &z.weights[i], side == 0))
                }),
                quartic_coefficient_cf: cf(&oriented(
                    &fam.derivative().div(&n(24)),
                    &z.nodal_product,
                    side == 1,
                )),
            }
        }));
        out.decision = if low > threshold {
            "above"
        } else if high < threshold {
            "below"
        } else {
            "undecided"
        };
        Ok(out)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    const ZERO: Band = [[0, 1]; 2];
    fn fam(s: Option<Band>) -> Family {
        Family::new(
            [3, 4],
            [[0, 1]; 4],
            [0, 1],
            [[3, 1], [11, 1], [13, 1], [15, 1]],
            [1, 5, 6, 7],
            s,
        )
        .unwrap()
    }
    fn c(x: Fraction) -> Exact {
        cf(&f(x).unwrap())
    }
    #[test]
    fn shared_phase_cancels_but_one_quarter_tick_can_unbound() {
        let f = fam(None);
        let b = ClockBox::new([ZERO; 5]).unwrap();
        let out = b.predict(&f, [0, 1], 11, [0, 1]).unwrap();
        assert_eq!(out.support_cf, Some([c([23, 1]), c([23, 1])]));
        let mut offsets = [ZERO; 5];
        offsets[0] = [[0, 1], [1, 4]];
        let out = ClockBox::new(offsets)
            .unwrap()
            .predict(&f, [0, 1], 11, [0, 1])
            .unwrap();
        assert!(out.support_cf.is_none());
        assert_eq!(out.sensitivity_corners[1].sensitivity_ticks_cf, c([9, 56]));
    }
    #[test]
    fn signed_products_take_correct_corners() {
        let mut os = [ZERO; 5];
        os[0] = [[0, 1], [1, 4]];
        os[4] = [[-1, 2], [0, 1]];
        let b = ClockBox::new(os).unwrap();
        let p = b
            .predict(&fam(Some([[-2, 1], [3, 1]])), [0, 1], 11, [22, 1])
            .unwrap();
        assert_eq!(p.drift_support_cf, Some([c([-3, 2]), c([1, 1])]));
        assert_eq!(p.support_cf, Some([c([43, 2]), c([24, 1])]));
        let w = p.witnesses.unwrap();
        assert_eq!(w[0].slope_per_tick_cf, c([3, 1]));
        assert_eq!(w[1].slope_per_tick_cf, c([-2, 1]));
        assert_eq!(w[1].clock.clock_offsets_cf[4], c([-1, 2]));
    }
    #[test]
    fn chronology_checks_every_corner_exactly() {
        let t = [1, 5, 6, 7, 11];
        let rec = [2, 6, 7, 8];
        let fits = |os| {
            ClockBox::new(os)
                .unwrap()
                .qualified_chronology(t, rec, 0, 10, [1, 20])
        };
        assert!(fits([ZERO; 5]));
        let mut os = [ZERO; 5];
        os[0] = [[-1, i64::MAX], [0, 1]];
        assert!(!fits(os));
        let mut os = [ZERO; 5];
        os[1] = [[0, 1], [1, 1]];
        assert!(!fits(os)); // two levels can coincide
        let mut os = [ZERO; 5];
        os[4] = [[-2, 1], [0, 1]];
        assert!(!fits(os)); // pre-issue time
        let t = [
            i64::MAX - 6,
            i64::MAX - 5,
            i64::MAX - 4,
            i64::MAX - 3,
            i64::MAX,
        ];
        let rec = [t[0], t[1], t[2], t[3]];
        let b = ClockBox::new([ZERO; 5]).unwrap();
        assert!(b.qualified_chronology(t, rec, 0, i64::MAX - 1, [i64::MIN, i64::MAX]));
        let mut os = [ZERO; 5];
        os[4] = [[0, 1], [1, i64::MAX]];
        assert!(!ClockBox::new(os).unwrap().qualified_chronology(
            t,
            rec,
            0,
            i64::MAX - 1,
            [i64::MIN, i64::MAX]
        ));
    }
}
