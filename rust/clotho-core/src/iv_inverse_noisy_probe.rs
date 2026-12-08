//! Condition a target-current interval with one noisy terminal-voltage probe.
//! This is a deterministic inverse bound, not a fit, posterior, or coverage
//! guarantee. The application must establish the **achieved** probe current,
//! matching terminal path/history and an independently justified lower secant
//! slope across the entire path to each feasible target. A command, geometry
//! product, local derivative, or nominal series resistor alone does not do so.

use crate::iv_offset_coupon_contrast::{coupon_contrast, ContrastNuisance};
use std::cmp::Ordering::{self, Equal, Greater, Less};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoisyProbeStatus {
    /// No usable target-equivalent residual; retain the closed prior.
    NoObservation,
    /// The stated prior, observation and slope certificate are inconsistent.
    Excluded,
    /// At least one real target current is compatible with these constraints.
    Retained,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NoisyProbeReport {
    pub status: NoisyProbeStatus,
    /// Tight outward binary64 enclosure; None only for an empty intersection.
    pub outer_current_a: Option<[f64; 2]>,
    /// Does the displayed lower endpoint itself belong to the feasible set?
    pub lower_attained: bool,
    /// Does the displayed upper endpoint itself belong to the feasible set?
    pub upper_attained: bool,
}

#[derive(Clone, Copy)]
struct Cut {
    // Exact real cut m - q/r. An arbitrary quotient of binary64 inputs need
    // not be representable, and naive subtraction can overflow or cancel.
    m: f64,
    q: f64,
    r: f64,
}

impl Cut {
    fn compare(self, c: f64) -> Ordering {
        if self.q == 0.0 {
            return c.partial_cmp(&self.m).expect("validated finite currents");
        }
        // c vs (m-q/r) has the sign of r*(c-m)+q. The shared dyadic kernel
        // gives both nearest outward wings of this *singleton* in one exact
        // affine evaluation per wing, even if intermediate products overflow.
        let pair = |v| [Some(v); 2];
        let [lo, hi] = coupon_contrast(
            pair(c),
            pair(self.m),
            ContrastNuisance {
                gain: [self.r; 2],
                residue_a: pair(self.q),
            },
        )
        .expect("finite scalar arguments and positive secant were validated");
        if lo == Some(0.0) && hi == Some(0.0) {
            Equal
        } else if lo.is_some_and(|v| v >= 0.0) {
            Greater
        } else {
            Less
        }
    }

    // Called only for a cut strictly between the two supplied finite ends.
    fn outward(self, p: [f64; 2], upward: bool) -> (f64, bool) {
        if self.q == 0.0 {
            return (canonical(self.m), true);
        }
        let (mut l, mut h) = (key(p[0]), key(p[1]));
        // This is only a first candidate. Neither the predicate, the sign,
        // the status nor the enclosure ever depends on its rounding.
        let guess = self.m - self.q / self.r;
        if guess.is_finite() && p[0] <= guess && guess <= p[1] {
            let k = key(guess);
            match self.compare(guess) {
                Equal => return (canonical(guess), true),
                Less => {
                    l = k;
                    let next = from_key(k + 1);
                    match self.compare(next) {
                        Equal => return (next, true),
                        Greater => return (if upward { next } else { canonical(guess) }, false),
                        Less => l += 1,
                    }
                }
                Greater => {
                    h = k;
                    let prev = from_key(k - 1);
                    match self.compare(prev) {
                        Equal => return (prev, true),
                        Less => return (if upward { canonical(guess) } else { prev }, false),
                        Greater => h -= 1,
                    }
                }
            }
        }
        // Invariant: from_key(l) < real cut < from_key(h). Signed zero has
        // one rank. At most 64 comparisons, including across binades/zero.
        while h - l > 1 {
            let k = l + (h - l) / 2;
            match self.compare(from_key(k)) {
                Equal => return (from_key(k), true),
                Less => l = k,
                Greater => h = k,
            }
        }
        (from_key(if upward { h } else { l }), false)
    }
}

const SIGN: u64 = 1_u64 << 63;

fn canonical(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

fn key(v: f64) -> u64 {
    let mag = v.to_bits() & !SIGN;
    if v < 0.0 { SIGN - mag } else { SIGN + mag }
}

fn from_key(k: u64) -> f64 {
    f64::from_bits(if k < SIGN { SIGN | (SIGN - k) } else { k - SIGN })
}

/// Given a closed current prior, a closed band [a,b] for the signed residual
/// **V(m) - V_target** at an independently established exact achieved current
/// m, and a strictly positive lower secant bound R in ohms, project onto the
/// possible current x satisfying V(x) = V_target. All numbers are interpreted
/// as the exact values represented by the finite binary64 inputs. The bound
/// assumes (V(y)-V(x))/(y-x) >= R on the relevant branch, not an upper slope
/// or a claim that a measured terminal current traverses a particular device.
///
/// If x < m, the residual is positive and at least R*(m-x); if x > m, it is
/// negative and at most -R*(x-m). Thus the closed outer limits before prior
/// intersection are m-max(b,0)/R and m+max(-a,0)/R. A definite nonzero sign
/// excludes m, with no positive minimum distance from m: the slope has no
/// upper bound. For x != m every admitted value has a straight-line witness
/// with a suitable slope >= R; x = m is possible exactly when 0 is in [a,b].
/// Membership flags refer to displayed floats, not to an inner approximation.
/// Missing/uncertified/non-equivalent voltage evidence should be passed as
/// None, not [0,0]. A true exact zero pins the root to m if consistent.
pub fn condition_noisy_probe(
    prior_current_a: [f64; 2],
    reached_current_a: f64,
    residual_v: Option<[f64; 2]>,
    min_secant_ohm: f64,
) -> Result<NoisyProbeReport, String> {
    let [l, h] = prior_current_a.map(canonical);
    if !l.is_finite() || !h.is_finite() || l > h {
        return Err("inverse current prior must have finite ordered endpoints".into());
    }
    if !reached_current_a.is_finite() {
        return Err("established reached current must be finite".into());
    }
    if !min_secant_ohm.is_finite() || min_secant_ohm <= 0.0 {
        return Err("certified minimum terminal secant must be finite and positive".into());
    }
    let Some([a, b]) = residual_v else {
        return Ok(NoisyProbeReport {
            status: NoisyProbeStatus::NoObservation,
            outer_current_a: Some([l, h]),
            lower_attained: true,
            upper_attained: true,
        });
    };
    if !a.is_finite() || !b.is_finite() || a > b {
        return Err("signed voltage residual must have finite ordered endpoints".into());
    }

    let cut = |q| Cut { m: reached_current_a, q, r: min_secant_ohm };
    let (lower, upper) = (cut(b.max(0.0)), cut(a.min(0.0)));
    let (lc, uc) = (b >= 0.0, a <= 0.0);
    let (h_to_low, l_to_up) = (lower.compare(h), upper.compare(l));
    if h_to_low == Less || (h_to_low == Equal && !lc)
        || l_to_up == Greater || (l_to_up == Equal && !uc)
    {
        return Ok(NoisyProbeReport {
            status: NoisyProbeStatus::Excluded,
            outer_current_a: None,
            lower_attained: false,
            upper_attained: false,
        });
    }

    let (lo, lower_attained) = match lower.compare(l) {
        Greater => (l, true), // strictly inside the lower constraint
        Equal => (l, lc),
        Less if h_to_low == Equal => (h, lc),
        Less => {
            let (v, exact) = lower.outward([l, h], false);
            (v, exact && lc)
        }
    };
    let (hi, upper_attained) = match upper.compare(h) {
        Less => (h, true), // strictly inside the upper constraint
        Equal => (h, uc),
        Greater if l_to_up == Equal => (l, uc),
        Greater => {
            let (v, exact) = upper.outward([l, h], true);
            (v, exact && uc)
        }
    };
    Ok(NoisyProbeReport {
        status: NoisyProbeStatus::Retained,
        outer_current_a: Some([lo, hi]),
        lower_attained,
        upper_attained,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(p: [f64; 2], m: f64, v: [f64; 2], r: f64) -> NoisyProbeReport {
        condition_noisy_probe(p, m, Some(v), r).unwrap()
    }

    fn assert_band(report: NoisyProbeReport, band: [f64; 2], closed: [bool; 2]) {
        assert_eq!(report.status, NoisyProbeStatus::Retained);
        assert_eq!(report.outer_current_a, Some(band));
        assert_eq!([report.lower_attained, report.upper_attained], closed);
    }

    #[test]
    fn independently_reached_midgap_probe_can_help_even_with_unknown_sign() {
        // Use the 04 synthetic inverse gap, now in SI. This is a conditional
        // new observation, not replay of an old measurement. The current is
        // supplied independently, NOT obtained by multiplying A by nominal J.
        let ua = 1e-6;
        let p = [1810.0 / 64.0 * ua, 1836.0 / 64.0 * ua];
        let m = 1823.0 / 64.0 * ua;
        let report = c(p, m, [-62.5e-6, 62.5e-6], 1000.0);
        let [l, h] = report.outer_current_a.unwrap();
        assert!(p[0] < l && l < m && m < h && h < p[1]);
        assert!(((p[1] - p[0]) / ua - 0.40625).abs() < 2e-14);
        assert!(((h - l) / ua - 0.125).abs() < 2e-14);
        assert_band(c(p, m, [0.0; 2], 1000.0), [m; 2], [true; 2]);
        // Broad sign-ambiguous evidence supplies no gain.
        assert_band(c(p, m, [-1.0, 1.0], 1000.0), p, [true; 2]);
    }

    #[test]
    fn signs_use_no_spurious_upper_slope_or_minimum_distance() {
        let p = [-10.0, 10.0];
        assert_band(c(p, 1.0, [2.0, 4.0], 2.0), [-1.0, 1.0], [true, false]);
        assert_band(c(p, 1.0, [-4.0, -2.0], 2.0), [1.0, 3.0], [false, true]);
        assert_band(c(p, 1.0, [0.0, 4.0], 2.0), [-1.0, 1.0], [true; 2]);
        assert_band(c(p, 1.0, [-4.0, 0.0], 2.0), [1.0, 3.0], [true; 2]);
        assert_band(c(p, 1.0, [-2.0, 4.0], 2.0), [-1.0, 2.0], [true; 2]);
        // Probe need not lie inside the prior at all.
        assert_band(c([-2.0, 0.0], 1.0, [4.0; 2], 2.0), [-1.0, 0.0], [true; 2]);
    }

    #[test]
    fn strict_touch_contradicts_closed_touch_and_missing_do_not() {
        let p = [1.0, 3.0];
        for rep in [
            c(p, 1.0, [1.0; 2], 1.0),
            c(p, 3.0, [-1.0; 2], 1.0),
            c(p, 0.0, [0.0; 2], 1.0),
            c(p, 6.0, [1.0; 2], 1.0),
        ] {
            assert_eq!(rep, NoisyProbeReport {
                status: NoisyProbeStatus::Excluded, outer_current_a: None,
                lower_attained: false, upper_attained: false,
            });
        }
        assert_band(c(p, 1.0, [0.0, 2.0], 1.0), [1.0; 2], [true; 2]);
        assert_band(c(p, 3.0, [-2.0, 0.0], 1.0), [3.0; 2], [true; 2]);
        assert_band(c(p, 4.0, [1.0; 2], 1.0), [3.0; 2], [true; 2]);
        assert_band(c(p, 0.0, [-1.0; 2], 1.0), [1.0; 2], [true; 2]);
        assert_eq!(condition_noisy_probe(p, 999.0, None, 1.0).unwrap(), NoisyProbeReport {
            status: NoisyProbeStatus::NoObservation, outer_current_a: Some(p),
            lower_attained: true, upper_attained: true,
        });
        assert_eq!(c([-0.0, 0.0], -0.0, [-0.0, 0.0], 1.0)
            .outer_current_a.unwrap().map(f64::to_bits), [0, 0]);
    }

    #[test]
    fn division_rounds_outward_and_does_not_confuse_root_existence_with_float_membership() {
        let t = 1.0_f64 / 3.0; // the f64 nearest 1/3 is smaller than 1/3
        let ceil = f64::from_bits(t.to_bits() + 1);
        assert_band(c([-1.0, 1.0], 0.0, [1.0; 2], 3.0), [-ceil, 0.0], [false; 2]);
        assert_band(c([-1.0, 1.0], 0.0, [-1.0; 2], 3.0), [0.0, ceil], [false; 2]);
        assert_eq!(c([-ceil; 2], 0.0, [1.0; 2], 3.0).status, NoisyProbeStatus::Excluded);
        assert_band(c([-t; 2], 0.0, [1.0; 2], 3.0), [-t; 2], [true; 2]);

        let tiny = f64::from_bits(1);
        let below_one = f64::from_bits(1.0f64.to_bits() - 1);
        // The interval has positive real length but contains no binary64.
        assert_band(c([-tiny, tiny], 0.0, [tiny; 2], 2.0), [-tiny, 0.0], [false; 2]);
        assert_band(c([0.0, 2.0], 1.0, [tiny; 2], f64::MAX), [below_one, 1.0], [false; 2]);
        for x in [below_one, 1.0] {
            assert_eq!(c([x; 2], 1.0, [tiny; 2], f64::MAX).status, NoisyProbeStatus::Excluded);
        }
    }

    #[test]
    fn overflow_before_cancellation_never_changes_the_real_interval() {
        let max = f64::MAX;
        let two1023 = f64::from_bits(2046u64 << 52);
        let two971 = f64::from_bits((971u64 + 1023) << 52);
        let p = [-max, max];
        assert!((two1023 / 0.5).is_infinite());
        assert_band(c(p, max, [two1023; 2], 0.5), [-two971, max], [true, false]);
        assert_band(c(p, -max, [-two1023; 2], 0.5), [-max, two971], [false, true]);
        assert_band(c(p, max, [max; 2], 1.0), [0.0, max], [true, false]);
        assert_band(c(p, -max, [-max; 2], 1.0), [-max, 0.0], [false, true]);
        // The mathematical lower cut is beyond the finite binary64 range;
        // the real comparison still preserves the closed finite prior bound.
        assert_band(c(p, max, [max; 2], f64::from_bits(1)), p, [true, false]);
    }

    #[test]
    fn rejects_malformed_inputs_even_if_observation_is_absent() {
        let p = [0.0, 1.0];
        for v in [None, Some([0.0; 2])] {
            for wrong in [[1.0, 0.0], [f64::NAN, 2.0], [0.0, f64::INFINITY]] {
                assert!(condition_noisy_probe(wrong, 0.0, v, 1.0).is_err());
            }
            for wrong in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                assert!(condition_noisy_probe(p, wrong, v, 1.0).is_err());
            }
            for wrong in [-1.0, -0.0, 0.0, f64::NAN, f64::INFINITY] {
                assert!(condition_noisy_probe(p, 0.0, v, wrong).is_err());
            }
        }
        for wrong in [[2.0, 1.0], [f64::NEG_INFINITY, 1.0], [0.0, f64::NAN]] {
            assert!(condition_noisy_probe(p, 0.0, Some(wrong), 1.0).is_err());
        }
    }

    #[test]
    fn independent_integer_forward_witness_oracle() {
        // Enumerate actual probe values in [a,b] and decide whether some
        // straight line through (x,0) also passes through (m,obs) with slope
        // >= r. All coordinates use integral eighths: no quotient or inverse
        // formula. With integer m,a,b and r dividing 4, the nonempty intervals
        // in this fixture always contain an eighth-grid point.
        let mut cases = 0;
        for l in -2..=2 {
            for h in l..=2 {
                for m in -2..=2 {
                    for r in [1, 2, 4] {
                        for a in -3..=3 {
                            for b in a..=3 {
                                let rep = c([l.into(), h.into()], m.into(), [a.into(), b.into()], r.into());
                                let mut found = false;
                                for x8 in -16..=16 {
                                    let dx = 8 * m - x8;
                                    let witness = (8*l..=8*h).contains(&x8)
                                        && (a..=b).any(|v| match dx.cmp(&0) {
                                            Equal => v == 0,
                                            Greater => 8 * v >= r * dx,
                                            Less => 8 * v <= r * dx,
                                        });
                                    let x = f64::from(x8) / 8.0;
                                    let actual = rep.outer_current_a.is_some_and(|[lo, hi]| {
                                        (x > lo || (x == lo && rep.lower_attained))
                                            && (x < hi || (x == hi && rep.upper_attained))
                                    });
                                    assert_eq!(actual, witness, "{l} {h} {m} {r} {a} {b} at {x8}/8");
                                    found |= witness;
                                }
                                assert_eq!(rep.status == NoisyProbeStatus::Retained, found);
                                cases += 1;
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(cases, 6300);
    }
}
