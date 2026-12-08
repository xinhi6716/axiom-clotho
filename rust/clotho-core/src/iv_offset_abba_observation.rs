//! Observed A, B, B, A current contrast at four ordered acquisition times.
//!
//! For measured currents y, the contrast is (y0 - y1 - y2 + y3)/2. Its
//! weights always cancel a common offset. They cancel every common affine
//! function of elapsed time exactly iff t0+t3 == t1+t2 (not necessarily four
//! equally spaced times). No tolerance is applied to the supplied binary64
//! timestamps; a rounded or commanded timestamp is not an acquisition record.
//!
//! The result is a contrast of the readings, not evidence for the assumed
//! drift law, a stationary arm response, nondisturbing reads, intrinsic
//! device physics or transfer to another device. The caller must bind the
//! acquisition order, A/B identities, units and calibration to their source.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AbbaStatus {
    /// A finite real interval was reduced. Its binary64 enclosure may require
    /// a missing outer wing if an endpoint extends beyond finite binary64.
    Bounded,
    /// At least one reading is absent. See `balanced` for the time gate.
    MissingReadings,
    /// All readings are present, but the exact time balance does not hold.
    UnbalancedTimes,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AbbaObservation {
    pub status: AbbaStatus,
    /// Exact balance of the four supplied finite binary64 times.
    pub balanced: bool,
    /// Zero-based ordinals in acquisition order.
    pub missing_ordinals: Vec<usize>,
    /// Outer None = not issued. Within an issued [lower,upper], None denotes
    /// an unrepresentable outward wing, not a missing source observation.
    pub contrast_a: Option<[Option<f64>; 2]>,
}

// Every finite binary64 is an integer multiple of 2^-1074 and its magnitude
// in those units uses at most 2098 bits. Four magnitudes sum to <2^2100,
// leaving twelve headroom bits in these 33 words, independent of cancellation.
const WORDS: usize = 33;
const FRAC: u64 = (1_u64 << 52) - 1;

struct ExactSum {
    magnitude: [u64; WORDS],
    negative: bool,
}

impl ExactSum {
    // Accumulate four signed terms exactly. Each input contributes at most
    // two unsigned 64-bit chunks, signed in a wider temporary coefficient.
    fn four(terms: [f64; 4]) -> Self {
        let mut coeff = [0_i128; WORDS];
        for x in terms {
            debug_assert!(x.is_finite());
            let bits = x.to_bits();
            let exp = ((bits >> 52) & 0x7ff) as usize;
            let m = (bits & FRAC) | (u64::from(exp != 0) << 52);
            let shift = exp.saturating_sub(1);
            let i = shift / 64;
            let chunk = (m as u128) << (shift % 64);
            let sign = if bits >> 63 == 0 { 1_i128 } else { -1 };
            coeff[i] += sign * (chunk as u64 as i128);
            coeff[i + 1] += sign * ((chunk >> 64) as i128);
        }
        let mut mag = [0_u64; WORDS];
        let mut carry = 0_i128;
        for (word, c) in mag.iter_mut().zip(coeff) {
            let sum = c + carry;
            *word = sum as u64;
            carry = sum >> 64;
        }
        debug_assert!(carry == 0 || carry == -1);
        let negative = carry < 0;
        if negative {
            // Convert the fixed-width two's-complement integer to |sum|.
            let mut one = true;
            for word in &mut mag {
                let (result, next) = (!*word).overflowing_add(u64::from(one));
                *word = result;
                one = next;
            }
        }
        Self { magnitude: mag, negative }
    }

    fn is_zero(&self) -> bool {
        self.magnitude.iter().all(|&word| word == 0)
    }

    // Convert (exact sum)/2, in units of 2^-1075, directly to the tight
    // outward binary64 brackets. Never round an intermediate sum or half.
    fn half_bracket(&self) -> [Option<f64>; 2] {
        let w = &self.magnitude;
        let Some(i) = w.iter().rposition(|&word| word != 0) else {
            return [Some(0.0), Some(0.0)];
        };
        let highest = i * 64 + 63 - w[i].leading_zeros() as usize;
        // At least one bit is lost even in the subnormal lattice. For normal
        // outputs retain the leading 53 bits. Sticky = any lost one-bit.
        let shift = highest.saturating_sub(52).max(1);
        let (j, off) = (shift / 64, shift % 64);
        let mut retained = w[j] >> off;
        if off != 0 {
            retained |= w[j + 1] << (64 - off);
        }
        let sticky = w[..j].iter().any(|&word| word != 0)
            || w[j] & ((1_u64 << off) - 1) != 0;
        // For a normal, the hidden bit promotes the encoded exponent; this
        // also covers subnormals where shift=1 and the hidden bit is absent.
        let bits = (((shift - 1) as u64) << 52) + retained;
        let max = f64::MAX.to_bits();
        let floor = Some(f64::from_bits(bits.min(max)));
        let ceil_bits = bits + u64::from(sticky);
        let ceil = (ceil_bits <= max).then(|| f64::from_bits(ceil_bits));
        if self.negative {
            let neg = |v: f64| if v == 0.0 { 0.0 } else { -v };
            [ceil.map(neg), floor.map(neg)]
        } else {
            [floor, ceil]
        }
    }
}

/// Reduce already observed closed current intervals in amperes. Validate all
/// present intervals even on a HOLD. A missing ordinate is never zero-filled.
/// For balanced complete inputs, the exact extrema over the product of the
/// four marginal intervals have directed (not nearest) binary64 endpoints.
pub fn reduce_abba_observation(
    times: [f64; 4],
    readings: [Option<[f64; 2]>; 4],
) -> Result<AbbaObservation, String> {
    if !times.iter().all(|t| t.is_finite()) || times.windows(2).any(|w| w[0] >= w[1]) {
        return Err("ABBA acquisition times must be finite and strictly increasing".into());
    }
    let mut missing_ordinals = Vec::new();
    for (i, reading) in readings.iter().enumerate() {
        match reading {
            None => missing_ordinals.push(i),
            Some([lo, hi]) if !lo.is_finite() || !hi.is_finite() || lo > hi => {
                return Err(format!("Invalid closed current interval at ABBA ordinal {i}"));
            }
            Some(_) => {}
        }
    }
    let balanced = ExactSum::four([times[0], -times[1], -times[2], times[3]]).is_zero();
    let (status, contrast_a) = if !missing_ordinals.is_empty() {
        (AbbaStatus::MissingReadings, None)
    } else if !balanced {
        (AbbaStatus::UnbalancedTimes, None)
    } else {
        let [a0, b1, b2, a3] = readings.map(Option::unwrap);
        let lo = ExactSum::four([a0[0], -b1[1], -b2[1], a3[0]]).half_bracket()[0];
        let hi = ExactSum::four([a0[1], -b1[0], -b2[0], a3[1]]).half_bracket()[1];
        (AbbaStatus::Bounded, Some([lo, hi]))
    };
    Ok(AbbaObservation { status, balanced, missing_ordinals, contrast_a })
}

#[cfg(test)]
mod tests {
    use super::*;

    const T: [f64; 4] = [0.0, 2.0, 7.0, 9.0];

    fn points(v: [f64; 4]) -> [Option<[f64; 2]>; 4] {
        v.map(|x| Some([x, x]))
    }

    fn bounds(v: [f64; 4]) -> [Option<f64>; 2] {
        reduce_abba_observation(T, points(v)).unwrap().contrast_a.unwrap()
    }

    #[test]
    fn unequal_spacing_removes_a_common_affine_term_not_quadratic_drift() {
        let base = [3.5, -1.25, -1.25, 3.5];
        let linear = std::array::from_fn(|i| base[i] - 9.0 + 4.0 * T[i]);
        let quad = std::array::from_fn(|i| base[i] + T[i] * T[i]);
        assert_eq!(bounds(base), [Some(4.75); 2]);
        assert_eq!(bounds(linear), bounds(base));
        assert_eq!(bounds(quad), [Some(18.75); 2]);
        let reflected = reduce_abba_observation([-9.0, -7.0, -2.0, 0.0], points(base)).unwrap();
        assert_eq!(reflected.status, AbbaStatus::Bounded);
        assert!(reflected.balanced && reflected.missing_ordinals.is_empty());
    }

    #[test]
    fn exact_clock_balance_distinguishes_rounding_and_invisible_single_ulp() {
        // Both ordinary sums round to g+2 though the exact difference is 0.75.
        let g = 9_007_199_254_740_992.0;
        let t = [0.0, 1.25, g, g + 2.0];
        assert_eq!(t[0] + t[3], t[1] + t[2]);
        for times in [t, [0.0, f64::from_bits(2.0_f64.to_bits() + 1), g, g + 2.0]] {
            let r = reduce_abba_observation(times, points([0.0; 4])).unwrap();
            assert_eq!(r.status, AbbaStatus::UnbalancedTimes);
            assert!(!r.balanced && r.contrast_a.is_none());
        }
        let pass = reduce_abba_observation([0.0, 2.0, g, g + 2.0], points([0.0; 4])).unwrap();
        assert!(pass.balanced);
        // At the top end even both sums overflowing to +infinity is a
        // meaningless equality; the exact predicate separates the two cases.
        let x = |d: u64| f64::from_bits(f64::MAX.to_bits() - d);
        let good = [x(3), x(2), x(1), x(0)];
        let bad = [x(4), x(2), x(1), x(0)];
        for (times, balanced) in [(good, true), (bad, false)] {
            assert!((times[0] + times[3]).is_infinite());
            assert!((times[1] + times[2]).is_infinite());
            assert_eq!(reduce_abba_observation(times, points([0.0; 4])).unwrap().balanced, balanced);
        }
    }

    #[test]
    fn missing_values_hold_independently_of_time_balance_and_validate_every_input() {
        let y = [None, Some([0.0, 1.0]), None, None];
        for (times, expected) in [(T, true), ([0.0, 2.0, 7.0, 9.25], false)] {
            let r = reduce_abba_observation(times, y).unwrap();
            assert_eq!(r.status, AbbaStatus::MissingReadings);
            assert_eq!(r.balanced, expected);
            assert_eq!(r.missing_ordinals, vec![0, 2, 3]);
            assert_eq!(r.contrast_a, None);
        }
        for times in [[0.0, 0.0, 1.0, 2.0], [0.0, 2.0, 1.0, 3.0], [0.0, 1.0, 2.0, f64::INFINITY],
                      [0.0, 1.0, f64::NAN, 4.0], [-0.0, 0.0, 2.0, 3.0]] {
            assert!(reduce_abba_observation(times, [None; 4]).is_err());
        }
        for invalid in [[2.0, 1.0], [0.0, f64::INFINITY], [f64::NEG_INFINITY, 0.0], [f64::NAN, 4.0]] {
            assert!(reduce_abba_observation(T, [None, None, None, Some(invalid)]).is_err());
        }
    }

    #[test]
    fn cancellation_preserves_crumbs_and_avoids_false_overflow() {
        let m = f64::MAX;
        let tiny = f64::from_bits(1);
        assert_eq!(bounds([m, m, m, m]), [Some(0.0); 2]);
        assert_eq!(bounds([m, 0.0, 0.0, m]), [Some(m); 2]);
        assert_eq!(bounds([m, -m, m, m]), [Some(m); 2]);
        assert_eq!(bounds([m, -tiny, m, tiny]), [Some(tiny); 2]);
        assert_eq!(bounds([-m, tiny, -m, -tiny]), [Some(-tiny); 2]);
        assert_eq!(bounds([m, -m, -m, m]), [Some(m), None]);
        assert_eq!(bounds([-m, m, m, -m]), [None, Some(-m)]);
        // Only half of the smallest subnormal beyond MAX, not a wholesale
        // exponent increase, also has no finite outward upper endpoint.
        assert_eq!(bounds([m, -tiny, 0.0, m]), [Some(m), None]);
        let previous = f64::from_bits(m.to_bits() - 1);
        assert_eq!(bounds([m, tiny, 0.0, m]), [Some(previous), Some(m)]);
    }

    #[test]
    fn directed_rounding_covers_half_subnormals_and_binade_edges() {
        let tiny = f64::from_bits(1);
        assert_eq!(bounds([tiny, 0.0, 0.0, 0.0]), [Some(0.0), Some(tiny)]);
        assert_eq!(bounds([-tiny, 0.0, 0.0, 0.0]), [Some(-tiny), Some(0.0)]);
        let next_one = f64::from_bits(1.0_f64.to_bits() + 1);
        assert_eq!(bounds([1.0, 0.0, 0.0, next_one]), [Some(1.0), Some(next_one)]);
        let prev_one = f64::from_bits(1.0_f64.to_bits() - 1);
        assert_eq!(bounds([1.0, 0.0, 0.0, prev_one]), [Some(prev_one), Some(1.0)]);
        let normal = f64::MIN_POSITIVE;
        let sub = f64::from_bits(normal.to_bits() - 1);
        assert_eq!(bounds([normal, 0.0, 0.0, sub]), [Some(sub), Some(normal)]);
        assert_eq!(bounds([-0.0; 4]).map(|x| x.unwrap().to_bits()), [0; 2]);
    }

    #[test]
    fn interval_extrema_equal_all_sixteen_corner_oracle_on_an_integer_grid() {
        let boxes = [[-5., -2.], [-3., 2.], [0., 0.], [1., 4.]];
        for a in boxes { for b in boxes { for c in boxes { for d in boxes {
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            for p in a { for q in b { for r in c { for s in d {
                let z = (p - q - r + s) * 0.5;
                lo = lo.min(z); hi = hi.max(z);
            }}}}
            let e = reduce_abba_observation(T, [a,b,c,d].map(Some)).unwrap();
            assert_eq!(e.contrast_a, Some([Some(lo), Some(hi)]));
        }}}}
    }
}
