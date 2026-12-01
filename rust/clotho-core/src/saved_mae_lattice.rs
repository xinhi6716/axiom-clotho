//! Exact arithmetic on the binary64 lattice for the saved paired MAE contrast.

use std::cmp::Ordering;

// At most five finite terms per row (including an optional margin), and
// the saved contract bounds rows by 20,000. Each term occupies at most 2,098 bits in units of 2^-1074;
// 34 limbs leave enough room for even the sum of all same-sign terms.
const WORDS: usize = 34;
type Magnitude = [u64; WORDS];

#[derive(Clone, Default)]
pub(crate) struct PairedAbsoluteErrorSum {
    positive: ExactMagnitude,
    negative: ExactMagnitude,
}

#[derive(Clone)]
struct ExactMagnitude(Magnitude);

impl Default for ExactMagnitude {
    fn default() -> Self {
        Self([0; WORDS])
    }
}

impl PairedAbsoluteErrorSum {
    pub(crate) fn add(&mut self, truth: f64, candidate: f64, baseline: f64) {
        // |truth - baseline| - |truth - candidate|, ordered without
        // subtracting; collect exact signed terms without rounding any error.
        self.difference(truth, baseline, true);
        self.difference(truth, candidate, false);
    }

    fn difference(&mut self, a: f64, b: f64, positive: bool) {
        if a != b {
            let a_positive = (a > b) == positive;
            self.term(a, a_positive);
            self.term(b, !a_positive);
        }
    }

    fn term(&mut self, term: f64, plus: bool) {
        let bits = term.to_bits();
        let exponent = ((bits >> 52) & 0x7ff) as usize;
        let mantissa = (bits & ((1 << 52) - 1)) | (u64::from(exponent != 0) << 52);
        let sum = if plus == term.is_sign_positive() {
            &mut self.positive.0
        } else {
            &mut self.negative.0
        };
        let shift = exponent.saturating_sub(1);
        let offset = shift % 64;
        add_word(sum, shift / 64, mantissa << offset);
        if offset != 0 {
            add_word(sum, shift / 64 + 1, mantissa >> (64 - offset));
        }
    }

    /// Compare the already accumulated signed terms without rounding.
    pub(crate) fn direction(&self) -> Ordering {
        self.positive.0.iter().rev().cmp(self.negative.0.iter().rev())
    }

    pub(crate) fn subtract_margin(&mut self, margin: f64) {
        self.term(margin, false);
    }

    /// Compare signed means as unrounded rationals. Both divisors are in
    /// 1..=20,000; the largest cross products add at most 16 carry bits
    /// beyond the raw superaccumulator's populated term bits.
    pub(crate) fn cmp_mean(&self, rows: usize, other: &Self, other_rows: usize) -> Ordering {
        let (r, s) = (rows as u128, other_rows as u128);
        let (mut lcarry, mut rcarry) = (0, 0);
        let mut order = Ordering::Equal;
        for i in 0..WORDS {
            // self * other_rows - other * rows: move negative signed
            // terms to the opposite side and compare unsigned sums.
            let left = u128::from(self.positive.0[i]) * s
                + u128::from(other.negative.0[i]) * r + lcarry;
            let right = u128::from(self.negative.0[i]) * s
                + u128::from(other.positive.0[i]) * r + rcarry;
            let limb_order = (left as u64).cmp(&(right as u64));
            if limb_order != Ordering::Equal {
                order = limb_order;
            }
            lcarry = left >> 64;
            rcarry = right >> 64;
        }
        lcarry.cmp(&rcarry).then(order)
    }

    pub(crate) fn mean(self, rows: usize) -> Option<(f64, Ordering)> {
        self.rounded_ratio(rows as u64)
    }

    /// Average two exact means with no rounding or overflow of either input.
    pub(crate) fn midpoint_mean(&self, rows: usize, other: &Self, other_rows: usize)
        -> (Option<f64>, Ordering)
    {
        let (r, s) = (rows as u64, other_rows as u64);
        let combined = Self {
            positive: scaled_sum(&self.positive, s, &other.positive, r),
            negative: scaled_sum(&self.negative, s, &other.negative, r),
        };
        let sign = combined.direction();
        (combined.rounded_ratio(2 * r * s).map(|(value, _)| value), sign)
    }

    fn rounded_ratio(self, divisor: u64) -> Option<(f64, Ordering)> {
        let direction = self.direction();
        let (mut larger, smaller) = match direction {
            Ordering::Equal => return Some((0.0, direction)),
            Ordering::Greater => (self.positive.0, self.negative.0),
            Ordering::Less => (self.negative.0, self.positive.0),
        };
        let mut borrow = false;
        for (left, right) in larger.iter_mut().zip(smaller) {
            let (difference, borrow_a) = left.overflowing_sub(right);
            let (difference, borrow_b) = difference.overflowing_sub(u64::from(borrow));
            *left = difference;
            borrow = borrow_a || borrow_b;
        }
        debug_assert!(!borrow);
        let value = rounded_mean(larger, divisor)?;
        let value = if value != 0.0 && direction == Ordering::Less { -value } else { value };
        Some((value, direction))
    }
}

fn scaled_sum(a: &ExactMagnitude, a_rows: u64, b: &ExactMagnitude, b_rows: u64)
    -> ExactMagnitude
{
    // At most 20,000 source rows (across the two midpoint groups);
    // each same-sign term is < 2^2098 and is scaled by at most 20,000.
    // Even collecting all terms leaves spare bits in 34 limbs.
    let mut carry = 0_u128;
    let mut combined = ExactMagnitude::default();
    for i in 0..WORDS {
        let value = u128::from(a.0[i]) * u128::from(a_rows)
            + u128::from(b.0[i]) * u128::from(b_rows) + carry;
        combined.0[i] = value as u64;
        carry = value >> 64;
    }
    debug_assert_eq!(carry, 0);
    combined
}

fn add_word(sum: &mut Magnitude, mut slot: usize, mut amount: u64) {
    while amount != 0 {
        let (next, carry) = sum[slot].overflowing_add(amount);
        sum[slot] = next;
        amount = u64::from(carry);
        slot += 1;
    }
}

fn rounded_mean(mut quotient: Magnitude, divisor: u64) -> Option<f64> {
    // Per-limb division is exact, with remainder < divisor <= 2 * 20,000^2.
    let mut remainder = 0_u64;
    for word in quotient.iter_mut().rev() {
        let dividend = (u128::from(remainder) << 64) | u128::from(*word);
        *word = (dividend / u128::from(divisor)) as u64;
        remainder = (dividend % u128::from(divisor)) as u64;
    }

    let highest = quotient.iter().rposition(|&word| word != 0)
        .map_or(0, |i| 64 * i + 63 - quotient[i].leading_zeros() as usize);
    if highest > 2097 {
        return None;
    }
    let shift = highest.saturating_sub(52);
    let slot = shift / 64;
    let offset = shift % 64;
    let significand = (quotient[slot] >> offset)
        | if offset == 0 { 0 } else { quotient[slot + 1] << (64 - offset) };
    let half_order = if shift == 0 {
        (2 * remainder).cmp(&divisor)
    } else {
        let half_slot = (shift - 1) / 64;
        let half_mask = 1_u64 << ((shift - 1) % 64);
        if quotient[half_slot] & half_mask == 0 {
            Ordering::Less
        } else if remainder != 0 || quotient[half_slot] & (half_mask - 1) != 0
            || quotient[..half_slot].iter().any(|&word| word != 0)
        {
            Ordering::Greater
        } else {
            Ordering::Equal
        }
    };
    let floor = if highest < 52 {
        significand
    } else {
        (((highest - 51) as u64) << 52) | (significand & ((1 << 52) - 1))
    };
    let round_up = half_order == Ordering::Greater || (half_order == Ordering::Equal && floor % 2 == 1);
    let value = f64::from_bits(floor + u64::from(round_up));
    value.is_finite().then_some(value)
}
