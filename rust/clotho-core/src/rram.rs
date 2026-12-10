//! Explicit SI/binary64 RRAM readpoints and paired descriptive features.
//! State is declared, never inferred; cycles are not independent devices.
use crate::interval_width::width_at_most;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum State {
    Hrs,
    Lrs,
}
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Acquisition {
    pub batch: String,
    pub wafer: String,
    pub device: String,
    pub cycle: String,
    pub replicate: String,
    pub branch: String,
    pub state: State,
    pub condition: String,
    pub protocol: String,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Conditions {
    pub read_voltage_v: f64,
    pub temperature_k: f64,
    pub read_delay_s: f64,
}
#[derive(Clone, Copy, Debug)]
pub struct Sample {
    pub source_row: usize,
    pub voltage_v: f64,
    pub current_a: f64,
}
#[derive(Clone, Debug)]
pub struct Branch {
    pub acquisition: Acquisition,
    pub conditions: Conditions,
    pub samples: Vec<Sample>,
}
#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub max_bracket_span_v: f64,
    pub assumptions_accepted: bool,
    pub by_condition: bool,
}
#[derive(Clone, Debug)]
pub struct Readpoint {
    pub acquisition: Acquisition,
    pub conditions: Conditions,
    pub current_a: f64,
    pub resistance_ohm: f64,
    pub bracket_span_v: f64,
    pub selected_source_rows: Vec<usize>,
    pub all_source_rows: Vec<usize>,
}
#[derive(Clone, Debug)]
pub struct Pair {
    pub hrs: Readpoint,
    pub lrs: Readpoint,
    pub resistance_ratio: f64,
}
#[derive(Clone, Debug)]
pub struct Features {
    pub batch: String,
    pub wafer: String,
    pub device: String,
    pub condition: String,
    pub protocol: String,
    pub conditions: Conditions,
    pub pairs: Vec<Pair>,
    pub hrs_resistance_median_ohm: f64,
    pub lrs_resistance_median_ohm: f64,
    pub resistance_ratio_median: f64,
    pub ratio_below_one_cycle_count: usize,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RramError {
    InvalidSettings,
    InvalidIdentity,
    InvalidConditions,
    InvalidSample,
    InvalidVoltageOrder,
    ReadVoltageNotBracketed,
    BracketTooWide,
    InvalidCurrent,
    NumericalRange,
    DuplicateAcquisition,
    DuplicateState,
    MissingState,
    IdentityMismatch,
    ReplicateMismatch,
    ResourceLimit,
}
impl fmt::Display for RramError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "RRAM extraction rejected: {:?}", self)
    }
}
impl std::error::Error for RramError {}
fn bounded(x: f64) -> bool {
    x.is_finite() && (x == 0.0 || (1e-150..=1e150).contains(&x.abs()))
}
#[inline(never)]
fn id(x: &str) -> bool {
    let bytes = x.as_bytes();
    let Some(&first) = bytes.first() else {
        return false;
    };
    if matches!(first, b'=' | b'+' | b'-' | b'@') {
        return false;
    }
    if x.is_ascii() {
        // Other ASCII whitespace is already a control character. Byte
        // length and scalar count coincide for this common instrument path.
        bytes.len() <= 128
            && first != b' '
            && bytes[bytes.len() - 1] != b' '
            && !bytes.iter().any(u8::is_ascii_control)
    } else {
        x.trim() == x && x.chars().count() <= 128 && !x.chars().any(char::is_control)
    }
}
fn settings(p: Settings) -> Result<(), RramError> {
    if !p.assumptions_accepted || !bounded(p.max_bracket_span_v) || p.max_bracket_span_v <= 0.0 {
        return Err(RramError::InvalidSettings);
    }
    Ok(())
}
// Exact dyadic fallback for rare cancellation on bounded instrument values.
// A nonzero accepted operand has at most 53 significand bits and a
// significand exponent of at least -551 (floor(log2(1e-150)) - 52).
// A four-product numerator at scale 2^-1120 needs at most 2120 bits
// (4 * 1e300 < 2^999); conversion may shift it by at most 1074 more.
const CANCELLATION_LIMBS: usize = 50;
const DYADIC_SCALE: i32 = -1120;

#[derive(Clone, PartialEq, Eq)]
struct DyadicMagnitude([u64; CANCELLATION_LIMBS]);

impl DyadicMagnitude {
    fn zero() -> Self {
        Self([0; CANCELLATION_LIMBS])
    }
    fn compare(&self, other: &Self) -> std::cmp::Ordering {
        self.0.iter().rev().cmp(other.0.iter().rev())
    }
    fn bits(&self) -> i32 {
        self.0.iter().rposition(|&w| w != 0)
            .map_or(0, |i| (64 * (i + 1)) as i32 - self.0[i].leading_zeros() as i32)
    }
    fn add_word(&mut self, index: usize, mut word: u64) {
        for limb in &mut self.0[index..] {
            if word == 0 {
                return;
            }
            let (sum, carry) = limb.overflowing_add(word);
            *limb = sum;
            word = u64::from(carry);
        }
        debug_assert_eq!(word, 0);
    }
    fn add_product(&mut self, a: f64, b: f64) {
        if a == 0.0 || b == 0.0 {
            return;
        }
        let parts = |value: f64| {
            let bits = value.to_bits();
            let significand = (bits & ((1 << 52) - 1)) | (1 << 52);
            let exponent = ((bits >> 52) & 0x7ff) as i32 - 1075;
            (u128::from(significand), exponent)
        };
        let (m, e) = parts(a);
        let (n, f) = parts(b);
        let product = m * n;
        let shift = (e + f - DYADIC_SCALE) as usize;
        let (index, offset) = (shift / 64, shift % 64);
        let (lo, hi) = (product as u64, (product >> 64) as u64);
        self.add_word(index, lo << offset);
        self.add_word(index + 1, hi << offset);
        if offset != 0 {
            self.add_word(index + 1, lo >> (64 - offset));
            self.add_word(index + 2, hi >> (64 - offset));
        }
    }
    fn subtract(&mut self, other: &Self) {
        let mut borrow = false;
        for (x, &y) in self.0.iter_mut().zip(&other.0) {
            let (r, b1) = x.overflowing_sub(y);
            let (r, b2) = r.overflowing_sub(u64::from(borrow));
            *x = r;
            borrow = b1 || b2;
        }
        debug_assert!(!borrow);
    }
    fn shift_left(&self, shift: i32) -> Self {
        debug_assert!(shift >= 0 && self.bits() + shift <= (64 * CANCELLATION_LIMBS) as i32);
        let (words, offset) = (shift as usize / 64, shift as u32 % 64);
        let mut result = Self::zero();
        for (i, &v) in self.0.iter().enumerate().filter(|(_, v)| **v != 0) {
            result.0[i + words] |= v << offset;
            if offset != 0 && v >> (64 - offset) != 0 {
                result.0[i + words + 1] |= v >> (64 - offset);
            }
        }
        result
    }
    fn halve(&mut self) {
        let mut high = 0;
        for word in self.0.iter_mut().rev() {
            let next_high = *word << 63;
            *word = (*word >> 1) | high;
            high = next_high;
        }
    }
}

fn sum_dyadic_products(terms: &[(f64, f64)]) -> (bool, DyadicMagnitude) {
    let (mut positive, mut negative) = (DyadicMagnitude::zero(), DyadicMagnitude::zero());
    for &(a, b) in terms {
        let target = if a.is_sign_negative() == b.is_sign_negative() {
            &mut positive
        } else {
            &mut negative
        };
        target.add_product(a, b);
    }
    if positive.compare(&negative).is_lt() {
        negative.subtract(&positive);
        (true, negative)
    } else {
        positive.subtract(&negative);
        (false, positive)
    }
}

// Exact signed convex interpolation of the represented SI inputs. Only
// invoked after the physical bracket and exact width gates have passed.
#[cold]
fn exact_opposing_interpolation(
    lo: &Sample,
    hi: &Sample,
    read: f64,
    rounded_nonzero: bool,
) -> Result<f64, RramError> {
    let (negative, numerator) = sum_dyadic_products(&[
        (lo.current_a, hi.voltage_v),
        (-lo.current_a, read),
        (hi.current_a, read),
        (-hi.current_a, lo.voltage_v),
    ]);
    if numerator.bits() == 0 {
        // Keep the exported distinction: a manufactured nonzero residual
        // is a range failure, while an already-zero read is invalid current.
        return Err(if rounded_nonzero {
            RramError::NumericalRange
        } else {
            RramError::InvalidCurrent
        });
    }
    if negative != read.is_sign_negative() {
        return Err(RramError::InvalidCurrent);
    }
    let (_, denominator) = sum_dyadic_products(&[(hi.voltage_v, 1.0), (-lo.voltage_v, 1.0)]);
    let mut exponent = numerator.bits() - denominator.bits();
    let floor_test = if exponent < 0 {
        numerator.shift_left(-exponent).compare(&denominator)
    } else {
        numerator.compare(&denominator.shift_left(exponent))
    };
    if floor_test.is_lt() {
        exponent -= 1;
    }
    // One binary64 rounding, including subnormal and normal boundary ties.
    let quantum = (exponent - 52).max(-1074);
    let (mut remainder, divisor) = if quantum < 0 {
        (numerator.shift_left(-quantum), denominator)
    } else {
        (numerator, denominator.shift_left(quantum))
    };
    let mut quotient = 0_u64;
    let distance = remainder.bits() - divisor.bits();
    if distance >= 0 {
        let mut trial = divisor.shift_left(distance);
        for bit in (0..=distance).rev() {
            if !remainder.compare(&trial).is_lt() {
                remainder.subtract(&trial);
                quotient |= 1_u64 << bit;
            }
            trial.halve();
        }
    }
    let midpoint = remainder.shift_left(1).compare(&divisor);
    if midpoint.is_gt() || (midpoint.is_eq() && quotient & 1 != 0) {
        quotient += 1;
    }
    if quotient == 0 {
        return Err(RramError::NumericalRange);
    }
    // The significand includes its hidden bit for normal numbers, so
    // adding it to the exponent field also handles a rounding carry.
    let magnitude = (((quantum + 1074) as u64) << 52) + quotient;
    Ok(f64::from_bits((u64::from(negative) << 63) | magnitude))
}

/// Extract measured current or adjacent linear interpolation in acquisition order.
/// The nearer endpoint supplies the offset, so reversing an otherwise valid
/// sweep does not change the result or lose a small endpoint weight.
/// No sorting to repair branches, extrapolation, unsigned current, or state inference.
pub fn extract_branch(b: &Branch, p: Settings) -> Result<Readpoint, RramError> {
    settings(p)?;
    let a = &b.acquisition;
    if [
        &a.batch,
        &a.wafer,
        &a.device,
        &a.cycle,
        &a.replicate,
        &a.branch,
        &a.condition,
        &a.protocol,
    ]
    .iter()
    .any(|s| !id(s))
    {
        return Err(RramError::InvalidIdentity);
    }
    let c = b.conditions;
    if ![c.read_voltage_v, c.temperature_k, c.read_delay_s]
        .iter()
        .all(|x| bounded(*x))
        || c.read_voltage_v == 0.0
        || c.temperature_k <= 0.0
        || c.read_delay_s < 0.0
    {
        return Err(RramError::InvalidConditions);
    }
    let s = &b.samples;
    if s.is_empty() || s.len() > 1000 {
        return Err(RramError::ResourceLimit);
    }
    if s.iter().any(|q| q.source_row < 2 || !bounded(q.voltage_v) || !bounded(q.current_a)) {
        return Err(RramError::InvalidSample);
    }
    // Monotone acquisition row numbers prove uniqueness without an index.
    // Other orders remain valid; check their exact IDs in disposable scratch.
    let rows_ascending = s[0].source_row <= s[s.len() - 1].source_row;
    if !s.windows(2).all(|w| {
        if rows_ascending {
            w[0].source_row < w[1].source_row
        } else {
            w[0].source_row > w[1].source_row
        }
    }) {
        let duplicate = if s.len() <= 8 {
            // At most 28 comparisons, avoiding allocation for short sweeps.
            s.iter().enumerate().any(|(i, sample)| {
                s[..i].iter().any(|prior| prior.source_row == sample.source_row)
            })
        } else {
            let mut rows: Vec<_> = s.iter().map(|q| q.source_row).collect();
            rows.sort_unstable();
            rows.windows(2).any(|w| w[0] == w[1])
        };
        if duplicate {
            return Err(RramError::InvalidSample);
        }
    }
    let voltage_ascending = s[0].voltage_v <= s[s.len() - 1].voltage_v;
    if !s.windows(2).all(|w| {
        if voltage_ascending {
            w[0].voltage_v < w[1].voltage_v
        } else {
            w[0].voltage_v > w[1].voltage_v
        }
    }) {
        return Err(RramError::InvalidVoltageOrder);
    }
    // Search the validated axis only. Keep adjacent endpoints in acquisition
    // order so selected_source_rows never changes on descending sweeps.
    let lookup = s.binary_search_by(|q| {
        let order = q.voltage_v.partial_cmp(&c.read_voltage_v).unwrap();
        if voltage_ascending { order } else { order.reverse() }
    });
    let (current, span, selected) =
        if let Ok(index) = lookup {
            let q = &s[index];
            (q.current_a, 0.0, vec![q.source_row])
        } else {
            let index = lookup.unwrap_err();
            if index == 0 || index == s.len() {
                return Err(RramError::ReadVoltageNotBracketed);
            }
            let w = &s[index - 1..=index];
            let hi = w[0].voltage_v.max(w[1].voltage_v);
            let lo = w[0].voltage_v.min(w[1].voltage_v);
            let span =
                width_at_most(lo, hi, p.max_bracket_span_v).ok_or(RramError::BracketTooWide)?;
            // The small weight must come from a small voltage difference,
            // not from subtracting a nearly unit weight from one. Prefer the
            // lower voltage on a tie, independent of acquisition order.
            let d0 = (c.read_voltage_v - w[0].voltage_v).abs();
            let d1 = (c.read_voltage_v - w[1].voltage_v).abs();
            let (near, far, offset) =
                if d0 < d1 || (d0 == d1 && w[0].voltage_v < w[1].voltage_v) {
                    (&w[0], &w[1], d0)
                } else {
                    (&w[1], &w[0], d1)
                };
            let t = offset / span;
            if !(0.0 < t && t < 1.0) {
                return Err(RramError::NumericalRange);
            }
            // Preserve a constant segment exactly. Rounding two weighted
            // products can otherwise invent a current difference, even
            // against an exact read with the very same endpoint current.
            let current = if near.current_a == far.current_a {
                near.current_a
            } else {
                // When offset/span is subnormal, rounding that ratio first
                // loses precision that multiplying by a large current would
                // otherwise retain. In this branch span is necessarily large
                // (bounded nonzero input voltages are normal), so current/span
                // is normal for nonzero current and cannot overflow.
                let far_term = if t < f64::MIN_POSITIVE {
                    (far.current_a / span) * offset
                } else {
                    far.current_a * t
                };
                let near_term = near.current_a * (1.0 - t);
                let estimate = near_term + far_term;
                // At cancellation the rounded weight products cannot
                // resolve current sign or magnitude. Recompute from the
                // original measured endpoints, not the rounded offsets.
                if ((near_term > 0.0 && far_term < 0.0)
                    || (near_term < 0.0 && far_term > 0.0))
                    && estimate.abs()
                        <= (8.0 * f64::EPSILON) * near_term.abs().max(far_term.abs())
                {
                    let (low, high) = if near.voltage_v < far.voltage_v {
                        (near, far)
                    } else {
                        (far, near)
                    };
                    exact_opposing_interpolation(low, high, c.read_voltage_v, estimate != 0.0)?
                } else {
                    // Rounding the weights separately can extrapolate even
                    // between distinct, adjacent measured currents.
                    estimate.clamp(
                        near.current_a.min(far.current_a),
                        near.current_a.max(far.current_a),
                    )
                }
            };
            (current, span, vec![w[0].source_row, w[1].source_row])
        };
    if current == 0.0 || (current > 0.0) != (c.read_voltage_v > 0.0) {
        return Err(RramError::InvalidCurrent);
    }
    let resistance = c.read_voltage_v / current;
    if !current.is_finite() || !resistance.is_finite() || resistance <= 0.0 {
        return Err(RramError::NumericalRange);
    }
    Ok(Readpoint {
        acquisition: a.clone(),
        conditions: c,
        current_a: current,
        resistance_ohm: resistance,
        bracket_span_v: span,
        selected_source_rows: selected,
        all_source_rows: s.iter().map(|q| q.source_row).collect(),
    })
}
fn median(values: &mut [f64]) -> f64 {
    let mid = values.len() / 2;
    let even = values.len() % 2 == 0;
    let (lo, hi) = if values.len() < 64 {
        values.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
        (values[mid - usize::from(even)], values[mid])
    } else if values[0] <= values[values.len() - 1] && values.windows(2).all(|p| p[0] <= p[1]) {
        (values[mid - usize::from(even)], values[mid])
    } else if values[0] > values[values.len() - 1] && values.windows(2).all(|p| p[0] >= p[1]) {
        let upper_index = values.len() - 1 - mid;
        (values[upper_index + usize::from(even)], values[upper_index])
    } else {
        // The values are finite, positive and have no stable tie identity.
        // A single order-statistic partition suffices; for even lengths
        // the largest value below the partition is the lower middle.
        let (left, hi, _) = values.select_nth_unstable_by(mid, |a, b| a.partial_cmp(b).unwrap());
        let lo = if even {
            left.iter().copied().fold(0.0, f64::max)
        } else {
            *hi
        };
        (lo, *hi)
    };
    if !even {
        hi
    } else {
        // All admitted values are finite and positive. Sum first when safe
        // so halving a subnormal difference cannot round away a half-step.
        // At huge magnitudes, halve first to avoid overflowing the sum.
        if hi <= f64::MAX / 2.0 {
            (lo + hi) / 2.0
        } else {
            lo / 2.0 + hi / 2.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{id, median};

    #[test]
    fn acquisition_ids_match_scalar_contract_across_boundaries() {
        fn scalar(s: &str) -> bool {
            !s.is_empty()
                && s.trim() == s
                && s.chars().count() <= 128
                && !s.chars().any(char::is_control)
                && !s.starts_with(['=', '+', '-', '@'])
        }
        // ASCII control/space trimming, spreadsheet markers and Unicode
        // scalars are distinct cases. Interior ASCII/Unicode space is legal.
        for c in (0..=0x3000).chain([0x2028, 0x2029, 0x1f642, 0x10ffff])
            .filter_map(char::from_u32)
        {
            for sample in [c.to_string(), format!("{}word", c),
                           format!("a{}b", c), format!("word{}", c)] {
                assert_eq!(id(&sample), scalar(&sample), "{sample:?}");
            }
        }
        for value in ["a", "測", "🧪", "a🧪", " ", "💡 ", "=é"] {
            for n in [0, 1, 16, 127, 128, 129, 256] {
                let sample = value.repeat(n);
                assert_eq!(id(&sample), scalar(&sample), "{sample:?}");
            }
        }
    }

    #[test]
    fn selection_median_matches_full_sort_for_both_parities_and_orderings() {
        let mut seed = 37839_u64;
        for len in [1, 2, 3, 63, 64, 65, 66, 127, 128, 255, 256, 499, 500] {
            for variant in 0..64 {
                let mut values: Vec<_> = (0..len).map(|i| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    match variant % 8 {
                        0 => f64::from_bits(1 + seed % 32),
                        1 => f64::from_bits(f64::MAX.to_bits() - seed % 32),
                        2 => (i + 1) as f64,
                        3 => (len - i) as f64,
                        4 => 7.0,
                        5 => 1.0 + (seed % 13) as f64,
                        6 => if i % 2 == 0 { f64::MAX } else { f64::from_bits(1) },
                        _ => f64::from_bits(1 + seed % f64::MAX.to_bits()),
                    }
                }).collect();
                let mut ordered = values.clone();
                ordered.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let mid = len / 2;
                let b = ordered[mid];
                let expected = if len % 2 == 1 { b } else {
                    let a = ordered[mid - 1];
                    if b <= f64::MAX / 2.0 { (a + b) / 2.0 } else { a / 2.0 + b / 2.0 }
                };
                assert_eq!(median(&mut values).to_bits(), expected.to_bits(), "len={len}, variant={variant}");
            }
        }
    }

    #[test]
    fn positive_median_handles_subnormal_ties_and_overflowing_sums() {
        let tiny = |bits| f64::from_bits(bits);
        assert_eq!(median(&mut [tiny(1), tiny(2)]).to_bits(), 2);
        assert_eq!(median(&mut [tiny(2), tiny(3)]).to_bits(), 2);
        assert_eq!(median(&mut [f64::MAX, f64::MAX]), f64::MAX);
        assert_eq!(median(&mut [tiny(1), f64::MAX]), f64::MAX / 2.0);
    }
}

fn pair_median(
    pairs: &[Pair],
    scratch: &mut Vec<f64>,
    field: impl Fn(&Pair) -> f64,
) -> f64 {
    if let [pair] = pairs {
        return field(pair);
    }
    scratch.clear();
    scratch.extend(pairs.iter().map(field));
    median(scratch)
}

/// Reject the entire cohort on invalid or incomplete acquisitions. Device IDs are
/// globally unique, condition labels denote one protocol, and medians never pool
/// devices or conditions. Output is sorted by device and condition, then cycle.
pub fn extract_cohort(branches: &[Branch], p: Settings) -> Result<Vec<Features>, RramError> {
    settings(p)?;
    if branches.is_empty() || branches.len() > 1000 {
        return Err(RramError::ResourceLimit);
    }
    let sample_count = branches.iter().map(|b| b.samples.len()).sum::<usize>();
    if sample_count > 10000 {
        return Err(RramError::ResourceLimit);
    }
    let mut devices = BTreeMap::new();
    let mut declarations = BTreeMap::new();
    let mut repeats = BTreeMap::new();
    let mut acquisitions = BTreeSet::new();
    let mut rows = BTreeSet::new();
    let mut indexed_rows = None::<HashSet<usize>>;
    // Compact keys keep canonical device/cycle order. Fixed state slots
    // share one allocation rather than putting a separate tree on each cycle.
    let mut pairs: BTreeMap<(&str, &str), usize> = BTreeMap::new();
    let mut states = Vec::with_capacity(branches.len() / 2);
    for b in branches {
        let point = extract_branch(b, p)?;
        let a = &b.acquisition;
        let identity = (&a.batch, &a.wafer, &a.condition);
        let prev = devices.entry(&a.device).or_insert(identity);
        if prev.0 != identity.0 || prev.1 != identity.1 || (!p.by_condition && prev.2 != identity.2)
        {
            return Err(RramError::IdentityMismatch);
        }
        let declaration = (b.conditions, &a.protocol);
        if *declarations.entry(&a.condition).or_insert(declaration) != declaration {
            return Err(RramError::InvalidConditions);
        }
        if *repeats.entry((&a.device, &a.replicate)).or_insert(&a.cycle) != &a.cycle {
            return Err(RramError::ReplicateMismatch);
        }
        if !acquisitions.insert((&a.device, &a.cycle, &a.branch)) {
            return Err(RramError::DuplicateAcquisition);
        }
        // Source identity is checked in the original acquisition order.
        // Only switch indexes once enough distinct samples have been seen
        // to amortize hashing; never iterate this index to produce output.
        if let Some(index) = &mut indexed_rows {
            if b.samples.iter().any(|q| !index.insert(q.source_row)) {
                return Err(RramError::InvalidSample);
            }
        } else {
            if b.samples.iter().any(|q| !rows.insert(q.source_row)) {
                return Err(RramError::InvalidSample);
            }
            if rows.len() >= 256 && sample_count.saturating_sub(rows.len()) >= 768 {
                let mut index = HashSet::with_capacity(sample_count);
                index.extend(std::mem::take(&mut rows));
                indexed_rows = Some(index);
            }
        }
        let index = *pairs.entry((&a.device, &a.cycle)).or_insert_with(|| {
            let index = states.len();
            states.push(([None, None], a.condition.as_str()));
            index
        });
        let [hrs, lrs] = &mut states[index].0;
        let slot = match a.state {
            State::Hrs => hrs,
            State::Lrs => lrs,
        };
        if slot.replace(point).is_some() {
            return Err(RramError::DuplicateState);
        }
    }
    // Device and condition strings remain borrowed from the declared
    // branches until one owned output record is emitted for each group.
    let mut groups: BTreeMap<(&str, &str), Vec<Pair>> = BTreeMap::new();
    for ((device, _), index) in pairs {
        let (slots, condition) = &mut states[index];
        let [hrs, lrs] = std::mem::take(slots);
        let hrs = hrs.ok_or(RramError::MissingState)?;
        let lrs = lrs.ok_or(RramError::MissingState)?;
        if hrs.acquisition.replicate != lrs.acquisition.replicate {
            return Err(RramError::ReplicateMismatch);
        }
        if hrs.acquisition.condition != lrs.acquisition.condition
            || hrs.conditions != lrs.conditions
        {
            return Err(RramError::InvalidConditions);
        }
        // Both states share the same signed read voltage, which cancels.
        // Form the ratio before rounding individual resistances: nearby
        // currents can map to the same binary64 resistance.
        let ratio = lrs.current_a / hrs.current_a;
        if !ratio.is_finite() || ratio <= 0.0 {
            return Err(RramError::NumericalRange);
        }
        groups
            .entry((device, *condition))
            .or_default()
            .push(Pair {
                hrs,
                lrs,
                resistance_ratio: ratio,
            });
    }
    // The three medians use the same number of scalar values per group.
    // Refill one workspace as needed instead of allocating per field.
    let mut median_scratch = Vec::new();
    Ok(groups
        .into_iter()
        .map(|((device, condition), pairs)| {
            let first = &pairs[0].hrs;
            Features {
                batch: first.acquisition.batch.clone(),
                wafer: first.acquisition.wafer.clone(),
                device: device.to_owned(),
                condition: condition.to_owned(),
                protocol: first.acquisition.protocol.clone(),
                conditions: first.conditions,
                hrs_resistance_median_ohm: pair_median(&pairs, &mut median_scratch, |p| p.hrs.resistance_ohm),
                lrs_resistance_median_ohm: pair_median(&pairs, &mut median_scratch, |p| p.lrs.resistance_ohm),
                resistance_ratio_median: pair_median(&pairs, &mut median_scratch, |p| p.resistance_ratio),
                ratio_below_one_cycle_count: pairs
                    .iter()
                    .filter(|p| p.resistance_ratio < 1.0)
                    .count(),
                pairs,
            }
        })
        .collect())
}
