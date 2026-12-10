//! Plan two achieved-point reference acquisitions before a fifth fixture target.
//! With known rates and one offset-corrected monitor, this minimizes an exact
//! hard halfwidth over the four preregistered prior slots, not observed labels.
use crate::{
    iv_forest_rational::Rat, iv_short_clock_moments::Exact, iv_square_joint_exact_triplet::cf,
};
use std::collections::BTreeSet;

pub type Fraction = [i64; 2];

#[derive(Clone, Debug)]
pub struct Clock {
    pub origin_s: Fraction,
    pub spacing_s: Fraction,
    pub registered_s: Fraction,
    pub as_of_s: Fraction,
}
#[derive(Clone, Debug)]
pub struct Slot {
    pub tick: u8,
    pub id: String,
    pub eligible: bool,
    pub halfwidth: Fraction,
    pub max_receipt_delay_s: Fraction,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    pub ticks: [u8; 2],
    pub ids: [String; 2],
    pub weights_cf: [Exact; 2],
    pub halfwidth_cf: Exact,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub pairs: Vec<Row>,
    pub optimal_indices: Vec<usize>,
    pub latest_index: Option<usize>,
    pub optimal_tick_zero_indices: Vec<usize>,
    pub availability: Vec<(u8, &'static str)>,
}
fn n(a: i64) -> Rat {
    Rat::from_i64(a)
}
fn q([a, b]: Fraction) -> Result<Rat, &'static str> {
    if b <= 0 {
        return Err("fraction denominator must be positive");
    }
    Ok(n(a).div(&n(b)))
}
fn power(r: &Rat, k: u8) -> Rat {
    (0..k).fold(n(1), |a, _| a.mul(r))
}
fn magnitude(r: &Rat) -> Rat {
    if *r < n(0) {
        n(0).sub(r)
    } else {
        r.clone()
    }
}

/// A negative realized receipt slack is never treated as more error. The
/// latest possible receipt must be strictly before the fifth-point acquisition.
pub fn plan(clock: &Clock, rates: [Fraction; 2], slots: &[Slot; 4]) -> Result<Plan, &'static str> {
    let zero = n(0);
    let one = n(1);
    let [r, s] = [q(rates[0])?, q(rates[1])?];
    if r == s || r <= zero || s <= zero || r >= one || s >= one {
        return Err("expected two distinct known fixture rates in (0,1)");
    }
    let origin = q(clock.origin_s)?;
    let h = q(clock.spacing_s)?;
    let registered = q(clock.registered_s)?;
    let as_of = q(clock.as_of_s)?;
    if h <= zero || registered >= as_of {
        return Err("require positive step and prior registration before plan");
    }
    let target = origin.add(&h.mul(&n(4)));
    let mut ordered: Vec<&Slot> = slots.iter().collect();
    ordered.sort_by_key(|x| x.tick);
    let mut ids = BTreeSet::new();
    let mut usable = Vec::new();
    let mut status = Vec::with_capacity(4);
    for (tick, x) in ordered.into_iter().enumerate() {
        if usize::from(x.tick) != tick
            || x.id.is_empty()
            || x.id.len() > 64
            || !x
                .id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
            || !ids.insert(x.id.as_str())
        {
            return Err("expected distinct valid slot ids and exactly the four ticks 0..3");
        }
        let e = q(x.halfwidth)?;
        let lag = q(x.max_receipt_delay_s)?;
        if e < zero || lag < zero {
            return Err("error halfwidth and receipt delay must be nonnegative");
        }
        let acquired = origin.add(&h.mul(&n(tick as i64)));
        let reason = if !x.eligible {
            "ineligible"
        } else if acquired <= as_of {
            "not_strictly_future"
        } else if acquired.add(&lag) >= target {
            "not_guaranteed_before_target"
        } else {
            usable.push((x, e));
            "eligible"
        };
        status.push((x.tick, reason));
    }
    let mut pairs = Vec::new();
    let mut sizes = Vec::new();
    let tgt = (power(&r, 4), power(&s, 4));
    for i in 0..usable.len() {
        for j in i + 1..usable.len() {
            let (a, ea) = &usable[i];
            let (b, eb) = &usable[j];
            // Determine the two signed weights that reproduce both modes.
            let (ra, sa) = (power(&r, a.tick), power(&s, a.tick));
            let (rb, sb) = (power(&r, b.tick), power(&s, b.tick));
            let det = ra.mul(&sb).sub(&rb.mul(&sa));
            debug_assert!(det != zero);
            let wa = tgt.0.mul(&sb).sub(&rb.mul(&tgt.1)).div(&det);
            let wb = ra.mul(&tgt.1).sub(&tgt.0.mul(&sa)).div(&det);
            let hw = magnitude(&wa).mul(ea).add(&magnitude(&wb).mul(eb));
            pairs.push(Row {
                ticks: [a.tick, b.tick],
                ids: [a.id.clone(), b.id.clone()],
                weights_cf: [cf(&wa), cf(&wb)],
                halfwidth_cf: cf(&hw),
            });
            sizes.push(hw);
        }
    }
    let select = |only_zero: bool| {
        let mut opts = Vec::new();
        for i in 0..pairs.len() {
            if only_zero && pairs[i].ticks[0] != 0 {
                continue;
            }
            match opts.first().map(|j: &usize| sizes[i].cmp(&sizes[*j])) {
                None | Some(std::cmp::Ordering::Less) => opts = vec![i],
                Some(std::cmp::Ordering::Equal) => opts.push(i),
                Some(std::cmp::Ordering::Greater) => (),
            }
        }
        opts
    };
    let optimal_indices = select(false);
    let optimal_tick_zero_indices = select(true);
    let latest_index = pairs.len().checked_sub(1);
    Ok(Plan {
        pairs,
        optimal_indices,
        latest_index,
        optimal_tick_zero_indices,
        availability: status,
    })
}
