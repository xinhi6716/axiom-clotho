//! Exact prospective power for the complete-roster joint material-margin gate.
//! This calculation takes design assumptions, never held labels or fitted data.
use crate::iv_affine_coupon_projection::Z;
use std::cmp::Ordering;

pub type Probability = [u32; 2];

#[derive(Debug)]
pub struct Design {
    pub offered_lots: usize,
    pub required_joint_successes: Option<usize>,
    /// Exact unreduced decimal numerator and denominator; no binary64 decision.
    pub null_tail: [String; 2],
    pub conditional_power: [String; 2],
    pub unconditional_power: [String; 2],
}

#[derive(Debug)]
pub struct Plan {
    pub minimum_qualifying_lots: Option<usize>,
    pub best_design: Design,
    pub budget_design: Design,
}

fn z(x: u128) -> Z {
    Z::new(false, vec![x as u64, (x >> 64) as u64])
}

fn decimal(x: &Z) -> String {
    let mut words = x.magnitude_words().to_vec();
    if words.is_empty() {
        return "0".into();
    }
    let mut digits = Vec::new();
    while !words.is_empty() {
        let mut rest = 0u128;
        for w in words.iter_mut().rev() {
            let v = (rest << 64) + u128::from(*w);
            *w = (v / 1_000_000_000) as u64;
            rest = v % 1_000_000_000;
        }
        digits.push(rest);
        while words.last() == Some(&0) {
            words.pop();
        }
    }
    let mut s = digits.pop().unwrap().to_string();
    for d in digits.into_iter().rev() {
        use std::fmt::Write;
        write!(s, "{d:09}").expect("writing to String");
    }
    s
}

fn exact(n: &Z, d: &Z) -> [String; 2] {
    [decimal(n), decimal(d)]
}

fn valid([a, b]: Probability) -> bool {
    a <= b && b > 0 && b <= 10_000
}

#[derive(Clone)]
struct Row {
    n: usize,
    k: Option<usize>,
    null_tail: u128,
    conditional: [Z; 2],
    unconditional: [Z; 2],
}
impl Row {
    fn render(&self) -> Design {
        Design {
            offered_lots: self.n,
            required_joint_successes: self.k,
            null_tail: [self.null_tail.to_string(), (1u128 << self.n).to_string()],
            conditional_power: exact(&self.conditional[0], &self.conditional[1]),
            unconditional_power: exact(&self.unconditional[0], &self.unconditional[1]),
        }
    }
}

fn compare(a: &[Z; 2], b: &[Z; 2]) -> Ordering {
    a[0].mul(&b[1]).cmp(&b[0].mul(&a[1]))
}

/// One fixed study each at n=1 through the budget. The gate can reject only
/// with all n lots complete and enough *joint* successes. The independent
/// per-lot completion and conditional-success assumptions are design inputs,
/// not verified by this function. Within-lot completion and success need
/// not be independent since p is defined conditional on completion.
pub fn plan(
    max_offered_lots: usize,
    success_given_complete: Probability,
    per_lot_completion: Probability,
    target_power: Probability,
) -> Result<Plan, &'static str> {
    if !(1..=120).contains(&max_offered_lots) {
        return Err("max_offered_lots must be between 1 and 120");
    }
    if ![success_given_complete, per_lot_completion, target_power]
        .into_iter()
        .all(valid)
        || target_power[0] == 0
    {
        return Err("invalid probability (denominator 1..=10000 and positive target required)");
    }
    let [a, b] = success_given_complete;
    let [q, r] = per_lot_completion;
    let (a, c, b, q, r) = (
        z(a.into()),
        z((b - a).into()),
        z(b.into()),
        z(q.into()),
        z(r.into()),
    );
    let target = target_power.map(|x| z(x.into()));
    let (mut b_pow, mut q_pow, mut r_pow) = (z(1), z(1), z(1));
    let mut mass = vec![z(1)];
    let mut null = vec![1u128];
    let (mut minimum, mut best, mut budget) = (None, None::<Row>, None::<Row>);
    for n in 1..=max_offered_lots {
        mass.push(z(0));
        null.push(0);
        // Coefficients of ((b-a)+a*x)^n and (1+x)^n; integer recurrences.
        for k in (1..=n).rev() {
            mass[k] = mass[k].mul(&c).add(&mass[k - 1].mul(&a));
            null[k] += null[k - 1];
        }
        mass[0] = mass[0].mul(&c);
        b_pow = b_pow.mul(&b);
        q_pow = q_pow.mul(&q);
        r_pow = r_pow.mul(&r);
        let mut cut = None;
        let mut tail = 0u128;
        let mut numerator = z(0);
        for k in (1..=n).rev() {
            let next_tail = tail + null[k];
            // n <= 120, so multiplying by 20 cannot overflow u128.
            if 20 * next_tail > 1u128 << n {
                break;
            }
            tail = next_tail;
            cut = Some(k);
            numerator = numerator.add(&mass[k]);
        }
        let row = Row {
            n,
            k: cut,
            null_tail: tail,
            unconditional: [numerator.mul(&q_pow), b_pow.mul(&r_pow)],
            conditional: [numerator, b_pow.clone()],
        };
        if minimum.is_none() && compare(&row.unconditional, &target) != Ordering::Less {
            minimum = Some(n);
        }
        if best.as_ref().map_or(true, |old| {
            compare(&row.unconditional, &old.unconditional) == Ordering::Greater
        }) {
            best = Some(row.clone());
        }
        if n == max_offered_lots {
            budget = Some(row);
        }
    }
    Ok(Plan {
        minimum_qualifying_lots: minimum,
        best_design: best.expect("nonempty design domain").render(),
        budget_design: budget.expect("nonempty design domain").render(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn actual_sample_targets_and_no_calibration_substitution() {
        for (p, n) in [([4, 5], 18), ([7, 10], 37)] {
            let r = plan(60, p, [1, 1], [4, 5]).unwrap();
            assert_eq!(r.minimum_qualifying_lots, Some(n));
            assert!(plan(n - 1, p, [1, 1], [4, 5])
                .unwrap()
                .minimum_qualifying_lots
                .is_none());
        }
        assert!(plan(4, [1, 1], [1, 1], [1, 1])
            .unwrap()
            .budget_design
            .required_joint_successes
            .is_none());
        let n5 = plan(5, [1, 1], [1, 1], [1, 1]).unwrap();
        assert_eq!(n5.minimum_qualifying_lots, Some(5));
        assert_eq!(n5.budget_design.null_tail, ["1", "32"]);
    }

    #[test]
    fn increasing_offered_lots_can_reduce_complete_study_power() {
        let r = plan(25, [1, 1], [9, 10], [3, 5]).unwrap();
        assert_eq!(r.minimum_qualifying_lots, None);
        assert_eq!(r.best_design.offered_lots, 5);
        assert_eq!(r.best_design.conditional_power, ["1", "1"]);
        assert_eq!(r.best_design.unconditional_power, ["59049", "100000"]);
        let e = plan(7, [1, 1], [9, 10], [59049, 10000]).unwrap_err();
        assert!(e.contains("invalid probability"));
        let equal = plan(7, [1, 1], [1, 2], [1, 32]).unwrap();
        assert_eq!(equal.minimum_qualifying_lots, Some(5));
    }

    #[test]
    fn unreduced_probabilities_and_large_integer_decimal_are_exact() {
        let r = plan(120, [10000, 10000], [10000, 10000], [1, 1]).unwrap();
        assert_eq!(r.minimum_qualifying_lots, Some(5));
        assert_eq!(r.best_design.offered_lots, 5);
        assert_eq!(
            r.budget_design.conditional_power,
            std::array::from_fn::<_, 2, _>(|_| format!("1{}", "0".repeat(480)))
        );
    }

    #[test]
    fn reject_bad_specifications() {
        for (n, p, q, t) in [
            (0, [1, 2], [1, 1], [1, 2]),
            (121, [1, 2], [1, 1], [1, 2]),
            (9, [2, 1], [1, 1], [1, 2]),
            (9, [1, 2], [1, 0], [1, 2]),
            (9, [1, 2], [1, 1], [0, 1]),
        ] {
            assert!(plan(n, p, q, t).is_err());
        }
    }
}
