//! Exact owner-group-balanced paired squared-error contrast under one hard affine law.
use crate::{
    iv_affine_gain_target::{band, q, valid_id, Band, Fraction},
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};
use std::collections::BTreeMap;

pub const MAX_ROWS: usize = 64;
pub struct Row<'a> {
    pub group: &'a str,
    pub baseline: Band,
    pub candidate: Band,
    pub anchor: Fraction,
    pub gain_loading: Fraction,
    pub offset_loading: Fraction,
}
#[derive(Debug)]
pub struct Witness {
    pub gain_cf: Exact,
    pub offset_cf: Exact,
    pub truths_cf: Vec<Exact>,
    pub advantage_cf: Exact,
}
#[derive(Debug)]
pub struct Score {
    pub groups: usize,
    pub coupled_advantage_cf: [Exact; 2],
    pub independent_advantage_cf: [Exact; 2],
    pub decision: &'static str,
    pub witnesses: [Witness; 2],
}

type Plane = ([Rat; 2], [Rat; 2]);
fn domain(gain: Band, offset: Band, n: usize) -> Result<Plane, &'static str> {
    let g = band(gain)?;
    if n == 0 || n > MAX_ROWS || g[0] <= Rat::from_i64(0) {
        return Err("require 1..64 rows and strictly positive gain");
    }
    Ok((g, band(offset)?))
}
fn arm(a: Band) -> Result<Rat, &'static str> {
    let [lo, hi] = band(a)?;
    if lo != hi {
        return Err("paired squared error requires a singleton point forecast per arm");
    }
    Ok(lo)
}
pub fn validate(
    gain: Band,
    offset: Band,
    rows: impl ExactSizeIterator<Item = (Band, Band, Fraction, Fraction)>,
) -> Result<(), &'static str> {
    domain(gain, offset, rows.len())?;
    for (b, c, g, z) in rows {
        arm(b)?;
        arm(c)?;
        q(g)?;
        q(z)?;
    }
    Ok(())
}
fn extreme(a: &Rat, dom: &[Rat; 2], high: bool) -> Rat {
    let upper = a > &Rat::from_i64(0);
    dom[usize::from(if high {
        upper
    } else {
        !upper && a != &Rat::from_i64(0)
    })]
    .clone()
}
pub fn compare(gain: Band, offset: Band, rows: &[Row<'_>]) -> Result<Score, &'static str> {
    let (g, z) = domain(gain, offset, rows.len())?;
    let mut groups = BTreeMap::new();
    for r in rows {
        if !valid_id(r.group) {
            return Err("invalid frozen group ID");
        }
        *groups.entry(r.group).or_insert(0_i64) += 1;
    }
    let count = groups.len();
    let zero = Rat::from_i64(0);
    let two = Rat::from_i64(2);
    let mut total = [zero.clone(), zero.clone(), zero.clone()];
    let mut independent = [zero.clone(), zero.clone()];
    let mut truths = Vec::with_capacity(rows.len());
    for r in rows {
        let b = arm(r.baseline)?;
        let c = arm(r.candidate)?;
        let a = q(r.anchor)?;
        let u = q(r.gain_loading)?;
        let v = q(r.offset_loading)?;
        let w = Rat::from_i64(groups[r.group] * count as i64);
        // (y-b)^2 - (y-c)^2 = (c-b)*(2*y-b-c).
        let k = c.sub(&b).div(&w);
        let t0 = k.mul(&two.mul(&a).sub(&b).sub(&c));
        let tg = two.mul(&k).mul(&u);
        let tz = two.mul(&k).mul(&v);
        for (i, high) in [false, true].into_iter().enumerate() {
            independent[i] = independent[i]
                .add(&t0)
                .add(&tg.mul(&extreme(&tg, &g, high)))
                .add(&tz.mul(&extreme(&tz, &z, high)));
        }
        total[0] = total[0].add(&t0);
        total[1] = total[1].add(&tg);
        total[2] = total[2].add(&tz);
        truths.push((a, u, v));
    }
    let eval = |high| {
        let ug = extreme(&total[1], &g, high);
        let uz = extreme(&total[2], &z, high);
        let adv = total[0].add(&total[1].mul(&ug)).add(&total[2].mul(&uz));
        let witness = Witness {
            gain_cf: cf(&ug),
            offset_cf: cf(&uz),
            advantage_cf: cf(&adv),
            truths_cf: truths
                .iter()
                .map(|(a, u, v)| cf(&a.add(&u.mul(&ug)).add(&v.mul(&uz))))
                .collect(),
        };
        (adv, witness)
    };
    let (lo, l) = eval(false);
    let (hi, h) = eval(true);
    Ok(Score {
        groups: count,
        coupled_advantage_cf: [cf(&lo), cf(&hi)],
        independent_advantage_cf: std::array::from_fn(|i| cf(&independent[i])),
        decision: if lo > zero {
            "candidate_strict"
        } else if hi < zero {
            "baseline_strict"
        } else {
            "inconclusive"
        },
        witnesses: [l, h],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn x(n: i64) -> Fraction {
        [n, 1]
    }
    fn s(n: i64) -> Band {
        [x(n); 2]
    }
    #[test]
    fn common_transfer_can_prove_advantage_that_independent_witnesses_hide() {
        let rows = [
            Row {
                group: "a",
                baseline: s(0),
                candidate: s(1),
                anchor: x(2),
                gain_loading: x(0),
                offset_loading: x(1),
            },
            Row {
                group: "b",
                baseline: s(0),
                candidate: s(-1),
                anchor: x(-2),
                gain_loading: x(0),
                offset_loading: x(1),
            },
        ];
        let r = compare(s(1), [x(-4), x(4)], &rows).unwrap();
        assert_eq!(
            r.coupled_advantage_cf,
            [cf(&Rat::from_i64(3)), cf(&Rat::from_i64(3))]
        );
        assert_eq!(
            r.independent_advantage_cf,
            [cf(&Rat::from_i64(-5)), cf(&Rat::from_i64(11))]
        );
        assert_eq!(r.decision, "candidate_strict");
    }
}
