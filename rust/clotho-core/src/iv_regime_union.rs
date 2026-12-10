//! Exact future support under a finite qualified but unidentified fixture catalogue.
use crate::{
    iv_affine_gain_target::{band, enc, q, valid_id, Band, Fraction, Line},
    iv_common_error_pair::bound,
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};
use std::{cmp::Ordering, collections::BTreeSet};
pub struct Probe {
    pub id: String,
    pub voltage: Fraction,
    pub reference: Fraction,
    pub latent: Fraction,
    pub report: Fraction,
    pub acquired_tick: i64,
    pub received_tick: i64,
}
pub struct Target {
    pub id: String,
    pub voltage: Fraction,
    pub reference: Fraction,
    pub latent: Fraction,
    pub available_tick: i64,
}
pub struct Mode {
    pub id: String,
    pub bias: [Fraction; 2],
    pub errors: [Band; 2],
}
pub struct Witness {
    pub target_cf: Exact,
    pub gain_cf: Exact,
    pub offset_cf: Exact,
    pub errors_cf: [Exact; 2],
}
pub struct Component {
    pub bounds_cf: [Exact; 2],
    pub regime_ids: Vec<String>,
}
pub struct Entry {
    pub id: String,
    pub target_cf: Option<[Exact; 2]>,
    pub witnesses: Option<[Witness; 2]>,
}
pub enum Outcome {
    Hold,
    Incompatible(Vec<Entry>),
    Predicted {
        components: Vec<Component>,
        hull_cf: [Exact; 2],
        regimes: Vec<Entry>,
    },
}
fn line(c: Rat) -> Line {
    Line {
        c,
        m: Rat::from_i64(0),
    }
}

pub fn predict(
    gain: Band,
    offset: Band,
    clock: [i64; 3],
    probes: &[Probe; 2],
    target: &Target,
    modes: &[Mode],
) -> Result<Outcome, &'static str> {
    let [registered, issue, future] = clock;
    if registered >= issue
        || issue >= future
        || target.available_tick >= issue
        || probes.iter().any(|r| {
            r.acquired_tick <= registered
                || r.received_tick < r.acquired_tick
                || r.received_tick >= issue
        })
        || probes[0].acquired_tick != probes[1].acquired_tick
    {
        return Ok(Outcome::Hold);
    }
    if !(1..=8).contains(&modes.len()) {
        return Err("one through eight registered regimes required");
    }
    let mut ids = BTreeSet::new();
    let mut volts = BTreeSet::new();
    for (id, v) in probes
        .iter()
        .map(|p| (&p.id, p.voltage))
        .chain(std::iter::once((&target.id, target.voltage)))
    {
        if !valid_id(id) || !ids.insert(id) || !volts.insert(q(v)?) {
            return Err("distinct valid probe and target roles required");
        }
    }
    let gain = band(gain)?;
    let offset = band(offset)?;
    if gain[0].sign() != Ordering::Greater {
        return Err("strict positive gain required");
    }
    let target_r = q(target.reference)?;
    let target_l = q(target.latent)?;
    let signal = [
        (
            q(probes[0].report)?.sub(&q(probes[0].latent)?),
            q(probes[0].reference)?,
        ),
        (
            q(probes[1].report)?.sub(&q(probes[1].latent)?),
            q(probes[1].reference)?,
        ),
    ];
    let mut keys = BTreeSet::new();
    let mut regimes = Vec::with_capacity(modes.len());
    let mut alive = Vec::with_capacity(modes.len());
    for m in modes {
        if !valid_id(&m.id) || !keys.insert(&m.id) {
            return Err("invalid or repeated regime ID");
        }
        let mut lower = vec![line(offset[0].clone())];
        let mut upper = vec![line(offset[1].clone())];
        let bias = [q(m.bias[0])?, q(m.bias[1])?];
        for j in 0..2 {
            let e = band(m.errors[j])?;
            let delta = signal[j].0.sub(&bias[j]);
            let x = Line {
                c: delta.sub(&e[1]),
                m: Rat::from_i64(0).sub(&signal[j].1),
            };
            let y = Line {
                c: delta.sub(&e[0]),
                m: x.m.clone(),
            };
            lower.push(x);
            upper.push(y);
        }
        if let Some([a, b]) = bound(gain.clone(), &lower, &upper, &target_r, &target_l) {
            let bounds = [a[0].clone(), b[0].clone()];
            alive.push((bounds.clone(), m.id.clone()));
            let witness = |[t, g, b]: [Rat; 3]| Witness {
                target_cf: cf(&t),
                gain_cf: cf(&g),
                offset_cf: cf(&b),
                errors_cf: std::array::from_fn(|j| {
                    cf(&signal[j].0.sub(&bias[j]).sub(&g.mul(&signal[j].1)).sub(&b))
                }),
            };
            regimes.push(Entry {
                id: m.id.clone(),
                target_cf: Some(enc(&bounds)),
                witnesses: Some([witness(a), witness(b)]),
            });
        } else {
            regimes.push(Entry {
                id: m.id.clone(),
                target_cf: None,
                witnesses: None,
            });
        }
    }
    if alive.is_empty() {
        return Ok(Outcome::Incompatible(regimes));
    }
    alive.sort();
    let mut merged: Vec<([Rat; 2], Vec<String>)> = Vec::new();
    for (span, id) in alive {
        if let Some((last, ids)) = merged.last_mut() {
            if span[0] <= last[1] {
                last[1] = last[1].clone().max(span[1].clone());
                ids.push(id);
                continue;
            }
        }
        merged.push((span, vec![id]));
    }
    let h = enc(&[merged[0].0[0].clone(), merged.last().unwrap().0[1].clone()]);
    let components = merged
        .into_iter()
        .map(|(b, mut ids)| {
            ids.sort();
            Component {
                bounds_cf: enc(&b),
                regime_ids: ids,
            }
        })
        .collect();
    Ok(Outcome::Predicted {
        components,
        hull_cf: h,
        regimes,
    })
}
