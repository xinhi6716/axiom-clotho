//! Exact condition on two attained reports with one shared additive error.
use crate::{
    iv_affine_gain_target::{band, enc, gain_support, q, valid_id, Band, Fraction, Line},
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};
use std::{cmp::Ordering, collections::BTreeSet};

pub struct Probe {
    pub id: String,
    pub voltage: Fraction,
    pub acquired_tick: i64,
    pub received_tick: i64,
    pub report: Fraction,
    pub reference: Fraction,
    pub latent: Fraction,
    pub error: Band,
}
pub struct Target {
    pub id: String,
    pub voltage: Fraction,
    pub available_tick: i64,
    pub reference: Fraction,
    pub latent: Fraction,
}
pub struct Witness {
    pub gain_cf: Exact,
    pub offset_cf: Exact,
    pub shared_error_cf: Exact,
    pub local_errors_cf: [Exact; 2],
    pub target_cf: Exact,
}
pub enum Outcome {
    Hold,
    Incompatible {
        independent_target_cf: Option<[Exact; 2]>,
    },
    Predicted {
        target_cf: [Exact; 2],
        independent_target_cf: [Exact; 2],
        witnesses: Box<[Witness; 2]>,
    },
}
type I = [Rat; 2];
type World = [Rat; 3]; // target, gain, offset
fn n(x: i64) -> Rat {
    Rat::from_i64(x)
}
fn flat(c: Rat) -> Line {
    Line { c, m: n(0) }
}
fn neg(x: &Rat) -> Rat {
    n(0).sub(x)
}
fn shifted(l: &Line, delta: &Rat) -> Line {
    Line {
        c: l.c.add(delta),
        m: l.m.clone(),
    }
}
pub(crate) fn bound(g: I, lo: &[Line], hi: &[Line], r: &Rat, l: &Rat) -> Option<[World; 2]> {
    let g = gain_support(g, lo, hi)?;
    let extremes = |lines: &[Line], minimize: bool| {
        let mut xs = BTreeSet::from(g.clone());
        for (i, x) in lines.iter().enumerate() {
            for y in &lines[..i] {
                let m = x.m.sub(&y.m);
                if m != n(0) {
                    let t = y.c.sub(&x.c).div(&m);
                    if t >= g[0] && t <= g[1] {
                        xs.insert(t);
                    }
                }
            }
        }
        let worlds = xs.into_iter().map(|u| {
            let z = lines.iter().map(|x| x.at(&u));
            let b = if minimize { z.max() } else { z.min() }.expect("offset prior");
            [l.add(&u.mul(r)).add(&b), u, b]
        });
        if minimize { worlds.min() } else { worlds.max() }.expect("closed gain support")
    };
    Some([extremes(lo, true), extremes(hi, false)])
}
pub fn predict(
    gain: Band,
    offset: Band,
    common_error: Band,
    clock: [i64; 3],
    probes: &[Probe; 2],
    target: &Target,
) -> Result<Outcome, &'static str> {
    let [register, issue, future] = clock;
    if register >= issue
        || issue >= future
        || target.available_tick >= issue
        || probes.iter().any(|r| {
            r.acquired_tick <= register
                || r.received_tick < r.acquired_tick
                || r.received_tick >= issue
        })
        || probes[0].acquired_tick != probes[1].acquired_tick
    {
        return Ok(Outcome::Hold);
    }
    let mut ids = BTreeSet::new();
    let mut volts = BTreeSet::new();
    for (id, v) in probes
        .iter()
        .map(|p| (&p.id, p.voltage))
        .chain(std::iter::once((&target.id, target.voltage)))
    {
        if !valid_id(id) || !ids.insert(id) || !volts.insert(q(v)?) {
            return Err("three distinct valid roles and exact voltages required");
        }
    }
    let g = band(gain)?;
    let b = band(offset)?;
    let c = band(common_error)?;
    if g[0].sign() != Ordering::Greater {
        return Err("positive gain required");
    }
    let r = q(target.reference)?;
    let l = q(target.latent)?;
    let mut reading = Vec::with_capacity(2);
    let mut low = Vec::with_capacity(2);
    let mut high = Vec::with_capacity(2);
    for p in probes {
        let z = Line {
            c: q(p.report)?.sub(&q(p.latent)?),
            m: neg(&q(p.reference)?),
        };
        let e = band(p.error)?;
        low.push(shifted(&z, &neg(&e[1])));
        high.push(shifted(&z, &neg(&e[0])));
        reading.push(z);
    }
    let lo = vec![
        flat(b[0].clone()),
        shifted(&low[0], &neg(&c[1])),
        shifted(&low[1], &neg(&c[1])),
    ];
    let hi = vec![
        flat(b[1].clone()),
        shifted(&high[0], &neg(&c[0])),
        shifted(&high[1], &neg(&c[0])),
    ];
    let independent =
        bound(g.clone(), &lo, &hi, &r, &l).map(|p| enc(&[p[0][0].clone(), p[1][0].clone()]));
    // At fixed gain both probes require the SAME b+c in [max low,min high].
    // If that strip overlaps, the sets of possible b are exactly the widened
    // intervals used by the independent-error control, with this extra test.
    let same = gain_support(g, &low, &high).and_then(|v| bound(v, &lo, &hi, &r, &l));
    let [a, z] = match same {
        Some(x) => x,
        None => {
            return Ok(Outcome::Incompatible {
                independent_target_cf: independent,
            })
        }
    };
    let out = enc(&[a[0].clone(), z[0].clone()]);
    let witness = |[t, g, b]: World| {
        let common = low
            .iter()
            .map(|x| x.at(&g).sub(&b))
            .max()
            .unwrap()
            .max(c[0].clone());
        let local: [Exact; 2] =
            std::array::from_fn(|i| cf(&reading[i].at(&g).sub(&b).sub(&common)));
        Witness {
            gain_cf: cf(&g),
            offset_cf: cf(&b),
            shared_error_cf: cf(&common),
            local_errors_cf: local,
            target_cf: cf(&t),
        }
    };
    Ok(Outcome::Predicted {
        target_cf: out,
        independent_target_cf: independent.expect("common support implies independent"),
        witnesses: Box::new([witness(a), witness(z)]),
    })
}
