//! Exact two-knot chord range under a registered full-branch secant budget.
use super::{prepare, Feasible, State, Witness};
use crate::{
    iv_affine_gain_target::{band, enc, Band, Clock, Line, Row, Target},
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};
use std::collections::BTreeSet;

pub enum Outcome {
    Hold,
    IncompatibleCalibration,
    IncompatibleSlope,
    Predicted {
        chord_cf: [Exact; 2],
        unconstrained_chord_cf: [Exact; 2],
        witnesses: Box<[Witness; 2]>,
    },
}
fn shifted(s: &Feasible<'_>, k: usize, lower: bool) -> Vec<Line> {
    s.lines
        .iter()
        .enumerate()
        .map(|(j, b)| {
            let mut x = b[usize::from(!lower)].clone();
            let i = if j <= k {
                usize::from(!lower)
            } else {
                usize::from(lower)
            };
            x.c = x.c.add(&s.slope[i].mul(&s.voltages[k].sub(&s.voltages[j])));
            x
        })
        .collect()
}
fn endpoint(s: &Feasible<'_>, a: usize, b: usize, lower: bool) -> (Rat, Rat) {
    let dz = s.slope[usize::from(!lower)].mul(&s.voltages[b].sub(&s.voltages[a]));
    let right = shifted(s, b, lower);
    let left = shifted(s, a, !lower);
    let [lo, hi] = &s.gain;
    let mut knots = BTreeSet::from(s.gain.clone());
    for arr in [&right, &left] {
        for (i, x) in arr.iter().enumerate() {
            for y in &arr[..i] {
                let m = x.m.sub(&y.m);
                if m != Rat::from_i64(0) {
                    let t = y.c.sub(&x.c).div(&m);
                    if t > *lo && t < *hi {
                        knots.insert(t);
                    }
                }
            }
        }
    }
    let diff = |g: &Rat| {
        let f = right.iter().map(|x| x.at(g));
        let h = left.iter().map(|x| x.at(g));
        if lower {
            f.max().unwrap().sub(&h.min().unwrap())
        } else {
            f.min().unwrap().sub(&h.max().unwrap())
        }
    };
    let knots = knots.into_iter().collect::<Vec<_>>();
    let mut candidates = knots.clone();
    for w in knots.windows(2) {
        // The raw interval difference is affine between consecutive
        // breakpoints. Add the place where the physical slope cap clips it.
        let u = diff(&w[0]);
        let v = diff(&w[1]);
        if (u < dz && dz < v) || (v < dz && dz < u) {
            candidates.push(w[0].add(&w[1].sub(&w[0]).mul(&dz.sub(&u)).div(&v.sub(&u))));
        }
    }
    let candidates = candidates.into_iter().map(|g| {
        let t = if lower {
            diff(&g).max(dz.clone())
        } else {
            diff(&g).min(dz.clone())
        };
        (t, g)
    });
    if lower {
        candidates.min()
    } else {
        candidates.max()
    }
    .expect("closed nonempty gain projection")
}
fn witness(
    s: &Feasible<'_>,
    a: usize,
    b: usize,
    g: &Rat,
    d: &Rat,
) -> Result<Witness, &'static str> {
    let z = s.lines.len();
    let b0 = s.calibration.offset_at(g, true);
    let mut edges = Vec::<(usize, usize, Rat)>::new();
    for (i, line) in s.lines.iter().enumerate() {
        edges.push((z, i, line[1].at(g).add(&b0)));
        edges.push((i, z, Rat::from_i64(0).sub(&line[0].at(g).add(&b0))));
        if i > 0 {
            let h = s.voltages[i].sub(&s.voltages[i - 1]);
            edges.push((i - 1, i, s.slope[1].mul(&h)));
            edges.push((i, i - 1, Rat::from_i64(0).sub(&s.slope[0].mul(&h))));
        }
    }
    edges.push((a, b, d.clone()));
    edges.push((b, a, Rat::from_i64(0).sub(d)));
    let mut xs = vec![Rat::from_i64(0); z + 1];
    for _ in 0..z {
        let mut changed = false;
        for (i, j, w) in &edges {
            let next = xs[*i].add(w);
            if next < xs[*j] {
                xs[*j] = next;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    if edges.iter().any(|(i, j, w)| xs[*j] > xs[*i].add(w)) {
        return Err("internal incompatible exact chord witness");
    }
    Ok(Witness {
        gain_cf: cf(g),
        offset_cf: cf(&b0),
        device_cf: xs[..z].iter().map(|x| cf(&x.sub(&xs[z]))).collect(),
        calibration_rows: s.calibration.rows_at(g, &b0),
    })
}
pub fn predict(
    gain: Band,
    offset: Band,
    slope: Band,
    clock: &Clock,
    rows: &[Row],
    knots: &[Target],
    left_id: &str,
    right_id: &str,
) -> Result<Outcome, &'static str> {
    let a = knots
        .iter()
        .position(|x| x.id == left_id)
        .ok_or("left ID not registered")?;
    let b = knots
        .iter()
        .position(|x| x.id == right_id)
        .ok_or("right ID not registered")?;
    if a >= b {
        return Err("chord must select two increasing registered knots");
    }
    let s = match prepare(gain, offset, slope, clock, rows, knots)? {
        State::Hold => return Ok(Outcome::Hold),
        State::IncompatibleCalibration => return Ok(Outcome::IncompatibleCalibration),
        State::IncompatibleSlope => return Ok(Outcome::IncompatibleSlope),
        State::Feasible(s) => s,
    };
    let delta = s.voltages[b].sub(&s.voltages[a]);
    let [ra, rb] = [band(knots[a].reference)?, band(knots[b].reference)?];
    let [la, lb] = [band(knots[a].latent)?, band(knots[b].latent)?];
    let [ga, gb] = s.calibration.gain_band();
    let rlo = rb[0].sub(&ra[1]);
    let rhi = rb[1].sub(&ra[0]);
    let naive = [
        lb[0]
            .sub(&la[1])
            .add(&ga.mul(&rlo).min(gb.mul(&rlo)))
            .div(&delta),
        lb[1]
            .sub(&la[0])
            .add(&ga.mul(&rhi).max(gb.mul(&rhi)))
            .div(&delta),
    ];
    let (tl, gl) = endpoint(&s, a, b, true);
    let (th, gh) = endpoint(&s, a, b, false);
    Ok(Outcome::Predicted {
        chord_cf: enc(&[tl.div(&delta), th.div(&delta)]),
        unconstrained_chord_cf: enc(&naive),
        witnesses: Box::new([witness(&s, a, b, &gl, &tl)?, witness(&s, a, b, &gh, &th)?]),
    })
}
