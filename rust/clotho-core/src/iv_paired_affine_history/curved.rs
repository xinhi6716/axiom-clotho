//! Sharp prediction under discrete, nonuniform curvature for three attained
//! matched differences, an independently bounded target-only fixture change,
//! and an actual earlier target. No continuous-time interpolant is assumed.
use super::{corrected, frac, transfer::PrefixWitness, Reading};
use crate::{
    iv_affine_gain_target::Band, iv_forest_rational::Rat, iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};

type Bounds = [Rat; 2];
fn bound(x: Band) -> Result<Bounds, &'static str> {
    let z = [frac(x[0])?, frac(x[1])?];
    if z[0] > z[1] {
        return Err("reversed signed band");
    }
    Ok(z)
}
fn enc(z: &Bounds) -> [Exact; 2] {
    [cf(&z[0]), cf(&z[1])]
}

pub struct Witness {
    pub differences_cf: [Exact; 4],
    pub curvatures_cf: [Exact; 2],
    pub prefix: Vec<PrefixWitness>,
    pub target_h1_corrected_cf: Exact,
    pub target_h1_error_cf: Exact,
    pub target_fixture_difference_cf: Exact,
    pub target_h2_error_cf: Exact,
    pub target_report_cf: Exact,
}
pub struct Forecast {
    pub differential_cf: [Exact; 2],
    pub target_report_cf: [Exact; 2],
    pub latest_pair_target_report_cf: [Exact; 2],
    pub affine_target_report_cf: Option<[Exact; 2]>,
    pub witnesses: [Witness; 2],
}

struct Clock {
    // k012 = weights · [z0,z1,z2]. Each coefficient is nonzero.
    weights: [Rat; 3],
    last_slope_multiplier: Rat,     // (t3-t2)/(t2-t1)
    last_curvature_multiplier: Rat, // (t3-t2)(t3-t1)/2
}
impl Clock {
    fn new(t: [i64; 4]) -> Result<Self, &'static str> {
        if t[0] < 0 || t.windows(2).any(|x| x[0] >= x[1]) {
            return Err("expected four increasing nonnegative delays");
        }
        let t = t.map(Rat::from_i64);
        let h0 = t[1].sub(&t[0]);
        let h1 = t[2].sub(&t[1]);
        let h2 = t[3].sub(&t[2]);
        let two = Rat::from_i64(2);
        let a = two.div(&t[2].sub(&t[0]));
        let l = a.div(&h0);
        let r = a.div(&h1);
        Ok(Self {
            weights: [l.clone(), Rat::from_i64(0).sub(&l.add(&r)), r],
            last_slope_multiplier: h2.div(&h1),
            last_curvature_multiplier: h2.mul(&t[3].sub(&t[1])).div(&two),
        })
    }
    fn curvature(&self, z: &[Rat; 3]) -> Rat {
        (0..3).fold(Rat::from_i64(0), |q, i| q.add(&self.weights[i].mul(&z[i])))
    }
    fn target(&self, z1: &Rat, z2: &Rat, k123: &Rat) -> Rat {
        z2.add(&self.last_slope_multiplier.mul(&z2.sub(z1)))
            .add(&self.last_curvature_multiplier.mul(k123))
    }
}

#[derive(Clone)]
struct End {
    z: [Rat; 3],
    k012: Rat,
    target: Rat,
}

// Max/min of a linear form over a closed box clipped by two parallel
// halfspaces. Every vertex is a surviving box corner or a slab face meeting
// a box edge. The same enumeration covers singleton channels and zero-width
// slabs (all three coordinate coefficients are nonzero).
fn project(c: &Clock, boxes: &[Bounds; 3], k: &Bounds) -> Option<[End; 2]> {
    let mut best: [Option<End>; 2] = [None, None];
    let mut consider = |z: [Rat; 3]| {
        if (0..3).any(|i| z[i] < boxes[i][0] || z[i] > boxes[i][1]) {
            return;
        }
        let a = c.curvature(&z);
        if a < k[0] || a > k[1] {
            return;
        }
        for side in [0, 1] {
            let target = c.target(&z[1], &z[2], &k[side]);
            let improve = best[side].as_ref().map_or(true, |b| {
                if side == 0 {
                    target < b.target
                } else {
                    target > b.target
                }
            });
            if improve {
                best[side] = Some(End {
                    z: z.clone(),
                    k012: a.clone(),
                    target,
                });
            }
        }
    };
    for mask in 0..8 {
        consider(std::array::from_fn(|i| {
            boxes[i][(mask >> i) & 1usize].clone()
        }));
    }
    for free in 0..3 {
        let a = (free + 1) % 3;
        let b = (free + 2) % 3;
        for za in &boxes[a] {
            for zb in &boxes[b] {
                let part = c.weights[a].mul(za).add(&c.weights[b].mul(zb));
                for face in k {
                    let mut z = std::array::from_fn(|_| Rat::from_i64(0));
                    z[a] = za.clone();
                    z[b] = zb.clone();
                    z[free] = face.sub(&part).div(&c.weights[free]);
                    consider(z);
                }
            }
        }
    }
    let [lo, hi] = best;
    Some([lo?, hi?])
}

/// Product of closed signed error contracts is the declared deterministic
/// model, not a stochastic independence claim. Return None only for an
/// eligible but inconsistent prefix. Missing physical contracts are a HOLD
/// handled by the CLI before conversion of measurement values.
pub fn forecast(
    delays: [i64; 4],
    pairs: &[[Reading; 2]; 3],
    earlier_target: &Reading,
    future_error: Band,
    discrete_curvature: Band,
    target_fixture_difference: Band,
) -> Result<Option<Forecast>, &'static str> {
    let c = Clock::new(delays)?;
    let k = bound(discrete_curvature)?;
    let f = bound(target_fixture_difference)?;
    let e = bound(future_error)?;
    let h1 = corrected(earlier_target)?;
    let mut channels = Vec::with_capacity(3);
    for [r1, r2] in pairs {
        channels.push((
            corrected(r1)?,
            corrected(r2)?,
            frac(r1.report)?,
            frac(r2.report)?,
        ));
    }
    let boxes: [Bounds; 3] = std::array::from_fn(|i| {
        let (a, b, _, _) = &channels[i];
        [b[0].sub(&a[1]), b[1].sub(&a[0])]
    });
    let ends = match project(&c, &boxes, &k) {
        Some(x) => x,
        None => return Ok(None),
    };
    let reports = |band: &Bounds| [0, 1].map(|j| h1[j].add(&band[j]).add(&f[j]).add(&e[j]));
    let z = [ends[0].target.clone(), ends[1].target.clone()];
    let y = reports(&z);
    let latest = [0, 1].map(|j| c.target(&boxes[1][1 - j], &boxes[2][j], &k[j]));
    let zero = [Rat::from_i64(0), Rat::from_i64(0)];
    let affine = project(&c, &boxes, &zero).map(|p| {
        let [l, h] = p;
        enc(&reports(&[l.target, h.target]))
    });
    let certificate = |j: usize| -> Result<Witness, &'static str> {
        let v = &ends[j];
        let mut prefix = Vec::with_capacity(3);
        for (i, (a, b, y1, y2)) in channels.iter().enumerate() {
            let a_fit = a[0].clone().max(b[0].sub(&v.z[i]));
            let b_fit = a_fit.add(&v.z[i]);
            if a_fit > a[1] || b_fit < b[0] || b_fit > b[1] {
                return Err("invalid corrected-history endpoint witness");
            }
            prefix.push(PrefixWitness {
                h1_corrected_cf: cf(&a_fit),
                h2_corrected_cf: cf(&b_fit),
                h1_error_cf: cf(&y1.sub(&a_fit)),
                h2_error_cf: cf(&y2.sub(&b_fit)),
            });
        }
        Ok(Witness {
            differences_cf: [cf(&v.z[0]), cf(&v.z[1]), cf(&v.z[2]), cf(&v.target)],
            curvatures_cf: [cf(&v.k012), cf(&k[j])],
            prefix,
            target_h1_corrected_cf: cf(&h1[j]),
            target_h1_error_cf: cf(&frac(earlier_target.report)?.sub(&h1[j])),
            target_fixture_difference_cf: cf(&f[j]),
            target_h2_error_cf: cf(&e[j]),
            target_report_cf: cf(&y[j]),
        })
    };
    Ok(Some(Forecast {
        differential_cf: enc(&z),
        target_report_cf: enc(&y),
        latest_pair_target_report_cf: enc(&reports(&latest)),
        affine_target_report_cf: affine,
        witnesses: [certificate(0)?, certificate(1)?],
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    // Independent projection in the four *signal coordinates*: Fourier–Motzkin
    // eliminates z0, z1, z2 from all original inequalities. It does not use
    // the production vertex generator, divided differences, or witnesses.
    type Row = [i128; 5]; // a·z <= rhs
    fn normalize(row: &mut Row) {
        let gcd = |mut a: i128, mut b: i128| {
            while b != 0 {
                let r = a % b;
                a = b;
                b = r;
            }
            a.abs()
        };
        let g = row.iter().fold(0, |a, &b| gcd(a, b)).max(1);
        for q in row {
            *q /= g;
        }
    }
    fn oracle(t: [i64; 4], box_: [[i64; 2]; 3], nums: [i64; 2], den: i64) -> Option<[Rat; 2]> {
        let mut rows: Vec<Row> = Vec::new();
        for i in 0..3 {
            for side in [0, 1] {
                let sign = if side == 0 { -1 } else { 1 };
                let mut r = [0; 5];
                r[i] = sign;
                r[4] = sign * i128::from(box_[i][side]);
                rows.push(r);
            }
        }
        for j in [0, 1] {
            let h = i128::from(t[j + 1] - t[j]);
            let g = i128::from(t[j + 2] - t[j + 1]);
            for side in [0, 1] {
                let sign = if side == 0 { -1 } else { 1 };
                let mut r = [0; 5];
                let v = sign * 2 * i128::from(den);
                r[j] = v * g;
                r[j + 1] = -v * (h + g);
                r[j + 2] = v * h;
                r[4] = sign * i128::from(nums[side]) * h * g * (h + g);
                rows.push(r);
            }
        }
        for j in 0..3 {
            let mut next: Vec<Row> = rows.iter().copied().filter(|r| r[j] == 0).collect();
            for p in rows.iter().filter(|r| r[j] > 0) {
                for n in rows.iter().filter(|r| r[j] < 0) {
                    let mut s = std::array::from_fn(|i| (-n[j]) * p[i] + p[j] * n[i]);
                    normalize(&mut s);
                    if !next.contains(&s) {
                        next.push(s);
                    }
                }
            }
            rows = next;
        }
        if rows.iter().any(|r| r[3] == 0 && r[4] < 0) {
            return None;
        }
        let val = |r: &Row| {
            Rat::from_i64(i64::try_from(r[4]).unwrap())
                .div(&Rat::from_i64(i64::try_from(r[3]).unwrap()))
        };
        let lo = rows.iter().filter(|r| r[3] < 0).map(val).max().unwrap();
        let hi = rows.iter().filter(|r| r[3] > 0).map(val).min().unwrap();
        (lo <= hi).then_some([lo, hi])
    }
    const Z: Band = [[0, 1], [0, 1]];
    fn point(y: i64) -> Reading {
        Reading {
            report: [y, 1],
            signed_error: Z,
        }
    }
    #[test]
    fn projected_curvature_matches_full_four_variable_elimination_and_affine_baseline() {
        let mut state = 123711u64;
        let mut draw = |n: i64| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((state >> 32) % n as u64) as i64
        };
        let mut counts = [0, 0];
        for case in 0..184 {
            let mut tick = draw(4);
            let t: [i64; 4] = std::array::from_fn(|_| {
                tick += 1 + draw(4);
                tick
            });
            let boxes: [[i64; 2]; 3] = std::array::from_fn(|_| {
                let a = draw(13) - 6;
                [a, a + draw(5)]
            });
            let lo = if case % 5 == 0 { 0 } else { draw(9) - 4 };
            let hi = if case % 5 == 0 { 0 } else { lo + draw(6) };
            let d = 1 + draw(4);
            let pairs = std::array::from_fn(|i| {
                let x = draw(11) - 5;
                [
                    point(x),
                    Reading {
                        report: [x + boxes[i][1], 1],
                        signed_error: [[0, 1], [boxes[i][1] - boxes[i][0], 1]],
                    },
                ]
            });
            let seen = forecast(t, &pairs, &point(0), Z, [[lo, d], [hi, d]], Z).unwrap();
            match (oracle(t, boxes, [lo, hi], d), seen) {
                (Some(w), Some(q)) => {
                    assert_eq!(q.differential_cf, enc(&w), "case {case}");
                    assert_eq!(
                        q.affine_target_report_cf,
                        oracle(t, boxes, [0, 0], 1).map(|x| enc(&x))
                    );
                    for i in [0, 1] {
                        assert_eq!(q.witnesses[i].target_report_cf, cf(&w[i]));
                    }
                    counts[0] += 1;
                }
                (None, None) => {
                    counts[1] += 1;
                }
                _ => panic!("projection mismatch in case {case}"),
            }
            if lo == 0 && hi == 0 {
                let old =
                    super::super::transfer::forecast(&t[..3], &pairs, t[3], &point(0), Z).unwrap();
                match (oracle(t, boxes, [0, 0], 1), old) {
                    (None, super::super::transfer::Outcome::IncompatiblePrefix) => (),
                    (Some(b), super::super::transfer::Outcome::Predicted(q)) => {
                        assert_eq!(q.target_report_cf, enc(&b))
                    }
                    _ => panic!("zero-curvature must recover affine forecast"),
                }
            }
        }
        assert!(counts[0] > 20 && counts[1] > 20, "{counts:?}");
    }
}
