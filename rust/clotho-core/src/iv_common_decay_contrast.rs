//! Exact paired future contrast for asynchronous offset-corrected points.
use crate::iv_forest_rational::Rat;
use crate::iv_short_clock_moments::Exact;
use crate::iv_square_joint_exact_triplet::cf;

pub type Fraction = [i64; 2];
pub type Band = [Fraction; 2];
pub(crate) fn f([p, q]: Fraction) -> Result<Rat, &'static str> {
    if q <= 0 {
        return Err("positive rational denominator required");
    }
    Ok(Rat::from_i64(p).div(&Rat::from_i64(q)))
}
pub(crate) fn band([a, b]: Band) -> Result<[Rat; 2], &'static str> {
    let (a, b) = (f(a)?, f(b)?);
    if a > b {
        return Err("inverted hard band");
    }
    Ok([a, b])
}
#[derive(Debug)]
pub struct DecayContrast {
    pub common: [Exact; 2],
    pub independent: [Exact; 2],
    /// [r, x, y, future contrast] for the lower and upper common endpoints.
    pub witnesses: [[Exact; 4]; 2],
}

/// For two independently bounded signed present values and a genuinely shared
/// uncertain positive pole, optimize x*r - y*r^2 over the closed joint box.
/// This is the synchronous contrast one tick after x and two ticks after y.
pub fn common_decay(rate: Band, x: Band, y: Band) -> Result<DecayContrast, &'static str> {
    let r = band(rate)?;
    let x = band(x)?;
    let y = band(y)?;
    if r[0] <= Rat::from_i64(0) || r[1] >= Rat::from_i64(1) {
        return Err("require a positive decaying pole strictly below one");
    }
    let idx = [(0, 1), (1, 0)];
    // Monotonicity in x and y fixes the appropriate signed endpoints for any r.
    let mut picked = Vec::new();
    let mut independent = Vec::new();
    for (i, (j, k)) in idx.into_iter().enumerate() {
        let (a, b) = (&x[j], &y[k]);
        let eval = |z: &Rat| a.mul(z).sub(&b.mul(&z.mul(z)));
        let mut candidates = vec![r[0].clone(), r[1].clone()];
        if *b != Rat::from_i64(0) {
            let v = a.div(&Rat::from_i64(2).mul(b));
            if r[0] <= v && v <= r[1] {
                candidates.push(v);
            }
        }
        let extremum = |l: Rat, u: Rat| if i == 0 { l.min(u) } else { l.max(u) };
        let wanted = candidates.iter().map(eval).reduce(extremum).unwrap();
        let z = candidates.iter().find(|v| eval(v) == wanted).unwrap();
        picked.push([cf(z), cf(a), cf(b), cf(&wanted)]);
        let ax = extremum(a.mul(&r[0]), a.mul(&r[1]));
        let by = extremum(
            Rat::from_i64(0).sub(&b.mul(&r[0].mul(&r[0]))),
            Rat::from_i64(0).sub(&b.mul(&r[1].mul(&r[1]))),
        );
        independent.push(cf(&ax.add(&by)));
    }
    Ok(DecayContrast {
        common: [picked[0][3].clone(), picked[1][3].clone()],
        independent: independent.try_into().unwrap(),
        witnesses: picked.try_into().unwrap(),
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    fn ex(a: i64, b: i64) -> Exact {
        cf(&f([a, b]).unwrap())
    }
    const R: Band = [[1, 4], [3, 4]];
    #[test]
    fn sharp_interior_endpoint_and_false_independent_sign() {
        let p = common_decay(R, [[1, 1]; 2], [[1, 1]; 2]).unwrap();
        assert_eq!(p.common, [ex(3, 16), ex(1, 4)]);
        assert_eq!(p.independent, [ex(-5, 16), ex(11, 16)]);
        assert_eq!(p.witnesses[1][0], ex(1, 2));
    }
    #[test]
    fn signed_axes_and_single_pole() {
        let p = common_decay(R, [[-1, 1]; 2], [[-1, 1]; 2]).unwrap();
        assert_eq!(p.common, [ex(-1, 4), ex(-3, 16)]);
        let q = common_decay([[1, 2]; 2], [[-1, 1], [2, 1]], [[0, 1], [1, 1]]).unwrap();
        assert_eq!(q.common, [ex(-3, 4), ex(1, 1)]);
        assert_eq!(q.independent, q.common);
    }
    #[test]
    fn rejects_invalid_bands() {
        assert!(common_decay([[0, 1], [1, 2]], [[0, 1]; 2], [[0, 1]; 2]).is_err());
        assert!(common_decay(R, [[1, 1], [1, 0]], [[0, 1]; 2]).is_err());
        assert!(common_decay(R, [[2, 1], [1, 1]], [[0, 1]; 2]).is_err());
    }
}

#[derive(Debug)]
pub struct SharedZeroDecay {
    pub common_zero: [Exact; 2],
    pub separate_zeros: [Exact; 2],
    /// [r, raw x, raw y, common zero, target contrast].
    pub witnesses: [[Exact; 5]; 2],
}

fn quad_extreme(a: &Rat, b: &Rat, r: &[Rat; 2], lower: bool) -> (Rat, Rat) {
    let eval = |t: &Rat| a.mul(t).sub(&b.mul(&t.mul(t)));
    let mut knots = vec![r[0].clone(), r[1].clone()];
    if *b != Rat::from_i64(0) {
        let t = a.div(&Rat::from_i64(2).mul(b));
        if r[0] < t && t < r[1] {
            knots.push(t);
        }
    }
    let select = |a: (Rat, Rat), b: (Rat, Rat)| {
        if (lower && b.1 < a.1) || (!lower && b.1 > a.1) {
            b
        } else {
            a
        }
    };
    knots
        .into_iter()
        .map(|t| {
            let v = eval(&t);
            (t, v)
        })
        .reduce(select)
        .unwrap()
}

/// One calibrated raw zero (not an extra independent error) and one latent decay
/// rate apply to both asynchronous reports. x,y,z are Cartesian prequalified
/// bands for two raw values and one zero. Finite closed projection, exact.
pub fn common_zero_decay(
    rate: Band,
    x: Band,
    y: Band,
    zero: Band,
) -> Result<SharedZeroDecay, &'static str> {
    let (r, x, y, z) = (band(rate)?, band(x)?, band(y)?, band(zero)?);
    if r[0] <= Rat::from_i64(0) || r[1] >= Rat::from_i64(1) {
        return Err("require a positive decaying pole strictly below one");
    }
    let mut witnesses = Vec::new();
    let mut controls = Vec::new();
    for (j, k) in [(0, 1), (1, 0)] {
        // -r(1-r) multiplies the common zero, signed uniformly over r in (0,1).
        let (a, b) = (&x[j], &y[k]);
        let (t, v) = quad_extreme(&a.sub(&z[k]), &b.sub(&z[k]), &r, j == 0);
        witnesses.push([cf(&t), cf(a), cf(b), cf(&z[k]), cf(&v)]);
        // Broken correlation, but keep the very same rate in both paths.
        let (_, w) = quad_extreme(&a.sub(&z[k]), &b.sub(&z[j]), &r, j == 0);
        controls.push(cf(&w));
    }
    Ok(SharedZeroDecay {
        common_zero: [witnesses[0][4].clone(), witnesses[1][4].clone()],
        separate_zeros: controls.try_into().unwrap(),
        witnesses: witnesses.try_into().unwrap(),
    })
}
#[cfg(test)]
mod shared_zero_tests {
    use super::*;
    fn ex(a: i64, b: i64) -> Exact {
        cf(&f([a, b]).unwrap())
    }
    #[test]
    fn equal_marginals_permit_false_sign_under_separate_zeros() {
        let q = common_zero_decay([[1, 4], [1, 2]], [[1, 1]; 2], [[1, 1]; 2], [[0, 1], [1, 1]])
            .unwrap();
        assert_eq!(q.common_zero, [ex(0, 1), ex(1, 4)]);
        assert_eq!(q.separate_zeros, [ex(-1, 4), ex(1, 2)]);
        assert_eq!(q.witnesses[0][3], ex(1, 1));
        assert_eq!(q.witnesses[1][3], ex(0, 1));
    }
    #[test]
    fn signed_interior_and_degenerate_zero_are_exact() {
        let r = [[1, 4], [3, 4]];
        let q = common_zero_decay(r, [[-2, 1]; 2], [[-2, 1]; 2], [[-1, 1]; 2]).unwrap();
        assert_eq!(q.common_zero, [ex(-1, 4), ex(-3, 16)]);
        assert_eq!(q.separate_zeros, q.common_zero);
        assert_eq!(q.witnesses[0][0], ex(1, 2));
        assert!(common_zero_decay(r, [[-2, 1]; 2], [[-2, 1]; 2], [[1, 1], [0, 1]]).is_err());
    }
}
