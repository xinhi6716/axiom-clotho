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
