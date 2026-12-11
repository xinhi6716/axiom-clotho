//! Exact split-conformal scores over complete physical owners, not repeat rows.
use crate::{
    iv_common_decay_contrast::{f, Fraction},
    iv_forest_rational::Rat,
    iv_joint_forecast_calibration::decode_cf,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};

fn n(v: i64) -> Rat {
    Rat::from_i64(v)
}
fn positive_scales(scales: &[Fraction]) -> Result<Vec<Rat>, &'static str> {
    if scales.is_empty() || scales.len() > 512 {
        return Err("unsupported complete-grid scale width");
    }
    let x = scales
        .iter()
        .copied()
        .map(f)
        .collect::<Result<Vec<_>, _>>()?;
    if x.iter().any(|t| *t <= n(0)) {
        return Err("point scales must be positive");
    }
    Ok(x)
}
fn measure(pred: &[f64], repeats: &[Vec<f64>], scales: &[Fraction]) -> Result<Rat, &'static str> {
    let s = positive_scales(scales)?;
    if pred.len() != s.len()
        || pred.iter().any(|x| !x.is_finite())
        || repeats.is_empty()
        || repeats.len() > 128
    {
        return Err("require one complete finite prediction and 1..128 complete observed repeats");
    }
    let p = pred.iter().map(|&x| Rat::from_f64(x)).collect::<Vec<_>>();
    let mut peak = n(0);
    for r in repeats {
        if r.len() != s.len() || r.iter().any(|x| !x.is_finite()) {
            return Err("incomplete or nonfinite owner repeat");
        }
        for ((&y, v), d) in r.iter().zip(&p).zip(&s) {
            let e = Rat::from_f64(y).sub(v);
            let a = if e < n(0) { n(0).sub(&e) } else { e }.div(d);
            if a > peak {
                peak = a;
            }
        }
    }
    Ok(peak)
}
pub fn score(
    pred: &[f64],
    repeats: &[Vec<f64>],
    scales: &[Fraction],
) -> Result<Exact, &'static str> {
    Ok(cf(&measure(pred, repeats, scales)?))
}
fn nonneg(x: &Exact) -> Result<Rat, &'static str> {
    if x.0 || x.1.is_empty() || x.1.len() > 4096 || x.1.iter().any(|t| t.len() > 4096) {
        return Err("invalid nonnegative continued fraction");
    }
    let r = decode_cf(&x.1).map_err(|_| "invalid rank continued fraction")?;
    if cf(&r) != *x {
        return Err("noncanonical score continued fraction");
    }
    Ok(r)
}
pub fn rank(scores: &[Exact], alpha: Fraction) -> Result<(usize, Option<Exact>), &'static str> {
    rank_share(scores, alpha, 1)
}
/// Rank at alpha/parts using the exact integer fraction, even when the product
/// of its denominator and the number of registered arms does not fit in i64.
pub fn rank_share(
    scores: &[Exact],
    alpha: Fraction,
    parts: usize,
) -> Result<(usize, Option<Exact>), &'static str> {
    let [a, b] = alpha;
    if a <= 0 || a >= b || scores.len() > 4096 || !(1..=64).contains(&parts) {
        return Err("require fraction 0<alpha<1, 1..64 parts and <=4096 owners");
    }
    let mut v = scores.iter().map(nonneg).collect::<Result<Vec<_>, _>>()?;
    let sample = v.len() + 1;
    // ceil(sample * (1 - alpha/parts)) = sample - floor(sample * alpha/parts).
    let k = sample - ((sample as i128 * a as i128) / (b as i128 * parts as i128)) as usize;
    v.sort_unstable();
    Ok((k, v.get(k - 1).map(cf)))
}
/// One score for one physical owner's full, paired response, never a rank
/// over pseudoreplicated mode/repeat cells.
pub fn paired_max(by_mode: &[Exact]) -> Result<Exact, &'static str> {
    if !(2..=64).contains(&by_mode.len()) {
        return Err("require 2..64 complete mode scores per owner");
    }
    let mut peak = n(0);
    for x in by_mode {
        peak = peak.max(nonneg(x)?);
    }
    Ok(cf(&peak))
}
pub fn bands(
    pred: &[f64],
    scales: &[Fraction],
    radius: &Exact,
) -> Result<Vec<[Exact; 2]>, &'static str> {
    let d = positive_scales(scales)?;
    let r = nonneg(radius)?;
    if pred.len() != d.len() || pred.iter().any(|x| !x.is_finite()) {
        return Err("incomplete or nonfinite prediction");
    }
    Ok(pred
        .iter()
        .zip(&d)
        .map(|(&x, s)| {
            let x = Rat::from_f64(x);
            let e = r.mul(s);
            [cf(&x.sub(&e)), cf(&x.add(&e))]
        })
        .collect())
}
pub fn covered(s: &Exact, r: &Exact) -> Result<bool, &'static str> {
    Ok(nonneg(s)? <= nonneg(r)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_cluster_and_missing_order_statistic() {
        let s = score(
            &[0.5, -1.],
            &[vec![0.5, -1.], vec![0.25, -3.]],
            &[[1, 2], [4, 1]],
        )
        .unwrap();
        assert_eq!(s, (false, vec!["0".into(), "10".into()]));
        assert_eq!(rank(&vec![s.clone(); 8], [1, 10]).unwrap(), (9, None));
        assert_eq!(
            rank(&vec![s.clone(); 9], [1, 10]).unwrap(),
            (9, Some(s.clone()))
        );
        assert!(covered(&s, &s).unwrap());
        assert!(score(&[0.5, -1.], &[vec![0.5]], &[[1, 2], [4, 1]]).is_err());
    }
    #[test]
    fn paired_tail_and_bonferroni_rank_use_physical_owners() {
        let low = score(&[0.0], &[vec![0.0]], &[[1, 1]]).unwrap();
        let high = score(&[0.0], &[vec![-4.5]], &[[1, 1]]).unwrap();
        assert_eq!(paired_max(&[low.clone(), high.clone()]).unwrap(), high);
        assert!(paired_max(&[low.clone()]).is_err());
        let mut v = vec![low.clone(); 19];
        v[1] = high.clone();
        assert_eq!(rank(&v, [1, 10]), Ok((18, Some(low.clone()))));
        assert_eq!(rank_share(&v, [1, 10], 2), Ok((19, Some(high.clone()))));
        v[2] = high.clone(); // Two distinct owners, each extreme in a different mode.
        assert_eq!(rank(&v, [1, 10]), Ok((18, Some(high))));
        assert_eq!(rank_share(&v, [1, i64::MAX], 64), Ok((20, None)));
    }
}
